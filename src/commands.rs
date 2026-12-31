//! Command dispatch for interactive chat, headless turns, and management surfaces.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hermes_agent::error_surface::{
    AuthErrorInput, build_auth_error_surface, build_error_surface_from_result,
};
use hermes_agent::{
    AIAgent, AllowAllApprovalHandler, ApprovalHandler, CheckpointInfo, CheckpointManager,
    DEFAULT_MAX_CHECKPOINTS, DenyAllApprovalHandler,
};
use hermes_core::{
    AgentEvent, ApprovalMode, CronConfig, DEFAULT_PROFILE, GatewayConfig, HermesConfig,
    HermesError, HermesHome, HermesResult, McpServerConfig, Message, Role, SecretScope, SessionId,
    SessionMetadata, ThemeName, validate_profile_name, visible_turn_started_at,
};
use hermes_cron::{
    CronExpr, CronScheduler, DeliveryQueue, JobExecutor, MissedRunPolicy, parse_schedule_input,
};
use hermes_ecosystem::import_python_sessions;
use hermes_gateway::telegram_media::DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES;
use hermes_gateway::{
    A2ARuntimeConfig, DEFAULT_MAX_SLACK_SEEN_ENVELOPES, GatewayApprovalBroker,
    GatewayNativeTurnHandler, GatewayServeOptions, GatewayState, HermesMediaVoiceTranscriber,
    NativeLoopConfig, NativeLoopSupervisor, NativeSenderPolicy, OutboundMediaGuard, PlatformOutbox,
    PlatformOutboxCronSink, SessionTurnCoordinator, SlackActionHandler, SlackApprovalActionHandler,
    SlackClickerAllowlist, SlackSocketDispatcher, SlackSocketRunner, TelegramAdapter,
    TelegramMediaCache, TelegramPoller, TelegramPollerConfig, TurnControls,
    outbound_media_guard_for,
};
use hermes_media::OpenAiSttProvider;
use hermes_platforms::{SafeProfileExportFile, open_safe_profile_export_files};
use hermes_providers::{ModelCatalog, ModelInfo};
use hermes_security::{OutboundSafetyPolicy, PairingGate, Redactor, SsrfPolicy};
use hermes_skills::SkillFrontmatter;
use hermes_storage::{MemoryEntry, MessagePage, StateStore};
use hermes_tui::Palette;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use zeroize::Zeroizing;

use crate::app::{
    AgentJobExecutor, AgentRuntime, Environment, build_full_native_registry, canonical_workspace,
    ensure_session, initial_tui_state, is_safe_web_dist_dir, resolve_home, resolve_web_dist_dir,
    selected_theme,
};
use crate::backup_restore::{
    MAX_RESTORE_MEMBERS, MAX_SAVED_RESULT_BYTES, MAX_TOTAL_RESTORE_BYTES, RestoreMember,
    collect_saved_results, create_private_restore_dir, normalize_archive_parts, restore_members,
    result_home,
};
use crate::driver::{AgentTuiDriver, InteractiveApprovalHandler};
use crate::output::{
    Printer, is_sensitive_key, redact_display_text, redact_url_userinfo, redact_value,
    redacted_config_value,
};
use crate::{
    BackupCommand, BrowserCommand, ChatArguments, CheckpointsCommand, Cli, Command, ConfigCommand,
    CronCommand, GatewayCommand, ImportCommand, ImportSessionsArguments, McpAddArguments,
    McpCommand, MemoryCommand, MigrateCommand, ModelCommand, PairingCommand, ProfileCommand,
    SessionExportFormat, SessionsCommand, SkillsCommand, ThemeCommand, ToolsCommand,
    commands_extra, doctor,
};

/// Maximum Unicode scalar values accepted for `sessions fork --title`.
const MAX_FORK_TITLE_CHARS: usize = 128;
/// Maximum transcript bytes fetched from SQLite by `sessions export`.
const MAX_SESSION_EXPORT_BYTES: usize = 4 * 1024 * 1024;
/// Maximum messages fetched per `sessions export` query.
const MAX_SESSION_EXPORT_MESSAGES: usize = 10_000;
/// Maximum Unicode scalar values preserved in redacted CLI error messages.
const MAX_CLI_ERROR_CHARS: usize = 256;
/// Maximum byte length accepted for strict CLI identifiers (platforms, senders, MCP names/tools).
const MAX_CLI_IDENTIFIER_BYTES: usize = 128;
/// Maximum profile entries returned by `hermes profile list`.
const MAX_PROFILE_LIST_ENTRIES: usize = 1_000;
/// Maximum raw directory entries scanned by `hermes profile list`.
const MAX_PROFILE_SCAN_ENTRIES: usize = 10_000;
/// Maximum allowlisted pairing entries returned by `hermes pairing list`.
const MAX_PAIRING_LIST_ENTRIES: usize = 1_000;
/// Maximum configured MCP servers permitted when inserting via `hermes mcp add`.
const MAX_MCP_SERVERS: usize = 64;
/// Maximum command binary bytes accepted by `hermes mcp add --command`.
const MAX_MCP_COMMAND_BYTES: usize = 512;
/// Maximum arguments accepted by `hermes mcp add --arg`.
const MAX_MCP_ARGS: usize = 64;
/// Maximum byte length per argument accepted by `hermes mcp add --arg`.
const MAX_MCP_ARG_BYTES: usize = 1_024;
/// Maximum endpoint URL bytes accepted by `hermes mcp add --url`.
const MAX_MCP_URL_BYTES: usize = 2_048;
/// Maximum pinned tool digests per MCP server inserted via `hermes mcp pin`.
const MAX_MCP_SERVER_PINS: usize = 256;
/// Current schema version written and accepted by `hermes backup`.
const BACKUP_SCHEMA_VERSION: u32 = 1;
/// Maximum byte length accepted for each individual file inside a backup bundle (2 MiB).
const MAX_BACKUP_FILE_BYTES: usize = 2 * 1024 * 1024;
/// Maximum byte length accepted for a serialized JSON backup bundle (256 MiB).
const MAX_BACKUP_BUNDLE_BYTES: usize = 256 * 1024 * 1024;
/// Maximum number of entries allowed in `BackupBundle::excluded_files`.
const MAX_BACKUP_EXCLUDED_FILES: usize = 16;
/// Exact, lexicographically sorted profile-root filenames eligible for backup.
///
/// Never includes `.env`, `.env.*`, private keys, `state.db`, `state.db-wal`, `state.db-shm`,
/// or subdirectories (`profiles/`, `trajectories/`, `checkpoints/`, `logs/`, `plugins/`).
/// `config.yaml` is parsed and secret-scanned before bundling, while `.env` is excluded.
const BACKUP_ALLOWED_FILES: &[&str] = &[
    "config.yaml",
    "delivery-ledger.json",
    "kanban.json",
    "skills.lock.json",
];
/// Sensitive or database files explicitly excluded from every backup bundle.
const BACKUP_EXCLUDED_FILES: &[&str] = &[".env", "state.db"];
/// Maximum YAML nesting depth accepted while scanning a backup `config.yaml`.
const MAX_BACKUP_YAML_DEPTH: usize = 64;
/// Maximum YAML values visited while scanning a backup `config.yaml`.
const MAX_BACKUP_YAML_NODES: usize = 100_000;

/// Execute parsed CLI arguments using `output` for all normal command output.
pub(crate) async fn execute(cli: &Cli, output: &mut dyn Write) -> HermesResult<()> {
    let mut printer = Printer::new(output, cli.json);
    match &cli.command {
        None => run_chat(cli, None, &mut printer).await,
        Some(Command::Chat(arguments)) => run_chat(cli, Some(arguments), &mut printer).await,
        Some(Command::Model(command)) => run_model(cli, command, &mut printer),
        Some(Command::Tools(command)) => run_tools(cli, command, &mut printer),
        Some(Command::Browser(command)) => run_browser(cli, command, &mut printer),
        Some(Command::Config(command)) => run_config(cli, command, &mut printer),
        Some(Command::Profile(command)) => run_profile(cli, command, &mut printer),
        Some(Command::Pairing(command)) => run_pairing(cli, command, &mut printer),
        Some(Command::Sessions(command)) => run_sessions(cli, command, &mut printer).await,
        Some(Command::Checkpoints(command)) => run_checkpoints(cli, command, &mut printer).await,
        Some(Command::Hooks) => run_hooks(cli, &mut printer),
        Some(Command::Skills(command)) => run_skills(cli, command, &mut printer).await,
        Some(Command::Memory(command)) => run_memory(cli, command, &mut printer),
        Some(Command::Cron(command)) => run_cron(cli, command, &mut printer).await,
        Some(Command::Gateway(command)) => run_gateway(cli, command, &mut printer).await,
        Some(Command::Acp) => run_acp(cli).await,
        Some(Command::Mcp(command)) => run_mcp(cli, command, &mut printer),
        Some(Command::Connectors(command)) => {
            commands_extra::run_connectors(cli, command, &mut printer).await
        }
        Some(Command::Auth(command)) => commands_extra::run_auth(cli, command, &mut printer),
        Some(Command::Plugins(command)) => commands_extra::run_plugins(cli, command, &mut printer),
        Some(Command::Kanban(command)) => commands_extra::run_kanban(cli, command, &mut printer),
        Some(Command::Worktree(command)) => {
            commands_extra::run_worktree(cli, command, &mut printer).await
        }
        Some(Command::Eval(command)) => commands_extra::run_eval(cli, command, &mut printer).await,
        Some(Command::Update(command)) => {
            commands_extra::run_update(cli, command, &mut printer).await
        }
        Some(Command::Voice(command)) => commands_extra::run_voice(cli, command, &mut printer),
        Some(Command::Web(command)) => commands_extra::run_web(cli, command, &mut printer).await,
        Some(Command::Import(arguments)) => match &arguments.command {
            Some(ImportCommand::Sessions(sessions_arguments)) => {
                handle_import_sessions(cli, sessions_arguments, &mut printer)
            }
            None => {
                let source_dir = arguments
                    .source_dir
                    .as_deref()
                    .filter(|dir| !dir.as_os_str().is_empty())
                    .ok_or_else(|| {
                        HermesError::Validation(
                            "import source directory is required; pass SOURCE_DIR, or import a \
                             Python Hermes database with `hermes import sessions --from <PATH>`"
                                .to_owned(),
                        )
                    })?;
                commands_extra::handle_import(cli, source_dir, arguments, &mut printer)
            }
        },
        Some(Command::Doctor) => doctor::execute(cli, &mut printer),
        Some(Command::Status) => run_status(cli, &mut printer),
        Some(Command::Backup(command)) => run_backup(cli, command, &mut printer),
        Some(Command::Migrate(command)) => run_migrate(cli, command, &mut printer),
        Some(Command::Setup) => run_setup(cli, &mut printer),
        Some(Command::Theme(command)) => run_theme(cli, command, &mut printer),
        Some(Command::Version) => run_version(&mut printer),
    }
}

async fn run_chat(
    cli: &Cli,
    arguments: Option<&ChatArguments>,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    // `clap` does not enforce `conflicts_with` on a subcommand argument when the
    // conflicting `global = true` option is parsed before the subcommand
    // (`hermes -p a chat -q b`, including the `--oneshot` / `-z` aliases), so
    // re-check the combination here.
    if cli.headless_prompt().is_some() && arguments.is_some_and(|args| args.query.is_some()) {
        return Err(HermesError::Validation(
            "cannot combine --prompt with chat -q/--query".to_owned(),
        ));
    }
    let environment = Environment::load(cli)?;
    let mut context = ChatErrorContext::default();
    let mut tools_may_have_run = false;
    let result = run_chat_loaded(
        cli,
        arguments,
        &environment,
        printer,
        &mut context,
        &mut tools_may_have_run,
    )
    .await;
    result.map_err(|err| present_chat_error(err, cli, &environment, &context, tools_may_have_run))
}

async fn run_chat_loaded(
    cli: &Cli,
    arguments: Option<&ChatArguments>,
    environment: &Environment,
    printer: &mut Printer<'_>,
    context: &mut ChatErrorContext,
    tools_may_have_run: &mut bool,
) -> HermesResult<()> {
    let (session_id, title) = arguments.map_or((None, None), |arguments| {
        (arguments.session.as_deref(), arguments.title.as_deref())
    });
    let prompt = cli
        .headless_prompt()
        .or_else(|| arguments.and_then(|args| args.query.as_deref()));

    // A resumed session keeps the folder it started in: retarget the process
    // cwd before the agent snapshots its workspace root, then claim the
    // folder so later config and `.env` reloads cannot move the terminal.
    if session_id.is_some() {
        let store = environment.store()?;
        crate::app::restore_resumed_session_cwd(&store, session_id)?;
    }

    if let Some(prompt) = prompt {
        if prompt.trim().is_empty() {
            return Err(HermesError::Validation(
                "prompt must not be empty".to_owned(),
            ));
        }
        // One prompt, one turn, then the process exits: build the agent as a
        // one-shot so it never fires a background title-generation request.
        let runtime = environment.build_agent_oneshot(cli).await?;
        context.model = Some(runtime.agent.current_model());
        context.fallbacks_configured = !runtime.config.fallbacks.is_empty();
        let session = ensure_session(
            &runtime.agent,
            &runtime.store,
            session_id,
            title,
            "cli",
            cli.scripted_surface(),
        )?;
        let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        let cancel_check = cancel_rx.clone();
        let cancel_task = tokio::spawn(async move {
            match shutdown_signal().await {
                Ok(()) => {
                    let _ = cancel_tx.send(true);
                }
                Err(error) => {
                    tracing::warn!(%error, "failed to install cancellation signal handlers");
                }
            }
        });
        // Track every tool call that begins during this turn so retry guidance
        // never promises a safe retry after possible side effects.
        let tool_activity = Arc::new(AtomicBool::new(false));
        let mut agent_events = runtime.agent.subscribe();
        let tracker_flag = Arc::clone(&tool_activity);
        let (tracker_stop_tx, mut tracker_stop_rx) = tokio::sync::oneshot::channel::<()>();
        let tracker_task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut tracker_stop_rx => {
                        drain_chat_tool_events(&mut agent_events, &tracker_flag);
                        break;
                    }
                    event = agent_events.recv() => match event {
                        Ok(event) => {
                            if event_marks_tool_activity(&event) {
                                tracker_flag.store(true, AtomicOrdering::SeqCst);
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                            // Missed events mean tool activity is unknown: fail closed.
                            tracker_flag.store(true, AtomicOrdering::SeqCst);
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    },
                }
            }
        });
        let outcome = runtime.agent.run_turn(&session.id, prompt, cancel_rx).await;
        let _ = tracker_stop_tx.send(());
        if tracker_task.await.is_err() {
            tool_activity.store(true, AtomicOrdering::SeqCst);
        }
        *tools_may_have_run = tool_activity.load(AtomicOrdering::SeqCst);
        cancel_task.abort();
        let _ = cancel_task.await;
        if *cancel_check.borrow() {
            return Err(HermesError::Cancelled(
                "agent turn cancelled by user".to_owned(),
            ));
        }
        let outcome = outcome?;
        if printer.json {
            let mut value = json!({
                "session_id": outcome.session_id,
                "response": outcome.final_response,
                "iterations": outcome.iterations,
                "usage": outcome.usage,
                "compressed": outcome.compressed,
            });
            redact_value(&mut value, &environment.secrets, None);
            printer.value(&value)
        } else {
            printer.text(&scrub_cli_text(
                &outcome.final_response,
                &environment.secrets,
                false,
            ))
        }
    } else {
        run_interactive_chat(
            cli,
            environment,
            session_id,
            title,
            context,
            tools_may_have_run,
        )
        .await
    }
}

type TuiCronPump = (
    tokio::sync::watch::Sender<bool>,
    tokio::task::JoinHandle<HermesResult<()>>,
);

async fn start_tui_cron_pump(
    cli: &Cli,
    environment: &Environment,
    runtime: &AgentRuntime,
) -> HermesResult<Option<TuiCronPump>> {
    if !runtime
        .store
        .list_cron_jobs()
        .is_ok_and(|jobs| !jobs.is_empty())
    {
        return Ok(None);
    }
    let (cron_runtime, cron_agent) = environment
        .build_agent_with_cron(cli, Arc::new(DenyAllApprovalHandler))
        .await?;
    let cron_executor: Arc<dyn JobExecutor> = Arc::new(
        AgentJobExecutor::new(&cron_runtime, cron_agent)
            .with_session_authority(crate::app::shared_gateway_cron_session_authority()),
    );
    let scheduler = Arc::new(
        CronScheduler::new(Arc::clone(&cron_runtime.store), 4, MissedRunPolicy::RunOnce)?
            .with_hermes_home(&environment.home)
            .with_secret_scope((*environment.secrets).clone())
            .with_cron_config(&cron_runtime.config.cron)
            .with_delivery_queue(Arc::new(
                DeliveryQueue::open(&environment.home.root().join("delivery-queue"))?
                    .with_secret_scope((*environment.secrets).clone()),
            ))
            .with_executor(Arc::clone(&cron_executor)),
    );
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let pump = tokio::spawn(async move {
        scheduler
            .run_loop(cron_executor, Duration::from_secs(5), shutdown_rx)
            .await
    });
    Ok(Some((shutdown_tx, pump)))
}

async fn stop_tui_cron_pump(pump: Option<TuiCronPump>) {
    if let Some((shutdown_tx, pump)) = pump {
        shutdown_tx.send_replace(true);
        pump.abort();
        let _ = pump.await;
    }
}

async fn run_interactive_chat(
    cli: &Cli,
    environment: &Environment,
    session_id: Option<&str>,
    title: Option<&str>,
    context: &mut ChatErrorContext,
    tools_may_have_run: &mut bool,
) -> HermesResult<()> {
    // Interactive turns broker approval prompts through the shared handler so
    // the TUI modal can answer them while the agent parks on the turn.
    let approval = Arc::new(InteractiveApprovalHandler::new(Arc::clone(
        &environment.secrets,
    )));
    let approval_handler: Arc<dyn hermes_agent::ApprovalHandler> =
        Arc::clone(&approval) as Arc<dyn hermes_agent::ApprovalHandler>;
    let runtime = environment
        .build_agent_with_approval(cli, approval_handler)
        .await?;
    context.model = Some(runtime.agent.current_model());
    context.fallbacks_configured = !runtime.config.fallbacks.is_empty();
    let session = ensure_session(
        &runtime.agent,
        &runtime.store,
        session_id,
        title,
        "cli",
        false,
    )?;
    let state = initial_tui_state(
        &environment.home,
        &runtime.config,
        cli.effective_no_color(),
        &session,
        &runtime.store,
        environment.secrets.as_ref(),
    )?;
    let driver = Arc::new(AgentTuiDriver::new(
        Arc::clone(&runtime.agent),
        Arc::clone(&runtime.store),
        approval,
        Arc::clone(&environment.secrets),
        &session.id,
    ));
    // Interactive turns are driven inside the TUI loop, so tool side effects
    // in a failed turn are unknown here: fail closed.
    *tools_may_have_run = true;
    // The same process must fire scheduled jobs through the shared authority
    // for its `cron-job-<id>` viewers to receive their live frames.
    let cron_pump = start_tui_cron_pump(cli, environment, &runtime).await?;
    let outcome = hermes_tui::run_interactive_tui(state, driver).await;
    stop_tui_cron_pump(cron_pump).await;
    outcome
}

/// Whether an agent event proves that a tool call began or completed.
fn event_marks_tool_activity(event: &AgentEvent) -> bool {
    matches!(
        event,
        AgentEvent::ToolStarted { .. } | AgentEvent::ToolCompleted { .. }
    )
}

/// Drain buffered agent events after the turn ends, preserving fail-closed
/// tool-activity tracking.
fn drain_chat_tool_events(
    events: &mut tokio::sync::broadcast::Receiver<AgentEvent>,
    tools_may_have_run: &AtomicBool,
) {
    loop {
        match events.try_recv() {
            Ok(event) => {
                if event_marks_tool_activity(&event) {
                    tools_may_have_run.store(true, AtomicOrdering::SeqCst);
                }
            }
            Err(tokio::sync::broadcast::error::TryRecvError::Lagged(_)) => {
                tools_may_have_run.store(true, AtomicOrdering::SeqCst);
            }
            Err(
                tokio::sync::broadcast::error::TryRecvError::Empty
                | tokio::sync::broadcast::error::TryRecvError::Closed,
            ) => break,
        }
    }
}

fn run_model(cli: &Cli, command: &ModelCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    let catalog = ModelCatalog::default();
    match command {
        ModelCommand::List => {
            let models: Vec<Value> = catalog
                .list(cli.provider.as_deref())
                .into_iter()
                .map(model_value)
                .collect();
            if printer.json {
                printer.value(&json!({ "count": models.len(), "models": models }))
            } else if models.is_empty() {
                printer.line("No catalog models match the selected provider.")
            } else {
                for model in &catalog.list(cli.provider.as_deref()) {
                    printer.line(&format!(
                        "{:<32} {:<12} {:>9} ctx  {}",
                        model.id, model.provider, model.context_window, model.display_name
                    ))?;
                }
                Ok(())
            }
        }
        ModelCommand::Info { model } => {
            let info = catalog.lookup(model).ok_or_else(|| {
                HermesError::NotFound(format!("model '{model}' is not in the catalog"))
            })?;
            let value = model_value(info);
            if printer.json {
                printer.value(&value)
            } else {
                print_model_info(info, printer)
            }
        }
        ModelCommand::Set { model } => {
            let environment = Environment::load(cli)?;
            let known = catalog.lookup(model);
            let final_provider = if let Some(info) = known {
                cli.provider
                    .clone()
                    .unwrap_or_else(|| info.provider.clone())
            } else if let Some(provider) = &cli.provider {
                provider.clone()
            } else {
                environment.config.provider.clone()
            };
            // Reload under the config lock so a setting saved concurrently by
            // another process survives this edit instead of being clobbered
            // by the copy captured at startup.
            let config_path = environment.home.config_file();
            hermes_core::config::user_config_edit(&config_path, |config| {
                if let Some(info) = known {
                    config.provider = cli
                        .provider
                        .clone()
                        .unwrap_or_else(|| info.provider.clone());
                } else if let Some(provider) = &cli.provider {
                    config.provider.clone_from(provider);
                }
                config.model.clone_from(model);
                Ok(())
            })?;
            let value = json!({
                "updated": true,
                "model": model,
                "provider": final_provider,
                "catalog_model": known.is_some(),
            });
            if printer.json {
                printer.value(&value)
            } else {
                printer.line(&format!(
                    "Default model set to {model} (provider {final_provider})."
                ))
            }
        }
    }
}

fn model_value(model: &ModelInfo) -> Value {
    json!({
        "id": model.id,
        "provider": model.provider,
        "display_name": model.display_name,
        "context_window": model.context_window,
        "max_output_tokens": model.max_output_tokens,
        "supports_tools": model.supports_tools,
        "supports_reasoning": model.supports_reasoning,
        "input_cost_per_mtok": model.input_cost_per_mtok,
        "output_cost_per_mtok": model.output_cost_per_mtok,
    })
}

fn print_model_info(model: &ModelInfo, printer: &mut Printer<'_>) -> HermesResult<()> {
    printer.line(&format!("{} - {}", model.id, model.display_name))?;
    printer.line(&format!("Provider: {}", model.provider))?;
    printer.line(&format!("Context window: {} tokens", model.context_window))?;
    printer.line(&format!(
        "Maximum output: {} tokens",
        model.max_output_tokens
    ))?;
    printer.line(&format!(
        "Tools: {}; reasoning: {}",
        model.supports_tools, model.supports_reasoning
    ))?;
    printer.line(&format!(
        "Cost per million tokens: ${:.4} input / ${:.4} output",
        model.input_cost_per_mtok, model.output_cost_per_mtok
    ))
}

struct TempKernelDir {
    path: PathBuf,
}

impl TempKernelDir {
    fn new() -> HermesResult<Self> {
        let base = std::env::temp_dir();
        #[cfg(unix)]
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(not(unix))]
        let builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;

            builder.mode(0o700);
        }
        for _ in 0..16 {
            let path = base.join(format!("hermes-kernel-inspect-{}", SessionId::generate()));
            match builder.create(&path) {
                Ok(()) => return Ok(Self { path }),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(HermesError::Io(error)),
            }
        }
        Err(HermesError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to create a unique kernel inspection directory",
        )))
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempKernelDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn run_tools(cli: &Cli, command: &ToolsCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    match command {
        ToolsCommand::List => {
            let home = resolve_home(cli)?;
            let _temp_kernel_dir: Option<TempKernelDir>;
            let kernel_root = if home.root().exists() {
                _temp_kernel_dir = None;
                home.cache_dir().join("kernel")
            } else {
                let dir = TempKernelDir::new()?;
                let kernel_root = dir.path().to_path_buf();
                _temp_kernel_dir = Some(dir);
                kernel_root
            };
            let kanban_path = home.root().join("kanban.json");
            let secrets = SecretScope::in_memory();
            let registry = build_full_native_registry(
                &kernel_root,
                home.root(),
                &kanban_path,
                &secrets,
                None,
            )?;
            let mut tools = Vec::new();
            let mut toolsets = BTreeSet::new();
            for name in registry.names() {
                let Some(tool) = registry.get(&name) else {
                    continue;
                };
                let toolset = tool.toolset().to_owned();
                toolsets.insert(toolset.clone());
                tools.push(json!({
                    "name": name,
                    "toolset": toolset,
                    "description": tool.description(),
                    "parameters": tool.parameters_schema(),
                }));
            }
            let terminal_backends = [
                "local",
                "docker",
                "ssh",
                "kubernetes",
                "modal",
                "daytona",
                "vercel",
            ];
            if printer.json {
                printer.value(&json!({
                    "count": tools.len(),
                    "tools": tools,
                    "toolsets": toolsets.into_iter().collect::<Vec<_>>(),
                    "terminal_backends": terminal_backends,
                }))
            } else {
                for tool in &tools {
                    printer.line(&format!(
                        "{:<20} [{:<14}] {}",
                        tool["name"].as_str().unwrap_or(""),
                        tool["toolset"].as_str().unwrap_or(""),
                        tool["description"].as_str().unwrap_or("")
                    ))?;
                }
                printer.line(&format!(
                    "{} tools registered; terminal/sandbox backends: {}.",
                    tools.len(),
                    terminal_backends.join(", ")
                ))
            }
        }
    }
}

fn run_browser(cli: &Cli, command: &BrowserCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    match command {
        BrowserCommand::Profiles => {
            let home = resolve_home(cli)?;
            let settings =
                hermes_browser::real_profile::load_real_profile_settings(&home.config_file())?;
            let info = hermes_browser::real_profile::discover_real_profile_candidates(&settings)?;
            if printer.json {
                return printer.value(&info);
            }
            for browser in &info.browsers {
                let tags = [
                    ("system default", browser.is_system_default),
                    (
                        "active",
                        info.resolved_browser.as_deref() == Some(browser.key.as_str()),
                    ),
                    ("not installed", !browser.installed),
                    ("no access", browser.access_denied),
                    (
                        "never launched",
                        browser.installed && !browser.has_profile && !browser.access_denied,
                    ),
                ]
                .into_iter()
                .filter_map(|(label, enabled)| enabled.then_some(label))
                .collect::<Vec<_>>();
                let suffix = if tags.is_empty() {
                    String::new()
                } else {
                    format!(" - {}", tags.join(", "))
                };
                printer.line(&format!("{} ({}){suffix}", browser.key, browser.label))?;
                for profile in &browser.profiles {
                    let marks = [
                        ("last used", profile.last_used),
                        (
                            "in use",
                            info.resolved_browser.as_deref() == Some(browser.key.as_str())
                                && info.resolved_profile.as_deref()
                                    == Some(profile.directory.as_str()),
                        ),
                    ]
                    .into_iter()
                    .filter_map(|(label, enabled)| enabled.then_some(label))
                    .collect::<Vec<_>>();
                    let suffix = if marks.is_empty() {
                        String::new()
                    } else {
                        format!(" [{}]", marks.join(", "))
                    };
                    printer.line(&format!(
                        "    {:<12} {}{suffix}",
                        profile.directory, profile.name
                    ))?;
                }
            }
            printer.line(
                "Set browser.real_profile_browser to a key above and browser.real_profile_pin to a profile directory.",
            )?;
            if let Some(error) = &info.error {
                printer.line(&format!("! {error}"))?;
            }
            Ok(())
        }
    }
}

fn run_config(cli: &Cli, command: &ConfigCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    if matches!(command, ConfigCommand::Path) {
        let home = resolve_home(cli)?;
        return if printer.json {
            printer.value(&json!({ "path": home.config_file() }))
        } else {
            printer.line(&home.config_file().display().to_string())
        };
    }

    let environment = Environment::load(cli)?;
    run_config_loaded(command, &environment, printer)
        .map_err(|err| redact_cli_error(err, &environment.secrets))
}

fn run_config_loaded(
    command: &ConfigCommand,
    environment: &Environment,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    match command {
        ConfigCommand::Show => {
            let value = redacted_config_value(&environment.config, &environment.secrets)?;
            printer.value(&value)
        }
        ConfigCommand::Get { dot_path } => {
            let mut value = environment.config.get_dot_path(dot_path)?;
            redact_value(&mut value, &environment.secrets, Some(dot_path));
            if printer.json {
                printer.value(&value)
            } else if let Value::String(text) = &value {
                printer.line(text)
            } else {
                printer.value(&value)
            }
        }
        ConfigCommand::Set { dot_path, value } => {
            // Reload under the config lock so a setting saved concurrently by
            // another process survives this edit instead of being clobbered
            // by the copy captured at startup.
            let config_path = environment.home.config_file();
            hermes_core::config::migrate_config_file(&config_path)?;
            hermes_core::config::user_config_edit(&config_path, |config| {
                config.set_dot_path(dot_path, value)?;
                Ok(())
            })?;
            if printer.json {
                printer.value(&json!({ "updated": true, "path": dot_path }))
            } else {
                printer.line(&format!("Updated {dot_path}."))
            }
        }
        ConfigCommand::Path => Ok(()),
    }
}

/// Dispatch a `hermes migrate` subcommand.
fn run_migrate(cli: &Cli, command: &MigrateCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    match command {
        MigrateCommand::Xai {
            apply,
            dry_run,
            no_backup,
        } => run_migrate_xai(cli, *apply, *dry_run, *no_backup, printer)
            .map_err(|err| redact_cli_error(err, &SecretScope::in_memory())),
    }
}

/// `hermes migrate xai`: diagnose and (with `--apply`) rewrite references to
/// xAI model retirements: diagnose and rewrite retired references.
fn run_migrate_xai(
    cli: &Cli,
    apply: bool,
    dry_run: bool,
    no_backup: bool,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    use hermes_core::{apply_migration, find_retired_xai_refs_in_file, format_issue, guide_urls};

    let home = resolve_home(cli)?;
    let config_path = home.config_file();
    let issues = find_retired_xai_refs_in_file(&config_path)?;
    let rewriting = apply && !dry_run;
    let result = if rewriting {
        Some(apply_migration(&config_path, &issues, !no_backup)?)
    } else {
        None
    };

    if printer.json {
        let payload = json!({
            "migration": "xai",
            "migration_guides": guide_urls(&issues),
            "config_path": config_path.display().to_string(),
            "issues": issues.iter().map(|issue| json!({
                "path": issue.config_path,
                "current_model": issue.current_model,
                "replacement": issue.replacement,
                "reasoning_effort": issue.reasoning_effort,
                "retires_on": issue.retires_on,
                "guide_url": issue.guide_url,
            })).collect::<Vec<_>>(),
            "rewriting": rewriting,
            "config_changed": result.as_ref().is_some_and(|outcome| outcome.config_changed),
            "notes": result.as_ref().map_or_else(Vec::new, |outcome| outcome.notes.clone()),
            "backup_path": result.as_ref().and_then(|outcome| outcome.backup_path.clone()),
            "issues_resolved": result
                .as_ref()
                .map_or(0, |outcome| outcome.issues_resolved.len()),
        });
        return printer.value(&payload);
    }

    printer.line("xAI model retirements")?;
    if issues.is_empty() {
        printer.line("No retired xAI models in config - nothing to migrate.")?;
        return Ok(());
    }
    printer.line(&format!(
        "Found {} retired xAI model reference(s):",
        issues.len()
    ))?;
    for issue in &issues {
        printer.line(&format!("- {}", format_issue(issue)))?;
    }
    for guide in guide_urls(&issues) {
        printer.line(&format!("Migration guide: {guide}"))?;
    }
    if !rewriting {
        printer.line("Dry-run mode - no changes written.")?;
        printer.line(&format!(
            "Re-run with `hermes migrate xai --apply` to rewrite {} in-place \
             (backup created automatically).",
            config_path.display()
        ))?;
        return Ok(());
    }
    let result = result.as_ref();
    for note in result.map_or_else(Vec::new, |outcome| outcome.notes.clone()) {
        printer.line(&format!("Left as-is: {note}"))?;
    }
    let Some(outcome) = result else {
        return Ok(());
    };
    if !outcome.config_changed {
        printer.line("No changes written.")?;
        return Ok(());
    }
    if let Some(backup) = outcome.backup_path.as_ref() {
        printer.line(&format!("Backup: {}", backup.display()))?;
    }
    printer.line(&format!(
        "Updated {} slot(s) in {}.",
        outcome.issues_resolved.len(),
        outcome.file_path.display()
    ))?;
    printer.line("Run `hermes doctor` to confirm no retired xAI models remain.")
}

fn offline_continuation_fences(user_stopped: bool) -> hermes_core::ContinuationFences {
    hermes_core::ContinuationFences {
        has_unverified_hold: Some(false),
        user_stopped: Some(user_stopped),
        pending_wait: Some(false),
        followup_started: Some(false),
    }
}

fn continuation_turn_messages(messages: &[Message]) -> &[Message] {
    let anchor = messages.iter().rposition(|message| {
        message.role == Role::User
            && !hermes_core::is_machinery_display_kind(message.display_kind.as_deref())
            && message.display_kind.as_deref() != Some(hermes_core::STEER_DISPLAY_KIND)
    });
    anchor.map_or(&[], |index| &messages[index..])
}

fn session_safe_continuation_payload(messages: &[Message], user_stopped: bool) -> Value {
    let turn = continuation_turn_messages(messages);
    let effect_dispositions = turn
        .iter()
        .map(hermes_core::message_effect_disposition)
        .collect::<Vec<_>>();
    let rows = turn
        .iter()
        .zip(effect_dispositions.iter())
        .map(|(message, effect_disposition)| {
            let metadata = message.display_metadata.as_ref();
            hermes_core::StoredTurnRow {
                message,
                display_kind: message.display_kind.as_deref(),
                finish_reason: metadata
                    .and_then(|values| values.get("finish_reason"))
                    .and_then(Value::as_str),
                interrupted: message.display_kind.as_deref()
                    == Some(hermes_core::INTERRUPTED_STREAM_DISPLAY_KIND)
                    || metadata
                        .and_then(|values| values.get("interrupted"))
                        .is_some_and(|value| value.as_bool() != Some(false))
                    || metadata
                        .and_then(|values| values.get("finish_reason"))
                        .is_some_and(|value| !value.is_string()),
                effect_disposition: effect_disposition.as_deref(),
            }
        })
        .collect::<Vec<_>>();
    let verdict = hermes_core::safe_continuation::evaluate_safe_continuation(
        &rows,
        &offline_continuation_fences(user_stopped),
    );
    json!({
        "eligible": verdict.eligible,
        "reason": verdict.reason.as_str(),
    })
}

fn recovery_message_from_message(message: &Message) -> hermes_core::RecoveryMessage {
    let role = match message.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let tool_calls = message
        .tool_calls
        .iter()
        .map(|call| hermes_core::RecoveryToolCall {
            id: Some(call.id.clone()),
            call_id: None,
            response_item_id: None,
            name: Some(call.name.clone()),
            arguments: Some(call.arguments.clone()),
        })
        .collect::<Vec<_>>();
    hermes_core::RecoveryMessage {
        role: role.to_owned(),
        message_uid: message.uid.clone(),
        db_persisted: true,
        codex_interim: false,
        finish_reason: message
            .display_metadata
            .as_ref()
            .and_then(|metadata| metadata.get("finish_reason"))
            .and_then(Value::as_str)
            .map(str::to_owned),
        tool_calls,
        tool_call_uids: std::collections::BTreeMap::new(),
        tool_call_id: message.tool_call_id.clone(),
        tool_name: message.name.clone(),
        name: None,
        tool_call_uid: None,
        content: Some(message.content.clone()),
        effect_disposition: hermes_core::message_effect_disposition(message),
        projected_orphan: false,
    }
}

fn session_projected_orphan_count(messages: &[Message]) -> Option<usize> {
    let recovery_messages = messages
        .iter()
        .map(recovery_message_from_message)
        .collect::<Vec<_>>();
    hermes_core::replay_recovery::project_store_read_batches(&recovery_messages)
        .ok()
        .map(|(projected, _)| {
            projected
                .iter()
                .filter(|message| hermes_core::replay_recovery::is_projected_orphan(message))
                .count()
        })
}

async fn run_sessions(
    cli: &Cli,
    command: &SessionsCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    run_sessions_loaded(cli, command, &environment, printer)
        .await
        .map_err(|err| redact_cli_error(err, &environment.secrets))
}

async fn run_sessions_loaded(
    cli: &Cli,
    command: &SessionsCommand,
    environment: &Environment,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let store = environment.store()?;
    match command {
        SessionsCommand::List { limit } => {
            let sessions = store.list_sessions((*limit).min(MAX_SESSION_EXPORT_MESSAGES), 0)?;
            if printer.json {
                let value = serializable_redacted(&sessions, &environment.secrets)?;
                printer.value(&json!({ "count": sessions.len(), "sessions": value }))
            } else if sessions.is_empty() {
                printer.line("No sessions found.")
            } else {
                for session in sessions {
                    printer.line(&format!(
                        "{}  {:<24} {} message(s)  {}",
                        scrub_cli_text(session.id.as_str(), &environment.secrets, true),
                        scrub_cli_text(&session.title, &environment.secrets, true),
                        session.message_count,
                        format_time(session.updated_at)
                    ))?;
                }
                Ok(())
            }
        }
        SessionsCommand::Search { query } => {
            let hits = store.search_sessions(query, 50)?;
            if printer.json {
                let value = serializable_redacted(&hits, &environment.secrets)?;
                printer.value(&json!({ "count": hits.len(), "hits": value }))
            } else if hits.is_empty() {
                printer.line("No matching session messages.")
            } else {
                for hit in hits {
                    printer.line(&format!(
                        "{}  {}  {}",
                        scrub_cli_text(hit.session_id.as_str(), &environment.secrets, true),
                        scrub_cli_text(&hit.session_title, &environment.secrets, true),
                        scrub_cli_text(&hit.snippet, &environment.secrets, true)
                    ))?;
                }
                Ok(())
            }
        }
        SessionsCommand::Show { id } => run_sessions_show(&store, id, environment, printer),
        SessionsCommand::Rename { id, title } => {
            let id = SessionId(id.clone());
            if !store.rename_session(&id, title)? {
                return Err(HermesError::NotFound(format!("session {id}")));
            }
            mutation_result(
                printer,
                "renamed",
                &scrub_cli_text(id.as_str(), &environment.secrets, true),
            )
        }
        SessionsCommand::Delete { id } => {
            let id = SessionId(id.clone());
            hermes_storage::saved_results::delete_session_projection_archives(
                &environment.home,
                &id,
            )?;
            if !store.delete_session(&id)? {
                return Err(HermesError::NotFound(format!("session {id}")));
            }
            mutation_result(
                printer,
                "deleted",
                &scrub_cli_text(id.as_str(), &environment.secrets, true),
            )
        }
        SessionsCommand::Fork { id, title } => {
            run_session_fork(&store, id, title.as_deref(), &environment.secrets, printer)
        }
        SessionsCommand::Export { id, format, output } => run_session_export(
            &store,
            id,
            *format,
            output.as_deref(),
            &environment.secrets,
            printer,
        ),
        SessionsCommand::Compress { id } => {
            let trimmed_id = validate_identifier(id, "session id")?;
            let session_id = SessionId(trimmed_id.to_owned());
            if store.get_session(&session_id)?.is_none() {
                let safe_id = scrub_cli_text(trimmed_id, &environment.secrets, true);
                return Err(HermesError::NotFound(format!("session {safe_id}")));
            }
            drop(store);
            let runtime = environment
                .build_agent_with_approval(cli, Arc::new(DenyAllApprovalHandler))
                .await?;
            run_session_compress(&runtime.agent, &session_id, &environment.secrets, printer).await
        }
        SessionsCommand::Backup { dest } => {
            validate_session_backup_dest(dest)?;
            store.backup_to(dest)?;
            mutation_result(
                printer,
                "backed_up",
                &scrub_cli_text(&dest.display().to_string(), &environment.secrets, true),
            )
        }
    }
}

fn run_sessions_show(
    store: &StateStore,
    id: &str,
    environment: &Environment,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let id = SessionId(id.to_owned());
    let session = require_session(store, &id)?;
    let page = store.load_messages_page_bounded(
        &id,
        None,
        0,
        MAX_SESSION_EXPORT_MESSAGES,
        MAX_SESSION_EXPORT_BYTES,
    )?;
    ensure_show_page_within_limits(&page)?;
    let messages = page.messages;
    let user_stopped = store.session_stop(&id)?.is_some();
    let safe_continuation = session_safe_continuation_payload(&messages, user_stopped);
    let projected_orphan_count = session_projected_orphan_count(&messages);
    let mut payload = json!({
        "session": session,
        "messages": messages,
        "safe_continuation": safe_continuation,
        "projected_orphan_count": projected_orphan_count,
    });
    if projected_orphan_count.is_none() {
        payload["replay_recovery_error"] = json!("replay recovery validation failed");
    }
    let value = serializable_redacted(&payload, &environment.secrets)?;
    if printer.json {
        printer.value(&value)
    } else {
        printer.line(&format!(
            "{} - {}",
            scrub_cli_text(id.as_str(), &environment.secrets, true),
            scrub_cli_text(&session.title, &environment.secrets, true)
        ))?;
        for message in messages {
            printer.line(&format!(
                "{:?}: {}",
                message.role,
                scrub_cli_text(&message.content, &environment.secrets, false)
            ))?;
        }
        Ok(())
    }
}

async fn run_session_compress(
    agent: &AIAgent,
    session_id: &SessionId,
    secrets: &SecretScope,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let (_cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
    let outcome = agent
        .compact_session(session_id, cancel_rx)
        .await
        .map_err(|err| redact_cli_error(err, secrets))?;
    render_compression_outcome(
        session_id.as_str(),
        outcome.compressed,
        outcome.before_messages,
        outcome.after_messages,
        secrets,
        printer,
    )
}

fn render_compression_outcome(
    session_id: &str,
    compressed: bool,
    before_messages: usize,
    after_messages: usize,
    secrets: &SecretScope,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let safe_id = scrub_cli_text(session_id, secrets, true);
    if printer.json {
        printer.value(&json!({
            "session_id": safe_id,
            "compressed": compressed,
            "before_messages": before_messages,
            "after_messages": after_messages,
        }))
    } else if compressed {
        printer.line(&format!(
            "Compacted session {safe_id}: {before_messages} -> {after_messages} messages."
        ))
    } else {
        printer.line(&format!(
            "Session {safe_id} did not require compaction ({before_messages} messages)."
        ))
    }
}

fn cmp_checkpoint(left: &CheckpointInfo, right: &CheckpointInfo) -> Ordering {
    left.turn
        .cmp(&right.turn)
        .then_with(|| left.created_at_epoch_secs.cmp(&right.created_at_epoch_secs))
        .then_with(|| left.id.cmp(&right.id))
}

/// Import chat sessions and transcripts from an upstream Python Hermes
/// `state.db` into the active profile's store.
///
/// The source database is opened strictly read-only (see
/// [`import_python_sessions`]); sessions already present in the store are
/// skipped, so re-running the command is idempotent.
fn handle_import_sessions(
    cli: &Cli,
    arguments: &ImportSessionsArguments,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let store = environment.store()?;
    let report = import_python_sessions(&arguments.from, &store)
        .map_err(|error| redact_cli_error(error, &environment.secrets))?;
    let target_db = environment.home.db_file();
    let source_db =
        redact_display_text(&arguments.from.display().to_string(), &environment.secrets);
    let target_db = redact_display_text(&target_db.display().to_string(), &environment.secrets);

    if printer.json {
        printer.value(&json!({
            "source_db": source_db,
            "target_db": target_db,
            "counts": {
                "imported_sessions": report.imported_sessions,
                "skipped_sessions": report.skipped_sessions,
                "imported_messages": report.imported_messages,
                "skipped_messages": report.skipped_messages,
            },
        }))
    } else {
        printer.line(&format!(
            "Imported {} session(s) with {} message(s); skipped {} existing session(s) \
             with {} message(s).",
            report.imported_sessions,
            report.imported_messages,
            report.skipped_sessions,
            report.skipped_messages
        ))?;
        printer.line(&format!("Source database: {source_db}"))?;
        printer.line(&format!("Target database: {target_db}"))
    }
}

async fn run_checkpoints(
    cli: &Cli,
    command: &CheckpointsCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    match command {
        CheckpointsCommand::List { session_id } => {
            let _ = validate_identifier(session_id, "session id")?;
        }
        CheckpointsCommand::Rollback {
            session_id,
            checkpoint_id,
        } => {
            let _ = validate_identifier(session_id, "session id")?;
            if let Some(raw_checkpoint) = checkpoint_id.as_deref() {
                let _ = validate_identifier(raw_checkpoint, "checkpoint id")?;
            }
        }
    }
    let environment = Environment::load(cli)?;
    let _config = environment.effective_config(cli)?;
    let manager = CheckpointManager::new(
        environment.home.root().to_path_buf(),
        DEFAULT_MAX_CHECKPOINTS,
    )
    .map_err(|err| redact_checkpoint_error(err, &environment.secrets))?;
    let workspace =
        canonical_workspace().map_err(|err| redact_checkpoint_error(err, &environment.secrets))?;
    match command {
        CheckpointsCommand::List { session_id } => {
            run_checkpoints_list(
                Some(&manager),
                &workspace,
                session_id,
                &environment.secrets,
                printer,
            )
            .await
        }
        CheckpointsCommand::Rollback {
            session_id,
            checkpoint_id,
        } => {
            run_checkpoints_rollback(
                Some(&manager),
                &workspace,
                session_id,
                checkpoint_id.as_deref(),
                &environment.secrets,
                printer,
            )
            .await
        }
    }
}

async fn run_checkpoints_list(
    checkpoints: Option<&CheckpointManager>,
    workspace: &Path,
    session_id: &str,
    secrets: &SecretScope,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let trimmed_session = validate_identifier(session_id, "session id")?;
    let Some(manager) = checkpoints else {
        return Err(HermesError::Validation(
            "checkpoints are not configured for this profile".to_owned(),
        ));
    };
    let mut entries = manager
        .list(workspace, trimmed_session)
        .await
        .map_err(|err| redact_checkpoint_error(err, secrets))?;
    entries.sort_by(cmp_checkpoint);
    let safe_session = scrub_cli_text(trimmed_session, secrets, true);
    let rows: Vec<Value> = entries
        .iter()
        .map(|entry| {
            json!({
                "id": scrub_cli_text(&entry.id, secrets, true),
                "turn": entry.turn,
                "created_at_epoch_secs": entry.created_at_epoch_secs,
                "summary": scrub_cli_text(&entry.summary, secrets, true),
            })
        })
        .collect();
    if printer.json {
        return printer.value(&json!({
            "session_id": safe_session,
            "checkpoints": rows,
            "count": rows.len(),
        }));
    }
    if entries.is_empty() {
        return printer.line(&format!("No checkpoints found for session {safe_session}."));
    }
    for entry in &entries {
        let safe_id = scrub_cli_text(&entry.id, secrets, true);
        let safe_summary = scrub_cli_text(&entry.summary, secrets, true);
        if safe_summary.is_empty() {
            printer.line(&format!(
                "{safe_id}  turn {}  {}",
                entry.turn, entry.created_at_epoch_secs
            ))?;
        } else {
            printer.line(&format!(
                "{safe_id}  turn {}  {}  {safe_summary}",
                entry.turn, entry.created_at_epoch_secs
            ))?;
        }
    }
    Ok(())
}

async fn run_checkpoints_rollback(
    checkpoints: Option<&CheckpointManager>,
    workspace: &Path,
    session_id: &str,
    checkpoint_id: Option<&str>,
    secrets: &SecretScope,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let trimmed_session = validate_identifier(session_id, "session id")?;
    let explicit_id = match checkpoint_id {
        Some(raw) => Some(validate_identifier(raw, "checkpoint id")?),
        None => None,
    };
    let Some(manager) = checkpoints else {
        return Err(HermesError::Validation(
            "checkpoints are not configured for this profile".to_owned(),
        ));
    };
    let safe_session = scrub_cli_text(trimmed_session, secrets, true);
    let target_id = if let Some(explicit) = explicit_id {
        explicit.to_owned()
    } else {
        let latest = manager
            .list(workspace, trimmed_session)
            .await
            .map_err(|err| redact_checkpoint_error(err, secrets))?
            .into_iter()
            .max_by(cmp_checkpoint);
        let Some(latest) = latest else {
            return Err(HermesError::NotFound(format!(
                "no checkpoints found for session {safe_session}"
            )));
        };
        latest.id
    };
    let restored = manager
        .rollback(workspace, trimmed_session, &target_id)
        .await
        .map_err(|err| redact_checkpoint_error(err, secrets))?;
    let safe_id = scrub_cli_text(&restored.id, secrets, true);
    if printer.json {
        printer.value(&json!({
            "session_id": safe_session,
            "checkpoint_id": safe_id,
            "turn": restored.turn,
            "restored": true,
        }))
    } else {
        printer.line(&format!(
            "Rolled back workspace to checkpoint {safe_id} (turn {}).",
            restored.turn
        ))
    }
}

fn run_hooks(cli: &Cli, printer: &mut Printer<'_>) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let _config = environment.effective_config(cli)?;
    // `src/app.rs::build_agent_inner` does not currently register custom tool
    // interceptors or attach a `PlanMode` gate, and `HermesConfig` defines no
    // hook entries; keep `hermes hooks` strictly read-only without building an
    // agent so it never spawns MCP servers or requires provider credentials.
    render_hooks_summary(0, false, false, printer)
}

fn render_hooks_summary(
    total: usize,
    has_plan: bool,
    plan_active: bool,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let custom = total.saturating_sub(usize::from(has_plan));
    let plan_gate = if !has_plan {
        "unconfigured"
    } else if plan_active {
        "enabled"
    } else {
        "disabled"
    };
    if printer.json {
        printer.value(&json!({
            "total_interceptors": total,
            "custom_interceptors": custom,
            "plan_gate": plan_gate,
        }))
    } else {
        printer.line(&format!(
            "Tool interceptors: {total} total ({custom} custom) | plan gate: {plan_gate}"
        ))
    }
}

fn run_session_fork(
    store: &StateStore,
    id: &str,
    title: Option<&str>,
    secrets: &SecretScope,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let source_id = id.trim();
    if source_id.is_empty() {
        return Err(HermesError::Validation(
            "session id must not be empty".to_owned(),
        ));
    }
    let validated_title = validate_fork_title(title)?;
    let forked =
        store.fork_session(&SessionId(source_id.to_owned()), validated_title.as_deref())?;
    let redacted_title = scrub_cli_text(&forked.title, secrets, true);
    if printer.json {
        printer.value(&json!({
            "id": forked.id,
            "title": redacted_title,
            "message_count": forked.message_count,
        }))
    } else {
        printer.line(&format!(
            "Forked session {} - {} ({} message(s))",
            scrub_cli_text(forked.id.as_str(), secrets, true),
            redacted_title,
            forked.message_count
        ))
    }
}

fn run_session_export(
    store: &StateStore,
    id: &str,
    format: SessionExportFormat,
    output: Option<&Path>,
    secrets: &SecretScope,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let trimmed_id = id.trim();
    if trimmed_id.is_empty() {
        return Err(HermesError::Validation(
            "session id must not be empty".to_owned(),
        ));
    }
    let session_id = SessionId(trimmed_id.to_owned());
    let session = require_session(store, &session_id)?;
    let page = store.load_messages_page_bounded(
        &session_id,
        None,
        0,
        MAX_SESSION_EXPORT_MESSAGES,
        MAX_SESSION_EXPORT_BYTES,
    )?;
    ensure_export_page_within_limits(&page)?;
    let rendered = render_session_export(&session, &page.messages, format, secrets)?;
    if rendered.len() > MAX_SESSION_EXPORT_BYTES.saturating_mul(2) {
        return Err(HermesError::Validation(
            "session transcript exceeds the export size limit".to_owned(),
        ));
    }
    if let Some(dest) = output {
        write_private_atomic(dest, rendered.as_bytes())?;
        let format_label = match format {
            SessionExportFormat::Json => "json",
            SessionExportFormat::Markdown => "markdown",
        };
        if printer.json {
            printer.value(&json!({
                "exported": true,
                "id": session_id,
                "format": format_label,
                "output": dest.display().to_string(),
                "message_count": page.messages.len(),
            }))
        } else {
            printer.line(&format!(
                "Exported session {} ({}, {} message(s)) to {}.",
                session_id,
                format_label,
                page.messages.len(),
                dest.display()
            ))
        }
    } else {
        printer.text(&rendered)
    }
}

fn redact_export_value(mut value: Value, secrets: &SecretScope) -> Value {
    redact_value(&mut value, secrets, None);
    {
        let mut stack = vec![&mut value];
        while let Some(current) = stack.pop() {
            match current {
                Value::String(text) => {
                    *text = scrub_cli_text(text, secrets, false);
                }
                Value::Array(items) => {
                    for item in items {
                        stack.push(item);
                    }
                }
                Value::Object(map) => {
                    let previous = std::mem::take(map);
                    let mut rebuilt = serde_json::Map::with_capacity(previous.len());
                    for (key, child) in previous {
                        rebuilt.insert(scrub_cli_text(&key, secrets, true), child);
                    }
                    *map = rebuilt;
                    for child in map.values_mut() {
                        stack.push(child);
                    }
                }
                Value::Null | Value::Bool(_) | Value::Number(_) => {}
            }
        }
    }
    redact_value(&mut value, secrets, None);
    value
}

fn render_session_export(
    session: &SessionMetadata,
    messages: &[Message],
    format: SessionExportFormat,
    secrets: &SecretScope,
) -> HermesResult<String> {
    match format {
        SessionExportFormat::Json => {
            let payload = json!({
                "session": {
                    "id": session.id,
                    "title": session.title,
                    "platform": session.platform,
                    "model": session.model,
                    "created_at": format_time(session.created_at),
                    "updated_at": format_time(session.updated_at),
                    "message_count": session.message_count,
                    "turn_started_at": visible_turn_started_at(
                        session.turn_started_at,
                        session.updated_at,
                        now_epoch_seconds(),
                    ),
                },
                "messages": messages,
            });
            let redacted = redact_export_value(payload, secrets);
            let mut rendered = serde_json::to_string_pretty(&redacted)?;
            rendered.push('\n');
            Ok(rendered)
        }
        SessionExportFormat::Markdown => {
            let title = scrub_cli_text(&session.title, secrets, true);
            let mut rendered = format!("# {title}\n\n");
            for message in messages {
                let role = match message.role {
                    Role::System => "system",
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::Tool => "tool",
                };
                let content = scrub_cli_text(&message.content, secrets, false);
                let _ = write!(rendered, "**{role}**\n\n{content}\n\n");
                for call in &message.tool_calls {
                    let name = scrub_cli_text(&call.name, secrets, true);
                    let redacted_args = redact_export_value(call.arguments.clone(), secrets);
                    let args_text = serde_json::to_string(&redacted_args)?;
                    let _ = write!(rendered, "_tool call: {name}_ `{args_text}`\n\n");
                }
            }
            Ok(rendered)
        }
    }
}

fn require_session(
    store: &StateStore,
    id: &SessionId,
) -> HermesResult<hermes_core::SessionMetadata> {
    store
        .get_session(id)?
        .ok_or_else(|| HermesError::NotFound(format!("session {id}")))
}

fn now_epoch_seconds() -> f64 {
    let now = OffsetDateTime::now_utc();
    time::Duration::seconds(now.unix_timestamp()).as_seconds_f64()
        + f64::from(now.nanosecond()) / 1_000_000_000.0
}

/// Approximate serialized footprint of one transcript message.
///
/// Mirrors the storage layer's `approx_message_bytes` estimator (content,
/// reasoning, tool calls, tool call ids, names, uids, display kinds, display
/// metadata, and image/audio payloads) so CLI-side transcript limits match the
/// SQL-level byte bounding.
fn approx_session_message_bytes(message: &Message) -> usize {
    let tool_bytes: usize = message
        .tool_calls
        .iter()
        .map(|call| {
            call.id
                .len()
                .saturating_add(call.name.len())
                .saturating_add(call.arguments.to_string().len())
        })
        .fold(0, usize::saturating_add);
    let image_bytes = message.images.iter().fold(0usize, |total, image| {
        total
            .saturating_add(image.media_type.len())
            .saturating_add(image.data_base64.len())
            .saturating_add(image.detail.as_ref().map_or(0, String::len))
    });
    let audio_bytes = message.audio.iter().fold(0usize, |total, audio| {
        total
            .saturating_add(audio.media_type.len())
            .saturating_add(audio.data_base64.len())
    });
    let display_metadata_bytes = message.display_metadata.as_ref().map_or(0, |metadata| {
        metadata.iter().fold(0usize, |total, (key, value)| {
            total
                .saturating_add(key.len())
                .saturating_add(serde_json::to_string(value).map_or(0, |json| json.len()))
        })
    });
    message
        .content
        .len()
        .saturating_add(message.reasoning.as_ref().map_or(0, String::len))
        .saturating_add(message.tool_call_id.as_ref().map_or(0, String::len))
        .saturating_add(message.name.as_ref().map_or(0, String::len))
        .saturating_add(message.uid.as_ref().map_or(0, String::len))
        .saturating_add(message.display_kind.as_ref().map_or(0, String::len))
        .saturating_add(display_metadata_bytes)
        .saturating_add(tool_bytes)
        .saturating_add(image_bytes)
        .saturating_add(audio_bytes)
}

/// Fail closed before rendering when a bounded page exceeds the export limits.
fn ensure_export_page_within_limits(page: &MessagePage) -> HermesResult<()> {
    ensure_session_page_within_limits(page, "export")
}

/// Fail closed when a bounded transcript page still exceeds either show limit.
fn ensure_show_page_within_limits(page: &MessagePage) -> HermesResult<()> {
    ensure_session_page_within_limits(page, "show")
}

/// Check the footprint and row count retained by the bounded transcript pager.
///
/// `load_messages_page_bounded` always retains a first row even when that row
/// alone exceeds the byte budget, so `has_more` alone cannot detect a single
/// oversized message; the returned footprint and row count are re-checked here.
fn ensure_session_page_within_limits(page: &MessagePage, operation: &str) -> HermesResult<()> {
    let transcript_bytes = page
        .messages
        .iter()
        .map(approx_session_message_bytes)
        .fold(0_usize, usize::saturating_add);
    if page.has_more
        || page.messages.len() > MAX_SESSION_EXPORT_MESSAGES
        || transcript_bytes > MAX_SESSION_EXPORT_BYTES
    {
        return Err(HermesError::Validation(format!(
            "session transcript exceeds the {operation} size limit"
        )));
    }
    Ok(())
}

async fn run_skills(
    cli: &Cli,
    command: &SkillsCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    if let SkillsCommand::Hub(hub_command) = command {
        return commands_extra::run_skills_hub(cli, hub_command, printer).await;
    }
    let environment = Environment::load(cli)?;
    run_skills_loaded(command, &environment, printer)
        .map_err(|err| redact_cli_error(err, &environment.secrets))
}

fn run_skills_loaded(
    command: &SkillsCommand,
    environment: &Environment,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let skills = environment.skills();
    match command {
        SkillsCommand::Configure => run_skills_configuration(environment, skills.as_ref(), printer),
        SkillsCommand::List => {
            let records = skills.filter_revoked(skills.discover()?);
            print_skill_records(printer, &records, &environment.secrets)
        }
        SkillsCommand::Search { query } => {
            let records = skills.search(query)?;
            print_skill_records(printer, &records, &environment.secrets)
        }
        SkillsCommand::Show { name } => {
            let Some((record, body)) = skills.get(name)? else {
                return Err(HermesError::NotFound(format!("skill '{name}'")));
            };
            if printer.json {
                let value = serializable_redacted(
                    &json!({ "skill": record, "body": body }),
                    &environment.secrets,
                )?;
                printer.value(&value)
            } else {
                printer.line(&format!(
                    "{} - {}",
                    scrub_cli_text(&record.name, &environment.secrets, true),
                    scrub_cli_text(&record.description, &environment.secrets, true)
                ))?;
                printer.text(&scrub_cli_text(&body, &environment.secrets, false))
            }
        }
        SkillsCommand::Create {
            name,
            description,
            body,
        } => {
            let frontmatter = SkillFrontmatter {
                name: name.clone(),
                description: description.clone(),
                ..SkillFrontmatter::default()
            };
            let record = skills.create(&frontmatter, body)?;
            let value = serializable_redacted(&record, &environment.secrets)?;
            if printer.json {
                printer.value(&json!({ "created": true, "skill": value }))
            } else {
                printer.line(&format!(
                    "Created skill {}.",
                    scrub_cli_text(&record.name, &environment.secrets, true)
                ))
            }
        }
        SkillsCommand::Remove { name } => {
            if !skills.remove(name)? {
                return Err(HermesError::NotFound(format!("skill '{name}'")));
            }
            mutation_result(
                printer,
                "removed",
                &scrub_cli_text(name, &environment.secrets, true),
            )
        }
        SkillsCommand::Hub(_) => Ok(()),
    }
}

fn print_skill_records(
    printer: &mut Printer<'_>,
    records: &[hermes_skills::SkillRecord],
    secrets: &SecretScope,
) -> HermesResult<()> {
    if printer.json {
        let value = serializable_redacted(records, secrets)?;
        return printer.value(&json!({ "count": records.len(), "skills": value }));
    }
    if records.is_empty() {
        return printer.line("No skills found.");
    }
    for record in records {
        printer.line(&format!(
            "{:<24} {:<12} {}",
            scrub_cli_text(&record.name, secrets, true),
            format!("{:?}", record.source),
            scrub_cli_text(&record.description, secrets, true)
        ))?;
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn run_skills_configuration(
    environment: &Environment,
    manager: &hermes_skills::SkillManager,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let mut gates = hermes_skills::EnvironmentGates::new();
    let catalog = manager.configuration_catalog(&mut gates, true)?;
    let notices: Vec<String> = catalog
        .revocation_notices()
        .into_iter()
        .map(|notice| scrub_cli_text(notice, &environment.secrets, false))
        .collect();
    let rows = catalog.picker_rows();
    if printer.json {
        let names: Vec<String> = rows
            .iter()
            .map(|entry| scrub_cli_text(&entry.load_name, &environment.secrets, true))
            .collect();
        let configurable = names.len();
        return printer.value(&json!({
            "skills": names,
            "notices": notices,
            "configurable": configurable,
        }));
    }
    for notice in &notices {
        printer.line(notice)?;
    }
    if rows.is_empty() {
        return if notices.is_empty() {
            printer.line("No skills installed.")
        } else {
            printer.line("No configurable skills installed.")
        };
    }
    let disabled: BTreeSet<String> = environment
        .config
        .upstream
        .get("skills")
        .and_then(|skills| skills.get("disabled"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    printer.line("Selection mode: 1 = individual skills, 2 = categories, empty = cancel")?;
    let mut input = String::new();
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    if reader.read_line(&mut input)? == 0 {
        return printer.line("No changes.");
    }
    let category_mode = match input.trim() {
        "1" => false,
        "2" => true,
        _ => return printer.line("No changes."),
    };
    let categories: BTreeMap<String, Vec<&hermes_skills::SkillConfigEntry>> = if category_mode {
        rows.iter().fold(BTreeMap::new(), |mut groups, entry| {
            let category = entry
                .record
                .category
                .clone()
                .unwrap_or_else(|| "uncategorized".to_owned());
            groups.entry(category).or_default().push(*entry);
            groups
        })
    } else {
        BTreeMap::new()
    };
    let labels: Vec<String> = if category_mode {
        categories.keys().cloned().collect()
    } else {
        rows.iter().map(|entry| entry.load_name.clone()).collect()
    };
    for (index, label) in labels.iter().enumerate() {
        let enabled = if category_mode {
            categories.get(label).is_some_and(|entries| {
                entries
                    .iter()
                    .any(|entry| !disabled.contains(&entry.load_name))
            })
        } else {
            !disabled.contains(label)
        };
        let description = if category_mode {
            categories.get(label).map_or_else(String::new, |entries| {
                format!(" ({} skills)", entries.len())
            })
        } else {
            rows.get(index).map_or_else(String::new, |entry| {
                let category = entry.record.category.as_deref().unwrap_or("uncategorized");
                format!("  ({category})  -  {}", entry.record.description)
            })
        };
        printer.line(&format!(
            " {} {index}: {label}{description}",
            if enabled { "[x]" } else { "[ ]" },
            index = index + 1,
            label = scrub_cli_text(label, &environment.secrets, true),
            description = scrub_cli_text(&description, &environment.secrets, true),
        ))?;
    }
    printer.line("Choose comma-separated numbers, 'all', 'none', or empty to cancel")?;
    input.clear();
    if reader.read_line(&mut input)? == 0 {
        return printer.line("No changes.");
    }
    let Some(indices) = parse_skill_picker_selection(&input, labels.len())? else {
        return printer.line("No changes.");
    };
    let selected: BTreeSet<String> = indices
        .into_iter()
        .flat_map(|index| {
            if category_mode {
                labels
                    .get(index)
                    .and_then(|label| categories.get(label))
                    .map_or_else(BTreeSet::new, |entries| {
                        entries
                            .iter()
                            .map(|entry| entry.load_name.clone())
                            .collect()
                    })
            } else {
                labels
                    .get(index)
                    .cloned()
                    .into_iter()
                    .collect::<BTreeSet<_>>()
            }
        })
        .collect();
    let new_disabled = catalog.merge_disabled_selection(&disabled, &selected);
    if new_disabled == disabled {
        return printer.line("No changes.");
    }
    let mut config = environment.config.clone();
    let skills = config
        .upstream
        .entry("skills".to_owned())
        .or_insert_with(|| json!({}));
    let object = skills
        .as_object_mut()
        .ok_or_else(|| HermesError::Config("skills configuration must be an object".to_owned()))?;
    let names: Vec<&str> = new_disabled.iter().map(String::as_str).collect();
    object.insert("disabled".to_owned(), json!(names));
    config.save_atomic(&environment.home.config_file())?;
    let (enabled, disabled_count) = catalog.selection_counts(&new_disabled);
    printer.line(&format!(
        "Saved: {enabled} enabled, {disabled_count} disabled."
    ))
}

fn parse_skill_picker_selection(
    input: &str,
    row_count: usize,
) -> HermesResult<Option<BTreeSet<usize>>> {
    let input = input.trim();
    if input.is_empty() || input.eq_ignore_ascii_case("cancel") || input == "c" {
        return Ok(None);
    }
    if input.eq_ignore_ascii_case("all") || input == "*" {
        return Ok(Some((0..row_count).collect()));
    }
    if input.eq_ignore_ascii_case("none") || input == "-" {
        return Ok(Some(BTreeSet::new()));
    }
    let mut selected = BTreeSet::new();
    for token in input.split([',', ' ']).filter(|token| !token.is_empty()) {
        let number = token
            .parse::<usize>()
            .map_err(|_| HermesError::Validation(format!("invalid skill picker row '{token}'")))?;
        let Some(index) = number.checked_sub(1).filter(|index| *index < row_count) else {
            return Err(HermesError::Validation(format!(
                "skill picker row {number} is outside 1..={row_count}"
            )));
        };
        selected.insert(index);
    }
    if selected.is_empty() {
        return Err(HermesError::Validation(
            "skill picker selection must name at least one row".to_owned(),
        ));
    }
    Ok(Some(selected))
}

fn run_memory(cli: &Cli, command: &MemoryCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    run_memory_loaded(command, &environment, printer)
        .map_err(|err| redact_cli_error(err, &environment.secrets))
}

fn run_memory_loaded(
    command: &MemoryCommand,
    environment: &Environment,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let store = environment.store()?;
    let memory_provider_notice =
        hermes_ecosystem::plugin_inventory_and_profile_env::memory_provider_state(
            &environment.home.config_file(),
            environment.home.root(),
        )
        .and_then(|provider| provider.notice());
    match command {
        MemoryCommand::List { scope } => {
            let entries = store.list_memory(scope.map(crate::MemoryScopeArgument::as_storage))?;
            print_memories(
                printer,
                &entries,
                &environment.secrets,
                memory_provider_notice.as_deref(),
            )
        }
        MemoryCommand::Search { query } => {
            let entries = store.search_memory(query, 50)?;
            print_memories(
                printer,
                &entries,
                &environment.secrets,
                memory_provider_notice.as_deref(),
            )
        }
        MemoryCommand::Set {
            scope,
            key,
            content,
        } => {
            let entry = store.upsert_memory(scope.as_storage(), key, content, &[])?;
            if printer.json {
                let value = serializable_redacted(&entry, &environment.secrets)?;
                printer.value(&json!({ "updated": true, "memory": value }))
            } else {
                printer.line(&format!(
                    "Saved {} memory '{}'.",
                    scope.as_storage().as_str(),
                    scrub_cli_text(key, &environment.secrets, true)
                ))
            }
        }
        MemoryCommand::Delete { scope, key } => {
            if !store.delete_memory(scope.as_storage(), key)? {
                return Err(HermesError::NotFound(format!(
                    "{} memory '{key}'",
                    scope.as_storage().as_str()
                )));
            }
            mutation_result(
                printer,
                "deleted",
                &scrub_cli_text(key, &environment.secrets, true),
            )
        }
    }
}

fn print_memories(
    printer: &mut Printer<'_>,
    entries: &[MemoryEntry],
    secrets: &SecretScope,
    memory_provider_notice: Option<&str>,
) -> HermesResult<()> {
    if printer.json {
        let value = serializable_redacted(entries, secrets)?;
        return printer.value(&json!({
            "count": entries.len(),
            "memories": value,
            "memory_provider_notice": memory_provider_notice,
        }));
    }
    if entries.is_empty() {
        printer.line("No memories found.")?;
    } else {
        for entry in entries {
            printer.line(&format!(
                "{}  {:<24} {}",
                entry.scope.as_str(),
                scrub_cli_text(&entry.key, secrets, true),
                scrub_cli_text(&entry.content, secrets, true)
            ))?;
        }
    }
    if let Some(notice) = memory_provider_notice {
        printer.line(notice)?;
    }
    Ok(())
}

fn run_cron_preview(expression: &str, count: u16, printer: &mut Printer<'_>) -> HermesResult<()> {
    let schedule = parse_schedule_input(expression)?;
    let expression = CronExpr::parse(&schedule)?;
    let occurrences =
        expression.preview_next(OffsetDateTime::now_utc(), usize::from(count).min(1_000));
    if printer.json {
        return printer.value(&json!({
            "schedule": schedule,
            "occurrences": occurrences.iter().map(|time| format_time(*time)).collect::<Vec<_>>(),
        }));
    }
    printer.line(&format!("Schedule: {schedule} (UTC)"))?;
    for occurrence in occurrences {
        printer.line(&format_time(occurrence))?;
    }
    Ok(())
}

async fn run_cron(cli: &Cli, command: &CronCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    run_cron_loaded(cli, command, &environment, printer)
        .await
        .map_err(|err| redact_cli_error(err, &environment.secrets))
}

async fn run_cron_loaded(
    cli: &Cli,
    command: &CronCommand,
    environment: &Environment,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    if let CronCommand::Preview { expression, count } = command {
        return run_cron_preview(expression, *count, printer);
    }

    let store = environment.store()?;
    let config = environment.effective_config(cli)?;
    let scheduler = CronScheduler::new(Arc::clone(&store), 4, MissedRunPolicy::RunOnce)?
        .with_secret_scope((*environment.secrets).clone())
        .with_cron_config(&config.cron);
    match command {
        CronCommand::Add { name, schedule } => {
            let prompt = cli.headless_prompt().ok_or_else(|| {
                HermesError::Validation("cron add requires --prompt <TEXT>".to_owned())
            })?;
            let normalized = parse_schedule_input(schedule)?;
            let job = scheduler.create_job(name, &normalized, prompt, "cli", None)?;
            let value = serializable_redacted(&job, &environment.secrets)?;
            if printer.json {
                printer.value(&json!({ "created": true, "job": value }))
            } else {
                printer.line(&format!(
                    "Created cron job {}: {}",
                    scrub_cli_text(&job.id, &environment.secrets, true),
                    scrub_cli_text(&job.name, &environment.secrets, true)
                ))
            }
        }
        CronCommand::List => {
            let jobs = scheduler.list_jobs()?;
            if printer.json {
                let value = serializable_redacted(&jobs, &environment.secrets)?;
                printer.value(&json!({ "count": jobs.len(), "jobs": value }))
            } else if jobs.is_empty() {
                printer.line("No cron jobs configured.")
            } else {
                for job in jobs {
                    printer.line(&format!(
                        "{}  {:<20} {:<20} {}",
                        scrub_cli_text(&job.id, &environment.secrets, true),
                        scrub_cli_text(&job.name, &environment.secrets, true),
                        scrub_cli_text(&job.schedule, &environment.secrets, true),
                        if job.enabled { "enabled" } else { "paused" }
                    ))?;
                }
                Ok(())
            }
        }
        CronCommand::Pause { id } => {
            let job = scheduler.set_enabled(id, false)?;
            let value = serializable_redacted(&job, &environment.secrets)?;
            if printer.json {
                printer.value(&value)
            } else {
                printer.line(&format!(
                    "Paused cron job {}.",
                    scrub_cli_text(id, &environment.secrets, true)
                ))
            }
        }
        CronCommand::Resume { id } => {
            let job = scheduler.set_enabled(id, true)?;
            let value = serializable_redacted(&job, &environment.secrets)?;
            if printer.json {
                printer.value(&value)
            } else {
                printer.line(&format!(
                    "Resumed cron job {}.",
                    scrub_cli_text(id, &environment.secrets, true)
                ))
            }
        }
        CronCommand::Delete { id } => {
            if !scheduler.delete_job(id)? {
                return Err(HermesError::NotFound(format!("cron job '{id}'")));
            }
            mutation_result(
                printer,
                "deleted",
                &scrub_cli_text(id, &environment.secrets, true),
            )
        }
        CronCommand::Run { id } => {
            let trimmed_id = id.trim();
            if trimmed_id.is_empty() {
                return Err(HermesError::Validation(
                    "cron job id must not be empty".to_owned(),
                ));
            }
            if store.get_cron_job(trimmed_id)?.is_none() {
                return Err(HermesError::NotFound(format!("cron job '{trimmed_id}'")));
            }
            drop(scheduler);
            drop(store);
            let (runtime, cron_agent) = environment
                .build_agent_with_cron(cli, Arc::new(DenyAllApprovalHandler))
                .await?;
            let executor: Arc<dyn JobExecutor> =
                Arc::new(AgentJobExecutor::new(&runtime, cron_agent));
            let run_scheduler =
                CronScheduler::new(Arc::clone(&runtime.store), 4, MissedRunPolicy::RunOnce)?
                    .with_secret_scope((*environment.secrets).clone())
                    .with_cron_config(&config.cron)
                    .with_delivery_queue(Arc::new(
                        DeliveryQueue::open(&environment.home.root().join("delivery-queue"))?
                            .with_secret_scope((*environment.secrets).clone()),
                    ))
                    .with_executor(executor);
            run_cron_job_now(&run_scheduler, trimmed_id, &environment.secrets, printer).await
        }
        CronCommand::Runs { id } => {
            if store.get_cron_job(id)?.is_none() {
                return Err(HermesError::NotFound(format!("cron job '{id}'")));
            }
            let runs = store.list_cron_runs(id, 50)?;
            if printer.json {
                let value = serializable_redacted(&runs, &environment.secrets)?;
                printer.value(&json!({ "count": runs.len(), "runs": value }))
            } else if runs.is_empty() {
                printer.line("No runs recorded for this job.")
            } else {
                for run in runs {
                    printer.line(&format!(
                        "{}  {:<10} {}  {}",
                        run.id,
                        scrub_cli_text(&run.status, &environment.secrets, true),
                        format_time(run.started_at),
                        scrub_cli_text(&run.summary, &environment.secrets, true)
                    ))?;
                }
                Ok(())
            }
        }
        CronCommand::Preview { .. } => Ok(()),
    }
}

async fn run_cron_job_now(
    scheduler: &CronScheduler,
    id: &str,
    secrets: &SecretScope,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let run = scheduler.run_now(id).await?;
    let summary = scrub_cli_text(&run.summary, secrets, false);
    if printer.json {
        let value = serializable_redacted(
            &json!({
                "id": run.id,
                "job_id": run.job_id,
                "status": run.status,
                "started_at": format_time(run.started_at),
                "finished_at": run.finished_at.map(format_time),
                "summary": summary,
            }),
            secrets,
        )?;
        printer.value(&value)
    } else {
        printer.line(&format!(
            "Ran cron job {} (run {}, status: {}): {}",
            scrub_cli_text(&run.job_id, secrets, true),
            run.id,
            scrub_cli_text(&run.status, secrets, true),
            scrub_cli_text(&run.summary, secrets, true),
        ))
    }
}

fn run_status(cli: &Cli, printer: &mut Printer<'_>) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    render_status(&environment, cli, printer)
        .map_err(|err| redact_cli_error(err, &environment.secrets))
}

fn render_status(
    environment: &Environment,
    cli: &Cli,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let config = environment.effective_config(cli)?;
    let store = environment.store()?;
    let session_count = store.count_sessions()?;
    let cron_jobs = store.list_cron_jobs()?;
    let cron_jobs_total = cron_jobs.len();
    let cron_jobs_enabled = cron_jobs.iter().filter(|job| job.enabled).count();
    let skills_count = environment.skills().discover()?.len();
    let profile = scrub_cli_text(environment.home.profile(), &environment.secrets, true);
    let provider = scrub_cli_text(&config.provider, &environment.secrets, true);
    let model = scrub_cli_text(&config.model, &environment.secrets, true);
    let version = env!("CARGO_PKG_VERSION");
    let memory_enabled = config.memory.enabled;
    if printer.json {
        return printer.value(&json!({
            "version": version,
            "profile": profile,
            "provider": provider,
            "model": model,
            "session_count": session_count,
            "cron_jobs_total": cron_jobs_total,
            "cron_jobs_enabled": cron_jobs_enabled,
            "skills_count": skills_count,
            "memory_enabled": memory_enabled,
        }));
    }
    printer.line(&format!("version: {version}"))?;
    printer.line(&format!("profile: {profile}"))?;
    printer.line(&format!("provider: {provider}"))?;
    printer.line(&format!("model: {model}"))?;
    printer.line(&format!("sessions: {session_count}"))?;
    printer.line(&format!(
        "cron jobs: {cron_jobs_total} ({cron_jobs_enabled} enabled)"
    ))?;
    printer.line(&format!("skills: {skills_count}"))?;
    printer.line(&format!(
        "memory: {}",
        if memory_enabled {
            "enabled"
        } else {
            "disabled"
        }
    ))
}

const fn is_bidi_char(character: char) -> bool {
    matches!(
        character,
        '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

fn scrub_cli_text(text: &str, secrets: &SecretScope, inline: bool) -> String {
    let initial = redact_display_text(text, secrets);
    let stripped: String = initial
        .chars()
        .filter(|character| {
            let allowed_control = !inline && matches!(character, '\n' | '\t');
            (!character.is_control() || allowed_control) && !is_bidi_char(*character)
        })
        .collect();
    redact_display_text(&stripped, secrets)
}

fn validate_identifier<'a>(raw: &'a str, label: &str) -> HermesResult<&'a str> {
    if raw
        .chars()
        .any(|character| character.is_control() || is_bidi_char(character))
    {
        return Err(HermesError::Validation(format!(
            "{label} must not contain control or bidi characters"
        )));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(format!(
            "{label} must not be empty"
        )));
    }
    Ok(trimmed)
}

fn validate_strict_identifier<'a>(raw: &'a str, label: &str) -> HermesResult<&'a str> {
    let trimmed = validate_identifier(raw, label)?;
    if trimmed.len() > MAX_CLI_IDENTIFIER_BYTES {
        return Err(HermesError::Validation(format!(
            "{label} must be at most {MAX_CLI_IDENTIFIER_BYTES} bytes"
        )));
    }
    if trimmed
        .chars()
        .any(|character| character.is_whitespace() || matches!(character, '/' | '\\'))
    {
        return Err(HermesError::Validation(format!(
            "{label} must not contain whitespace or path separators"
        )));
    }
    Ok(trimmed)
}

fn validate_cli_profile_name(raw: &str) -> HermesResult<String> {
    let trimmed = validate_strict_identifier(raw, "profile name")?;
    validate_profile_name(trimmed)
}

fn validate_active_profile_arg(cli: &Cli) -> HermesResult<String> {
    if cli
        .profile
        .chars()
        .any(|character| character.is_control() || is_bidi_char(character))
    {
        return Err(HermesError::Validation(
            "profile name must not contain control or bidi characters".to_owned(),
        ));
    }
    if cli.profile.trim().is_empty() {
        return Ok(DEFAULT_PROFILE.to_owned());
    }
    validate_cli_profile_name(&cli.profile)
}

fn validate_pairing_platform(raw: &str) -> HermesResult<String> {
    let trimmed = validate_strict_identifier(raw, "platform")?;
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(HermesError::Validation(
            "invalid platform: expected 1..=128 ASCII [A-Za-z0-9_-] characters".to_owned(),
        ));
    }
    Ok(trimmed.to_ascii_lowercase())
}

fn validate_pairing_sender(raw: &str) -> HermesResult<&str> {
    validate_strict_identifier(raw, "sender id")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DirProbe {
    Dir,
    Missing,
    Symlink,
    NotDir,
}

fn probe_dir_nofollow(path: &Path) -> HermesResult<DirProbe> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Ok(DirProbe::Symlink),
        Ok(meta) if meta.is_dir() => Ok(DirProbe::Dir),
        Ok(_) => Ok(DirProbe::NotDir),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(DirProbe::Missing),
        Err(error) => Err(HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("inspect directory: {}", error.kind()),
        ))),
    }
}

fn path_is_real_file(path: &Path) -> HermesResult<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) => Ok(!meta.file_type().is_symlink() && meta.is_file()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
        Err(error) => Err(HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("inspect file: {}", error.kind()),
        ))),
    }
}

fn reject_symlink_or_nonregular_file(path: &Path, label: &str) -> HermesResult<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            Err(HermesError::Security(format!("refusing symlink {label}")))
        }
        Ok(meta) if !meta.is_file() => Err(HermesError::Validation(format!(
            "{label} must be a regular file"
        ))),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("inspect {label}: {}", error.kind()),
        ))),
    }
}

fn run_profile(cli: &Cli, command: &ProfileCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    let active = validate_active_profile_arg(cli)?;
    match command {
        ProfileCommand::Current => {
            if printer.json {
                printer.value(&json!({ "profile": active }))
            } else {
                printer.line(&active)
            }
        }
        ProfileCommand::List => {
            let base_home = HermesHome::resolve(cli.home.as_deref(), Some(DEFAULT_PROFILE))
                .map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))?;
            run_profile_list(base_home.root(), &active, MAX_PROFILE_LIST_ENTRIES, printer)
        }
        ProfileCommand::Show { name } => {
            let target = match name.as_deref() {
                Some(raw) => validate_cli_profile_name(raw)?,
                None => active.clone(),
            };
            let base_home = HermesHome::resolve(cli.home.as_deref(), Some(DEFAULT_PROFILE))
                .map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))?;
            run_profile_show(&base_home, &active, &target, printer)
        }
        ProfileCommand::Describe {
            name,
            text,
            auto,
            overwrite,
            all,
        } => {
            let base_home = HermesHome::resolve(cli.home.as_deref(), Some(DEFAULT_PROFILE))
                .map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))?;
            run_profile_describe_with_auto(
                &base_home,
                name.as_deref(),
                text.as_deref(),
                *auto,
                *overwrite,
                *all,
                printer,
                describe_profile_locally,
            )
        }
    }
}

fn run_profile_describe_with_auto<F>(
    base_home: &HermesHome,
    name: Option<&str>,
    text: Option<&str>,
    auto: bool,
    overwrite: bool,
    all: bool,
    printer: &mut Printer<'_>,
    mut describe: F,
) -> HermesResult<()>
where
    F: FnMut(&HermesHome) -> HermesResult<String>,
{
    if all && !auto {
        return Err(HermesError::Validation(
            "profile describe: --all requires --auto".to_owned(),
        ));
    }
    if all && (text.is_some() || name.is_some()) {
        return Err(HermesError::Validation(
            "profile describe: --all is mutually exclusive with a profile name / --text".to_owned(),
        ));
    }
    if !all && name.is_none() {
        return Err(HermesError::Validation(
            "profile describe: profile name is required (or --all --auto)".to_owned(),
        ));
    }
    if text.is_some() && auto {
        return Err(HermesError::Validation(
            "profile describe: --text is mutually exclusive with --auto".to_owned(),
        ));
    }
    if auto {
        let change = if all {
            let wrote_description = describe_all_profiles(base_home, overwrite, &mut describe)?;
            wrote_description.then_some(hermes_core::ProfileDescriptionChange::Updated)
        } else {
            let name = name.ok_or_else(|| {
                HermesError::Validation("profile describe: profile name is required".to_owned())
            })?;
            let target = resolve_profile_describe_target(base_home, name)?;
            write_generated_profile_description(&target, overwrite, &mut describe)?
        };
        return render_profile_description_change(name, change, printer);
    }
    let name = name.ok_or_else(|| {
        HermesError::Validation("profile describe: profile name is required".to_owned())
    })?;
    let target = resolve_profile_describe_target(base_home, name)?;
    if let Some(text) = text {
        let change = hermes_core::write_profile_description(target.root(), text)?;
        return render_profile_description_change(Some(name), Some(change), printer);
    }
    let description = hermes_core::read_profile_description(target.root())?;
    if printer.json {
        printer.value(&json!({"profile": name, "description": description}))
    } else {
        printer.text(&description)
    }
}

fn describe_all_profiles<F>(
    base_home: &HermesHome,
    overwrite: bool,
    describe: &mut F,
) -> HermesResult<bool>
where
    F: FnMut(&HermesHome) -> HermesResult<String>,
{
    let mut targets = vec![resolve_profile_describe_target(base_home, DEFAULT_PROFILE)?];
    targets.extend(
        hermes_core::scan_profile_homes(base_home.root())?
            .homes
            .iter()
            .map(|home| resolve_profile_describe_target(base_home, home.name()))
            .collect::<HermesResult<Vec<_>>>()?,
    );

    let mut wrote_description = false;
    for target in &targets {
        wrote_description |=
            write_generated_profile_description(target, overwrite, describe)?.is_some();
    }
    Ok(wrote_description)
}

fn write_generated_profile_description<F>(
    target: &HermesHome,
    overwrite: bool,
    describe: &mut F,
) -> HermesResult<Option<hermes_core::ProfileDescriptionChange>>
where
    F: FnMut(&HermesHome) -> HermesResult<String>,
{
    if !overwrite && !hermes_core::read_profile_description(target.root())?.is_empty() {
        return Ok(None);
    }
    let description = describe(target)?;
    hermes_core::write_profile_description(target.root(), &description).map(Some)
}

fn describe_profile_locally(target: &HermesHome) -> HermesResult<String> {
    let config = HermesConfig::load(&target.config_file())?;
    let context = hermes_core::load_startup_context(target, target.root(), 4_096)?;
    let mut description = format!(
        "{} profile using {}/{}",
        target.profile(),
        config.provider,
        config.model
    );
    if let Some(summary) = context.soul.as_deref().and_then(profile_soul_summary) {
        let _ = write!(description, ". Persona: {summary}");
    }
    if !description.ends_with('.') {
        description.push('.');
    }
    Ok(description)
}

fn profile_soul_summary(soul: &str) -> Option<String> {
    soul.lines()
        .map(|line| line.trim().trim_start_matches('#').trim())
        .find(|line| !line.is_empty())
        .map(|summary| summary.chars().take(240).collect())
}

fn resolve_profile_describe_target(base_home: &HermesHome, name: &str) -> HermesResult<HermesHome> {
    let name = validate_cli_profile_name(name)?;
    if name == DEFAULT_PROFILE {
        return match probe_dir_nofollow(base_home.root())? {
            DirProbe::Dir => Ok(base_home.clone()),
            DirProbe::Symlink => Err(HermesError::Security(
                "refusing symlink profile directory".to_owned(),
            )),
            DirProbe::Missing | DirProbe::NotDir => Err(HermesError::NotFound(
                "profile describe: profile not found".to_owned(),
            )),
        };
    }

    let profiles_dir = base_home.root().join("profiles");
    let dir_probe = match probe_dir_nofollow(base_home.root())? {
        DirProbe::Dir => match probe_dir_nofollow(&profiles_dir)? {
            DirProbe::Dir => probe_dir_nofollow(&profiles_dir.join(&name))?,
            DirProbe::Missing | DirProbe::NotDir => DirProbe::Missing,
            DirProbe::Symlink => DirProbe::Symlink,
        },
        DirProbe::Symlink => DirProbe::Symlink,
        DirProbe::Missing | DirProbe::NotDir => DirProbe::Missing,
    };
    match dir_probe {
        DirProbe::Dir => Ok(HermesHome::new(profiles_dir.join(&name), name)?),
        DirProbe::Symlink => Err(HermesError::Security(
            "refusing symlink profile directory".to_owned(),
        )),
        DirProbe::Missing | DirProbe::NotDir => Err(HermesError::NotFound(
            "profile describe: profile not found".to_owned(),
        )),
    }
}

fn render_profile_description_change(
    name: Option<&str>,
    change: Option<hermes_core::ProfileDescriptionChange>,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    use hermes_core::ProfileDescriptionChange;

    let cleared = change == Some(ProfileDescriptionChange::Cleared);
    let skipped = change.is_none();
    if printer.json {
        return printer.value(&json!({
            "profile": name,
            "cleared": cleared,
            "skipped": skipped,
        }));
    }
    match (name, change) {
        (Some(name), Some(ProfileDescriptionChange::Cleared)) => {
            printer.line(&format!("Cleared the description for '{name}'."))
        }
        (Some(name), Some(ProfileDescriptionChange::Updated)) => {
            printer.line(&format!("Description updated for '{name}'."))
        }
        (Some(name), None) => printer.line(&format!("Kept the existing description for '{name}'.")),
        (None, Some(ProfileDescriptionChange::Cleared)) => {
            printer.line("Cleared the profile descriptions.")
        }
        (None, Some(ProfileDescriptionChange::Updated)) => {
            printer.line("Updated the profile descriptions.")
        }
        (None, None) => printer.line("Kept existing profile descriptions."),
    }
}

fn insert_bounded_name(
    names: &mut BTreeSet<String>,
    candidate: String,
    limit: usize,
    truncated: &mut bool,
) {
    if names.contains(&candidate) {
        return;
    }
    if names.len() < limit {
        names.insert(candidate);
        return;
    }
    *truncated = true;
    if names.last().is_some_and(|largest| candidate < *largest) {
        let _ = names.pop_last();
        names.insert(candidate);
    }
}

fn run_profile_list(
    base_dir: &Path,
    active: &str,
    limit: usize,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let base_is_dir = match probe_dir_nofollow(base_dir)? {
        DirProbe::Dir => true,
        DirProbe::Missing => false,
        DirProbe::Symlink => {
            return Err(HermesError::Security(
                "refusing symlink profile directory".to_owned(),
            ));
        }
        DirProbe::NotDir => {
            return Err(HermesError::Validation(
                "profile root must be a directory".to_owned(),
            ));
        }
    };
    let mut names = BTreeSet::new();
    let mut truncated = false;
    if active == DEFAULT_PROFILE || base_is_dir {
        insert_bounded_name(
            &mut names,
            DEFAULT_PROFILE.to_owned(),
            limit,
            &mut truncated,
        );
    }
    if base_is_dir {
        let profiles_dir = base_dir.join("profiles");
        let profiles_is_dir = match probe_dir_nofollow(&profiles_dir)? {
            DirProbe::Dir => true,
            DirProbe::Missing | DirProbe::NotDir => false,
            DirProbe::Symlink => {
                return Err(HermesError::Security(
                    "refusing symlink profiles directory".to_owned(),
                ));
            }
        };
        if profiles_is_dir {
            let reader = fs::read_dir(&profiles_dir).map_err(|error| {
                HermesError::Io(std::io::Error::new(
                    error.kind(),
                    format!("read profiles directory: {}", error.kind()),
                ))
            })?;
            for (scanned, entry) in reader.enumerate() {
                if scanned >= MAX_PROFILE_SCAN_ENTRIES {
                    truncated = true;
                    break;
                }
                let Ok(entry) = entry else {
                    continue;
                };
                let raw_name = entry.file_name();
                let Some(name_str) = raw_name.to_str() else {
                    continue;
                };
                if validate_profile_name(name_str).is_err() {
                    continue;
                }
                if probe_dir_nofollow(&entry.path())? != DirProbe::Dir {
                    continue;
                }
                insert_bounded_name(&mut names, name_str.to_owned(), limit, &mut truncated);
            }
        }
    }
    if printer.json {
        let rows: Vec<Value> = names
            .iter()
            .map(|name| json!({ "name": name, "active": name == active }))
            .collect();
        return printer.value(&json!({
            "active": active,
            "count": rows.len(),
            "truncated": truncated,
            "profiles": rows,
        }));
    }
    if names.is_empty() {
        return printer.line("No profiles found.");
    }
    for name in &names {
        if name == active {
            printer.line(&format!("* {name} (active)"))?;
        } else {
            printer.line(&format!("  {name}"))?;
        }
    }
    if truncated {
        printer.line(&format!("Output truncated at {limit} profile(s)."))?;
    }
    Ok(())
}

fn run_profile_show(
    base_home: &HermesHome,
    active: &str,
    target: &str,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let base_root = base_home.root();
    let (target_home, dir_exists) = if target == DEFAULT_PROFILE {
        let exists = match probe_dir_nofollow(base_root)? {
            DirProbe::Dir => true,
            DirProbe::Missing => false,
            DirProbe::Symlink => {
                return Err(HermesError::Security(
                    "refusing symlink profile directory".to_owned(),
                ));
            }
            DirProbe::NotDir => {
                return Err(HermesError::Validation(
                    "profile root must be a directory".to_owned(),
                ));
            }
        };
        (base_home.clone(), exists)
    } else {
        let profiles_dir = base_root.join("profiles");
        let dir_probe = match probe_dir_nofollow(base_root)? {
            DirProbe::Dir => match probe_dir_nofollow(&profiles_dir)? {
                DirProbe::Dir => probe_dir_nofollow(&profiles_dir.join(target))?,
                DirProbe::Missing | DirProbe::NotDir => DirProbe::Missing,
                DirProbe::Symlink => DirProbe::Symlink,
            },
            DirProbe::Symlink => DirProbe::Symlink,
            DirProbe::Missing | DirProbe::NotDir => DirProbe::Missing,
        };
        match dir_probe {
            DirProbe::Dir => (HermesHome::new(profiles_dir.join(target), target)?, true),
            DirProbe::Symlink => {
                return Err(HermesError::Security(
                    "refusing symlink profile directory".to_owned(),
                ));
            }
            DirProbe::Missing | DirProbe::NotDir => {
                return Err(HermesError::NotFound("profile not found".to_owned()));
            }
        }
    };
    let (config_exists, db_exists) = if dir_exists {
        (
            path_is_real_file(&target_home.config_file())?,
            path_is_real_file(&target_home.db_file())?,
        )
    } else {
        (false, false)
    };
    let is_active = target == active;
    if printer.json {
        return printer.value(&json!({
            "name": target,
            "active": is_active,
            "directory_exists": dir_exists,
            "config_exists": config_exists,
            "db_exists": db_exists,
        }));
    }
    printer.line(&format!("profile: {target}"))?;
    printer.line(&format!("active: {is_active}"))?;
    printer.line(&format!("directory_exists: {dir_exists}"))?;
    printer.line(&format!("config_exists: {config_exists}"))?;
    printer.line(&format!("db_exists: {db_exists}"))
}

fn run_pairing(cli: &Cli, command: &PairingCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    let _active = validate_active_profile_arg(cli)?;
    match command {
        PairingCommand::List { platform } => {
            let filter = platform
                .as_deref()
                .map(validate_pairing_platform)
                .transpose()?;
            let environment = Environment::load(cli)
                .map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))?;
            let config = environment
                .effective_config(cli)
                .map_err(|err| redact_cli_error(err, &environment.secrets))?;
            run_pairing_list(
                &config,
                &environment.secrets,
                filter.as_deref(),
                MAX_PAIRING_LIST_ENTRIES,
                printer,
            )
        }
        PairingCommand::Revoke {
            platform,
            sender_id,
        } => {
            let platform = validate_pairing_platform(platform)?;
            let sender_id = validate_pairing_sender(sender_id)?;
            let environment = Environment::load(cli)
                .map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))?;
            run_pairing_revoke(&environment, &platform, sender_id, printer)
        }
    }
}

fn run_pairing_list(
    config: &HermesConfig,
    secrets: &SecretScope,
    platform_filter: Option<&str>,
    limit: usize,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let mut unique: BTreeSet<(String, String)> = BTreeSet::new();
    let mut ignored_bare_count: usize = 0;
    for raw in &config.gateway.allow_from {
        if let Some((platform, sender)) = raw.split_once(':')
            && !platform.is_empty()
            && !sender.is_empty()
        {
            let normalized_platform = platform.to_ascii_lowercase();
            if platform_filter.is_some_and(|want| want != normalized_platform) {
                continue;
            }
            unique.insert((normalized_platform, sender.to_owned()));
        } else {
            ignored_bare_count = ignored_bare_count.saturating_add(1);
        }
    }
    let total_count = unique.len();
    let truncated = total_count > limit;
    let visible: Vec<(String, String)> = unique
        .into_iter()
        .take(limit)
        .map(|(platform, sender)| {
            (
                scrub_cli_text(&platform, secrets, true),
                scrub_cli_text(&sender, secrets, true),
            )
        })
        .collect();
    let pairing_secret_configured = secrets.get("HERMES_PAIRING_SECRET").is_some();
    let allow_admin_from_count = config.gateway.allow_admin_from.len();
    let safe_filter = platform_filter.map(|filter| scrub_cli_text(filter, secrets, true));
    if printer.json {
        let rows: Vec<Value> = visible
            .iter()
            .map(|(platform, sender)| json!({ "platform": platform, "sender_id": sender }))
            .collect();
        return printer.value(&json!({
            "source": "gateway.allow_from",
            "platform_filter": safe_filter,
            "count": rows.len(),
            "total_count": total_count,
            "truncated": truncated,
            "ignored_bare_count": ignored_bare_count,
            "allow_admin_from_count": allow_admin_from_count,
            "pairing_secret_configured": pairing_secret_configured,
            "pending_codes_ephemeral": true,
            "pending_count": 0,
            "entries": rows,
        }));
    }
    if visible.is_empty() {
        if let Some(filter) = safe_filter {
            printer.line(&format!(
                "No allowlisted paired senders configured for platform {filter}."
            ))?;
        } else {
            printer.line("No allowlisted paired senders configured.")?;
        }
    } else {
        for (platform, sender) in &visible {
            printer.line(&format!("{platform}:{sender}"))?;
        }
    }
    if truncated {
        printer.line(&format!(
            "Output truncated at {limit} of {total_count} entries."
        ))?;
    }
    printer.line(&format!(
        "Admin entries: {allow_admin_from_count} | pairing secret configured: {pairing_secret_configured} | ignored bare entries: {ignored_bare_count}"
    ))?;
    printer.line(
        "Note: pending PairingGate codes and runtime-paired sessions are ephemeral in-memory in `hermes gateway serve` and are not persisted.",
    )
}

fn run_pairing_revoke(
    environment: &Environment,
    platform: &str,
    sender_id: &str,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let mut config = environment.config.clone();
    let before = config.gateway.allow_from.len();
    config.gateway.allow_from.retain(|entry| {
        let Some((entry_platform, entry_sender)) = entry.split_once(':') else {
            return true;
        };
        !(entry_platform.eq_ignore_ascii_case(platform) && entry_sender == sender_id)
    });
    let removed = before.saturating_sub(config.gateway.allow_from.len());
    if removed == 0 {
        return Err(HermesError::NotFound(
            "allowlisted sender not found".to_owned(),
        ));
    }
    reject_symlink_or_nonregular_file(&environment.home.config_file(), "config file")?;
    environment
        .save_config(&config)
        .map_err(|err| redact_cli_error(err, &environment.secrets))?;
    let safe_platform = scrub_cli_text(platform, &environment.secrets, true);
    let safe_sender = scrub_cli_text(sender_id, &environment.secrets, true);
    if printer.json {
        printer.value(&json!({
            "revoked": true,
            "platform": safe_platform,
            "sender_id": safe_sender,
            "removed_count": removed,
            "note": "Removed from durable gateway.allow_from; any active in-memory PairingGate session clears on gateway restart.",
        }))
    } else {
        printer.line(&format!(
            "Revoked allowlisted sender {safe_platform}:{safe_sender} (removed {removed})."
        ))?;
        printer.line(
            "Note: active in-memory PairingGate sessions in a running gateway clear on restart.",
        )
    }
}

fn scrub_error_text(text: &str, secrets: &SecretScope) -> String {
    scrub_cli_text(text, secrets, true)
        .chars()
        .take(MAX_CLI_ERROR_CHARS)
        .collect()
}

/// Billing or quota wording that maps to a billing-layer error surface.
const BILLING_ERROR_MARKERS: &[&str] = &[
    "billing",
    "insufficient_quota",
    "insufficient credits",
    "insufficient balance",
    "credit balance",
    "credits exhausted",
    "payment required",
    "billing hard limit",
    "hard billing limit",
    "exceeded your current quota",
    "out of funds",
    "insufficient funds",
    "balance_depleted",
    "budget limit exceeded",
];

/// Provider throttling wording that maps to a retryable rate-limit surface.
const RATE_LIMIT_ERROR_MARKERS: &[&str] = &[
    "rate limit",
    "rate_limit",
    "rate limited",
    "rate-limited",
    "too many requests",
    "throttl",
    "slow down",
];

/// Provider overload wording that maps to the retryable overloaded surface.
const OVERLOADED_ERROR_MARKERS: &[&str] = &[
    "overloaded",
    "over capacity",
    "at capacity",
    "temporarily unavailable",
];

/// Authentication wording for provider errors that do not carry an HTTP status.
const AUTH_ERROR_MARKERS: &[&str] = &[
    "unauthorized",
    "authentication",
    "invalid api key",
    "incorrect api key",
    "api key",
    "api_key",
    "credential",
    "relogin",
    "re-login",
    "token revoked",
    "token_expired",
    "forbidden",
    "permission denied",
];

/// Provider selection wording that maps to an invalid-provider surface.
const INVALID_PROVIDER_ERROR_MARKERS: &[&str] = &[
    "unsupported llm provider",
    "unknown provider",
    "invalid provider",
    "no provider configured",
    "no_provider_configured",
];

/// Per-invocation route facts captured while running a chat turn and used to
/// present failures without misattributing the provider.
#[derive(Debug, Default)]
struct ChatErrorContext {
    /// Model reported by the constructed agent, when an agent was built.
    model: Option<String>,
    /// Whether the effective configuration includes a fallback chain.
    fallbacks_configured: bool,
}

/// Present a chat/headless failure, attaching a classified error surface when applicable.
///
/// `tools_may_have_run` suppresses retryable guidance once any tool call may
/// have produced side effects in the failed turn.
fn present_chat_error(
    error: HermesError,
    cli: &Cli,
    environment: &Environment,
    context: &ChatErrorContext,
    tools_may_have_run: bool,
) -> HermesError {
    let is_config = matches!(&error, HermesError::Config(_));
    let redacted = redact_cli_error(error, &environment.secrets);
    let (provider, model) = effective_error_route(cli, &environment.config, context, &redacted);
    let Some(surface) = chat_error_surface(
        &redacted,
        &provider,
        &model,
        &environment.secrets,
        tools_may_have_run,
    ) else {
        return redacted;
    };
    let cause = match &redacted {
        HermesError::Provider(message) | HermesError::Config(message) => message.as_str(),
        _ => "",
    };
    let diagnostic = render_chat_error_surface(&surface, cause, &environment.secrets);
    if is_config {
        HermesError::Config(diagnostic)
    } else {
        HermesError::Provider(diagnostic)
    }
}

/// Resolve the provider and model that produced the failure.
///
/// A configured fallback chain can serve a request after the primary fails or
/// cools down, and `FallbackProvider` returns the failing route's own error
/// without naming the route. Any runtime provider failure in a chain is
/// therefore ambiguous: fail closed to an empty route so generic guidance
/// replaces a hint that could name the wrong provider's API-key variable.
fn effective_error_route(
    cli: &Cli,
    config: &HermesConfig,
    context: &ChatErrorContext,
    error: &HermesError,
) -> (String, String) {
    let provider = cli
        .provider
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(config.provider.as_str())
        .to_owned();
    let configured_model = cli
        .model
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(config.model.as_str());
    let model = context
        .model
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(configured_model)
        .to_owned();
    let fallbacks_configured = context.fallbacks_configured || !config.fallbacks.is_empty();
    if fallbacks_configured
        && error_may_have_come_from_fallback(error, &provider, &model, &config.fallbacks)
    {
        return (String::new(), String::new());
    }
    (provider, model)
}

/// Whether an error can have originated on a configured fallback route.
///
/// `FallbackProvider` returns the failing route's own error without naming the
/// route, so any provider failure in a configured chain is ambiguous.
/// Configuration failures can also name a fallback provider or model without a
/// `fallback` prefix; naming anything other than the primary route likewise
/// makes attribution ambiguous.
fn error_may_have_come_from_fallback(
    error: &HermesError,
    primary_provider: &str,
    primary_model: &str,
    fallbacks: &[hermes_core::config::FallbackProviderConfig],
) -> bool {
    let message = match error {
        HermesError::Provider(_) => return true,
        HermesError::Config(message) => message,
        _ => return false,
    };
    let lowered = message.to_ascii_lowercase();
    if lowered.contains("fallback") {
        return true;
    }
    let primary_provider = primary_provider.trim();
    if named_provider_slug(&lowered)
        .is_some_and(|provider| !provider.eq_ignore_ascii_case(primary_provider))
    {
        return true;
    }
    if fallbacks.iter().any(|fallback| {
        let provider = fallback.provider.trim();
        !provider.is_empty()
            && !provider.eq_ignore_ascii_case(primary_provider)
            && lowered.contains(&provider.to_ascii_lowercase())
    }) {
        return true;
    }
    let primary_model = primary_model.trim().to_ascii_lowercase();
    fallbacks.iter().any(|fallback| {
        fallback
            .model
            .as_deref()
            .map(str::trim)
            .filter(|model| !model.is_empty())
            .map(str::to_ascii_lowercase)
            .is_some_and(|model| model != primary_model && lowered.contains(&model))
    })
}

/// Extract the first quoted provider slug named as `provider '<slug>'` or
/// `provider "<slug>"` in a lowercased error message.
fn named_provider_slug(lowered: &str) -> Option<&str> {
    ["provider '", "provider \""]
        .into_iter()
        .find_map(|marker| {
            let quote = marker.chars().last()?;
            let index = lowered.find(marker)?;
            let rest = lowered.get(index + marker.len()..)?;
            let end = rest.find(quote)?;
            let slug = rest[..end].trim();
            (!slug.is_empty()).then_some(slug)
        })
}

/// Classify a provider or provider-configuration error through `hermes_agent::error_surface`.
fn chat_error_surface(
    error: &HermesError,
    provider: &str,
    model: &str,
    secrets: &SecretScope,
    tools_may_have_run: bool,
) -> Option<Value> {
    let (raw_message, is_config) = match error {
        HermesError::Provider(message) => (message.as_str(), false),
        HermesError::Config(message) => (message.as_str(), true),
        _ => return None,
    };
    let message = scrub_error_text(raw_message, secrets);
    let lowered = message.to_ascii_lowercase();
    let status = hermes_agent::http_status_hint(&message).filter(|code| (100..=599).contains(code));
    let provider = scrub_error_text(provider, secrets);
    let model = scrub_error_text(model, secrets);

    if is_billing_message(&lowered) || status == Some(402) {
        let result = json!({
            "failure_reason": "billing",
            "error": message,
            "tools_may_have_run": tools_may_have_run,
        });
        return build_error_surface_from_result(&result, &provider, &model);
    }
    if matches!(status, Some(503 | 529)) || is_overloaded_message(&lowered) {
        let result = json!({
            "failure_reason": "overloaded",
            "error": message,
            "tools_may_have_run": tools_may_have_run,
        });
        return build_error_surface_from_result(&result, &provider, &model);
    }
    if status == Some(429) || is_rate_limit_message(&lowered) {
        let result = json!({
            "failure_reason": "rate_limit",
            "error": message,
            "tools_may_have_run": tools_may_have_run,
        });
        return build_error_surface_from_result(&result, &provider, &model);
    }
    if matches!(status, Some(401 | 403))
        || is_auth_message(&lowered)
        || (is_config && is_config_credential_message(&lowered))
    {
        let input = AuthErrorInput {
            code: "auth_permanent".to_owned(),
            provider: provider.clone(),
            message: String::new(),
            retryable: Some(false),
            relogin_required: false,
            status_code: status,
            retry_after: None,
        };
        return Some(build_auth_error_surface(&input, &provider, &model, None));
    }
    if is_invalid_provider_message(&lowered) || (is_config && is_config_provider_message(&lowered))
    {
        let input = AuthErrorInput {
            code: "invalid_provider".to_owned(),
            provider: provider.clone(),
            message,
            retryable: Some(false),
            relogin_required: false,
            status_code: status,
            retry_after: None,
        };
        return Some(build_auth_error_surface(&input, &provider, &model, None));
    }
    None
}

fn contains_any_error_marker(lowered: &str, markers: &[&str]) -> bool {
    markers.iter().any(|marker| lowered.contains(marker))
}

fn is_billing_message(lowered: &str) -> bool {
    contains_any_error_marker(lowered, BILLING_ERROR_MARKERS)
}

fn is_rate_limit_message(lowered: &str) -> bool {
    contains_any_error_marker(lowered, RATE_LIMIT_ERROR_MARKERS)
}

fn is_overloaded_message(lowered: &str) -> bool {
    contains_any_error_marker(lowered, OVERLOADED_ERROR_MARKERS)
}

fn is_auth_message(lowered: &str) -> bool {
    contains_any_error_marker(lowered, AUTH_ERROR_MARKERS)
}

fn is_invalid_provider_message(lowered: &str) -> bool {
    contains_any_error_marker(lowered, INVALID_PROVIDER_ERROR_MARKERS)
}

fn is_config_credential_message(lowered: &str) -> bool {
    contains_any_error_marker(
        lowered,
        &[
            "secret",
            "credential",
            "api_key",
            "api key",
            "authentication",
            "login",
        ],
    )
}

fn is_config_provider_message(lowered: &str) -> bool {
    contains_any_error_marker(
        lowered,
        &[
            "base_url",
            "base url",
            "model must not be empty",
            "endpoint",
            "fallback",
            "api_mode",
            "provider '",
            "provider \"",
        ],
    )
}

/// Render an error-surface descriptor into an actionable, terminal-safe message.
fn render_chat_error_surface(surface: &Value, cause: &str, secrets: &SecretScope) -> String {
    let layer = surface
        .get("layer")
        .and_then(Value::as_str)
        .unwrap_or("provider");
    let code = surface
        .get("code")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let retryable = surface
        .get("retryable")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let tools_may_have_run = surface
        .get("tools_may_have_run")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let provider_label = surface.get("provider_label").and_then(Value::as_str);
    let provider = surface.get("provider").and_then(Value::as_str);
    let subject = provider_label
        .filter(|label| !label.is_empty())
        .or_else(|| provider.filter(|provider| !provider.is_empty()))
        .unwrap_or("the configured provider");
    let mut action = match (layer, code) {
        ("billing", _) => format!(
            "Billing or quota limit reached for {subject}. Review plan or credits before retrying."
        ),
        ("auth", _) => format!(
            "Authentication failed for {subject}. Check the configured API key or sign in again."
        ),
        ("provider", "rate_limit") if tools_may_have_run => format!(
            "{subject} is rate limiting requests. Tools may already have run in this turn; review the results before retrying."
        ),
        ("provider", "rate_limit") => {
            format!("{subject} is rate limiting requests. Wait before retrying.")
        }
        ("provider", "overloaded") if tools_may_have_run => format!(
            "{subject} is temporarily overloaded. Tools may already have run in this turn; review the results before retrying."
        ),
        ("provider", "overloaded") => {
            format!("{subject} is temporarily overloaded. Retry shortly.")
        }
        ("provider", "invalid_provider") => "The configured provider is invalid or unavailable. Check `provider`, `model`, and `base_url` in config.yaml.".to_owned(),
        ("provider", "free_plan_limit") => format!(
            "Free-plan limit reached for {subject}. Wait for the reset or upgrade the plan."
        ),
        ("disk", _) if tools_may_have_run => "The local disk is full. Tools may already have run in this turn; free disk space and review the results before retrying.".to_owned(),
        ("disk", _) => "The local disk is full. Free disk space before retrying.".to_owned(),
        // A retry is only safe advice while the failure is retryable and no
        // tool side effect may have landed yet.
        _ if !retryable || tools_may_have_run => format!(
            "Provider request failed for {subject}. Check the provider configuration."
        ),
        _ => format!(
            "Provider request failed for {subject}. Check the provider configuration and retry."
        ),
    };
    if let Some(api_key_env) = surface.get("api_key_env").and_then(Value::as_str) {
        let _ = write!(action, " Configure {api_key_env}.");
    }
    if retryable && !tools_may_have_run {
        action.push_str(" Retry after a short backoff.");
    }
    let surface_json = serde_json::to_string(surface).unwrap_or_else(|_| "{}".to_owned());
    let safe_cause = scrub_error_text(cause, secrets);
    let mut rendered = format!("error_surface={surface_json}: {action}");
    if !safe_cause.is_empty() {
        let _ = write!(rendered, " (cause: {safe_cause})");
    }
    scrub_cli_text(&rendered, secrets, true)
}

fn redact_cli_error(error: HermesError, secrets: &SecretScope) -> HermesError {
    match error {
        HermesError::Config(msg) => HermesError::Config(scrub_error_text(&msg, secrets)),
        HermesError::Io(err) => HermesError::Io(std::io::Error::new(
            err.kind(),
            scrub_error_text(&err.to_string(), secrets),
        )),
        HermesError::Serialization(msg) => {
            HermesError::Serialization(scrub_error_text(&msg, secrets))
        }
        HermesError::NotFound(msg) => HermesError::NotFound(scrub_error_text(&msg, secrets)),
        HermesError::Security(msg) => HermesError::Security(scrub_error_text(&msg, secrets)),
        HermesError::Provider(msg) => HermesError::Provider(scrub_error_text(&msg, secrets)),
        HermesError::Tool(msg) => HermesError::Tool(scrub_error_text(&msg, secrets)),
        HermesError::Storage(msg) => HermesError::Storage(scrub_error_text(&msg, secrets)),
        HermesError::Conflict(msg) => HermesError::Conflict(scrub_error_text(&msg, secrets)),
        HermesError::Protocol(msg) => HermesError::Protocol(scrub_error_text(&msg, secrets)),
        HermesError::Validation(msg) => HermesError::Validation(scrub_error_text(&msg, secrets)),
        HermesError::Cancelled(msg) => HermesError::Cancelled(scrub_error_text(&msg, secrets)),
        HermesError::Timeout(msg) => HermesError::Timeout(scrub_error_text(&msg, secrets)),
    }
}

fn redact_checkpoint_error(error: HermesError, secrets: &SecretScope) -> HermesError {
    let redacted = redact_cli_error(error, secrets);
    match redacted {
        HermesError::Tool(_) => {
            tracing::warn!(error = %redacted, "checkpoint operation failed");
            HermesError::Tool("Checkpoint operation failed.".to_owned())
        }
        HermesError::Io(ref err) => {
            let kind = err.kind();
            tracing::warn!(error = %redacted, "checkpoint operation failed");
            HermesError::Io(std::io::Error::new(kind, "Checkpoint operation failed."))
        }
        other => other,
    }
}

fn validate_fork_title(title: Option<&str>) -> HermesResult<Option<String>> {
    let Some(raw) = title else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "fork title must not be empty".to_owned(),
        ));
    }
    if trimmed
        .chars()
        .any(|character| character.is_control() || is_bidi_char(character))
    {
        return Err(HermesError::Validation(
            "fork title must not contain control or bidi characters".to_owned(),
        ));
    }
    if trimmed.chars().count() > MAX_FORK_TITLE_CHARS {
        return Err(HermesError::Validation(format!(
            "fork title must be at most {MAX_FORK_TITLE_CHARS} characters"
        )));
    }
    Ok(Some(trimmed.to_owned()))
}

struct TempExportGuard {
    path: PathBuf,
    armed: bool,
}

impl TempExportGuard {
    const fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempExportGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn reject_symlink_or_nonregular_target(path: &Path) -> HermesResult<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(HermesError::Security(
                    "refusing symlink export destination".to_owned(),
                ));
            }
            if !meta.is_file() {
                return Err(HermesError::Validation(
                    "export destination must be a regular file".to_owned(),
                ));
            }
            Ok(())
        }
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("inspect export destination: {}", error.kind()),
        ))),
    }
}

#[cfg(unix)]
fn trim_trailing_seps(path: &Path) -> (PathBuf, bool) {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let raw = path.as_os_str().as_bytes();
    let mut end = raw.len();
    while end > 0 && raw[end - 1] == b'/' {
        end -= 1;
    }
    if end == raw.len() {
        return (path.to_path_buf(), false);
    }
    if end == 0 {
        return (PathBuf::from("/"), raw.len() > 1);
    }
    (PathBuf::from(OsStr::from_bytes(&raw[..end])), true)
}

#[cfg(not(unix))]
fn trim_trailing_seps(path: &Path) -> (PathBuf, bool) {
    let raw = path.to_string_lossy();
    let mut trimmed = raw.as_ref();
    loop {
        let Some(next) = trimmed
            .strip_suffix('/')
            .or_else(|| trimmed.strip_suffix('\\'))
        else {
            break;
        };
        // Preserve the separator that denotes a root (`/`, `\\`, `C:\\`, `C:/`).
        if next.is_empty() || next.ends_with(':') {
            break;
        }
        trimmed = next;
    }
    if trimmed.len() == raw.len() {
        return (path.to_path_buf(), false);
    }
    (PathBuf::from(trimmed), true)
}

// Windows drive roots are normalized by a platform-independent helper below so
// the rules Windows `lstat` probing depends on stay covered by host (Linux)
// unit tests instead of a Windows-only CI leg.

/// Separators the Windows path parser treats as equivalent.
#[cfg(any(not(unix), test))]
const WINDOWS_PATH_SEPARATORS: [char; 2] = ['\\', '/'];

/// Whether `text` is exactly a bare Windows drive prefix (`X:`).
///
/// `C:` is drive-relative (the current directory *on* drive `C`), while `C:\`
/// is that drive's root, so trimming must never reduce a root to a prefix.
#[cfg(any(not(unix), test))]
fn is_windows_drive_prefix(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() == 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

/// Trim trailing separators while keeping the one that marks a root.
///
/// A separator is dropped only when a meaningful remainder stays behind, so
/// `/`, `\`, `C:\` and `C:/` keep their root separator and trimming never turns
/// the rooted `C:\` into the drive-relative `C:`.
#[cfg(any(not(unix), test))]
fn trim_separator_chars<'text>(text: &'text str, seps: &[char]) -> &'text str {
    let mut current = text;
    while let Some(sep) = current.chars().last().filter(|sep| seps.contains(sep)) {
        let Some(next) = current.strip_suffix(sep) else {
            break;
        };
        if next.is_empty() || is_windows_drive_prefix(next) {
            break;
        }
        current = next;
    }
    current
}

/// Strip a trailing `.` segment (`/.`, `\.`) from a Windows path string.
///
/// A bare drive prefix left behind is re-rooted, so `C:\.` becomes the rooted
/// `C:\` rather than the drive-relative `C:`; an empty result means the input
/// denoted a filesystem root.
#[cfg(any(not(unix), test))]
fn strip_trailing_dot_chars(text: &str, seps: &[char]) -> Option<String> {
    let prefix = text.strip_suffix('.')?;
    let separator = prefix.chars().last()?;
    if !seps.contains(&separator) {
        return None;
    }
    let prefix = &prefix[..prefix.len() - separator.len_utf8()];
    if is_windows_drive_prefix(prefix) {
        return Some(format!("{prefix}\\"));
    }
    Some(prefix.to_owned())
}

/// Platform-independent `normalize_parent_for_lstat` body for Windows paths.
///
/// `seps` carries every separator the caller's path parser accepts; taking it
/// as a parameter lets unit tests on any host exercise the Windows drive-root
/// rules exactly as Windows applies them.
#[cfg(any(not(unix), test))]
fn normalize_parent_text(text: &str, seps: &[char]) -> String {
    let mut current = text.to_owned();
    loop {
        let trimmed = trim_separator_chars(&current, seps).to_owned();
        if let Some(stripped) = strip_trailing_dot_chars(&trimmed, seps) {
            current = stripped;
            continue;
        }
        if trimmed == current {
            break;
        }
        current = trimmed;
    }
    current
}

#[cfg(unix)]
fn strip_trailing_dot_segment(path: &Path) -> Option<PathBuf> {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    path.as_os_str()
        .as_bytes()
        .strip_suffix(b"/.")
        .map(|prefix| PathBuf::from(OsStr::from_bytes(prefix)))
}

#[cfg(not(unix))]
fn strip_trailing_dot_segment(path: &Path) -> Option<PathBuf> {
    let stripped = strip_trailing_dot_chars(&path.to_string_lossy(), &WINDOWS_PATH_SEPARATORS)?;
    if stripped.is_empty() && path.has_root() {
        return Some(PathBuf::from(std::path::MAIN_SEPARATOR_STR));
    }
    Some(PathBuf::from(stripped))
}

#[cfg(unix)]
fn normalize_parent_for_lstat(parent: &Path) -> PathBuf {
    let mut current = parent.to_path_buf();
    loop {
        let (trimmed, changed) = trim_trailing_seps(&current);
        if let Some(stripped) = strip_trailing_dot_segment(&trimmed) {
            current = stripped;
            continue;
        }
        if !changed || trimmed == current {
            current = trimmed;
            break;
        }
        current = trimmed;
    }
    if current.as_os_str().is_empty() {
        if parent.has_root() {
            PathBuf::from(std::path::MAIN_SEPARATOR_STR)
        } else {
            PathBuf::from(".")
        }
    } else {
        current
    }
}

#[cfg(not(unix))]
fn normalize_parent_for_lstat(parent: &Path) -> PathBuf {
    let normalized = normalize_parent_text(&parent.to_string_lossy(), &WINDOWS_PATH_SEPARATORS);
    if normalized.is_empty() {
        if parent.has_root() {
            PathBuf::from(std::path::MAIN_SEPARATOR_STR)
        } else {
            PathBuf::from(".")
        }
    } else {
        PathBuf::from(normalized)
    }
}

fn write_private_atomic(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    if path.as_os_str().is_empty() {
        return Err(HermesError::Validation(
            "export destination path must not be empty".to_owned(),
        ));
    }
    let (trimmed_target, has_trailing_sep) = trim_trailing_seps(path);
    if has_trailing_sep {
        let check_target = normalize_parent_for_lstat(&trimmed_target);
        if let Ok(meta) = fs::symlink_metadata(&check_target)
            && meta.file_type().is_symlink()
        {
            return Err(HermesError::Security(
                "refusing symlink export destination".to_owned(),
            ));
        }
        return Err(HermesError::Validation(
            "export destination must be a regular file".to_owned(),
        ));
    }
    if path.file_name().is_none() {
        return Err(HermesError::Validation(
            "export destination must name a file".to_owned(),
        ));
    }
    let parent = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    // Validate every existing ancestor directory (not just the immediate
    // parent) before staging, so a symlinked grandparent cannot aim the
    // staged file outside the intended directory tree.
    if check_dir_chain_nofollow(parent, "export parent directory")? == DirProbe::Missing {
        return Err(HermesError::NotFound(
            "export parent directory does not exist".to_owned(),
        ));
    }
    reject_symlink_or_nonregular_target(path)?;

    let temp_path = parent.join(format!(".hermes-export-{}.tmp", SessionId::generate()));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temp_path).map_err(|error| {
        HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("create export staging file: {}", error.kind()),
        ))
    })?;
    let mut guard = TempExportGuard::new(temp_path.clone());
    file.write_all(bytes).map_err(|error| {
        HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("write export staging file: {}", error.kind()),
        ))
    })?;
    file.sync_all().map_err(|error| {
        HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("sync export staging file: {}", error.kind()),
        ))
    })?;
    drop(file);
    reject_symlink_or_nonregular_target(path)?;
    fs::rename(&temp_path, path).map_err(|error| {
        HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("finalize export file: {}", error.kind()),
        ))
    })?;
    guard.disarm();
    Ok(())
}

/// Portable, strictly secret-free profile backup bundle.
///
/// Always excludes `.env` (and `.env.*`), private keys, and `state.db`, and
/// secret-scans every allowlisted entry before writing or accepting it.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BackupBundle {
    schema_version: u32,
    profile: String,
    created_at: String,
    excludes_secrets: bool,
    excluded_files: Vec<String>,
    files: Vec<BackupFileEntry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    saved_results: Vec<BackupSavedResultEntry>,
}

/// One allowlisted UTF-8 profile-root file stored inside a [`BackupBundle`].
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BackupFileEntry {
    name: String,
    size_bytes: u64,
    sha256: String,
    content: String,
}

/// One saved tool result stored inside a [`BackupBundle`].
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BackupSavedResultEntry {
    name: String,
    size_bytes: u64,
    sha256: String,
    content_base64: String,
}

#[derive(Debug, Serialize)]
struct BackupFileSummary<'a> {
    name: &'a str,
    size_bytes: u64,
    sha256: &'a str,
}

const BASE64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn encode_backup_base64(bytes: &[u8]) -> String {
    let mut encoded = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let first = chunk[0];
        let second = chunk.get(1).copied();
        let third = chunk.get(2).copied();
        encoded.push(char::from(BASE64_ALPHABET[usize::from(first >> 2)]));
        encoded.push(char::from(
            BASE64_ALPHABET[usize::from(((first & 0x03) << 4) | (second.unwrap_or(0) >> 4))],
        ));
        if let Some(second) = second {
            encoded.push(char::from(
                BASE64_ALPHABET[usize::from(((second & 0x0f) << 2) | (third.unwrap_or(0) >> 6))],
            ));
            if let Some(third) = third {
                encoded.push(char::from(BASE64_ALPHABET[usize::from(third & 0x3f)]));
            } else {
                encoded.push('=');
            }
        } else {
            encoded.push('=');
            encoded.push('=');
        }
    }
    encoded
}

fn base64_digit(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn decode_backup_base64(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    let chunk_count = bytes.len() / 4;
    let mut decoded = Vec::with_capacity(chunk_count * 3);
    for (index, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let last = index + 1 == chunk_count;
        let first = base64_digit(chunk[0])?;
        let second = base64_digit(chunk[1])?;
        let pad_third = chunk[2] == b'=';
        let pad_fourth = chunk[3] == b'=';
        if (pad_third || pad_fourth) && !last {
            return None;
        }
        if pad_third && !pad_fourth {
            return None;
        }
        let third = if pad_third {
            0
        } else {
            base64_digit(chunk[2])?
        };
        let fourth = if pad_fourth {
            0
        } else {
            base64_digit(chunk[3])?
        };
        if pad_third && (second & 0x0f) != 0 {
            return None;
        }
        if pad_fourth && !pad_third && (third & 0x03) != 0 {
            return None;
        }
        decoded.push((first << 2) | (second >> 4));
        if !pad_third {
            decoded.push(((second & 0x0f) << 4) | (third >> 2));
        }
        if !pad_fourth {
            decoded.push(((third & 0x03) << 6) | fourth);
        }
    }
    Some(decoded)
}

fn run_backup(cli: &Cli, command: &BackupCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    match command {
        BackupCommand::Create { output } => run_backup_create(cli, output, printer),
        BackupCommand::Verify { path } => run_backup_verify(cli, path, printer),
        BackupCommand::Restore { path } => run_backup_restore(cli, path, printer),
    }
}

fn validate_backup_path(path: &Path, label: &str) -> HermesResult<()> {
    if path.as_os_str().is_empty() {
        return Err(HermesError::Validation(format!(
            "{label} path must not be empty"
        )));
    }
    if path
        .to_str()
        .is_some_and(|text| text.chars().any(|ch| ch.is_control() || is_bidi_char(ch)))
    {
        return Err(HermesError::Validation(format!(
            "{label} path must not contain control or bidi characters"
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;

        if path
            .as_os_str()
            .as_bytes()
            .iter()
            .any(|&byte| byte < 0x20 || byte == 0x7f)
        {
            return Err(HermesError::Validation(format!(
                "{label} path must not contain control characters"
            )));
        }
    }
    Ok(())
}

fn check_dir_chain_nofollow(dir: &Path, label: &str) -> HermesResult<DirProbe> {
    use std::path::Component;

    let normalized = normalize_parent_for_lstat(dir);
    let (mut cursor, tail) = hermes_core::paths::split_trusted_os_prefix(&normalized);
    for component in tail.components() {
        match component {
            Component::CurDir | Component::RootDir | Component::Prefix(_) => continue,
            Component::Normal(part) => cursor.push(part),
            Component::ParentDir => cursor.push(".."),
        }
        match probe_dir_nofollow(&cursor)? {
            DirProbe::Dir => {}
            DirProbe::Missing => return Ok(DirProbe::Missing),
            DirProbe::Symlink => {
                return Err(HermesError::Security(format!("refusing symlink {label}")));
            }
            DirProbe::NotDir => {
                return Err(HermesError::Validation(format!(
                    "{label} is not a directory"
                )));
            }
        }
    }
    match probe_dir_nofollow(&cursor)? {
        DirProbe::Dir => Ok(DirProbe::Dir),
        DirProbe::Missing => Ok(DirProbe::Missing),
        DirProbe::Symlink => Err(HermesError::Security(format!("refusing symlink {label}"))),
        DirProbe::NotDir => Err(HermesError::Validation(format!(
            "{label} is not a directory"
        ))),
    }
}

fn validate_backup_file_path(path: &Path, label: &str) -> HermesResult<()> {
    validate_backup_path(path, label)?;
    let (trimmed_target, has_trailing_sep) = trim_trailing_seps(path);
    if has_trailing_sep || strip_trailing_dot_segment(path).is_some() {
        let check_target = normalize_parent_for_lstat(&trimmed_target);
        if let Ok(meta) = fs::symlink_metadata(&check_target)
            && meta.file_type().is_symlink()
        {
            return Err(HermesError::Security(format!("refusing symlink {label}")));
        }
        return Err(HermesError::Validation(format!(
            "{label} must be a regular file"
        )));
    }
    if path.file_name().is_none() {
        return Err(HermesError::Validation(format!("{label} must name a file")));
    }
    let parent = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let parent_label = format!("{label} parent directory");
    if check_dir_chain_nofollow(parent, &parent_label)? == DirProbe::Missing {
        return Err(HermesError::NotFound(format!(
            "{parent_label} does not exist"
        )));
    }
    Ok(())
}

/// Validate a `sessions backup` destination before the live database is copied.
///
/// Rejects control/bidi characters, trailing separators, symlinked targets,
/// non-regular targets, and any symlinked ancestor directory. Missing ancestors
/// stay allowed because the storage layer creates them with owner-only
/// permissions; only real (non-symlink) existing directories may be traversed.
fn validate_session_backup_dest(dest: &Path) -> HermesResult<()> {
    validate_backup_path(dest, "session backup destination")?;
    let (trimmed_target, has_trailing_sep) = trim_trailing_seps(dest);
    if has_trailing_sep || strip_trailing_dot_segment(dest).is_some() {
        let check_target = normalize_parent_for_lstat(&trimmed_target);
        if let Ok(meta) = fs::symlink_metadata(&check_target)
            && meta.file_type().is_symlink()
        {
            return Err(HermesError::Security(
                "refusing symlink session backup destination".to_owned(),
            ));
        }
        return Err(HermesError::Validation(
            "session backup destination must be a regular file".to_owned(),
        ));
    }
    if dest.file_name().is_none() {
        return Err(HermesError::Validation(
            "session backup destination must name a file".to_owned(),
        ));
    }
    let parent = dest
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    check_dir_chain_nofollow(parent, "session backup destination parent directory")?;
    reject_symlink_or_nonregular_file(dest, "session backup destination")
}

fn read_backup_bytes(path: &Path, label: &str, max_bytes: usize) -> HermesResult<Option<Vec<u8>>> {
    let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    match commands_extra::read_regular_bytes_bounded(path, label, limit) {
        Ok(bytes) => Ok(bytes),
        Err(HermesError::Security(_)) => Err(HermesError::Security(format!(
            "refusing symlink or non-regular {label}"
        ))),
        Err(HermesError::Validation(_)) => Err(HermesError::Validation(format!(
            "{label} exceeds maximum size of {max_bytes} bytes"
        ))),
        Err(HermesError::Io(error)) => Err(HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("read {label}: {}", error.kind()),
        ))),
        Err(other) => Err(redact_cli_error(other, &SecretScope::in_memory())),
    }
}

/// Build the outbound policy used by profile-export callers.
///
/// Profile roots are supplied as homes rather than Hermes credential roots:
/// `backup create` intentionally exports the sanitized `config.yaml`, while
/// still rejecting credential directories, credential-shaped filenames, and
/// symlinked or otherwise unsafe candidates.
fn backup_export_policy(cli: &Cli, profile_root: &Path) -> HermesResult<OutboundSafetyPolicy> {
    let base_home = HermesHome::resolve(cli.home.as_deref(), Some(DEFAULT_PROFILE))
        .map_err(|error| redact_cli_error(error, &SecretScope::in_memory()))?;
    let mut homes = vec![base_home.root().to_path_buf(), profile_root.to_path_buf()];
    if let Ok(user_home) = hermes_core::paths::user_home_dir() {
        homes.push(user_home);
    }
    Ok(OutboundSafetyPolicy::new(
        homes,
        std::iter::empty::<PathBuf>(),
    ))
}

/// Open verified profile-export handles and retain each allowlisted entry name.
///
/// Policy-denied candidates fail closed before existence is considered, so a
/// credential-shaped or protected path is rejected even when absent. Existing
/// symlinks and non-regular entries are rejected before the shared
/// `open_safe_profile_export_files` helper performs descriptor-pinned opens,
/// and every returned handle is read by the caller without reopening its path.
/// The helper silently skips entries that fail its own re-validation, so every
/// validated candidate must come back or the whole export fails closed.
fn open_backup_profile_exports(
    candidates: &[(&'static str, PathBuf)],
    policy: &OutboundSafetyPolicy,
) -> HermesResult<Vec<(&'static str, SafeProfileExportFile)>> {
    let mut names_by_canonical = BTreeMap::new();
    for &(name, ref path) in candidates {
        policy
            .check_outbound_path(path)
            .map_err(|_| HermesError::Security(format!("refusing unsafe backup file '{name}'")))?;
        let metadata = match fs::symlink_metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(HermesError::Io(std::io::Error::new(
                    error.kind(),
                    format!("inspect backup file '{name}': {}", error.kind()),
                )));
            }
        };
        if metadata.file_type().is_symlink() {
            return Err(HermesError::Security(format!(
                "refusing symlink backup file '{name}'"
            )));
        }
        if !metadata.is_file() {
            return Err(HermesError::Security(format!(
                "refusing non-regular backup file '{name}'"
            )));
        }
        let canonical = policy
            .check_outbound_upload(path)
            .map_err(|_| HermesError::Security(format!("refusing unsafe backup file '{name}'")))?;
        names_by_canonical.insert(canonical, name);
    }

    let opened =
        open_safe_profile_export_files(candidates.iter().map(|(_, path)| path.as_path()), policy);
    let mut exports = Vec::with_capacity(opened.len());
    for export in opened {
        let Some(&name) = names_by_canonical.get(&export.canonical_path) else {
            return Err(HermesError::Security(
                "refusing unverified profile export file".to_owned(),
            ));
        };
        exports.push((name, export));
    }

    // `open_safe_profile_export_files` skips candidates it cannot re-validate
    // (I/O failures, file swaps, or non-Unix targets) without reporting why.
    // Refuse a partial bundle when any candidate validated above is missing
    // from the returned handles instead of reporting a successful backup.
    let accounted: BTreeSet<&Path> = exports
        .iter()
        .map(|(_, export)| export.canonical_path.as_path())
        .collect();
    for (canonical, &name) in &names_by_canonical {
        if !accounted.contains(canonical.as_path()) {
            return Err(HermesError::Io(std::io::Error::other(format!(
                "open backup file '{name}': validated export was not returned"
            ))));
        }
    }
    Ok(exports)
}

/// Read a verified profile-export handle with a hard byte limit.
fn read_backup_export_bytes(
    file: std::fs::File,
    name: &str,
    max_bytes: usize,
) -> HermesResult<Vec<u8>> {
    let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    let metadata = file.metadata().map_err(|error| {
        HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("inspect backup file '{name}': {}", error.kind()),
        ))
    })?;
    if metadata.len() > limit {
        return Err(HermesError::Validation(format!(
            "backup file '{name}' exceeds maximum size of {max_bytes} bytes"
        )));
    }
    let capacity = usize::try_from(metadata.len().min(64 * 1024)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(capacity);
    file.take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| {
            HermesError::Io(std::io::Error::new(
                error.kind(),
                format!("read backup file '{name}': {}", error.kind()),
            ))
        })?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > limit {
        return Err(HermesError::Validation(format!(
            "backup file '{name}' exceeds maximum size of {max_bytes} bytes"
        )));
    }
    Ok(bytes)
}

fn resolve_backup_root(cli: &Cli, active: &str) -> HermesResult<Option<PathBuf>> {
    if let Some(home) = cli.home.as_deref() {
        validate_backup_path(home, "home")?;
    }
    let base_home = HermesHome::resolve(cli.home.as_deref(), Some(DEFAULT_PROFILE))
        .map_err(|error| redact_cli_error(error, &SecretScope::in_memory()))?;
    if check_dir_chain_nofollow(base_home.root(), "profile home directory")? == DirProbe::Missing {
        return Ok(None);
    }
    if active == DEFAULT_PROFILE {
        return Ok(Some(base_home.root().to_path_buf()));
    }
    let profiles_dir = base_home.root().join("profiles");
    match probe_dir_nofollow(&profiles_dir)? {
        DirProbe::Dir => {}
        DirProbe::Missing => return Ok(None),
        DirProbe::Symlink => {
            return Err(HermesError::Security(
                "refusing symlink profiles directory".to_owned(),
            ));
        }
        DirProbe::NotDir => {
            return Err(HermesError::Validation(
                "profiles path is not a directory".to_owned(),
            ));
        }
    }
    let profile_root = profiles_dir.join(active);
    match probe_dir_nofollow(&profile_root)? {
        DirProbe::Dir => Ok(Some(profile_root)),
        DirProbe::Missing => Ok(None),
        DirProbe::Symlink => Err(HermesError::Security(
            "refusing symlink profile directory".to_owned(),
        )),
        DirProbe::NotDir => Err(HermesError::Validation(
            "profile path is not a directory".to_owned(),
        )),
    }
}

/// Load the active profile's `.env` secrets without mutating or disclosing them.
fn load_backup_secret_scope(cli: &Cli, active: &str) -> HermesResult<SecretScope> {
    let home = HermesHome::resolve(cli.home.as_deref(), Some(active))
        .map_err(|_| HermesError::Security("failed to resolve backup secret scope".to_owned()))?;
    SecretScope::load(&home.env_file(), active == DEFAULT_PROFILE)
        .map_err(|_| HermesError::Security("failed to load backup secret scope".to_owned()))
}

/// Reject an allowlisted backup entry that carries credential material.
fn ensure_backup_entry_secret_free(
    name: &str,
    content: &str,
    secrets: &SecretScope,
) -> HermesResult<()> {
    if name == "config.yaml" {
        ensure_backup_config_secret_free(content, secrets)?;
    }
    ensure_backup_text_secret_free(content, secrets)
}

/// Reject backup text changed by either the profile or URL secret-redaction pass.
fn ensure_backup_text_secret_free(text: &str, secrets: &SecretScope) -> HermesResult<()> {
    if backup_text_carries_secret(text, secrets) {
        return Err(HermesError::Security(
            "backup contains credential-shaped content".to_owned(),
        ));
    }
    Ok(())
}

/// Reject saved-result bytes that are not UTF-8 or that carry credential material.
///
/// Secret-free bundles fail closed on non-UTF-8 payloads so opaque binary data
/// cannot smuggle secrets past the text redaction checks.
fn ensure_backup_saved_result_secret_free(
    name: &str,
    content: &[u8],
    secrets: &SecretScope,
) -> HermesResult<()> {
    let text = std::str::from_utf8(content).map_err(|_| {
        HermesError::Validation(format!(
            "saved tool result '{name}' is not valid UTF-8 in a secret-free backup"
        ))
    })?;
    ensure_backup_entry_secret_free(name, text, secrets)
}

/// Whether `text` is altered by pattern, profile-value, or URL credential redaction.
fn backup_text_carries_secret(text: &str, secrets: &SecretScope) -> bool {
    Redactor::redact_text(text, Some(secrets)) != text || redact_url_userinfo(text) != text
}

/// Reject YAML aliases and credential-bearing keys, headers, or scalars in `config.yaml`.
fn ensure_backup_config_secret_free(content: &str, secrets: &SecretScope) -> HermesResult<()> {
    hermes_core::reject_yaml_aliases(content).map_err(|_| {
        HermesError::Security("backup config contains forbidden YAML aliases".to_owned())
    })?;
    let value: serde_yaml_ng::Value = serde_yaml_ng::from_str(content)
        .map_err(|_| HermesError::Security("backup config is not valid YAML".to_owned()))?;
    reject_backup_yaml_secrets(&value, secrets)
}

/// Static fail-closed error for a non-empty value inside a sensitive header container.
fn backup_sensitive_header_error() -> HermesError {
    HermesError::Security("backup config contains non-empty sensitive headers".to_owned())
}

/// Whether a YAML key names a container of outbound HTTP request headers.
fn is_sensitive_header_container(key: &str) -> bool {
    matches!(
        key.to_ascii_lowercase().as_str(),
        "extra_headers" | "default_headers" | "headers"
    )
}

/// Push one depth- and node-bounded value onto the iterative config scan stack.
fn push_backup_yaml_node<'a>(
    stack: &mut Vec<(&'a serde_yaml_ng::Value, usize, bool)>,
    scheduled: &mut usize,
    value: &'a serde_yaml_ng::Value,
    depth: usize,
    in_headers: bool,
) -> HermesResult<()> {
    if depth > MAX_BACKUP_YAML_DEPTH {
        return Err(HermesError::Security(
            "backup config exceeds maximum YAML nesting depth".to_owned(),
        ));
    }
    *scheduled = (*scheduled).saturating_add(1);
    if *scheduled > MAX_BACKUP_YAML_NODES {
        return Err(HermesError::Security(
            "backup config exceeds maximum YAML node count".to_owned(),
        ));
    }
    stack.push((value, depth, in_headers));
    Ok(())
}

/// Walk parsed `config.yaml` iteratively and reject credential-bearing YAML.
#[allow(unreachable_patterns, clippy::match_wildcard_for_single_variants)]
fn reject_backup_yaml_secrets(
    value: &serde_yaml_ng::Value,
    secrets: &SecretScope,
) -> HermesResult<()> {
    let mut stack = vec![(value, 0_usize, false)];
    let mut scheduled = 1_usize;
    while let Some((node, depth, in_headers)) = stack.pop() {
        match node {
            serde_yaml_ng::Value::Null => {}
            serde_yaml_ng::Value::Bool(_) | serde_yaml_ng::Value::Number(_) => {
                if in_headers {
                    return Err(backup_sensitive_header_error());
                }
            }
            serde_yaml_ng::Value::String(text) => {
                if in_headers && !text.is_empty() {
                    return Err(backup_sensitive_header_error());
                }
                if backup_text_carries_secret(text, secrets) {
                    return Err(HermesError::Security(
                        "backup config contains credential-shaped content".to_owned(),
                    ));
                }
            }
            serde_yaml_ng::Value::Sequence(items) => {
                for item in items {
                    push_backup_yaml_node(
                        &mut stack,
                        &mut scheduled,
                        item,
                        depth.saturating_add(1),
                        in_headers,
                    )?;
                }
            }
            serde_yaml_ng::Value::Mapping(map) => {
                for (key, child) in map {
                    if let Some(key_text) = key.as_str() {
                        if is_sensitive_key(key_text) {
                            return Err(HermesError::Security(
                                "backup config contains a credential-bearing key".to_owned(),
                            ));
                        }
                        if backup_text_carries_secret(key_text, secrets) {
                            return Err(HermesError::Security(
                                "backup config contains credential-shaped content".to_owned(),
                            ));
                        }
                    } else {
                        push_backup_yaml_node(
                            &mut stack,
                            &mut scheduled,
                            key,
                            depth.saturating_add(1),
                            in_headers,
                        )?;
                    }
                    let header_container = key.as_str().is_some_and(is_sensitive_header_container);
                    push_backup_yaml_node(
                        &mut stack,
                        &mut scheduled,
                        child,
                        depth.saturating_add(1),
                        in_headers || header_container,
                    )?;
                }
            }
            _ => {
                return Err(HermesError::Security(
                    "backup config contains an unsupported YAML value".to_owned(),
                ));
            }
        }
    }
    Ok(())
}

/// Why a turned-off selected memory provider's external files are omitted.
///
/// Only a loaded provider can name its `backup_paths()`. When the selected
/// provider is parked in `plugins.disabled`, the summary names it and the
/// exact way back on instead of silently leaving those files out.
fn backup_disabled_memory_provider_notice(root: &Path) -> Option<String> {
    let state = hermes_ecosystem::plugin_inventory_and_profile_env::memory_provider_state(
        &root.join("config.yaml"),
        root,
    )?;
    let notice = state.notice()?;
    Some(format!(
        "Memory provider files: any files provider '{}' keeps outside {} are absent because it is turned off. {}",
        state.name,
        root.display(),
        notice
    ))
}

fn run_backup_create(cli: &Cli, output: &Path, printer: &mut Printer<'_>) -> HermesResult<()> {
    let active = validate_active_profile_arg(cli)?;
    validate_backup_file_path(output, "backup output")?;
    reject_symlink_or_nonregular_target(output)?;
    let secrets = load_backup_secret_scope(cli, &active)?;

    let mut entries = Vec::new();
    let mut saved_results = Vec::new();
    let mut total_bytes: u64 = 0;
    let mut memory_provider_notice = None;
    if let Some(root) = resolve_backup_root(cli, &active)? {
        memory_provider_notice = backup_disabled_memory_provider_notice(&root);
        let policy = backup_export_policy(cli, &root)?;
        let candidates: Vec<(&'static str, PathBuf)> = BACKUP_ALLOWED_FILES
            .iter()
            .map(|&name| (name, root.join(name)))
            .collect();
        for (name, export) in open_backup_profile_exports(&candidates, &policy)? {
            let bytes = read_backup_export_bytes(export.file, name, MAX_BACKUP_FILE_BYTES)?;
            let content = String::from_utf8(bytes).map_err(|_| {
                HermesError::Validation(format!("backup file '{name}' is not valid UTF-8"))
            })?;
            ensure_backup_entry_secret_free(name, &content, &secrets)?;
            let size_bytes = u64::try_from(content.len()).map_err(|_| {
                HermesError::Validation(format!("backup file '{name}' size overflow"))
            })?;
            let sha256 = Redactor::sha256_hex(content.as_bytes());
            total_bytes = total_bytes.saturating_add(size_bytes);
            entries.push(BackupFileEntry {
                name: name.to_owned(),
                size_bytes,
                sha256,
                content,
            });
        }
        for saved in collect_saved_results(&root)? {
            let Some((handle, metadata)) =
                hermes_core::paths::open_regular_nofollow(&saved.path, "saved tool result", false)?
            else {
                continue;
            };
            let limit = u64::try_from(MAX_SAVED_RESULT_BYTES).unwrap_or(u64::MAX);
            if metadata.len() > limit {
                return Err(HermesError::Validation(format!(
                    "saved tool result '{}' exceeds the {MAX_SAVED_RESULT_BYTES}-byte cap",
                    saved.rel
                )));
            }
            let capacity = usize::try_from(saved.len).unwrap_or(0).min(64 * 1024);
            let mut content = Vec::with_capacity(capacity);
            handle
                .take(limit.saturating_add(1))
                .read_to_end(&mut content)?;
            if content.len() > MAX_SAVED_RESULT_BYTES {
                return Err(HermesError::Validation(format!(
                    "saved tool result '{}' exceeds the {MAX_SAVED_RESULT_BYTES}-byte cap",
                    saved.rel
                )));
            }
            ensure_backup_saved_result_secret_free(&saved.rel, &content, &secrets)?;
            let size_bytes = u64::try_from(content.len()).map_err(|_| {
                HermesError::Validation(format!("saved tool result '{}' size overflow", saved.rel))
            })?;
            let sha256 = Redactor::sha256_hex(&content);
            total_bytes = total_bytes.saturating_add(size_bytes);
            saved_results.push(BackupSavedResultEntry {
                name: saved.rel,
                size_bytes,
                sha256,
                content_base64: encode_backup_base64(&content),
            });
        }
    }

    let saved_result_count = saved_results.len();
    let bundle = BackupBundle {
        schema_version: BACKUP_SCHEMA_VERSION,
        profile: active.clone(),
        created_at: format_time(OffsetDateTime::now_utc()),
        excludes_secrets: true,
        excluded_files: BACKUP_EXCLUDED_FILES
            .iter()
            .map(|&item| item.to_owned())
            .collect(),
        files: entries,
        saved_results,
    };
    let serialized = serde_json::to_vec(&bundle)
        .map_err(|_| HermesError::Validation("failed to serialize backup bundle".to_owned()))?;
    if serialized.len() > MAX_BACKUP_BUNDLE_BYTES {
        return Err(HermesError::Validation(format!(
            "backup bundle exceeds maximum size of {MAX_BACKUP_BUNDLE_BYTES} bytes"
        )));
    }
    write_private_atomic(output, &serialized)?;

    let summaries: Vec<BackupFileSummary<'_>> = bundle
        .files
        .iter()
        .map(|entry| BackupFileSummary {
            name: &entry.name,
            size_bytes: entry.size_bytes,
            sha256: &entry.sha256,
        })
        .collect();
    if printer.json {
        printer.value(&json!({
            "action": "created",
            "schema_version": BACKUP_SCHEMA_VERSION,
            "profile": active,
            "file_count": summaries.len(),
            "saved_result_count": saved_result_count,
            "total_bytes": total_bytes,
            "excludes_secrets": true,
            "excluded_files": BACKUP_EXCLUDED_FILES,
            "files": summaries,
            "memory_provider_notice": memory_provider_notice.as_deref(),
        }))
    } else {
        printer.line(&format!(
            "Created backup bundle for profile '{active}' (schema v{BACKUP_SCHEMA_VERSION}, {} file(s), {saved_result_count} saved result(s), {total_bytes} byte(s); excludes secrets: {}).",
            summaries.len(),
            BACKUP_EXCLUDED_FILES.join(", "),
        ))?;
        if let Some(notice) = &memory_provider_notice {
            printer.line(notice)?;
        }
        Ok(())
    }
}

fn validate_backup_bundle<'a>(
    bundle: &'a BackupBundle,
    secrets: &SecretScope,
) -> HermesResult<(Vec<BackupFileSummary<'a>>, u64)> {
    if bundle.schema_version != BACKUP_SCHEMA_VERSION {
        return Err(HermesError::Validation(
            "unsupported backup bundle schema version".to_owned(),
        ));
    }
    if !bundle.excludes_secrets {
        return Err(HermesError::Validation(
            "backup bundle must declare excludes_secrets: true".to_owned(),
        ));
    }
    if bundle.profile != DEFAULT_PROFILE && validate_profile_name(&bundle.profile).is_err() {
        return Err(HermesError::Validation(
            "invalid backup bundle profile name".to_owned(),
        ));
    }
    if OffsetDateTime::parse(&bundle.created_at, &Rfc3339).is_err() {
        return Err(HermesError::Validation(
            "backup bundle created_at is not valid RFC 3339".to_owned(),
        ));
    }
    if bundle.excluded_files.len() > MAX_BACKUP_EXCLUDED_FILES {
        return Err(HermesError::Validation(
            "backup bundle declares too many excluded files".to_owned(),
        ));
    }
    let canonical_excluded = bundle.excluded_files.len() == BACKUP_EXCLUDED_FILES.len()
        && BACKUP_EXCLUDED_FILES
            .iter()
            .copied()
            .eq(bundle.excluded_files.iter().map(String::as_str));
    if !canonical_excluded {
        return Err(HermesError::Validation(
            "backup bundle excluded_files must contain canonical exclusions".to_owned(),
        ));
    }
    if bundle.files.len() > BACKUP_ALLOWED_FILES.len() {
        return Err(HermesError::Validation(
            "backup bundle contains too many file entries".to_owned(),
        ));
    }

    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut summaries = Vec::with_capacity(bundle.files.len());
    let mut total_bytes: u64 = 0;
    for entry in &bundle.files {
        let name = entry.name.as_str();
        if !BACKUP_ALLOWED_FILES.contains(&name) {
            return Err(HermesError::Validation(
                "backup bundle contains disallowed file entry".to_owned(),
            ));
        }
        if !seen.insert(name.to_owned()) {
            return Err(HermesError::Validation(format!(
                "backup bundle contains duplicate entry '{name}'"
            )));
        }
        if entry.content.len() > MAX_BACKUP_FILE_BYTES {
            return Err(HermesError::Validation(format!(
                "backup entry '{name}' exceeds maximum size of {MAX_BACKUP_FILE_BYTES} bytes"
            )));
        }
        if u64::try_from(entry.content.len()) != Ok(entry.size_bytes) {
            return Err(HermesError::Validation(format!(
                "size mismatch for backup entry '{name}'"
            )));
        }
        ensure_backup_entry_secret_free(name, &entry.content, secrets)?;
        let is_lower_hex = entry.sha256.len() == 64
            && entry
                .sha256
                .bytes()
                .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'));
        if !is_lower_hex {
            return Err(HermesError::Validation(format!(
                "invalid sha256 digest for backup entry '{name}'"
            )));
        }
        let actual = Redactor::sha256_hex(entry.content.as_bytes());
        if !Redactor::constant_time_eq(actual.as_bytes(), entry.sha256.as_bytes()) {
            return Err(HermesError::Validation(format!(
                "checksum mismatch for backup entry '{name}'"
            )));
        }
        total_bytes = total_bytes.saturating_add(entry.size_bytes);
        summaries.push(BackupFileSummary {
            name,
            size_bytes: entry.size_bytes,
            sha256: &entry.sha256,
        });
    }
    validate_saved_result_entries(&bundle.saved_results, &mut seen, secrets)?;
    Ok((summaries, total_bytes))
}

/// Validate every saved tool result carried by a backup bundle.
fn validate_saved_result_entries(
    entries: &[BackupSavedResultEntry],
    seen: &mut BTreeSet<String>,
    secrets: &SecretScope,
) -> HermesResult<()> {
    if entries.len() > MAX_RESTORE_MEMBERS {
        return Err(HermesError::Validation(
            "backup bundle contains too many saved result entries".to_owned(),
        ));
    }
    let mut total_saved_bytes: u64 = 0;
    for entry in entries {
        let parts = normalize_archive_parts(&entry.name).map_err(|_| {
            HermesError::Validation("invalid saved result path in backup bundle".to_owned())
        })?;
        if result_home(&parts).is_none() {
            return Err(HermesError::Validation(
                "backup bundle contains disallowed saved result entry".to_owned(),
            ));
        }
        if !seen.insert(entry.name.clone()) {
            return Err(HermesError::Validation(
                "backup bundle contains duplicate entry".to_owned(),
            ));
        }
        let bytes = decode_backup_base64(&entry.content_base64).ok_or_else(|| {
            HermesError::Validation("invalid saved result encoding in backup bundle".to_owned())
        })?;
        if bytes.len() > MAX_SAVED_RESULT_BYTES {
            return Err(HermesError::Validation(format!(
                "backup saved result exceeds maximum size of {MAX_SAVED_RESULT_BYTES} bytes"
            )));
        }
        if u64::try_from(bytes.len()) != Ok(entry.size_bytes) {
            return Err(HermesError::Validation(
                "size mismatch for saved result entry".to_owned(),
            ));
        }
        ensure_backup_saved_result_secret_free(&entry.name, &bytes, secrets)?;
        let is_lower_hex = entry.sha256.len() == 64
            && entry
                .sha256
                .bytes()
                .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'));
        if !is_lower_hex {
            return Err(HermesError::Validation(
                "invalid sha256 digest for saved result entry".to_owned(),
            ));
        }
        let actual = Redactor::sha256_hex(&bytes);
        if !Redactor::constant_time_eq(actual.as_bytes(), entry.sha256.as_bytes()) {
            return Err(HermesError::Validation(
                "checksum mismatch for saved result entry".to_owned(),
            ));
        }
        total_saved_bytes = total_saved_bytes
            .checked_add(entry.size_bytes)
            .ok_or_else(|| HermesError::Validation("saved result size overflow".to_owned()))?;
        if total_saved_bytes > u64::try_from(MAX_TOTAL_RESTORE_BYTES).unwrap_or(u64::MAX) {
            return Err(HermesError::Validation(
                "backup saved results exceed the aggregate byte cap".to_owned(),
            ));
        }
    }
    Ok(())
}

fn run_backup_verify(cli: &Cli, path: &Path, printer: &mut Printer<'_>) -> HermesResult<()> {
    let active = validate_active_profile_arg(cli)?;
    let secrets = load_backup_secret_scope(cli, &active)?;
    validate_backup_file_path(path, "backup bundle")?;
    let Some(bytes) = read_backup_bytes(path, "backup bundle", MAX_BACKUP_BUNDLE_BYTES)? else {
        return Err(HermesError::NotFound("backup bundle not found".to_owned()));
    };
    let bundle: BackupBundle = serde_json::from_slice(&bytes)
        .map_err(|_| HermesError::Validation("invalid backup bundle JSON".to_owned()))?;
    let (summaries, total_bytes) = validate_backup_bundle(&bundle, &secrets)?;
    let saved_result_count = bundle.saved_results.len();
    if printer.json {
        printer.value(&json!({
            "action": "verified",
            "valid": true,
            "schema_version": bundle.schema_version,
            "profile": bundle.profile,
            "file_count": summaries.len(),
            "saved_result_count": saved_result_count,
            "total_bytes": total_bytes,
            "excludes_secrets": true,
            "files": summaries,
        }))
    } else {
        printer.line(&format!(
            "Verified backup bundle for profile '{}' (schema v{}, {} file(s), {saved_result_count} saved result(s), {total_bytes} byte(s), valid).",
            scrub_cli_text(&bundle.profile, &secrets, true),
            bundle.schema_version,
            summaries.len(),
        ))
    }
}

fn run_backup_restore(cli: &Cli, path: &Path, printer: &mut Printer<'_>) -> HermesResult<()> {
    let active = validate_active_profile_arg(cli)?;
    let secrets = load_backup_secret_scope(cli, &active)?;
    validate_backup_file_path(path, "backup bundle")?;
    let Some(bytes) = read_backup_bytes(path, "backup bundle", MAX_BACKUP_BUNDLE_BYTES)? else {
        return Err(HermesError::NotFound("backup bundle not found".to_owned()));
    };
    let bundle: BackupBundle = serde_json::from_slice(&bytes)
        .map_err(|_| HermesError::Validation("invalid backup bundle JSON".to_owned()))?;
    validate_backup_bundle(&bundle, &secrets)?;
    let root = if let Some(root) = resolve_backup_root(cli, &active)? {
        root
    } else {
        let home = HermesHome::resolve(cli.home.as_deref(), Some(&active))
            .map_err(|error| redact_cli_error(error, &secrets))?;
        let root = home.root().to_path_buf();
        let parent = root
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        if check_dir_chain_nofollow(parent, "restore target parent directory")? == DirProbe::Missing
        {
            return Err(HermesError::NotFound(format!(
                "restore target parent directory does not exist: {}",
                parent.display()
            )));
        }
        create_private_restore_dir(&root)?;
        root
    };
    let mut members = Vec::with_capacity(bundle.files.len() + bundle.saved_results.len());
    for entry in &bundle.files {
        members.push(RestoreMember {
            rel: entry.name.clone(),
            content: entry.content.as_bytes().to_vec(),
        });
    }
    for entry in &bundle.saved_results {
        let content = decode_backup_base64(&entry.content_base64).ok_or_else(|| {
            HermesError::Validation("invalid saved result encoding in backup bundle".to_owned())
        })?;
        members.push(RestoreMember {
            rel: entry.name.clone(),
            content,
        });
    }
    let report = restore_members(&root, &members)?;
    let memory_provider_notice = backup_disabled_memory_provider_notice(&root);
    if printer.json {
        printer.value(&json!({
            "action": "restored",
            "profile": active,
            "published_count": report.published.len(),
            "skipped_count": report.skipped.len(),
            "published": report.published,
            "skipped": report.skipped,
            "memory_provider_notice": memory_provider_notice.as_deref(),
        }))?;
    } else {
        printer.line(&format!(
            "Restored backup bundle for profile '{active}' ({} published, {} skipped).",
            report.published.len(),
            report.skipped.len(),
        ))?;
        if let Some(notice) = &memory_provider_notice {
            printer.line(notice)?;
        }
    }
    Ok(())
}

async fn run_gateway(
    cli: &Cli,
    command: &GatewayCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    match command {
        GatewayCommand::Health => gateway_health(cli, printer).await,
        GatewayCommand::Platforms { platform } => {
            commands_extra::run_gateway_platforms(cli, platform.as_deref(), printer)
        }
        GatewayCommand::Serve {
            bind,
            port,
            web_dist_dir,
            strict_session_create,
        } => {
            let explicit = web_dist_dir
                .as_deref()
                .filter(|dir| !dir.as_os_str().is_empty());
            let resolved = if let Some(explicit) = explicit {
                Some(validate_gateway_web_dist_dir(explicit)?)
            } else {
                let candidate = resolve_web_dist_dir(None);
                candidate.join("index.html").is_file().then_some(candidate)
            };
            serve_gateway(
                cli,
                bind.as_deref(),
                *port,
                resolved,
                *strict_session_create,
                printer,
            )
            .await
        }
    }
}

/// Validate an explicit `gateway serve` dashboard directory override.
///
/// `--web-dist-dir` and clap's `HERMES_WEB_DIST_DIR` binding reach this
/// handler without passing through [`resolve_web_dist_dir`], so the same
/// invariants the resolver enforces are re-checked here: a real, non-root
/// directory without symlinks, parent components, or trailing-dot/space
/// names, containing only plain regular files below it and a regular
/// `index.html`. Unsafe overrides fail closed instead of reaching the
/// gateway's static file server; the error states the rule without echoing
/// the attacker-influenced path.
pub(crate) fn validate_gateway_web_dist_dir(explicit: &Path) -> HermesResult<PathBuf> {
    if is_safe_web_dist_dir(explicit) {
        return Ok(explicit.to_path_buf());
    }
    Err(HermesError::Security(
        "refusing unsafe web dashboard directory override; expected an existing non-root real \
         directory without symlinks, parent components, or trailing-dot/space names, containing \
         only plain regular files and a regular index.html (check --web-dist-dir and \
         HERMES_WEB_DIST_DIR)"
            .to_owned(),
    ))
}

pub(crate) fn build_telegram_poller_config(
    allowed_users: &str,
    allowed_chats: &str,
    chat_restriction_configured: bool,
) -> HermesResult<TelegramPollerConfig> {
    if chat_restriction_configured && allowed_chats.split(',').all(|chat| chat.trim().is_empty()) {
        return Err(HermesError::Config(
            "TELEGRAM_ALLOWED_CHATS must contain at least one numeric Telegram chat ID when configured"
                .to_owned(),
        ));
    }
    TelegramPollerConfig::from_lists(allowed_users, allowed_chats)
}

fn telegram_bool_setting(secrets: &SecretScope, name: &str, default: bool) -> HermesResult<bool> {
    let Some(value) = secrets.get_respecting_empty(name) else {
        return Ok(default);
    };
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" => Ok(true),
        "0" | "false" => Ok(false),
        _ => Err(HermesError::Config(format!(
            "{name} must be one of 1, 0, true, or false"
        ))),
    }
}

pub(crate) fn apply_telegram_poller_env_settings(
    config: TelegramPollerConfig,
    secrets: &SecretScope,
) -> HermesResult<TelegramPollerConfig> {
    let private_only =
        telegram_bool_setting(secrets, "TELEGRAM_PRIVATE_ONLY", config.private_only)?;
    let allow_pairing =
        telegram_bool_setting(secrets, "TELEGRAM_ALLOW_PAIRING", config.allow_pairing)?;
    let reject_forwarded = telegram_bool_setting(
        secrets,
        "TELEGRAM_REJECT_FORWARDED",
        config.reject_forwarded,
    )?;
    let bot_username = secrets
        .get("TELEGRAM_BOT_USERNAME")
        .map(|value| value.as_str().to_owned());
    Ok(config
        .with_private_only(private_only)
        .with_allow_pairing(allow_pairing)
        .with_reject_forwarded(reject_forwarded)
        .with_bot_username(bot_username))
}

pub(crate) fn apply_gateway_env_settings(
    mut config: GatewayConfig,
    secrets: &SecretScope,
) -> GatewayConfig {
    config.whatsapp_phone_number_id = secrets
        .get("WHATSAPP_PHONE_NUMBER_ID")
        .map(|value| value.as_str().trim().to_owned())
        .filter(|value| !value.is_empty())
        .or(config.whatsapp_phone_number_id);
    config.msgraph_tenant_id = secrets
        .get("MSGRAPH_TENANT_ID")
        .map(|value| value.as_str().trim().to_owned())
        .filter(|value| !value.is_empty())
        .or(config.msgraph_tenant_id);
    config.email_trust_from_header = gateway_opt_in_flag(secrets, "EMAIL_TRUST_FROM_HEADER");
    config
}

/// Read an explicit opt-in boolean flag.
///
/// Trimmed `"true"` (case-insensitive) or `"1"` enables the flag; every other
/// value and an unset environment variable leave it disabled.
fn gateway_opt_in_flag(secrets: &SecretScope, name: &str) -> bool {
    secrets.get(name).is_some_and(|value| {
        let trimmed = value.trim();
        trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
    })
}

fn gateway_secret_setting(secrets: &SecretScope, name: &str) -> Option<String> {
    secrets
        .get(name)
        .map(|value| value.as_str().trim().to_owned())
        .filter(|value| !value.is_empty())
}

fn gateway_bool_setting(secrets: &SecretScope, name: &str) -> HermesResult<Option<bool>> {
    let Some(value) = secrets.get_respecting_empty(name) else {
        return Ok(None);
    };
    match value.as_str().trim().to_ascii_lowercase().as_str() {
        "1" | "true" => Ok(Some(true)),
        "0" | "false" => Ok(Some(false)),
        _ => Err(HermesError::Config(format!(
            "{name} must be one of 1, 0, true, or false"
        ))),
    }
}

pub(crate) fn resolve_gateway_a2a(
    config: &GatewayConfig,
    secrets: &SecretScope,
) -> HermesResult<Option<A2ARuntimeConfig>> {
    let mut a2a = config.a2a.clone();
    if let Some(enabled) = gateway_bool_setting(secrets, "HERMES_A2A_ENABLED")? {
        a2a.enabled = enabled;
    }
    if let Some(public_url) = gateway_secret_setting(secrets, "HERMES_A2A_PUBLIC_URL") {
        a2a.public_url = Some(public_url);
    }
    if let Some(agent_name) = gateway_secret_setting(secrets, "HERMES_A2A_AGENT_NAME") {
        a2a.agent_name = agent_name;
    }
    if let Some(agent_description) = gateway_secret_setting(secrets, "HERMES_A2A_AGENT_DESCRIPTION")
    {
        a2a.agent_description = agent_description;
    }
    let bearer_token = gateway_secret_setting(secrets, "HERMES_A2A_BEARER_TOKEN");
    hermes_gateway::resolve_a2a_runtime_config(&a2a, bearer_token.as_deref())
}

/// Directory under the profile home that stores cached inbound Telegram media.
const TELEGRAM_MEDIA_CACHE_DIR: &str = "telegram_media";

/// Default OpenAI-compatible speech-to-text endpoint.
const DEFAULT_TELEGRAM_STT_BASE_URL: &str = "https://api.openai.com";

/// Optional override for the OpenAI-compatible speech-to-text base URL.
const TELEGRAM_STT_BASE_URL_ENV: &str = "STT_OPENAI_BASE_URL";

/// Credential entries consulted, in order, for Telegram voice transcription.
const TELEGRAM_STT_API_KEY_ENVS: [&str; 2] = ["VOICE_TOOLS_OPENAI_KEY", "OPENAI_API_KEY"];

/// Concrete voice transcriber attached to the production Telegram poller.
type GatewayTelegramVoiceTranscriber = Arc<HermesMediaVoiceTranscriber<OpenAiSttProvider>>;

/// Read a trimmed secret value while preserving an explicit empty override.
fn telegram_stt_setting(secrets: &SecretScope, name: &str) -> Option<String> {
    secrets
        .get_respecting_empty(name)
        .map(|value| value.as_str().trim().to_owned())
        .filter(|value| !value.is_empty())
}

/// Open the profile-scoped, quota-bounded cache for inbound Telegram media.
pub(crate) fn build_gateway_telegram_media_cache(
    environment: &Environment,
) -> HermesResult<Arc<TelegramMediaCache>> {
    let root = environment.home.root().join(TELEGRAM_MEDIA_CACHE_DIR);
    TelegramMediaCache::new(&root, DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES)
        .map(Arc::new)
        .map_err(|error| {
            HermesError::Config(format!(
                "failed to open the Telegram media cache at '{}': {error}",
                root.display()
            ))
        })
}

/// Build the OpenAI-compatible voice transcriber when a credential is configured.
pub(crate) fn build_gateway_telegram_voice_transcriber(
    secrets: &SecretScope,
) -> HermesResult<Option<GatewayTelegramVoiceTranscriber>> {
    let Some(api_key) = TELEGRAM_STT_API_KEY_ENVS
        .into_iter()
        .find_map(|name| telegram_stt_setting(secrets, name))
    else {
        return Ok(None);
    };
    let base_url = telegram_stt_setting(secrets, TELEGRAM_STT_BASE_URL_ENV)
        .unwrap_or_else(|| DEFAULT_TELEGRAM_STT_BASE_URL.to_owned());
    let provider = OpenAiSttProvider::new(api_key, &base_url)?;
    Ok(Some(Arc::new(HermesMediaVoiceTranscriber::new(provider))))
}

/// Build the production Telegram outbound media guard.
///
/// The profile's `Arc<SecretScope>` is mandatory so arbitrary `.env` values are
/// re-checked inside every attachment; the same scope also carries the gateway
/// bearer/webhook values loaded from the profile environment. There is no
/// implicit empty production scope.
pub(crate) fn build_gateway_telegram_outbound_media_guard(
    workspace_root: &Path,
    hermes_home: Option<&HermesHome>,
    secrets: Arc<SecretScope>,
) -> HermesResult<Arc<OutboundMediaGuard>> {
    outbound_media_guard_for(workspace_root, hermes_home, secrets, None).map(Arc::new)
}

/// Construct the outbound-only Telegram poller when a bot token is configured.
async fn build_gateway_telegram_poller(
    environment: &Environment,
    runtime: &AgentRuntime,
    pairing_secret: &[u8],
    pairing: &Arc<Mutex<PairingGate>>,
    approval_broker: &Arc<GatewayApprovalBroker>,
    coordinator: &Arc<SessionTurnCoordinator>,
    controls: &Arc<TurnControls>,
    delivery_queue: Arc<DeliveryQueue>,
) -> HermesResult<Option<Arc<TelegramPoller>>> {
    let Some(token) = environment.secrets.get("TELEGRAM_BOT_TOKEN") else {
        return Ok(None);
    };
    if token.trim().is_empty() {
        return Ok(None);
    }
    let allowed_users = environment
        .secrets
        .get("TELEGRAM_ALLOWED_USERS")
        .map_or_else(String::new, |value| value.as_str().to_owned());
    let allowed_chats_value = environment
        .secrets
        .get_respecting_empty("TELEGRAM_ALLOWED_CHATS");
    let chat_restriction_configured = allowed_chats_value.is_some()
        || std::env::var_os("TELEGRAM_ALLOWED_CHATS").is_some()
        || std::env::var_os("TELEGRAM_ALLOWED_CHATS_FILE").is_some();
    let allowed_chats =
        allowed_chats_value.map_or_else(String::new, |value| value.as_str().to_owned());
    let mut poller_config = apply_telegram_poller_env_settings(
        build_telegram_poller_config(&allowed_users, &allowed_chats, chat_restriction_configured)?,
        environment.secrets.as_ref(),
    )?
    .with_offset_path(environment.home.root().join("telegram_offset"))
    .with_config_path(environment.home.config_file())
    .with_media_cache(build_gateway_telegram_media_cache(environment)?);
    poller_config = match build_gateway_telegram_voice_transcriber(environment.secrets.as_ref())? {
        Some(transcriber) => poller_config.with_voice_transcriber(transcriber),
        None => poller_config,
    };
    let outbound_media_guard = build_gateway_telegram_outbound_media_guard(
        &runtime.agent.agent_config().workspace_root,
        Some(&environment.home),
        Arc::clone(&environment.secrets),
    )?;
    poller_config = poller_config.with_outbound_media_guard(Arc::clone(&outbound_media_guard));
    let adapter = Arc::new(
        TelegramAdapter::new(
            token.as_str(),
            build_pairing_gate_from_secret(pairing_secret)?,
        )?
        .with_outbound_media_guard_shared(outbound_media_guard),
    );
    let poller = Arc::new(
        TelegramPoller::new(
            adapter,
            Arc::clone(&runtime.agent),
            Arc::clone(&runtime.store),
            Arc::clone(pairing),
            Arc::clone(approval_broker),
            poller_config,
        )
        .with_delivery_queue(delivery_queue)
        .with_turn_controls(Arc::clone(controls))
        .with_coordinator(Arc::clone(coordinator)),
    );
    poller.validate_offset_store().await?;
    Ok(Some(poller))
}

pub(crate) fn build_slack_clicker_allowlist(
    secrets: &SecretScope,
) -> HermesResult<SlackClickerAllowlist> {
    let users = secrets
        .get_respecting_empty("SLACK_ALLOWED_USERS")
        .unwrap_or_default();
    let mut allowlist = SlackClickerAllowlist::new(users.split(','));
    if allowlist.allowed_users.is_empty() {
        return Err(HermesError::Config(
            "SLACK_ALLOWED_USERS must contain at least one Slack user ID when Socket Mode is enabled"
                .to_owned(),
        ));
    }
    if let Some(channels) = secrets.get_respecting_empty("SLACK_ALLOWED_CHANNELS") {
        if channels.split(',').all(|channel| channel.trim().is_empty()) {
            return Err(HermesError::Config(
                "SLACK_ALLOWED_CHANNELS must contain at least one Slack channel ID when configured"
                    .to_owned(),
            ));
        }
        allowlist = allowlist.with_channels(channels.split(','));
    }
    if let Some(teams) = secrets.get_respecting_empty("SLACK_ALLOWED_TEAMS") {
        if teams.split(',').all(|team| team.trim().is_empty()) {
            return Err(HermesError::Config(
                "SLACK_ALLOWED_TEAMS must contain at least one Slack team ID when configured"
                    .to_owned(),
            ));
        }
        allowlist = allowlist.with_teams(teams.split(','));
    }
    Ok(allowlist)
}

/// Construct the interactive-only Slack Socket Mode runner when an app token is configured.
#[cfg(test)]
pub(crate) fn build_gateway_slack_socket(
    secrets: &SecretScope,
    approval_broker: &Arc<GatewayApprovalBroker>,
) -> HermesResult<Option<Arc<SlackSocketRunner>>> {
    build_gateway_slack_socket_inner(
        secrets,
        approval_broker,
        None,
        hermes_gateway::DEFAULT_MAX_INBOUND_MEDIA_BYTES,
    )
}

fn build_gateway_slack_socket_with_native_turns(
    secrets: &SecretScope,
    approval_broker: &Arc<GatewayApprovalBroker>,
    agent: &Arc<AIAgent>,
    controls: &Arc<TurnControls>,
    max_inbound_media_bytes: u64,
) -> HermesResult<Option<Arc<SlackSocketRunner>>> {
    build_gateway_slack_socket_inner(
        secrets,
        approval_broker,
        Some((Arc::clone(agent), Arc::clone(controls))),
        max_inbound_media_bytes,
    )
}

fn build_gateway_slack_socket_inner(
    secrets: &SecretScope,
    approval_broker: &Arc<GatewayApprovalBroker>,
    native_turns: Option<(Arc<AIAgent>, Arc<TurnControls>)>,
    max_inbound_media_bytes: u64,
) -> HermesResult<Option<Arc<SlackSocketRunner>>> {
    let Some(app_token) = secrets.get_respecting_empty("SLACK_APP_TOKEN") else {
        return Ok(None);
    };
    if app_token.trim().is_empty() {
        return Ok(None);
    }
    let allowlist = build_slack_clicker_allowlist(secrets)?;
    let approval_handler: Arc<dyn SlackActionHandler> =
        Arc::new(SlackApprovalActionHandler::new(Arc::clone(approval_broker)));
    let handlers = ["approve", "approve_session", "approve_always", "deny"]
        .into_iter()
        .map(|action_id| (action_id.to_owned(), Arc::clone(&approval_handler)))
        .collect();
    let mut dispatcher =
        SlackSocketDispatcher::new(allowlist, handlers, DEFAULT_MAX_SLACK_SEEN_ENVELOPES);
    if let Some((agent, controls)) = native_turns {
        if let Some(bot_token) = secrets
            .get_respecting_empty("SLACK_BOT_TOKEN")
            .filter(|token| !token.trim().is_empty())
        {
            let delivery = hermes_gateway::slack_socket::SlackWebClient::new(
                zeroize::Zeroizing::new(bot_token.trim().to_owned()),
                secrets,
            )?;
            let handler = hermes_gateway::slack_socket::SlackGatewayTurnHandler::new(
                agent,
                controls,
                Arc::clone(approval_broker),
            );
            let bot_user_id = secrets
                .get_respecting_empty("SLACK_BOT_USER_ID")
                .map_or_default(|value| value.trim().to_owned());
            dispatcher = dispatcher
                .with_native_turns(Arc::new(handler), Arc::new(delivery), bot_user_id)?
                .with_inbound_media_cap(max_inbound_media_bytes);
            tracing::info!("enabled native Slack events and slash commands");
        } else {
            tracing::info!(
                "SLACK_BOT_TOKEN is absent; Slack Socket Mode will handle interactive actions only"
            );
        }
    }
    let runner = SlackSocketRunner::new(
        secrecy::SecretString::from(app_token.trim()),
        Arc::new(dispatcher),
    )?;
    Ok(Some(Arc::new(runner)))
}

/// Filename of the auto-provisioned loopback gateway bearer token.
const GATEWAY_TOKEN_FILENAME: &str = "gateway.token";
/// Maximum accepted size of the persisted gateway token.
const GATEWAY_TOKEN_MAX_BYTES: u64 = 4 * 1024;

fn read_gateway_token_file(path: &Path) -> HermesResult<Option<Zeroizing<String>>> {
    let Some((file, _metadata)) = hermes_core::open_regular_nofollow(path, "gateway token", false)?
    else {
        return Ok(None);
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    let mut raw = String::new();
    let read = file
        .take(GATEWAY_TOKEN_MAX_BYTES + 1)
        .read_to_string(&mut raw)?;
    if read as u64 > GATEWAY_TOKEN_MAX_BYTES {
        return Err(HermesError::Security(
            "gateway token file exceeds its size limit".to_owned(),
        ));
    }
    let token = raw.trim();
    if token.is_empty() || token.chars().any(char::is_control) {
        return Err(HermesError::Security(
            "gateway token file is empty or malformed".to_owned(),
        ));
    }
    Ok(Some(Zeroizing::new(token.to_owned())))
}

fn create_gateway_token_file(path: &Path, token: &str) -> std::io::Result<()> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    file.write_all(token.as_bytes())?;
    file.sync_all()
}

/// Reuse the persisted gateway token, or create a new private one on first
/// start. An explicitly configured bearer token always wins.
fn load_or_create_gateway_token(
    home: &Path,
    configured: Option<Zeroizing<String>>,
) -> HermesResult<Zeroizing<String>> {
    if let Some(token) = configured.filter(|value| !value.trim().is_empty()) {
        return Ok(token);
    }
    hermes_core::ensure_private_dir(home)?;
    let path = home.join(GATEWAY_TOKEN_FILENAME);
    if let Some(token) = read_gateway_token_file(&path)? {
        return Ok(token);
    }
    let token = Zeroizing::new(format!(
        "{}{}",
        SessionId::generate().0.replace('-', ""),
        SessionId::generate().0.replace('-', "")
    ));
    match create_gateway_token_file(&path, token.as_str()) {
        Ok(()) => Ok(token),
        Err(error) if error.kind() == ErrorKind::AlreadyExists => read_gateway_token_file(&path)?
            .ok_or_else(|| {
                HermesError::Security("gateway token disappeared while provisioning".to_owned())
            }),
        Err(error) => Err(error.into()),
    }
}

/// Validate the effective gateway bind address and its authentication policy.
///
/// Loopback binds may use the private `gateway.token` that
/// [`serve_gateway_loaded`] provisions before listening. A non-loopback bind
/// must have an explicitly configured `HERMES_GATEWAY_BEARER_TOKEN`; there is
/// no unauthenticated escape hatch. This runs before any profile directory is
/// created or database is opened.
fn validate_gateway_bind_auth(config: &GatewayConfig, secrets: &SecretScope) -> HermesResult<()> {
    let address = config.bind.parse::<std::net::IpAddr>().map_err(|error| {
        HermesError::Config(format!(
            "invalid gateway bind address '{}': {error}",
            config.bind
        ))
    })?;
    if address.is_loopback() {
        return Ok(());
    }
    if secrets
        .get("HERMES_GATEWAY_BEARER_TOKEN")
        .is_some_and(|token| !token.trim().is_empty())
    {
        return Ok(());
    }
    Err(HermesError::Security(format!(
        "refusing unauthenticated non-loopback gateway bind on {address}; configure HERMES_GATEWAY_BEARER_TOKEN"
    )))
}

/// Start the shared HTTP/WebSocket/Webhook gateway and cron scheduler until Ctrl+C.
pub(crate) async fn serve_gateway(
    cli: &Cli,
    bind: Option<&str>,
    port: Option<u16>,
    web_dist_dir: Option<PathBuf>,
    strict_session_create: bool,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    // A gateway or dashboard server started from inside a marked worker
    // outlives that worker: return this process to a service's OOM score
    // before it spawns any children (both `gateway serve` and `web serve`
    // start here, before cron workers and platform pollers exist).
    hermes_terminal::worker_limits::worker_oom_score_policy().reset_service_score();
    let environment = Environment::load(cli)?;
    serve_gateway_loaded(
        cli,
        bind,
        port,
        web_dist_dir,
        strict_session_create,
        &environment,
        printer,
    )
    .await
    .map_err(|err| redact_cli_error(err, &environment.secrets))
}

fn resolve_gateway_listen_config(
    gateway: hermes_core::GatewayConfig,
    secrets: &SecretScope,
    bind: Option<&str>,
    port: Option<u16>,
) -> HermesResult<hermes_core::GatewayConfig> {
    let mut config = apply_gateway_env_settings(gateway, secrets);
    if let Some(bind) = bind {
        if bind.trim().is_empty() {
            return Err(HermesError::Validation(
                "gateway bind address must not be empty".to_owned(),
            ));
        }
        bind.clone_into(&mut config.bind);
    }
    if let Some(port) = port {
        config.port = port;
    }
    config_port_is_valid(config.port)?;
    validate_gateway_bind_auth(&config, secrets)?;
    Ok(config)
}

/// The turn registry every served gateway surface shares: fresh turns hold
/// behind the session's in-flight compression lease in `store`.
fn gateway_turn_controls(store: &Arc<StateStore>) -> Arc<TurnControls> {
    Arc::new(TurnControls::with_store_compression_hold(Arc::clone(store)))
}

/// Build the live gateway cron scheduler with the same executor used by its
/// dispatch loop, so manual dashboard runs share one production execution path.
///
/// `cron_config` carries the profile's `cron.*` settings: `retry_unreachable`
/// decides whether a scheduled run that failed because its model was
/// unreachable is re-run on the automatic ladder.
fn build_gateway_cron_scheduler(
    store: Arc<StateStore>,
    home: &HermesHome,
    secrets: SecretScope,
    cron_config: &CronConfig,
    delivery_queue: Arc<DeliveryQueue>,
    executor: Arc<dyn JobExecutor>,
) -> HermesResult<CronScheduler> {
    Ok(CronScheduler::new(store, 4, MissedRunPolicy::RunOnce)?
        .with_hermes_home(home)
        .with_secret_scope(secrets)
        .with_cron_config(cron_config)
        .with_delivery_queue(delivery_queue)
        .with_executor(executor))
}

async fn serve_gateway_loaded(
    cli: &Cli,
    bind: Option<&str>,
    port: Option<u16>,
    web_dist_dir: Option<PathBuf>,
    strict_session_create: bool,
    environment: &Environment,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let effective_config = environment.effective_config(cli)?;
    let config = resolve_gateway_listen_config(
        effective_config.gateway.clone(),
        environment.secrets.as_ref(),
        bind,
        port,
    )?;
    let approval_broker = Arc::new(GatewayApprovalBroker::new());
    let approval_handler: Arc<dyn ApprovalHandler> =
        if effective_config.approval.mode == ApprovalMode::Yolo {
            Arc::new(AllowAllApprovalHandler)
        } else {
            Arc::clone(&approval_broker) as Arc<dyn ApprovalHandler>
        };
    let (runtime, cron_agent) = environment
        .build_agent_with_cron(cli, approval_handler)
        .await?;
    let a2a = resolve_gateway_a2a(&config, environment.secrets.as_ref())?;
    let delivery_queue = Arc::new(
        DeliveryQueue::open(&environment.home.root().join("delivery-queue"))?
            .with_secret_scope((*environment.secrets).clone()),
    );
    let platform_outbox =
        PlatformOutbox::from_secret_scope(environment.secrets.as_ref())?.map(Arc::new);
    // The exact executor the cron pump uses must also be attached to the shared
    // scheduler so `POST /api/jobs/{id}/run` reuses the live cron agent instead
    // of failing with a missing-executor error.
    let cron_executor: Arc<dyn JobExecutor> = Arc::new(
        AgentJobExecutor::new(&runtime, cron_agent)
            .with_session_authority(crate::app::shared_gateway_cron_session_authority()),
    );
    let cron = Arc::new(build_gateway_cron_scheduler(
        Arc::clone(&runtime.store),
        &environment.home,
        (*environment.secrets).clone(),
        &effective_config.cron,
        Arc::clone(&delivery_queue),
        Arc::clone(&cron_executor),
    )?);
    let (pairing_secret, pairing) = resolve_gateway_pairing(environment)?;
    let coordinator = Arc::new(SessionTurnCoordinator::new());
    let controls = gateway_turn_controls(&runtime.store);
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let telegram_poller = build_gateway_telegram_poller(
        environment,
        &runtime,
        pairing_secret.as_ref(),
        &pairing,
        &approval_broker,
        &coordinator,
        &controls,
        Arc::clone(&delivery_queue),
    )
    .await?;
    let slack_socket = build_gateway_slack_socket_with_native_turns(
        environment.secrets.as_ref(),
        &approval_broker,
        &runtime.agent,
        &controls,
        config.max_inbound_media_bytes,
    )?;
    drop(pairing_secret);
    // Every served gateway requires authentication. A configured bearer token
    // wins; otherwise reuse or create the private per-profile token file.
    let bearer_token = load_or_create_gateway_token(
        environment.home.root(),
        environment.secrets.get("HERMES_GATEWAY_BEARER_TOKEN"),
    )?;
    let state = Arc::new(GatewayState {
        agent: Arc::clone(&runtime.agent),
        store: Arc::clone(&runtime.store),
        cron: Arc::clone(&cron),
        coordinator,
        controls,
        pairing: Arc::clone(&pairing),
        bearer_token: Some(bearer_token),
        webhook_secret: environment.secrets.get("HERMES_GATEWAY_WEBHOOK_SECRET"),
        whatsapp_app_secret: environment.secrets.get("WHATSAPP_APP_SECRET"),
        whatsapp_verify_token: environment.secrets.get("WHATSAPP_VERIFY_TOKEN"),
        msgraph_client_state: environment.secrets.get("MSGRAPH_CLIENT_STATE"),
        matrix_webhook_token: environment.secrets.get("MATRIX_WEBHOOK_TOKEN"),
        mattermost_webhook_token: environment.secrets.get("MATTERMOST_WEBHOOK_TOKEN"),
        signal_webhook_token: environment.secrets.get("SIGNAL_WEBHOOK_TOKEN"),
        google_chat_webhook_token: environment.secrets.get("GOOGLE_CHAT_WEBHOOK_TOKEN"),
        line_channel_secret: environment.secrets.get("LINE_CHANNEL_SECRET"),
        bluebubbles_webhook_token: environment.secrets.get("BLUEBUBBLES_WEBHOOK_TOKEN"),
        ntfy_webhook_token: environment.secrets.get("NTFY_WEBHOOK_TOKEN"),
        dingtalk_webhook_token: environment.secrets.get("DINGTALK_WEBHOOK_TOKEN"),
        feishu_webhook_token: environment.secrets.get("FEISHU_WEBHOOK_TOKEN"),
        wecom_webhook_token: environment.secrets.get("WECOM_WEBHOOK_TOKEN"),
        weixin_webhook_token: environment.secrets.get("WEIXIN_WEBHOOK_TOKEN"),
        qq_webhook_token: environment.secrets.get("QQ_WEBHOOK_TOKEN"),
        sms_webhook_token: environment.secrets.get("SMS_WEBHOOK_TOKEN"),
        email_webhook_token: environment.secrets.get("EMAIL_WEBHOOK_TOKEN"),
        irc_webhook_token: environment.secrets.get("IRC_WEBHOOK_TOKEN"),
        simplex_webhook_token: environment.secrets.get("SIMPLEX_WEBHOOK_TOKEN"),
        home_assistant_webhook_token: environment.secrets.get("HOME_ASSISTANT_WEBHOOK_TOKEN"),
        approval_broker: Some(Arc::clone(&approval_broker)),
        telegram_health: telegram_poller.as_ref().map(|poller| poller.health()),
        web_dist_dir: web_dist_dir.clone(),
        platform_outbox: platform_outbox.clone(),
        config: config.clone(),
    });
    let native_loops = build_gateway_native_loops(environment, &state, &approval_broker)?;
    let telegram_task = telegram_poller.map(|poller| {
        tracing::info!("starting outbound-only Telegram long-polling");
        tokio::spawn(poller.run(shutdown_rx.clone()))
    });
    let slack_task = slack_socket.map(|runner| {
        tracing::info!("starting Slack Socket Mode client");
        let shutdown = shutdown_rx.clone();
        tokio::spawn(async move { runner.run(shutdown).await })
    });
    let cron_task = tokio::spawn(run_gateway_cron_loop(
        cron,
        cron_executor,
        delivery_queue,
        platform_outbox,
        shutdown_rx.clone(),
    ));

    print_gateway_startup_banner(
        printer,
        &config,
        web_dist_dir.as_deref(),
        &environment.secrets,
        &effective_config.mcp_servers,
    )?;
    let hermes_home = Some(environment.home.root().to_path_buf());
    let serve_options = gateway_serve_options(strict_session_create, a2a);
    let server_task =
        spawn_gateway_server(state, hermes_home, shutdown_rx, serve_options, native_loops);
    run_gateway_supervised(
        server_task,
        cron_task,
        telegram_task,
        slack_task,
        shutdown_tx,
        shutdown_signal(),
        GATEWAY_SHUTDOWN_GRACE,
        environment.secrets.as_ref(),
    )
    .await
}

/// Load the supervised native platform loops configured in the profile
/// secrets; a partially configured or invalid loop fails startup closed.
fn build_gateway_native_loops(
    environment: &Environment,
    state: &GatewayState,
    approval_broker: &Arc<GatewayApprovalBroker>,
) -> HermesResult<Option<NativeLoopSupervisor>> {
    let config = NativeLoopConfig::from_secret_scope(environment.secrets.as_ref())?;
    if config.is_empty() {
        return Ok(None);
    }
    let handler = Arc::new(GatewayNativeTurnHandler::new(
        Arc::clone(&state.agent),
        Arc::clone(&state.controls),
        Arc::clone(approval_broker),
    ));
    let senders =
        NativeSenderPolicy::new(Arc::clone(&state.pairing), state.config.allow_from.clone());
    Ok(Some(NativeLoopSupervisor::new(config, handler, senders)))
}

/// Build the production gateway serve options from CLI and profile settings.
pub(crate) fn gateway_serve_options(
    strict_session_create: bool,
    a2a: Option<A2ARuntimeConfig>,
) -> GatewayServeOptions {
    GatewayServeOptions {
        strict_session_create,
        a2a,
    }
}

/// Spawn the shared HTTP/WebSocket/Webhook server, attaching the optional A2A
/// runtime and supervised native platform loops.
fn spawn_gateway_server(
    state: Arc<GatewayState>,
    hermes_home: Option<PathBuf>,
    shutdown: tokio::sync::watch::Receiver<bool>,
    options: GatewayServeOptions,
    native_loops: Option<NativeLoopSupervisor>,
) -> GatewayTaskHandle {
    if let Some(native_loops) = native_loops {
        return tokio::spawn(hermes_gateway::serve_with_native_loops_and_options(
            state,
            hermes_home,
            shutdown,
            options,
            native_loops,
        ));
    }
    tokio::spawn(hermes_gateway::serve_with_options(
        state,
        hermes_home,
        shutdown,
        options,
    ))
}

/// Platform labels the cron pump may route through the live outbox, including
/// the aliases accepted by [`hermes_gateway::PlatformOutbox`].
const CRON_PLATFORM_DELIVERY_TARGETS: &[&str] = &[
    "whatsapp",
    "wa",
    "whats_app",
    "line",
    "line_bot",
    "line_messaging",
];

/// Interval between cron delivery queue flushes.
const CRON_PLATFORM_DELIVERY_INTERVAL: Duration = Duration::from_secs(5);

/// Extra time granted to the cron pump beyond the outbox drain budget.
///
/// The pump must finish awaiting any in-flight receipt and commit the delivery
/// to the durable queue before it is ever aborted, so its join budget is
/// strictly greater than [`PlatformOutbox::shutdown_timeout`].
const CRON_PLATFORM_DELIVERY_SHUTDOWN_HEADROOM: Duration = Duration::from_secs(1);

/// Run the cron scheduler until gateway shutdown, optionally alongside the
/// platform outbox delivery pump.
///
/// Once shutdown starts no new cron deliveries are scheduled. The live outbox
/// then stops accepting new enqueues while it still drains already-queued cron
/// deliveries, so an in-flight [`PlatformOutboxCronSink`] receipt can resolve
/// and the pump can mark the item delivered before its join deadline expires.
async fn run_gateway_cron_loop(
    cron: Arc<CronScheduler>,
    executor: Arc<dyn JobExecutor>,
    delivery_queue: Arc<DeliveryQueue>,
    platform_outbox: Option<Arc<PlatformOutbox>>,
    shutdown: tokio::sync::watch::Receiver<bool>,
) -> HermesResult<()> {
    let platform_pump = platform_outbox.as_ref().map(|outbox| {
        tracing::info!("starting platform outbox cron delivery pump");
        tokio::spawn(run_platform_cron_delivery_pump(
            delivery_queue,
            Arc::clone(outbox),
            shutdown.clone(),
        ))
    });
    let result = cron
        .run_loop(executor, Duration::from_secs(5), shutdown)
        .await;
    if let (Some(outbox), Some(mut pump)) = (platform_outbox, platform_pump) {
        let drain_budget =
            PlatformOutbox::shutdown_timeout() + CRON_PLATFORM_DELIVERY_SHUTDOWN_HEADROOM;
        let ((), pump_outcome) = tokio::join!(
            outbox.shutdown(),
            tokio::time::timeout(drain_budget, &mut pump),
        );
        if pump_outcome.is_err() {
            pump.abort();
            let _ = pump.await;
        }
    }
    result
}

/// Drain WhatsApp/LINE cron deliveries through the live platform outbox until
/// the shared gateway shutdown signal fires.
async fn run_platform_cron_delivery_pump(
    queue: Arc<DeliveryQueue>,
    outbox: Arc<PlatformOutbox>,
    mut shutdown: tokio::sync::watch::Receiver<bool>,
) {
    let sink = PlatformOutboxCronSink::new(outbox);
    let mut ticker = tokio::time::interval(CRON_PLATFORM_DELIVERY_INTERVAL);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            () = wait_for_platform_pump_shutdown(&mut shutdown) => break,
            _ = ticker.tick() => {}
        }
        let now = OffsetDateTime::now_utc().unix_timestamp();
        match queue
            .flush_due_for_platforms(now, &sink, CRON_PLATFORM_DELIVERY_TARGETS)
            .await
        {
            Ok(report)
                if report.delivered > 0 || report.retried > 0 || report.dead_lettered > 0 =>
            {
                tracing::info!(
                    delivered = report.delivered,
                    retried = report.retried,
                    dead_lettered = report.dead_lettered,
                    "platform cron delivery flush completed"
                );
            }
            Ok(_) => {}
            Err(_) => {
                tracing::warn!("platform cron delivery flush failed");
            }
        }
    }
}

async fn wait_for_platform_pump_shutdown(shutdown: &mut tokio::sync::watch::Receiver<bool>) {
    loop {
        if *shutdown.borrow_and_update() {
            break;
        }
        if shutdown.changed().await.is_err() {
            break;
        }
    }
}

pub(crate) fn print_gateway_startup_banner(
    printer: &mut Printer<'_>,
    config: &hermes_core::GatewayConfig,
    web_dist_dir: Option<&std::path::Path>,
    secrets: &SecretScope,
    mcp_servers: &BTreeMap<String, hermes_core::McpServerConfig>,
) -> HermesResult<()> {
    if printer.json {
        return Ok(());
    }
    let safe_bind = scrub_cli_text(&config.bind, secrets, true);
    if let Some(dir) = web_dist_dir {
        printer.line(&format!(
            "Starting Hermes gateway + Web Dashboard ({}) on {}:{}; press Ctrl+C to stop.",
            scrub_cli_text(&dir.display().to_string(), secrets, true),
            safe_bind,
            config.port
        ))?;
    } else {
        printer.line(&format!(
            "Starting Hermes gateway on {}:{}; press Ctrl+C to stop.",
            safe_bind, config.port
        ))?;
    }
    // The gateway process connects these servers; this client never does, so
    // the banner reports the configured connection state instead of probing a
    // connection that cannot exist here. Every line is secret-scrubbed again
    // on the way out, even though the summary already omits credentials.
    for line in hermes_tools::mcp::gateway_mcp_banner_lines(
        mcp_servers,
        hermes_tools::mcp::MCP_BANNER_MAX_ENTRIES,
    ) {
        printer.line(&scrub_cli_text(&line, secrets, true))?;
    }
    Ok(())
}

/// Resolve the first shutdown signal: Ctrl+C, or `SIGTERM` where supported.
async fn shutdown_signal() -> std::io::Result<()> {
    platform_shutdown_signal().await
}

#[cfg(unix)]
async fn platform_shutdown_signal() -> std::io::Result<()> {
    let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    tokio::select! {
        result = tokio::signal::ctrl_c() => result,
        _ = sigterm.recv() => Ok(()),
    }
}

#[cfg(not(unix))]
async fn platform_shutdown_signal() -> std::io::Result<()> {
    tokio::signal::ctrl_c().await
}

/// Shared grace period allowed for gateway tasks to drain once shutdown starts.
const GATEWAY_SHUTDOWN_GRACE: Duration = Duration::from_secs(10);

/// Bounded grace period spent awaiting aborted tasks after `GATEWAY_SHUTDOWN_GRACE`.
const GATEWAY_ABORT_GRACE: Duration = Duration::from_millis(500);

type GatewayTaskHandle = tokio::task::JoinHandle<HermesResult<()>>;
type GatewayTaskOutcome = Result<HermesResult<()>, tokio::task::JoinError>;

async fn run_gateway_supervised<F>(
    server_task: GatewayTaskHandle,
    cron_task: GatewayTaskHandle,
    mut telegram_task: Option<GatewayTaskHandle>,
    mut slack_task: Option<GatewayTaskHandle>,
    shutdown_tx: tokio::sync::watch::Sender<bool>,
    signal: F,
    grace: Duration,
    secrets: &SecretScope,
) -> HermesResult<()>
where
    F: std::future::Future<Output = std::io::Result<()>>,
{
    let mut server_task = Some(server_task);
    let mut cron_task = Some(cron_task);
    let mut first_error = None;

    tokio::select! {
        biased;
        signal_result = signal => {
            if let Err(error) = signal_result {
                record_gateway_error(&mut first_error, Some(HermesError::from(error)), secrets);
            }
        }
        outcome = join_optional_task(&mut server_task) => {
            let shutdown_requested = *shutdown_tx.borrow();
            record_gateway_error(
                &mut first_error,
                classify_gateway_task_exit("gateway server", outcome, shutdown_requested),
                secrets,
            );
        }
        outcome = join_optional_task(&mut cron_task) => {
            let shutdown_requested = *shutdown_tx.borrow();
            record_gateway_error(
                &mut first_error,
                classify_gateway_task_exit("cron scheduler", outcome, shutdown_requested),
                secrets,
            );
        }
        outcome = join_optional_task(&mut telegram_task) => {
            let shutdown_requested = *shutdown_tx.borrow();
            record_gateway_error(
                &mut first_error,
                classify_gateway_task_exit("Telegram poller", outcome, shutdown_requested),
                secrets,
            );
        }
        outcome = join_optional_task(&mut slack_task) => {
            let shutdown_requested = *shutdown_tx.borrow();
            record_gateway_error(
                &mut first_error,
                classify_gateway_task_exit("Slack Socket Mode client", outcome, shutdown_requested),
                secrets,
            );
        }
    }

    let _ = shutdown_tx.send(true);
    let deadline = tokio::time::Instant::now().checked_add(grace);
    let mut aborted = Vec::new();
    for (name, task) in [
        ("gateway server", server_task),
        ("cron scheduler", cron_task),
        ("Telegram poller", telegram_task),
        ("Slack Socket Mode client", slack_task),
    ] {
        let Some(mut handle) = task else {
            continue;
        };
        if handle.is_finished() {
            record_gateway_error(
                &mut first_error,
                classify_gateway_task_exit(name, handle.await, true),
                secrets,
            );
            continue;
        }
        let waited = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, &mut handle).await.ok(),
            None => Some((&mut handle).await),
        };
        if let Some(outcome) = waited {
            record_gateway_error(
                &mut first_error,
                classify_gateway_task_exit(name, outcome, true),
                secrets,
            );
        } else {
            handle.abort();
            aborted.push(handle);
            record_gateway_error(
                &mut first_error,
                Some(HermesError::Protocol(format!(
                    "{name} task did not exit within {}ms shutdown grace period",
                    grace.as_millis()
                ))),
                secrets,
            );
        }
    }

    if !aborted.is_empty() {
        let abort_deadline = tokio::time::Instant::now().checked_add(GATEWAY_ABORT_GRACE);
        for handle in aborted {
            if let Some(abort_deadline) = abort_deadline {
                let _ = tokio::time::timeout_at(abort_deadline, handle).await;
            } else {
                let _ = handle.await;
            }
        }
    }

    match first_error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

async fn join_optional_task(task: &mut Option<GatewayTaskHandle>) -> GatewayTaskOutcome {
    match task.as_mut() {
        Some(handle) => {
            let outcome = handle.await;
            *task = None;
            outcome
        }
        None => std::future::pending().await,
    }
}

fn classify_gateway_task_exit(
    name: &str,
    outcome: GatewayTaskOutcome,
    shutdown_requested: bool,
) -> Option<HermesError> {
    match outcome {
        Ok(Ok(())) if shutdown_requested => None,
        Ok(Ok(())) => Some(HermesError::Protocol(format!(
            "{name} task exited unexpectedly"
        ))),
        Ok(Err(error)) => Some(error),
        Err(error) => Some(HermesError::Protocol(format!(
            "{name} task failed: {error}"
        ))),
    }
}

fn record_gateway_error(
    slot: &mut Option<HermesError>,
    error: Option<HermesError>,
    secrets: &SecretScope,
) {
    if let Some(error) = error {
        if slot.is_some() {
            let redacted = redact_cli_error(error, secrets);
            tracing::warn!(%redacted, "additional gateway shutdown error");
        } else {
            *slot = Some(error);
        }
    }
}

fn config_port_is_valid(port: u16) -> HermesResult<()> {
    if port == 0 {
        Err(HermesError::Validation(
            "gateway port must be non-zero".to_owned(),
        ))
    } else {
        Ok(())
    }
}

fn resolve_pairing_secret(environment: &Environment) -> HermesResult<impl AsRef<[u8]>> {
    if let Some(secret) = environment.secrets.get("HERMES_PAIRING_SECRET") {
        return Ok(secret);
    }
    let mut generated = SecretScope::in_memory();
    generated.set(
        "HERMES_PAIRING_SECRET",
        format!("{}:{}", SessionId::generate(), SessionId::generate()),
    )?;
    generated
        .get("HERMES_PAIRING_SECRET")
        .ok_or_else(|| HermesError::Security("generated pairing secret is unavailable".to_owned()))
}

fn resolve_gateway_pairing(
    environment: &Environment,
) -> HermesResult<(impl AsRef<[u8]>, Arc<Mutex<PairingGate>>)> {
    let secret = resolve_pairing_secret(environment)?;
    let gate = build_pairing_gate_from_secret(secret.as_ref())?;
    Ok((secret, Arc::new(Mutex::new(gate))))
}

fn build_pairing_gate_from_secret(secret: &[u8]) -> HermesResult<PairingGate> {
    PairingGate::new(secret.to_vec())
}

/// Resolve the health-check dial host from a configured gateway bind address.
///
/// Rejects control, bidi, and whitespace characters (which could otherwise
/// inject HTTP headers into the raw health request) and normalizes unspecified
/// IPv4/IPv6 binds to their loopback equivalents so health checks never leave
/// the local machine. IPv6 literals are returned without brackets.
fn gateway_health_host(bind: &str) -> HermesResult<String> {
    let trimmed = bind.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "gateway bind address must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(|character| {
        character.is_control() || is_bidi_char(character) || character.is_whitespace()
    }) {
        return Err(HermesError::Validation(
            "gateway bind address must not contain control, bidi, or whitespace characters"
                .to_owned(),
        ));
    }
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(trimmed);
    match unbracketed.parse::<std::net::IpAddr>() {
        Ok(address) if address.is_unspecified() => Ok(match address {
            std::net::IpAddr::V4(_) => "127.0.0.1".to_owned(),
            std::net::IpAddr::V6(_) => "::1".to_owned(),
        }),
        _ => Ok(unbracketed.to_owned()),
    }
}

/// Validate a resolved health-check target before the raw HTTP request is sent.
///
/// The URL is checked against [`SsrfPolicy`] with private networks allowed
/// (gateways bind locally by default), and the target must additionally be
/// loopback so the health check can never act as a client for non-local hosts.
fn validate_gateway_health_target(host: &str, port: u16) -> HermesResult<()> {
    let host_header = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_owned()
    };
    let target = format!("http://{host_header}:{port}/healthz");
    SsrfPolicy::validate_url(&target, true).map_err(|_| {
        HermesError::Security("gateway health target rejected by SSRF policy".to_owned())
    })?;
    let unbracketed = host
        .strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(host);
    let is_loopback = match unbracketed.parse::<std::net::IpAddr>() {
        Ok(address) => address.to_canonical().is_loopback(),
        Err(_) => unbracketed.eq_ignore_ascii_case("localhost"),
    };
    if !is_loopback {
        return Err(HermesError::Security(
            "gateway health checks support loopback bind addresses only".to_owned(),
        ));
    }
    Ok(())
}

async fn gateway_health(cli: &Cli, printer: &mut Printer<'_>) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    gateway_health_loaded(&environment, cli, printer)
        .await
        .map_err(|err| redact_cli_error(err, &environment.secrets))
}

async fn gateway_health_loaded(
    environment: &Environment,
    cli: &Cli,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let config = environment.effective_config(cli)?.gateway;
    config_port_is_valid(config.port)?;
    let host = gateway_health_host(&config.bind)?;
    validate_gateway_health_target(&host, config.port)?;
    let host_header = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.clone()
    };
    let response = tokio::time::timeout(Duration::from_secs(3), async move {
        let mut stream = TcpStream::connect((host.as_str(), config.port)).await?;
        let request = format!(
            "GET /healthz HTTP/1.1\r\nHost: {host_header}\r\nConnection: close\r\nAccept: application/json\r\n\r\n"
        );
        stream.write_all(request.as_bytes()).await?;
        let mut limited = stream.take(64 * 1024);
        let mut bytes = Vec::new();
        limited.read_to_end(&mut bytes).await?;
        Ok::<Vec<u8>, HermesError>(bytes)
    })
    .await
    .map_err(|_| HermesError::Timeout("gateway health check timed out".to_owned()))??;
    let response = String::from_utf8(response)
        .map_err(|_| HermesError::Protocol("gateway returned non-UTF-8 health data".to_owned()))?;
    let (head, body) = response.split_once("\r\n\r\n").ok_or_else(|| {
        HermesError::Protocol("gateway returned a malformed HTTP response".to_owned())
    })?;
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|status| status.parse::<u16>().ok())
        .ok_or_else(|| {
            HermesError::Protocol("gateway response lacked an HTTP status".to_owned())
        })?;
    if !(200..300).contains(&status) {
        return Err(HermesError::Provider(format!(
            "gateway health endpoint returned HTTP {status}"
        )));
    }
    let health: Value = serde_json::from_str(body).unwrap_or_else(|_| json!({ "raw": body }));
    let mut value = json!({ "status": "ok", "http_status": status, "health": health });
    redact_value(&mut value, &environment.secrets, None);
    if printer.json {
        printer.value(&value)
    } else {
        printer.text(&scrub_cli_text(body, &environment.secrets, false))
    }
}

async fn run_acp(cli: &Cli) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    run_acp_loaded(cli, &environment)
        .await
        .map_err(|err| redact_cli_error(err, &environment.secrets))
}

async fn run_acp_loaded(cli: &Cli, environment: &Environment) -> HermesResult<()> {
    let runtime = environment.build_agent(cli).await?;
    let reader = tokio::io::BufReader::new(tokio::io::stdin());
    let writer = tokio::io::stdout();
    hermes_gateway::serve_acp_io_with_secrets(
        reader,
        writer,
        runtime.agent,
        runtime.store,
        Some(Arc::clone(&environment.secrets)),
    )
    .await
}

fn run_mcp(cli: &Cli, command: &McpCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    match command {
        McpCommand::List => run_mcp_list(cli, printer),
        McpCommand::Add(args) => run_mcp_add(cli, args, printer),
        McpCommand::Remove { name } => run_mcp_remove(cli, name, printer),
        McpCommand::Pin { name, tool, sha256 } => run_mcp_pin(cli, name, tool, sha256, printer),
        McpCommand::Unpin { name, tool } => run_mcp_unpin(cli, name, tool, printer),
    }
}

fn validate_mcp_server_name(raw: &str) -> HermesResult<String> {
    let trimmed = validate_strict_identifier(raw, "MCP server name")?;
    if trimmed == "."
        || trimmed == ".."
        || !trimmed
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return Err(HermesError::Validation(
            "invalid MCP server name: expected 1..=128 ASCII [A-Za-z0-9_.-] characters".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

fn validate_mcp_transport(raw: &str) -> HermesResult<String> {
    let trimmed = validate_strict_identifier(raw, "transport")?;
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "stdio" | "http" | "https" | "sse" => Ok(lower),
        _ => Err(HermesError::Validation(
            "invalid MCP transport: expected stdio, http, https, or sse".to_owned(),
        )),
    }
}

fn validate_mcp_command(raw: &str) -> HermesResult<String> {
    if raw
        .chars()
        .any(|character| character.is_control() || is_bidi_char(character))
    {
        return Err(HermesError::Validation(
            "MCP command must not contain control or bidi characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "MCP command must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > MAX_MCP_COMMAND_BYTES {
        return Err(HermesError::Validation(format!(
            "MCP command must be at most {MAX_MCP_COMMAND_BYTES} bytes"
        )));
    }
    Ok(trimmed.to_owned())
}

fn validate_mcp_args(args: &[String]) -> HermesResult<Vec<String>> {
    if args.len() > MAX_MCP_ARGS {
        return Err(HermesError::Validation(format!(
            "MCP server accepts at most {MAX_MCP_ARGS} arguments"
        )));
    }
    for arg in args {
        if arg.len() > MAX_MCP_ARG_BYTES {
            return Err(HermesError::Validation(format!(
                "MCP argument must be at most {MAX_MCP_ARG_BYTES} bytes"
            )));
        }
        if arg
            .chars()
            .any(|character| character.is_control() || is_bidi_char(character))
        {
            return Err(HermesError::Validation(
                "MCP argument must not contain control or bidi characters".to_owned(),
            ));
        }
    }
    Ok(args.to_vec())
}

fn is_loopback_host(host: Option<&str>) -> bool {
    let Some(host) = host else {
        return false;
    };
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let unbracketed = host
        .strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(host);
    unbracketed
        .parse::<std::net::IpAddr>()
        .is_ok_and(|addr| addr.to_canonical().is_loopback())
}

fn validate_mcp_url(raw: &str, transport: &str, allow_private: bool) -> HermesResult<String> {
    if raw
        .chars()
        .any(|character| character.is_control() || is_bidi_char(character))
    {
        return Err(HermesError::Validation(
            "MCP endpoint URL must not contain control or bidi characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_MCP_URL_BYTES {
        return Err(HermesError::Validation(format!(
            "MCP endpoint URL must be 1..={MAX_MCP_URL_BYTES} bytes"
        )));
    }
    if trimmed.chars().any(char::is_whitespace) {
        return Err(HermesError::Validation(
            "MCP endpoint URL must not contain whitespace".to_owned(),
        ));
    }
    let parsed = SsrfPolicy::validate_url(trimmed, allow_private).map_err(|_| {
        HermesError::Security("MCP endpoint URL rejected by SSRF policy".to_owned())
    })?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(HermesError::Validation(
            "MCP endpoint URL must not contain embedded credentials".to_owned(),
        ));
    }
    if parsed.query().is_some()
        || parsed.fragment().is_some()
        || trimmed.contains('?')
        || trimmed.contains('#')
    {
        return Err(HermesError::Validation(
            "MCP endpoint URL must not contain a query string or fragment".to_owned(),
        ));
    }
    let allows_plaintext = parsed.scheme() == "http"
        && matches!(transport, "http" | "sse")
        && allow_private
        && is_loopback_host(parsed.host_str());
    if parsed.scheme() != "https" && !allows_plaintext {
        return Err(HermesError::Validation(
            "MCP endpoint URL must use https (plaintext http is only permitted for loopback with --allow-private)"
                .to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

fn validate_mcp_bearer_token_env(raw: &str) -> HermesResult<String> {
    let trimmed = validate_strict_identifier(raw, "bearer_token_env")?;
    let valid = trimmed
        .bytes()
        .next()
        .is_some_and(|byte| byte.is_ascii_uppercase() || byte == b'_')
        && trimmed
            .bytes()
            .skip(1)
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_');
    if !valid {
        return Err(HermesError::Validation(
            "invalid bearer_token_env: expected 1..=128 ASCII [A-Z_][A-Z0-9_]* characters"
                .to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

fn validate_mcp_pin_sha256(raw: &str) -> HermesResult<String> {
    let trimmed = validate_strict_identifier(raw, "sha256")?;
    let hex_part = trimmed
        .strip_prefix("sha256:")
        .or_else(|| trimmed.strip_prefix("SHA256:"))
        .unwrap_or(trimmed);
    if hex_part.len() != 64 || !hex_part.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(HermesError::Validation(
            "invalid sha256 digest: expected 64 ASCII hex characters (optional sha256: prefix)"
                .to_owned(),
        ));
    }
    Ok(hex_part.to_ascii_lowercase())
}

fn validate_mcp_config_entry(
    config: &HermesConfig,
    name: &str,
    server: &McpServerConfig,
) -> HermesResult<()> {
    // Probe with `enabled = true` because `HermesConfig::validate` skips disabled MCP entries.
    let mut probe = config.clone();
    let mut enabled_server = server.clone();
    enabled_server.enabled = true;
    probe.mcp_servers.insert(name.to_owned(), enabled_server);
    probe.validate().map_err(|_| {
        HermesError::Validation(
            "MCP server configuration rejected (check transport and bearer_token_env allowlist)"
                .to_owned(),
        )
    })
}

fn save_mcp_config(environment: &Environment, config: &HermesConfig) -> HermesResult<()> {
    config
        .validate()
        .map_err(|_| HermesError::Validation("MCP server configuration is invalid".to_owned()))?;
    reject_symlink_or_nonregular_file(&environment.home.config_file(), "config file")?;
    environment
        .save_config(config)
        .map_err(|err| redact_cli_error(err, &environment.secrets))
}

fn run_mcp_list(cli: &Cli, printer: &mut Printer<'_>) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    run_mcp_list_loaded(&environment, printer)
        .map_err(|err| redact_cli_error(err, &environment.secrets))
}

fn run_mcp_list_loaded(environment: &Environment, printer: &mut Printer<'_>) -> HermesResult<()> {
    let servers: Vec<Value> = environment
        .config
        .mcp_servers
        .iter()
        .map(|(name, server)| {
            json!({
                "name": name,
                "transport": server.transport,
                "enabled": server.enabled,
                "has_command": server.command.is_some(),
                "argument_count": server.args.len(),
                "has_endpoint": server.url.is_some(),
                "pinned_tool_count": server.pinned_tool_hashes.len(),
            })
        })
        .collect();
    if printer.json {
        printer.value(&json!({ "count": servers.len(), "servers": servers }))
    } else if servers.is_empty() {
        printer.line("No MCP servers configured.")
    } else {
        for (name, server) in &environment.config.mcp_servers {
            printer.line(&format!(
                "{:<24} {:<8} {}  {} argument(s), {} pinned tool(s)",
                name,
                server.transport,
                if server.enabled {
                    "enabled"
                } else {
                    "disabled"
                },
                server.args.len(),
                server.pinned_tool_hashes.len()
            ))?;
        }
        Ok(())
    }
}

fn run_mcp_add(cli: &Cli, args: &McpAddArguments, printer: &mut Printer<'_>) -> HermesResult<()> {
    let _active = validate_active_profile_arg(cli)?;
    let name = validate_mcp_server_name(&args.name)?;
    let transport = validate_mcp_transport(&args.transport)?;
    let is_stdio = transport == "stdio";
    let (command, command_args, url) = if is_stdio {
        if args.url.is_some() {
            return Err(HermesError::Validation(
                "--url is not allowed for stdio transport".to_owned(),
            ));
        }
        let raw_command = args.command.as_deref().ok_or_else(|| {
            HermesError::Validation("--command is required for stdio transport".to_owned())
        })?;
        let command = validate_mcp_command(raw_command)?;
        let validated_args = validate_mcp_args(&args.args)?;
        (Some(command), validated_args, None)
    } else {
        if args.command.is_some() || !args.args.is_empty() {
            return Err(HermesError::Validation(
                "--command and --arg are not allowed for HTTP/HTTPS/SSE transport".to_owned(),
            ));
        }
        let raw_url = args.url.as_deref().ok_or_else(|| {
            HermesError::Validation("--url is required for HTTP/HTTPS/SSE transport".to_owned())
        })?;
        let validated_url = validate_mcp_url(raw_url, &transport, args.allow_private)?;
        (None, Vec::new(), Some(validated_url))
    };
    let bearer_token_env = args
        .bearer_token_env
        .as_deref()
        .map(validate_mcp_bearer_token_env)
        .transpose()?;

    let server = McpServerConfig {
        transport,
        command,
        args: command_args,
        url,
        bearer_token_env,
        require_pinned_tools: args.require_pinned_tools,
        enabled: !args.disabled,
        allow_private: args.allow_private,
        ..McpServerConfig::default()
    };

    let environment =
        Environment::load(cli).map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))?;
    run_mcp_add_loaded(&environment, &name, &server, args.overwrite, printer)
        .map_err(|err| redact_cli_error(err, &environment.secrets))
}

fn run_mcp_add_loaded(
    environment: &Environment,
    name: &str,
    server: &McpServerConfig,
    overwrite: bool,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let mut config = environment.config.clone();
    let existed = config.mcp_servers.contains_key(name);
    if existed && !overwrite {
        return Err(HermesError::Conflict(
            "MCP server already exists (pass --overwrite to replace)".to_owned(),
        ));
    }
    if !existed && config.mcp_servers.len() >= MAX_MCP_SERVERS {
        return Err(HermesError::Validation(format!(
            "cannot configure more than {MAX_MCP_SERVERS} MCP servers"
        )));
    }
    validate_mcp_config_entry(&config, name, server)?;
    config.mcp_servers.insert(name.to_owned(), server.clone());
    save_mcp_config(environment, &config)?;

    let action = if existed { "updated" } else { "added" };
    let safe_name = scrub_cli_text(name, &environment.secrets, true);
    if printer.json {
        printer.value(&json!({
            "action": action,
            "name": safe_name,
            "transport": server.transport,
            "enabled": server.enabled,
            "has_command": server.command.is_some(),
            "argument_count": server.args.len(),
            "has_endpoint": server.url.is_some(),
            "allow_private": server.allow_private,
            "require_pinned_tools": server.require_pinned_tools,
        }))
    } else {
        printer.line(&format!(
            "{action} MCP server {safe_name} (transport={}, enabled={}, args={}, has_endpoint={}).",
            server.transport,
            server.enabled,
            server.args.len(),
            server.url.is_some()
        ))
    }
}

fn run_mcp_remove(cli: &Cli, raw_name: &str, printer: &mut Printer<'_>) -> HermesResult<()> {
    let _active = validate_active_profile_arg(cli)?;
    let name = validate_mcp_server_name(raw_name)?;
    let environment =
        Environment::load(cli).map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))?;
    run_mcp_remove_loaded(&environment, &name, printer)
        .map_err(|err| redact_cli_error(err, &environment.secrets))
}

fn run_mcp_remove_loaded(
    environment: &Environment,
    name: &str,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let mut config = environment.config.clone();
    if config.mcp_servers.remove(name).is_none() {
        return Err(HermesError::NotFound("MCP server not found".to_owned()));
    }
    save_mcp_config(environment, &config)?;
    let safe_name = scrub_cli_text(name, &environment.secrets, true);
    if printer.json {
        printer.value(&json!({
            "action": "removed",
            "name": safe_name,
            "removed": true,
        }))
    } else {
        printer.line(&format!("Removed MCP server {safe_name}."))
    }
}

fn run_mcp_pin(
    cli: &Cli,
    raw_name: &str,
    raw_tool: &str,
    raw_sha256: &str,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let _active = validate_active_profile_arg(cli)?;
    let name = validate_mcp_server_name(raw_name)?;
    let tool = validate_strict_identifier(raw_tool, "tool name")?.to_owned();
    let sha256 = validate_mcp_pin_sha256(raw_sha256)?;
    let environment =
        Environment::load(cli).map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))?;
    run_mcp_pin_loaded(&environment, &name, &tool, &sha256, printer)
        .map_err(|err| redact_cli_error(err, &environment.secrets))
}

fn run_mcp_pin_loaded(
    environment: &Environment,
    name: &str,
    tool: &str,
    sha256: &str,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let mut config = environment.config.clone();
    let Some(server) = config.mcp_servers.get(name).cloned() else {
        return Err(HermesError::NotFound("MCP server not found".to_owned()));
    };
    let mut updated = server;
    if !updated.pinned_tool_hashes.contains_key(tool)
        && updated.pinned_tool_hashes.len() >= MAX_MCP_SERVER_PINS
    {
        return Err(HermesError::Validation(format!(
            "cannot pin more than {MAX_MCP_SERVER_PINS} tools per MCP server"
        )));
    }
    updated
        .pinned_tool_hashes
        .insert(tool.to_owned(), sha256.to_owned());
    validate_mcp_config_entry(&config, name, &updated)?;
    let pinned_count = updated.pinned_tool_hashes.len();
    config.mcp_servers.insert(name.to_owned(), updated);
    save_mcp_config(environment, &config)?;
    let safe_name = scrub_cli_text(name, &environment.secrets, true);
    let safe_tool = scrub_cli_text(tool, &environment.secrets, true);
    if printer.json {
        printer.value(&json!({
            "action": "pinned",
            "name": safe_name,
            "tool": safe_tool,
            "sha256": sha256,
            "pinned_tool_count": pinned_count,
        }))
    } else {
        printer.line(&format!(
            "Pinned tool {safe_tool} on MCP server {safe_name} ({pinned_count} pinned tool(s))."
        ))
    }
}

fn run_mcp_unpin(
    cli: &Cli,
    raw_name: &str,
    raw_tool: &str,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let _active = validate_active_profile_arg(cli)?;
    let name = validate_mcp_server_name(raw_name)?;
    let tool = validate_strict_identifier(raw_tool, "tool name")?.to_owned();
    let environment =
        Environment::load(cli).map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))?;
    run_mcp_unpin_loaded(&environment, &name, &tool, printer)
        .map_err(|err| redact_cli_error(err, &environment.secrets))
}

fn run_mcp_unpin_loaded(
    environment: &Environment,
    name: &str,
    tool: &str,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let mut config = environment.config.clone();
    let Some(server) = config.mcp_servers.get_mut(name) else {
        return Err(HermesError::NotFound("MCP server not found".to_owned()));
    };
    if server.pinned_tool_hashes.remove(tool).is_none() {
        return Err(HermesError::NotFound(
            "pinned tool not found on MCP server".to_owned(),
        ));
    }
    let pinned_count = server.pinned_tool_hashes.len();
    save_mcp_config(environment, &config)?;
    let safe_name = scrub_cli_text(name, &environment.secrets, true);
    let safe_tool = scrub_cli_text(tool, &environment.secrets, true);
    if printer.json {
        printer.value(&json!({
            "action": "unpinned",
            "name": safe_name,
            "tool": safe_tool,
            "pinned_tool_count": pinned_count,
        }))
    } else {
        printer.line(&format!(
            "Unpinned tool {safe_tool} from MCP server {safe_name} ({pinned_count} pinned tool(s))."
        ))
    }
}

fn run_setup(cli: &Cli, printer: &mut Printer<'_>) -> HermesResult<()> {
    let _active = validate_active_profile_arg(cli)?;
    run_setup_loaded(cli, printer).map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))
}

fn run_setup_loaded(cli: &Cli, printer: &mut Printer<'_>) -> HermesResult<()> {
    let home = resolve_home(cli)?;
    home.ensure_layout()?;
    reject_symlink_or_nonregular_file(&home.config_file(), "config file")?;
    reject_symlink_or_nonregular_file(&home.db_file(), "database file")?;
    let config_created = !home.config_file().exists();
    if config_created {
        HermesConfig::default().save_atomic(&home.config_file())?;
    } else {
        hermes_core::config::migrate_config_file(&home.config_file())?;
        HermesConfig::load(&home.config_file())?;
    }
    let store = StateStore::open(&home.db_file())?;
    store.list_sessions(1, 0)?;
    let value = json!({
        "home": home.display_path(),
        "config": home.config_file(),
        "database": home.db_file(),
        "config_created": config_created,
        "database_verified": true,
    });
    if printer.json {
        printer.value(&value)
    } else {
        let secrets = SecretScope::in_memory();
        printer.line(&format!(
            "Hermes profile '{}' is ready.",
            scrub_cli_text(home.profile(), &secrets, true)
        ))?;
        printer.line(&format!(
            "Home: {}",
            scrub_cli_text(&home.display_path(), &secrets, true)
        ))?;
        printer.line(&format!(
            "Config: {}{}",
            scrub_cli_text(&home.config_file().display().to_string(), &secrets, true),
            if config_created {
                " (created)"
            } else {
                " (verified)"
            }
        ))?;
        printer.line(&format!(
            "Database: {} (verified)",
            scrub_cli_text(&home.db_file().display().to_string(), &secrets, true)
        ))
    }
}

fn run_theme(cli: &Cli, command: &ThemeCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    run_theme_loaded(cli, command, &environment, printer)
        .map_err(|err| redact_cli_error(err, &environment.secrets))
}

fn run_theme_loaded(
    cli: &Cli,
    command: &ThemeCommand,
    environment: &Environment,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    match command {
        ThemeCommand::List => {
            let selected = selected_theme(cli, &environment.config);
            let themes = [
                ThemeName::Dark,
                ThemeName::Light,
                ThemeName::HighContrastDark,
                ThemeName::HighContrastLight,
            ];
            if printer.json {
                printer.value(&json!({
                    "selected": selected.as_str(),
                    "themes": themes.map(ThemeName::as_str),
                }))
            } else {
                for theme in themes {
                    printer.line(&format!(
                        "{} {}{}",
                        if theme == selected { "*" } else { " " },
                        theme.as_str(),
                        match theme {
                            ThemeName::Dark => " - Obsidian violet dark",
                            ThemeName::Light => " - Clean light",
                            ThemeName::HighContrastDark => " - High-contrast dark (alias hc-dark)",
                            ThemeName::HighContrastLight =>
                                " - High-contrast light (alias hc-light)",
                        }
                    ))?;
                }
                Ok(())
            }
        }
        ThemeCommand::Set { theme } => {
            let mut config = environment.config.clone();
            config.display.theme = *theme;
            reject_symlink_or_nonregular_file(&environment.home.config_file(), "config file")?;
            environment.save_config(&config)?;
            if printer.json {
                printer.value(&json!({ "updated": true, "theme": theme.as_str() }))
            } else {
                printer.line(&format!("Theme set to {}.", theme.as_str()))
            }
        }
        ThemeCommand::Preview => {
            let theme = selected_theme(cli, &environment.config);
            let palette = Palette::for_theme(theme, cli.effective_no_color());
            let roles = palette_roles(palette);
            if printer.json {
                let roles: Vec<Value> = roles
                    .iter()
                    .map(|(role, color)| json!({ "role": role, "color": color }))
                    .collect();
                printer.value(&json!({
                    "theme": theme.as_str(),
                    "no_color": palette.no_color,
                    "roles": roles,
                }))
            } else {
                printer.line(&format!("Theme: {}", theme.as_str()))?;
                for (role, color) in roles {
                    printer.line(&format!("{role:<22} {color}"))?;
                }
                Ok(())
            }
        }
    }
}

fn palette_roles(palette: Palette) -> [(&'static str, String); 14] {
    [
        ("canvas", format!("{:?}", palette.canvas)),
        ("inset", format!("{:?}", palette.inset)),
        ("surface", format!("{:?}", palette.surface)),
        ("elevated", format!("{:?}", palette.elevated)),
        ("text_primary", format!("{:?}", palette.text_primary)),
        ("text_secondary", format!("{:?}", palette.text_secondary)),
        ("text_muted", format!("{:?}", palette.text_muted)),
        ("border_subtle", format!("{:?}", palette.border_subtle)),
        ("accent_primary", format!("{:?}", palette.accent_primary)),
        ("accent_hover", format!("{:?}", palette.accent_hover)),
        ("ok", format!("{:?}", palette.ok)),
        ("warning", format!("{:?}", palette.warning)),
        ("danger", format!("{:?}", palette.danger)),
        ("info", format!("{:?}", palette.info)),
    ]
}

fn run_version(printer: &mut Printer<'_>) -> HermesResult<()> {
    let crates = workspace_crates();
    let value = json!({
        "name": "Hermes Agent",
        "version": env!("CARGO_PKG_VERSION"),
        "edition": "2024",
        "minimum_rust": env!("CARGO_PKG_RUST_VERSION"),
        "target": { "os": std::env::consts::OS, "arch": std::env::consts::ARCH },
        "build_profile": if cfg!(debug_assertions) { "debug" } else { "release" },
        "generated_at": format_time(OffsetDateTime::now_utc()),
        "workspace_crates": crates.map(|(name, version)| json!({ "name": name, "version": version })),
    });
    if printer.json {
        return printer.value(&value);
    }
    printer.line(&format!("Hermes Rust {}", env!("CARGO_PKG_VERSION")))?;
    printer.line(&format!(
        "Edition 2024; minimum Rust {}; target {}-{}; {} build",
        env!("CARGO_PKG_RUST_VERSION"),
        std::env::consts::ARCH,
        std::env::consts::OS,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    ))?;
    printer.line("Workspace crates:")?;
    for (name, version) in crates {
        printer.line(&format!("  {name:<20} {version}"))?;
    }
    Ok(())
}

fn workspace_crates() -> [(&'static str, &'static str); 17] {
    [
        ("hermes-core", hermes_core::CRATE_VERSION),
        ("hermes-storage", hermes_storage::CRATE_VERSION),
        ("hermes-security", hermes_security::CRATE_VERSION),
        ("hermes-providers", hermes_providers::CRATE_VERSION),
        ("hermes-skills", hermes_skills::CRATE_VERSION),
        ("hermes-terminal", hermes_terminal::CRATE_VERSION),
        ("hermes-tools", hermes_tools::CRATE_VERSION),
        ("hermes-browser", hermes_browser::CRATE_VERSION),
        ("hermes-media", hermes_media::CRATE_VERSION),
        ("hermes-sandbox", hermes_sandbox::CRATE_VERSION),
        ("hermes-ecosystem", hermes_ecosystem::CRATE_VERSION),
        ("hermes-agent", hermes_agent::CRATE_VERSION),
        ("hermes-cron", hermes_cron::CRATE_VERSION),
        ("hermes-gateway", hermes_gateway::CRATE_VERSION),
        ("hermes-platforms", hermes_platforms::CRATE_VERSION),
        ("hermes-tui", hermes_tui::CRATE_VERSION),
        ("hermes", env!("CARGO_PKG_VERSION")),
    ]
}

pub(crate) fn serializable_redacted<T: Serialize + ?Sized>(
    value: &T,
    secrets: &SecretScope,
) -> HermesResult<Value> {
    let mut value = serde_json::to_value(value)?;
    redact_value(&mut value, secrets, None);
    Ok(value)
}

fn mutation_result(printer: &mut Printer<'_>, action: &str, id: &str) -> HermesResult<()> {
    if printer.json {
        printer.value(&json!({ "result": action, "id": id }))
    } else {
        printer.line(&format!("{action}: {id}"))
    }
}

pub(crate) fn format_time(time: OffsetDateTime) -> String {
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        time.year(),
        u8::from(time.month()),
        time.day(),
        time.hour(),
        time.minute(),
        time.second()
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod command_security_tests {
    use clap::Parser;

    use super::*;

    fn kernel_temp_entries() -> BTreeSet<std::ffi::OsString> {
        std::fs::read_dir(std::env::temp_dir())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .filter(|name| name.to_string_lossy().starts_with("hermes-kernel-inspect"))
            .collect()
    }

    fn pairing_environment(configured_secret: Option<&str>) -> Environment {
        let directory = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        if let Some(secret) = configured_secret {
            secrets.set("HERMES_PAIRING_SECRET", secret).unwrap();
        }
        Environment {
            home: hermes_core::HermesHome::resolve(Some(directory.path()), None).unwrap(),
            config: hermes_core::HermesConfig::default(),
            secrets: Arc::new(secrets),
        }
    }

    #[tokio::test]
    async fn tools_list_without_a_home_leaves_no_kernel_temp_directories() {
        let before = kernel_temp_entries();
        let test_root = tempfile::tempdir().unwrap();
        let missing_home = test_root.path().join("missing-home");
        let cli = Cli::try_parse_from([
            "hermes",
            "--home",
            missing_home.to_str().unwrap(),
            "--json",
            "tools",
            "list",
        ])
        .unwrap();

        let mut output = Vec::new();
        execute(&cli, &mut output).await.unwrap();
        assert!(serde_json::from_slice::<Value>(&output).is_ok());
        assert_eq!(kernel_temp_entries(), before);

        let first = TempKernelDir::new().unwrap();
        let second = TempKernelDir::new().unwrap();
        let first_path = first.path().to_path_buf();
        let second_path = second.path().to_path_buf();
        assert_ne!(first_path, second_path);
        drop(first);
        drop(second);
        assert!(!first_path.exists());
        assert!(!second_path.exists());
    }

    #[test]
    fn ephemeral_pairing_secret_builds_both_gateway_gates() {
        let environment = pairing_environment(None);
        let secret = resolve_pairing_secret(&environment).unwrap();
        let secret_bytes: &[u8] = secret.as_ref();
        let secret_text = std::str::from_utf8(secret_bytes).unwrap();
        assert_eq!(secret_text.split(':').count(), 2);
        assert!(secret_text.split(':').all(|part| part.len() == 36));

        build_pairing_gate_from_secret(secret_bytes).unwrap();
        build_pairing_gate_from_secret(secret_bytes).unwrap();
        let another_invocation = resolve_pairing_secret(&environment).unwrap();
        let another_bytes: &[u8] = another_invocation.as_ref();
        assert_ne!(secret_bytes, another_bytes);
    }

    #[test]
    fn configured_pairing_secret_is_honored_by_both_gateway_gates() {
        let environment = pairing_environment(Some("explicit-pairing-secret"));
        let secret = resolve_pairing_secret(&environment).unwrap();
        let secret_bytes: &[u8] = secret.as_ref();
        assert_eq!(secret_bytes, b"explicit-pairing-secret");

        build_pairing_gate_from_secret(secret_bytes).unwrap();
        build_pairing_gate_from_secret(secret_bytes).unwrap();
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod gateway_supervision_tests {
    use std::future::pending;

    use tokio::sync::{oneshot, watch};
    use tokio::time::{Instant, sleep, timeout};

    use super::*;

    fn spawn_cooperative(
        mut shutdown: watch::Receiver<bool>,
        delay: Duration,
    ) -> GatewayTaskHandle {
        tokio::spawn(async move {
            loop {
                if *shutdown.borrow_and_update() {
                    break;
                }
                if shutdown.changed().await.is_err() {
                    break;
                }
            }
            if !delay.is_zero() {
                sleep(delay).await;
            }
            Ok(())
        })
    }

    #[test]
    fn served_gateway_turn_controls_arm_the_compression_hold() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let controls = gateway_turn_controls(&store);
        assert!(controls.compression_hold_gate().is_some());
        // Both the compression-hold gate and durable lost-turn recovery hold
        // clones of the very store the gateway serves.
        assert_eq!(Arc::strong_count(&store), 3);
    }

    #[tokio::test]
    async fn clean_shutdown_signal_with_cooperative_tasks_returns_ok() {
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server = spawn_cooperative(shutdown_rx.clone(), Duration::from_millis(10));
        let cron = spawn_cooperative(shutdown_rx.clone(), Duration::from_millis(10));
        let telegram = Some(spawn_cooperative(shutdown_rx, Duration::from_millis(10)));
        let (sig_tx, sig_rx) = oneshot::channel::<()>();

        let run = tokio::spawn(async move {
            let secrets = SecretScope::in_memory();
            run_gateway_supervised(
                server,
                cron,
                telegram,
                None,
                shutdown_tx,
                async move {
                    let _ = sig_rx.await;
                    Ok(())
                },
                Duration::from_millis(500),
                &secrets,
            )
            .await
        });
        sig_tx.send(()).unwrap();
        timeout(Duration::from_secs(10), run)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn unexpected_cron_error_and_ok_exit_trigger_shutdown_and_return_err() {
        // Case 1: cron returns Err before shutdown.
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server = spawn_cooperative(shutdown_rx.clone(), Duration::ZERO);
        let cron = tokio::spawn(async { Err(HermesError::Protocol("cron boom".to_owned())) });
        let err = timeout(
            Duration::from_secs(10),
            run_gateway_supervised(
                server,
                cron,
                None,
                None,
                shutdown_tx,
                pending(),
                Duration::from_millis(500),
                &SecretScope::in_memory(),
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(err.to_string().contains("cron boom"), "{err}");
        assert!(*shutdown_rx.borrow());

        // Case 2: cron unexpectedly returns Ok(()) before shutdown.
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server = spawn_cooperative(shutdown_rx.clone(), Duration::ZERO);
        let cron = tokio::spawn(async { Ok(()) });
        let err = timeout(
            Duration::from_secs(10),
            run_gateway_supervised(
                server,
                cron,
                None,
                None,
                shutdown_tx,
                pending(),
                Duration::from_millis(500),
                &SecretScope::in_memory(),
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("cron scheduler task exited unexpectedly"),
            "{err}"
        );
        assert!(*shutdown_rx.borrow());
    }

    #[tokio::test]
    async fn unexpected_telegram_error_and_panic_trigger_shutdown_and_return_err() {
        // Case 1: telegram returns Err before shutdown.
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server = spawn_cooperative(shutdown_rx.clone(), Duration::ZERO);
        let cron = spawn_cooperative(shutdown_rx.clone(), Duration::ZERO);
        let telegram = Some(tokio::spawn(async {
            Err(HermesError::Protocol("telegram boom".to_owned()))
        }));
        let err = timeout(
            Duration::from_secs(10),
            run_gateway_supervised(
                server,
                cron,
                telegram,
                None,
                shutdown_tx,
                pending(),
                Duration::from_millis(500),
                &SecretScope::in_memory(),
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(err.to_string().contains("telegram boom"), "{err}");
        assert!(*shutdown_rx.borrow());

        // Case 2: telegram panics before shutdown (allow generous timeout for Windows PDB backtrace symbolization).
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server = spawn_cooperative(shutdown_rx.clone(), Duration::ZERO);
        let cron = spawn_cooperative(shutdown_rx.clone(), Duration::ZERO);
        let telegram = Some(tokio::spawn(async {
            panic!("telegram panic");
        }));
        let err = timeout(
            Duration::from_secs(60),
            run_gateway_supervised(
                server,
                cron,
                telegram,
                None,
                shutdown_tx,
                pending(),
                Duration::from_millis(500),
                &SecretScope::in_memory(),
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(
            err.to_string().contains("Telegram poller task failed"),
            "{err}"
        );
        assert!(*shutdown_rx.borrow());
    }

    #[tokio::test]
    async fn unexpected_slack_error_triggers_shutdown_and_returns_err() {
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server = spawn_cooperative(shutdown_rx.clone(), Duration::ZERO);
        let cron = spawn_cooperative(shutdown_rx.clone(), Duration::ZERO);
        let slack = Some(tokio::spawn(async {
            Err(HermesError::Protocol("slack boom".to_owned()))
        }));
        let err = timeout(
            Duration::from_secs(10),
            run_gateway_supervised(
                server,
                cron,
                None,
                slack,
                shutdown_tx,
                pending(),
                Duration::from_millis(500),
                &SecretScope::in_memory(),
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(err.to_string().contains("slack boom"), "{err}");
        assert!(*shutdown_rx.borrow());
    }

    #[tokio::test]
    async fn wedged_server_or_cron_is_aborted_after_grace_and_returns_timeout_err() {
        struct DropFlag(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        }

        let grace = Duration::from_millis(80);

        // Wedged server task must be aborted on expiry.
        let server_aborted = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let server_flag = Arc::clone(&server_aborted);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server = tokio::spawn(async move {
            let _guard = DropFlag(server_flag);
            pending::<HermesResult<()>>().await
        });
        let cron = spawn_cooperative(shutdown_rx, Duration::ZERO);
        let started = Instant::now();
        let err = timeout(
            Duration::from_secs(10),
            run_gateway_supervised(
                server,
                cron,
                None,
                None,
                shutdown_tx,
                async { Ok(()) },
                grace,
                &SecretScope::in_memory(),
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(server_aborted.load(std::sync::atomic::Ordering::SeqCst));
        assert!(
            err.to_string().contains("gateway server task did not exit"),
            "{err}"
        );

        // Wedged cron task + wedged telegram task share the single grace deadline.
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server = spawn_cooperative(shutdown_rx, Duration::ZERO);
        let cron = tokio::spawn(async { pending::<HermesResult<()>>().await });
        let telegram = Some(tokio::spawn(async { pending::<HermesResult<()>>().await }));
        let started = Instant::now();
        let err = timeout(
            Duration::from_secs(10),
            run_gateway_supervised(
                server,
                cron,
                telegram,
                None,
                shutdown_tx,
                async { Ok(()) },
                grace,
                &SecretScope::in_memory(),
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(
            err.to_string().contains("cron scheduler task did not exit"),
            "{err}"
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod a2a_wiring_tests {
    use super::*;

    const A2A_TOKEN: &str = "a2a-startup-wiring-token-123456";
    const A2A_URL: &str = "https://agent.example.invalid/a2a";

    #[test]
    fn config_enabled_a2a_requires_scoped_token_and_public_url() {
        let mut config = GatewayConfig::default();
        let mut secrets = SecretScope::in_memory();
        assert!(resolve_gateway_a2a(&config, &secrets).unwrap().is_none());

        config.a2a.enabled = true;
        config.a2a.public_url = Some(A2A_URL.to_owned());
        assert!(matches!(
            resolve_gateway_a2a(&config, &secrets).unwrap_err(),
            HermesError::Security(_)
        ));

        secrets.set("HERMES_A2A_BEARER_TOKEN", A2A_TOKEN).unwrap();
        let resolved = resolve_gateway_a2a(&config, &secrets).unwrap().unwrap();
        assert_eq!(resolved.card.url, A2A_URL);
        assert_eq!(resolved.card.authentication.schemes, ["Bearer"]);
        assert!(!format!("{:?}", resolved.auth).contains(A2A_TOKEN));
    }

    #[test]
    fn env_overrides_enable_a2a_and_fail_closed_on_invalid_boolean() {
        let config = GatewayConfig::default();
        let mut secrets = SecretScope::in_memory();
        secrets.set("HERMES_A2A_ENABLED", "1").unwrap();
        secrets.set("HERMES_A2A_PUBLIC_URL", A2A_URL).unwrap();
        secrets.set("HERMES_A2A_BEARER_TOKEN", A2A_TOKEN).unwrap();
        assert!(resolve_gateway_a2a(&config, &secrets).unwrap().is_some());

        secrets.set("HERMES_A2A_ENABLED", "yes").unwrap();
        assert!(matches!(
            resolve_gateway_a2a(&config, &secrets).unwrap_err(),
            HermesError::Config(_)
        ));
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod cli_parity_tests {
    use clap::Parser;
    use hermes_core::{HermesHome, TokenUsage, ToolCall};
    use hermes_cron::{FailedTurn, FailureReason, JobDispatchResult, JobFuture, TurnFailure};
    use hermes_storage::CronJobRecord;

    use super::*;

    const PROFILE_NAME: &str = "hp12d-test";
    const OPAQUE_SECRET: &str = "opaque-hp12d-vault-948271";
    const PATTERN_SECRET: &str = "sk-proj-1234567890abcdefghijklmnop";

    struct StubCronExecutor {
        reply: String,
    }

    impl JobExecutor for StubCronExecutor {
        fn execute(&self, job: CronJobRecord) -> JobFuture<'_> {
            let reply = self.reply.clone();
            let job_id = job.id;
            Box::pin(async move {
                Ok(JobDispatchResult {
                    ok: true,
                    summary: format!("completed {job_id}: {reply}"),
                    ..JobDispatchResult::default()
                })
            })
        }
    }

    #[tokio::test]
    async fn gateway_cron_scheduler_attaches_the_live_executor_for_manual_runs() {
        let (_dir, home, store) = seed_test_profile();
        let queue = Arc::new(DeliveryQueue::open(&home.root().join("delivery-queue")).unwrap());
        let executor: Arc<dyn JobExecutor> = Arc::new(StubCronExecutor {
            reply: "ok".to_owned(),
        });
        let scheduler = super::build_gateway_cron_scheduler(
            store,
            &home,
            SecretScope::in_memory(),
            &CronConfig::default(),
            queue,
            executor,
        )
        .unwrap();
        let job = scheduler
            .create_job("manual", "* * * * *", "run now", "cli", None)
            .unwrap();

        let run = scheduler.run_now(&job.id).await.unwrap();

        assert_eq!(run.status, "success");
        assert!(
            run.summary.contains("completed"),
            "{summary}",
            summary = run.summary
        );
        assert_eq!(
            scheduler
                .list_jobs()
                .unwrap()
                .into_iter()
                .find(|stored| stored.id == job.id)
                .unwrap()
                .last_status
                .as_deref(),
            Some("success")
        );
    }

    #[tokio::test]
    async fn gateway_cron_scheduler_honors_the_configured_unreachable_retry_setting() {
        let (_dir, home, store) = seed_test_profile();
        let outage: Arc<dyn JobExecutor> = Arc::new(|_job: CronJobRecord| -> JobFuture<'static> {
            Box::pin(async {
                Ok(JobDispatchResult {
                    ok: false,
                    summary: "HTTP 503: overloaded".to_owned(),
                    failure: Some(FailedTurn {
                        class: TurnFailure::Provider(FailureReason::Overloaded),
                        completed_model_calls: 0,
                    }),
                })
            })
        });
        let first_rung = time::Duration::seconds(hermes_cron::RETRY_DELAYS_SECONDS[0]);

        for retry_unreachable in [true, false] {
            let queue = Arc::new(DeliveryQueue::open(&home.root().join("delivery-queue")).unwrap());
            let scheduler = super::build_gateway_cron_scheduler(
                Arc::clone(&store),
                &home,
                SecretScope::in_memory(),
                &CronConfig {
                    retry_unreachable,
                    ..CronConfig::default()
                },
                queue,
                Arc::clone(&outage),
            )
            .unwrap();
            let job = scheduler
                .create_job(
                    &format!("outage-{retry_unreachable}"),
                    "0 3 * * *",
                    "run at night",
                    "cli",
                    None,
                )
                .unwrap();
            // The scheduler takes its clock from the caller, so the natural
            // occurrence (3:00 the next day) is always far beyond the rung.
            let now = OffsetDateTime::from_unix_timestamp(1_800_000_000).unwrap();
            let mut due = store.get_cron_job(&job.id).unwrap().unwrap();
            due.next_run_at = Some(now);
            store.upsert_cron_job(&due).unwrap();

            let runs = scheduler.tick_once(now, outage.as_ref()).await.unwrap();

            assert_eq!(runs.len(), 1, "the outage is recorded as one run");
            let finished_at = runs[0].finished_at.unwrap();
            let next_run_at = store
                .get_cron_job(&job.id)
                .unwrap()
                .unwrap()
                .next_run_at
                .unwrap();
            let parked = store.load_cron_unreachable_retry(&job.id).unwrap();
            if retry_unreachable {
                assert_eq!(
                    next_run_at,
                    finished_at + first_rung,
                    "the default parks the first rung"
                );
                assert_eq!(parked.map(|row| row.attempt), Some(1));
            } else {
                assert_ne!(
                    next_run_at,
                    finished_at + first_rung,
                    "cron.retry_unreachable: false never parks a re-run"
                );
                assert_eq!(parked, None);
            }
        }
    }

    fn seed_test_profile() -> (tempfile::TempDir, HermesHome, Arc<StateStore>) {
        let dir = tempfile::tempdir().unwrap();
        let home = HermesHome::resolve(Some(dir.path()), Some(PROFILE_NAME)).unwrap();
        home.ensure_layout().unwrap();
        let env_path = home.env_file();
        let mut opts = OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut env_file = opts.open(&env_path).unwrap();
        writeln!(env_file, "OPENAI_API_KEY={OPAQUE_SECRET}").unwrap();
        drop(env_file);
        let store = Arc::new(StateStore::open(&home.db_file()).unwrap());
        (dir, home, store)
    }

    fn insert_sample_session(store: &StateStore, id: &str, title: &str, model: &str) {
        let now = OffsetDateTime::now_utc();
        store
            .create_session(&SessionMetadata {
                id: SessionId(id.to_owned()),
                title: title.to_owned(),
                platform: "cli".to_owned(),
                provider: "openai".to_owned(),
                model: model.to_owned(),
                cwd: String::new(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: now,
                updated_at: now,
                turn_started_at: None,
            })
            .unwrap();
    }

    fn test_cli(home: &tempfile::TempDir, extra_args: &[&str]) -> Cli {
        let mut argv = vec![
            "hermes".to_owned(),
            "--home".to_owned(),
            home.path().to_str().unwrap().to_owned(),
            "--profile".to_owned(),
            PROFILE_NAME.to_owned(),
        ];
        argv.extend(extra_args.iter().map(|arg| (*arg).to_owned()));
        Cli::try_parse_from(argv).unwrap()
    }

    #[test]
    fn cli_parses_status_cron_run_and_sessions_fork_export() {
        let status_cli = Cli::try_parse_from(["hermes", "--json", "status"]).unwrap();
        assert!(status_cli.json);
        assert!(matches!(status_cli.command, Some(Command::Status)));

        let cron_cli = Cli::try_parse_from(["hermes", "cron", "run", "job-42"]).unwrap();
        assert!(matches!(
            cron_cli.command,
            Some(Command::Cron(CronCommand::Run { ref id })) if id == "job-42"
        ));

        let fork_cli =
            Cli::try_parse_from(["hermes", "sessions", "fork", "sess-1", "--title", "branch"])
                .unwrap();
        assert!(matches!(
            fork_cli.command,
            Some(Command::Sessions(SessionsCommand::Fork { ref id, ref title }))
                if id == "sess-1" && title.as_deref() == Some("branch")
        ));

        let export_cli = Cli::try_parse_from([
            "hermes",
            "sessions",
            "export",
            "sess-1",
            "--format",
            "markdown",
            "--output",
            "/tmp/out.md",
        ])
        .unwrap();
        assert!(matches!(
            export_cli.command,
            Some(Command::Sessions(SessionsCommand::Export {
                ref id,
                format: SessionExportFormat::Markdown,
                ref output,
            })) if id == "sess-1" && output.as_deref() == Some(Path::new("/tmp/out.md"))
        ));

        let default_export =
            Cli::try_parse_from(["hermes", "sessions", "export", "sess-1"]).unwrap();
        assert!(matches!(
            default_export.command,
            Some(Command::Sessions(SessionsCommand::Export {
                format: SessionExportFormat::Json,
                output: None,
                ..
            }))
        ));

        assert!(
            Cli::try_parse_from(["hermes", "sessions", "export", "sess-1", "--format", "yaml"])
                .is_err()
        );
    }

    #[test]
    fn cli_parses_migrate_xai_modes_and_rejects_conflicting_flags() {
        let default = Cli::try_parse_from(["hermes", "migrate", "xai"]).unwrap();
        let Some(Command::Migrate(MigrateCommand::Xai {
            apply,
            dry_run,
            no_backup,
        })) = default.command
        else {
            panic!("migrate xai must parse");
        };
        assert!(!apply && !dry_run && !no_backup);

        let applied =
            Cli::try_parse_from(["hermes", "migrate", "xai", "--apply", "--no-backup"]).unwrap();
        let Some(Command::Migrate(MigrateCommand::Xai {
            apply,
            dry_run,
            no_backup,
        })) = applied.command
        else {
            panic!("migrate xai --apply must parse");
        };
        assert!(apply && !dry_run && no_backup);

        let explicit_dry_run =
            Cli::try_parse_from(["hermes", "migrate", "xai", "--dry-run"]).unwrap();
        let Some(Command::Migrate(MigrateCommand::Xai { dry_run, .. })) = explicit_dry_run.command
        else {
            panic!("migrate xai --dry-run must parse");
        };
        assert!(dry_run);

        // `--dry-run` and `--apply` are mutually exclusive.
        assert!(Cli::try_parse_from(["hermes", "migrate", "xai", "--apply", "--dry-run"]).is_err());
    }

    #[tokio::test]
    async fn migrate_xai_dry_run_reports_and_apply_rewrites_with_backup() {
        let (dir, home, _store) = seed_test_profile();
        let config_path = home.config_file();
        let original = "provider: xai\nmodel: grok-3\nauxiliary:\n  vision:\n    model: grok-4-fast-non-reasoning\n";
        std::fs::write(&config_path, original).unwrap();

        // Dry run: the plan is printed and the file is untouched.
        let dry_cli = test_cli(&dir, &["migrate", "xai"]);
        let mut buf = Vec::new();
        execute(&dry_cli, &mut buf).await.unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("Dry-run mode"), "{text}");
        assert!(text.contains("model: 'grok-3'"), "{text}");
        assert!(
            text.contains("auxiliary.vision.model: 'grok-4-fast-non-reasoning'"),
            "{text}"
        );
        assert_eq!(std::fs::read_to_string(&config_path).unwrap(), original);

        // Explicit --dry-run behaves the same.
        let explicit_cli = test_cli(&dir, &["migrate", "xai", "--dry-run"]);
        let mut buf = Vec::new();
        execute(&explicit_cli, &mut buf).await.unwrap();
        assert!(String::from_utf8(buf).unwrap().contains("Dry-run mode"));
        assert_eq!(std::fs::read_to_string(&config_path).unwrap(), original);

        // Apply: both slots are rewritten, the non-reasoning variant gains
        // reasoning_effort, and a backup holds the original bytes.
        let apply_cli = test_cli(&dir, &["migrate", "xai", "--apply"]);
        let mut buf = Vec::new();
        execute(&apply_cli, &mut buf).await.unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("Updated 2 slot(s)"), "{text}");
        assert!(text.contains("Backup: "), "{text}");
        let rewritten = std::fs::read_to_string(&config_path).unwrap();
        assert!(rewritten.contains("model: grok-4.3"), "{rewritten}");
        assert!(rewritten.contains("reasoning_effort: none"), "{rewritten}");
        let backup_dir = home.root().join("backups").join("config");
        let backup = std::fs::read_dir(&backup_dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .find(|path| path.is_file())
            .unwrap();
        assert_eq!(std::fs::read_to_string(&backup).unwrap(), original);

        // A rerun finds nothing left to migrate.
        let rerun_cli = test_cli(&dir, &["migrate", "xai", "--apply"]);
        let mut buf = Vec::new();
        execute(&rerun_cli, &mut buf).await.unwrap();
        assert!(
            String::from_utf8(buf)
                .unwrap()
                .contains("nothing to migrate"),
            "expected nothing left to migrate"
        );
    }

    #[tokio::test]
    async fn migrate_xai_apply_without_backup_and_json_mode() {
        let (dir, home, _store) = seed_test_profile();
        let config_path = home.config_file();
        std::fs::write(&config_path, "provider: grok\nmodel: grok-3\n").unwrap();

        let apply_cli = test_cli(&dir, &["migrate", "xai", "--apply", "--no-backup"]);
        let mut buf = Vec::new();
        execute(&apply_cli, &mut buf).await.unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(!text.contains("Backup: "), "{text}");
        assert!(
            std::fs::read_to_string(&config_path)
                .unwrap()
                .contains("model: grok-4.3")
        );
        assert!(!home.root().join("backups").join("config").exists());

        // JSON dry run reports the structured plan without rewriting.
        std::fs::write(&config_path, "provider: grok\nmodel: grok-3\n").unwrap();
        let json_cli = test_cli(&dir, &["--json", "migrate", "xai"]);
        let mut buf = Vec::new();
        execute(&json_cli, &mut buf).await.unwrap();
        let report: Value = serde_json::from_str(&String::from_utf8(buf).unwrap()).unwrap();
        assert_eq!(report["migration"], "xai");
        assert_eq!(report["issues"][0]["path"], "model");
        assert_eq!(report["issues"][0]["current_model"], "grok-3");
        assert_eq!(report["issues"][0]["replacement"], "grok-4.3");
        assert_eq!(report["rewriting"], false);
        assert_eq!(report["config_changed"], false);
        assert_eq!(
            std::fs::read_to_string(&config_path).unwrap(),
            "provider: grok\nmodel: grok-3\n"
        );

        // A config with no retired references reports that in each output mode.
        std::fs::write(&config_path, "provider: openai\nmodel: gpt-4o\n").unwrap();
        let cli = test_cli(&dir, &["migrate", "xai"]);
        let mut buf = Vec::new();
        execute(&cli, &mut buf).await.unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("nothing to migrate"), "{text}");

        let json_cli = test_cli(&dir, &["--json", "migrate", "xai"]);
        let mut buf = Vec::new();
        execute(&json_cli, &mut buf).await.unwrap();
        let report: Value = serde_json::from_str(&String::from_utf8(buf).unwrap()).unwrap();
        assert_eq!(report["migration"], "xai");
        assert!(report["issues"].as_array().is_some_and(Vec::is_empty));
        assert_eq!(report["issues_resolved"], 0);
        assert_eq!(report["rewriting"], false);
        assert_eq!(report["config_changed"], false);
    }

    #[tokio::test]
    async fn status_command_reports_counts_and_redacts_secrets() {
        let (dir, home, store) = seed_test_profile();
        insert_sample_session(&store, "s1", "First", "gpt-5");
        insert_sample_session(&store, "s2", "Second", "gpt-5");

        let scheduler =
            CronScheduler::new(Arc::clone(&store), 2, MissedRunPolicy::RunOnce).unwrap();
        scheduler
            .create_job("daily", "0 * * * *", "check status", "cli", None)
            .unwrap();
        let paused = scheduler
            .create_job("weekly", "0 0 * * 0", "archive logs", "cli", None)
            .unwrap();
        scheduler.set_enabled(&paused.id, false).unwrap();

        let skill_dir = home.skills_dir().join("sample-skill");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: sample-skill\ndescription: Sample skill.\n---\n# Sample\n",
        )
        .unwrap();

        let leaky_model = format!("gpt-{OPAQUE_SECRET}-{PATTERN_SECRET}");
        let json_cli = test_cli(&dir, &["--json", "--model", &leaky_model, "status"]);
        let env = Environment::load(&json_cli).unwrap();
        let expected_skills = env.skills().discover().unwrap().len();
        assert!(expected_skills >= 1);

        let mut json_buf = Vec::new();
        execute(&json_cli, &mut json_buf).await.unwrap();
        let json_text = String::from_utf8(json_buf).unwrap();
        assert!(!json_text.contains(OPAQUE_SECRET), "{json_text}");
        assert!(!json_text.contains(PATTERN_SECRET), "{json_text}");
        let report: Value = serde_json::from_str(&json_text).unwrap();
        assert_eq!(report["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(report["profile"], PROFILE_NAME);
        assert_eq!(report["session_count"], 2);
        assert_eq!(report["cron_jobs_total"], 2);
        assert_eq!(report["cron_jobs_enabled"], 1);
        assert_eq!(report["skills_count"], expected_skills);
        assert!(report["memory_enabled"].is_boolean());

        let text_cli = test_cli(&dir, &["--model", &leaky_model, "status"]);
        let mut text_buf = Vec::new();
        execute(&text_cli, &mut text_buf).await.unwrap();
        let text_out = String::from_utf8(text_buf).unwrap();
        assert!(!text_out.contains(OPAQUE_SECRET), "{text_out}");
        assert!(!text_out.contains(PATTERN_SECRET), "{text_out}");
        assert!(text_out.contains("sessions: 2"), "{text_out}");
        assert!(text_out.contains("cron jobs: 2 (1 enabled)"), "{text_out}");
    }

    #[tokio::test]
    async fn sessions_fork_validates_and_copies_messages() {
        let (dir, _home, store) = seed_test_profile();
        insert_sample_session(&store, "src-1", "Original", "gpt-5");
        store
            .append_message(&SessionId("src-1".to_owned()), &Message::user("hello"))
            .unwrap();
        store
            .append_message(
                &SessionId("src-1".to_owned()),
                &Message::assistant("world", None, Vec::new()),
            )
            .unwrap();

        let too_long = "a".repeat(MAX_FORK_TITLE_CHARS + 1);
        for bad_title in ["   ", "bad\x1btitle", "bad\u{202E}title", too_long.as_str()] {
            let cli = test_cli(&dir, &["sessions", "fork", "src-1", "--title", bad_title]);
            let mut buf = Vec::new();
            let err = execute(&cli, &mut buf).await.unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "{err}");
        }

        let missing_cli = test_cli(&dir, &["sessions", "fork", "does-not-exist"]);
        let mut buf = Vec::new();
        let missing_err = execute(&missing_cli, &mut buf).await.unwrap_err();
        assert!(
            matches!(missing_err, HermesError::NotFound(_)),
            "{missing_err}"
        );

        let ok_cli = test_cli(
            &dir,
            &[
                "--json",
                "sessions",
                "fork",
                "src-1",
                "--title",
                "  branch  ",
            ],
        );
        let mut ok_buf = Vec::new();
        execute(&ok_cli, &mut ok_buf).await.unwrap();
        let parsed: Value = serde_json::from_slice(&ok_buf).unwrap();
        let forked_id = parsed["id"].as_str().unwrap();
        assert_ne!(forked_id, "src-1");
        assert_eq!(parsed["title"], "branch");
        assert_eq!(parsed["message_count"], 2);
        let forked_msgs = store
            .load_messages(&SessionId(forked_id.to_owned()))
            .unwrap();
        assert_eq!(forked_msgs.len(), 2);
    }

    #[tokio::test]
    async fn sessions_export_redacts_and_supports_stdout() {
        let (dir, _home, store) = seed_test_profile();
        let title = format!("Chat {OPAQUE_SECRET}");
        let model = format!("gpt-{PATTERN_SECRET}");
        insert_sample_session(&store, "exp-1", &title, &model);
        let (opaque_head, opaque_tail) = OPAQUE_SECRET.split_at(10);
        let mut args = serde_json::Map::new();
        args.insert("api_key".to_owned(), json!("raw-api-key-value"));
        args.insert("api\u{202E}_key".to_owned(), json!("raw-split-key-secret"));
        args.insert("note".to_owned(), json!(format!("use {PATTERN_SECRET}")));
        args.insert(format!("hdr-{OPAQUE_SECRET}"), json!("v1"));
        args.insert(format!("hdr-{PATTERN_SECRET}"), json!("v2"));
        args.insert(
            "bidi".to_owned(),
            json!(format!("{opaque_head}\u{202E}{opaque_tail}")),
        );
        args.insert(
            "nul".to_owned(),
            json!(format!("{opaque_head}\0{opaque_tail}")),
        );
        store
            .append_message(
                &SessionId("exp-1".to_owned()),
                &Message::user(format!("line1\nline2 token is {OPAQUE_SECRET}")),
            )
            .unwrap();
        let call = ToolCall {
            id: "call-1".to_owned(),
            name: "fetch".to_owned(),
            arguments: Value::Object(args),
        };
        store
            .append_message(
                &SessionId("exp-1".to_owned()),
                &Message::assistant("done", None, vec![call]),
            )
            .unwrap();

        let missing_cli = test_cli(&dir, &["sessions", "export", "missing-id"]);
        let mut buf = Vec::new();
        assert!(matches!(
            execute(&missing_cli, &mut buf).await.unwrap_err(),
            HermesError::NotFound(_)
        ));

        let out_dir = tempfile::tempdir().unwrap();
        let json_path = out_dir.path().join("export.json");
        let md_path = out_dir.path().join("export.md");

        for (fmt, path) in [("json", &json_path), ("markdown", &md_path)] {
            let cli = test_cli(
                &dir,
                &[
                    "sessions",
                    "export",
                    "exp-1",
                    "--format",
                    fmt,
                    "--output",
                    path.to_str().unwrap(),
                ],
            );
            let mut out = Vec::new();
            execute(&cli, &mut out).await.unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = fs::symlink_metadata(path).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o600);
            }
            let content = fs::read_to_string(path).unwrap();
            assert!(!content.contains(OPAQUE_SECRET), "{content}");
            assert!(!content.contains(PATTERN_SECRET), "{content}");
            assert!(!content.contains("raw-api-key-value"), "{content}");
            assert!(!content.contains("raw-split-key-secret"), "{content}");
            assert!(!content.contains(opaque_head), "{content}");
            assert!(!content.contains(opaque_tail), "{content}");
            assert!(!content.contains('\u{202E}'), "{content}");
            assert!(!content.contains('\0'), "{content}");
            assert!(!content.contains("\\u0000"), "{content}");
        }

        let json_doc: Value =
            serde_json::from_str(&fs::read_to_string(&json_path).unwrap()).unwrap();
        assert_eq!(json_doc["session"]["id"], "exp-1");
        assert_eq!(json_doc["session"]["platform"], "cli");
        assert_eq!(json_doc["session"]["message_count"], 2);
        assert_eq!(json_doc["messages"].as_array().unwrap().len(), 2);
        assert_eq!(
            json_doc["messages"][1]["tool_calls"][0]["arguments"]["api_key"],
            "[REDACTED]"
        );
        let md_doc = fs::read_to_string(&md_path).unwrap();
        assert!(md_doc.starts_with("# Chat "), "{md_doc}");
        assert!(md_doc.contains("line1\nline2"), "{md_doc}");
        assert!(md_doc.contains("**user**"), "{md_doc}");
        assert!(md_doc.contains("**assistant**"), "{md_doc}");

        let stdout_cli = test_cli(&dir, &["sessions", "export", "exp-1", "--format", "json"]);
        let mut stdout_buf = Vec::new();
        execute(&stdout_cli, &mut stdout_buf).await.unwrap();
        let stdout_text = String::from_utf8(stdout_buf).unwrap();
        assert!(!stdout_text.contains(OPAQUE_SECRET));
        let stdout_doc: Value = serde_json::from_str(&stdout_text).unwrap();
        assert_eq!(stdout_doc["session"]["id"], "exp-1");
    }

    #[tokio::test]
    async fn sessions_export_refuses_symlinks_and_missing_parent() {
        let (dir, _home, store) = seed_test_profile();
        insert_sample_session(&store, "exp-2", "Safe", "gpt-5");

        let out_dir = tempfile::tempdir().unwrap();
        let missing_parent = out_dir.path().join("nope").join("out.json");
        let missing_cli = test_cli(
            &dir,
            &[
                "sessions",
                "export",
                "exp-2",
                "--output",
                missing_parent.to_str().unwrap(),
            ],
        );
        let mut buf = Vec::new();
        assert!(matches!(
            execute(&missing_cli, &mut buf).await.unwrap_err(),
            HermesError::NotFound(_)
        ));

        let real_sub = out_dir.path().join("real-sub");
        fs::create_dir(&real_sub).unwrap();
        let trailing_new = format!("{}/newfile/", out_dir.path().display());
        for bad_target in [trailing_new.as_str(), real_sub.to_str().unwrap()] {
            let cli = test_cli(
                &dir,
                &["sessions", "export", "exp-2", "--output", bad_target],
            );
            let mut err_buf = Vec::new();
            let err = execute(&cli, &mut err_buf).await.unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "{err}");
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let victim = out_dir.path().join("victim.txt");
            fs::write(&victim, "keep-me").unwrap();
            let link_path = out_dir.path().join("link.json");
            symlink(&victim, &link_path).unwrap();

            let dangling = out_dir.path().join("dangling.json");
            symlink(out_dir.path().join("ghost.txt"), &dangling).unwrap();

            let link_sub = out_dir.path().join("link-sub");
            symlink(&real_sub, &link_sub).unwrap();
            let under_link_sub = link_sub.join("out.json");
            let dot_under_link = format!("{}/./out.json", link_sub.display());
            let trailing_link_dir = format!("{}/", link_sub.display());
            let trailing_link_dot = format!("{}/./", link_sub.display());

            for bad_path in [
                link_path.to_str().unwrap(),
                dangling.to_str().unwrap(),
                under_link_sub.to_str().unwrap(),
                dot_under_link.as_str(),
                trailing_link_dir.as_str(),
                trailing_link_dot.as_str(),
            ] {
                let cli = test_cli(&dir, &["sessions", "export", "exp-2", "--output", bad_path]);
                let mut err_buf = Vec::new();
                let err = execute(&cli, &mut err_buf).await.unwrap_err();
                assert!(matches!(err, HermesError::Security(_)), "{err}");
            }
            assert_eq!(fs::read_to_string(&victim).unwrap(), "keep-me");
            assert!(!out_dir.path().join("ghost.txt").exists());
        }

        let leftover: Vec<_> = fs::read_dir(out_dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".hermes-export-")
            })
            .collect();
        assert_eq!(leftover.len(), 0);
    }

    #[test]
    fn normalize_parent_terminates_for_roots_and_dot_segments() {
        for (input, expected) in [
            ("/", "/"),
            ("///", "/"),
            ("/.", "/"),
            ("/./", "/"),
            ("/link/./", "/link"),
            ("./", "."),
            (".", "."),
        ] {
            assert_eq!(
                normalize_parent_for_lstat(Path::new(input)),
                PathBuf::from(expected),
                "input={input:?}"
            );
        }
        #[cfg(windows)]
        for (input, expected) in [
            (r"C:\", r"C:\"),
            (r"C:\\\", r"C:\"),
            (r"C:\.", r"C:\"),
            (r"C:\.\", r"C:\"),
            (r"C:\link\.\", r"C:\link"),
            (r"C:\Users\demo\", r"C:\Users\demo"),
            (r"C:\Users\demo\.", r"C:\Users\demo"),
        ] {
            assert_eq!(
                normalize_parent_for_lstat(Path::new(input)),
                PathBuf::from(expected),
                "input={input:?}"
            );
        }
        let root = if cfg!(windows) {
            Path::new(r"C:\")
        } else {
            Path::new("/")
        };
        assert!(matches!(
            write_private_atomic(root, b"x").unwrap_err(),
            HermesError::Validation(_)
        ));
    }

    /// The Windows drive-root rules live in a helper that compiles and runs on
    /// every platform, so host (Linux) CI proves the exact Windows logic:
    /// `C:` is drive-relative and must never be the product of normalization.
    #[test]
    fn windows_drive_root_normalization_keeps_drive_paths_rooted() {
        for (input, expected) in [
            (r"C:\", r"C:\"),
            (r"C:\\\", r"C:\"),
            (r"C:\.", r"C:\"),
            (r"C:\.\", r"C:\"),
            (r"C:/./", r"C:\"),
            (r"C:\link\.\", r"C:\link"),
            (r"C:\link\", r"C:\link"),
            (r"C:\link", r"C:\link"),
            (r"C:\link/.", r"C:\link"),
            (r"C:/link/./", r"C:/link"),
            (r"\", r"\"),
        ] {
            assert_eq!(
                normalize_parent_text(input, &WINDOWS_PATH_SEPARATORS),
                expected,
                "input={input:?}"
            );
        }
        // The stripping step re-roots on its own, so the drive-relative `C:`
        // cannot escape to callers that inspect the stripped prefix.
        assert_eq!(
            strip_trailing_dot_chars(r"C:\.", &WINDOWS_PATH_SEPARATORS).as_deref(),
            Some(r"C:\")
        );
        assert_eq!(
            strip_trailing_dot_chars(r"C:\link\.", &WINDOWS_PATH_SEPARATORS).as_deref(),
            Some(r"C:\link")
        );
        assert!(strip_trailing_dot_chars(r"C:\link", &WINDOWS_PATH_SEPARATORS).is_none());
        // Only trimming that would leave a bare drive prefix re-roots the path;
        // an explicitly drive-relative input keeps its meaning.
        assert_eq!(normalize_parent_text("C:", &WINDOWS_PATH_SEPARATORS), "C:");
    }

    #[tokio::test]
    async fn cron_run_rejects_missing_or_blank_and_redacts_summary() {
        let (dir, _home, store) = seed_test_profile();
        let blank_cli = test_cli(&dir, &["cron", "run", "   "]);
        let mut buf = Vec::new();
        assert!(matches!(
            execute(&blank_cli, &mut buf).await.unwrap_err(),
            HermesError::Validation(_)
        ));

        let missing_cli = test_cli(&dir, &["cron", "run", "no-such-job"]);
        let mut buf = Vec::new();
        assert!(matches!(
            execute(&missing_cli, &mut buf).await.unwrap_err(),
            HermesError::NotFound(_)
        ));

        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", OPAQUE_SECRET).unwrap();
        let executor: Arc<dyn JobExecutor> = Arc::new(StubCronExecutor {
            reply: format!("used {OPAQUE_SECRET} and {PATTERN_SECRET}"),
        });
        let scheduler = CronScheduler::new(Arc::clone(&store), 2, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_secret_scope(secrets.clone())
            .with_executor(executor);
        let raw_prompt = "TOP_SECRET_RAW_CRON_PROMPT_991";
        let job = scheduler
            .create_job("nightly", "0 0 * * *", raw_prompt, "cli", None)
            .unwrap();

        let mut json_buf = Vec::new();
        let mut json_printer = Printer::new(&mut json_buf, true);
        run_cron_job_now(&scheduler, &job.id, &secrets, &mut json_printer)
            .await
            .unwrap();
        let json_out = String::from_utf8(json_buf).unwrap();
        assert!(!json_out.contains(OPAQUE_SECRET), "{json_out}");
        assert!(!json_out.contains(PATTERN_SECRET), "{json_out}");
        assert!(!json_out.contains(raw_prompt), "{json_out}");
        let parsed: Value = serde_json::from_str(&json_out).unwrap();
        assert_eq!(parsed["job_id"], job.id);
        assert_eq!(parsed["status"], "success");

        let mut text_buf = Vec::new();
        let mut text_printer = Printer::new(&mut text_buf, false);
        run_cron_job_now(&scheduler, &job.id, &secrets, &mut text_printer)
            .await
            .unwrap();
        let text_out = String::from_utf8(text_buf).unwrap();
        assert!(!text_out.contains(OPAQUE_SECRET), "{text_out}");
        assert!(!text_out.contains(PATTERN_SECRET), "{text_out}");
        assert!(!text_out.contains(raw_prompt), "{text_out}");
        assert!(text_out.contains(&job.id), "{text_out}");
    }

    #[test]
    fn cli_parses_sessions_compress_checkpoints_and_hooks() {
        let compress_cli =
            Cli::try_parse_from(["hermes", "--json", "sessions", "compress", "sess-9"]).unwrap();
        assert!(compress_cli.json);
        assert!(matches!(
            compress_cli.command,
            Some(Command::Sessions(SessionsCommand::Compress { ref id })) if id == "sess-9"
        ));

        let list_cli = Cli::try_parse_from(["hermes", "checkpoints", "list", "sess-9"]).unwrap();
        assert!(matches!(
            list_cli.command,
            Some(Command::Checkpoints(CheckpointsCommand::List { ref session_id }))
                if session_id == "sess-9"
        ));

        let rollback_latest =
            Cli::try_parse_from(["hermes", "checkpoints", "rollback", "sess-9"]).unwrap();
        assert!(matches!(
            rollback_latest.command,
            Some(Command::Checkpoints(CheckpointsCommand::Rollback {
                ref session_id,
                checkpoint_id: None,
            })) if session_id == "sess-9"
        ));

        let rollback_specific =
            Cli::try_parse_from(["hermes", "checkpoints", "rollback", "sess-9", "1-0"]).unwrap();
        assert!(matches!(
            rollback_specific.command,
            Some(Command::Checkpoints(CheckpointsCommand::Rollback {
                ref session_id,
                ref checkpoint_id,
            })) if session_id == "sess-9" && checkpoint_id.as_deref() == Some("1-0")
        ));

        let hooks_cli = Cli::try_parse_from(["hermes", "--json", "hooks"]).unwrap();
        assert!(hooks_cli.json);
        assert!(matches!(hooks_cli.command, Some(Command::Hooks)));
    }

    #[tokio::test]
    async fn sessions_compress_validates_id_checks_missing_and_renders_counts_only() {
        let (dir, home, store) = seed_test_profile();

        for bad in ["", "   ", "sess\x001", "sess\u{202e}1"] {
            let cli = test_cli(&dir, &["sessions", "compress", bad]);
            let mut buf = Vec::new();
            assert!(matches!(
                execute(&cli, &mut buf).await.unwrap_err(),
                HermesError::Validation(_)
            ));
        }

        let missing_id = format!("missing-{OPAQUE_SECRET}");
        let missing_cli = test_cli(&dir, &["sessions", "compress", &missing_id]);
        let mut buf = Vec::new();
        let err = execute(&missing_cli, &mut buf).await.unwrap_err();
        assert!(matches!(err, HermesError::NotFound(_)));
        assert!(!err.to_string().contains(OPAQUE_SECRET), "{err}");

        // Exercise real `run_session_compress` with a deterministic 1-message session (no network).
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", OPAQUE_SECRET).unwrap();
        let secrets = Arc::new(secrets);
        let workspace = dir.path().join("ws");
        fs::create_dir_all(&workspace).unwrap();
        insert_sample_session(&store, "sess-compact", "Compact test", "hermes");
        let agent = AIAgent::new(
            hermes_agent::AgentConfig {
                config: HermesConfig::default(),
                context_window: 128_000,
                workspace_root: workspace.clone(),
                home: home.clone(),
            },
            Arc::new(hermes_providers::types::MockProvider::new(Vec::new())),
            Arc::new(hermes_tools::build_default_registry()),
            Arc::clone(&store),
            Arc::new(hermes_skills::SkillManager::new(&home, Vec::new())),
            Arc::clone(&secrets),
            Arc::new(DenyAllApprovalHandler),
            Arc::new(hermes_terminal::LocalTerminal::new(workspace.clone())),
            Arc::new(hermes_terminal::BackgroundProcessRegistry::new(&workspace)),
            Vec::new(),
        )
        .unwrap();

        let mut json_buf = Vec::new();
        let mut json_printer = Printer::new(&mut json_buf, true);
        run_session_compress(
            &agent,
            &SessionId("sess-compact".to_owned()),
            &secrets,
            &mut json_printer,
        )
        .await
        .unwrap();
        let parsed: Value = serde_json::from_slice(&json_buf).unwrap();
        assert_eq!(parsed["session_id"], "sess-compact");
        assert_eq!(parsed["compressed"], false);
        assert_eq!(parsed["before_messages"], 0);
        assert_eq!(parsed["after_messages"], 0);
        assert!(parsed.get("note").is_none());

        let mut text_buf = Vec::new();
        let mut text_printer = Printer::new(&mut text_buf, false);
        render_compression_outcome("sess-compact", true, 12, 4, &secrets, &mut text_printer)
            .unwrap();
        assert_eq!(
            String::from_utf8(text_buf).unwrap().trim(),
            "Compacted session sess-compact: 12 -> 4 messages."
        );

        let mut noop_buf = Vec::new();
        let mut noop_printer = Printer::new(&mut noop_buf, false);
        render_compression_outcome("sess-compact", false, 2, 2, &secrets, &mut noop_printer)
            .unwrap();
        assert_eq!(
            String::from_utf8(noop_buf).unwrap().trim(),
            "Session sess-compact did not require compaction (2 messages)."
        );
    }

    #[tokio::test]
    async fn checkpoints_reject_invalid_ids_and_unconfigured_or_empty() {
        let (dir, home, _store) = seed_test_profile();
        let workspace = dir.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", OPAQUE_SECRET).unwrap();

        // Reject blank and control/bidi session IDs and checkpoint IDs.
        for bad_session in ["", "   ", "sess\n1", "sess\u{202e}1"] {
            let mut buf = Vec::new();
            let mut printer = Printer::new(&mut buf, false);
            assert!(matches!(
                run_checkpoints_list(None, &workspace, bad_session, &secrets, &mut printer)
                    .await
                    .unwrap_err(),
                HermesError::Validation(_)
            ));
            let mut buf = Vec::new();
            let mut printer = Printer::new(&mut buf, false);
            assert!(matches!(
                run_checkpoints_rollback(
                    None,
                    &workspace,
                    bad_session,
                    None,
                    &secrets,
                    &mut printer,
                )
                .await
                .unwrap_err(),
                HermesError::Validation(_)
            ));
        }
        for bad_cp in ["", "   ", "1-0\n", "1-0\x00", "1-0\u{202e}"] {
            let mut buf = Vec::new();
            let mut printer = Printer::new(&mut buf, false);
            assert!(matches!(
                run_checkpoints_rollback(
                    None,
                    &workspace,
                    "sess-cp",
                    Some(bad_cp),
                    &secrets,
                    &mut printer,
                )
                .await
                .unwrap_err(),
                HermesError::Validation(_)
            ));
        }

        // Unconfigured checkpoints manager fails closed with Validation.
        let mut buf = Vec::new();
        let mut printer = Printer::new(&mut buf, false);
        assert!(matches!(
            run_checkpoints_list(None, &workspace, "sess-cp", &secrets, &mut printer)
                .await
                .unwrap_err(),
            HermesError::Validation(_)
        ));
        let mut buf = Vec::new();
        let mut printer = Printer::new(&mut buf, false);
        assert!(matches!(
            run_checkpoints_rollback(None, &workspace, "sess-cp", None, &secrets, &mut printer)
                .await
                .unwrap_err(),
            HermesError::Validation(_)
        ));

        // Empty manager returns empty list and NotFound rollback without creating store dirs.
        let manager =
            CheckpointManager::new(home.root().to_path_buf(), DEFAULT_MAX_CHECKPOINTS).unwrap();
        let mut empty_text = Vec::new();
        let mut printer = Printer::new(&mut empty_text, false);
        run_checkpoints_list(
            Some(&manager),
            &workspace,
            "sess-cp",
            &secrets,
            &mut printer,
        )
        .await
        .unwrap();
        assert_eq!(
            String::from_utf8(empty_text).unwrap().trim(),
            "No checkpoints found for session sess-cp."
        );
        let mut empty_json = Vec::new();
        let mut printer = Printer::new(&mut empty_json, true);
        run_checkpoints_list(
            Some(&manager),
            &workspace,
            "sess-cp",
            &secrets,
            &mut printer,
        )
        .await
        .unwrap();
        let parsed_empty: Value = serde_json::from_slice(&empty_json).unwrap();
        assert_eq!(parsed_empty["count"], 0);
        assert_eq!(parsed_empty["checkpoints"].as_array().unwrap().len(), 0);
        let mut buf = Vec::new();
        let mut printer = Printer::new(&mut buf, false);
        assert!(matches!(
            run_checkpoints_rollback(
                Some(&manager),
                &workspace,
                "sess-cp",
                None,
                &secrets,
                &mut printer,
            )
            .await
            .unwrap_err(),
            HermesError::NotFound(_)
        ));
        let checkpoints_store = home.root().join("checkpoints").join("store");
        if checkpoints_store.exists() {
            for entry in fs::read_dir(&checkpoints_store).unwrap() {
                let entry = entry.unwrap();
                assert!(
                    entry.path().extension().is_some_and(|ext| ext == "lock"),
                    "empty checkpoint commands must not initialize shadow repos: {:?}",
                    entry.path()
                );
            }
        }
    }

    #[tokio::test]
    async fn checkpoints_list_sorts_redacts_and_rolls_back_real_snapshots() {
        let (dir, home, _store) = seed_test_profile();
        let workspace = dir.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", OPAQUE_SECRET).unwrap();
        let manager =
            CheckpointManager::new(home.root().to_path_buf(), DEFAULT_MAX_CHECKPOINTS).unwrap();

        // Real shadow-git snapshots: verify ordering, path/secret redaction, and rollback.
        let note_file = workspace.join("note.txt");
        fs::write(&note_file, "v1\n").unwrap();
        let cp1 = manager
            .snapshot(
                &workspace,
                "sess-cp",
                1,
                &format!("turn one {OPAQUE_SECRET} {PATTERN_SECRET}"),
            )
            .await
            .unwrap()
            .unwrap();
        fs::write(&note_file, "v2\n").unwrap();
        let cp2 = manager
            .snapshot(&workspace, "sess-cp", 2, "turn two")
            .await
            .unwrap()
            .unwrap();

        let mut list_json = Vec::new();
        let mut printer = Printer::new(&mut list_json, true);
        run_checkpoints_list(
            Some(&manager),
            &workspace,
            "sess-cp",
            &secrets,
            &mut printer,
        )
        .await
        .unwrap();
        let list_raw = String::from_utf8(list_json).unwrap();
        assert!(!list_raw.contains(OPAQUE_SECRET), "{list_raw}");
        assert!(!list_raw.contains(PATTERN_SECRET), "{list_raw}");
        assert!(
            !list_raw.contains(workspace.to_str().unwrap()),
            "raw workspace path leaked: {list_raw}"
        );
        let parsed_list: Value = serde_json::from_str(&list_raw).unwrap();
        assert_eq!(parsed_list["session_id"], "sess-cp");
        assert_eq!(parsed_list["count"], 2);
        let items = parsed_list["checkpoints"].as_array().unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0]["id"], cp1.id);
        assert_eq!(items[0]["turn"], 1);
        assert_eq!(items[1]["id"], cp2.id);
        assert_eq!(items[1]["turn"], 2);
        assert!(items[0].get("workspace").is_none());
        assert!(items[0].get("commit").is_none());

        // Mutate file then roll back to latest (None -> cp2).
        fs::write(&note_file, "dirty\n").unwrap();
        let mut rb_json = Vec::new();
        let mut printer = Printer::new(&mut rb_json, true);
        run_checkpoints_rollback(
            Some(&manager),
            &workspace,
            "sess-cp",
            None,
            &secrets,
            &mut printer,
        )
        .await
        .unwrap();
        let parsed_rb: Value = serde_json::from_slice(&rb_json).unwrap();
        assert_eq!(parsed_rb["session_id"], "sess-cp");
        assert_eq!(parsed_rb["checkpoint_id"], cp2.id);
        assert_eq!(parsed_rb["turn"], 2);
        assert_eq!(parsed_rb["restored"], true);
        assert_eq!(fs::read_to_string(&note_file).unwrap(), "v2\n");

        // Roll back explicitly to cp1.
        let mut rb_text = Vec::new();
        let mut printer = Printer::new(&mut rb_text, false);
        run_checkpoints_rollback(
            Some(&manager),
            &workspace,
            "sess-cp",
            Some(&cp1.id),
            &secrets,
            &mut printer,
        )
        .await
        .unwrap();
        assert_eq!(
            String::from_utf8(rb_text).unwrap().trim(),
            format!("Rolled back workspace to checkpoint {} (turn 1).", cp1.id)
        );
        assert_eq!(fs::read_to_string(&note_file).unwrap(), "v1\n");

        // Checkpoint error redaction masks Tool/Io payloads and scrubs secrets.
        let masked_tool = redact_checkpoint_error(
            HermesError::Tool(format!("git failed with {OPAQUE_SECRET} in /secret/path")),
            &secrets,
        );
        assert_eq!(
            masked_tool.to_string(),
            "tool error: Checkpoint operation failed."
        );
    }

    #[tokio::test]
    async fn hooks_command_renders_counts_and_plan_gate_states_without_secrets() {
        let (dir, _home, _store) = seed_test_profile();
        let home_str = dir.path().to_str().unwrap();

        let mut text_buf = Vec::new();
        execute(&test_cli(&dir, &["hooks"]), &mut text_buf)
            .await
            .unwrap();
        let text_out = String::from_utf8(text_buf).unwrap();
        assert_eq!(
            text_out.trim(),
            "Tool interceptors: 0 total (0 custom) | plan gate: unconfigured"
        );
        assert!(!text_out.contains(OPAQUE_SECRET));
        assert!(!text_out.contains(home_str));

        let mut json_buf = Vec::new();
        execute(&test_cli(&dir, &["--json", "hooks"]), &mut json_buf)
            .await
            .unwrap();
        let json_raw = String::from_utf8(json_buf).unwrap();
        assert!(!json_raw.contains(OPAQUE_SECRET));
        assert!(!json_raw.contains(home_str));
        let parsed: Value = serde_json::from_str(&json_raw).unwrap();
        assert_eq!(parsed["total_interceptors"], 0);
        assert_eq!(parsed["custom_interceptors"], 0);
        assert_eq!(parsed["plan_gate"], "unconfigured");

        for (total, has_plan, active, expected_custom, expected_gate) in [
            (2, false, false, 2, "unconfigured"),
            (1, true, false, 0, "disabled"),
            (3, true, true, 2, "enabled"),
        ] {
            let mut buf = Vec::new();
            let mut printer = Printer::new(&mut buf, true);
            render_hooks_summary(total, has_plan, active, &mut printer).unwrap();
            let val: Value = serde_json::from_slice(&buf).unwrap();
            assert_eq!(val["total_interceptors"], total);
            assert_eq!(val["custom_interceptors"], expected_custom);
            assert_eq!(val["plan_gate"], expected_gate);
        }
    }

    #[test]
    fn cli_parses_profile_and_pairing_subcommands() {
        let list_cli = Cli::try_parse_from(["hermes", "--json", "profile", "list"]).unwrap();
        assert!(list_cli.json);
        assert!(matches!(
            list_cli.command,
            Some(Command::Profile(ProfileCommand::List))
        ));

        let current_cli =
            Cli::try_parse_from(["hermes", "--profile", "work", "profile", "current"]).unwrap();
        assert_eq!(current_cli.profile, "work");
        assert!(matches!(
            current_cli.command,
            Some(Command::Profile(ProfileCommand::Current))
        ));

        let show_default = Cli::try_parse_from(["hermes", "profile", "show"]).unwrap();
        assert!(matches!(
            show_default.command,
            Some(Command::Profile(ProfileCommand::Show { name: None }))
        ));

        let show_named = Cli::try_parse_from(["hermes", "profile", "show", "ops-1"]).unwrap();
        assert!(matches!(
            show_named.command,
            Some(Command::Profile(ProfileCommand::Show { ref name }))
                if name.as_deref() == Some("ops-1")
        ));

        let pairing_list = Cli::try_parse_from([
            "hermes",
            "--json",
            "pairing",
            "list",
            "--platform",
            "telegram",
        ])
        .unwrap();
        assert!(pairing_list.json);
        assert!(matches!(
            pairing_list.command,
            Some(Command::Pairing(PairingCommand::List { ref platform }))
                if platform.as_deref() == Some("telegram")
        ));

        let pairing_revoke =
            Cli::try_parse_from(["hermes", "pairing", "revoke", "telegram", "42"]).unwrap();
        assert!(matches!(
            pairing_revoke.command,
            Some(Command::Pairing(PairingCommand::Revoke {
                ref platform,
                ref sender_id,
            })) if platform == "telegram" && sender_id == "42"
        ));
    }

    #[tokio::test]
    async fn profile_describe_clears_reads_and_updates_explicit_text() {
        let (dir, home, _store) = seed_test_profile();
        fs::write(
            home.root().join(hermes_core::PROFILE_METADATA_FILE_NAME),
            "name: fixture\ndescription: keep me\ndescription_auto: false\ncustom: retained\n",
        )
        .unwrap();

        let mut cleared = Vec::new();
        execute(
            &test_cli(&dir, &["profile", "describe", PROFILE_NAME, "--text", ""]),
            &mut cleared,
        )
        .await
        .unwrap();
        assert_eq!(
            hermes_core::read_profile_description(home.root()).unwrap(),
            ""
        );
        let cleared = String::from_utf8(cleared).unwrap();
        assert!(cleared.contains("Cleared the description"));
        assert!(!cleared.contains("keep me"));

        hermes_core::write_profile_description(home.root(), "keep me").unwrap();
        let mut shown = Vec::new();
        execute(
            &test_cli(&dir, &["profile", "describe", PROFILE_NAME]),
            &mut shown,
        )
        .await
        .unwrap();
        assert_eq!(String::from_utf8(shown).unwrap(), "keep me\n");
        assert_eq!(
            hermes_core::read_profile_description(home.root()).unwrap(),
            "keep me"
        );

        let mut whitespace = Vec::new();
        execute(
            &test_cli(
                &dir,
                &["profile", "describe", PROFILE_NAME, "--text", " \t "],
            ),
            &mut whitespace,
        )
        .await
        .unwrap();
        assert!(
            String::from_utf8(whitespace)
                .unwrap()
                .contains("Cleared the description")
        );
        assert_eq!(
            hermes_core::read_profile_description(home.root()).unwrap(),
            ""
        );

        let mut updated = Vec::new();
        execute(
            &test_cli(
                &dir,
                &[
                    "profile",
                    "describe",
                    PROFILE_NAME,
                    "--text",
                    "runs the kanban lane",
                ],
            ),
            &mut updated,
        )
        .await
        .unwrap();
        assert!(
            String::from_utf8(updated)
                .unwrap()
                .contains("Description updated")
        );
        assert_eq!(
            hermes_core::read_profile_description(home.root()).unwrap(),
            "runs the kanban lane"
        );
        let metadata =
            fs::read_to_string(home.root().join(hermes_core::PROFILE_METADATA_FILE_NAME)).unwrap();
        assert!(metadata.contains("custom: retained"));
        assert!(metadata.contains("description_auto: false"));
    }

    #[tokio::test]
    async fn profile_describe_auto_summarizes_local_configuration_and_honors_overwrite() {
        let (dir, home, _store) = seed_test_profile();
        fs::write(
            home.config_file(),
            "provider: local\nmodel: local-reasoner\n",
        )
        .unwrap();
        fs::write(home.soul_file(), "Keeps response guidelines concise.\n").unwrap();
        let generated = format!(
            "{PROFILE_NAME} profile using local/local-reasoner. Persona: Keeps response guidelines concise."
        );

        let mut auto_output = Vec::new();
        execute(
            &test_cli(&dir, &["profile", "describe", PROFILE_NAME, "--auto"]),
            &mut auto_output,
        )
        .await
        .unwrap();
        assert_eq!(
            hermes_core::read_profile_description(home.root()).unwrap(),
            generated
        );

        hermes_core::write_profile_description(home.root(), "hand written").unwrap();
        let mut skipped_output = Vec::new();
        execute(
            &test_cli(&dir, &["profile", "describe", PROFILE_NAME, "--auto"]),
            &mut skipped_output,
        )
        .await
        .unwrap();
        assert!(String::from_utf8(skipped_output).unwrap().contains("Kept"));
        assert_eq!(
            hermes_core::read_profile_description(home.root()).unwrap(),
            "hand written"
        );

        let mut overwrite_output = Vec::new();
        execute(
            &test_cli(
                &dir,
                &["profile", "describe", PROFILE_NAME, "--auto", "--overwrite"],
            ),
            &mut overwrite_output,
        )
        .await
        .unwrap();
        assert_eq!(
            hermes_core::read_profile_description(home.root()).unwrap(),
            generated
        );
    }

    #[tokio::test]
    async fn profile_describe_all_auto_processes_profiles_and_supports_overwrite() {
        let (dir, home, _store) = seed_test_profile();
        fs::write(
            dir.path().join("config.yaml"),
            "provider: local\nmodel: default-model\n",
        )
        .unwrap();
        fs::write(home.config_file(), "provider: local\nmodel: batch-model\n").unwrap();
        let alpha = dir.path().join("profiles").join("alpha");
        fs::create_dir_all(&alpha).unwrap();
        fs::write(
            alpha.join("config.yaml"),
            "provider: local\nmodel: alpha-model\n",
        )
        .unwrap();
        fs::write(
            alpha.join(hermes_core::PROFILE_METADATA_FILE_NAME),
            "description: keep existing\n",
        )
        .unwrap();

        let mut all_output = Vec::new();
        execute(
            &test_cli(&dir, &["profile", "describe", "--all", "--auto"]),
            &mut all_output,
        )
        .await
        .unwrap();
        assert_eq!(
            hermes_core::read_profile_description(dir.path()).unwrap(),
            "default profile using local/default-model."
        );
        assert_eq!(
            hermes_core::read_profile_description(home.root()).unwrap(),
            format!("{PROFILE_NAME} profile using local/batch-model.")
        );
        assert_eq!(
            hermes_core::read_profile_description(&alpha).unwrap(),
            "keep existing"
        );

        let mut overwrite_output = Vec::new();
        execute(
            &test_cli(
                &dir,
                &["profile", "describe", "--all", "--auto", "--overwrite"],
            ),
            &mut overwrite_output,
        )
        .await
        .unwrap();
        assert_eq!(
            hermes_core::read_profile_description(&alpha).unwrap(),
            "alpha profile using local/alpha-model."
        );
    }

    #[test]
    fn profile_describe_empty_text_rejects_auto_before_the_describer_seam() {
        let directory = tempfile::tempdir().unwrap();
        let base_home = HermesHome::resolve(Some(directory.path()), Some(DEFAULT_PROFILE)).unwrap();

        let mut buffer = Vec::new();
        let mut printer = Printer::new(&mut buffer, false);
        let error = run_profile_describe_with_auto(
            &base_home,
            Some("missing-profile"),
            Some(""),
            true,
            false,
            false,
            &mut printer,
            |_| panic!("the --auto path ran even though --text was given"),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("--text is mutually exclusive with --auto"),
            "{error}"
        );

        let mut buffer = Vec::new();
        let mut printer = Printer::new(&mut buffer, false);
        let error = run_profile_describe_with_auto(
            &base_home,
            None,
            Some(""),
            true,
            false,
            true,
            &mut printer,
            |_| panic!("the --all describer ran even though --text was given"),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("--all is mutually exclusive with a profile name / --text"),
            "{error}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn profile_describe_rejects_a_symlinked_profiles_directory() {
        use std::os::unix::fs::symlink;

        let base = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let external_profile = outside.path().join("work");
        fs::create_dir(&external_profile).unwrap();
        let metadata = external_profile.join(hermes_core::PROFILE_METADATA_FILE_NAME);
        fs::write(&metadata, "description: untouched\n").unwrap();
        symlink(outside.path(), base.path().join("profiles")).unwrap();

        let mut output = Vec::new();
        let error = execute(
            &test_cli(
                &base,
                &["profile", "describe", "work", "--text", "replacement"],
            ),
            &mut output,
        )
        .await
        .unwrap_err();

        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert_eq!(
            fs::read_to_string(metadata).unwrap(),
            "description: untouched\n"
        );
    }

    #[tokio::test]
    async fn profile_list_current_and_show_filter_invalid_symlinks_and_omit_secrets() {
        let (dir, _home, _store) = seed_test_profile();
        let profiles_dir = dir.path().join("profiles");
        fs::create_dir_all(profiles_dir.join("alpha")).unwrap();
        fs::create_dir_all(profiles_dir.join("zeta")).unwrap();
        fs::create_dir_all(profiles_dir.join(".hidden-bad")).unwrap();
        fs::create_dir_all(profiles_dir.join("bad space")).unwrap();
        fs::write(profiles_dir.join("not-a-dir"), b"file").unwrap();
        #[cfg(unix)]
        {
            let outside = tempfile::tempdir().unwrap();
            std::os::unix::fs::symlink(outside.path(), profiles_dir.join("sym-link")).unwrap();
        }
        HermesConfig::default()
            .save_atomic(&profiles_dir.join("alpha").join("config.yaml"))
            .unwrap();

        let mut json_buf = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "profile", "list"]),
            &mut json_buf,
        )
        .await
        .unwrap();
        let raw = String::from_utf8(json_buf).unwrap();
        assert!(!raw.contains(OPAQUE_SECRET));
        let parsed: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed["active"], PROFILE_NAME);
        assert_eq!(parsed["truncated"], false);
        let items = parsed["profiles"].as_array().unwrap();
        let names: Vec<&str> = items
            .iter()
            .map(|item| item["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, vec!["alpha", "default", PROFILE_NAME, "zeta"]);
        assert!(
            items.iter().any(|item| {
                item["name"] == PROFILE_NAME && item["active"] == Value::Bool(true)
            })
        );

        // Text list marks active profile.
        let mut text_buf = Vec::new();
        execute(&test_cli(&dir, &["profile", "list"]), &mut text_buf)
            .await
            .unwrap();
        let text = String::from_utf8(text_buf).unwrap();
        assert!(
            text.contains(&format!("* {PROFILE_NAME} (active)")),
            "{text}"
        );
        assert!(!text.contains("sym-link"));
        assert!(!text.contains("not-a-dir"));
        assert!(!text.contains(".hidden-bad"));

        // `profile current` prints active profile name.
        let mut cur_buf = Vec::new();
        execute(&test_cli(&dir, &["profile", "current"]), &mut cur_buf)
            .await
            .unwrap();
        assert_eq!(String::from_utf8(cur_buf).unwrap().trim(), PROFILE_NAME);

        // `profile show` for named, default, invalid (without echoing input), symlink, and missing.
        let mut show_buf = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "profile", "show", "alpha"]),
            &mut show_buf,
        )
        .await
        .unwrap();
        let show_val: Value = serde_json::from_slice(&show_buf).unwrap();
        assert_eq!(show_val["name"], "alpha");
        assert_eq!(show_val["active"], false);
        assert_eq!(show_val["directory_exists"], true);
        assert_eq!(show_val["config_exists"], true);
        assert_eq!(show_val["db_exists"], false);

        let mut show_active = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "profile", "show"]),
            &mut show_active,
        )
        .await
        .unwrap();
        let active_raw = String::from_utf8(show_active).unwrap();
        assert!(!active_raw.contains(OPAQUE_SECRET));
        let active_val: Value = serde_json::from_str(&active_raw).unwrap();
        assert_eq!(active_val["name"], PROFILE_NAME);
        assert_eq!(active_val["active"], true);
        assert_eq!(active_val["db_exists"], true);

        let mut show_default = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "profile", "show", "default"]),
            &mut show_default,
        )
        .await
        .unwrap();
        let default_val: Value = serde_json::from_slice(&show_default).unwrap();
        assert_eq!(default_val["name"], "default");
        assert_eq!(default_val["directory_exists"], true);

        let bad_secret_name = format!("../{OPAQUE_SECRET}");
        let mut buf = Vec::new();
        let err = execute(
            &test_cli(&dir, &["profile", "show", &bad_secret_name]),
            &mut buf,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, HermesError::Validation(_)));
        assert!(!err.to_string().contains(OPAQUE_SECRET), "{err}");

        let mut buf = Vec::new();
        assert!(matches!(
            execute(
                &test_cli(&dir, &["profile", "show", "missing-prof"]),
                &mut buf
            )
            .await
            .unwrap_err(),
            HermesError::NotFound(_)
        ));

        #[cfg(unix)]
        {
            let mut buf = Vec::new();
            assert!(matches!(
                execute(&test_cli(&dir, &["profile", "show", "sym-link"]), &mut buf)
                    .await
                    .unwrap_err(),
                HermesError::Security(_)
            ));
        }

        // Bounded truncation returns deterministically sorted smallest names.
        let mut trunc_buf = Vec::new();
        let mut printer = Printer::new(&mut trunc_buf, true);
        run_profile_list(dir.path(), PROFILE_NAME, 2, &mut printer).unwrap();
        let trunc_val: Value = serde_json::from_slice(&trunc_buf).unwrap();
        assert_eq!(trunc_val["count"], 2);
        assert_eq!(trunc_val["truncated"], true);
        let trunc_names: Vec<&str> = trunc_val["profiles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item["name"].as_str().unwrap())
            .collect();
        assert_eq!(trunc_names, vec!["alpha", "default"]);
    }

    #[tokio::test]
    async fn pairing_list_sorts_filters_redacts_and_handles_empty() {
        const PAIRING_SECRET: &str = "opaque-pairing-hmac-771234";
        let (dir, home, _store) = seed_test_profile();
        let mut env_file = OpenOptions::new()
            .append(true)
            .open(home.env_file())
            .unwrap();
        writeln!(env_file, "HERMES_PAIRING_SECRET={PAIRING_SECRET}").unwrap();
        drop(env_file);

        // Missing config.yaml returns empty list cleanly.
        let mut empty_buf = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "pairing", "list"]),
            &mut empty_buf,
        )
        .await
        .unwrap();
        let empty_raw = String::from_utf8(empty_buf).unwrap();
        assert!(!empty_raw.contains(PAIRING_SECRET));
        let empty_val: Value = serde_json::from_str(&empty_raw).unwrap();
        assert_eq!(empty_val["count"], 0);
        assert_eq!(empty_val["pairing_secret_configured"], true);
        assert_eq!(empty_val["pending_codes_ephemeral"], true);

        // Seed durable gateway.allow_from (including bare entry, duplicate, and secret leak).
        let mut cfg = HermesConfig::default();
        cfg.gateway.allow_from = vec![
            "webhook:bob".to_owned(),
            "telegram:42".to_owned(),
            "telegram:42".to_owned(),
            format!("telegram:{PAIRING_SECRET}"),
            "bare-ignored".to_owned(),
        ];
        cfg.gateway.allow_admin_from = vec!["admin-1".to_owned()];
        cfg.save_atomic(&home.config_file()).unwrap();

        let mut list_buf = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "pairing", "list"]),
            &mut list_buf,
        )
        .await
        .unwrap();
        let list_raw = String::from_utf8(list_buf).unwrap();
        assert!(!list_raw.contains(PAIRING_SECRET), "{list_raw}");
        assert!(!list_raw.contains("bare-ignored"), "{list_raw}");
        assert!(!list_raw.contains("admin-1"), "{list_raw}");
        let list_val: Value = serde_json::from_str(&list_raw).unwrap();
        assert_eq!(list_val["count"], 3);
        assert_eq!(list_val["ignored_bare_count"], 1);
        assert_eq!(list_val["allow_admin_from_count"], 1);
        let entries = list_val["entries"].as_array().unwrap();
        assert_eq!(entries[0]["platform"], "telegram");
        assert_eq!(entries[0]["sender_id"], "42");
        assert_eq!(entries[1]["platform"], "telegram");
        assert_eq!(entries[1]["sender_id"], "[REDACTED]");
        assert_eq!(entries[2]["platform"], "webhook");
        assert_eq!(entries[2]["sender_id"], "bob");

        // Filter by platform (case-insensitive normalized).
        let mut filtered_buf = Vec::new();
        execute(
            &test_cli(
                &dir,
                &["--json", "pairing", "list", "--platform", "WEBHOOK"],
            ),
            &mut filtered_buf,
        )
        .await
        .unwrap();
        let filtered_val: Value = serde_json::from_slice(&filtered_buf).unwrap();
        assert_eq!(filtered_val["count"], 1);
        assert_eq!(filtered_val["entries"][0]["sender_id"], "bob");
    }

    #[tokio::test]
    async fn pairing_revoke_validates_persists_atomically_and_refuses_symlinks() {
        const PAIRING_SECRET: &str = "opaque-pairing-hmac-771234";
        let (dir, home, _store) = seed_test_profile();
        let mut cfg = HermesConfig::default();
        cfg.gateway.allow_from = vec![
            "webhook:bob".to_owned(),
            "telegram:42".to_owned(),
            "telegram:42".to_owned(),
        ];
        cfg.save_atomic(&home.config_file()).unwrap();

        // Invalid platform / sender IDs fail without echoing input.
        let long_id = "x".repeat(MAX_CLI_IDENTIFIER_BYTES + 1);
        for bad_plat in ["", "bad/plat", "bad:plat", "bad plat", "bad\x00", &long_id] {
            let mut buf = Vec::new();
            let err = execute(
                &test_cli(&dir, &["pairing", "list", "--platform", bad_plat]),
                &mut buf,
            )
            .await
            .unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)));
            if !bad_plat.is_empty() {
                assert!(!err.to_string().contains(bad_plat), "{err}");
            }
        }
        let secret_bad_sender = format!("bad/{PAIRING_SECRET}");
        let mut buf = Vec::new();
        let err = execute(
            &test_cli(&dir, &["pairing", "revoke", "telegram", &secret_bad_sender]),
            &mut buf,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, HermesError::Validation(_)));
        assert!(!err.to_string().contains(PAIRING_SECRET), "{err}");

        // Revoke existing entry removes duplicates and persists atomically; missing -> NotFound.
        let mut rev_buf = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "pairing", "revoke", "telegram", "42"]),
            &mut rev_buf,
        )
        .await
        .unwrap();
        let rev_val: Value = serde_json::from_slice(&rev_buf).unwrap();
        assert_eq!(rev_val["revoked"], true);
        assert_eq!(rev_val["removed_count"], 2);
        let reloaded = HermesConfig::load(&home.config_file()).unwrap();
        assert!(
            !reloaded
                .gateway
                .allow_from
                .iter()
                .any(|e| e == "telegram:42")
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(home.config_file())
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        let mut buf = Vec::new();
        assert!(matches!(
            execute(
                &test_cli(&dir, &["pairing", "revoke", "telegram", "42"]),
                &mut buf
            )
            .await
            .unwrap_err(),
            HermesError::NotFound(_)
        ));

        // Refuse symlink and non-regular (directory) config.yaml on list.
        #[cfg(unix)]
        {
            let target = dir.path().join("other.yaml");
            fs::write(&target, b"").unwrap();
            fs::remove_file(home.config_file()).unwrap();
            std::os::unix::fs::symlink(&target, home.config_file()).unwrap();
            let mut buf = Vec::new();
            assert!(matches!(
                execute(&test_cli(&dir, &["pairing", "list"]), &mut buf)
                    .await
                    .unwrap_err(),
                HermesError::Security(_)
            ));
            fs::remove_file(home.config_file()).unwrap();
            fs::create_dir(home.config_file()).unwrap();
            let mut buf = Vec::new();
            assert!(
                execute(&test_cli(&dir, &["pairing", "list"]), &mut buf)
                    .await
                    .is_err()
            );
        }
    }

    #[test]
    fn cli_parses_mcp_add_remove_pin_unpin() {
        let add_cli = Cli::try_parse_from([
            "hermes",
            "--json",
            "mcp",
            "add",
            "docs",
            "--transport",
            "stdio",
            "--command",
            "npx",
            "--arg",
            "-y",
            "--arg",
            "@example/mcp",
            "--require-pinned-tools",
            "--disabled",
            "--overwrite",
        ])
        .unwrap();
        assert!(add_cli.json);
        let Some(Command::Mcp(McpCommand::Add(parsed))) = add_cli.command else {
            panic!("expected mcp add");
        };
        assert_eq!(parsed.name, "docs");
        assert_eq!(parsed.transport, "stdio");
        assert_eq!(parsed.command.as_deref(), Some("npx"));
        assert_eq!(parsed.args, vec!["-y", "@example/mcp"]);
        assert!(parsed.require_pinned_tools);
        assert!(parsed.disabled);
        assert!(parsed.overwrite);

        let rm_cli = Cli::try_parse_from(["hermes", "mcp", "remove", "docs"]).unwrap();
        assert!(matches!(
            rm_cli.command,
            Some(Command::Mcp(McpCommand::Remove { ref name })) if name == "docs"
        ));

        let pin_cli =
            Cli::try_parse_from(["hermes", "mcp", "pin", "docs", "search", "sha256:abcd"]).unwrap();
        assert!(matches!(
            pin_cli.command,
            Some(Command::Mcp(McpCommand::Pin {
                ref name,
                ref tool,
                ref sha256,
            })) if name == "docs" && tool == "search" && sha256 == "sha256:abcd"
        ));

        let unpin_cli = Cli::try_parse_from(["hermes", "mcp", "unpin", "docs", "search"]).unwrap();
        assert!(matches!(
            unpin_cli.command,
            Some(Command::Mcp(McpCommand::Unpin { ref name, ref tool }))
                if name == "docs" && tool == "search"
        ));
    }

    #[tokio::test]
    async fn mcp_add_and_remove_enforce_validation_ssrf_redaction_and_overwrite() {
        const RAW_ARG: &str = "--token=secret-mcp-arg-9981";
        const RAW_CMD: &str = "/opt/private-mcp-bin-771";
        const RAW_URL: &str = "https://mcp.example.com/v1/secret-path-441";
        let (dir, home, _store) = seed_test_profile();
        // `home` is only inspected inside the Unix-only permission assertion.
        #[cfg(not(unix))]
        let _ = &home;

        // Add stdio server with hyphenated args; confirm output hides command/args and saves 0600.
        let mut out = Vec::new();
        execute(
            &test_cli(
                &dir,
                &[
                    "--json",
                    "mcp",
                    "add",
                    "local-stdio",
                    "--command",
                    RAW_CMD,
                    "--arg",
                    "-y",
                    "--arg",
                    RAW_ARG,
                ],
            ),
            &mut out,
        )
        .await
        .unwrap();
        let raw_out = String::from_utf8(out).unwrap();
        assert!(!raw_out.contains(RAW_ARG), "{raw_out}");
        assert!(!raw_out.contains(RAW_CMD), "{raw_out}");
        let val: Value = serde_json::from_str(&raw_out).unwrap();
        assert_eq!(val["action"], "added");
        assert_eq!(val["has_command"], true);
        assert_eq!(val["argument_count"], 2);
        assert_eq!(val["has_endpoint"], false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(home.config_file())
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Duplicate without --overwrite -> Conflict (without echoing name).
        let mut buf = Vec::new();
        let err = execute(
            &test_cli(&dir, &["mcp", "add", "local-stdio", "--command", "bin"]),
            &mut buf,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, HermesError::Conflict(_)));
        assert!(!err.to_string().contains("local-stdio"), "{err}");

        // Overwrite with HTTPS + bearer_token_env updates cleanly without printing URL.
        let mut upd = Vec::new();
        execute(
            &test_cli(
                &dir,
                &[
                    "--json",
                    "mcp",
                    "add",
                    "local-stdio",
                    "--transport",
                    "https",
                    "--url",
                    RAW_URL,
                    "--bearer-token-env",
                    "MCP_DOCS_TOKEN",
                    "--require-pinned-tools",
                    "--overwrite",
                ],
            ),
            &mut upd,
        )
        .await
        .unwrap();
        let upd_raw = String::from_utf8(upd).unwrap();
        assert!(!upd_raw.contains(RAW_URL), "{upd_raw}");
        assert!(!upd_raw.contains("MCP_DOCS_TOKEN"), "{upd_raw}");
        let upd_val: Value = serde_json::from_str(&upd_raw).unwrap();
        assert_eq!(upd_val["action"], "updated");
        assert_eq!(upd_val["has_endpoint"], true);
        assert_eq!(upd_val["require_pinned_tools"], true);

        // Remove server, then repeat -> NotFound without echoing name.
        let mut rm = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "mcp", "remove", "local-stdio"]),
            &mut rm,
        )
        .await
        .unwrap();
        let rm_val: Value = serde_json::from_slice(&rm).unwrap();
        assert_eq!(rm_val["action"], "removed");
        assert_eq!(rm_val["removed"], true);
        let mut buf = Vec::new();
        let err = execute(&test_cli(&dir, &["mcp", "remove", "local-stdio"]), &mut buf)
            .await
            .unwrap_err();
        assert!(matches!(err, HermesError::NotFound(_)));
        assert!(!err.to_string().contains("local-stdio"), "{err}");

        // Loopback HTTP allowed only with --allow-private and http/sse transport.
        let mut lo = Vec::new();
        execute(
            &test_cli(
                &dir,
                &[
                    "mcp",
                    "add",
                    "loopback",
                    "--transport",
                    "http",
                    "--url",
                    "http://127.0.0.1:8080/mcp",
                    "--allow-private",
                ],
            ),
            &mut lo,
        )
        .await
        .unwrap();
        assert!(!String::from_utf8(lo).unwrap().contains("127.0.0.1"));
    }

    #[tokio::test]
    async fn mcp_add_rejects_bad_flags_urls_env_and_symlinks_without_echoing() {
        const LEAK: &str = "secret-leak-probe-5521";
        let (dir, _home, _store) = seed_test_profile();
        // Cross-transport flags are rejected by the parser itself (`--url`
        // conflicts with `--command` and `--arg`), so they never reach the
        // handler.
        for args in [
            vec![
                "mcp",
                "add",
                "a",
                "--command",
                "bin",
                "--url",
                "https://mcp.example.com",
            ],
            vec![
                "mcp",
                "add",
                "a",
                "--transport",
                "https",
                "--url",
                "https://mcp.example.com",
                "--command",
                "bin",
            ],
            vec![
                "mcp",
                "add",
                "a",
                "--transport",
                "https",
                "--url",
                "https://mcp.example.com",
                "--arg",
                "x",
            ],
        ] {
            let mut argv = vec![
                "hermes",
                "--home",
                dir.path().to_str().unwrap(),
                "--profile",
                PROFILE_NAME,
            ];
            argv.extend_from_slice(&args);
            let error = Cli::try_parse_from(argv).unwrap_err();
            assert_eq!(
                error.kind(),
                clap::error::ErrorKind::ArgumentConflict,
                "expected the parser to reject cross-transport flags for {args:?}: {error}"
            );
        }
        let bad_cases: Vec<Vec<String>> = vec![
            // SSRF / plaintext / userinfo / query / fragment URLs
            vec![
                "mcp".into(),
                "add".into(),
                "a".into(),
                "--transport".into(),
                "http".into(),
                "--url".into(),
                format!("http://169.254.169.254/{LEAK}"),
            ],
            vec![
                "mcp".into(),
                "add".into(),
                "a".into(),
                "--transport".into(),
                "http".into(),
                "--url".into(),
                format!("http://mcp.example.com/{LEAK}"),
            ],
            vec![
                "mcp".into(),
                "add".into(),
                "a".into(),
                "--transport".into(),
                "https".into(),
                "--url".into(),
                format!("https://user:{LEAK}@mcp.example.com/v1"),
            ],
            vec![
                "mcp".into(),
                "add".into(),
                "a".into(),
                "--transport".into(),
                "https".into(),
                "--url".into(),
                format!("https://mcp.example.com/v1?k={LEAK}"),
            ],
            vec![
                "mcp".into(),
                "add".into(),
                "a".into(),
                "--transport".into(),
                "https".into(),
                "--url".into(),
                format!("https://mcp.example.com/v1#{LEAK}"),
            ],
            vec![
                "mcp".into(),
                "add".into(),
                "a".into(),
                "--transport".into(),
                "http".into(),
                "--url".into(),
                "http://127.0.0.1:8080/mcp".into(),
            ],
        ];
        for args in bad_cases {
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let mut buf = Vec::new();
            let err = execute(&test_cli(&dir, &refs), &mut buf).await.unwrap_err();
            assert!(
                !err.to_string().contains(LEAK),
                "leaked for {args:?}: {err}"
            );
        }
    }

    #[tokio::test]
    async fn mcp_add_rejects_bad_env_names_and_symlinks() {
        let (dir, home, _store) = seed_test_profile();
        // `home` is only used by the Unix-only symlink assertion below.
        #[cfg(not(unix))]
        let _ = &home;
        let bad_cases: &[&[&str]] = &[
            &[
                "mcp",
                "add",
                "a",
                "--command",
                "bin",
                "--bearer-token-env",
                "lowercase_bad",
            ],
            &[
                "mcp",
                "add",
                "a",
                "--command",
                "bin",
                "--bearer-token-env",
                "LD_PRELOAD",
                "--disabled",
            ],
            &[
                "mcp",
                "add",
                "a",
                "--command",
                "bin",
                "--bearer-token-env",
                "HERMES_API_KEY",
            ],
            &["mcp", "add", "..", "--command", "bin"],
        ];
        for args in bad_cases {
            let mut buf = Vec::new();
            assert!(matches!(
                execute(&test_cli(&dir, args), &mut buf).await.unwrap_err(),
                HermesError::Validation(_)
            ));
        }

        // Refuse symlink config.yaml on mcp add.
        #[cfg(unix)]
        {
            let target = dir.path().join("other.yaml");
            fs::write(&target, b"").unwrap();
            std::os::unix::fs::symlink(&target, home.config_file()).unwrap();
            let mut buf = Vec::new();
            assert!(matches!(
                execute(
                    &test_cli(&dir, &["mcp", "add", "s", "--command", "bin"]),
                    &mut buf
                )
                .await
                .unwrap_err(),
                HermesError::Security(_)
            ));
        }
    }

    #[tokio::test]
    async fn mcp_pin_and_unpin_normalize_digests_and_enforce_not_found() {
        let (dir, home, _store) = seed_test_profile();
        let mut buf = Vec::new();
        execute(
            &test_cli(&dir, &["mcp", "add", "docs", "--command", "npx"]),
            &mut buf,
        )
        .await
        .unwrap();

        let upper_digest = "A".repeat(64);
        let lower_digest = "a".repeat(64);
        let prefixed = format!("sha256:{upper_digest}");
        let mut pin_out = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "mcp", "pin", "docs", "search", &prefixed]),
            &mut pin_out,
        )
        .await
        .unwrap();
        let pin_val: Value = serde_json::from_slice(&pin_out).unwrap();
        assert_eq!(pin_val["action"], "pinned");
        assert_eq!(pin_val["sha256"], lower_digest);
        assert_eq!(pin_val["pinned_tool_count"], 1);

        let reloaded = HermesConfig::load(&home.config_file()).unwrap();
        assert_eq!(
            reloaded.mcp_servers["docs"].pinned_tool_hashes["search"],
            lower_digest
        );
        // Verify stored pin is accepted by `hermes_tools::ToolPinStore::try_from_pins`.
        hermes_tools::ToolPinStore::try_from_pins(
            reloaded.mcp_servers["docs"].pinned_tool_hashes.clone(),
        )
        .unwrap();

        // Invalid digests rejected without echoing input.
        for bad_hash in ["", "abcd", "sha256:zzzz", &"g".repeat(64)] {
            let mut err_buf = Vec::new();
            let err = execute(
                &test_cli(&dir, &["mcp", "pin", "docs", "search", bad_hash]),
                &mut err_buf,
            )
            .await
            .unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)));
            if !bad_hash.is_empty() {
                assert!(!err.to_string().contains(bad_hash), "{err}");
            }
        }

        // Unknown server / unknown tool -> NotFound.
        let mut err_buf = Vec::new();
        assert!(matches!(
            execute(
                &test_cli(&dir, &["mcp", "pin", "missing", "search", &lower_digest]),
                &mut err_buf,
            )
            .await
            .unwrap_err(),
            HermesError::NotFound(_)
        ));

        let mut unpin_out = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "mcp", "unpin", "docs", "search"]),
            &mut unpin_out,
        )
        .await
        .unwrap();
        let unpin_val: Value = serde_json::from_slice(&unpin_out).unwrap();
        assert_eq!(unpin_val["action"], "unpinned");
        assert_eq!(unpin_val["pinned_tool_count"], 0);

        let mut err_buf = Vec::new();
        assert!(matches!(
            execute(
                &test_cli(&dir, &["mcp", "unpin", "docs", "search"]),
                &mut err_buf
            )
            .await
            .unwrap_err(),
            HermesError::NotFound(_)
        ));
    }

    #[tokio::test]
    async fn hp12h_polishes_refuse_symlink_profiles_dir_and_normalize_pairing_case() {
        let (dir, home, _store) = seed_test_profile();
        let mut cfg = HermesConfig::default();
        cfg.gateway.allow_from = vec!["Telegram:42".to_owned(), "telegram:42".to_owned()];
        cfg.save_atomic(&home.config_file()).unwrap();

        let mut list_buf = Vec::new();
        execute(
            &test_cli(
                &dir,
                &["--json", "pairing", "list", "--platform", "telegram"],
            ),
            &mut list_buf,
        )
        .await
        .unwrap();
        let list_val: Value = serde_json::from_slice(&list_buf).unwrap();
        assert_eq!(list_val["count"], 1);
        assert_eq!(list_val["entries"][0]["platform"], "telegram");
        assert_eq!(list_val["entries"][0]["sender_id"], "42");

        let mut rev_buf = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "pairing", "revoke", "telegram", "42"]),
            &mut rev_buf,
        )
        .await
        .unwrap();
        let rev_val: Value = serde_json::from_slice(&rev_buf).unwrap();
        assert_eq!(rev_val["removed_count"], 2);
        let reloaded = HermesConfig::load(&home.config_file()).unwrap();
        assert_eq!(reloaded.gateway.allow_from.len(), 0);

        #[cfg(unix)]
        {
            let base = tempfile::tempdir().unwrap();
            let outside = tempfile::tempdir().unwrap();
            std::os::unix::fs::symlink(outside.path(), base.path().join("profiles")).unwrap();
            let mut buf = Vec::new();
            let mut printer = Printer::new(&mut buf, false);
            assert!(matches!(
                run_profile_list(base.path(), DEFAULT_PROFILE, 10, &mut printer).unwrap_err(),
                HermesError::Security(_)
            ));
        }
    }

    #[test]
    fn cli_parses_backup_create_and_verify() {
        let create = Cli::try_parse_from([
            "hermes", "--json", "backup", "create", "--output", "out.json",
        ])
        .unwrap();
        assert!(create.json);
        assert!(matches!(
            create.command,
            Some(Command::Backup(BackupCommand::Create { ref output }))
                if output == Path::new("out.json")
        ));
        assert!(Cli::try_parse_from(["hermes", "backup", "create"]).is_err());

        let verify = Cli::try_parse_from(["hermes", "backup", "verify", "in.json"]).unwrap();
        assert!(matches!(
            verify.command,
            Some(Command::Backup(BackupCommand::Verify { ref path }))
                if path == Path::new("in.json")
        ));

        let restore = Cli::try_parse_from(["hermes", "backup", "restore", "in.json"]).unwrap();
        assert!(matches!(
            restore.command,
            Some(Command::Backup(BackupCommand::Restore { ref path }))
                if path == Path::new("in.json")
        ));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn backup_create_and_verify_round_trip_excludes_secrets_and_sets_0600() {
        let (dir, home, _store) = seed_test_profile();
        let cfg = "model: gpt-5\n# safe config comment\n";
        let kanban = r#"{"columns":[]}"#;
        let skills_lock = r#"{"version":1,"skills":[]}"#;
        fs::write(home.root().join("config.yaml"), cfg).unwrap();
        fs::write(home.root().join("kanban.json"), kanban).unwrap();
        fs::write(home.root().join("skills.lock.json"), skills_lock).unwrap();
        fs::write(home.root().join(".env.local"), OPAQUE_SECRET).unwrap();
        fs::create_dir_all(home.root().join("plugins")).unwrap();
        fs::write(home.root().join("plugins/plugins.lock.json"), "{}").unwrap();
        fs::write(home.root().join("notes.txt"), "not allowlisted").unwrap();

        let out_dir = tempfile::tempdir().unwrap();
        let bundle_path = out_dir.path().join("backup.json");
        let bundle_str = bundle_path.to_str().unwrap();

        let mut create_buf = Vec::new();
        execute(
            &test_cli(
                &dir,
                &["--json", "backup", "create", "--output", bundle_str],
            ),
            &mut create_buf,
        )
        .await
        .unwrap();
        let create_text = String::from_utf8(create_buf).unwrap();
        assert!(!create_text.contains(OPAQUE_SECRET));
        assert!(!create_text.contains("safe config comment"));
        let created: Value = serde_json::from_str(&create_text).unwrap();
        assert_eq!(created["action"], "created");
        assert_eq!(created["schema_version"], 1);
        assert_eq!(created["profile"], PROFILE_NAME);
        assert_eq!(created["file_count"], 3);
        assert_eq!(created["excludes_secrets"], true);
        assert_eq!(created["excluded_files"], json!([".env", "state.db"]));
        let names: Vec<&str> = created["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            vec!["config.yaml", "kanban.json", "skills.lock.json"]
        );
        assert!(created["files"][0].get("content").is_none());
        assert_eq!(
            created["files"][0]["sha256"],
            Redactor::sha256_hex(cfg.as_bytes())
        );

        let raw_bundle = fs::read_to_string(&bundle_path).unwrap();
        assert!(!raw_bundle.contains(OPAQUE_SECRET));
        assert!(!raw_bundle.contains("not allowlisted"));
        assert!(!raw_bundle.contains("delivery-ledger.json"));
        assert!(!raw_bundle.contains("plugins.lock.json"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::symlink_metadata(&bundle_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        let mut verify_buf = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "backup", "verify", bundle_str]),
            &mut verify_buf,
        )
        .await
        .unwrap();
        let verify_text = String::from_utf8(verify_buf).unwrap();
        assert!(!verify_text.contains("safe config comment"));
        let verified: Value = serde_json::from_str(&verify_text).unwrap();
        assert_eq!(verified["action"], "verified");
        assert_eq!(verified["valid"], true);
        assert_eq!(verified["file_count"], 3);

        let mut text_buf = Vec::new();
        execute(
            &test_cli(&dir, &["backup", "verify", bundle_str]),
            &mut text_buf,
        )
        .await
        .unwrap();
        assert!(String::from_utf8(text_buf).unwrap().contains("valid"));

        let missing_home = out_dir.path().join("absent-home");
        let empty_bundle = out_dir.path().join("empty.json");
        let cli = Cli::try_parse_from([
            "hermes",
            "--json",
            "--home",
            missing_home.to_str().unwrap(),
            "backup",
            "create",
            "--output",
            empty_bundle.to_str().unwrap(),
        ])
        .unwrap();
        let mut empty_buf = Vec::new();
        execute(&cli, &mut empty_buf).await.unwrap();
        let empty_val: Value = serde_json::from_slice(&empty_buf).unwrap();
        assert_eq!(empty_val["file_count"], 0);
        assert!(!missing_home.exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn backup_round_trip_restores_config_and_saved_tool_results() {
        let (dir, home, _store) = seed_test_profile();
        fs::write(home.root().join("config.yaml"), "model: gpt-5\n").unwrap();
        let saved = [
            (
                "cache/spillover/call_1_0123456789abcdef.txt",
                "spilled tool output\n",
            ),
            (
                "cache/pruned/s1_0123456789abcdef.json",
                "{\"output\":\"pruned\"}\n",
            ),
        ];
        for (rel, content) in saved {
            let path = home.root().join(rel);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, content).unwrap();
        }
        let out_dir = tempfile::tempdir().unwrap();
        let bundle_path = out_dir.path().join("backup.json");
        let bundle_str = bundle_path.to_str().unwrap();
        let mut create_buf = Vec::new();
        execute(
            &test_cli(
                &dir,
                &["--json", "backup", "create", "--output", bundle_str],
            ),
            &mut create_buf,
        )
        .await
        .unwrap();
        let created: Value = serde_json::from_slice(&create_buf).unwrap();
        assert_eq!(created["saved_result_count"], 2);

        let mut verify_buf = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "backup", "verify", bundle_str]),
            &mut verify_buf,
        )
        .await
        .unwrap();
        let verified: Value = serde_json::from_slice(&verify_buf).unwrap();
        assert_eq!(verified["saved_result_count"], 2);

        let restored_dir = tempfile::tempdir().unwrap();
        let restored_root = HermesHome::resolve(Some(restored_dir.path()), Some(PROFILE_NAME))
            .unwrap()
            .root()
            .to_path_buf();
        fs::create_dir_all(&restored_root).unwrap();
        let mut restore_buf = Vec::new();
        execute(
            &test_cli(&restored_dir, &["--json", "backup", "restore", bundle_str]),
            &mut restore_buf,
        )
        .await
        .unwrap();
        let restored: Value = serde_json::from_slice(&restore_buf).unwrap();
        assert_eq!(restored["action"], "restored");
        assert_eq!(restored["skipped_count"], 0);
        assert_eq!(
            fs::read_to_string(restored_root.join("config.yaml")).unwrap(),
            "model: gpt-5\n"
        );
        for (rel, content) in saved {
            assert_eq!(
                fs::read_to_string(restored_root.join(rel)).unwrap(),
                content
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn backup_create_rejects_secret_bearing_and_non_utf8_saved_results() {
        let cases = [
            (
                "scoped-secret",
                format!("log line {OPAQUE_SECRET}\n").into_bytes(),
                true,
            ),
            (
                "credential-shape",
                format!("token {PATTERN_SECRET}\n").into_bytes(),
                true,
            ),
            ("non-utf8", vec![0xff, 0xfe, b'o', b'k'], false),
        ];
        for (label, content, is_secret) in cases {
            let (dir, home, _store) = seed_test_profile();
            fs::write(home.root().join("config.yaml"), "model: gpt-5\n").unwrap();
            let saved = home.root().join("cache/pruned/call_1_0123456789abcdef.txt");
            fs::create_dir_all(saved.parent().unwrap()).unwrap();
            fs::write(&saved, &content).unwrap();
            let out_dir = tempfile::tempdir().unwrap();
            let bundle_path = out_dir.path().join("backup.json");
            let mut buf = Vec::new();
            let err = execute(
                &test_cli(
                    &dir,
                    &[
                        "backup",
                        "create",
                        "--output",
                        bundle_path.to_str().unwrap(),
                    ],
                ),
                &mut buf,
            )
            .await
            .unwrap_err();
            if is_secret {
                assert!(matches!(err, HermesError::Security(_)), "{label}: {err}");
                assert!(!err.to_string().contains(OPAQUE_SECRET), "{label}: {err}");
                assert!(!err.to_string().contains(PATTERN_SECRET), "{label}: {err}");
            } else {
                assert!(matches!(err, HermesError::Validation(_)), "{label}: {err}");
                assert!(
                    err.to_string().contains("not valid UTF-8"),
                    "{label}: {err}"
                );
            }
            assert!(!bundle_path.exists(), "{label}");
        }
    }

    #[test]
    fn backup_verify_and_restore_reject_secret_bearing_and_non_utf8_saved_results() {
        let (dir, home, _store) = seed_test_profile();
        let path = dir.path().join("bundle.json");
        let cases = [
            (
                "scoped-secret",
                format!("log line {OPAQUE_SECRET}\n").into_bytes(),
                true,
            ),
            (
                "credential-shape",
                format!("token {PATTERN_SECRET}\n").into_bytes(),
                true,
            ),
            ("non-utf8", vec![0xff, 0xfe, b'o', b'k'], false),
        ];
        for (label, content, is_secret) in cases {
            let mut bundle = valid_backup_json();
            set_backup_saved_result(
                &mut bundle,
                "cache/pruned/call_1_0123456789abcdef.txt",
                &content,
            );
            fs::write(&path, serde_json::to_vec(&bundle).unwrap()).unwrap();

            let mut verify_buf = Vec::new();
            let verify_cli = test_cli(&dir, &["backup", "verify", path.to_str().unwrap()]);
            let verify_err = run_backup_verify(
                &verify_cli,
                &path,
                &mut Printer::new(&mut verify_buf, false),
            )
            .unwrap_err();
            let mut restore_buf = Vec::new();
            let restore_cli = test_cli(&dir, &["backup", "restore", path.to_str().unwrap()]);
            let restore_err = run_backup_restore(
                &restore_cli,
                &path,
                &mut Printer::new(&mut restore_buf, false),
            )
            .unwrap_err();

            for err in [&verify_err, &restore_err] {
                if is_secret {
                    assert!(matches!(err, HermesError::Security(_)), "{label}: {err}");
                    assert!(!err.to_string().contains(OPAQUE_SECRET), "{label}: {err}");
                    assert!(!err.to_string().contains(PATTERN_SECRET), "{label}: {err}");
                } else {
                    assert!(matches!(err, HermesError::Validation(_)), "{label}: {err}");
                    assert!(
                        err.to_string().contains("not valid UTF-8"),
                        "{label}: {err}"
                    );
                }
            }
            assert!(
                !home
                    .root()
                    .join("cache/pruned/call_1_0123456789abcdef.txt")
                    .exists(),
                "{label}"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn backup_create_rejects_embedded_credentials_without_writing_bundle() {
        let (dir, home, _store) = seed_test_profile();
        let out_dir = tempfile::tempdir().unwrap();
        let cases = vec![
            (
                "api-key",
                "model: gpt-5\napi_key: \"short-value\"\n".to_owned(),
            ),
            (
                "headers",
                "model: gpt-5\nextra_headers:\n  Authorization: \"Bearer secret\"\n".to_owned(),
            ),
            (
                "header-value",
                "model: gpt-5\nextra_headers:\n  X-Trace: \"trace-value\"\n".to_owned(),
            ),
            (
                "url-userinfo",
                "model: gpt-5\nbase_url: \"https://user:pass@example.com/v1\"\n".to_owned(),
            ),
            (
                "profile-secret",
                format!("model: gpt-5\nnote: \"{OPAQUE_SECRET}\"\n"),
            ),
            (
                "yaml-alias",
                "model: &base gpt-5\nother: *base\n".to_owned(),
            ),
            ("invalid-yaml", "model: [unterminated\n".to_owned()),
        ];
        for (label, config) in cases {
            fs::write(home.root().join("config.yaml"), &config).unwrap();
            let bundle_path = out_dir.path().join(format!("{label}.json"));
            let bundle_str = bundle_path.to_str().unwrap();
            let mut buf = Vec::new();
            let err = execute(
                &test_cli(&dir, &["backup", "create", "--output", bundle_str]),
                &mut buf,
            )
            .await
            .unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{label}: {err}");
            assert!(!bundle_path.exists(), "{label}");
            assert!(!err.to_string().contains(OPAQUE_SECRET), "{label}: {err}");
            assert!(!err.to_string().contains("trace-value"), "{label}: {err}");
        }
    }

    #[cfg(not(unix))]
    #[test]
    fn backup_create_fails_closed_on_non_unix_without_writing_bundle() {
        let (dir, home, _store) = seed_test_profile();
        fs::write(home.root().join("config.yaml"), "model: gpt-5\n").unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        let bundle_path = out_dir.path().join("backup.json");
        let mut buf = Vec::new();
        let err = run_backup_create(
            &test_cli(
                &dir,
                &[
                    "backup",
                    "create",
                    "--output",
                    bundle_path.to_str().unwrap(),
                ],
            ),
            &bundle_path,
            &mut Printer::new(&mut buf, false),
        )
        .unwrap_err();
        assert!(
            matches!(err, HermesError::Security(_) | HermesError::Io(_)),
            "{err}"
        );
        assert!(!bundle_path.exists());
    }

    fn valid_backup_json() -> Value {
        let content = "model: gpt-5\n";
        json!({
            "schema_version": 1,
            "profile": "default",
            "created_at": "2026-01-01T00:00:00Z",
            "excludes_secrets": true,
            "excluded_files": [".env", "state.db"],
            "files": [{
                "name": "config.yaml",
                "size_bytes": content.len(),
                "sha256": Redactor::sha256_hex(content.as_bytes()),
                "content": content,
            }]
        })
    }

    fn backup_verify_cli(home: &Path) -> Cli {
        Cli::try_parse_from([
            "hermes",
            "--home",
            home.to_str().unwrap(),
            "--profile",
            "default",
            "backup",
            "verify",
            "bundle.json",
        ])
        .unwrap()
    }

    fn set_backup_entry(value: &mut Value, name: &str, content: &str) {
        value["files"][0]["name"] = json!(name);
        value["files"][0]["content"] = json!(content);
        value["files"][0]["size_bytes"] = json!(content.len());
        value["files"][0]["sha256"] = json!(Redactor::sha256_hex(content.as_bytes()));
    }

    fn set_backup_saved_result(value: &mut Value, name: &str, content: &[u8]) {
        value["saved_results"] = json!([{
            "name": name,
            "size_bytes": content.len(),
            "sha256": Redactor::sha256_hex(content),
            "content_base64": encode_backup_base64(content),
        }]);
    }

    #[test]
    fn backup_verify_rejects_tampered_schema_and_policy_violations() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bundle.json");
        let cli = backup_verify_cli(dir.path());
        let check_invalid = |value: &Value, forbidden: &str| {
            fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
            let mut buf = Vec::new();
            let mut printer = Printer::new(&mut buf, false);
            let err = run_backup_verify(&cli, &path, &mut printer).unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)));
            if !forbidden.is_empty() {
                assert!(!err.to_string().contains(forbidden));
            }
        };

        let mut tampered = valid_backup_json();
        tampered["files"][0]["content"] = json!("model: gpt-6\n");
        check_invalid(&tampered, "gpt-6");

        let mut bad_size = valid_backup_json();
        bad_size["files"][0]["size_bytes"] = json!(99);
        check_invalid(&bad_size, "");

        let mut upper_hex = valid_backup_json();
        let up = upper_hex["files"][0]["sha256"]
            .as_str()
            .unwrap()
            .to_ascii_uppercase();
        upper_hex["files"][0]["sha256"] = json!(up);
        check_invalid(&upper_hex, "");

        let mut bad_ver = valid_backup_json();
        bad_ver["schema_version"] = json!(2);
        check_invalid(&bad_ver, "");

        let mut unknown_field = valid_backup_json();
        unknown_field["extra_token"] = json!("LEAK_ME_NOT");
        check_invalid(&unknown_field, "LEAK_ME_NOT");

        for bad_name in ["../.env", ".env", "state.db", "plugins.lock.json"] {
            let mut disallowed = valid_backup_json();
            disallowed["files"][0]["name"] = json!(bad_name);
            check_invalid(&disallowed, bad_name);
        }

        let mut duplicate = valid_backup_json();
        let first = duplicate["files"][0].clone();
        duplicate["files"].as_array_mut().unwrap().push(first);
        check_invalid(&duplicate, "");

        let mut has_secrets = valid_backup_json();
        has_secrets["excludes_secrets"] = json!(false);
        check_invalid(&has_secrets, "");

        let mut bad_profile = valid_backup_json();
        bad_profile["profile"] = json!("../escape");
        check_invalid(&bad_profile, "escape");

        let mut too_many_excluded = valid_backup_json();
        too_many_excluded["excluded_files"] = json!(vec![".env"; MAX_BACKUP_EXCLUDED_FILES + 1]);
        check_invalid(&too_many_excluded, "");

        fs::write(&path, b"{not json LEAK_BODY").unwrap();
        let mut buf = Vec::new();
        let err = run_backup_verify(&cli, &path, &mut Printer::new(&mut buf, false)).unwrap_err();
        assert!(matches!(err, HermesError::Validation(_)));
        assert!(!err.to_string().contains("LEAK_BODY"));

        let huge = dir.path().join("huge.json");
        let file = fs::File::create(&huge).unwrap();
        file.set_len(u64::try_from(MAX_BACKUP_BUNDLE_BYTES + 1).unwrap())
            .unwrap();
        drop(file);
        assert!(matches!(
            run_backup_verify(&cli, &huge, &mut Printer::new(&mut buf, false)).unwrap_err(),
            HermesError::Validation(_)
        ));

        let missing = dir.path().join("missing.json");
        assert!(matches!(
            run_backup_verify(&cli, &missing, &mut Printer::new(&mut buf, false)).unwrap_err(),
            HermesError::NotFound(_)
        ));
    }

    #[test]
    fn backup_verify_rejects_embedded_credentials_and_bad_metadata() {
        let (dir, _home, _store) = seed_test_profile();
        let cli = test_cli(&dir, &["backup", "verify", "bundle.json"]);
        let path = dir.path().join("bundle.json");
        let check_security = |value: &Value, forbidden: &str| {
            fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
            let mut buf = Vec::new();
            let err =
                run_backup_verify(&cli, &path, &mut Printer::new(&mut buf, false)).unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{err}");
            if !forbidden.is_empty() {
                assert!(!err.to_string().contains(forbidden), "{err}");
            }
        };
        let check_validation = |value: &Value, forbidden: &str| {
            fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
            let mut buf = Vec::new();
            let err =
                run_backup_verify(&cli, &path, &mut Printer::new(&mut buf, false)).unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "{err}");
            if !forbidden.is_empty() {
                assert!(!err.to_string().contains(forbidden), "{err}");
            }
        };

        let mut api_key = valid_backup_json();
        set_backup_entry(
            &mut api_key,
            "config.yaml",
            "model: gpt-5\napi_key: \"short-value\"\n",
        );
        check_security(&api_key, "short-value");

        let mut headers = valid_backup_json();
        set_backup_entry(
            &mut headers,
            "config.yaml",
            "model: gpt-5\nextra_headers:\n  Authorization: \"Bearer secret\"\n",
        );
        check_security(&headers, "Bearer secret");

        let mut userinfo = valid_backup_json();
        set_backup_entry(
            &mut userinfo,
            "config.yaml",
            "model: gpt-5\nbase_url: \"https://user:pass@example.com/v1\"\n",
        );
        check_security(&userinfo, "user:pass");

        let mut profile_secret = valid_backup_json();
        set_backup_entry(
            &mut profile_secret,
            "config.yaml",
            &format!("model: gpt-5\nnote: \"{OPAQUE_SECRET}\"\n"),
        );
        check_security(&profile_secret, OPAQUE_SECRET);

        let mut kanban_secret = valid_backup_json();
        set_backup_entry(
            &mut kanban_secret,
            "kanban.json",
            &format!("{{\"note\":\"{OPAQUE_SECRET}\"}}"),
        );
        check_security(&kanban_secret, OPAQUE_SECRET);

        let mut pattern_secret = valid_backup_json();
        set_backup_entry(
            &mut pattern_secret,
            "skills.lock.json",
            &format!("{{\"token\":\"{PATTERN_SECRET}\"}}"),
        );
        check_security(&pattern_secret, PATTERN_SECRET);

        let mut aliased = valid_backup_json();
        set_backup_entry(
            &mut aliased,
            "config.yaml",
            "model: &base gpt-5\nother: *base\n",
        );
        check_security(&aliased, "");

        let mut invalid_yaml = valid_backup_json();
        set_backup_entry(&mut invalid_yaml, "config.yaml", "model: [unterminated\n");
        check_security(&invalid_yaml, "");

        let mut missing_excluded = valid_backup_json();
        missing_excluded["excluded_files"] = json!([]);
        check_validation(&missing_excluded, "");

        let mut extra_excluded = valid_backup_json();
        extra_excluded["excluded_files"] = json!([".env", "state.db", "notes.txt"]);
        check_validation(&extra_excluded, "");

        let mut bad_created_at = valid_backup_json();
        bad_created_at["created_at"] = json!("not-an-rfc3339-timestamp");
        check_validation(&bad_created_at, "");
    }

    #[test]
    fn backup_verify_rejects_symlinks_fifo_and_invalid_paths() {
        let dir = tempfile::tempdir().unwrap();
        let cli = backup_verify_cli(dir.path());
        let real = dir.path().join("real.json");
        fs::write(&real, serde_json::to_vec(&valid_backup_json()).unwrap()).unwrap();
        let mut buf = Vec::new();

        let ctrl = dir.path().join("bad\n.json");
        assert!(matches!(
            run_backup_verify(&cli, &ctrl, &mut Printer::new(&mut buf, false)).unwrap_err(),
            HermesError::Validation(_)
        ));

        let trailing = PathBuf::from(format!("{}/", real.display()));
        assert!(matches!(
            run_backup_verify(&cli, &trailing, &mut Printer::new(&mut buf, false)).unwrap_err(),
            HermesError::Validation(_)
        ));

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let file_link = dir.path().join("link.json");
            symlink(&real, &file_link).unwrap();
            assert!(matches!(
                run_backup_verify(&cli, &file_link, &mut Printer::new(&mut buf, false))
                    .unwrap_err(),
                HermesError::Security(_)
            ));

            let real_dir = dir.path().join("sub");
            fs::create_dir_all(real_dir.join("nested")).unwrap();
            fs::write(
                real_dir.join("nested/b.json"),
                serde_json::to_vec(&valid_backup_json()).unwrap(),
            )
            .unwrap();
            let dir_link = dir.path().join("dir-link");
            symlink(&real_dir, &dir_link).unwrap();
            assert!(matches!(
                run_backup_verify(
                    &cli,
                    &dir_link.join("nested/b.json"),
                    &mut Printer::new(&mut buf, false)
                )
                .unwrap_err(),
                HermesError::Security(_)
            ));

            let fifo = dir.path().join("bundle.fifo");
            if std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .is_ok_and(|status| status.success())
            {
                assert!(matches!(
                    run_backup_verify(&cli, &fifo, &mut Printer::new(&mut buf, false)).unwrap_err(),
                    HermesError::Security(_)
                ));
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn backup_profile_exports_reject_symlinks_and_credentials() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        let profile = dir.path().join("profile");
        fs::create_dir_all(home.join(".ssh")).unwrap();
        fs::create_dir_all(&profile).unwrap();

        let safe = profile.join("config.yaml");
        fs::write(&safe, b"model: gpt-5\n").unwrap();
        let private_key = home.join(".ssh/config");
        fs::write(&private_key, b"PRIVATE KEY\n").unwrap();

        let policy = OutboundSafetyPolicy::new(
            [home.clone(), profile.clone()],
            std::iter::empty::<PathBuf>(),
        );

        let symlink_candidate = profile.join("symlinked-config.yaml");
        symlink(&safe, &symlink_candidate).unwrap();
        let err = open_backup_profile_exports(&[("config.yaml", symlink_candidate)], &policy)
            .unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err}");
        assert!(!err.to_string().contains("PRIVATE KEY"));

        for (name, path) in [
            ("config.yaml", private_key),
            ("kanban.json", profile.join(".env")),
        ] {
            let err = open_backup_profile_exports(&[(name, path)], &policy).unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{err}");
            assert!(!err.to_string().contains("PRIVATE KEY"));
        }

        let mut exports =
            open_backup_profile_exports(&[("config.yaml", safe.clone())], &policy).unwrap();
        assert_eq!(exports.len(), 1);
        assert_eq!(exports[0].0, "config.yaml");
        assert_eq!(
            exports[0].1.canonical_path,
            fs::canonicalize(&safe).unwrap()
        );
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut exports[0].1.file, &mut bytes).unwrap();
        assert_eq!(bytes, b"model: gpt-5\n");
    }

    #[cfg(unix)]
    #[test]
    fn backup_profile_exports_reject_silently_omitted_candidates() {
        let dir = tempfile::tempdir().unwrap();
        let profile = dir.path().join("profile");
        fs::create_dir_all(&profile).unwrap();

        let config = profile.join("config.yaml");
        fs::write(&config, b"model: gpt-5\n").unwrap();
        // The shared helper deduplicates hard links by (dev, ino), so the
        // second validated candidate is opened but never returned.
        let kanban = profile.join("kanban.json");
        fs::hard_link(&config, &kanban).unwrap();

        let policy = OutboundSafetyPolicy::new([profile], std::iter::empty::<PathBuf>());

        let err = open_backup_profile_exports(
            &[("config.yaml", config), ("kanban.json", kanban)],
            &policy,
        )
        .unwrap_err();
        assert!(err.to_string().contains("kanban.json"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn backup_create_refuses_symlinks_and_invalid_paths() {
        let dir = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        let valid_out = out_dir.path().join("out.json");
        let make_cli = |home: &Path, profile: &str| {
            Cli::try_parse_from([
                "hermes",
                "--home",
                home.to_str().unwrap(),
                "--profile",
                profile,
                "backup",
                "create",
                "--output",
                valid_out.to_str().unwrap(),
            ])
            .unwrap()
        };
        let mut buf = Vec::new();

        let trailing = PathBuf::from(format!("{}/", out_dir.path().join("out").display()));
        assert!(matches!(
            run_backup_create(
                &make_cli(dir.path(), "default"),
                &trailing,
                &mut Printer::new(&mut buf, false)
            )
            .unwrap_err(),
            HermesError::Validation(_)
        ));
        let ctrl = out_dir.path().join("bad\r.json");
        assert!(matches!(
            run_backup_create(
                &make_cli(dir.path(), "default"),
                &ctrl,
                &mut Printer::new(&mut buf, false)
            )
            .unwrap_err(),
            HermesError::Validation(_)
        ));

        fs::write(dir.path().join("config.yaml"), [0xff, 0xfe]).unwrap();
        assert!(matches!(
            run_backup_create(
                &make_cli(dir.path(), "default"),
                &valid_out,
                &mut Printer::new(&mut buf, false)
            )
            .unwrap_err(),
            HermesError::Validation(_)
        ));
        let cfg_file = fs::File::create(dir.path().join("config.yaml")).unwrap();
        cfg_file
            .set_len(u64::try_from(MAX_BACKUP_FILE_BYTES + 1).unwrap())
            .unwrap();
        drop(cfg_file);
        assert!(matches!(
            run_backup_create(
                &make_cli(dir.path(), "default"),
                &valid_out,
                &mut Printer::new(&mut buf, false)
            )
            .unwrap_err(),
            HermesError::Validation(_)
        ));
        fs::remove_file(dir.path().join("config.yaml")).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let outside = tempfile::tempdir().unwrap();
            let home_link = dir.path().join("home-link");
            symlink(outside.path(), &home_link).unwrap();
            assert!(matches!(
                run_backup_create(
                    &make_cli(&home_link, "default"),
                    &valid_out,
                    &mut Printer::new(&mut buf, false)
                )
                .unwrap_err(),
                HermesError::Security(_)
            ));

            let cfg_home = dir.path().join("cfg-home");
            fs::create_dir_all(&cfg_home).unwrap();
            symlink(outside.path().join("secret"), cfg_home.join("config.yaml")).unwrap();
            assert!(matches!(
                run_backup_create(
                    &make_cli(&cfg_home, "default"),
                    &valid_out,
                    &mut Printer::new(&mut buf, false)
                )
                .unwrap_err(),
                HermesError::Security(_)
            ));

            let prof_home = dir.path().join("prof-home");
            fs::create_dir_all(&prof_home).unwrap();
            symlink(outside.path(), prof_home.join("profiles")).unwrap();
            assert!(matches!(
                run_backup_create(
                    &make_cli(&prof_home, "work"),
                    &valid_out,
                    &mut Printer::new(&mut buf, false)
                )
                .unwrap_err(),
                HermesError::Security(_)
            ));

            let clean_home = dir.path().join("clean-home");
            fs::create_dir_all(&clean_home).unwrap();
            let out_link = out_dir.path().join("out-link.json");
            symlink(outside.path().join("victim.json"), &out_link).unwrap();
            assert!(matches!(
                run_backup_create(
                    &make_cli(&clean_home, "default"),
                    &out_link,
                    &mut Printer::new(&mut buf, false)
                )
                .unwrap_err(),
                HermesError::Security(_)
            ));
            assert!(!outside.path().join("victim.json").exists());
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod wave34_security_tests {
    use clap::Parser;
    use hermes_core::TokenUsage;

    use super::*;

    const A2A_URL: &str = "https://agent.example.invalid/a2a";

    fn wave_cli(home: &Path, extra_args: &[&str]) -> Cli {
        let mut argv = vec![
            "hermes".to_owned(),
            "--home".to_owned(),
            home.to_str().unwrap().to_owned(),
        ];
        argv.extend(extra_args.iter().map(|arg| (*arg).to_owned()));
        Cli::try_parse_from(argv).unwrap()
    }

    fn wave_store(home: &Path) -> Arc<StateStore> {
        Arc::new(StateStore::open(&home.join("state.db")).unwrap())
    }

    fn wave_session(store: &StateStore, id: &str, title: &str) {
        let now = OffsetDateTime::now_utc();
        store
            .create_session(&SessionMetadata {
                id: SessionId(id.to_owned()),
                title: title.to_owned(),
                platform: "cli".to_owned(),
                provider: "openai".to_owned(),
                model: "gpt-5".to_owned(),
                cwd: String::new(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: now,
                updated_at: now,
                turn_started_at: None,
            })
            .unwrap();
    }

    #[test]
    fn slack_allowlists_fail_closed_on_empty_channel_and_team_values() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("SLACK_ALLOWED_USERS", "U1").unwrap();

        for raw in ["", " , , "] {
            secrets.set("SLACK_ALLOWED_CHANNELS", raw).unwrap();
            let error = build_slack_clicker_allowlist(&secrets).unwrap_err();
            assert!(
                matches!(error, HermesError::Config(_)),
                "empty channel allowlist accepted {raw:?}: {error}"
            );
            secrets.remove("SLACK_ALLOWED_CHANNELS");

            secrets.set("SLACK_ALLOWED_TEAMS", raw).unwrap();
            let error = build_slack_clicker_allowlist(&secrets).unwrap_err();
            assert!(
                matches!(error, HermesError::Config(_)),
                "empty team allowlist accepted {raw:?}: {error}"
            );
            secrets.remove("SLACK_ALLOWED_TEAMS");
        }

        // Well-formed values still parse, and unset values stay unrestricted.
        secrets.set("SLACK_ALLOWED_CHANNELS", " C1, C2 ").unwrap();
        secrets.set("SLACK_ALLOWED_TEAMS", "T1").unwrap();
        let allowlist = build_slack_clicker_allowlist(&secrets).unwrap();
        assert!(
            allowlist
                .allowed_channels
                .as_ref()
                .is_some_and(|channels| channels.len() == 2
                    && channels.contains("C1")
                    && channels.contains("C2"))
        );
        assert!(
            allowlist
                .allowed_teams
                .as_ref()
                .is_some_and(|teams| teams.len() == 1 && teams.contains("T1"))
        );
        assert!(allowlist.allowed_users.contains("U1"));
    }

    #[test]
    fn telegram_and_gateway_bool_settings_fail_closed_on_explicit_empty() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("TELEGRAM_PRIVATE_ONLY", "").unwrap();
        assert!(matches!(
            telegram_bool_setting(&secrets, "TELEGRAM_PRIVATE_ONLY", true).unwrap_err(),
            HermesError::Config(_)
        ));
        secrets.set("TELEGRAM_ALLOW_PAIRING", "   ").unwrap();
        assert!(matches!(
            telegram_bool_setting(&secrets, "TELEGRAM_ALLOW_PAIRING", false).unwrap_err(),
            HermesError::Config(_)
        ));
        secrets.set("HERMES_A2A_ENABLED", "").unwrap();
        assert!(matches!(
            gateway_bool_setting(&secrets, "HERMES_A2A_ENABLED").unwrap_err(),
            HermesError::Config(_)
        ));

        // Unset keys keep falling back to defaults; valid values still parse.
        let clean = SecretScope::in_memory();
        assert!(telegram_bool_setting(&clean, "TELEGRAM_PRIVATE_ONLY", true).unwrap());
        assert!(!telegram_bool_setting(&clean, "TELEGRAM_ALLOW_PAIRING", false).unwrap());
        assert_eq!(
            gateway_bool_setting(&clean, "HERMES_A2A_ENABLED").unwrap(),
            None
        );

        let mut valid = SecretScope::in_memory();
        valid.set("TELEGRAM_PRIVATE_ONLY", "FaLsE").unwrap();
        valid.set("HERMES_A2A_ENABLED", "1").unwrap();
        assert!(!telegram_bool_setting(&valid, "TELEGRAM_PRIVATE_ONLY", true).unwrap());
        assert_eq!(
            gateway_bool_setting(&valid, "HERMES_A2A_ENABLED").unwrap(),
            Some(true)
        );
    }

    #[test]
    fn gateway_health_host_normalizes_unspecified_and_rejects_injection() {
        assert_eq!(gateway_health_host("0.0.0.0").unwrap(), "127.0.0.1");
        assert_eq!(gateway_health_host("::").unwrap(), "::1");
        assert_eq!(gateway_health_host("[::]").unwrap(), "::1");
        assert_eq!(gateway_health_host("127.0.0.1").unwrap(), "127.0.0.1");
        assert_eq!(gateway_health_host("  [::1] ").unwrap(), "::1");

        for bad in [
            "",
            "   ",
            "127.0.0.1\r\nX-Injected: 1",
            "127.0.0.1 10.0.0.1",
            "127.0.0.1\t8",
            "\u{202e}127.0.0.1",
        ] {
            assert!(
                matches!(
                    gateway_health_host(bad).unwrap_err(),
                    HermesError::Validation(_)
                ),
                "accepted unsafe bind: {bad:?}"
            );
        }
    }

    #[test]
    fn gateway_health_target_requires_ssrf_and_loopback() {
        for host in ["127.0.0.1", "::1", "localhost"] {
            validate_gateway_health_target(host, 8787)
                .unwrap_or_else(|error| panic!("loopback host {host} rejected: {error}"));
        }
        for host in [
            "192.168.1.5",
            "10.0.0.1",
            "169.254.169.254",
            "fd00::1",
            "example.invalid",
            "::",
            "0.0.0.0",
        ] {
            let error = validate_gateway_health_target(host, 8787).unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)),
                "non-loopback host {host} accepted: {error}"
            );
        }
    }

    #[test]
    fn a2a_bearer_token_is_trimmed_and_whitespace_only_fails_closed() {
        let mut config = GatewayConfig::default();
        config.a2a.enabled = true;
        config.a2a.public_url = Some(A2A_URL.to_owned());

        let mut secrets = SecretScope::in_memory();
        let blank_err = secrets
            .set("HERMES_A2A_BEARER_TOKEN", "   \t ")
            .unwrap_err();
        assert!(
            matches!(blank_err, HermesError::Validation(_)),
            "{blank_err}"
        );
        let error =
            hermes_gateway::resolve_a2a_runtime_config(&config.a2a, Some("   \t ")).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");

        // A padded token previously failed header validation; it must now resolve.
        secrets
            .set("HERMES_A2A_BEARER_TOKEN", "  a2a-trim-fixture-token-4451  ")
            .unwrap();
        assert!(resolve_gateway_a2a(&config, &secrets).unwrap().is_some());
    }

    #[tokio::test]
    async fn sessions_show_bounds_transcript_and_fails_closed() {
        let home = tempfile::tempdir().unwrap();
        let store = wave_store(home.path());
        wave_session(&store, "sess-huge", "Huge");
        store
            .append_message(
                &SessionId("sess-huge".to_owned()),
                &Message::user("x".repeat(3 * 1024 * 1024)),
            )
            .unwrap();
        store
            .append_message(
                &SessionId("sess-huge".to_owned()),
                &Message::user("y".repeat(2 * 1024 * 1024)),
            )
            .unwrap();
        wave_session(&store, "sess-small", "Small");
        store
            .append_message(&SessionId("sess-small".to_owned()), &Message::user("hello"))
            .unwrap();
        drop(store);

        let cli = wave_cli(home.path(), &["sessions", "show", "sess-huge"]);
        let mut buf = Vec::new();
        let error = execute(&cli, &mut buf).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("show size limit"), "{error}");

        let cli = wave_cli(home.path(), &["--json", "sessions", "show", "sess-small"]);
        let mut buf = Vec::new();
        execute(&cli, &mut buf).await.unwrap();
        let shown: Value = serde_json::from_slice(&buf).unwrap();
        assert_eq!(shown["session"]["title"], "Small");
        assert_eq!(shown["messages"][0]["content"], "hello");
    }

    #[tokio::test]
    async fn sessions_show_reports_safe_continuation_for_completed_and_tool_turns() {
        let home = tempfile::tempdir().unwrap();
        let store = wave_store(home.path());
        let completed_id = SessionId("sess-completed".to_owned());
        wave_session(&store, completed_id.as_str(), "Completed");
        for message in [
            Message::system("system"),
            Message::user("ask"),
            Message::assistant("done", None, Vec::new()),
        ] {
            store.append_message(&completed_id, &message).unwrap();
        }

        let pending_id = SessionId("sess-tool-pending".to_owned());
        wave_session(&store, pending_id.as_str(), "ToolPending");
        let call = hermes_core::ToolCall {
            id: "read-1".to_owned(),
            name: "read_file".to_owned(),
            arguments: json!({}),
        };
        for message in [
            Message::system("system"),
            Message::user("read"),
            Message::assistant("", None, vec![call]),
            Message::tool_result("read-1", "read_file", "contents"),
        ] {
            store.append_message(&pending_id, &message).unwrap();
        }

        let orphan_id = SessionId("sess-orphan".to_owned());
        wave_session(&store, orphan_id.as_str(), "Orphan");
        for message in [
            Message::system("system"),
            Message::user("write"),
            Message::assistant(
                "",
                None,
                vec![hermes_core::ToolCall {
                    id: "write-1".to_owned(),
                    name: "write_file".to_owned(),
                    arguments: json!({}),
                }],
            ),
        ] {
            store.append_message(&orphan_id, &message).unwrap();
        }
        drop(store);

        let cli = wave_cli(
            home.path(),
            &["--json", "sessions", "show", "sess-completed"],
        );
        let mut buf = Vec::new();
        execute(&cli, &mut buf).await.unwrap();
        let shown: Value = serde_json::from_slice(&buf).unwrap();
        assert_eq!(shown["safe_continuation"]["eligible"], false);
        assert_eq!(shown["safe_continuation"]["reason"], "already_answered");
        assert_eq!(shown["projected_orphan_count"], 0);

        let cli = wave_cli(
            home.path(),
            &["--json", "sessions", "show", "sess-tool-pending"],
        );
        let mut buf = Vec::new();
        execute(&cli, &mut buf).await.unwrap();
        let shown: Value = serde_json::from_slice(&buf).unwrap();
        assert_eq!(shown["safe_continuation"]["eligible"], true);
        assert_eq!(
            shown["safe_continuation"]["reason"],
            "verified_post_tool_answer_only"
        );
        assert_eq!(shown["projected_orphan_count"], 0);

        let cli = wave_cli(home.path(), &["--json", "sessions", "show", "sess-orphan"]);
        let mut buf = Vec::new();
        execute(&cli, &mut buf).await.unwrap();
        let shown: Value = serde_json::from_slice(&buf).unwrap();
        assert_eq!(shown["safe_continuation"]["eligible"], false);
        assert_eq!(shown["safe_continuation"]["reason"], "unanswered_tool_call");
        assert_eq!(shown["projected_orphan_count"], 1);
    }

    #[tokio::test]
    async fn sessions_show_reports_persisted_session_stop_as_user_stopped() {
        let home = tempfile::tempdir().unwrap();
        let store = wave_store(home.path());
        let stopped_id = SessionId("sess-stopped".to_owned());
        wave_session(&store, stopped_id.as_str(), "Stopped");
        for message in [
            Message::system("system"),
            Message::user("read"),
            Message::assistant(
                "",
                None,
                vec![hermes_core::ToolCall {
                    id: "read-1".to_owned(),
                    name: "read_file".to_owned(),
                    arguments: json!({}),
                }],
            ),
            Message::tool_result("read-1", "read_file", "contents"),
        ] {
            store.append_message(&stopped_id, &message).unwrap();
        }
        store.stop_session(&stopped_id, "user").unwrap();
        drop(store);

        let cli = wave_cli(home.path(), &["--json", "sessions", "show", "sess-stopped"]);
        let mut buf = Vec::new();
        execute(&cli, &mut buf).await.unwrap();
        let shown: Value = serde_json::from_slice(&buf).unwrap();
        assert_eq!(shown["safe_continuation"]["eligible"], false);
        assert_eq!(shown["safe_continuation"]["reason"], "user_stopped");
    }

    #[tokio::test]
    async fn sessions_show_fails_closed_on_malformed_stop_metadata() {
        let home = tempfile::tempdir().unwrap();
        let store = wave_store(home.path());
        let malformed_cases = [
            ("interrupted", json!("no")),
            ("interrupted", json!(0)),
            ("interrupted", json!({})),
            ("finish_reason", json!(7)),
        ];
        for (index, (key, value)) in malformed_cases.iter().enumerate() {
            let id = format!("sess-malformed-stop-{index}");
            wave_session(&store, &id, "MalformedStop");
            let session_id = SessionId(id);
            let mut assistant = Message::assistant(
                "",
                None,
                vec![hermes_core::ToolCall {
                    id: "read-1".to_owned(),
                    name: "read_file".to_owned(),
                    arguments: json!({}),
                }],
            );
            assistant.display_metadata = Some(serde_json::Map::from_iter([(
                (*key).to_owned(),
                value.clone(),
            )]));
            for message in [
                Message::system("system"),
                Message::user("read"),
                assistant,
                Message::tool_result("read-1", "read_file", "contents"),
            ] {
                store.append_message(&session_id, &message).unwrap();
            }
        }
        drop(store);

        for (index, (key, value)) in malformed_cases.iter().enumerate() {
            let id = format!("sess-malformed-stop-{index}");
            let cli = wave_cli(home.path(), &["--json", "sessions", "show", id.as_str()]);
            let mut buf = Vec::new();
            execute(&cli, &mut buf).await.unwrap();
            let shown: Value = serde_json::from_slice(&buf).unwrap();
            assert_eq!(
                shown["safe_continuation"]["eligible"], false,
                "{key}={value}"
            );
            assert_eq!(
                shown["safe_continuation"]["reason"], "user_stopped",
                "{key}={value}"
            );
        }
    }

    #[tokio::test]
    async fn sessions_show_fails_closed_on_single_oversized_message() {
        let home = tempfile::tempdir().unwrap();
        let store = wave_store(home.path());
        wave_session(&store, "sess-one-huge", "OneHuge");
        // A single row above the byte budget is always retained by
        // `load_messages_page_bounded` (so `has_more` stays false with no
        // second row); `sessions show` must still reject it on footprint.
        store
            .append_message(
                &SessionId("sess-one-huge".to_owned()),
                &Message::user("z".repeat(MAX_SESSION_EXPORT_BYTES + 1)),
            )
            .unwrap();
        drop(store);

        let cli = wave_cli(home.path(), &["sessions", "show", "sess-one-huge"]);
        let mut buf = Vec::new();
        let error = execute(&cli, &mut buf).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("show size limit"), "{error}");
        assert!(
            buf.is_empty(),
            "no transcript bytes may be printed after a size-limit failure"
        );

        let cli = wave_cli(
            home.path(),
            &["--json", "sessions", "show", "sess-one-huge"],
        );
        let mut json_buf = Vec::new();
        let error = execute(&cli, &mut json_buf).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(json_buf, Vec::<u8>::new());
    }

    #[tokio::test]
    async fn sessions_export_fails_closed_on_single_oversized_message() {
        let home = tempfile::tempdir().unwrap();
        let store = wave_store(home.path());
        wave_session(&store, "sess-export-one-huge", "ExportOneHuge");
        // The pager retains this single oversized row with `has_more == false`.
        // Export must reject its footprint before JSON or Markdown rendering.
        store
            .append_message(
                &SessionId("sess-export-one-huge".to_owned()),
                &Message::user("z".repeat(MAX_SESSION_EXPORT_BYTES + 1)),
            )
            .unwrap();
        drop(store);

        for format in ["json", "markdown"] {
            let cli = wave_cli(
                home.path(),
                &[
                    "sessions",
                    "export",
                    "sess-export-one-huge",
                    "--format",
                    format,
                ],
            );
            let mut buf = Vec::new();
            let error = execute(&cli, &mut buf).await.unwrap_err();
            assert!(
                matches!(
                    &error,
                    HermesError::Validation(message)
                        if message == "session transcript exceeds the export size limit"
                ),
                "{format}: {error}"
            );
            assert!(
                buf.is_empty(),
                "no {format} transcript bytes may be printed after a size-limit failure"
            );
        }
    }

    fn oversized_display_metadata_message() -> Message {
        let mut message = Message::user("small");
        message.display_metadata = json!({
            "blob": "m".repeat(MAX_SESSION_EXPORT_BYTES + 1),
        })
        .as_object()
        .cloned();
        message
    }

    #[tokio::test]
    async fn sessions_bounds_count_display_metadata_before_rendering() {
        let home = tempfile::tempdir().unwrap();
        let store = wave_store(home.path());
        wave_session(&store, "sess-meta-huge", "MetaHuge");
        // A small body with oversized display metadata must be rejected on the
        // transcript footprint, not rendered as if the metadata were weightless.
        store
            .append_message(
                &SessionId("sess-meta-huge".to_owned()),
                &oversized_display_metadata_message(),
            )
            .unwrap();
        drop(store);

        for format in ["json", "markdown"] {
            let cli = wave_cli(
                home.path(),
                &["sessions", "export", "sess-meta-huge", "--format", format],
            );
            let mut buf = Vec::new();
            let error = execute(&cli, &mut buf).await.unwrap_err();
            assert!(
                matches!(
                    &error,
                    HermesError::Validation(message)
                        if message == "session transcript exceeds the export size limit"
                ),
                "{format}: {error}"
            );
            assert!(
                buf.is_empty(),
                "no {format} transcript bytes may be printed after a size-limit failure"
            );
        }

        let cli = wave_cli(
            home.path(),
            &["--json", "sessions", "show", "sess-meta-huge"],
        );
        let mut buf = Vec::new();
        let error = execute(&cli, &mut buf).await.unwrap_err();
        assert!(
            matches!(
                &error,
                HermesError::Validation(message)
                    if message == "session transcript exceeds the show size limit"
            ),
            "{error}"
        );
        assert_eq!(
            buf,
            Vec::<u8>::new(),
            "no transcript bytes may be printed after a size-limit failure"
        );
    }

    #[test]
    fn sessions_backup_destination_rejects_symlinks_and_nonregular_targets() {
        let dir = tempfile::tempdir().unwrap();
        let clean = dir.path().join("out.db");
        validate_session_backup_dest(&clean).unwrap();

        let sub = dir.path().join("sub");
        fs::create_dir(&sub).unwrap();
        assert!(matches!(
            validate_session_backup_dest(&sub).unwrap_err(),
            HermesError::Validation(_)
        ));

        let trailing = PathBuf::from(format!("{}/", clean.display()));
        assert!(matches!(
            validate_session_backup_dest(&trailing).unwrap_err(),
            HermesError::Validation(_)
        ));

        #[cfg(unix)]
        {
            let victim = dir.path().join("victim.db");
            fs::write(&victim, b"keep").unwrap();
            let link = dir.path().join("link.db");
            std::os::unix::fs::symlink(&victim, &link).unwrap();
            assert!(matches!(
                validate_session_backup_dest(&link).unwrap_err(),
                HermesError::Security(_)
            ));

            let real_sub = dir.path().join("real-sub");
            fs::create_dir_all(real_sub.join("nested")).unwrap();
            let dir_link = dir.path().join("dir-link");
            std::os::unix::fs::symlink(&real_sub, &dir_link).unwrap();
            assert!(matches!(
                validate_session_backup_dest(&dir_link.join("nested").join("out.db")).unwrap_err(),
                HermesError::Security(_)
            ));
        }
    }

    #[cfg(unix)]
    #[test]
    fn write_private_atomic_rejects_symlinked_ancestor_dirs() {
        let dir = tempfile::tempdir().unwrap();
        let real_a = dir.path().join("real-a");
        fs::create_dir_all(real_a.join("real-b")).unwrap();
        let link_a = dir.path().join("link-a");
        std::os::unix::fs::symlink(&real_a, &link_a).unwrap();

        // The immediate parent is a real directory; a symlinked grandparent
        // must still fail closed before any staging file is created.
        let target = link_a.join("real-b").join("out.json");
        assert!(matches!(
            write_private_atomic(&target, b"x").unwrap_err(),
            HermesError::Security(_)
        ));
        assert!(!real_a.join("real-b").join("out.json").exists());
        let leftover: Vec<_> = fs::read_dir(real_a.join("real-b"))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".hermes-export-")
            })
            .collect();
        assert!(leftover.is_empty());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn setup_and_theme_set_refuse_symlinked_config_or_database() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        let cli = wave_cli(&home, &["setup"]);
        let mut buf = Vec::new();
        execute(&cli, &mut buf).await.unwrap();
        assert!(home.join("config.yaml").is_file());

        let other = dir.path().join("other.yaml");
        fs::write(&other, "model: gpt-5\n").unwrap();

        // A symlinked config file is refused by both setup and theme set.
        fs::remove_file(home.join("config.yaml")).unwrap();
        std::os::unix::fs::symlink(&other, home.join("config.yaml")).unwrap();
        let mut buf = Vec::new();
        assert!(matches!(
            execute(&cli, &mut buf).await.unwrap_err(),
            HermesError::Security(_)
        ));
        let theme_cli = wave_cli(&home, &["theme", "set", "dark"]);
        let mut buf = Vec::new();
        assert!(matches!(
            execute(&theme_cli, &mut buf).await.unwrap_err(),
            HermesError::Security(_)
        ));

        // A symlinked database file is refused by setup as well.
        fs::remove_file(home.join("config.yaml")).unwrap();
        HermesConfig::default()
            .save_atomic(&home.join("config.yaml"))
            .unwrap();
        fs::remove_file(home.join("state.db")).unwrap();
        std::os::unix::fs::symlink(&other, home.join("state.db")).unwrap();
        let mut buf = Vec::new();
        assert!(matches!(
            execute(&cli, &mut buf).await.unwrap_err(),
            HermesError::Security(_)
        ));
    }

    #[test]
    fn record_gateway_error_keeps_first_error_and_redacts_additional_ones() {
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("GATEWAY_TEST_SECRET", "gateway-secret-value-9931")
            .unwrap();
        let mut slot = Some(HermesError::Protocol("first failure".to_owned()));
        record_gateway_error(
            &mut slot,
            Some(HermesError::Tool(
                "leaked gateway-secret-value-9931 boom".to_owned(),
            )),
            &secrets,
        );
        assert_eq!(slot.unwrap().to_string(), "protocol error: first failure");
    }

    #[test]
    fn wave42d1_gateway_token_is_private_reused_and_config_wins() {
        let directory = tempfile::tempdir().unwrap();
        let home = directory.path().join("home");
        let first = load_or_create_gateway_token(&home, None).unwrap();
        assert_eq!(first.len(), 64);
        let token_path = home.join(GATEWAY_TOKEN_FILENAME);
        assert_eq!(std::fs::read(&token_path).unwrap(), first.as_bytes());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&token_path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }

        let second = load_or_create_gateway_token(&home, None).unwrap();
        assert_eq!(*second, *first);
        std::fs::write(&token_path, format!("{}\n", first.as_str())).unwrap();
        let reused = load_or_create_gateway_token(&home, None).unwrap();
        assert_eq!(*reused, *first);

        let explicit_home = directory.path().join("explicit-home");
        let explicit = load_or_create_gateway_token(
            &explicit_home,
            Some(Zeroizing::new("configured-token".to_owned())),
        )
        .unwrap();
        assert_eq!(explicit.as_str(), "configured-token");
        assert!(!explicit_home.join(GATEWAY_TOKEN_FILENAME).exists());

        std::fs::write(&token_path, b"bad\0token").unwrap();
        assert!(matches!(
            load_or_create_gateway_token(&home, None),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn individual_skill_picker_parser_handles_cancel_all_none_and_bounds() {
        for cancelled in ["", " ", "c", "cancel", "CANCEL"] {
            assert_eq!(parse_skill_picker_selection(cancelled, 3).unwrap(), None);
        }
        for all in ["all", "*", "ALL"] {
            assert_eq!(
                parse_skill_picker_selection(all, 3).unwrap(),
                Some(BTreeSet::from([0, 1, 2]))
            );
        }
        for none in ["none", "-", "NONE"] {
            assert_eq!(
                parse_skill_picker_selection(none, 3).unwrap(),
                Some(BTreeSet::new())
            );
        }
        assert_eq!(
            parse_skill_picker_selection("1, 3 3", 3).unwrap(),
            Some(BTreeSet::from([0, 2]))
        );
        for invalid in ["0", "4", "x", ",", "1;2"] {
            assert!(parse_skill_picker_selection(invalid, 3).is_err());
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod error_surface_presentation_tests {
    use clap::Parser;
    use hermes_core::config::FallbackProviderConfig;

    use super::*;

    fn classify(error: &HermesError, secrets: &SecretScope) -> Option<Value> {
        chat_error_surface(error, "openai", "gpt-test", secrets, false)
    }

    fn classify_with_tools(
        error: &HermesError,
        secrets: &SecretScope,
        tools_may_have_run: bool,
    ) -> Option<Value> {
        chat_error_surface(error, "openai", "gpt-test", secrets, tools_may_have_run)
    }

    fn error_message(error: &HermesError) -> &str {
        match error {
            HermesError::Provider(message) | HermesError::Config(message) => message.as_str(),
            _ => "",
        }
    }

    fn test_environment(config: HermesConfig) -> (tempfile::TempDir, Environment) {
        let directory = tempfile::tempdir().unwrap();
        let environment = Environment {
            home: HermesHome::resolve(Some(directory.path()), None).unwrap(),
            config,
            secrets: Arc::new(SecretScope::in_memory()),
        };
        (directory, environment)
    }

    #[test]
    fn provider_auth_rate_limit_and_billing_errors_produce_surfaces() {
        let secrets = SecretScope::in_memory();

        let auth = classify(
            &HermesError::Provider("HTTP 401: Unauthorized".to_owned()),
            &secrets,
        )
        .unwrap();
        assert_eq!(auth["layer"], "auth");
        assert_eq!(auth["code"], "auth_permanent");
        assert_eq!(auth["retryable"], false);
        assert_eq!(auth["provider_label"], "OpenAI");

        let forbidden = classify(
            &HermesError::Provider("HTTP 403: Forbidden".to_owned()),
            &secrets,
        )
        .unwrap();
        assert_eq!(forbidden["layer"], "auth");
        assert_eq!(forbidden["code"], "auth_permanent");

        let limited = classify(
            &HermesError::Provider("HTTP 429 Too Many Requests: rate limit exceeded".to_owned()),
            &secrets,
        )
        .unwrap();
        assert_eq!(limited["layer"], "provider");
        assert_eq!(limited["code"], "rate_limit");
        assert_eq!(limited["retryable"], true);

        let overloaded = classify(
            &HermesError::Provider("HTTP 429: overloaded".to_owned()),
            &secrets,
        )
        .unwrap();
        assert_eq!(overloaded["code"], "overloaded");
        assert_eq!(overloaded["retryable"], true);

        let billing = classify(
            &HermesError::Provider("HTTP 402: insufficient_quota".to_owned()),
            &secrets,
        )
        .unwrap();
        assert_eq!(billing["layer"], "billing");
        assert_eq!(billing["code"], "billing");
        assert_eq!(billing["retryable"], false);
    }

    #[test]
    fn config_provider_errors_classify_without_wrapping_unrelated_failures() {
        let secrets = SecretScope::in_memory();

        let missing_secret = classify(
            &HermesError::Config(
                "provider 'openai' requires secret 'OPENAI_API_KEY' to be configured".to_owned(),
            ),
            &secrets,
        )
        .unwrap();
        assert_eq!(missing_secret["layer"], "auth");
        assert_eq!(missing_secret["code"], "auth_permanent");

        let invalid = classify(
            &HermesError::Config("unsupported LLM provider 'nope'".to_owned()),
            &secrets,
        )
        .unwrap();
        assert_eq!(invalid["layer"], "provider");
        assert_eq!(invalid["code"], "invalid_provider");
        assert!(
            invalid["message"]
                .as_str()
                .is_some_and(|message| message.contains("nope"))
        );

        let unrelated = classify(
            &HermesError::Config("terminal backend is not available".to_owned()),
            &secrets,
        );
        assert!(unrelated.is_none());

        let transport = classify(
            &HermesError::Provider("connection refused".to_owned()),
            &secrets,
        );
        assert!(transport.is_none());
    }

    #[test]
    fn rendered_error_surface_redacts_scoped_secret_and_terminal_controls() {
        let canary = "chat-error-surface-canary-7781";
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", canary).unwrap();
        let error = HermesError::Provider(format!(
            "HTTP 401: bad credential {canary}\u{1b}[31mred\u{1b}[0m\u{202E}spoof"
        ));
        let redacted = redact_cli_error(error, &secrets);
        let surface = chat_error_surface(&redacted, "openai", "gpt-test", &secrets, false).unwrap();
        let cause = match &redacted {
            HermesError::Provider(message) => message.as_str(),
            _ => "",
        };
        let rendered = render_chat_error_surface(&surface, cause, &secrets);
        assert!(rendered.contains("error_surface="), "{rendered}");
        assert!(rendered.contains("\"layer\":\"auth\""), "{rendered}");
        assert!(
            rendered.contains("\"code\":\"auth_permanent\""),
            "{rendered}"
        );
        assert!(!rendered.contains(canary), "{rendered}");
        assert!(!rendered.chars().any(char::is_control), "{rendered:?}");
    }

    #[test]
    fn rate_limit_and_overload_surfaces_respect_tool_side_effects() {
        let secrets = SecretScope::in_memory();
        let cases = [
            (
                HermesError::Provider("HTTP 429 Too Many Requests: rate limit exceeded".to_owned()),
                "rate_limit",
            ),
            (
                HermesError::Provider("HTTP 503: overloaded".to_owned()),
                "overloaded",
            ),
            (
                HermesError::Provider("HTTP 529: overloaded".to_owned()),
                "overloaded",
            ),
            (
                HermesError::Provider("overloaded_error".to_owned()),
                "overloaded",
            ),
        ];

        for (error, expected_code) in cases {
            let safe = classify_with_tools(&error, &secrets, false).unwrap();
            assert_eq!(safe["layer"], "provider");
            assert_eq!(safe["code"], expected_code);
            assert_eq!(safe["retryable"], true);
            assert!(safe.get("tools_may_have_run").is_none());
            let rendered_safe = render_chat_error_surface(&safe, error_message(&error), &secrets);
            assert!(
                rendered_safe.contains("Retry after a short backoff."),
                "{rendered_safe}"
            );

            let guarded = classify_with_tools(&error, &secrets, true).unwrap();
            assert_eq!(guarded["layer"], "provider");
            assert_eq!(guarded["code"], expected_code);
            assert_eq!(guarded["retryable"], false);
            assert_eq!(guarded["tools_may_have_run"], true);
            let rendered_guarded =
                render_chat_error_surface(&guarded, error_message(&error), &secrets);
            assert!(
                rendered_guarded.contains("\"retryable\":false"),
                "{rendered_guarded}"
            );
            assert!(
                !rendered_guarded.contains("Retry after a short backoff"),
                "{rendered_guarded}"
            );
        }
    }

    #[test]
    fn disk_full_surface_with_tool_side_effects_does_not_advise_a_blind_retry() {
        let secrets = SecretScope::in_memory();
        let surface = json!({
            "layer": "disk",
            "code": "disk_full",
            "retryable": false,
            "provider": "openai",
            "provider_label": "OpenAI",
            "tools_may_have_run": true,
        });
        let rendered = render_chat_error_surface(&surface, "No space left on device", &secrets);
        assert!(rendered.contains("\"layer\":\"disk\""), "{rendered}");
        assert!(rendered.contains("\"code\":\"disk_full\""), "{rendered}");
        assert!(
            rendered.contains("disk is full"),
            "the disk layer gets its own guidance: {rendered}"
        );
        assert!(
            !rendered.contains("and retry."),
            "a disk surface must never advise a blind retry: {rendered}"
        );
        assert!(
            !rendered.contains("Retry after a short backoff"),
            "{rendered}"
        );

        // Without tool side effects the disk guidance still leads with
        // freeing space, never with provider configuration advice.
        let no_tools = json!({
            "layer": "disk",
            "code": "disk_full",
            "retryable": false,
            "provider": "openai",
            "provider_label": "OpenAI",
        });
        let rendered = render_chat_error_surface(&no_tools, "No space left on device", &secrets);
        assert!(rendered.contains("disk is full"), "{rendered}");
        assert!(!rendered.contains("and retry."), "{rendered}");
    }

    #[test]
    fn default_surface_suppresses_retry_advice_when_retry_is_unsafe() {
        let secrets = SecretScope::in_memory();

        // A retryable surface without tool side effects keeps its retry advice.
        let retryable = json!({
            "layer": "provider",
            "code": "unknown",
            "provider": "openai",
            "provider_label": "OpenAI",
            "retryable": true,
        });
        let rendered = render_chat_error_surface(&retryable, "boom", &secrets);
        assert!(rendered.contains("and retry."), "{rendered}");
        assert!(
            rendered.contains("Retry after a short backoff."),
            "{rendered}"
        );

        // A non-retryable surface never advises retrying.
        let permanent = json!({
            "layer": "provider",
            "code": "unknown",
            "provider": "openai",
            "provider_label": "OpenAI",
            "retryable": false,
        });
        let rendered = render_chat_error_surface(&permanent, "boom", &secrets);
        assert!(!rendered.contains("and retry."), "{rendered}");
        assert!(
            !rendered.contains("Retry after a short backoff"),
            "{rendered}"
        );

        // A retryable surface whose tools may have run never advises retrying.
        let side_effects = json!({
            "layer": "provider",
            "code": "unknown",
            "provider": "openai",
            "provider_label": "OpenAI",
            "retryable": true,
            "tools_may_have_run": true,
        });
        let rendered = render_chat_error_surface(&side_effects, "boom", &secrets);
        assert!(!rendered.contains("and retry."), "{rendered}");
        assert!(
            !rendered.contains("Retry after a short backoff"),
            "{rendered}"
        );
    }

    #[test]
    fn fallback_route_failures_do_not_misattribute_the_primary_provider() {
        let config = HermesConfig {
            provider: "openai".to_owned(),
            model: "gpt-test".to_owned(),
            fallbacks: vec![FallbackProviderConfig {
                provider: "anthropic".to_owned(),
                model: Some("claude-test".to_owned()),
                cooldown_secs: 60,
                ..FallbackProviderConfig::default()
            }],
            ..HermesConfig::default()
        };
        let (_directory, environment) = test_environment(config);
        let cli = Cli::try_parse_from(["hermes"]).unwrap();

        let rendered = present_chat_error(
            HermesError::Provider("HTTP 401: Unauthorized".to_owned()),
            &cli,
            &environment,
            &ChatErrorContext {
                model: Some("gpt-test".to_owned()),
                fallbacks_configured: true,
            },
            false,
        )
        .to_string();
        assert!(rendered.contains("\"layer\":\"auth\""), "{rendered}");
        assert!(rendered.contains("\"retryable\":false"), "{rendered}");
        assert!(
            rendered.contains("Authentication failed for the configured provider"),
            "{rendered}"
        );
        assert!(!rendered.contains("\"provider\""), "{rendered}");
        assert!(!rendered.contains("\"api_key_env\""), "{rendered}");
        assert!(!rendered.contains("OPENAI_API_KEY"), "{rendered}");
        assert!(!rendered.contains("OpenAI"), "{rendered}");

        let rendered = present_chat_error(
            HermesError::Config(
                "fallback index 0 provider 'anthropic' requires secret 'ANTHROPIC_API_KEY' to be configured"
                    .to_owned(),
            ),
            &cli,
            &environment,
            &ChatErrorContext::default(),
            false,
        )
        .to_string();
        assert!(rendered.contains("the configured provider"), "{rendered}");
        assert!(!rendered.contains("OPENAI_API_KEY"), "{rendered}");
        assert!(!rendered.contains("OpenAI"), "{rendered}");
        assert!(rendered.contains("ANTHROPIC_API_KEY"), "{rendered}");

        let rendered = present_chat_error(
            HermesError::Config(
                "provider 'groq' requires secret 'GROQ_API_KEY' to be configured".to_owned(),
            ),
            &cli,
            &environment,
            &ChatErrorContext::default(),
            false,
        )
        .to_string();
        assert!(rendered.contains("the configured provider"), "{rendered}");
        assert!(!rendered.contains("OPENAI_API_KEY"), "{rendered}");
        assert!(!rendered.contains("OpenAI"), "{rendered}");
        assert!(rendered.contains("GROQ_API_KEY"), "{rendered}");

        let rendered = present_chat_error(
            HermesError::Config(
                "provider 'openai' requires secret 'OPENAI_API_KEY' to be configured".to_owned(),
            ),
            &cli,
            &environment,
            &ChatErrorContext::default(),
            false,
        )
        .to_string();
        assert!(rendered.contains("OpenAI"), "{rendered}");
        assert!(rendered.contains("OPENAI_API_KEY"), "{rendered}");

        let primary_config = HermesConfig {
            provider: "openai".to_owned(),
            model: "gpt-test".to_owned(),
            ..HermesConfig::default()
        };
        let (_primary_directory, primary_environment) = test_environment(primary_config);
        let rendered = present_chat_error(
            HermesError::Provider("HTTP 401: Unauthorized".to_owned()),
            &cli,
            &primary_environment,
            &ChatErrorContext::default(),
            false,
        )
        .to_string();
        assert!(rendered.contains("OpenAI"), "{rendered}");
        assert!(rendered.contains("OPENAI_API_KEY"), "{rendered}");
    }
}
