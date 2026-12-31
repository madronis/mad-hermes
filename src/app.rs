//! Shared profile resolution and agent construction.

#![forbid(unsafe_code)]

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use hermes_agent::{
    AIAgent, AgentConfig, AllowAllApprovalHandler, ApprovalHandler, DenyAllApprovalHandler,
    PreTurnToolRefresh,
};
use hermes_browser::computer_use_controls::CapturedControls;
use hermes_browser::exec_harness::{BrowserExecTool, ExecApprovalGate};
use hermes_browser::tools::TextDelivery;
use hermes_browser::{
    BrowserDesktopBackend, BrowserDialogTool, BrowserSessionManager, BrowserTool, BrowserUrlPolicy,
    CdpClient, CdpConfig, ComputerUseTool, DesktopBackend, DialogRegistry, DriftObservation,
    MouseButton, Viewport,
};
use hermes_core::{
    AgentEvent, ApprovalMode, DEFAULT_PROFILE, HermesConfig, HermesError, HermesHome, HermesResult,
    I18nCatalog, Message, Role, SecretScope, SessionId, SessionMetadata, TerminalBackendKind,
    ThemeName, ToolsetsConfig, normalize_language,
};
use hermes_cron::{
    FailedTurn, FailureReason, JobDispatchResult, JobExecutor, JobFuture, TurnFailure,
    render_stored_cron_job_prompt,
};
use hermes_ecosystem::KanbanTool;
use hermes_ecosystem::oauth::{
    MCP_CIMD_CLIENT_METADATA_URL, McpCimdClientId, OAuthTokenSet, clear_tokens, load_tokens,
    persist_tokens,
};
use hermes_media::{ImageGenerationTool, SpeakTool, TranscribeTool, VideoGenerationTool};
use hermes_providers::failure::names_http_status;
use hermes_providers::{AuxiliaryTask, ProviderFailureClass, ProviderRouter};
use hermes_sandbox::{
    CodeExecutionKernel, CodeExecutionTool, DaytonaConfig, DaytonaTerminal, KernelLimits,
    ModalConfig, ModalTerminal, VercelSandboxConfig, VercelSandboxTerminal,
};
use hermes_security::SsrfPolicy;
use hermes_skills::{SecretPromptRun, SkillManager, SkillSource};
use hermes_storage::{CronJobRecord, StateStore};
use hermes_terminal::{
    BackgroundProcessRegistry, TerminalBackend, backend_from_config_with_session_cwd,
};
use hermes_tools::{
    EditorMcpTransportFactory, HttpHostedVideoReadTransport, McpAuthRecovery, McpClient,
    McpHttpClient, McpOAuthRefreshAttempt, McpStdioClient, McpToolAdapter, McpToolDescriptor,
    OAuthMetadataState, OAuthRefreshFailure, OAuthRefreshOutcome, OAuthRefreshState,
    OAuthSignInStore, RefreshAttempt, Tool, ToolContext, ToolPinStore, ToolRegistry, ToolResult,
    VideoAnalyzeTool, VisionAnalyzeTool, build_default_registry, entra_refresh_scope,
    oauth_refresh_failure_from_error, sanitize_mcp_error_text,
};
use hermes_tui::{AppState, ToolCard, TranscriptEntry};
use tokio::sync::Mutex as AsyncMutex;
use zeroize::Zeroizing;

use crate::Cli;

/// Timeout for one MCP server's tool discovery during agent construction.
const MCP_DISCOVERY_TIMEOUT: Duration = Duration::from_secs(5);

/// Secret-scope key prefix carrying a validated MCP OAuth CIMD `client_id` URL.
const MCP_OAUTH_CIMD_SECRET_PREFIX: &str = "HERMES_MCP_OAUTH_CIMD_";

/// Secret-scope key prefix carrying one MCP server's OAuth token endpoint.
const MCP_OAUTH_TOKEN_ENDPOINT_SECRET_PREFIX: &str = "HERMES_MCP_OAUTH_TOKEN_ENDPOINT_";

/// Secret-scope key prefix carrying one MCP server's OAuth public client id.
const MCP_OAUTH_CLIENT_ID_SECRET_PREFIX: &str = "HERMES_MCP_OAUTH_CLIENT_ID_";

/// Maximum token endpoint response body retained during an OAuth refresh.
const MAX_MCP_OAUTH_REFRESH_RESPONSE_BYTES: usize = 64 * 1024;

/// HTTP timeout for one MCP OAuth refresh request.
const MCP_OAUTH_REFRESH_TIMEOUT: Duration = Duration::from_secs(30);

/// Environment variable naming the packaged bundled-skills directory.
const BUNDLED_SKILLS_ENV: &str = "HERMES_BUNDLED_SKILLS";

/// Environment variable naming the packaged bundled-locales directory.
const BUNDLED_LOCALES_ENV: &str = "HERMES_BUNDLED_LOCALES";

/// Trusted system-wide installation directory for the web dashboard bundle.
const SYSTEM_WEB_DIST_DIR: &str = "/usr/share/hermes/web";

/// Child name marking the non-serving fallback beneath a rejected web bundle.
const WEB_DIST_UNAVAILABLE_SENTINEL: &str = ".hermes-web-dist-unavailable";

/// Maximum messages loaded when restoring the interactive transcript.
const MAX_TUI_HISTORY_MESSAGES: usize = 10_000;

/// Maximum serialized message bytes loaded when restoring the interactive transcript.
const MAX_TUI_HISTORY_BYTES: usize = 32 * 1024 * 1024;

/// Resolve an optional directory override from a raw environment value.
///
/// The value must name an absolute, non-root real directory without symlink
/// components: the packaged asset roots come from the environment, and
/// following a link would let an attacker-controlled value redirect them
/// anywhere on the filesystem.
fn configured_directory(value: Option<OsString>) -> Option<PathBuf> {
    value
        .filter(|raw| !raw.is_empty())
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .filter(|path| {
            let (mut current, tail) = hermes_core::paths::split_trusted_os_prefix(path);
            let mut saw_component = false;
            for component in tail.components() {
                match component {
                    std::path::Component::Normal(part) => {
                        saw_component = true;
                        current.push(part);
                        let Ok(metadata) = std::fs::symlink_metadata(&current) else {
                            return false;
                        };
                        if metadata.file_type().is_symlink() {
                            return false;
                        }
                    }
                    std::path::Component::CurDir => {}
                    std::path::Component::Prefix(_)
                    | std::path::Component::RootDir
                    | std::path::Component::ParentDir => return false,
                }
            }
            saw_component
                && std::fs::symlink_metadata(current).is_ok_and(|metadata| metadata.is_dir())
        })
}

/// Return the configured additional bundled-skills roots.
fn bundled_skills_roots_from(value: Option<OsString>) -> Vec<(SkillSource, PathBuf)> {
    configured_directory(value).map_or_default(|path| vec![(SkillSource::Bundled, path)])
}

/// Return the configured additional bundled-skills roots from the
/// environment, falling back to the `share/hermes` tree installed next
/// to the release binary.
fn bundled_skills_roots() -> Vec<(SkillSource, PathBuf)> {
    bundled_skills_roots_with(
        std::env::var_os(BUNDLED_SKILLS_ENV),
        hermes_core::paths::installed_share_asset_dir("skills"),
    )
}

/// Resolve the additional bundled-skills roots from an environment
/// override or the installed `share/hermes` tree: the override keeps
/// precedence and the installed tree backs releases whose archive
/// bundled the assets next to the binary.
fn bundled_skills_roots_with(
    env_value: Option<OsString>,
    installed: Option<PathBuf>,
) -> Vec<(SkillSource, PathBuf)> {
    let mut roots = bundled_skills_roots_from(env_value);
    if roots.is_empty()
        && let Some(dir) = installed
    {
        roots.push((SkillSource::Bundled, dir));
    }
    roots
}

/// Return the configured bundled-locales directory from the environment,
/// falling back to the `share/hermes` tree installed next to the release
/// binary.
fn bundled_locales_dir() -> Option<PathBuf> {
    bundled_locales_dir_with(
        std::env::var_os(BUNDLED_LOCALES_ENV),
        hermes_core::paths::installed_share_asset_dir("locales"),
    )
}

/// Resolve the bundled-locales directory from an environment override
/// or the installed `share/hermes` tree; the override keeps precedence.
fn bundled_locales_dir_with(
    env_value: Option<OsString>,
    installed: Option<PathBuf>,
) -> Option<PathBuf> {
    configured_directory(env_value).or(installed)
}

/// Loaded, profile-scoped inputs shared by CLI commands.
pub(crate) struct Environment {
    pub(crate) home: HermesHome,
    pub(crate) config: HermesConfig,
    pub(crate) secrets: Arc<SecretScope>,
}

impl Environment {
    /// Resolve a profile and load its configuration and scoped secrets.
    pub(crate) fn load(cli: &Cli) -> HermesResult<Self> {
        let home = resolve_home(cli)?;
        let config_file = home.config_file();
        let mut config = HermesConfig::load(&config_file)?;
        let fallback_process_env = home.profile() == DEFAULT_PROFILE;
        // Only the default profile reads the launching process environment.
        // `SecretScope::load` records every key it takes from there, including
        // `<KEY>_FILE` mounts, as a lent login, so a credential pool for a
        // profile that stopped inheriting can drop exactly those rows.
        let mut secrets = SecretScope::load(&home.env_file(), fallback_process_env)?;
        let inherits_default_logins = fallback_process_env
            || hermes_agent::config_env_tokens_and_reasoning::inherits_default_logins_value(
                config.upstream.get("auth"),
            );
        secrets.set_inherits_default_logins(inherits_default_logins);
        apply_runtime_overrides(&mut config, &mut secrets)?;
        let secrets = Arc::new(secrets);
        Ok(Self {
            home,
            config,
            secrets,
        })
    }

    /// Return the effective invocation configuration after global overrides.
    pub(crate) fn effective_config(&self, cli: &Cli) -> HermesResult<HermesConfig> {
        let mut config = self.config.clone();
        // The config-sourced provider pin, captured before CLI overrides: only a
        // config-sourced model carries its provider as a pin (#125578). A stale
        // ambient `HERMES_INFERENCE_PROVIDER` is never read here.
        let config_provider_pin = config.provider.clone();
        let explicit_model = match &cli.model {
            Some(model) => {
                if model.trim().is_empty() {
                    return Err(HermesError::Validation(
                        "--model must not be empty".to_owned(),
                    ));
                }
                Some(model.trim())
            }
            None => None,
        };
        if let Some(model) = explicit_model {
            model.clone_into(&mut config.model);
        }
        if let Some(provider) = &cli.provider {
            if provider.trim().is_empty() {
                return Err(HermesError::Validation(
                    "--provider must not be empty".to_owned(),
                ));
            }
            provider.trim().clone_into(&mut config.provider);
        }
        if let Some(theme) = cli.theme {
            config.display.theme = theme;
        }
        if let Some(approval) = cli.approval {
            config.approval.mode = approval.as_core();
        }
        let custom_base_url_env = self
            .secrets
            .get("CUSTOM_BASE_URL")
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty());
        apply_startup_model_route(
            &mut config,
            cli.provider.as_deref(),
            explicit_model.is_some(),
            &config_provider_pin,
            custom_base_url_env.as_deref(),
        );
        config.validate()?;
        Ok(config)
    }

    /// Open the profile's persistent state store.
    pub(crate) fn store(&self) -> HermesResult<Arc<StateStore>> {
        let (store, quarantined) = StateStore::open_with_wal_quarantine(&self.home.db_file())?;
        if let Some(sidecar) = quarantined {
            let sidecar = sidecar.file_name().map_or_else(
                || "unknown".to_owned(),
                |name| name.to_string_lossy().into_owned(),
            );
            tracing::warn!(
                %sidecar,
                "quarantined corrupted state-store WAL sidecar during open"
            );
        }
        Ok(Arc::new(store))
    }

    /// Construct the profile's skill manager.
    ///
    /// When `HERMES_BUNDLED_SKILLS` names an existing directory (for example
    /// `/usr/share/hermes/skills` inside the Containerfile), it is mounted as
    /// an additional bundled skills root. Otherwise the `share/hermes/skills`
    /// tree installed next to the release binary is used when present.
    pub(crate) fn skills(&self) -> Arc<SkillManager> {
        let extra_roots = bundled_skills_roots();
        Arc::new(SkillManager::new(&self.home, extra_roots))
    }

    /// Build a fully connected agent with the fail-closed default approval
    /// policy: non-interactive callers get [`DenyAllApprovalHandler`], and
    /// [`AllowAllApprovalHandler`] is only used in `Yolo` mode.
    pub(crate) async fn build_agent(&self, cli: &Cli) -> HermesResult<AgentRuntime> {
        self.build_agent_for_run(cli, false).await
    }

    /// Build the agent for one finite headless run (`chat -q`, `-p`, or `-z`).
    ///
    /// The process answers one prompt and exits, so the agent is marked as a
    /// one-shot: no surface shows its session title, and the automatic title
    /// call would be a second paid request on the provider route.
    pub(crate) async fn build_agent_oneshot(&self, cli: &Cli) -> HermesResult<AgentRuntime> {
        self.build_agent_for_run(cli, true).await
    }

    /// Build a fully connected agent under the configured approval policy.
    async fn build_agent_for_run(&self, cli: &Cli, oneshot: bool) -> HermesResult<AgentRuntime> {
        let config = self.effective_config(cli)?;
        let handler: Arc<dyn ApprovalHandler> = if config.approval.mode == ApprovalMode::Yolo {
            Arc::new(AllowAllApprovalHandler)
        } else {
            Arc::new(DenyAllApprovalHandler)
        };
        let (runtime, _) = self.build_agent_inner(cli, handler, false, oneshot).await?;
        Ok(runtime)
    }

    /// Build a fully connected agent whose gated tool calls resolve through
    /// `approval_handler`, so interactive surfaces can broker approvals.
    pub(crate) async fn build_agent_with_approval(
        &self,
        cli: &Cli,
        approval_handler: Arc<dyn ApprovalHandler>,
    ) -> HermesResult<AgentRuntime> {
        let (runtime, _) = self
            .build_agent_inner(cli, approval_handler, false, false)
            .await?;
        Ok(runtime)
    }

    /// Build the interactive gateway agent alongside a dedicated non-interactive
    /// agent configured with [`DenyAllApprovalHandler`] for background cron jobs.
    ///
    /// The agents share the provider, state store, skills, secrets, terminal,
    /// and background process registry, but use independent tool registries,
    /// browser sessions, dialog registries, and execution approval gates. This
    /// keeps scheduled jobs from reaching interactive browser or approval state.
    pub(crate) async fn build_agent_with_cron(
        &self,
        cli: &Cli,
        approval_handler: Arc<dyn ApprovalHandler>,
    ) -> HermesResult<(AgentRuntime, Arc<AIAgent>)> {
        let (runtime, cron_agent) = self
            .build_agent_inner(cli, approval_handler, true, false)
            .await?;
        let cron_agent = cron_agent.ok_or_else(|| {
            HermesError::Config("failed to construct dedicated cron agent".to_owned())
        })?;
        Ok((runtime, cron_agent))
    }

    /// Configuration for the dedicated background cron agent.
    ///
    /// Scheduled jobs are non-interactive, so they can never inherit the
    /// operator's interactive `Yolo` mode: `Yolo` makes the engine auto-allow
    /// gated tool calls without consulting the attached approval handler, which
    /// would defeat the cron agent's [`DenyAllApprovalHandler`]. Downgrade it to
    /// [`ApprovalMode::Ask`] while leaving every other mode untouched.
    fn cron_config(config: &HermesConfig) -> HermesConfig {
        let mut cron_config = config.clone();
        if cron_config.approval.mode == ApprovalMode::Yolo {
            cron_config.approval.mode = ApprovalMode::Ask;
        }
        cron_config
    }

    #[allow(clippy::too_many_lines)]
    async fn build_agent_inner(
        &self,
        cli: &Cli,
        approval_handler: Arc<dyn ApprovalHandler>,
        include_cron_agent: bool,
        oneshot: bool,
    ) -> HermesResult<(AgentRuntime, Option<Arc<AIAgent>>)> {
        let config = self.effective_config(cli)?;
        self.home.ensure_layout()?;
        let workspace_root = canonical_workspace()?;
        let store = self.store()?;
        let skills = self.skills();
        let provider_router = provider_router_from_config(&config, self.secrets.as_ref())?;
        let context_window = provider_router.catalog().context_window_for(&config.model);
        let provider = provider_router.primary();
        let terminal =
            build_terminal_backend(&config, self.secrets.as_ref(), workspace_root.clone())?;
        let background = Arc::new(
            BackgroundProcessRegistry::with_limits(
                workspace_root.clone(),
                config.terminal.max_output_bytes,
            )
            .with_timeout(config.terminal.timeout_secs)
            .with_max_timeout(hermes_terminal::MAX_TIMEOUT_SECS),
        );
        let kernel_root = self.home.cache_dir().join("kernel");
        let kanban_path = self.home.root().join("kanban.json");
        // Native tool images are active only when the exact production route
        // accepts them; a text-only model on the same provider registers the
        // ordinary text-only tools.
        let tool_images =
            NativeToolImagePolicy::from_config(&config, provider.name(), &config.model);
        let native = build_native_tooling_with_vision(
            &kernel_root,
            self.home.root(),
            &kanban_path,
            self.secrets.as_ref(),
            Some(&config.toolsets),
            Some(&provider_router),
            tool_images,
        )?;
        let mcp_credentials = McpCredentialSource::new(&self.home);
        let mut registry = native.registry;
        let restored_mcp_sessions = register_mcp_tools_with_credentials(
            &config,
            self.secrets.as_ref(),
            &mut registry,
            Some(&mcp_credentials),
            Some(self.home.root()),
        )
        .await;
        let tool_names = registry.names();
        let tools = Arc::new(registry);
        // The interactive surface classifies its ordinary turns as
        // Interactive; a non-interactive builder is Finite. A scheduled cron
        // agent is classified separately below so its derivation can never be
        // overridden by the interactive default.
        let secret_prompt_run = if include_cron_agent || approval_handler.answers_secret_prompts() {
            SecretPromptRun::Interactive
        } else {
            SecretPromptRun::Finite
        };
        let secret_capture = approval_handler.secret_capture_callback();
        let agent = AIAgent::new(
            AgentConfig {
                config: config.clone(),
                context_window,
                workspace_root: workspace_root.clone(),
                home: self.home.clone(),
            },
            Arc::clone(&provider),
            tools,
            Arc::clone(&store),
            Arc::clone(&skills),
            Arc::clone(&self.secrets),
            approval_handler,
            Arc::clone(&terminal),
            Arc::clone(&background),
            Vec::new(),
        )?
        .with_secret_prompt_run(secret_prompt_run)
        .with_oneshot(oneshot);
        if let Some(provider) = agent.parked_memory_provider() {
            tracing::warn!(
                provider,
                "memory provider is turned off by plugins.disabled; using built-in memory"
            );
        }
        let agent = match secret_capture {
            Some(callback) => agent.with_secret_capture_callback(callback),
            None => agent,
        };
        // Outage-restored MCP sessions ride every top-level turn through a
        // pre-turn refresh hook: a server that rejoins live discovery swaps
        // its saved tools for the live registry and updates the manifest.
        let restored_mcp_driver = (!restored_mcp_sessions.is_empty()).then(|| {
            Arc::new(RestoredMcpTurnDriver::new(
                restored_mcp_sessions,
                Arc::clone(&self.secrets),
                self.home.root().to_path_buf(),
            ))
        });
        let agent = match restored_mcp_driver.as_ref() {
            Some(driver) => {
                agent.with_pre_turn_tool_refresh(Arc::clone(driver) as Arc<dyn PreTurnToolRefresh>)
            }
            None => agent,
        };
        let agent = attach_title_provider(agent, &provider_router, self.secrets.as_ref());
        let agent = Arc::new(agent);
        let cron_agent = if include_cron_agent {
            let native = build_native_tooling_with_vision(
                &kernel_root,
                self.home.root(),
                &kanban_path,
                self.secrets.as_ref(),
                Some(&config.toolsets),
                Some(&provider_router),
                tool_images,
            )?;
            let mut cron_registry = native.registry;
            // The cron registry's restored sessions are dropped on purpose:
            // its adapters are self-contained and the dedicated agent has no
            // reconnect surface to keep alive.
            register_mcp_tools_with_credentials(
                &config,
                self.secrets.as_ref(),
                &mut cron_registry,
                Some(&mcp_credentials),
                Some(self.home.root()),
            )
            .await;
            // Cron sessions are never auto-titled: a scheduled run names its
            // own session, so the cron agent is built without a title route
            // and never contacts the auxiliary title provider.
            let cron_agent = AIAgent::new(
                AgentConfig {
                    config: Self::cron_config(&config),
                    context_window,
                    workspace_root,
                    home: self.home.clone(),
                },
                provider,
                Arc::new(cron_registry),
                Arc::clone(&store),
                skills,
                Arc::clone(&self.secrets),
                Arc::new(DenyAllApprovalHandler),
                terminal,
                background,
                Vec::new(),
            )?
            .with_secret_prompt_run(SecretPromptRun::Scheduled);
            Some(Arc::new(cron_agent))
        } else {
            None
        };
        Ok((
            AgentRuntime {
                agent,
                store,
                config,
                tool_names,
                playback_history: native.playback_history,
                restored_mcp_driver,
            },
            cron_agent,
        ))
    }

    /// Persist a modified configuration with private, atomic semantics.
    pub(crate) fn save_config(&self, config: &HermesConfig) -> HermesResult<()> {
        self.home.ensure_layout()?;
        config.save_atomic(&self.home.config_file())
    }
}

/// Resolve the startup model/provider route into the effective configuration.
///
/// A config-sourced model carries its provider as a pin, so a vendor prefix
/// (`hf:` on a named custom endpoint) stays in the model id (#125578). An
/// explicit `-m` passes an empty pin, keeping the quick-switch prefix split.
/// The ambient `HERMES_INFERENCE_PROVIDER` variable is never a pin: only the
/// config-sourced provider is.
fn apply_startup_model_route(
    config: &mut HermesConfig,
    explicit_provider: Option<&str>,
    explicit_model: bool,
    config_provider_pin: &str,
    custom_base_url_env: Option<&str>,
) {
    let route = {
        let request = hermes_providers::StartupRouteRequest {
            raw_model: &config.model,
            explicit_provider: explicit_provider.unwrap_or(""),
            current_provider: config.provider.as_str(),
            pinned_provider: if explicit_model {
                ""
            } else {
                config_provider_pin
            },
            user_providers: config
                .upstream
                .get("providers")
                .and_then(serde_json::Value::as_object),
            custom_providers: config
                .upstream
                .get("custom_providers")
                .and_then(serde_json::Value::as_array)
                .map(Vec::as_slice),
            plugin_aliases: &[],
            custom_base_url_env,
            model_base_url: config.base_url.as_deref(),
        };
        hermes_providers::resolve_startup_model_route(&request)
    };
    if let Some(route) = route {
        config.model = route.model;
        if let Some(provider) = route.provider {
            config.provider = provider;
        }
    }
}

/// Attach the configured title-generation auxiliary route when it resolves.
///
/// A broken auxiliary route disables automatic titles instead of failing
/// agent construction.
fn attach_title_provider(
    agent: AIAgent,
    router: &ProviderRouter,
    secrets: &SecretScope,
) -> AIAgent {
    match router.build_auxiliary_provider(AuxiliaryTask::TitleGeneration) {
        Ok((provider, model)) => agent.with_title_provider(provider, model),
        Err(error) => {
            let reason = hermes_security::Redactor::redact_text(&error.to_string(), Some(secrets));
            tracing::warn!(
                error = %reason,
                "title generation route unavailable; automatic titles disabled"
            );
            agent
        }
    }
}

/// Build the provider router, honoring the explicit `security.allow_private_urls`
/// opt-in together with the exact `security.allowed_private_provider_hosts`
/// allowlist while preserving the fail-closed default.
///
/// These provider-only settings are deliberately not forwarded to web,
/// browser, or other tool outbound policies, which stay fail-closed.
fn provider_router_from_config(
    config: &HermesConfig,
    secrets: &SecretScope,
) -> HermesResult<ProviderRouter> {
    ProviderRouter::from_config(config, secrets, config.security.allow_private_urls)
}

/// Fully constructed agent dependencies used by chat, ACP, and the gateway.
pub(crate) struct AgentRuntime {
    pub(crate) agent: Arc<AIAgent>,
    pub(crate) store: Arc<StateStore>,
    pub(crate) config: HermesConfig,
    /// Names of the registered tools after toolset filtering, for tests and
    /// diagnostics.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) tool_names: Vec<String>,
    /// What the listener actually heard, shared with the registered `speak`
    /// tool and every voice session this runtime builds, so playback
    /// continuity reads one record.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) playback_history: hermes_media::PlaybackHistory,
    /// Live editor MCP sessions retained from startup's saved-tool restore,
    /// driven on every top-level turn through
    /// [`RestoredMcpTurnDriver`] so a rejoined server reloads the agent's
    /// live tools and the saved manifest.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) restored_mcp_driver: Option<Arc<RestoredMcpTurnDriver>>,
}

impl AgentRuntime {
    /// Number of restored MCP sessions still awaiting a live rejoin.
    #[cfg(test)]
    pub(crate) fn restored_mcp_count(&self) -> usize {
        self.restored_mcp_driver
            .as_ref()
            .map_or(0, |driver| driver.pending_count())
    }

    /// Override the wall clock the restored-MCP turn driver schedules
    /// reconnects against (`i64::MIN` restores the real clock).
    #[cfg(test)]
    pub(crate) fn set_restored_mcp_clock(&self, secs: i64) {
        if let Some(driver) = self.restored_mcp_driver.as_ref() {
            driver
                .clock_override
                .store(secs, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Build a voice session controller sharing this runtime's playback
    /// record.
    ///
    /// Every voice session built from the runtime, and the CLI voice
    /// surface's controller, feeds [`hermes_media::VoiceModeController`]
    /// speech and playback-chunk recording into the same
    /// [`hermes_media::PlaybackHistory`] instance the registered `speak`
    /// tool reads, so playback continuity never splits across histories.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn voice_controller(
        &self,
        mode: hermes_media::VoiceMode,
    ) -> hermes_media::VoiceModeController {
        hermes_media::VoiceModeController::new(mode)
            .with_playback_history(self.playback_history.clone())
    }
}

/// Lazily connects to a configured CDP browser endpoint on first computer-use action.
struct LazyCdpDesktopBackend {
    config: CdpConfig,
    inner: AsyncMutex<Option<BrowserDesktopBackend>>,
}

impl LazyCdpDesktopBackend {
    fn new(config: CdpConfig) -> Self {
        Self {
            config,
            inner: AsyncMutex::new(None),
        }
    }

    async fn backend(&self) -> HermesResult<BrowserDesktopBackend> {
        let mut guard = self.inner.lock().await;
        if let Some(existing) = guard.as_ref() {
            return Ok(existing.clone());
        }
        let client = CdpClient::connect(self.config.clone()).await?;
        let connected = BrowserDesktopBackend::new(Arc::new(client));
        *guard = Some(connected.clone());
        Ok(connected)
    }
}

#[async_trait]
impl DesktopBackend for LazyCdpDesktopBackend {
    async fn mouse_move(&self, x: f64, y: f64) -> HermesResult<()> {
        self.backend().await?.mouse_move(x, y).await
    }

    async fn click(
        &self,
        x: f64,
        y: f64,
        button: MouseButton,
        click_count: u8,
    ) -> HermesResult<()> {
        self.backend().await?.click(x, y, button, click_count).await
    }

    async fn click_with_modifiers(
        &self,
        x: f64,
        y: f64,
        button: MouseButton,
        click_count: u8,
        modifiers: &[String],
    ) -> HermesResult<()> {
        self.backend()
            .await?
            .click_with_modifiers(x, y, button, click_count, modifiers)
            .await
    }

    async fn drag(
        &self,
        from_x: f64,
        from_y: f64,
        to_x: f64,
        to_y: f64,
        button: MouseButton,
        modifiers: &[String],
    ) -> HermesResult<()> {
        self.backend()
            .await?
            .drag(from_x, from_y, to_x, to_y, button, modifiers)
            .await
    }

    async fn type_text(&self, text: &str) -> HermesResult<()> {
        self.backend().await?.type_text(text).await
    }

    async fn type_text_delivery(&self, text: &str) -> HermesResult<TextDelivery> {
        self.backend().await?.type_text_delivery(text).await
    }

    async fn set_value(&self, text: &str) -> HermesResult<TextDelivery> {
        self.backend().await?.set_value(text).await
    }

    async fn key(&self, key: &str) -> HermesResult<()> {
        self.backend().await?.key(key).await
    }

    async fn key_combo(&self, key: &str, modifiers: &[String]) -> HermesResult<()> {
        self.backend().await?.key_combo(key, modifiers).await
    }

    async fn scroll(&self, x: f64, y: f64, delta_x: f64, delta_y: f64) -> HermesResult<()> {
        self.backend().await?.scroll(x, y, delta_x, delta_y).await
    }

    async fn screenshot(&self, full_page: bool) -> HermesResult<String> {
        self.backend().await?.screenshot(full_page).await
    }

    async fn capture_controls(&self, full_page: bool) -> HermesResult<CapturedControls> {
        self.backend().await?.capture_controls(full_page).await
    }

    async fn annotate_preview(&self, annotation: &str, full_page: bool) -> HermesResult<String> {
        self.backend()
            .await?
            .annotate_preview(annotation, full_page)
            .await
    }

    async fn observe_drift(&self) -> DriftObservation {
        match self.backend().await {
            Ok(inner) => inner.observe_drift().await,
            // A backend that has not connected reports no observation, so
            // the drift guard stays idle until the first action brings it
            // up; the action itself surfaces the connection failure.
            Err(_) => DriftObservation::default(),
        }
    }
}

/// Registration stand-in for a native tool whose real constructor touches
/// disk; it never executes a call.
///
/// Registering the stand-in under the real tool's name and toolset lets the
/// single [`ToolRegistry::filtered`] pass decide whether the expensive
/// constructor must run at all, so a disabled toolset never creates kernel or
/// Kanban state on disk.
struct NativeToolPlaceholder {
    name: &'static str,
    toolset: &'static str,
}

#[async_trait]
impl Tool for NativeToolPlaceholder {
    fn name(&self) -> &str {
        self.name
    }

    #[allow(clippy::unnecessary_literal_bound)]
    fn description(&self) -> &str {
        "Availability stand-in for a lazily constructed native tool."
    }

    fn toolset(&self) -> &str {
        self.toolset
    }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object"})
    }

    async fn execute(
        &self,
        _args: serde_json::Value,
        _ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        Err(HermesError::Config(format!(
            "native tool '{}' was registered only as a stand-in",
            self.name
        )))
    }
}

/// Native tools and the browser state instances owned by one registry.
#[cfg_attr(not(test), allow(dead_code))]
struct NativeTooling {
    registry: ToolRegistry,
    browser_sessions: Arc<BrowserSessionManager>,
    dialog_registry: Arc<DialogRegistry>,
    exec_approvals: Arc<ExecApprovalGate>,
    /// What the listener actually heard, shared by the registered `speak`
    /// tool and the runtime voice session, so playback continuity reads one
    /// record.
    playback_history: hermes_media::PlaybackHistory,
}

/// Production policy for native tool-image retention and replay.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct NativeToolImagePolicy {
    /// Whether the active main route reads tool images natively.
    enabled: bool,
    /// Decoded-byte target for one embedded image.
    embed_target_bytes: usize,
}

impl NativeToolImagePolicy {
    /// Resolve the policy from the active main route.
    ///
    /// The tools only embed pixels when the exact provider/model pair supports
    /// native image input and accepts image parts on a tool result, and when
    /// image replay is enabled at all. A text-only model on an otherwise
    /// capable provider therefore registers the ordinary text-only tools.
    fn from_config(config: &HermesConfig, provider: &str, model: &str) -> Self {
        let route = hermes_agent::ToolImageRoute::from_config(config, provider, model);
        Self {
            enabled: config.vision.replay_recent_images > 0 && route.accepts_tool_result_images(),
            embed_target_bytes: config.vision.embed_target_bytes_clamped(),
        }
    }
}

impl Default for NativeToolImagePolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            embed_target_bytes: hermes_core::VisionConfig::default().embed_target_bytes_clamped(),
        }
    }
}

/// Build the full 28-tool native registry, optionally filtered by `toolsets`.
pub(crate) fn build_full_native_registry(
    kernel_root: &Path,
    kanban_root: &Path,
    kanban_path: &Path,
    secrets: &SecretScope,
    toolsets: Option<&ToolsetsConfig>,
) -> HermesResult<ToolRegistry> {
    build_native_tooling_with_vision(
        kernel_root,
        kanban_root,
        kanban_path,
        secrets,
        toolsets,
        None,
        NativeToolImagePolicy::default(),
    )
    .map(|native| native.registry)
}

/// Every native tool registers before the single [`ToolRegistry::filtered`]
/// pass, so configured upstream toolset names (for example `coding` or
/// `hermes-cli`) govern native tools in both `enabled` and `disabled` exactly
/// like the default registry tools. Constructors that touch disk or build an
/// auxiliary provider run only when the filter admits their tool.
fn build_native_tooling_with_vision(
    kernel_root: &Path,
    kanban_root: &Path,
    kanban_path: &Path,
    secrets: &SecretScope,
    toolsets: Option<&ToolsetsConfig>,
    vision_router: Option<&ProviderRouter>,
    tool_images: NativeToolImagePolicy,
) -> HermesResult<NativeTooling> {
    let mut registry = build_default_registry();

    let browser_sessions = Arc::new(BrowserSessionManager::default());
    let dialog_registry = Arc::new(DialogRegistry::new());
    let exec_approvals = Arc::new(ExecApprovalGate::default());
    registry.register(Arc::new(
        BrowserTool::with_cdp_config(
            Arc::clone(&browser_sessions),
            BrowserUrlPolicy::default(),
            resolve_cdp_config(secrets),
        )
        .with_native_tool_images(tool_images.enabled)
        .with_native_image_budget(tool_images.embed_target_bytes),
    ));
    registry.register(Arc::new(BrowserDialogTool::with_registry(
        Arc::clone(&browser_sessions),
        Arc::clone(&dialog_registry),
    )));
    registry.register(Arc::new(BrowserExecTool::with_tokio_runner(Arc::clone(
        &exec_approvals,
    ))));
    registry.register(Arc::new(ComputerUseTool::new(
        Arc::new(LazyCdpDesktopBackend::new(resolve_cdp_config(secrets))),
        Viewport::default(),
    )));
    // One shared playback record: the `speak` tool and the runtime voice
    // session read exactly what the voice playback pipeline played.
    let playback_history = hermes_media::PlaybackHistory::default();
    registry.register(Arc::new(
        SpeakTool::new().with_playback_history(playback_history.clone()),
    ));
    registry.register(Arc::new(TranscribeTool::new()));
    registry.register(Arc::new(ImageGenerationTool::new()));
    registry.register(Arc::new(VideoGenerationTool::new()));
    registry.register(Arc::new(
        VisionAnalyzeTool::new()
            .with_native_tool_images(tool_images.enabled)
            .with_native_image_budget(tool_images.embed_target_bytes),
    ));
    registry.register(Arc::new(VideoAnalyzeTool::new()));
    registry.register(Arc::new(NativeToolPlaceholder {
        name: "code_execution",
        toolset: "code_execution",
    }));
    registry.register(Arc::new(NativeToolPlaceholder {
        name: "kanban",
        toolset: "kanban",
    }));

    if let Some(cfg) = toolsets {
        registry = registry.filtered(cfg);
    }

    if registry.get("code_execution").is_some() {
        // Every builder places `kanban_path` directly under the profile home,
        // so a kernel on a shared workspace still namespaces its sessions by
        // the profile whose variables it will run with.
        let profile_home = kanban_path.parent().unwrap_or(kernel_root);
        let kernel = CodeExecutionKernel::new(kernel_root, KernelLimits::default())?
            .with_profile_home(profile_home);
        registry.register(Arc::new(CodeExecutionTool::new(kernel)));
    }
    if registry.get("kanban").is_some() {
        registry.register(Arc::new(KanbanTool::open_in(kanban_root, kanban_path)?));
    }
    if registry.get("vision_analyze").is_some()
        && let Some(router) = vision_router
    {
        let (provider, model) = router.build_auxiliary_provider(AuxiliaryTask::Vision)?;
        registry.register(Arc::new(
            VisionAnalyzeTool::with_provider(provider, model)
                .with_native_tool_images(tool_images.enabled)
                .with_native_image_budget(tool_images.embed_target_bytes),
        ));
    }
    if registry.get("video_analyze").is_some()
        && let Some(router) = vision_router
    {
        let (provider, model) = router.build_auxiliary_provider(AuxiliaryTask::Video)?;
        let mut tool = VideoAnalyzeTool::with_provider(provider, model.clone());
        let base_url = router.auxiliary_base_url(AuxiliaryTask::Video);
        if hermes_tools::hosted_video_read_eligible(&base_url, &model) {
            match HttpHostedVideoReadTransport::from_secrets(&base_url, secrets) {
                Ok(transport) => {
                    tool = tool.with_hosted_video_read(Arc::new(transport), base_url, model);
                }
                Err(error) => tracing::warn!(
                    error = %hermes_security::Redactor::redact_text(
                        &error.to_string(),
                        Some(secrets),
                    ),
                    "hosted video read is configured but its transport is unavailable"
                ),
            }
        }
        registry.register(Arc::new(tool));
    }
    Ok(NativeTooling {
        registry,
        browser_sessions,
        dialog_registry,
        exec_approvals,
        playback_history,
    })
}

fn resolve_cdp_config(secrets: &SecretScope) -> CdpConfig {
    secrets
        .get("HERMES_BROWSER_CDP_URL")
        .or_else(|| secrets.get("HERMES_CDP_ENDPOINT"))
        .map_or_else(CdpConfig::default, |endpoint| {
            CdpConfig::new(endpoint.as_str())
        })
}

fn validate_custom_cloud_sandbox_api_url(env_key: &str, secrets: &SecretScope) -> HermesResult<()> {
    let Some(raw_url) = secrets.get(env_key) else {
        return Ok(());
    };
    let url = hermes_security::SsrfPolicy::validate_url(raw_url.as_str(), false).map_err(|_| {
        HermesError::Security(format!(
            "{env_key} must be a public HTTPS URL without userinfo or a private, loopback, or metadata destination"
        ))
    })?;
    if url.scheme() != "https" || !url.username().is_empty() || url.password().is_some() {
        return Err(HermesError::Security(format!(
            "{env_key} must be a public HTTPS URL without userinfo or a private, loopback, or metadata destination"
        )));
    }
    Ok(())
}

/// Construct any of the 7 supported terminal/cloud-sandbox backends.
pub(crate) fn build_terminal_backend(
    config: &HermesConfig,
    secrets: &SecretScope,
    workspace_root: PathBuf,
) -> HermesResult<Arc<dyn TerminalBackend>> {
    match config.terminal.backend {
        TerminalBackendKind::Modal => {
            validate_custom_cloud_sandbox_api_url("HERMES_MODAL_API_URL", secrets)?;
        }
        TerminalBackendKind::Daytona => {
            validate_custom_cloud_sandbox_api_url("HERMES_DAYTONA_API_URL", secrets)?;
        }
        TerminalBackendKind::Vercel => {
            validate_custom_cloud_sandbox_api_url("HERMES_VERCEL_API_URL", secrets)?;
        }
        TerminalBackendKind::Local
        | TerminalBackendKind::Docker
        | TerminalBackendKind::Ssh
        | TerminalBackendKind::Kubernetes => {}
    }
    match config.terminal.backend {
        TerminalBackendKind::Local
        | TerminalBackendKind::Docker
        | TerminalBackendKind::Ssh
        | TerminalBackendKind::Kubernetes => {
            Ok(backend_from_config_with_session_cwd(&config.terminal, workspace_root)?.into())
        }
        TerminalBackendKind::Modal => {
            let api_base = secrets
                .get("HERMES_MODAL_API_URL")
                .map_or_else(|| "https://api.modal.com".to_owned(), |v| v.to_string());
            let workspace = secrets
                .get("HERMES_MODAL_WORKSPACE")
                .map_or_else(|| "default".to_owned(), |v| v.to_string());
            let app_name = secrets
                .get("HERMES_MODAL_APP")
                .map_or_else(|| "hermes".to_owned(), |v| v.to_string());
            let mut modal_cfg = ModalConfig::new(api_base, workspace, app_name)
                .with_timeout_secs(config.terminal.timeout_secs);
            if let (Some(id), Some(secret)) = (
                secrets.get("MODAL_TOKEN_ID"),
                secrets.get("MODAL_TOKEN_SECRET"),
            ) {
                modal_cfg = modal_cfg.with_modal_keys(id.as_str(), secret.as_str());
            } else if let Some(token) = secrets.get("MODAL_BEARER_TOKEN") {
                modal_cfg = modal_cfg.with_bearer_token(token.as_str());
            }
            Ok(Arc::new(ModalTerminal::new(modal_cfg)?))
        }
        TerminalBackendKind::Daytona => {
            let api_base = secrets.get("HERMES_DAYTONA_API_URL").map_or_else(
                || "https://app.daytona.io/api".to_owned(),
                |v| v.to_string(),
            );
            let sandbox_id = secrets
                .get("HERMES_DAYTONA_SANDBOX_ID")
                .map_or_else(|| "hermes-default".to_owned(), |v| v.to_string());
            let mut daytona_cfg = DaytonaConfig::new(api_base, sandbox_id)
                .with_timeout_secs(config.terminal.timeout_secs);
            if let Some(token) = secrets.get("DAYTONA_API_KEY") {
                daytona_cfg = daytona_cfg.with_bearer_token(token.as_str());
            }
            Ok(Arc::new(DaytonaTerminal::new(daytona_cfg)?))
        }
        TerminalBackendKind::Vercel => {
            let api_base = secrets
                .get("HERMES_VERCEL_API_URL")
                .map_or_else(|| "https://api.vercel.com".to_owned(), |v| v.to_string());
            let project_id = secrets
                .get("HERMES_VERCEL_PROJECT_ID")
                .map_or_else(|| "hermes".to_owned(), |v| v.to_string());
            let team_id = secrets
                .get("HERMES_VERCEL_TEAM_ID")
                .map_or_else(|| "default".to_owned(), |v| v.to_string());
            let mut vercel_cfg = VercelSandboxConfig::new(api_base, project_id, team_id)
                .with_timeout_secs(config.terminal.timeout_secs);
            if let Some(token) = secrets.get("VERCEL_TOKEN") {
                vercel_cfg = vercel_cfg.with_bearer_token(token.as_str());
            }
            Ok(Arc::new(VercelSandboxTerminal::new(vercel_cfg)?))
        }
    }
}

/// Resolve the React 19 dashboard static bundle directory from CLI override,
/// environment, trusted installed locations, or the current workspace.
pub(crate) fn resolve_web_dist_dir(explicit: Option<&Path>) -> PathBuf {
    let environment_bundle = std::env::var_os("HERMES_WEB_DIST_DIR").map(PathBuf::from);
    let trusted_install = PathBuf::from(SYSTEM_WEB_DIST_DIR);
    let executable_parent = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf));
    let workspace_bundle = PathBuf::from("web/dist");
    resolve_web_dist_dir_with(
        explicit,
        environment_bundle,
        &trusted_install,
        executable_parent.as_deref(),
        &workspace_bundle,
    )
}

/// Resolve a dashboard bundle with explicit inputs, preserving precedence:
/// CLI override, non-empty environment override, trusted system install,
/// executable-adjacent bundle, and only then the untrusted current directory.
///
/// Every candidate must pass [`is_safe_web_dist_dir`]. Caller-supplied
/// overrides (`explicit` or non-empty `HERMES_WEB_DIST_DIR`) fail closed when
/// missing or unsafe: they emit an error without logging their paths and
/// return a non-serving sentinel beneath `trusted_install` instead of silently
/// falling back to a system or CWD bundle. When no override is supplied, an
/// untrusted CWD bundle can never shadow an installed one.
pub(crate) fn resolve_web_dist_dir_with(
    explicit: Option<&Path>,
    environment_bundle: Option<PathBuf>,
    trusted_install: &Path,
    executable_parent: Option<&Path>,
    workspace_bundle: &Path,
) -> PathBuf {
    if let Some(candidate) = explicit {
        if let Some(dir) = validated_web_dist_override(Some(candidate), "explicit") {
            return dir.to_path_buf();
        }
        return trusted_install.join(WEB_DIST_UNAVAILABLE_SENTINEL);
    }
    if let Some(dir) = environment_bundle.filter(|path| !path.as_os_str().is_empty()) {
        if validated_web_dist_override(Some(dir.as_path()), "HERMES_WEB_DIST_DIR").is_some() {
            return dir;
        }
        return trusted_install.join(WEB_DIST_UNAVAILABLE_SENTINEL);
    }
    if is_safe_web_dist_dir(trusted_install) {
        return trusted_install.to_path_buf();
    }
    if let Some(dir) = executable_parent {
        for candidate in [
            dir.join("web/dist"),
            dir.join("share/hermes/web"),
            dir.join("share/hermes/web/dist"),
        ] {
            if is_safe_web_dist_dir(&candidate) {
                return candidate;
            }
        }
    }
    if is_safe_web_dist_dir(workspace_bundle) {
        return workspace_bundle.to_path_buf();
    }
    trusted_install.join(WEB_DIST_UNAVAILABLE_SENTINEL)
}

/// Accept only a fully validated caller-supplied dashboard bundle.
fn validated_web_dist_override<'a>(
    candidate: Option<&'a Path>,
    source: &'static str,
) -> Option<&'a Path> {
    match candidate {
        Some(dir) if is_safe_web_dist_dir(dir) => Some(dir),
        Some(_) => {
            tracing::error!(
                override_source = source,
                "rejecting unsafe web dashboard override (path redacted); expected a non-root real \
                 directory without symlinks, parent components, or trailing-dot/space names, \
                 with only plain regular files below it and a regular index.html"
            );
            None
        }
        None => None,
    }
}

/// Maximum directory depth scanned below a dashboard bundle root, bounding
/// recursive validation against deeply nested trees.
pub(crate) const WEB_DIST_MAX_SCAN_DEPTH: usize = 16;

/// Maximum total entries scanned below a dashboard bundle root, bounding
/// recursive validation against pathologically large trees.
pub(crate) const WEB_DIST_MAX_SCAN_ENTRIES: usize = 4096;

/// Validate that `path` is a real dashboard directory containing a real
/// regular `index.html`, without symlinks or `..` components anywhere -
/// including every descendant entry below the root.
///
/// The path itself must traverse only real, non-symlinked directories, with
/// no component ending in `.` or `' '` (Win32 path normalization strips
/// those, which would let one spelling of a name resolve as another). The
/// tree below the root is then walked recursively with
/// [`WEB_DIST_MAX_SCAN_DEPTH`]/[`WEB_DIST_MAX_SCAN_ENTRIES`] bounds: any
/// symlink or other non-regular entry anywhere inside the bundle - for
/// example `assets/leak.txt` pointing at a file outside the root - fails
/// closed, and every regular file must canonicalize back inside the
/// canonicalized bundle root.
pub(crate) fn is_safe_web_dist_dir(path: &Path) -> bool {
    if path.as_os_str().is_empty() {
        return false;
    }
    let (anchor, tail) = hermes_core::paths::split_trusted_os_prefix(path);
    let mut current = anchor;
    let mut saw_component = false;
    for component in tail.components() {
        match component {
            std::path::Component::Normal(part) => {
                if component_ends_with_dot_or_space(part) {
                    return false;
                }
                saw_component = true;
                current.push(part);
                let Ok(metadata) = std::fs::symlink_metadata(&current) else {
                    return false;
                };
                if metadata.file_type().is_symlink() || !metadata.is_dir() {
                    return false;
                }
            }
            std::path::Component::CurDir => {}
            std::path::Component::Prefix(_)
            | std::path::Component::RootDir
            | std::path::Component::ParentDir => return false,
        }
    }
    if !saw_component {
        return false;
    }
    let index = current.join("index.html");
    if !std::fs::symlink_metadata(&index)
        .is_ok_and(|metadata| !metadata.file_type().is_symlink() && metadata.is_file())
    {
        return false;
    }
    let Ok(canonical_root) = std::fs::canonicalize(&current) else {
        return false;
    };
    let mut remaining_entries = WEB_DIST_MAX_SCAN_ENTRIES;
    web_dist_tree_is_safe(
        &current,
        &canonical_root,
        WEB_DIST_MAX_SCAN_DEPTH,
        &mut remaining_entries,
    )
}

/// Walk every entry below a validated dashboard bundle root, rejecting the
/// whole tree unless every entry is a plain directory or regular file.
///
/// Fails closed on any symlink (checked with `symlink_metadata` /
/// `file_type().is_symlink()` on every platform, which covers Windows
/// symlinks and reparse points), any component ending in `.` or `' '`, any
/// other file type (FIFOs, sockets, devices), unreadable directories, a
/// regular file whose canonicalized path escapes `canonical_root`, and the
/// depth and total-entry bounds.
fn web_dist_tree_is_safe(
    directory: &Path,
    canonical_root: &Path,
    remaining_depth: usize,
    remaining_entries: &mut usize,
) -> bool {
    let Ok(reader) = std::fs::read_dir(directory) else {
        return false;
    };
    for entry in reader {
        let Ok(entry) = entry else {
            return false;
        };
        if *remaining_entries == 0 {
            return false;
        }
        *remaining_entries -= 1;
        if component_ends_with_dot_or_space(&entry.file_name()) {
            return false;
        }
        let path = entry.path();
        let Ok(metadata) = std::fs::symlink_metadata(&path) else {
            return false;
        };
        if metadata.file_type().is_symlink() {
            return false;
        }
        if metadata.is_dir() {
            if remaining_depth == 0 {
                return false;
            }
            if !web_dist_tree_is_safe(
                &path,
                canonical_root,
                remaining_depth - 1,
                remaining_entries,
            ) {
                return false;
            }
        } else if metadata.is_file() {
            let Ok(canonical) = std::fs::canonicalize(&path) else {
                return false;
            };
            if !canonical.starts_with(canonical_root) {
                return false;
            }
        } else {
            return false;
        }
    }
    true
}

/// Whether a path component ends in `.` or `' '`, which Win32 path
/// normalization silently strips - letting `assets/evil.js.` and
/// `assets/evil.js` name the same file, or a crafted trailing-space name
/// collide with another entry once served.
#[cfg(unix)]
fn component_ends_with_dot_or_space(part: &OsStr) -> bool {
    use std::os::unix::ffi::OsStrExt;

    part.as_bytes()
        .last()
        .is_some_and(|byte| *byte == b'.' || *byte == b' ')
}

/// Whether a path component ends in `.` or `' '` (see the Unix variant).
#[cfg(not(unix))]
fn component_ends_with_dot_or_space(part: &OsStr) -> bool {
    part.to_str()
        .is_some_and(|name| name.ends_with('.') || name.ends_with(' '))
}

/// Parse `HERMES_MCP_REQUIRE_PINS`, aligning with `telegram_bool_setting` and failing closed on invalid values.
pub(crate) fn parse_mcp_require_pins(raw: Option<&str>) -> bool {
    let Some(raw) = raw else {
        return false;
    };
    if raw.is_empty() {
        return false;
    }
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" => true,
        "0" | "false" => false,
        _ => {
            tracing::warn!(
                "invalid HERMES_MCP_REQUIRE_PINS value; requiring preconfigured MCP tool pins"
            );
            true
        }
    }
}

/// Resolve `HERMES_MCP_REQUIRE_PINS` from the scoped secret store, failing closed on invalid or non-UTF-8 values.
pub(crate) fn mcp_require_pins_setting(secrets: &SecretScope) -> bool {
    resolve_mcp_require_pins(secrets, |key| std::env::var(key))
}

pub(crate) fn resolve_mcp_require_pins<F>(secrets: &SecretScope, env_lookup: F) -> bool
where
    F: FnOnce(&str) -> Result<String, std::env::VarError>,
{
    const KEY: &str = "HERMES_MCP_REQUIRE_PINS";
    if let Some(value) = secrets.get(KEY) {
        return parse_mcp_require_pins(Some(value.as_str()));
    }
    if secrets.allows_process_env_fallback()
        && matches!(env_lookup(KEY), Err(std::env::VarError::NotUnicode(_)))
    {
        tracing::warn!(
            "non-UTF-8 HERMES_MCP_REQUIRE_PINS value; requiring preconfigured MCP tool pins"
        );
        return true;
    }
    false
}

/// Secret-scope key carrying one server's validated CIMD `client_id` metadata URL.
fn mcp_oauth_cimd_secret_key(server_name: &str) -> String {
    let digest = hermes_security::Redactor::sha256_hex(server_name.as_bytes());
    format!("{MCP_OAUTH_CIMD_SECRET_PREFIX}{}", &digest[..16])
}

fn mcp_oauth_metadata_secret_key(prefix: &str, server_name: &str) -> String {
    let digest = hermes_security::Redactor::sha256_hex(server_name.as_bytes());
    format!("{prefix}{}", digest[..16].to_ascii_uppercase())
}

/// Secret-scope key carrying one server's OAuth token endpoint.
pub(crate) fn mcp_oauth_token_endpoint_key(server_name: &str) -> String {
    mcp_oauth_metadata_secret_key(MCP_OAUTH_TOKEN_ENDPOINT_SECRET_PREFIX, server_name)
}

/// Secret-scope key carrying one server's OAuth public client id.
pub(crate) fn mcp_oauth_client_id_key(server_name: &str) -> String {
    mcp_oauth_metadata_secret_key(MCP_OAUTH_CLIENT_ID_SECRET_PREFIX, server_name)
}

fn scoped_mcp_oauth_setting(secrets: &SecretScope, key: &str) -> Option<String> {
    if !secrets
        .keys()
        .iter()
        .any(|candidate| candidate.as_str() == key)
    {
        return None;
    }
    secrets
        .get_respecting_empty(key)
        .filter(|value| !value.trim().is_empty())
        .map(|value| value.as_str().trim().to_owned())
}

/// Map one MCP server name to the OAuth provider identity used for its tokens.
fn mcp_oauth_provider_name(server_name: &str) -> String {
    let mut normalized = String::from("mcp-");
    for byte in server_name.bytes().take(44) {
        let character = if byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_' {
            char::from(byte)
        } else {
            '_'
        };
        normalized.push(character);
    }
    normalized
}

/// Load a stored MCP OAuth grant and the endpoint metadata needed to refresh it.
///
/// A server without a stored refresh token or token endpoint keeps the static
/// bearer-token path unchanged. A configured CIMD identity wins over the stored
/// public client id; otherwise the published CIMD metadata URL is the client id.
fn mcp_oauth_refresh_config(
    server_name: &str,
    server: &hermes_core::McpServerConfig,
    secrets: &SecretScope,
    oauth_cimd: Option<&str>,
) -> Option<McpProfileOAuth> {
    let provider = mcp_oauth_provider_name(server_name);
    let oauth_configured = oauth_cimd.is_some()
        || server
            .auth
            .as_deref()
            .is_some_and(|auth| auth.trim().eq_ignore_ascii_case("oauth"));
    let tokens = load_tokens(&provider, secrets).ok().flatten();
    if !oauth_configured && tokens.is_none() {
        return None;
    }
    let tokens = tokens?;
    let refresh_token = tokens.refresh_token.as_ref()?;
    let token_endpoint =
        scoped_mcp_oauth_setting(secrets, &mcp_oauth_token_endpoint_key(server_name))?;
    let client_id = oauth_cimd
        .map(str::to_owned)
        .or_else(|| scoped_mcp_oauth_setting(secrets, &mcp_oauth_client_id_key(server_name)))
        .unwrap_or_else(|| MCP_CIMD_CLIENT_METADATA_URL.to_owned());
    let state = Arc::new(OAuthRefreshState::new());
    // The saved token's recorded expiry starts the early-renewal clock; its
    // original full lifetime is unknown, so the default lead cap applies.
    let expires_in = tokens.expires_at.and_then(|expires_at| {
        let remaining = expires_at - time::OffsetDateTime::now_utc();
        let seconds = u64::try_from(remaining.whole_seconds())
            .ok()
            .filter(|seconds| *seconds > 0)?;
        Some(Duration::from_secs(seconds))
    });
    state.install_grant_with_lifetime(
        tokens.access_token.as_str(),
        refresh_token.as_str(),
        expires_in,
        None,
    );
    Some(McpProfileOAuth {
        provider,
        token_endpoint,
        client_id,
        allow_private: server.allow_private,
        scope: tokens.scope,
        state,
    })
}

/// Return a server's CIMD metadata URL from profile-local secrets only.
///
/// `SecretScope::get` falls back to the launching process environment for the
/// default profile. An ambient `HERMES_MCP_OAUTH_CIMD_*` variable must never
/// activate CIMD for a server whose parsed configuration omitted `oauth`, so
/// only keys explicitly present in this scope are consulted.
pub(crate) fn mcp_oauth_cimd_setting(secrets: &SecretScope, server_name: &str) -> Option<String> {
    let key = mcp_oauth_cimd_secret_key(server_name);
    if !secrets.keys().contains(&key) {
        return None;
    }
    secrets
        .get_respecting_empty(&key)
        .filter(|value| !value.is_empty())
        .map(|value| value.to_string())
}

fn clear_mcp_oauth_cimd_settings<'a>(
    secrets: &mut SecretScope,
    server_names: impl Iterator<Item = &'a String>,
) {
    for name in server_names {
        secrets.remove(&mcp_oauth_cimd_secret_key(name));
    }
}

fn mcp_oauth_string(
    server_name: &str,
    fields: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> HermesResult<Option<String>> {
    match fields.get(key) {
        None => Ok(None),
        Some(serde_json::Value::String(value)) if !value.trim().is_empty() => {
            Ok(Some(value.clone()))
        }
        Some(serde_json::Value::String(_)) => Err(HermesError::Validation(format!(
            "MCP server '{server_name}' oauth.{key} must be a nonempty string"
        ))),
        Some(_) => Err(HermesError::Validation(format!(
            "MCP server '{server_name}' oauth.{key} must be a string"
        ))),
    }
}

/// Parse the optional `oauth` object on an MCP server entry.
///
/// Only CIMD client identification is supported here: `client_id` or
/// `client_metadata_url` must be a public HTTPS metadata document URL, `cimd: false`
/// (or a null `oauth`) disables it, and an empty object selects the published
/// default document.
fn parse_mcp_oauth_cimd_url(
    server_name: &str,
    value: &serde_json::Value,
) -> HermesResult<Option<String>> {
    const ALLOWED: &[&str] = &["cimd", "client_id", "client_metadata_url"];
    if value.is_null() {
        return Ok(None);
    }
    let fields = value.as_object().ok_or_else(|| {
        HermesError::Validation(format!(
            "MCP server '{server_name}' oauth must be an object"
        ))
    })?;
    if let Some(unknown) = fields.keys().find(|key| !ALLOWED.contains(&key.as_str())) {
        return Err(HermesError::Validation(format!(
            "MCP server '{server_name}' has unsupported oauth field '{unknown}'"
        )));
    }
    let cimd_enabled = match fields.get("cimd") {
        None => true,
        Some(serde_json::Value::Bool(enabled)) => *enabled,
        Some(_) => {
            return Err(HermesError::Validation(format!(
                "MCP server '{server_name}' oauth.cimd must be a boolean"
            )));
        }
    };
    if !cimd_enabled {
        return Ok(None);
    }
    let client_id = mcp_oauth_string(server_name, fields, "client_id")?;
    let metadata_url = mcp_oauth_string(server_name, fields, "client_metadata_url")?;
    if client_id.is_some() && metadata_url.is_some() {
        return Err(HermesError::Validation(format!(
            "MCP server '{server_name}' must set only one of oauth.client_id or oauth.client_metadata_url"
        )));
    }
    let raw = client_id
        .or(metadata_url)
        .unwrap_or_else(|| MCP_CIMD_CLIENT_METADATA_URL.to_owned());
    let validated = McpCimdClientId::parse(&raw).map_err(|_| {
        HermesError::Validation(format!(
            "MCP server '{server_name}' oauth client_id must be a public HTTPS CIMD metadata URL"
        ))
    })?;
    Ok(Some(validated.as_str().to_owned()))
}

/// Sanitize one MCP diagnostic fragment for logging.
///
/// Profile-scoped secrets and credential-shaped values are redacted first.
/// Control characters and Unicode bidirectional overrides are then stripped
/// before a second scoped redaction, so a secret split by such characters is
/// reassembled and redacted rather than emitted. Length capping and any
/// remaining controls are handled by [`sanitize_mcp_error_text`] only after
/// both redaction passes.
pub(crate) fn sanitize_mcp_diagnostic(text: &str, secrets: &SecretScope) -> String {
    let redacted = crate::output::redact_display_text(text, secrets);
    let stripped: String = redacted
        .chars()
        .filter(|character| !character.is_control() && !is_bidi_control(*character))
        .collect();
    let redacted_again = crate::output::redact_display_text(&stripped, secrets);
    sanitize_mcp_error_text(&redacted_again)
}

/// Whether `character` is a Unicode bidirectional formatting control.
pub(crate) fn is_bidi_control(character: char) -> bool {
    matches!(
        character,
        '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

/// Log one sanitized MCP server error without exposing secrets or control text.
pub(crate) fn warn_mcp_error(
    server: &str,
    error: &HermesError,
    secrets: &SecretScope,
    message: &str,
) {
    let server = sanitize_mcp_diagnostic(server, secrets);
    let error = sanitize_mcp_diagnostic(&error.to_string(), secrets);
    tracing::warn!(server = %server, %error, "{message}");
}

#[derive(Clone)]
struct McpCredentialSource {
    env_path: PathBuf,
    fallback_process_env: bool,
    profile: String,
}

impl McpCredentialSource {
    fn new(home: &HermesHome) -> Self {
        Self {
            env_path: home.env_file(),
            fallback_process_env: home.profile() == DEFAULT_PROFILE,
            profile: home.profile().to_owned(),
        }
    }
}

/// OAuth grant and token endpoint attached to one live HTTP MCP transport.
#[derive(Clone)]
struct McpProfileOAuth {
    provider: String,
    token_endpoint: String,
    client_id: String,
    allow_private: bool,
    scope: Option<String>,
    state: Arc<OAuthRefreshState>,
}

/// One token endpoint result before it is mapped to a public refresh outcome.
enum McpOAuthRefreshResult {
    Refreshed {
        access_token: String,
        refresh_token: Option<String>,
        scope: Option<String>,
        expires_in: Option<i64>,
    },
    Transient(OAuthRefreshFailure),
    Rejected,
}

struct McpProfileAuthRecovery {
    credentials: McpCredentialSource,
    token_env: Option<String>,
    oauth: Option<McpProfileOAuth>,
    /// The configured server name whose sign-in this recovery guards.
    server_name: String,
    /// The configured server URL, binding the saved sign-in to its server.
    server_url: Option<String>,
}

/// The temporary metadata outage the saved sign-in is waiting out, if any.
///
/// The saved authorization-server metadata was declined at load time and
/// re-discovery is owed, so a refresh failure is a temporary outage rather
/// than a sign-out. `None` when no document was declined. The store is bound
/// to *server_url*, so a document saved for another URL is never reported.
fn mcp_metadata_outage(
    name: &str,
    server_url: Option<&str>,
    credentials: &McpCredentialSource,
) -> Option<String> {
    let home = credentials.env_path.parent()?;
    let store = OAuthSignInStore::new(home, name, server_url);
    let loaded = store.load_metadata().ok()?;
    let state = OAuthMetadataState::from_loaded(&loaded, None, None);
    let profile_selector =
        hermes_ecosystem::mcp_session_spill_media_security_parity::profile_cli_selector(
            Some(&credentials.profile),
            None,
        );
    state
        .metadata_outage(name, &profile_selector, true)
        .map(|error| error.to_string())
}

impl McpProfileAuthRecovery {
    /// The sign-in store this recovery's credentials live in, bound to the
    /// configured server URL.
    fn sign_in_store(&self) -> Option<OAuthSignInStore> {
        let home = self.credentials.env_path.parent()?;
        Some(OAuthSignInStore::new(
            home,
            &self.server_name,
            self.server_url.as_deref(),
        ))
    }

    /// Persist one successful refresh only while the stored refresh token is
    /// still the one the guarded attempt presented.
    ///
    /// The compare-and-swap runs under the profile `.env` lock, so a grant
    /// another process installed while this request was in flight is never
    /// overwritten by a late success.
    fn persist_refreshed_grant(
        &self,
        oauth: &McpProfileOAuth,
        attempt: &RefreshAttempt,
        access_token: &str,
        refresh_token: Option<&str>,
        scope: Option<&str>,
        expires_in: Option<i64>,
    ) -> bool {
        let provider = oauth.provider.clone();
        let expected_refresh = attempt.refresh_token().to_owned();
        let access_token = access_token.to_owned();
        let rotated_refresh = refresh_token.map(str::to_owned);
        let granted_scope = scope.map(str::to_owned);
        let env_path = self.credentials.env_path.clone();
        let fallback_process_env = self.credentials.fallback_process_env;
        SecretScope::mutate_locked(&env_path, fallback_process_env, move |secret_scope| {
            let Some(current) = load_tokens(&provider, secret_scope)? else {
                return Ok((false, false));
            };
            let same_token = current
                .refresh_token
                .as_ref()
                .is_some_and(|token| token.as_str() == expected_refresh.as_str());
            if !same_token {
                return Ok((false, false));
            }
            let rotated_refresh = rotated_refresh.unwrap_or_else(|| expected_refresh.clone());
            let token_type = current.token_type;
            let granted_scope = granted_scope.or(current.scope);
            let expires_at = oauth_refresh_expiry(expires_in).or(current.expires_at);
            let tokens = OAuthTokenSet {
                access_token: Zeroizing::new(access_token),
                refresh_token: Some(Zeroizing::new(rotated_refresh)),
                token_type,
                scope: granted_scope,
                expires_at,
            };
            persist_tokens(&provider, &tokens, secret_scope)?;
            Ok((true, true))
        })
        .unwrap_or(false)
    }

    /// Clear persisted tokens only when they still hold the rejected grant.
    ///
    /// A late rejection for an old refresh token therefore never destroys a
    /// newer grant another process installed while the attempt was in flight.
    fn clear_rejected_grant(&self, oauth: &McpProfileOAuth, attempt: &RefreshAttempt) -> bool {
        let provider = oauth.provider.clone();
        let expected_refresh = attempt.refresh_token().to_owned();
        let env_path = self.credentials.env_path.clone();
        let fallback_process_env = self.credentials.fallback_process_env;
        SecretScope::mutate_locked(&env_path, fallback_process_env, move |secret_scope| {
            let Some(current) = load_tokens(&provider, secret_scope)? else {
                return Ok((false, false));
            };
            let same_token = current
                .refresh_token
                .as_ref()
                .is_some_and(|token| token.as_str() == expected_refresh.as_str());
            if !same_token {
                return Ok((false, false));
            }
            clear_tokens(&provider, secret_scope)?;
            Ok((true, true))
        })
        .unwrap_or(false)
    }
}

/// Read one token-endpoint body while refusing to buffer past `max_bytes`.
///
/// A declared `Content-Length` above the limit is rejected before any body
/// allocation. Otherwise the body is accumulated chunk by chunk and the read
/// stops as soon as one chunk would cross the limit, so the buffer never grows
/// beyond `max_bytes` plus the single rejected chunk.
async fn read_bounded_oauth_response_body(
    mut response: reqwest::Response,
    max_bytes: usize,
) -> Option<Vec<u8>> {
    let declared_length = response.content_length();
    if declared_length.is_some_and(|len| u64::try_from(max_bytes).is_ok_and(|limit| len > limit)) {
        return None;
    }
    let capacity = declared_length
        .and_then(|len| usize::try_from(len).ok())
        .map_or(0, |len| len.min(max_bytes));
    let mut body = Vec::with_capacity(capacity);
    while let Some(chunk) = response.chunk().await.ok()? {
        if body.len().saturating_add(chunk.len()) > max_bytes {
            return None;
        }
        body.extend_from_slice(&chunk);
    }
    Some(body)
}

impl McpProfileOAuth {
    /// Retry one failed refresh with the stored scope after `AADSTS90009`.
    ///
    /// Entra answers that code when the OAuth client is also the resource and
    /// the refresh named no scope. The retry re-sends the same form with the
    /// scope the sign-in was granted, exactly once, and returns the retried
    /// response. `None` means no retry applies and the caller keeps the
    /// original failure classification.
    async fn retry_with_entra_scope<'a>(
        client: &reqwest::Client,
        endpoint: &reqwest::Url,
        form: &mut Vec<(&'a str, &'a str)>,
        failed: reqwest::Response,
        stored_scope: Option<&'a str>,
    ) -> Option<reqwest::Response> {
        if failed.status().as_u16() != 400 {
            return None;
        }
        let body =
            read_bounded_oauth_response_body(failed, MAX_MCP_OAUTH_REFRESH_RESPONSE_BYTES).await?;
        let body_text = std::str::from_utf8(&body).ok()?;
        let form_has_scope = form.iter().any(|(name, _)| *name == "scope");
        let scope = entra_refresh_scope(
            endpoint.host_str().unwrap_or_default(),
            400,
            "refresh_token",
            form_has_scope,
            body_text,
            stored_scope,
        )?;
        form.push(("scope", scope));
        let response = client
            .post(endpoint.clone())
            .header(reqwest::header::ACCEPT, "application/json")
            .form(&form)
            .send()
            .await
            .ok()?;
        Some(response)
    }

    /// Send one guarded `grant_type=refresh_token` request.
    ///
    /// The destination is resolved and validated with [`SsrfPolicy`] before
    /// any credential leaves the process, and redirects are never followed.
    /// Outages preserve the grant with their bounded `Retry-After`, while a
    /// definitive token endpoint rejection clears it.
    #[allow(clippy::too_many_lines)]
    async fn request_refresh(&self, refresh_token: &str) -> McpOAuthRefreshResult {
        let raw_endpoint = self.token_endpoint.clone();
        let allow_private = self.allow_private;
        let resolved = tokio::task::spawn_blocking(move || {
            SsrfPolicy::resolve_and_validate_url_with_timeout(
                &raw_endpoint,
                allow_private,
                Duration::from_secs(10),
            )
        })
        .await;
        let Ok(Ok((endpoint, addresses))) = resolved else {
            return McpOAuthRefreshResult::Transient(OAuthRefreshFailure::network_outage(None));
        };
        let only_loopback = addresses
            .iter()
            .all(|address| address.ip().to_canonical().is_loopback());
        if endpoint.scheme() != "https" && !(allow_private && only_loopback) {
            return McpOAuthRefreshResult::Transient(OAuthRefreshFailure::network_outage(None));
        }

        let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .timeout(MCP_OAUTH_REFRESH_TIMEOUT);
        if let Some(host) = endpoint.host_str()
            && host.parse::<std::net::IpAddr>().is_err()
        {
            builder = builder.resolve_to_addrs(host, &addresses);
        }
        let Ok(client) = builder.build() else {
            return McpOAuthRefreshResult::Transient(OAuthRefreshFailure::network_outage(None));
        };

        // RFC 6749 section 6: a refresh may omit `scope`, and the server then
        // treats it as the scope originally granted. Microsoft Entra, when the
        // OAuth client is also the resource, refuses a scope-less refresh with
        // `AADSTS90009`; the retry below names the stored scope for that case.
        let mut form: Vec<(&str, &str)> = vec![
            ("grant_type", "refresh_token"),
            ("refresh_token", refresh_token),
            ("client_id", self.client_id.as_str()),
        ];
        let Ok(response) = client
            .post(endpoint.clone())
            .header(reqwest::header::ACCEPT, "application/json")
            .form(&form)
            .send()
            .await
        else {
            return McpOAuthRefreshResult::Transient(OAuthRefreshFailure::network_outage(None));
        };

        let status = response.status();
        let retry_after = response
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        if status.is_redirection() {
            // The transport never follows a redirect with credentials. A
            // redirect is not a credential verdict, so preserve the grant.
            return McpOAuthRefreshResult::Transient(OAuthRefreshFailure::network_outage(
                retry_after.as_deref(),
            ));
        }
        let response = if status.is_success() {
            response
        } else if let Some(retried) = Self::retry_with_entra_scope(
            &client,
            &endpoint,
            &mut form,
            response,
            self.scope.as_deref(),
        )
        .await
        {
            retried
        } else {
            let failure = OAuthRefreshFailure::from_token_endpoint_status(
                status.as_u16(),
                retry_after.as_deref(),
            );
            return if failure.preserves_grant() {
                McpOAuthRefreshResult::Transient(failure)
            } else {
                McpOAuthRefreshResult::Rejected
            };
        };

        let Some(body) =
            read_bounded_oauth_response_body(response, MAX_MCP_OAUTH_REFRESH_RESPONSE_BYTES).await
        else {
            return McpOAuthRefreshResult::Transient(OAuthRefreshFailure::network_outage(None));
        };
        let Ok(value) = serde_json::from_slice::<serde_json::Value>(&body) else {
            return McpOAuthRefreshResult::Transient(OAuthRefreshFailure::network_outage(None));
        };
        if value
            .get("error")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|error| error == "invalid_grant")
        {
            return McpOAuthRefreshResult::Rejected;
        }
        let Some(access_token) = value
            .get("access_token")
            .and_then(serde_json::Value::as_str)
            .filter(|token| !token.trim().is_empty())
            .map(str::to_owned)
        else {
            return McpOAuthRefreshResult::Transient(OAuthRefreshFailure::network_outage(None));
        };
        let refresh_token = value
            .get("refresh_token")
            .and_then(serde_json::Value::as_str)
            .filter(|token| !token.is_empty())
            .map(str::to_owned);
        let scope = value
            .get("scope")
            .and_then(serde_json::Value::as_str)
            .filter(|scope| !scope.is_empty())
            .map(str::to_owned);
        let expires_in = value.get("expires_in").and_then(serde_json::Value::as_i64);
        McpOAuthRefreshResult::Refreshed {
            access_token,
            refresh_token,
            scope,
            expires_in,
        }
    }
}

fn oauth_refresh_expiry(expires_in: Option<i64>) -> Option<time::OffsetDateTime> {
    let seconds = expires_in?;
    if !(1..=365 * 24 * 3600).contains(&seconds) {
        return None;
    }
    time::OffsetDateTime::now_utc().checked_add(time::Duration::seconds(seconds))
}

/// The lifetime a token response grants, as a duration for the refresh state.
///
/// Only a positive whole number of seconds counts: a missing, zero, or
/// negative `expires_in` leaves the grant without a recorded expiry, exactly
/// like a sign-in that never reported one.
fn granted_expires_in(expires_in: Option<i64>) -> Option<Duration> {
    let seconds = u64::try_from(expires_in?)
        .ok()
        .filter(|seconds| *seconds > 0)?;
    Some(Duration::from_secs(seconds))
}

#[async_trait]
impl McpAuthRecovery for McpProfileAuthRecovery {
    async fn refresh_bearer_token(&self) -> HermesResult<Option<String>> {
        let Some(token_env) = self.token_env.as_deref() else {
            return Ok(None);
        };
        let secrets = SecretScope::load(
            &self.credentials.env_path,
            self.credentials.fallback_process_env,
        )?;
        Ok(secrets
            .get(token_env)
            .map(|token| token.as_str().to_owned()))
    }

    async fn refresh_oauth_grant(&self, attempt: &RefreshAttempt) -> OAuthRefreshOutcome {
        let context = McpOAuthRefreshAttempt::reactive(attempt);
        self.refresh_oauth_grant_attempt(&context).await
    }

    async fn refresh_oauth_grant_attempt(
        &self,
        attempt: &McpOAuthRefreshAttempt<'_>,
    ) -> OAuthRefreshOutcome {
        let refresh_attempt = attempt.attempt();
        let Some(oauth) = self.oauth.as_ref() else {
            return match self.refresh_bearer_token().await {
                Ok(Some(access_token)) => OAuthRefreshOutcome::Refreshed {
                    access_token,
                    refresh_token: None,
                    expires_in: None,
                },
                Ok(None) => OAuthRefreshOutcome::Rejected,
                Err(error) => {
                    let failure = oauth_refresh_failure_from_error(&error);
                    if failure.preserves_grant() {
                        OAuthRefreshOutcome::Transient(failure)
                    } else {
                        OAuthRefreshOutcome::Rejected
                    }
                }
            };
        };
        match oauth.request_refresh(refresh_attempt.refresh_token()).await {
            McpOAuthRefreshResult::Refreshed {
                access_token,
                refresh_token,
                scope,
                expires_in,
            } => {
                let persisted = self.persist_refreshed_grant(
                    oauth,
                    refresh_attempt,
                    &access_token,
                    refresh_token.as_deref(),
                    scope.as_deref(),
                    expires_in,
                );
                if persisted && let Some(store) = self.sign_in_store() {
                    // A successful refresh proves the sign-in still works, so
                    // a declined metadata document is stale: clear it under
                    // the lock so the next start re-discovers instead of
                    // waiting out an outage that has already ended.
                    if let Err(error) = store.clear_declined_metadata() {
                        tracing::debug!(
                            server = %self.server_name,
                            %error,
                            "failed to clear declined MCP OAuth metadata"
                        );
                    }
                }
                let expires_in = granted_expires_in(expires_in);
                OAuthRefreshOutcome::Refreshed {
                    access_token,
                    refresh_token,
                    expires_in,
                }
            }
            McpOAuthRefreshResult::Transient(failure) => OAuthRefreshOutcome::Transient(failure),
            McpOAuthRefreshResult::Rejected => {
                if !attempt.proactive {
                    let _ = self.clear_rejected_grant(oauth, refresh_attempt);
                }
                OAuthRefreshOutcome::Rejected
            }
        }
    }

    fn metadata_outage(&self) -> Option<String> {
        mcp_metadata_outage(
            &self.server_name,
            self.server_url.as_deref(),
            &self.credentials,
        )
    }
}

#[cfg(test)]
pub(crate) async fn register_mcp_tools(
    config: &HermesConfig,
    secrets: &SecretScope,
    registry: &mut ToolRegistry,
) {
    register_mcp_tools_with_credentials(config, secrets, registry, None, None).await;
}

/// Discover and register tools from enabled stdio or HTTP/SSE MCP servers.
///
/// Unreachable servers, invalid endpoints, and tools that fail pin verification
/// are logged and skipped without hiding their names or pin failures. Stdio
/// credentials are passed only to the child environment; HTTP credentials use
/// an authorization header and are never placed in the URL. When `home` names
/// a profile whose cache holds a saved tool manifest, an unreachable or timed
/// out server still registers its saved tools non-blockingly
/// ([`restore_saved_mcp_tools_on_outage`]); every session restored that way is
/// returned so the caller can drive it on production turns
/// ([`RestoredMcpTurnDriver`]). A healthy server's verified descriptors are
/// persisted to the saved manifest ([`persist_saved_mcp_tools`]) so a later
/// outage can restore them.
async fn register_mcp_tools_with_credentials(
    config: &HermesConfig,
    secrets: &SecretScope,
    registry: &mut ToolRegistry,
    credentials: Option<&McpCredentialSource>,
    home: Option<&Path>,
) -> Vec<RestoredMcpServerSession> {
    let mut restored_sessions = Vec::new();
    if !config.toolsets.is_enabled("mcp") {
        return restored_sessions;
    }
    let env_require_pins = mcp_require_pins_setting(secrets);
    let mut prefix_counts: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    for (name, server) in &config.mcp_servers {
        if server.enabled
            && let Ok(prefix) = McpToolAdapter::sanitize_server_segment(name)
        {
            *prefix_counts.entry(prefix).or_insert(0) += 1;
        }
    }
    let mut used_server_prefixes: std::collections::BTreeSet<String> =
        std::collections::BTreeSet::new();
    for (name, server) in &config.mcp_servers {
        if !server.enabled {
            continue;
        }
        let Some(effective_server_name) =
            mcp_server_prefix(name, &prefix_counts, &mut used_server_prefixes, secrets)
        else {
            continue;
        };
        let log_server = sanitize_mcp_diagnostic(name, secrets);
        let transport = server.transport.trim().to_ascii_lowercase();
        let Some(client) = build_mcp_transport_client_with_credentials(
            name,
            server,
            &transport,
            secrets,
            env_require_pins,
            credentials,
        ) else {
            continue;
        };
        let descriptors =
            match tokio::time::timeout(MCP_DISCOVERY_TIMEOUT, client.list_tools()).await {
                Ok(Ok(descriptors)) => descriptors,
                Ok(Err(error)) => {
                    let m = "MCP server unreachable; continuing without its tools";
                    warn_mcp_error(name, &error, secrets, m);
                    if let Some(session) = restore_saved_mcp_tools_on_outage(
                        secrets,
                        name,
                        &effective_server_name,
                        server,
                        home,
                        registry,
                    ) {
                        restored_sessions.push(session);
                    }
                    continue;
                }
                Err(_) => {
                    tracing::warn!(
                        server = %log_server,
                        "MCP discovery timed out; continuing without its tools"
                    );
                    if let Some(session) = restore_saved_mcp_tools_on_outage(
                        secrets,
                        name,
                        &effective_server_name,
                        server,
                        home,
                        registry,
                    ) {
                        restored_sessions.push(session);
                    }
                    continue;
                }
            };
        let mut count = 0;
        let mut verified_descriptors = Vec::new();
        for descriptor in descriptors {
            if let Some(verified) = register_mcp_descriptor(
                name,
                server,
                &effective_server_name,
                Arc::clone(&client),
                descriptor,
                registry,
                secrets,
            ) {
                count += 1;
                verified_descriptors.push(verified);
            }
        }
        if let Some(home) = home {
            persist_saved_mcp_tools(home, secrets, name, &verified_descriptors);
        }
        tracing::info!(server = %log_server, tools = count, transport = %transport, "registered MCP tools");
    }
    restored_sessions
}

/// One outage-restored MCP server session retained for live rejoin driving.
pub(crate) struct RestoredMcpServerSession {
    /// The configured server name the manifest entry was read from.
    pub(crate) config_name: String,
    /// The hash-disambiguated name the server's tools register under.
    pub(crate) effective_server_name: String,
    /// The server configuration its reconnect transports are built from.
    pub(crate) server: hermes_core::McpServerConfig,
    /// The live session whose reconnect coordinator drives the rejoin.
    pub(crate) session: hermes_tools::mcp::EditorMcpSession,
}

/// Drives outage-restored MCP sessions on the agent's top-level turns.
///
/// Every production turn calls [`PreTurnToolRefresh::prepare_turn`] once: the
/// driver advances each restored session's reconnect schedule, and whenever a
/// server rejoins live discovery it swaps that server's stale saved-tool
/// entries for its live tools, persists the verified descriptors to the saved
/// manifest, and retires the session so later turns run with zero overhead.
pub(crate) struct RestoredMcpTurnDriver {
    sessions: AsyncMutex<Vec<RestoredMcpServerSession>>,
    /// Live count of `sessions`, maintained outside the async lock so tests
    /// can read it without awaiting.
    #[cfg_attr(not(test), allow(dead_code))]
    pending_sessions: std::sync::atomic::AtomicUsize,
    secrets: Arc<SecretScope>,
    home: PathBuf,
    /// Test-only wall-clock override: `i64::MIN` means use the turn's real
    /// epoch seconds, any other value is passed to the sessions instead.
    #[cfg(test)]
    clock_override: Arc<std::sync::atomic::AtomicI64>,
}

impl RestoredMcpTurnDriver {
    fn new(
        sessions: Vec<RestoredMcpServerSession>,
        secrets: Arc<SecretScope>,
        home: PathBuf,
    ) -> Self {
        Self {
            pending_sessions: std::sync::atomic::AtomicUsize::new(sessions.len()),
            sessions: AsyncMutex::new(sessions),
            secrets,
            home,
            #[cfg(test)]
            clock_override: Arc::new(std::sync::atomic::AtomicI64::new(i64::MIN)),
        }
    }

    /// Number of restored sessions still awaiting a live rejoin.
    #[cfg(test)]
    fn pending_count(&self) -> usize {
        self.pending_sessions
            .load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[async_trait]
impl PreTurnToolRefresh for RestoredMcpTurnDriver {
    async fn prepare_turn(
        &self,
        current: &ToolRegistry,
        now_epoch_secs: i64,
    ) -> Option<Arc<ToolRegistry>> {
        #[cfg(not(test))]
        let now = now_epoch_secs;
        #[cfg(test)]
        let now = match self
            .clock_override
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            i64::MIN => now_epoch_secs,
            overridden => overridden,
        };
        let mut sessions = self.sessions.lock().await;
        if sessions.is_empty() {
            return None;
        }
        let mut updated_registry: Option<ToolRegistry> = None;
        let mut remaining = Vec::new();
        for mut entry in sessions.drain(..) {
            if let Err(error) = entry.session.prepare_turn(now).await {
                warn_mcp_error(
                    &entry.config_name,
                    &error,
                    &self.secrets,
                    "restored MCP session failed its turn reconnect; keeping its saved tools",
                );
                remaining.push(entry);
                continue;
            }
            // The server rejoined live discovery exactly when its saved
            // stand-in retired and a live connection is retained: swap the
            // stale saved tools for the connection's live descriptors.
            let connection = if entry.session.is_using_saved_stand_in() {
                None
            } else {
                entry.session.connection(&entry.effective_server_name)
            };
            let Some(connection) = connection else {
                remaining.push(entry);
                continue;
            };
            let registry = updated_registry.get_or_insert_with(|| current.clone());
            registry.remove_prefix(&format!("mcp__{}__", entry.effective_server_name));
            let mut verified = Vec::new();
            for descriptor in connection.tools() {
                if let Some(verified_descriptor) = register_mcp_descriptor(
                    &entry.config_name,
                    &entry.server,
                    &entry.effective_server_name,
                    Arc::clone(connection.client()),
                    descriptor.clone(),
                    registry,
                    &self.secrets,
                ) {
                    verified.push(verified_descriptor);
                }
            }
            persist_saved_mcp_tools(&self.home, &self.secrets, &entry.config_name, &verified);
            tracing::info!(
                server = %sanitize_mcp_diagnostic(&entry.config_name, &self.secrets),
                tools = verified.len(),
                "restored MCP server rejoined live discovery; registered its live tools"
            );
        }
        *sessions = remaining;
        self.pending_sessions
            .store(sessions.len(), std::sync::atomic::Ordering::SeqCst);
        drop(sessions);
        updated_registry.map(Arc::new)
    }
}

/// One server's persisted tool descriptors from its last successful discovery.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct SavedMcpServerTools {
    /// The MCP server name the descriptors were discovered from.
    name: String,
    /// The tool entries discovery verified for that server.
    tools: Vec<SavedMcpTool>,
}

/// One persisted tool entry: name, description, and input schema only.
///
/// Deliberately narrower than [`McpToolDescriptor`]: the saved manifest never
/// carries credentials, headers, URLs, or annotations.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct SavedMcpTool {
    /// Remote tool name.
    name: String,
    /// Human-readable remote tool description.
    #[serde(default)]
    description: String,
    /// Remote tool input JSON schema.
    #[serde(rename = "inputSchema", default = "default_saved_tool_input_schema")]
    input_schema: serde_json::Value,
}

fn default_saved_tool_input_schema() -> serde_json::Value {
    serde_json::json!({"type": "object", "properties": {}})
}

/// The persisted manifest `<home>/cache/mcp-saved-tools.json` holds.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct SavedMcpToolsManifest {
    /// Every server whose last successful discovery was persisted.
    servers: Vec<SavedMcpServerTools>,
}

/// Maximum accepted size of the persisted saved-tools manifest (4 MiB).
const MAX_SAVED_MCP_MANIFEST_BYTES: u64 = 4 * 1024 * 1024;

/// Read the saved-tools manifest without following symlinks.
///
/// Returns `Ok(None)` when the manifest does not exist yet, a security
/// refusal for a symlinked, non-regular, or oversized manifest path, and a
/// serialization refusal for an unreadable manifest body.
fn read_saved_mcp_manifest(path: &Path) -> HermesResult<Option<SavedMcpToolsManifest>> {
    use std::io::Read as _;
    let Some((file, metadata)) =
        hermes_core::open_regular_nofollow(path, "saved MCP tool manifest", false)?
    else {
        return Ok(None);
    };
    if metadata.len() > MAX_SAVED_MCP_MANIFEST_BYTES {
        return Err(HermesError::Security(format!(
            "saved MCP tool manifest exceeds its {MAX_SAVED_MCP_MANIFEST_BYTES}-byte limit: {}",
            path.display()
        )));
    }
    let cap = usize::try_from(MAX_SAVED_MCP_MANIFEST_BYTES).unwrap_or(usize::MAX);
    let mut raw = Vec::with_capacity(usize::try_from(metadata.len()).unwrap_or(0).min(cap));
    file.take(MAX_SAVED_MCP_MANIFEST_BYTES.saturating_add(1))
        .read_to_end(&mut raw)?;
    if raw.len() > cap {
        return Err(HermesError::Security(format!(
            "saved MCP tool manifest exceeds its {MAX_SAVED_MCP_MANIFEST_BYTES}-byte limit: {}",
            path.display()
        )));
    }
    serde_json::from_slice(&raw)
        .map(Some)
        .map_err(|error| HermesError::Serialization(error.to_string()))
}

/// Atomically persist `manifest` to `path` with owner-only permissions.
///
/// The cache directory is ensured `0700` (symlink components refused), a
/// symlinked manifest is refused instead of replaced through its target, the
/// temporary file is created `0600` from the first byte, and the finished
/// file is renamed over `path`.
fn write_saved_mcp_manifest(path: &Path, manifest: &SavedMcpToolsManifest) -> HermesResult<()> {
    use std::io::Write as _;

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        hermes_core::ensure_private_dir(parent)?;
    }
    if std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_symlink()) {
        return Err(HermesError::Security(format!(
            "refusing symlink saved MCP tool manifest: {}",
            path.display()
        )));
    }
    let serialized = serde_json::to_vec_pretty(manifest)
        .map_err(|error| HermesError::Serialization(error.to_string()))?;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    let tmp = path.with_extension(format!("json.tmp.{}-{nanos}", std::process::id()));
    let mut file = {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        options.open(&tmp)?
    };
    let write_result = file.write_all(&serialized).and_then(|()| file.sync_all());
    drop(file);
    if let Err(error) = write_result {
        let _ = std::fs::remove_file(&tmp);
        return Err(error.into());
    }
    match std::fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(error) => {
            let _ = std::fs::remove_file(&tmp);
            Err(error.into())
        }
    }
}

/// Persist one healthy server's verified descriptors into the saved manifest.
///
/// `<home>/cache/mcp-saved-tools.json` accumulates one entry per server: this
/// server's entry is replaced in place and every other server's entry is
/// preserved, so a multi-server config keeps every healthy server's last
/// successful discovery. Only tool name, description, and input schema are
/// stored; credentials, headers, and URLs never reach the manifest. An empty
/// verified set keeps the server's previous entry instead of wiping it, and
/// any persistence failure is logged without disturbing registration.
fn persist_saved_mcp_tools(
    home: &Path,
    secrets: &SecretScope,
    server_name: &str,
    descriptors: &[McpToolDescriptor],
) {
    if descriptors.is_empty() {
        return;
    }
    let manifest_path = home.join("cache").join("mcp-saved-tools.json");
    let tools: Vec<SavedMcpTool> = descriptors
        .iter()
        .map(|descriptor| SavedMcpTool {
            name: descriptor.name.clone(),
            description: descriptor.description.clone(),
            input_schema: descriptor.input_schema.clone(),
        })
        .collect();
    let mut manifest = match read_saved_mcp_manifest(&manifest_path) {
        Ok(Some(manifest)) => manifest,
        Ok(None) => SavedMcpToolsManifest {
            servers: Vec::new(),
        },
        Err(error) => {
            warn_mcp_error(
                server_name,
                &error,
                secrets,
                "saved MCP tool manifest is unreadable; replacing it with this server's tools",
            );
            SavedMcpToolsManifest {
                servers: Vec::new(),
            }
        }
    };
    let entry = SavedMcpServerTools {
        name: server_name.to_owned(),
        tools,
    };
    match manifest
        .servers
        .iter_mut()
        .find(|server| server.name == server_name)
    {
        Some(slot) => *slot = entry,
        None => manifest.servers.push(entry),
    }
    if let Err(error) = write_saved_mcp_manifest(&manifest_path, &manifest) {
        warn_mcp_error(
            server_name,
            &error,
            secrets,
            "saved MCP tool manifest could not be updated; continuing without it",
        );
    }
}

/// Register an unreachable server's saved tools from its persisted manifest.
///
/// `<home>/cache/mcp-saved-tools.json` pairs each configured server name with
/// the tool descriptors its last successful discovery returned. When live
/// discovery fails or times out on startup, those descriptors become live
/// adapters over real transports through
/// [`hermes_tools::EditorMcpTransportFactory::restore_from_saved_manifest`],
/// so the saved tools are callable again without waiting for the server; the
/// server's own retries bring the live truth back. The entry is looked up by
/// the configured `name`, exactly as [`persist_saved_mcp_tools`] writes it,
/// while the tools register under the healthy hash-disambiguated
/// `effective_server_name`: two servers whose raw names sanitize identically
/// (for example `my-docs` and `my_docs`) restore distinct namespaced tools
/// instead of colliding. The returned [`RestoredMcpServerSession`] keeps the
/// live reconnect coordinator alive and carries everything its turn driver
/// needs to swap the saved tools back for live discovery. An absent or
/// unreadable manifest, or one without this server, continues cleanly with no
/// tools registered, exactly as before.
fn restore_saved_mcp_tools_on_outage(
    secrets: &SecretScope,
    name: &str,
    effective_server_name: &str,
    server: &hermes_core::McpServerConfig,
    home: Option<&Path>,
    registry: &mut ToolRegistry,
) -> Option<RestoredMcpServerSession> {
    let home = home?;
    let manifest_path = home.join("cache").join("mcp-saved-tools.json");
    let manifest = match read_saved_mcp_manifest(&manifest_path) {
        Ok(Some(manifest)) => manifest,
        Ok(None) => return None,
        Err(error) => {
            warn_mcp_error(
                name,
                &error,
                secrets,
                "saved MCP tool manifest is unreadable; continuing without saved tools",
            );
            return None;
        }
    };
    let saved = manifest
        .servers
        .into_iter()
        .find(|saved| saved.name == name)?;
    if saved.tools.is_empty() {
        return None;
    }
    let factory = Arc::new(EditorMcpTransportFactory::new(
        std::collections::BTreeMap::from([(effective_server_name.to_owned(), server.clone())]),
        Arc::new(secrets.clone()),
    ));
    let saved_descriptors: Vec<(String, McpToolDescriptor)> = saved
        .tools
        .into_iter()
        .map(|tool| {
            (
                effective_server_name.to_owned(),
                McpToolDescriptor::new(tool.name, tool.description, tool.input_schema),
            )
        })
        .collect();
    match factory.restore_from_saved_manifest(
        [effective_server_name.to_owned()],
        &saved_descriptors,
        registry,
    ) {
        Ok(session) => {
            tracing::info!(
                server = %sanitize_mcp_diagnostic(name, secrets),
                "registered saved MCP tools from the persisted manifest"
            );
            Some(RestoredMcpServerSession {
                config_name: name.to_owned(),
                effective_server_name: effective_server_name.to_owned(),
                server: server.clone(),
                session,
            })
        }
        Err(error) => {
            warn_mcp_error(
                name,
                &error,
                secrets,
                "saved MCP tools could not be restored; continuing without them",
            );
            None
        }
    }
}

/// Resolve `${VAR}` / `${env:VAR}` secret references in an MCP config value.
///
/// Literal text is preserved. Every reference must name a scoped secret; a
/// missing or malformed reference fails closed instead of passing the literal
/// template to a child process or HTTP header.
fn resolve_mcp_config_value(raw: &str, secrets: &SecretScope) -> HermesResult<String> {
    let mut resolved = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find("${") {
        resolved.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find('}') else {
            return Err(HermesError::Config(
                "MCP server value has an unterminated secret reference".to_owned(),
            ));
        };
        let reference = after[..end].trim();
        let reference = reference.strip_prefix("env:").unwrap_or(reference).trim();
        let valid_reference = reference
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
            && reference
                .bytes()
                .skip(1)
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
            && reference.len() <= 128;
        if !valid_reference {
            return Err(HermesError::Config(
                "MCP server value has an invalid secret reference".to_owned(),
            ));
        }
        let value = secrets.get(reference).ok_or_else(|| {
            HermesError::Config(format!(
                "MCP server references missing secret '{reference}'"
            ))
        })?;
        resolved.push_str(value.as_str());
        rest = &after[end + 1..];
    }
    resolved.push_str(rest);
    Ok(resolved)
}

/// Build the transport client for one enabled MCP server.
///
/// The bearer credential is resolved from the profile secret scope: stdio
/// servers receive it only through the child environment, while HTTP/SSE
/// servers carry it as an authorization header and never in the URL. Returns
/// `None` after logging a warning when the server must be skipped because its
/// configured credential is missing or unsafe, its stdio command or HTTP URL is
/// absent, or its transport is unsupported.
#[cfg(test)]
fn build_mcp_transport_client(
    name: &str,
    server: &hermes_core::McpServerConfig,
    transport: &str,
    secrets: &SecretScope,
    env_require_pins: bool,
) -> Option<Arc<dyn McpClient>> {
    build_mcp_transport_client_with_credentials(
        name,
        server,
        transport,
        secrets,
        env_require_pins,
        None,
    )
}

fn build_mcp_transport_client_with_credentials(
    name: &str,
    server: &hermes_core::McpServerConfig,
    transport: &str,
    secrets: &SecretScope,
    env_require_pins: bool,
    credentials: Option<&McpCredentialSource>,
) -> Option<Arc<dyn McpClient>> {
    match build_mcp_transport_client_result(
        name,
        server,
        transport,
        secrets,
        env_require_pins,
        credentials,
    ) {
        Ok(client) => Some(client),
        Err(error) => {
            let message = "skipping MCP server with invalid transport configuration";
            warn_mcp_error(name, &error, secrets, message);
            None
        }
    }
}

/// Build a transport client for one script-initiated MCP read.
///
/// Unlike discovery, the direct command path needs the concrete failure so it
/// can emit a structured error instead of silently skipping the server.
pub(crate) fn build_mcp_transport_client_for_read(
    name: &str,
    server: &hermes_core::McpServerConfig,
    secrets: &SecretScope,
) -> HermesResult<Arc<dyn McpClient>> {
    let transport = server.transport.trim().to_ascii_lowercase();
    let env_require_pins = mcp_require_pins_setting(secrets);
    build_mcp_transport_client_result(name, server, &transport, secrets, env_require_pins, None)
}

fn build_mcp_transport_client_result(
    name: &str,
    server: &hermes_core::McpServerConfig,
    transport: &str,
    secrets: &SecretScope,
    env_require_pins: bool,
    credentials: Option<&McpCredentialSource>,
) -> HermesResult<Arc<dyn McpClient>> {
    let token_env = mcp_token_env(name, server);
    let credential = if let Some(key) = token_env {
        let token = secrets.get(&key);
        if token.is_none() && server.bearer_token_env.is_some() {
            return Err(HermesError::Config(format!(
                "MCP server '{name}' references missing credential '{key}'"
            )));
        }
        token.map(|token| (key, token))
    } else {
        if server.bearer_token_env.is_some() {
            return Err(HermesError::Config(format!(
                "MCP server '{name}' has a blank or unsafe bearer_token_env"
            )));
        }
        None
    };
    let require_pins = server.require_pinned_tools || env_require_pins;
    let pins = Arc::new(
        ToolPinStore::from_pins(server.pinned_tool_hashes.clone()).with_strict(require_pins),
    );
    let allowed_tools = if server.allowed_tools.is_empty() {
        None
    } else {
        Some(server.allowed_tools.iter().cloned().collect())
    };
    let oauth_cimd = mcp_oauth_cimd_setting(secrets, name);
    match transport {
        "stdio" => {
            let command = server.command.clone().ok_or_else(|| {
                HermesError::Config(format!("MCP stdio server '{name}' has no command"))
            });
            command.and_then(|command| {
                let mut environment = std::collections::BTreeMap::new();
                for (key, value) in &server.env {
                    environment.insert(
                        key.clone(),
                        zeroize::Zeroizing::new(resolve_mcp_config_value(value, secrets)?),
                    );
                }
                if let Some((key, token)) = credential {
                    environment.insert(key, token);
                }
                let mut scoped_secrets = SecretScope::in_memory();
                for (index, value) in environment.values().enumerate() {
                    scoped_secrets.set(&format!("HERMES_MCP_ENV_{index}"), value.as_str())?;
                }
                let client = McpStdioClient::new(command, server.args.clone())
                    .with_pin_store(pins)
                    .with_allowed_tools(allowed_tools)
                    .with_environment(environment)
                    .with_secret_scope(Arc::new(scoped_secrets));
                Ok(Arc::new(client) as Arc<dyn McpClient>)
            })
        }
        "http" | "https" | "sse" => build_mcp_http_client(
            name,
            server,
            transport,
            secrets,
            oauth_cimd.as_deref(),
            credential
                .as_ref()
                .map(|(key, token)| (key.as_str(), token)),
            pins,
            allowed_tools,
            credentials,
        )
        .map(|(client, _state)| Arc::new(client) as Arc<dyn McpClient>),
        _ => Err(HermesError::Config(format!(
            "MCP server '{name}' has unsupported transport '{transport}'"
        ))),
    }
}

/// Assemble one live HTTP/SSE MCP transport from its profile configuration.
///
/// A stored OAuth grant is installed into a fresh [`OAuthRefreshState`] and
/// attached to the transport before the static bearer path, so a live 401
/// enters the token-bound cooldown and refresh flow instead of reloading the
/// same static credential. Servers with no OAuth grant keep the original
/// static bearer-token behavior.
#[allow(clippy::too_many_arguments)]
fn build_mcp_http_client(
    name: &str,
    server: &hermes_core::McpServerConfig,
    transport: &str,
    secrets: &SecretScope,
    oauth_cimd: Option<&str>,
    credential: Option<(&str, &Zeroizing<String>)>,
    pins: Arc<ToolPinStore>,
    allowed_tools: Option<std::collections::BTreeSet<String>>,
    credentials: Option<&McpCredentialSource>,
) -> HermesResult<(McpHttpClient, Option<Arc<OAuthRefreshState>>)> {
    let url = server
        .url
        .as_deref()
        .ok_or_else(|| HermesError::Config(format!("MCP HTTP server '{name}' has no URL")))?;
    let client = if server.allow_private {
        McpHttpClient::new_allow_private(url)?
    } else {
        McpHttpClient::new(url)?
    };
    let scoped_secrets = mcp_http_secret_scope(
        name,
        credential.map(|(key, token)| (key, token.as_str())),
        oauth_cimd,
    )?;
    let mut headers = std::collections::BTreeMap::new();
    for (header_name, header_value) in &server.headers {
        headers.insert(
            header_name.clone(),
            resolve_mcp_config_value(header_value, secrets)?,
        );
    }
    let mut client = client
        .with_pin_store(pins)
        .with_allowed_tools(allowed_tools)
        .with_sse(transport == "sse")
        .with_secret_scope(Arc::new(scoped_secrets))
        .with_headers(&headers)?;
    if let Some(cimd) = oauth_cimd {
        client = client.with_cimd_client_id(cimd)?;
    }

    let oauth = mcp_oauth_refresh_config(name, server, secrets, oauth_cimd);
    if let Some(oauth) = oauth.as_ref() {
        if let Some(access_token) = oauth.state.access_token() {
            client = client.with_bearer_token(access_token.as_str());
        }
        client = client.with_oauth_refresh_state(Arc::clone(&oauth.state));
        if let Some(credentials) = credentials {
            client = client.with_auth_recovery(Arc::new(McpProfileAuthRecovery {
                credentials: credentials.clone(),
                token_env: mcp_token_env(name, server),
                oauth: Some(oauth.clone()),
                server_name: name.to_owned(),
                server_url: server.url.clone(),
            }));
        }
    } else if let Some((key, token)) = credential {
        client = client.with_bearer_token(token.as_str());
        if let Some(credentials) = credentials {
            client = client.with_auth_recovery(Arc::new(McpProfileAuthRecovery {
                credentials: credentials.clone(),
                token_env: Some(key.to_owned()),
                oauth: None,
                server_name: name.to_owned(),
                server_url: server.url.clone(),
            }));
        }
    }
    let oauth_state = oauth.map(|oauth| oauth.state);
    Ok((client, oauth_state))
}

fn mcp_server_prefix(
    name: &str,
    prefix_counts: &std::collections::BTreeMap<String, usize>,
    used_server_prefixes: &mut std::collections::BTreeSet<String>,
    secrets: &SecretScope,
) -> Option<String> {
    let base_prefix = match McpToolAdapter::sanitize_server_segment(name) {
        Ok(prefix) => prefix,
        Err(error) => {
            warn_mcp_error(
                name,
                &error,
                secrets,
                "skipping MCP server with invalid name",
            );
            return None;
        }
    };
    let effective_server_name = if prefix_counts.get(&base_prefix).copied().unwrap_or(0) > 1 {
        let digest = hermes_security::Redactor::sha256_hex(name.as_bytes());
        format!("{base_prefix}-{}", &digest[..8])
    } else {
        base_prefix
    };
    if !used_server_prefixes.insert(effective_server_name.clone()) {
        tracing::warn!(
            server_prefix = %sanitize_mcp_diagnostic(&effective_server_name, secrets),
            "skipping MCP server whose disambiguated prefix collides with an earlier server"
        );
        return None;
    }
    Some(effective_server_name)
}

/// Register one discovered MCP descriptor and return it when verified.
///
/// `Some(descriptor)` marks that the tool passed the configured allowlist,
/// validated and passed pin verification, and was registered into `registry`
/// under its namespaced name; the returned descriptor is exactly what the
/// saved-tools manifest may persist for this server. `None` marks a skipped
/// tool, logged with its reason.
fn register_mcp_descriptor(
    name: &str,
    server: &hermes_core::McpServerConfig,
    effective_server_name: &str,
    client: Arc<dyn McpClient>,
    descriptor: hermes_tools::McpToolDescriptor,
    registry: &mut ToolRegistry,
    secrets: &SecretScope,
) -> Option<hermes_tools::McpToolDescriptor> {
    let log_server = sanitize_mcp_diagnostic(name, secrets);
    if !server.allowed_tools.is_empty() && !server.allowed_tools.contains(&descriptor.name) {
        tracing::info!(
            server = %log_server,
            tool = %sanitize_mcp_diagnostic(&descriptor.name, secrets),
            "skipping MCP tool outside configured allowlist"
        );
        return None;
    }
    match McpToolAdapter::new_namespaced(client, effective_server_name, descriptor.clone()) {
        Ok(adapter) => {
            let exposed_tool = hermes_tools::Tool::name(&adapter).to_owned();
            if registry.try_register(Arc::new(adapter)) {
                Some(descriptor)
            } else {
                tracing::warn!(
                    server = %log_server,
                    tool = %sanitize_mcp_diagnostic(&exposed_tool, secrets),
                    "skipping MCP tool whose namespaced name collides with an existing tool"
                );
                None
            }
        }
        Err(error) => {
            warn_mcp_error(
                name,
                &error,
                secrets,
                "skipping MCP tool that failed validation or pin verification",
            );
            None
        }
    }
}

fn mcp_http_secret_scope(
    name: &str,
    credential: Option<(&str, &str)>,
    oauth_cimd: Option<&str>,
) -> HermesResult<SecretScope> {
    let mut scoped = SecretScope::in_memory();
    if let Some((key, token)) = credential {
        scoped.set(key, token)?;
    }
    if let Some(cimd) = oauth_cimd {
        scoped.set(&mcp_oauth_cimd_secret_key(name), cimd)?;
    }
    Ok(scoped)
}

pub(crate) fn mcp_token_env(_name: &str, server: &hermes_core::McpServerConfig) -> Option<String> {
    let is_stdio = server.transport.trim().eq_ignore_ascii_case("stdio");
    server
        .bearer_token_env
        .as_deref()
        .map(str::trim)
        .filter(|key| hermes_core::config::is_valid_mcp_bearer_token_env(key, is_stdio))
        .map(str::to_owned)
}

/// Resolve only the active home, without opening or creating profile state.
pub(crate) fn resolve_home(cli: &Cli) -> HermesResult<HermesHome> {
    HermesHome::resolve(cli.home.as_deref(), Some(&cli.profile))
}

/// Resolve and canonicalize the process workspace root.
pub(crate) fn canonical_workspace() -> HermesResult<PathBuf> {
    let current = std::env::current_dir()?;
    Ok(std::fs::canonicalize(current)?)
}

/// Claim the folder a session chose without moving the process cwd.
///
/// Mid-chat session switches use this: the agent's workspace root is fixed at
/// build time, and the local terminal backend reads the claim at spawn time.
/// A missing or empty folder is a no-op, never a crash.
pub(crate) fn claim_session_folder(session: &SessionMetadata) {
    let recorded = Path::new(&session.cwd);
    if recorded.as_os_str().is_empty() || !recorded.is_dir() {
        return;
    }
    hermes_core::config::claim_session_cwd(recorded);
}

/// Restore the process working directory and the session folder claim for a
/// resumed session.
///
/// Idempotent and a no-op when the session recorded no cwd or the directory
/// is gone (a warning, never a crash). The claim keeps the folder the session
/// chose across later config and `.env` reloads, scoped to this process's
/// local terminal backend.
pub(crate) fn restore_session_cwd(session: &SessionMetadata) {
    let recorded = Path::new(&session.cwd);
    if recorded.as_os_str().is_empty() {
        return;
    }
    if !recorded.is_dir() {
        tracing::warn!(
            path = %recorded.display(),
            "resumed session working directory is missing; keeping the launch directory"
        );
        return;
    }
    if let Err(error) = std::env::set_current_dir(recorded) {
        tracing::warn!(
            path = %recorded.display(),
            error = %error,
            "could not enter the resumed session working directory"
        );
        return;
    }
    hermes_core::config::claim_session_cwd(recorded);
}

/// Restore a resumed session's folder before the agent is built, so its
/// workspace root follows the session rather than the launch directory.
pub(crate) fn restore_resumed_session_cwd(
    store: &StateStore,
    requested_id: Option<&str>,
) -> HermesResult<()> {
    let Some(requested) = requested_id else {
        return Ok(());
    };
    let id = SessionId(requested.to_owned());
    if let Some(session) = store.get_session(&id)? {
        restore_session_cwd(&session);
    }
    Ok(())
}

/// Resolve an existing session or create it with an optional caller-supplied ID.
pub(crate) fn ensure_session(
    agent: &AIAgent,
    store: &StateStore,
    requested_id: Option<&str>,
    title: Option<&str>,
    platform: &str,
    scripted_surface: bool,
) -> HermesResult<SessionMetadata> {
    let title = title
        .filter(|value| !value.trim().is_empty())
        .unwrap_or("Hermes chat");
    let Some(requested_id) = requested_id else {
        return if scripted_surface {
            agent.new_session_with_surface(title, platform, true)
        } else {
            agent.new_session(title, platform)
        };
    };
    validate_session_id(requested_id)?;
    let id = SessionId(requested_id.to_owned());
    if let Some(session) = store.get_session(&id)? {
        restore_session_cwd(&session);
        return Ok(session);
    }
    agent.create_session_with_id(id, title, platform, scripted_surface)
}

/// Approximate the persisted size of one transcript row using the same
/// accounting as `hermes-storage` bounded message paging.
fn message_storage_bytes(message: &Message) -> usize {
    let tool_bytes = message
        .tool_calls
        .iter()
        .map(|call| {
            call.id
                .len()
                .saturating_add(call.name.len())
                .saturating_add(call.arguments.to_string().len())
        })
        .fold(0_usize, usize::saturating_add);
    let image_bytes = message.images.iter().fold(0_usize, |total, image| {
        total
            .saturating_add(image.media_type.len())
            .saturating_add(image.data_base64.len())
            .saturating_add(image.detail.as_ref().map_or(0, String::len))
    });
    message
        .content
        .len()
        .saturating_add(message.reasoning.as_ref().map_or(0, String::len))
        .saturating_add(message.tool_call_id.as_ref().map_or(0, String::len))
        .saturating_add(message.name.as_ref().map_or(0, String::len))
        .saturating_add(message.uid.as_ref().map_or(0, String::len))
        .saturating_add(message.display_kind.as_ref().map_or(0, String::len))
        .saturating_add(tool_bytes)
        .saturating_add(image_bytes)
}

/// Load one complete interactive transcript only when both hard limits admit it.
fn load_tui_messages_bounded(
    store: &StateStore,
    session_id: &SessionId,
    message_limit: usize,
    byte_limit: usize,
) -> HermesResult<Vec<Message>> {
    let page = store.load_messages_page_bounded(session_id, None, 0, message_limit, byte_limit)?;
    // `load_messages_page_bounded` always retains the first row so cursor
    // pagination can advance; re-check the accounting total here so a single
    // oversized message cannot bypass the TUI's hard byte cap.
    let total_bytes = page
        .messages
        .iter()
        .map(message_storage_bytes)
        .fold(0_usize, usize::saturating_add);
    if page.has_more || total_bytes > byte_limit {
        return Err(HermesError::Validation(
            "session transcript exceeds the interactive history limit".to_owned(),
        ));
    }
    Ok(page.messages)
}

/// Project persisted messages into the TUI's initial application state.
pub(crate) fn initial_tui_state(
    home: &HermesHome,
    config: &HermesConfig,
    no_color: bool,
    session: &SessionMetadata,
    store: &StateStore,
    secrets: &SecretScope,
) -> HermesResult<AppState> {
    let theme = config.display.theme;
    let mut state = AppState::new(
        home.profile(),
        &session.provider,
        &session.model,
        theme,
        no_color,
        session.id.clone(),
    );
    // The persisted title is untrusted stored text: scrub it against this
    // profile's registered secrets exactly like live driver notices.
    state.set_session_title_with_secrets(&session.title, Some(secrets));
    state.usage = session.usage;
    state.show_thinking = config.display.show_thinking;
    state.sessions = store.list_sessions(100, 0)?;

    for message in load_tui_messages_bounded(
        store,
        &session.id,
        MAX_TUI_HISTORY_MESSAGES,
        MAX_TUI_HISTORY_BYTES,
    )? {
        let entry = match message.role {
            Role::System => continue,
            Role::User => TranscriptEntry::User {
                content: message.content,
                timestamp: message.created_at,
            },
            Role::Assistant => TranscriptEntry::Assistant {
                content: message.content,
                reasoning: message.reasoning,
                show_reasoning: config.display.show_thinking,
                timestamp: message.created_at,
            },
            Role::Tool => TranscriptEntry::Tool(ToolCard {
                call_id: message.tool_call_id.unwrap_or_default(),
                name: message.name.unwrap_or_else(|| "tool".to_owned()),
                summary: String::new(),
                running: false,
                ok: Some(true),
                duration_ms: None,
                preview: message.content,
                collapsed: true,
            }),
        };
        state.transcript.push(entry);
    }
    let bundled_locales = bundled_locales_dir();
    Ok(attach_tui_i18n_catalog(
        state,
        home,
        bundled_locales.as_deref(),
        &config.display.language,
        secrets,
    ))
}

/// Redact a locale catalog load failure for logging.
///
/// Catalog errors may quote file paths or parse fragments from locale files,
/// so profile-scoped secrets, credential-shaped values, and URL userinfo are
/// stripped before the message reaches logs.
fn redact_i18n_error(error: &HermesError, secrets: &SecretScope) -> String {
    sanitize_mcp_diagnostic(&error.to_string(), secrets)
}

/// Attach the terminal UI translation catalog, falling back to English when the
/// configured language catalog cannot be loaded.
fn attach_tui_i18n_catalog(
    state: AppState,
    home: &HermesHome,
    bundled_locales_dir: Option<&Path>,
    language: &str,
    secrets: &SecretScope,
) -> AppState {
    match I18nCatalog::load_with_tui_overlay(home, bundled_locales_dir, language) {
        Ok(catalog) => state.with_i18n_catalog(catalog),
        Err(error) => {
            let error = redact_i18n_error(&error, secrets);
            let language = sanitize_mcp_diagnostic(language, secrets);
            tracing::warn!(
                %error,
                %language,
                "failed to load terminal UI translation catalog"
            );
            if normalize_language(&language) == "en" {
                return state;
            }
            match I18nCatalog::load_with_tui_overlay(home, bundled_locales_dir, "en") {
                Ok(catalog) => state.with_i18n_catalog(catalog),
                Err(english_error) => {
                    let english_error = redact_i18n_error(&english_error, secrets);
                    tracing::warn!(
                        %english_error,
                        "failed to load English terminal UI translation catalog"
                    );
                    state
                }
            }
        }
    }
}

/// Scheduled-job executor that runs prompts through a dedicated
/// non-interactive agent configured with [`DenyAllApprovalHandler`].
pub(crate) struct AgentJobExecutor {
    agent: Arc<AIAgent>,
    store: Arc<StateStore>,
}

impl AgentJobExecutor {
    /// Create an executor backed by a dedicated non-interactive `agent`
    /// sharing `runtime`'s store and configuration.
    pub(crate) fn new(runtime: &AgentRuntime, agent: Arc<AIAgent>) -> Self {
        Self {
            agent,
            store: Arc::clone(&runtime.store),
        }
    }
}

/// Generate a fresh, valid session identifier for one scheduled execution.
fn cron_run_session_id(job_id: &str) -> HermesResult<SessionId> {
    let session_id = SessionId(format!("cron-run-{job_id}-{}", SessionId::generate()));
    validate_session_id(session_id.as_str())?;
    Ok(session_id)
}

/// The structural suffix every built-in provider transport appends to its own
/// request label when a request or a response body fails below HTTP.
///
/// `hermes-providers` formats those errors as `<label> request failed:
/// <reqwest error>`, `<label> stream failed: <reqwest error>`, and `<label>
/// response body read failed: <reqwest error>`, where the label is the
/// configured provider name or one of the fixed labels below.
const PROVIDER_TRANSPORT_WRAPPERS: [&str; 3] = [
    " request failed: ",
    " stream failed: ",
    " response body read failed: ",
];

/// The `reqwest` error kinds those wrappers can carry.
///
/// `reqwest::Error::without_url` renders the error kind first, optionally
/// followed by the underlying hyper or IO source, so the kind must prefix the
/// detail. Two kinds are deliberately absent: a `builder error` is a client
/// configuration failure, and `error decoding response body` is a protocol
/// failure of an answer that did arrive. Neither proves that the model was
/// unreachable.
const REQWEST_TRANSPORT_KINDS: [&str; 4] = [
    "error sending request",
    "request or response body error",
    "error following redirect",
    "error upgrading connection",
];

/// The fixed request labels the built-in transports emit verbatim.
const FIXED_TRANSPORT_LABELS: [&str; 2] = ["anthropic", "openai responses"];

/// Wording that names a provider refusal rather than a transport failure.
///
/// A provider may echo a transport phrase inside a refusal body, so a message
/// that names any of these words is never read as an unreachable model.
const PROVIDER_REFUSAL_MARKERS: [&str; 14] = [
    "authentication",
    "authorization",
    "unauthorized",
    "forbidden",
    "permission",
    "credential",
    "policy",
    "safety",
    "validation",
    "refusal",
    "malformed",
    "unprocessable",
    "content filter",
    "billing",
];

/// HTTP statuses whose wording names a refused request rather than a transport
/// that failed.
const REFUSAL_HTTP_STATUSES: [&str; 4] = ["400", "401", "403", "422"];

/// Whether `message` names a refused-request status as a whole token.
///
/// Splitting on non-digits keeps a status number inside unrelated prose, such
/// as an ephemeral port or a byte count, from being read as a status.
fn names_refusal_status(message: &str) -> bool {
    message
        .split(|character: char| !character.is_ascii_digit())
        .any(|token| REFUSAL_HTTP_STATUSES.contains(&token))
}

/// Whether `label` can be the request label a built-in transport prefixes.
///
/// A configured provider name is a single token, so prose before the wrapper,
/// including a refusal body that quotes a transport phrase, fails this check.
fn is_transport_label(label: &str) -> bool {
    FIXED_TRANSPORT_LABELS.contains(&label)
        || (!label.is_empty()
            && label.len() <= 32
            && label.chars().all(|character| {
                character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')
            }))
}

/// Split a lowercase status-less provider message into its transport wrapper.
///
/// Returns the request label and the detail after the first wrapper, or `None`
/// when the message carries no wrapper, no label, or no detail.
fn provider_transport_detail(message: &str) -> Option<(&str, &str)> {
    PROVIDER_TRANSPORT_WRAPPERS.iter().find_map(|wrapper| {
        let (label, detail) = message.split_once(wrapper)?;
        let label = label.trim();
        let detail = detail.trim_start();
        (!label.is_empty() && !detail.is_empty()).then_some((label, detail))
    })
}

/// Whether `error` is a provider transport failure: a status-less provider
/// error whose message is exactly one of the request, stream, or body-read
/// failures a built-in transport wraps around a `reqwest` transport error.
///
/// The match is structural rather than a substring search: the message must
/// carry a transport wrapper followed by a canonical `reqwest` error kind, and
/// must not name a refusal status or any authentication, policy, safety, or
/// validation wording. A provider body that merely mentions a transport phrase
/// therefore keeps its provider verdict and never rides the automatic re-run
/// ladder.
#[must_use]
fn is_provider_transport_failure(error: &HermesError) -> bool {
    let HermesError::Provider(message) = error else {
        return false;
    };
    if names_http_status(error) {
        return false;
    }
    let message = message.trim().to_ascii_lowercase();
    if names_refusal_status(&message)
        || PROVIDER_REFUSAL_MARKERS
            .iter()
            .any(|marker| message.contains(marker))
    {
        return false;
    }
    let Some((label, detail)) = provider_transport_detail(&message) else {
        return false;
    };
    is_transport_label(label)
        && REQWEST_TRANSPORT_KINDS
            .iter()
            .any(|kind| detail.starts_with(kind))
}

/// Classify a failed scheduled turn for the automatic re-run ladder.
///
/// The verdict is the closed provider classification the agent itself
/// records for a failed request, so a 5xx server error, an overload, a
/// timeout, a rate limit, a billing or an authentication refusal, and a
/// malformed request each keep their own verdict. A request that never
/// reached the provider is a network failure. `None` leaves a failure that
/// is not a provider failure unclassified.
#[must_use]
fn classify_turn_failure(error: &HermesError) -> Option<TurnFailure> {
    let class = ProviderFailureClass::from_agent_error(error)?;
    let reason = match class {
        ProviderFailureClass::ServerError => FailureReason::ServerError,
        ProviderFailureClass::Overloaded => FailureReason::Overloaded,
        ProviderFailureClass::Timeout => FailureReason::Timeout,
        ProviderFailureClass::RateLimit => FailureReason::RateLimit,
        ProviderFailureClass::Billing => FailureReason::Billing,
        ProviderFailureClass::Auth => FailureReason::Auth,
        ProviderFailureClass::AuthPermanent => FailureReason::AuthPermanent,
        ProviderFailureClass::ContextOverflow => FailureReason::ContextOverflow,
        ProviderFailureClass::TooManyImages => FailureReason::TooManyImages,
        ProviderFailureClass::ModelNotFound => FailureReason::ModelNotFound,
        ProviderFailureClass::ContentPolicy => FailureReason::ContentPolicyBlocked,
        ProviderFailureClass::Format => FailureReason::FormatError,
        ProviderFailureClass::Transport => return Some(TurnFailure::Network),
        ProviderFailureClass::Unknown if is_provider_transport_failure(error) => {
            return Some(TurnFailure::Network);
        }
        ProviderFailureClass::Protocol
        | ProviderFailureClass::Cancelled
        | ProviderFailureClass::Blocked
        | ProviderFailureClass::Unknown => FailureReason::Unknown,
    };
    Some(TurnFailure::Provider(reason))
}

/// A lightweight header snapshot of a session transcript.
///
/// `rows` keeps the `(row id, role)` header of every stored row in transcript
/// order. Keeping the whole prefix, not just counts, proves that a completion
/// only appended rows: a compaction that rewrites even a system or user row
/// changes the prefix and leaves the completed-call count unknown.
/// `compaction_count` is the number of durable compression audit rows for the
/// session; any increase means an in-turn compaction ran and the call count is
/// no longer provable from the transcript alone.
#[derive(Debug, Clone, PartialEq, Eq)]
struct TranscriptSnapshot {
    rows: Vec<(i64, Role)>,
    compaction_count: u64,
}

/// Read the header snapshot of `session_id`'s stored transcript.
///
/// Reads row headers instead of message bodies, so a large tool result is never
/// materialized just to count it. The persisted roles are the lowercase
/// `system`, `user`, `assistant`, and `tool` names the store uses for [`Role`].
/// An unknown persisted role leaves the snapshot unreadable because it cannot
/// be proven to be anything but a completed-call row. `None` also reports a
/// transcript or compression count that could not be read, which leaves whether
/// any model call completed unknown: every caller must fail closed on it
/// instead of assuming an empty transcript.
fn transcript_snapshot(store: &StateStore, session_id: &SessionId) -> Option<TranscriptSnapshot> {
    let headers = store.transcript_row_headers(session_id).ok()?;
    let rows = headers
        .into_iter()
        .map(|(row_id, role, _)| {
            let role = match role.as_str() {
                "system" => Role::System,
                "user" => Role::User,
                "assistant" => Role::Assistant,
                "tool" => Role::Tool,
                _ => return None,
            };
            Some((row_id, role))
        })
        .collect::<Option<Vec<_>>>()?;
    let compaction_count =
        u64::try_from(store.count_session_compressions(session_id).ok()?).ok()?;
    Some(TranscriptSnapshot {
        rows,
        compaction_count,
    })
}

/// The model calls that completed during a turn which started at `before`.
///
/// A baseline or completion read that failed, a compression audit that grew,
/// or any change to the rows the baseline already held leaves the count
/// unknown. A completion must begin with the baseline rows unchanged; only
/// rows appended after that prefix may be counted. Each appended
/// [`Role::Assistant`] or [`Role::Tool`] row is one completed call. When none
/// was appended, zero is certified only for the rows a turn normally adds on
/// its way to the provider: at most one user prompt, and at most one initial
/// system prompt only when the baseline had none. Anything else is a
/// replacement or a compaction, so the count stays unknown and the turn never
/// enters the automatic re-run ladder.
fn completed_turn_calls(
    store: &StateStore,
    session_id: &SessionId,
    before: Option<&TranscriptSnapshot>,
) -> Option<u64> {
    let before = before?;
    let after = transcript_snapshot(store, session_id)?;
    if after.compaction_count != before.compaction_count || !after.rows.starts_with(&before.rows) {
        // An in-turn compaction ran, or it rewrote at least one row the
        // baseline already held: the completed-call count is not provable.
        return None;
    }
    let appended = &after.rows[before.rows.len()..];
    let completed = appended
        .iter()
        .filter(|row| matches!(row.1, Role::Assistant | Role::Tool))
        .count();
    if completed > 0 {
        return u64::try_from(completed).ok();
    }
    if appended
        .iter()
        .any(|row| !matches!(row.1, Role::User | Role::System))
    {
        return None;
    }
    let baseline_has_system = before.rows.iter().any(|row| row.1 == Role::System);
    let appended_system = appended.iter().filter(|row| row.1 == Role::System).count();
    if (baseline_has_system && appended_system > 0) || (!baseline_has_system && appended_system > 1)
    {
        return None;
    }
    let appended_user = appended.iter().filter(|row| row.1 == Role::User).count();
    (appended_user <= 1).then_some(0)
}

/// What a failed turn reports about itself for the automatic re-run ladder.
///
/// `None` leaves the turn unclassified: the failure is not a provider
/// failure, or whether a model call completed before it is unknown.
fn failed_turn_for(
    store: &StateStore,
    session_id: &SessionId,
    before: Option<&TranscriptSnapshot>,
    error: &HermesError,
) -> Option<FailedTurn> {
    let class = classify_turn_failure(error)?;
    Some(FailedTurn {
        class,
        completed_model_calls: completed_turn_calls(store, session_id, before)?,
    })
}

impl JobExecutor for AgentJobExecutor {
    fn execute(&self, job: CronJobRecord) -> JobFuture<'_> {
        let (_cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        self.execute_with_cancel(job, cancel_rx)
    }

    fn execute_with_cancel(
        &self,
        job: CronJobRecord,
        cancel_rx: tokio::sync::watch::Receiver<bool>,
    ) -> JobFuture<'_> {
        let agent = Arc::clone(&self.agent);
        let store = Arc::clone(&self.store);
        Box::pin(async move {
            let session_id = cron_run_session_id(&job.id)?;
            let session = ensure_session(
                &agent,
                &store,
                Some(session_id.as_str()),
                Some(&job.name),
                "cron",
                false,
            )?;
            // A scheduled run owns a fresh session, so the transcript normally
            // holds nothing but its system prompt when the turn starts. A
            // baseline that cannot be read stays unknown rather than empty,
            // because an assumed empty baseline would certify a later failure
            // as having completed no model call.
            let before = transcript_snapshot(&store, &session.id);
            // `CronJobRecord` carries no stored skill references, so keep the
            // strict prompt preparation rule on this execution path.
            let prompt =
                render_stored_cron_job_prompt(&[], &job.prompt, false).map_err(|error| {
                    HermesError::Validation(format!("cron job prompt refused: {error}"))
                })?;
            let outcome = agent.run_turn(&session.id, &prompt, cancel_rx).await;
            Ok(match outcome {
                Ok(outcome) => JobDispatchResult {
                    ok: true,
                    summary: outcome.final_response,
                    failure: None,
                },
                Err(error) => JobDispatchResult {
                    ok: false,
                    summary: error.to_string(),
                    failure: failed_turn_for(&store, &session.id, before.as_ref(), &error),
                },
            })
        })
    }
}

/// Ensure event text and approval enums remain available to runtime adapters.
pub(crate) fn status_event(level: &str, message: &str) -> AgentEvent {
    AgentEvent::Status {
        level: level.to_owned(),
        message: message.to_owned(),
    }
}

/// Apply explicitly configured process integrations without mutating process env.
pub(crate) fn apply_runtime_overrides(
    config: &mut HermesConfig,
    secrets: &mut SecretScope,
) -> HermesResult<()> {
    if let Some(raw) = secrets
        .get("HERMES_MCP_SERVERS_JSON")
        .map(|raw| raw.trim().to_owned())
        .filter(|raw| !raw.is_empty())
    {
        merge_mcp_servers_json_with_oauth(config, secrets, &raw)?;
    }
    config.validate()
}

/// Merge declarative MCP entries from `HERMES_MCP_SERVERS_JSON`, accepting the
/// same name-keyed object as `config.yaml` or an array with explicit `name` keys.
#[cfg(test)]
pub(crate) fn merge_mcp_servers_json(config: &mut HermesConfig, raw: &str) -> HermesResult<()> {
    merge_mcp_servers_json_entries(config, None, raw)
}

/// Merge MCP entries and persist each validated CIMD `client_id` URL into the
/// profile secret scope so registration can attach it without widening core config.
pub(crate) fn merge_mcp_servers_json_with_oauth(
    config: &mut HermesConfig,
    secrets: &mut SecretScope,
    raw: &str,
) -> HermesResult<()> {
    merge_mcp_servers_json_entries(config, Some(secrets), raw)
}

fn merge_mcp_servers_json_entries(
    config: &mut HermesConfig,
    secrets: Option<&mut SecretScope>,
    raw: &str,
) -> HermesResult<()> {
    let empty_secrets = SecretScope::in_memory();
    let redaction_secrets = secrets.as_deref().unwrap_or(&empty_secrets);
    let document: serde_json::Value = serde_json::from_str(raw).map_err(|error| {
        let detail = sanitize_mcp_diagnostic(&error.to_string(), redaction_secrets);
        HermesError::Validation(format!("invalid HERMES_MCP_SERVERS_JSON: {detail}"))
    })?;
    let mut entries = Vec::new();
    match document {
        serde_json::Value::Object(servers) => {
            for (name, value) in servers {
                entries.push((name, value));
            }
        }
        serde_json::Value::Array(servers) => {
            for value in servers {
                let serde_json::Value::Object(mut fields) = value else {
                    return Err(HermesError::Validation(
                        "every HERMES_MCP_SERVERS_JSON array entry must be an object".to_owned(),
                    ));
                };
                let name = fields
                    .remove("name")
                    .and_then(|name| name.as_str().map(str::to_owned))
                    .filter(|name| !name.trim().is_empty())
                    .ok_or_else(|| {
                        HermesError::Validation(
                            "every HERMES_MCP_SERVERS_JSON array entry requires a nonempty string name"
                                .to_owned(),
                        )
                    })?;
                entries.push((name, serde_json::Value::Object(fields)));
            }
        }
        _ => {
            return Err(HermesError::Validation(
                "HERMES_MCP_SERVERS_JSON must be an object or an array".to_owned(),
            ));
        }
    }
    let mut merged = config.mcp_servers.clone();
    let mut oauth_cimd = std::collections::BTreeMap::new();
    for (name, value) in entries {
        let (server, cimd) = parse_mcp_server(&name, value, redaction_secrets)?;
        oauth_cimd.insert(name.clone(), cimd);
        merged.insert(name, server);
    }
    let mut candidate = config.clone();
    candidate.mcp_servers = merged;
    candidate
        .validate()
        .map_err(|error| redact_mcp_validation_error(error, redaction_secrets))?;
    config.mcp_servers = candidate.mcp_servers;
    if let Some(secrets) = secrets {
        clear_mcp_oauth_cimd_settings(secrets, oauth_cimd.keys());
        for (name, cimd) in oauth_cimd {
            if let Some(cimd) = cimd {
                secrets.set(&mcp_oauth_cimd_secret_key(&name), cimd)?;
            }
        }
    }
    Ok(())
}

fn redact_mcp_validation_error(error: HermesError, secrets: &SecretScope) -> HermesError {
    match error {
        HermesError::Validation(message) => {
            HermesError::Validation(sanitize_mcp_diagnostic(&message, secrets))
        }
        HermesError::Config(message) => {
            HermesError::Config(sanitize_mcp_diagnostic(&message, secrets))
        }
        HermesError::Serialization(message) => {
            HermesError::Serialization(sanitize_mcp_diagnostic(&message, secrets))
        }
        other => other,
    }
}

fn parse_mcp_server(
    server_name: &str,
    value: serde_json::Value,
    secrets: &SecretScope,
) -> HermesResult<(hermes_core::McpServerConfig, Option<String>)> {
    parse_mcp_server_inner(server_name, value)
        .map_err(|error| redact_mcp_validation_error(error, secrets))
}

fn parse_mcp_server_inner(
    server_name: &str,
    mut value: serde_json::Value,
) -> HermesResult<(hermes_core::McpServerConfig, Option<String>)> {
    let allowed = [
        "transport",
        "command",
        "args",
        "url",
        "bearer_token_env",
        "env",
        "headers",
        "auth",
        "description",
        "pinned_tool_hashes",
        "require_pinned_tools",
        "allowed_tools",
        "tools",
        "trust",
        "tool_costs",
        "spend_limit",
        "cost_unit",
        "enabled",
        "allow_private",
        "oauth",
    ];
    let mut oauth_cimd = None;
    if let Some(fields) = value.as_object_mut() {
        if fields.contains_key("type") && fields.contains_key("transport") {
            return Err(HermesError::Validation(
                "MCP server must not specify both 'type' and 'transport'".to_owned(),
            ));
        }
        if let Some(transport) = fields.remove("type") {
            fields.insert("transport".to_owned(), transport);
        }
        if let Some(unknown) = fields.keys().find(|key| !allowed.contains(&key.as_str())) {
            return Err(HermesError::Validation(format!(
                "unknown MCP server field '{unknown}'"
            )));
        }
        if let Some(oauth) = fields.remove("oauth") {
            oauth_cimd = parse_mcp_oauth_cimd_url(server_name, &oauth)?;
        }
    }
    let server: hermes_core::McpServerConfig = serde_json::from_value(value).map_err(|error| {
        HermesError::Validation(format!("invalid MCP server definition: {error}"))
    })?;
    if let Some(key) = server.bearer_token_env.as_deref() {
        let is_stdio = server.transport.trim().eq_ignore_ascii_case("stdio");
        if !hermes_core::config::is_valid_mcp_bearer_token_env(key, is_stdio) {
            return Err(HermesError::Validation(format!(
                "MCP server '{server_name}' has an invalid or unsafe bearer_token_env"
            )));
        }
    }
    if oauth_cimd.is_some()
        && !matches!(
            server.transport.trim().to_ascii_lowercase().as_str(),
            "http" | "https" | "sse"
        )
    {
        return Err(HermesError::Validation(format!(
            "MCP server '{server_name}' oauth is supported only for HTTP transports"
        )));
    }
    Ok((server, oauth_cimd))
}

/// Return the canonical environment key name for a provider credential.
pub(crate) fn provider_secret_name(provider: &str) -> &'static str {
    match provider.trim().to_ascii_lowercase().as_str() {
        "anthropic" => "ANTHROPIC_API_KEY",
        "openrouter" => "OPENROUTER_API_KEY",
        "nous" => "NOUS_API_KEY",
        "local" => "LOCAL_API_KEY",
        "compatible" => "COMPATIBLE_API_KEY",
        other => hermes_providers::find_provider_preset(other)
            .map_or("OPENAI_API_KEY", |preset| preset.api_key_env),
    }
}

/// Return the explicit theme selected for an invocation or its configured default.
pub(crate) fn selected_theme(cli: &Cli, config: &HermesConfig) -> ThemeName {
    cli.theme.unwrap_or(config.display.theme)
}

fn validate_session_id(id: &str) -> HermesResult<()> {
    if id.is_empty()
        || id.len() > 128
        || !id.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')
        })
    {
        return Err(HermesError::Validation(
            "invalid session ID; expected 1..=128 ASCII letters, digits, '-', '_', or '.'"
                .to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::ffi::OsString;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use hermes_browser::{CdpTransport, DesktopBackend, MouseButton};
    use hermes_core::{
        ApprovalMode, HermesConfig, HermesError, HermesHome, HermesResult, Message, Role,
        SecretScope, SessionId, SessionMetadata, ThemeName, TokenUsage, ToolCall, ToolsetsConfig,
    };
    use hermes_cron::JobExecutor;
    use hermes_providers::types::{ChatRequest, ChatResponse, ChunkSender, LlmProvider};
    use hermes_storage::{CronJobRecord, StateStore};
    use hermes_terminal::LocalTerminal;
    use hermes_tui::AppState;
    use tempfile::tempdir;

    use super::{
        AIAgent, AgentConfig, AgentJobExecutor, BackgroundProcessRegistry, DenyAllApprovalHandler,
        SkillManager, ToolRegistry,
    };

    /// Child-process marker proving the ambient-CIMD regression branch ran.
    const AMBIENT_CIMD_TEST_MARKER: &str = "HERMES_APP_SEC_TEST_AMBIENT_CIMD_CHILD";

    fn test_tui_state() -> AppState {
        AppState::new(
            "default",
            "test-provider",
            "test-model",
            ThemeName::Dark,
            true,
            SessionId("test-session".to_owned()),
        )
    }

    fn test_session_metadata(id: &str) -> SessionMetadata {
        let now = time::OffsetDateTime::now_utc();
        SessionMetadata {
            id: SessionId(id.to_owned()),
            title: format!("Session {id}"),
            platform: "cli".to_owned(),
            provider: "test-provider".to_owned(),
            model: "test-model".to_owned(),
            cwd: "/workspace".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
            turn_started_at: None,
        }
    }

    fn reply_rows(snapshot: &super::TranscriptSnapshot) -> usize {
        snapshot
            .rows
            .iter()
            .filter(|row| matches!(row.1, Role::Assistant | Role::Tool))
            .count()
    }

    fn write_test_web_dist(path: &std::path::Path) {
        std::fs::create_dir_all(path).unwrap();
        std::fs::write(path.join("index.html"), "<html></html>").unwrap();
    }

    fn startup_environment(
        config: HermesConfig,
        secrets: SecretScope,
    ) -> (tempfile::TempDir, super::Environment) {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let environment = super::Environment {
            home,
            config,
            secrets: Arc::new(secrets),
        };
        (directory, environment)
    }

    fn startup_cli(args: &[&str]) -> crate::Cli {
        use clap::Parser;
        crate::Cli::try_parse_from(args).unwrap()
    }

    #[test]
    fn effective_config_keeps_a_config_pinned_hf_prefix() {
        let mut config = HermesConfig {
            model: "hf:zai-org/GLM-5.3-Flash".to_owned(),
            provider: "custom:synthetic".to_owned(),
            ..HermesConfig::default()
        };
        config.upstream.insert(
            "providers".to_owned(),
            serde_json::json!({"synthetic": {"base_url": "https://api.synthetic.new/openai/v1"}}),
        );
        let (_directory, environment) = startup_environment(config, SecretScope::in_memory());
        let cli = startup_cli(&["hermes"]);
        let effective = environment.effective_config(&cli).unwrap();
        assert_eq!(effective.model, "hf:zai-org/GLM-5.3-Flash");
        assert_eq!(effective.provider, "custom:synthetic");
    }

    #[test]
    fn effective_config_explicit_model_keeps_prefix_switch() {
        let config = HermesConfig {
            model: "hf:zai-org/GLM-5.3-Flash".to_owned(),
            provider: "custom:synthetic".to_owned(),
            ..HermesConfig::default()
        };
        let (_directory, environment) = startup_environment(config, SecretScope::in_memory());
        let cli = startup_cli(&["hermes", "--model", "hf:zai-org/GLM-5.3-Flash"]);
        let effective = environment.effective_config(&cli).unwrap();
        // An explicit -m passes an empty pin, so the prefix keeps its quick-switch
        // meaning and routes to the vendor it names (#125578).
        assert_eq!(effective.model, "zai-org/GLM-5.3-Flash");
        assert_eq!(effective.provider, "huggingface");
    }

    #[test]
    fn effective_config_ignores_ambient_inference_provider() {
        let config = HermesConfig {
            model: "openai-api:gpt-4o".to_owned(),
            provider: String::new(),
            base_url: Some("https://openrouter.ai/api/v1".to_owned()),
            ..HermesConfig::default()
        };
        let mut secrets = SecretScope::in_memory();
        // A stale ambient provider is never a startup pin: only the config-sourced
        // provider pins, matching the runtime's config-before-env order.
        secrets
            .set("HERMES_INFERENCE_PROVIDER", "huggingface")
            .unwrap();
        let (_directory, environment) = startup_environment(config, secrets);
        let cli = startup_cli(&["hermes"]);
        let effective = environment.effective_config(&cli).unwrap();
        assert_eq!(effective.model, "gpt-4o");
        assert_eq!(effective.provider, "openai-api");
    }

    #[test]
    fn effective_config_explicit_provider_wins_over_route_resolution() {
        let config = HermesConfig {
            model: "hf:zai-org/GLM-5.3-Flash".to_owned(),
            provider: "custom:synthetic".to_owned(),
            ..HermesConfig::default()
        };
        let (_directory, environment) = startup_environment(config, SecretScope::in_memory());
        let cli = startup_cli(&["hermes", "--provider", "anthropic"]);
        let effective = environment.effective_config(&cli).unwrap();
        assert_eq!(effective.model, "hf:zai-org/GLM-5.3-Flash");
        assert_eq!(effective.provider, "anthropic");
    }

    #[test]
    fn effective_config_moa_default_keeps_moa_under_a_provider_pin() {
        let config = HermesConfig {
            model: "moa:default".to_owned(),
            provider: "openrouter".to_owned(),
            ..HermesConfig::default()
        };
        let (_directory, environment) = startup_environment(config, SecretScope::in_memory());
        let cli = startup_cli(&["hermes"]);
        let effective = environment.effective_config(&cli).unwrap();
        // moa:<preset> is routing syntax, never a vendor prefix.
        assert_eq!(effective.model, "default");
        assert_eq!(effective.provider, "moa");
    }

    #[test]
    fn effective_config_bare_custom_pin_holds_with_custom_base_url() {
        let config = HermesConfig {
            model: "deepseek:deepseek-chat".to_owned(),
            provider: "custom".to_owned(),
            ..HermesConfig::default()
        };
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("CUSTOM_BASE_URL", "http://127.0.0.1:9/v1")
            .unwrap();
        let (_directory, environment) = startup_environment(config, secrets);
        let cli = startup_cli(&["hermes"]);
        let effective = environment.effective_config(&cli).unwrap();
        assert_eq!(effective.model, "deepseek:deepseek-chat");
        assert_eq!(effective.provider, "custom");
    }

    #[test]
    fn effective_config_bare_custom_pin_without_endpoint_falls_back_to_prefix() {
        let config = HermesConfig {
            model: "deepseek:deepseek-chat".to_owned(),
            provider: "custom".to_owned(),
            ..HermesConfig::default()
        };
        let (_directory, environment) = startup_environment(config, SecretScope::in_memory());
        let cli = startup_cli(&["hermes"]);
        let effective = environment.effective_config(&cli).unwrap();
        assert_eq!(effective.model, "deepseek-chat");
        assert_eq!(effective.provider, "deepseek");
    }

    #[test]
    fn cron_config_downgrades_yolo_without_mutating_the_interactive_config() {
        let mut interactive = HermesConfig::default();
        interactive.approval.mode = ApprovalMode::Yolo;

        let cron = super::Environment::cron_config(&interactive);

        assert_eq!(cron.approval.mode, ApprovalMode::Ask);
        assert_eq!(interactive.approval.mode, ApprovalMode::Yolo);

        for mode in [ApprovalMode::Ask, ApprovalMode::Safe, ApprovalMode::Smart] {
            interactive.approval.mode = mode;
            assert_eq!(
                super::Environment::cron_config(&interactive).approval.mode,
                mode,
                "non-Yolo cron modes must pass through unchanged"
            );
        }
    }

    #[test]
    fn provider_router_honors_explicit_allow_private_urls_and_blocks_metadata() {
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("COMPATIBLE_API_KEY", "fixture-internal-router-key")
            .unwrap();

        // Explicit opt-in plus an exact normalized allowlist match admits internal
        // HTTPS routers for the compatible provider.
        for (private_url, listed_host) in [
            ("https://10.0.0.5:443/v1", "10.0.0.5"),
            (
                "https://router.internal.local:443/v1",
                " Router.Internal.Local. ",
            ),
        ] {
            let yaml = format!(
                "provider: compatible\nmodel: internal-model\nbase_url: {private_url}\nsecurity:\n  allow_private_urls: true\n  allowed_private_provider_hosts:\n    - \"{listed_host}\"\n"
            );
            let enabled: HermesConfig = serde_yaml_ng::from_str(&yaml).unwrap();
            assert!(enabled.security.allow_private_urls);
            enabled.validate().unwrap();
            assert!(
                super::provider_router_from_config(&enabled, &secrets).is_ok(),
                "{private_url} must be allowed when allow_private_urls and the host allowlist both allow it"
            );

            // An empty allowlist denies the same private endpoint.
            let mut empty_allowlist = enabled.clone();
            empty_allowlist
                .security
                .allowed_private_provider_hosts
                .clear();
            let Err(error) = super::provider_router_from_config(&empty_allowlist, &secrets) else {
                panic!("{private_url} must fail closed with an empty allowlist");
            };
            assert!(
                matches!(error, HermesError::Security(_)),
                "{private_url}: expected Security error, got {error}"
            );

            // An unlisted private host is denied even when another host is listed.
            let mut unlisted = enabled.clone();
            unlisted.security.allowed_private_provider_hosts = vec!["192.168.10.10".to_owned()];
            let Err(error) = super::provider_router_from_config(&unlisted, &secrets) else {
                panic!("{private_url} must fail closed when its host is not allowlisted");
            };
            assert!(
                matches!(error, HermesError::Security(_)),
                "{private_url}: expected Security error, got {error}"
            );

            // Disabling allow_private_urls denies even a listed private host.
            let mut disabled = enabled.clone();
            disabled.security.allow_private_urls = false;
            let Err(error) = super::provider_router_from_config(&disabled, &secrets) else {
                panic!("{private_url} must fail closed when allow_private_urls is false");
            };
            assert!(
                matches!(error, HermesError::Security(_)),
                "{private_url}: expected Security error, got {error}"
            );
        }

        // Cloud metadata and link-local endpoints remain unconditionally blocked.
        for metadata_url in [
            "http://169.254.169.254/latest/meta-data",
            "https://169.254.169.254/",
            "https://100.100.100.200/",
            "https://[fd00:ec2::254]/",
        ] {
            let yaml = format!(
                "provider: compatible\nmodel: internal-model\nbase_url: {metadata_url}\nsecurity:\n  allow_private_urls: true\n"
            );
            let config: HermesConfig = serde_yaml_ng::from_str(&yaml).unwrap();
            assert!(config.security.allow_private_urls);
            config.validate().unwrap();
            let Err(error) = super::provider_router_from_config(&config, &secrets) else {
                panic!("{metadata_url} must stay blocked when allow_private_urls is true");
            };
            assert!(
                matches!(error, HermesError::Security(_)),
                "{metadata_url}: expected Security error, got {error}"
            );
        }

        // Listing a metadata address in the allowlist fails closed and never
        // admits the endpoint.
        let listed_metadata = HermesConfig {
            provider: "compatible".to_owned(),
            model: "internal-model".to_owned(),
            base_url: Some("https://169.254.169.254/v1".to_owned()),
            security: hermes_core::SecurityConfig {
                allow_private_urls: true,
                allowed_private_provider_hosts: vec!["169.254.169.254".to_owned()],
                ..hermes_core::SecurityConfig::default()
            },
            ..HermesConfig::default()
        };
        let error = listed_metadata.validate().unwrap_err();
        assert!(
            matches!(error, HermesError::Security(_)),
            "expected Security error, got {error}"
        );
        let Err(error) = super::provider_router_from_config(&listed_metadata, &secrets) else {
            panic!("listed metadata host must remain unconditionally blocked");
        };
        assert!(
            matches!(error, HermesError::Security(_)),
            "expected Security error, got {error}"
        );
    }

    #[test]
    fn whitespace_only_mcp_token_environment_name_is_absent() {
        let mut server = hermes_core::McpServerConfig {
            transport: "http".to_owned(),
            bearer_token_env: Some(" \t\r\n ".to_owned()),
            ..hermes_core::McpServerConfig::default()
        };
        assert_eq!(super::mcp_token_env("server", &server), None);

        server.bearer_token_env = Some(" HERMES_MCP_TOKEN ".to_owned());
        assert_eq!(
            super::mcp_token_env("server", &server),
            Some("HERMES_MCP_TOKEN".to_owned())
        );

        server.transport = "stdio".to_owned();
        assert_eq!(super::mcp_token_env("server", &server), None);
    }

    #[tokio::test]
    async fn mcp_profile_auth_recovery_reloads_rotated_bearer_token() {
        let directory = tempdir().unwrap();
        let env_path = directory.path().join("profile.env");
        std::fs::write(&env_path, "HERMES_MCP_TOKEN=stale-synthetic-token\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            std::fs::set_permissions(&env_path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        let recovery = super::McpProfileAuthRecovery {
            credentials: super::McpCredentialSource {
                env_path: env_path.clone(),
                fallback_process_env: false,
                profile: "default".to_owned(),
            },
            token_env: Some("HERMES_MCP_TOKEN".to_owned()),
            oauth: None,
            server_name: "notes".to_owned(),
            server_url: None,
        };
        let first = super::McpAuthRecovery::refresh_bearer_token(&recovery)
            .await
            .unwrap();
        assert_eq!(first.as_deref(), Some("stale-synthetic-token"));

        std::fs::write(&env_path, "HERMES_MCP_TOKEN=refreshed-synthetic-token\n").unwrap();
        let refreshed = super::McpAuthRecovery::refresh_bearer_token(&recovery)
            .await
            .unwrap();
        assert_eq!(refreshed.as_deref(), Some("refreshed-synthetic-token"));
    }

    #[tokio::test]
    async fn proactive_oauth_rejection_preserves_the_grant_while_reactive_rejection_clears_it() {
        use axum::routing::post;
        use hermes_tools::{McpOAuthRefreshAttempt, OAuthRefreshOutcome, OAuthRefreshState};
        use tokio::net::TcpListener;

        async fn reject_invalid_grant() -> impl axum::response::IntoResponse {
            (
                axum::http::StatusCode::BAD_REQUEST,
                axum::Json(serde_json::json!({"error": "invalid_grant"})),
            )
        }

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let app = axum::Router::new().route("/token", post(reject_invalid_grant));
            let _ = axum::serve(listener, app).await;
        });

        let directory = tempdir().unwrap();
        let env_path = directory.path().join("profile.env");
        let provider = "mcp-docs";
        SecretScope::mutate_locked(&env_path, false, |scope| {
            hermes_ecosystem::oauth::persist_tokens(
                provider,
                &hermes_ecosystem::oauth::OAuthTokenSet {
                    access_token: zeroize::Zeroizing::new("access-old".to_owned()),
                    refresh_token: Some(zeroize::Zeroizing::new("refresh-old".to_owned())),
                    token_type: "Bearer".to_owned(),
                    scope: None,
                    expires_at: None,
                },
                scope,
            )?;
            Ok((true, ()))
        })
        .unwrap();

        let state = Arc::new(OAuthRefreshState::new());
        state.install_grant("access-old", "refresh-old");
        let attempt = state
            .begin_refresh(std::time::Instant::now())
            .expect("a fresh grant may refresh");
        let recovery = super::McpProfileAuthRecovery {
            credentials: super::McpCredentialSource {
                env_path: env_path.clone(),
                fallback_process_env: false,
                profile: "default".to_owned(),
            },
            token_env: None,
            oauth: Some(super::McpProfileOAuth {
                provider: provider.to_owned(),
                token_endpoint: format!("http://{address}/token"),
                client_id: "hermes-test".to_owned(),
                allow_private: true,
                scope: None,
                state: Arc::clone(&state),
            }),
            server_name: "docs".to_owned(),
            server_url: None,
        };

        let proactive = McpOAuthRefreshAttempt::proactive(&attempt);
        let outcome =
            super::McpAuthRecovery::refresh_oauth_grant_attempt(&recovery, &proactive).await;
        assert!(matches!(outcome, OAuthRefreshOutcome::Rejected));
        let stored = SecretScope::load(&env_path, false).unwrap();
        let preserved = hermes_ecosystem::oauth::load_tokens(provider, &stored)
            .unwrap()
            .expect("a proactive rejection must preserve the persisted grant");
        assert_eq!(preserved.access_token.as_str(), "access-old");
        assert_eq!(
            preserved.refresh_token.as_ref().map(|token| token.as_str()),
            Some("refresh-old")
        );

        let reactive = McpOAuthRefreshAttempt::reactive(&attempt);
        let outcome =
            super::McpAuthRecovery::refresh_oauth_grant_attempt(&recovery, &reactive).await;
        assert!(matches!(outcome, OAuthRefreshOutcome::Rejected));
        let stored = SecretScope::load(&env_path, false).unwrap();
        assert!(
            hermes_ecosystem::oauth::load_tokens(provider, &stored)
                .unwrap()
                .is_none(),
            "a reactive rejection must still clear the persisted grant"
        );

        server.abort();
    }

    #[test]
    fn mcp_metadata_outage_reports_a_declined_saved_document() {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        let server_url = Some("https://mcp.example.invalid/v1");
        let store = hermes_tools::OAuthSignInStore::new(home.root(), "notes", server_url);
        let metadata = hermes_tools::AuthorizationServerMetadata {
            issuer: "https://auth.example.invalid".to_owned(),
            ..hermes_tools::AuthorizationServerMetadata::default()
        };
        // A document the bound server did not serve is declined: it names
        // another server and was read from a third origin.
        store
            .save_metadata(
                &metadata,
                Some("https://auth.example.invalid/mcp"),
                true,
                Some("https://other.example.invalid"),
            )
            .unwrap();
        let credentials = super::McpCredentialSource {
            env_path: home.env_file(),
            fallback_process_env: false,
            profile: "default".to_owned(),
        };
        let outage = super::mcp_metadata_outage("notes", server_url, &credentials)
            .expect("a declined document must be reported");
        assert!(outage.contains("temporarily unavailable"), "{outage}");
        assert!(outage.contains("mcp login notes"), "{outage}");
        // The document is bound to its server URL: another URL sees no outage.
        assert!(
            super::mcp_metadata_outage(
                "notes",
                Some("https://elsewhere.example.invalid/v1"),
                &credentials
            )
            .is_none()
        );
        let recovery = super::McpProfileAuthRecovery {
            credentials,
            token_env: None,
            oauth: None,
            server_name: "notes".to_owned(),
            server_url: server_url.map(str::to_owned),
        };
        assert!(super::McpAuthRecovery::metadata_outage(&recovery).is_some());
        // A successful refresh clears the declined document, ending the outage.
        store.clear_declined_metadata().unwrap();
        assert!(super::McpAuthRecovery::metadata_outage(&recovery).is_none());
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn production_oauth_assembly_enters_cooldown_and_preserves_grant() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::{Duration, Instant};

        use axum::extract::State;
        use axum::http::header::{AUTHORIZATION, RETRY_AFTER};
        use axum::http::{HeaderMap, HeaderValue, StatusCode};
        use axum::response::{IntoResponse, Response};
        use axum::routing::post;
        use axum::{Json, Router};
        use hermes_tools::{McpClient as _, OAuthRefreshStatus};
        use serde_json::json;
        use tokio::net::TcpListener;

        #[derive(Clone)]
        struct MockState {
            token_calls: Arc<AtomicUsize>,
            authorizations: Arc<Mutex<Vec<String>>>,
        }

        async fn token_handler(State(mock): State<MockState>) -> Response {
            if mock.token_calls.fetch_add(1, Ordering::SeqCst) == 0 {
                let mut response = StatusCode::SERVICE_UNAVAILABLE.into_response();
                response
                    .headers_mut()
                    .insert(RETRY_AFTER, HeaderValue::from_static("120"));
                response
            } else {
                Json(json!({
                    "access_token": "access-new",
                    "refresh_token": "refresh-new",
                    "token_type": "Bearer",
                    "expires_in": 3600
                }))
                .into_response()
            }
        }

        async fn mcp_handler(
            State(mock): State<MockState>,
            headers: HeaderMap,
            Json(request): Json<serde_json::Value>,
        ) -> Response {
            let id = request["id"].clone();
            match request["method"].as_str() {
                Some("initialize") => Json(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {"protocolVersion": hermes_tools::mcp::MCP_PROTOCOL_VERSION}
                }))
                .into_response(),
                Some("notifications/initialized") => StatusCode::ACCEPTED.into_response(),
                Some("tools/list") => {
                    let authorization = headers
                        .get(AUTHORIZATION)
                        .and_then(|value| value.to_str().ok())
                        .unwrap_or_default()
                        .to_owned();
                    mock.authorizations
                        .lock()
                        .expect("authorization list")
                        .push(authorization.clone());
                    if authorization == "Bearer access-new" {
                        Json(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "tools": [{
                                    "name": "oauth_tool",
                                    "description": "production oauth tool",
                                    "inputSchema": {"type": "object", "properties": {}}
                                }]
                            }
                        }))
                        .into_response()
                    } else {
                        StatusCode::UNAUTHORIZED.into_response()
                    }
                }
                _ => StatusCode::BAD_REQUEST.into_response(),
            }
        }

        let mock = MockState {
            token_calls: Arc::new(AtomicUsize::new(0)),
            authorizations: Arc::new(Mutex::new(Vec::new())),
        };
        let app = Router::new()
            .route("/token", post(token_handler))
            .route("/mcp", post(mcp_handler))
            .with_state(mock.clone());
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let address = listener.local_addr().expect("local address");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let directory = tempdir().unwrap();
        let env_path = directory.path().join("profile.env");
        let provider = "mcp-docs";
        let token_endpoint_key = super::mcp_oauth_token_endpoint_key("docs");
        let client_id_key = super::mcp_oauth_client_id_key("docs");
        SecretScope::mutate_locked(&env_path, false, |scope| {
            hermes_ecosystem::oauth::persist_tokens(
                provider,
                &hermes_ecosystem::oauth::OAuthTokenSet {
                    access_token: zeroize::Zeroizing::new("access-old".to_owned()),
                    refresh_token: Some(zeroize::Zeroizing::new("refresh-old".to_owned())),
                    token_type: "Bearer".to_owned(),
                    scope: None,
                    expires_at: None,
                },
                scope,
            )?;
            scope.set(&token_endpoint_key, format!("http://{address}/token"))?;
            scope.set(&client_id_key, "hermes-test")?;
            Ok((true, ()))
        })
        .unwrap();
        let secrets = SecretScope::load(&env_path, false).unwrap();
        let credentials = super::McpCredentialSource {
            env_path: env_path.clone(),
            fallback_process_env: false,
            profile: "default".to_owned(),
        };
        let server_config = hermes_core::McpServerConfig {
            transport: "http".to_owned(),
            url: Some(format!("http://{address}/mcp")),
            auth: Some("oauth".to_owned()),
            allow_private: true,
            ..hermes_core::McpServerConfig::default()
        };
        // The production builder installs `McpProfileAuthRecovery` together
        // with the token-bound `OAuthRefreshState` on the same transport.
        let (client, state) = super::build_mcp_http_client(
            "docs",
            &server_config,
            "http",
            &secrets,
            None,
            None,
            Arc::new(super::ToolPinStore::new()),
            None,
            Some(&credentials),
        )
        .unwrap();
        let state = state.expect("the live builder must attach OAuth refresh state");

        assert!(client.list_tools_unpinned().await.is_err());
        assert_eq!(mock.token_calls.load(Ordering::SeqCst), 1);
        let plain = |token: Option<zeroize::Zeroizing<String>>| {
            token.map(|token| token.as_str().to_owned())
        };
        assert_eq!(plain(state.access_token()).as_deref(), Some("access-old"));
        assert_eq!(plain(state.refresh_token()).as_deref(), Some("refresh-old"));
        match state
            .begin_refresh(Instant::now())
            .expect_err("503 must enter the token-bound cooldown")
        {
            OAuthRefreshStatus::Deferred { retry_after } => {
                assert!(retry_after > Duration::from_secs(60), "{retry_after:?}");
                assert!(retry_after <= Duration::from_secs(120), "{retry_after:?}");
            }
            other @ OAuthRefreshStatus::NoGrant => {
                panic!("expected deferred refresh, got {other:?}")
            }
        }

        assert!(client.list_tools_unpinned().await.is_err());
        assert_eq!(
            mock.token_calls.load(Ordering::SeqCst),
            1,
            "the cooldown must suppress a second token endpoint request"
        );

        // A new sign-in replaces the grant in both memory and profile storage.
        state.install_grant("access-swapped", "refresh-swapped");
        SecretScope::mutate_locked(&env_path, false, |scope| {
            hermes_ecosystem::oauth::persist_tokens(
                provider,
                &hermes_ecosystem::oauth::OAuthTokenSet {
                    access_token: zeroize::Zeroizing::new("access-swapped".to_owned()),
                    refresh_token: Some(zeroize::Zeroizing::new("refresh-swapped".to_owned())),
                    token_type: "Bearer".to_owned(),
                    scope: None,
                    expires_at: None,
                },
                scope,
            )?;
            Ok((true, ()))
        })
        .unwrap();
        let tools = tokio::time::timeout(Duration::from_secs(2), client.list_tools_unpinned())
            .await
            .expect("the recovered listing must be bounded")
            .expect("the newer grant must refresh and recover");
        assert_eq!(tools[0].name, "oauth_tool");
        assert_eq!(mock.token_calls.load(Ordering::SeqCst), 2);
        assert_eq!(plain(state.access_token()).as_deref(), Some("access-new"));
        assert_eq!(plain(state.refresh_token()).as_deref(), Some("refresh-new"));
        assert_eq!(
            mock.authorizations
                .lock()
                .expect("authorization list")
                .last()
                .map(String::as_str),
            Some("Bearer access-new")
        );

        let reloaded = SecretScope::load(&env_path, false).unwrap();
        let stored = hermes_ecosystem::oauth::load_tokens(provider, &reloaded)
            .unwrap()
            .expect("the refreshed grant must be persisted");
        assert_eq!(stored.access_token.as_str(), "access-new");
        assert_eq!(
            stored.refresh_token.as_ref().map(|token| token.as_str()),
            Some("refresh-new")
        );
        server.abort();
    }

    #[tokio::test]
    async fn connector_read_transport_applies_connector_target_launch_guard() {
        let server = hermes_core::McpServerConfig {
            transport: "stdio".to_owned(),
            command: Some("mcp-remote".to_owned()),
            args: vec!["https://mcp.example.invalid/mcp".to_owned()],
            ..hermes_core::McpServerConfig::default()
        };
        let client = super::build_mcp_transport_client_for_read(
            "guarded",
            &server,
            &SecretScope::in_memory(),
        )
        .unwrap();
        let error = client.list_tools().await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let rendered = error.to_string();
        assert!(
            rendered.contains("Do not wrap remote MCP servers"),
            "{rendered}"
        );
        assert!(!rendered.contains("cannot start"), "{rendered}");
    }

    #[test]
    fn mcp_ingestion_rejects_unsafe_credentials_and_transport_conflicts() {
        let mut server = hermes_core::McpServerConfig {
            transport: "https".to_owned(),
            url: Some("https://mcp.example.invalid/mcp".to_owned()),
            ..hermes_core::McpServerConfig::default()
        };
        for rejected in [
            "OPENAI_API_KEY",
            "AWS_SECRET_ACCESS_KEY",
            "HERMES_MCP_SERVERS_JSON",
            "HERMES_GATEWAY_TOKEN",
            "MCP_TOKÉN",
        ] {
            server.bearer_token_env = Some(rejected.to_owned());
            assert_eq!(super::mcp_token_env("server", &server), None);
            assert!(
                super::build_mcp_transport_client(
                    "server",
                    &server,
                    "https",
                    &SecretScope::in_memory(),
                    false,
                )
                .is_none()
            );

            let raw = serde_json::json!({
                "server": {
                    "transport": "https",
                    "url": "https://mcp.example.invalid/mcp",
                    "bearer_token_env": rejected
                }
            })
            .to_string();
            let mut config = HermesConfig::default();
            assert!(super::merge_mcp_servers_json(&mut config, &raw).is_err());
            assert_eq!(config.mcp_servers.len(), 0);
        }
        server.transport = "stdio".to_owned();
        server.command = Some("/bin/echo".to_owned());
        server.bearer_token_env = Some("HERMES_MCP_TOKEN".to_owned());
        assert_eq!(super::mcp_token_env("server", &server), None);

        let mut config = HermesConfig::default();
        let error = super::merge_mcp_servers_json(
            &mut config,
            r#"{"server":{"type":"http","transport":"https","url":"https://mcp.example.invalid/mcp"}}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("both 'type' and 'transport'"), "{error}");
        assert_eq!(config.mcp_servers.len(), 0);
    }

    #[test]
    fn mcp_parse_errors_redact_profile_secrets_and_log_controls() {
        let scoped_secret = concat!("mcp-json-", "fixture-secret");
        let field_name = format!("{scoped_secret}\n\u{202e}");
        let mut secrets = SecretScope::in_memory();
        secrets.set("MCP_APP_FIXTURE_TOKEN", scoped_secret).unwrap();
        let mut fields = serde_json::Map::new();
        fields.insert(
            "transport".to_owned(),
            serde_json::Value::String("http".to_owned()),
        );
        fields.insert(
            "url".to_owned(),
            serde_json::Value::String("https://mcp.example.invalid/mcp".to_owned()),
        );
        fields.insert(field_name, serde_json::Value::Bool(true));
        let raw = serde_json::json!({"server": fields}).to_string();
        let mut config = HermesConfig::default();

        let error = super::merge_mcp_servers_json_with_oauth(&mut config, &mut secrets, &raw)
            .unwrap_err()
            .to_string();
        assert!(!error.contains(scoped_secret), "{error}");
        assert!(error.contains("[REDACTED]"), "{error}");
        assert!(!error.chars().any(char::is_control), "{error:?}");
        assert!(!error.chars().any(super::is_bidi_control), "{error:?}");
        assert_eq!(config.mcp_servers.len(), 0);
    }

    #[test]
    fn duplicate_mcp_entries_clear_cimd_without_wiping_untouched_servers() {
        let client_id = "https://first.example.com/oauth/client-metadata.json";
        let untouched_id = "https://untouched.example.com/oauth/client-metadata.json";
        let duplicate_key = super::mcp_oauth_cimd_secret_key("duplicate");
        let untouched_key = super::mcp_oauth_cimd_secret_key("yaml-only");
        let mut config = HermesConfig::default();
        let mut secrets = SecretScope::in_memory();
        secrets.set(&untouched_key, untouched_id).unwrap();

        let omitted = serde_json::json!([
            {
                "name": "duplicate",
                "transport": "http",
                "url": "https://mcp.example.invalid/mcp",
                "oauth": {"client_metadata_url": client_id}
            },
            {
                "name": "duplicate",
                "transport": "http",
                "url": "https://mcp.example.invalid/final"
            }
        ])
        .to_string();
        super::merge_mcp_servers_json_with_oauth(&mut config, &mut secrets, &omitted).unwrap();
        assert!(secrets.get(&duplicate_key).is_none());
        assert_eq!(
            secrets.get(&untouched_key).map(|value| value.to_string()),
            Some(untouched_id.to_owned())
        );

        let switched = serde_json::json!([
            {
                "name": "duplicate",
                "transport": "http",
                "url": "https://mcp.example.invalid/mcp",
                "oauth": {"client_metadata_url": client_id}
            },
            {
                "name": "duplicate",
                "transport": "stdio",
                "command": "/bin/echo"
            }
        ])
        .to_string();
        super::merge_mcp_servers_json_with_oauth(&mut config, &mut secrets, &switched).unwrap();
        assert!(secrets.get(&duplicate_key).is_none());
        assert_eq!(
            config.mcp_servers.get("duplicate").map(|server| {
                (
                    server.transport.as_str(),
                    server.command.as_deref(),
                    server.url.as_deref(),
                )
            }),
            Some(("stdio", Some("/bin/echo"), None))
        );

        let disabled = serde_json::json!([
            {
                "name": "duplicate",
                "transport": "http",
                "url": "https://mcp.example.invalid/mcp",
                "oauth": {"client_metadata_url": client_id}
            },
            {
                "name": "duplicate",
                "transport": "http",
                "url": "https://mcp.example.invalid/final",
                "oauth": {"cimd": false}
            }
        ])
        .to_string();
        super::merge_mcp_servers_json_with_oauth(&mut config, &mut secrets, &disabled).unwrap();
        assert!(secrets.get(&duplicate_key).is_none());
        assert_eq!(
            secrets.get(&untouched_key).map(|value| value.to_string()),
            Some(untouched_id.to_owned())
        );
    }

    #[test]
    fn mcp_http_scope_contains_only_the_server_token_and_cimd() {
        let token = concat!("mcp-scoped-", "fixture-token");
        let cimd = "https://client.example.com/oauth/client-metadata.json";
        let scoped = super::mcp_http_secret_scope(
            "scoped-server",
            Some(("MCP_SCOPED_TOKEN", token)),
            Some(cimd),
        )
        .unwrap();
        let cimd_key = super::mcp_oauth_cimd_secret_key("scoped-server");

        assert_eq!(scoped.keys().len(), 2);
        assert_eq!(
            scoped
                .get("MCP_SCOPED_TOKEN")
                .map(|value| value.to_string()),
            Some(token.to_owned())
        );
        assert_eq!(
            scoped.get(&cimd_key).map(|value| value.to_string()),
            Some(cimd.to_owned())
        );
        assert!(scoped.get("OPENAI_API_KEY").is_none());
        assert_eq!(
            super::mcp_http_secret_scope("empty", None, None)
                .unwrap()
                .keys()
                .len(),
            0
        );
    }

    #[test]
    fn custom_cloud_sandbox_urls_require_public_https() {
        for (backend, env_key, credential_key) in [
            (
                hermes_core::TerminalBackendKind::Modal,
                "HERMES_MODAL_API_URL",
                "MODAL_BEARER_TOKEN",
            ),
            (
                hermes_core::TerminalBackendKind::Daytona,
                "HERMES_DAYTONA_API_URL",
                "DAYTONA_API_KEY",
            ),
            (
                hermes_core::TerminalBackendKind::Vercel,
                "HERMES_VERCEL_API_URL",
                "VERCEL_TOKEN",
            ),
        ] {
            for rejected in [
                "http://8.8.8.8/api",
                "https://127.0.0.1/api",
                "https://10.0.0.1/api",
                "https://169.254.169.254/latest/meta-data",
                concat!(
                    "https://user:fixture-password",
                    "@",
                    "8.8.8.8/api?reflect=fixture-sensitive"
                ),
            ] {
                let mut config = HermesConfig::default();
                config.terminal.backend = backend;
                let mut secrets = SecretScope::in_memory();
                secrets.set(env_key, rejected).unwrap();
                secrets
                    .set(credential_key, "fixture-cloud-credential")
                    .unwrap();
                let Err(error) = super::build_terminal_backend(
                    &config,
                    &secrets,
                    PathBuf::from("/host/workspace"),
                ) else {
                    panic!("{backend:?} accepted unsafe URL {rejected}")
                };
                assert!(matches!(error, HermesError::Security(_)), "{error}");
                assert!(!error.to_string().contains("fixture-sensitive"));
                assert!(!error.to_string().contains("fixture-password"));
            }

            let mut config = HermesConfig::default();
            config.terminal.backend = backend;
            let mut secrets = SecretScope::in_memory();
            secrets.set(env_key, "https://8.8.8.8/api").unwrap();
            secrets
                .set(credential_key, "fixture-cloud-credential")
                .unwrap();
            assert!(
                super::build_terminal_backend(&config, &secrets, PathBuf::from("/host/workspace"),)
                    .is_ok(),
                "{backend:?} rejected a public HTTPS API URL"
            );
        }
    }

    #[test]
    fn cdp_resolution_uses_one_precedence_and_session_errors_are_sanitized() {
        let primary = "http://127.0.0.1:9222";
        let fallback = "http://127.0.0.1:9333";
        let mut secrets = SecretScope::in_memory();
        secrets.set("HERMES_BROWSER_CDP_URL", primary).unwrap();
        secrets.set("HERMES_CDP_ENDPOINT", fallback).unwrap();
        assert_eq!(super::resolve_cdp_config(&secrets).endpoint, primary);
        secrets.remove("HERMES_BROWSER_CDP_URL");
        assert_eq!(super::resolve_cdp_config(&secrets).endpoint, fallback);
        secrets.remove("HERMES_CDP_ENDPOINT");
        assert_eq!(
            super::resolve_cdp_config(&secrets).endpoint,
            super::CdpConfig::default().endpoint
        );

        let identifier = ["session", "example.invalid"].join("@");
        let error = super::validate_session_id(&format!("{identifier}\n\u{202e}"))
            .unwrap_err()
            .to_string();
        assert!(!error.contains(&identifier), "{error}");
        assert!(!error.chars().any(char::is_control), "{error:?}");
        assert!(!error.chars().any(super::is_bidi_control), "{error:?}");
    }

    #[test]
    fn bundled_skills_root_uses_upstream_env_name() {
        assert_eq!(super::BUNDLED_SKILLS_ENV, "HERMES_BUNDLED_SKILLS");

        let dir = tempdir().unwrap();
        let roots = super::bundled_skills_roots_from(Some(dir.path().as_os_str().to_os_string()));
        assert_eq!(roots.len(), 1);
        assert_eq!(roots[0].0, super::SkillSource::Bundled);
        assert_eq!(roots[0].1.as_path(), dir.path());

        assert_eq!(
            super::bundled_skills_roots_from(Some(OsString::from(""))),
            [] as [(super::SkillSource, PathBuf); 0]
        );
        assert_eq!(
            super::bundled_skills_roots_from(Some(OsString::from(
                dir.path().join("missing").as_os_str()
            ))),
            [] as [(super::SkillSource, PathBuf); 0]
        );
    }

    #[test]
    fn configured_directory_rejects_component_less_and_relative_paths() {
        for rejected in ["", ".", "./", "/", "relative-directory"] {
            assert_eq!(
                super::configured_directory(Some(OsString::from(rejected))),
                None,
                "unsafe configured directory was accepted: {rejected:?}"
            );
        }

        let valid = tempdir().unwrap();
        assert_eq!(
            super::configured_directory(Some(valid.path().as_os_str().to_os_string())),
            Some(valid.path().to_path_buf())
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_bundled_skills_directory_is_rejected() {
        let root = tempdir().unwrap();
        let real = root.path().join("packaged-skills");
        std::fs::create_dir_all(&real).unwrap();
        let linked = root.path().join("linked-skills");
        std::os::unix::fs::symlink(&real, &linked).unwrap();

        assert_eq!(
            super::bundled_skills_roots_from(Some(linked.as_os_str().to_os_string())),
            [] as [(super::SkillSource, PathBuf); 0]
        );
        // The same directory referenced directly is still accepted.
        assert_eq!(
            super::bundled_skills_roots_from(Some(real.as_os_str().to_os_string())).len(),
            1
        );
    }

    #[cfg(unix)]
    #[test]
    fn bundled_skills_root_rejects_symlinked_ancestor() {
        let root = tempdir().unwrap();
        let real_parent = root.path().join("real-parent");
        let real_directory = real_parent.join("subdir");
        std::fs::create_dir_all(&real_directory).unwrap();
        let linked_parent = root.path().join("linked-parent");
        std::os::unix::fs::symlink(&real_parent, &linked_parent).unwrap();
        let linked_directory = linked_parent.join("subdir");

        assert!(
            std::fs::symlink_metadata(&linked_directory).is_ok_and(|metadata| metadata.is_dir())
        );
        assert_eq!(
            super::configured_directory(Some(linked_directory.as_os_str().to_os_string())),
            None
        );
        assert_eq!(
            super::configured_directory(Some(real_directory.as_os_str().to_os_string())),
            Some(real_directory)
        );
    }

    #[test]
    fn bundled_roots_and_locales_fall_back_to_the_installed_share_tree() {
        let env_dir = tempdir().unwrap();
        let share_dir = tempdir().unwrap();
        let installed = share_dir.path().to_path_buf();
        let env_value = Some(env_dir.path().as_os_str().to_os_string());

        // The environment override keeps precedence over the installed tree.
        assert_eq!(
            super::bundled_skills_roots_with(env_value.clone(), Some(installed.clone())),
            vec![(super::SkillSource::Bundled, env_dir.path().to_path_buf())]
        );
        assert_eq!(
            super::bundled_locales_dir_with(env_value, Some(installed.clone())),
            Some(env_dir.path().to_path_buf())
        );

        // Without an override the installed share/hermes tree is used.
        assert_eq!(
            super::bundled_skills_roots_with(None, Some(installed.clone())),
            vec![(super::SkillSource::Bundled, installed.clone())]
        );
        assert_eq!(
            super::bundled_locales_dir_with(None, Some(installed.clone())),
            Some(installed)
        );

        // Without either, no bundled root is mounted.
        assert_eq!(
            super::bundled_skills_roots_with(None, None),
            Vec::<(super::SkillSource, PathBuf)>::new()
        );
        assert_eq!(super::bundled_locales_dir_with(None, None), None);
    }

    #[test]
    fn web_dist_resolution_prefers_trusted_installs_over_cwd_bundle() {
        let root = tempdir().unwrap();
        let installed_bundle = root.path().join("system-web");
        let executable_parent = root.path().join("bin");
        let adjacent_bundle = executable_parent.join("web/dist");
        let shared_bundle = executable_parent.join("share/hermes/web");
        let workspace_bundle = root.path().join("cwd-web");
        write_test_web_dist(&installed_bundle);
        write_test_web_dist(&adjacent_bundle);
        write_test_web_dist(&shared_bundle);
        write_test_web_dist(&workspace_bundle);

        assert_eq!(
            super::resolve_web_dist_dir_with(
                None,
                None,
                &installed_bundle,
                Some(&executable_parent),
                &workspace_bundle
            ),
            installed_bundle
        );

        std::fs::remove_dir_all(&installed_bundle).unwrap();
        assert_eq!(
            super::resolve_web_dist_dir_with(
                None,
                None,
                &installed_bundle,
                Some(&executable_parent),
                &workspace_bundle
            ),
            adjacent_bundle
        );

        std::fs::remove_dir_all(&adjacent_bundle).unwrap();
        assert_eq!(
            super::resolve_web_dist_dir_with(
                None,
                None,
                &installed_bundle,
                Some(&executable_parent),
                &workspace_bundle
            ),
            shared_bundle
        );

        std::fs::remove_dir_all(&executable_parent).unwrap();
        assert_eq!(
            super::resolve_web_dist_dir_with(
                None,
                None,
                &installed_bundle,
                Some(&executable_parent),
                &workspace_bundle
            ),
            workspace_bundle
        );

        let explicit_bundle = root.path().join("explicit-web");
        write_test_web_dist(&explicit_bundle);
        assert_eq!(
            super::resolve_web_dist_dir_with(
                Some(&explicit_bundle),
                Some(workspace_bundle.clone()),
                &installed_bundle,
                Some(&executable_parent),
                &workspace_bundle,
            ),
            explicit_bundle
        );

        let environment_bundle = root.path().join("env-web");
        write_test_web_dist(&environment_bundle);
        assert_eq!(
            super::resolve_web_dist_dir_with(
                None,
                Some(environment_bundle.clone()),
                &installed_bundle,
                Some(&executable_parent),
                &workspace_bundle,
            ),
            environment_bundle
        );
        assert_eq!(
            super::resolve_web_dist_dir_with(
                None,
                Some(PathBuf::new()),
                &installed_bundle,
                Some(&executable_parent),
                &workspace_bundle,
            ),
            workspace_bundle
        );
    }

    #[test]
    fn web_dist_overrides_reject_missing_root_and_non_regular_targets() {
        let root = tempdir().unwrap();
        let trusted_bundle = root.path().join("trusted-web");
        let workspace_bundle = root.path().join("workspace-web");
        let real_bundle = root.path().join("real-web");
        write_test_web_dist(&trusted_bundle);
        write_test_web_dist(&workspace_bundle);
        write_test_web_dist(&real_bundle);

        let non_regular_index = root.path().join("directory-index-web");
        std::fs::create_dir_all(non_regular_index.join("index.html")).unwrap();
        let not_a_directory = root.path().join("file-web");
        std::fs::write(&not_a_directory, "not a directory").unwrap();
        let rejected = [
            root.path().join("missing-web"),
            PathBuf::from("/"),
            PathBuf::from("."),
            non_regular_index,
            not_a_directory,
            real_bundle.join("..").join("real-web"),
        ];

        let fallback = trusted_bundle.join(super::WEB_DIST_UNAVAILABLE_SENTINEL);
        for unsafe_bundle in rejected {
            assert_eq!(
                super::resolve_web_dist_dir_with(
                    Some(&unsafe_bundle),
                    None,
                    &trusted_bundle,
                    None,
                    &workspace_bundle,
                ),
                fallback,
                "explicit override bypassed validation: {unsafe_bundle:?}"
            );
            assert_eq!(
                super::resolve_web_dist_dir_with(
                    None,
                    Some(unsafe_bundle.clone()),
                    &trusted_bundle,
                    None,
                    &workspace_bundle,
                ),
                fallback,
                "environment override bypassed validation: {unsafe_bundle:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn web_dist_overrides_reject_symlinked_directories_and_index() {
        let root = tempdir().unwrap();
        let real_bundle = root.path().join("real-web");
        let trusted_bundle = root.path().join("trusted-web");
        let workspace_bundle = root.path().join("workspace-web");
        write_test_web_dist(&real_bundle);
        write_test_web_dist(&trusted_bundle);
        write_test_web_dist(&workspace_bundle);

        let linked_dist = root.path().join("linked-web");
        std::os::unix::fs::symlink(&real_bundle, &linked_dist).unwrap();
        let linked_index = root.path().join("linked-index-web");
        std::fs::create_dir_all(&linked_index).unwrap();
        std::os::unix::fs::symlink(
            real_bundle.join("index.html"),
            linked_index.join("index.html"),
        )
        .unwrap();

        let fallback = trusted_bundle.join(super::WEB_DIST_UNAVAILABLE_SENTINEL);
        for unsafe_bundle in [linked_dist, linked_index] {
            assert!(unsafe_bundle.join("index.html").is_file());
            assert_eq!(
                super::resolve_web_dist_dir_with(
                    Some(&unsafe_bundle),
                    None,
                    &trusted_bundle,
                    None,
                    &workspace_bundle,
                ),
                fallback
            );
            assert_eq!(
                super::resolve_web_dist_dir_with(
                    None,
                    Some(unsafe_bundle.clone()),
                    &trusted_bundle,
                    None,
                    &workspace_bundle,
                ),
                fallback
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn web_dist_resolution_rejects_symlinked_cwd_bundle_and_index() {
        let root = tempdir().unwrap();
        let real = root.path().join("real-web");
        write_test_web_dist(&real);

        // A trusted install that is itself a symlink is rejected, yet probing
        // through it with `join("index.html").is_file()` would follow the link.
        let installed_bundle = root.path().join("system-web");
        std::os::unix::fs::symlink(&real, &installed_bundle).unwrap();
        let fallback = installed_bundle.join(super::WEB_DIST_UNAVAILABLE_SENTINEL);
        assert!(installed_bundle.join("index.html").is_file());

        let linked_dist = root.path().join("linked-web");
        std::os::unix::fs::symlink(&real, &linked_dist).unwrap();
        assert_eq!(
            super::resolve_web_dist_dir_with(None, None, &installed_bundle, None, &linked_dist),
            fallback
        );
        assert_ne!(fallback, installed_bundle);
        assert!(!fallback.join("index.html").is_file());

        let index_dir = root.path().join("index-web");
        std::fs::create_dir_all(&index_dir).unwrap();
        std::os::unix::fs::symlink(real.join("index.html"), index_dir.join("index.html")).unwrap();
        assert_eq!(
            super::resolve_web_dist_dir_with(None, None, &installed_bundle, None, &index_dir),
            fallback
        );

        let parent_component = real.join("..").join("real-web");
        assert_eq!(
            super::resolve_web_dist_dir_with(
                None,
                None,
                &installed_bundle,
                None,
                &parent_component
            ),
            fallback
        );
    }

    #[test]
    fn native_tool_images_are_registered_only_for_a_capable_route() {
        let capable = HermesConfig {
            provider: "nous".to_owned(),
            model: "anthropic/claude-sonnet-4".to_owned(),
            ..HermesConfig::default()
        };
        let enabled =
            super::NativeToolImagePolicy::from_config(&capable, &capable.provider, &capable.model);
        assert!(enabled.enabled);
        assert_eq!(enabled.embed_target_bytes, 262_144);

        // A text-only model on the same approved provider must not register
        // native embedding, even though the provider itself is image-capable.
        let mut text_only = capable.clone();
        text_only.model = "deepseek/deepseek-chat".to_owned();
        assert!(
            !super::NativeToolImagePolicy::from_config(
                &text_only,
                &text_only.provider,
                &text_only.model,
            )
            .enabled
        );

        // Explicit replay disable turns native embedding off as well.
        let mut replay_off = capable;
        replay_off.vision.replay_recent_images = 0;
        assert!(
            !super::NativeToolImagePolicy::from_config(
                &replay_off,
                &replay_off.provider,
                &replay_off.model,
            )
            .enabled
        );
    }

    #[test]
    fn cron_registries_isolate_browser_dialog_and_execution_approval_state() {
        let root = tempdir().unwrap();
        let secrets = SecretScope::in_memory();
        let interactive = super::build_native_tooling_with_vision(
            &root.path().join("interactive-kernel"),
            root.path(),
            &root.path().join("interactive-kanban.json"),
            &secrets,
            Some(&ToolsetsConfig::default()),
            None,
            super::NativeToolImagePolicy::default(),
        )
        .unwrap();
        let cron = super::build_native_tooling_with_vision(
            &root.path().join("cron-kernel"),
            root.path(),
            &root.path().join("cron-kanban.json"),
            &secrets,
            Some(&ToolsetsConfig::default()),
            None,
            super::NativeToolImagePolicy::default(),
        )
        .unwrap();

        for tooling in [&interactive, &cron] {
            assert_eq!(Arc::strong_count(&tooling.browser_sessions), 3);
            assert_eq!(Arc::strong_count(&tooling.dialog_registry), 3);
            assert_eq!(Arc::strong_count(&tooling.exec_approvals), 2);
        }
        assert!(!Arc::ptr_eq(
            &interactive.browser_sessions,
            &cron.browser_sessions
        ));
        assert!(!Arc::ptr_eq(
            &interactive.dialog_registry,
            &cron.dialog_registry
        ));
        assert!(!Arc::ptr_eq(
            &interactive.exec_approvals,
            &cron.exec_approvals
        ));
        for name in ["browser", "browser_dialog", "browser_exec"] {
            let interactive_tool = interactive.registry.get(name).unwrap();
            let cron_tool = cron.registry.get(name).unwrap();
            assert!(
                !Arc::ptr_eq(&interactive_tool, &cron_tool),
                "cron and interactive agents share the {name} tool"
            );
        }

        let workspace = std::fs::canonicalize(root.path()).unwrap();
        let request_for = |call_id: &str| {
            hermes_browser::exec_harness::ExecApprovalRequest::new(
                "test-session",
                workspace.clone(),
                "ab".repeat(32),
                "cd".repeat(32),
                call_id,
            )
        };
        let interactive_request = request_for("interactive-call");
        let _interactive_grant = interactive
            .exec_approvals
            .issue(interactive_request.clone())
            .unwrap();
        assert!(cron.exec_approvals.consume(&interactive_request).is_err());
        drop(
            interactive
                .exec_approvals
                .consume(&interactive_request)
                .unwrap(),
        );

        let cron_request = request_for("cron-call");
        let _cron_grant = cron.exec_approvals.issue(cron_request.clone()).unwrap();
        assert!(interactive.exec_approvals.consume(&cron_request).is_err());
        drop(cron.exec_approvals.consume(&cron_request).unwrap());
    }

    #[test]
    fn cron_run_session_ids_are_unique_prefixed_and_validated() {
        let first = super::cron_run_session_id("job-42").unwrap();
        let second = super::cron_run_session_id("job-42").unwrap();

        assert_ne!(first, second);
        for session_id in [&first, &second] {
            assert!(session_id.as_str().starts_with("cron-run-job-42-"));
            assert!(session_id.as_str().len() <= 128);
            assert!(super::validate_session_id(session_id.as_str()).is_ok());
        }
        assert!(super::cron_run_session_id(&"x".repeat(120)).is_err());
    }

    #[test]
    fn tui_history_loading_enforces_message_and_byte_limits() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session_metadata("bounded-history");
        store.create_session(&session).unwrap();
        store
            .append_message(&session.id, &Message::user("first"))
            .unwrap();
        store
            .append_message(&session.id, &Message::user("second"))
            .unwrap();

        let messages = super::load_tui_messages_bounded(&store, &session.id, 10, 4096).unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content, "first");
        assert_eq!(messages[1].content, "second");
        assert_eq!(super::MAX_TUI_HISTORY_BYTES, 32 * 1024 * 1024);

        for (message_limit, byte_limit) in [(1, 4096), (10, 1)] {
            let error =
                super::load_tui_messages_bounded(&store, &session.id, message_limit, byte_limit)
                    .unwrap_err();
            assert!(matches!(&error, HermesError::Validation(_)), "{error}");
            assert!(error.to_string().contains("interactive history limit"));
        }
    }

    #[test]
    fn tui_history_loading_rejects_single_message_exceeding_byte_limit() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session_metadata("oversized-history");
        store.create_session(&session).unwrap();
        store
            .append_message(&session.id, &Message::user("x".repeat(256)))
            .unwrap();

        // The storage pager retains the first oversized row so cursor
        // pagination can advance; the TUI loader must still fail closed.
        let page = store
            .load_messages_page_bounded(&session.id, None, 0, 10, 64)
            .unwrap();
        assert_eq!(page.messages.len(), 1);
        assert!(!page.has_more);

        let error = super::load_tui_messages_bounded(&store, &session.id, 10, 64).unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("interactive history limit"));
    }

    #[test]
    fn upstream_toolset_disabling_covers_native_tools() {
        let root = tempdir().unwrap();
        let kernel_root = root.path().join("kernel");
        let kanban_path = root.path().join("kanban.json");
        let secrets = SecretScope::in_memory();
        let scratch_dir = kernel_root.join("hermes-kernel-sessions");

        // Leaf toolsets own their members outright, so subtract-only
        // selection still removes the whole set. Upstream only narrows
        // hermes-* bundles and posture toolsets (#33924).
        let leaf_disabled = ToolsetsConfig {
            disabled: vec![
                "code_execution".to_owned(),
                "browser".to_owned(),
                "terminal".to_owned(),
                "file".to_owned(),
                "vision".to_owned(),
            ],
            ..ToolsetsConfig::default()
        };
        let names = super::build_full_native_registry(
            &kernel_root,
            root.path(),
            &kanban_path,
            &secrets,
            Some(&leaf_disabled),
        )
        .unwrap()
        .names();
        for absent in [
            "code_execution",
            "browser",
            "browser_dialog",
            "browser_exec",
            "terminal",
            "read_file",
            "vision_analyze",
        ] {
            assert!(
                !names.iter().any(|name| name == absent),
                "'{absent}' survived a disabled leaf toolset: {names:?}"
            );
        }
        assert!(names.iter().any(|name| name == "kanban"));
        // A filtered-out code_execution must not construct its scratch root.
        assert!(!scratch_dir.exists());

        // `all` still subtracts every resolved member, including the native
        // stand-ins and the non-core bundle tools.
        let all_disabled = ToolsetsConfig {
            disabled: vec!["all".to_owned()],
            ..ToolsetsConfig::default()
        };
        // KanbanTool::open rejects a directory, so a successful build proves
        // the filtered registry never constructed a board at this path.
        let rejected_kanban_path = root.path().join("rejected-kanban");
        std::fs::create_dir(&rejected_kanban_path).unwrap();
        let names = super::build_full_native_registry(
            &kernel_root,
            root.path(),
            &rejected_kanban_path,
            &secrets,
            Some(&all_disabled),
        )
        .unwrap()
        .names();
        for absent in [
            "code_execution",
            "browser",
            "browser_dialog",
            "browser_exec",
            "kanban",
            "computer_use",
            "speak",
            "image_generation",
        ] {
            assert!(
                !names.iter().any(|name| name == absent),
                "'{absent}' survived disabled 'all': {names:?}"
            );
        }
        assert!(!scratch_dir.exists());
        // The sentinel path must survive untouched as a directory.
        assert!(rejected_kanban_path.is_dir());

        let bundle_enabled = ToolsetsConfig {
            enabled: vec!["hermes-cli".to_owned()],
            disabled: Vec::new(),
        };
        let enabled_kanban_path = root.path().join("enabled-kanban.json");
        let names = super::build_full_native_registry(
            &kernel_root,
            root.path(),
            &enabled_kanban_path,
            &secrets,
            Some(&bundle_enabled),
        )
        .unwrap()
        .names();
        for present in [
            "code_execution",
            "browser",
            "browser_dialog",
            "browser_exec",
            "kanban",
        ] {
            assert!(
                names.iter().any(|name| name == present),
                "'{present}' missing from the enabled bundle: {names:?}"
            );
        }

        // With every toolset enabled the stand-ins are replaced by the real
        // tools and the eagerly created kernel state exists.
        let names = super::build_full_native_registry(
            &kernel_root,
            root.path(),
            &kanban_path,
            &secrets,
            Some(&ToolsetsConfig::default()),
        )
        .unwrap()
        .names();
        for present in [
            "code_execution",
            "kanban",
            "browser",
            "browser_dialog",
            "browser_exec",
        ] {
            assert!(
                names.iter().any(|name| name == present),
                "'{present}' missing from the full registry: {names:?}"
            );
        }
        assert!(scratch_dir.is_dir());
    }

    #[test]
    fn upstream_posture_and_bundle_disabling_preserves_core_tools() {
        let root = tempdir().unwrap();
        let kernel_root = root.path().join("kernel");
        let kanban_path = root.path().join("kanban.json");
        let secrets = SecretScope::in_memory();

        // Platform bundles (`hermes-*`) and posture toolsets (`coding`)
        // re-list shared core tools without owning them, so disabling them
        // subtracts only their non-core delta and preserves the core.
        for disabled in ["coding", "hermes-cli"] {
            let bundle_or_posture = ToolsetsConfig {
                disabled: vec![disabled.to_owned()],
                ..ToolsetsConfig::default()
            };
            let names = super::build_full_native_registry(
                &kernel_root,
                root.path(),
                &kanban_path,
                &secrets,
                Some(&bundle_or_posture),
            )
            .unwrap()
            .names();
            for present in [
                "code_execution",
                "browser",
                "browser_dialog",
                "browser_exec",
                "terminal",
                "read_file",
                "vision_analyze",
                "kanban",
                "computer_use",
                "speak",
                "image_generation",
            ] {
                assert!(
                    names.iter().any(|name| name == present),
                    "'{present}' was stripped by disabled '{disabled}': {names:?}"
                );
            }
        }
    }

    #[test]
    fn tui_state_attaches_catalog_for_configured_language() {
        let root = tempdir().unwrap();
        let bundled = root.path().join("bundled");
        std::fs::create_dir_all(&bundled).unwrap();
        std::fs::write(bundled.join("en.yaml"), "greeting: Hello\n").unwrap();
        std::fs::write(bundled.join("fr.yaml"), "greeting: Bonjour\n").unwrap();
        let profile = root.path().join("profile");
        let home = HermesHome::resolve(Some(profile.as_path()), None).unwrap();

        let state = super::attach_tui_i18n_catalog(
            test_tui_state(),
            &home,
            Some(&bundled),
            "fr",
            &SecretScope::in_memory(),
        );

        assert_eq!(state.translate("greeting", "fallback"), "Bonjour");
    }

    #[test]
    fn tui_state_keeps_english_when_catalog_fails_to_load() {
        let root = tempdir().unwrap();
        let bundled = root.path().join("bundled");
        std::fs::create_dir_all(&bundled).unwrap();
        std::fs::write(bundled.join("en.yaml"), "greeting: Hello\n").unwrap();
        std::fs::write(bundled.join("fr.yaml"), "greeting: [unterminated\n").unwrap();
        let profile = root.path().join("profile");
        let home = HermesHome::resolve(Some(profile.as_path()), None).unwrap();

        let state = super::attach_tui_i18n_catalog(
            test_tui_state(),
            &home,
            Some(&bundled),
            "fr",
            &SecretScope::in_memory(),
        );

        assert_eq!(state.translate("greeting", "fallback"), "Hello");
        assert_eq!(state.translate("missing", "fallback"), "fallback");
    }

    #[test]
    fn i18n_error_redaction_uses_profile_secret_scope() {
        let mut secrets = SecretScope::in_memory();
        let secret = concat!("test-app-", "fixture-i18n-secret");
        secrets.set("I18N_TEST_TOKEN", secret).unwrap();
        let error = HermesError::Config(format!(
            "failed to parse locale containing {secret}\n\u{202e}"
        ));

        let redacted = super::redact_i18n_error(&error, &secrets);

        assert!(!redacted.contains(secret));
        assert!(redacted.contains("[REDACTED]"));
        assert!(!redacted.chars().any(char::is_control));
        assert!(!redacted.chars().any(super::is_bidi_control));
    }

    #[test]
    fn mcp_diagnostics_redact_secrets_controls_bidi_and_cap_length() {
        let mut secrets = SecretScope::in_memory();
        let secret = concat!("test-app-", "fixture-mcp-secret");
        secrets.set("MCP_TEST_TOKEN", secret).unwrap();
        let raw = format!("remote error {secret}\u{0007}\u{001b}\u{202e}\u{2066}tail");

        let sanitized = super::sanitize_mcp_diagnostic(&raw, &secrets);

        assert!(!sanitized.contains(secret));
        assert!(sanitized.contains("[REDACTED]"));
        assert!(sanitized.contains("tail"));
        assert!(!sanitized.chars().any(char::is_control));
        assert!(!sanitized.chars().any(super::is_bidi_control));

        let capped = super::sanitize_mcp_diagnostic(&"x".repeat(400), &secrets);
        assert_eq!(capped.chars().count(), 300);
    }

    #[test]
    fn mcp_diagnostics_redact_secret_split_by_control_or_bidi_characters() {
        let mut secrets = SecretScope::in_memory();
        let secret = concat!("mcp-split-", "fixture-val");
        secrets.set("MCP_SPLIT_TOKEN", secret).unwrap();
        let (left, right) = secret.split_at(secret.len() / 2);

        for separator in ['\u{202E}', '\u{0007}'] {
            let raw = format!("remote error {left}{separator}{right} tail");
            let sanitized = super::sanitize_mcp_diagnostic(&raw, &secrets);

            assert!(
                !sanitized.contains(secret),
                "secret split by {separator:?} was reassembled: {sanitized}"
            );
            assert!(sanitized.contains("[REDACTED]"));
            assert!(sanitized.contains("tail"));
            assert!(!sanitized.chars().any(char::is_control));
            assert!(!sanitized.chars().any(super::is_bidi_control));
        }

        // The second redaction must run before the 300-character cap, so a
        // secret reassembled across that boundary is redacted, not truncated.
        let padding = "p".repeat(285);
        let across_cap = format!("{padding}{left}\u{0007}{right}");
        let sanitized = super::sanitize_mcp_diagnostic(&across_cap, &secrets);
        assert_eq!(sanitized, format!("{padding}[REDACTED]"));
    }

    #[test]
    fn mcp_oauth_cimd_config_is_validated_and_plumbed_into_secrets() {
        let url = "https://client.example.com/oauth/client-metadata.json";
        let raw = format!(
            r#"{{"oauth-docs":{{"transport":"http","url":"https://mcp.example.invalid/mcp","oauth":{{"client_metadata_url":"{url}"}}}}}}"#
        );
        let mut config = HermesConfig::default();
        let mut secrets = SecretScope::in_memory();
        super::merge_mcp_servers_json_with_oauth(&mut config, &mut secrets, &raw).unwrap();
        let key = super::mcp_oauth_cimd_secret_key("oauth-docs");
        assert_eq!(secrets.get(&key).unwrap().as_str(), url);
        assert!(config.mcp_servers.contains_key("oauth-docs"));

        // Removing the oauth block clears the stored CIMD identity.
        super::merge_mcp_servers_json_with_oauth(
            &mut config,
            &mut secrets,
            r#"{"oauth-docs":{"transport":"http","url":"https://mcp.example.invalid/mcp"}}"#,
        )
        .unwrap();
        assert!(secrets.get(&key).is_none());

        // `cimd: false` disables it; an empty object selects the published default.
        super::merge_mcp_servers_json_with_oauth(
            &mut config,
            &mut secrets,
            r#"{"oauth-docs":{"transport":"http","url":"https://mcp.example.invalid/mcp","oauth":{"cimd":false}}}"#,
        )
        .unwrap();
        assert!(secrets.get(&key).is_none());

        super::merge_mcp_servers_json_with_oauth(
            &mut config,
            &mut secrets,
            r#"{"oauth-docs":{"transport":"http","url":"https://mcp.example.invalid/mcp","oauth":{}}}"#,
        )
        .unwrap();
        assert_eq!(
            secrets.get(&key).unwrap().as_str(),
            super::MCP_CIMD_CLIENT_METADATA_URL
        );
    }

    #[test]
    fn runtime_mcp_oauth_override_reaches_registration_scope() {
        let url = "https://client.example.com/oauth/client-metadata.json";
        let raw = format!(
            r#"{{"oauth-docs":{{"transport":"http","url":"https://mcp.example.invalid/mcp","oauth":{{"client_id":"{url}"}}}}}}"#
        );
        let mut config = HermesConfig::default();
        let mut secrets = SecretScope::in_memory();
        secrets.set("HERMES_MCP_SERVERS_JSON", raw).unwrap();
        super::apply_runtime_overrides(&mut config, &mut secrets).unwrap();
        let key = super::mcp_oauth_cimd_secret_key("oauth-docs");
        assert_eq!(secrets.get(&key).unwrap().as_str(), url);
    }

    #[test]
    fn ambient_cimd_environment_cannot_activate_unconfigured_server() {
        let server = "ambient-cimd-server";
        let key = super::mcp_oauth_cimd_secret_key(server);
        let url = "https://client.example.com/oauth/client-metadata.json";

        if std::env::var_os(AMBIENT_CIMD_TEST_MARKER).is_some() {
            let root = tempdir().unwrap();
            let mut scope = SecretScope::load(&root.path().join(".env"), true).unwrap();
            // The ambient value is visible through the process-env fallback...
            assert_eq!(scope.get(&key).unwrap().as_str(), url);
            // ...but CIMD stays disabled because the server config has no `oauth`.
            assert_eq!(super::mcp_oauth_cimd_setting(&scope, server), None);

            scope.set(&key, url).unwrap();
            assert_eq!(
                super::mcp_oauth_cimd_setting(&scope, server).as_deref(),
                Some(url)
            );
            return;
        }

        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("app::tests::ambient_cimd_environment_cannot_activate_unconfigured_server")
            .arg("--exact")
            .arg("--nocapture")
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env(AMBIENT_CIMD_TEST_MARKER, "1")
            .env(key.as_str(), url)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "child failed\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn mcp_oauth_cimd_config_refuses_unsafe_urls_and_unknown_fields() {
        for oauth in [
            r#"{"client_metadata_url":"http://client.example.com/oauth/client-metadata.json"}"#,
            r#"{"client_metadata_url":"https://user:pass@client.example.com/oauth/client-metadata.json"}"#,
            r#"{"client_metadata_url":"https://client.example.com/oauth/client-metadata.json?tok=oauth-q5"}"#,
            r#"{"client_metadata_url":"https://client.example.com/oauth/client-metadata.json#fragment"}"#,
            r#"{"client_metadata_url":"https://169.254.169.254/latest/meta-data/iam"}"#,
            r#"{"client_metadata_url":"https://metadata.google.internal/oauth/client-metadata.json"}"#,
            r#"{"client_metadata_url":"https://client.example.com/oauth/../client-metadata.json"}"#,
            r#"{"client_metadata_url":"https://client.example.com/oauth/%2e%2e/client-metadata.json"}"#,
            r#"{"client_metadata_url":"https://127.0.0.1/oauth/client-metadata.json"}"#,
            r#"{"client_id":"opaque-registered-client"}"#,
            r#"{"client_id":"https://client.example.com/oauth/client-metadata.json","client_metadata_url":"https://client.example.com/oauth/other.json"}"#,
            r#"{"client_secret":"q5"}"#,
            r#"{"cimd":"yes"}"#,
            r#"{"client_metadata_url":""}"#,
        ] {
            let raw = format!(
                r#"{{"docs":{{"transport":"http","url":"https://mcp.example.invalid/mcp","oauth":{oauth}}}}}"#
            );
            let mut config = HermesConfig::default();
            let mut secrets = SecretScope::in_memory();
            let error = super::merge_mcp_servers_json_with_oauth(&mut config, &mut secrets, &raw)
                .unwrap_err()
                .to_string();
            assert!(!error.contains("oauth-q5"), "{oauth}: {error}");
            assert!(!error.contains("q5"), "{oauth}: {error}");
            assert!(!error.contains("user:pass"), "{oauth}: {error}");
            assert!(!error.contains("client.example.com"), "{oauth}: {error}");
            assert!(!config.mcp_servers.contains_key("docs"), "{oauth}");
            assert!(secrets.keys().is_empty(), "{oauth}");
        }

        let raw = r#"{"docs":{"transport":"http","url":"https://mcp.example.invalid/mcp","oauth":"oauth"}}"#;
        let mut config = HermesConfig::default();
        let mut secrets = SecretScope::in_memory();
        assert!(super::merge_mcp_servers_json_with_oauth(&mut config, &mut secrets, raw).is_err());
        assert!(!config.mcp_servers.contains_key("docs"));
        assert_eq!(secrets.keys(), [] as [String; 0]);

        // OAuth client identity is meaningful only for HTTP transports.
        let raw = r#"{"docs":{"transport":"stdio","command":"/bin/echo","oauth":{}}}"#;
        let mut config = HermesConfig::default();
        let mut secrets = SecretScope::in_memory();
        assert!(super::merge_mcp_servers_json_with_oauth(&mut config, &mut secrets, raw).is_err());
        assert!(!config.mcp_servers.contains_key("docs"));
        assert_eq!(secrets.keys(), [] as [String; 0]);
    }

    #[test]
    fn initial_tui_state_scrubs_registered_secrets_from_the_persisted_title() {
        let root = tempdir().unwrap();
        let home = HermesHome::new(root.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let store = StateStore::open_in_memory().unwrap();
        let secret = "opaque-custom-val-999";
        let mut secrets = SecretScope::in_memory();
        secrets.set("CUSTOM_STARTUP_TEST_TOKEN", secret).unwrap();

        let mut session = test_session_metadata("scrubbed-title");
        session.title = format!("chat about {secret} settings");
        store.create_session(&session).unwrap();

        let state = super::initial_tui_state(
            &home,
            &HermesConfig::default(),
            false,
            &session,
            &store,
            &secrets,
        )
        .unwrap();
        assert!(state.session_title.contains("[REDACTED]"), "{state:?}");
        assert!(!state.session_title.contains(secret), "{state:?}");
        assert!(
            state.session_title.contains("chat about") && state.session_title.contains("settings"),
            "{state:?}"
        );
    }

    /// CDP transport for the lazy wrapper forwarding test.
    struct LazyCaptureTransport;

    #[async_trait]
    impl CdpTransport for LazyCaptureTransport {
        async fn command(
            &self,
            method: &str,
            params: serde_json::Value,
        ) -> HermesResult<serde_json::Value> {
            match method {
                "Runtime.evaluate" => {
                    let expression = params
                        .get("expression")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or_default();
                    if expression.contains("document.activeElement") {
                        Ok(serde_json::json!({"result": {"type": "number", "value": 3}}))
                    } else {
                        Ok(serde_json::json!({
                            "result": {"type": "object", "value": {
                                "width": 200,
                                "height": 100,
                                "controls": [
                                    {
                                        "index": 1,
                                        "role": "button",
                                        "label": "inside",
                                        "frame": {"x": 0, "y": 0, "width": 200, "height": 100},
                                        "enabled": true
                                    },
                                    {
                                        "index": 2,
                                        "role": "button",
                                        "label": "clipped",
                                        "frame": {"x": 180, "y": 10, "width": 100, "height": 20},
                                        "enabled": true
                                    }
                                ]
                            }}
                        }))
                    }
                }
                _ => Ok(serde_json::json!({})),
            }
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn lazy_cdp_wrapper_forwards_control_and_value_hooks() {
        let transport: Arc<dyn CdpTransport> = Arc::new(LazyCaptureTransport);
        let lazy = super::LazyCdpDesktopBackend {
            config: hermes_browser::CdpConfig::new("http://127.0.0.1:9222"),
            inner: tokio::sync::Mutex::new(Some(hermes_browser::BrowserDesktopBackend::new(
                transport,
            ))),
        };

        let captured = lazy.capture_controls(false).await.unwrap();
        assert_eq!(captured.size.width, 200);
        assert_eq!(captured.size.height, 100);
        assert_eq!(captured.controls.len(), 2);
        assert_eq!(
            captured.controls[0].frame,
            Some(hermes_browser::computer_use_controls::Frame::new(
                0, 0, 200, 100
            ))
        );

        let delivery = lazy.set_value("abc").await.unwrap();
        assert_eq!(delivery.requested_chars, 3);
        assert_eq!(delivery.delivered_chars, 3);
    }

    /// CDP transport serving one fixed page identity for the lazy drift test.
    struct LazyDriftTransport;

    #[async_trait]
    impl CdpTransport for LazyDriftTransport {
        async fn command(
            &self,
            method: &str,
            _params: serde_json::Value,
        ) -> HermesResult<serde_json::Value> {
            match method {
                "Runtime.evaluate" => Ok(serde_json::json!({
                    "result": {"type": "object", "value": {
                        "title": "Draft",
                        "url": "https://example.test/docs/draft",
                        "load": 1700.25,
                    }}
                })),
                _ => Ok(serde_json::json!({})),
            }
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    /// CDP transport recording commands for the lazy gesture forwarding test.
    struct LazyGestureTransport {
        commands: std::sync::Mutex<Vec<(String, serde_json::Value)>>,
    }

    #[async_trait]
    impl CdpTransport for LazyGestureTransport {
        async fn command(
            &self,
            method: &str,
            params: serde_json::Value,
        ) -> HermesResult<serde_json::Value> {
            self.commands
                .lock()
                .unwrap()
                .push((method.to_owned(), params));
            Ok(serde_json::json!({}))
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn lazy_cdp_wrapper_forwards_gesture_and_chord_hooks() {
        let transport = Arc::new(LazyGestureTransport {
            commands: std::sync::Mutex::new(Vec::new()),
        });
        let transport_trait: Arc<dyn CdpTransport> = transport.clone();
        let lazy = super::LazyCdpDesktopBackend {
            config: hermes_browser::CdpConfig::new("http://127.0.0.1:9222"),
            inner: tokio::sync::Mutex::new(Some(hermes_browser::BrowserDesktopBackend::new(
                transport_trait,
            ))),
        };
        let modifiers = vec!["ctrl".to_owned()];

        lazy.click_with_modifiers(10.0, 20.0, MouseButton::Right, 2, &modifiers)
            .await
            .unwrap();
        lazy.drag(1.0, 2.0, 3.0, 4.0, MouseButton::Middle, &modifiers)
            .await
            .unwrap();
        lazy.key_combo("Tab", &modifiers).await.unwrap();

        let commands = transport.commands.lock().unwrap();
        assert_eq!(commands.len(), 11);
        assert!(commands.iter().any(|(method, params)| {
            method == "Input.dispatchMouseEvent"
                && params["type"] == "mousePressed"
                && params["button"] == "right"
                && params["clickCount"] == 2
                && params["modifiers"] == 2
        }));
        assert!(commands.iter().any(|(method, params)| {
            method == "Input.dispatchMouseEvent"
                && params["type"] == "mouseMoved"
                && params["button"] == "middle"
                && params["buttons"] == 4
                && params["modifiers"] == 2
        }));
        assert!(commands.iter().any(|(method, params)| {
            method == "Input.dispatchKeyEvent" && params["key"] == "Tab" && params["modifiers"] == 2
        }));
    }

    #[tokio::test]
    async fn lazy_cdp_wrapper_forwards_live_drift_observations() {
        let transport: Arc<dyn CdpTransport> = Arc::new(LazyDriftTransport);
        let lazy = super::LazyCdpDesktopBackend {
            config: hermes_browser::CdpConfig::new("http://127.0.0.1:9222"),
            inner: tokio::sync::Mutex::new(Some(hermes_browser::BrowserDesktopBackend::new(
                transport,
            ))),
        };

        // The wrapper forwards the live read to its inner backend instead of
        // inheriting the empty default, so the production guard binds batches
        // to the real page title and identity.
        let observation = lazy.observe_drift().await;
        assert_eq!(observation.frame_title, "Draft");
        assert!(observation.page.is_known());
        assert!(observation.listed.is_some());
        assert_eq!(observation.relisted, observation.listed);
    }

    /// A provider that answers with `replies` in order and then fails every
    /// request with a provider error carrying `failure`.
    struct ScriptedCronProvider {
        replies: Vec<ChatResponse>,
        failure: String,
        calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl LlmProvider for ScriptedCronProvider {
        #[allow(clippy::unnecessary_literal_bound)]
        fn name(&self) -> &str {
            "scripted-cron"
        }

        async fn complete(
            &self,
            _request: &ChatRequest,
            _stream_tx: Option<ChunkSender>,
        ) -> HermesResult<ChatResponse> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            match self.replies.get(call) {
                Some(reply) => Ok(reply.clone()),
                None => Err(HermesError::Provider(self.failure.clone())),
            }
        }
    }

    /// The production scheduled-job executor, backed by an agent whose model
    /// answers through `provider`.
    fn cron_executor_with(provider: Arc<dyn LlmProvider>) -> AgentJobExecutor {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let skills = Arc::new(SkillManager::new(&home, Vec::new()));
        let agent = AIAgent::new(
            AgentConfig {
                config: HermesConfig::default(),
                context_window: 128_000,
                workspace_root: workspace.clone(),
                home,
            },
            provider,
            Arc::new(ToolRegistry::new()),
            Arc::clone(&store),
            skills,
            Arc::new(SecretScope::in_memory()),
            Arc::new(DenyAllApprovalHandler),
            Arc::new(LocalTerminal::new(workspace.clone())),
            Arc::new(BackgroundProcessRegistry::new(&workspace)),
            Vec::new(),
        )
        .unwrap();
        AgentJobExecutor {
            agent: Arc::new(agent),
            store,
        }
    }

    fn scheduled_job() -> CronJobRecord {
        CronJobRecord {
            id: "scheduled-report".to_owned(),
            name: "Scheduled report".to_owned(),
            schedule: "0 3 * * *".to_owned(),
            prompt: "Summarize the day".to_owned(),
            platform: "cli".to_owned(),
            target: None,
            enabled: true,
            next_run_at: None,
            last_run_at: None,
            last_status: None,
            created_at: time::OffsetDateTime::now_utc(),
        }
    }

    #[test]
    fn turn_failures_keep_the_provider_verdict_and_only_transport_errors_are_network_failures() {
        use hermes_cron::{FailureReason, TurnFailure};
        use hermes_providers::failure::names_http_status;

        let cases = [
            (
                HermesError::Provider("HTTP 503: overloaded".to_owned()),
                Some(TurnFailure::Provider(FailureReason::Overloaded)),
            ),
            (
                HermesError::Provider("HTTP 529: over capacity".to_owned()),
                Some(TurnFailure::Provider(FailureReason::Overloaded)),
            ),
            (
                HermesError::Provider("HTTP 500: internal".to_owned()),
                Some(TurnFailure::Provider(FailureReason::ServerError)),
            ),
            (
                HermesError::Provider("HTTP 502: bad gateway".to_owned()),
                Some(TurnFailure::Provider(FailureReason::ServerError)),
            ),
            (
                HermesError::Provider("HTTP 408: request timeout".to_owned()),
                Some(TurnFailure::Provider(FailureReason::Timeout)),
            ),
            (
                HermesError::Provider(
                    "provider request timed out before response headers".to_owned(),
                ),
                Some(TurnFailure::Provider(FailureReason::Timeout)),
            ),
            (
                HermesError::Timeout("provider DNS resolution timed out".to_owned()),
                Some(TurnFailure::Provider(FailureReason::Timeout)),
            ),
            (
                HermesError::Provider("HTTP 401: unauthorized".to_owned()),
                Some(TurnFailure::Provider(FailureReason::Auth)),
            ),
            (
                HermesError::Provider("HTTP 403: forbidden".to_owned()),
                Some(TurnFailure::Provider(FailureReason::Auth)),
            ),
            (
                HermesError::Provider("HTTP 429: slow down".to_owned()),
                Some(TurnFailure::Provider(FailureReason::RateLimit)),
            ),
            (
                HermesError::Provider("HTTP 402: insufficient credits".to_owned()),
                Some(TurnFailure::Provider(FailureReason::Billing)),
            ),
            (
                HermesError::Provider("HTTP 400: unsupported parameter".to_owned()),
                Some(TurnFailure::Provider(FailureReason::FormatError)),
            ),
            // A request the built-in transports wrap around a `reqwest`
            // transport error is the one status-less provider error that means
            // the model was unreachable.
            (
                HermesError::Provider(
                    "Anthropic request failed: error sending request: client error (Connect)"
                        .to_owned(),
                ),
                Some(TurnFailure::Network),
            ),
            (
                HermesError::Provider(
                    "OpenAI Responses request failed: error sending request: client error (Connect)"
                        .to_owned(),
                ),
                Some(TurnFailure::Network),
            ),
            // Any other status-less provider error keeps the closed verdict
            // for a failure the classification cannot place, never a ride on
            // the ladder. A bare transport phrase without the structural
            // wrapper does not prove that the request left this process.
            (
                HermesError::Provider(
                    "cannot resolve host 'api.example.test': lookup failed".to_owned(),
                ),
                Some(TurnFailure::Provider(FailureReason::Unknown)),
            ),
            (
                HermesError::Provider(
                    "provider returned an HTTP 200 safety/content-policy refusal".to_owned(),
                ),
                Some(TurnFailure::Provider(FailureReason::Unknown)),
            ),
            (
                HermesError::Provider("stream receiver disconnected".to_owned()),
                Some(TurnFailure::Provider(FailureReason::Unknown)),
            ),
            (
                HermesError::Protocol("broken stream".to_owned()),
                Some(TurnFailure::Provider(FailureReason::Unknown)),
            ),
            // Failures outside the provider layer stay unclassified.
            (HermesError::Validation("bad schedule".to_owned()), None),
            (HermesError::Storage("disk full".to_owned()), None),
            (HermesError::Cancelled("stop requested".to_owned()), None),
            (HermesError::Tool("tool failed".to_owned()), None),
        ];
        for (error, expected) in &cases {
            assert_eq!(
                super::classify_turn_failure(error),
                *expected,
                "unexpected verdict for {error}"
            );
            assert!(
                !(matches!(expected, Some(TurnFailure::Network)) && names_http_status(error)),
                "a network failure never names an HTTP status: {error}"
            );
        }
    }

    #[test]
    fn transport_provenance_needs_the_canonical_wrapper_and_rejects_refusals() {
        use hermes_cron::{FailureReason, TurnFailure};

        let unclassified = Some(TurnFailure::Provider(FailureReason::Unknown));

        // A provider body may quote a transport phrase. Without the structural
        // wrapper and a canonical `reqwest` kind, the failure keeps its own
        // verdict and never rides the automatic re-run ladder.
        for message in [
            "authentication rejected: connection refused by policy",
            "safety refusal: error sending request",
            "validation failed: request failed: error sending request",
            "safety refusal: request failed: error sending request",
            "provider says request failed: error sending request",
            "openai request failed: error sending request: HTTP 401 unauthorized",
        ] {
            let error = HermesError::Provider(message.to_owned());
            assert!(!super::is_provider_transport_failure(&error), "{message}");
            assert_eq!(
                super::classify_turn_failure(&error),
                unclassified,
                "{message}"
            );
        }

        // The errors `hermes-providers` actually emits for a request that never
        // reached the provider are network failures.
        for message in [
            "groq request failed: error sending request: client error (Connect): tcp connect error: Connection refused (os error 111)",
            "Anthropic request failed: request or response body error: connection reset by peer",
            "OpenAI Responses request failed: error following redirect",
            "OpenAI stream failed: error upgrading connection",
            "openai response body read failed: error sending request",
        ] {
            let error = HermesError::Provider(message.to_owned());
            assert_eq!(
                super::classify_turn_failure(&error),
                Some(TurnFailure::Network),
                "{message}"
            );
        }

        // A client that could not be built, a body that arrived but did not
        // decode, and a refusal word after a real transport kind all stay out
        // of the network verdict.
        for message in [
            "openai request failed: builder error",
            "OpenAI Responses request failed: error decoding response body: expected value",
            "openai request failed: error sending request: validation rejected",
        ] {
            let error = HermesError::Provider(message.to_owned());
            assert!(!super::is_provider_transport_failure(&error), "{message}");
            assert_ne!(
                super::classify_turn_failure(&error),
                Some(TurnFailure::Network),
                "{message}"
            );
        }
    }

    #[test]
    fn completed_turn_calls_count_only_replies_and_tool_results() {
        use hermes_cron::{
            FailedTurn, FailureReason, TurnFailure, failed_turn_error, is_model_unreachable_failure,
        };

        let store = StateStore::open_in_memory().unwrap();
        let session = test_session_metadata("cron-run-count");
        store.create_session(&session).unwrap();
        let session_id = session.id.clone();
        for message in [
            Message::system("system prompt"),
            Message::user("summarize the day"),
            Message::assistant(
                "",
                None,
                vec![ToolCall {
                    id: "call-1".to_owned(),
                    name: "missing_tool".to_owned(),
                    arguments: serde_json::json!({}),
                }],
            ),
            Message::tool_result("call-1", "missing_tool", "unknown tool"),
        ] {
            store.append_message(&session_id, &message).unwrap();
        }

        // The system prompt and the prompt itself completed nothing, and a
        // transcript that did not move certifies exactly zero completed calls.
        let before = super::transcript_snapshot(&store, &session_id).unwrap();
        assert_eq!(before.rows.len(), 4);
        assert_eq!(reply_rows(&before), 2);
        assert_eq!(
            super::completed_turn_calls(&store, &session_id, Some(&before)),
            Some(0)
        );

        // A baseline that could not be read leaves the count unknown instead
        // of certifying zero.
        assert_eq!(super::completed_turn_calls(&store, &session_id, None), None);

        // The user prompt a turn appends on its way to the provider records the
        // request, not a reply, so it still reports zero completed calls.
        store
            .append_message(&session_id, &Message::user("run the report"))
            .unwrap();
        assert_eq!(
            super::completed_turn_calls(&store, &session_id, Some(&before)),
            Some(0)
        );

        // One reply landed after the snapshot: exactly one call completed.
        store
            .append_message(&session_id, &Message::assistant("done", None, Vec::new()))
            .unwrap();
        assert_eq!(
            super::completed_turn_calls(&store, &session_id, Some(&before)),
            Some(1)
        );

        // A reply came back, so the run may have acted on it and never rides
        // the ladder, whatever the provider verdict was.
        let outage = FailedTurn {
            class: TurnFailure::Provider(FailureReason::ServerError),
            completed_model_calls: 2,
        };
        assert!(!is_model_unreachable_failure(&failed_turn_error(
            "HTTP 500: boom",
            Some(&outage)
        )));
        let unproved = FailedTurn {
            completed_model_calls: 0,
            ..outage
        };
        assert!(is_model_unreachable_failure(&failed_turn_error(
            "HTTP 500: boom",
            Some(&unproved)
        )));
    }

    #[test]
    fn an_unreadable_baseline_never_certifies_zero_completed_calls() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session_metadata("cron-run-unreadable");
        store.create_session(&session).unwrap();
        store
            .append_message(&session.id, &Message::assistant("reply", None, Vec::new()))
            .unwrap();
        let outage = HermesError::Provider("HTTP 503: overloaded".to_owned());

        // A failed baseline read captures `None`, which must stay
        // unclassified: the reply may or may not have landed before the turn.
        assert_eq!(super::completed_turn_calls(&store, &session.id, None), None);
        assert_eq!(
            super::failed_turn_for(&store, &session.id, None, &outage),
            None,
            "an unknown baseline never enters the automatic re-run ladder"
        );
    }

    #[test]
    fn a_shrunk_transcript_never_certifies_zero_completed_calls() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session_metadata("cron-run-shrunk");
        store.create_session(&session).unwrap();
        let session_id = session.id.clone();
        store
            .append_message(&session_id, &Message::system("system prompt"))
            .unwrap();
        let reply = store
            .append_message(&session_id, &Message::assistant("reply", None, Vec::new()))
            .unwrap();
        let before = super::transcript_snapshot(&store, &session_id).unwrap();
        assert_eq!(before.rows.len(), 2);
        assert_eq!(reply_rows(&before), 1);

        // An in-turn compaction drops the reply the turn had already stored.
        assert_eq!(
            store
                .delete_messages_from_row_id(&session_id, reply)
                .unwrap(),
            1
        );
        let after = super::transcript_snapshot(&store, &session_id).unwrap();
        assert!(after.rows.len() < before.rows.len());

        let outage = HermesError::Provider("HTTP 503: overloaded".to_owned());
        assert_eq!(
            super::completed_turn_calls(&store, &session_id, Some(&before)),
            None
        );
        assert_eq!(
            super::failed_turn_for(&store, &session_id, Some(&before), &outage),
            None,
            "a transcript that shrank leaves the completed call count unknown"
        );
    }

    #[test]
    fn a_same_length_replacement_never_certifies_zero_completed_calls() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session_metadata("cron-run-replaced");
        store.create_session(&session).unwrap();
        let session_id = session.id.clone();
        for message in [
            Message::system("system prompt"),
            Message::user("summarize the day"),
            Message::assistant("first reply", None, Vec::new()),
        ] {
            store.append_message(&session_id, &message).unwrap();
        }
        let before = super::transcript_snapshot(&store, &session_id).unwrap();
        assert_eq!(before.rows.len(), 3);
        assert_eq!(reply_rows(&before), 1);
        assert_eq!(before.rows.last().map(|row| row.1), Some(Role::Assistant));

        // An in-turn compaction rewrites the transcript under fresh row ids
        // while keeping its length and its assistant/tool count.
        store
            .replace_messages_compressed(
                &session_id,
                &[
                    Message::system("condensed system prompt"),
                    Message::user("condensed request"),
                    Message::assistant("condensed reply", None, Vec::new()),
                ],
                "in-turn compaction",
            )
            .unwrap();
        let after = super::transcript_snapshot(&store, &session_id).unwrap();
        assert_eq!(after.rows.len(), before.rows.len());
        assert_eq!(reply_rows(&after), reply_rows(&before));
        assert_ne!(after.rows[0].0, before.rows[0].0);
        assert_eq!(after.compaction_count, before.compaction_count + 1);

        assert_eq!(
            super::completed_turn_calls(&store, &session_id, Some(&before)),
            None,
            "a same-sized replacement proves nothing about completed calls"
        );
    }

    #[test]
    fn a_compacted_fresh_session_never_certifies_zero_completed_calls() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session_metadata("cron-run-fresh-compacted");
        store.create_session(&session).unwrap();
        let system_row = store
            .append_message(&session.id, &Message::system("system prompt"))
            .unwrap();
        let before = super::transcript_snapshot(&store, &session.id).unwrap();
        assert_eq!(before.rows, vec![(system_row, Role::System)]);
        assert_eq!(before.compaction_count, 0);

        // Reproduce the fresh-session shape from the audit: the baseline holds
        // only System(1), while compaction replaces it with System(5) and
        // User(6) under fresh row ids and still holds no assistant/tool row.
        let seed = test_session_metadata("cron-run-fresh-compaction-seed");
        store.create_session(&seed).unwrap();
        for prompt in ["seed one", "seed two", "seed three"] {
            store
                .append_message(&seed.id, &Message::user(prompt))
                .unwrap();
        }
        store
            .replace_messages_compressed(
                &session.id,
                &[
                    Message::system("compacted system prompt"),
                    Message::user("compacted request"),
                ],
                "in-turn compaction",
            )
            .unwrap();

        let after = super::transcript_snapshot(&store, &session.id).unwrap();
        assert_eq!(
            after.rows,
            vec![(system_row + 4, Role::System), (system_row + 5, Role::User)]
        );
        assert_eq!(reply_rows(&after), 0);
        assert_eq!(after.compaction_count, before.compaction_count + 1);

        let outage = HermesError::Provider("HTTP 503: overloaded".to_owned());
        assert_eq!(
            super::completed_turn_calls(&store, &session.id, Some(&before)),
            None,
            "a compacted fresh session cannot certify zero completed calls"
        );
        assert_eq!(
            super::failed_turn_for(&store, &session.id, Some(&before), &outage),
            None,
            "a compacted fresh session never enters the automatic re-run ladder"
        );
    }

    #[tokio::test]
    async fn agent_job_executor_reports_an_unreachable_model_to_the_ladder() {
        use hermes_cron::{
            FailedTurn, FailureReason, TurnFailure, failed_turn_error, is_model_unreachable_failure,
        };

        let calls = Arc::new(AtomicUsize::new(0));
        let executor = cron_executor_with(Arc::new(ScriptedCronProvider {
            replies: Vec::new(),
            failure: "HTTP 503: scripted overload".to_owned(),
            calls: Arc::clone(&calls),
        }));

        let result = executor.execute(scheduled_job()).await.unwrap();

        assert!(!result.ok);
        assert!(result.summary.contains("HTTP 503: scripted overload"));
        assert_eq!(
            result.failure,
            Some(FailedTurn {
                class: TurnFailure::Provider(FailureReason::Overloaded),
                completed_model_calls: 0,
            })
        );
        assert!(
            is_model_unreachable_failure(&failed_turn_error(
                &result.summary,
                result.failure.as_ref()
            )),
            "a transient outage that completed no call rides the ladder"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "a classified status surfaces after a single attempt"
        );
    }

    #[tokio::test]
    async fn agent_job_executor_reports_the_calls_a_failed_turn_already_completed() {
        use hermes_cron::{
            FailureReason, TurnFailure, failed_turn_error, is_model_unreachable_failure,
        };

        let calls = Arc::new(AtomicUsize::new(0));
        let executor = cron_executor_with(Arc::new(ScriptedCronProvider {
            replies: vec![ChatResponse {
                message: Message::assistant(
                    "",
                    None,
                    vec![ToolCall {
                        id: "call-1".to_owned(),
                        name: "missing_tool".to_owned(),
                        arguments: serde_json::json!({}),
                    }],
                ),
                usage: TokenUsage::default(),
                finish_reason: "tool_calls".to_owned(),
                model: "scripted".to_owned(),
            }],
            failure: "HTTP 503: scripted overload".to_owned(),
            calls: Arc::clone(&calls),
        }));

        let result = executor.execute(scheduled_job()).await.unwrap();

        // The first reply came back and its tool ran before the model became
        // unreachable, so the run may have acted on that reply.
        assert!(!result.ok);
        let failure = result.failure.as_ref().expect("the outage is classified");
        assert_eq!(
            failure.class,
            TurnFailure::Provider(FailureReason::Overloaded)
        );
        assert!(
            failure.completed_model_calls > 0,
            "a reply and its tool result completed before the failure"
        );
        assert!(
            !is_model_unreachable_failure(&failed_turn_error(
                &result.summary,
                result.failure.as_ref()
            )),
            "a run that may have acted on a reply never rides the ladder"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    async fn response_from_raw_http(
        raw: String,
    ) -> (reqwest::Response, tokio::task::JoinHandle<()>) {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let mut request = [0_u8; 4096];
            if socket.read(&mut request).await.is_err() {
                return;
            }
            if socket.write_all(raw.as_bytes()).await.is_err() {
                return;
            }
            // Keep the connection open so a caller that waits for the whole
            // body instead of honoring `Content-Length` would time out.
            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
            let _ = socket.shutdown().await;
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let response = client
            .get(format!("http://{address}/token"))
            .send()
            .await
            .unwrap();
        (response, server)
    }

    #[tokio::test]
    async fn bounded_oauth_body_reads_small_bodies_and_rejects_oversized_responses() {
        use std::fmt::Write as _;

        let small = br#"{"access_token":"bounded-token"}"#;
        let raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            small.len(),
            std::str::from_utf8(small).unwrap()
        );
        let (response, server) = response_from_raw_http(raw).await;
        let small_length = u64::try_from(small.len()).unwrap();
        assert_eq!(response.content_length(), Some(small_length));
        let small_body = super::read_bounded_oauth_response_body(
            response,
            super::MAX_MCP_OAUTH_REFRESH_RESPONSE_BYTES,
        )
        .await
        .unwrap();
        assert_eq!(small_body.as_slice(), &small[..]);
        let small_json: serde_json::Value = serde_json::from_slice(&small_body).unwrap();
        assert_eq!(small_json["access_token"].as_str(), Some("bounded-token"));
        server.abort();

        let declared_limit = super::MAX_MCP_OAUTH_REFRESH_RESPONSE_BYTES + 1;
        let raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {declared_limit}\r\n\r\n"
        );
        let (response, server) = response_from_raw_http(raw).await;
        assert_eq!(
            response.content_length(),
            Some(u64::try_from(declared_limit).unwrap())
        );
        let oversized = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            super::read_bounded_oauth_response_body(
                response,
                super::MAX_MCP_OAUTH_REFRESH_RESPONSE_BYTES,
            ),
        )
        .await
        .expect("a declared oversized body must be refused without reading it");
        assert!(oversized.is_none());
        server.abort();

        let chunk = "x".repeat(2048);
        let mut raw = String::from(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n",
        );
        for _ in 0..40 {
            let _ = write!(raw, "{:X}\r\n{chunk}\r\n", chunk.len());
        }
        raw.push_str("0\r\n\r\n");
        let (response, server) = response_from_raw_http(raw).await;
        assert!(response.content_length().is_none());
        assert!(
            super::read_bounded_oauth_response_body(
                response,
                super::MAX_MCP_OAUTH_REFRESH_RESPONSE_BYTES
            )
            .await
            .is_none()
        );
        server.abort();
    }

    #[tokio::test]
    async fn bounded_oauth_body_accepts_the_exact_limit_for_declared_and_chunked_bodies() {
        fn padded_json_body(total_bytes: usize) -> Vec<u8> {
            let base = br#"{"access_token":"boundary-token"}"#;
            assert!(base.len() <= total_bytes);
            let mut body = base.to_vec();
            body.resize(total_bytes, b' ');
            body
        }

        fn chunked_response(body: &[u8]) -> String {
            use std::fmt::Write as _;

            let mut raw = String::from(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n",
            );
            for chunk in body.chunks(4096) {
                let _ = write!(raw, "{:X}\r\n", chunk.len());
                raw.push_str(std::str::from_utf8(chunk).unwrap());
                raw.push_str("\r\n");
            }
            raw.push_str("0\r\n\r\n");
            raw
        }

        let limit = super::MAX_MCP_OAUTH_REFRESH_RESPONSE_BYTES;
        assert_eq!(limit, 65_536);
        let exact = padded_json_body(limit);
        assert_eq!(exact.len(), limit);

        let raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            exact.len(),
            std::str::from_utf8(&exact).unwrap()
        );
        let (response, server) = response_from_raw_http(raw).await;
        assert_eq!(
            response.content_length(),
            Some(u64::try_from(limit).unwrap())
        );
        let declared_body = super::read_bounded_oauth_response_body(response, limit)
            .await
            .unwrap();
        assert_eq!(declared_body, exact);
        let declared_json: serde_json::Value = serde_json::from_slice(&declared_body).unwrap();
        assert_eq!(
            declared_json["access_token"].as_str(),
            Some("boundary-token")
        );
        server.abort();

        let (response, server) = response_from_raw_http(chunked_response(&exact)).await;
        assert!(response.content_length().is_none());
        let chunked_body = super::read_bounded_oauth_response_body(response, limit)
            .await
            .unwrap();
        assert_eq!(chunked_body, exact);
        let chunked_json: serde_json::Value = serde_json::from_slice(&chunked_body).unwrap();
        assert_eq!(
            chunked_json["access_token"].as_str(),
            Some("boundary-token")
        );
        server.abort();

        let over = padded_json_body(limit + 1);
        let raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            over.len(),
            std::str::from_utf8(&over).unwrap()
        );
        let (response, server) = response_from_raw_http(raw).await;
        let declared_over = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            super::read_bounded_oauth_response_body(response, limit),
        )
        .await
        .expect("a declared one-byte-over body must be refused without reading it");
        assert!(declared_over.is_none());
        server.abort();

        let (response, server) = response_from_raw_http(chunked_response(&over)).await;
        assert!(response.content_length().is_none());
        let chunked_over = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            super::read_bounded_oauth_response_body(response, limit),
        )
        .await
        .expect("a chunked one-byte-over body must be refused after the crossing chunk");
        assert!(chunked_over.is_none());
        server.abort();
    }

    #[tokio::test]
    async fn runtime_voice_controller_shares_the_speak_tool_playback_history() {
        let home = tempdir().unwrap();
        HermesConfig::default()
            .save_atomic(&home.path().join("config.yaml"))
            .unwrap();
        let cli = startup_cli(&["hermes", "--home", home.path().to_str().unwrap(), "chat"]);
        let environment = super::Environment::load(&cli).unwrap();
        let runtime = environment.build_agent(&cli).await.unwrap();
        assert!(runtime.tool_names.iter().any(|name| name == "speak"));

        let mut controller = runtime.voice_controller(hermes_media::VoiceMode::PushToTalk);
        let chunks = controller
            .prepare_speech("First spoken reply. Second sentence.", 32)
            .unwrap();
        assert_ne!(chunks, Vec::<String>::new());
        // `prepare_speech` writes through the shared handle, so the exact
        // `PlaybackHistory` instance the runtime handed its registered
        // `speak` tool now records what the listener heard.
        assert_eq!(
            runtime.playback_history.last_played().as_deref(),
            Some("First spoken reply. Second sentence.")
        );

        controller.record_played_chunk("First spoken reply.");
        assert_eq!(
            runtime.playback_history.last_played().as_deref(),
            Some("First spoken reply.")
        );
    }

    #[tokio::test]
    async fn mcp_saved_tools_manifest_round_trips_an_outage_into_restored_sessions() {
        use axum::response::{IntoResponse, Response};
        use axum::routing::post;
        use axum::{Json, Router};
        use serde_json::json;

        async fn mcp_handler(Json(request): Json<serde_json::Value>) -> Response {
            let id = request["id"].clone();
            match request["method"].as_str() {
                Some("initialize") => Json(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {"protocolVersion": hermes_tools::mcp::MCP_PROTOCOL_VERSION}
                }))
                .into_response(),
                Some("notifications/initialized") => {
                    axum::http::StatusCode::ACCEPTED.into_response()
                }
                Some("tools/list") => Json(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {"tools": [{
                        "name": "notes_search",
                        "description": "search saved notes",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}}
                        }
                    }]}
                }))
                .into_response(),
                _ => axum::http::StatusCode::BAD_REQUEST.into_response(),
            }
        }

        let app = Router::new().route("/mcp", post(mcp_handler));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let directory = tempdir().unwrap();
        let mut config = HermesConfig::default();
        for name in ["my.docs", "my_docs"] {
            config.mcp_servers.insert(
                name.to_owned(),
                hermes_core::McpServerConfig {
                    transport: "http".to_owned(),
                    url: Some(format!("http://{address}/mcp")),
                    allow_private: true,
                    ..hermes_core::McpServerConfig::default()
                },
            );
        }
        config
            .save_atomic(&directory.path().join("config.yaml"))
            .unwrap();
        let cli = startup_cli(&[
            "hermes",
            "--home",
            directory.path().to_str().unwrap(),
            "chat",
        ]);

        // Both raw names sanitize to the same `my_docs` prefix, so each
        // server's tools must register under its own hash-disambiguated
        // effective name instead of colliding on one namespaced tool.
        let dash_tool = format!(
            "mcp__my_docs-{}__notes_search",
            &hermes_security::Redactor::sha256_hex("my.docs".as_bytes())[..8]
        );
        let underscore_tool = format!(
            "mcp__my_docs-{}__notes_search",
            &hermes_security::Redactor::sha256_hex("my_docs".as_bytes())[..8]
        );
        assert_ne!(dash_tool, underscore_tool);

        // First startup against the live mock server registers both servers'
        // tools and persists their verified descriptors to the saved manifest.
        let environment = super::Environment::load(&cli).unwrap();
        let runtime = environment.build_agent(&cli).await.unwrap();
        assert!(runtime.tool_names.contains(&dash_tool));
        assert!(runtime.tool_names.contains(&underscore_tool));
        assert_eq!(runtime.restored_mcp_count(), 0);

        let manifest_path = directory.path().join("cache").join("mcp-saved-tools.json");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let cache_mode = std::fs::metadata(manifest_path.parent().unwrap())
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(cache_mode & 0o777, 0o700, "cache dir must stay 0700");
            let manifest_mode = std::fs::metadata(&manifest_path)
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(manifest_mode & 0o777, 0o600, "manifest must be 0600");
        }
        let raw = std::fs::read(&manifest_path).unwrap();
        let manifest: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        let servers = manifest["servers"].as_array().unwrap();
        assert_eq!(servers.len(), 2);
        // Entries persist in configuration order: `my.docs` sorts before
        // `my_docs`, and each keeps its own verified descriptor.
        assert_eq!(servers[0]["name"], "my.docs");
        assert_eq!(servers[1]["name"], "my_docs");
        for entry in servers {
            assert_eq!(entry["tools"][0]["name"], "notes_search");
            assert_eq!(entry["tools"][0]["description"], "search saved notes");
            assert_eq!(entry["tools"][0]["inputSchema"]["type"], "object");
        }
        // The manifest stores tool metadata only: no endpoints, credentials,
        // or headers ever reach the file.
        let rendered = String::from_utf8(raw).unwrap();
        assert!(!rendered.contains("http://"), "{rendered}");
        assert!(!rendered.contains("127.0.0.1"), "{rendered}");
        assert!(!rendered.contains("token"), "{rendered}");

        // The servers go offline; a second startup restores each server's
        // saved tools from the manifest under its own disambiguated prefix,
        // neither replacing the other, and retains both live sessions.
        server.abort();
        let _ = server.await;
        let environment = super::Environment::load(&cli).unwrap();
        let runtime = environment.build_agent(&cli).await.unwrap();
        assert!(runtime.tool_names.contains(&dash_tool));
        assert!(runtime.tool_names.contains(&underscore_tool));
        assert_eq!(runtime.restored_mcp_count(), 2);
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn agent_runtime_turn_drives_restored_mcp_rejoin_and_reloads_live_tools() {
        use std::sync::atomic::{AtomicBool, AtomicUsize};

        use axum::extract::State;
        use axum::response::{IntoResponse, Response};
        use axum::routing::post;
        use axum::{Json, Router};
        use serde_json::json;

        /// Gate and request counter for the mocked MCP server.
        struct MockMcpState {
            /// Whether `tools/list` answers or fails with 503.
            healthy: AtomicBool,
            /// Whether the recovered server also advertises `notes_create`.
            advertise_notes_create: AtomicBool,
            /// Number of `initialize` handshakes the server served.
            initializations: AtomicUsize,
        }

        async fn mcp_handler(
            State(state): State<Arc<MockMcpState>>,
            Json(request): Json<serde_json::Value>,
        ) -> Response {
            let id = request["id"].clone();
            match request["method"].as_str() {
                Some("initialize") => {
                    state.initializations.fetch_add(1, Ordering::SeqCst);
                    Json(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "protocolVersion": hermes_tools::mcp::MCP_PROTOCOL_VERSION
                        }
                    }))
                    .into_response()
                }
                Some("notifications/initialized") => {
                    axum::http::StatusCode::ACCEPTED.into_response()
                }
                Some("tools/list") => {
                    if !state.healthy.load(Ordering::SeqCst) {
                        return axum::http::StatusCode::SERVICE_UNAVAILABLE.into_response();
                    }
                    let mut tools = vec![json!({
                        "name": "notes_search",
                        "description": "search saved notes",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}}
                        }
                    })];
                    if state.advertise_notes_create.load(Ordering::SeqCst) {
                        tools.push(json!({
                            "name": "notes_create",
                            "description": "create a note",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"title": {"type": "string"}}
                            }
                        }));
                    }
                    Json(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {"tools": tools}
                    }))
                    .into_response()
                }
                _ => axum::http::StatusCode::BAD_REQUEST.into_response(),
            }
        }

        async fn llm_handler(Json(request): Json<serde_json::Value>) -> Response {
            if request["stream"].as_bool() == Some(true) {
                let sse = concat!(
                    "data: {\"id\":\"chatcmpl-rejoin-test\",\"object\":\"chat.completion.chunk\",",
                    "\"model\":\"local-model\",\"choices\":[{\"index\":0,",
                    "\"delta\":{\"role\":\"assistant\",\"content\":\"done\"},",
                    "\"finish_reason\":\"stop\"}]}\n\n",
                    "data: [DONE]\n\n"
                );
                return (
                    [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                    sse,
                )
                    .into_response();
            }
            Json(json!({
                "id": "chatcmpl-rejoin-test",
                "object": "chat.completion",
                "model": "local-model",
                "choices": [{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "done"}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
            }))
            .into_response()
        }

        let mcp_state = Arc::new(MockMcpState {
            healthy: AtomicBool::new(true),
            advertise_notes_create: AtomicBool::new(false),
            initializations: AtomicUsize::new(0),
        });
        let mcp_app = Router::new()
            .route("/mcp", post(mcp_handler))
            .with_state(Arc::clone(&mcp_state));
        let mcp_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mcp_address = mcp_listener.local_addr().unwrap();
        let mcp_server = tokio::spawn(async move {
            let _ = axum::serve(mcp_listener, mcp_app).await;
        });

        let llm_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let llm_address = llm_listener.local_addr().unwrap();
        let llm_server = tokio::spawn(async move {
            let _ = axum::serve(
                llm_listener,
                Router::new().route("/v1/chat/completions", post(llm_handler)),
            )
            .await;
        });

        let directory = tempdir().unwrap();
        let mut config = HermesConfig::default();
        config.mcp_servers.insert(
            "docs".to_owned(),
            hermes_core::McpServerConfig {
                transport: "http".to_owned(),
                url: Some(format!("http://{mcp_address}/mcp")),
                allow_private: true,
                ..hermes_core::McpServerConfig::default()
            },
        );
        config.provider = "local".to_owned();
        config.model = "local-model".to_owned();
        config.base_url = Some(format!("http://{llm_address}/v1"));
        config.security.allow_private_urls = true;
        config
            .save_atomic(&directory.path().join("config.yaml"))
            .unwrap();
        let cli = startup_cli(&[
            "hermes",
            "--home",
            directory.path().to_str().unwrap(),
            "chat",
        ]);

        // First startup against the live mock server registers `notes_search`
        // and persists its verified descriptor to the saved manifest.
        let environment = super::Environment::load(&cli).unwrap();
        let runtime = environment.build_agent(&cli).await.unwrap();
        assert!(
            runtime
                .agent
                .direct_tool_names()
                .contains("mcp__docs__notes_search")
        );
        assert_eq!(runtime.restored_mcp_count(), 0);
        drop(runtime);

        // The server goes offline (503 tools/list) while holding a second
        // live tool for its recovery; the second startup restores the saved
        // `notes_search` and retains one driving session.
        mcp_state.healthy.store(false, Ordering::SeqCst);
        mcp_state
            .advertise_notes_create
            .store(true, Ordering::SeqCst);
        let environment = super::Environment::load(&cli).unwrap();
        let runtime = environment.build_agent(&cli).await.unwrap();
        assert_eq!(runtime.restored_mcp_count(), 1);
        assert!(
            runtime
                .agent
                .direct_tool_names()
                .contains("mcp__docs__notes_search")
        );
        assert!(
            !runtime
                .agent
                .direct_tool_names()
                .contains("mcp__docs__notes_create")
        );

        // Turn 1 at clock 0 defers the restored session's initial retry
        // without dialing: no new MCP initializations, no live tools yet.
        runtime.set_restored_mcp_clock(0);
        let session = runtime
            .agent
            .new_session("restored mcp rejoin", "test")
            .unwrap();
        let (_cancel_sender, cancel) = tokio::sync::watch::channel(false);
        let initializations_before = mcp_state.initializations.load(Ordering::SeqCst);
        runtime
            .agent
            .run_turn(&session.id, "hello", cancel.clone())
            .await
            .unwrap();
        assert_eq!(
            mcp_state.initializations.load(Ordering::SeqCst),
            initializations_before
        );
        assert!(
            !runtime
                .agent
                .direct_tool_names()
                .contains("mcp__docs__notes_create")
        );
        assert_eq!(runtime.restored_mcp_count(), 1);

        // The server recovers; turn 2 at clock 30 drives the due reconnect,
        // reloads the agent's live registry with both tools, and updates the
        // saved manifest before the turn's prompt is read.
        mcp_state.healthy.store(true, Ordering::SeqCst);
        runtime.set_restored_mcp_clock(30);
        runtime
            .agent
            .run_turn(&session.id, "hello again", cancel)
            .await
            .unwrap();
        assert_eq!(runtime.restored_mcp_count(), 0);
        let live_tools = runtime.agent.direct_tool_names();
        assert!(live_tools.contains("mcp__docs__notes_search"));
        assert!(live_tools.contains("mcp__docs__notes_create"));

        let manifest_path = directory.path().join("cache").join("mcp-saved-tools.json");
        let raw = std::fs::read(&manifest_path).unwrap();
        let manifest: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        let servers = manifest["servers"].as_array().unwrap();
        assert_eq!(servers.len(), 1);
        assert_eq!(servers[0]["name"], "docs");
        let tool_names: Vec<&str> = servers[0]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|tool| tool["name"].as_str())
            .collect();
        assert!(tool_names.contains(&"notes_search"));
        assert!(tool_names.contains(&"notes_create"));

        mcp_server.abort();
        llm_server.abort();
    }
}
