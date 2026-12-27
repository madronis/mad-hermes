//! Extended CLI subcommands wiring `hermes-ecosystem`, `hermes-media`,
//! `hermes-platforms`, and the React 19 web dashboard.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use hermes_core::{HermesError, HermesResult, McpServerConfig, SecretScope};
use hermes_ecosystem::evolve::{
    EVOLVE_BIN_ENV, EvolveBridgeConfig, EvolveRunOutcome, EvolveSubcommand, resolve_evolve_binary,
    run_evolve,
};
use hermes_ecosystem::skills_hub::MAX_SKILL_SCAN_FILE_BYTES;
use hermes_ecosystem::{
    BatchRunner, EvalRunner, HomeImporter, ImportApplyReport, ImportDisposition, ImportItem,
    ImportOptions, KanbanColumn, KanbanPriority, KanbanStore, OAuthClient, OAuthConfig,
    PluginGuard, PluginManager, ReleaseManifest, SemVer, SignatureStatus, SkillAuditVerdict,
    SkillHubEntry, SkillHubSource, SkillLockFile, SkillSecurityScanner, SkillsHubClient,
    UpdateChecker, UpdateDecision, WorktreeManager, clear_tokens, current_release_target,
    load_tokens, parse_ed25519_public_key_hex, refuse_revoked_entry, revoked_identifier_notice,
};
use hermes_gateway::PlatformAdapter;
use hermes_media::{
    AudioFormat, DEFAULT_TTS_CHUNK_CHARS, VadConfig, VoiceMode, VoiceModeController,
    split_tts_sentences,
};
use hermes_platforms::{
    DeliveryLedger, MAX_LEDGER_ENTRIES, MatrixAdapter, MatrixConfig, MattermostAdapter,
    MattermostConfig, MsGraphAdapter, MsGraphConfig, NtfyAdapter, NtfyConfig, PlatformDescriptor,
    PlatformRegistry, SignalAdapter, SignalConfig, WhatsAppAdapter, WhatsAppConfig,
};
use hermes_security::{PairingGate, SsrfPolicy};
use hermes_skills::{
    HubSearchSource, HubSkillMeta, HubTrustLevel, IdentifierRegistry, SharedHubSearchSource,
    is_short_name, registry_from_identifier, short_name_refusal, source_refusal_notice,
    trimmed_identifier, unified_search, unsearched_registry, unsearched_source_notice,
};
use hermes_tools::mcp_oauth::{
    OAuthCoordinator, OAuthTokenScope, validate_client_redirect_uri,
    validate_oauth_start_preflight, verify_pkce_s256,
};
use hermes_tools::{
    CONNECTOR_MCP_TIMEOUT_SECS, CONNECTOR_READ_TIMEOUT_SECS, CONNECTOR_SIGN_IN_MESSAGE,
    ConnectorReadError, ConnectorSettings, HttpHostedConnectorTransport, MCP_CONNECTOR_PREFIX,
    McpClient, McpTrust, classify_mcp_read_tool, mcp_result_payload, mcp_server_not_found,
    mcp_tool_is_paid, mcp_tool_offered, mcp_transport_failure, normalize_mcp_trust,
    profile_run_elsewhere_refusal, read_hosted_connector,
};
use serde_json::{Map, Value, json};

use crate::app::{
    Environment, build_mcp_transport_client_for_read, canonical_workspace, resolve_home,
    resolve_web_dist_dir,
};
use crate::commands::{format_time, serializable_redacted, serve_gateway};
use crate::output::{Printer, redact_display_text, redact_value};
use crate::{
    AuthCommand, Cli, ConnectorsCommand, EvalCommand, EvolveCommand, ImportArguments,
    KanbanCommand, PluginsCommand, SkillHubSourceArgument, SkillsHubCommand, UpdateCommand,
    VoiceCommand, WebCommand, WorktreeCommand,
};

/// Maximum permitted size for a local release manifest JSON file (1 MiB).
const MAX_UPDATE_MANIFEST_BYTES: u64 = 1024 * 1024;

/// Render one delegated child row for the interactive `/agents` summary.
///
/// A queued child has no elapsed timer and names why it is waiting. A running
/// child reports the API-call count the live snapshot carries, never a made-up
/// placeholder from its message count. The row is numbered by the task's own
/// dispatch index, the one a seeded interactive dispatch preserved.
pub(crate) fn agent_status_line(row: &Value, fallback_index: usize) -> String {
    let status = string_field(row, "status").unwrap_or("running");
    let index = row
        .get("task_index")
        .and_then(Value::as_u64)
        .and_then(|index| usize::try_from(index).ok())
        .map_or(fallback_index + 1, |index| index + 1);
    let label = string_field(row, "label")
        .or_else(|| string_field(row, "goal"))
        .or_else(|| string_field(row, "child_session_id"))
        .unwrap_or("subagent");
    let api_calls = row.get("api_calls").and_then(Value::as_u64).map_or_else(
        || "api calls: ?".to_owned(),
        |calls| format!("api calls: {calls}"),
    );
    if matches!(status, "queued" | "waiting" | "spawn_requested") {
        let reason = string_field(row, "reason").unwrap_or("waiting for a worker slot");
        return format!("#{index} {label} [queued] {reason}");
    }
    if matches!(
        status,
        "cancelled" | "interrupted" | "never_started" | "refused"
    ) {
        let reason = string_field(row, "reason")
            .or_else(|| string_field(row, "error"))
            .unwrap_or("never started");
        return format!("#{index} {label} [{status}] {reason}");
    }
    let doing = string_field(row, "current_tool")
        .or_else(|| string_field(row, "last_tool"))
        .unwrap_or("between turns");
    let idle = row
        .get("seconds_since_activity")
        .and_then(Value::as_f64)
        .filter(|seconds| seconds.is_finite())
        .map_or_else(String::new, |seconds| format!(", idle {seconds:.0}s"));
    format!("#{index} {label} [{status}] {api_calls}, {doing}{idle}")
}

/// Keep only the live delegation rows whose parent session belongs to
/// `lineage` (the active session and its compression ancestors), so `/agents`
/// reports the active conversation's fan-out and never another session's.
pub(crate) fn filter_agent_rows_to_lineage(rows: Vec<Value>, lineage: &[String]) -> Vec<Value> {
    rows.into_iter()
        .filter(|row| {
            row.get("parent_session_id")
                .and_then(Value::as_str)
                .is_some_and(|parent| lineage.iter().any(|id| id == parent))
        })
        .collect()
}

/// One live row's trimmed status, defaulting to `running` like the row line.
fn row_status(row: &Value) -> &str {
    string_field(row, "status").unwrap_or("running")
}

/// Display rank of one live row: running work first, then queued, then
/// everything settled.
fn agent_row_rank(status: &str) -> u8 {
    if status == "running" {
        0
    } else if matches!(status, "queued" | "waiting" | "spawn_requested") {
        1
    } else {
        2
    }
}

/// One live row's run start in Unix seconds; unknown reads as newest.
fn row_started_at(row: &Value) -> f64 {
    row.get("started_at")
        .and_then(Value::as_f64)
        .filter(|started| started.is_finite())
        .unwrap_or(f64::MAX)
}

/// One live row's dispatch position; unknown reads as last.
fn row_task_index(row: &Value) -> usize {
    row.get("task_index")
        .and_then(Value::as_u64)
        .and_then(|index| usize::try_from(index).ok())
        .unwrap_or(usize::MAX)
}

/// One live row's child identity, for a deterministic final tie-break.
fn row_child_id(row: &Value) -> &str {
    row.get("child_session_id")
        .and_then(Value::as_str)
        .unwrap_or_default()
}

/// Render the `/agents` summary from the live delegation snapshot and the
/// conversation's recently failed durable delegation tasks.
///
/// Rows are ordered before the display cap: running work first, then queued,
/// then the settled rows chronologically, so live work is never truncated
/// away by older finished rows. The failed lines say why each task ended (a
/// never-started task carries its refusal reason), newest failure first.
pub(crate) fn agents_summary(
    rows: &[Value],
    failures: &[hermes_storage::FailedDelegation],
    limit: usize,
) -> String {
    let running = rows
        .iter()
        .filter(|row| agent_row_rank(row_status(row)) == 0)
        .count();
    let queued = rows
        .iter()
        .filter(|row| agent_row_rank(row_status(row)) == 1)
        .count();
    let finished = rows
        .iter()
        .filter(|row| agent_row_rank(row_status(row)) == 2)
        .count();
    let mut ordered: Vec<&Value> = rows.iter().collect();
    ordered.sort_by(|left, right| {
        agent_row_rank(row_status(left))
            .cmp(&agent_row_rank(row_status(right)))
            .then_with(|| row_started_at(left).total_cmp(&row_started_at(right)))
            .then_with(|| row_task_index(left).cmp(&row_task_index(right)))
            .then_with(|| row_child_id(left).cmp(row_child_id(right)))
    });
    let lines: Vec<String> = ordered
        .into_iter()
        .take(limit.max(1))
        .enumerate()
        .map(|(index, row)| agent_status_line(row, index))
        .collect();
    let mut summary = format!("Subagents: {running} running, {queued} queued");
    if finished > 0 {
        let _ = std::fmt::Write::write_fmt(&mut summary, format_args!(", {finished} finished"));
    }
    if lines.is_empty() && failures.is_empty() {
        summary.push_str("; no active delegated work");
    } else {
        if !lines.is_empty() {
            summary.push_str(": ");
            summary.push_str(&lines.join("; "));
        }
        if !failures.is_empty() {
            summary.push_str("\nRecent failures:");
            for failed in failures.iter().take(limit.max(1)) {
                let line = crate::delegation_notices::failed_delegation_line(failed, 0);
                let _ = std::fmt::Write::write_fmt(&mut summary, format_args!("\n  {line}"));
            }
        }
    }
    summary
}

fn string_field<'a>(row: &'a Value, key: &str) -> Option<&'a str> {
    row.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

/// Environment variable naming the packaged optional-skills directory,
/// mirroring the private `hermes_ecosystem` constant.
const OPTIONAL_SKILLS_ENV: &str = "HERMES_OPTIONAL_SKILLS";

/// Resolve the official skills-hub optional-skills directory:
/// `HERMES_OPTIONAL_SKILLS` keeps precedence, then the `share/hermes`
/// tree installed next to the release binary is used when the variable
/// is unset or blank.
fn resolve_optional_skills_dir() -> Option<PathBuf> {
    match std::env::var_os(OPTIONAL_SKILLS_ENV) {
        Some(value)
            if !value.is_empty() && value.to_str().is_some_and(|raw| !raw.trim().is_empty()) =>
        {
            Some(PathBuf::from(value))
        }
        _ => hermes_core::paths::installed_share_asset_dir("optional-skills"),
    }
}

/// Maximum permitted size for a single local skill file, matching directory scans (16 MiB).
const MAX_AUDIT_SKILL_FILE_BYTES: u64 = MAX_SKILL_SCAN_FILE_BYTES as u64;

/// Maximum number of static asset directory entries inspected per web status report.
const MAX_WEB_ASSET_ENTRIES: usize = 10_000;

/// Well-known OAuth provider names checked when `hermes auth status` is invoked without a provider.
const DEFAULT_OAUTH_PROVIDERS: [&str; 5] = ["openai", "anthropic", "github", "google", "microsoft"];

/// Default hosted connector portal origin.
const DEFAULT_CONNECTORS_PORTAL_ORIGIN: &str = "https://portal.nousresearch.com";

/// Secret keys accepted as the owner's portal access token, in precedence order.
///
/// Provider inference keys are deliberately excluded: they are not portal
/// session bearers and must never be sent to the connector origin.
const CONNECTOR_TOKEN_KEYS: [&str; 2] = ["NOUS_ACCESS_TOKEN", "HERMES_NOUS_ACCESS_TOKEN"];

/// One connector call's stdout document and process exit code.
struct ConnectorCallOutcome {
    exit_code: u8,
    payload: Value,
}

/// Run `hermes connectors` for the command dispatcher, writing the JSON document
/// through the shared printer.
pub(crate) async fn run_connectors(
    cli: &Cli,
    command: &ConnectorsCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let outcome = connector_call_outcome(cli, command).await;
    printer.value(&outcome.payload)?;
    if outcome.exit_code == 0 {
        return Ok(());
    }
    let code = outcome
        .payload
        .pointer("/error/code")
        .and_then(Value::as_str)
        .unwrap_or("READ_FAILED");
    Err(HermesError::Tool(format!(
        "connector read failed ({code}); see the JSON output"
    )))
}

/// Run `hermes connectors call` with the exact stdout and exit-code contract.
///
/// Exactly one JSON document reaches stdout. The main entry point uses this
/// path so a required sign-in can return exit `3` without the generic error
/// renderer writing a second document to stderr.
pub(crate) async fn run_connectors_cli(
    cli: &Cli,
    command: &ConnectorsCommand,
    output: &mut dyn Write,
) -> u8 {
    let outcome = connector_call_outcome(cli, command).await;
    if serde_json::to_writer(&mut *output, &outcome.payload).is_err()
        || output.write_all(b"\n").is_err()
    {
        return 1;
    }
    outcome.exit_code
}

async fn connector_call_outcome(cli: &Cli, command: &ConnectorsCommand) -> ConnectorCallOutcome {
    let ConnectorsCommand::Call(arguments) = command;
    let fallback_scope = SecretScope::in_memory();
    let Ok(home) = resolve_home(cli) else {
        return read_failed_outcome(&fallback_scope);
    };
    if let Some(refusal) = profile_run_elsewhere_refusal(&home) {
        return connector_error_outcome(
            ConnectorReadError::new("PROFILE_RUNS_ELSEWHERE", refusal),
            &fallback_scope,
        );
    }
    let Ok(environment) = Environment::load(cli) else {
        return read_failed_outcome(&fallback_scope);
    };
    let secrets = Arc::clone(&environment.secrets);
    let expired = Arc::new(AtomicBool::new(false));
    let work_expired = Arc::clone(&expired);
    let connector = arguments.connector.clone();
    let tool = arguments.tool.clone();
    let call_args = arguments.call_args.clone();
    let work = async {
        if let Some(server_name) = connector.strip_prefix(MCP_CONNECTOR_PREFIX) {
            read_mcp_connector(&environment, server_name, &tool, call_args, &work_expired).await
        } else {
            read_hosted_for_cli(&environment, &connector, &tool, call_args, &work_expired).await
        }
    };
    let result = tokio::select! {
        result = work => result,
        () = tokio::time::sleep(Duration::from_secs(CONNECTOR_READ_TIMEOUT_SECS)) => {
            expired.store(true, Ordering::SeqCst);
            Err(ConnectorReadError::new(
                "TIMEOUT",
                format!(
                    "{connector} did not answer within {CONNECTOR_READ_TIMEOUT_SECS} seconds."
                ),
            ))
        }
    };
    match result {
        Ok(payload) => ConnectorCallOutcome {
            exit_code: 0,
            payload,
        },
        Err(error) => connector_error_outcome(error, &secrets),
    }
}

fn read_failed_outcome(secrets: &SecretScope) -> ConnectorCallOutcome {
    connector_error_outcome(
        ConnectorReadError::new("READ_FAILED", "The connector read failed."),
        secrets,
    )
}

fn connector_error_outcome(
    error: ConnectorReadError,
    secrets: &SecretScope,
) -> ConnectorCallOutcome {
    let error = error.redacted(secrets);
    ConnectorCallOutcome {
        exit_code: error.exit_code(),
        payload: error.payload(),
    }
}

async fn read_hosted_for_cli(
    environment: &Environment,
    connector: &str,
    tool: &str,
    arguments: Value,
    expired: &Arc<AtomicBool>,
) -> Result<Value, ConnectorReadError> {
    let settings = ConnectorSettings::from_config(&environment.config);
    settings.check_connector(connector)?;
    let Some(token) = hosted_access_token(&environment.secrets) else {
        return Err(ConnectorReadError::sign_in(
            "SIGN_IN_REQUIRED",
            CONNECTOR_SIGN_IN_MESSAGE,
        ));
    };
    let origin = hosted_portal_origin();
    let transport = HttpHostedConnectorTransport::new(&origin, token.as_str())?;
    read_hosted_connector(
        connector,
        tool,
        arguments,
        &settings,
        &transport,
        expired,
        &environment.secrets,
    )
    .await
}

fn hosted_access_token(secrets: &SecretScope) -> Option<zeroize::Zeroizing<String>> {
    for key in CONNECTOR_TOKEN_KEYS {
        if let Some(token) = secrets.get(key)
            && !token.trim().is_empty()
        {
            return Some(token);
        }
    }
    None
}

fn hosted_portal_origin() -> String {
    for key in ["HERMES_PORTAL_BASE_URL", "NOUS_PORTAL_BASE_URL"] {
        if let Ok(value) = std::env::var(key) {
            let value = value.trim().trim_end_matches('/');
            if !value.is_empty() {
                return value.to_owned();
            }
        }
    }
    DEFAULT_CONNECTORS_PORTAL_ORIGIN.to_owned()
}

async fn read_mcp_connector(
    environment: &Environment,
    server_name: &str,
    tool_name: &str,
    arguments: Value,
    expired: &Arc<AtomicBool>,
) -> Result<Value, ConnectorReadError> {
    if let Some(refusal) = profile_run_elsewhere_refusal(&environment.home) {
        return Err(ConnectorReadError::new("PROFILE_RUNS_ELSEWHERE", refusal));
    }
    let Some(server) = environment
        .config
        .mcp_servers
        .get(server_name)
        .filter(|server| server.enabled)
        .cloned()
    else {
        return Err(mcp_server_not_found(server_name));
    };
    let trust = normalize_mcp_trust(server.trust.as_deref());
    if trust != McpTrust::Full {
        return Err(ConnectorReadError::new(
            "NOT_READ_ONLY",
            format!(
                "{tool_name} was not run: MCP server {server_name} is configured as untrusted, \
                 so its read-only labels do not count."
            ),
        ));
    }
    if mcp_tool_is_paid(&server, tool_name)? {
        return Err(ConnectorReadError::new(
            "PAID_TOOL",
            format!("{tool_name} was not run: it has a cost that needs approval."),
        ));
    }
    if !mcp_tool_offered(&server, tool_name) {
        return Err(ConnectorReadError::new(
            "TOOL_NOT_FOUND",
            format!("MCP server {server_name} offers no tool called {tool_name}."),
        ));
    }
    let secrets = Arc::clone(&environment.secrets);
    let expired = Arc::clone(expired);
    let owned_server = server_name.to_owned();
    let owned_tool = tool_name.to_owned();
    let call = async move {
        let client: Arc<dyn McpClient> =
            build_mcp_transport_client_for_read(&owned_server, &server, &secrets)
                .map_err(|error| mcp_transport_failure(&owned_server, &error, &secrets))?;
        let listing = client
            .list_tools()
            .await
            .map_err(|error| mcp_transport_failure(&owned_server, &error, &secrets))?;
        // The listing is evaluated after discovery finished, never from a cache.
        let session_open = client.is_session_open().await;
        classify_mcp_read_tool(
            &owned_server,
            &owned_tool,
            trust,
            Some(&listing),
            session_open,
            expired.load(Ordering::SeqCst),
        )?;
        if expired.load(Ordering::SeqCst) {
            return Err(ConnectorReadError::new(
                "TIMEOUT",
                format!("MCP server {owned_server} did not answer in time."),
            ));
        }
        let result = client
            .call_tool(&owned_tool, arguments)
            .await
            .map_err(|error| mcp_transport_failure(&owned_server, &error, &secrets))?;
        mcp_result_payload(&owned_server, &owned_tool, result, &secrets)
    };
    match tokio::time::timeout(Duration::from_secs(CONNECTOR_MCP_TIMEOUT_SECS), call).await {
        Ok(result) => result,
        Err(_) => Err(ConnectorReadError::new(
            "TIMEOUT",
            format!("MCP server {server_name} did not answer in time."),
        )),
    }
}

/// Dispatch `hermes auth` subcommands.
pub(crate) fn run_auth(
    cli: &Cli,
    command: &AuthCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    match command {
        AuthCommand::PkceUrl {
            provider,
            authorize_url,
            token_url,
            client_id,
            redirect_uri,
            scopes,
        } => run_auth_pkce_url(
            cli,
            &PkceUrlRequest {
                provider,
                authorize_url,
                token_url,
                client_id,
                redirect_uri: redirect_uri.as_deref(),
                scopes,
            },
            printer,
        ),
        AuthCommand::Status { provider } => {
            let environment = Environment::load(cli)?;
            if let Some(provider) = provider {
                let entry = auth_status_entry(provider, &environment.secrets)?;
                if printer.json {
                    printer.value(&entry)
                } else {
                    print_auth_status_line(&entry, printer)
                }
            } else {
                let mut entries = Vec::with_capacity(DEFAULT_OAUTH_PROVIDERS.len());
                for name in DEFAULT_OAUTH_PROVIDERS {
                    entries.push(auth_status_entry(name, &environment.secrets)?);
                }
                if printer.json {
                    printer.value(&json!({
                        "count": entries.len(),
                        "providers": entries,
                    }))
                } else {
                    for entry in &entries {
                        print_auth_status_line(entry, printer)?;
                    }
                    Ok(())
                }
            }
        }
        AuthCommand::Logout { provider } => {
            let home = resolve_home(cli)?;
            home.ensure_layout()?;
            let existed = SecretScope::mutate_locked(&home.env_file(), false, |scope| {
                let existed = load_tokens(provider, scope)?.is_some();
                clear_tokens(provider, scope)?;
                Ok((home.env_file().exists() || existed, existed))
            })?;
            if printer.json {
                printer.value(&json!({
                    "logged_out": true,
                    "provider": provider,
                    "had_tokens": existed,
                }))
            } else if existed {
                printer.line(&format!("Cleared OAuth tokens for '{provider}'."))
            } else {
                printer.line(&format!("No stored OAuth tokens found for '{provider}'."))
            }
        }
    }
}

/// Arguments for `hermes auth pkce-url`.
struct PkceUrlRequest<'a> {
    provider: &'a str,
    authorize_url: &'a str,
    token_url: &'a str,
    client_id: &'a str,
    redirect_uri: Option<&'a str>,
    scopes: &'a [String],
}

/// Verified MCP OAuth preflight metadata attached to `mcp:<server>` PKCE output.
struct McpOAuthPreflight {
    server: String,
    redirect_uri: Option<String>,
}

fn run_auth_pkce_url(
    cli: &Cli,
    request: &PkceUrlRequest<'_>,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let redirect_uri = validate_http_redirect_uri(request.redirect_uri)?;
    let mcp_preflight = request
        .provider
        .strip_prefix("mcp:")
        .map(|server_name| run_mcp_oauth_preflight(cli, server_name, redirect_uri.as_deref()))
        .transpose()?;
    let oauth_provider = oauth_client_provider_name(
        request.provider,
        mcp_preflight
            .as_ref()
            .map(|preflight| preflight.server.as_str()),
    );
    let config = OAuthConfig {
        provider: oauth_provider,
        authorize_url: request.authorize_url.to_owned(),
        token_url: request.token_url.to_owned(),
        device_authorization_url: None,
        client_id: request.client_id.to_owned(),
        scopes: request.scopes.to_vec(),
        redirect_uri,
    };
    let client = OAuthClient::new(config)?;
    let auth_request = client.build_authorize_request()?;
    if !verify_pkce_s256(auth_request.pkce.verifier(), auth_request.pkce.challenge()) {
        return Err(HermesError::Security(
            "PKCE S256 challenge verification failed".to_owned(),
        ));
    }
    let mut value = json!({
        "provider": request.provider,
        "url": auth_request.url.as_str(),
        "state": auth_request.state,
        "code_challenge": auth_request.pkce.challenge(),
        "code_challenge_method": auth_request.pkce.method(),
    });
    if let Some(preflight) = &mcp_preflight
        && let Some(object) = value.as_object_mut()
    {
        object.insert(
            "mcp_oauth".to_owned(),
            json!({
                "server": preflight.server,
                "redirect_uri": preflight.redirect_uri,
                "preflight": "ok",
            }),
        );
    }
    if printer.json {
        printer.value(&value)
    } else {
        printer.line(&format!("Provider: {}", request.provider))?;
        printer.line(&format!("Authorize URL: {}", auth_request.url))?;
        printer.line(&format!("CSRF state: {}", auth_request.state))?;
        printer.line(&format!(
            "PKCE challenge ({}): {}",
            auth_request.pkce.method(),
            auth_request.pkce.challenge()
        ))?;
        if let Some(preflight) = &mcp_preflight {
            printer.line(&format!("MCP OAuth preflight: ok ({})", preflight.server))?;
        }
        Ok(())
    }
}

/// Enforce RFC 8252 explicit-port loopback rules for plain-HTTP redirect URIs.
fn validate_http_redirect_uri(redirect_uri: Option<&str>) -> HermesResult<Option<String>> {
    const HTTP_SCHEME_PREFIX: &[u8] = b"http://";
    let Some(raw) = redirect_uri else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    let is_http = trimmed
        .as_bytes()
        .get(..HTTP_SCHEME_PREFIX.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(HTTP_SCHEME_PREFIX));
    if !is_http {
        return Ok(Some(raw.to_owned()));
    }
    if trimmed.contains('?') || trimmed.contains('#') {
        return Err(HermesError::Validation(
            "OAuth loopback redirect_uri must not contain a query string or fragment".to_owned(),
        ));
    }
    let canonical = validate_client_redirect_uri(trimmed)
        .map_err(|error| HermesError::Validation(error.to_string()))?;
    Ok(Some(canonical))
}

/// Run MCP OAuth start preflight, scope binding, and bounded coordinator flow verification.
fn run_mcp_oauth_preflight(
    cli: &Cli,
    server_name: &str,
    redirect_uri: Option<&str>,
) -> HermesResult<McpOAuthPreflight> {
    let environment = Environment::load(cli)?;
    let Some(server) = environment.config.mcp_servers.get(server_name) else {
        return Err(HermesError::NotFound(format!("MCP server '{server_name}'")));
    };
    let cfg_json = build_mcp_oauth_server_config_json(server, redirect_uri);
    let authorized = validate_oauth_start_preflight(server_name, &cfg_json)
        .map_err(|error| HermesError::Validation(error.to_string()))?;
    let home_key = environment.home.root().to_string_lossy();
    let scope = OAuthTokenScope::from_config(home_key.as_ref(), server_name, &authorized)
        .map_err(|error| HermesError::Validation(error.to_string()))?;
    let coordinator = OAuthCoordinator::new();
    let flow = coordinator
        .start_flow(scope.hermes_home(), scope.server_name())
        .map_err(|error| HermesError::Validation(error.to_string()))?;
    let poll = flow.poll();
    let active_flows = coordinator.active_flow_count();
    coordinator.finish_flow(flow.id());
    if active_flows != 1 || poll.status != "pending" {
        return Err(HermesError::Protocol(
            "MCP OAuth preflight flow failed to initialize".to_owned(),
        ));
    }
    Ok(McpOAuthPreflight {
        server: server_name.to_owned(),
        redirect_uri: redirect_uri.map(str::to_owned),
    })
}

/// Construct a secret-free MCP server JSON object for OAuth start preflight.
fn build_mcp_oauth_server_config_json(
    server: &McpServerConfig,
    redirect_uri: Option<&str>,
) -> Value {
    let mut cfg = Map::new();
    cfg.insert(
        "transport".to_owned(),
        Value::String(server.transport.clone()),
    );
    if !server.transport.trim().eq_ignore_ascii_case("stdio")
        && let Some(url) = &server.url
    {
        cfg.insert("url".to_owned(), Value::String(url.clone()));
    }
    if let Some(auth) = &server.auth {
        cfg.insert("auth".to_owned(), Value::String(auth.clone()));
    }
    if !server.headers.is_empty() || server.bearer_token_env.is_some() {
        let mut headers = Map::new();
        for header_name in server.headers.keys() {
            headers.insert(header_name.clone(), Value::String("[REDACTED]".to_owned()));
        }
        if server.bearer_token_env.is_some() {
            headers
                .entry("Authorization".to_owned())
                .or_insert_with(|| Value::String("[REDACTED]".to_owned()));
        }
        cfg.insert("headers".to_owned(), Value::Object(headers));
    }
    if let Some(uri) = redirect_uri {
        cfg.insert(
            "oauth_redirect_uri".to_owned(),
            Value::String(uri.to_owned()),
        );
    }
    Value::Object(cfg)
}

/// Map an `mcp:<server>` selector into an `OAuthConfig`-compatible provider identifier.
fn oauth_client_provider_name(provider: &str, mcp_server: Option<&str>) -> String {
    let Some(server_name) = mcp_server else {
        return provider.to_owned();
    };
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

fn auth_status_entry(provider: &str, secrets: &SecretScope) -> HermesResult<Value> {
    match load_tokens(provider, secrets)? {
        Some(tokens) => Ok(json!({
            "provider": provider,
            "authenticated": true,
            "token_type": tokens.token_type,
            "scope": tokens.scope,
            "expires_at": tokens.expires_at.map(format_time),
            "expired": tokens.is_expired(),
            "has_refresh_token": tokens.refresh_token.is_some(),
        })),
        None => Ok(json!({
            "provider": provider,
            "authenticated": false,
            "expired": false,
            "has_refresh_token": false,
        })),
    }
}

fn print_auth_status_line(entry: &Value, printer: &mut Printer<'_>) -> HermesResult<()> {
    let provider = entry["provider"].as_str().unwrap_or("");
    let authenticated = entry["authenticated"].as_bool().unwrap_or(false);
    let state = if !authenticated {
        "not authenticated"
    } else if entry["expired"].as_bool().unwrap_or(false) {
        "authenticated (expired)"
    } else {
        "authenticated"
    };
    printer.line(&format!("{provider:<16} {state}"))
}

/// Dispatch `hermes plugins` subcommands.
pub(crate) fn run_plugins(
    cli: &Cli,
    command: &PluginsCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let manager = PluginManager::from_home(&environment.home, PluginGuard::strict_default());
    match command {
        PluginsCommand::List => {
            let plugins = manager.list()?;
            if printer.json {
                let mut value = json!({
                    "count": plugins.len(),
                    "plugins": plugins,
                    "root": manager.root(),
                });
                redact_value(&mut value, &environment.secrets, None);
                printer.value(&value)
            } else if plugins.is_empty() {
                printer.line("No plugins installed.")
            } else {
                for plugin in plugins {
                    printer.line(&format!(
                        "{:<24} {:<10} {:<10} {}",
                        audit_one_line(&plugin.name),
                        audit_one_line(&plugin.version),
                        if plugin.enabled {
                            "enabled"
                        } else {
                            "disabled"
                        },
                        audit_one_line(&plugin.entry)
                    ))?;
                }
                Ok(())
            }
        }
        PluginsCommand::Install { path } => {
            let installed = manager.install(path)?;
            if printer.json {
                printer.value(&json!({
                    "installed": true,
                    "plugin": installed,
                }))
            } else if installed.enabled {
                printer.line(&format!(
                    "Installed plugin {} v{}.",
                    audit_one_line(&installed.name),
                    audit_one_line(&installed.version)
                ))
            } else {
                printer.line(&format!(
                    "Installed plugin {} v{} (left disabled; run `hermes plugins enable {}` to turn it on).",
                    audit_one_line(&installed.name),
                    audit_one_line(&installed.version),
                    audit_one_line(&installed.name)
                ))
            }
        }
        PluginsCommand::Update { name, path } => {
            let updated = manager.install_update(name, path)?;
            if printer.json {
                printer.value(&json!({
                    "updated": true,
                    "plugin": updated,
                }))
            } else if updated.enabled {
                printer.line(&format!(
                    "Updated plugin {} v{}.",
                    audit_one_line(&updated.name),
                    audit_one_line(&updated.version)
                ))
            } else {
                printer.line(&format!(
                    "Updated plugin {} v{} (left disabled; run `hermes plugins enable {}` to turn it on).",
                    audit_one_line(&updated.name),
                    audit_one_line(&updated.version),
                    audit_one_line(&updated.name)
                ))
            }
        }
        PluginsCommand::Verify { name } => {
            let manifest = manager.verify(name)?;
            if printer.json {
                printer.value(&json!({
                    "verified": true,
                    "plugin": manifest,
                }))
            } else {
                printer.line(&format!(
                    "Verified plugin {} v{} (sha256 {}).",
                    audit_one_line(&manifest.name),
                    audit_one_line(&manifest.version),
                    audit_one_line(&manifest.sha256)
                ))
            }
        }
        PluginsCommand::Enable { name } => {
            let entry = manager.enable(name)?;
            if printer.json {
                printer.value(&json!({
                    "enabled": true,
                    "plugin": entry,
                }))
            } else {
                printer.line(&format!("Enabled plugin {}.", audit_one_line(&entry.name)))
            }
        }
        PluginsCommand::Disable { name } => {
            let entry = manager.disable(name)?;
            if printer.json {
                printer.value(&json!({
                    "enabled": false,
                    "plugin": entry,
                }))
            } else {
                printer.line(&format!("Disabled plugin {}.", audit_one_line(&entry.name)))
            }
        }
        PluginsCommand::Uninstall { name } => {
            if !manager.uninstall(name)? {
                return Err(HermesError::NotFound(format!("plugin '{name}'")));
            }
            if printer.json {
                printer.value(&json!({
                    "result": "uninstalled",
                    "id": name,
                }))
            } else {
                printer.line(&format!("Uninstalled plugin {name}."))
            }
        }
    }
}

/// Dispatch `hermes kanban` subcommands backed by `<profile>/kanban.json`.
pub(crate) fn run_kanban(
    cli: &Cli,
    command: &KanbanCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let store = KanbanStore::open(environment.home.root().join("kanban.json"))?;
    match command {
        KanbanCommand::List { column } => {
            let cards = if let Some(col_raw) = column {
                let col = KanbanColumn::from_str(col_raw)?;
                store.filter_by_column(col)?
            } else {
                store.list_cards()?
            };
            if printer.json {
                let mut value = json!({
                    "count": cards.len(),
                    "cards": cards,
                    "path": store.path(),
                });
                redact_value(&mut value, &environment.secrets, None);
                printer.value(&value)
            } else if cards.is_empty() {
                printer.line("No kanban cards found.")
            } else {
                for card in cards {
                    printer.line(&format!(
                        "{}  [{:<11}] ({:<8}) {}",
                        audit_one_line(&card.id),
                        card.column.as_str(),
                        card.priority.as_str(),
                        audit_one_line(&redact_display_text(&card.title, &environment.secrets))
                    ))?;
                }
                Ok(())
            }
        }
        KanbanCommand::Create {
            title,
            description,
            column,
            priority,
            assignee,
            labels,
        } => {
            environment.home.ensure_layout()?;
            let col = KanbanColumn::from_str(column)?;
            let prio = KanbanPriority::from_str(priority)?;
            let card = store.create_card(
                title.clone(),
                description.clone(),
                col,
                prio,
                assignee.clone(),
                labels.clone(),
            )?;
            if printer.json {
                let mut value = json!({ "created": true, "card": card });
                redact_value(&mut value, &environment.secrets, None);
                printer.value(&value)
            } else {
                printer.line(&format!(
                    "Created kanban card {} [{}]: {}",
                    audit_one_line(&card.id),
                    card.column,
                    audit_one_line(&redact_display_text(&card.title, &environment.secrets))
                ))
            }
        }
        KanbanCommand::Move { id, column } => {
            let col = KanbanColumn::from_str(column)?;
            let card = store.move_card(id, col)?;
            if printer.json {
                let mut value = json!({ "moved": true, "card": card });
                redact_value(&mut value, &environment.secrets, None);
                printer.value(&value)
            } else {
                printer.line(&format!(
                    "Moved kanban card {} to {}.",
                    audit_one_line(&card.id),
                    card.column
                ))
            }
        }
        KanbanCommand::Delete { id } => {
            let card = store.delete_card(id)?;
            if printer.json {
                let mut value = json!({ "deleted": true, "card": card });
                redact_value(&mut value, &environment.secrets, None);
                printer.value(&value)
            } else {
                printer.line(&format!(
                    "Deleted kanban card {}.",
                    audit_one_line(&card.id)
                ))
            }
        }
    }
}

/// Dispatch `hermes import`.
///
/// Planning is strictly read-only, so a dry run (the default) never creates,
/// truncates, or replaces anything below the target home. Applying is
/// fail-closed: files whose content carries secret material are never written
/// unless the operator explicitly asks for scrubbed copies with
/// `--redact-secrets`. Existing targets are preserved unless `--overwrite` is set.
pub(crate) fn handle_import(
    cli: &Cli,
    source_dir: &Path,
    arguments: &ImportArguments,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let options = ImportOptions {
        dry_run: !arguments.apply,
        redact_secrets: arguments.redact_secrets,
        overwrite: arguments.overwrite,
        ..Default::default()
    };
    let target_home = environment.home.root();
    let report = HomeImporter::apply_with_secrets(
        arguments.from.as_ecosystem(),
        source_dir,
        target_home,
        &options,
        Some(environment.secrets.as_ref()),
    )?;
    let blocked_secrets = import_blocked_secret_count(&report.items);

    if cli.json || arguments.json {
        let value = import_report_value(
            source_dir,
            arguments,
            target_home,
            &report,
            blocked_secrets,
            environment.secrets.as_ref(),
        );
        printer.value(&value)?;
    } else {
        print_import_report(
            source_dir,
            arguments,
            target_home,
            &report,
            blocked_secrets,
            environment.secrets.as_ref(),
            printer,
        )?;
    }

    if arguments.apply && !arguments.redact_secrets && blocked_secrets > 0 {
        return Err(HermesError::Security(format!(
            "import blocked {blocked_secrets} secret-bearing item(s); nothing was written for them (re-run with --redact-secrets to import scrubbed copies)"
        )));
    }
    Ok(())
}

/// Render the human-readable import summary.
fn print_import_report(
    source_dir: &Path,
    arguments: &ImportArguments,
    target_home: &Path,
    report: &ImportApplyReport,
    blocked_secrets: usize,
    secrets: &SecretScope,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let mode = if report.dry_run { "DRY-RUN" } else { "APPLIED" };
    printer.line(&format!("Import {mode}: {}", report.source.as_str()))?;
    printer.line(&format!(
        "Source dir: {}",
        import_fragment(&source_dir.display().to_string(), secrets)
    ))?;
    printer.line(&format!(
        "Target home: {}",
        import_fragment(&target_home.display().to_string(), secrets)
    ))?;
    if report.dry_run {
        printer.line("No files were written; pass --apply to perform the import.")?;
    }
    printer.line(&format!(
        "Secrets: {}",
        if arguments.redact_secrets {
            "scrub detected secrets (--redact-secrets)"
        } else {
            "block secret-bearing files (fail closed)"
        }
    ))?;
    printer.line(&format!(
        "Items: {} total, {} planned, {} written, {} skipped, {} blocked ({blocked_secrets} secret-bearing)",
        report.items.len(),
        import_planned_count(&report.items),
        report.written_count,
        report.skipped_count,
        report.blocked_count
    ))?;

    if report.items.is_empty() {
        return printer.line("No importable artifacts were found in the source directory.");
    }

    for item in &report.items {
        printer.line(&format!(
            "  {:<13} {} -> {}{} [{}]",
            item.kind.as_str(),
            import_fragment(&item.source_rel, secrets),
            import_fragment(&item.target_rel, secrets),
            if item.redacted { " (scrubbed)" } else { "" },
            import_disposition_text(&item.disposition, secrets)
        ))?;
    }
    if report.dry_run && blocked_secrets > 0 {
        printer.line(
            "Blocked items were not written; pass --redact-secrets to import scrubbed copies.",
        )?;
    }
    Ok(())
}

/// Build the structured import summary without any source content.
fn import_report_value(
    source_dir: &Path,
    arguments: &ImportArguments,
    target_home: &Path,
    report: &ImportApplyReport,
    blocked_secrets: usize,
    secrets: &SecretScope,
) -> Value {
    let items = report
        .items
        .iter()
        .map(|item| import_item_value(item, secrets))
        .collect::<Vec<_>>();
    json!({
        "source": report.source.as_str(),
        "source_dir": import_fragment(&source_dir.display().to_string(), secrets),
        "target_home": import_fragment(&target_home.display().to_string(), secrets),
        "dry_run": report.dry_run,
        "applied": !report.dry_run,
        "redact_secrets": arguments.redact_secrets,
        "overwrite": arguments.overwrite,
        "counts": {
            "total": report.items.len(),
            "planned": import_planned_count(&report.items),
            "written": report.written_count,
            "skipped": report.skipped_count,
            "blocked": report.blocked_count,
            "blocked_secrets": blocked_secrets,
        },
        "items": items,
    })
}

/// Describe one planned artifact without exposing its bytes.
fn import_item_value(item: &ImportItem, secrets: &SecretScope) -> Value {
    json!({
        "kind": item.kind.as_str(),
        "source": import_fragment(&item.source_rel, secrets),
        "target": import_fragment(&item.target_rel, secrets),
        "bytes": item.bytes,
        "sha256": item.sha256,
        "redacted": item.redacted,
        "disposition": import_disposition_label(&item.disposition),
        "detail": import_disposition_detail(&item.disposition, secrets),
    })
}

fn import_planned_count(items: &[ImportItem]) -> usize {
    items
        .iter()
        .filter(|item| matches!(&item.disposition, ImportDisposition::Planned))
        .count()
}

fn import_blocked_secret_count(items: &[ImportItem]) -> usize {
    items
        .iter()
        .filter(|item| matches!(&item.disposition, ImportDisposition::BlockedSecret { .. }))
        .count()
}

fn import_disposition_label(disposition: &ImportDisposition) -> &'static str {
    match disposition {
        ImportDisposition::Planned => "planned",
        ImportDisposition::Written => "written",
        ImportDisposition::SkippedExists => "skipped-exists",
        ImportDisposition::BlockedSecret { .. } => "blocked-secret",
        ImportDisposition::BlockedUnsafePath { .. } => "blocked-unsafe-path",
        ImportDisposition::BlockedOversized { .. } => "blocked-oversized",
    }
}

fn import_disposition_detail(
    disposition: &ImportDisposition,
    secrets: &SecretScope,
) -> Option<String> {
    match disposition {
        ImportDisposition::Planned | ImportDisposition::Written => None,
        other => Some(import_disposition_text(other, secrets)),
    }
}

fn import_disposition_text(disposition: &ImportDisposition, secrets: &SecretScope) -> String {
    match disposition {
        ImportDisposition::Planned => "planned".to_owned(),
        ImportDisposition::Written => "written".to_owned(),
        ImportDisposition::SkippedExists => "skipped: target exists (pass --overwrite)".to_owned(),
        ImportDisposition::BlockedSecret { finding_count } => format!(
            "blocked: secret material detected ({finding_count} finding(s); pass --redact-secrets)"
        ),
        ImportDisposition::BlockedUnsafePath { reason } => {
            format!(
                "blocked: unsafe path ({})",
                import_fragment(reason, secrets)
            )
        }
        ImportDisposition::BlockedOversized { bytes } => {
            format!("blocked: oversized source file ({bytes} bytes)")
        }
    }
}

/// Redact secret-shaped text and escape terminal control characters for display.
fn import_fragment(text: &str, secrets: &SecretScope) -> String {
    audit_one_line(&redact_display_text(text, secrets))
}

/// Reject worktree reference values that could be mistaken for git options.
fn validate_worktree_ref(label: &str, value: &str) -> HermesResult<()> {
    if value.starts_with('-') {
        return Err(HermesError::Validation(format!(
            "worktree {label} must not start with '-'"
        )));
    }
    Ok(())
}

/// Dispatch `hermes worktree` subcommands.
pub(crate) async fn run_worktree(
    cli: &Cli,
    command: &WorktreeCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    environment.home.ensure_layout()?;
    let worktrees_base = environment.home.root().join("worktrees");

    let repo_override = match command {
        WorktreeCommand::List { repo }
        | WorktreeCommand::Create { repo, .. }
        | WorktreeCommand::Remove { repo, .. }
        | WorktreeCommand::Prune { repo } => repo.as_deref(),
    };
    let repo_root = match repo_override {
        Some(path) => std::fs::canonicalize(path).map_err(|err| {
            HermesError::Validation(format!(
                "git repository root '{}' cannot be resolved: {err}",
                path.display()
            ))
        })?,
        None => canonical_workspace()?,
    };
    let manager = WorktreeManager::new(repo_root, worktrees_base)?;

    match command {
        WorktreeCommand::List { .. } => {
            let worktrees = manager.list().await?;
            if printer.json {
                printer.value(&json!({
                    "count": worktrees.len(),
                    "worktrees": worktrees,
                }))
            } else if worktrees.is_empty() {
                printer.line("No git worktrees found.")
            } else {
                for wt in worktrees {
                    let branch = if wt.branch.is_empty() {
                        "(detached)".to_owned()
                    } else {
                        audit_one_line(&redact_display_text(&wt.branch, &environment.secrets))
                    };
                    printer.line(&format!(
                        "{:<20} {:<24} {}",
                        audit_one_line(&redact_display_text(&wt.name, &environment.secrets)),
                        branch,
                        audit_one_line(&redact_display_text(
                            &wt.path.display().to_string(),
                            &environment.secrets
                        ))
                    ))?;
                }
                Ok(())
            }
        }
        WorktreeCommand::Create {
            name, branch, base, ..
        } => {
            let branch_name = branch.as_deref().unwrap_or(name.as_str());
            validate_worktree_ref("name", name)?;
            validate_worktree_ref("branch", branch_name)?;
            if let Some(base_ref) = base.as_deref() {
                validate_worktree_ref("base", base_ref)?;
            }
            let info = manager.create(name, branch_name, base.as_deref()).await?;
            if printer.json {
                printer.value(&json!({
                    "created": true,
                    "worktree": info,
                }))
            } else {
                printer.line(&format!(
                    "Created worktree '{}' on branch '{}' at {}.",
                    audit_one_line(&redact_display_text(&info.name, &environment.secrets)),
                    audit_one_line(&redact_display_text(&info.branch, &environment.secrets)),
                    audit_one_line(&redact_display_text(
                        &info.path.display().to_string(),
                        &environment.secrets
                    ))
                ))
            }
        }
        WorktreeCommand::Remove { name, force, .. } => {
            manager.remove(name, *force).await?;
            if printer.json {
                printer.value(&json!({
                    "removed": true,
                    "name": name,
                }))
            } else {
                printer.line(&format!("Removed worktree '{name}'."))
            }
        }
        WorktreeCommand::Prune { .. } => {
            let output = manager.prune().await?;
            let trimmed = output.trim();
            if printer.json {
                let mut value = json!({
                    "pruned": true,
                    "output": trimmed,
                });
                redact_value(&mut value, &environment.secrets, None);
                printer.value(&value)
            } else if trimmed.is_empty() {
                printer.line("Pruned stale worktree metadata.")
            } else {
                printer.text(&audit_one_line(&redact_display_text(
                    trimmed,
                    &environment.secrets,
                )))
            }
        }
    }
}

/// Dispatch `hermes eval` subcommands.
pub(crate) async fn run_eval(
    cli: &Cli,
    command: &EvalCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    match command {
        EvalCommand::Inspect { suite } => {
            let environment = Environment::load(cli)?;
            let cases = EvalRunner::load_jsonl(suite)?;
            if printer.json {
                let mut value = json!({
                    "path": suite,
                    "count": cases.len(),
                    "cases": cases,
                });
                redact_value(&mut value, &environment.secrets, None);
                printer.value(&value)
            } else if cases.is_empty() {
                printer.line("Evaluation suite contains 0 cases.")
            } else {
                printer.line(&format!(
                    "Evaluation suite {} ({} case(s)):",
                    suite.display(),
                    cases.len()
                ))?;
                for case in cases {
                    printer.line(&format!(
                        "  {:<24} contains={} regex={} tags={}",
                        audit_one_line(&redact_display_text(&case.id, &environment.secrets)),
                        case.expected_contains.len(),
                        case.expected_regex.is_some(),
                        audit_one_line(&redact_display_text(
                            &case.tags.join(","),
                            &environment.secrets
                        ))
                    ))?;
                }
                Ok(())
            }
        }
        EvalCommand::Run {
            suite,
            concurrency,
            out_json,
            out_jsonl,
            dry_run,
        } => {
            let environment = Environment::load(cli)?;
            let batch = BatchRunner::new(*concurrency)?;
            let report = if *dry_run {
                let callback = Arc::new(|case: hermes_ecosystem::EvalCase| async move {
                    Ok::<String, HermesError>(case.prompt)
                });
                batch
                    .run_jsonl_file(suite, callback, out_json.as_deref(), out_jsonl.as_deref())
                    .await?
            } else {
                let runtime = Arc::new(environment.build_agent(cli).await?);
                let secrets = Arc::clone(&environment.secrets);
                let callback = Arc::new(move |case: hermes_ecosystem::EvalCase| {
                    let runtime = Arc::clone(&runtime);
                    let secrets = Arc::clone(&secrets);
                    async move {
                        let session = runtime
                            .agent
                            .new_session(&format!("eval:{}", case.id), "eval")?;
                        let (_cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
                        let outcome = runtime
                            .agent
                            .run_turn(&session.id, &case.prompt, cancel_rx)
                            .await?;
                        // Reports written to disk by `BatchRunner` must never
                        // contain unredacted agent secrets.
                        Ok::<String, HermesError>(redact_display_text(
                            &outcome.final_response,
                            &secrets,
                        ))
                    }
                });
                batch
                    .run_jsonl_file(suite, callback, out_json.as_deref(), out_jsonl.as_deref())
                    .await?
            };
            if printer.json {
                let mut value = serde_json::to_value(&report)?;
                redact_value(&mut value, &environment.secrets, None);
                printer.value(&value)
            } else {
                printer.line(&format!(
                    "Eval complete: {}/{} passed ({:.1}%), avg latency {:.1} ms.",
                    report.passed,
                    report.total,
                    report.pass_rate * 100.0,
                    report.avg_latency_ms
                ))
            }
        }
    }
}

/// Read a regular file without following links, returning `None` only when it is absent.
pub(crate) fn read_regular_bytes_bounded(
    path: &Path,
    label: &str,
    max_bytes: u64,
) -> HermesResult<Option<Vec<u8>>> {
    let Some((file, meta)) = hermes_core::open_regular_nofollow(path, label, false)? else {
        return Ok(None);
    };
    if meta.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "{label} '{}' exceeds maximum size of {max_bytes} bytes",
            path.display()
        )));
    }
    let capacity = usize::try_from(meta.len().min(64 * 1024)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(capacity);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > max_bytes {
        return Err(HermesError::Validation(format!(
            "{label} '{}' exceeds maximum size of {max_bytes} bytes",
            path.display()
        )));
    }
    Ok(Some(bytes))
}

/// Resolve the update signature policy from the CLI flags.
///
/// `--require-signature` conflicts with `--allow-unsigned`; when neither flag is
/// passed the check fails closed by requiring a signature.
fn update_signature_policy(require_signature: bool, allow_unsigned: bool) -> HermesResult<bool> {
    if require_signature && allow_unsigned {
        return Err(HermesError::Validation(
            "--require-signature cannot be combined with --allow-unsigned".to_owned(),
        ));
    }
    Ok(require_signature || !allow_unsigned)
}

/// Validate a release manifest `download_url`.
///
/// Enforces the SSRF policy (scheme, host, and embedded-credential checks),
/// the optional HTTPS-only rule, and rejects userinfo credentials explicitly
/// as defense in depth.
fn validate_manifest_download_url(raw: &str, require_https: bool) -> HermesResult<()> {
    let parsed_download = SsrfPolicy::validate_url(raw, false)?;
    if require_https && parsed_download.scheme() != "https" {
        return Err(HermesError::Security(
            "refusing non-HTTPS update download_url while require_https_downloads is enabled"
                .to_owned(),
        ));
    }
    if !parsed_download.username().is_empty() || parsed_download.password().is_some() {
        return Err(HermesError::Security(
            "refusing update download_url with embedded username or password credentials"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Dispatch `hermes update` subcommands.
pub(crate) async fn run_update(
    cli: &Cli,
    command: &UpdateCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    match command {
        UpdateCommand::Check {
            manifest_url,
            manifest_file,
            allow_downgrade,
            signing_key,
            require_signature,
            allow_unsigned,
        } => {
            let require_sig = update_signature_policy(*require_signature, *allow_unsigned)?;
            let environment = Environment::load(cli)?;
            let require_https = environment
                .effective_config(cli)?
                .security
                .require_https_downloads;
            if manifest_url.is_none() && manifest_file.is_none() {
                return Err(HermesError::Config(
                    "no update manifest configured; pass --manifest-url or --manifest-file"
                        .to_owned(),
                ));
            }
            let current = SemVer::parse(env!("CARGO_PKG_VERSION"))?;
            let url = manifest_url.clone().unwrap_or_default();
            let mut checker = UpdateChecker::new(current.clone(), url)
                .with_allow_downgrade(*allow_downgrade)
                .with_require_https_downloads(require_https)
                .with_require_signature(require_sig)
                .with_expected_target(current_release_target());
            if let Some(raw_key) = signing_key {
                checker = checker.with_trusted_public_key(parse_ed25519_public_key_hex(raw_key)?);
            }

            let (decision, signature_status) = if let Some(path) = manifest_file {
                let bytes =
                    read_regular_bytes_bounded(path, "update manifest", MAX_UPDATE_MANIFEST_BYTES)?
                        .ok_or_else(|| {
                            HermesError::Io(std::io::Error::new(
                                std::io::ErrorKind::NotFound,
                                format!("update manifest not found: {}", path.display()),
                            ))
                        })?;
                let manifest: ReleaseManifest = serde_json::from_slice(&bytes)?;
                if manifest.sha256.len() != 64
                    || !manifest.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
                {
                    return Err(HermesError::Validation(
                        "release manifest sha256 must be a 64-character hex digest".to_owned(),
                    ));
                }
                validate_manifest_download_url(&manifest.download_url, require_https)?;
                let signature_status = checker.verify_manifest(&manifest)?;
                let decision = checker.evaluate_manifest(&manifest);
                (decision, signature_status)
            } else {
                let (signature_status, decision) = checker.check_with_signature_status().await?;
                (decision, signature_status)
            };
            if require_sig && signature_status == SignatureStatus::Unsigned {
                return Err(HermesError::Security(
                    "update manifest is unsigned but signature verification is required".to_owned(),
                ));
            }

            if printer.json {
                let mut value = json!({
                    "current_version": current.to_string(),
                    "allow_downgrade": allow_downgrade,
                    "signature_status": signature_status,
                    "decision": decision,
                });
                redact_value(&mut value, &environment.secrets, None);
                printer.value(&value)
            } else {
                if signature_status == SignatureStatus::Unsigned {
                    printer.line(
                        "Warning: release manifest is unsigned; pass --signing-key <hex> to verify Ed25519 signatures.",
                    )?;
                }
                match &decision {
                    UpdateDecision::UpToDate { current, latest } => {
                        printer.line(&format!(
                            "Hermes {current} is up to date ({}).",
                            audit_one_line(&latest.to_string())
                        ))
                    }
                    UpdateDecision::Available { current, release } => printer.line(&format!(
                        "Update available: {} -> {} ({}).",
                        current,
                        audit_one_line(&release.version.to_string()),
                        audit_one_line(&redact_display_text(
                            &release.download_url,
                            &environment.secrets
                        ))
                    )),
                    UpdateDecision::BlockedDowngrade { current, candidate } => {
                        printer.line(&format!(
                            "Blocked downgrade from {current} to {} (use --allow-downgrade to override).",
                            audit_one_line(&candidate.to_string())
                        ))
                    }
                    UpdateDecision::SkippedPrerelease { current, candidate } => printer.line(&format!(
                        "Skipped pre-release {} (current {current}); pre-release updates are not offered by default.",
                        audit_one_line(&candidate.to_string())
                    )),
                    UpdateDecision::DigestMismatch { expected, actual } => printer.line(&format!(
                        "Update rejected: digest mismatch (expected {}, got {}).",
                        audit_one_line(expected),
                        audit_one_line(actual)
                    )),
                }
            }
        }
    }
}

fn evolve_bridge_config(environment: &Environment) -> EvolveBridgeConfig {
    let mut config = EvolveBridgeConfig::new(environment.home.root().to_path_buf());
    config.binary_override = std::env::var_os(EVOLVE_BIN_ENV)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    config.agent_repo = std::env::var_os("HERMES_AGENT_REPO")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    config
}

fn render_evolve_status(
    environment: &Environment,
    config: &EvolveBridgeConfig,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let path_var = std::env::var_os("PATH");
    let resolution = resolve_evolve_binary(config.binary_override.as_deref(), path_var.as_deref());
    let (binary, source, error) = match resolution {
        Ok(info) => (Some(info.path), Some(info.source), None),
        Err(err) => (
            None,
            None,
            Some(redact_display_text(&err.to_string(), &environment.secrets)),
        ),
    };
    let ready = binary.is_some();
    let timeout_secs = config.timeout.as_secs();
    let max_output_bytes = config.max_output_bytes;
    if printer.json {
        let mut value = json!({
            "ready": ready,
            "binary": binary.as_ref(),
            "source": source,
            "hermes_home": &config.hermes_home,
            "agent_repo": config.agent_repo.as_ref(),
            "timeout_secs": timeout_secs,
            "max_output_bytes": max_output_bytes,
            "error": error.as_deref(),
        });
        redact_value(&mut value, &environment.secrets, None);
        return printer.value(&value);
    }
    let home = config.hermes_home.display();
    if ready {
        let binary_text = binary
            .as_ref()
            .map_or_else(String::new, |path| path.display().to_string());
        let source_text = source.unwrap_or("");
        printer.line("Evolve bridge: ready")?;
        printer.line(&format!("Binary: {binary_text} ({source_text})"))?;
        printer.line(&format!("Home: {home}"))?;
        if let Some(checkout) = &config.agent_repo {
            let checkout_text = checkout.display().to_string();
            printer.line(&format!("Checkout: {checkout_text}"))?;
        }
        printer.line(&format!("Timeout: {timeout_secs}s"))?;
        return printer.line(&format!("Max output: {max_output_bytes} bytes"));
    }
    printer.line("Evolve bridge: unavailable")?;
    printer.line(&format!("Home: {home}"))?;
    if let Some(checkout) = &config.agent_repo {
        let checkout_text = checkout.display().to_string();
        printer.line(&format!("Checkout: {checkout_text}"))?;
    }
    if let Some(message) = &error {
        printer.line(&format!("Reason: {message}"))?;
    }
    Ok(())
}

/// Dispatch `hermes evolve` subcommands and preserve the bridge's process status.
pub(crate) fn run_evolve_command(
    cli: &Cli,
    command: &EvolveCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<i32> {
    let environment = Environment::load(cli)?;
    let config = evolve_bridge_config(&environment);
    let subcommand = match command {
        EvolveCommand::Status => {
            return render_evolve_status(&environment, &config, printer).map(|()| 0);
        }
        EvolveCommand::Version => EvolveSubcommand::Version,
        EvolveCommand::Continuation => EvolveSubcommand::Continuation,
        EvolveCommand::Validate {
            file,
            max_skill_size,
        } => EvolveSubcommand::Validate {
            file: file.clone(),
            max_skill_size: *max_skill_size,
        },
        EvolveCommand::Verify { command, args } => EvolveSubcommand::Verify {
            command: command.clone(),
            args: args.clone(),
        },
        EvolveCommand::Report { run_dir } => EvolveSubcommand::Report {
            run_dir: run_dir.clone(),
        },
        EvolveCommand::Skill {
            skill,
            hermes_path,
            dataset,
            optimizer_model,
            eval_model,
            output_dir,
            dry_run,
            apply,
            max_iterations,
            extra_args,
        } => EvolveSubcommand::Skill {
            skill: skill.clone(),
            hermes_path: hermes_path.clone(),
            dataset: dataset.clone(),
            optimizer_model: optimizer_model.clone(),
            eval_model: eval_model.clone(),
            output_dir: output_dir.clone(),
            dry_run: *dry_run,
            apply: *apply,
            max_iterations: *max_iterations,
            extra_args: extra_args.clone(),
        },
    };
    let outcome = run_evolve(&config, &subcommand, printer.json)?;
    render_evolve_outcome(&environment.secrets, &outcome, printer)
}

/// Render a captured evolve outcome, preserving the child's exit status.
///
/// When stdout disappears mid-render (a closed pipe or terminal EIO), the
/// child's already-captured exit status is returned instead of an error, so a
/// lost reader can neither mask a nonzero evolve result with success nor
/// replace it with a generic failure. Every other rendering failure propagates.
fn render_evolve_outcome(
    secrets: &SecretScope,
    outcome: &EvolveRunOutcome,
    printer: &mut Printer<'_>,
) -> HermesResult<i32> {
    let stdout = redact_display_text(&outcome.stdout, secrets);
    let stderr = redact_display_text(&outcome.stderr, secrets);
    let rendered = if printer.json {
        printer.value(&json!({
            "exit_code": outcome.exit_code,
            "stdout": stdout,
            "stderr": stderr,
            "truncated": outcome.truncated,
        }))
    } else {
        render_evolve_text(&stdout, &stderr, printer)
    };
    match rendered {
        Ok(()) => Ok(outcome.status.code()),
        Err(error) if crate::is_lost_stdout_error(&error) => Ok(outcome.status.code()),
        Err(error) => Err(error),
    }
}

/// Write the captured evolve output streams as human-readable text.
fn render_evolve_text(stdout: &str, stderr: &str, printer: &mut Printer<'_>) -> HermesResult<()> {
    if !stdout.is_empty() {
        printer.text(stdout)?;
    }
    if !stderr.is_empty() {
        printer.text(stderr)?;
    }
    Ok(())
}

fn audit_one_line(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            c if c.is_control()
                || matches!(
                    c,
                    '\u{0085}'
                        | '\u{2028}'
                        | '\u{2029}'
                        | '\u{00ad}'
                        | '\u{034f}'
                        | '\u{061c}'
                        | '\u{180e}'
                        | '\u{200b}'..='\u{200f}'
                        | '\u{202a}'..='\u{202e}'
                        | '\u{2060}'..='\u{206f}'
                        | '\u{feff}'
                        | '\u{e0000}'..='\u{e007f}'
                ) =>
            {
                output.extend(c.escape_unicode());
            }
            c => output.push(c),
        }
    }
    output
}

/// Build a configured Skills Hub client with optional explicit source index URL.
///
/// An explicit `--index-url` without `--source` is rejected instead of being
/// silently dropped. The official source is the bundled, trusted Skills Hub
/// (packaged optional skills from `HERMES_OPTIONAL_SKILLS` or the
/// `share/hermes` tree installed next to the release binary), so an explicit
/// index URL may only register the untrusted remote sources; overriding the
/// bundled source itself is refused.
fn skills_hub_client(
    require_https: bool,
    source: Option<SkillHubSourceArgument>,
    index_url: Option<&str>,
    force: bool,
    index_cache_dir: Option<&Path>,
) -> HermesResult<SkillsHubClient> {
    if index_url.is_some() && source.is_none() {
        return Err(HermesError::Validation(
            "--index-url requires --source to be specified".to_owned(),
        ));
    }
    if source == Some(SkillHubSourceArgument::Official) && index_url.is_some() {
        return Err(HermesError::Validation(
            "the official Skills Hub source is bundled and trusted; --index-url may only \
             register the untrusted GitHub remote source"
                .to_owned(),
        ));
    }
    let mut client = SkillsHubClient::new()
        .with_require_https_downloads(require_https)
        .with_force_replace(force)
        // Every production install opts into the bounded revoked list refresh;
        // the client only spends the request when a remote index URL makes the
        // command online, so a bundled official install stays offline.
        .with_revocation_list_refresh(true);
    if let Some(dir) = resolve_optional_skills_dir() {
        client = client.with_optional_skills_dir(dir);
    }
    if let Some(dir) = index_cache_dir {
        client = client.with_index_cache_dir(dir);
    }
    if let (Some(source), Some(index_url)) = (source, index_url) {
        Ok(client.with_source_url(source.as_ecosystem(), index_url))
    } else {
        // The official source resolves packaged optional skills without an index URL;
        // the other sources remain unconfigured and fail clearly.
        Ok(client)
    }
}

/// Render the redacted JSON payload for `hermes skills hub search`.
///
/// Index entries are attacker-controlled (descriptions, versions, and download
/// URLs come from the remote index), so every string is passed through secret
/// redaction before serialization.
fn skills_hub_search_value(
    entries: &[SkillHubEntry],
    secrets: &SecretScope,
) -> HermesResult<Value> {
    serializable_redacted(
        &json!({
            "count": entries.len(),
            "entries": entries,
        }),
        secrets,
    )
}

/// The Skills Hub policy-layer source id of one ecosystem hub source.
const fn hub_policy_source_id(source: SkillHubSource) -> &'static str {
    source.policy_id()
}

/// Whether an index entry comes from a registry Hermes no longer sources.
fn hub_entry_is_excluded(entry: &SkillHubEntry) -> bool {
    unsearched_registry(hub_policy_source_id(entry.source)).is_some()
}

/// The trust the hub search policy assigns to one ecosystem hub source.
const fn hub_trust_level(source: SkillHubSource) -> HubTrustLevel {
    match source {
        SkillHubSource::Official => HubTrustLevel::Trusted,
        SkillHubSource::GitHub | SkillHubSource::ClawHub | SkillHubSource::SkillsSh => {
            HubTrustLevel::Community
        }
    }
}

/// The hub search policy metadata of one index entry: its canonical
/// identifier (the full `owner/repo/skill` the row publishes, else its
/// source-qualified slug) and trust, derived the same way for every
/// surface.
fn hub_entry_meta(entry: &SkillHubEntry) -> HubSkillMeta {
    let source = hub_policy_source_id(entry.source);
    HubSkillMeta {
        name: entry.name.clone(),
        description: entry.description.clone(),
        source: source.to_owned(),
        identifier: entry
            .canonical_identifier()
            .unwrap_or_else(|| format!("{source}/{}", entry.name)),
        trust_level: hub_trust_level(entry.source),
    }
}

/// Maximum entries one `hermes skills hub search` surfaces after the
/// source-ordered merge.
const MAX_SKILLS_HUB_SEARCH_RESULTS: usize = 200;

/// One `hub_search` source adapter over the rows one Skills Hub source
/// already matched for the query: the fan-out's exclusion filter,
/// source-ordered merge, and trust-ranked dedupe apply on top, so the CLI
/// search is merged by the same policy layer every other surface uses.
struct FetchedSkillsSource {
    id: String,
    metas: Vec<HubSkillMeta>,
    rows: BTreeMap<String, SkillHubEntry>,
}

impl FetchedSkillsSource {
    /// Wrap one source's matched entries, keyed for rendering by canonical
    /// identifier: rows publishing the same canonical identifier are exact
    /// duplicates and keep the first copy, while same-slug rows published
    /// by different owners stay distinct.
    fn new(source: SkillHubSource, entries: Vec<SkillHubEntry>) -> Self {
        let id = hub_policy_source_id(source).to_owned();
        let mut rows = BTreeMap::new();
        let metas = entries
            .into_iter()
            .map(|entry| {
                let meta = hub_entry_meta(&entry);
                rows.entry(meta.identifier.clone()).or_insert(entry);
                meta
            })
            .collect();
        Self { id, metas, rows }
    }

    /// The full entry behind one merged row, when this source served it.
    fn entry_for(&self, meta: &HubSkillMeta) -> Option<SkillHubEntry> {
        self.rows.get(&meta.identifier).cloned()
    }
}

impl HubSearchSource for FetchedSkillsSource {
    fn source_id(&self) -> &str {
        &self.id
    }

    fn search(&self, _query: &str, limit: usize) -> Vec<HubSkillMeta> {
        self.metas.iter().take(limit).cloned().collect()
    }
}

/// Search every target source and merge the rows through the hub search
/// policy layer: [`unified_search`] runs the parallel fan-out, drops
/// excluded-registry rows, merges in the configured source order, dedupes
/// by identifier with the higher-trust copy winning, and stable-sorts by
/// trust. Per-source fetch failures abort exactly as the sequential client
/// search did.
pub(crate) async fn hub_search_entries(
    client: &SkillsHubClient,
    query: &str,
    source: Option<SkillHubSource>,
) -> HermesResult<Vec<SkillHubEntry>> {
    let targets: Vec<SkillHubSource> = match source {
        Some(specific) => vec![specific],
        None => client.search_sources(),
    };
    let mut adapters: Vec<Arc<FetchedSkillsSource>> = Vec::with_capacity(targets.len());
    for target in targets {
        let entries = client.search(query, Some(target)).await?;
        adapters.push(Arc::new(FetchedSkillsSource::new(target, entries)));
    }
    let shared: Vec<SharedHubSearchSource> = adapters
        .iter()
        .cloned()
        .map(|adapter| adapter as SharedHubSearchSource)
        .collect();
    let merged = unified_search(&shared, query, None, MAX_SKILLS_HUB_SEARCH_RESULTS);
    Ok(merged
        .iter()
        .filter_map(|meta| adapters.iter().find_map(|adapter| adapter.entry_for(meta)))
        .collect())
}

/// Render one human-readable `hermes skills hub search` result line.
///
/// Free-form, index-controlled fields (version, description) are redacted
/// before printing so credential-bearing URLs or configured profile secrets
/// cannot leak verbatim.
fn skills_hub_entry_line(entry: &SkillHubEntry, secrets: &SecretScope) -> String {
    format!(
        "{:<24} {:<10} [{:<9}] {}",
        audit_one_line(&entry.name),
        audit_one_line(&redact_display_text(&entry.version, secrets)),
        audit_one_line(&entry.source.to_string()),
        audit_one_line(&redact_display_text(&entry.description, secrets))
    )
}

/// Execute `hermes skills hub search`.
///
/// Naming an excluded registry (skills.sh or ClawHub) with `--source`
/// refuses the filter instead of searching: exit 0, an empty result with
/// `--json` (the notice on stderr), never a usage error. Every other search
/// runs through the `hub_search` policy layer's source-ordered merge and
/// exclusion filtering.
async fn run_skills_hub_search(
    client: SkillsHubClient,
    query: &str,
    source: Option<SkillHubSourceArgument>,
    secrets: &SecretScope,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    if let Some(notice) = source
        .map(SkillHubSourceArgument::policy_id)
        .and_then(unsearched_source_notice)
    {
        if printer.json {
            eprintln!("{notice}");
            return printer.value(&json!({"count": 0, "entries": []}));
        }
        return printer.line(&notice);
    }
    let entries = hub_search_entries(
        &client,
        query,
        source.map(SkillHubSourceArgument::as_ecosystem),
    )
    .await?;
    if printer.json {
        let value = skills_hub_search_value(&entries, secrets)?;
        printer.value(&value)
    } else if entries.is_empty() {
        printer.line("No matching skills found in Skills Hub.")
    } else {
        for entry in &entries {
            printer.line(&skills_hub_entry_line(entry, secrets))?;
        }
        Ok(())
    }
}

/// Refuse a resolved entry whose canonical or source-qualified identifier a
/// revocation entry names.
fn checked_hub_entry(entry: SkillHubEntry, home: Option<&Path>) -> HermesResult<SkillHubEntry> {
    refuse_revoked_entry(&entry, home)?;
    Ok(entry)
}

/// How one request identifier matches a source's index rows.
///
/// A short slug matches the row slug exactly. A full canonical identifier
/// (`owner/repo/skill`) must match the row's full canonical identifier -
/// its declared identifier or its download-URL provenance - never its slug
/// alone, so `owner-a/repo-a/foo` can never resolve to `owner-b/repo-b/foo`.
enum HubEntryMatch<'a> {
    /// Match the row slug exactly.
    Slug(&'a str),
    /// Match the row's full canonical identifier exactly.
    Canonical(&'a str),
}

/// The match a pinned (or lock-recorded) identifier runs against the
/// source's own index.
///
/// The pinned registry's own prefix is stripped first; a single remaining
/// segment is the skill's folder-name slug, while a multi-segment
/// identifier is a full canonical `owner/repo/skill` that must match the
/// row's canonical identifier, never its slug alone.
fn pinned_entry_match<'a>(identifier: &'a str, policy_id: &str) -> HubEntryMatch<'a> {
    let trimmed = trimmed_identifier(identifier);
    let stripped = trimmed
        .strip_prefix(&format!("{policy_id}/"))
        .unwrap_or(trimmed);
    if stripped.contains('/') {
        HubEntryMatch::Canonical(stripped)
    } else {
        HubEntryMatch::Slug(stripped)
    }
}

/// Whether one index row's canonical identifier matches the full canonical
/// `owner/repo/skill` a request named.
fn entry_matches_canonical_identifier(
    entry: &SkillHubEntry,
    requested: &str,
    policy_id: &str,
) -> bool {
    let Some(declared) = entry.canonical_identifier() else {
        return false;
    };
    let declared = declared
        .strip_prefix(&format!("{policy_id}/"))
        .unwrap_or(&declared);
    declared.eq_ignore_ascii_case(requested)
}

/// Fetch one source's index and return the entry `match_on` selects.
async fn fetch_hub_entry(
    client: &SkillsHubClient,
    source: SkillHubSource,
    match_on: HubEntryMatch<'_>,
    identifier: &str,
) -> HermesResult<SkillHubEntry> {
    let policy_id = hub_policy_source_id(source);
    let entries = client.fetch_index(source).await?;
    entries
        .into_iter()
        .filter(|candidate| !hub_entry_is_excluded(candidate))
        .find(|candidate| match match_on {
            HubEntryMatch::Slug(slug) => candidate.name == slug,
            HubEntryMatch::Canonical(canonical) => {
                entry_matches_canonical_identifier(candidate, canonical, policy_id)
            }
        })
        .ok_or_else(|| {
            HermesError::NotFound(format!(
                "skill '{identifier}' not found in Skills Hub source '{policy_id}'"
            ))
        })
}

/// Resolve the index entry `hermes skills hub install` installs.
///
/// Excluded sourcing is refused before any registry is contacted. A pinned
/// source uses the identifier as recorded against that source's index, the
/// same way an update of a locked skill fetches it. Without a pin, a locked
/// reinstall resolves through its recorded lock identifier, a plain
/// `owner/repo/skill` identifier is resolved through the GitHub source, an
/// `official/...` identifier through the official index, and a bare short
/// name through a search: a single exact searched match wins, several list
/// the choices with a single official one outranking community mirrors, and
/// a match only an excluded registry has is refused with the notice.
pub(crate) async fn resolve_hub_install_entry(
    client: &SkillsHubClient,
    identifier: &str,
    source: Option<SkillHubSource>,
    lock_path: &Path,
) -> HermesResult<SkillHubEntry> {
    let home = lock_path.parent();
    // Revocation runs before the excluded-registry refusal and before any
    // registry is contacted: a listed repository gives its reason here.
    if let Some(reason) =
        revoked_identifier_notice(identifier, source.map_or("", hub_policy_source_id), home)
    {
        return Err(HermesError::Security(reason));
    }
    if let Some(notice) = source_refusal_notice(identifier, source.map_or("", hub_policy_source_id))
    {
        return Err(HermesError::NotFound(notice));
    }
    let trimmed = trimmed_identifier(identifier);
    if let Some(pinned) = source {
        let policy_id = hub_policy_source_id(pinned);
        let named = if is_short_name(trimmed) {
            policy_id
        } else {
            registry_from_identifier(trimmed).as_str()
        };
        // Resolving an identifier that names another registry against the
        // pinned source would change the skill's provenance.
        if named != policy_id && named != "unresolved" {
            return Err(HermesError::NotFound(format!(
                "refusing to resolve '{identifier}' against source '{policy_id}': it names \
                 source '{named}'"
            )));
        }
        let match_on = pinned_entry_match(identifier, policy_id);
        let entry = fetch_hub_entry(client, pinned, match_on, identifier).await?;
        return checked_hub_entry(entry, home);
    }
    if is_short_name(trimmed) {
        if let Some(entry) = resolve_locked_reinstall(client, trimmed, lock_path).await? {
            return Ok(entry);
        }
        let entry = resolve_hub_short_name(client, trimmed).await?;
        checked_hub_entry(entry, home)
    } else {
        let entry = resolve_full_hub_identifier(client, trimmed).await?;
        checked_hub_entry(entry, home)
    }
}

/// Resolve a locked reinstall through the lock entry's recorded identifier,
/// used as recorded against its pinned source the same way an update of the
/// locked skill fetches it, never through a fresh short-name search.
///
/// An update or reinstall whose lock entry targets a registry Hermes no
/// longer sources (its pinned source or its lock identifier names one) is
/// refused with the exclusion notice. [`None`] when the name is not locked.
async fn resolve_locked_reinstall(
    client: &SkillsHubClient,
    name: &str,
    lock_path: &Path,
) -> HermesResult<Option<SkillHubEntry>> {
    let lock = SkillLockFile::load(lock_path)?;
    let Some(locked) = lock.get(name) else {
        return Ok(None);
    };
    let home = lock_path.parent();
    // A revoked install reports its reason ahead of a registry's exclusion:
    // what is on disk still runs, and the user must be warned.
    let installed_path = locked.installed_path.to_string_lossy().into_owned();
    let mut record = hermes_skills::revoked::LockRecord::from_lock_fields(
        name,
        &locked.lock_identifier,
        locked.source.policy_id(),
        &locked.download_url,
        Some(installed_path.as_str()),
    );
    if let Some(skills_dir) = home.map(|home| home.join("skills"))
        && let Some(directory) = hermes_skills::revoked::resolve_install_dir(
            &skills_dir,
            name,
            Some(installed_path.as_str()),
        )
    {
        record.content_hash = hermes_skills::revoked::content_hash(&directory).unwrap_or_default();
    }
    if let Some(entry) = hermes_skills::revoked::RevocationList::load(home).match_installed(&record)
    {
        return Err(HermesError::Security(
            hermes_skills::revoked::installed_notice(name, entry),
        ));
    }
    // The lockfile can predate a registry's exclusion: refuse the update
    // before any registry is contacted.
    if let Some(notice) = source_refusal_notice(&locked.lock_identifier, locked.source.policy_id())
    {
        return Err(HermesError::NotFound(notice));
    }
    // Lockfiles written before the field existed record no identifier: the
    // slug is the identifier its source already fetched.
    let recorded = if locked.lock_identifier.trim().is_empty() {
        name
    } else {
        locked.lock_identifier.as_str()
    };
    let pinned = locked.source;
    let policy_id = hub_policy_source_id(pinned);
    let match_on = pinned_entry_match(recorded, policy_id);
    let entry = fetch_hub_entry(client, pinned, match_on, recorded).await?;
    checked_hub_entry(entry, home).map(Some)
}

/// Resolve a full identifier that names its source.
///
/// Plain `owner/repo/skill` and `github/<owner>/<repo>/<skill>` identifiers
/// use the GitHub source; `lobehub/<repo>/<skill>` is the same GitHub
/// shorthand. Only `official/...` asks the official index, and an excluded
/// prefix is refused rather than fetched. A full canonical identifier never
/// collapses to its final slug: it must match the row's canonical identifier
/// (or, under `official/`, the prefix-stripped spelling), so one
/// `owner/repo/skill` can never substitute for another.
async fn resolve_full_hub_identifier(
    client: &SkillsHubClient,
    identifier: &str,
) -> HermesResult<SkillHubEntry> {
    let named = registry_from_identifier(identifier);
    let ecosystem = match named {
        IdentifierRegistry::Official => SkillHubSource::Official,
        IdentifierRegistry::Unresolved => SkillHubSource::GitHub,
        IdentifierRegistry::LobeHub if identifier.matches('/').count() > 1 => {
            SkillHubSource::GitHub
        }
        IdentifierRegistry::ClawHub | IdentifierRegistry::SkillsSh => {
            let notice = source_refusal_notice(identifier, "").unwrap_or_else(|| {
                format!("Hermes no longer sources skills from '{}'", named.as_str())
            });
            return Err(HermesError::NotFound(notice));
        }
        IdentifierRegistry::LobeHub
        | IdentifierRegistry::BrowseSh
        | IdentifierRegistry::WellKnown
        | IdentifierRegistry::Url => {
            return Err(HermesError::NotFound(format!(
                "skills hub source '{}' is not available in this build; install from it \
                 by --source with an --index-url",
                named.as_str()
            )));
        }
    };
    let trimmed = trimmed_identifier(identifier);
    let match_on = if ecosystem == SkillHubSource::Official {
        // The `official/` prefix names the source, not an owner: the
        // prefix-stripped spelling is the catalog's own identifier.
        pinned_entry_match(trimmed, "official")
    } else {
        // Plain `owner/repo/skill`, `github/<owner>/<repo>/<skill>` (the
        // `github` segment is an account there), and `lobehub/<repo>/<skill>`
        // are canonical as written.
        HubEntryMatch::Canonical(trimmed)
    };
    fetch_hub_entry(client, ecosystem, match_on, identifier).await
}

/// Resolve a short name through a search over the searched sources.
async fn resolve_hub_short_name(
    client: &SkillsHubClient,
    name: &str,
) -> HermesResult<SkillHubEntry> {
    let entries = client.search(name, None).await?;
    let exact = entries
        .iter()
        .filter(|candidate| candidate.name == name && !hub_entry_is_excluded(candidate))
        .cloned()
        .collect::<Vec<_>>();
    if exact.is_empty() {
        if let Some(entry) = entries
            .iter()
            .find(|candidate| candidate.name == name && hub_entry_is_excluded(candidate))
            && let Some(notice) = short_name_refusal(&hub_entry_meta(entry))
        {
            return Err(HermesError::NotFound(notice));
        }
        return Err(HermesError::NotFound(format!(
            "skill '{name}' not found in Skills Hub"
        )));
    }
    if let [entry] = exact.as_slice() {
        Ok(entry.clone())
    } else {
        let official: Vec<&SkillHubEntry> = exact
            .iter()
            .filter(|candidate| candidate.source == SkillHubSource::Official)
            .collect();
        if let [official] = official.as_slice() {
            return Ok((*official).clone());
        }
        let identifiers = exact
            .iter()
            .map(|candidate| hub_entry_meta(candidate).identifier)
            .collect::<Vec<_>>()
            .join(", ");
        Err(HermesError::Validation(format!(
            "multiple skills named '{name}' found in Skills Hub: {identifiers}. Use the \
             full identifier to install a specific one"
        )))
    }
}

/// Dispatch `hermes skills hub` subcommands.
#[allow(clippy::too_many_lines)]
pub(crate) async fn run_skills_hub(
    cli: &Cli,
    command: &SkillsHubCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let security = environment.effective_config(cli)?.security;
    let require_https = security.require_https_downloads;
    let allow_private = security.allow_private_urls;
    let index_cache_dir = environment.home.cache_dir().join("skills-hub");
    match command {
        SkillsHubCommand::Search {
            query,
            source,
            index_url,
        } => {
            let client = skills_hub_client(
                require_https,
                *source,
                index_url.as_deref(),
                false,
                Some(&index_cache_dir),
            )?;
            run_skills_hub_search(client, query, *source, &environment.secrets, printer).await
        }
        SkillsHubCommand::Audit { path } => {
            let scanner = SkillSecurityScanner::new();
            let meta = std::fs::symlink_metadata(path).map_err(HermesError::Io)?;
            if meta.file_type().is_symlink() {
                return Err(HermesError::Security(format!(
                    "refusing to audit symlink '{}'",
                    path.display()
                )));
            }
            let report = if meta.file_type().is_dir() {
                scanner.scan_directory(path)?
            } else {
                let bytes =
                    read_regular_bytes_bounded(path, "skill file", MAX_AUDIT_SKILL_FILE_BYTES)?
                        .ok_or_else(|| {
                            HermesError::Io(std::io::Error::new(
                                std::io::ErrorKind::NotFound,
                                format!("skill file not found: {}", path.display()),
                            ))
                        })?;
                let content = String::from_utf8(bytes).map_err(|error| {
                    HermesError::Validation(format!(
                        "skill file '{}' is not valid UTF-8: {error}",
                        path.display()
                    ))
                })?;
                scanner.scan_content(&content, &[])
            };
            if printer.json {
                printer.value(&json!({
                    "path": path,
                    "verdict": report.verdict,
                    "passed": report.is_passed(),
                    "blocked": report.is_blocked(),
                    "finding_count": report.findings.len(),
                    "rule_count": scanner.rule_count(),
                    "findings": report.findings,
                }))
            } else {
                let label = match report.verdict {
                    SkillAuditVerdict::Passed => "PASSED",
                    SkillAuditVerdict::Warn => "WARN",
                    SkillAuditVerdict::Blocked => "BLOCKED",
                };
                printer.line(&format!(
                    "Skill audit {}: {} ({} finding(s), {} rules)",
                    audit_one_line(&path.display().to_string()),
                    label,
                    report.findings.len(),
                    scanner.rule_count()
                ))?;
                for finding in &report.findings {
                    printer.line(&format!(
                        "  [{:?}] {} ({}): {}",
                        finding.severity,
                        finding.rule,
                        audit_one_line(&finding.file),
                        audit_one_line(&finding.detail)
                    ))?;
                }
                Ok(())
            }
        }
        SkillsHubCommand::Install {
            name,
            source,
            index_url,
            force,
            refresh_revocation_list,
        } => {
            let home_root = environment.home.root();
            // Revocation outranks the excluded-registry refusal and every
            // other install gate: a listed repository reports its reason
            // before anything is contacted.
            if let Some(reason) = revoked_identifier_notice(
                name,
                source.map_or("", SkillHubSourceArgument::policy_id),
                Some(home_root),
            ) {
                return Err(HermesError::Security(reason));
            }
            if let Some(notice) =
                source_refusal_notice(name, source.map_or("", SkillHubSourceArgument::policy_id))
            {
                return Err(HermesError::NotFound(notice));
            }
            environment.home.ensure_layout()?;
            let install_cache_dir = environment.home.cache_dir().join("skills-hub");
            let client = skills_hub_client(
                require_https,
                *source,
                index_url.as_deref(),
                *force,
                Some(&install_cache_dir),
            )?;
            // The flag forces a fetch even when the saved copy is fresh; an
            // online install (a remote index URL) refreshes by default and
            // fails open to the shipped and saved lists. Both run before the
            // entry is resolved, so a newly listed repository is refused
            // without its index being fetched.
            if *refresh_revocation_list {
                let _ = hermes_ecosystem::refresh_revocations(
                    home_root,
                    hermes_ecosystem::RevocationRefreshPolicy {
                        allow_private,
                        max_age: Duration::ZERO,
                        ..hermes_ecosystem::RevocationRefreshPolicy::default()
                    },
                )
                .await;
            }
            client.refresh_revocation_list(home_root).await;
            let lock_path = environment.home.root().join("skills.lock.json");
            let entry = resolve_hub_install_entry(
                &client,
                name,
                source.map(SkillHubSourceArgument::as_ecosystem),
                &lock_path,
            )
            .await?;
            let installed = client
                .install(&entry, &environment.home.skills_dir(), &lock_path)
                .await?;
            if printer.json {
                printer.value(&json!({
                    "installed": true,
                    "name": installed.entry.name,
                    "version": installed.entry.version,
                    "source": installed.entry.source,
                    "installed_dir": installed.installed_dir,
                    "audit": installed.audit_report,
                }))
            } else {
                printer.line(&format!(
                    "Installed skill '{}' v{} to {}.",
                    audit_one_line(&installed.entry.name),
                    audit_one_line(&installed.entry.version),
                    installed.installed_dir.display()
                ))
            }
        }
    }
}

/// Dispatch `hermes voice` subcommands.
pub(crate) fn run_voice(
    cli: &Cli,
    command: &VoiceCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    match command {
        VoiceCommand::Status => {
            let controller = VoiceModeController::new(VoiceMode::PushToTalk);
            let vad = VadConfig::default();
            let formats = [
                AudioFormat::Wav,
                AudioFormat::Mp3,
                AudioFormat::Ogg,
                AudioFormat::Flac,
                AudioFormat::Webm,
                AudioFormat::M4a,
                AudioFormat::Pcm16,
            ];
            let value = json!({
                "mode": controller.state().mode,
                "supported_modes": ["push_to_talk", "wake_word", "continuous"],
                "listening": controller.state().listening,
                "muted": controller.state().muted,
                "default_tts_chunk_chars": DEFAULT_TTS_CHUNK_CHARS,
                "vad": {
                    "energy_threshold": vad.energy_threshold,
                    "min_speech_frames": vad.min_speech_frames,
                    "min_silence_frames": vad.min_silence_frames,
                },
                "audio_formats": formats.map(AudioFormat::as_str),
                "providers": {
                    "openai_tts_stt": environment.secrets.get("OPENAI_API_KEY").is_some(),
                    "elevenlabs_tts": environment.secrets.get("ELEVENLABS_API_KEY").is_some(),
                    "fal_media": environment.secrets.get("FAL_KEY").is_some(),
                },
            });
            if printer.json {
                printer.value(&value)
            } else {
                printer
                    .line("Voice runtime: push_to_talk (push_to_talk, wake_word, continuous)")?;
                printer.line(&format!(
                    "Default TTS chunk size: {DEFAULT_TTS_CHUNK_CHARS} chars"
                ))?;
                printer.line(&format!(
                    "Providers: openai={} elevenlabs={} fal={}",
                    environment.secrets.get("OPENAI_API_KEY").is_some(),
                    environment.secrets.get("ELEVENLABS_API_KEY").is_some(),
                    environment.secrets.get("FAL_KEY").is_some()
                ))
            }
        }
        VoiceCommand::Chunk { text, max_chars } => {
            if *max_chars == 0 {
                return Err(HermesError::Validation(
                    "--max-chars must be at least 1".to_owned(),
                ));
            }
            let redacted = redact_display_text(text, &environment.secrets);
            let chunks = split_tts_sentences(&redacted, *max_chars);
            if printer.json {
                printer.value(&json!({
                    "max_chars": max_chars,
                    "count": chunks.len(),
                    "chunks": chunks,
                }))
            } else if chunks.is_empty() {
                printer.line("No chunks generated.")
            } else {
                for (index, chunk) in chunks.iter().enumerate() {
                    printer.line(&format!("[{}] {chunk}", index + 1))?;
                }
                Ok(())
            }
        }
    }
}

/// Dispatch `hermes web` subcommands for the React 19 web dashboard.
pub(crate) async fn run_web(
    cli: &Cli,
    command: &WebCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    match command {
        WebCommand::Status { dist_dir } => {
            let environment = Environment::load(cli)?;
            let gateway = environment.effective_config(cli)?.gateway;
            let resolved = resolve_web_dist_dir(dist_dir.as_deref());
            let index_html = resolved.join("index.html");
            let available = web_bundle_available(&resolved)?;
            let asset_count = count_assets(&resolved.join("assets"));
            let gateway_url = format_gateway_url(&gateway.bind, gateway.port);
            let value = json!({
                "dist_dir": resolved,
                "index_html": index_html,
                "available": available,
                "asset_count": asset_count,
                "bind": gateway.bind,
                "port": gateway.port,
                "gateway_url": gateway_url,
                "security_headers": [
                    "X-Content-Type-Options: nosniff",
                    "X-Frame-Options: DENY",
                    "Referrer-Policy: no-referrer",
                    "Content-Security-Policy",
                ],
            });
            if printer.json {
                printer.value(&value)
            } else {
                printer.line(&format!(
                    "Web dashboard: {} ({})",
                    resolved.display(),
                    if available { "ready" } else { "not built" }
                ))?;
                printer.line(&format!("Static assets: {asset_count}"))?;
                printer.line(&format!("Gateway target: {gateway_url}"))
            }
        }
        WebCommand::Serve {
            bind,
            port,
            dist_dir,
        } => {
            let resolved = resolve_web_dist_dir(dist_dir.as_deref());
            if !web_bundle_available(&resolved)? {
                return Err(HermesError::NotFound(format!(
                    "web dashboard bundle missing '{}'; run `make web-build` or pass --dist-dir",
                    resolved.join("index.html").display()
                )));
            }
            serve_gateway(cli, bind.as_deref(), *port, Some(resolved), false, printer).await
        }
    }
}

/// Whether the dashboard bundle directory is a real directory containing a
/// regular, non-symlink `index.html`.
///
/// Missing directories report `false`; symlinked or non-directory bundle paths
/// and symlinked index files fail closed with [`HermesError::Security`].
fn web_bundle_available(dist_dir: &Path) -> HermesResult<bool> {
    let meta = match std::fs::symlink_metadata(dist_dir) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(err.into()),
    };
    if meta.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlinked web dashboard bundle '{}'",
            dist_dir.display()
        )));
    }
    if !meta.is_dir() {
        return Err(HermesError::Security(format!(
            "web dashboard bundle '{}' is not a directory",
            dist_dir.display()
        )));
    }
    let index_html = dist_dir.join("index.html");
    Ok(hermes_core::open_regular_nofollow(&index_html, "web dashboard index", false)?.is_some())
}

/// Render the gateway HTTP URL, bracketing IPv6 literal bind addresses.
fn format_gateway_url(bind: &str, port: u16) -> String {
    match std::net::IpAddr::from_str(bind) {
        Ok(std::net::IpAddr::V6(address)) => format!("http://[{address}]:{port}"),
        _ => format!("http://{bind}:{port}"),
    }
}

fn count_assets(assets_dir: &Path) -> usize {
    std::fs::read_dir(assets_dir).map_or(0, |entries| {
        entries
            .filter_map(Result::ok)
            .take(MAX_WEB_ASSET_ENTRIES)
            .filter(|entry| {
                entry
                    .file_type()
                    .is_ok_and(|file_type| !file_type.is_symlink())
            })
            .count()
    })
}

/// Dispatch `hermes gateway platforms` listing every canonical chat platform
/// from [`PlatformRegistry`], pairing readiness, and `DeliveryLedger` state.
///
/// `selected_platform` accepts a bounded, case-insensitive canonical slug or
/// alias. Unknown values fail closed before any inspection work.
#[allow(clippy::too_many_lines)]
pub(crate) fn run_gateway_platforms(
    cli: &Cli,
    selected_platform: Option<&str>,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let config = environment.effective_config(cli)?;

    let ledger_path = environment.home.root().join("delivery-ledger.json");
    let (ledger, persisted) = load_delivery_ledger(&ledger_path)?;

    let inspected = vec![
        json!({
            "platform": "telegram",
            "crate": "hermes-gateway",
            "webhook": "POST /webhooks/telegram",
            "route": "POST /webhooks/telegram",
            "auth": "HMAC-SHA256 + PairingGate",
        }),
        json!({
            "platform": "discord",
            "crate": "hermes-gateway",
            "webhook": "POST /webhooks/discord",
            "route": "POST /webhooks/discord",
            "auth": "HMAC-SHA256 + PairingGate",
        }),
        json!({
            "platform": "slack",
            "crate": "hermes-gateway",
            "webhook": "POST /webhooks/slack",
            "route": "POST /webhooks/slack",
            "auth": "HMAC-SHA256 + PairingGate",
        }),
        inspect_whatsapp(&environment.secrets),
        inspect_msgraph(&environment.secrets),
        json!({
            "platform": "webhook",
            "crate": "hermes-gateway",
            "webhook": "POST /webhooks/webhook",
            "route": "POST /webhooks/webhook",
            "auth": "HMAC-SHA256 + PairingGate",
        }),
        inspect_ntfy(&environment.secrets),
        inspect_matrix(&environment.secrets),
        inspect_mattermost(&environment.secrets),
        inspect_signal(&environment.secrets),
        inspect_line(&environment.secrets),
        inspect_bluebubbles(&environment.secrets),
        inspect_email(&environment.secrets),
        inspect_home_assistant(&environment.secrets),
        inspect_feishu(&environment.secrets),
        inspect_wecom(&environment.secrets),
        inspect_weixin(&environment.secrets),
        inspect_qq(&environment.secrets),
        inspect_sms(&environment.secrets),
        inspect_google_chat(&environment.secrets),
        inspect_dingtalk(&environment.secrets),
        inspect_irc(&environment.secrets),
        inspect_simplex(&environment.secrets),
    ];

    let selected = match selected_platform {
        Some(raw) => Some(PlatformRegistry::lookup(raw).ok_or_else(|| {
            let safe = redact_display_text(
                &raw.chars()
                    .filter(|character| !character.is_control())
                    .take(64)
                    .collect::<String>(),
                &environment.secrets,
            );
            HermesError::NotFound(format!(
                "unknown platform '{safe}'; run `hermes gateway platforms` to list registered slugs"
            ))
        })?),
        None => None,
    };

    let descriptors: Vec<&PlatformDescriptor> = selected.map_or_else(
        || PlatformRegistry::all().iter().collect(),
        |descriptor| vec![descriptor],
    );
    let mut platforms = Vec::with_capacity(descriptors.len());
    for descriptor in descriptors {
        let mut entry = inspected
            .iter()
            .find(|entry| entry["platform"].as_str() == Some(descriptor.slug))
            .cloned()
            .unwrap_or_else(|| {
                json!({
                    "platform": descriptor.slug,
                    "crate": "hermes-platforms",
                    "webhook": Value::Null,
                    "route": descriptor.webhook_path,
                })
            });
        let legacy_configured = entry["configured"].as_bool().unwrap_or(false);
        let has_validation_error = !entry["validation_error"].is_null();
        let configured = !has_validation_error
            && (legacy_configured || descriptor_configured(descriptor, &environment.secrets));
        if let Some(object) = entry.as_object_mut() {
            object.insert("platform".to_owned(), json!(descriptor.slug));
            object.insert("slug".to_owned(), json!(descriptor.slug));
            object.insert("display_name".to_owned(), json!(descriptor.display_name));
            object.insert("webhook_path".to_owned(), json!(descriptor.webhook_path));
            object.insert("transport_tier".to_owned(), json!(descriptor.tier.as_str()));
            object.insert(
                "parity_tier".to_owned(),
                json!(descriptor.default_parity_tier.as_str()),
            );
            object.insert("capabilities".to_owned(), json!(descriptor.capabilities));
            object.insert("configured".to_owned(), json!(configured));
        }
        platforms.push(entry);
    }

    let value = json!({
        "count": platforms.len(),
        "selected": selected.map(|descriptor| descriptor.slug),
        "platforms": platforms,
        "pairing": {
            "allow_from_count": config.gateway.allow_from.len(),
            "allow_admin_from_count": config.gateway.allow_admin_from.len(),
            "pairing_secret_configured": environment.secrets.get("HERMES_PAIRING_SECRET").is_some(),
            "webhook_secret_configured": environment.secrets.get("HERMES_GATEWAY_WEBHOOK_SECRET").is_some(),
        },
        "delivery_ledger": {
            "path": ledger_path,
            "persisted": persisted,
            "entries": ledger.len(),
            "capacity": ledger.capacity(),
            "default_max_entries": MAX_LEDGER_ENTRIES,
        },
    });

    if printer.json {
        printer.value(&value)
    } else {
        printer.line("Gateway platforms (canonical registry):")?;
        printer.line(&format!(
            "{:<16} {:<20} {:<26} {:<8} {:<32} CONFIGURED",
            "SLUG", "DISPLAY_NAME", "TRANSPORT_TIER", "PARITY", "WEBHOOK_PATH"
        ))?;
        for item in &platforms {
            printer.line(&format!(
                "{:<16} {:<20} {:<26} {:<8} {:<32} {}",
                item["slug"].as_str().unwrap_or(""),
                item["display_name"].as_str().unwrap_or(""),
                item["transport_tier"].as_str().unwrap_or(""),
                item["parity_tier"].as_str().unwrap_or(""),
                item["webhook_path"].as_str().unwrap_or("-"),
                if item["configured"].as_bool().unwrap_or(false) {
                    "yes"
                } else {
                    "no"
                }
            ))?;
        }
        printer.line(&format!(
            "Pairing: {} allowlisted sender(s), {} admin(s)",
            config.gateway.allow_from.len(),
            config.gateway.allow_admin_from.len()
        ))?;
        printer.line(&format!(
            "Delivery ledger: {}/{} entries ({})",
            ledger.len(),
            ledger.capacity(),
            if persisted { "persisted" } else { "in-memory" }
        ))
    }
}

/// Whether a canonical descriptor has a complete supported configuration mode
/// in the active scope, or one of the legacy built-in bot-token keys.
fn descriptor_configured(descriptor: &PlatformDescriptor, secrets: &SecretScope) -> bool {
    if descriptor.is_configured_by(|key| secrets.get(key).is_some()) {
        return true;
    }
    let whatsapp_outbound = descriptor.slug == "whatsapp"
        && secrets.get("WHATSAPP_PHONE_NUMBER_ID").is_some()
        && (secrets.get("WHATSAPP_ACCESS_TOKEN").is_some()
            || secrets.get("WHATSAPP_TOKEN").is_some());
    let line_outbound =
        descriptor.slug == "line" && secrets.get("LINE_CHANNEL_ACCESS_TOKEN").is_some();
    if whatsapp_outbound || line_outbound {
        return true;
    }
    let legacy_key = match descriptor.slug {
        "discord" => Some("DISCORD_BOT_TOKEN"),
        "slack" => Some("SLACK_BOT_TOKEN"),
        _ => None,
    };
    legacy_key.is_some_and(|key| secrets.get(key).is_some())
}

fn inspect_whatsapp(secrets: &SecretScope) -> Value {
    let phone_id = secrets.get("WHATSAPP_PHONE_NUMBER_ID");
    let access_token = secrets.get("WHATSAPP_ACCESS_TOKEN");
    let app_secret = secrets.get("WHATSAPP_APP_SECRET");
    let verify_token = secrets.get("WHATSAPP_VERIFY_TOKEN");

    let (configured, api_base, validation_error) = match (
        phone_id.as_deref(),
        access_token.as_deref(),
        app_secret.as_deref(),
        verify_token.as_deref(),
    ) {
        (Some(phone), Some(token), Some(secret), Some(verify)) => {
            let result = WhatsAppConfig::new(phone, token, secret, verify).and_then(|cfg| {
                let gate = PairingGate::new(b"whatsapp-status-check")?;
                WhatsAppAdapter::new(cfg, gate)
            });
            match result {
                Ok(adapter) => (
                    adapter.platform() == "whatsapp",
                    Some(redact_display_text(adapter.config().api_base(), secrets)),
                    None,
                ),
                Err(error) => (
                    false,
                    None,
                    Some(redact_display_text(&error.to_string(), secrets)),
                ),
            }
        }
        _ => (false, None, None),
    };

    json!({
        "platform": "whatsapp",
        "crate": "hermes-platforms",
        "webhook": "GET/POST /webhooks/whatsapp",
        "route": "GET/POST /webhooks/whatsapp",
        "configured": configured,
        "api_base": api_base,
        "validation_error": validation_error,
        "auth": "hub.verify_token + X-Hub-Signature-256 + PairingGate",
    })
}

fn inspect_msgraph(secrets: &SecretScope) -> Value {
    let tenant_id = secrets.get("MSGRAPH_TENANT_ID");
    let access_token = secrets.get("MSGRAPH_ACCESS_TOKEN");
    let client_state = secrets.get("MSGRAPH_CLIENT_STATE");

    let (configured, api_base, validation_error) = match (
        tenant_id.as_deref(),
        access_token.as_deref(),
        client_state.as_deref(),
    ) {
        (Some(tenant), Some(token), Some(state)) => {
            let result = MsGraphConfig::new(tenant, token, state).and_then(|cfg| {
                let gate = PairingGate::new(b"msgraph-status-check")?;
                MsGraphAdapter::new(cfg, gate)
            });
            match result {
                Ok(adapter) => (
                    adapter.platform() == "msgraph",
                    Some(redact_display_text(adapter.config().api_base(), secrets)),
                    None,
                ),
                Err(error) => (
                    false,
                    None,
                    Some(redact_display_text(&error.to_string(), secrets)),
                ),
            }
        }
        _ => (false, None, None),
    };

    json!({
        "platform": "msgraph",
        "crate": "hermes-platforms",
        "webhook": "POST /webhooks/msgraph?validationToken=...",
        "route": "POST /webhooks/msgraph",
        "configured": configured,
        "api_base": api_base,
        "validation_error": validation_error,
        "auth": "validationToken + clientState + PairingGate",
    })
}

fn inspect_ntfy(secrets: &SecretScope) -> Value {
    let server_url = secrets.get("NTFY_SERVER_URL");
    let auth_token = secrets.get("NTFY_AUTH_TOKEN");

    // The raw server URL (which may be private or credential-bearing) and
    // the token are never emitted; only their presence is reported.
    let (configured, validation_error) = match (server_url.as_deref(), auth_token.as_deref()) {
        (Some(url), token) => {
            let result = NtfyConfig::new()
                .with_server_url(url)
                .and_then(|config| match token {
                    Some(token) => config.with_auth_token(token),
                    None => Ok(config),
                })
                .and_then(NtfyAdapter::new);
            match result {
                Ok(adapter) => (adapter.platform() == "ntfy", None),
                Err(error) => (
                    false,
                    Some(redact_display_text(&error.to_string(), secrets)),
                ),
            }
        }
        (None, _) => (false, None),
    };

    json!({
        "platform": "ntfy",
        "crate": "hermes-platforms",
        "webhook": Value::Null,
        "route": "POST /webhooks/ntfy",
        "configured": configured,
        "has_server_url": server_url.is_some(),
        "has_auth_token": auth_token.is_some(),
        "validation_error": validation_error,
        "auth": "Optional Bearer token (outbound-only)",
    })
}

fn inspect_matrix(secrets: &SecretScope) -> Value {
    let homeserver_url = secrets.get("MATRIX_HOMESERVER_URL");
    let access_token = secrets.get("MATRIX_ACCESS_TOKEN");

    // The raw homeserver URL and access token are never emitted; only their
    // presence is reported.
    let (configured, validation_error) = match (homeserver_url.as_deref(), access_token.as_deref())
    {
        (Some(url), Some(token)) => {
            match MatrixConfig::new(url, token).and_then(MatrixAdapter::new) {
                Ok(adapter) => (adapter.platform() == "matrix", None),
                Err(error) => (
                    false,
                    Some(redact_display_text(&error.to_string(), secrets)),
                ),
            }
        }
        _ => (false, None),
    };

    json!({
        "platform": "matrix",
        "crate": "hermes-platforms",
        "webhook": Value::Null,
        "route": "POST /webhooks/matrix",
        "configured": configured,
        "has_homeserver_url": homeserver_url.is_some(),
        "has_access_token": access_token.is_some(),
        "validation_error": validation_error,
        "auth": "Bearer access token (outbound-only)",
    })
}

fn inspect_mattermost(secrets: &SecretScope) -> Value {
    let server_url = secrets.get("MATTERMOST_URL");
    let bot_token = secrets.get("MATTERMOST_TOKEN");

    // The raw server URL (which may be private or credential-bearing) and the
    // bot token are never emitted; only their presence is reported.
    let (configured, validation_error) = match (server_url.as_deref(), bot_token.as_deref()) {
        (Some(url), Some(token)) => {
            match MattermostConfig::new(url, token).and_then(MattermostAdapter::new) {
                Ok(adapter) => (adapter.platform() == "mattermost", None),
                Err(error) => (
                    false,
                    Some(redact_display_text(&error.to_string(), secrets)),
                ),
            }
        }
        _ => (false, None),
    };

    json!({
        "platform": "mattermost",
        "crate": "hermes-platforms",
        "webhook": Value::Null,
        "route": "POST /webhooks/mattermost",
        "configured": configured,
        "has_server_url": server_url.is_some(),
        "has_bot_token": bot_token.is_some(),
        "validation_error": validation_error,
        "auth": "Bearer bot token (outbound-only)",
    })
}

fn inspect_signal(secrets: &SecretScope) -> Value {
    let bridge_url = secrets.get("SIGNAL_HTTP_URL");
    let account = secrets.get("SIGNAL_ACCOUNT");

    // The raw signal-cli bridge URL (which may be private or
    // credential-bearing) and the E.164 account number are never emitted;
    // only their presence is reported.
    let (configured, validation_error) = match (bridge_url.as_deref(), account.as_deref()) {
        (Some(url), Some(number)) => {
            let result = SignalConfig::new(url, number).and_then(|config| {
                let gate = PairingGate::new(b"signal-status-check")?;
                SignalAdapter::new(config, gate)
            });
            match result {
                Ok(adapter) => (adapter.platform() == "signal", None),
                Err(error) => (
                    false,
                    Some(redact_display_text(&error.to_string(), secrets)),
                ),
            }
        }
        _ => (false, None),
    };

    json!({
        "platform": "signal",
        "crate": "hermes-platforms",
        "webhook": Value::Null,
        "route": "POST /webhooks/signal",
        "configured": configured,
        "has_bridge_url": bridge_url.is_some(),
        "has_account": account.is_some(),
        "validation_error": validation_error,
        "auth": "Optional Bearer token or basic auth (outbound-only)",
    })
}

/// Transport mode reported for platforms mounted as webhook ingress routes.
const WEBHOOK_TRANSPORT_MODE: &str = "webhook";

/// Report webhook-token presence for a mounted platform without reading the token.
fn inspect_webhook_token(
    secrets: &SecretScope,
    platform: &str,
    secret_name: &str,
    route: &str,
) -> Value {
    let has_token = secrets.get(secret_name).is_some();
    json!({
        "platform": platform,
        "crate": "hermes-platforms",
        "route": route,
        "transport_mode": WEBHOOK_TRANSPORT_MODE,
        "configured": has_token,
        "has_token": has_token,
    })
}

/// Report webhook-secret presence for a mounted platform without reading the secret.
fn inspect_webhook_secret(
    secrets: &SecretScope,
    platform: &str,
    secret_name: &str,
    route: &str,
) -> Value {
    let has_secret = secrets.get(secret_name).is_some();
    json!({
        "platform": platform,
        "crate": "hermes-platforms",
        "route": route,
        "transport_mode": WEBHOOK_TRANSPORT_MODE,
        "configured": has_secret,
        "has_secret": has_secret,
    })
}

fn inspect_line(secrets: &SecretScope) -> Value {
    inspect_webhook_secret(
        secrets,
        "line",
        "LINE_CHANNEL_SECRET",
        "POST /webhooks/line",
    )
}

fn inspect_bluebubbles(secrets: &SecretScope) -> Value {
    inspect_webhook_token(
        secrets,
        "bluebubbles",
        "BLUEBUBBLES_WEBHOOK_TOKEN",
        "POST /webhooks/bluebubbles",
    )
}

fn inspect_email(secrets: &SecretScope) -> Value {
    let has_token = secrets.get("EMAIL_WEBHOOK_TOKEN").is_some();
    let has_trust_from_header = secrets.get("EMAIL_TRUST_FROM_HEADER").is_some_and(|value| {
        let trimmed = value.trim();
        trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
    });
    json!({
        "platform": "email",
        "crate": "hermes-platforms",
        "route": "POST /webhooks/email",
        "transport_mode": WEBHOOK_TRANSPORT_MODE,
        "configured": has_token,
        "has_token": has_token,
        "has_trust_from_header": has_trust_from_header,
    })
}

fn inspect_home_assistant(secrets: &SecretScope) -> Value {
    inspect_webhook_token(
        secrets,
        "home_assistant",
        "HOME_ASSISTANT_WEBHOOK_TOKEN",
        "POST /webhooks/home_assistant",
    )
}

fn inspect_feishu(secrets: &SecretScope) -> Value {
    inspect_webhook_token(
        secrets,
        "feishu",
        "FEISHU_WEBHOOK_TOKEN",
        "POST /webhooks/feishu",
    )
}

fn inspect_wecom(secrets: &SecretScope) -> Value {
    inspect_webhook_token(
        secrets,
        "wecom",
        "WECOM_WEBHOOK_TOKEN",
        "POST /webhooks/wecom",
    )
}

fn inspect_weixin(secrets: &SecretScope) -> Value {
    inspect_webhook_token(
        secrets,
        "weixin",
        "WEIXIN_WEBHOOK_TOKEN",
        "POST /webhooks/weixin",
    )
}

fn inspect_qq(secrets: &SecretScope) -> Value {
    inspect_webhook_token(secrets, "qq", "QQ_WEBHOOK_TOKEN", "POST /webhooks/qq")
}

fn inspect_sms(secrets: &SecretScope) -> Value {
    inspect_webhook_token(secrets, "sms", "SMS_WEBHOOK_TOKEN", "POST /webhooks/sms")
}

fn inspect_google_chat(secrets: &SecretScope) -> Value {
    inspect_webhook_token(
        secrets,
        "google_chat",
        "GOOGLE_CHAT_WEBHOOK_TOKEN",
        "POST /webhooks/google_chat",
    )
}

fn inspect_dingtalk(secrets: &SecretScope) -> Value {
    inspect_webhook_token(
        secrets,
        "dingtalk",
        "DINGTALK_WEBHOOK_TOKEN",
        "POST /webhooks/dingtalk",
    )
}

fn inspect_irc(secrets: &SecretScope) -> Value {
    inspect_webhook_token(secrets, "irc", "IRC_WEBHOOK_TOKEN", "POST /webhooks/irc")
}

fn inspect_simplex(secrets: &SecretScope) -> Value {
    inspect_webhook_token(
        secrets,
        "simplex",
        "SIMPLEX_WEBHOOK_TOKEN",
        "POST /webhooks/simplex",
    )
}

/// Maximum permitted size for a persisted delivery ledger JSON file (8 MiB).
pub(crate) const MAX_LEDGER_FILE_BYTES: u64 =
    hermes_platforms::delivery::MAX_LEDGER_SNAPSHOT_BYTES as u64;

pub(crate) fn load_delivery_ledger(path: &Path) -> HermesResult<(DeliveryLedger, bool)> {
    let Some(bytes) = read_regular_bytes_bounded(path, "delivery ledger", MAX_LEDGER_FILE_BYTES)?
    else {
        return Ok((DeliveryLedger::new(), false));
    };
    let raw = String::from_utf8(bytes).map_err(|error| {
        HermesError::Validation(format!(
            "delivery ledger '{}' is not valid UTF-8: {error}",
            path.display()
        ))
    })?;
    Ok((DeliveryLedger::from_json(&raw)?, true))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::io::Write;

    use hermes_ecosystem::evolve::{EvolveExitStatus, EvolveRunOutcome};

    use super::{
        Cli, EvalCommand, HermesError, Printer, SecretScope, SkillHubEntry, UpdateCommand,
        agents_summary, audit_one_line, filter_agent_rows_to_lineage, format_gateway_url,
        import_fragment, inspect_msgraph, inspect_whatsapp, render_evolve_outcome,
        run_connectors_cli, run_eval, run_gateway_platforms, run_update, skills_hub_client,
        skills_hub_entry_line, skills_hub_search_value, update_signature_policy,
        validate_manifest_download_url, validate_worktree_ref,
    };
    #[cfg(unix)]
    use super::{count_assets, web_bundle_available};
    use crate::Command;
    use clap::Parser as _;
    use serde_json::{Value, json};

    /// Writer that fails every write the way a vanished stdout reader does.
    struct LostStdoutWriter {
        kind: std::io::ErrorKind,
        raw_os_error: Option<i32>,
    }

    impl LostStdoutWriter {
        fn broken_pipe() -> Self {
            Self {
                kind: std::io::ErrorKind::BrokenPipe,
                raw_os_error: None,
            }
        }

        #[cfg(unix)]
        fn unix_eio() -> Self {
            Self {
                kind: std::io::ErrorKind::Other,
                raw_os_error: Some(crate::UNIX_EIO),
            }
        }

        fn io_error(&self) -> std::io::Error {
            match self.raw_os_error {
                Some(code) => std::io::Error::from_raw_os_error(code),
                None => std::io::Error::new(self.kind, "lost stdout"),
            }
        }
    }

    impl Write for LostStdoutWriter {
        fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
            Err(self.io_error())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Err(self.io_error())
        }
    }

    fn captured_outcome(exit_code: i32) -> EvolveRunOutcome {
        EvolveRunOutcome {
            exit_code,
            status: EvolveExitStatus::from_code(exit_code).unwrap(),
            stdout: "evolve stdout\n".to_owned(),
            stderr: "evolve stderr\n".to_owned(),
            truncated: false,
        }
    }

    #[test]
    fn preserves_evolve_statuses_at_process_boundary() {
        for (status, expected) in [
            (EvolveExitStatus::Success, 0),
            (EvolveExitStatus::DomainError, 1),
            (EvolveExitStatus::Usage, 2),
            (EvolveExitStatus::NoImprovement, 3),
            (EvolveExitStatus::EvaluationSkipped, 4),
            (EvolveExitStatus::BudgetExhausted, 5),
        ] {
            assert_eq!(i32::from(crate::process_exit_code(status.code())), expected);
        }
    }

    #[test]
    fn text_lost_stdout_preserves_zero_evolve_exit_code() {
        let secrets = SecretScope::in_memory();
        let mut writer = LostStdoutWriter::broken_pipe();
        let mut printer = Printer::new(&mut writer, false);
        let code = render_evolve_outcome(&secrets, &captured_outcome(0), &mut printer).unwrap();
        assert_eq!(code, 0);
    }

    #[test]
    fn text_lost_stdout_preserves_nonzero_evolve_exit_code() {
        let secrets = SecretScope::in_memory();
        let mut writer = LostStdoutWriter::broken_pipe();
        let mut printer = Printer::new(&mut writer, false);
        let code = render_evolve_outcome(&secrets, &captured_outcome(3), &mut printer).unwrap();
        assert_eq!(code, 3);
    }

    #[test]
    fn json_lost_stdout_preserves_zero_evolve_exit_code() {
        let secrets = SecretScope::in_memory();
        let mut writer = LostStdoutWriter::broken_pipe();
        let mut printer = Printer::new(&mut writer, true);
        let code = render_evolve_outcome(&secrets, &captured_outcome(0), &mut printer).unwrap();
        assert_eq!(code, 0);
    }

    #[test]
    fn json_lost_stdout_preserves_nonzero_evolve_exit_code() {
        let secrets = SecretScope::in_memory();
        let mut writer = LostStdoutWriter::broken_pipe();
        let mut printer = Printer::new(&mut writer, true);
        let code = render_evolve_outcome(&secrets, &captured_outcome(3), &mut printer).unwrap();
        assert_eq!(code, 3);
    }

    #[cfg(unix)]
    #[test]
    fn unix_eio_lost_stdout_preserves_nonzero_evolve_exit_code() {
        let secrets = SecretScope::in_memory();
        for json in [false, true] {
            let mut writer = LostStdoutWriter::unix_eio();
            let mut printer = Printer::new(&mut writer, json);
            let code = render_evolve_outcome(&secrets, &captured_outcome(3), &mut printer).unwrap();
            assert_eq!(code, 3);
        }
    }

    #[test]
    fn rendering_failures_that_are_not_lost_stdout_still_propagate() {
        let secrets = SecretScope::in_memory();
        let mut writer = LostStdoutWriter {
            kind: std::io::ErrorKind::PermissionDenied,
            raw_os_error: None,
        };
        let mut printer = Printer::new(&mut writer, false);
        let error =
            render_evolve_outcome(&secrets, &captured_outcome(3), &mut printer).unwrap_err();
        assert!(
            matches!(
                &error,
                HermesError::Io(io_error) if io_error.kind() == std::io::ErrorKind::PermissionDenied
            ),
            "{error}"
        );
    }

    #[test]
    fn audit_one_line_escapes_terminal_controls_and_backslashes() {
        assert_eq!(audit_one_line("plain café 北"), "plain café 北");
        assert_eq!(
            audit_one_line("a\\b\n\t\r\u{1b}\u{202e}\u{200b}\u{2028}"),
            "a\\\\b\\n\\t\\r\\u{1b}\\u{202e}\\u{200b}\\u{2028}"
        );
        assert_eq!(audit_one_line(r"\n"), r"\\n");
    }

    #[test]
    fn audit_one_line_escapes_boundaries_and_path_escape_details() {
        for (scalar, expected) in [
            ('\n', r"\n"),
            ('\r', r"\r"),
            ('\t', r"\t"),
            ('\u{0000}', r"\u{0}"),
            ('\u{0001}', r"\u{1}"),
            ('\u{0008}', r"\u{8}"),
            ('\u{000b}', r"\u{b}"),
            ('\u{000c}', r"\u{c}"),
            ('\u{001b}', r"\u{1b}"),
            ('\u{001f}', r"\u{1f}"),
            ('\u{007f}', r"\u{7f}"),
            ('\u{0080}', r"\u{80}"),
            ('\u{0085}', r"\u{85}"),
            ('\u{009f}', r"\u{9f}"),
            ('\u{00ad}', r"\u{ad}"),
            ('\u{034f}', r"\u{34f}"),
            ('\u{061c}', r"\u{61c}"),
            ('\u{180e}', r"\u{180e}"),
            ('\u{200b}', r"\u{200b}"),
            ('\u{200f}', r"\u{200f}"),
            ('\u{2028}', r"\u{2028}"),
            ('\u{2029}', r"\u{2029}"),
            ('\u{202a}', r"\u{202a}"),
            ('\u{202e}', r"\u{202e}"),
            ('\u{2060}', r"\u{2060}"),
            ('\u{2066}', r"\u{2066}"),
            ('\u{2069}', r"\u{2069}"),
            ('\u{206f}', r"\u{206f}"),
            ('\u{feff}', r"\u{feff}"),
            ('\u{e0000}', r"\u{e0000}"),
            ('\u{e007f}', r"\u{e007f}"),
        ] {
            let escaped = audit_one_line(&scalar.to_string());
            assert_eq!(escaped, expected, "U+{:04X}", u32::from(scalar));
            assert!(
                !escaped.contains(scalar),
                "output retained U+{:04X}",
                u32::from(scalar)
            );
        }

        let detail = "path_escape: root/bad\n\u{1b}\u{202e}\\name";
        let escaped = audit_one_line(detail);
        assert_eq!(escaped, "path_escape: root/bad\\n\\u{1b}\\u{202e}\\\\name");
        for scalar in ['\n', '\u{1b}', '\u{202e}'] {
            assert!(!escaped.contains(scalar));
        }
    }

    #[test]
    fn import_fragment_redacts_configured_secret_values() {
        let mut scope = SecretScope::in_memory();
        scope
            .set("TEST_IMPORT_SECRET", "fragment-sentinel-value")
            .unwrap();
        assert_eq!(
            import_fragment("notes/fragment-sentinel-value/end", &scope),
            "notes/[REDACTED]/end"
        );
        assert_eq!(import_fragment("plain café 北", &scope), "plain café 北");
        assert_eq!(
            import_fragment("control\u{1b}fragment-sentinel-value", &scope),
            "control\\u{1b}[REDACTED]"
        );
    }

    #[test]
    fn update_signature_policy_fails_closed_and_rejects_conflicts() {
        let conflict = update_signature_policy(true, true);
        assert!(
            matches!(
                &conflict,
                Err(HermesError::Validation(message))
                    if message == "--require-signature cannot be combined with --allow-unsigned"
            ),
            "{conflict:?}"
        );
        assert!(update_signature_policy(true, false).unwrap());
        assert!(update_signature_policy(false, false).unwrap());
        assert!(!update_signature_policy(false, true).unwrap());
    }

    #[test]
    fn manifest_download_url_rejects_credentials_and_non_https() {
        let credentialed_url = format!(
            "https://{}hermes",
            ["user:pass", "releases.example.invalid/"].join("@")
        );
        let credentialed = validate_manifest_download_url(&credentialed_url, false);
        assert!(matches!(&credentialed, Err(HermesError::Security(_))));
        let username_only_url = format!(
            "https://{}hermes",
            ["user", "releases.example.invalid/"].join("@")
        );
        let username_only = validate_manifest_download_url(&username_only_url, true);
        assert!(matches!(&username_only, Err(HermesError::Security(_))));
        assert!(
            validate_manifest_download_url("https://releases.example.invalid/hermes", true).is_ok()
        );
        let insecure =
            validate_manifest_download_url("http://releases.example.invalid/hermes", true);
        assert!(matches!(&insecure, Err(HermesError::Security(_))));
    }

    #[test]
    fn skills_hub_client_requires_source_for_index_url() {
        let missing_source = skills_hub_client(
            true,
            None,
            Some("https://index.example.invalid/index.json"),
            false,
            None,
        );
        assert!(
            matches!(
                &missing_source,
                Err(HermesError::Validation(message))
                    if message == "--index-url requires --source to be specified"
            ),
            "{missing_source:?}"
        );
        assert!(skills_hub_client(true, None, None, false, None).is_ok());
    }

    #[test]
    fn gateway_url_brackets_ipv6_literals() {
        assert_eq!(format_gateway_url("::1", 8080), "http://[::1]:8080");
        assert_eq!(format_gateway_url("fe80::1", 80), "http://[fe80::1]:80");
        assert_eq!(
            format_gateway_url("127.0.0.1", 3000),
            "http://127.0.0.1:3000"
        );
        assert_eq!(
            format_gateway_url("localhost", 8080),
            "http://localhost:8080"
        );
        assert_eq!(format_gateway_url("[::1]", 8080), "http://[::1]:8080");
    }

    #[test]
    fn worktree_refs_reject_leading_dash() {
        let rejected = validate_worktree_ref("name", "-evil");
        assert!(
            matches!(
                &rejected,
                Err(HermesError::Validation(message))
                    if message == "worktree name must not start with '-'"
            ),
            "{rejected:?}"
        );
        let rejected_branch = validate_worktree_ref("branch", "-inject");
        assert!(
            matches!(
                &rejected_branch,
                Err(HermesError::Validation(message))
                    if message == "worktree branch must not start with '-'"
            ),
            "{rejected_branch:?}"
        );
        assert!(validate_worktree_ref("name", "feature-a").is_ok());
        assert!(validate_worktree_ref("branch", "feat/ok").is_ok());
        assert!(validate_worktree_ref("base", "main").is_ok());
    }

    #[test]
    #[cfg(unix)]
    fn web_bundle_available_rejects_symlinks_and_reports_missing_dirs() {
        let parent = tempfile::tempdir().unwrap();
        let missing = parent.path().join("missing-web-dist");
        assert!(!web_bundle_available(&missing).unwrap());

        let dist = tempfile::tempdir().unwrap();
        std::fs::write(dist.path().join("index.html"), "<html></html>").unwrap();
        assert!(web_bundle_available(dist.path()).unwrap());

        let linked_index = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(
            dist.path().join("index.html"),
            linked_index.path().join("index.html"),
        )
        .unwrap();
        let index_error = web_bundle_available(linked_index.path()).unwrap_err();
        assert!(
            matches!(&index_error, HermesError::Security(message) if message.contains("symlink")),
            "{index_error:?}"
        );

        let linked_dir = tempfile::tempdir().unwrap();
        let link_path = linked_dir.path().join("linked-dist");
        std::os::unix::fs::symlink(dist.path(), &link_path).unwrap();
        let dir_error = web_bundle_available(&link_path).unwrap_err();
        assert!(
            matches!(&dir_error, HermesError::Security(message) if message.contains("symlink")),
            "{dir_error:?}"
        );
    }

    #[test]
    #[cfg(unix)]
    fn count_assets_skips_symlinks_and_missing_dirs() {
        let assets = tempfile::tempdir().unwrap();
        std::fs::write(assets.path().join("main.js"), b"console.log(1);").unwrap();
        std::fs::write(assets.path().join("theme.css"), b"body{}").unwrap();
        std::os::unix::fs::symlink(
            assets.path().join("main.js"),
            assets.path().join("main.js.link"),
        )
        .unwrap();
        assert_eq!(count_assets(assets.path()), 2);
        assert_eq!(
            count_assets(&assets.path().join("missing-assets")),
            0,
            "missing asset dirs report zero"
        );
    }

    #[test]
    fn inspect_whatsapp_and_msgraph_redact_secret_scoped_api_base_values() {
        let mut scope = SecretScope::in_memory();
        scope.set("WHATSAPP_PHONE_NUMBER_ID", "1234567890").unwrap();
        scope
            .set("WHATSAPP_ACCESS_TOKEN", "wa-access-token-value")
            .unwrap();
        scope
            .set("WHATSAPP_APP_SECRET", "graph.facebook.com")
            .unwrap();
        scope
            .set("WHATSAPP_VERIFY_TOKEN", "wa-verify-token-value")
            .unwrap();
        let whatsapp = inspect_whatsapp(&scope);
        assert_eq!(whatsapp["configured"], true);
        assert_eq!(whatsapp["api_base"], "https://[REDACTED]/v21.0");

        scope
            .set("MSGRAPH_TENANT_ID", "graph.microsoft.com")
            .unwrap();
        scope
            .set("MSGRAPH_ACCESS_TOKEN", "ms-access-token-value")
            .unwrap();
        scope
            .set("MSGRAPH_CLIENT_STATE", "ms-client-state-value")
            .unwrap();
        let msgraph = inspect_msgraph(&scope);
        assert_eq!(msgraph["configured"], true);
        assert_eq!(msgraph["api_base"], "https://[REDACTED]/v1.0");
    }

    fn gateway_platforms_json_output(home: &std::path::Path) -> String {
        let cli = Cli::try_parse_from([
            "hermes",
            "--home",
            home.to_str().unwrap(),
            "gateway",
            "platforms",
            "--json",
        ])
        .unwrap();
        let mut output = Vec::new();
        let mut printer = Printer::new(&mut output, true);
        run_gateway_platforms(&cli, None, &mut printer).unwrap();
        String::from_utf8(output).unwrap()
    }

    #[test]
    fn gateway_platforms_email_trust_flag_requires_explicit_opt_in() {
        for (raw, expected) in [
            ("0", false),
            ("false", false),
            ("1", true),
            ("true", true),
            (" 1 ", true),
            ("  TrUe  ", true),
        ] {
            let mut secrets = SecretScope::in_memory();
            secrets.set("EMAIL_TRUST_FROM_HEADER", raw).unwrap();
            let report = super::inspect_email(&secrets);
            assert_eq!(
                report["has_trust_from_header"].as_bool(),
                Some(expected),
                "unexpected trust-from-header report for {raw:?}"
            );
        }
    }

    #[test]
    fn gateway_platforms_json_lists_every_mounted_route() {
        let home = tempfile::tempdir().unwrap();
        let raw = gateway_platforms_json_output(home.path());
        let report: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(report["count"], 23);
        let platforms = report["platforms"].as_array().unwrap();
        assert_eq!(platforms.len(), 23);

        let mounted_routes: &[(&str, &str)] = &[
            ("telegram", "POST /webhooks/telegram"),
            ("discord", "POST /webhooks/discord"),
            ("slack", "POST /webhooks/slack"),
            ("whatsapp", "GET/POST /webhooks/whatsapp"),
            ("msgraph", "POST /webhooks/msgraph"),
            ("webhook", "POST /webhooks/webhook"),
            ("ntfy", "POST /webhooks/ntfy"),
            ("matrix", "POST /webhooks/matrix"),
            ("mattermost", "POST /webhooks/mattermost"),
            ("signal", "POST /webhooks/signal"),
            ("line", "POST /webhooks/line"),
            ("bluebubbles", "POST /webhooks/bluebubbles"),
            ("email", "POST /webhooks/email"),
            ("home_assistant", "POST /webhooks/home_assistant"),
            ("feishu", "POST /webhooks/feishu"),
            ("wecom", "POST /webhooks/wecom"),
            ("weixin", "POST /webhooks/weixin"),
            ("qq", "POST /webhooks/qq"),
            ("sms", "POST /webhooks/sms"),
            ("google_chat", "POST /webhooks/google_chat"),
            ("dingtalk", "POST /webhooks/dingtalk"),
            ("irc", "POST /webhooks/irc"),
            ("simplex", "POST /webhooks/simplex"),
        ];
        for &(name, route) in mounted_routes {
            let Some(entry) = platforms.iter().find(|entry| entry["platform"] == name) else {
                panic!("missing gateway platform route for {name}");
            };
            assert_eq!(entry["route"], route, "unexpected route for {name}");
            assert!(
                entry["configured"].is_boolean(),
                "configured must be a boolean for {name}"
            );
        }

        let mut names: Vec<&str> = platforms
            .iter()
            .map(|entry| entry["platform"].as_str().unwrap_or_default())
            .collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), platforms.len(), "duplicate platform entry");
    }

    #[test]
    fn gateway_platforms_json_redacts_platform_secrets() {
        let home = tempfile::tempdir().unwrap();
        let mut scope = SecretScope::load(&home.path().join(".env"), false).unwrap();
        let configured_secrets: &[(&str, &str)] = &[
            ("TELEGRAM_BOT_TOKEN", "telegram-bot-token-sentinel"),
            ("DISCORD_BOT_TOKEN", "discord-bot-token-sentinel"),
            ("SLACK_BOT_TOKEN", "slack-bot-token-sentinel"),
            (
                "HERMES_GATEWAY_WEBHOOK_SECRET",
                "gateway-webhook-secret-sentinel",
            ),
            ("WHATSAPP_PHONE_NUMBER_ID", "1234567890"),
            ("WHATSAPP_ACCESS_TOKEN", "wa-access-token-sentinel"),
            ("WHATSAPP_APP_SECRET", "graph.facebook.com"),
            ("WHATSAPP_VERIFY_TOKEN", "wa-verify-token-sentinel"),
            ("MSGRAPH_TENANT_ID", "graph.microsoft.com"),
            ("MSGRAPH_ACCESS_TOKEN", "ms-access-token-sentinel"),
            ("MSGRAPH_CLIENT_STATE", "ms-client-state-sentinel"),
            (
                "EMAIL_TRUST_FROM_HEADER",
                "email-trust-from-header-sentinel",
            ),
            ("EMAIL_API_BASE", "https://email-api-base.example.invalid"),
            (
                "HOME_ASSISTANT_API_BASE",
                "https://home-assistant-api-base.example.invalid",
            ),
            ("LINE_CHANNEL_SECRET", "line-channel-secret-sentinel"),
            (
                "BLUEBUBBLES_WEBHOOK_TOKEN",
                "bluebubbles-webhook-token-sentinel",
            ),
            ("EMAIL_WEBHOOK_TOKEN", "email-webhook-token-sentinel"),
            (
                "HOME_ASSISTANT_WEBHOOK_TOKEN",
                "home-assistant-webhook-token-sentinel",
            ),
            ("FEISHU_WEBHOOK_TOKEN", "feishu-webhook-token-sentinel"),
            ("WECOM_WEBHOOK_TOKEN", "wecom-webhook-token-sentinel"),
            ("WEIXIN_WEBHOOK_TOKEN", "weixin-webhook-token-sentinel"),
            ("QQ_WEBHOOK_TOKEN", "qq-webhook-token-sentinel"),
            ("SMS_WEBHOOK_TOKEN", "sms-webhook-token-sentinel"),
            (
                "GOOGLE_CHAT_WEBHOOK_TOKEN",
                "google-chat-webhook-token-sentinel",
            ),
            ("DINGTALK_WEBHOOK_TOKEN", "dingtalk-webhook-token-sentinel"),
            ("IRC_WEBHOOK_TOKEN", "irc-webhook-token-sentinel"),
            ("SIMPLEX_WEBHOOK_TOKEN", "simplex-webhook-token-sentinel"),
        ];
        for &(name, value) in configured_secrets {
            scope.set(name, value).unwrap();
        }
        scope.save_atomic().unwrap();

        let raw = gateway_platforms_json_output(home.path());

        for &(name, value) in configured_secrets {
            assert!(
                !raw.contains(value),
                "gateway platform report leaked {name}"
            );
        }
        assert!(!raw.contains("graph.facebook.com"), "{raw}");
        assert!(!raw.contains("graph.microsoft.com"), "{raw}");

        let report: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(report["count"], 23);
        let platforms = report["platforms"].as_array().unwrap();
        assert_eq!(platforms.len(), 23);

        let webhook_presence_fields: &[(&str, &str)] = &[
            ("line", "has_secret"),
            ("bluebubbles", "has_token"),
            ("email", "has_token"),
            ("home_assistant", "has_token"),
            ("feishu", "has_token"),
            ("wecom", "has_token"),
            ("weixin", "has_token"),
            ("qq", "has_token"),
            ("sms", "has_token"),
            ("google_chat", "has_token"),
            ("dingtalk", "has_token"),
            ("irc", "has_token"),
            ("simplex", "has_token"),
        ];
        for &(name, presence_field) in webhook_presence_fields {
            let Some(entry) = platforms.iter().find(|entry| entry["platform"] == name) else {
                panic!("missing gateway platform entry for {name}");
            };
            assert_eq!(entry["configured"], true, "{name} should be configured");
            assert_eq!(
                entry[presence_field], true,
                "{name} should report {presence_field}"
            );
            assert_eq!(entry["transport_mode"], "webhook");
        }

        let Some(email) = platforms.iter().find(|entry| entry["platform"] == "email") else {
            panic!("missing email platform entry");
        };
        assert_eq!(email["has_trust_from_header"], false);

        let Some(whatsapp) = platforms
            .iter()
            .find(|entry| entry["platform"] == "whatsapp")
        else {
            panic!("missing whatsapp platform entry");
        };
        assert_eq!(whatsapp["api_base"], "https://[REDACTED]/v21.0");
        let Some(msgraph) = platforms
            .iter()
            .find(|entry| entry["platform"] == "msgraph")
        else {
            panic!("missing msgraph platform entry");
        };
        assert_eq!(msgraph["api_base"], "https://[REDACTED]/v1.0");
    }

    #[tokio::test]
    async fn eval_inspect_redacts_secrets_in_json_and_human_output() {
        let home = tempfile::tempdir().unwrap();
        let mut scope = SecretScope::load(&home.path().join(".env"), false).unwrap();
        scope
            .set("TEST_EVAL_SECRET", "eval-sentinel-value")
            .unwrap();
        scope.save_atomic().unwrap();
        let suite = home.path().join("suite.jsonl");
        std::fs::write(
            &suite,
            concat!(
                "{\"id\":\"case-1\",\"prompt\":\"leak eval-sentinel-value now\",\"tags\":[\"smoke\"]}\n",
                "{\"id\":\"esc\\u001b[31m\",\"prompt\":\"eval-sentinel-value\"}\n",
            ),
        )
        .unwrap();
        let cli = Cli::try_parse_from([
            "hermes",
            "--home",
            home.path().to_str().unwrap(),
            "eval",
            "inspect",
            suite.to_str().unwrap(),
        ])
        .unwrap();
        let Some(Command::Eval(command)) = &cli.command else {
            panic!("expected eval command");
        };
        assert!(matches!(command, EvalCommand::Inspect { .. }));

        let mut json_output = Vec::new();
        let mut printer = Printer::new(&mut json_output, true);
        run_eval(&cli, command, &mut printer).await.unwrap();
        let json_text = String::from_utf8(json_output).unwrap();
        assert!(!json_text.contains("eval-sentinel-value"));
        assert!(json_text.contains("[REDACTED]"));

        let mut human_output = Vec::new();
        let mut printer = Printer::new(&mut human_output, false);
        run_eval(&cli, command, &mut printer).await.unwrap();
        let human = String::from_utf8(human_output).unwrap();
        assert!(!human.contains("eval-sentinel-value"));
        assert!(human.contains("esc\\u{1b}[31m"));
        assert!(!human.contains('\u{1b}'));
    }

    #[tokio::test]
    async fn update_check_redacts_credential_bearing_download_urls() {
        let home = tempfile::tempdir().unwrap();
        let mut scope = SecretScope::load(&home.path().join(".env"), false).unwrap();
        scope
            .set("TEST_UPDATE_SECRET", "um-update-sentinel-value-7731")
            .unwrap();
        scope.save_atomic().unwrap();

        let manifest_path = home.path().join("manifest.json");
        std::fs::write(
            &manifest_path,
            serde_json::json!({
                "version": "0.2.0",
                "sha256": "a".repeat(64),
                "download_url": "https://releases.example.invalid/um-update-sentinel-value-7731/hermes?api_key=um-query-token-9931",
                "notes": "release notes",
                "target": hermes_ecosystem::current_release_target(),
            })
            .to_string(),
        )
        .unwrap();

        let cli = Cli::try_parse_from([
            "hermes",
            "--home",
            home.path().to_str().unwrap(),
            "update",
            "check",
            "--manifest-file",
            manifest_path.to_str().unwrap(),
            "--allow-unsigned",
        ])
        .unwrap();
        let Some(Command::Update(command)) = &cli.command else {
            panic!("expected update command");
        };
        assert!(matches!(command, UpdateCommand::Check { .. }));

        let mut human_output = Vec::new();
        let mut printer = Printer::new(&mut human_output, false);
        run_update(&cli, command, &mut printer).await.unwrap();
        let human = String::from_utf8(human_output).unwrap();
        assert!(human.contains("Update available"), "{human}");
        assert!(human.contains("releases.example.invalid"), "{human}");
        assert!(!human.contains("um-update-sentinel-value-7731"), "{human}");
        assert!(!human.contains("um-query-token-9931"), "{human}");
        assert!(human.contains("[REDACTED]"), "{human}");

        let mut json_output = Vec::new();
        let mut printer = Printer::new(&mut json_output, true);
        run_update(&cli, command, &mut printer).await.unwrap();
        let json_text = String::from_utf8(json_output).unwrap();
        assert!(
            !json_text.contains("um-update-sentinel-value-7731"),
            "{json_text}"
        );
        assert!(!json_text.contains("um-query-token-9931"), "{json_text}");
        assert!(json_text.contains("[REDACTED]"), "{json_text}");
    }

    #[test]
    fn skills_hub_search_redacts_credential_bearing_entries() {
        let mut scope = SecretScope::in_memory();
        scope
            .set("TEST_HUB_SECRET", "sh-scope-sentinel-value-4417")
            .unwrap();
        let entry = SkillHubEntry {
            name: "leaky-skill".to_owned(),
            version: "1.2.3".to_owned(),
            description: "Fetch docs from https://index.example.invalid/docs?api_key=sh-query-token-9931 (token sh-scope-sentinel-value-4417)".to_owned(),
            source: hermes_ecosystem::SkillHubSource::Official,
            download_url: "https://index.example.invalid/skills/leaky-skill/SKILL.md?api_key=sh-download-token-8842"
                .to_owned(),
            sha256: "c".repeat(64),
            category: None,
            tags: Vec::new(),
            author: None,
            identifier: None,
            extra_files: Vec::new(),
        };

        let value = skills_hub_search_value(std::slice::from_ref(&entry), &scope).unwrap();
        let json_text = value.to_string();
        assert!(json_text.contains("leaky-skill"), "{json_text}");
        assert!(!json_text.contains("sh-query-token-9931"), "{json_text}");
        assert!(!json_text.contains("sh-download-token-8842"), "{json_text}");
        assert!(
            !json_text.contains("sh-scope-sentinel-value-4417"),
            "{json_text}"
        );
        assert!(json_text.contains("[REDACTED]"), "{json_text}");

        let line = skills_hub_entry_line(&entry, &scope);
        assert!(line.contains("leaky-skill"), "{line}");
        assert!(line.contains("1.2.3"), "{line}");
        assert!(!line.contains("sh-query-token-9931"), "{line}");
        assert!(!line.contains("sh-scope-sentinel-value-4417"), "{line}");
        assert!(line.contains("[REDACTED]"), "{line}");
    }

    fn connector_cli(home: &std::path::Path, connector: &str, tool: &str) -> Cli {
        let home = home.to_string_lossy();
        Cli::try_parse_from([
            "hermes",
            "--home",
            home.as_ref(),
            "connectors",
            "call",
            connector,
            tool,
        ])
        .unwrap()
    }

    async fn run_connector(cli: &Cli) -> (u8, Value, String) {
        let Some(Command::Connectors(command)) = &cli.command else {
            panic!("connectors call must parse");
        };
        let mut output = Vec::new();
        let code = run_connectors_cli(cli, command, &mut output).await;
        let text = String::from_utf8(output).unwrap();
        let value = serde_json::from_str(&text).unwrap();
        (code, value, text)
    }

    #[tokio::test]
    async fn connector_profile_refusal_prints_structured_json_and_exits_one() {
        let directory = tempfile::tempdir().unwrap();
        let markers = directory.path().join("profiles_run_elsewhere");
        std::fs::create_dir_all(&markers).unwrap();
        std::fs::write(markers.join("default.json"), "{}").unwrap();
        for (connector, tool) in [("mcp:docs", "read_note"), ("gmail", "GMAIL_FETCH_EMAILS")] {
            let cli = connector_cli(directory.path(), connector, tool);
            let (code, value, text) = run_connector(&cli).await;
            assert_eq!(code, 1, "{connector}");
            assert_eq!(value["error"]["code"], "PROFILE_RUNS_ELSEWHERE");
            assert_eq!(text.lines().count(), 1);
        }
    }

    #[tokio::test]
    async fn connector_signed_out_uses_the_sign_in_exit_code() {
        let directory = tempfile::tempdir().unwrap();
        let cli = connector_cli(directory.path(), "gmail", "GMAIL_FETCH_EMAILS");
        let (code, value, text) = run_connector(&cli).await;
        assert_eq!(code, 3);
        assert_eq!(value["error"]["code"], "SIGN_IN_REQUIRED");
        assert!(
            value["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("hermes auth upgrade"))
        );
        assert_eq!(text.lines().count(), 1);
    }

    #[tokio::test]
    async fn connector_enablement_gates_run_before_sign_in() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("config.yaml"),
            "tools:\n  connectors:\n    enabled: false\n",
        )
        .unwrap();
        let cli = connector_cli(directory.path(), "gmail", "GMAIL_FETCH_EMAILS");
        let (code, value, _) = run_connector(&cli).await;
        assert_eq!(
            (code, value["error"]["code"].as_str()),
            (1, Some("CONNECTORS_OFF"))
        );

        std::fs::write(
            directory.path().join("config.yaml"),
            "tools:\n  connectors:\n    disabled_connectors: [gmail]\n",
        )
        .unwrap();
        let (code, value, _) = run_connector(&cli).await;
        assert_eq!(
            (code, value["error"]["code"].as_str()),
            (1, Some("CONNECTOR_OFF_FOR_AGENT"))
        );
    }

    #[tokio::test]
    async fn connector_mcp_trust_and_cost_are_refused_before_connecting() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("config.yaml"),
            "mcp_servers:\n  docs:\n    command: /bin/sh\n    args: [\"-c\", \"exit 0\"]\n    trust: untrusted\n",
        )
        .unwrap();
        let cli = connector_cli(directory.path(), "mcp:docs", "echo");
        let (code, value, _) = run_connector(&cli).await;
        assert_eq!(
            (code, value["error"]["code"].as_str()),
            (1, Some("NOT_READ_ONLY"))
        );

        std::fs::write(
            directory.path().join("config.yaml"),
            "mcp_servers:\n  docs:\n    command: /bin/sh\n    args: [\"-c\", \"exit 0\"]\n    trust: full\n    tool_costs:\n      echo: 1\n",
        )
        .unwrap();
        let (code, value, _) = run_connector(&cli).await;
        assert_eq!(
            (code, value["error"]["code"].as_str()),
            (1, Some("PAID_TOOL"))
        );
    }

    #[tokio::test]
    async fn connector_missing_mcp_server_is_structured_json() {
        let directory = tempfile::tempdir().unwrap();
        let cli = connector_cli(directory.path(), "mcp:missing", "echo");
        let (code, value, text) = run_connector(&cli).await;
        assert_eq!(code, 1);
        assert_eq!(value["error"]["code"], "SERVER_NOT_FOUND");
        assert_eq!(text.lines().count(), 1);
    }

    #[test]
    fn agents_summary_keeps_queued_work_distinct_and_reports_api_calls() {
        let rows = json!([
            {
                "child_session_id": "child-r",
                "status": "running",
                "task_index": 0,
                "api_calls": 7,
                "current_tool": "read_file",
                "seconds_since_activity": 3.4
            },
            {
                "child_session_id": "child-q",
                "status": "queued",
                "task_index": 1,
                "reason": "waiting for a worker slot"
            }
        ])
        .as_array()
        .cloned()
        .unwrap();
        let summary = agents_summary(&rows, &[], 8);
        assert!(
            summary.contains("Subagents: 1 running, 1 queued"),
            "{summary}"
        );
        assert!(
            summary.contains("#1 child-r [running] api calls: 7, read_file"),
            "{summary}"
        );
        assert!(
            summary.contains("#2 child-q [queued] waiting for a worker slot"),
            "{summary}"
        );
        assert!(!summary.contains("#2 child-q [running]"), "{summary}");
        assert!(!summary.contains("Recent failures:"), "{summary}");
    }

    #[test]
    fn agents_summary_names_recent_failures_and_their_reasons() {
        let failures = vec![hermes_storage::FailedDelegation {
            delegation_id: "deleg-3".to_owned(),
            task_index: 1,
            status: "never_started".to_owned(),
            goal: "audit the worktree".to_owned(),
            error: Some("Stopped before it started.".to_owned()),
            dispatched_at: 100.0,
            completed_at: Some(100.0),
        }];
        let summary = agents_summary(&[], &failures, 8);
        assert!(summary.contains("Recent failures:"), "{summary}");
        assert!(
            summary
                .contains("deleg-3 · 2/2] audit the worktree  (0s) - Stopped before it started."),
            "{summary}"
        );
    }

    #[test]
    fn agents_summary_sorts_running_then_queued_then_finished_chronologically() {
        let rows = json!([
            {
                "child_session_id": "child-done-new",
                "status": "completed",
                "started_at": 50.0,
                "task_index": 3
            },
            {
                "child_session_id": "child-queued",
                "status": "queued",
                "task_index": 1,
                "reason": "waiting for a worker slot"
            },
            {
                "child_session_id": "child-done-old",
                "status": "failed",
                "started_at": 30.0,
                "task_index": 2
            },
            {
                "child_session_id": "child-run",
                "status": "running",
                "started_at": 10.0,
                "task_index": 0,
                "api_calls": 4
            }
        ])
        .as_array()
        .cloned()
        .unwrap();
        let summary = agents_summary(&rows, &[], 8);
        assert!(
            summary.contains("Subagents: 1 running, 1 queued, 2 finished"),
            "{summary}"
        );
        for label in [
            "#1 child-run",
            "#2 child-queued",
            "#3 child-done-old",
            "#4 child-done-new",
        ] {
            assert!(summary.contains(label), "{label} missing: {summary}");
        }
        let positions = [
            summary.find("#1 child-run").unwrap(),
            summary.find("#2 child-queued").unwrap(),
            summary.find("#3 child-done-old").unwrap(),
            summary.find("#4 child-done-new").unwrap(),
        ];
        assert!(
            positions[0] < positions[1]
                && positions[1] < positions[2]
                && positions[2] < positions[3],
            "{summary}"
        );
    }

    #[test]
    fn agents_summary_truncates_after_sorting_so_live_work_is_never_capped_away() {
        let mut rows = Vec::new();
        for index in 0..9 {
            rows.push(json!({
                "child_session_id": format!("child-done-{index}"),
                "status": "completed",
                "started_at": f64::from(index),
                "task_index": index,
            }));
        }
        rows.push(json!({
            "child_session_id": "child-run",
            "status": "running",
            "started_at": 100.0,
            "task_index": 9,
            "api_calls": 2,
        }));
        let summary = agents_summary(&rows, &[], 8);
        assert!(
            summary.contains("Subagents: 1 running, 0 queued, 9 finished"),
            "{summary}"
        );
        assert!(summary.contains("#10 child-run"), "{summary}");
        assert!(summary.contains("child-done-6"), "{summary}");
        assert!(!summary.contains("child-done-7"), "{summary}");
        assert!(!summary.contains("child-done-8"), "{summary}");
    }

    #[test]
    fn agent_row_filtering_keeps_only_the_active_conversations_lineage() {
        let rows = json!([
            {
                "parent_session_id": "session-current",
                "child_session_id": "child-own",
                "status": "running"
            },
            {
                "parent_session_id": "session-ancestor",
                "child_session_id": "child-old-stamp",
                "status": "running"
            },
            {
                "parent_session_id": "another-conversation",
                "child_session_id": "child-foreign",
                "status": "running"
            },
            {"child_session_id": "child-orphan", "status": "running"}
        ])
        .as_array()
        .cloned()
        .unwrap();
        let lineage = vec!["session-current".to_owned(), "session-ancestor".to_owned()];
        let kept = filter_agent_rows_to_lineage(rows, &lineage);
        assert_eq!(
            kept.iter()
                .map(|row| {
                    row.get("child_session_id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                })
                .collect::<Vec<_>>(),
            vec!["child-own", "child-old-stamp"]
        );
    }
}
