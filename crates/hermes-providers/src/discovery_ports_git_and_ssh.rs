#![forbid(unsafe_code)]
#![allow(
    clippy::collapsible_if,
    clippy::manual_let_else,
    clippy::map_unwrap_or,
    clippy::needless_pass_by_value,
    clippy::option_if_let_else,
    clippy::redundant_closure_for_method_calls,
    clippy::similar_names
)]

//! Provider model-catalog discovery, local runtime port probing, bounded
//! non-interactive git plumbing, and SSH login-shell/config handling.
//!
//! The port keeps every decision pure and testable:
//!
//! * Anthropic-wire bases are SDK roots, so their catalog lives at
//!   `{base}/v1/models`; OpenAI-compatible relays keep `{base}/models` and a
//!   caller-supplied base always wins over a profile-declared URL;
//! * llama-server is probed on the legacy `8080` port, then the caller's
//!   configured ports, then the current default `9931`;
//! * internal git is non-interactive, never takes an optional index lock, and
//!   quotes a literal `GIT_SSH` path before it becomes `core.sshCommand`, which
//!   git runs through a POSIX shell;
//! * SSH commands travel as one line for any login shell and are framed by
//!   sentinels, so a startup banner is never mistaken for command output;
//! * SSH host suggestions follow bounded `Include` graphs, including
//!   `config.d`, with canonical-path cycle and symlink safety.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use url::Url;

/// Provider name for the international MiniMax profile.
pub const MINIMAX_PROVIDER: &str = "minimax";

/// Provider name for the China MiniMax profile.
pub const MINIMAX_CN_PROVIDER: &str = "minimax-cn";

/// Provider name for the MiniMax OAuth profile.
pub const MINIMAX_OAUTH_PROVIDER: &str = "minimax-oauth";

/// Base URL for the international MiniMax Anthropic-wire profile.
pub const MINIMAX_BASE_URL: &str = "https://api.minimax.io/anthropic";

/// Base URL for the China MiniMax Anthropic-wire profile.
pub const MINIMAX_CN_BASE_URL: &str = "https://api.minimaxi.com/anthropic";

/// Maximum length of a caller-supplied provider base URL.
pub const MAX_PROVIDER_BASE_URL_BYTES: usize = 4_096;

/// Maximum number of model identifiers accepted from one catalog response.
pub const MAX_CATALOG_MODELS: usize = 4_096;

/// Maximum length of one model identifier retained from a catalog response.
pub const MAX_MODEL_ID_BYTES: usize = 512;

/// Legacy llama-server default port.
pub const LEGACY_LLAMA_SERVER_PORT: u16 = 8080;

/// Current llama-server default port.
pub const LLAMA_SERVER_DEFAULT_PORT: u16 = 9931;

/// Ports probed by default, in legacy-first order.
pub const DEFAULT_PROBE_PORTS: [u16; 2] = [LEGACY_LLAMA_SERVER_PORT, LLAMA_SERVER_DEFAULT_PORT];

/// Maximum number of caller-configured probe ports considered.
pub const MAX_CONFIGURED_PROBE_PORTS: usize = 512;

/// Terminal prompt kill switch for internal git.
pub const GIT_TERMINAL_PROMPT_DISABLED: &str = "0";

/// Optional-lock kill switch for internal git.
pub const GIT_OPTIONAL_LOCKS_DISABLED: &str = "0";

/// Default batch-mode SSH command used when `GIT_SSH` is unset.
pub const DEFAULT_SSH_COMMAND: &str = "ssh -o BatchMode=yes";

/// Maximum number of injected git config entries read back from an environment.
pub const MAX_INJECTED_GIT_CONFIG_ENTRIES: usize = 128;

/// Default bound for one internal git probe.
pub const DEFAULT_GIT_PROBE_TIMEOUT: Duration = Duration::from_secs(30);

/// Sentinel line that begins framed SSH command output.
pub const EXEC_OUT_BEGIN: &str = "__HERMES_SSH_OUT_BEGIN__";

/// Sentinel line that ends framed SSH command output.
pub const EXEC_OUT_END: &str = "__HERMES_SSH_OUT_END__";

/// Maximum preamble bytes retained while looking for the begin sentinel.
pub const MAX_MARKER_SCAN_BYTES: usize = 256 * 1024;

/// Maximum `Include` nesting depth.
pub const MAX_SSH_CONFIG_DEPTH: usize = 8;

/// Maximum number of config files visited for one host collection.
pub const MAX_SSH_CONFIG_FILES: usize = 256;

/// Maximum bytes read from one SSH config file.
pub const MAX_SSH_CONFIG_BYTES: usize = 1024 * 1024;

/// Maximum number of host suggestions retained.
pub const MAX_SSH_CONFIG_HOSTS: usize = 4_096;

/// Maximum directory entries examined for one include glob.
pub const MAX_SSH_INCLUDE_ENTRIES: usize = 4_096;

/// Maximum arguments accepted on one SSH config line.
pub const MAX_SSH_CONFIG_ARGS: usize = 64;

/// Wire protocol a provider profile speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiWire {
    /// Anthropic Messages wire, whose SDK root appends `/v1/messages`.
    AnthropicMessages,
    /// OpenAI-compatible chat-completions wire.
    OpenAiCompatible,
    /// The URL itself gave no decisive protocol hint.
    Unknown,
}

impl ApiWire {
    /// Canonical lowercase spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AnthropicMessages => "anthropic_messages",
            Self::OpenAiCompatible => "openai_compatible",
            Self::Unknown => "unknown",
        }
    }
}

/// Provider catalog planning failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CatalogError {
    /// A profile base URL was empty, relative, or not HTTP(S).
    #[error("provider catalog base URL must be an absolute HTTP(S) URL")]
    InvalidBaseUrl,
    /// A models URL was empty, relative, or not HTTP(S).
    #[error("provider models URL must be an absolute HTTP(S) URL")]
    InvalidModelsUrl,
    /// The URL embedded a username or password.
    #[error("provider catalog URL must not embed credentials")]
    EmbeddedCredentials,
    /// The URL carried a query or fragment that cannot be preserved safely.
    #[error("provider catalog URL must not carry a query or fragment")]
    UnsupportedUrlParts,
    /// A catalog response did not carry a model list.
    #[error("provider catalog response is malformed")]
    MalformedCatalog,
}

/// A provider profile as it participates in live model discovery.
///
/// Both URLs are redacted from `Debug`.
#[derive(Clone, PartialEq, Eq)]
pub struct ProviderCatalogProfile {
    provider: String,
    api_mode: ApiWire,
    base_url: Url,
    models_url: Option<Url>,
}

impl fmt::Debug for ProviderCatalogProfile {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProviderCatalogProfile")
            .field("provider", &self.provider)
            .field("api_mode", &self.api_mode)
            .field("base_url", &RedactedUrl(&self.base_url))
            .field("models_url", &self.models_url.as_ref().map(RedactedUrl))
            .finish()
    }
}

impl ProviderCatalogProfile {
    /// Build a profile with an optional pinned catalog URL.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid URL or embedded credentials.
    pub fn new(
        provider: impl Into<String>,
        api_mode: ApiWire,
        base_url: &str,
        models_url: Option<&str>,
    ) -> Result<Self, CatalogError> {
        let base_url = parse_http_url(base_url, CatalogError::InvalidBaseUrl)?;
        let models_url = models_url
            .map(|url| parse_http_url(url, CatalogError::InvalidModelsUrl))
            .transpose()?;
        Ok(Self {
            provider: provider.into(),
            api_mode,
            base_url,
            models_url,
        })
    }

    /// Provider name.
    #[must_use]
    pub fn provider(&self) -> &str {
        &self.provider
    }

    /// Wire protocol this profile speaks by default.
    #[must_use]
    pub fn api_mode(&self) -> ApiWire {
        self.api_mode
    }

    /// Profile base URL.
    #[must_use]
    pub fn base_url(&self) -> &Url {
        &self.base_url
    }

    /// Profile-declared catalog URL, if any.
    #[must_use]
    pub fn models_url(&self) -> Option<&Url> {
        self.models_url.as_ref()
    }

    /// Catalog URL for this profile and an optional caller-supplied base.
    ///
    /// # Errors
    ///
    /// Returns an error when the base or models URL cannot be planned safely.
    pub fn catalog_url(&self, caller_base: Option<&str>) -> Result<Option<Url>, CatalogError> {
        catalog_url_for(
            self.api_mode,
            self.base_url.as_str(),
            self.models_url.as_ref().map(Url::as_str),
            caller_base,
        )
    }
}

fn parse_http_url(raw: &str, error: CatalogError) -> Result<Url, CatalogError> {
    let raw = raw.trim();
    if raw.is_empty()
        || raw.len() > MAX_PROVIDER_BASE_URL_BYTES
        || raw.chars().any(char::is_control)
    {
        return Err(error);
    }
    let parsed = Url::parse(raw).map_err(|_| error)?;
    if parsed.scheme() != "https" && parsed.scheme() != "http" {
        return Err(error);
    }
    if parsed.host().is_none() {
        return Err(error);
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(CatalogError::EmbeddedCredentials);
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(CatalogError::UnsupportedUrlParts);
    }
    Ok(parsed)
}

/// Plan the live catalog URL for a provider profile.
///
/// A caller-supplied base different from the profile base always wins over a
/// pinned `models_url`. On a custom base, an Anthropic-wire provider is probed
/// at `/v1/models` only when the URL itself names the Anthropic protocol; an
/// OpenAI-compatible relay keeps `{base}/models`.
///
/// # Errors
///
/// Returns an error for an invalid base, embedded credentials, or unsupported
/// URL parts.
pub fn catalog_url_for(
    api_mode: ApiWire,
    profile_base: &str,
    models_url: Option<&str>,
    caller_base: Option<&str>,
) -> Result<Option<Url>, CatalogError> {
    let profile_base = parse_http_url(profile_base, CatalogError::InvalidBaseUrl)?;
    let caller_base = caller_base.map(str::trim).filter(|base| !base.is_empty());
    let caller_base = caller_base
        .map(|base| parse_http_url(base, CatalogError::InvalidBaseUrl))
        .transpose()?;
    let custom_base = caller_base
        .as_ref()
        .is_some_and(|caller| !same_origin_path(caller, &profile_base));

    if !custom_base {
        if let Some(models_url) = models_url.map(str::trim).filter(|url| !url.is_empty()) {
            return parse_http_url(models_url, CatalogError::InvalidModelsUrl).map(Some);
        }
    }

    let mut effective = caller_base.unwrap_or(profile_base);
    let wire = if custom_base && api_mode == ApiWire::AnthropicMessages {
        detect_api_mode_for_url(effective.as_str())
    } else {
        api_mode
    };

    let mut path = effective.path().trim_end_matches('/').to_owned();
    if wire == ApiWire::AnthropicMessages && !path.ends_with("/v1") {
        path.push_str("/v1");
    }
    path.push_str("/models");
    effective.set_path(&path);
    effective.set_query(None);
    effective.set_fragment(None);
    Ok(Some(effective))
}

fn same_origin_path(left: &Url, right: &Url) -> bool {
    left.scheme() == right.scheme()
        && left.host_str() == right.host_str()
        && left.port_or_known_default() == right.port_or_known_default()
        && left.path().trim_end_matches('/') == right.path().trim_end_matches('/')
}

/// Convenience wrapper returning the planned URL as a string.
#[must_use]
pub fn provider_models_url(
    api_mode: ApiWire,
    profile_base: &str,
    models_url: Option<&str>,
    caller_base: Option<&str>,
) -> Option<String> {
    catalog_url_for(api_mode, profile_base, models_url, caller_base)
        .ok()
        .flatten()
        .map(|url| url.to_string())
}

/// Detect the API wire a URL itself names.
///
/// This is deliberately a conservative hint: an exact Anthropic host or a
/// path ending at the conventional `/anthropic` suffix selects the Anthropic
/// wire. Lookalike hosts and path-segment spoofing do not, so an unrelated
/// relay cannot inherit Anthropic request semantics. An unknown path returns
/// [`ApiWire::Unknown`] rather than assuming a protocol.
#[must_use]
pub fn detect_api_mode_for_url(raw: &str) -> ApiWire {
    let Ok(parsed) = Url::parse(raw.trim()) else {
        return ApiWire::Unknown;
    };
    let host = parsed.host_str().unwrap_or_default().to_ascii_lowercase();
    let path = parsed.path().trim_end_matches('/').to_ascii_lowercase();

    if host == "api.anthropic.com"
        || path.ends_with("/anthropic")
        || path.ends_with("/anthropic/v1")
        || (host == "api.kimi.com" && path.starts_with("/coding"))
    {
        return ApiWire::AnthropicMessages;
    }
    if is_official_openai_host(&host)
        || path.ends_with("/openai")
        || path.ends_with("/openrouter")
        || path.ends_with("/v1/chat/completions")
    {
        return ApiWire::OpenAiCompatible;
    }
    ApiWire::Unknown
}

fn is_official_openai_host(host: &str) -> bool {
    matches!(
        host,
        "api.openai.com" | "us.api.openai.com" | "eu.api.openai.com" | "chatgpt.com"
    )
}

/// International MiniMax catalog profile.
///
/// # Errors
///
/// Returns an error only if the compiled-in vendor URL becomes invalid.
pub fn minimax_catalog_profile() -> Result<ProviderCatalogProfile, CatalogError> {
    ProviderCatalogProfile::new(
        MINIMAX_PROVIDER,
        ApiWire::AnthropicMessages,
        MINIMAX_BASE_URL,
        None,
    )
}

/// China MiniMax catalog profile.
///
/// # Errors
///
/// Returns an error only if the compiled-in vendor URL becomes invalid.
pub fn minimax_cn_catalog_profile() -> Result<ProviderCatalogProfile, CatalogError> {
    ProviderCatalogProfile::new(
        MINIMAX_CN_PROVIDER,
        ApiWire::AnthropicMessages,
        MINIMAX_CN_BASE_URL,
        None,
    )
}

/// MiniMax OAuth catalog profile.
///
/// # Errors
///
/// Returns an error only if the compiled-in vendor URL becomes invalid.
pub fn minimax_oauth_catalog_profile() -> Result<ProviderCatalogProfile, CatalogError> {
    ProviderCatalogProfile::new(
        MINIMAX_OAUTH_PROVIDER,
        ApiWire::AnthropicMessages,
        MINIMAX_BASE_URL,
        None,
    )
}

/// Parse a model catalog response into ordered, unique identifiers.
///
/// Both `{"data": [{"id": ...}]}` and `{"models": [...]}` shapes are accepted.
/// Malformed entries are skipped, and the result is bounded.
///
/// # Errors
///
/// Returns [`CatalogError::MalformedCatalog`] when neither array is present.
pub fn parse_model_catalog(body: &serde_json::Value) -> Result<Vec<String>, CatalogError> {
    let entries = body
        .get("data")
        .and_then(serde_json::Value::as_array)
        .or_else(|| body.get("models").and_then(serde_json::Value::as_array))
        .ok_or(CatalogError::MalformedCatalog)?;
    let mut seen = BTreeSet::new();
    let mut models = Vec::new();
    for entry in entries.iter().take(MAX_CATALOG_MODELS) {
        let id = entry
            .get("id")
            .and_then(serde_json::Value::as_str)
            .or_else(|| entry.as_str())
            .map(str::trim)
            .filter(|id| !id.is_empty() && id.len() <= MAX_MODEL_ID_BYTES);
        let Some(id) = id else {
            continue;
        };
        if seen.insert(id.to_owned()) {
            models.push(id.to_owned());
        }
    }
    Ok(models)
}

/// One local model server found by port probing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedLocalServer {
    /// Loopback port that answered.
    pub port: u16,
    /// Model identifier reported by the server, when available.
    pub model: Option<String>,
    /// Backend or runtime name reported by the server, when available.
    pub backend: Option<String>,
}

impl DetectedLocalServer {
    /// Build a detected server row.
    #[must_use]
    pub fn new(port: u16, model: Option<String>, backend: Option<String>) -> Self {
        Self {
            port,
            model,
            backend,
        }
    }

    /// Loopback base URL for this server.
    #[must_use]
    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }
}

/// Probe order: legacy `8080`, caller-configured ports, then current `9931`.
///
/// Duplicates are removed and the zero port is ignored. A configured `9931`
/// therefore keeps its configured position instead of being shadowed by the
/// default entry.
#[must_use]
pub fn probe_port_order(configured: &[u16]) -> Vec<u16> {
    let mut order = Vec::with_capacity(configured.len().saturating_add(2));
    let mut seen = BTreeSet::new();
    for port in std::iter::once(LEGACY_LLAMA_SERVER_PORT)
        .chain(configured.iter().copied().take(MAX_CONFIGURED_PROBE_PORTS))
        .chain(std::iter::once(LLAMA_SERVER_DEFAULT_PORT))
    {
        if port != 0 && seen.insert(port) {
            order.push(port);
        }
    }
    order
}

/// Probe ports in order and return the first server found.
pub fn detect_server<F>(configured: &[u16], mut probe: F) -> Option<DetectedLocalServer>
where
    F: FnMut(u16) -> Option<DetectedLocalServer>,
{
    for port in probe_port_order(configured) {
        if let Some(server) = probe(port) {
            return Some(server);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Non-interactive git
// ---------------------------------------------------------------------------

/// Internal git environment.
///
/// Every value is redacted from `Debug`: inherited environments can carry
/// credentials, proxy authorization, or token-bearing URLs.
#[derive(Clone, PartialEq, Eq)]
pub struct GitEnvironment {
    vars: BTreeMap<String, String>,
}

impl fmt::Debug for GitEnvironment {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&str> = self.vars.keys().map(String::as_str).collect();
        formatter
            .debug_struct("GitEnvironment")
            .field("names", &names)
            .field("values", &"<redacted>")
            .finish()
    }
}

impl GitEnvironment {
    /// Build an environment from a map without additional interpretation.
    #[must_use]
    pub fn from_map(vars: BTreeMap<String, String>) -> Self {
        Self { vars }
    }

    /// Value of one environment variable.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&str> {
        self.vars.get(name).map(String::as_str)
    }

    /// Borrow the underlying environment map.
    #[must_use]
    pub fn as_map(&self) -> &BTreeMap<String, String> {
        &self.vars
    }

    /// Consume the environment and return the underlying map.
    #[must_use]
    pub fn into_map(self) -> BTreeMap<String, String> {
        self.vars
    }

    /// Value of one injected git config key.
    #[must_use]
    pub fn config_value(&self, key: &str) -> Option<String> {
        config_entries(&self.vars).remove(key)
    }

    /// Pinned `core.sshCommand` value.
    #[must_use]
    pub fn core_ssh_command(&self) -> Option<String> {
        self.config_value("core.sshCommand")
    }
}

/// Git environment construction failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum GitEnvironmentError {
    /// A `GIT_SSH` path carried a control character.
    #[error("GIT_SSH path must not contain control characters")]
    UnsafeSshClient,
    /// A `GIT_SSH` path started but did not finish a quote.
    #[error("GIT_SSH path has an unmatched quote")]
    UnmatchedQuote,
}

fn null_device() -> &'static str {
    if cfg!(windows) { "NUL" } else { "/dev/null" }
}

fn config_entries(vars: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let count = vars
        .get("GIT_CONFIG_COUNT")
        .and_then(|count| count.parse::<usize>().ok())
        .unwrap_or(0)
        .min(MAX_INJECTED_GIT_CONFIG_ENTRIES);
    let mut entries = BTreeMap::new();
    for index in 0..count {
        let key = vars.get(&format!("GIT_CONFIG_KEY_{index}"));
        let value = vars.get(&format!("GIT_CONFIG_VALUE_{index}"));
        if let (Some(key), Some(value)) = (key, value) {
            entries.insert(key.clone(), value.clone());
        }
    }
    entries
}

fn write_config_entries(vars: &mut BTreeMap<String, String>, entries: &BTreeMap<String, String>) {
    let stale: Vec<String> = vars
        .keys()
        .filter(|key| {
            key.starts_with("GIT_CONFIG_KEY_")
                || key.starts_with("GIT_CONFIG_VALUE_")
                || key.as_str() == "GIT_CONFIG_COUNT"
        })
        .cloned()
        .collect();
    for key in stale {
        vars.remove(&key);
    }
    for (index, (key, value)) in entries.iter().enumerate() {
        vars.insert(format!("GIT_CONFIG_KEY_{index}"), key.clone());
        vars.insert(format!("GIT_CONFIG_VALUE_{index}"), value.clone());
    }
    vars.insert("GIT_CONFIG_COUNT".to_owned(), entries.len().to_string());
}

/// Build the non-interactive environment used by internal git plumbing.
///
/// Inherited `GIT_CONFIG_*` injection is dropped, user global/system config is
/// isolated, pagers and editors are disabled, optional locks are off, and
/// `core.sshCommand` is pinned to the user's `GIT_SSH` client in batch mode
/// (or OpenSSH when unset). A `GIT_SSH_COMMAND` override gets its batch flag
/// inserted instead, because it outranks the config pin.
#[must_use]
pub fn noninteractive_git_env(base: &BTreeMap<String, String>) -> GitEnvironment {
    let mut vars = base.clone();
    let inherited: Vec<String> = vars
        .keys()
        .filter(|key| key.starts_with("GIT_CONFIG_"))
        .cloned()
        .collect();
    for key in inherited {
        vars.remove(&key);
    }

    vars.insert(
        "GIT_TERMINAL_PROMPT".to_owned(),
        GIT_TERMINAL_PROMPT_DISABLED.to_owned(),
    );
    vars.insert(
        "GIT_OPTIONAL_LOCKS".to_owned(),
        GIT_OPTIONAL_LOCKS_DISABLED.to_owned(),
    );
    vars.insert("GCM_INTERACTIVE".to_owned(), "Never".to_owned());
    vars.insert("GIT_PAGER".to_owned(), "cat".to_owned());
    vars.insert("PAGER".to_owned(), "cat".to_owned());
    vars.insert("GIT_EDITOR".to_owned(), "true".to_owned());
    vars.insert("GIT_CONFIG_GLOBAL".to_owned(), null_device().to_owned());
    vars.insert("GIT_CONFIG_SYSTEM".to_owned(), null_device().to_owned());
    vars.insert("GIT_CONFIG_NOSYSTEM".to_owned(), "1".to_owned());

    if let Some(command) = vars
        .get("GIT_SSH_COMMAND")
        .filter(|command| !command.trim().is_empty())
        .cloned()
    {
        vars.insert("GIT_SSH_COMMAND".to_owned(), with_batch_flag(&command));
    }

    let ssh_command =
        internal_ssh_command(&vars).unwrap_or_else(|_| DEFAULT_SSH_COMMAND.to_owned());
    let mut entries = BTreeMap::new();
    entries.insert("core.sshCommand".to_owned(), ssh_command);
    entries.insert("core.fsmonitor".to_owned(), "false".to_owned());
    entries.insert("core.pager".to_owned(), "cat".to_owned());
    entries.insert("core.editor".to_owned(), "true".to_owned());
    write_config_entries(&mut vars, &entries);
    GitEnvironment { vars }
}

/// Build the environment used by polled coding-rail reads.
///
/// In addition to the non-interactive base, `diff.autoRefreshIndex=false`
/// prevents `git diff` from rewriting a stat-dirty index under `index.lock`.
#[must_use]
pub fn coding_rail_git_env(base: &BTreeMap<String, String>) -> GitEnvironment {
    let mut environment = noninteractive_git_env(base);
    let mut entries = config_entries(&environment.vars);
    entries.insert("diff.autoRefreshIndex".to_owned(), "false".to_owned());
    write_config_entries(&mut environment.vars, &entries);
    environment
}

/// Build the non-interactive environment for one repository.
///
/// Returns `None` when `repo` is not an existing directory. The canonical path
/// is injected as `safe.directory`, because internal git reads no user global
/// or system config and would otherwise refuse a repository owned by another
/// uid.
#[must_use]
pub fn noninteractive_repo_git_env(repo: &Path) -> Option<GitEnvironment> {
    let metadata = fs::symlink_metadata(repo).ok()?;
    if !metadata.is_dir() {
        return None;
    }
    let canonical = fs::canonicalize(repo).ok()?;
    let mut environment = noninteractive_git_env(&BTreeMap::new());
    let mut entries = config_entries(&environment.vars);
    entries.insert(
        "safe.directory".to_owned(),
        canonical.to_string_lossy().into_owned(),
    );
    write_config_entries(&mut environment.vars, &entries);
    Some(environment)
}

/// Arguments that keep `git diff --numstat` from refreshing the index.
#[must_use]
pub fn git_diff_numstat_args() -> Vec<String> {
    ["-c", "diff.autoRefreshIndex=false", "diff", "--numstat"]
        .into_iter()
        .map(str::to_owned)
        .collect()
}

/// Arguments for a read-only porcelain status probe.
#[must_use]
pub fn git_status_porcelain_args() -> Vec<String> {
    ["status", "--porcelain=2", "--branch"]
        .into_iter()
        .map(str::to_owned)
        .collect()
}

/// One bounded internal git probe plan.
#[derive(Clone, PartialEq, Eq)]
pub struct GitProbePlan {
    /// Maximum time the probe may run.
    pub timeout: Duration,
    /// Non-interactive environment for the probe.
    pub env: GitEnvironment,
}

impl fmt::Debug for GitProbePlan {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GitProbePlan")
            .field("timeout", &self.timeout)
            .field("env", &self.env)
            .finish()
    }
}

/// Build a bounded internal git probe plan.
#[must_use]
pub fn bounded_git_probe_plan(base: &BTreeMap<String, String>, timeout: Duration) -> GitProbePlan {
    GitProbePlan {
        timeout,
        env: noninteractive_git_env(base),
    }
}

/// Pin `core.sshCommand` to the user's literal `GIT_SSH` client in batch mode.
///
/// `GIT_SSH` is a path, not a shell fragment. It is POSIX-shell quoted before
/// becoming `core.sshCommand`, so spaces, backslashes, semicolons, `$()`,
/// backticks, and quotes cannot inject another command.
///
/// # Errors
///
/// Returns an error when the path has a control character or an unmatched
/// quote.
pub fn internal_ssh_command(env: &BTreeMap<String, String>) -> Result<String, GitEnvironmentError> {
    let raw = env.get("GIT_SSH").map_or("", String::as_str).trim();
    if raw.is_empty() {
        return Ok(DEFAULT_SSH_COMMAND.to_owned());
    }
    let client = strip_matching_quotes(raw)?;
    if client.is_empty() {
        return Err(GitEnvironmentError::UnsafeSshClient);
    }
    if client.chars().any(char::is_control) {
        return Err(GitEnvironmentError::UnsafeSshClient);
    }
    Ok(format!(
        "{} {}",
        shell_quote_posix(client),
        ssh_batch_flag(client)
    ))
}

fn strip_matching_quotes(raw: &str) -> Result<&str, GitEnvironmentError> {
    let Some(first) = raw.chars().next() else {
        return Ok(raw);
    };
    if first != '"' && first != '\'' {
        return Ok(raw);
    }
    if raw.len() < 2 || raw.chars().last() != Some(first) {
        return Err(GitEnvironmentError::UnmatchedQuote);
    }
    let start = first.len_utf8();
    let end = raw.len().saturating_sub(first.len_utf8());
    raw.get(start..end)
        .ok_or(GitEnvironmentError::UnmatchedQuote)
}

/// Quote one value for a POSIX shell.
///
/// Safe punctuation stays bare; everything else is single-quoted with embedded
/// single quotes closed and re-opened. This is the only interpolation used
/// when a `GIT_SSH` path enters `core.sshCommand`.
#[must_use]
pub fn shell_quote_posix(value: &str) -> String {
    let safe = !value.is_empty()
        && value.chars().all(|character| {
            character.is_ascii_alphanumeric()
                || matches!(
                    character,
                    '_' | '@' | '%' | '+' | '=' | ':' | ',' | '.' | '/' | '-'
                )
        });
    if safe {
        return value.to_owned();
    }
    let mut quoted = String::with_capacity(value.len().saturating_add(2));
    quoted.push('\'');
    for character in value.chars() {
        if character == '\'' {
            quoted.push_str("'\\''");
        } else {
            quoted.push(character);
        }
    }
    quoted.push('\'');
    quoted
}

/// Executable basename of an SSH client path, handling `/` and `\`.
#[must_use]
pub fn ssh_client_basename(client: &str) -> &str {
    client
        .rsplit(|character| character == '/' || character == '\\')
        .next()
        .unwrap_or(client)
}

/// Whether an SSH client is in the PuTTY/Plink family.
#[must_use]
pub fn is_plink_client(client: &str) -> bool {
    let name = ssh_client_basename(client).to_ascii_lowercase();
    let stem = name.strip_suffix(".exe").unwrap_or(name.as_str());
    matches!(stem, "plink" | "tortoiseplink" | "tortoisegitplink")
}

/// No-prompt flag for an SSH client.
#[must_use]
pub fn ssh_batch_flag(client: &str) -> &'static str {
    if is_plink_client(client) {
        "-batch"
    } else {
        "-o BatchMode=yes"
    }
}

fn has_batch_choice(command: &str) -> bool {
    command.to_ascii_lowercase().contains("batchmode")
        || command
            .split_whitespace()
            .any(|word| word.eq_ignore_ascii_case("-batch"))
}

/// Insert an SSH client's no-prompt flag immediately after its executable.
///
/// A command that starts the client through another program (`env X=1 ssh`,
/// `SSH_AUTH_SOCK=... ssh`, `nice ssh`) is left alone: that program would take
/// the flag as its own option. Any explicit batch choice is preserved.
#[must_use]
pub fn with_batch_flag(command: &str) -> String {
    if command.trim().is_empty() || has_batch_choice(command) {
        return command.to_owned();
    }
    let Some((client, end)) = parse_ssh_executable(command) else {
        return command.to_owned();
    };
    let name = ssh_client_basename(&client).to_ascii_lowercase();
    let plink = is_plink_client(&client);
    let suffix = command.get(end..).unwrap_or_default();
    if !plink && name != "ssh" && name != "ssh.exe" && !suffix.trim().is_empty() {
        return command.to_owned();
    }
    let mut rewritten = String::with_capacity(
        command
            .len()
            .saturating_add(ssh_batch_flag(&client).len() + 1),
    );
    rewritten.push_str(command.get(..end).unwrap_or(command));
    rewritten.push(' ');
    rewritten.push_str(ssh_batch_flag(&client));
    rewritten.push_str(suffix);
    rewritten
}

/// Parse the first executable token, honoring single and double quotes.
///
/// Returns the unquoted client and the byte offset just after its closing
/// quote (or the end of the bare token).
#[must_use]
pub fn parse_ssh_executable(command: &str) -> Option<(String, usize)> {
    let start = command
        .char_indices()
        .find(|(_, character)| !character.is_whitespace())
        .map(|(index, _)| index)?;
    let first = command.get(start..)?.chars().next()?;
    if first == '"' || first == '\'' {
        let content_start = start.checked_add(first.len_utf8())?;
        for (offset, character) in command.get(content_start..)?.char_indices() {
            if character == first {
                let end = content_start.checked_add(offset)?;
                let client = command.get(content_start..end)?;
                if client.is_empty() {
                    return None;
                }
                return Some((client.to_owned(), end.checked_add(first.len_utf8())?));
            }
        }
        return None;
    }

    let rest = command.get(start..)?;
    let relative_end = rest
        .char_indices()
        .find(|(_, character)| character.is_whitespace())
        .map_or(rest.len(), |(index, _)| index);
    let client = rest.get(..relative_end)?;
    if client.is_empty() {
        None
    } else {
        Some((client.to_owned(), start.checked_add(relative_end)?))
    }
}

// ---------------------------------------------------------------------------
// SSH login-shell commands and sentinel framing
// ---------------------------------------------------------------------------

/// Where `posix_exec_command` puts the sentinels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecFrame {
    /// Print a begin line before the script and an end line after it.
    Both,
    /// Print only the begin line, for a streamed reader.
    Begin,
    /// Add no sentinel, for binary streams or kill commands.
    Unframed,
}

/// Quote for the login shell sshd invokes.
///
/// fish treats backslash specially even inside single quotes, while POSIX
/// shells do not, so backslashes and single quotes are closed out and escaped
/// outside the quote. Both families then decode the same value.
#[must_use]
pub fn login_shell_quote(value: &str) -> String {
    let mut quoted = String::with_capacity(value.len().saturating_add(2));
    quoted.push('\'');
    for character in value.chars() {
        match character {
            '\'' => quoted.push_str("'\\''"),
            '\\' => quoted.push_str("'\\\\'"),
            _ => quoted.push(character),
        }
    }
    quoted.push('\'');
    quoted
}

/// Quote one value the way `shlex.quote` does.
#[must_use]
pub fn shell_quote(value: &str) -> String {
    let safe = !value.is_empty()
        && value.chars().all(|character| {
            character.is_ascii_alphanumeric()
                || matches!(
                    character,
                    '_' | '@' | '%' | '+' | '=' | ':' | ',' | '.' | '/' | '-'
                )
        });
    if safe {
        return value.to_owned();
    }
    let mut quoted = String::with_capacity(value.len().saturating_add(2));
    quoted.push('\'');
    for character in value.chars() {
        if character == '\'' {
            quoted.push_str("'\\''");
        } else {
            quoted.push(character);
        }
    }
    quoted.push('\'');
    quoted
}

/// Build the one-line command sshd hands a remote login shell.
///
/// The payload's backslashes, newlines, and exclamation marks are encoded, then
/// `printf %b` restores it byte for byte inside `sh`/`bash`. This keeps tcsh
/// and fish from parsing a POSIX payload: tcsh refuses a newline inside quotes,
/// and fish treats backslashes differently.
#[must_use]
pub fn posix_exec_command(script: &str, runner: &str, frame: ExecFrame) -> String {
    let body = match frame {
        ExecFrame::Both => format!(
            "printf '\\n%s\\n' {EXEC_OUT_BEGIN}\n(\n{script}\n)\n__hrc=$?\nprintf '\\n%s\\n' {EXEC_OUT_END}\nexit $__hrc"
        ),
        ExecFrame::Begin => format!("printf '\\n%s\\n' {EXEC_OUT_BEGIN}\n{script}"),
        ExecFrame::Unframed => script.to_owned(),
    };
    let encoded = body
        .replace('\\', "\\\\")
        .replace('\n', "\\n")
        .replace('!', "\\0041");
    let eval = format!("eval \"$(printf %b {})\"", shell_quote(&encoded));
    format!("{runner} {}", login_shell_quote(&eval))
}

/// Command for a forced terminal or login-shell terminal session.
#[must_use]
pub fn terminal_ssh_command(script: &str, login: bool) -> String {
    let runner = if login { "bash -l -c" } else { "bash -c" };
    posix_exec_command(script, runner, ExecFrame::Begin)
}

/// Command for a forced terminal that must read only the script's output.
#[must_use]
pub fn forced_terminal_ssh_command(script: &str) -> String {
    terminal_ssh_command(script, false)
}

/// Command for the `machines` SSH probe, framed on both sides.
#[must_use]
pub fn machine_probe_command(script: &str) -> String {
    posix_exec_command(script, "sh -c", ExecFrame::Both)
}

/// Command for a sync-back archive, which must start after the begin line.
#[must_use]
pub fn sync_back_command(script: &str) -> String {
    posix_exec_command(script, "sh -c", ExecFrame::Begin)
}

/// Strip everything outside the sentinel frame.
///
/// Unframed input (a Windows remote, a killed script) is returned unchanged.
/// Both LF and CRLF framing are recognized because `RequestTTY force` makes
/// the remote terminal end every line with `\r\n`.
#[must_use]
pub fn unframe_exec_output(stdout: &str) -> String {
    for eol in ["\n", "\r\n"] {
        let begin = format!("\n{EXEC_OUT_BEGIN}{eol}");
        let end = format!("{eol}{EXEC_OUT_END}{eol}");
        if let Some(start) = stdout.find(begin.as_str()) {
            let body_start = start.saturating_add(begin.len());
            if let Some(end_position) = stdout.rfind(end.as_str()) {
                if end_position >= body_start {
                    if let Some(body) = stdout.get(body_start..end_position) {
                        return body.to_owned();
                    }
                }
            }
        }
    }
    stdout.to_owned()
}

/// Apply `unframe_exec_output` to a machine probe.
#[must_use]
pub fn machine_probe_stdout(stdout: &str) -> String {
    unframe_exec_output(stdout)
}

fn find_begin_marker(bytes: &[u8]) -> Option<usize> {
    const MARKER: &[u8] = b"\n__HERMES_SSH_OUT_BEGIN__";
    if bytes.len() < MARKER.len().saturating_add(1) {
        return None;
    }
    let last_start = bytes.len().saturating_sub(MARKER.len().saturating_add(1));
    for index in 0..=last_start {
        if bytes.get(index..index.saturating_add(MARKER.len())) != Some(MARKER) {
            continue;
        }
        let after = index.saturating_add(MARKER.len());
        match bytes.get(after).copied() {
            Some(b'\n') => return Some(after.saturating_add(1)),
            Some(b'\r') if bytes.get(after.saturating_add(1)) == Some(&b'\n') => {
                return Some(after.saturating_add(2));
            }
            _ => {}
        }
    }
    None
}

/// Copy a `Begin`-framed stream, dropping everything through its begin line.
///
/// The scan is bounded. A stream that never shows the marker within
/// `scan_limit` bytes is copied whole, so whatever the remote said still
/// reaches the reader. Errors from the reader or writer are propagated.
///
/// # Errors
///
/// Returns any I/O error from `read_chunk` or `write`.
pub fn copy_after_begin_marker_bounded<R, W>(
    mut read_chunk: R,
    mut write: W,
    scan_limit: usize,
) -> std::io::Result<()>
where
    R: FnMut() -> std::io::Result<Vec<u8>>,
    W: FnMut(&[u8]) -> std::io::Result<()>,
{
    let mut pending = Vec::new();
    let mut started = false;
    loop {
        let chunk = read_chunk()?;
        if chunk.is_empty() {
            break;
        }
        if started {
            write(&chunk)?;
            continue;
        }
        pending.extend_from_slice(&chunk);
        if let Some(end) = find_begin_marker(&pending) {
            let rest = pending.get(end..).unwrap_or(&[]);
            write(rest)?;
            pending.clear();
            started = true;
        } else if pending.len() > scan_limit {
            write(&pending)?;
            pending.clear();
            started = true;
        }
    }
    if !pending.is_empty() {
        write(&pending)?;
    }
    Ok(())
}

/// Copy a `Begin`-framed stream with [`MAX_MARKER_SCAN_BYTES`].
///
/// # Errors
///
/// Returns any I/O error from the reader or writer.
pub fn copy_after_begin_marker<R, W>(read_chunk: R, write: W) -> std::io::Result<()>
where
    R: FnMut() -> std::io::Result<Vec<u8>>,
    W: FnMut(&[u8]) -> std::io::Result<()>,
{
    copy_after_begin_marker_bounded(read_chunk, write, MAX_MARKER_SCAN_BYTES)
}

/// Whether a POSIX probe answer ends with a supported remote platform.
///
/// The platform is the last thing the probe prints, so a startup banner
/// without a trailing newline cannot hide it.
#[must_use]
pub fn posix_remote_answer(stdout: &str) -> bool {
    let answer = stdout.trim();
    answer.ends_with("Linux") || answer.ends_with("Darwin")
}

/// Whether a probe succeeded and identified a POSIX remote.
#[must_use]
pub fn probe_posix_remote(exit_code: i32, stdout: &str) -> bool {
    exit_code == 0 && posix_remote_answer(stdout)
}

// ---------------------------------------------------------------------------
// SSH config parsing and host suggestions
// ---------------------------------------------------------------------------

/// One parsed OpenSSH config line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SshConfigLine {
    /// Lowercase keyword.
    pub keyword: String,
    /// Tokenized arguments.
    pub args: Vec<String>,
}

/// Parse one OpenSSH client config line.
///
/// `Keyword value` and `Keyword=value` are equivalent, arguments may be
/// double-quoted, and an argument starting with `#` begins a comment. CRLF is
/// accepted. Returns `None` for blank lines, comments, and malformed lines.
#[must_use]
pub fn parse_ssh_config_line(raw_line: &str) -> Option<SshConfigLine> {
    let line = raw_line.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let mut characters = line.char_indices().peekable();
    let (_, first) = characters.next()?;
    if !first.is_ascii_alphabetic() {
        return None;
    }
    let mut keyword_end = first.len_utf8();
    while let Some(&(index, character)) = characters.peek() {
        if character.is_ascii_alphanumeric() || character == '_' {
            keyword_end = index.saturating_add(character.len_utf8());
            characters.next();
        } else {
            break;
        }
    }
    let keyword = line.get(..keyword_end)?.to_ascii_lowercase();
    let mut rest_start = keyword_end;
    let mut saw_space = false;
    while let Some(character) = line.get(rest_start..).and_then(|rest| rest.chars().next()) {
        if !character.is_whitespace() {
            break;
        }
        rest_start = rest_start.saturating_add(character.len_utf8());
        saw_space = true;
    }
    if line.get(rest_start..)?.starts_with('=') {
        rest_start = rest_start.saturating_add(1);
        while let Some(character) = line.get(rest_start..).and_then(|rest| rest.chars().next()) {
            if !character.is_whitespace() {
                break;
            }
            rest_start = rest_start.saturating_add(character.len_utf8());
        }
    } else if !saw_space {
        return None;
    }
    let args = parse_config_words(line.get(rest_start..)?)?;
    Some(SshConfigLine { keyword, args })
}

fn parse_config_words(rest: &str) -> Option<Vec<String>> {
    let characters: Vec<char> = rest.chars().collect();
    let mut args = Vec::new();
    let mut index = 0_usize;
    while index < characters.len() {
        while characters
            .get(index)
            .is_some_and(|character| character.is_whitespace())
        {
            index = index.saturating_add(1);
        }
        if index >= characters.len() {
            break;
        }
        let current = *characters.get(index)?;
        if current == '#' {
            break;
        }
        let mut token = String::new();
        let mut quoted = false;
        loop {
            let Some(&character) = characters.get(index) else {
                break;
            };
            if character.is_whitespace() {
                break;
            }
            if character == '"' || character == '\'' {
                let quote = character;
                quoted = true;
                index = index.saturating_add(1);
                let mut closed = false;
                while let Some(&inner) = characters.get(index) {
                    if inner == '\\' && quote == '"' {
                        index = index.saturating_add(1);
                        let escaped = characters.get(index)?;
                        token.push(*escaped);
                        index = index.saturating_add(1);
                        continue;
                    }
                    if inner == quote {
                        closed = true;
                        index = index.saturating_add(1);
                        break;
                    }
                    token.push(inner);
                    index = index.saturating_add(1);
                }
                if !closed {
                    return None;
                }
                continue;
            }
            token.push(character);
            index = index.saturating_add(1);
        }
        if !token.is_empty() || quoted {
            args.push(token);
        }
        if args.len() > MAX_SSH_CONFIG_ARGS {
            return None;
        }
    }
    Some(args)
}

fn ssh_config_args(text: &str, keyword: &str) -> Vec<String> {
    text.lines()
        .flat_map(|line| match parse_ssh_config_line(line) {
            Some(parsed) if parsed.keyword == keyword => parsed.args,
            _ => Vec::new(),
        })
        .collect()
}

/// Parse literal `Host` aliases from SSH config text.
///
/// Wildcard, negated, and question-mark patterns are skipped because they are
/// matching rules, not concrete host suggestions.
#[must_use]
pub fn parse_ssh_config_hosts(text: &str) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut hosts = Vec::new();
    for pattern in ssh_config_args(text, "host") {
        if pattern.is_empty()
            || pattern.contains('*')
            || pattern.contains('?')
            || pattern.starts_with('!')
        {
            continue;
        }
        if seen.insert(pattern.clone()) {
            hosts.push(pattern);
        }
    }
    hosts
}

/// Parse `Include` arguments from SSH config text.
#[must_use]
pub fn parse_ssh_config_includes(text: &str) -> Vec<String> {
    ssh_config_args(text, "include")
        .into_iter()
        .filter(|argument| !argument.is_empty())
        .collect()
}

fn contains_glob(value: &str) -> bool {
    value
        .chars()
        .any(|character| matches!(character, '*' | '?' | '['))
}

fn is_plain_directory(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .is_ok_and(|metadata| metadata.is_dir() && !metadata.file_type().is_symlink())
}

/// Expand an SSH `Include` pattern in the way OpenSSH does.
///
/// A pattern without metacharacters is returned as-is; a glob is expanded from
/// its directory, sorted, and limited to regular files. Symlinked
/// intermediate directories are not traversed, and the result is bounded.
#[must_use]
pub fn expand_include_pattern(pattern: &Path) -> Vec<PathBuf> {
    if !contains_glob(&pattern.to_string_lossy()) {
        return vec![pattern.to_path_buf()];
    }
    let components: Vec<Component<'_>> = pattern.components().collect();
    let mut bases = vec![PathBuf::new()];
    let mut examined = 0_usize;
    for (position, component) in components.iter().enumerate() {
        let last = position.saturating_add(1) == components.len();
        match component {
            Component::Prefix(prefix) => {
                for base in &mut bases {
                    base.push(prefix.as_os_str());
                }
            }
            Component::RootDir => {
                for base in &mut bases {
                    base.push(Component::RootDir.as_os_str());
                }
            }
            Component::CurDir => {}
            Component::ParentDir => {
                for base in &mut bases {
                    base.push("..");
                }
            }
            Component::Normal(part) => {
                let part: String = part.to_string_lossy().into_owned();
                if !contains_glob(&part) {
                    for base in &mut bases {
                        base.push(part.as_str());
                    }
                    continue;
                }
                let mut expanded = Vec::new();
                for base in bases {
                    if !is_plain_directory(&base) {
                        continue;
                    }
                    let Ok(entries) = fs::read_dir(&base) else {
                        continue;
                    };
                    let mut matches = Vec::new();
                    for entry in entries.take(MAX_SSH_INCLUDE_ENTRIES) {
                        examined = examined.saturating_add(1);
                        if examined > MAX_SSH_INCLUDE_ENTRIES {
                            break;
                        }
                        let Ok(entry) = entry else {
                            continue;
                        };
                        let name = entry.file_name().to_string_lossy().into_owned();
                        if !glob_match(&part, &name) {
                            continue;
                        }
                        let candidate = base.join(entry.file_name());
                        let Ok(metadata) = fs::symlink_metadata(&candidate) else {
                            continue;
                        };
                        if metadata.file_type().is_symlink() {
                            continue;
                        }
                        if last {
                            if metadata.is_file() {
                                matches.push(candidate);
                            }
                        } else if metadata.is_dir() {
                            matches.push(candidate);
                        }
                    }
                    matches.sort();
                    expanded.extend(matches);
                }
                bases = expanded;
            }
        }
        if bases.len() > MAX_SSH_INCLUDE_ENTRIES {
            bases.truncate(MAX_SSH_INCLUDE_ENTRIES);
        }
    }
    bases.retain(|path| fs::metadata(path).is_ok_and(|metadata| metadata.is_file()));
    bases.sort();
    bases.dedup();
    bases.truncate(MAX_SSH_INCLUDE_ENTRIES);
    bases
}

fn glob_match(pattern: &str, text: &str) -> bool {
    let pattern: Vec<char> = pattern.chars().collect();
    let text: Vec<char> = text.chars().collect();
    if pattern.len() > 256 || text.len() > 256 {
        return false;
    }
    let mut memo: Vec<Vec<Option<bool>>> =
        vec![vec![None; text.len().saturating_add(1)]; pattern.len().saturating_add(1)];
    glob_match_at(&pattern, &text, 0, 0, &mut memo)
}

fn memo_get(memo: &[Vec<Option<bool>>], pattern: usize, text: usize) -> Option<bool> {
    memo.get(pattern)
        .and_then(|row| row.get(text))
        .copied()
        .flatten()
}

fn memo_set(memo: &mut [Vec<Option<bool>>], pattern: usize, text: usize, value: bool) {
    if let Some(cell) = memo.get_mut(pattern).and_then(|row| row.get_mut(text)) {
        *cell = Some(value);
    }
}

fn glob_match_at(
    pattern: &[char],
    text: &[char],
    pattern_index: usize,
    text_index: usize,
    memo: &mut [Vec<Option<bool>>],
) -> bool {
    if let Some(cached) = memo_get(memo, pattern_index, text_index) {
        return cached;
    }
    let result = match pattern.get(pattern_index).copied() {
        None => text_index == text.len(),
        Some('*') => {
            glob_match_at(
                pattern,
                text,
                pattern_index.saturating_add(1),
                text_index,
                memo,
            ) || (text_index < text.len()
                && glob_match_at(
                    pattern,
                    text,
                    pattern_index,
                    text_index.saturating_add(1),
                    memo,
                ))
        }
        Some('?') => {
            text_index < text.len()
                && glob_match_at(
                    pattern,
                    text,
                    pattern_index.saturating_add(1),
                    text_index.saturating_add(1),
                    memo,
                )
        }
        Some('[') => {
            let current = text.get(text_index).copied();
            match current
                .and_then(|character| match_character_class(pattern, pattern_index, character))
            {
                Some((matched, next_pattern)) => {
                    let next_text = text_index.saturating_add(1);
                    if matched {
                        glob_match_at(pattern, text, next_pattern, next_text, memo)
                    } else {
                        false
                    }
                }
                None => {
                    current == Some('[')
                        && glob_match_at(
                            pattern,
                            text,
                            pattern_index.saturating_add(1),
                            text_index.saturating_add(1),
                            memo,
                        )
                }
            }
        }
        Some('\\') => match pattern.get(pattern_index.saturating_add(1)).copied() {
            Some(escaped) => {
                text.get(text_index).copied() == Some(escaped)
                    && glob_match_at(
                        pattern,
                        text,
                        pattern_index.saturating_add(2),
                        text_index.saturating_add(1),
                        memo,
                    )
            }
            None => {
                text.get(text_index).copied() == Some('\\')
                    && glob_match_at(
                        pattern,
                        text,
                        pattern_index.saturating_add(1),
                        text_index.saturating_add(1),
                        memo,
                    )
            }
        },
        Some(literal) => {
            text.get(text_index).copied() == Some(literal)
                && glob_match_at(
                    pattern,
                    text,
                    pattern_index.saturating_add(1),
                    text_index.saturating_add(1),
                    memo,
                )
        }
    };
    memo_set(memo, pattern_index, text_index, result);
    result
}

fn match_character_class(pattern: &[char], start: usize, character: char) -> Option<(bool, usize)> {
    let mut index = start.saturating_add(1);
    let mut negated = false;
    if matches!(pattern.get(index), Some(&'!') | Some(&'^')) {
        negated = true;
        index = index.saturating_add(1);
    }
    let mut matched = false;
    let mut saw_member = false;
    while let Some(&current) = pattern.get(index) {
        if current == ']' && saw_member {
            return Some((matched != negated, index.saturating_add(1)));
        }
        saw_member = true;
        if current == '\\' {
            index = index.saturating_add(1);
            let literal = *pattern.get(index)?;
            if literal == character {
                matched = true;
            }
            index = index.saturating_add(1);
            continue;
        }
        let next = pattern.get(index.saturating_add(1)).copied();
        let after = pattern.get(index.saturating_add(2)).copied();
        if next == Some('-') && after.is_some_and(|upper| upper != ']') {
            let upper = after?;
            if current <= character && character <= upper {
                matched = true;
            }
            index = index.saturating_add(3);
            continue;
        }
        if current == character {
            matched = true;
        }
        index = index.saturating_add(1);
    }
    None
}

struct SshConfigWalker<'a> {
    home: &'a Path,
    ssh_dir: PathBuf,
    hosts: Vec<String>,
    seen_hosts: BTreeSet<String>,
    visited: BTreeSet<PathBuf>,
}

impl<'a> SshConfigWalker<'a> {
    fn new(home: &'a Path) -> Self {
        Self {
            home,
            ssh_dir: home.join(".ssh"),
            hosts: Vec::new(),
            seen_hosts: BTreeSet::new(),
            visited: BTreeSet::new(),
        }
    }

    fn collect(&mut self, root: &Path) {
        self.walk(root, 0);
    }

    fn walk(&mut self, path: &Path, depth: usize) {
        if depth > MAX_SSH_CONFIG_DEPTH || self.visited.len() >= MAX_SSH_CONFIG_FILES {
            return;
        }
        let Some(identity) = regular_file_identity(path) else {
            return;
        };
        if !self.visited.insert(identity) {
            return;
        }
        let Some(text) = read_bounded_config(path) else {
            return;
        };

        for host in parse_ssh_config_hosts(&text) {
            if self.hosts.len() >= MAX_SSH_CONFIG_HOSTS {
                break;
            }
            if self.seen_hosts.insert(host.clone()) {
                self.hosts.push(host);
            }
        }
        for token in parse_ssh_config_includes(&text) {
            let Some(target) = self.resolve_include(&token) else {
                continue;
            };
            for expanded in expand_include_pattern(&target) {
                self.walk(&expanded, depth.saturating_add(1));
            }
        }
    }

    fn resolve_include(&self, token: &str) -> Option<PathBuf> {
        let token = token.trim();
        if token.is_empty() || token.len() > MAX_PROVIDER_BASE_URL_BYTES {
            return None;
        }
        if token.chars().any(char::is_control) {
            return None;
        }
        if token == "~" {
            return Some(self.home.to_path_buf());
        }
        if let Some(relative) = token.strip_prefix("~/") {
            return Some(self.home.join(relative));
        }
        let path = Path::new(token);
        if path.is_absolute() {
            return Some(path.to_path_buf());
        }
        Some(self.ssh_dir.join(path))
    }
}

fn regular_file_identity(path: &Path) -> Option<PathBuf> {
    let metadata = fs::symlink_metadata(path).ok()?;
    if metadata.file_type().is_symlink() {
        let target = fs::metadata(path).ok()?;
        if !target.is_file() {
            return None;
        }
    } else if !metadata.is_file() {
        return None;
    }
    let canonical = fs::canonicalize(path).ok()?;
    let canonical_metadata = fs::metadata(&canonical).ok()?;
    canonical_metadata.is_file().then_some(canonical)
}

fn read_bounded_config(path: &Path) -> Option<String> {
    let file = fs::File::open(path).ok()?;
    let mut bytes = Vec::new();
    let limit = u64::try_from(MAX_SSH_CONFIG_BYTES)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    file.take(limit).read_to_end(&mut bytes).ok()?;
    if bytes.len() > MAX_SSH_CONFIG_BYTES {
        return None;
    }
    String::from_utf8(bytes).ok()
}

/// Collect literal SSH host aliases from a user's config and its includes.
///
/// Relative includes resolve under `<home>/.ssh`, `~/` resolves under `<home>`,
/// and absolute includes are read as written. Recursion is depth-bounded,
/// canonical-path cycle safe, and never follows a directory symlink while
/// expanding an include glob. A symlinked config file is read once by its
/// canonical identity.
#[must_use]
pub fn collect_ssh_config_hosts(root: &Path, home_dir: &Path) -> Vec<String> {
    let root = if root.as_os_str().is_empty() {
        home_dir.join(".ssh").join("config")
    } else {
        root.to_path_buf()
    };
    let mut walker = SshConfigWalker::new(home_dir);
    walker.collect(&root);
    walker.hosts
}

struct RedactedUrl<'a>(&'a Url);

impl fmt::Debug for RedactedUrl<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let host = self.0.host_str().unwrap_or("<unknown>");
        let port = self
            .0
            .port()
            .map_or_else(String::new, |port| format!(":{port}"));
        write!(
            formatter,
            "{}://{host}{port}{}",
            self.0.scheme(),
            self.0.path()
        )
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::fs;
    #[cfg(unix)]
    use std::process::Command;

    use serde_json::json;
    use tempfile::TempDir;

    use super::*;

    fn environment(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    }

    fn planned(
        api_mode: ApiWire,
        base: &str,
        models_url: Option<&str>,
        caller: Option<&str>,
    ) -> String {
        catalog_url_for(api_mode, base, models_url, caller)
            .unwrap()
            .unwrap()
            .to_string()
    }

    #[test]
    fn anthropic_wire_profiles_probe_v1_models() {
        for profile in [
            minimax_catalog_profile().unwrap(),
            minimax_cn_catalog_profile().unwrap(),
            minimax_oauth_catalog_profile().unwrap(),
        ] {
            let url = profile.catalog_url(None).unwrap().unwrap().to_string();
            assert!(
                url.ends_with("/anthropic/v1/models"),
                "unexpected catalog URL: {url}"
            );
            assert!(!url.contains("/anthropic/models"));
        }
        assert_eq!(
            minimax_catalog_profile()
                .unwrap()
                .catalog_url(None)
                .unwrap()
                .unwrap()
                .as_str(),
            "https://api.minimax.io/anthropic/v1/models"
        );
        assert_eq!(
            minimax_cn_catalog_profile()
                .unwrap()
                .catalog_url(None)
                .unwrap()
                .unwrap()
                .as_str(),
            "https://api.minimaxi.com/anthropic/v1/models"
        );
    }

    #[test]
    fn custom_bases_are_probed_on_the_wire_the_url_names() {
        assert_eq!(
            planned(
                ApiWire::AnthropicMessages,
                MINIMAX_BASE_URL,
                None,
                Some("https://proxy.internal.invalid/anthropic")
            ),
            "https://proxy.internal.invalid/anthropic/v1/models"
        );
        assert_eq!(
            planned(
                ApiWire::AnthropicMessages,
                MINIMAX_BASE_URL,
                None,
                Some("https://proxy.internal.invalid/anthropic/v1/")
            ),
            "https://proxy.internal.invalid/anthropic/v1/models"
        );
        assert_eq!(
            planned(
                ApiWire::AnthropicMessages,
                MINIMAX_BASE_URL,
                None,
                Some("https://gw.example.invalid/openai")
            ),
            "https://gw.example.invalid/openai/models"
        );
        assert_eq!(
            planned(
                ApiWire::OpenAiCompatible,
                "https://api.example.invalid/v1",
                None,
                None
            ),
            "https://api.example.invalid/v1/models"
        );
    }

    #[test]
    fn wire_detection_rejects_lookalike_hosts_and_path_spoofing() {
        assert_eq!(
            detect_api_mode_for_url("https://api.anthropic.com/v1"),
            ApiWire::AnthropicMessages
        );
        assert_eq!(
            detect_api_mode_for_url("https://proxy.example.invalid/anthropic"),
            ApiWire::AnthropicMessages
        );
        assert_eq!(
            detect_api_mode_for_url("https://proxy.example.invalid/anthropic/v1"),
            ApiWire::AnthropicMessages
        );
        assert_eq!(
            detect_api_mode_for_url("https://api.anthropic.com.attacker.invalid"),
            ApiWire::Unknown
        );
        assert_eq!(
            detect_api_mode_for_url("https://proxy.example.invalid/api.anthropic.com/v1"),
            ApiWire::Unknown
        );
        assert_eq!(
            detect_api_mode_for_url("https://gw.example.invalid/openai"),
            ApiWire::OpenAiCompatible
        );
        assert_eq!(
            detect_api_mode_for_url("https://api.openai.com/v1"),
            ApiWire::OpenAiCompatible
        );
        assert_eq!(
            detect_api_mode_for_url("https://unknown.example.invalid/v1"),
            ApiWire::Unknown
        );
    }

    #[test]
    fn caller_base_wins_over_a_pinned_models_url() {
        let profile = ProviderCatalogProfile::new(
            "custom",
            ApiWire::AnthropicMessages,
            "https://api.example.invalid/anthropic",
            Some("https://catalog.example.invalid/pinned"),
        )
        .unwrap();
        assert_eq!(
            profile.catalog_url(None).unwrap().unwrap().as_str(),
            "https://catalog.example.invalid/pinned"
        );
        assert_eq!(
            profile
                .catalog_url(Some("https://proxy.example.invalid/anthropic"))
                .unwrap()
                .unwrap()
                .as_str(),
            "https://proxy.example.invalid/anthropic/v1/models"
        );
    }

    #[test]
    fn catalog_parse_keeps_order_dedupes_and_skips_malformed_entries() {
        let models = parse_model_catalog(&json!({
            "data": [
                {"id": "MiniMax-M3.1-Flash"},
                {"id": "MiniMax-M3"},
                {"id": "MiniMax-M3.1-Flash"},
                {"id": ""},
                {"name": "no id"},
                "bare-model"
            ]
        }))
        .unwrap();
        assert_eq!(
            models,
            vec!["MiniMax-M3.1-Flash", "MiniMax-M3", "bare-model"]
        );
        assert!(parse_model_catalog(&json!({"unexpected": []})).is_err());
    }

    #[test]
    fn configured_probe_ports_precede_the_new_default_port() {
        assert_eq!(
            probe_port_order(&[8081]),
            vec![LEGACY_LLAMA_SERVER_PORT, 8081, LLAMA_SERVER_DEFAULT_PORT]
        );
        assert_eq!(
            probe_port_order(&[9931]),
            vec![LEGACY_LLAMA_SERVER_PORT, LLAMA_SERVER_DEFAULT_PORT]
        );
        assert_eq!(
            probe_port_order(&[8081, 8080, 0, 8081]),
            vec![LEGACY_LLAMA_SERVER_PORT, 8081, LLAMA_SERVER_DEFAULT_PORT]
        );
    }

    #[test]
    fn detection_stops_at_the_configured_port_before_the_new_default() {
        let mut probed = Vec::new();
        let found = detect_server(&[8081], |port| {
            probed.push(port);
            (port == 8081)
                .then(|| DetectedLocalServer::new(port, Some("local/model".to_owned()), None))
        })
        .unwrap();
        assert_eq!(found.port, 8081);
        assert_eq!(probed, vec![LEGACY_LLAMA_SERVER_PORT, 8081]);
    }

    #[test]
    fn noninteractive_git_env_is_bounded_and_pins_batch_ssh() {
        let env = noninteractive_git_env(&environment(&[("GIT_SSH", "/opt/tools/ssh")]));
        assert_eq!(env.get("GIT_TERMINAL_PROMPT"), Some("0"));
        assert_eq!(env.get("GIT_OPTIONAL_LOCKS"), Some("0"));
        assert_eq!(env.get("GCM_INTERACTIVE"), Some("Never"));
        assert_eq!(env.get("GIT_PAGER"), Some("cat"));
        assert_eq!(
            env.core_ssh_command().as_deref(),
            Some("/opt/tools/ssh -o BatchMode=yes")
        );
        assert_eq!(env.config_value("diff.autoRefreshIndex"), None);
    }

    #[test]
    fn coding_rail_env_and_numstat_args_never_refresh_the_index() {
        let env = coding_rail_git_env(&environment(&[]));
        assert_eq!(env.get("GIT_OPTIONAL_LOCKS"), Some("0"));
        assert_eq!(
            env.config_value("diff.autoRefreshIndex").as_deref(),
            Some("false")
        );
        assert_eq!(
            git_diff_numstat_args(),
            vec!["-c", "diff.autoRefreshIndex=false", "diff", "--numstat"]
        );
    }

    #[test]
    fn repo_env_injects_the_canonical_safe_directory() {
        let temp = TempDir::new().unwrap();
        let env = noninteractive_repo_git_env(temp.path()).unwrap();
        let expected = fs::canonicalize(temp.path()).unwrap();
        let expected = expected.to_string_lossy().into_owned();
        assert_eq!(
            env.config_value("safe.directory").as_deref(),
            Some(expected.as_str())
        );
    }

    #[test]
    fn user_ssh_command_is_batched_but_a_wrapped_program_is_left_alone() {
        assert_eq!(with_batch_flag("ssh -i key"), "ssh -o BatchMode=yes -i key");
        assert_eq!(
            with_batch_flag("\"C:/Tools With Space/TortoiseGitPlink.exe\" -i key"),
            "\"C:/Tools With Space/TortoiseGitPlink.exe\" -batch -i key"
        );
        assert_eq!(with_batch_flag("plink -i key"), "plink -batch -i key");
        for command in [
            "SSH_AUTH_SOCK=/run/agent ssh -i key",
            "env TOKEN=placeholder ssh -i key",
            "nice ssh",
            "ssh -o BatchMode=no host",
            "plink -batch host",
        ] {
            assert_eq!(with_batch_flag(command), command);
        }
    }

    #[test]
    fn git_ssh_paths_are_shell_quoted_against_metacharacters() {
        let cases = [
            "/tmp/tools/plink",
            "/tmp/with space/plink",
            "/tmp/it's;touch pwn/plink",
            "/tmp/$(touch pwn)/plink",
            "C:\\Tools\\plink.exe",
        ];
        for path in cases {
            let env = environment(&[("GIT_SSH", path)]);
            let command = internal_ssh_command(&env).unwrap();
            let expected_suffix = if is_plink_client(path) {
                " -batch"
            } else {
                " -o BatchMode=yes"
            };
            assert!(command.ends_with(expected_suffix), "{command}");
            let quoted = command.strip_suffix(expected_suffix).unwrap_or_default();
            assert_eq!(parse_posix_quoted(quoted).as_deref(), Some(path));
            #[cfg(unix)]
            {
                let expanded = Command::new("sh")
                    .arg("-c")
                    .arg(format!("printf '%s' {quoted}"))
                    .output()
                    .unwrap();
                assert_eq!(String::from_utf8_lossy(&expanded.stdout).as_ref(), path);
            }
        }
    }

    #[test]
    fn git_ssh_with_a_control_character_is_refused() {
        let env = environment(&[("GIT_SSH", "/opt/ssh\nrm -rf /tmp/x")]);
        assert_eq!(
            internal_ssh_command(&env),
            Err(GitEnvironmentError::UnsafeSshClient)
        );
    }

    #[test]
    fn git_debug_redacts_environment_values() {
        let env = noninteractive_git_env(&environment(&[(
            "GIT_SSH_COMMAND",
            "ssh -i /tmp/a-token-bearing-key",
        )]));
        let debug = format!("{env:?}");
        assert!(debug.contains("GIT_SSH_COMMAND"));
        assert!(!debug.contains("a-token-bearing-key"));
        assert!(debug.contains("<redacted>"));
    }

    #[cfg(unix)]
    #[test]
    fn posix_command_is_one_line_and_returns_only_payload_stdout() {
        let scripts = [
            "uname -s; uname -m",
            "printf '<%s>' 'a\\n\\\\b%z' \"$(echo q)\" '$HOME' \"it's\"",
            "if [ ! -e /nonexistent ]; then exit 0; fi; cat /nonexistent",
            "printf 'no trailing newline'",
            "echo out; echo err >&2; exit 3",
        ];
        for script in scripts {
            let command = posix_exec_command(script, "sh -c", ExecFrame::Both);
            assert!(!command.contains('\n'), "command must stay one line");
            let direct = Command::new("sh").arg("-c").arg(script).output().unwrap();
            let noisy = Command::new("sh")
                .arg("-c")
                .arg(format!("printf 'Welcome to the box'; {command}"))
                .output()
                .unwrap();
            assert_eq!(
                unframe_exec_output(&String::from_utf8_lossy(&noisy.stdout)),
                String::from_utf8_lossy(&direct.stdout).to_string()
            );
            assert_eq!(noisy.status.code(), direct.status.code());
            assert!(posix_exec_command(script, "sh -c", ExecFrame::Both).contains("printf %b"));
        }
        assert_eq!(unframe_exec_output("Linux\n"), "Linux\n");
    }

    #[test]
    fn crlf_frames_and_banners_without_a_newline_are_handled() {
        let stdout = "banner without newline\r\n__HERMES_SSH_OUT_BEGIN__\r\npayload\r\n__HERMES_SSH_OUT_END__\r\n";
        assert_eq!(unframe_exec_output(stdout), "payload");
        assert!(posix_remote_answer("banner without newlineLinux"));
        assert!(!posix_remote_answer("Linux\nnot a platform"));
        assert!(probe_posix_remote(0, "fish says hi\nLinux"));
        assert!(!probe_posix_remote(1, "Linux"));
    }

    #[test]
    fn streaming_preamble_copy_handles_split_markers_and_crlf() {
        let framed = b"banner\r\n__HERMES_SSH_OUT_BEGIN__\r\npayload\r\n__HERMES_SSH_OUT_END__\r\n";
        let chunks: Vec<Vec<u8>> = framed
            .chunks(7)
            .map(|chunk| chunk.to_vec())
            .chain(std::iter::once(Vec::new()))
            .collect();
        let mut cursor = 0_usize;
        let mut copied = Vec::new();
        copy_after_begin_marker(
            || {
                let chunk = chunks.get(cursor).cloned().unwrap_or_default();
                cursor = cursor.saturating_add(1);
                Ok(chunk)
            },
            |chunk| {
                copied.extend_from_slice(chunk);
                Ok(())
            },
        )
        .unwrap();
        assert!(copied.starts_with(b"payload\r\n__HERMES_SSH_OUT_END__"));
    }

    #[test]
    fn ssh_config_parses_keyword_equals_quotes_comments_and_crlf() {
        let config = "Host = build\r\nHost=ci \"nas\" # old-name\r\n  HostName=10.0.0.5\r\n";
        assert_eq!(parse_ssh_config_hosts(config), vec!["build", "ci", "nas"]);
        assert_eq!(
            parse_ssh_config_includes("Include=\"~/My Configs/ssh\" extra"),
            vec!["~/My Configs/ssh", "extra"]
        );
        let line = parse_ssh_config_line("Include = \"config.d/*.conf\" # split").unwrap();
        assert_eq!(line.keyword, "include");
        assert_eq!(line.args, vec!["config.d/*.conf"]);
        assert!(parse_ssh_config_line("Host").is_none());
        assert!(parse_ssh_config_line("=oops").is_none());
    }

    #[test]
    fn collect_hosts_from_a_config_d_directory() {
        let temp = TempDir::new().unwrap();
        let home = temp.path();
        fs::create_dir_all(home.join(".ssh/config.d")).unwrap();
        fs::write(
            home.join(".ssh/config"),
            "Include config.d/*.conf\nInclude missing.d/*\nHost laptop\n",
        )
        .unwrap();
        fs::write(home.join(".ssh/config.d/10-work.conf"), "Host work\n").unwrap();
        fs::write(home.join(".ssh/config.d/20-lab.conf"), "Host lab\n").unwrap();
        fs::write(home.join(".ssh/config.d/notes.txt"), "Host not-included\n").unwrap();

        assert_eq!(
            collect_ssh_config_hosts(&home.join(".ssh/config"), home),
            vec!["laptop", "work", "lab"]
        );
    }

    #[test]
    fn include_cycles_are_bounded_and_deduplicated() {
        let temp = TempDir::new().unwrap();
        let home = temp.path();
        fs::create_dir_all(home.join(".ssh")).unwrap();
        fs::write(
            home.join(".ssh/config"),
            "Include a.conf\nHost root\nInclude config\n",
        )
        .unwrap();
        fs::write(
            home.join(".ssh/a.conf"),
            "Include config\nHost alpha\nInclude a.conf\n",
        )
        .unwrap();

        let hosts = collect_ssh_config_hosts(&home.join(".ssh/config"), home);
        assert_eq!(hosts, vec!["root", "alpha"]);
    }

    #[test]
    fn include_depth_is_bounded() {
        let temp = TempDir::new().unwrap();
        let home = temp.path();
        fs::create_dir_all(home.join(".ssh")).unwrap();
        fs::write(home.join(".ssh/config"), "Include level1.conf\n").unwrap();
        for level in 1..=12 {
            let next = if level == 12 {
                String::new()
            } else {
                format!("Include level{}.conf\n", level + 1)
            };
            fs::write(
                home.join(format!(".ssh/level{level}.conf")),
                format!("Host level{level}\n{next}"),
            )
            .unwrap();
        }
        let hosts = collect_ssh_config_hosts(&home.join(".ssh/config"), home);
        assert_eq!(hosts.len(), MAX_SSH_CONFIG_DEPTH);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_include_cycles_are_read_once() {
        use std::os::unix::fs::symlink;

        let temp = TempDir::new().unwrap();
        let home = temp.path();
        fs::create_dir_all(home.join(".ssh/config.d")).unwrap();
        fs::write(
            home.join(".ssh/config"),
            "Include config.d/*.conf\nHost root\n",
        )
        .unwrap();
        fs::write(
            home.join(".ssh/config.d/real.conf"),
            "Include alias.conf\nHost real\n",
        )
        .unwrap();
        fs::write(
            home.join(".ssh/config.d/alias.conf"),
            "Include real.conf\nHost alias\n",
        )
        .unwrap();
        symlink(
            home.join(".ssh/config.d/real.conf"),
            home.join(".ssh/config.d/link.conf"),
        )
        .unwrap();

        let hosts = collect_ssh_config_hosts(&home.join(".ssh/config"), home);
        assert_eq!(hosts, vec!["root", "alias", "real"]);
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_include_directories_are_not_traversed() {
        use std::os::unix::fs::symlink;

        let temp = TempDir::new().unwrap();
        let home = temp.path();
        fs::create_dir_all(home.join(".ssh/config.d")).unwrap();
        fs::write(
            home.join(".ssh/config"),
            "Include link.d/*.conf\nInclude config.d/*.conf\nHost root\n",
        )
        .unwrap();
        fs::write(home.join(".ssh/config.d/real.conf"), "Host real\n").unwrap();
        symlink(home.join(".ssh/config.d"), home.join(".ssh/link.d")).unwrap();

        assert_eq!(
            collect_ssh_config_hosts(&home.join(".ssh/config"), home),
            vec!["root", "real"]
        );
    }

    #[test]
    fn machine_probe_uses_both_sentinels() {
        let command = machine_probe_command("uname -s; uname -m");
        assert!(command.contains(EXEC_OUT_BEGIN));
        assert!(command.contains(EXEC_OUT_END));
        let output = format!("banner\n{EXEC_OUT_BEGIN}\nLinux\nx86_64\n\n{EXEC_OUT_END}\n");
        assert_eq!(machine_probe_stdout(&output), "Linux\nx86_64\n");
    }

    fn parse_posix_quoted(quoted: &str) -> Option<String> {
        let mut characters = quoted.chars();
        let mut output = String::new();
        let mut in_quote = false;
        while let Some(character) = characters.next() {
            match character {
                '\'' if in_quote => {
                    if characters.as_str().starts_with("\\''") {
                        output.push('\'');
                        characters.next();
                        characters.next();
                        characters.next();
                    } else {
                        in_quote = false;
                    }
                }
                '\'' if !in_quote => in_quote = true,
                '\\' if !in_quote => {
                    output.push(characters.next()?);
                }
                other => output.push(other),
            }
        }
        (!in_quote).then_some(output)
    }
}
