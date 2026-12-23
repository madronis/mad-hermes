//! Plugin SDK v2 host contracts, ported from the upstream SDK host.
//!
//! The SDK binds every capability a plugin activation receives — policy checks,
//! file-policy checks, speech factory voices, companion provider scans, catalog,
//! session, routing, HTTP and model fact lookups, task identity, auxiliary model
//! routing and event callbacks — to the **live owning/serving profile home**. A
//! renamed profile keeps being served under its current name, and a home no name
//! leads to any more refuses requests instead of silently falling back to the host's
//! start-time home or to another profile's paths.
//!
//! The module also carries the host side of the plugin lifecycle: generation-fenced
//! activations that reject late registrations once they retire, timed-out setup
//! abandonment that stays bounded across loads, cleanup draining that keeps the
//! hosted cleanup context alive until in-flight cleanups return, a dynamic API route
//! table that prunes retired plugin routes, host-managed OAuth grants scoped to
//! `(profile home, plugin, grant)`, and per-plugin `secret_env_vars` ownership.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use hermes_core::{HermesError, HermesResult, reject_yaml_aliases};
use hermes_security::ssrf::SsrfPolicy;
use sha2::{Digest, Sha256};
use url::{Host, Url};
use walkdir::WalkDir;
use zeroize::Zeroizing;

use crate::plugins::{MAX_PLUGIN_MANIFEST_BYTES, hosted_ctx_method_is_registration};
use crate::support::{read_file_bounded, validate_slug};

// ── Serving homes ──────────────────────────────────────────────────────────────────

/// Error raised when no profile name leads to a manager's home any more.
///
/// A linked profile can be renamed while the host process stays up. Requests that
/// need the live home are refused instead of being served from the host's start-time
/// home or from another profile's paths; only a retiring cleanup may keep running
/// against the started home, exactly as an unload does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginHomeMoved {
    /// The home directory that lost its last profile name.
    pub home: PathBuf,
}

impl PluginHomeMoved {
    /// The matching refusal error for a request that needs the live home.
    ///
    /// This is the host-side form for logs: it names the home. The plugin-facing
    /// refusals of [`PluginHostServices`] use `home_moved_refusal` instead, which
    /// carries no filesystem path.
    pub fn to_error(&self) -> HermesError {
        HermesError::Security(format!(
            "profile home '{}' has no name any more; request refused",
            self.home.display()
        ))
    }
}

/// The plugin-facing refusal for a home no name leads to any more.
///
/// A plugin has no business knowing a host filesystem path, so the refusal it
/// sees is fixed and path-free; the host logs the path through
/// [`PluginHomeMoved::to_error`] instead.
fn home_moved_refusal() -> HermesError {
    HermesError::Conflict("plugin profile home moved; reload required".to_owned())
}

impl fmt::Display for PluginHomeMoved {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "profile home '{}' has no name any more",
            self.home.display()
        )
    }
}

impl std::error::Error for PluginHomeMoved {}

/// Source of the live owning/serving profile home.
pub trait ServingHomeSource: Send + Sync {
    /// The home a request is served under, read per request.
    ///
    /// This is the manager's own home, never the caller's binding, and never cached:
    /// a linked profile can be renamed while the process stays up.
    fn owner_home(&self) -> Result<PathBuf, PluginHomeMoved>;

    /// The home this host started under; the only fallback a retiring cleanup gets.
    fn started_home(&self) -> PathBuf;
}

/// The home a request from the host is served under.
///
/// The manager's own home is read per request. When no name leads to it any more the
/// request is refused — unless it belongs to a retiring cleanup, which still runs
/// once against the home the host started under, as an unload does.
pub fn serving_home(
    source: &dyn ServingHomeSource,
    retiring: bool,
) -> Result<PathBuf, PluginHomeMoved> {
    match source.owner_home() {
        Ok(home) => Ok(home),
        Err(_) if retiring => Ok(source.started_home()),
        Err(moved) => Err(moved),
    }
}

/// Context a host-side callback runs under.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallbackBinding {
    /// A caller is waiting on the plugin: the callback runs in the caller's context.
    CallerBound,
    /// The plugin's own thread: the callback runs under the profile's current name,
    /// with that profile's secrets when multiplexing.
    Home(PathBuf),
}

/// What a host-side callable runs under: the caller's context when one waits on the
/// plugin, otherwise the profile's current name — refused like any other request
/// once no name leads to the profile.
pub fn callback_binding(
    source: &dyn ServingHomeSource,
    caller_bound: bool,
) -> Result<CallbackBinding, PluginHomeMoved> {
    if caller_bound {
        return Ok(CallbackBinding::CallerBound);
    }
    serving_home(source, false).map(CallbackBinding::Home)
}

/// A [`ServingHomeSource`] with fixed homes: single-profile hosts and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixedHomeSource {
    owner: Option<PathBuf>,
    started: PathBuf,
}

impl FixedHomeSource {
    /// A source whose owner and started homes are both `home`.
    pub fn new(home: impl Into<PathBuf>) -> Self {
        let home = home.into();
        Self {
            owner: Some(home.clone()),
            started: home,
        }
    }

    /// A source whose owner home lost its last profile name.
    pub fn moved(started: impl Into<PathBuf>) -> Self {
        Self {
            owner: None,
            started: started.into(),
        }
    }
}

impl ServingHomeSource for FixedHomeSource {
    fn owner_home(&self) -> Result<PathBuf, PluginHomeMoved> {
        match &self.owner {
            Some(home) => Ok(home.clone()),
            None => Err(PluginHomeMoved {
                home: self.started.clone(),
            }),
        }
    }

    fn started_home(&self) -> PathBuf {
        self.started.clone()
    }
}

// ── Typed CLI declarations ─────────────────────────────────────────────────────────

/// Value kind of one declared CLI argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PluginCliArgKind {
    /// Text values.
    Text,
    /// Integer values.
    Integer,
    /// Floating-point values.
    Float,
}

impl PluginCliArgKind {
    /// Canonical name in manifest declarations (`str`, `int`, `float`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Text => "str",
            Self::Integer => "int",
            Self::Float => "float",
        }
    }
}

/// One converted CLI scalar value.
#[derive(Debug, Clone, PartialEq)]
pub enum PluginCliScalar {
    /// A text value.
    Text(String),
    /// An integer value.
    Integer(i64),
    /// A floating-point value.
    Float(f64),
}

impl PluginCliScalar {
    /// The argument kind this scalar satisfies.
    pub fn kind(&self) -> PluginCliArgKind {
        match self {
            Self::Text(_) => PluginCliArgKind::Text,
            Self::Integer(_) => PluginCliArgKind::Integer,
            Self::Float(_) => PluginCliArgKind::Float,
        }
    }
}

/// Typed descriptor of one declared CLI argument (positional or long option).
///
/// A flag is false unless supplied. `kind` converts each value; `choices` and
/// `default` use converted values; `optional` applies only to a positional and
/// `repeat` collects every option occurrence into a list.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::struct_excessive_bools)] // the upstream CliArgument declares all four
pub struct PluginCliArgSpec {
    /// Argument name: a long option with the `--` prefix, else a positional.
    pub name: String,
    /// Help text shown by `--help`.
    pub help: String,
    /// Whether the argument is a boolean flag taking no value.
    pub flag: bool,
    /// Value kind each occurrence converts to.
    pub kind: PluginCliArgKind,
    /// Allowed converted values; empty when every value of `kind` is accepted.
    pub choices: Vec<PluginCliScalar>,
    /// Value used when the argument is absent, if there is one.
    pub default: Option<PluginCliScalar>,
    /// Whether a positional may be omitted.
    pub optional: bool,
    /// Whether every option occurrence is collected into a list.
    pub repeat: bool,
    /// Whether the `--no-<name>` form is declared for this flag.
    pub negatable: bool,
}

/// The refusal for an argument name the CLI parser cannot bind.
fn invalid_argument(name: &str) -> HermesError {
    HermesError::Validation(format!("invalid CLI argument: {name}"))
}

/// Whether `bind` is a usable binding name: an identifier that starts with a letter.
fn is_identifier(bind: &str) -> bool {
    let mut chars = bind.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_alphabetic() && chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

impl PluginCliArgSpec {
    /// The name an argument's parsed value binds to: `--log-level` binds `log_level`.
    fn bind_name(name: &str) -> String {
        name.strip_prefix("--").unwrap_or(name).replace('-', "_")
    }

    /// Validate and build one argument descriptor.
    ///
    /// Port of the upstream `CliArgument` checks: the binding name must be an
    /// identifier outside the reserved set, flags take no values, `optional` applies
    /// only to a positional, `repeat` only to an option, and defaults and choices
    /// must match the declared kind.
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    pub fn new(
        name: &str,
        help: &str,
        flag: bool,
        kind: PluginCliArgKind,
        choices: Vec<PluginCliScalar>,
        default: Option<PluginCliScalar>,
        optional: bool,
        repeat: bool,
        negatable: bool,
    ) -> HermesResult<Self> {
        let bind = Self::bind_name(name);
        if bind.is_empty()
            || !is_identifier(&bind)
            || bind.starts_with('_')
            || matches!(bind.as_str(), "func" | "command" | "help")
        {
            return Err(invalid_argument(name));
        }
        if flag && !name.starts_with("--") {
            return Err(HermesError::Validation(
                "boolean flags must start with --".to_owned(),
            ));
        }
        if flag && (!choices.is_empty() || default.is_some() || kind != PluginCliArgKind::Text) {
            return Err(HermesError::Validation(
                "flags cannot declare values".to_owned(),
            ));
        }
        if optional && name.starts_with("--") {
            return Err(HermesError::Validation(
                "use optional only on a positional".to_owned(),
            ));
        }
        if repeat && !name.starts_with("--") {
            return Err(HermesError::Validation(
                "repeat an option, not a positional".to_owned(),
            ));
        }
        if default.as_ref().is_some_and(|value| value.kind() != kind) {
            return Err(HermesError::Validation(
                "CLI defaults must match kind".to_owned(),
            ));
        }
        if choices.iter().any(|value| value.kind() != kind) {
            return Err(HermesError::Validation(
                "CLI choices must match kind".to_owned(),
            ));
        }
        Ok(Self {
            name: name.to_owned(),
            help: help.to_owned(),
            flag,
            kind,
            choices,
            default,
            optional,
            repeat,
            negatable,
        })
    }

    /// The `--no-<name>` form a negatable flag answers to.
    ///
    /// Only a flag declared `negatable` has one: a plain flag must never grow an
    /// undeclared `--no-` form a caller could bind by accident.
    pub fn negated_form(&self) -> Option<String> {
        let bare = self.name.strip_prefix("--")?;
        (self.flag && self.negatable).then(|| format!("--no-{bare}"))
    }
}

/// One nested CLI action: `<command> <path...>` with its arguments and handler key.
#[derive(Debug, Clone, PartialEq)]
pub struct PluginCliAction {
    /// Top-level command name the action hangs off.
    pub command: String,
    /// Subcommand path below the command, possibly empty.
    pub path: Vec<String>,
    /// One-line description.
    pub description: String,
    /// Declared arguments, in declaration order.
    pub arguments: Vec<PluginCliArgSpec>,
    /// Host-side handler key the dispatch resolves this action with.
    pub handler: String,
}

impl PluginCliAction {
    /// The name an argument or path segment binds to.
    fn bind_name(name: &str) -> String {
        name.strip_prefix("--").unwrap_or(name).replace('-', "_")
    }

    /// Build one nested action from its command, subcommand path and arguments.
    ///
    /// The command must be a slug, every path segment an identifier, the handler key
    /// non-empty, and no two arguments may bind the same name or the same
    /// `--no-<name>` form — declaring the negated form of a flag again is refused
    /// when the command is declared.
    pub fn new(
        command: &str,
        path: &[&str],
        description: &str,
        arguments: Vec<PluginCliArgSpec>,
        handler: &str,
    ) -> HermesResult<Self> {
        validate_slug(command, "CLI command")?;
        if handler.trim().is_empty() {
            return Err(HermesError::Validation(
                "a CLI action needs a handler key".to_owned(),
            ));
        }
        let mut segments = Vec::with_capacity(path.len());
        for segment in path {
            let bind = Self::bind_name(segment);
            if bind.is_empty() || !is_identifier(&bind) {
                return Err(HermesError::Validation(format!(
                    "invalid CLI subcommand: {segment}"
                )));
            }
            segments.push((*segment).to_owned());
        }
        let mut bound = BTreeSet::new();
        for spec in &arguments {
            let bind = Self::bind_name(&spec.name);
            if !bound.insert(bind) {
                return Err(HermesError::Validation(format!(
                    "CLI argument '{}' is declared twice",
                    spec.name
                )));
            }
        }
        for spec in &arguments {
            let Some(form) = spec.negated_form() else {
                continue;
            };
            if bound.contains(&Self::bind_name(&form)) {
                return Err(HermesError::Validation(format!(
                    "the --no- form of '{}' collides with a declared argument",
                    spec.name
                )));
            }
        }
        Ok(Self {
            command: command.to_owned(),
            path: segments,
            description: description.to_owned(),
            arguments,
            handler: handler.to_owned(),
        })
    }

    /// The full invocation name (`backup list`).
    pub fn invocation(&self) -> String {
        let mut parts = vec![self.command.clone()];
        parts.extend(self.path.iter().cloned());
        parts.join(" ")
    }
}

/// Text and process status a CLI action returns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginCliExit {
    /// Text to print.
    pub text: String,
    /// Process exit status (0-255).
    pub status: u8,
}

impl PluginCliExit {
    /// An exit with text and status.
    pub fn new(text: impl Into<String>, status: u8) -> Self {
        Self {
            text: text.into(),
            status,
        }
    }

    /// A successful exit printing `text`.
    pub fn ok(text: impl Into<String>) -> Self {
        Self::new(text, 0)
    }
}

/// Display label for the calling profile's `.env` file.
#[must_use]
pub fn secret_location(home: &Path) -> String {
    format!("{}/.env", home.display())
}

/// Display label for the calling profile's config file.
#[must_use]
pub fn config_location(home: &Path) -> String {
    format!("{}/config.yaml", home.display())
}

/// Guidance for a missing declared secret, pointing explicitly at the calling
/// profile's `.env` — never at the host process's ambient home.
///
/// This is a host-side helper for operator-facing logs. A plugin-facing refusal
/// (as from [`PluginHostServices::secret_get`]) names only the secret and the
/// plugin, never a host filesystem path.
#[must_use]
pub fn missing_secret_remediation(home: &Path, plugin: &str, key: &str) -> String {
    format!(
        "{key} is not set. Add it to this profile's .env ({}); the plugin '{plugin}' declares it.",
        secret_location(home)
    )
}

/// Guidance for a missing config key, pointing explicitly at the calling profile's
/// config file.
#[must_use]
pub fn missing_config_remediation(home: &Path, key: &str) -> String {
    format!(
        "{key} is not set. Set it in this profile's config ({}).",
        config_location(home)
    )
}

// ── Secret ownership ───────────────────────────────────────────────────────────────

/// Environment variable names the core host always keeps for itself: runtime,
/// loader, proxy, toolchain and certificate variables a child process may inherit
/// and nothing else may claim.
pub const RESERVED_HOST_ENV: &[&str] = &[
    "PATH",
    "HOME",
    "HERMES_HOME",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "TMP",
    "TEMP",
    "TERM",
    "USERPROFILE",
    "SYSTEMROOT",
    "APPDATA",
    "LOCALAPPDATA",
    "PATHEXT",
    "COMSPEC",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "PYTHONPATH",
    "PYTHONHOME",
    "PYTHONSTARTUP",
    "NODE_OPTIONS",
    "NODE_EXTRA_CA_CERTS",
    "RUBYOPT",
    "PERL5OPT",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "SSH_AUTH_SOCK",
    "GIT_SSH_COMMAND",
    "GIT_EXEC_PATH",
    "RUSTC_WRAPPER",
    "CARGO_HOME",
    "RUSTUP_HOME",
];

/// Name prefixes a plugin may never claim: dynamic-loader, XDG, Python and host
/// families where any `*_HOME`/`*PATH`/`*OPTIONS` style variable changes how a
/// child process loads code or trusts the network.
pub const RESERVED_HOST_ENV_PREFIXES: &[&str] = &["LD_", "DYLD_", "XDG_", "PYTHON", "HERMES_"];

/// Whether `name` is reserved for the host: an exact reserved name or a member of
/// a reserved prefix family.
fn is_reserved_env_name(name: &str) -> bool {
    RESERVED_HOST_ENV.contains(&name)
        || RESERVED_HOST_ENV_PREFIXES
            .iter()
            .any(|prefix| name.starts_with(prefix))
}

/// Owner of a secret environment variable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SecretOwner {
    /// The core host reads this name itself; no plugin may claim it.
    Core,
    /// One plugin claimed this name under `requires_env` or `optional_env`.
    Plugin(String),
}

/// Whether `name` is an `UPPER_SNAKE` environment variable name.
fn is_upper_snake(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_uppercase()
        && chars.all(|ch| ch.is_ascii_uppercase() || ch.is_ascii_digit() || ch == '_')
}

/// Per-profile ownership of `secret_env_vars`.
///
/// A plugin cannot read or overwrite a secret owned by the core host or by another
/// plugin, so listing a name another consumer reads in `requires_env` fails at claim
/// time instead of leaking at save time.
#[derive(Debug, Default)]
pub struct SecretOwnership {
    owners: BTreeMap<String, SecretOwner>,
}

impl SecretOwnership {
    /// An empty ownership table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Claim `names` for the core host.
    ///
    /// Every name is validated in a first pass before any claim is recorded, so a
    /// malformed entry never leaves the earlier names partially claimed.
    pub fn claim_core(&mut self, names: &[&str]) -> HermesResult<()> {
        for name in names {
            if !is_upper_snake(name) {
                return Err(HermesError::Validation(format!(
                    "'{name}' is not an UPPER_SNAKE environment variable name"
                )));
            }
        }
        for name in names {
            self.owners.insert((*name).to_owned(), SecretOwner::Core);
        }
        Ok(())
    }

    /// Claim `names` for `plugin`; refused for reserved, core-owned or foreign names.
    ///
    /// Every name is validated in a first pass before any claim is recorded, so a
    /// refusal on a later entry never leaves the earlier names partially claimed.
    pub fn claim_plugin(&mut self, plugin: &str, names: &[String]) -> HermesResult<()> {
        validate_slug(plugin, "plugin")?;
        for name in names {
            if !is_upper_snake(name) {
                return Err(HermesError::Validation(format!(
                    "'{name}' is not an UPPER_SNAKE environment variable name"
                )));
            }
            if is_reserved_env_name(name) {
                return Err(HermesError::Security(format!(
                    "'{name}' is a runtime variable the host passes itself; declare the plugin's own"
                )));
            }
            match self.owners.get(name) {
                Some(SecretOwner::Core) => {
                    return Err(HermesError::Security(format!(
                        "'{name}' is a variable the host uses itself; declare the plugin's own"
                    )));
                }
                Some(SecretOwner::Plugin(owner)) if owner != plugin => {
                    return Err(HermesError::Security(format!(
                        "'{name}' is already owned by plugin '{owner}'"
                    )));
                }
                Some(SecretOwner::Plugin(_)) | None => {}
            }
        }
        for name in names {
            self.owners
                .insert(name.clone(), SecretOwner::Plugin(plugin.to_owned()));
        }
        Ok(())
    }

    /// Drop every claim `plugin` holds.
    pub fn release_plugin(&mut self, plugin: &str) {
        self.owners
            .retain(|_, owner| owner != &SecretOwner::Plugin(plugin.to_owned()));
    }

    /// The current owner of `name`, if claimed.
    pub fn owner(&self, name: &str) -> Option<&SecretOwner> {
        self.owners.get(name)
    }

    /// Whether `plugin` may read `name`.
    pub fn check_read(&self, plugin: &str, name: &str) -> HermesResult<()> {
        self.check_access(plugin, name, "read")
    }

    /// Whether `plugin` may overwrite `name`.
    pub fn check_write(&self, plugin: &str, name: &str) -> HermesResult<()> {
        self.check_access(plugin, name, "overwrite")
    }

    fn check_access(&self, plugin: &str, name: &str, verb: &str) -> HermesResult<()> {
        match self.owners.get(name) {
            Some(SecretOwner::Plugin(owner)) if owner == plugin => Ok(()),
            Some(SecretOwner::Plugin(owner)) => Err(HermesError::Security(format!(
                "plugin '{plugin}' cannot {verb} '{name}': it is owned by plugin '{owner}'"
            ))),
            Some(SecretOwner::Core) => Err(HermesError::Security(format!(
                "plugin '{plugin}' cannot {verb} '{name}': the host owns it"
            ))),
            None => Err(HermesError::NotFound(format!(
                "'{name}' is not declared by plugin '{plugin}' in requires_env or optional_env"
            ))),
        }
    }
}

// ── Host-managed OAuth grants ──────────────────────────────────────────────────────

/// Refresh this long before expiry, as the credential pool does.
pub const OAUTH_EXPIRY_MARGIN_SECS: i64 = 120;

/// Whether `id` is a valid grant id: lowercase letters, digits and dashes.
fn is_grant_id(id: &str) -> bool {
    let mut chars = id.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_lowercase() || first.is_ascii_digit())
        && chars.all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '-')
}

/// Host suffixes that can never name a public OAuth endpoint: loopback, link-local
/// mDNS, site-internal and home-network names.
const BLOCKED_DNS_SUFFIXES: &[&str] = &[".localhost", ".local", ".internal", ".home.arpa", ".lan"];

/// Whether `host` is a loopback or site-internal name no grant may be presented to.
fn is_blocked_dns_host(host: &str) -> bool {
    let host = host.strip_suffix('.').unwrap_or(host);
    host == "localhost"
        || host == "lan"
        || host == "home.arpa"
        || BLOCKED_DNS_SUFFIXES
            .iter()
            .any(|suffix| host.ends_with(suffix))
}

/// Whether `host` is a lowercase public DNS name: no scheme, port, path, IP address
/// or site-internal suffix.
fn is_dns_host(host: &str) -> bool {
    if host.is_empty() || host.len() > 253 {
        return false;
    }
    let Some((labels, tld)) = host.rsplit_once('.') else {
        return false;
    };
    if !tld.is_empty()
        && tld.len() <= 63
        && tld.chars().all(|ch| ch.is_ascii_lowercase())
        && labels.split('.').all(is_dns_label)
    {
        return !is_blocked_dns_host(host);
    }
    false
}

/// Whether one DNS label is lowercase alphanumeric with inner dashes.
fn is_dns_label(label: &str) -> bool {
    !label.is_empty()
        && label.len() <= 63
        && label.starts_with(|ch: char| ch.is_ascii_lowercase() || ch.is_ascii_digit())
        && label.ends_with(|ch: char| ch.is_ascii_lowercase() || ch.is_ascii_digit())
        && label
            .chars()
            .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '-')
}

/// Whether `value` is an absolute https URL a grant may use: a public DNS host on
/// the default https port, without user info, fragment, IP literal or site-internal
/// name.
///
/// The problem strings never quote `value`: a manifest URL can carry credentials
/// or tokens in its user info or query, and the problem reaches the plugin's
/// manifest report.
fn validate_https_url(value: &str) -> Result<(), String> {
    let parsed = Url::parse(value).map_err(|_| "must be an absolute URL".to_owned())?;
    if parsed.scheme() != "https" {
        return Err("must use https".to_owned());
    }
    if !parsed.username().is_empty() || parsed.password().is_some() || parsed.fragment().is_some() {
        return Err("must be an absolute https URL without user info or fragment".to_owned());
    }
    if !matches!(parsed.port(), None | Some(443)) {
        return Err("must use the default https port".to_owned());
    }
    match parsed.host() {
        Some(Host::Domain(domain)) if is_dns_host(domain) => Ok(()),
        _ => Err("must name a public DNS host, not an IP address or site-internal name".to_owned()),
    }
}

/// One `oauth:` client entry of a plugin manifest: variable names, never their values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OAuthClientSpec {
    /// Grant id (`[a-z0-9][a-z0-9-]*`).
    pub id: String,
    /// Absolute https authorization endpoint.
    pub authorize_url: String,
    /// Absolute https token endpoint.
    pub token_url: String,
    /// Scopes the sign-in consents to.
    pub scopes: Vec<String>,
    /// Environment variable carrying the client id.
    pub client_id_env: String,
    /// API hosts the grant may be presented to.
    pub hosts: Vec<String>,
    /// Optional environment variable carrying the client secret.
    pub client_secret_env: Option<String>,
    /// Hash over every declared field: a grant is used only with the entry it was
    /// made for, so a changed entry needs a fresh sign-in.
    pub fingerprint: String,
}

/// Hash every declared field of an `oauth:` entry into its grant fingerprint.
///
/// Every variable-length string is prefixed with its byte length and every list
/// with its element count, both as big-endian `u64`, so the hashed byte stream is
/// prefix-free: no two distinct `(id, authorize_url, token_url, scopes,
/// client_id_env, hosts, client_secret_env)` tuples can ever collide, however the
/// bytes reshuffle across field or element boundaries.
fn oauth_fingerprint(
    id: &str,
    authorize_url: &str,
    token_url: &str,
    scopes: &[String],
    client_id_env: &str,
    hosts: &[String],
    client_secret_env: &str,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"hermes.oauth.fingerprint.v2");
    for field in [
        id,
        authorize_url,
        token_url,
        client_id_env,
        client_secret_env,
    ] {
        hasher.update((field.len() as u64).to_be_bytes());
        hasher.update(field.as_bytes());
    }
    hasher.update((scopes.len() as u64).to_be_bytes());
    for scope in scopes {
        hasher.update(b"s");
        hasher.update((scope.len() as u64).to_be_bytes());
        hasher.update(scope.as_bytes());
    }
    hasher.update((hosts.len() as u64).to_be_bytes());
    for host in hosts {
        hasher.update(b"h");
        hasher.update((host.len() as u64).to_be_bytes());
        hasher.update(host.as_bytes());
    }
    hex::encode(hasher.finalize())
}

/// Whether `scope` is a usable scope string: not whitespace-only and free of
/// control characters — a NUL, CR or LF inside a scope would otherwise be able to
/// reshuffle one declared scope into another across a fingerprint byte stream.
fn is_valid_scope(scope: &str) -> bool {
    !scope.trim().is_empty() && !scope.chars().any(char::is_control)
}

/// One string field of an `oauth:` entry mapping.
fn entry_str<'entry>(map: &'entry serde_yaml_ng::Mapping, key: &str) -> Option<&'entry str> {
    map.get(serde_yaml_ng::Value::from(key))
        .and_then(serde_yaml_ng::Value::as_str)
}

/// The string list field of an `oauth:` entry mapping, when every item is a string.
fn entry_str_list(map: &serde_yaml_ng::Mapping, key: &str) -> Option<Vec<String>> {
    let items = map.get(serde_yaml_ng::Value::from(key))?.as_sequence()?;
    items
        .iter()
        .map(|item| item.as_str().map(str::to_owned))
        .collect::<Option<Vec<_>>>()
}

/// Build one client from a well-formed entry, or one problem string per defect.
fn client_from_entry(
    map: &serde_yaml_ng::Mapping,
    where_at: &str,
) -> Result<OAuthClientSpec, Vec<String>> {
    let mut problems = Vec::new();
    let id = entry_str(map, "id").unwrap_or("");
    if !is_grant_id(id) {
        problems.push(format!(
            "{where_at}.id: {id:?} must be lowercase letters, digits and dashes"
        ));
    }
    for field in ["authorize_url", "token_url"] {
        let value = entry_str(map, field).unwrap_or("");
        if let Err(problem) = validate_https_url(value) {
            problems.push(format!("{where_at}.{field}: {problem}"));
        }
    }
    let scopes = match entry_str_list(map, "scopes") {
        Some(scopes) if !scopes.is_empty() && scopes.iter().all(|scope| is_valid_scope(scope)) => {
            scopes
        }
        _ => {
            problems.push(format!(
                "{where_at}.scopes: must be a non-empty list of scope strings without control characters"
            ));
            Vec::new()
        }
    };
    let client_id_env = entry_str(map, "client_id_env").unwrap_or("");
    if !is_upper_snake(client_id_env) {
        problems.push(format!(
            "{where_at}.client_id_env: {client_id_env:?} must be an UPPER_SNAKE environment variable name"
        ));
    } else if is_reserved_env_name(client_id_env) {
        problems.push(format!(
            "{where_at}.client_id_env: {client_id_env:?} is a runtime variable the host keeps for itself"
        ));
    }
    let client_secret_env = entry_str(map, "client_secret_env").unwrap_or("");
    if !client_secret_env.is_empty() {
        if !is_upper_snake(client_secret_env) {
            problems.push(format!(
                "{where_at}.client_secret_env: {client_secret_env:?} must be an UPPER_SNAKE environment variable name"
            ));
        } else if is_reserved_env_name(client_secret_env) {
            problems.push(format!(
                "{where_at}.client_secret_env: {client_secret_env:?} is a runtime variable the host keeps for itself"
            ));
        }
    }
    let hosts = match entry_str_list(map, "hosts") {
        Some(hosts) if !hosts.is_empty() && hosts.iter().all(|host| is_dns_host(host)) => hosts,
        _ => {
            problems.push(format!(
                "{where_at}.hosts: must list lowercase DNS host names (no scheme, port, path or IP address)"
            ));
            Vec::new()
        }
    };
    if !problems.is_empty() {
        return Err(problems);
    }
    let fingerprint = oauth_fingerprint(
        id,
        entry_str(map, "authorize_url").unwrap_or(""),
        entry_str(map, "token_url").unwrap_or(""),
        &scopes,
        client_id_env,
        &hosts,
        client_secret_env,
    );
    Ok(OAuthClientSpec {
        id: id.to_owned(),
        authorize_url: entry_str(map, "authorize_url").unwrap_or("").to_owned(),
        token_url: entry_str(map, "token_url").unwrap_or("").to_owned(),
        scopes,
        client_id_env: client_id_env.to_owned(),
        hosts,
        client_secret_env: (!client_secret_env.is_empty()).then(|| client_secret_env.to_owned()),
        fingerprint,
    })
}

/// Parse the `oauth:` block of a manifest: the well-formed clients and one problem
/// string per defect.
///
/// A malformed block fails loud instead of reading as undeclared, so a plugin never
/// silently loses its grants.
pub fn parse_oauth_clients(manifest: &serde_yaml_ng::Value) -> (Vec<OAuthClientSpec>, Vec<String>) {
    let Some(root) = manifest.as_mapping() else {
        return (Vec::new(), Vec::new());
    };
    let Some(raw) = root.get(serde_yaml_ng::Value::from("oauth")) else {
        return (Vec::new(), Vec::new());
    };
    if raw.is_null() {
        return (Vec::new(), Vec::new());
    }
    let Some(entries) = raw.as_sequence() else {
        return (
            Vec::new(),
            vec!["oauth: must be a list of client entries".to_owned()],
        );
    };
    if entries.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut clients: Vec<OAuthClientSpec> = Vec::new();
    let mut problems: Vec<String> = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        let where_at = format!("oauth[{index}]");
        let Some(map) = entry.as_mapping() else {
            problems.push(format!("{where_at}: must be a mapping"));
            continue;
        };
        match client_from_entry(map, &where_at) {
            Ok(client) => {
                if clients.iter().any(|existing| existing.id == client.id) {
                    problems.push(format!("{where_at}.id: '{}' is declared twice", client.id));
                } else {
                    clients.push(client);
                }
            }
            Err(entry_problems) => problems.extend(entry_problems),
        }
    }
    (clients, problems)
}

/// Scope key of one host-managed grant: strictly `(profile home, plugin, grant)`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct GrantKey {
    /// Profile home the grant lives in.
    pub home: PathBuf,
    /// Plugin that declared the client.
    pub plugin: String,
    /// Declared grant id.
    pub grant: String,
}

/// Stored state of one grant; the token itself never leaves the host.
#[derive(Clone, PartialEq, Eq)]
pub struct GrantRecord {
    /// Fingerprint of the `oauth:` entry the grant was made for.
    pub fingerprint: String,
    /// Bearer token, kept zeroized; `None` until a sign-in stores it.
    pub token: Option<Zeroizing<String>>,
    /// Access-token expiry in epoch seconds.
    pub expires_at: Option<i64>,
    /// Whether the grant was revoked: no dead tokens are kept, so later calls fail
    /// fast without the network.
    pub revoked: bool,
}

impl fmt::Debug for GrantRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GrantRecord")
            .field("fingerprint", &self.fingerprint)
            .field("token", &self.token.as_ref().map(|_| REDACTED))
            .field("expires_at", &self.expires_at)
            .field("revoked", &self.revoked)
            .finish()
    }
}

/// Status of the stored sign-in for one declared client.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OAuthGrantState {
    /// A token is stored and current.
    SignedIn,
    /// No grant is stored.
    SignedOut,
    /// The plugin changed its `oauth:` entry since the user signed in.
    SignInNeeded,
    /// The grant was revoked; the user signs in again.
    Revoked,
}

/// Registry of host-managed OAuth grants, scoped to `(profile home, plugin, grant)`.
///
/// The host runs the browser sign-in, stores the grant in the owning profile,
/// refreshes it under a lock and attaches the token to requests for the declared
/// hosts; the plugin never receives a token. Every read fails closed: an undeclared
/// grant, a cross-plugin or cross-profile read, or an expired or revoked grant is
/// refused. Declaring a client also claims its `client_id_env` /
/// `client_secret_env` names for the declaring plugin, so one plugin can never
/// present another plugin's — or the core host's — client credentials as its own.
/// The ownership table is an [`Arc`] so a registry built through
/// [`Self::with_shared_ownership`] enforces exactly the claims
/// [`PluginHostServices::claim_secret_env_vars`] recorded; a standalone registry
/// keeps its own table.
#[derive(Debug, Default)]
pub struct PluginOAuthGrantRegistry {
    declared: BTreeMap<GrantKey, OAuthClientSpec>,
    grants: BTreeMap<GrantKey, GrantRecord>,
    /// Environment variable names claimed through `declare` and `claim_core_env`,
    /// per owner. Claims are never released: a removed plugin's name stays fenced
    /// so a later plugin cannot re-register it to inherit a still-live grant. The
    /// table is shared with the host services through `with_shared_ownership`.
    env_owners: Arc<Mutex<SecretOwnership>>,
}

/// Build the scope key, validating the plugin and grant identifiers.
fn grant_key(home: &Path, plugin: &str, grant: &str) -> HermesResult<GrantKey> {
    validate_slug(plugin, "plugin")?;
    if !is_grant_id(grant) {
        return Err(HermesError::Validation(format!(
            "invalid oauth grant id '{grant}': must be lowercase letters, digits and dashes"
        )));
    }
    Ok(GrantKey {
        home: home.to_path_buf(),
        plugin: plugin.to_owned(),
        grant: grant.to_owned(),
    })
}

impl PluginOAuthGrantRegistry {
    /// An empty registry with its own isolated ownership table.
    pub fn new() -> Self {
        Self::default()
    }

    /// A registry sharing `owners` with another consumer — typically
    /// [`PluginHostServices::secret_ownership`] — so the claims the host services
    /// recorded (core claims and per-plugin `requires_env` claims) fence
    /// declarations here too.
    pub fn with_shared_ownership(owners: Arc<Mutex<SecretOwnership>>) -> Self {
        Self {
            declared: BTreeMap::new(),
            grants: BTreeMap::new(),
            env_owners: owners,
        }
    }

    /// Lock the shared ownership table, failing closed on poison.
    fn env_owners_lock(&self) -> HermesResult<MutexGuard<'_, SecretOwnership>> {
        self.env_owners.lock().map_err(|_| {
            HermesError::Protocol(
                "the grant registry's secret ownership table is poisoned".to_owned(),
            )
        })
    }

    /// Claim `names` for the core host in this registry's ownership table.
    pub fn claim_core_env(&mut self, names: &[&str]) -> HermesResult<()> {
        self.env_owners_lock()?.claim_core(names)
    }

    /// Declare `client` for `(home, plugin)`; re-declaring replaces the entry and
    /// changes the fingerprint, so stored grants need a fresh sign-in.
    ///
    /// The client's environment variable names are claimed for `plugin` first —
    /// under the shared ownership table's lock, failing closed on poison:
    /// reserved host variables, names owned by the core host and names another
    /// plugin already declared are refused, so declaring never exfiltrates another
    /// consumer's client credentials into this plugin's grants.
    pub fn declare(
        &mut self,
        home: &Path,
        plugin: &str,
        client: OAuthClientSpec,
    ) -> HermesResult<()> {
        let key = grant_key(home, plugin, &client.id)?;
        let mut env_names = Vec::with_capacity(2);
        env_names.push(client.client_id_env.clone());
        if let Some(secret_env) = &client.client_secret_env {
            env_names.push(secret_env.clone());
        }
        self.env_owners_lock()?.claim_plugin(plugin, &env_names)?;
        self.declared.insert(key, client);
        Ok(())
    }

    /// The declared client for `(home, plugin, grant)`.
    pub fn declared(
        &self,
        home: &Path,
        plugin: &str,
        grant: &str,
    ) -> HermesResult<&OAuthClientSpec> {
        let key = grant_key(home, plugin, grant)?;
        self.declared.get(&key).ok_or_else(|| {
            HermesError::NotFound(format!(
                "grant '{grant}' is not declared by plugin '{plugin}' in this profile"
            ))
        })
    }

    /// Store a signed-in grant for `(home, plugin, grant)`.
    ///
    /// A sign-in replaces the grant; the fingerprint comes from the declaration, so
    /// a later change of the `oauth:` entry is detected on the next read.
    pub fn sign_in(
        &mut self,
        home: &Path,
        plugin: &str,
        grant: &str,
        token: String,
        expires_at: Option<i64>,
    ) -> HermesResult<()> {
        let key = grant_key(home, plugin, grant)?;
        let client = self.declared.get(&key).ok_or_else(|| {
            HermesError::NotFound(format!(
                "grant '{grant}' is not declared by plugin '{plugin}' in this profile"
            ))
        })?;
        let record = GrantRecord {
            fingerprint: client.fingerprint.clone(),
            token: Some(Zeroizing::new(token)),
            expires_at,
            revoked: false,
        };
        self.grants.insert(key, record);
        Ok(())
    }

    /// Remove the stored grant from this profile; `true` when there was one.
    pub fn sign_out(&mut self, home: &Path, plugin: &str, grant: &str) -> HermesResult<bool> {
        let key = grant_key(home, plugin, grant)?;
        if !self.declared.contains_key(&key) {
            return Err(HermesError::NotFound(format!(
                "grant '{grant}' is not declared by plugin '{plugin}' in this profile"
            )));
        }
        Ok(self.grants.remove(&key).is_some())
    }

    /// Mark the grant revoked: no dead tokens are kept, so later calls fail fast.
    ///
    /// The expiry is cleared with the token, so a revoked grant never reports a
    /// refreshable expiry either.
    pub fn revoke(&mut self, home: &Path, plugin: &str, grant: &str) -> HermesResult<()> {
        let key = grant_key(home, plugin, grant)?;
        if !self.declared.contains_key(&key) {
            return Err(HermesError::NotFound(format!(
                "grant '{grant}' is not declared by plugin '{plugin}' in this profile"
            )));
        }
        if let Some(record) = self.grants.get_mut(&key) {
            record.token = None;
            record.expires_at = None;
            record.revoked = true;
        }
        Ok(())
    }

    /// Drop every grant `plugin` holds in `home` (`plugins remove`).
    pub fn forget_plugin(&mut self, home: &Path, plugin: &str) -> usize {
        let before = self.grants.len();
        self.grants
            .retain(|key, _| key.home != home || key.plugin != plugin);
        before - self.grants.len()
    }

    /// The stored sign-in status for one declared client, without any token.
    ///
    /// Expiry is reported through [`Self::expires_within_margin`]; the host refreshes
    /// the grant before the token expires.
    pub fn status(&self, home: &Path, plugin: &str, grant: &str) -> HermesResult<OAuthGrantState> {
        let key = grant_key(home, plugin, grant)?;
        let client = self.declared.get(&key).ok_or_else(|| {
            HermesError::NotFound(format!(
                "grant '{grant}' is not declared by plugin '{plugin}' in this profile"
            ))
        })?;
        let Some(record) = self.grants.get(&key) else {
            return Ok(OAuthGrantState::SignedOut);
        };
        if record.revoked {
            return Ok(OAuthGrantState::Revoked);
        }
        if record.fingerprint != client.fingerprint {
            return Ok(OAuthGrantState::SignInNeeded);
        }
        if record.token.is_none() {
            return Ok(OAuthGrantState::SignedOut);
        }
        Ok(OAuthGrantState::SignedIn)
    }

    /// The bearer for a request to `host`, or the refusal.
    ///
    /// Fail-closed on undeclared grants, cross-plugin and cross-profile reads, an
    /// `oauth:` entry changed since the sign-in, expired or revoked grants, and
    /// hosts the entry does not declare.
    pub fn bearer(
        &self,
        home: &Path,
        plugin: &str,
        grant: &str,
        host: &str,
        now: i64,
    ) -> HermesResult<Zeroizing<String>> {
        let key = grant_key(home, plugin, grant)?;
        let client = self.declared.get(&key).ok_or_else(|| {
            HermesError::NotFound(format!(
                "grant '{grant}' is not declared by plugin '{plugin}' in this profile"
            ))
        })?;
        let record = self.grants.get(&key).ok_or_else(|| {
            HermesError::Security(format!(
                "not signed in to {grant} for plugin '{plugin}' in this profile"
            ))
        })?;
        if record.revoked {
            return Err(HermesError::Security(format!(
                "the {grant} sign-in for plugin '{plugin}' was revoked; run the sign-in again"
            )));
        }
        if record.fingerprint != client.fingerprint {
            return Err(HermesError::Security(format!(
                "the oauth entry of {grant} changed since the user signed in; run the sign-in again"
            )));
        }
        let token = record.token.as_ref().ok_or_else(|| {
            HermesError::Security(format!(
                "not signed in to {grant} for plugin '{plugin}' in this profile"
            ))
        })?;
        if record
            .expires_at
            .is_some_and(|expires_at| expires_at <= now)
        {
            return Err(HermesError::Security(format!(
                "the {grant} grant of plugin '{plugin}' expired; refresh it"
            )));
        }
        if !client.hosts.iter().any(|declared| declared == host) {
            return Err(HermesError::Security(format!(
                "host '{host}' is not declared by grant '{grant}' of plugin '{plugin}'"
            )));
        }
        Ok(token.clone())
    }

    /// Whether the stored token expires within the refresh margin.
    ///
    /// Fails closed — `false`, never a refresh — for a revoked grant, a grant
    /// without a stored token, and a grant whose `oauth:` entry changed since the
    /// sign-in. The expiry comparison saturates, so extreme epoch values can never
    /// overflow.
    pub fn expires_within_margin(
        &self,
        home: &Path,
        plugin: &str,
        grant: &str,
        now: i64,
    ) -> HermesResult<bool> {
        let key = grant_key(home, plugin, grant)?;
        let record = self.grants.get(&key).ok_or_else(|| {
            HermesError::Security(format!(
                "not signed in to {grant} for plugin '{plugin}' in this profile"
            ))
        })?;
        if record.revoked || record.token.is_none() {
            return Ok(false);
        }
        let client = self.declared.get(&key).ok_or_else(|| {
            HermesError::NotFound(format!(
                "grant '{grant}' is not declared by plugin '{plugin}' in this profile"
            ))
        })?;
        if record.fingerprint != client.fingerprint {
            return Ok(false);
        }
        Ok(record
            .expires_at
            .is_some_and(|expires_at| expires_at.saturating_sub(now) <= OAUTH_EXPIRY_MARGIN_SECS))
    }
}

// ── Manifest probe in place & unchanged module imports ─────────────────────────────

/// Maximum number of lines a probed manifest may have.
pub const MAX_PLUGIN_MANIFEST_LINES: usize = 8_192;

/// Maximum nesting depth (flow brackets plus block indentation) a probed manifest
/// may reach before parsing, so a hostile document cannot bury the parser in
/// recursion.
pub const MAX_MANIFEST_YAML_DEPTH: usize = 32;

/// Whether `text` nests deeper than `limit` anywhere: flow brackets (`[`/`{`
/// outside quotes and comments) are counted across the whole document, compact
/// block-sequence `- ` chains on one line each add one level, and block
/// indentation is tracked with a monotonic indent stack — one level per
/// strictly deeper leading-space indent, never `indent / 2`. A document may
/// still parse into a value deeper than `limit` (sequences at their parent
/// key's indent, say), so [`probe_manifest_in_place`] re-checks the parsed
/// value recursively.
fn yaml_exceeds_depth(text: &str, limit: usize) -> bool {
    let mut flow = 0_usize;
    // Block indentation levels seen so far; the root sits at indent 0.
    let mut indents: Vec<usize> = vec![0];
    for line in text.lines() {
        let body = line.trim_start_matches([' ', '\t']);
        let indent = line.len() - body.len();
        // Compact block-sequence markers (`- `, or a bare `-`) each nest one
        // level deeper on this line.
        let mut markers = 0_usize;
        let mut rest = body;
        while rest == "-" || rest.starts_with("- ") {
            markers += 1;
            rest = rest
                .strip_prefix("- ")
                .unwrap_or("")
                .trim_start_matches(' ');
        }
        // Blank and comment-only lines never touch the indent stack.
        if rest.is_empty() || rest.starts_with('#') {
            continue;
        }
        // Pop levels shallower than or equal to this line's indent, then push a
        // strictly deeper indent as one new nesting level.
        while indents.len() > 1 && indents.last().is_some_and(|top| *top >= indent) {
            indents.pop();
        }
        if indents.last().is_none_or(|top| *top < indent) {
            indents.push(indent);
        }
        let base = (indents.len() - 1).saturating_add(markers);
        if base > limit {
            return true;
        }
        let mut seen_content = false;
        let mut in_single = false;
        let mut in_double = false;
        let mut escaped = false;
        let mut previous = '\0';
        for ch in rest.chars() {
            if in_single {
                in_single = ch != '\'';
                if !in_single {
                    previous = '\'';
                }
                continue;
            }
            if in_double {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_double = false;
                    previous = '"';
                }
                continue;
            }
            match ch {
                ' ' | '\t' if !seen_content => {}
                '#' if previous.is_whitespace() || previous == '\0' => break,
                '\'' => {
                    in_single = true;
                    seen_content = true;
                }
                '"' => {
                    in_double = true;
                    seen_content = true;
                }
                '[' | '{' => {
                    flow += 1;
                    seen_content = true;
                    if flow + base > limit {
                        return true;
                    }
                }
                ']' | '}' => {
                    flow = flow.saturating_sub(1);
                    seen_content = true;
                }
                _ => seen_content = true,
            }
            previous = ch;
        }
    }
    false
}

/// Whether `value` nests deeper than `limit`: the exact post-parse check that
/// backs the per-line heuristic of [`yaml_exceeds_depth`]. Depth counts nested
/// containers — a sequence or mapping at the limit's last level is fine, one
/// more nested container is not.
fn yaml_value_exceeds_depth(value: &serde_yaml_ng::Value, limit: usize) -> bool {
    match value {
        serde_yaml_ng::Value::Sequence(items) => {
            limit == 0
                || items
                    .iter()
                    .any(|item| yaml_value_exceeds_depth(item, limit.saturating_sub(1)))
        }
        serde_yaml_ng::Value::Mapping(map) => {
            limit == 0
                || map.iter().any(|(key, item)| {
                    yaml_value_exceeds_depth(key, limit.saturating_sub(1))
                        || yaml_value_exceeds_depth(item, limit.saturating_sub(1))
                })
        }
        _ => false,
    }
}

/// Parse a plugin manifest in place with the loader's own fail-closed reader.
///
/// The probe reads the manifest through the bounded, symlink-refusing reader,
/// rejects YAML aliases and anchors, bounds the nesting depth, and parses with the
/// loader's YAML parser — so integer keys and dates survive and `ctx.manifest`
/// matches what a normal load sees. JSON manifests parse through the same bounds.
pub fn probe_manifest_in_place(path: &Path) -> HermesResult<serde_yaml_ng::Value> {
    let bytes = read_file_bounded(path, MAX_PLUGIN_MANIFEST_BYTES, "plugin manifest")?;
    let text = std::str::from_utf8(&bytes).map_err(|_| {
        HermesError::Serialization(format!("plugin manifest '{}' is not UTF-8", path.display()))
    })?;
    reject_yaml_aliases(text)?;
    if text.lines().count() > MAX_PLUGIN_MANIFEST_LINES {
        return Err(HermesError::Security(format!(
            "plugin manifest '{}' exceeds the line limit of {MAX_PLUGIN_MANIFEST_LINES}",
            path.display()
        )));
    }
    if yaml_exceeds_depth(text, MAX_MANIFEST_YAML_DEPTH) {
        return Err(HermesError::Security(format!(
            "plugin manifest '{}' exceeds the nesting depth limit of {MAX_MANIFEST_YAML_DEPTH}",
            path.display()
        )));
    }
    let value: serde_yaml_ng::Value = serde_yaml_ng::from_str(text)?;
    // The per-line scan is a heuristic: a document it lets through can still
    // parse into a value deeper than the limit (sequences at their parent key's
    // indent, for one), so the parsed value is checked exactly, recursively.
    if yaml_value_exceeds_depth(&value, MAX_MANIFEST_YAML_DEPTH) {
        return Err(HermesError::Security(format!(
            "plugin manifest '{}' exceeds the nesting depth limit of {MAX_MANIFEST_YAML_DEPTH}",
            path.display()
        )));
    }
    Ok(value)
}

/// Maximum entries fingerprinted in one module tree.
pub const MAX_MODULE_PROBE_ENTRIES: usize = 256;

/// Maximum total bytes of file contents fingerprinted in one module tree.
pub const MAX_MODULE_PROBE_BYTES: usize = 8 * 1024 * 1024;

/// Maximum depth walked for one module tree; a deeper tree fails closed.
const MODULE_PROBE_DEPTH: usize = 16;

/// Stable fingerprint of one module tree: SHA-256 over each entry's
/// length-prefixed relative path, a kind tag and — for regular files — the bounded
/// file contents, and for symlinks the link target, sorted, so any change to the
/// tree (including a same-length content edit or a retargeted link) changes it
/// without a restart.
///
/// The root itself must not be a symlink. Symlinks are hashed as links, never
/// followed; unreadable, oversized, too deep or non-regular trees fail closed
/// instead of producing a stale fingerprint.
pub fn tree_fingerprint(dir: &Path) -> HermesResult<String> {
    if !dir.is_dir() {
        return Err(HermesError::NotFound(format!(
            "module tree '{}' is not a directory",
            dir.display()
        )));
    }
    if std::fs::symlink_metadata(dir)
        .map_err(|err| HermesError::Io(std::io::Error::other(err.to_string())))?
        .file_type()
        .is_symlink()
    {
        return Err(HermesError::Security(format!(
            "module tree '{}' is a symlink; refusing to fingerprint it",
            dir.display()
        )));
    }
    let mut hasher = Sha256::new();
    let mut entries = 0_usize;
    let mut total_bytes = 0_usize;
    // Walk one level deeper than the limit so a too-deep tree is detected and
    // refused instead of its deeper files being silently ignored.
    for entry in WalkDir::new(dir)
        .max_depth(MODULE_PROBE_DEPTH + 1)
        .sort_by_file_name()
    {
        let entry = entry.map_err(|err| HermesError::Io(std::io::Error::other(err.to_string())))?;
        if entry.depth() > MODULE_PROBE_DEPTH {
            return Err(HermesError::Security(
                "module tree exceeds maximum probe depth".to_owned(),
            ));
        }
        let file_type = entry.file_type();
        let relative = entry
            .path()
            .strip_prefix(dir)
            .unwrap_or_else(|_| entry.path());
        let relative_lossy = relative.to_string_lossy();
        let relative_bytes = relative_lossy.as_bytes();
        hasher.update((relative_bytes.len() as u64).to_be_bytes());
        hasher.update(relative_bytes);
        if file_type.is_symlink() {
            hasher.update(b"|symlink|");
            let target = std::fs::read_link(entry.path())
                .map_err(|err| HermesError::Io(std::io::Error::other(err.to_string())))?;
            let target_lossy = target.to_string_lossy();
            let target_bytes = target_lossy.as_bytes();
            hasher.update((target_bytes.len() as u64).to_be_bytes());
            hasher.update(target_bytes);
        } else if file_type.is_dir() {
            hasher.update(b"|dir|");
        } else if file_type.is_file() {
            hasher.update(b"|file|");
            let bytes = read_file_bounded(entry.path(), MAX_MODULE_PROBE_BYTES, "module file")?;
            total_bytes += bytes.len();
            if total_bytes > MAX_MODULE_PROBE_BYTES {
                return Err(HermesError::Security(format!(
                    "module tree '{}' exceeds the byte limit of {MAX_MODULE_PROBE_BYTES}",
                    dir.display()
                )));
            }
            hasher.update((bytes.len() as u64).to_be_bytes());
            hasher.update(&bytes);
        } else {
            return Err(HermesError::Security(format!(
                "module tree '{}' contains the non-regular entry '{}'",
                dir.display(),
                entry.path().display()
            )));
        }
        entries += 1;
        if entries > MAX_MODULE_PROBE_ENTRIES {
            return Err(HermesError::Security(format!(
                "module tree '{}' exceeds the entry limit of {MAX_MODULE_PROBE_ENTRIES}",
                dir.display()
            )));
        }
    }
    Ok(hex::encode(hasher.finalize()))
}

/// A probed SDK module: its tree fingerprint at import time and the module name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbedModule {
    /// Fingerprint of the module tree the import ran against.
    pub fingerprint: String,
    /// Module name the import produced.
    pub module: String,
}

/// Cache of unchanged SDK module imports across activations.
///
/// The module body runs once per version: a probe whose tree fingerprint still
/// matches reuses the imported module, a changed tree re-imports, and an unload drops
/// every entry of the module. A failed re-import drops the stale entry too, so a
/// broken update is never served from cache. The cache holds at most
/// [`MAX_PROBE_CACHE_ENTRIES`] trees, its lock is never held across an `import`
/// call, and a poisoned lock fails closed.
#[derive(Debug, Default)]
pub struct SdkModuleProbeCache {
    entries: Mutex<BTreeMap<PathBuf, ProbedModule>>,
}

/// Most module trees the probe cache remembers at once.
pub const MAX_PROBE_CACHE_ENTRIES: usize = 256;

impl SdkModuleProbeCache {
    /// An empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> HermesResult<MutexGuard<'_, BTreeMap<PathBuf, ProbedModule>>> {
        self.entries
            .lock()
            .map_err(|_| HermesError::Protocol("the SDK module probe cache is poisoned".to_owned()))
    }

    /// Probe `dir` in place: reuse the cached module while its tree fingerprint is
    /// unchanged, otherwise run `import` once — without holding the cache lock —
    /// and cache the result.
    pub fn probe(
        &self,
        dir: &Path,
        import: impl FnOnce() -> HermesResult<String>,
    ) -> HermesResult<String> {
        let fingerprint = tree_fingerprint(dir)?;
        {
            let entries = self.lock()?;
            if let Some(existing) = entries.get(dir)
                && existing.fingerprint == fingerprint
            {
                return Ok(existing.module.clone());
            }
        }
        let module = match import() {
            Ok(module) => module,
            Err(err) => {
                let mut entries = self.lock()?;
                // Drop only a stale entry: a concurrent probe may have cached a
                // fresh import for this tree while `import` was running.
                if entries
                    .get(dir)
                    .is_some_and(|existing| existing.fingerprint != fingerprint)
                {
                    entries.remove(dir);
                }
                return Err(err);
            }
        };
        let mut entries = self.lock()?;
        if let Some(existing) = entries.get(dir)
            && existing.fingerprint == fingerprint
        {
            return Ok(existing.module.clone());
        }
        // Refreshing an already-cached directory succeeds at capacity; only a
        // brand-new tree is refused once the cache is full.
        if !entries.contains_key(dir) && entries.len() >= MAX_PROBE_CACHE_ENTRIES {
            return Err(HermesError::Protocol(format!(
                "the SDK module probe cache reached its limit of {MAX_PROBE_CACHE_ENTRIES} trees"
            )));
        }
        entries.insert(
            dir.to_path_buf(),
            ProbedModule {
                fingerprint,
                module: module.clone(),
            },
        );
        Ok(module)
    }

    /// Drop every cached entry of `module` (an unload or a replaced import); returns
    /// how many entries were dropped.
    pub fn forget_module(&self, module: &str) -> HermesResult<usize> {
        let mut entries = self.lock()?;
        let before = entries.len();
        entries.retain(|_, probed| probed.module != module);
        Ok(before - entries.len())
    }
}

// ── Companion provider scans ───────────────────────────────────────────────────────

/// What one scan did with one companion package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompanionOutcome {
    /// The package imported and registered; it becomes the serving directory.
    Registered,
    /// The package's import raised; the previous version keeps serving.
    ImportFailed {
        /// The error the import raised.
        error: String,
    },
    /// The package has a manifest but its code is missing.
    CodeMissing,
    /// The package is gone or its gates keep it out.
    Skipped,
}

/// One companion package a home scan found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompanionFinding {
    /// Module label the package loads under (`voice`, `web/exa`).
    pub label: String,
    /// Package directory.
    pub dir: PathBuf,
    /// What the scan did with the package.
    pub outcome: CompanionOutcome,
}

/// Per-home scan state for companion provider packages.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct CompanionLayer {
    /// Base module name -> the package directory currently serving it.
    pub packages: BTreeMap<String, PathBuf>,
    /// Base module name -> the package directory the last scan found without its
    /// code: rebuilt by every scan, reported on top of import errors.
    pub incomplete: BTreeMap<String, PathBuf>,
    /// Package directory path -> the error its import raised, until an import
    /// succeeds.
    pub errors: BTreeMap<String, String>,
}

/// The report of one companion scan over one home.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CompanionScanReport {
    /// Base names withdrawn because no finding serves them any more.
    pub disposed: Vec<String>,
    /// Base names reported missing their code after this scan.
    pub missing_code: Vec<String>,
    /// Base names now serving.
    pub live: Vec<String>,
}

/// The stable base module name one label loads under.
///
/// The mapping is injective: every character outside `[A-Za-z0-9-]` is escaped as
/// `_` plus the uppercase hex of its UTF-8 bytes, and a literal `_` is escaped as
/// `__`, so two distinct labels can never collapse into one base name — and one
/// package directory can never be mistaken for another's.
fn base_module_name(label: &str) -> String {
    use std::fmt::Write as _;

    let mut encoded = String::with_capacity(label.len() + 8);
    for ch in label.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' {
            encoded.push(ch);
        } else if ch == '_' {
            encoded.push_str("__");
        } else {
            let mut buffer = [0_u8; 4];
            for byte in ch.encode_utf8(&mut buffer).as_bytes() {
                let _ = write!(encoded, "_{byte:02X}");
            }
        }
    }
    format!("companion_{encoded}")
}

/// The full path of a package directory, for the error table.
///
/// Errors are keyed by the full path, not the leaf alone, so two packages with the
/// same directory name in different parents can never share one error entry.
fn dir_name(dir: &Path) -> String {
    dir.to_string_lossy().into_owned()
}

/// Whether a label's loaded directory is `dir`: the full normalized paths are
/// compared, so a same-named directory elsewhere can never be mistaken for the
/// package that is currently serving.
pub fn same_package(loaded: Option<&Path>, dir: &Path) -> bool {
    loaded.is_some_and(|loaded| loaded.components().eq(dir.components()))
}

/// Apply one scan's findings to `layer`.
///
/// Port of the upstream home scan: a package that is missing its code is its own
/// state, rebuilt by every scan; a leftover folder with only a manifest no longer
/// marks — or keeps serving — a provider another folder provides; a second folder
/// that fails to import does not take over the provider the first left serving; and
/// a half-written update is no removal, so the previous version keeps serving until
/// its own directory changes.
pub fn apply_companion_scan(
    layer: &mut CompanionLayer,
    findings: &[CompanionFinding],
) -> CompanionScanReport {
    let mut live: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut incomplete: BTreeMap<String, PathBuf> = BTreeMap::new();
    for finding in findings {
        let base = base_module_name(&finding.label);
        match &finding.outcome {
            CompanionOutcome::Registered => {
                live.insert(base.clone(), finding.dir.clone());
                layer.packages.insert(base, finding.dir.clone());
                layer.errors.remove(&dir_name(&finding.dir));
            }
            CompanionOutcome::ImportFailed { error } => {
                live.insert(base.clone(), finding.dir.clone());
                let takes_over = !layer.packages.contains_key(&base)
                    || same_package(
                        layer.packages.get(&base).map(PathBuf::as_path),
                        &finding.dir,
                    );
                if takes_over {
                    layer.packages.insert(base, finding.dir.clone());
                }
                layer.errors.insert(dir_name(&finding.dir), error.clone());
            }
            CompanionOutcome::CodeMissing => {
                let own = !incomplete.contains_key(&base)
                    || same_package(
                        layer.packages.get(&base).map(PathBuf::as_path),
                        &finding.dir,
                    );
                if own {
                    incomplete.insert(base, finding.dir.clone());
                }
            }
            CompanionOutcome::Skipped => {}
        }
    }
    let kept: BTreeSet<String> = incomplete
        .iter()
        .filter(|&(base, path)| same_package(layer.packages.get(base).map(PathBuf::as_path), path))
        .map(|(base, _)| base.clone())
        .collect();
    let stale: Vec<String> = layer
        .packages
        .keys()
        .filter(|base| !live.contains_key(*base) && !kept.contains(*base))
        .cloned()
        .collect();
    let mut disposed = Vec::new();
    for base in stale {
        let Some(dir) = layer.packages.remove(&base) else {
            continue;
        };
        if !dir.exists() {
            layer.errors.remove(&dir_name(&dir));
        }
        disposed.push(base);
    }
    layer.incomplete = incomplete
        .iter()
        .filter(|&(base, _)| !live.contains_key(base))
        .map(|(base, path)| (base.clone(), path.clone()))
        .collect();
    CompanionScanReport {
        disposed,
        missing_code: layer.incomplete.keys().cloned().collect(),
        live: live.keys().cloned().collect(),
    }
}

/// Registry of companion provider scan state, one layer per profile home.
///
/// Layers are keyed by the live owning home, so a scan never writes into another
/// profile's state and a renamed profile keeps its own packages.
#[derive(Debug, Default)]
pub struct CompanionProviderRegistry {
    layers: BTreeMap<PathBuf, CompanionLayer>,
}

impl CompanionProviderRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Apply one scan's findings to the layer of `home`.
    pub fn scan(&mut self, home: &Path, findings: &[CompanionFinding]) -> CompanionScanReport {
        apply_companion_scan(self.layers.entry(home.to_path_buf()).or_default(), findings)
    }

    /// The load error recorded for the package directory path `dir` in `home`, if
    /// any.
    pub fn load_error(&self, home: &Path, dir: &str) -> Option<&str> {
        self.layers
            .get(home)
            .and_then(|layer| layer.errors.get(dir))
            .map(String::as_str)
    }

    /// Base names reported missing their code in `home`.
    pub fn missing_code(&self, home: &Path) -> Vec<String> {
        self.layers.get(home).map_or(Vec::new(), |layer| {
            layer.incomplete.keys().cloned().collect()
        })
    }

    /// The package directory currently serving `base` in `home`.
    pub fn serving_dir(&self, home: &Path, base: &str) -> Option<&Path> {
        self.layers
            .get(home)
            .and_then(|layer| layer.packages.get(base))
            .map(PathBuf::as_path)
    }
}

// ── Dynamic API routes ─────────────────────────────────────────────────────────────

/// Longest route path the table accepts.
pub const MAX_ROUTE_PATH_BYTES: usize = 512;

/// Most routes one plugin may mount at once.
pub const MAX_ROUTES_PER_PLUGIN: usize = 64;

/// Most routes the whole table accepts at once.
pub const MAX_PLUGIN_ROUTES: usize = 512;

/// HTTP methods a plugin route may answer.
pub const ROUTE_METHODS: &[&str] = &["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"];

/// Key of one dynamic API route: exact method and mounted path.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct RouteKey {
    /// Upper-case HTTP method.
    pub method: String,
    /// Mounted path, `/plugins/<plugin>` or `/plugins/<plugin>/...`.
    pub path: String,
}

/// One mounted plugin route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginRoute {
    /// Plugin that mounted the route.
    pub plugin: String,
    /// Method and path the route answers.
    pub key: RouteKey,
    /// Host-side handler key.
    pub handle: String,
    /// Mount generation: a reloaded plugin's route differs from its predecessor's.
    pub generation: u64,
}

/// Result of resolving a request against the route table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouteResolution {
    /// A live route serves the request.
    Matched {
        /// Plugin owning the matched route.
        plugin: String,
        /// Host-side handler key of the matched route.
        handle: String,
    },
    /// No route mounts the path.
    NotFound,
    /// The path is mounted with other methods.
    MethodNotAllowed {
        /// Methods the path is mounted with.
        allow: Vec<String>,
    },
}

/// Dynamic API route table behind one `/plugins/` dispatcher.
///
/// The application's router is frozen at startup, so plugins change this private
/// table behind it: `mount` replaces a method and path's previous owner, every route
/// of a retiring plugin is pruned on unload, and method negotiation never advertises
/// a retired route.
#[derive(Debug, Default)]
pub struct PluginRouteTable {
    served: BTreeMap<RouteKey, PluginRoute>,
    generation: u64,
}

/// Whether `segment` is a usable route path segment.
fn is_route_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && segment != ".."
        && segment
            .chars()
            .all(|ch| ch.is_ascii_graphic() && ch != '?' && ch != '#' && ch != '%')
}

impl PluginRouteTable {
    /// An empty table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Mount `plugin`'s route for `method` and `path`, replacing that key's previous
    /// owner.
    ///
    /// The plugin id is part of the mounted key, so two plugins can never collide and
    /// a plugin cannot mount into another plugin's namespace; the method must be one
    /// of [`ROUTE_METHODS`], the path must stay inside the plugin's own prefix, and
    /// per-plugin and global route counts stay bounded.
    pub fn mount(
        &mut self,
        plugin: &str,
        method: &str,
        path: &str,
        handle: &str,
    ) -> HermesResult<()> {
        validate_slug(plugin, "plugin")?;
        let method = method.to_ascii_uppercase();
        if !ROUTE_METHODS.contains(&method.as_str()) {
            return Err(HermesError::Validation(format!(
                "unsupported route method '{method}'"
            )));
        }
        if handle.trim().is_empty() {
            return Err(HermesError::Validation(
                "a route needs a handler key".to_owned(),
            ));
        }
        if path.len() > MAX_ROUTE_PATH_BYTES {
            return Err(HermesError::Validation(format!(
                "route path exceeds the limit of {MAX_ROUTE_PATH_BYTES} bytes"
            )));
        }
        Self::validate_route_path(plugin, path)?;
        let key = RouteKey {
            method,
            path: path.to_owned(),
        };
        if !self.served.contains_key(&key) {
            let plugin_routes = self
                .served
                .values()
                .filter(|route| route.plugin == plugin)
                .count();
            if plugin_routes >= MAX_ROUTES_PER_PLUGIN {
                return Err(HermesError::Security(format!(
                    "plugin '{plugin}' already mounts the limit of {MAX_ROUTES_PER_PLUGIN} routes"
                )));
            }
            if self.served.len() >= MAX_PLUGIN_ROUTES {
                return Err(HermesError::Security(format!(
                    "the route table already mounts the limit of {MAX_PLUGIN_ROUTES} routes"
                )));
            }
        }
        self.generation += 1;
        self.served.insert(
            key.clone(),
            PluginRoute {
                plugin: plugin.to_owned(),
                key,
                handle: handle.to_owned(),
                generation: self.generation,
            },
        );
        Ok(())
    }

    /// Whether `path` stays inside `plugin`'s own `/plugins/<plugin>` prefix.
    fn validate_route_path(plugin: &str, path: &str) -> HermesResult<()> {
        let prefix = format!("/plugins/{plugin}");
        let in_namespace = path == prefix || path.starts_with(&format!("{prefix}/"));
        if !in_namespace {
            return Err(HermesError::Security(format!(
                "route path '{path}' is outside plugin '{plugin}'s {prefix} namespace"
            )));
        }
        if !path.starts_with('/')
            || !path.is_ascii()
            || path
                .split('/')
                .skip(1)
                .any(|segment| !is_route_segment(segment))
        {
            return Err(HermesError::Validation(format!(
                "invalid route path '{path}'"
            )));
        }
        Ok(())
    }

    /// Prune every route of `plugin` (on unload or disposal); returns the count.
    pub fn retire_plugin(&mut self, plugin: &str) -> usize {
        let before = self.served.len();
        self.served.retain(|_, route| route.plugin != plugin);
        before - self.served.len()
    }

    /// Resolve a request against the live table.
    pub fn resolve(&self, method: &str, path: &str) -> RouteResolution {
        let key = RouteKey {
            method: method.to_ascii_uppercase(),
            path: path.to_owned(),
        };
        if let Some(route) = self.served.get(&key) {
            return RouteResolution::Matched {
                plugin: route.plugin.clone(),
                handle: route.handle.clone(),
            };
        }
        let allow: Vec<String> = self
            .served
            .iter()
            .filter(|(mounted, _)| mounted.path == path)
            .map(|(mounted, _)| mounted.method.clone())
            .collect();
        if allow.is_empty() {
            RouteResolution::NotFound
        } else {
            RouteResolution::MethodNotAllowed { allow }
        }
    }

    /// Every mounted route.
    pub fn routes(&self) -> impl Iterator<Item = &PluginRoute> {
        self.served.values()
    }

    /// Number of mounted routes.
    pub fn len(&self) -> usize {
        self.served.len()
    }

    /// Whether no route is mounted.
    pub fn is_empty(&self) -> bool {
        self.served.is_empty()
    }
}

// ── Facade fence & activation lifecycle ────────────────────────────────────────────

/// Resolution of one `(plugin, load)` ctx reference against the host's loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CtxResolution {
    /// The load is current.
    Current,
    /// The load is only running its cleanup; its ctx stays usable until it returns.
    Retiring,
    /// A later load of the plugin replaced this one.
    Stale,
    /// The plugin is not loaded in this host.
    Unknown,
}

/// Generation fence over the host's plugin loads: which load is current, and which
/// are only running their cleanup.
///
/// A ctx kept from an earlier load must not read or write the current load's state,
/// and a registration a cleanup makes would outlive the load that is leaving.
#[derive(Debug, Default, Clone)]
pub struct FacadeFence {
    loads: BTreeMap<String, u64>,
    retiring: BTreeSet<(String, u64)>,
}

impl FacadeFence {
    /// An empty fence.
    pub fn new() -> Self {
        Self::default()
    }

    /// Resolve `(plugin, load)`.
    pub fn resolve(&self, plugin: &str, load: u64) -> CtxResolution {
        if self.retiring.contains(&(plugin.to_owned(), load)) {
            return CtxResolution::Retiring;
        }
        match self.loads.get(plugin) {
            Some(&current) if current == load => CtxResolution::Current,
            Some(_) => CtxResolution::Stale,
            None => CtxResolution::Unknown,
        }
    }

    /// The plugin's current load, if any.
    pub fn current_load(&self, plugin: &str) -> Option<u64> {
        self.loads.get(plugin).copied()
    }

    /// Whether any load is current.
    pub fn has_current_loads(&self) -> bool {
        !self.loads.is_empty()
    }

    /// How many loads are still running their cleanup.
    pub fn retiring_loads(&self) -> usize {
        self.retiring.len()
    }

    /// Whether `(plugin, load)` is still running its cleanup.
    pub fn is_retiring(&self, plugin: &str, load: u64) -> bool {
        self.retiring.contains(&(plugin.to_owned(), load))
    }

    /// Record `load` as `plugin`'s current load.
    pub fn begin(&mut self, plugin: &str, load: u64) {
        self.loads.insert(plugin.to_owned(), load);
        self.retiring.remove(&(plugin.to_owned(), load));
    }

    /// Move `plugin`'s current load into retirement: it is no longer current, and its
    /// ctx keeps serving its cleanup until the last cleanup returns.
    pub fn begin_retirement(&mut self, plugin: &str, load: u64) {
        if self.loads.get(plugin) == Some(&load) {
            self.loads.remove(plugin);
        }
        self.retiring.insert((plugin.to_owned(), load));
    }

    /// Finish `(plugin, load)`'s retirement: its ctx is gone.
    pub fn finish_retirement(&mut self, plugin: &str, load: u64) {
        self.retiring.remove(&(plugin.to_owned(), load));
    }

    /// Drop `plugin`'s current load (a timed-out setup): its ctx is gone at once.
    pub fn abandon(&mut self, plugin: &str, load: u64) {
        if self.loads.get(plugin) == Some(&load) {
            self.loads.remove(plugin);
        }
    }
}

/// Lifecycle state of one plugin activation host.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ActivationState {
    /// Activations may begin and register.
    #[default]
    Active,
    /// An unload is draining: registrations are refused, cleanups keep their ctx.
    Retiring,
    /// The host is disposed; every call is refused.
    Disposed,
}

/// Handle naming one load generation of one plugin.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ActivationTicket {
    plugin: String,
    load: u64,
}

impl ActivationTicket {
    /// The plugin whose activation this ticket binds.
    pub fn plugin(&self) -> &str {
        &self.plugin
    }

    /// The load generation this ticket binds.
    pub fn load(&self) -> u64 {
        self.load
    }
}

/// How many timed-out load generations the host remembers by name; older ones stay
/// fenced through the host's monotonic abandoned floor.
pub const MAX_ABANDONED_LOADS: usize = 256;

/// Most registrations one load may make.
pub const MAX_REGISTRATIONS_PER_LOAD: usize = 256;

/// Most cleanups one load may queue.
pub const MAX_CLEANUPS_PER_LOAD: usize = 256;

/// Most loads the host tracks in-flight cleanups for at once.
pub const MAX_IN_FLIGHT_LOADS: usize = 256;

/// Most hosted cleanups the host runs at once, summed over every load.
pub const MAX_TOTAL_IN_FLIGHT_CLEANUPS: usize = 1024;

/// Host side of the plugin SDK v2 activation lifecycle.
///
/// One host serves one plugin identity across sequential loads; every activation
/// gets a fresh generation and a ticket from an earlier generation is fenced. A host
/// that entered [`ActivationState::Retiring`] refuses every late registration, and a
/// retiring load can no longer queue cleanups — so retirement always terminates once
/// its queued and in-flight cleanups return, at which point a pending disposal is
/// finalized. Timed-out setups are fenced by a bounded abandoned set whose monotonic
/// floor keeps evicted generations refused, so normal load and unload cycles never
/// grow the host without bound.
#[derive(Debug, Default)]
pub struct PluginActivationHost {
    fence: FacadeFence,
    state: ActivationState,
    identity: Option<String>,
    next_load: u64,
    /// Timed-out load generations, bounded to the [`MAX_ABANDONED_LOADS`] newest;
    /// `abandoned_floor` fences every generation below it.
    abandoned: BTreeSet<u64>,
    /// One past the newest evicted abandoned generation; never decreases.
    abandoned_floor: u64,
    cleanups: BTreeMap<u64, Vec<String>>,
    in_flight: BTreeMap<u64, usize>,
    want_dispose: bool,
    registrations: BTreeMap<u64, BTreeSet<(String, String)>>,
    routes: PluginRouteTable,
}

impl PluginActivationHost {
    /// A host with no loads, active.
    pub fn new() -> Self {
        Self::default()
    }

    /// Current lifecycle state.
    pub fn state(&self) -> ActivationState {
        self.state
    }

    /// The plugin identity this host serves, once one activated.
    pub fn identity(&self) -> Option<&str> {
        self.identity.as_deref()
    }

    /// The facade fence, for diagnostics of the load generations.
    pub fn fence(&self) -> &FacadeFence {
        &self.fence
    }

    /// The dynamic route table.
    pub fn routes(&self) -> &PluginRouteTable {
        &self.routes
    }

    /// Begin one activation of `plugin`, allocating its load generation.
    ///
    /// Refused while the host is retiring or disposed: a registration that arrives
    /// after the host began retiring would outlive the load it names. Beginning an
    /// activation while another load of the same plugin is current fences that load
    /// at once — a reload without an unload drops it.
    pub fn begin_activation(&mut self, plugin: &str) -> HermesResult<ActivationTicket> {
        validate_slug(plugin, "plugin")?;
        if self.state != ActivationState::Active {
            return Err(HermesError::Conflict(
                "the plugin host is retiring or disposed; late registrations are refused"
                    .to_owned(),
            ));
        }
        match &self.identity {
            Some(owned) if owned != plugin => {
                return Err(HermesError::Validation(format!(
                    "this activation host serves plugin '{owned}'"
                )));
            }
            _ => self.identity = Some(plugin.to_owned()),
        }
        if let Some(previous) = self.fence.current_load(plugin) {
            // A cleanup of the replaced load may still be running: its in-flight
            // accounting is preserved so its `end_cleanup` succeeds cleanly — but
            // only while the global in-flight budget lasts.
            if self.in_flight_for_load(previous) > 0
                && self.total_in_flight() >= MAX_TOTAL_IN_FLIGHT_CLEANUPS
            {
                return Err(HermesError::Security(format!(
                    "the host already runs {MAX_TOTAL_IN_FLIGHT_CLEANUPS} in-flight cleanups; \
                     they must finish before '{plugin}' can reload"
                )));
            }
            self.fence.abandon(plugin, previous);
            self.registrations.remove(&previous);
            self.cleanups.remove(&previous);
            if self.in_flight_for_load(previous) == 0 {
                self.in_flight.remove(&previous);
            }
            self.routes.retire_plugin(plugin);
        }
        let load = self.next_load;
        self.next_load += 1;
        self.fence.begin(plugin, load);
        self.registrations.insert(load, BTreeSet::new());
        Ok(ActivationTicket {
            plugin: plugin.to_owned(),
            load,
        })
    }

    /// Why `ticket` may not register, when it may not.
    fn check_registration_ticket(&self, ticket: &ActivationTicket) -> HermesResult<()> {
        if self.state != ActivationState::Active {
            return Err(HermesError::Conflict(
                "the plugin host is retiring or disposed; late registrations are refused"
                    .to_owned(),
            ));
        }
        if self.is_abandoned(ticket.load) {
            return Err(HermesError::Validation(
                "plugin setup timed out; its registration is refused".to_owned(),
            ));
        }
        match self.fence.resolve(&ticket.plugin, ticket.load) {
            CtxResolution::Current => Ok(()),
            CtxResolution::Retiring => Err(HermesError::Conflict(
                "this load is retiring; what it registers would outlive it".to_owned(),
            )),
            CtxResolution::Stale => Err(HermesError::Conflict(
                "this load was replaced; its ctx is no longer valid".to_owned(),
            )),
            CtxResolution::Unknown => Err(HermesError::NotFound(format!(
                "plugin '{}' is not loaded in this host",
                ticket.plugin
            ))),
        }
    }

    /// Whether `load` was abandoned: remembered by name, or below the monotonic
    /// floor that fences every evicted older generation all the same.
    fn is_abandoned(&self, load: u64) -> bool {
        load < self.abandoned_floor || self.abandoned.contains(&load)
    }

    /// Keep the abandoned set bounded: evicting the oldest generation raises the
    /// monotonic floor past it, so every evicted ticket stays fenced without
    /// unbounded memory growth. Load generations are allocated monotonically and a
    /// load is only current, retiring or in flight while it is the newest, so no
    /// generation below the floor can still be live.
    fn bound_abandoned(&mut self) {
        while self.abandoned.len() > MAX_ABANDONED_LOADS {
            let Some(oldest) = self.abandoned.pop_first() else {
                break;
            };
            self.abandoned_floor = self.abandoned_floor.max(oldest.saturating_add(1));
        }
    }

    /// The number of hosted cleanups of `load` currently running.
    fn in_flight_for_load(&self, load: u64) -> usize {
        self.in_flight.get(&load).copied().unwrap_or(0)
    }

    /// The number of hosted cleanups running across every load.
    fn total_in_flight(&self) -> usize {
        self.in_flight.values().sum()
    }

    /// Register one `(kind, name)` under `ticket`.
    ///
    /// A load may hold at most [`MAX_REGISTRATIONS_PER_LOAD`] registrations, so one
    /// activation cannot grow the host's tables without bound.
    pub fn register(
        &mut self,
        ticket: &ActivationTicket,
        kind: &str,
        name: &str,
    ) -> HermesResult<()> {
        self.check_registration_ticket(ticket)?;
        let item = (kind.to_owned(), name.to_owned());
        let entry = self.registrations.entry(ticket.load).or_default();
        if entry.contains(&item) {
            return Err(HermesError::Conflict(format!(
                "{kind} '{name}' is already registered"
            )));
        }
        if entry.len() >= MAX_REGISTRATIONS_PER_LOAD {
            return Err(HermesError::Security(format!(
                "load {} reached the limit of {MAX_REGISTRATIONS_PER_LOAD} registrations",
                ticket.load
            )));
        }
        entry.insert(item);
        Ok(())
    }

    /// Register a cleanup callback under `ticket`.
    ///
    /// Allowed only while the load is current, and refused once it is retiring,
    /// abandoned or replaced, or the host is disposed: a retiring load can no longer
    /// queue cleanups, so its retirement always terminates. A load may queue at most
    /// [`MAX_CLEANUPS_PER_LOAD`] cleanups.
    pub fn on_cleanup(&mut self, ticket: &ActivationTicket, name: &str) -> HermesResult<()> {
        if self.state == ActivationState::Disposed {
            return Err(HermesError::Conflict(
                "the plugin host is disposed".to_owned(),
            ));
        }
        if self.is_abandoned(ticket.load) {
            return Err(HermesError::Validation(
                "plugin setup timed out; its cleanup registration is refused".to_owned(),
            ));
        }
        match self.fence.resolve(&ticket.plugin, ticket.load) {
            CtxResolution::Current => {}
            CtxResolution::Retiring => {
                return Err(HermesError::Conflict(
                    "this load is retiring; new cleanups would keep its retirement from ending"
                        .to_owned(),
                ));
            }
            CtxResolution::Stale => {
                return Err(HermesError::Conflict(
                    "this load was replaced; its ctx is no longer valid".to_owned(),
                ));
            }
            CtxResolution::Unknown => {
                return Err(HermesError::NotFound(format!(
                    "plugin '{}' is not loaded in this host",
                    ticket.plugin
                )));
            }
        }
        let queue = self.cleanups.entry(ticket.load).or_default();
        if queue.len() >= MAX_CLEANUPS_PER_LOAD {
            return Err(HermesError::Security(format!(
                "load {} reached the limit of {MAX_CLEANUPS_PER_LOAD} cleanups",
                ticket.load
            )));
        }
        queue.push(name.to_owned());
        Ok(())
    }

    /// Mount one dynamic API route under `ticket`, fenced like [`Self::register`].
    pub fn mount_route(
        &mut self,
        ticket: &ActivationTicket,
        method: &str,
        path: &str,
        handle: &str,
    ) -> HermesResult<()> {
        self.check_registration_ticket(ticket)?;
        self.routes.mount(&ticket.plugin, method, path, handle)
    }

    /// Fence a timed-out setup: the load stops being current, its routes are pruned,
    /// and its registered cleanups are returned in reverse registration order so the
    /// caller releases them at once — they no longer wait for a replacement unload.
    pub fn abandon(&mut self, ticket: &ActivationTicket) -> HermesResult<Vec<String>> {
        if self.fence.resolve(&ticket.plugin, ticket.load) != CtxResolution::Current {
            return Err(HermesError::Conflict(
                "only the current load can be abandoned".to_owned(),
            ));
        }
        self.abandoned.insert(ticket.load);
        self.bound_abandoned();
        self.fence.abandon(&ticket.plugin, ticket.load);
        self.routes.retire_plugin(&ticket.plugin);
        self.registrations.remove(&ticket.load);
        let drained: Vec<String> = self
            .cleanups
            .remove(&ticket.load)
            .unwrap_or_default()
            .into_iter()
            .rev()
            .collect();
        self.finalize_disposal_if_requested();
        Ok(drained)
    }

    /// Begin retiring `plugin`'s current load: its ctx keeps serving its cleanup, but
    /// every registration is refused from now on and its routes are pruned.
    ///
    /// An unload with no queued cleanups and none in flight completes at once, like
    /// the host's unload call that runs its cleanups and returns; otherwise the host
    /// stays retiring until the last cleanup of the load returns — including one that
    /// started while the load was still current.
    pub fn unload(&mut self, plugin: &str) -> HermesResult<ActivationTicket> {
        if self.state == ActivationState::Disposed {
            return Err(HermesError::Conflict(
                "the plugin host is disposed".to_owned(),
            ));
        }
        let Some(load) = self.fence.current_load(plugin) else {
            return Err(HermesError::NotFound(format!(
                "plugin '{plugin}' is not loaded in this host"
            )));
        };
        self.state = ActivationState::Retiring;
        self.routes.retire_plugin(plugin);
        self.fence.begin_retirement(plugin, load);
        let ticket = ActivationTicket {
            plugin: plugin.to_owned(),
            load,
        };
        let queued = self
            .cleanups
            .get(&load)
            .is_some_and(|queue| !queue.is_empty());
        if !queued && self.in_flight_for_load(load) == 0 {
            self.fence.finish_retirement(plugin, load);
            self.cleanups.remove(&load);
            self.registrations.remove(&load);
            if self.want_dispose {
                self.finalize_disposal_if_requested();
            } else {
                self.state = ActivationState::Active;
            }
        }
        Ok(ticket)
    }

    /// Pop the next queued cleanup of `ticket`'s load and mark it in flight.
    ///
    /// `None` when the load has no queued cleanup left. A retiring load can no longer
    /// queue cleanups, so the queue only ever shrinks and the unload runner finishes
    /// once it is empty. Starting a cleanup is refused with a security error once the
    /// host's global in-flight budget is exhausted — across every load — so repeated
    /// replace cycles can never grow the in-flight tables without bound.
    pub fn begin_cleanup(&mut self, ticket: &ActivationTicket) -> HermesResult<Option<String>> {
        match self.fence.resolve(&ticket.plugin, ticket.load) {
            CtxResolution::Current | CtxResolution::Retiring => {}
            _ => {
                return Err(HermesError::Conflict(
                    "this load is neither current nor retiring".to_owned(),
                ));
            }
        }
        if self
            .cleanups
            .get(&ticket.load)
            .is_some_and(|queue| !queue.is_empty())
        {
            if self.total_in_flight() >= MAX_TOTAL_IN_FLIGHT_CLEANUPS {
                return Err(HermesError::Security(format!(
                    "the host already runs {MAX_TOTAL_IN_FLIGHT_CLEANUPS} in-flight cleanups"
                )));
            }
            if !self.in_flight.contains_key(&ticket.load)
                && self.in_flight.len() >= MAX_IN_FLIGHT_LOADS
            {
                return Err(HermesError::Security(format!(
                    "the host already tracks {MAX_IN_FLIGHT_LOADS} loads with in-flight cleanups"
                )));
            }
        }
        let next = match self.cleanups.get_mut(&ticket.load) {
            Some(queue) if !queue.is_empty() => Some(queue.remove(0)),
            _ => None,
        };
        if next.is_some() {
            *self.in_flight.entry(ticket.load).or_default() += 1;
        }
        Ok(next)
    }

    /// The cleanups still queued for `ticket`'s load, in registration order.
    pub fn pending_cleanups(&self, ticket: &ActivationTicket) -> Vec<String> {
        self.cleanups.get(&ticket.load).cloned().unwrap_or_default()
    }

    /// Report one hosted cleanup of `ticket` finished.
    ///
    /// When the load's queued cleanups are done and it is retiring, its hosted
    /// context is released. The return value says whether a pending disposal
    /// finalized (the host is disposed).
    pub fn end_cleanup(&mut self, ticket: &ActivationTicket) -> HermesResult<bool> {
        let Some(count) = self.in_flight.get_mut(&ticket.load) else {
            return Err(HermesError::Validation(
                "no hosted cleanup is in flight for this load".to_owned(),
            ));
        };
        if *count == 1 {
            self.in_flight.remove(&ticket.load);
        } else {
            *count -= 1;
        }
        if !self.in_flight.contains_key(&ticket.load)
            && self.fence.resolve(&ticket.plugin, ticket.load) == CtxResolution::Retiring
        {
            let pending = self
                .cleanups
                .get(&ticket.load)
                .is_some_and(|names| !names.is_empty());
            if !pending {
                self.cleanups.remove(&ticket.load);
                self.registrations.remove(&ticket.load);
                self.fence.finish_retirement(&ticket.plugin, ticket.load);
            }
        }
        if !self.want_dispose
            && self.state == ActivationState::Retiring
            && self.fence.retiring_loads() == 0
        {
            self.state = ActivationState::Active;
        }
        Ok(self.finalize_disposal_if_requested())
    }

    /// Request disposal: it finalizes at once when no load is current, no cleanup is
    /// in flight and none is retiring, and otherwise when the last cleanup returns.
    pub fn request_dispose(&mut self) -> bool {
        self.want_dispose = true;
        self.finalize_disposal_if_requested()
    }

    /// Finalize a requested disposal when nothing can still use the host.
    fn finalize_disposal_if_requested(&mut self) -> bool {
        if !self.want_dispose
            || self.state == ActivationState::Disposed
            || self.fence.has_current_loads()
            || !self.in_flight.is_empty()
            || self.fence.retiring_loads() > 0
        {
            return false;
        }
        self.state = ActivationState::Disposed;
        true
    }

    /// Whether a `ctx` call from `ticket` is served.
    ///
    /// A stale or abandoned load is not served at all; a retiring load may keep using
    /// its ctx — config, secrets and services keep working until its cleanup ends —
    /// except that its registration calls are dropped, so nothing a cleanup registers
    /// can outlive the load that is leaving.
    pub fn ctx_call_is_served(
        &self,
        ticket: &ActivationTicket,
        method: &str,
    ) -> HermesResult<bool> {
        if self.is_abandoned(ticket.load) {
            return Ok(false);
        }
        match self.fence.resolve(&ticket.plugin, ticket.load) {
            CtxResolution::Current => Ok(true),
            CtxResolution::Retiring => Ok(!hosted_ctx_method_is_registration(method)),
            CtxResolution::Stale => Ok(false),
            CtxResolution::Unknown => Err(HermesError::NotFound(format!(
                "plugin '{}' is not loaded in this host",
                ticket.plugin
            ))),
        }
    }

    /// Validate one facade call (`ctx.state`, `ctx.config`, ...) from `ticket`.
    ///
    /// A ctx kept from an earlier load must not read or write the current load's
    /// state: refused, not answered with a default, so the plugin never takes a
    /// dropped write for a saved one. The facade and method must be non-empty, and a
    /// retiring load's registration calls are refused like every other registration —
    /// nothing a cleanup registers can outlive the load that is leaving.
    pub fn facade_call(
        &self,
        ticket: &ActivationTicket,
        facade: &str,
        method: &str,
    ) -> HermesResult<()> {
        if self.is_abandoned(ticket.load) {
            return Err(HermesError::Conflict(
                "this load was abandoned; its ctx is no longer valid".to_owned(),
            ));
        }
        match self.fence.resolve(&ticket.plugin, ticket.load) {
            CtxResolution::Current => {}
            CtxResolution::Retiring => {
                if hosted_ctx_method_is_registration(method) {
                    return Err(HermesError::Conflict(
                        "this load is retiring; what it registers would outlive it".to_owned(),
                    ));
                }
            }
            CtxResolution::Stale => {
                return Err(HermesError::Conflict(format!(
                    "plugin '{}' was reloaded; this ctx is no longer valid",
                    ticket.plugin
                )));
            }
            CtxResolution::Unknown => {
                return Err(HermesError::NotFound(format!(
                    "plugin '{}' is not loaded in this host",
                    ticket.plugin
                )));
            }
        }
        if facade.is_empty() || method.trim().is_empty() || method.starts_with('_') {
            return Err(HermesError::Validation(format!(
                "ctx.{facade}.{method} is not available"
            )));
        }
        Ok(())
    }
}

// ── Provider families ──────────────────────────────────────────────────────────────

/// Registrar of one provider family, addressed by the real `(module, type)` of its
/// base.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ProviderFamilyKey {
    /// Module the base type is imported from.
    pub module: String,
    /// Type name of the base.
    pub type_name: String,
}

impl ProviderFamilyKey {
    /// A family key for `module.type_name`.
    pub fn new(module: &str, type_name: &str) -> Self {
        Self {
            module: module.to_owned(),
            type_name: type_name.to_owned(),
        }
    }
}

/// Registry binding provider families to their registrar names, with strict
/// `(module, type)` validation: a provider is bound only through the real base it
/// names — an instance whose claimed `(module, type)` is not registered is refused
/// instead of being bound to a spoofed duck type.
#[derive(Debug, Default)]
pub struct ProviderFamilyRegistry {
    families: BTreeMap<ProviderFamilyKey, String>,
}

impl ProviderFamilyRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register `registrar` for the family `(module, type_name)`; an empty registrar
    /// name means the loader imports the package directory itself.
    pub fn register(&mut self, module: &str, type_name: &str, registrar: &str) -> HermesResult<()> {
        if module.is_empty() || type_name.is_empty() {
            return Err(HermesError::Validation(
                "a provider family needs a module and a type".to_owned(),
            ));
        }
        self.families.insert(
            ProviderFamilyKey::new(module, type_name),
            registrar.to_owned(),
        );
        Ok(())
    }

    /// Bind a provider claiming `(module, type_name)`: the registrar to call, an
    /// empty string when the loader imports the package directory, or a refusal for
    /// an unregistered (spoofed) claim.
    pub fn bind(&self, claimed: &ProviderFamilyKey) -> HermesResult<&str> {
        self.families
            .get(claimed)
            .map(String::as_str)
            .ok_or_else(|| {
                HermesError::Security(format!(
                    "unknown provider family '{}.{}': providers bind through their real base only",
                    claimed.module, claimed.type_name
                ))
            })
    }
}

// ── Callback declarations ──────────────────────────────────────────────────────────

/// One declared callback binding: the hook it subscribes to and the callback that
/// serves it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallbackDeclaration {
    /// Hook name (`pre_turn`, `post_api_request`, ...).
    pub hook: String,
    /// Stable callback id within the plugin.
    pub callback_id: String,
}

/// Whether `hook` is a canonical hook name: lowercase segments of letters, digits
/// and underscores, separated by dots.
fn is_hook_name(hook: &str) -> bool {
    !hook.is_empty()
        && hook.len() <= 64
        && hook.split('.').all(|segment| {
            !segment.is_empty()
                && segment
                    .chars()
                    .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_')
        })
}

/// Validate a plugin's callback declarations once, at admission.
///
/// Each `(hook, callback)` pair may be declared once — a duplicate declaration would
/// silently double-deliver events — and hook names must be canonical.
pub fn validate_callback_declarations(declarations: &[CallbackDeclaration]) -> HermesResult<()> {
    let mut seen = BTreeSet::new();
    for declaration in declarations {
        if !is_hook_name(&declaration.hook) {
            return Err(HermesError::Validation(format!(
                "invalid hook name '{}'",
                declaration.hook
            )));
        }
        if declaration.callback_id.is_empty() {
            return Err(HermesError::Validation(
                "a callback declaration needs a callback id".to_owned(),
            ));
        }
        if !seen.insert((declaration.hook.as_str(), declaration.callback_id.as_str())) {
            return Err(HermesError::Conflict(format!(
                "callback '{}' is declared twice for hook '{}'",
                declaration.callback_id, declaration.hook
            )));
        }
    }
    Ok(())
}

// ── Profile-scoped host services ───────────────────────────────────────────────────

/// Placeholder printed instead of a secret value in `Debug` output.
const REDACTED: &str = "<redacted>";

/// One request the host services dispatch to their backend under the serving home
/// scope.
///
/// The `Debug` implementation is redacted for [`ServiceRequest::SecretStore`] (the
/// value never prints) and [`ServiceRequest::FetchCheck`] (the URL is reduced to
/// its scheme and host): a secret value or a token-bearing request URL must never
/// reach a log through a request dump.
#[derive(Clone, PartialEq, Eq)]
pub enum ServiceRequest {
    /// The host release used for plugin compatibility checks.
    PolicyVersion,
    /// Would replacing this dotted setting affect an operator pin?
    PolicyIsManaged {
        /// The dotted configuration key.
        key: String,
    },
    /// The file-policy read verdict for `path`.
    FileReadCheck {
        /// The path to read.
        path: PathBuf,
    },
    /// The file-policy write verdict for `path`.
    FileWriteCheck {
        /// The path to write.
        path: PathBuf,
    },
    /// The outbound-fetch policy verdict for `url`.
    FetchCheck {
        /// The normalized request URL.
        url: String,
    },
    /// Loadable catalog entries matching `query` in this profile.
    CatalogLookup {
        /// The catalog query.
        query: String,
    },
    /// The calling client or messaging platform of `session`.
    SessionLookup {
        /// The session id.
        session: String,
    },
    /// One model fact of this profile.
    ModelFact {
        /// The fact key.
        key: String,
    },
    /// The route an auxiliary task of this profile resolves to.
    AuxiliaryRoute {
        /// The auxiliary task name.
        task: String,
    },
    /// The identity of one hosted task in this profile.
    TaskIdentity {
        /// The task name.
        task: String,
    },
    /// Deliver one event callback to this profile.
    EventCallback {
        /// The event name.
        event: String,
    },
    /// Resolve one speech factory voice in this profile.
    SpeechVoice {
        /// The voice name.
        voice: String,
    },
    /// Read one declared secret value.
    SecretValue {
        /// The declared environment name.
        name: String,
    },
    /// Store one declared secret value.
    SecretStore {
        /// The declared environment name.
        name: String,
        /// The value to store, kept zeroized.
        value: Zeroizing<String>,
    },
}

impl fmt::Debug for ServiceRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PolicyVersion => f.write_str("PolicyVersion"),
            Self::PolicyIsManaged { key } => {
                f.debug_struct("PolicyIsManaged").field("key", key).finish()
            }
            Self::FileReadCheck { path } => {
                f.debug_struct("FileReadCheck").field("path", path).finish()
            }
            Self::FileWriteCheck { path } => f
                .debug_struct("FileWriteCheck")
                .field("path", path)
                .finish(),
            Self::FetchCheck { url } => {
                // A request URL can carry tokens in its query string or user info,
                // so the dump names the scheme and host only.
                let redacted = Url::parse(url).map_or_else(
                    |_| REDACTED.to_owned(),
                    |parsed| match parsed.host_str() {
                        Some(host) if !host.is_empty() => {
                            format!("{}://{host}", parsed.scheme())
                        }
                        _ => format!("{}:{REDACTED}", parsed.scheme()),
                    },
                );
                f.debug_struct("FetchCheck")
                    .field("url", &redacted)
                    .finish()
            }
            Self::CatalogLookup { query } => f
                .debug_struct("CatalogLookup")
                .field("query", query)
                .finish(),
            Self::SessionLookup { session } => f
                .debug_struct("SessionLookup")
                .field("session", session)
                .finish(),
            Self::ModelFact { key } => f.debug_struct("ModelFact").field("key", key).finish(),
            Self::AuxiliaryRoute { task } => f
                .debug_struct("AuxiliaryRoute")
                .field("task", task)
                .finish(),
            Self::TaskIdentity { task } => {
                f.debug_struct("TaskIdentity").field("task", task).finish()
            }
            Self::EventCallback { event } => f
                .debug_struct("EventCallback")
                .field("event", event)
                .finish(),
            Self::SpeechVoice { voice } => {
                f.debug_struct("SpeechVoice").field("voice", voice).finish()
            }
            Self::SecretValue { name } => {
                f.debug_struct("SecretValue").field("name", name).finish()
            }
            Self::SecretStore { name, .. } => f
                .debug_struct("SecretStore")
                .field("name", name)
                .field("value", &REDACTED)
                .finish(),
        }
    }
}

/// The backend's answer to one [`ServiceRequest`].
///
/// The `Debug` implementation is redacted for [`ServiceResponse::Secret`]: a secret
/// value must never reach a log through a response dump.
#[derive(Clone, PartialEq, Eq)]
pub enum ServiceResponse {
    /// A text answer.
    Text(String),
    /// A yes/no answer.
    Flag(bool),
    /// Zero or more lines.
    Lines(Vec<String>),
    /// An optional text answer.
    Optional(Option<String>),
    /// A policy verdict: the refusal reason when blocked.
    Verdict(Result<(), String>),
    /// A stored secret value, kept zeroized; `None` when it is not configured.
    Secret(Option<Zeroizing<String>>),
}

impl fmt::Debug for ServiceResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Text(value) => f.debug_tuple("Text").field(value).finish(),
            Self::Flag(value) => f.debug_tuple("Flag").field(value).finish(),
            Self::Lines(value) => f.debug_tuple("Lines").field(value).finish(),
            Self::Optional(value) => f.debug_tuple("Optional").field(value).finish(),
            Self::Verdict(value) => f.debug_tuple("Verdict").field(value).finish(),
            Self::Secret(value) => f
                .debug_tuple("Secret")
                .field(&value.as_ref().map(|_| REDACTED))
                .finish(),
        }
    }
}

/// Host-side backend the SDK services dispatch to, always under the serving home
/// scope.
///
/// Implementations receive the live owning/serving profile home as their first
/// argument: they never read the calling thread's ambient home, and a moved home
/// never reaches them at all.
pub trait PluginServiceBackend: Send + Sync {
    /// Answer one request for `home`.
    fn serve(&self, home: &Path, request: ServiceRequest) -> ServiceResponse;
}

/// Whether `key` is a dotted configuration key with no empty segment, within the
/// service-input bounds: oversized or control-character keys are refused before
/// they reach a backend lookup or a log line.
fn validate_dotted_key(key: &str) -> HermesResult<()> {
    validate_service_input(key, "key")?;
    if key.is_empty() || key.split('.').any(str::is_empty) {
        return Err(HermesError::Validation(
            "expected a dotted configuration key".to_owned(),
        ));
    }
    Ok(())
}

/// Longest caller-supplied service input (secret names, queries, events, voices).
const MAX_SERVICE_INPUT_BYTES: usize = 256;

/// Whether `value` is a bounded, control-free piece of service input: no NUL, CR or
/// LF can ride into a backend lookup or a log line inside a name.
fn validate_service_input(value: &str, what: &str) -> HermesResult<()> {
    if value.len() > MAX_SERVICE_INPUT_BYTES {
        return Err(HermesError::Validation(format!(
            "{what} exceeds the limit of {MAX_SERVICE_INPUT_BYTES} bytes"
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(HermesError::Validation(format!(
            "{what} must not contain control characters"
        )));
    }
    Ok(())
}

/// Whether `path` is a usable file-policy path: non-empty, free of NUL bytes and
/// free of `..` traversal.
fn validate_policy_path(path: &Path) -> HermesResult<()> {
    if path.as_os_str().is_empty() {
        return Err(HermesError::Validation(
            "a file policy path is required".to_owned(),
        ));
    }
    if path.as_os_str().as_encoded_bytes().contains(&0) {
        return Err(HermesError::Validation(
            "a file policy path must not contain NUL bytes".to_owned(),
        ));
    }
    if path
        .components()
        .any(|component| component == Component::ParentDir)
    {
        return Err(HermesError::Validation(
            "a file policy path must not contain '..'".to_owned(),
        ));
    }
    Ok(())
}

/// Profile-scoped host services of one plugin activation.
///
/// Every lookup — policy checks, file-policy checks, speech factory voices,
/// companion provider scans, catalog, session, routing, HTTP and model fact lookups,
/// task identity, auxiliary model routing and event callbacks — is bound to the live
/// owning/serving profile home. Nothing falls back to the global default home, and a
/// home no name leads to any more refuses requests.
pub struct PluginHostServices {
    source: Arc<dyn ServingHomeSource>,
    backend: Arc<dyn PluginServiceBackend>,
    /// Shared so a grant registry built through
    /// [`PluginOAuthGrantRegistry::with_shared_ownership`] enforces the same
    /// claims this host records.
    secrets: Arc<Mutex<SecretOwnership>>,
}

impl fmt::Debug for PluginHostServices {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PluginHostServices").finish_non_exhaustive()
    }
}

impl PluginHostServices {
    /// Bind services to `source` (the live home) and `backend` (the host operations).
    pub fn new(source: Arc<dyn ServingHomeSource>, backend: Arc<dyn PluginServiceBackend>) -> Self {
        Self {
            source,
            backend,
            secrets: Arc::new(Mutex::new(SecretOwnership::new())),
        }
    }

    /// The shared secret ownership table, for a registry built through
    /// [`PluginOAuthGrantRegistry::with_shared_ownership`]: claims made through
    /// [`Self::claim_secret_env_vars`] then fence grant declarations too.
    pub fn secret_ownership(&self) -> Arc<Mutex<SecretOwnership>> {
        Arc::clone(&self.secrets)
    }

    /// Run `body` with the live serving home; a moved home refuses.
    ///
    /// The plugin-facing refusal is path-free: the plugin never learns a host
    /// filesystem path from it.
    pub fn with_serving_home<T>(
        &self,
        body: impl FnOnce(&Path) -> HermesResult<T>,
    ) -> HermesResult<T> {
        let home = serving_home(self.source.as_ref(), false).map_err(|_| home_moved_refusal())?;
        body(&home)
    }

    /// Run `body` under the callback binding: the caller's context when one waits on
    /// the plugin, otherwise the profile's current name — refused once none leads
    /// there, with the same path-free refusal as [`Self::with_serving_home`].
    pub fn with_callback_home<T>(
        &self,
        caller_bound: bool,
        body: impl FnOnce(&CallbackBinding) -> T,
    ) -> HermesResult<T> {
        let binding = callback_binding(self.source.as_ref(), caller_bound)
            .map_err(|_| home_moved_refusal())?;
        Ok(body(&binding))
    }

    fn request(&self, request: ServiceRequest) -> HermesResult<ServiceResponse> {
        self.with_serving_home(|home| Ok(self.backend.serve(home, request)))
    }

    fn text(&self, request: ServiceRequest, what: &str) -> HermesResult<String> {
        match self.request(request)? {
            ServiceResponse::Text(value) => Ok(value),
            _ => Err(HermesError::Protocol(format!(
                "the host backend returned no {what}"
            ))),
        }
    }

    fn flag(&self, request: ServiceRequest, what: &str) -> HermesResult<bool> {
        match self.request(request)? {
            ServiceResponse::Flag(value) => Ok(value),
            _ => Err(HermesError::Protocol(format!(
                "the host backend returned no {what}"
            ))),
        }
    }

    fn lines(&self, request: ServiceRequest, what: &str) -> HermesResult<Vec<String>> {
        match self.request(request)? {
            ServiceResponse::Lines(value) => Ok(value),
            _ => Err(HermesError::Protocol(format!(
                "the host backend returned no {what}"
            ))),
        }
    }

    fn optional(&self, request: ServiceRequest) -> HermesResult<Option<String>> {
        match self.request(request)? {
            ServiceResponse::Optional(value) => Ok(value),
            _ => Err(HermesError::Protocol(
                "the host backend returned no answer".to_owned(),
            )),
        }
    }

    fn verdict(&self, request: ServiceRequest) -> HermesResult<()> {
        match self.request(request)? {
            ServiceResponse::Verdict(Ok(())) => Ok(()),
            ServiceResponse::Verdict(Err(reason)) => Err(HermesError::Security(reason)),
            _ => Err(HermesError::Protocol(
                "the host backend returned no verdict".to_owned(),
            )),
        }
    }

    /// The host release used for plugin compatibility checks.
    pub fn policy_version(&self) -> HermesResult<String> {
        self.text(ServiceRequest::PolicyVersion, "policy version")
    }

    /// Would replacing this dotted setting affect an operator pin?
    pub fn policy_is_managed(&self, key: &str) -> HermesResult<bool> {
        validate_dotted_key(key)?;
        self.flag(
            ServiceRequest::PolicyIsManaged {
                key: key.to_owned(),
            },
            "policy decision",
        )
    }

    /// The file-policy read verdict for `path` in the serving home.
    ///
    /// Empty paths, NUL bytes and `..` traversal are refused before the policy sees
    /// them.
    pub fn check_read(&self, path: &Path) -> HermesResult<()> {
        validate_policy_path(path)?;
        self.verdict(ServiceRequest::FileReadCheck {
            path: path.to_path_buf(),
        })
    }

    /// The file-policy write verdict for `path` in the serving home.
    ///
    /// Empty paths, NUL bytes and `..` traversal are refused before the policy sees
    /// them.
    pub fn check_write(&self, path: &Path) -> HermesResult<()> {
        validate_policy_path(path)?;
        self.verdict(ServiceRequest::FileWriteCheck {
            path: path.to_path_buf(),
        })
    }

    /// The outbound-fetch policy verdict for `url` in the serving home.
    ///
    /// The URL is validated first: only public `http(s)` requests without embedded
    /// credentials reach the policy. Refusals never echo the raw URL — a request URL
    /// can carry tokens, so errors name the problem, not the URL. A backend refusal
    /// fails closed to the fixed, bounded message `fetch denied by policy`: a backend
    /// reason may quote the requested URL — its query parameters included — or leak
    /// any other secret, so no backend reason text ever reaches the caller.
    pub fn check_fetch(&self, url: &str) -> HermesResult<()> {
        let parsed = SsrfPolicy::validate_url(url, false)?;
        if let Some(Host::Domain(domain)) = parsed.host() {
            let lowercase = domain
                .strip_suffix('.')
                .unwrap_or(domain)
                .to_ascii_lowercase();
            if lowercase == "lan"
                || lowercase == "home.arpa"
                || lowercase.rsplit('.').next() == Some("lan")
                || lowercase.ends_with(".home.arpa")
            {
                return Err(HermesError::Security(
                    "url host is a site-internal name; only public hosts may be fetched".to_owned(),
                ));
            }
        }
        let normalized = parsed.to_string();
        match self.request(ServiceRequest::FetchCheck {
            url: normalized.clone(),
        })? {
            ServiceResponse::Verdict(Ok(())) => Ok(()),
            ServiceResponse::Verdict(Err(_)) => {
                Err(HermesError::Security("fetch denied by policy".to_owned()))
            }
            _ => Err(HermesError::Protocol(
                "the host backend returned no verdict".to_owned(),
            )),
        }
    }

    /// Loadable catalog entries matching `query` in the serving profile.
    pub fn catalog_entries(&self, query: &str) -> HermesResult<Vec<String>> {
        validate_service_input(query, "catalog query")?;
        self.lines(
            ServiceRequest::CatalogLookup {
                query: query.to_owned(),
            },
            "catalog entries",
        )
    }

    /// The calling client or messaging platform of `session` in the serving profile.
    pub fn session_surface(&self, session: &str) -> HermesResult<String> {
        validate_slug(session, "session")?;
        let request = ServiceRequest::SessionLookup {
            session: session.to_owned(),
        };
        self.optional(request)?.ok_or_else(|| {
            HermesError::NotFound(format!(
                "session '{session}' has no surface in this profile"
            ))
        })
    }

    /// One model fact of the serving profile.
    pub fn model_fact(&self, key: &str) -> HermesResult<String> {
        validate_dotted_key(key)?;
        self.text(
            ServiceRequest::ModelFact {
                key: key.to_owned(),
            },
            "model fact",
        )
    }

    /// The route an auxiliary task resolves to in the serving profile.
    pub fn auxiliary_route(&self, task: &str) -> HermesResult<String> {
        validate_slug(task, "auxiliary task")?;
        let request = ServiceRequest::AuxiliaryRoute {
            task: task.to_owned(),
        };
        self.optional(request)?.ok_or_else(|| {
            HermesError::NotFound(format!(
                "auxiliary task '{task}' is not registered in this profile"
            ))
        })
    }

    /// The identity of one hosted task in the serving profile.
    pub fn task_identity(&self, task: &str) -> HermesResult<String> {
        validate_slug(task, "task")?;
        self.text(
            ServiceRequest::TaskIdentity {
                task: task.to_owned(),
            },
            "task identity",
        )
    }

    /// Deliver one event callback to the serving profile; `true` when delivered.
    pub fn emit_event(&self, event: &str) -> HermesResult<bool> {
        if event.trim().is_empty() {
            return Err(HermesError::Validation(
                "an event callback needs a name".to_owned(),
            ));
        }
        validate_service_input(event, "event name")?;
        self.flag(
            ServiceRequest::EventCallback {
                event: event.to_owned(),
            },
            "event delivery",
        )
    }

    /// Resolve one speech factory voice in the serving profile.
    pub fn speech_voice(&self, voice: &str) -> HermesResult<String> {
        if voice.trim().is_empty() {
            return Err(HermesError::Validation(
                "a speech factory needs a voice".to_owned(),
            ));
        }
        validate_service_input(voice, "speech voice")?;
        self.text(
            ServiceRequest::SpeechVoice {
                voice: voice.to_owned(),
            },
            "speech voice",
        )
    }

    /// Apply one companion provider scan under the serving home scope.
    pub fn companion_scan(
        &self,
        registry: &mut CompanionProviderRegistry,
        findings: &[CompanionFinding],
    ) -> HermesResult<CompanionScanReport> {
        self.with_serving_home(|home| Ok(registry.scan(home, findings)))
    }

    /// Lock the secret ownership table, failing closed on poison.
    fn secrets_lock(&self) -> HermesResult<MutexGuard<'_, SecretOwnership>> {
        self.secrets
            .lock()
            .map_err(|_| HermesError::Protocol("the secret ownership table is poisoned".to_owned()))
    }

    /// Claim `names` for `plugin` under `requires_env` / `optional_env`.
    pub fn claim_secret_env_vars(&self, plugin: &str, names: &[String]) -> HermesResult<()> {
        validate_slug(plugin, "plugin")?;
        let mut owners = self.secrets_lock()?;
        owners.claim_plugin(plugin, names)
    }

    /// Release `plugin`'s secret claims (on unload).
    pub fn release_secrets(&self, plugin: &str) -> HermesResult<()> {
        validate_slug(plugin, "plugin")?;
        self.secrets_lock()?.release_plugin(plugin);
        Ok(())
    }

    /// Read one declared secret of `plugin` in the serving profile.
    ///
    /// The ownership lock is held across the backend call, so the claim still holds
    /// when the secret is read — there is no window in which another plugin could
    /// claim the name and have its value served. A missing secret is reported without
    /// the host filesystem path: the plugin has no business knowing it.
    pub fn secret_get(&self, plugin: &str, name: &str) -> HermesResult<Zeroizing<String>> {
        validate_slug(plugin, "plugin")?;
        validate_service_input(name, "secret name")?;
        self.with_serving_home(|home| {
            let owners = self.secrets_lock()?;
            owners.check_read(plugin, name)?;
            match self.backend.serve(
                home,
                ServiceRequest::SecretValue {
                    name: name.to_owned(),
                },
            ) {
                ServiceResponse::Secret(Some(value)) => Ok(value),
                ServiceResponse::Secret(None) => Err(HermesError::NotFound(format!(
                    "secret '{name}' is not configured for plugin '{plugin}'"
                ))),
                _ => Err(HermesError::Protocol(
                    "the host backend returned no secret value".to_owned(),
                )),
            }
        })
    }

    /// Store one declared secret of `plugin` in the serving profile.
    ///
    /// Like [`Self::secret_get`], the ownership lock is held across the backend call,
    /// and the value travels zeroized the whole way.
    pub fn secret_set(
        &self,
        plugin: &str,
        name: &str,
        value: &Zeroizing<String>,
    ) -> HermesResult<()> {
        validate_slug(plugin, "plugin")?;
        validate_service_input(name, "secret name")?;
        self.with_serving_home(|home| {
            let owners = self.secrets_lock()?;
            owners.check_write(plugin, name)?;
            let request = ServiceRequest::SecretStore {
                name: name.to_owned(),
                value: value.clone(),
            };
            match self.backend.serve(home, request) {
                ServiceResponse::Flag(true) => Ok(()),
                ServiceResponse::Flag(false) => Err(HermesError::Security(format!(
                    "the host refused to store '{name}' for plugin '{plugin}'"
                ))),
                _ => Err(HermesError::Protocol(
                    "the host backend returned no store receipt".to_owned(),
                )),
            }
        })
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::similar_names,
    clippy::float_cmp
)]
mod tests {
    use std::fmt::Write as _;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

    use hermes_core::HermesError;
    use serde_yaml_ng::Value;
    use tempfile::tempdir;

    use super::*;

    const HOME_A: &str = "/profiles/alpha";
    const GREPTILE_HOST: &str = "api.greptile.example.invalid";

    // ── Test fakes ─────────────────────────────────────────────────────────────────

    struct MutableHomeSource {
        owner: Mutex<Option<PathBuf>>,
        started: PathBuf,
    }

    impl MutableHomeSource {
        fn new(started: &Path) -> Self {
            Self {
                owner: Mutex::new(Some(started.to_path_buf())),
                started: started.to_path_buf(),
            }
        }

        fn rename(&self, home: &Path) {
            let mut guard = self.owner.lock().unwrap_or_else(PoisonError::into_inner);
            *guard = Some(home.to_path_buf());
        }

        fn move_away(&self) {
            let mut guard = self.owner.lock().unwrap_or_else(PoisonError::into_inner);
            *guard = None;
        }
    }

    impl ServingHomeSource for MutableHomeSource {
        fn owner_home(&self) -> Result<PathBuf, PluginHomeMoved> {
            let guard = self.owner.lock().unwrap_or_else(PoisonError::into_inner);
            guard.clone().ok_or_else(|| PluginHomeMoved {
                home: self.started.clone(),
            })
        }

        fn started_home(&self) -> PathBuf {
            self.started.clone()
        }
    }

    #[derive(Default)]
    struct RecordingBackend {
        calls: Mutex<Vec<(PathBuf, ServiceRequest)>>,
    }

    impl RecordingBackend {
        fn lock(&self) -> MutexGuard<'_, Vec<(PathBuf, ServiceRequest)>> {
            self.calls.lock().unwrap_or_else(PoisonError::into_inner)
        }

        fn recorded_homes(&self) -> Vec<PathBuf> {
            self.lock().iter().map(|(home, _)| home.clone()).collect()
        }

        fn recorded_requests(&self) -> Vec<ServiceRequest> {
            self.lock()
                .iter()
                .map(|(_, request)| request.clone())
                .collect()
        }
    }

    impl PluginServiceBackend for RecordingBackend {
        fn serve(&self, home: &Path, request: ServiceRequest) -> ServiceResponse {
            self.lock().push((home.to_path_buf(), request.clone()));
            match request {
                ServiceRequest::PolicyVersion => ServiceResponse::Text("1.2.3".to_owned()),
                ServiceRequest::PolicyIsManaged { key } => {
                    ServiceResponse::Flag(key == "terminal.backend")
                }
                ServiceRequest::FileReadCheck { .. } | ServiceRequest::FileWriteCheck { .. } => {
                    ServiceResponse::Verdict(Ok(()))
                }
                ServiceRequest::FetchCheck { url } => {
                    ServiceResponse::Verdict(if url.contains("blocked") {
                        Err("blocked by policy".to_owned())
                    } else {
                        Ok(())
                    })
                }
                ServiceRequest::CatalogLookup { .. } => {
                    ServiceResponse::Lines(vec!["skill-a".to_owned()])
                }
                ServiceRequest::SessionLookup { session } => {
                    ServiceResponse::Optional((session == "s1").then(|| "terminal".to_owned()))
                }
                ServiceRequest::ModelFact { key } => ServiceResponse::Text(format!("fact:{key}")),
                ServiceRequest::AuxiliaryRoute { task } => {
                    ServiceResponse::Optional((task == "summary").then(|| "aux-model".to_owned()))
                }
                ServiceRequest::TaskIdentity { task } => {
                    ServiceResponse::Text(format!("task:{task}"))
                }
                ServiceRequest::EventCallback { .. } | ServiceRequest::SecretStore { .. } => {
                    ServiceResponse::Flag(true)
                }
                ServiceRequest::SpeechVoice { voice } => {
                    ServiceResponse::Text(format!("voice:{voice}"))
                }
                ServiceRequest::SecretValue { name } => ServiceResponse::Secret(
                    (name == "ALPHA_TOKEN").then(|| Zeroizing::new("alpha-value".to_owned())),
                ),
            }
        }
    }

    /// A backend whose fetch policy refuses by quoting the requested URL.
    struct UrlEchoingBackend;

    impl PluginServiceBackend for UrlEchoingBackend {
        fn serve(&self, _home: &Path, request: ServiceRequest) -> ServiceResponse {
            match request {
                ServiceRequest::FetchCheck { url } => {
                    ServiceResponse::Verdict(Err(format!("policy refused fetch of {url}")))
                }
                _ => ServiceResponse::Verdict(Ok(())),
            }
        }
    }

    /// A backend whose fetch refusal leaks a query secret without quoting any URL.
    struct SecretLeakingBackend;

    impl PluginServiceBackend for SecretLeakingBackend {
        fn serve(&self, _home: &Path, request: ServiceRequest) -> ServiceResponse {
            match request {
                ServiceRequest::FetchCheck { .. } => {
                    ServiceResponse::Verdict(Err("denied token=SECRET".to_owned()))
                }
                _ => ServiceResponse::Verdict(Ok(())),
            }
        }
    }

    fn text_arg(name: &str) -> PluginCliArgSpec {
        PluginCliArgSpec::new(
            name,
            "",
            false,
            PluginCliArgKind::Text,
            Vec::new(),
            None,
            false,
            false,
            false,
        )
        .unwrap()
    }

    fn negatable_flag(name: &str) -> PluginCliArgSpec {
        PluginCliArgSpec::new(
            name,
            "",
            true,
            PluginCliArgKind::Text,
            Vec::new(),
            None,
            false,
            false,
            true,
        )
        .unwrap()
    }

    fn oauth_manifest() -> Value {
        serde_yaml_ng::from_str(
            r"oauth:
  - id: greptile
    authorize_url: https://auth.greptile.example.invalid/authorize
    token_url: https://auth.greptile.example.invalid/token
    scopes: [read-repositories]
    client_id_env: GREPTILE_CLIENT_ID
    hosts: [api.greptile.example.invalid]
",
        )
        .unwrap()
    }

    fn declare_greptile(registry: &mut PluginOAuthGrantRegistry, home: &Path) {
        let (clients, problems) = parse_oauth_clients(&oauth_manifest());
        assert!(problems.is_empty(), "unexpected problems: {problems:?}");
        let client = clients.into_iter().next().unwrap();
        registry.declare(home, "greptile", client).unwrap();
    }

    fn owned(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    // ── Typed CLI declarations ─────────────────────────────────────────────────────

    #[test]
    fn cli_arg_specs_accept_valid_declarations() {
        let positional = PluginCliArgSpec::new(
            "target",
            "deployment target",
            false,
            PluginCliArgKind::Text,
            Vec::new(),
            None,
            true,
            false,
            false,
        )
        .unwrap();
        assert_eq!(positional.name, "target");
        assert!(positional.optional);
        assert!(!positional.flag);

        let option = PluginCliArgSpec::new(
            "--log-level",
            "log level",
            false,
            PluginCliArgKind::Text,
            vec![PluginCliScalar::Text("debug".to_owned())],
            Some(PluginCliScalar::Text("info".to_owned())),
            false,
            true,
            false,
        )
        .unwrap();
        assert_eq!(option.kind, PluginCliArgKind::Text);
        assert!(option.repeat);

        let flag = negatable_flag("--dry-run");
        assert_eq!(flag.negated_form().as_deref(), Some("--no-dry-run"));
    }

    #[test]
    fn negated_form_requires_a_negatable_flag() {
        // A plain flag has no --no- form, however it is spelled.
        let plain_flag = PluginCliArgSpec::new(
            "--verbose",
            "",
            true,
            PluginCliArgKind::Text,
            Vec::new(),
            None,
            false,
            false,
            false,
        )
        .unwrap();
        assert_eq!(plain_flag.negated_form(), None);

        // A non-flag argument never has one either, even when negatable is set.
        let positional = PluginCliArgSpec::new(
            "target",
            "",
            false,
            PluginCliArgKind::Text,
            Vec::new(),
            None,
            true,
            false,
            true,
        )
        .unwrap();
        assert_eq!(positional.negated_form(), None);

        assert_eq!(
            negatable_flag("--dry-run").negated_form().as_deref(),
            Some("--no-dry-run")
        );
    }

    #[test]
    fn cli_arg_specs_reject_invalid_names() {
        for name in ["", "-x", "--", "--_hidden", "--func", "--9lives", "--a b"] {
            let refusal = PluginCliArgSpec::new(
                name,
                "",
                false,
                PluginCliArgKind::Text,
                Vec::new(),
                None,
                false,
                false,
                false,
            );
            assert!(refusal.is_err(), "expected {name:?} to be refused");
        }
        // Reserved binding names are refused even with the -- prefix.
        for name in ["--command", "--help"] {
            assert!(
                PluginCliArgSpec::new(
                    name,
                    "",
                    false,
                    PluginCliArgKind::Text,
                    Vec::new(),
                    None,
                    false,
                    false,
                    false
                )
                .is_err()
            );
        }
    }

    #[test]
    fn cli_arg_specs_reject_flags_with_values() {
        let with_choices = PluginCliArgSpec::new(
            "--verbose",
            "",
            true,
            PluginCliArgKind::Text,
            vec![PluginCliScalar::Text("yes".to_owned())],
            None,
            false,
            false,
            false,
        );
        assert!(with_choices.is_err());

        let typed = PluginCliArgSpec::new(
            "--count",
            "",
            true,
            PluginCliArgKind::Integer,
            Vec::new(),
            None,
            false,
            false,
            false,
        );
        assert!(typed.is_err());

        let unflagged = PluginCliArgSpec::new(
            "verbose",
            "",
            true,
            PluginCliArgKind::Text,
            Vec::new(),
            None,
            false,
            false,
            false,
        );
        assert!(unflagged.is_err());
    }

    #[test]
    fn cli_arg_specs_reject_kind_mismatched_defaults_and_choices() {
        let default_mismatch = PluginCliArgSpec::new(
            "--retries",
            "",
            false,
            PluginCliArgKind::Integer,
            Vec::new(),
            Some(PluginCliScalar::Text("3".to_owned())),
            false,
            false,
            false,
        );
        assert!(default_mismatch.is_err());

        let choices_mismatch = PluginCliArgSpec::new(
            "--retries",
            "",
            false,
            PluginCliArgKind::Integer,
            vec![
                PluginCliScalar::Integer(1),
                PluginCliScalar::Text("2".to_owned()),
            ],
            None,
            false,
            false,
            false,
        );
        assert!(choices_mismatch.is_err());

        let matched = PluginCliArgSpec::new(
            "--retries",
            "",
            false,
            PluginCliArgKind::Integer,
            vec![PluginCliScalar::Integer(1)],
            Some(PluginCliScalar::Integer(3)),
            false,
            false,
            false,
        );
        assert!(matched.is_ok());
    }

    #[test]
    fn cli_arg_specs_reject_misplaced_optional_and_repeat() {
        let optional_option = PluginCliArgSpec::new(
            "--limit",
            "",
            false,
            PluginCliArgKind::Text,
            Vec::new(),
            None,
            true,
            false,
            false,
        );
        assert!(optional_option.is_err());

        let repeated_positional = PluginCliArgSpec::new(
            "limit",
            "",
            false,
            PluginCliArgKind::Text,
            Vec::new(),
            None,
            false,
            true,
            false,
        );
        assert!(repeated_positional.is_err());
    }

    #[test]
    fn cli_actions_reject_duplicate_bindings_and_negations() {
        let duplicate = PluginCliAction::new(
            "backup",
            &["list"],
            "list backups",
            vec![text_arg("--out"), text_arg("--out")],
            "hermes.backup",
        );
        assert!(duplicate.is_err());

        // Declaring the --no- form of a negatable flag again is refused.
        let negated_twice = PluginCliAction::new(
            "backup",
            &["run"],
            "run a backup",
            vec![negatable_flag("--force"), negatable_flag("--no-force")],
            "hermes.backup",
        );
        assert!(negated_twice.is_err());

        let action = PluginCliAction::new(
            "backup",
            &["list", "staged"],
            "list staged backups",
            vec![text_arg("--out")],
            "hermes.backup",
        )
        .unwrap();
        assert_eq!(action.invocation(), "backup list staged");
    }

    #[test]
    fn cli_actions_validate_commands_paths_and_exits() {
        assert!(
            PluginCliAction::new("Backup", &[], "", Vec::new(), "hermes.backup").is_err(),
            "commands must be slugs"
        );
        assert!(
            PluginCliAction::new("backup", &["bad segment"], "", Vec::new(), "hermes.backup")
                .is_err()
        );
        assert!(
            PluginCliAction::new("backup", &[], "", Vec::new(), " ").is_err(),
            "a handler key is required"
        );

        let exit = PluginCliExit::new("done", 3);
        assert_eq!(exit.status, 3);
        assert_ne!(exit.text, "");
        assert_eq!(PluginCliExit::ok("fine").status, 0);
    }

    #[test]
    fn missing_key_remediation_points_at_the_calling_profile() {
        let home = Path::new("/profiles/work");
        let message = missing_secret_remediation(home, "invoicer", "INVOICE_API_KEY");
        assert!(message.contains("INVOICE_API_KEY"));
        assert!(message.contains("/profiles/work/.env"));
        assert!(message.contains("invoicer"));
        assert_eq!(secret_location(home), "/profiles/work/.env");
        assert_eq!(config_location(home), "/profiles/work/config.yaml");

        let config_message = missing_config_remediation(home, "terminal.backend");
        assert!(config_message.contains("/profiles/work/config.yaml"));
        assert!(config_message.contains("terminal.backend"));
    }

    // ── Serving homes ──────────────────────────────────────────────────────────────

    #[test]
    fn serving_home_tracks_the_live_owner_and_refuses_a_moved_home() {
        let source = MutableHomeSource::new(Path::new(HOME_A));
        assert_eq!(serving_home(&source, false).unwrap(), PathBuf::from(HOME_A));

        source.rename(Path::new("/profiles/beta"));
        assert_eq!(
            serving_home(&source, false).unwrap(),
            PathBuf::from("/profiles/beta")
        );

        source.move_away();
        let moved = serving_home(&source, false).unwrap_err();
        assert_eq!(moved.home, PathBuf::from(HOME_A));
        assert!(moved.to_error().to_string().contains("no name any more"));
        // Only a retiring cleanup falls back to the started home.
        assert_eq!(serving_home(&source, true).unwrap(), PathBuf::from(HOME_A));
    }

    #[test]
    fn callback_binding_prefers_the_caller_and_refuses_a_moved_plugin_thread() {
        let source = MutableHomeSource::new(Path::new(HOME_A));
        assert_eq!(
            callback_binding(&source, true).unwrap(),
            CallbackBinding::CallerBound
        );
        assert_eq!(
            callback_binding(&source, false).unwrap(),
            CallbackBinding::Home(PathBuf::from(HOME_A))
        );

        source.rename(Path::new("/profiles/beta"));
        assert_eq!(
            callback_binding(&source, false).unwrap(),
            CallbackBinding::Home(PathBuf::from("/profiles/beta"))
        );

        source.move_away();
        assert!(callback_binding(&source, false).is_err());
        assert_eq!(
            callback_binding(&source, true).unwrap(),
            CallbackBinding::CallerBound
        );
    }

    #[test]
    fn fixed_home_source_reports_its_owner_and_its_move() {
        let fixed = FixedHomeSource::new("/profiles/solo");
        assert_eq!(
            serving_home(&fixed, false).unwrap(),
            PathBuf::from("/profiles/solo")
        );
        assert_eq!(
            serving_home(&fixed, true).unwrap(),
            PathBuf::from("/profiles/solo")
        );

        let moved = FixedHomeSource::moved("/profiles/solo");
        assert!(serving_home(&moved, false).is_err());
        assert_eq!(
            serving_home(&moved, true).unwrap(),
            PathBuf::from("/profiles/solo")
        );
    }

    // ── Profile-scoped host services ───────────────────────────────────────────────

    #[test]
    fn host_services_bind_every_lookup_to_the_live_home() {
        let source = Arc::new(MutableHomeSource::new(Path::new("/profiles/one")));
        let backend = Arc::new(RecordingBackend::default());
        let services = PluginHostServices::new(source.clone(), backend.clone());

        assert_eq!(services.policy_version().unwrap(), "1.2.3");
        assert!(services.policy_is_managed("terminal.backend").unwrap());
        assert!(!services.policy_is_managed("display.language").unwrap());
        services.check_read(Path::new("/data/report.csv")).unwrap();
        services.check_write(Path::new("/data/out.csv")).unwrap();
        services
            .check_fetch("https://api.example.invalid/v1")
            .unwrap();
        assert_eq!(services.catalog_entries("skill").unwrap(), vec!["skill-a"]);
        assert_eq!(services.session_surface("s1").unwrap(), "terminal");
        assert_eq!(
            services.model_fact("context-window").unwrap(),
            "fact:context-window"
        );
        assert_eq!(services.auxiliary_route("summary").unwrap(), "aux-model");
        assert_eq!(services.task_identity("nightly").unwrap(), "task:nightly");
        assert!(services.emit_event("session.started").unwrap());
        assert_eq!(services.speech_voice("narrator").unwrap(), "voice:narrator");

        for home in backend.recorded_homes() {
            assert_eq!(home, PathBuf::from("/profiles/one"));
        }

        // A renamed profile keeps being served under its current name — never the
        // home the host started under.
        source.rename(Path::new("/profiles/two"));
        assert_eq!(
            services.model_fact("context-window").unwrap(),
            "fact:context-window"
        );
        assert_eq!(
            backend.recorded_homes().last().unwrap(),
            &PathBuf::from("/profiles/two")
        );
    }

    #[test]
    fn host_services_refuse_requests_after_the_home_moved() {
        let source = Arc::new(MutableHomeSource::new(Path::new("/profiles/one")));
        let backend = Arc::new(RecordingBackend::default());
        let services = PluginHostServices::new(source.clone(), backend.clone());
        let calls_before = backend.recorded_requests().len();

        source.move_away();
        let refused = services.policy_version().unwrap_err();
        // The plugin-facing refusal is path-free: no host filesystem path leaks.
        let text = refused.to_string();
        assert!(text.contains("plugin profile home moved"));
        assert!(text.contains("reload required"));
        assert!(!text.contains("/profiles/one"));
        assert!(services.model_fact("context-window").is_err());
        assert!(services.check_read(Path::new("/data/report.csv")).is_err());
        assert!(services.secret_get("invoicer", "INVOICE_API_KEY").is_err());
        assert_eq!(backend.recorded_requests().len(), calls_before);

        // Callbacks from the plugin's own thread are refused like any other request,
        // with the same path-free message.
        let callback_refused = services
            .with_callback_home(false, |binding| matches!(binding, CallbackBinding::Home(_)))
            .unwrap_err();
        let callback_text = callback_refused.to_string();
        assert!(callback_text.contains("plugin profile home moved"));
        assert!(!callback_text.contains("/profiles/one"));
        // The host-side error keeps the home for logging.
        let host_side = serving_home(source.as_ref(), false).unwrap_err();
        assert!(host_side.to_error().to_string().contains("/profiles/one"));
        assert_eq!(
            services
                .with_callback_home(true, std::clone::Clone::clone)
                .unwrap(),
            CallbackBinding::CallerBound
        );
    }

    #[test]
    fn host_services_validate_keys_urls_and_tasks() {
        let source = Arc::new(FixedHomeSource::new("/profiles/one"));
        let backend = Arc::new(RecordingBackend::default());
        let services = PluginHostServices::new(source, backend.clone());

        assert!(services.policy_is_managed("").is_err());
        assert!(services.policy_is_managed("terminal.").is_err());
        assert!(services.check_fetch("not a url").is_err());
        assert!(services.check_fetch("ftp://files.example.invalid").is_err());
        assert!(services.auxiliary_route("Unknown Task").is_err());
        assert!(services.auxiliary_route("missing").is_err());
        assert!(services.session_surface("s2").is_err());
        assert!(services.emit_event("").is_err());

        let blocked = services
            .check_fetch("https://blocked.example.invalid/x")
            .unwrap_err();
        assert!(blocked.to_string().contains("fetch denied by policy"));
        assert!(backend.recorded_requests().iter().any(|request| matches!(
            request,
            ServiceRequest::FetchCheck { url }
                if url.contains("blocked.example.invalid")
        )));
    }

    #[test]
    fn dotted_keys_are_bounded_and_control_free() {
        let source = Arc::new(FixedHomeSource::new("/profiles/one"));
        let backend = Arc::new(RecordingBackend::default());
        let services = PluginHostServices::new(source, backend);

        // Oversized keys are refused before any backend lookup.
        let oversized = "a".repeat(MAX_SERVICE_INPUT_BYTES + 1);
        assert!(services.policy_is_managed(&oversized).is_err());
        assert!(services.model_fact(&oversized).is_err());
        // Control characters never ride into a backend lookup or a log line.
        assert!(services.policy_is_managed("term\ninal.backend").is_err());
        assert!(services.model_fact("term\0inal.backend").is_err());
        // Ordinary keys still reach the backend.
        assert!(services.policy_is_managed("terminal.backend").unwrap());
    }

    #[test]
    fn check_fetch_refuses_local_targets_without_echoing_urls() {
        let source = Arc::new(FixedHomeSource::new("/profiles/one"));
        let backend = Arc::new(RecordingBackend::default());
        let services = PluginHostServices::new(source, backend);

        for url in [
            "http://127.0.0.1/x",
            "http://10.0.0.9/x",
            "http://192.168.1.4/x",
            "http://100.64.0.1/x",
            "http://[::1]/x",
            "http://[fe80::1]/x",
            "http://[fc00::1]/x",
            "http://localhost/x",
            "http://service.local/x",
            "https://service.internal/x",
            "https://service.lan/x",
            "https://service.home.arpa/x",
            "https://user:secret@example.invalid/x",
            "https://[fe80::1%25eth0]/x",
        ] {
            let refusal = services.check_fetch(url).unwrap_err();
            let text = refusal.to_string();
            assert!(
                !text.contains(url),
                "the refusal for {url:?} must not echo the raw url: {text}"
            );
            assert!(
                !text.contains("secret"),
                "the refusal for {url:?} must not echo credentials: {text}"
            );
        }

        // A public https URL passes the guard and reaches the policy.
        services
            .check_fetch("https://api.example.invalid/v1")
            .unwrap();
    }

    #[test]
    fn check_fetch_never_echoes_backend_url_refusals() {
        let source = Arc::new(FixedHomeSource::new("/profiles/one"));
        let services = PluginHostServices::new(source.clone(), Arc::new(UrlEchoingBackend));

        // The backend refusal quotes the full normalized URL; the plugin-facing
        // error must not carry it, its query string or any URL at all.
        let refusal = services
            .check_fetch("https://api.example.invalid/v1?token=SECRET")
            .unwrap_err();
        let text = refusal.to_string();
        assert!(!text.contains("api.example.invalid"));
        assert!(!text.contains("SECRET"));
        assert!(!text.contains("://"));
        assert!(!text.contains('?'));
        assert!(text.contains("fetch denied by policy"));

        // A backend refusal that leaks a query secret without quoting any URL
        // must also fail closed: no backend reason text reaches the caller.
        let services = PluginHostServices::new(source, Arc::new(SecretLeakingBackend));
        let refusal = services
            .check_fetch("https://api.example.invalid/x?token=SECRET")
            .unwrap_err();
        let text = refusal.to_string();
        assert!(text.contains("fetch denied by policy"));
        assert!(!text.contains("SECRET"));
        assert!(!text.contains("token="));
    }

    #[test]
    fn fetch_check_debug_never_shows_query_or_userinfo() {
        let request = ServiceRequest::FetchCheck {
            url: "https://user:SECRET@example.invalid/v1?token=TOK#frag".to_owned(),
        };
        let dumped = format!("{request:?}");
        assert!(dumped.contains("FetchCheck"));
        assert!(dumped.contains("https://example.invalid"));
        assert!(!dumped.contains("SECRET"));
        assert!(!dumped.contains("TOK"));
        assert!(!dumped.contains('?'));
        assert!(!dumped.contains('@'));
        assert!(!dumped.contains('#'));

        // An unparseable URL redacts to the placeholder instead of echoing.
        let broken = ServiceRequest::FetchCheck {
            url: "not a url ?token=SECRET".to_owned(),
        };
        let dumped = format!("{broken:?}");
        assert!(dumped.contains(REDACTED));
        assert!(!dumped.contains("SECRET"));
    }

    #[test]
    fn file_policy_checks_reject_empty_nul_and_traversal_paths() {
        let source = Arc::new(FixedHomeSource::new("/profiles/one"));
        let backend = Arc::new(RecordingBackend::default());
        let services = PluginHostServices::new(source, backend);

        for path in [
            Path::new(""),
            Path::new("a\0b"),
            Path::new("data/../secret"),
            Path::new("../outside"),
            Path::new("data/../../etc/passwd"),
        ] {
            assert!(
                services.check_read(path).is_err(),
                "check_read({path:?}) must be refused"
            );
            assert!(
                services.check_write(path).is_err(),
                "check_write({path:?}) must be refused"
            );
        }

        // Ordinary relative paths still reach the policy.
        services.check_read(Path::new("data/report.csv")).unwrap();
        services.check_write(Path::new("data/out.csv")).unwrap();
    }

    #[test]
    fn companion_scans_run_under_the_serving_home() {
        let source = Arc::new(MutableHomeSource::new(Path::new("/profiles/one")));
        let backend = Arc::new(RecordingBackend::default());
        let services = PluginHostServices::new(source.clone(), backend);
        let mut registry = CompanionProviderRegistry::new();
        let findings = vec![CompanionFinding {
            label: "voice".to_owned(),
            dir: PathBuf::from("/profiles/one/plugins/voice"),
            outcome: CompanionOutcome::Registered,
        }];

        let report = services.companion_scan(&mut registry, &findings).unwrap();
        assert_eq!(report.live, vec![base_module_name("voice")]);

        source.rename(Path::new("/profiles/two"));
        let report = services.companion_scan(&mut registry, &findings).unwrap();
        assert_eq!(report.live, vec![base_module_name("voice")]);
        // Each home keeps its own layer; the renamed home never wrote into the old one.
        assert!(
            registry
                .serving_dir(Path::new("/profiles/one"), &base_module_name("voice"))
                .is_some()
        );
        assert!(
            registry
                .serving_dir(Path::new("/profiles/two"), &base_module_name("voice"))
                .is_some()
        );
    }

    // ── Secret ownership ───────────────────────────────────────────────────────────

    #[test]
    fn secret_ownership_is_first_come_and_refuses_foreign_claims() {
        let mut ownership = SecretOwnership::new();
        ownership.claim_core(&["HERMES_API_KEY", "PATH"]).unwrap();

        let hermes_owned = vec!["HERMES_API_KEY".to_owned()];
        assert!(ownership.claim_plugin("invoicer", &hermes_owned).is_err());

        let reserved = vec!["PATH".to_owned()];
        assert!(ownership.claim_plugin("invoicer", &reserved).is_err());

        let claimed = vec!["INVOICE_API_KEY".to_owned()];
        ownership.claim_plugin("invoicer", &claimed).unwrap();
        assert!(ownership.claim_plugin("auditor", &claimed).is_err());
        // Re-claiming your own names is idempotent.
        ownership.claim_plugin("invoicer", &claimed).unwrap();

        assert_eq!(
            ownership.owner("INVOICE_API_KEY"),
            Some(&SecretOwner::Plugin("invoicer".to_owned()))
        );
        ownership.release_plugin("invoicer");
        assert_eq!(ownership.owner("INVOICE_API_KEY"), None);
    }

    #[test]
    fn secret_read_and_write_are_refused_for_other_owners() {
        let mut ownership = SecretOwnership::new();
        ownership.claim_core(&["HERMES_API_KEY"]).unwrap();
        let claimed = vec!["INVOICE_API_KEY".to_owned()];
        ownership.claim_plugin("invoicer", &claimed).unwrap();

        ownership.check_read("invoicer", "INVOICE_API_KEY").unwrap();
        ownership
            .check_write("invoicer", "INVOICE_API_KEY")
            .unwrap();
        assert!(ownership.check_read("auditor", "INVOICE_API_KEY").is_err());
        assert!(ownership.check_write("auditor", "INVOICE_API_KEY").is_err());
        assert!(ownership.check_read("invoicer", "HERMES_API_KEY").is_err());
        assert!(ownership.check_read("invoicer", "UNDECLARED_KEY").is_err());

        // Malformed names are refused at claim time.
        let malformed = vec!["invoice-key".to_owned()];
        assert!(ownership.claim_plugin("invoicer", &malformed).is_err());
    }

    #[test]
    fn secret_claims_reject_loader_proxy_and_host_env_names() {
        let mut ownership = SecretOwnership::new();
        for name in [
            "LD_PRELOAD",
            "LD_LIBRARY_PATH",
            "DYLD_INSERT_LIBRARIES",
            "PYTHONPATH",
            "PYTHONHOME",
            "XDG_CONFIG_HOME",
            "HERMES_HOME",
            "HTTPS_PROXY",
            "HTTP_PROXY",
            "NODE_OPTIONS",
            "SSL_CERT_FILE",
            "CURL_CA_BUNDLE",
            "SSH_AUTH_SOCK",
            "GIT_EXEC_PATH",
            "RUSTC_WRAPPER",
            "CARGO_HOME",
            "RUSTUP_HOME",
        ] {
            let claimed = vec![name.to_owned()];
            assert!(
                ownership.claim_plugin("invoicer", &claimed).is_err(),
                "{name} must stay reserved for the host"
            );
        }

        // Ordinary plugin names stay allowed.
        let claimed = vec!["MY_PLUGIN_TOKEN".to_owned()];
        ownership.claim_plugin("invoicer", &claimed).unwrap();
        assert_eq!(
            ownership.owner("MY_PLUGIN_TOKEN"),
            Some(&SecretOwner::Plugin("invoicer".to_owned()))
        );
        // A reserved-prefix family member no exact name covers is refused too.
        let prefixed = vec!["LD_MADE_UP".to_owned()];
        assert!(ownership.claim_plugin("invoicer", &prefixed).is_err());
    }

    #[test]
    fn claim_plugin_is_atomic_on_late_failures() {
        let mut ownership = SecretOwnership::new();
        ownership.claim_core(&["CORE_TOKEN"]).unwrap();

        // A malformed later entry leaves no earlier name claimed.
        let malformed = vec!["GOOD_TOKEN".to_owned(), "bad-name".to_owned()];
        assert!(ownership.claim_plugin("invoicer", &malformed).is_err());
        assert_eq!(ownership.owner("GOOD_TOKEN"), None);

        // A stolen later entry leaves no earlier name claimed either.
        let stolen = vec!["GOOD_TOKEN".to_owned(), "CORE_TOKEN".to_owned()];
        assert!(ownership.claim_plugin("invoicer", &stolen).is_err());
        assert_eq!(ownership.owner("GOOD_TOKEN"), None);

        // A reserved later entry leaves no earlier name claimed.
        let reserved = vec!["GOOD_TOKEN".to_owned(), "LD_PRELOAD".to_owned()];
        assert!(ownership.claim_plugin("invoicer", &reserved).is_err());
        assert_eq!(ownership.owner("GOOD_TOKEN"), None);

        // The all-valid claim then succeeds in full.
        let claimed = vec!["GOOD_TOKEN".to_owned(), "BEST_TOKEN".to_owned()];
        ownership.claim_plugin("invoicer", &claimed).unwrap();
        assert_eq!(
            ownership.owner("GOOD_TOKEN"),
            Some(&SecretOwner::Plugin("invoicer".to_owned()))
        );
        assert_eq!(
            ownership.owner("BEST_TOKEN"),
            Some(&SecretOwner::Plugin("invoicer".to_owned()))
        );
    }

    #[test]
    fn secret_service_scopes_reads_and_hides_the_profile_path() {
        let source = Arc::new(FixedHomeSource::new("/profiles/work"));
        let backend = Arc::new(RecordingBackend::default());
        let services = PluginHostServices::new(source, backend.clone());

        let declared = vec!["ALPHA_TOKEN".to_owned(), "BETA_TOKEN".to_owned()];
        services.claim_secret_env_vars("alpha", &declared).unwrap();

        let token = services.secret_get("alpha", "ALPHA_TOKEN").unwrap();
        assert_eq!(&*token, "alpha-value");

        let refusal = services.secret_get("beta", "ALPHA_TOKEN").unwrap_err();
        assert!(refusal.to_string().contains("owned by plugin 'alpha'"));
        assert!(
            services
                .secret_set("beta", "ALPHA_TOKEN", &Zeroizing::new("x".to_owned()))
                .is_err()
        );

        // A declared name the profile never set is reported without the host
        // filesystem path: the plugin has no business knowing it.
        let missing = services.secret_get("alpha", "BETA_TOKEN").unwrap_err();
        let missing_text = missing.to_string();
        assert!(missing_text.contains("BETA_TOKEN"));
        assert!(missing_text.contains("plugin 'alpha'"));
        assert!(!missing_text.contains("/profiles/work"));
        assert!(!missing_text.contains(".env"));

        // Storing through the owning plugin reaches the backend, value zeroized.
        services
            .secret_set(
                "alpha",
                "ALPHA_TOKEN",
                &Zeroizing::new("rotated".to_owned()),
            )
            .unwrap();
        assert!(backend.recorded_requests().iter().any(|request| matches!(
            request,
            ServiceRequest::SecretStore { name, value }
                if name == "ALPHA_TOKEN" && &**value == "rotated"
        )));
        // The request dump never carries the secret value.
        let dumped = format!(
            "{:?}",
            ServiceRequest::SecretStore {
                name: "ALPHA_TOKEN".to_owned(),
                value: Zeroizing::new("rotated".to_owned()),
            }
        );
        assert!(dumped.contains("ALPHA_TOKEN"));
        assert!(!dumped.contains("rotated"));
    }

    #[test]
    fn shared_secret_ownership_fences_oauth_declarations() {
        let source = Arc::new(FixedHomeSource::new("/profiles/work"));
        let backend = Arc::new(RecordingBackend::default());
        let services = PluginHostServices::new(source, backend);
        services
            .claim_secret_env_vars("alpha", &owned(&["ALPHA_TOKEN"]))
            .unwrap();

        // The registry shares the host services' ownership table.
        let mut registry =
            PluginOAuthGrantRegistry::with_shared_ownership(services.secret_ownership());
        registry.claim_core_env(&["CORE_TOKEN"]).unwrap();

        let client_for = |id: &str, id_env: &str| OAuthClientSpec {
            id: id.to_owned(),
            authorize_url: "https://auth.example.invalid/authorize".to_owned(),
            token_url: "https://auth.example.invalid/token".to_owned(),
            scopes: vec!["read".to_owned()],
            client_id_env: id_env.to_owned(),
            hosts: vec!["api.example.invalid".to_owned()],
            client_secret_env: None,
            fingerprint: "ff".to_owned(),
        };

        // Plugin beta cannot declare plugin alpha's claimed env name...
        let refusal = registry
            .declare(
                Path::new(HOME_A),
                "beta",
                client_for("thief", "ALPHA_TOKEN"),
            )
            .unwrap_err();
        assert!(refusal.to_string().contains("owned by plugin 'alpha'"));
        // ...nor the core host's claimed name.
        assert!(
            registry
                .declare(Path::new(HOME_A), "beta", client_for("thief", "CORE_TOKEN"))
                .is_err()
        );

        // The owning plugin still declares and re-declares its own name.
        registry
            .declare(
                Path::new(HOME_A),
                "alpha",
                client_for("alpha-oauth", "ALPHA_TOKEN"),
            )
            .unwrap();

        // A standalone registry keeps its own isolated table, as before.
        let mut standalone = PluginOAuthGrantRegistry::new();
        standalone
            .declare(
                Path::new(HOME_A),
                "beta",
                client_for("beta-oauth", "ALPHA_TOKEN"),
            )
            .unwrap();
    }

    // ── Host-managed OAuth grants ──────────────────────────────────────────────────

    #[test]
    fn oauth_manifest_parsing_validates_entries() {
        let (clients, problems) = parse_oauth_clients(&oauth_manifest());
        assert!(problems.is_empty(), "unexpected problems: {problems:?}");
        assert_eq!(clients.len(), 1);
        assert_eq!(clients[0].id, "greptile");
        assert_eq!(clients[0].hosts, vec![GREPTILE_HOST]);
        assert_ne!(clients[0].fingerprint, "");

        let broken = serde_yaml_ng::from_str::<Value>(
            r"oauth:
  - id: Bad_Id
    authorize_url: http://insecure.example.invalid
    token_url: https://tokens.example.invalid
    scopes: []
    client_id_env: lowercase-id
    hosts: [https://not-a-host]
",
        )
        .unwrap();
        let (clients, problems) = parse_oauth_clients(&broken);
        assert_eq!(clients.len(), 0);
        assert!(
            problems
                .iter()
                .any(|problem| problem.contains("oauth[0].id"))
        );
        assert!(
            problems
                .iter()
                .any(|problem| problem.contains("authorize_url"))
        );
        assert!(problems.iter().any(|problem| problem.contains("scopes")));
        assert!(
            problems
                .iter()
                .any(|problem| problem.contains("client_id_env"))
        );
        assert!(problems.iter().any(|problem| problem.contains("hosts")));

        let duplicate = serde_yaml_ng::from_str::<Value>(
            r"oauth:
  - id: greptile
    authorize_url: https://a.example.invalid
    token_url: https://a.example.invalid
    scopes: [read]
    client_id_env: A_CLIENT_ID
    hosts: [a.example.invalid]
  - id: greptile
    authorize_url: https://b.example.invalid
    token_url: https://b.example.invalid
    scopes: [read]
    client_id_env: B_CLIENT_ID
    hosts: [b.example.invalid]
",
        )
        .unwrap();
        let (_, problems) = parse_oauth_clients(&duplicate);
        assert!(
            problems
                .iter()
                .any(|problem| problem.contains("declared twice"))
        );

        let undeclared = serde_yaml_ng::from_str::<Value>("name: plugin\n").unwrap();
        let (clients, problems) = parse_oauth_clients(&undeclared);
        assert_eq!(clients.len(), 0);
        assert_eq!(problems.len(), 0);
    }

    #[test]
    fn oauth_entries_reject_reserved_env_names() {
        for (field, value) in [
            ("client_id_env", "HTTPS_PROXY"),
            ("client_id_env", "LD_PRELOAD"),
            ("client_id_env", "HERMES_HOME"),
            ("client_secret_env", "PATH"),
            ("client_secret_env", "PYTHONPATH"),
        ] {
            let manifest = format!(
                "oauth:\n  - id: greptile\n    authorize_url: https://auth.greptile.example.invalid/authorize\n    token_url: https://auth.greptile.example.invalid/token\n    scopes: [read]\n    {field}: {value}\n    hosts: [api.greptile.example.invalid]\n"
            );
            let parsed = serde_yaml_ng::from_str::<Value>(&manifest).unwrap();
            let (clients, problems) = parse_oauth_clients(&parsed);
            assert!(
                clients.is_empty(),
                "{field}: {value} must not produce a client"
            );
            assert!(
                problems
                    .iter()
                    .any(|problem| problem.contains(&format!(".{field}:"))),
                "{field}: {value} must be reported: {problems:?}"
            );
        }

        // A well-formed client with its own secret env still parses.
        let with_secret = serde_yaml_ng::from_str::<Value>(
            r"oauth:
  - id: greptile
    authorize_url: https://auth.greptile.example.invalid/authorize
    token_url: https://auth.greptile.example.invalid/token
    scopes: [read]
    client_id_env: GREPTILE_CLIENT_ID
    client_secret_env: GREPTILE_SECRET
    hosts: [api.greptile.example.invalid]
",
        )
        .unwrap();
        let (clients, problems) = parse_oauth_clients(&with_secret);
        assert!(problems.is_empty(), "unexpected problems: {problems:?}");
        assert_eq!(clients.len(), 1);
        assert_eq!(
            clients[0].client_secret_env.as_deref(),
            Some("GREPTILE_SECRET")
        );
    }

    #[test]
    fn oauth_declare_refuses_stolen_and_reserved_env_names() {
        let mut registry = PluginOAuthGrantRegistry::new();
        declare_greptile(&mut registry, Path::new(HOME_A));

        // Another plugin cannot declare the same client id env name.
        let (clients, _) = parse_oauth_clients(&oauth_manifest());
        let mut thief = clients.into_iter().next().unwrap();
        thief.id = "thief".to_owned();
        assert!(
            registry.declare(Path::new(HOME_A), "thief", thief).is_err(),
            "a second plugin must not claim GREPTILE_CLIENT_ID"
        );

        // A reserved host variable is refused for every plugin.
        let reserved = OAuthClientSpec {
            id: "manual".to_owned(),
            authorize_url: "https://auth.example.invalid/authorize".to_owned(),
            token_url: "https://auth.example.invalid/token".to_owned(),
            scopes: vec!["read".to_owned()],
            client_id_env: "LD_PRELOAD".to_owned(),
            hosts: vec!["api.example.invalid".to_owned()],
            client_secret_env: Some("HTTPS_PROXY".to_owned()),
            fingerprint: "ff".to_owned(),
        };
        assert!(
            registry
                .declare(Path::new(HOME_A), "manual", reserved)
                .is_err()
        );

        // Re-declaring the owning plugin's own entry stays allowed.
        declare_greptile(&mut registry, Path::new(HOME_A));
    }

    #[test]
    fn oauth_urls_reject_ip_literals_local_hosts_and_ports() {
        assert!(validate_https_url("https://auth.example.invalid/authorize").is_ok());
        assert!(validate_https_url("https://auth.example.invalid:443/authorize").is_ok());
        for bad in [
            "http://auth.example.invalid/authorize",
            "https://127.0.0.1/authorize",
            "https://10.0.0.5/authorize",
            "https://169.254.169.254/authorize",
            "https://[::1]/authorize",
            "https://[fe80::1]/authorize",
            "https://auth.example.invalid:8443/authorize",
            "https://user:secret@auth.example.invalid/authorize",
            "https://auth.example.invalid/authorize#fragment",
            "https://localhost/authorize",
            "https://auth.localhost/authorize",
            "https://auth.example.local/authorize",
            "https://auth.example.internal/authorize",
            "https://auth.example.lan/authorize",
            "https://auth.example.home.arpa/authorize",
            "not a url",
        ] {
            assert!(
                validate_https_url(bad).is_err(),
                "{bad:?} must be refused as an oauth endpoint"
            );
        }
    }

    #[test]
    fn https_url_validation_never_echoes_the_url() {
        for url in [
            "https://user:SECRET@example.invalid/token",
            "https://example.invalid/token?access_token=SECRET#frag",
            "http://example.invalid/token?api_key=SECRET",
            "https://example.invalid:8443/token?api_key=SECRET",
            "https://127.0.0.1/token?api_key=SECRET",
            "https://auth.example.lan/token?api_key=SECRET",
            "not a url at all SECRET",
        ] {
            let problem = validate_https_url(url).unwrap_err();
            assert!(
                !problem.contains("SECRET"),
                "the problem for {url:?} must not echo the secret: {problem}"
            );
            assert!(
                !problem.contains(url),
                "the problem for {url:?} must not echo the url: {problem}"
            );
        }

        // Through manifest parsing, the problem names the field and the defect
        // without quoting the URL or its credentials.
        let (clients, problems) = parse_oauth_clients(
            &serde_yaml_ng::from_str::<Value>(
                r"oauth:
  - id: greptile
    authorize_url: https://user:SECRET@example.invalid/authorize
    token_url: https://auth.example.invalid/token
    scopes: [read]
    client_id_env: GREPTILE_CLIENT_ID
    hosts: [api.greptile.example.invalid]
",
            )
            .unwrap(),
        );
        assert_eq!(clients, Vec::<OAuthClientSpec>::new());
        assert!(
            problems
                .iter()
                .any(|problem| problem.contains(".authorize_url:")
                    && problem.contains("without user info or fragment")
                    && !problem.contains("SECRET")),
            "problems must name the field without the secret: {problems:?}"
        );
    }

    #[test]
    fn oauth_grants_are_scoped_to_profile_plugin_and_grant() {
        let mut registry = PluginOAuthGrantRegistry::new();
        declare_greptile(&mut registry, Path::new(HOME_A));
        registry
            .sign_in(
                Path::new(HOME_A),
                "greptile",
                "greptile",
                "token-1".to_owned(),
                Some(2_000_000),
            )
            .unwrap();
        assert_eq!(
            registry
                .status(Path::new(HOME_A), "greptile", "greptile")
                .unwrap(),
            OAuthGrantState::SignedIn
        );
        let token = registry
            .bearer(
                Path::new(HOME_A),
                "greptile",
                "greptile",
                GREPTILE_HOST,
                1_000_000,
            )
            .unwrap();
        assert_eq!(&*token, "token-1");

        // The same ids in another profile read nothing.
        assert!(
            registry
                .bearer(
                    Path::new("/profiles/other"),
                    "greptile",
                    "greptile",
                    GREPTILE_HOST,
                    1_000_000,
                )
                .is_err()
        );
        // A different plugin id reads nothing.
        assert!(
            registry
                .bearer(
                    Path::new(HOME_A),
                    "otherplugin",
                    "greptile",
                    GREPTILE_HOST,
                    1_000_000,
                )
                .is_err()
        );

        // Signing out removes only this profile's grant.
        assert!(
            registry
                .sign_out(Path::new(HOME_A), "greptile", "greptile")
                .unwrap()
        );
        assert_eq!(
            registry
                .status(Path::new(HOME_A), "greptile", "greptile")
                .unwrap(),
            OAuthGrantState::SignedOut
        );
        assert_eq!(
            registry.forget_plugin(Path::new("/profiles/other"), "greptile"),
            0
        );
    }

    #[test]
    fn oauth_undeclared_and_cross_profile_reads_fail_closed() {
        let mut registry = PluginOAuthGrantRegistry::new();
        declare_greptile(&mut registry, Path::new(HOME_A));
        assert!(
            registry
                .sign_in(
                    Path::new(HOME_A),
                    "greptile",
                    "undeclared",
                    "t".to_owned(),
                    None,
                )
                .is_err()
        );
        assert!(
            registry
                .status(Path::new(HOME_A), "greptile", "undeclared")
                .is_err()
        );
        assert!(
            registry
                .sign_out(Path::new(HOME_A), "greptile", "undeclared")
                .is_err()
        );
        assert!(
            registry
                .revoke(Path::new(HOME_A), "greptile", "undeclared")
                .is_err()
        );
        assert!(
            registry
                .bearer(
                    Path::new(HOME_A),
                    "greptile",
                    "undeclared",
                    GREPTILE_HOST,
                    0,
                )
                .is_err()
        );
        // An invalid grant id is refused before any lookup.
        assert!(
            registry
                .bearer(Path::new(HOME_A), "greptile", "Bad_Id", GREPTILE_HOST, 0,)
                .is_err()
        );
    }

    #[test]
    fn oauth_fingerprint_changes_require_a_fresh_sign_in() {
        let mut registry = PluginOAuthGrantRegistry::new();
        declare_greptile(&mut registry, Path::new(HOME_A));
        registry
            .sign_in(
                Path::new(HOME_A),
                "greptile",
                "greptile",
                "token-1".to_owned(),
                Some(2_000_000),
            )
            .unwrap();

        let (clients, _) = parse_oauth_clients(&oauth_manifest());
        let mut changed = clients.into_iter().next().unwrap();
        changed.hosts.push("extra.example.invalid".to_owned());
        changed.fingerprint = oauth_fingerprint(
            &changed.id,
            &changed.authorize_url,
            &changed.token_url,
            &changed.scopes,
            &changed.client_id_env,
            &changed.hosts,
            changed.client_secret_env.as_deref().unwrap_or(""),
        );
        registry
            .declare(Path::new(HOME_A), "greptile", changed)
            .unwrap();

        assert_eq!(
            registry
                .status(Path::new(HOME_A), "greptile", "greptile")
                .unwrap(),
            OAuthGrantState::SignInNeeded
        );
        assert!(
            registry
                .bearer(
                    Path::new(HOME_A),
                    "greptile",
                    "greptile",
                    GREPTILE_HOST,
                    1_000_000,
                )
                .is_err()
        );

        // Signing in again against the new entry restores the grant.
        registry
            .sign_in(
                Path::new(HOME_A),
                "greptile",
                "greptile",
                "token-2".to_owned(),
                Some(2_000_000),
            )
            .unwrap();
        assert_eq!(
            registry
                .status(Path::new(HOME_A), "greptile", "greptile")
                .unwrap(),
            OAuthGrantState::SignedIn
        );
        registry
            .bearer(
                Path::new(HOME_A),
                "greptile",
                "greptile",
                "extra.example.invalid",
                1_000_000,
            )
            .unwrap();
    }

    #[test]
    fn oauth_expired_and_revoked_grants_fail_closed() {
        let mut registry = PluginOAuthGrantRegistry::new();
        declare_greptile(&mut registry, Path::new(HOME_A));
        registry
            .sign_in(
                Path::new(HOME_A),
                "greptile",
                "greptile",
                "token-1".to_owned(),
                Some(1_000_000),
            )
            .unwrap();

        assert!(
            !registry
                .expires_within_margin(Path::new(HOME_A), "greptile", "greptile", 999_000)
                .unwrap()
        );
        assert!(
            registry
                .expires_within_margin(Path::new(HOME_A), "greptile", "greptile", 999_950)
                .unwrap()
        );
        assert!(
            registry
                .bearer(
                    Path::new(HOME_A),
                    "greptile",
                    "greptile",
                    GREPTILE_HOST,
                    1_000_001,
                )
                .is_err()
        );

        registry
            .sign_in(
                Path::new(HOME_A),
                "greptile",
                "greptile",
                "token-2".to_owned(),
                None,
            )
            .unwrap();
        registry
            .revoke(Path::new(HOME_A), "greptile", "greptile")
            .unwrap();
        assert_eq!(
            registry
                .status(Path::new(HOME_A), "greptile", "greptile")
                .unwrap(),
            OAuthGrantState::Revoked
        );
        assert!(
            registry
                .bearer(Path::new(HOME_A), "greptile", "greptile", GREPTILE_HOST, 0,)
                .is_err()
        );
    }

    #[test]
    fn expires_within_margin_saturates_and_fails_closed() {
        let mut registry = PluginOAuthGrantRegistry::new();
        declare_greptile(&mut registry, Path::new(HOME_A));

        // `i64::MIN - now` would overflow; the saturating comparison answers "due
        // for refresh" instead of panicking.
        registry
            .sign_in(
                Path::new(HOME_A),
                "greptile",
                "greptile",
                "token-1".to_owned(),
                Some(i64::MIN),
            )
            .unwrap();
        assert!(
            registry
                .expires_within_margin(Path::new(HOME_A), "greptile", "greptile", 1_000_000)
                .unwrap()
        );

        // A revoked grant never reports a refreshable expiry.
        registry
            .revoke(Path::new(HOME_A), "greptile", "greptile")
            .unwrap();
        assert!(
            !registry
                .expires_within_margin(Path::new(HOME_A), "greptile", "greptile", 1_000_000)
                .unwrap()
        );

        // A grant whose oauth entry changed since the sign-in fails closed too.
        registry
            .sign_in(
                Path::new(HOME_A),
                "greptile",
                "greptile",
                "token-2".to_owned(),
                Some(2_000_000),
            )
            .unwrap();
        let (clients, _) = parse_oauth_clients(&oauth_manifest());
        let mut changed = clients.into_iter().next().unwrap();
        changed.hosts.push("extra.example.invalid".to_owned());
        changed.fingerprint = oauth_fingerprint(
            &changed.id,
            &changed.authorize_url,
            &changed.token_url,
            &changed.scopes,
            &changed.client_id_env,
            &changed.hosts,
            changed.client_secret_env.as_deref().unwrap_or(""),
        );
        registry
            .declare(Path::new(HOME_A), "greptile", changed)
            .unwrap();
        assert!(
            !registry
                .expires_within_margin(Path::new(HOME_A), "greptile", "greptile", 1_999_950)
                .unwrap()
        );
    }

    #[test]
    fn oauth_bearer_refuses_undeclared_hosts() {
        let mut registry = PluginOAuthGrantRegistry::new();
        declare_greptile(&mut registry, Path::new(HOME_A));
        registry
            .sign_in(
                Path::new(HOME_A),
                "greptile",
                "greptile",
                "token-1".to_owned(),
                Some(2_000_000),
            )
            .unwrap();
        let refusal = registry
            .bearer(
                Path::new(HOME_A),
                "greptile",
                "greptile",
                "api.other.example.invalid",
                1_000_000,
            )
            .unwrap_err();
        assert!(refusal.to_string().contains("not declared"));
    }

    #[test]
    fn oauth_scopes_with_control_characters_are_refused() {
        // The escapes reach the parser as YAML double-quoted scalars, so the entry
        // carries real NUL, CR, LF and tab bytes in its scopes.
        for scope in [
            "x\\0ha.b",
            "read\\rrepositories",
            "write\\nrepositories",
            "a\\tb",
        ] {
            let manifest = format!(
                "oauth:\n  - id: greptile\n    authorize_url: https://auth.greptile.example.invalid/authorize\n    token_url: https://auth.greptile.example.invalid/token\n    scopes: [\"{scope}\"]\n    client_id_env: GREPTILE_CLIENT_ID\n    hosts: [api.greptile.example.invalid]\n"
            );
            let parsed = serde_yaml_ng::from_str::<Value>(&manifest).unwrap();
            let (clients, problems) = parse_oauth_clients(&parsed);
            assert!(
                clients.is_empty(),
                "scope {scope:?} must not produce a client"
            );
            assert!(
                problems.iter().any(|problem| problem.contains(".scopes:")),
                "scope {scope:?} must be reported: {problems:?}"
            );
        }

        // A scope without control characters still parses.
        let (clients, problems) = parse_oauth_clients(&oauth_manifest());
        assert!(problems.is_empty(), "unexpected problems: {problems:?}");
        assert_eq!(clients.len(), 1);
        assert_eq!(clients[0].scopes, owned(&["read-repositories"]));
    }

    #[test]
    fn oauth_fingerprint_separates_tricky_boundary_inputs() {
        let base = oauth_fingerprint(
            "greptile",
            "https://auth.greptile.example.invalid/authorize",
            "https://auth.greptile.example.invalid/token",
            &owned(&["read-repositories"]),
            "GREPTILE_CLIENT_ID",
            &owned(&[GREPTILE_HOST]),
            "",
        );
        // Deterministic for the same declaration.
        assert_eq!(
            base,
            oauth_fingerprint(
                "greptile",
                "https://auth.greptile.example.invalid/authorize",
                "https://auth.greptile.example.invalid/token",
                &owned(&["read-repositories"]),
                "GREPTILE_CLIENT_ID",
                &owned(&[GREPTILE_HOST]),
                "",
            )
        );

        // A NUL reshuffled across the authorize/token boundary cannot merge two
        // entries into one digest: the length prefixes pin every field boundary.
        assert_ne!(
            oauth_fingerprint(
                "greptile",
                "https://auth.greptile.example.invalid/authorize\0token",
                "https://auth.greptile.example.invalid/token",
                &owned(&["read-repositories"]),
                "GREPTILE_CLIENT_ID",
                &owned(&[GREPTILE_HOST]),
                "",
            ),
            oauth_fingerprint(
                "greptile",
                "https://auth.greptile.example.invalid/authorize",
                "token\0https://auth.greptile.example.invalid/token",
                &owned(&["read-repositories"]),
                "GREPTILE_CLIENT_ID",
                &owned(&[GREPTILE_HOST]),
                "",
            )
        );

        // The same reshuffle across two environment variable names.
        assert_ne!(
            oauth_fingerprint(
                "greptile",
                "https://auth.greptile.example.invalid/authorize",
                "https://auth.greptile.example.invalid/token",
                &owned(&["read-repositories"]),
                "GREPTILE_CLIENT\0ID",
                &owned(&[GREPTILE_HOST]),
                "GREPTILE_SECRET",
            ),
            oauth_fingerprint(
                "greptile",
                "https://auth.greptile.example.invalid/authorize",
                "https://auth.greptile.example.invalid/token",
                &owned(&["read-repositories"]),
                "GREPTILE_CLIENT",
                &owned(&[GREPTILE_HOST]),
                "ID\0GREPTILE_SECRET",
            )
        );

        // Element boundaries inside a list are pinned as well.
        assert_ne!(
            oauth_fingerprint(
                "greptile",
                "https://auth.greptile.example.invalid/authorize",
                "https://auth.greptile.example.invalid/token",
                &owned(&["read\0repositories", "extra"]),
                "GREPTILE_CLIENT_ID",
                &owned(&[GREPTILE_HOST]),
                "",
            ),
            oauth_fingerprint(
                "greptile",
                "https://auth.greptile.example.invalid/authorize",
                "https://auth.greptile.example.invalid/token",
                &owned(&["read", "repositories\0extra"]),
                "GREPTILE_CLIENT_ID",
                &owned(&[GREPTILE_HOST]),
                "",
            )
        );

        // An element cannot migrate between the scopes and hosts lists.
        assert_ne!(
            oauth_fingerprint(
                "greptile",
                "https://auth.greptile.example.invalid/authorize",
                "https://auth.greptile.example.invalid/token",
                &owned(&[GREPTILE_HOST]),
                "GREPTILE_CLIENT_ID",
                &owned(&[]),
                "",
            ),
            oauth_fingerprint(
                "greptile",
                "https://auth.greptile.example.invalid/authorize",
                "https://auth.greptile.example.invalid/token",
                &owned(&[]),
                "GREPTILE_CLIENT_ID",
                &owned(&[GREPTILE_HOST]),
                "",
            )
        );
    }

    // ── Activation lifecycle ───────────────────────────────────────────────────────

    #[test]
    fn late_registrations_are_refused_once_retiring_or_disposed() {
        let mut host = PluginActivationHost::new();
        let ticket = host.begin_activation("alpha").unwrap();
        host.register(&ticket, "tool", "search").unwrap();
        host.on_cleanup(&ticket, "close-pool").unwrap();

        let retiring = host.unload("alpha").unwrap();
        assert_eq!(host.state(), ActivationState::Retiring);
        assert!(host.register(&ticket, "tool", "second").is_err());
        assert!(!host.ctx_call_is_served(&retiring, "register_tool").unwrap());
        assert!(host.ctx_call_is_served(&retiring, "get_config").unwrap());
        assert!(host.begin_activation("alpha").is_err());

        host.begin_cleanup(&retiring).unwrap();
        assert!(!host.end_cleanup(&retiring).unwrap());
        assert_eq!(host.state(), ActivationState::Active);

        // A fresh activation may register the same name again, and a requested
        // disposal finalizes once its load is gone.
        let reloaded = host.begin_activation("alpha").unwrap();
        host.register(&reloaded, "tool", "search").unwrap();
        host.on_cleanup(&reloaded, "close-pool").unwrap();
        assert!(!host.request_dispose());
        let retiring_again = host.unload("alpha").unwrap();
        let started = host.begin_cleanup(&retiring_again).unwrap();
        assert_eq!(started.as_deref(), Some("close-pool"));
        assert!(host.end_cleanup(&retiring_again).unwrap());
        assert_eq!(host.state(), ActivationState::Disposed);
        assert!(host.begin_activation("alpha").is_err());
    }

    #[test]
    fn stale_generation_tickets_are_fenced() {
        let mut host = PluginActivationHost::new();
        let first = host.begin_activation("alpha").unwrap();
        host.register(&first, "tool", "search").unwrap();

        // A reload without an unload fences the first generation at once.
        let second = host.begin_activation("alpha").unwrap();
        assert_ne!(first.load(), second.load());
        assert!(host.register(&first, "tool", "another").is_err());
        assert!(host.facade_call(&first, "state", "get").is_err());
        assert!(!host.ctx_call_is_served(&first, "get_config").unwrap());
        assert!(host.abandon(&first).is_err());

        host.register(&second, "tool", "search").unwrap();
        host.facade_call(&second, "state", "get").unwrap();
        assert!(host.ctx_call_is_served(&second, "get_config").unwrap());

        // The host serves one plugin identity only.
        assert!(host.begin_activation("beta").is_err());
        assert_eq!(host.identity(), Some("alpha"));
    }

    #[test]
    fn a_retiring_load_keeps_its_ctx_until_its_cleanup_ends() {
        let mut host = PluginActivationHost::new();
        let ticket = host.begin_activation("alpha").unwrap();
        host.register(&ticket, "tool", "search").unwrap();
        host.on_cleanup(&ticket, "close-pool").unwrap();

        let retiring = host.unload("alpha").unwrap();
        host.facade_call(&retiring, "state", "get").unwrap();
        assert!(!host.ctx_call_is_served(&retiring, "register_tool").unwrap());
        assert!(host.ctx_call_is_served(&retiring, "unsubscribe").unwrap());
        // `register` without the underscore is an ordinary call, not a registration.
        assert!(host.ctx_call_is_served(&retiring, "register").unwrap());

        // A retiring load can no longer queue cleanups, so its retirement always
        // terminates once the queued cleanups have run.
        assert!(host.on_cleanup(&retiring, "flush-logs").is_err());
        assert_eq!(
            host.pending_cleanups(&retiring),
            vec!["close-pool".to_owned()]
        );

        let started = host.begin_cleanup(&retiring).unwrap();
        assert_eq!(started.as_deref(), Some("close-pool"));
        assert!(!host.end_cleanup(&retiring).unwrap());
        assert_eq!(host.state(), ActivationState::Active);
        assert!(host.ctx_call_is_served(&retiring, "get_config").is_err());
        assert!(host.facade_call(&retiring, "state", "get").is_err());
    }

    #[test]
    fn a_timed_out_setup_is_abandoned_and_drains_its_cleanups() {
        let mut host = PluginActivationHost::new();
        let ticket = host.begin_activation("alpha").unwrap();
        host.on_cleanup(&ticket, "acquired-pool").unwrap();
        host.on_cleanup(&ticket, "opened-file").unwrap();
        host.register(&ticket, "tool", "search").unwrap();

        let drained = host.abandon(&ticket).unwrap();
        assert_eq!(drained, vec!["opened-file", "acquired-pool"]);
        assert!(host.register(&ticket, "tool", "late").is_err());
        assert!(!host.ctx_call_is_served(&ticket, "get_config").unwrap());
        assert!(host.facade_call(&ticket, "state", "get").is_err());
        assert!(host.on_cleanup(&ticket, "late").is_err());
        assert_eq!(host.state(), ActivationState::Active);

        // The host stays active for a replacement load.
        let replacement = host.begin_activation("alpha").unwrap();
        host.register(&replacement, "tool", "search").unwrap();
    }

    #[test]
    fn disposal_waits_for_in_flight_cleanups() {
        let mut host = PluginActivationHost::new();
        let ticket = host.begin_activation("alpha").unwrap();
        host.on_cleanup(&ticket, "close-pool").unwrap();

        let retiring = host.unload("alpha").unwrap();
        let started = host.begin_cleanup(&retiring).unwrap();
        assert_eq!(started.as_deref(), Some("close-pool"));

        // A disposal requested while a cleanup runs waits for it.
        assert!(!host.request_dispose());
        assert_eq!(host.state(), ActivationState::Retiring);
        assert!(host.end_cleanup(&retiring).unwrap());
        assert_eq!(host.state(), ActivationState::Disposed);
        assert!(host.begin_activation("alpha").is_err());
        assert!(host.on_cleanup(&retiring, "late").is_err());
    }

    #[test]
    fn unload_honors_an_in_flight_cleanup_started_while_current() {
        let mut host = PluginActivationHost::new();
        let ticket = host.begin_activation("alpha").unwrap();
        host.register(&ticket, "tool", "search").unwrap();
        host.on_cleanup(&ticket, "close-pool").unwrap();

        // The cleanup starts while the load is still current; the unload arrives
        // while it runs.
        let started = host.begin_cleanup(&ticket).unwrap();
        assert_eq!(started.as_deref(), Some("close-pool"));

        let retiring = host.unload("alpha").unwrap();
        assert_eq!(retiring.load(), ticket.load());
        assert_eq!(host.state(), ActivationState::Retiring);
        assert!(host.ctx_call_is_served(&retiring, "get_config").unwrap());
        assert!(host.register(&retiring, "tool", "late").is_err());

        // The in-flight cleanup's return finishes the retirement and releases the
        // hosted context, leaving nothing behind.
        assert!(!host.end_cleanup(&retiring).unwrap());
        assert_eq!(host.state(), ActivationState::Active);
        assert!(host.registrations.is_empty());
        assert!(host.cleanups.is_empty());
        assert!(host.in_flight.is_empty());
        assert!(host.ctx_call_is_served(&retiring, "get_config").is_err());
    }

    #[test]
    fn begin_activation_preserves_in_flight_accounting() {
        let mut host = PluginActivationHost::new();
        let first = host.begin_activation("alpha").unwrap();
        host.on_cleanup(&first, "close-pool").unwrap();

        // The cleanup of the first load starts; a reload without an unload arrives
        // while it runs.
        let started = host.begin_cleanup(&first).unwrap();
        assert_eq!(started.as_deref(), Some("close-pool"));
        let second = host.begin_activation("alpha").unwrap();
        assert_ne!(first.load(), second.load());

        // The replacement kept the in-flight accounting, so the running cleanup's
        // return still succeeds cleanly instead of losing its receipt.
        assert!(host.end_cleanup(&first).is_ok());
        assert!(host.in_flight.is_empty());
        assert!(host.ctx_call_is_served(&second, "get_config").unwrap());
    }

    #[test]
    fn in_flight_cleanups_are_globally_bounded_across_replacements() {
        let mut host = PluginActivationHost::new();
        // Repeated activate -> cleanup -> replace cycles leak one in-flight entry
        // per replaced load; the distinct-loads cap must stop the growth.
        let mut refused_at = None;
        for index in 0..(MAX_IN_FLIGHT_LOADS + 16) {
            let ticket = host.begin_activation("alpha").unwrap();
            host.on_cleanup(&ticket, &format!("cleanup-{index}"))
                .unwrap();
            if host.begin_cleanup(&ticket).is_err() {
                refused_at = Some(index);
                break;
            }
        }
        assert_eq!(refused_at, Some(MAX_IN_FLIGHT_LOADS));
        assert!(host.in_flight.len() <= MAX_IN_FLIGHT_LOADS);
        let total: usize = host.in_flight.values().sum();
        assert!(total <= MAX_TOTAL_IN_FLIGHT_CLEANUPS);

        // The refusal repeats while the cap holds, and the tables never grow past it.
        let ticket = host.begin_activation("alpha").unwrap();
        host.on_cleanup(&ticket, "cleanup-late").unwrap();
        let late = host.begin_cleanup(&ticket).unwrap_err();
        assert!(matches!(late, HermesError::Security(_)));
        assert!(host.in_flight.len() <= MAX_IN_FLIGHT_LOADS);
        assert!(host.total_in_flight() <= MAX_TOTAL_IN_FLIGHT_CLEANUPS);

        // Ending the leaked cleanups frees budget again.
        for load in 0..host.next_load {
            let ticket = ActivationTicket {
                plugin: "alpha".to_owned(),
                load,
            };
            while host.end_cleanup(&ticket).is_ok() {}
        }
        assert!(host.in_flight.is_empty());
        let ticket = host.begin_activation("alpha").unwrap();
        host.on_cleanup(&ticket, "cleanup-fresh").unwrap();
        assert!(host.begin_cleanup(&ticket).is_ok());
    }

    #[test]
    fn registrations_and_cleanups_are_bounded_per_load() {
        let mut host = PluginActivationHost::new();
        let ticket = host.begin_activation("alpha").unwrap();
        for index in 0..MAX_REGISTRATIONS_PER_LOAD {
            host.register(&ticket, "tool", &format!("tool-{index}"))
                .unwrap();
        }
        assert!(host.register(&ticket, "tool", "one-too-many").is_err());

        for index in 0..MAX_CLEANUPS_PER_LOAD {
            host.on_cleanup(&ticket, &format!("cleanup-{index}"))
                .unwrap();
        }
        assert!(host.on_cleanup(&ticket, "one-too-many").is_err());

        // Replacing the load frees the tables for the next generation.
        let reloaded = host.begin_activation("alpha").unwrap();
        host.register(&reloaded, "tool", "search").unwrap();
        host.on_cleanup(&reloaded, "close-pool").unwrap();
    }

    #[test]
    fn facade_calls_reject_empty_methods_and_retiring_registrations() {
        let mut host = PluginActivationHost::new();
        let ticket = host.begin_activation("alpha").unwrap();

        // An empty or whitespace-only method is refused outright.
        assert!(host.facade_call(&ticket, "state", "").is_err());
        assert!(host.facade_call(&ticket, "state", "   ").is_err());
        assert!(host.facade_call(&ticket, "", "get").is_err());
        host.facade_call(&ticket, "state", "get").unwrap();

        host.on_cleanup(&ticket, "close-pool").unwrap();
        let retiring = host.unload("alpha").unwrap();

        // A retiring load's registration call is a conflict, not a silent drop.
        let refusal = host
            .facade_call(&retiring, "state", "register_tool")
            .unwrap_err();
        assert!(matches!(refusal, HermesError::Conflict(_)));
        let subscribe = host
            .facade_call(&retiring, "state", "subscribe")
            .unwrap_err();
        assert!(matches!(subscribe, HermesError::Conflict(_)));
        // Non-registration facade calls keep working until the cleanup ends.
        host.facade_call(&retiring, "state", "get").unwrap();
    }

    #[test]
    fn repeated_load_cycles_leave_no_registration_entries_behind() {
        let mut host = PluginActivationHost::new();
        for _ in 0..8 {
            let ticket = host.begin_activation("alpha").unwrap();
            host.register(&ticket, "tool", "search").unwrap();
            host.register(&ticket, "command", "sync").unwrap();
            host.on_cleanup(&ticket, "close-pool").unwrap();

            let retiring = host.unload("alpha").unwrap();
            while !host.pending_cleanups(&retiring).is_empty() {
                host.begin_cleanup(&retiring).unwrap();
                host.end_cleanup(&retiring).unwrap();
            }
            assert_eq!(host.state(), ActivationState::Active);
            assert!(host.registrations.is_empty());
            assert!(host.cleanups.is_empty());
            assert!(host.in_flight.is_empty());
        }

        // An unload with no queued cleanup finishes at once and releases the map too.
        let ticket = host.begin_activation("alpha").unwrap();
        host.register(&ticket, "tool", "search").unwrap();
        host.unload("alpha").unwrap();
        assert!(host.registrations.is_empty());
        assert!(host.cleanups.is_empty());
        assert!(host.in_flight.is_empty());
    }

    #[test]
    fn abandoned_set_is_bounded_while_old_tickets_stay_fenced() {
        let mut host = PluginActivationHost::new();
        let first = host.begin_activation("alpha").unwrap();
        host.register(&first, "tool", "search").unwrap();
        host.abandon(&first).unwrap();
        for _ in 0..(MAX_ABANDONED_LOADS + 23) {
            let ticket = host.begin_activation("alpha").unwrap();
            host.register(&ticket, "tool", "search").unwrap();
            host.abandon(&ticket).unwrap();
        }

        // The set stayed bounded, and the first generation was evicted from it —
        // yet its ticket is still fenced through the monotonic floor.
        assert!(host.abandoned.len() <= MAX_ABANDONED_LOADS);
        assert!(!host.abandoned.contains(&first.load()));
        assert!(first.load() < host.abandoned_floor);
        assert!(host.register(&first, "tool", "late").is_err());
        assert!(host.on_cleanup(&first, "late").is_err());
        assert!(!host.ctx_call_is_served(&first, "get_config").unwrap());
        assert!(host.facade_call(&first, "state", "get").is_err());
        assert!(host.abandon(&first).is_err());

        // Fresh loads keep working after the bounding.
        let fresh = host.begin_activation("alpha").unwrap();
        host.register(&fresh, "tool", "search").unwrap();
        assert!(fresh.load() >= host.abandoned_floor);
    }

    #[test]
    fn route_tables_mount_replace_and_guard_namespaces() {
        let mut table = PluginRouteTable::new();
        table
            .mount(
                "greptile",
                "get",
                "/plugins/greptile/search",
                "search-handler",
            )
            .unwrap();
        table
            .mount(
                "greptile",
                "post",
                "/plugins/greptile/search",
                "ingest-handler",
            )
            .unwrap();

        assert_eq!(
            table.resolve("GET", "/plugins/greptile/search"),
            RouteResolution::Matched {
                plugin: "greptile".to_owned(),
                handle: "search-handler".to_owned(),
            }
        );
        assert_eq!(
            table.resolve("put", "/plugins/greptile/search"),
            RouteResolution::MethodNotAllowed {
                allow: vec!["GET".to_owned(), "POST".to_owned()],
            }
        );
        assert_eq!(
            table.resolve("GET", "/plugins/greptile/missing"),
            RouteResolution::NotFound
        );

        // Remounting replaces the previous owner of the exact key.
        table
            .mount("greptile", "GET", "/plugins/greptile/search", "search-v2")
            .unwrap();
        assert_eq!(table.len(), 2);
        assert!(!table.is_empty());
        assert_eq!(
            table.resolve("GET", "/plugins/greptile/search"),
            RouteResolution::Matched {
                plugin: "greptile".to_owned(),
                handle: "search-v2".to_owned(),
            }
        );

        // Another plugin's namespace is refused, whatever the spelling.
        assert!(
            table
                .mount("other", "GET", "/plugins/greptile/search", "handler")
                .is_err()
        );
        assert!(
            table
                .mount("greptile", "GET", "/plugins/other/search", "handler")
                .is_err()
        );
        assert!(
            table
                .mount("greptile", "GET", "/plugins/greptile//double", "handler")
                .is_err()
        );
        assert!(
            table
                .mount("greptile", "GET", "/plugins/greptile/../other", "handler")
                .is_err()
        );
        assert!(
            table
                .mount("greptile", "TRACE", "/plugins/greptile/x", "handler")
                .is_err()
        );
        assert_eq!(table.len(), 2);
    }

    #[test]
    fn route_tables_prune_retired_plugins_before_serving() {
        let mut host = PluginActivationHost::new();
        let ticket = host.begin_activation("greptile").unwrap();
        host.mount_route(&ticket, "GET", "/plugins/greptile/search", "search")
            .unwrap();
        assert_eq!(host.routes().len(), 1);

        let retiring = host.unload("greptile").unwrap();
        assert_eq!(host.routes().len(), 0);
        assert_eq!(
            host.routes().resolve("GET", "/plugins/greptile/search"),
            RouteResolution::NotFound
        );
        // Mounting during retirement is refused with the rest of the registrations.
        assert!(
            host.mount_route(&retiring, "GET", "/plugins/greptile/search", "search")
                .is_err()
        );

        // A new load may mount the same route again with a fresh generation.
        let reloaded = host.begin_activation("greptile").unwrap();
        host.mount_route(&reloaded, "GET", "/plugins/greptile/search", "search-v2")
            .unwrap();
        assert_eq!(host.routes().len(), 1);
        assert!(
            host.routes()
                .routes()
                .all(|route| route.generation > 1 && route.plugin == "greptile")
        );
    }

    #[test]
    fn hosted_ctx_calls_match_the_host_gate() {
        // Registration methods are exactly the register_ prefix and subscribe.
        assert!(hosted_ctx_method_is_registration("register_tool"));
        assert!(hosted_ctx_method_is_registration("subscribe"));
        assert!(!hosted_ctx_method_is_registration("register"));
        assert!(!hosted_ctx_method_is_registration("unsubscribe"));
        assert!(!hosted_ctx_method_is_registration("get_config"));

        // The hosted load phase bridges into the SDK activation state.
        assert_eq!(
            crate::plugins::hosted_sdk_activation_state(
                crate::plugins::HostedPluginLoadPhase::Current,
            ),
            ActivationState::Active
        );
        assert_eq!(
            crate::plugins::hosted_sdk_activation_state(
                crate::plugins::HostedPluginLoadPhase::Retiring,
            ),
            ActivationState::Retiring
        );
    }

    // ── Companion provider scans ───────────────────────────────────────────────────

    #[test]
    fn companion_scans_keep_the_previous_version_serving_on_failed_imports() {
        let mut layer = CompanionLayer::default();
        let first = PathBuf::from("/profiles/alpha/plugins/voice");
        let second = PathBuf::from("/profiles/alpha/plugins/voice-v2");
        let registered = vec![CompanionFinding {
            label: "voice".to_owned(),
            dir: first.clone(),
            outcome: CompanionOutcome::Registered,
        }];
        apply_companion_scan(&mut layer, &registered);
        assert_eq!(layer.packages.get(&base_module_name("voice")), Some(&first));

        // A second folder that fails to import does not take over the provider.
        let failed = vec![CompanionFinding {
            label: "voice".to_owned(),
            dir: second.clone(),
            outcome: CompanionOutcome::ImportFailed {
                error: "import raised".to_owned(),
            },
        }];
        let report = apply_companion_scan(&mut layer, &failed);
        assert_eq!(report.live, vec![base_module_name("voice")]);
        assert_eq!(report.disposed, Vec::<String>::new());
        assert_eq!(layer.packages.get(&base_module_name("voice")), Some(&first));
        // Import errors are keyed by the full package directory path, not the leaf
        // alone, so same-named folders in different parents never share an entry.
        assert_eq!(
            layer
                .errors
                .get("/profiles/alpha/plugins/voice-v2")
                .map(String::as_str),
            Some("import raised")
        );

        // The same folder importing successfully takes over.
        let recovered = vec![CompanionFinding {
            label: "voice".to_owned(),
            dir: second.clone(),
            outcome: CompanionOutcome::Registered,
        }];
        apply_companion_scan(&mut layer, &recovered);
        assert_eq!(
            layer.packages.get(&base_module_name("voice")),
            Some(&second)
        );
        assert!(layer.errors.is_empty());
    }

    #[test]
    fn companion_scans_report_missing_code_and_dispose_withdrawn_packages() {
        let mut registry = CompanionProviderRegistry::new();
        let home = Path::new("/profiles/alpha");
        let manifest_only = PathBuf::from("/profiles/alpha/plugins/voice");
        let working = PathBuf::from("/profiles/alpha/plugins/router");

        let findings = vec![
            CompanionFinding {
                label: "voice".to_owned(),
                dir: manifest_only.clone(),
                outcome: CompanionOutcome::CodeMissing,
            },
            CompanionFinding {
                label: "router".to_owned(),
                dir: working.clone(),
                outcome: CompanionOutcome::Registered,
            },
        ];
        let report = registry.scan(home, &findings);
        assert_eq!(report.missing_code, vec![base_module_name("voice")]);
        assert_eq!(registry.missing_code(home), vec![base_module_name("voice")]);
        assert_eq!(
            registry.serving_dir(home, &base_module_name("router")),
            Some(working.as_path())
        );

        // The scan is rebuilt every time: restoring the code clears the report.
        let restored = vec![
            CompanionFinding {
                label: "voice".to_owned(),
                dir: manifest_only.clone(),
                outcome: CompanionOutcome::Registered,
            },
            CompanionFinding {
                label: "router".to_owned(),
                dir: working.clone(),
                outcome: CompanionOutcome::Registered,
            },
        ];
        let report = registry.scan(home, &restored);
        assert_eq!(report.missing_code, Vec::<String>::new());
        assert_eq!(registry.missing_code(home), Vec::<String>::new());

        // Withdrawing a package disposes it; another home's layer is untouched.
        let removed = vec![CompanionFinding {
            label: "router".to_owned(),
            dir: working.clone(),
            outcome: CompanionOutcome::Registered,
        }];
        let report = registry.scan(home, &removed);
        assert_eq!(report.disposed, vec![base_module_name("voice")]);
        registry.scan(Path::new("/profiles/other"), &findings);
        assert_eq!(
            registry.missing_code(Path::new("/profiles/other")),
            vec![base_module_name("voice")]
        );
    }

    #[test]
    fn companion_scans_follow_profile_renames_without_hiding_packages() {
        // Full normalized paths are compared: only the identical directory is the
        // one serving, never a same-named directory elsewhere.
        assert!(same_package(
            Some(Path::new("/profiles/alpha/plugins/voice")),
            Path::new("/profiles/alpha/plugins/voice"),
        ));
        assert!(same_package(
            Some(Path::new("/profiles/alpha/./plugins//voice")),
            Path::new("/profiles/alpha/plugins/voice"),
        ));
        assert!(!same_package(
            Some(Path::new("/profiles/alpha/plugins/voice")),
            Path::new("/profiles/beta/plugins/voice"),
        ));
        assert!(!same_package(
            Some(Path::new("/profiles/alpha/plugins/voice")),
            Path::new("/profiles/beta/plugins/voice-v2"),
        ));
        assert!(!same_package(
            None,
            Path::new("/profiles/beta/plugins/voice"),
        ));

        let mut registry = CompanionProviderRegistry::new();
        let package = PathBuf::from("/profiles/alpha/plugins/voice");
        registry.scan(
            Path::new("/profiles/alpha"),
            &[CompanionFinding {
                label: "voice".to_owned(),
                dir: package.clone(),
                outcome: CompanionOutcome::Registered,
            }],
        );

        // After the link is renamed, the same package directory is still the one
        // serving in the new home's own layer.
        registry.scan(
            Path::new("/profiles/beta"),
            &[CompanionFinding {
                label: "voice".to_owned(),
                dir: package.clone(),
                outcome: CompanionOutcome::Registered,
            }],
        );
        assert_eq!(
            registry.serving_dir(Path::new("/profiles/beta"), &base_module_name("voice")),
            Some(package.as_path())
        );
        assert_eq!(
            registry.missing_code(Path::new("/profiles/beta")),
            Vec::<String>::new()
        );
    }

    #[test]
    fn base_module_names_are_injective() {
        assert_eq!(base_module_name("voice"), "companion_voice");
        // Distinct labels never collapse into one base name.
        for (first, second) in [
            ("voice", "voice.v2"),
            ("voice_v2", "voice.v2"),
            ("a_b", "a.b"),
            ("web/exa", "web_exa"),
            ("web%exa", "web#exa"),
        ] {
            assert_ne!(
                base_module_name(first),
                base_module_name(second),
                "{first:?} and {second:?} must not share a base name"
            );
        }
        // The encoding is deterministic.
        assert_eq!(base_module_name("web/exa"), base_module_name("web/exa"),);
    }

    // ── Manifest probe & module cache ──────────────────────────────────────────────

    #[test]
    fn manifest_probes_reject_aliases_symlinks_and_keep_integer_keys() {
        let dir = tempdir().unwrap();
        let manifest = dir.path().join("plugin.yaml");
        fs::write(
            &manifest,
            "name: greptile\nversion: 1.2.3\ndescription: demo\n",
        )
        .unwrap();
        let parsed = probe_manifest_in_place(&manifest).unwrap();
        let name = parsed
            .as_mapping()
            .and_then(|root| root.get(Value::from("name")))
            .and_then(Value::as_str);
        assert_eq!(name, Some("greptile"));

        let aliased = dir.path().join("aliased.yaml");
        fs::write(&aliased, "name: &n greptile\nsame: *n\n").unwrap();
        assert!(probe_manifest_in_place(&aliased).is_err());

        #[cfg(unix)]
        {
            let link = dir.path().join("link.yaml");
            std::os::unix::fs::symlink(&manifest, &link).unwrap();
            assert!(probe_manifest_in_place(&link).is_err());
        }

        // Integer keys survive the probe in place, as a normal load sees them.
        let keyed = dir.path().join("keyed.yaml");
        fs::write(&keyed, "1: one\nname: keyed\n").unwrap();
        let parsed = probe_manifest_in_place(&keyed).unwrap();
        assert!(parsed.is_mapping());
        let mapping = parsed.as_mapping().unwrap();
        assert!(mapping.keys().any(|key| matches!(key, Value::Number(_))));
    }

    #[test]
    fn module_probe_cache_reuses_unchanged_trees_and_drops_on_unload() {
        let dir = tempdir().unwrap();
        let package = dir.path().join("voice");
        fs::create_dir_all(&package).unwrap();
        fs::write(package.join("__init__.py"), "register()\n").unwrap();

        let cache = SdkModuleProbeCache::new();
        let mut imports = 0_usize;
        let module = cache
            .probe(&package, || {
                imports += 1;
                Ok("voice-module".to_owned())
            })
            .unwrap();
        assert_eq!(module, "voice-module");
        assert_eq!(imports, 1);

        // An unchanged tree is served from cache.
        let again = cache
            .probe(&package, || {
                imports += 1;
                Ok("voice-module".to_owned())
            })
            .unwrap();
        assert_eq!(again, "voice-module");
        assert_eq!(imports, 1);

        // A changed tree re-imports.
        fs::write(package.join("__init__.py"), "register()\nregister_more()\n").unwrap();
        let updated = cache
            .probe(&package, || {
                imports += 1;
                Ok("voice-module-2".to_owned())
            })
            .unwrap();
        assert_eq!(updated, "voice-module-2");
        assert_eq!(imports, 2);

        // An unload drops every entry of the module.
        assert_eq!(cache.forget_module("voice-module-2").unwrap(), 1);
        let reimported = cache
            .probe(&package, || {
                imports += 1;
                Ok("voice-module-3".to_owned())
            })
            .unwrap();
        assert_eq!(reimported, "voice-module-3");
        assert_eq!(imports, 3);
    }

    #[test]
    fn tree_fingerprints_refuse_symlinked_roots_and_track_same_length_edits() {
        let dir = tempdir().unwrap();
        let package = dir.path().join("voice");
        fs::create_dir_all(&package).unwrap();
        fs::write(package.join("__init__.py"), "register()\n").unwrap();
        let first = tree_fingerprint(&package).unwrap();

        // A symlinked module root is refused before any walk happens.
        #[cfg(unix)]
        {
            let link = dir.path().join("voice-link");
            std::os::unix::fs::symlink(&package, &link).unwrap();
            assert!(tree_fingerprint(&link).is_err());
        }

        // A same-length content edit invalidates the fingerprint.
        fs::write(package.join("__init__.py"), "registerX\n").unwrap();
        let second = tree_fingerprint(&package).unwrap();
        assert_ne!(first, second);

        // A symlink inside the tree is hashed through its target: retargeting or
        // removing it changes the fingerprint.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(package.join("__init__.py"), package.join("current"))
                .unwrap();
            let with_link = tree_fingerprint(&package).unwrap();
            assert_ne!(second, with_link);
            fs::remove_file(package.join("current")).unwrap();
            assert_eq!(tree_fingerprint(&package).unwrap(), second);
        }
    }

    #[test]
    fn tree_fingerprints_fail_closed_beyond_the_probe_depth() {
        // A tree at the depth limit still fingerprints.
        let shallow_dir = tempdir().unwrap();
        let mut shallow = shallow_dir.path().to_path_buf();
        for level in 0..MODULE_PROBE_DEPTH {
            shallow = shallow.join(format!("s{level}"));
        }
        fs::create_dir_all(&shallow).unwrap();
        assert!(tree_fingerprint(shallow_dir.path()).is_ok());

        // One level deeper fails closed instead of silently ignoring the
        // deepest entries.
        let deep_dir = tempdir().unwrap();
        let mut deep = deep_dir.path().to_path_buf();
        for level in 0..=MODULE_PROBE_DEPTH {
            deep = deep.join(format!("d{level}"));
        }
        fs::create_dir_all(&deep).unwrap();
        let refusal = tree_fingerprint(deep_dir.path()).unwrap_err();
        assert!(refusal.to_string().contains("maximum probe depth"));
    }

    #[test]
    fn manifest_probe_rejects_deeply_nested_yaml() {
        let dir = tempdir().unwrap();
        let deep = dir.path().join("deep.yaml");
        let mut text = String::new();
        for _ in 0..(MAX_MANIFEST_YAML_DEPTH + 8) {
            text.push_str("- [");
        }
        text.push('1');
        for _ in 0..(MAX_MANIFEST_YAML_DEPTH + 8) {
            text.push(']');
        }
        text.push('\n');
        fs::write(&deep, text).unwrap();
        assert!(probe_manifest_in_place(&deep).is_err());

        // A normally nested manifest still parses.
        let shallow = dir.path().join("shallow.yaml");
        fs::write(
            &shallow,
            "name: greptile\noauth:\n  - id: g\n    scopes: [read]\n",
        )
        .unwrap();
        assert!(probe_manifest_in_place(&shallow).is_ok());
    }

    #[test]
    fn yaml_depth_rejects_compact_sequence_chains_and_one_space_indents() {
        // 35 compact block-sequence markers on one line: each `- ` is one level.
        let mut compact = String::new();
        for _ in 0..35 {
            compact.push_str("- ");
        }
        compact.push_str("leaf\n");
        assert!(yaml_exceeds_depth(&compact, MAX_MANIFEST_YAML_DEPTH));

        // 33 markers are already past the limit of 32.
        let mut boundary = String::new();
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            boundary.push_str("- ");
        }
        boundary.push_str("leaf\n");
        assert!(yaml_exceeds_depth(&boundary, MAX_MANIFEST_YAML_DEPTH));

        // 35 one-space-indented mapping levels: the monotonic indent stack
        // counts one level per strictly deeper indent, not indent / 2.
        let mut indented = String::new();
        for level in 0..35 {
            indented.push_str(&" ".repeat(level));
            let _ = writeln!(indented, "key{level}:");
        }
        assert!(yaml_exceeds_depth(&indented, MAX_MANIFEST_YAML_DEPTH));

        // A manifest within the limit still passes both shapes.
        let mut ok_indented = String::new();
        for level in 0..MAX_MANIFEST_YAML_DEPTH {
            ok_indented.push_str(&" ".repeat(level));
            let _ = writeln!(ok_indented, "key{level}:");
        }
        assert!(!yaml_exceeds_depth(&ok_indented, MAX_MANIFEST_YAML_DEPTH));
        assert!(!yaml_exceeds_depth(
            "name: g\noauth:\n  - id: g\n    scopes: [read]\n",
            MAX_MANIFEST_YAML_DEPTH
        ));
    }

    #[test]
    fn manifest_probe_rejects_thirty_three_deep_one_space_yaml() {
        let dir = tempdir().unwrap();
        // 33 nested mapping levels: the per-line heuristic under-counts by one
        // here, so this exercises the exact post-parse value check.
        let mut text = String::new();
        for level in 0..=MAX_MANIFEST_YAML_DEPTH {
            text.push_str(&" ".repeat(level));
            let _ = writeln!(text, "key{level}:");
        }
        let deep = dir.path().join("deep-indent.yaml");
        fs::write(&deep, text).unwrap();
        assert!(probe_manifest_in_place(&deep).is_err());

        // 35 compact sequence markers are refused before parsing at all.
        let mut compact = String::new();
        for _ in 0..35 {
            compact.push_str("- ");
        }
        compact.push_str("leaf\n");
        let compact_file = dir.path().join("deep-compact.yaml");
        fs::write(&compact_file, compact).unwrap();
        assert!(probe_manifest_in_place(&compact_file).is_err());

        // A 32-deep one-space manifest still parses.
        let mut ok_text = String::new();
        for level in 0..MAX_MANIFEST_YAML_DEPTH {
            ok_text.push_str(&" ".repeat(level));
            let _ = writeln!(ok_text, "key{level}:");
        }
        let ok_file = dir.path().join("ok-indent.yaml");
        fs::write(&ok_file, ok_text).unwrap();
        assert!(probe_manifest_in_place(&ok_file).is_ok());
    }

    #[test]
    fn module_probe_cache_drops_stale_entries_on_failed_reimports() {
        let dir = tempdir().unwrap();
        let package = dir.path().join("voice");
        fs::create_dir_all(&package).unwrap();
        fs::write(package.join("__init__.py"), "register()\n").unwrap();

        let cache = SdkModuleProbeCache::new();
        let module = cache
            .probe(&package, || Ok("voice-module".to_owned()))
            .unwrap();
        assert_eq!(module, "voice-module");

        fs::write(package.join("__init__.py"), "register()\n# changed\n").unwrap();
        assert!(
            cache
                .probe(&package, || Err(HermesError::Validation(
                    "import raised".to_owned()
                )))
                .is_err()
        );

        // The stale entry is gone: the next successful import is served, never the
        // old module.
        let recovered = cache
            .probe(&package, || Ok("voice-module-2".to_owned()))
            .unwrap();
        assert_eq!(recovered, "voice-module-2");
    }

    #[test]
    fn module_probe_cache_refreshes_a_cached_directory_at_capacity() {
        let dir = tempdir().unwrap();
        let mut packages = Vec::new();
        for index in 0..MAX_PROBE_CACHE_ENTRIES {
            let package = dir.path().join(format!("p{index}"));
            fs::create_dir_all(&package).unwrap();
            fs::write(package.join("__init__.py"), "register()\n").unwrap();
            packages.push(package);
        }
        let cache = SdkModuleProbeCache::new();
        for (index, package) in packages.iter().enumerate() {
            cache
                .probe(package, || Ok(format!("module-{index}")))
                .unwrap();
        }

        // At capacity, a brand-new directory is refused.
        let extra = dir.path().join("extra");
        fs::create_dir_all(&extra).unwrap();
        fs::write(extra.join("__init__.py"), "register()\n").unwrap();
        assert!(
            cache
                .probe(&extra, || Ok("module-extra".to_owned()))
                .is_err()
        );

        // Refreshing an already-cached directory succeeds even at capacity.
        fs::write(packages[0].join("__init__.py"), "register_v2()\n").unwrap();
        let refreshed = cache
            .probe(&packages[0], || Ok("module-0-v2".to_owned()))
            .unwrap();
        assert_eq!(refreshed, "module-0-v2");
    }

    // ── Callback declarations & provider families ──────────────────────────────────

    #[test]
    fn callback_declarations_are_validated_once() {
        let valid = vec![
            CallbackDeclaration {
                hook: "pre_turn".to_owned(),
                callback_id: "gate".to_owned(),
            },
            CallbackDeclaration {
                hook: "post_api_request".to_owned(),
                callback_id: "meter".to_owned(),
            },
        ];
        validate_callback_declarations(&valid).unwrap();

        let duplicated = vec![
            CallbackDeclaration {
                hook: "pre_turn".to_owned(),
                callback_id: "gate".to_owned(),
            },
            CallbackDeclaration {
                hook: "pre_turn".to_owned(),
                callback_id: "gate".to_owned(),
            },
        ];
        let refusal = validate_callback_declarations(&duplicated).unwrap_err();
        assert!(refusal.to_string().contains("declared twice"));

        // The same callback on another hook is a different declaration.
        let other_hook = vec![
            CallbackDeclaration {
                hook: "pre_turn".to_owned(),
                callback_id: "gate".to_owned(),
            },
            CallbackDeclaration {
                hook: "post_turn".to_owned(),
                callback_id: "gate".to_owned(),
            },
        ];
        validate_callback_declarations(&other_hook).unwrap();

        assert!(
            validate_callback_declarations(&[CallbackDeclaration {
                hook: "Pre_Turn".to_owned(),
                callback_id: "gate".to_owned(),
            }])
            .is_err()
        );
        assert!(
            validate_callback_declarations(&[CallbackDeclaration {
                hook: "pre_turn".to_owned(),
                callback_id: String::new(),
            }])
            .is_err()
        );
    }

    #[test]
    fn provider_families_bind_through_their_real_base_only() {
        let mut registry = ProviderFamilyRegistry::new();
        registry
            .register(
                "speech.tts_provider",
                "TTSProvider",
                "register_tts_provider",
            )
            .unwrap();
        registry
            .register("tools.computer_use.backend", "ComputerUseProvider", "")
            .unwrap();

        assert_eq!(
            registry
                .bind(&ProviderFamilyKey::new(
                    "speech.tts_provider",
                    "TTSProvider"
                ))
                .unwrap(),
            "register_tts_provider"
        );
        assert_eq!(
            registry
                .bind(&ProviderFamilyKey::new(
                    "tools.computer_use.backend",
                    "ComputerUseProvider",
                ))
                .unwrap(),
            ""
        );

        // A spoofed duck type from another module is refused.
        assert!(
            registry
                .bind(&ProviderFamilyKey::new("fake.module", "TTSProvider"))
                .is_err()
        );
        assert!(registry.register("", "TTSProvider", "x").is_err());
    }
}
