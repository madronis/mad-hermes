//! Plugin SDK v2 host contracts, ported from the upstream SDK host.
//!
//! The SDK binds every capability a plugin activation receives - policy checks,
//! file-policy checks, speech factory voices, companion provider scans, catalog,
//! session, routing, HTTP and model fact lookups, task identity, auxiliary model
//! routing and event callbacks - to the **live owning/serving profile home**. A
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
use std::iter::Peekable;
use std::path::{Component, Path, PathBuf};
use std::str::Chars;
use std::sync::{Arc, Mutex, MutexGuard};

use hermes_core::{HermesError, HermesResult, reject_yaml_aliases};
use hermes_security::ssrf::SsrfPolicy;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use url::{Host, Url};
use walkdir::WalkDir;
use zeroize::Zeroizing;

use crate::plugins::{MAX_PLUGIN_MANIFEST_BYTES, hosted_ctx_method_is_registration};
use crate::support::{read_file_bounded, read_optional_file_bounded, validate_slug};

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
/// request is refused - unless it belongs to a retiring cleanup, which still runs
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
/// plugin, otherwise the profile's current name - refused like any other request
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
#[allow(clippy::struct_excessive_bools)]
pub struct PluginCliArgSpec {
    /// Argument name: a long option, else a positional. Short forms are aliases.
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
    /// Other option spellings that bind the same parsed value.
    pub aliases: Vec<String>,
    /// Whether this option is omitted from `--help` output.
    pub hidden: bool,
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
    /// The name an argument binds: `--log-level` becomes `log_level`.
    fn bind_name(name: &str) -> String {
        name.strip_prefix("--")
            .or_else(|| name.strip_prefix('-'))
            .unwrap_or(name)
            .replace('-', "_")
    }

    fn is_option_name(name: &str) -> bool {
        name.starts_with("--") && crate::plugin_sdk_cli::validate_cli_alias(name).is_ok()
    }

    /// Validate and build one argument descriptor.
    ///
    /// Aliases start empty and help starts visible, preserving old declarations.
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
        let reserved_or_private =
            bind.starts_with('_') || matches!(bind.as_str(), "func" | "command" | "help");
        let option = Self::is_option_name(name) && !reserved_or_private;
        let positional = is_identifier(&bind) && !reserved_or_private && !name.starts_with('-');
        if bind.is_empty() || (!option && !positional) {
            return Err(invalid_argument(name));
        }
        if flag && !option {
            return Err(HermesError::Validation(
                "boolean flags must be options".to_owned(),
            ));
        }
        if flag && (!choices.is_empty() || default.is_some() || kind != PluginCliArgKind::Text) {
            return Err(HermesError::Validation(
                "flags cannot declare values".to_owned(),
            ));
        }
        if optional && option {
            return Err(HermesError::Validation(
                "use optional only on a positional".to_owned(),
            ));
        }
        if repeat && !option {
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
            aliases: Vec::new(),
            hidden: false,
        })
    }

    /// Add aliases that all bind this argument's canonical destination.
    pub fn with_aliases(mut self, aliases: &[String]) -> HermesResult<Self> {
        if !Self::is_option_name(&self.name) {
            return Err(HermesError::Validation(
                "only an option can have aliases".to_owned(),
            ));
        }
        let mut forms = BTreeSet::from([self.name.clone()]);
        for alias in aliases {
            crate::plugin_sdk_cli::validate_cli_alias(alias)?;
            if !forms.insert(alias.clone()) {
                return Err(HermesError::Validation(format!(
                    "{} repeats an alias",
                    self.name
                )));
            }
        }
        self.aliases = aliases.to_vec();
        let negated = if self.flag && self.negatable {
            std::iter::once(&self.name)
                .chain(&self.aliases)
                .filter(|name| name.starts_with("--"))
                .count()
        } else {
            0
        };
        if self.forms().len() != 1 + self.aliases.len() + negated {
            return Err(HermesError::Validation(format!(
                "an alias of '{}' collides with its negated form",
                self.name
            )));
        }
        Ok(self)
    }

    /// Hide this option from help. Positionals cannot be hidden.
    pub fn hidden(mut self) -> HermesResult<Self> {
        if !Self::is_option_name(&self.name) {
            return Err(HermesError::Validation(
                "hide an option, not a positional".to_owned(),
            ));
        }
        self.hidden = true;
        Ok(self)
    }

    /// Whether this declaration is an option rather than a positional.
    pub fn is_option(&self) -> bool {
        Self::is_option_name(&self.name)
    }

    /// The `--no-<name>` form a negatable flag answers to.
    pub fn negated_form(&self) -> Option<String> {
        let bare = self.name.strip_prefix("--")?;
        (self.flag && self.negatable).then(|| format!("--no-{bare}"))
    }

    /// Every accepted spelling, including aliases and all long negated forms.
    pub fn forms(&self) -> Vec<String> {
        let mut forms = BTreeSet::from([self.name.clone()]);
        forms.extend(self.aliases.iter().cloned());
        if self.flag && self.negatable {
            for name in std::iter::once(&self.name).chain(&self.aliases) {
                if let Some(bare) = name.strip_prefix("--") {
                    forms.insert(format!("--no-{bare}"));
                }
            }
        }
        forms.into_iter().collect()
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
    /// Aliases replacing the last word of this action's invocation.
    pub aliases: Vec<String>,
    /// Whether the handler receives the caller's terminal capabilities.
    pub terminal: bool,
}

impl PluginCliAction {
    /// The name an argument or path segment binds to.
    fn bind_name(name: &str) -> String {
        name.strip_prefix("--")
            .or_else(|| name.strip_prefix('-'))
            .unwrap_or(name)
            .replace('-', "_")
    }

    /// Build one nested action from its command, subcommand path and arguments.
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
        let mut forms = BTreeSet::new();
        for spec in &arguments {
            let bind = Self::bind_name(&spec.name);
            if !bound.insert(bind) {
                return Err(HermesError::Validation(format!(
                    "CLI argument '{}' is declared twice",
                    spec.name
                )));
            }
            for form in spec.forms() {
                if !forms.insert(form.clone()) {
                    return Err(HermesError::Validation(format!(
                        "CLI option '{form}' is declared twice"
                    )));
                }
            }
        }
        Ok(Self {
            command: command.to_owned(),
            path: segments,
            description: description.to_owned(),
            arguments,
            handler: handler.to_owned(),
            aliases: Vec::new(),
            terminal: false,
        })
    }

    /// Declare aliases for this action's last path segment.
    pub fn with_aliases(mut self, aliases: &[String]) -> HermesResult<Self> {
        let mut names = BTreeSet::new();
        for alias in aliases {
            let bind = Self::bind_name(alias);
            if bind.is_empty() || !is_identifier(&bind) || alias.starts_with('-') {
                return Err(HermesError::Validation(format!(
                    "invalid CLI command alias: {alias}"
                )));
            }
            if !names.insert(alias.clone()) {
                return Err(HermesError::Validation(format!(
                    "CLI command alias '{alias}' is declared twice"
                )));
            }
        }
        self.aliases = aliases.to_vec();
        Ok(self)
    }

    /// Pass the calling process's terminal to this handler.
    pub fn with_caller_terminal(mut self) -> Self {
        self.terminal = true;
        self
    }

    /// The full invocation name (`backup list`).
    pub fn invocation(&self) -> String {
        let mut parts = vec![self.command.clone()];
        parts.extend(self.path.iter().cloned());
        parts.join(" ")
    }
}

/// Validate command-path aliases and inherited option namespaces in one action tree.
pub fn validate_cli_action_tree(actions: &[PluginCliAction]) -> HermesResult<()> {
    fn full_path(action: &PluginCliAction) -> String {
        action.invocation()
    }

    fn aliased_path(action: &PluginCliAction, alias: &str) -> String {
        let mut path = vec![action.command.clone()];
        path.extend(action.path.iter().cloned());
        if let Some(last) = path.last_mut() {
            alias.clone_into(last);
        }
        path.join(" ")
    }

    let mut paths = BTreeSet::new();
    let mut groups = BTreeSet::new();
    for action in actions {
        let full = full_path(action);
        if !paths.insert(full.clone()) {
            return Err(HermesError::Validation(format!(
                "CLI command '{full}' is declared twice"
            )));
        }
        for end in 0..=action.path.len() {
            let mut group = vec![action.command.clone()];
            group.extend(action.path.get(..end).unwrap_or_default().iter().cloned());
            groups.insert(group.join(" "));
        }
    }
    for action in actions {
        let leaf = action.path.last().unwrap_or(&action.command);
        if action.aliases.contains(leaf) {
            return Err(HermesError::Validation(format!(
                "CLI command '{}' repeats its alias",
                action.invocation()
            )));
        }
        for alias in &action.aliases {
            let path = aliased_path(action, alias);
            if groups.contains(&path) || !paths.insert(path.clone()) {
                return Err(HermesError::Validation(format!(
                    "CLI alias '{alias}' of '{}' is already a command",
                    action.invocation()
                )));
            }
        }
        for parent in actions {
            let proper_parent = parent.command == action.command
                && parent.path.len() < action.path.len()
                && action.path.starts_with(&parent.path);
            if !proper_parent {
                continue;
            }
            let inherited: BTreeSet<String> = parent
                .arguments
                .iter()
                .flat_map(PluginCliArgSpec::forms)
                .collect();
            for form in action.arguments.iter().flat_map(PluginCliArgSpec::forms) {
                if inherited.contains(&form) {
                    return Err(HermesError::Validation(format!(
                        "CLI option '{form}' repeats an argument of a parent command"
                    )));
                }
            }
        }
    }
    Ok(())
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
/// profile's `.env` - never at the host process's ambient home.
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

/// Whether an OAuth manifest must never name `name` as a credential source.
///
/// QQ settings remain valid declared secrets of the qqbot plugin, but another
/// manifest must not make Hermes send those values to an OAuth token endpoint.
fn is_hermes_owned_oauth_env(name: &str) -> bool {
    name.starts_with("QQ_") || name.starts_with("QQBOT_")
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
/// control characters - a NUL, CR or LF inside a scope would otherwise be able to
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
    } else if is_reserved_env_name(client_id_env) || is_hermes_owned_oauth_env(client_id_env) {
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
        } else if is_reserved_env_name(client_secret_env)
            || is_hermes_owned_oauth_env(client_secret_env)
        {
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
/// present another plugin's - or the core host's - client credentials as its own.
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

    /// A registry sharing `owners` with another consumer - typically
    /// [`PluginHostServices::secret_ownership`] - so the claims the host services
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
    /// The client's environment variable names are claimed for `plugin` first -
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
    /// Fails closed - `false`, never a refresh - for a revoked grant, a grant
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

/// Iterator over YAML 1.2 line breaks: `\r\n`, `\n`, and lone `\r`.
///
/// `str::lines` splits only on `\n` and `\r\n`, but YAML 1.2 (like `libyaml`)
/// treats every carriage return as a line break too. Splitting on lone `\r`
/// keeps a comment on one logical line from hiding the rest of the payload
/// from the depth scan and the line limit.
struct YamlLines<'a> {
    rest: &'a str,
}

impl<'a> Iterator for YamlLines<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        let rest = self.rest;
        if rest.is_empty() {
            return None;
        }
        let Some(index) = rest.find(['\r', '\n']) else {
            self.rest = "";
            return Some(rest);
        };
        // `\r\n` is one line break, never a break plus a blank line.
        let break_len = if rest[index..].starts_with("\r\n") {
            2
        } else {
            1
        };
        self.rest = &rest[index + break_len..];
        Some(&rest[..index])
    }
}

/// The logical lines of a YAML document: `\r\n`, `\n`, and lone `\r` all end
/// a line, matching YAML 1.2 and `libyaml`.
fn yaml_lines(text: &str) -> YamlLines<'_> {
    YamlLines { rest: text }
}

/// Whether `text` nests deeper than `limit` anywhere: flow brackets (`[`/`{`
/// outside quotes and comments) are counted across each document, compact
/// block-sequence `- ` (or `-\t`) chains on one line each add one level, and
/// block indentation is tracked with a monotonic indent stack - one level per
/// strictly deeper leading-space indent, never `indent / 2`. Quoted scalars
/// swallow line breaks, so the quote state, the escape flag, and the block
/// depth a scalar opened at carry across lines: a line that begins inside a
/// quote stays scalar content until the quote actually closes, and only then
/// are its remaining characters counted. A quoted scalar only opens at a
/// value, key, or item start - never right after plain scalar characters, so
/// an apostrophe inside a plain scalar stays content. A plain scalar swallows
/// line breaks too: it continues on every non-blank line more indented than
/// the block that owns it (on any line at all for a document-root scalar, and
/// never past a YAML 1.2 document marker), and while it runs a quote can only
/// open after the line's own `:` mapping separator ends the scalar - so the
/// leading `'` or `"` of a continuation line is plain content, never an
/// opening quote. A line ending in a block scalar header (`|` or `>` where a
/// node starts, with optional chomping and explicit indentation indicators)
/// opens a block scalar nested under the column of its owning key or item:
/// every following line indented at least as far as the first content line -
/// or past the parent column before any content is seen - is literal content,
/// scanned for neither quotes nor brackets, and any less-indented line ends
/// the scalar. A YAML 1.2 document marker (`---` or `...` at column 0) resets
/// the flow and block depth of the document it ends. A document may still
/// parse into a value deeper than `limit` (sequences at their parent key's
/// indent, say), so [`probe_manifest_in_place`] re-checks the parsed value
/// recursively.
fn yaml_exceeds_depth(text: &str, limit: usize) -> bool {
    let mut scan = YamlDepthScan::default();
    // Block indentation levels seen so far; the root sits at indent 0.
    let mut indents: Vec<usize> = vec![0];
    // Whether any block structure - a mapping indicator or a sequence
    // marker - has appeared since the current document started. Until one
    // does, a line ending on a plain token is a document-root scalar, which
    // every following line continues.
    let mut structured = false;
    for line in yaml_lines(text) {
        if scan.block_scalar_line(line) {
            continue;
        }
        // Per-line geometry: the post-strip remainder `rest` with the column
        // it starts at (`offset`), the compact sequence marker count with the
        // innermost dash column, and the parent indent a plain scalar
        // starting on the line belongs to.
        let mut rest = line;
        let mut markers = 0_usize;
        let mut last_dash = 0_usize;
        let mut parent = 0_usize;
        let mut continuation = false;
        // A line that begins inside a quoted scalar is scalar content all
        // the way to column 0: the indent stack, compact sequence markers,
        // and `#` comments stay inert until the quote actually closes, and
        // the depth is the one the scalar opened at (`base` unchanged).
        if !scan.in_single && !scan.in_double {
            if let Some(tail) = document_marker_tail(line) {
                // A YAML 1.2 document marker at column 0 ends the current
                // document: flow, block depth, and open scalar state start
                // over, and the rest of the marker line is still
                // depth-checked.
                scan.flow = 0;
                indents = vec![0];
                scan.plain_scalar = None;
                structured = false;
                (rest, markers, last_dash) = strip_sequence_markers(tail, line.len() - tail.len());
            } else {
                let body = line.trim_start_matches([' ', '\t']);
                let indent = line.len() - body.len();
                // An open plain scalar continues on a non-blank, non-comment
                // line more indented than its owner - on any line at all when
                // it owns the document root. Its content is still scanned
                // for flow, but a quote can only open after the line's own
                // `:` mapping separator ends the scalar, never at its start.
                if !body.is_empty()
                    && !body.starts_with('#')
                    && scan
                        .plain_scalar
                        .is_some_and(|owner| owner.continues(indent))
                {
                    continuation = true;
                    rest = body;
                } else {
                    (rest, markers, last_dash) = strip_sequence_markers(body, indent);
                    // Blank and comment-only lines never touch the indent
                    // stack; a bare `-` marker line still counts its level.
                    if markers == 0 && (rest.is_empty() || rest.starts_with('#')) {
                        continue;
                    }
                    // Pop levels shallower than or equal to this line's indent,
                    // then push a strictly deeper indent as one new nesting level.
                    while indents.len() > 1 && indents.last().is_some_and(|top| *top >= indent) {
                        indents.pop();
                    }
                    // The block a plain scalar starting on this line belongs
                    // to: the deepest level above the line's own indent.
                    parent = indents.last().copied().unwrap_or(0);
                    if indents.last().is_none_or(|top| *top < indent) {
                        indents.push(indent);
                    }
                }
            }
            // A marker line just reset the indent stack to the root, so both
            // branches share this formula for the active block depth.
            scan.base = (indents.len() - 1).saturating_add(markers);
            if scan.base > limit {
                return true;
            }
        }
        // Every branch leaves `rest` as a suffix of `line`, so this is the
        // column the scanned content starts at whatever shape the line took.
        let offset = line.len() - rest.len();
        if scan.scan_line(rest, limit, !continuation) {
            return true;
        }
        if !scan.in_single && !scan.in_double {
            if let Some(header) = block_scalar_header(rest) {
                // The line ends with a block scalar header: the column its
                // owning content (mapping key or sequence item) starts at is
                // the parent indent, and an explicit indentation indicator
                // digit counts from there. A bare sequence-item header (`- |`
                // with no mapping key before the indicator) is owned by the
                // dash itself, so its canonical content sits one column past
                // the dash - not past the indicator.
                let owner_column = if markers > 0 && rest.starts_with(['|', '>']) {
                    last_dash
                } else {
                    offset
                };
                scan.block_scalar = Some(BlockScalarMode {
                    parent: owner_column,
                    content_indent: header
                        .explicit_indent
                        .map(|digit| owner_column.saturating_add(digit)),
                });
                scan.plain_scalar = None;
            } else if scan.ends_plain {
                // The line ended on an open plain scalar: remember the block
                // that owns it - its key's column for a mapping value, the
                // innermost dash column for a sequence item, the parent
                // indent for a bare line, or the document root while no
                // structure has appeared yet. A continuation line keeps the
                // owner of the scalar it continued.
                if !continuation {
                    scan.plain_scalar = Some(if scan.saw_mapping_indicator {
                        PlainScalarOwner::Block(offset)
                    } else if markers > 0 {
                        PlainScalarOwner::Block(last_dash)
                    } else if !structured {
                        PlainScalarOwner::Root
                    } else {
                        PlainScalarOwner::Block(parent)
                    });
                }
            } else {
                scan.plain_scalar = None;
            }
            structured |= markers > 0 || scan.saw_mapping_indicator;
        } else {
            // The line ends inside a quoted scalar: the quote carries the
            // newline, so no plain scalar is open.
            scan.plain_scalar = None;
        }
    }
    false
}

/// The block a multi-line plain scalar belongs to. A document-root scalar
/// (libyaml keeps its block indent at -1) continues on any line, while a
/// scalar owned by a block at some column continues only on strictly deeper
/// lines.
#[derive(Clone, Copy)]
enum PlainScalarOwner {
    /// The scalar is the whole document so far: any non-blank, non-marker
    /// line continues it.
    Root,
    /// The scalar belongs to the block starting at `usize` (a mapping key,
    /// a sequence dash, or a bare line's parent): only lines indented past
    /// that column continue it.
    Block(usize),
}

impl PlainScalarOwner {
    /// Whether a line indented `indent` continues a plain scalar owned by
    /// `self`.
    fn continues(self, indent: usize) -> bool {
        match self {
            Self::Root => true,
            Self::Block(owner) => indent > owner,
        }
    }
}

/// Open block scalar state: `parent` is the column the scalar's owning
/// content (the mapping key or sequence item the header follows) starts at,
/// and `content_indent` is the explicit or auto-detected indentation of the
/// content itself. A line indented past `parent` before any content is seen,
/// or at least as far as `content_indent` once it is, is literal content; any
/// less-indented line ends the scalar.
#[derive(Clone, Copy)]
struct BlockScalarMode {
    parent: usize,
    content_indent: Option<usize>,
}

/// Per-line scan state of [`yaml_exceeds_depth`]. A quoted scalar swallows
/// line breaks, so its open-quote flags, its escape flag, the flow depth, and
/// the block depth (`base`) it opened at survive the newline; a block scalar
/// keeps every more-indented line as literal content instead of scanning it;
/// a plain scalar keeps its owning block across the newline so a continuation
/// line's leading quote stays plain content.
#[allow(clippy::struct_excessive_bools)]
#[derive(Default)]
struct YamlDepthScan {
    in_single: bool,
    in_double: bool,
    escaped: bool,
    flow: usize,
    base: usize,
    block_scalar: Option<BlockScalarMode>,
    plain_scalar: Option<PlainScalarOwner>,
    /// Set by [`Self::scan_line`]: the line ended on an open plain token,
    /// outside quotes and flow.
    ends_plain: bool,
    /// Set by [`Self::scan_line`]: the line contained a `:` or `?` mapping
    /// indicator.
    saw_mapping_indicator: bool,
}

impl YamlDepthScan {
    /// Consume `line` as open block scalar content: blank lines stay, and a
    /// non-blank line is literal content while it is indented at least as far
    /// as the scalar's detected content indent - or, before any content has
    /// been seen, deeper than the parent block that owns the scalar. Anything
    /// else - a column-0 document marker included - ends the scalar so that
    /// line is scanned normally.
    fn block_scalar_line(&mut self, line: &str) -> bool {
        let Some(mode) = self.block_scalar else {
            return false;
        };
        let body = line.trim_start_matches([' ', '\t']);
        let indent = line.len() - body.len();
        if body.is_empty() {
            return true;
        }
        if document_marker_tail(line).is_some() {
            self.block_scalar = None;
            return false;
        }
        let min_indent = mode
            .content_indent
            .unwrap_or_else(|| mode.parent.saturating_add(1));
        if indent >= min_indent {
            if mode.content_indent.is_none() {
                self.block_scalar = Some(BlockScalarMode {
                    content_indent: Some(indent),
                    ..mode
                });
            }
            return true;
        }
        self.block_scalar = None;
        false
    }

    /// Scan one line's content for flow brackets past `limit`. A quoted
    /// scalar only opens where YAML 1.2 allows one to start - at content
    /// start, or after a mapping separator, a flow boundary, a sequence
    /// marker, or a tag - never right after plain scalar characters, so an
    /// apostrophe inside a plain scalar (`it's`) stays plain content. A
    /// plain-scalar continuation line is content all the way to its own `:`
    /// separator, so `allow_quote_start` is false for it.
    fn scan_line(&mut self, rest: &str, limit: usize, allow_quote_start: bool) -> bool {
        let mut previous = '\0';
        // A line beginning inside a quote - or inside a plain scalar
        // continuation - is scalar content until the quote closes, so a new
        // scalar cannot start there either.
        let mut can_start_quote = allow_quote_start && !self.in_single && !self.in_double;
        let mut plain_token = false;
        self.ends_plain = false;
        self.saw_mapping_indicator = false;
        let mut chars = rest.chars().peekable();
        while let Some(ch) = chars.next() {
            if self.in_single {
                if self.step_single_quote(ch, &mut chars) {
                    previous = '\'';
                    can_start_quote = false;
                }
                continue;
            }
            if self.in_double {
                if self.step_double_quote(ch) {
                    previous = '"';
                    can_start_quote = false;
                }
                continue;
            }
            let ends_token = chars.peek().is_none_or(|next| matches!(next, ' ' | '\t'));
            match ch {
                ' ' | '\t' => {}
                '#' if previous.is_whitespace() || previous == '\0' => break,
                '\'' | '"' if can_start_quote => {
                    if ch == '\'' {
                        self.in_single = true;
                    } else {
                        self.in_double = true;
                    }
                    can_start_quote = false;
                }
                '!' if can_start_quote => {
                    // A tag's characters are consumed whole: quotes and
                    // brackets inside the tag belong to it, and a scalar may
                    // only start after the whitespace that ends the tag.
                    while chars.peek().is_some_and(|next| !matches!(next, ' ' | '\t')) {
                        let _ = chars.next();
                    }
                }
                '[' | '{' => {
                    self.flow += 1;
                    can_start_quote = true;
                    plain_token = false;
                    if self.flow + self.base > limit {
                        return true;
                    }
                }
                ']' | '}' => {
                    self.flow = self.flow.saturating_sub(1);
                    can_start_quote = false;
                    plain_token = false;
                }
                ',' if self.flow > 0 => {
                    can_start_quote = true;
                    plain_token = false;
                }
                ':' if ends_token || (self.flow > 0 && !plain_token) => {
                    can_start_quote = true;
                    plain_token = false;
                    self.saw_mapping_indicator = true;
                }
                '?' if can_start_quote && (self.flow > 0 || ends_token) => {
                    plain_token = false;
                    self.saw_mapping_indicator = true;
                }
                '-' if can_start_quote && self.flow == 0 && ends_token => {
                    plain_token = false;
                }
                _ => {
                    can_start_quote = false;
                    plain_token = true;
                }
            }
            previous = ch;
        }
        // The line ended on an open plain scalar token only outside quotes
        // and flow; a quote or a flow collection carries the newline instead.
        self.ends_plain = plain_token && self.flow == 0 && !self.in_single && !self.in_double;
        // A trailing `\` at the end of a line escapes the line break itself
        // in a double-quoted scalar (YAML 1.2), so the escape flag never
        // carries into the first character of the next line.
        self.escaped = false;
        false
    }

    /// Step one character of an open single-quoted scalar; returns whether
    /// the quote closed on this character.
    fn step_single_quote(&mut self, ch: char, chars: &mut Peekable<Chars<'_>>) -> bool {
        if ch != '\'' {
            return false;
        }
        if chars.peek() == Some(&'\'') {
            // A doubled single quote is an escaped quote, not a closing one:
            // the scalar continues.
            let _ = chars.next();
            return false;
        }
        self.in_single = false;
        true
    }

    /// Step one character of an open double-quoted scalar; returns whether
    /// the quote closed on this character.
    fn step_double_quote(&mut self, ch: char) -> bool {
        if self.escaped {
            self.escaped = false;
        } else if ch == '\\' {
            self.escaped = true;
        } else if ch == '"' {
            self.in_double = false;
            return true;
        }
        false
    }
}

/// Returns the remainder of `line` after a YAML 1.2 document marker (`---`
/// or `...`) at column 0 - and only when the marker is followed by the end
/// of the line, a space, or a tab - else `None`.
fn document_marker_tail(line: &str) -> Option<&str> {
    let tail = line
        .strip_prefix("---")
        .or_else(|| line.strip_prefix("..."))?;
    if tail.is_empty() || tail.starts_with(' ') || tail.starts_with('\t') {
        Some(tail)
    } else {
        None
    }
}

/// Cuts `rest` at the first `#` that starts a YAML comment: one preceded by
/// whitespace, or sitting at the very start of the content.
fn strip_trailing_yaml_comment(rest: &str) -> &str {
    let mut previous = '\0';
    for (index, ch) in rest.char_indices() {
        if ch == '#' && (previous == '\0' || previous.is_whitespace()) {
            return &rest[..index];
        }
        previous = ch;
    }
    rest
}

/// A parsed YAML 1.2 block scalar header: the `|` or `>` indicator with its
/// optional explicit indentation indicator digit (`1`-`9`).
#[derive(Clone, Copy)]
struct BlockScalarHeader {
    explicit_indent: Option<usize>,
}

/// Parses a YAML 1.2 block scalar header at the end of `rest`: a `|` or `>`
/// indicator with at most one chomping (`+`/`-`) and one indentation (`1`-`9`)
/// indicator in either order, and nothing after it but trailing whitespace or
/// a trailing comment. The indicator must sit where a node starts - at the
/// content start, or directly after a `:` or `?` mapping separator followed by
/// whitespace - so a trailing `|` inside plain scalar text (`x |`) is plain
/// content, never a header.
fn block_scalar_header(rest: &str) -> Option<BlockScalarHeader> {
    let content = strip_trailing_yaml_comment(rest).trim_end();
    let chars: Vec<char> = content.chars().collect();
    // At most one chomping and one indentation indicator may follow the
    // header character, in either order (`|-`, `|2`, `|-2`, `|2-`).
    let mut index = chars.len();
    let (mut signs, mut digits) = (0_usize, 0_usize);
    let mut explicit_indent = None;
    while index > 0 && signs + digits < 2 {
        match chars[index - 1] {
            '+' | '-' if signs == 0 => signs += 1,
            digit @ '1'..='9' if digits == 0 => {
                digits += 1;
                explicit_indent = digit.to_digit(10).and_then(|d| usize::try_from(d).ok());
            }
            _ => break,
        }
        index -= 1;
    }
    if index == 0 || !matches!(chars[index - 1], '|' | '>') {
        return None;
    }
    // Everything between the indicator and the previous token may only be
    // whitespace after a `:` or `?` mapping separator (a separator directly
    // against the indicator, like `key:|`, is plain text), or nothing at all
    // when the indicator opens the node itself.
    let indicator = index - 1;
    let mut prefix = indicator;
    while prefix > 0 && matches!(chars[prefix - 1], ' ' | '\t') {
        prefix -= 1;
    }
    if prefix == 0 || (prefix < indicator && matches!(chars[prefix - 1], ':' | '?')) {
        return Some(BlockScalarHeader { explicit_indent });
    }
    None
}

/// Strips leading spaces and tabs, then compact block-sequence markers
/// (`- `, `-\t`, or a bare `-`) from `rest`, returning the remainder, the
/// marker count - each marker nests one level deeper on its line - and the
/// column of the innermost marker, with `base` the column `rest` starts at.
fn strip_sequence_markers(mut rest: &str, base: usize) -> (&str, usize, usize) {
    let start_len = rest.len();
    let mut markers = 0_usize;
    let mut last_dash = 0_usize;
    rest = rest.trim_start_matches([' ', '\t']);
    while rest == "-" || rest.starts_with("- ") || rest.starts_with("-\t") {
        markers += 1;
        last_dash = base + start_len - rest.len();
        rest = rest
            .strip_prefix("- ")
            .or_else(|| rest.strip_prefix("-\t"))
            .unwrap_or("")
            .trim_start_matches([' ', '\t']);
    }
    (rest, markers, last_dash)
}

/// Whether `value` nests deeper than `limit`: the exact post-parse check that
/// backs the per-line heuristic of [`yaml_exceeds_depth`]. Depth counts nested
/// containers - a sequence or mapping at the limit's last level is fine, one
/// more nested container is not - and a tagged value counts as one nesting
/// level of its own, so arbitrarily nested tags (`!a !b !c ...`) are bounded
/// exactly like tagged containers.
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
        serde_yaml_ng::Value::Tagged(tagged) => {
            limit == 0 || yaml_value_exceeds_depth(&tagged.value, limit.saturating_sub(1))
        }
        _ => false,
    }
}

/// Parse a plugin manifest in place with the loader's own fail-closed reader.
///
/// The probe reads the manifest through the bounded, symlink-refusing reader,
/// rejects YAML aliases and anchors, bounds the nesting depth, and parses with the
/// loader's YAML parser - so integer keys and dates survive and `ctx.manifest`
/// matches what a normal load sees. JSON manifests parse through the same bounds.
pub fn probe_manifest_in_place(path: &Path) -> HermesResult<serde_yaml_ng::Value> {
    let bytes = read_file_bounded(path, MAX_PLUGIN_MANIFEST_BYTES, "plugin manifest")?;
    let text = std::str::from_utf8(&bytes).map_err(|_| {
        HermesError::Serialization(format!("plugin manifest '{}' is not UTF-8", path.display()))
    })?;
    reject_yaml_aliases(text)?;
    if yaml_lines(text).count() > MAX_PLUGIN_MANIFEST_LINES {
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
/// length-prefixed relative path, a kind tag and - for regular files - the bounded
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
    /// unchanged, otherwise run `import` once - without holding the cache lock -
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
/// `__`, so two distinct labels can never collapse into one base name - and one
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
/// marks - or keeps serving - a provider another folder provides; a second folder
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
/// retiring load can no longer queue cleanups - so retirement always terminates once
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
    /// at once - a reload without an unload drops it.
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
            // accounting is preserved so its `end_cleanup` succeeds cleanly - but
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
    /// caller releases them at once - they no longer wait for a replacement unload.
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
    /// stays retiring until the last cleanup of the load returns - including one that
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
    /// host's global in-flight budget is exhausted - across every load - so repeated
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
    /// its ctx - config, secrets and services keep working until its cleanup ends -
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
    /// retiring load's registration calls are refused like every other registration -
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
/// names - an instance whose claimed `(module, type)` is not registered is refused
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
/// Each `(hook, callback)` pair may be declared once - a duplicate declaration would
/// silently double-deliver events - and hook names must be canonical.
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
/// Every lookup - policy checks, file-policy checks, speech factory voices,
/// companion provider scans, catalog, session, routing, HTTP and model fact lookups,
/// task identity, auxiliary model routing and event callbacks - is bound to the live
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
    /// the plugin, otherwise the profile's current name - refused once none leads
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
    /// credentials reach the policy. Refusals never echo the raw URL - a request URL
    /// can carry tokens, so errors name the problem, not the URL. A backend refusal
    /// fails closed to the fixed, bounded message `fetch denied by policy`: a backend
    /// reason may quote the requested URL - its query parameters included - or leak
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
    /// when the secret is read - there is no window in which another plugin could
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

// ── Model facts, pricing and profile command prefixes ──────────────────────────────

/// Every reasoning level the core accepts in configuration and routes.
///
/// The ordering follows the upstream SDK's weakest-to-strongest declaration. The
/// parser is deliberately strict: only the canonical lowercase spelling is accepted,
/// so a typo or a locale-dependent case fold can never select a different budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PluginReasoningEffort {
    /// Disable reasoning.
    #[serde(rename = "none")]
    None,
    /// Use the smallest supported reasoning budget.
    #[serde(rename = "minimal")]
    Minimal,
    /// Use a low reasoning budget.
    #[serde(rename = "low")]
    Low,
    /// Use a medium reasoning budget.
    #[serde(rename = "medium")]
    Medium,
    /// Use a high reasoning budget.
    #[serde(rename = "high")]
    High,
    /// Use the extra-high reasoning budget.
    #[serde(rename = "xhigh")]
    XHigh,
    /// Use the provider's ultra reasoning mode.
    #[serde(rename = "ultra")]
    Ultra,
    /// Keep reasoning enabled for the provider's persistent mode.
    #[serde(rename = "persistent")]
    Persistent,
}

impl PluginReasoningEffort {
    /// Every accepted effort, weakest first.
    pub const ALL: [Self; 8] = [
        Self::None,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
        Self::Ultra,
        Self::Persistent,
    ];

    /// The canonical wire spelling of this effort.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Ultra => "ultra",
            Self::Persistent => "persistent",
        }
    }

    /// Parse an exact canonical effort spelling.
    ///
    /// Whitespace, non-ASCII text and non-canonical casing are refused rather than
    /// normalized, keeping an explicit SDK setting unambiguous.
    pub fn parse(value: &str) -> HermesResult<Self> {
        match value {
            "none" => Ok(Self::None),
            "minimal" => Ok(Self::Minimal),
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::XHigh),
            "ultra" => Ok(Self::Ultra),
            "persistent" => Ok(Self::Persistent),
            _ => Err(HermesError::Validation(format!(
                "unknown reasoning effort: {value}"
            ))),
        }
    }
}

impl fmt::Display for PluginReasoningEffort {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl std::str::FromStr for PluginReasoningEffort {
    type Err = HermesError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::parse(value)
    }
}

impl TryFrom<&str> for PluginReasoningEffort {
    type Error = HermesError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Self::parse(value)
    }
}

impl TryFrom<String> for PluginReasoningEffort {
    type Error = HermesError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value)
    }
}

/// Validate one non-negative, finite dollar amount.
fn validate_usd_amount(value: f64, what: &str) -> HermesResult<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(HermesError::Validation(format!(
            "{what} must be a finite, non-negative number of US dollars"
        )));
    }
    Ok(())
}

/// Per-token-kind cost of one model call, in US dollars.
///
/// Every component is optional: a kind the call did not use stays `None`. Values
/// are validated as finite, non-negative dollar amounts by [`Self::new`], the
/// deserializer and every pricing helper. A direct struct literal is checked by
/// [`Self::validate`] before any amount is summed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
#[allow(clippy::struct_field_names)] // the upstream SDK names every component with a `_usd` suffix
pub struct UsageCostBreakdown {
    /// Cost of uncached input tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_usd: Option<f64>,
    /// Cost of output tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_usd: Option<f64>,
    /// Cost of prompt-cache read tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_usd: Option<f64>,
    /// Cost of prompt-cache write tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_usd: Option<f64>,
    /// Cost attributed to reasoning tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_usd: Option<f64>,
}

impl UsageCostBreakdown {
    /// Construct a validated breakdown.
    pub fn new(
        input_usd: Option<f64>,
        output_usd: Option<f64>,
        cache_read_usd: Option<f64>,
        cache_write_usd: Option<f64>,
        reasoning_usd: Option<f64>,
    ) -> HermesResult<Self> {
        let breakdown = Self {
            input_usd,
            output_usd,
            cache_read_usd,
            cache_write_usd,
            reasoning_usd,
        };
        breakdown.validate()?;
        Ok(breakdown)
    }

    /// Whether no token kind carries a cost.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.input_usd.is_none()
            && self.output_usd.is_none()
            && self.cache_read_usd.is_none()
            && self.cache_write_usd.is_none()
            && self.reasoning_usd.is_none()
    }

    /// Reject a non-finite, negative or overflowing breakdown.
    pub fn validate(&self) -> HermesResult<()> {
        for (what, value) in [
            ("input cost", self.input_usd),
            ("output cost", self.output_usd),
            ("cache-read cost", self.cache_read_usd),
            ("cache-write cost", self.cache_write_usd),
            ("reasoning cost", self.reasoning_usd),
        ] {
            if let Some(value) = value {
                validate_usd_amount(value, what)?;
            }
        }
        self.checked_total().ok_or_else(|| {
            HermesError::Validation(
                "cost breakdown total must be a finite, non-negative number of US dollars"
                    .to_owned(),
            )
        })?;
        Ok(())
    }

    /// Add up the present components, failing closed if the sum overflows.
    fn checked_total(&self) -> Option<f64> {
        let mut total = 0.0;
        for value in [
            self.input_usd,
            self.output_usd,
            self.cache_read_usd,
            self.cache_write_usd,
            self.reasoning_usd,
        ]
        .into_iter()
        .flatten()
        {
            total += value;
            if !total.is_finite() {
                return None;
            }
        }
        Some(total)
    }

    /// The validated sum of every present component.
    ///
    /// `None` means the breakdown is invalid or its sum overflowed; use
    /// [`Self::validate`] to distinguish the cases without summing again.
    #[must_use]
    pub fn total_usd(&self) -> Option<f64> {
        self.validate().ok()?;
        self.checked_total()
    }
}

impl<'de> Deserialize<'de> for UsageCostBreakdown {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Default, Deserialize)]
        #[serde(default, deny_unknown_fields)]
        #[allow(clippy::struct_field_names)] // wire fields all end in `_usd`
        struct Wire {
            input_usd: Option<f64>,
            output_usd: Option<f64>,
            cache_read_usd: Option<f64>,
            cache_write_usd: Option<f64>,
            reasoning_usd: Option<f64>,
        }

        let wire = Wire::deserialize(deserializer)?;
        Self::new(
            wire.input_usd,
            wire.output_usd,
            wire.cache_read_usd,
            wire.cache_write_usd,
            wire.reasoning_usd,
        )
        .map_err(serde::de::Error::custom)
    }
}

/// Token counts used to price one model call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[allow(clippy::struct_field_names)] // the upstream token-count buckets all end in `_tokens`
pub struct UsageTokens {
    /// Uncached prompt tokens.
    #[serde(default)]
    pub input_tokens: u64,
    /// Completion tokens.
    #[serde(default)]
    pub output_tokens: u64,
    /// Prompt-cache read tokens.
    #[serde(default)]
    pub cache_read_tokens: u64,
    /// Prompt-cache write tokens.
    #[serde(default)]
    pub cache_write_tokens: u64,
    /// Reasoning tokens reported separately from output.
    #[serde(default)]
    pub reasoning_tokens: u64,
}

impl UsageTokens {
    /// Construct token counts.
    #[must_use]
    pub const fn new(
        input_tokens: u64,
        output_tokens: u64,
        cache_read_tokens: u64,
        cache_write_tokens: u64,
        reasoning_tokens: u64,
    ) -> Self {
        Self {
            input_tokens,
            output_tokens,
            cache_read_tokens,
            cache_write_tokens,
            reasoning_tokens,
        }
    }
}

impl From<hermes_core::TokenUsage> for UsageTokens {
    fn from(usage: hermes_core::TokenUsage) -> Self {
        Self {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            cache_read_tokens: usage.cache_read_tokens,
            cache_write_tokens: usage.cache_write_tokens,
            reasoning_tokens: usage.reasoning_tokens,
        }
    }
}

/// Alias matching the SDK's token-usage terminology.
pub type PluginTokenUsage = UsageTokens;

/// Alias emphasizing that this type holds token counts, not rates.
pub type TokenCounts = UsageTokens;

/// Per-million-token rates in US dollars.
///
/// A missing rate means that token kind is unpriced for the route. If a call used
/// that kind, [`UsageCost::from_tokens`] returns `None` rather than treating the
/// missing price as zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
#[allow(clippy::struct_field_names)] // the upstream rate buckets all end in `_usd_per_million`
pub struct UsageTokenRates {
    /// Uncached input cost per million tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_usd_per_million: Option<f64>,
    /// Output cost per million tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_usd_per_million: Option<f64>,
    /// Prompt-cache read cost per million tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_usd_per_million: Option<f64>,
    /// Prompt-cache write cost per million tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_usd_per_million: Option<f64>,
    /// Reasoning cost per million tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_usd_per_million: Option<f64>,
}

impl UsageTokenRates {
    /// Construct validated per-million-token rates.
    pub fn new(
        input_usd_per_million: Option<f64>,
        output_usd_per_million: Option<f64>,
        cache_read_usd_per_million: Option<f64>,
        cache_write_usd_per_million: Option<f64>,
        reasoning_usd_per_million: Option<f64>,
    ) -> HermesResult<Self> {
        let rates = Self {
            input_usd_per_million,
            output_usd_per_million,
            cache_read_usd_per_million,
            cache_write_usd_per_million,
            reasoning_usd_per_million,
        };
        rates.validate()?;
        Ok(rates)
    }

    /// Reject non-finite or negative rates.
    pub fn validate(&self) -> HermesResult<()> {
        for (what, value) in [
            ("input rate", self.input_usd_per_million),
            ("output rate", self.output_usd_per_million),
            ("cache-read rate", self.cache_read_usd_per_million),
            ("cache-write rate", self.cache_write_usd_per_million),
            ("reasoning rate", self.reasoning_usd_per_million),
        ] {
            if let Some(value) = value {
                validate_usd_amount(value, what)?;
            }
        }
        Ok(())
    }
}

impl<'de> Deserialize<'de> for UsageTokenRates {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Default, Deserialize)]
        #[serde(default, deny_unknown_fields)]
        #[allow(clippy::struct_field_names)] // wire fields all end in `_usd_per_million`
        struct Wire {
            input_usd_per_million: Option<f64>,
            output_usd_per_million: Option<f64>,
            cache_read_usd_per_million: Option<f64>,
            cache_write_usd_per_million: Option<f64>,
            reasoning_usd_per_million: Option<f64>,
        }

        let wire = Wire::deserialize(deserializer)?;
        Self::new(
            wire.input_usd_per_million,
            wire.output_usd_per_million,
            wire.cache_read_usd_per_million,
            wire.cache_write_usd_per_million,
            wire.reasoning_usd_per_million,
        )
        .map_err(serde::de::Error::custom)
    }
}

/// Alias for [`UsageTokenRates`].
pub type UsageRates = UsageTokenRates;

/// Alias emphasizing that these are token rates rather than fixed call fees.
pub type TokenRates = UsageTokenRates;

/// Price of one model call in US dollars.
///
/// `total_usd` is validated as finite and non-negative. The optional breakdown
/// names the token kinds that made up the total; when present it is validated
/// independently and its finite sum may be used for display.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct UsageCost {
    /// Total call cost in US dollars.
    pub total_usd: f64,
    /// Optional per-token-kind breakdown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub breakdown: Option<UsageCostBreakdown>,
}

impl UsageCost {
    /// Construct a validated call cost.
    pub fn new(total_usd: f64, breakdown: Option<UsageCostBreakdown>) -> HermesResult<Self> {
        let cost = Self {
            total_usd,
            breakdown,
        };
        cost.validate()?;
        Ok(cost)
    }

    /// Reject a non-finite, negative or overflowing cost or breakdown.
    pub fn validate(&self) -> HermesResult<()> {
        validate_usd_amount(self.total_usd, "total cost")?;
        if let Some(breakdown) = self.breakdown {
            breakdown.validate()?;
            breakdown.total_usd().ok_or_else(|| {
                HermesError::Validation(
                    "cost breakdown total must be a finite, non-negative number of US dollars"
                        .to_owned(),
                )
            })?;
        }
        Ok(())
    }

    /// Price token counts with explicit per-million-token rates.
    ///
    /// Returns `None` when a used token kind has no rate, when a count/rate
    /// calculation overflows, or when the rates themselves are invalid. This is
    /// the fail-closed primitive used after a route has been matched to explicit
    /// pricing; it never guesses another route's rate.
    #[allow(clippy::cast_precision_loss)] // token counts above 2^53 are still bounded by the finite check below
    #[must_use]
    pub fn from_tokens(usage: &UsageTokens, rates: &UsageTokenRates) -> Option<Self> {
        rates.validate().ok()?;
        for (tokens, rate) in [
            (usage.input_tokens, rates.input_usd_per_million),
            (usage.output_tokens, rates.output_usd_per_million),
            (usage.cache_read_tokens, rates.cache_read_usd_per_million),
            (usage.cache_write_tokens, rates.cache_write_usd_per_million),
            (usage.reasoning_tokens, rates.reasoning_usd_per_million),
        ] {
            if tokens > 0 && rate.is_none() {
                return None;
            }
        }

        let amount = |tokens: u64, rate: f64| {
            let amount = tokens as f64 * rate / 1_000_000.0;
            amount.is_finite().then_some(amount)
        };
        let input_usd = if usage.input_tokens == 0 {
            None
        } else {
            Some(amount(usage.input_tokens, rates.input_usd_per_million?)?)
        };
        let output_usd = if usage.output_tokens == 0 {
            None
        } else {
            Some(amount(usage.output_tokens, rates.output_usd_per_million?)?)
        };
        let cache_read_usd = if usage.cache_read_tokens == 0 {
            None
        } else {
            Some(amount(
                usage.cache_read_tokens,
                rates.cache_read_usd_per_million?,
            )?)
        };
        let cache_write_usd = if usage.cache_write_tokens == 0 {
            None
        } else {
            Some(amount(
                usage.cache_write_tokens,
                rates.cache_write_usd_per_million?,
            )?)
        };
        let reasoning_usd = if usage.reasoning_tokens == 0 {
            None
        } else {
            Some(amount(
                usage.reasoning_tokens,
                rates.reasoning_usd_per_million?,
            )?)
        };
        let breakdown = UsageCostBreakdown {
            input_usd,
            output_usd,
            cache_read_usd,
            cache_write_usd,
            reasoning_usd,
        };
        let total_usd = breakdown.checked_total()?;
        let breakdown = (!breakdown.is_empty()).then_some(breakdown);
        Self::new(total_usd, breakdown).ok()
    }

    /// Alias for [`Self::from_tokens`].
    #[must_use]
    pub fn priced(usage: &UsageTokens, rates: &UsageTokenRates) -> Option<Self> {
        Self::from_tokens(usage, rates)
    }

    /// Price a core token-usage record with explicit rates.
    #[must_use]
    pub fn from_token_usage(
        usage: &hermes_core::TokenUsage,
        rates: &UsageTokenRates,
    ) -> Option<Self> {
        Self::from_tokens(&UsageTokens::from(*usage), rates)
    }
}

impl<'de> Deserialize<'de> for UsageCost {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Wire {
            total_usd: f64,
            #[serde(default)]
            breakdown: Option<UsageCostBreakdown>,
        }

        let wire = Wire::deserialize(deserializer)?;
        Self::new(wire.total_usd, wire.breakdown).map_err(serde::de::Error::custom)
    }
}

/// One explicitly named and priced model route.
///
/// A bare `custom` route must match both an entry and its exact configured
/// endpoint; provider/model names alone never borrow pricing from an unrelated
/// endpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PricedModelRoute {
    /// Provider name as the caller spells it.
    pub provider: String,
    /// Model identifier this entry prices.
    pub model: String,
    /// Exact endpoint this entry prices, when the route has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// Per-million-token rates for this route.
    pub rates: UsageTokenRates,
}

impl PricedModelRoute {
    /// Construct a named route entry.
    pub fn new(
        provider: impl Into<String>,
        model: impl Into<String>,
        base_url: Option<String>,
        rates: UsageTokenRates,
    ) -> HermesResult<Self> {
        let provider = provider.into().trim().to_owned();
        let model = model.into().trim().to_owned();
        if provider.is_empty() || provider.chars().any(char::is_control) {
            return Err(HermesError::Validation(
                "a priced route needs a control-free provider name".to_owned(),
            ));
        }
        if model.is_empty() || model.chars().any(char::is_control) {
            return Err(HermesError::Validation(
                "a priced route needs a control-free model name".to_owned(),
            ));
        }
        let base_url = match base_url {
            Some(url) => {
                let url = url.trim().to_owned();
                if url.is_empty() || url.chars().any(char::is_control) {
                    return Err(HermesError::Validation(
                        "a priced route endpoint must be non-empty and control-free".to_owned(),
                    ));
                }
                Some(url)
            }
            None => None,
        };
        rates.validate()?;
        Ok(Self {
            provider,
            model,
            base_url,
            rates,
        })
    }

    fn matches(&self, provider: &str, model: &str, base_url: Option<&str>) -> bool {
        self.provider.eq_ignore_ascii_case(provider.trim())
            && self.model.eq_ignore_ascii_case(model.trim())
            && normalized_pricing_url(self.base_url.as_deref()) == normalized_pricing_url(base_url)
    }
}

/// Normalize an endpoint only for exact pricing-entry comparison.
fn normalized_pricing_url(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| value.trim_end_matches('/').to_owned())
}

/// Explicitly priced routes a model service may use.
///
/// The book is allowlist-only. A lookup that does not find an exact provider,
/// model and endpoint match is unpriced; it never falls back to a similarly named
/// provider or to another endpoint.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelPricingBook {
    entries: Vec<PricedModelRoute>,
}

impl ModelPricingBook {
    /// Construct a book from explicit route entries.
    #[must_use]
    pub fn new(entries: Vec<PricedModelRoute>) -> Self {
        Self { entries }
    }

    /// Add one explicit route entry.
    pub fn add(&mut self, entry: PricedModelRoute) {
        self.entries.push(entry);
    }

    /// Builder form of [`Self::add`].
    #[must_use]
    pub fn with_entry(mut self, entry: PricedModelRoute) -> Self {
        self.add(entry);
        self
    }

    /// The explicit route entries.
    #[must_use]
    pub fn entries(&self) -> &[PricedModelRoute] {
        &self.entries
    }

    /// Whether the book contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The exact rates for `(provider, model, endpoint)`, if an entry matches.
    #[must_use]
    pub fn rates_for(
        &self,
        provider: &str,
        model: &str,
        base_url: Option<&str>,
    ) -> Option<&UsageTokenRates> {
        self.entries
            .iter()
            .find(|entry| entry.matches(provider, model, base_url))
            .map(|entry| &entry.rates)
    }

    /// Price one call from an explicit exact route match.
    ///
    /// A bare custom route without an endpoint is always unpriced, even if a
    /// matching entry exists: such a route could have been served anywhere.
    /// Every spelling that canonicalizes to `custom` - `ollama`, `local`,
    /// `vllm` - is refused the same way; only a distinct named provider or a
    /// pinned endpoint can be priced.
    #[must_use]
    pub fn usage_cost(
        &self,
        provider: &str,
        model: &str,
        base_url: Option<&str>,
        usage: &UsageTokens,
    ) -> Option<UsageCost> {
        let provider = provider.trim();
        if provider.is_empty() {
            return None;
        }
        if canonical_provider_id(provider) == "custom" && normalized_pricing_url(base_url).is_none()
        {
            return None;
        }
        let rates = self.rates_for(provider, model, base_url)?;
        rates.validate().ok()?;
        UsageCost::from_tokens(usage, rates)
    }

    /// Alias for [`Self::usage_cost`].
    #[must_use]
    pub fn priced_usage_cost(
        &self,
        provider: &str,
        model: &str,
        base_url: Option<&str>,
        usage: &UsageTokens,
    ) -> Option<UsageCost> {
        self.usage_cost(provider, model, base_url, usage)
    }
}

/// The provider and model a conversation route uses, plus its certain public endpoint.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRoute {
    /// Canonical or runtime-named provider.
    pub provider: String,
    /// Model identifier on that provider.
    pub model: String,
    /// Public HTTP endpoint, empty whenever runtime selection is uncertain.
    #[serde(default)]
    pub base_url: String,
}

/// One provider available to a profile's model picker.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderRow {
    /// Stable provider identifier.
    pub id: String,
    /// Human-readable provider label.
    pub label: String,
    /// Whether this is a user-defined endpoint rather than a registered provider.
    #[serde(default)]
    pub custom: bool,
    /// Public custom endpoint, without credentials, query, or fragment.
    #[serde(default)]
    pub base_url: String,
    /// Whether access uses account sign-in rather than a direct API key.
    #[serde(default)]
    pub sign_in: bool,
    /// Number of models the picker lists.
    #[serde(default)]
    pub model_count: usize,
}

impl ProviderRow {
    /// Build a picker row, retaining a base URL only for a valid custom endpoint.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        label: impl Into<String>,
        custom: bool,
        base_url: &str,
        sign_in: bool,
        model_count: usize,
    ) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            custom,
            base_url: if custom {
                public_endpoint(base_url).unwrap_or_default()
            } else {
                String::new()
            },
            sign_in,
            model_count,
        }
    }
}

/// One allowance window reported by a provider usage endpoint.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UsageWindow {
    /// Display name of the window.
    pub label: String,
    /// Percentage of the allowance already used.
    pub used_percent: f64,
    /// Reset time in epoch seconds, when supplied.
    #[serde(default)]
    pub reset_at: Option<f64>,
    /// Additional provider-supplied display detail.
    #[serde(default)]
    pub detail: String,
    /// Scope of the allowance, such as account or model.
    #[serde(default)]
    pub scope: String,
}

/// Provider account limits without credentials or the raw response.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AccountUsage {
    /// Provider whose account was read.
    pub provider: String,
    /// Display title for the account or plan.
    #[serde(default)]
    pub title: String,
    /// Fetch time in epoch seconds.
    pub fetched_at: f64,
    /// Provider's plan name.
    #[serde(default)]
    pub plan: String,
    /// Reported allowance windows.
    #[serde(default)]
    pub windows: Vec<UsageWindow>,
    /// Safe provider-facing details.
    #[serde(default)]
    pub details: Vec<String>,
    /// Why limits were unavailable, or empty when they were read.
    #[serde(default)]
    pub unavailable_reason: String,
    /// Model and share pairs describing parts of an allowance, not per-model limits.
    #[serde(default)]
    pub model_shares: Vec<(String, f64)>,
}

/// Optional request and stale timeouts declared by a provider profile.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ProviderTimeoutDefaults {
    /// Default buffered request budget in seconds.
    pub request_timeout_seconds: Option<f64>,
    /// Default stream stale deadline in seconds.
    pub stale_timeout_seconds: Option<f64>,
}

fn valid_timeout(value: Option<f64>) -> Option<f64> {
    value.filter(|seconds| seconds.is_finite() && *seconds > 0.0)
}

impl ProviderTimeoutDefaults {
    /// Construct finite, positive provider defaults.
    pub fn new(
        request_timeout_seconds: Option<f64>,
        stale_timeout_seconds: Option<f64>,
    ) -> HermesResult<Self> {
        if request_timeout_seconds.is_some_and(|value| valid_timeout(Some(value)).is_none())
            || stale_timeout_seconds.is_some_and(|value| valid_timeout(Some(value)).is_none())
        {
            return Err(HermesError::Validation(
                "provider timeout defaults must be finite and positive".to_owned(),
            ));
        }
        Ok(Self {
            request_timeout_seconds,
            stale_timeout_seconds,
        })
    }

    /// Resolve a request timeout with user and streaming-environment precedence.
    ///
    /// The stream-read variable suppresses the profile default only for a stream
    /// that actually consumes it. The caller receives `None` when its own
    /// environment value must be read instead.
    #[must_use]
    pub fn request_timeout(
        &self,
        configured: Option<f64>,
        api_timeout_environment: bool,
        stream_read_environment: bool,
        streaming: bool,
    ) -> Option<f64> {
        let configured = valid_timeout(configured);
        if configured.is_some() || api_timeout_environment || (streaming && stream_read_environment)
        {
            configured
        } else {
            valid_timeout(self.request_timeout_seconds)
        }
    }

    /// Resolve the provider's stale default unless a local override takes its place.
    #[must_use]
    pub fn default_stale_timeout(&self, local: bool, local_override: bool) -> Option<f64> {
        if local && local_override {
            None
        } else {
            valid_timeout(self.stale_timeout_seconds)
        }
    }

    /// Preview a stream's socket read budget.
    ///
    /// A user-configured request timeout applies exactly as written. A profile
    /// default must not finish a stream before its finite stale deadline, or
    /// before a local server's 1800-second prompt-read allowance. `None` means
    /// the supplied request timeout was not finite and positive.
    #[must_use]
    pub fn stream_read_timeout(
        request_timeout_seconds: f64,
        user_configured: bool,
        stale_timeout_seconds: Option<f64>,
        local: bool,
    ) -> Option<f64> {
        let request = valid_timeout(Some(request_timeout_seconds))?;
        if user_configured {
            return Some(request);
        }
        let stale = stale_timeout_seconds
            .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
            .unwrap_or(0.0);
        let local_floor = if local { 1800.0 } else { 0.0 };
        Some(request.max(stale).max(local_floor))
    }
}

/// Return a full public HTTP(S) endpoint, rejecting embedded credentials,
/// query strings, fragments, and malformed addresses.
#[must_use]
pub fn public_endpoint(raw: &str) -> Option<String> {
    let raw = raw.trim();
    if raw.is_empty() || raw.chars().any(char::is_control) {
        return None;
    }
    let mut url = Url::parse(raw).ok()?;
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || url.host_str().is_none()
    {
        return None;
    }
    let path = url.path().trim_end_matches('/').to_owned();
    url.set_path(&path);
    Some(url.to_string().trim_end_matches('/').to_owned())
}

fn route_identity(raw: &str, without_v1: bool) -> Option<String> {
    let mut url = Url::parse(raw.trim()).ok()?;
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
        || url.host_str().is_none()
    {
        return None;
    }
    let mut path = url.path().trim_end_matches('/').to_owned();
    if without_v1 && let Some(stripped) = path.strip_suffix("/v1") {
        path = stripped.trim_end_matches('/').to_owned();
    }
    url.set_path(&path);
    Some(url.to_string().trim_end_matches('/').to_owned())
}

/// Whether two custom endpoint spellings name one route.
///
/// URL host normalization, default ports, trailing slashes, and a trailing
/// `/v1` are equivalent. Path case and the query remain significant.
#[must_use]
pub fn same_custom_endpoint(first: &str, second: &str) -> bool {
    let Some(first_exact) = route_identity(first, false) else {
        return false;
    };
    let Some(second_exact) = route_identity(second, false) else {
        return false;
    };
    first_exact == second_exact || route_identity(first, true) == route_identity(second, true)
}

/// Preview an endpoint only when every possible runtime choice agrees.
///
/// Empty or malformed candidates fail closed. Equivalent duplicates are
/// normalized before checking for ambiguity.
#[must_use]
pub fn preview_base_url<I, S>(candidates: I) -> Option<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut endpoints = BTreeSet::new();
    for candidate in candidates {
        endpoints.insert(public_endpoint(candidate.as_ref())?);
    }
    if endpoints.len() == 1 {
        endpoints.into_iter().next()
    } else {
        None
    }
}

/// The serving profile's model/provider facts.
///
/// The structure owns only profile configuration and endpoint/region environment
/// values. It never stores or reads an API key or other credential, and its debug
/// output does not print configuration contents that could carry one.
#[derive(Clone, PartialEq)]
pub struct ModelFacts {
    config: serde_yaml_ng::Value,
    environment: BTreeMap<String, String>,
}

impl fmt::Debug for ModelFacts {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ModelFacts")
            .field(
                "environment_keys",
                &self.environment.keys().collect::<Vec<_>>(),
            )
            .finish_non_exhaustive()
    }
}

#[allow(clippy::derivable_impls)] // spell the empty configuration as Null explicitly
impl Default for ModelFacts {
    fn default() -> Self {
        Self {
            config: serde_yaml_ng::Value::Null,
            environment: BTreeMap::new(),
        }
    }
}

/// Longest configuration file accepted for model facts.
const MAX_MODEL_FACTS_CONFIG_BYTES: usize = 1024 * 1024;

/// Longest profile `.env` file inspected for endpoint/region values.
const MAX_MODEL_FACTS_ENV_BYTES: usize = 1024 * 1024;

/// Environment names that can affect endpoint or speed-tier resolution.
const MODEL_FACTS_ENV_KEYS: &[&str] = &[
    "ANTHROPIC_BASE_URL",
    "AWS_DEFAULT_REGION",
    "AWS_REGION",
    "CUSTOM_BASE_URL",
    "HERMES_CODEX_BASE_URL",
    "HERMES_XAI_BASE_URL",
    "OPENAI_BASE_URL",
    "OPENROUTER_BASE_URL",
    "XAI_BASE_URL",
];

/// Whether an environment name is an endpoint/region fact, never a credential.
fn is_model_facts_env_key(name: &str) -> bool {
    MODEL_FACTS_ENV_KEYS.contains(&name)
}

/// Trim and reject control-bearing environment values.
fn model_facts_env_value(value: &str) -> Option<String> {
    let value = value.trim();
    if value.is_empty() || value.chars().any(char::is_control) {
        None
    } else {
        Some(value.to_owned())
    }
}

/// Read only endpoint/region values from a profile `.env` text.
fn model_facts_env_from_text(text: &str) -> BTreeMap<String, String> {
    let mut environment = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((name, value)) = line.split_once('=') else {
            continue;
        };
        let name = name.trim();
        let name = name.strip_prefix("export ").unwrap_or(name).trim();
        if !is_model_facts_env_key(name) {
            continue;
        }
        let value = value.trim();
        let value = value
            .strip_prefix('"')
            .and_then(|value| value.strip_suffix('"'))
            .or_else(|| {
                value
                    .strip_prefix('\'')
                    .and_then(|value| value.strip_suffix('\''))
            })
            .unwrap_or(value);
        if let Some(value) = model_facts_env_value(value) {
            environment.insert(name.to_owned(), value);
        }
    }
    environment
}

impl ModelFacts {
    /// Construct facts from an already parsed configuration document.
    #[must_use]
    pub fn new(config: serde_yaml_ng::Value) -> Self {
        Self {
            config,
            environment: BTreeMap::new(),
        }
    }

    /// Parse facts from profile `config.yaml` text.
    pub fn from_yaml(config_yaml: &str) -> HermesResult<Self> {
        reject_yaml_aliases(config_yaml)?;
        let config: serde_yaml_ng::Value =
            serde_yaml_ng::from_str(config_yaml).map_err(|error| {
                HermesError::Config(format!("invalid model configuration: {error}"))
            })?;
        if !config.is_mapping() && !config.is_null() {
            return Err(HermesError::Config(
                "model configuration must be a mapping".to_owned(),
            ));
        }
        Ok(Self::new(config))
    }

    /// Alias for [`Self::from_yaml`].
    pub fn from_config_yaml(config_yaml: &str) -> HermesResult<Self> {
        Self::from_yaml(config_yaml)
    }

    /// Read `config.yaml` and the endpoint/region values of `.env` from `home`.
    ///
    /// The `.env` reader copies only names that affect endpoint or region
    /// resolution. Credential values, even when present in the file, are never
    /// retained by the returned facts.
    pub fn from_home(home: &Path) -> HermesResult<Self> {
        let config = match read_optional_file_bounded(
            &home.join("config.yaml"),
            MAX_MODEL_FACTS_CONFIG_BYTES,
            "model configuration",
        )? {
            Some(bytes) => {
                let text = String::from_utf8(bytes).map_err(|_| {
                    HermesError::Validation("model configuration must be valid UTF-8".to_owned())
                })?;
                Self::from_yaml(&text)?
            }
            None => Self::default(),
        };
        let environment = match read_optional_file_bounded(
            &home.join(".env"),
            MAX_MODEL_FACTS_ENV_BYTES,
            "profile environment",
        )? {
            Some(bytes) => {
                let text = String::from_utf8(bytes).map_err(|_| {
                    HermesError::Validation("profile environment must be valid UTF-8".to_owned())
                })?;
                model_facts_env_from_text(&text)
            }
            None => BTreeMap::new(),
        };
        Ok(Self {
            config: config.config,
            environment,
        })
    }

    /// Replace endpoint/region environment values, ignoring every other name.
    #[must_use]
    pub fn with_environment(mut self, environment: BTreeMap<String, String>) -> Self {
        for (name, value) in environment {
            if is_model_facts_env_key(&name)
                && let Some(value) = model_facts_env_value(&value)
            {
                self.environment.insert(name, value);
            }
        }
        self
    }

    /// Set one endpoint/region environment value, ignoring any other name.
    #[must_use]
    pub fn with_env(mut self, name: impl AsRef<str>, value: impl AsRef<str>) -> Self {
        let name = name.as_ref();
        if is_model_facts_env_key(name)
            && let Some(value) = model_facts_env_value(value.as_ref())
        {
            self.environment.insert(name.to_owned(), value);
        }
        self
    }

    /// Read the allowed endpoint/region names from the process environment.
    ///
    /// This opt-in convenience is for a default-profile process. Served profiles
    /// should use [`Self::from_home`] or pass their own environment explicitly.
    #[must_use]
    pub fn with_process_environment(mut self) -> Self {
        for name in MODEL_FACTS_ENV_KEYS {
            if let Ok(value) = std::env::var(*name)
                && let Some(value) = model_facts_env_value(&value)
            {
                self.environment.insert((*name).to_owned(), value);
            }
        }
        self
    }

    /// The endpoint/region environment facts retained for this profile.
    #[must_use]
    pub fn environment(&self) -> &BTreeMap<String, String> {
        &self.environment
    }

    /// Describe the profile's main model route without consulting credentials.
    #[must_use]
    pub fn route(&self) -> ModelRoute {
        let provider = self.main_model_provider().unwrap_or_default();
        let model = self.main_model_name().unwrap_or_default();
        self.route_to(&provider, &model, &[])
    }

    /// Describe a picker route, failing closed when login candidates disagree.
    ///
    /// Only this route's own configuration and supplied candidates participate.
    /// A different provider never inherits the main route's saved base URL.
    #[must_use]
    pub fn route_to(&self, provider: &str, model: &str, candidates: &[&str]) -> ModelRoute {
        let resolved = self.effective_route(provider);
        let base_url = if model.trim().is_empty() {
            None
        } else {
            preview_base_url(
                resolved
                    .base_url
                    .iter()
                    .map(String::as_str)
                    .chain(candidates.iter().copied()),
            )
        }
        .unwrap_or_default();
        ModelRoute {
            provider: resolved.provider,
            model: model.trim().to_owned(),
            base_url,
        }
    }

    /// Normalize a provider id, preserving a runtime-named provider first.
    ///
    /// Both `providers:` keys/display names and legacy `custom_providers:`
    /// names are checked, whether or not the entry declares an endpoint.
    /// Only when no named provider matches does the canonical built-in
    /// alias table run.
    #[must_use]
    pub fn normalize_provider(&self, name: &str) -> String {
        let raw = name.trim().to_ascii_lowercase();
        if raw.is_empty() || self.has_named_provider(&raw) {
            return raw;
        }
        canonical_provider_id(&raw)
    }

    /// Resolve a speed tier against the endpoint the runtime would use.
    ///
    /// The lookup uses configuration and endpoint/region variables only; it never
    /// reads an API key. Named endpoints are resolved before built-in defaults,
    /// and an endpoint that does not offer the requested tier returns `None`.
    /// Unknown words, and the session modes `auto` and `cold`, are refused.
    pub fn service_tier(
        &self,
        provider: &str,
        model: &str,
        tier: &str,
    ) -> HermesResult<Option<String>> {
        let requested = parse_service_tier(tier)?;
        if requested == ServiceTierChoice::Normal {
            return Ok(Some("normal".to_owned()));
        }
        let mut route = self.effective_route(provider);
        if route.provider.is_empty() {
            return Ok(None);
        }
        if route.provider == "bedrock" && route.base_url.is_none() && is_bedrock_mantle_model(model)
        {
            let region = self.bedrock_region();
            route.base_url = Some(format!("https://bedrock-mantle.{region}.api.aws/openai/v1"));
        }
        let endpoint = classify_model_endpoint(&route.provider, route.base_url.as_deref());
        Ok(endpoint
            .supports(requested, model)
            .then(|| requested.wire().to_owned()))
    }

    /// The user-facing tier word (`priority` becomes `fast`).
    pub fn service_tier_word(
        &self,
        provider: &str,
        model: &str,
        tier: &str,
    ) -> HermesResult<Option<String>> {
        Ok(self
            .service_tier(provider, model, tier)?
            .map(|wire| match wire.as_str() {
                "priority" => "fast".to_owned(),
                other => other.to_owned(),
            }))
    }

    /// Resolve the named endpoint the runtime would use for `requested`.
    ///
    /// A name that matches an enabled entry without a `base_url` keeps
    /// scanning, so a later entry or a legacy entry of the same name can
    /// still supply the endpoint.
    fn named_endpoint(&self, requested: &str) -> Option<String> {
        let requested = normalized_endpoint_name(requested);
        if requested.is_empty() || requested == "auto" {
            return None;
        }
        if let Some(providers) = self
            .config
            .get("providers")
            .and_then(serde_yaml_ng::Value::as_mapping)
        {
            for (key, entry) in providers {
                let Some(key_name) = key.as_str() else {
                    continue;
                };
                if !providers_entry_named(entry, key_name, &requested)
                    || !provider_entry_enabled(entry)
                {
                    continue;
                }
                if let Some(base_url) = provider_entry_base_url(entry) {
                    return Some(base_url);
                }
            }
        }
        if let Some(entries) = self
            .config
            .get("custom_providers")
            .and_then(serde_yaml_ng::Value::as_sequence)
        {
            for entry in entries {
                if !legacy_provider_named(entry, &requested) || !provider_entry_enabled(entry) {
                    continue;
                }
                if let Some(base_url) = entry
                    .get("base_url")
                    .and_then(serde_yaml_ng::Value::as_str)
                    .map(str::trim)
                    .filter(|url| !url.is_empty())
                {
                    return Some(base_url.to_owned());
                }
            }
        }
        None
    }

    /// Whether an enabled provider entry is named `requested`, even when it
    /// declares no endpoint.
    ///
    /// Both `providers:` keys/display names and legacy `custom_providers:`
    /// names count, so a standalone `providers: { ollama: { models: [...] } }`
    /// pins the name `ollama` instead of collapsing to the bare `custom`
    /// alias.
    fn has_named_provider(&self, requested: &str) -> bool {
        let requested = normalized_endpoint_name(requested);
        if requested.is_empty() || requested == "auto" {
            return false;
        }
        if let Some(providers) = self
            .config
            .get("providers")
            .and_then(serde_yaml_ng::Value::as_mapping)
        {
            for (key, entry) in providers {
                let Some(key_name) = key.as_str() else {
                    continue;
                };
                if providers_entry_named(entry, key_name, &requested)
                    && provider_entry_enabled(entry)
                {
                    return true;
                }
            }
        }
        if let Some(entries) = self
            .config
            .get("custom_providers")
            .and_then(serde_yaml_ng::Value::as_sequence)
        {
            for entry in entries {
                if legacy_provider_named(entry, &requested) && provider_entry_enabled(entry) {
                    return true;
                }
            }
        }
        false
    }

    /// The model selected by the main route, including a nested route mapping.
    fn main_model_name(&self) -> Option<String> {
        let section = self.config.get("model")?;
        if let Some(model) = section
            .as_str()
            .map(str::trim)
            .filter(|model| !model.is_empty())
        {
            return Some(model.to_owned());
        }
        for key in ["default", "model"] {
            let Some(selected) = section.get(key) else {
                continue;
            };
            if let Some(model) = selected
                .as_str()
                .map(str::trim)
                .filter(|model| !model.is_empty())
            {
                return Some(model.to_owned());
            }
            if let Some(model) =
                yaml_string(selected, "model").or_else(|| yaml_string(selected, "name"))
            {
                return Some(model);
            }
        }
        None
    }

    /// The provider named by the main model route, canonicalized.
    fn main_model_provider(&self) -> Option<String> {
        let model = self.config.get("model");
        let mut provider = model.and_then(|section| yaml_string(section, "provider"));
        if let Some(default) =
            model.and_then(|section| section.get("default").or_else(|| section.get("model")))
            && default.is_mapping()
        {
            provider = yaml_string(default, "provider").or(provider);
        }
        provider
            .or_else(|| yaml_string(&self.config, "provider"))
            .map(|provider| provider.trim().to_ascii_lowercase())
            .filter(|provider| !provider.is_empty() && provider.as_str() != "auto")
            .map(|provider| canonical_provider_id(&provider))
    }

    /// The main route's configured base URL, if one is present.
    fn main_model_base_url(&self) -> Option<String> {
        let model = self.config.get("model");
        let mut base_url = model.and_then(|section| yaml_string(section, "base_url"));
        if let Some(default) =
            model.and_then(|section| section.get("default").or_else(|| section.get("model")))
            && default.is_mapping()
        {
            base_url = base_url.or_else(|| yaml_string(default, "base_url"));
        }
        base_url
            .or_else(|| yaml_string(&self.config, "base_url"))
            .map(|url| url.trim().to_owned())
            .filter(|url| !url.is_empty())
    }

    /// The effective route, with named endpoints first, then profile environment,
    /// then a matching main-route base URL, then the built-in default.
    ///
    /// A named endpoint keeps the requested provider name; every other name
    /// is canonicalized, so a bare custom alias without a URL resolves to
    /// `custom` with no endpoint.
    fn effective_route(&self, provider: &str) -> ResolvedModelRoute {
        let requested = provider.trim().to_ascii_lowercase();
        if requested.is_empty() {
            return ResolvedModelRoute {
                provider: String::new(),
                base_url: None,
            };
        }
        if let Some(base_url) = self.named_endpoint(&requested) {
            return ResolvedModelRoute {
                provider: requested,
                base_url: Some(base_url),
            };
        }
        let canonical = canonical_provider_id(&requested);
        let mut base_url = provider_environment_url(&self.environment, &canonical);
        if base_url.is_none()
            && self
                .main_model_provider()
                .is_some_and(|main| provider_routes_match(&main, &canonical))
        {
            base_url = self.main_model_base_url();
        }
        ResolvedModelRoute {
            provider: canonical,
            base_url,
        }
    }

    /// The Bedrock runtime region: `bedrock.region`, then AWS variables, then
    /// the documented default.
    fn bedrock_region(&self) -> String {
        self.config
            .get("bedrock")
            .and_then(|section| yaml_string(section, "region"))
            .or_else(|| self.environment.get("AWS_REGION").cloned())
            .or_else(|| self.environment.get("AWS_DEFAULT_REGION").cloned())
            .unwrap_or_else(|| "us-east-1".to_owned())
    }
}

/// A route resolved without reading credentials.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ResolvedModelRoute {
    provider: String,
    base_url: Option<String>,
}

/// Read a trimmed string setting from a YAML mapping.
fn yaml_string(value: &serde_yaml_ng::Value, key: &str) -> Option<String> {
    value
        .get(key)
        .and_then(serde_yaml_ng::Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

/// Normalize a named endpoint identifier for matching.
fn normalized_endpoint_name(value: &str) -> String {
    value.trim().to_ascii_lowercase().replace(' ', "-")
}

/// Whether a configured endpoint key/display name matches the requested name.
fn provider_name_matches(candidate: &str, requested: &str) -> bool {
    let candidate = normalized_endpoint_name(candidate);
    if candidate.is_empty() {
        return false;
    }
    let requested_without_prefix = requested.strip_prefix("custom:").unwrap_or(requested);
    candidate == requested
        || candidate == requested_without_prefix
        || format!("custom:{candidate}") == requested
}

/// Whether a `providers:` mapping entry carries the requested name.
fn providers_entry_named(entry: &serde_yaml_ng::Value, key_name: &str, requested: &str) -> bool {
    let display_name = entry
        .get("name")
        .and_then(serde_yaml_ng::Value::as_str)
        .filter(|name| !name.trim().is_empty())
        .unwrap_or(key_name);
    provider_name_matches(display_name, requested) || provider_name_matches(key_name, requested)
}

/// Whether a legacy `custom_providers:` entry carries the requested name.
fn legacy_provider_named(entry: &serde_yaml_ng::Value, requested: &str) -> bool {
    let Some(name) = entry
        .get("name")
        .and_then(serde_yaml_ng::Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
    else {
        return false;
    };
    let provider_key = entry
        .get("provider_key")
        .and_then(serde_yaml_ng::Value::as_str)
        .unwrap_or_default();
    provider_name_matches(name, requested) || provider_name_matches(provider_key, requested)
}

/// Whether a `providers:` entry is enabled. Only an explicit false-y value hides it.
fn provider_entry_enabled(entry: &serde_yaml_ng::Value) -> bool {
    match entry.get("enabled") {
        Some(serde_yaml_ng::Value::Bool(enabled)) => *enabled,
        Some(serde_yaml_ng::Value::String(flag)) => !matches!(
            flag.trim().to_ascii_lowercase().as_str(),
            "false" | "0" | "no" | "off"
        ),
        Some(serde_yaml_ng::Value::Number(number)) => number
            .as_f64()
            .is_some_and(|value| value.is_finite() && value.abs() > 0.0),
        _ => true,
    }
}

/// The first endpoint key a `providers:` entry declares.
fn provider_entry_base_url(entry: &serde_yaml_ng::Value) -> Option<String> {
    ["api", "url", "base_url"].into_iter().find_map(|key| {
        entry
            .get(key)
            .and_then(serde_yaml_ng::Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
    })
}

/// Canonical built-in provider aliases. Named endpoints are handled before this.
fn canonical_provider_id(provider: &str) -> String {
    let normalized = provider.trim().to_ascii_lowercase();
    let canonical = match normalized.as_str() {
        "glm" | "z-ai" | "z.ai" | "zhipu" => "zai",
        "google-vertex" | "vertex-ai" | "gcp-vertex" | "vertexai" => "vertex",
        "kimi" | "moonshot" => "kimi-coding",
        "kimi-cn" | "moonshot-cn" => "kimi-coding-cn",
        "step" | "stepfun-coding-plan" => "stepfun",
        "arcee-ai" | "arceeai" => "arcee",
        "gmi-cloud" | "gmicloud" => "gmi",
        "fireworks-ai" | "fw" => "fireworks",
        "actual-computer" | "actualcomputer" | "aci" => "actual",
        "nebius" | "nebius-tokenfactory" | "nebius-tf" | "token-factory" | "tokenfactory" => {
            "nebius-token-factory"
        }
        "minimax-china" | "minimax_cn" => "minimax-cn",
        "minimax-portal" | "minimax-global" | "minimax_oauth" => "minimax-oauth",
        "claude" | "claude-code" => "anthropic",
        "deep-seek" => "deepseek",
        "opencode" | "zen" => "opencode-zen",
        "go" | "opencode-go-sub" => "opencode-go",
        "aigateway" | "vercel" | "vercel-ai-gateway" => "ai-gateway",
        "kilo" | "kilo-code" | "kilo-gateway" => "kilocode",
        "dashscope" | "aliyun" | "qwen" | "alibaba-cloud" => "alibaba",
        "qwen-portal" => "qwen-oauth",
        "hf" | "hugging-face" | "huggingface-hub" => "huggingface",
        "novita-ai" | "novitaai" => "novita",
        "mimo" | "xiaomi-mimo" => "xiaomi",
        "tencent" | "tokenhub" | "tencent-cloud" | "tencentmaas" => "tencent-tokenhub",
        "tokenplan" | "tencent-lkeap" => "tencent-tokenplan",
        "aws" | "aws-bedrock" | "amazon-bedrock" | "amazon" => "bedrock",
        "grok" | "x-ai" | "x.ai" => "xai",
        "grok-oauth" | "xai-oauth" | "x-ai-oauth" | "xai-grok-oauth" => "xai-oauth",
        "nim" | "nvidia-nim" | "build-nvidia" | "nemotron" => "nvidia",
        "lmstudio" | "lm-studio" | "lm_studio" => "lmstudio",
        "chatgpt" | "chatgpt-codex" => "openai-codex",
        "ollama" | "local" | "vllm" => "custom",
        "ollama_cloud" => "ollama-cloud",
        _ => return normalized,
    };
    canonical.to_owned()
}

/// Resolve a provider's direct endpoint variable, when the profile set one.
fn provider_environment_url(
    environment: &BTreeMap<String, String>,
    provider: &str,
) -> Option<String> {
    let keys: &[&str] = match provider {
        "openai" | "openai-api" => &["OPENAI_BASE_URL"],
        "openai-codex" => &["HERMES_CODEX_BASE_URL"],
        "anthropic" => &["ANTHROPIC_BASE_URL"],
        "xai" | "xai-oauth" => &["XAI_BASE_URL", "HERMES_XAI_BASE_URL"],
        "custom" => &["CUSTOM_BASE_URL"],
        "openrouter" => &["OPENROUTER_BASE_URL"],
        _ => &[],
    };
    keys.iter().find_map(|key| {
        environment
            .get(*key)
            .map(|value| value.trim())
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
    })
}

/// Whether two canonical provider ids identify the same direct route.
fn provider_routes_match(first: &str, second: &str) -> bool {
    first == second
        || matches!(
            (first, second),
            ("openai", "openai-api") | ("openai-api", "openai")
        )
}

/// A requested speed tier after strict parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ServiceTierChoice {
    Normal,
    Priority,
    Ultrafast,
    Flex,
}

impl ServiceTierChoice {
    const fn wire(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Priority => "priority",
            Self::Ultrafast => "ultrafast",
            Self::Flex => "flex",
        }
    }
}

/// Parse a user/config speed tier without treating an unknown value as normal.
fn parse_service_tier(tier: &str) -> HermesResult<ServiceTierChoice> {
    let normalized = tier.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "" | "normal" | "default" | "standard" | "off" | "none" => Ok(ServiceTierChoice::Normal),
        "fast" | "priority" | "on" => Ok(ServiceTierChoice::Priority),
        "ultrafast" | "ultra" => Ok(ServiceTierChoice::Ultrafast),
        "flex" => Ok(ServiceTierChoice::Flex),
        "auto" | "cold" => Err(HermesError::Validation(format!(
            "service tier '{normalized}' is a session mode, not a speed tier"
        ))),
        _ => Err(HermesError::Validation(format!(
            "unknown service tier: {normalized}"
        ))),
    }
}

/// The endpoint whose capabilities decide a speed tier.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ModelEndpointKind {
    /// A first-party OpenAI host.
    OpenAi { host: String },
    /// The ChatGPT Codex host.
    OpenAiCodex,
    /// Anthropic's first-party Messages host.
    Anthropic,
    /// xAI's first-party host.
    Xai,
    /// Bedrock's OpenAI-compatible Mantle endpoint.
    BedrockMantle { region: String, openai_v1: bool },
    /// A proxy, Azure deployment or any endpoint with unknown capabilities.
    Other,
}

impl ModelEndpointKind {
    /// Whether this endpoint documents the requested model/tier pair.
    fn supports(&self, tier: ServiceTierChoice, model: &str) -> bool {
        match (self, tier) {
            (Self::OpenAi { host }, ServiceTierChoice::Priority | ServiceTierChoice::Flex) => {
                is_openai_fast_model(model) && openai_region_allows(host.as_str(), model)
            }
            (Self::OpenAiCodex, ServiceTierChoice::Priority | ServiceTierChoice::Flex) => {
                is_openai_fast_model(model)
            }
            (Self::OpenAi { host }, ServiceTierChoice::Ultrafast) => {
                is_openai_ultrafast_model(model) && openai_region_allows(host.as_str(), model)
            }
            (Self::OpenAiCodex, ServiceTierChoice::Ultrafast) => is_openai_ultrafast_model(model),
            (Self::Anthropic, ServiceTierChoice::Priority) => is_anthropic_fast_model(model),
            (Self::Xai, ServiceTierChoice::Priority) => is_xai_fast_model(model),
            (
                Self::BedrockMantle {
                    region,
                    openai_v1: true,
                },
                ServiceTierChoice::Ultrafast,
            ) => {
                region.as_str() == "us-east-1"
                    && model.trim().eq_ignore_ascii_case("openai.gpt-6.1-sol")
            }
            _ => false,
        }
    }
}

/// Classify the exact endpoint in use, defaulting only for URL-less built-ins.
fn classify_model_endpoint(provider: &str, base_url: Option<&str>) -> ModelEndpointKind {
    if let Some(base_url) = base_url {
        let Some((host, path)) = normalized_https_origin(base_url) else {
            return ModelEndpointKind::Other;
        };
        if is_official_openai_hostname(&host) {
            return ModelEndpointKind::OpenAi { host };
        }
        if host == "chatgpt.com" {
            return ModelEndpointKind::OpenAiCodex;
        }
        if host == "api.anthropic.com" {
            return ModelEndpointKind::Anthropic;
        }
        if host == "api.x.ai" {
            return ModelEndpointKind::Xai;
        }
        if let Some(region) = bedrock_mantle_region(&host)
            && matches!(path.as_str(), "" | "/openai" | "/openai/v1")
        {
            return ModelEndpointKind::BedrockMantle {
                region,
                openai_v1: path == "/openai/v1",
            };
        }
        return ModelEndpointKind::Other;
    }
    match provider {
        "openai" | "openai-api" => ModelEndpointKind::OpenAi {
            host: "api.openai.com".to_owned(),
        },
        "openai-codex" => ModelEndpointKind::OpenAiCodex,
        "anthropic" => ModelEndpointKind::Anthropic,
        "xai" => ModelEndpointKind::Xai,
        _ => ModelEndpointKind::Other,
    }
}

/// Parse an HTTPS URL into a normalized DNS host and trailing-slash-free path.
fn normalized_https_origin(raw: &str) -> Option<(String, String)> {
    let url = Url::parse(raw.trim()).ok()?;
    if url.scheme() != "https"
        || !url.username().is_empty()
        || url.password().is_some()
        || !matches!(url.port(), None | Some(443))
    {
        return None;
    }
    let Host::Domain(domain) = url.host()? else {
        return None;
    };
    let host = domain.trim_end_matches('.').to_ascii_lowercase();
    if !is_valid_dns_name(&host) {
        return None;
    }
    let path = url.path().trim_end_matches('/').to_ascii_lowercase();
    Some((host, path))
}

/// Whether `host` is an RFC 1123 DNS name bounded to the transport limits.
fn is_valid_dns_name(host: &str) -> bool {
    !host.is_empty()
        && host.len() <= 253
        && host.split('.').all(|label| {
            !label.is_empty()
                && label.len() <= 63
                && !label.starts_with('-')
                && !label.ends_with('-')
                && label
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        })
}

/// Whether a normalized host belongs to OpenAI's official API.
fn is_official_openai_hostname(host: &str) -> bool {
    host == "api.openai.com"
        || host
            .strip_suffix(".api.openai.com")
            .is_some_and(|label| !label.is_empty())
}

/// Regional fast-tier availability on OpenAI's documented hosts.
fn openai_region_allows(host: &str, model: &str) -> bool {
    match host {
        "eu.api.openai.com" => {
            matches!(
                openai_model_base(model).as_str(),
                "gpt-6.2-astra" | "gpt-6.2-sol" | "gpt-6.1-sol" | "gpt-6.1-terra" | "gpt-6-luna"
            )
        }
        _ => true,
    }
}

/// The bare wire model id, without vendor, variant or context suffixes.
fn openai_model_base(model: &str) -> String {
    let raw = model.trim().to_ascii_lowercase();
    let without_variant = raw.strip_suffix("-900k").unwrap_or(raw.as_str());
    let without_vendor = without_variant
        .split_once('/')
        .map_or(without_variant, |(_, name)| name);
    without_vendor
        .split(':')
        .next()
        .unwrap_or(without_vendor)
        .to_owned()
}

/// Whether an OpenAI model documents Priority/Flex processing.
fn is_openai_fast_model(model: &str) -> bool {
    let base = openai_model_base(model);
    !base.is_empty()
        && !base.contains("codex")
        && ["gpt-", "o1", "o3", "o4"]
            .iter()
            .any(|prefix| base.starts_with(prefix))
}

/// Whether an OpenAI model documents Ultrafast processing.
fn is_openai_ultrafast_model(model: &str) -> bool {
    matches!(
        openai_model_base(model).as_str(),
        "gpt-6-astra" | "gpt-6.1-sol" | "gpt-6.2-astra" | "gpt-6.2-sol"
    )
}

/// Whether an Anthropic model documents the fast-mode `speed` parameter.
fn is_anthropic_fast_model(model: &str) -> bool {
    let base = openai_model_base(model);
    base.starts_with("claude-opus-4.8") || base.starts_with("claude-opus-5")
}

/// Whether an xAI model belongs to the documented fast-mode family.
fn is_xai_fast_model(model: &str) -> bool {
    openai_model_base(model).starts_with("grok-4.6")
}

/// Bedrock OpenAI models served by Mantle's bare in-region id.
const BEDROCK_MANTLE_MODELS: &[&str] = &[
    "openai.gpt-6-astra",
    "openai.gpt-6.1-sol",
    "openai.gpt-6.1-terra",
    "openai.gpt-6-sol",
    "openai.gpt-6-luna",
    "openai.gpt-5.5",
    "openai.gpt-5.6-sol",
    "openai.gpt-5.6-terra",
    "openai.gpt-5.6-luna",
    "openai.gpt-5.4",
];

/// Whether a Bedrock model id names a bare Mantle model rather than a geo profile.
fn is_bedrock_mantle_model(model: &str) -> bool {
    BEDROCK_MANTLE_MODELS
        .iter()
        .any(|known| model.trim().eq_ignore_ascii_case(known))
}

/// Extract the region from a Bedrock Mantle host.
fn bedrock_mantle_region(host: &str) -> Option<String> {
    let region = host
        .strip_prefix("bedrock-mantle.")?
        .strip_suffix(".api.aws")?;
    if region.is_empty()
        || !region
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    {
        return None;
    }
    Some(region.to_owned())
}

/// The profile-scoped services a model-provider package receives.
///
/// The service keeps provider facts and an explicit pricing allowlist together.
/// Its command prefix is derived from the validated serving profile name and is
/// safe to copy into shell instructions.
#[derive(Clone, PartialEq)]
pub struct ModelServices {
    profile: String,
    facts: ModelFacts,
    pricing: ModelPricingBook,
}

impl fmt::Debug for ModelServices {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ModelServices")
            .field("profile", &self.profile)
            .field("facts", &self.facts)
            .field("pricing", &self.pricing)
            .finish()
    }
}

impl Default for ModelServices {
    fn default() -> Self {
        Self {
            profile: "default".to_owned(),
            facts: ModelFacts::default(),
            pricing: ModelPricingBook::default(),
        }
    }
}

impl ModelServices {
    /// Bind services to a validated serving profile slug.
    pub fn new(profile: impl Into<String>) -> HermesResult<Self> {
        let profile = profile.into();
        validate_profile_slug(&profile)?;
        Ok(Self {
            profile,
            facts: ModelFacts::default(),
            pricing: ModelPricingBook::default(),
        })
    }

    /// Bind services to a validated profile slug and preloaded facts.
    pub fn with_facts(profile: impl Into<String>, facts: ModelFacts) -> HermesResult<Self> {
        let profile = profile.into();
        validate_profile_slug(&profile)?;
        Ok(Self {
            profile,
            facts,
            pricing: ModelPricingBook::default(),
        })
    }

    /// Bind services to a profile home, inferring a named profile from its path.
    pub fn from_home(home: &Path) -> HermesResult<Self> {
        let inferred = home
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|name| validate_profile_slug(name).is_ok())
            .unwrap_or("default");
        Self::with_facts(inferred, ModelFacts::from_home(home)?)
    }

    /// The validated serving profile slug.
    #[must_use]
    pub fn profile(&self) -> &str {
        &self.profile
    }

    /// The profile's model facts.
    #[must_use]
    pub fn facts(&self) -> &ModelFacts {
        &self.facts
    }

    /// Mutable access to the profile's model facts.
    pub fn facts_mut(&mut self) -> &mut ModelFacts {
        &mut self.facts
    }

    /// The explicit pricing allowlist.
    #[must_use]
    pub fn pricing(&self) -> &ModelPricingBook {
        &self.pricing
    }

    /// Replace the pricing allowlist.
    #[must_use]
    pub fn with_pricing(mut self, pricing: ModelPricingBook) -> Self {
        self.pricing = pricing;
        self
    }

    /// Add one explicit pricing route.
    pub fn add_pricing(&mut self, entry: PricedModelRoute) {
        self.pricing.add(entry);
    }

    /// The command prefix for the serving profile.
    ///
    /// The default profile is `hermes`; another profile is
    /// `hermes --profile <slug>`. The slug has already been validated by
    /// [`Self::new`], and is validated again here so even a future constructor
    /// cannot bypass the fail-closed check.
    pub fn cli_prefix(&self) -> HermesResult<String> {
        Self::profile_cli_prefix(&self.profile)
    }

    /// Build and validate a command prefix for an arbitrary profile slug.
    pub fn profile_cli_prefix(profile: &str) -> HermesResult<String> {
        validate_profile_slug(profile)?;
        Ok(if profile == "default" {
            "hermes".to_owned()
        } else {
            format!("hermes --profile {profile}")
        })
    }

    /// Normalize a provider id in this profile.
    #[must_use]
    pub fn normalize_provider(&self, name: &str) -> String {
        self.facts.normalize_provider(name)
    }

    /// Resolve a speed tier in this profile without reading credentials.
    pub fn service_tier(
        &self,
        provider: &str,
        model: &str,
        tier: &str,
    ) -> HermesResult<Option<String>> {
        self.facts.service_tier(provider, model, tier)
    }

    /// Price one call from an exact explicit route match in this profile.
    ///
    /// The pricing book sees the effective route - the resolved provider id
    /// and endpoint from the same profile facts - so a bare custom alias
    /// without a URL is never priced. No matching entry means the call is
    /// unpriced.
    #[must_use]
    pub fn priced_usage_cost(
        &self,
        provider: &str,
        model: &str,
        usage: &UsageTokens,
    ) -> Option<UsageCost> {
        let route = self.facts.effective_route(provider);
        self.pricing
            .usage_cost(&route.provider, model, route.base_url.as_deref(), usage)
    }

    /// Alias for [`Self::priced_usage_cost`].
    #[must_use]
    pub fn usage_cost(
        &self,
        provider: &str,
        model: &str,
        usage: &UsageTokens,
    ) -> Option<UsageCost> {
        self.priced_usage_cost(provider, model, usage)
    }

    /// Price one call against an already resolved endpoint.
    #[must_use]
    pub fn priced_usage_cost_at(
        &self,
        provider: &str,
        model: &str,
        base_url: Option<&str>,
        usage: &UsageTokens,
    ) -> Option<UsageCost> {
        self.pricing.usage_cost(provider, model, base_url, usage)
    }
}

/// Validate a profile as a lowercase command-line slug.
fn validate_profile_slug(profile: &str) -> HermesResult<()> {
    if profile.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "profile name must not contain control characters".to_owned(),
        ));
    }
    validate_slug(profile, "profile")
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::similar_names,
    clippy::float_cmp,
    clippy::too_many_lines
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

        // A renamed profile keeps being served under its current name - never the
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

        // The set stayed bounded, and the first generation was evicted from it -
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

        // Tab-separated markers nest exactly like `- ` ones.
        let mut tabbed = String::new();
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            tabbed.push_str("-\t");
        }
        tabbed.push_str("leaf\n");
        assert!(yaml_exceeds_depth(&tabbed, MAX_MANIFEST_YAML_DEPTH));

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
    fn manifest_probe_rejects_multiline_quote_and_marker_depth_attacks() {
        let dir = tempdir().unwrap();
        // A double-quoted scalar closing on its second line used to reset the
        // quote state per line, so the closing quote read as opening one and
        // the deep flow after it was skipped.
        let mut attack = String::from("[\"line1\n  line2\", ");
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            attack.push('[');
        }
        attack.push('1');
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            attack.push(']');
        }
        attack.push_str("]\n");
        assert!(yaml_exceeds_depth(&attack, MAX_MANIFEST_YAML_DEPTH));
        let attack_file = dir.path().join("attack-double.yaml");
        fs::write(&attack_file, &attack).unwrap();
        let refusal = probe_manifest_in_place(&attack_file).unwrap_err();
        assert!(refusal.to_string().contains("nesting depth"));

        // A trailing backslash escapes the line break in a double-quoted
        // scalar, so the escape flag must not carry into the next line's
        // closing quote.
        let mut escaped_attack = String::from("key: \"line1\\\n\": ");
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            escaped_attack.push('[');
        }
        escaped_attack.push('1');
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            escaped_attack.push(']');
        }
        escaped_attack.push('\n');
        assert!(yaml_exceeds_depth(&escaped_attack, MAX_MANIFEST_YAML_DEPTH));

        // A single-quoted scalar with a doubled-quote escape closing on its
        // second line, deep flow after the close.
        let mut single = String::from("['line1\n  it''s line2', ");
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            single.push('[');
        }
        single.push('1');
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            single.push(']');
        }
        single.push_str("]\n");
        assert!(yaml_exceeds_depth(&single, MAX_MANIFEST_YAML_DEPTH));
        let single_file = dir.path().join("attack-single.yaml");
        fs::write(&single_file, &single).unwrap();
        assert!(probe_manifest_in_place(&single_file).is_err());

        // Brackets inside a multi-line quoted scalar are content, not flow:
        // more than 40 bracket characters across the quoted lines must stay
        // accepted.
        let mut benign = String::from("name: greptile\ndescription: \"uses ");
        for _ in 0..41 {
            benign.push('[');
        }
        benign.push_str(" brackets inside\n  and ");
        for _ in 0..41 {
            benign.push('{');
        }
        benign.push_str(" more here\"\nversion: 1.2.3\n");
        assert!(!yaml_exceeds_depth(&benign, MAX_MANIFEST_YAML_DEPTH));
        let benign_file = dir.path().join("benign-quoted.yaml");
        fs::write(&benign_file, &benign).unwrap();
        assert!(probe_manifest_in_place(&benign_file).is_ok());

        // A document marker line carries flow of its own: the rest of the
        // marker line is still depth-checked.
        let mut marker = String::from("--- ");
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            marker.push('[');
        }
        marker.push('1');
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            marker.push(']');
        }
        marker.push('\n');
        assert!(yaml_exceeds_depth(&marker, MAX_MANIFEST_YAML_DEPTH));
        let marker_file = dir.path().join("attack-marker.yaml");
        fs::write(&marker_file, &marker).unwrap();
        assert!(probe_manifest_in_place(&marker_file).is_err());
    }

    #[test]
    fn yaml_depth_resets_on_document_markers() {
        // A second document's marker line resets flow and block depth, so
        // deep flow after the marker is still refused.
        let mut second = String::from("name: greptile\n--- ");
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            second.push('[');
        }
        second.push('1');
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            second.push(']');
        }
        second.push('\n');
        assert!(yaml_exceeds_depth(&second, MAX_MANIFEST_YAML_DEPTH));

        // Compact sequence markers after a marker line nest like anywhere
        // else.
        let mut nested = String::from("--- ");
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            nested.push_str("- ");
        }
        nested.push_str("leaf\n");
        assert!(yaml_exceeds_depth(&nested, MAX_MANIFEST_YAML_DEPTH));

        // A well-formed multi-document manifest stays within the limit.
        assert!(!yaml_exceeds_depth(
            "a: [1]\n---\nb: [2]\n",
            MAX_MANIFEST_YAML_DEPTH
        ));
    }

    #[test]
    fn yaml_depth_opens_quotes_only_at_scalar_starts() {
        // An apostrophe inside a plain scalar is plain content, not an
        // opening quote: the deep flow on the next line must not get to hide
        // inside a phantom quoted scalar.
        let mut attack = String::from("description: it's fine\nattack: ");
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            attack.push('[');
        }
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            attack.push(']');
        }
        attack.push('\n');
        assert!(yaml_exceeds_depth(&attack, MAX_MANIFEST_YAML_DEPTH));

        // A quote at a real value start still opens, so brackets inside a
        // genuinely quoted scalar stay scalar content.
        let mut quoted = String::from("description: \"uses ");
        for _ in 0..41 {
            quoted.push('[');
        }
        quoted.push_str(" brackets here\"\nversion: 1.2.3\n");
        assert!(!yaml_exceeds_depth(&quoted, MAX_MANIFEST_YAML_DEPTH));
    }

    #[test]
    fn manifest_probe_skips_block_scalar_content() {
        let dir = tempdir().unwrap();
        // A quote inside block scalar content is literal text: it must not
        // latch the quote state open and swallow the deep flow after the
        // scalar ends.
        let mut attack = String::from("description: |\n  \"unclosed\nattack: ");
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            attack.push('[');
        }
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            attack.push(']');
        }
        attack.push('\n');
        assert!(yaml_exceeds_depth(&attack, MAX_MANIFEST_YAML_DEPTH));
        let attack_file = dir.path().join("attack-block-quote.yaml");
        fs::write(&attack_file, &attack).unwrap();
        let refusal = probe_manifest_in_place(&attack_file).unwrap_err();
        assert!(refusal.to_string().contains("nesting depth"));

        // Brackets inside block scalar content are literal text, not flow
        // nesting: a valid manifest passes both the heuristic and the probe.
        let mut benign = String::from("description: |\n  ");
        for _ in 0..40 {
            benign.push('[');
        }
        for _ in 0..40 {
            benign.push(']');
        }
        benign.push_str("\nversion: 1\n");
        assert!(!yaml_exceeds_depth(&benign, MAX_MANIFEST_YAML_DEPTH));
        let benign_file = dir.path().join("benign-block-brackets.yaml");
        fs::write(&benign_file, &benign).unwrap();
        assert!(probe_manifest_in_place(&benign_file).is_ok());

        // Chomping and indentation indicators are part of the header.
        let mut chomped = String::from("description: |-\n  ");
        for _ in 0..40 {
            chomped.push('{');
        }
        for _ in 0..40 {
            chomped.push('}');
        }
        chomped.push_str("\nversion: 1\n");
        assert!(!yaml_exceeds_depth(&chomped, MAX_MANIFEST_YAML_DEPTH));
        let chomped_file = dir.path().join("benign-block-chomped.yaml");
        fs::write(&chomped_file, &chomped).unwrap();
        assert!(probe_manifest_in_place(&chomped_file).is_ok());
    }

    #[test]
    fn yaml_depth_treats_plain_scalar_continuation_leads_as_content() {
        let dir = tempdir().unwrap();
        // A prefix plus one flow bracket pair per depth level past the limit.
        let brackets = |prefix: &str| -> String {
            let mut text = String::from(prefix);
            for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
                text.push('[');
            }
            text.push('1');
            for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
                text.push(']');
            }
            text.push('\n');
            text
        };
        // A plain scalar continues on lines more indented than the key that
        // owns it, so the continuation line's leading quote is plain content:
        // it must not open a phantom quoted scalar that swallows the deep flow
        // on the sibling key that ends the continuation.
        for quote in ["'", "\""] {
            let attack = brackets(&format!(
                "description: harmless\n  {quote}unterminated\nattack: "
            ));
            assert!(yaml_exceeds_depth(&attack, MAX_MANIFEST_YAML_DEPTH));
        }
        let single = brackets("description: harmless\n  'unterminated\nattack: ");
        let attack_file = dir.path().join("attack-plain-continuation.yaml");
        fs::write(&attack_file, &single).unwrap();
        let refusal = probe_manifest_in_place(&attack_file).unwrap_err();
        assert!(refusal.to_string().contains("nesting depth"));

        // A sequence item's plain value continues the same way: the leading
        // quote of its continuation is content, and the next item is scanned.
        assert!(yaml_exceeds_depth(
            &brackets("- harmless\n  'more'\n- deep: "),
            MAX_MANIFEST_YAML_DEPTH
        ));

        // A document-root plain scalar continues on every line, whatever the
        // indent, so its continuation's quote stays content too.
        assert!(yaml_exceeds_depth(
            &brackets("harmless\n'x\nattack: "),
            MAX_MANIFEST_YAML_DEPTH
        ));

        // Benign multi-line plain scalars - quotes and balanced brackets in
        // their content included - stay within the limit.
        assert!(!yaml_exceeds_depth(
            "description: uses\n  'quotes' and [balanced] brackets\nversion: 1.2.3\n",
            MAX_MANIFEST_YAML_DEPTH
        ));
    }

    #[test]
    fn yaml_depth_bounds_block_scalars_by_their_owning_column() {
        let dir = tempdir().unwrap();
        let brackets = |prefix: &str| -> String {
            let mut text = String::from(prefix);
            for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
                text.push('[');
            }
            text.push('1');
            for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
                text.push(']');
            }
            text.push('\n');
            text
        };
        // A sequence item's block scalar nests under the item's mapping key
        // column, not the header line's column 0: a sibling key at that same
        // column ends the scalar and its deep flow is scanned.
        let item_attack = brackets("- description: |\n  attack: ");
        assert!(yaml_exceeds_depth(&item_attack, MAX_MANIFEST_YAML_DEPTH));
        let item_file = dir.path().join("attack-item-block.yaml");
        fs::write(&item_file, &item_attack).unwrap();
        let refusal = probe_manifest_in_place(&item_file).unwrap_err();
        assert!(refusal.to_string().contains("nesting depth"));

        // A bare item block scalar (`- |`) ends the same way once its content
        // has set the content indent: the less-indented sibling is scanned.
        assert!(yaml_exceeds_depth(
            &brackets("- |\n    harmless\n  attack: "),
            MAX_MANIFEST_YAML_DEPTH
        ));

        // A trailing `|` after plain scalar text is plain content, not a
        // block scalar header: no block mode opens, so the sibling key under
        // the owning key's column is scanned.
        assert!(yaml_exceeds_depth(
            &brackets("- description: x |\n  attack: "),
            MAX_MANIFEST_YAML_DEPTH
        ));

        // Explicit indentation and chomping indicators set the content indent
        // from the owning column; a sibling below it ends the scalar.
        for header in ["|2", ">2-", "|+2"] {
            let attack = brackets(&format!(
                "- description: {header}\n      harmless\n  attack: "
            ));
            assert!(yaml_exceeds_depth(&attack, MAX_MANIFEST_YAML_DEPTH));
        }

        // Once content is seen, its own indent bounds the scalar: a
        // less-indented sibling key ends it even though it sits deeper than
        // the parent key that opened the scalar.
        assert!(yaml_exceeds_depth(
            &brackets("description: |\n        deep\n  attack: "),
            MAX_MANIFEST_YAML_DEPTH
        ));

        // Benign sequence-item block scalars still swallow their bracketed
        // content, explicit indicators included, and a plain `x |` value
        // keeps its deeper lines as plain continuation content.
        let mut benign = String::from("- description: |\n    ");
        for _ in 0..40 {
            benign.push('[');
        }
        for _ in 0..40 {
            benign.push(']');
        }
        benign.push_str("\n- name: greptile\n");
        assert!(!yaml_exceeds_depth(&benign, MAX_MANIFEST_YAML_DEPTH));
        for header in ["|2", ">2-", "|+2"] {
            let chomped = format!("- description: {header}\n      harmless text\n- name: g\n");
            assert!(!yaml_exceeds_depth(&chomped, MAX_MANIFEST_YAML_DEPTH));
        }
        assert!(!yaml_exceeds_depth(
            "- description: x |\n      still plain content\n- name: greptile\n",
            MAX_MANIFEST_YAML_DEPTH
        ));
    }

    #[test]
    fn yaml_depth_and_line_limit_split_on_lone_carriage_returns() {
        // `str::lines` sees this as one line, so the `#c` comment would hide
        // the deep flow after the lone `\r` - a line break under YAML 1.2.
        let mut attack = String::from("a: 1 #c\rattack: ");
        for _ in 0..40 {
            attack.push('[');
        }
        attack.push('\n');
        assert!(yaml_exceeds_depth(&attack, MAX_MANIFEST_YAML_DEPTH));
        let dir = tempdir().unwrap();
        let attack_file = dir.path().join("attack-lone-cr.yaml");
        fs::write(&attack_file, &attack).unwrap();
        let refusal = probe_manifest_in_place(&attack_file).unwrap_err();
        assert!(refusal.to_string().contains("nesting depth"));

        // Every YAML line break ends one logical line, and `\r\n` counts once.
        assert_eq!(
            yaml_lines("a\r\nb\nc\rd").collect::<Vec<_>>(),
            ["a", "b", "c", "d"]
        );

        // A CR-only file repeats one logical line per lone `\r`: the line
        // limit must not see a single giant line.
        let count_attack = "a: 1\r".repeat(MAX_PLUGIN_MANIFEST_LINES + 1);
        assert_eq!(
            yaml_lines(&count_attack).count(),
            MAX_PLUGIN_MANIFEST_LINES + 1
        );
        let count_file = dir.path().join("attack-lone-cr-lines.yaml");
        fs::write(&count_file, &count_attack).unwrap();
        let refusal = probe_manifest_in_place(&count_file).unwrap_err();
        assert!(refusal.to_string().contains("line limit"));
    }

    #[test]
    fn yaml_depth_bounds_bare_sequence_block_scalars_by_dash_column() {
        let dir = tempdir().unwrap();
        // A bare item block scalar is owned by the dash, so canonical content
        // indented to the indicator column stays literal content: its
        // brackets must not be counted, explicit indicators included.
        for (header, name) in [("|", "literal"), ("|2", "indent"), ("|-", "strip")] {
            let mut benign = format!("- {header}\n  ");
            for _ in 0..40 {
                benign.push('[');
            }
            benign.push('\n');
            assert!(!yaml_exceeds_depth(&benign, MAX_MANIFEST_YAML_DEPTH));
            let benign_file = dir.path().join(format!("benign-bare-item-{name}.yaml"));
            fs::write(&benign_file, &benign).unwrap();
            assert!(probe_manifest_in_place(&benign_file).is_ok());
        }

        // A sibling item at the dash column still ends the scalar, so its
        // deep flow is scanned and refused.
        let mut attack = String::from("- |\n  ok\n- attack: ");
        for _ in 0..40 {
            attack.push('[');
        }
        attack.push('\n');
        assert!(yaml_exceeds_depth(&attack, MAX_MANIFEST_YAML_DEPTH));
        let attack_file = dir.path().join("attack-bare-item-block.yaml");
        fs::write(&attack_file, &attack).unwrap();
        let refusal = probe_manifest_in_place(&attack_file).unwrap_err();
        assert!(refusal.to_string().contains("nesting depth"));
    }

    #[test]
    fn yaml_depth_counts_nested_bare_dash_lines() {
        // Each indented bare `-` line nests one level; a marker-only line
        // must not slip past the indent stack the way a blank line does.
        let mut nested = String::new();
        for level in 0..35 {
            nested.push_str(&" ".repeat(2 * level));
            nested.push_str("-\n");
        }
        assert!(yaml_exceeds_depth(&nested, MAX_MANIFEST_YAML_DEPTH));

        // Shallow bare-dash lines stay within the limit.
        assert!(!yaml_exceeds_depth(
            "-\n  -\n    leaf\n",
            MAX_MANIFEST_YAML_DEPTH
        ));
    }

    #[test]
    fn yaml_value_exceeds_depth_bounds_tagged_nesting() {
        // A tag costs one nesting level, so tagged containers and chains of
        // nested tags are bounded instead of falling through to `false`.
        let mut text = String::new();
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            text.push_str("!t [");
        }
        text.push('1');
        for _ in 0..=MAX_MANIFEST_YAML_DEPTH {
            text.push(']');
        }
        let deep: Value = serde_yaml_ng::from_str(&text).unwrap();
        assert!(yaml_value_exceeds_depth(&deep, MAX_MANIFEST_YAML_DEPTH));

        let shallow: Value = serde_yaml_ng::from_str("!t [1]").unwrap();
        assert!(!yaml_value_exceeds_depth(&shallow, MAX_MANIFEST_YAML_DEPTH));
        let tagged_scalar: Value = serde_yaml_ng::from_str("!t greptile").unwrap();
        assert!(!yaml_value_exceeds_depth(
            &tagged_scalar,
            MAX_MANIFEST_YAML_DEPTH
        ));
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

    // ── Model costs, model facts and profile command prefixes ─────────────────────

    fn test_model_facts(yaml: &str) -> ModelFacts {
        ModelFacts::from_yaml(yaml).unwrap()
    }

    #[test]
    fn model_routes_stay_at_their_own_endpoint_and_refuse_ambiguity() {
        let facts = test_model_facts(
            "model:\n  provider: custom\n  default: q-1\n  base_url: https://CFG.example.invalid/v1/\nproviders:\n  other:\n    base_url: https://other.example.invalid/v1\n",
        );
        assert_eq!(
            facts.route(),
            ModelRoute {
                provider: "custom".to_owned(),
                model: "q-1".to_owned(),
                base_url: "https://cfg.example.invalid/v1".to_owned(),
            }
        );
        assert_eq!(
            facts.route_to("other", "q-2", &[]).base_url,
            "https://other.example.invalid/v1"
        );
        assert_eq!(facts.route_to("anthropic", "claude", &[]).base_url, "");
        assert_eq!(
            facts
                .route_to("custom", "q-1", &["https://pool.example.invalid/v1"])
                .base_url,
            ""
        );
        assert_eq!(
            preview_base_url([
                "https://cfg.example.invalid/v1",
                "https://cfg.example.invalid/v1/",
            ]),
            Some("https://cfg.example.invalid/v1".to_owned())
        );
        assert_eq!(
            preview_base_url([
                "https://one.example.invalid/v1",
                "https://two.example.invalid/v1",
            ]),
            None
        );
        assert_eq!(
            preview_base_url(["https://user:pw@example.invalid/v1"]),
            None
        );
        assert_eq!(
            preview_base_url(["https://example.invalid/v1?key=value"]),
            None
        );
        assert!(same_custom_endpoint(
            "https://EXAMPLE.invalid:443/v1/",
            "https://example.invalid"
        ));
        assert!(!same_custom_endpoint(
            "https://example.invalid/V1",
            "https://example.invalid"
        ));
    }

    #[test]
    fn provider_timeout_defaults_preserve_user_budgets_and_stream_deadlines() {
        let defaults = ProviderTimeoutDefaults::new(Some(2100.0), Some(2000.0)).unwrap();
        assert_eq!(
            defaults.request_timeout(None, false, true, false),
            Some(2100.0)
        );
        assert_eq!(defaults.request_timeout(None, false, true, true), None);
        assert_eq!(defaults.request_timeout(None, true, false, false), None);
        assert_eq!(
            defaults.request_timeout(Some(70.0), true, true, true),
            Some(70.0)
        );
        assert_eq!(defaults.default_stale_timeout(false, true), Some(2000.0));
        assert_eq!(defaults.default_stale_timeout(true, true), None);
        assert_eq!(
            ProviderTimeoutDefaults::stream_read_timeout(300.0, false, Some(2000.0), false),
            Some(2000.0)
        );
        assert_eq!(
            ProviderTimeoutDefaults::stream_read_timeout(300.0, false, Some(60.0), true),
            Some(1800.0)
        );
        assert_eq!(
            ProviderTimeoutDefaults::stream_read_timeout(70.0, true, Some(2000.0), true),
            Some(70.0)
        );
        assert_eq!(
            ProviderTimeoutDefaults::stream_read_timeout(300.0, false, Some(f64::INFINITY), false),
            Some(300.0)
        );
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(ProviderTimeoutDefaults::new(Some(invalid), None).is_err());
            assert_eq!(
                ProviderTimeoutDefaults::stream_read_timeout(invalid, false, None, false),
                None
            );
        }
    }

    #[test]
    fn model_fact_values_carry_sign_in_counts_and_usage_shares() {
        let row = ProviderRow::new(
            "custom",
            "Custom endpoint",
            true,
            "https://custom.example.invalid/v1/",
            true,
            3,
        );
        assert!(row.sign_in);
        assert_eq!(row.model_count, 3);
        assert_eq!(row.base_url, "https://custom.example.invalid/v1");
        assert_eq!(
            ProviderRow::new(
                "bad",
                "Bad",
                true,
                "https://example.invalid/?key=value",
                false,
                0
            )
            .base_url,
            ""
        );
        assert_eq!(
            ProviderRow::new(
                "openai",
                "OpenAI",
                false,
                "https://ignored.example",
                false,
                2
            )
            .base_url,
            ""
        );

        let usage = AccountUsage {
            provider: "quotaco".to_owned(),
            model_shares: vec![("q-1".to_owned(), 0.75), ("q-2".to_owned(), 0.25)],
            ..AccountUsage::default()
        };
        let encoded = serde_json::to_value(&usage).unwrap();
        assert_eq!(
            encoded.get("model_shares"),
            Some(&serde_json::json!([["q-1", 0.75], ["q-2", 0.25]]))
        );
        assert_eq!(usage.model_shares[0].0, "q-1");
    }

    #[test]
    fn usage_cost_breakdown_rejects_non_finite_negative_and_unknown_values() {
        let valid = UsageCostBreakdown::new(Some(0.25), Some(0.5), None, None, None).unwrap();
        assert_eq!(valid.total_usd(), Some(0.75));

        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.01] {
            assert!(
                UsageCostBreakdown::new(Some(invalid), None, None, None, None).is_err(),
                "{invalid}"
            );
            assert!(
                UsageTokenRates::new(Some(invalid), None, None, None, None).is_err(),
                "{invalid}"
            );
        }

        let direct = UsageCostBreakdown {
            input_usd: Some(f64::NAN),
            ..UsageCostBreakdown::default()
        };
        assert!(direct.validate().is_err());
        assert!(UsageCost::new(-0.01, None).is_err());
        assert!(UsageCost::new(f64::INFINITY, None).is_err());
        assert!(serde_json::from_str::<UsageCostBreakdown>(r#"{"input_usd":-0.01}"#).is_err());
        assert!(serde_json::from_str::<UsageCostBreakdown>(r#"{"unknown_usd":1.0}"#).is_err());
        assert!(serde_json::from_str::<UsageCost>(r#"{"total_usd":-1.0}"#).is_err());
    }

    #[test]
    fn usage_cost_prices_every_token_kind_and_refuses_a_missing_rate() {
        let usage = UsageTokens::new(1_000_000, 500_000, 2_000_000, 250_000, 100_000);
        let rates =
            UsageTokenRates::new(Some(2.0), Some(4.0), Some(0.5), Some(3.0), Some(8.0)).unwrap();
        let cost = UsageCost::from_tokens(&usage, &rates).unwrap();
        let breakdown = cost.breakdown.unwrap();
        assert_eq!(breakdown.input_usd, Some(2.0));
        assert_eq!(breakdown.output_usd, Some(2.0));
        assert_eq!(breakdown.cache_read_usd, Some(1.0));
        assert_eq!(breakdown.cache_write_usd, Some(0.75));
        assert_eq!(breakdown.reasoning_usd, Some(0.8));
        assert!((cost.total_usd - 6.55).abs() < 1e-9);

        let missing_output =
            UsageTokenRates::new(Some(2.0), None, Some(0.5), Some(3.0), Some(8.0)).unwrap();
        assert!(UsageCost::from_tokens(&usage, &missing_output).is_none());

        let empty = UsageCost::from_tokens(&UsageTokens::default(), &rates).unwrap();
        assert_eq!(empty.total_usd, 0.0);
        assert!(empty.breakdown.is_none());
    }

    #[test]
    fn pricing_book_never_prices_a_bare_custom_route() {
        let openai = "https://api.openai.com/v1";
        let proxy = "https://proxy.example.invalid/v1";
        let rates = UsageTokenRates::new(Some(1.0), Some(2.0), None, None, None).unwrap();
        let entry =
            PricedModelRoute::new("lab", "gpt-6.2-astra", Some(openai.to_owned()), rates).unwrap();
        let book = ModelPricingBook::new(vec![entry]);
        let usage = UsageTokens::new(10, 20, 0, 0, 0);

        assert!(
            book.usage_cost("lab", "gpt-6.2-astra", Some(openai), &usage)
                .is_some()
        );
        assert!(
            book.usage_cost("lab", "gpt-6.2-astra", Some(proxy), &usage)
                .is_none()
        );
        assert!(
            book.usage_cost("lab", "another-model", Some(openai), &usage)
                .is_none()
        );
        assert!(
            book.usage_cost("custom", "gpt-6.2-astra", None, &usage)
                .is_none()
        );
        assert!(
            book.usage_cost("custom", "gpt-6.2-astra", Some(proxy), &usage)
                .is_none()
        );
        assert!(
            book.usage_cost("unrelated", "gpt-6.2-astra", Some(openai), &usage)
                .is_none()
        );

        let facts =
            test_model_facts("providers:\n  lab:\n    base_url: https://api.openai.com/v1\n");
        let services = ModelServices::with_facts("work", facts)
            .unwrap()
            .with_pricing(book.clone());
        assert!(
            services
                .priced_usage_cost("lab", "gpt-6.2-astra", &usage)
                .is_some()
        );
        let bare = ModelServices::new("work").unwrap().with_pricing(book);
        assert!(
            bare.priced_usage_cost("custom", "gpt-6.2-astra", &usage)
                .is_none()
        );
    }

    #[test]
    fn pricing_book_fails_closed_for_url_less_custom_aliases() {
        let rates = UsageTokenRates::new(Some(1.0), Some(2.0), None, None, None).unwrap();
        let usage = UsageTokens::new(10, 20, 0, 0, 0);

        let mut aliases = ModelPricingBook::default();
        for provider in ["ollama", "local", "vllm"] {
            aliases.add(PricedModelRoute::new(provider, "llama3", None, rates).unwrap());
        }
        for provider in ["ollama", "local", "vllm"] {
            assert!(
                aliases
                    .usage_cost(provider, "llama3", None, &usage)
                    .is_none()
            );
        }

        // A pinned endpoint or a distinct provider name still prices.
        let gateway = "http://gateway.example.invalid/v1";
        let book = ModelPricingBook::new(vec![
            PricedModelRoute::new("ollama", "llama3", Some(gateway.to_owned()), rates).unwrap(),
            PricedModelRoute::new("lab", "llama3", None, rates).unwrap(),
        ]);
        assert!(
            book.usage_cost("ollama", "llama3", Some(gateway), &usage)
                .is_some()
        );
        assert!(book.usage_cost("lab", "llama3", None, &usage).is_some());

        // The service layer resolves a bare alias to a URL-less custom route.
        let services = ModelServices::new("work").unwrap().with_pricing(aliases);
        for provider in ["ollama", "local", "vllm"] {
            assert!(
                services
                    .priced_usage_cost(provider, "llama3", &usage)
                    .is_none()
            );
        }
        let mut custom_spelled = ModelPricingBook::default();
        custom_spelled.add(PricedModelRoute::new("custom", "llama3", None, rates).unwrap());
        let custom_services = ModelServices::new("work")
            .unwrap()
            .with_pricing(custom_spelled);
        assert!(
            custom_services
                .priced_usage_cost("ollama", "llama3", &usage)
                .is_none()
        );
    }

    #[test]
    fn url_less_named_custom_aliases_still_fail_closed_in_pricing() {
        let rates = UsageTokenRates::new(Some(1.0), Some(2.0), None, None, None).unwrap();
        let usage = UsageTokens::new(10, 20, 0, 0, 0);

        // A named `ollama` without an endpoint stays unpriced, by any spelling.
        let facts = test_model_facts("providers:\n  ollama:\n    models: [llama3]\n");
        let services = ModelServices::with_facts("work", facts)
            .unwrap()
            .with_pricing(ModelPricingBook::new(vec![
                PricedModelRoute::new("ollama", "llama3", None, rates).unwrap(),
                PricedModelRoute::new("custom", "llama3", None, rates).unwrap(),
            ]));
        assert!(
            services
                .priced_usage_cost("ollama", "llama3", &usage)
                .is_none()
        );

        // A real endpoint configured for the named alias prices again.
        let home = "http://127.0.0.1:11434";
        let facts = test_model_facts(
            "providers:\n  ollama:\n    base_url: http://127.0.0.1:11434\n    models: [llama3]\n",
        );
        let services = ModelServices::with_facts("work", facts)
            .unwrap()
            .with_pricing(ModelPricingBook::new(vec![
                PricedModelRoute::new("ollama", "llama3", Some(home.to_owned()), rates).unwrap(),
            ]));
        assert!(
            services
                .priced_usage_cost("ollama", "llama3", &usage)
                .is_some()
        );
    }

    #[test]
    fn normalize_provider_preserves_named_providers_and_legacy_custom_entries() {
        let facts = test_model_facts(
            r"
providers:
  lab:
    name: claude
    base_url: https://lab.example.invalid/v1
  openai:
    base_url: https://proxy.example.invalid/v1
  ollama:
    models: [local-model]
custom_providers:
  - name: ollama
    base_url: https://legacy-ollama.example.invalid/v1
  - name: claude
    base_url: https://lab-claude.example.invalid/v1
",
        );

        assert_eq!(facts.normalize_provider(" Claude "), "claude");
        assert_eq!(facts.normalize_provider("lab"), "lab");
        assert_eq!(facts.normalize_provider("openai"), "openai");
        assert_eq!(facts.normalize_provider("ollama"), "ollama");
        assert_eq!(facts.normalize_provider("custom:ollama"), "custom:ollama");

        let bare = ModelFacts::default();
        assert_eq!(bare.normalize_provider("claude"), "anthropic");
        assert_eq!(bare.normalize_provider("ollama"), "custom");
        assert_eq!(bare.normalize_provider("chatgpt"), "openai-codex");
        assert_eq!(bare.normalize_provider("grok"), "xai");
        assert_eq!(bare.normalize_provider("custom:claude"), "custom:claude");
        assert_eq!(bare.normalize_provider("  "), "");
    }

    #[test]
    fn normalize_provider_preserves_url_less_named_providers() {
        let ollama = test_model_facts("providers:\n  ollama:\n    models: [llama3]\n");
        assert_eq!(ollama.normalize_provider("ollama"), "ollama");
        assert_eq!(ollama.normalize_provider("OLLAMA"), "ollama");
        assert_eq!(ollama.normalize_provider("local"), "custom");
        assert_eq!(ollama.normalize_provider("claude"), "anthropic");

        let claude = test_model_facts("providers:\n  claude:\n    models: [claude-opus-5]\n");
        assert_eq!(claude.normalize_provider("claude"), "claude");
        assert_eq!(claude.normalize_provider("Claude"), "claude");
        assert_eq!(claude.normalize_provider("anthropic"), "anthropic");

        // A URL-less legacy `custom_providers` entry pins its name too.
        let legacy = test_model_facts("custom_providers:\n  - name: vllm\n");
        assert_eq!(legacy.normalize_provider("vllm"), "vllm");

        // A disabled entry does not pin anything.
        let disabled =
            test_model_facts("providers:\n  vllm:\n    enabled: false\n    models: [llama3]\n");
        assert_eq!(disabled.normalize_provider("vllm"), "custom");
    }

    #[test]
    fn service_tier_resolves_named_openai_and_bedrock_mantle_routes() {
        let facts = test_model_facts(
            r"
providers:
  myoai:
    base_url: https://api.openai.com/v1
  relay:
    base_url: https://proxy.example.invalid/v1
  anthropic:
    base_url: https://lab.services.ai.azure.com/anthropic
custom_providers:
  - name: legacy
    base_url: https://us.api.openai.com/v1
  - name: claude
    base_url: https://api.openai.com/v1
bedrock:
  region: us-east-1
",
        );

        assert_eq!(
            facts
                .service_tier("myoai", "gpt-6.2-astra", "fast")
                .unwrap(),
            Some("priority".to_owned())
        );
        assert_eq!(
            facts
                .service_tier("custom:myoai", "gpt-6.2-astra", "priority")
                .unwrap(),
            Some("priority".to_owned())
        );
        assert_eq!(
            facts
                .service_tier("legacy", "gpt-6.2-astra", "fast")
                .unwrap(),
            Some("priority".to_owned())
        );
        assert_eq!(
            facts
                .service_tier("claude", "gpt-6.2-astra", "fast")
                .unwrap(),
            Some("priority".to_owned())
        );
        assert_eq!(
            facts
                .service_tier("myoai", "gpt-6.2-astra", "flex")
                .unwrap(),
            Some("flex".to_owned())
        );
        assert_eq!(
            facts
                .service_tier("relay", "gpt-6.2-astra", "fast")
                .unwrap(),
            None
        );
        assert_eq!(
            facts
                .service_tier("anthropic", "claude-opus-5", "fast")
                .unwrap(),
            None
        );
        assert_eq!(
            facts
                .service_tier("bedrock", "openai.gpt-6.1-sol", "ultrafast")
                .unwrap(),
            Some("ultrafast".to_owned())
        );
        assert_eq!(
            facts
                .service_tier("bedrock", "openai.gpt-6.1-sol", "fast")
                .unwrap(),
            None
        );
        assert_eq!(
            facts
                .service_tier("myoai", "gpt-6.2-astra", "normal")
                .unwrap(),
            Some("normal".to_owned())
        );
        assert!(
            facts
                .service_tier("myoai", "gpt-6.2-astra", "auto")
                .is_err()
        );
        assert!(
            facts
                .service_tier("myoai", "gpt-6.2-astra", "turbo")
                .is_err()
        );
    }

    #[test]
    fn service_tier_uses_profile_environment_and_rejects_proxy_or_azure_anthropic() {
        let bare = ModelFacts::default();
        assert_eq!(
            bare.service_tier("openai", "gpt-6.2-astra", "fast")
                .unwrap(),
            Some("priority".to_owned())
        );
        assert_eq!(
            bare.service_tier("claude", "claude-opus-5", "fast")
                .unwrap(),
            Some("priority".to_owned())
        );
        assert_eq!(
            bare.service_tier("chatgpt", "gpt-6.2-astra", "fast")
                .unwrap(),
            Some("priority".to_owned())
        );
        assert_eq!(
            bare.service_tier("openai", "gpt-6.2-astra", "ultrafast")
                .unwrap(),
            Some("ultrafast".to_owned())
        );

        let proxied = bare
            .clone()
            .with_env("OPENAI_BASE_URL", "https://proxy.example.invalid/v1")
            .with_env(
                "ANTHROPIC_BASE_URL",
                "https://lab.services.ai.azure.com/anthropic",
            );
        assert_eq!(
            proxied
                .service_tier("openai", "gpt-6.2-astra", "fast")
                .unwrap(),
            None
        );
        assert_eq!(
            proxied
                .service_tier("anthropic", "claude-opus-5", "fast")
                .unwrap(),
            None
        );

        let mantis = bare.with_env("AWS_REGION", "us-east-1");
        assert_eq!(
            mantis
                .service_tier("bedrock", "openai.gpt-6.1-sol", "ultrafast")
                .unwrap(),
            Some("ultrafast".to_owned())
        );

        let custom_openai =
            test_model_facts("model:\n  provider: custom\n  base_url: https://api.openai.com/v1\n");
        assert_eq!(
            custom_openai
                .service_tier("custom", "gpt-6.2-astra", "fast")
                .unwrap(),
            Some("priority".to_owned())
        );
        let custom_proxy = test_model_facts(
            "model:\n  provider: custom\n  base_url: https://proxy.example.invalid/v1\n",
        );
        assert_eq!(
            custom_proxy
                .service_tier("custom", "gpt-6.2-astra", "fast")
                .unwrap(),
            None
        );

        let azure_main = test_model_facts(
            "model:\n  provider: anthropic\n  base_url: https://lab.services.ai.azure.com/anthropic\n",
        );
        assert_eq!(
            azure_main
                .service_tier("claude", "claude-opus-5", "fast")
                .unwrap(),
            None
        );
    }

    #[test]
    fn plugin_reasoning_effort_round_trips_every_level_strictly() {
        for effort in PluginReasoningEffort::ALL {
            assert_eq!(
                PluginReasoningEffort::parse(effort.as_str()).unwrap(),
                effort
            );
            assert_eq!(effort.to_string(), effort.as_str());
            assert_eq!(
                serde_json::to_string(&effort).unwrap(),
                format!("\"{}\"", effort.as_str())
            );
            assert_eq!(
                serde_json::from_str::<PluginReasoningEffort>(&format!("\"{}\"", effort.as_str()))
                    .unwrap(),
                effort
            );
        }
        assert_eq!(PluginReasoningEffort::ALL.len(), 8);
        for invalid in [
            "", " none", "none ", "NONE", "xHigh", "max", "héllo", "ultra\n",
        ] {
            assert!(PluginReasoningEffort::parse(invalid).is_err(), "{invalid}");
        }
        assert!(serde_json::from_str::<PluginReasoningEffort>("\"max\"").is_err());
    }

    #[test]
    fn model_services_cli_prefix_validates_profile_slugs() {
        assert_eq!(
            ModelServices::new("default").unwrap().cli_prefix().unwrap(),
            "hermes"
        );
        assert_eq!(
            ModelServices::new("work").unwrap().cli_prefix().unwrap(),
            "hermes --profile work"
        );
        assert_eq!(
            ModelServices::profile_cli_prefix("lab_2").unwrap(),
            "hermes --profile lab_2"
        );
        for invalid in [
            "",
            " work",
            "work ",
            "bad name",
            "bad;rm",
            "bad\nname",
            "-work",
            "Work",
            ".hidden",
            "a/b",
        ] {
            assert!(ModelServices::new(invalid).is_err(), "{invalid:?}");
            assert!(
                ModelServices::profile_cli_prefix(invalid).is_err(),
                "{invalid:?}"
            );
        }
    }

    #[test]
    fn model_facts_from_home_reads_only_endpoint_and_region_values() {
        let dir = tempdir().unwrap();
        fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: openai\n  default: gpt-6.2-astra\n",
        )
        .unwrap();
        fs::write(
            dir.path().join(".env"),
            "OPENAI_BASE_URL=https://proxy.example.invalid/v1\nUNRELATED_SETTING=value\nAWS_REGION=us-east-1\n",
        )
        .unwrap();

        let facts = ModelFacts::from_home(dir.path()).unwrap();
        assert_eq!(
            facts
                .environment()
                .get("OPENAI_BASE_URL")
                .map(String::as_str),
            Some("https://proxy.example.invalid/v1")
        );
        assert_eq!(
            facts.environment().get("AWS_REGION").map(String::as_str),
            Some("us-east-1")
        );
        assert!(!facts.environment().contains_key("UNRELATED_SETTING"));
        assert_eq!(
            facts
                .service_tier("openai", "gpt-6.2-astra", "fast")
                .unwrap(),
            None
        );
    }
}
