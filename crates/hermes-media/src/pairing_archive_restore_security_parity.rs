#![forbid(unsafe_code)]
#![allow(clippy::similar_names)]
#![allow(clippy::too_many_lines)]
#![allow(clippy::excessive_nesting)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_lossless)]
#![allow(clippy::checked_conversions)]
#![allow(clippy::integer_division)]

//! Security parity for pairing grants, notary keys, launcher publication,
//! archive extraction, scoped credentials, locked downloads, and restores.
//!
//! The module ports the upstream security behaviors into one place so the Rust
//! runtime refuses the same attacks:
//!
//! - Pairing grants and revocations run in the named profile's own scope: the
//!   allowlist mirror edits that profile's `.env`, the launch profile's edits
//!   also follow the process env and the frozen launch env, and live bots are
//!   matched by resolved home directory so a linked profile folder is reached
//!   while a sibling profile's bot keeps its own allowlist.
//! - An inline notary key is staged in a fresh owner-only temporary directory
//!   behind an exclusive-create owner-only key file, and the whole directory is
//!   removed afterwards.
//! - Launcher publication checks the file owner before replacing a command:
//!   another account's launcher is left as it is and still counts as published,
//!   a launcher in a directory the user owns is repaired, and inspection lists
//!   another account's shims for the checkout without ownership blocking it.
//! - Archive extraction judges every zip member name against the destination
//!   before anything is created or written, resolves links one component at a
//!   time so a `..` after a link cannot hide a step out of the tree, never
//!   writes or unlinks through an entry at the member's name, rechecks every
//!   link in the finished tree, drops the ones whose resolution leaves the
//!   destination (also after a failed extraction), and raises the archive's own
//!   error.
//! - A credential-shaped name under a tuning-knob prefix stays profile-scoped
//!   while the surrounding knobs stay process-wide.
//! - A downloaded archive is checked against the digest list shipped inside the
//!   lock-pinned package, so a mirror cannot vouch for its own bytes unless
//!   remote checksums are asked for explicitly.
//! - A restored database is never wider than the live file's mode: a missing
//!   destination is created owner-only through the resolved path (refusing a
//!   link), snapshot modes are masked, and a board's live WAL sidecars are left
//!   out of a snapshot restore.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::OsStr;
use std::fmt;
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use hermes_security::Redactor;

const EXTENDED_PREFIX: &str = r"\\?\";
const EXTENDED_UNC_PREFIX: &str = r"\\?\UNC\";

/// Render a path as a plain, comparable string without Windows extended-length
/// prefixes, so canonicalized and lexically resolved spellings compare equal.
fn display_path(path: &Path) -> String {
    let text = path.to_string_lossy().into_owned();
    if let Some(rest) = text.strip_prefix(EXTENDED_UNC_PREFIX) {
        return format!("\\\\{rest}");
    }
    if let Some(rest) = text.strip_prefix(EXTENDED_PREFIX) {
        return format!("\\{rest}");
    }
    text
}

/// Lower-case path text on Windows, where the file system is case-insensitive.
fn normcase(text: &str) -> String {
    if cfg!(windows) {
        text.to_ascii_lowercase()
    } else {
        text.to_owned()
    }
}

/// The stable registry key for a Hermes home or profile directory: resolved
/// through every link that exists, with the unresolvable tail kept lexically.
fn home_key(path: &Path) -> String {
    normcase(&display_path(&real_path(path)))
}

/// Normalize `.` and `..` components lexically, without touching the file system.
fn lexical_clean(path: &Path) -> PathBuf {
    let mut cleaned = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !cleaned.pop() {
                    cleaned.push("..");
                }
            }
            other => cleaned.push(other.as_os_str()),
        }
    }
    cleaned
}

/// Resolve `path` the way `os.path.realpath` does: one component at a time,
/// strictly left to right, expanding every link before any `..` that follows it
/// is applied. That order is the whole point: `a -> q/..` resolves to the
/// destination while `q` is absent, but once `q -> .` exists the same link
/// resolves to the destination's **parent**. Applying `..` lexically first (or
/// resolving the tail after a lexical clean) would pop `q` against the `..` and
/// hide that step out of the tree. A tail that does not exist is kept lexically,
/// as `realpath(strict=False)` does, and a link loop stops after the usual
/// budget (a path that cannot be opened cannot be written through either).
fn real_path(path: &Path) -> PathBuf {
    const MAX_LINK_STEPS: usize = 64;
    let mut resolved = PathBuf::new();
    let mut pending: VecDeque<PathBuf> = path
        .components()
        .map(|component| PathBuf::from(component.as_os_str()))
        .collect();
    let mut remaining_links = MAX_LINK_STEPS;
    while let Some(component) = pending.pop_front() {
        if component.as_os_str() == OsStr::new("..") {
            if !resolved.pop() && !resolved.has_root() {
                resolved.push("..");
            }
            continue;
        }
        if component.as_os_str() == OsStr::new(".") {
            continue;
        }
        resolved.push(&component);
        let Ok(metadata) = std::fs::symlink_metadata(&resolved) else {
            continue; // a missing tail is kept lexically
        };
        if !metadata.file_type().is_symlink() {
            continue;
        }
        if remaining_links == 0 {
            let mut tail = resolved;
            for component in pending {
                tail.push(component);
            }
            return lexical_clean(&tail);
        }
        remaining_links -= 1;
        let Ok(target) = std::fs::read_link(&resolved) else {
            continue;
        };
        // The link's own name is replaced by its target, resolved from the
        // directory the link was found in (the current `resolved`).
        resolved.pop();
        let target_components: Vec<PathBuf> = target
            .components()
            .map(|component| PathBuf::from(component.as_os_str()))
            .collect();
        if target.is_absolute() {
            resolved.clear();
        }
        for component in target_components.into_iter().rev() {
            pending.push_front(component);
        }
    }
    resolved
}

/// True when `candidate` is `root` itself or lives underneath it.
fn path_within(candidate: &Path, root: &Path) -> bool {
    let candidate_key = PathBuf::from(normcase(&display_path(candidate)));
    let root_key = PathBuf::from(normcase(&display_path(root)));
    candidate_key.starts_with(root_key)
}

/// True for a dangling symlink as well as an existing entry (`os.path.lexists`).
fn lexists(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok()
}

/// Parse a `.env` body into its `NAME=value` pairs, ignoring comments and the
/// inline comment a dotenv loader does not take as part of the value. A leading
/// `export ` is not part of the name.
fn parse_dotenv(text: &str) -> BTreeMap<String, String> {
    let mut values = BTreeMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((name, value)) = trimmed.split_once('=') else {
            continue;
        };
        let name = name.trim();
        let name = name.strip_prefix("export ").map_or(name, str::trim);
        if name.is_empty() {
            continue;
        }
        values.insert(name.to_owned(), dotenv_value(value));
    }
    values
}

/// The value of one `NAME=value` line: one layer of matching surrounding quotes
/// is removed, and an unquoted `#` that starts a word ends the value the way a
/// dotenv loader reads the file.
fn dotenv_value(raw: &str) -> String {
    let value = raw.trim();
    for quote in ['"', '\''] {
        if let Some(rest) = value.strip_prefix(quote)
            && let Some(end) = rest.find(quote)
        {
            return rest
                .get(..end)
                .map_or_else(|| rest.to_owned(), str::to_owned);
        }
    }
    let mut end = value.len();
    for (index, character) in value.char_indices() {
        if character == '#'
            && (index == 0
                || value
                    .as_bytes()
                    .get(index - 1)
                    .is_some_and(u8::is_ascii_whitespace))
        {
            end = index;
            break;
        }
    }
    value
        .get(..end)
        .map_or_else(|| value.to_owned(), |head| head.trim_end().to_owned())
}

/// Expand `${NAME}` references against `env`, leaving unknown names empty.
fn expand_env_refs(value: &str, env: &BTreeMap<String, String>) -> String {
    let mut expanded = String::new();
    let mut rest = value;
    while let Some((before, remainder)) = rest.split_once("${") {
        expanded.push_str(before);
        if let Some((name, after)) = remainder.split_once('}') {
            expanded.push_str(env.get(name).map_or("", String::as_str));
            rest = after;
        } else {
            expanded.push_str("${");
            rest = remainder;
        }
    }
    expanded.push_str(rest);
    expanded
}

/// Persist one `.env` key of `home`, removing the key when `value` is `None`.
/// The file is edited in place: comments, blank lines, ordering and every other
/// key stay byte for byte, because this runs on every pairing grant and revoke
/// over a file that also holds unrelated secrets. A missing file starts empty;
/// any other read error (a permission error, invalid UTF-8) aborts the edit, so
/// a half-read file is never rewritten with the other keys lost.
fn save_env_value(home: &Path, name: &str, value: Option<&str>) -> std::io::Result<()> {
    let env_path = home.join(".env");
    let text = match std::fs::read_to_string(&env_path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => return Err(error),
    };
    std::fs::write(&env_path, edit_dotenv(&text, name, value))
}

/// Edit one key of a `.env` body: every matching assignment line is rewritten
/// in place (or removed, for `None`), everything else is preserved, and a key
/// that is absent is appended once.
fn edit_dotenv(text: &str, name: &str, value: Option<&str>) -> String {
    let mut body = String::with_capacity(text.len() + name.len() + 8);
    let mut found = false;
    for line in text.split_inclusive('\n') {
        let (content, ending) = if let Some(content) = line.strip_suffix("\r\n") {
            (content, "\r\n")
        } else if let Some(content) = line.strip_suffix('\n') {
            (content, "\n")
        } else {
            (line, "")
        };
        let trimmed = content.trim_start();
        let assignment = trimmed.strip_prefix("export ").unwrap_or(trimmed);
        let key = if trimmed.starts_with('#') {
            None
        } else {
            assignment.split_once('=').map(|(key, _rest)| key.trim())
        };
        if key == Some(name) {
            found = true;
            if let Some(value) = value {
                let indent = content
                    .get(..content.len() - trimmed.len())
                    .unwrap_or_default();
                let prefix = if trimmed.starts_with("export ") {
                    "export "
                } else {
                    ""
                };
                body.push_str(indent);
                body.push_str(prefix);
                body.push_str(name);
                body.push('=');
                body.push_str(value);
                body.push_str(ending);
            }
            continue;
        }
        body.push_str(line);
    }
    if let Some(value) = value
        && !found
    {
        if !body.is_empty() && !body.ends_with('\n') {
            body.push('\n');
        }
        body.push_str(name);
        body.push('=');
        body.push_str(value);
        body.push('\n');
    }
    body
}

/// Prefixes whose names are process-wide tuning knobs rather than secrets.
pub const KNOB_PREFIXES: [&str; 2] = ["HERMES_KANBAN_", "HERMES_TELEGRAM_"];

/// Suffixes that make a name a credential, whoever coined it.
pub const CREDENTIAL_SUFFIXES: [&str; 4] = ["_TOKEN", "_KEY", "_SECRET", "_PASSWORD"];

/// Genuinely process-global environment variables: deployment settings, never
/// profile secrets.
pub const GLOBAL_ENV_EXACT: [&str; 37] = [
    "HERMES_HOME",
    "HERMES_PROFILE",
    "HERMES_GATEWAY_LOCK_DIR",
    "HERMES_MAX_ITERATIONS",
    "HERMES_API_TIMEOUT",
    "HERMES_REDACT_SECRETS",
    "HERMES_NOUS_TIMEOUT_SECONDS",
    "_HERMES_GATEWAY",
    "HERMES_MANAGED_DIR",
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "LC_ALL",
    "TZ",
    "PWD",
    "SHELL",
    "TMPDIR",
    "VIRTUAL_ENV",
    "PYTHONPATH",
    "SSL_CERT_FILE",
    "HERMES_KANBAN_DB",
    "HERMES_KANBAN_WORKSPACES_ROOT",
    "HERMES_KANBAN_BOARD",
    "API_SERVER_ENABLED",
    "API_SERVER_HOST",
    "API_SERVER_PORT",
    "API_SERVER_CORS_ORIGINS",
    "GATEWAY_RELAY_URL",
    "GATEWAY_RELAY_ENDPOINT",
    "GATEWAY_RELAY_ALLOW_DIRECT_PLATFORMS",
    "GATEWAY_RELAY_PLATFORMS",
    "GATEWAY_RELAY_BOT_IDS",
    "GATEWAY_RELAY_ROUTE_KEYS",
    "GATEWAY_RELAY_INSTANCE_ID",
    "GATEWAY_RELAY_WAKE_URL",
    "GATEWAY_RELAY_DISPLAY_NAME",
];

/// Name prefixes whose unqualified names are process-wide settings.
pub const GLOBAL_ENV_PREFIXES: [&str; 3] = ["HERMES_KANBAN_", "HERMES_TELEGRAM_", "TERMINAL_"];

/// Launch-only keys every process must resolve identically, in any letter case.
pub const LAUNCH_ONLY_ENV_KEYS: [&str; 5] = [
    "HERMES_MANAGED_DIR",
    "HERMES_HOME",
    "GATEWAY_STATUS_REPORT_URL",
    "HERMES_INSTALL_STATE_DIR",
    "HERMES_POOL_CLAIM_SECRET",
];

/// True when a credential-shaped name hides under a tuning-knob prefix: it
/// belongs to the profile that holds it, like any other credential. `TERMINAL_`
/// is deliberately left out: its `*_KEY` names are settings (a path) that the
/// terminal backends scope themselves.
#[must_use]
pub fn is_credential_under_knob_prefix(name: &str) -> bool {
    KNOB_PREFIXES.iter().any(|prefix| name.starts_with(prefix))
        && CREDENTIAL_SUFFIXES
            .iter()
            .any(|suffix| name.ends_with(suffix))
}

/// True when `name` is a launch-only key in any letter case (Windows env names).
#[must_use]
pub fn is_launch_only_env_key(name: &str) -> bool {
    LAUNCH_ONLY_ENV_KEYS
        .iter()
        .any(|key| name.eq_ignore_ascii_case(key))
}

/// True for genuinely process-global (non-profile-secret) environment
/// variables, with the credential-shaped exception under the knob prefixes.
#[must_use]
pub fn is_global_env(name: &str) -> bool {
    GLOBAL_ENV_EXACT.contains(&name)
        || (GLOBAL_ENV_PREFIXES
            .iter()
            .any(|prefix| name.starts_with(prefix))
            && !is_credential_under_knob_prefix(name))
        || is_launch_only_env_key(name)
}

/// Read `name` the way a bound secret scope does: the scope's own value first,
/// the process env only for genuinely global names, and a fail-closed `None`
/// for a scoped credential miss (never borrowing another profile's value).
/// Without a bound scope the process env is the whole answer.
#[must_use]
pub fn scoped_secret(
    name: &str,
    scope: Option<&BTreeMap<String, String>>,
    process_env: &BTreeMap<String, String>,
) -> Option<String> {
    let Some(scope) = scope else {
        return process_env.get(name).cloned();
    };
    if let Some(value) = scope.get(name) {
        return Some(value.clone());
    }
    if is_global_env(name) {
        return process_env.get(name).cloned();
    }
    None
}

/// The config `${VAR}` resolver: the same contract as [`scoped_secret`], so a
/// served profile's reference resolves its own value or none at all.
#[must_use]
pub fn env_ref_lookup(
    name: &str,
    scope: Option<&BTreeMap<String, String>>,
    process_env: &BTreeMap<String, String>,
) -> Option<String> {
    scoped_secret(name, scope, process_env)
}

/// The allowlist environment variable for Telegram.
pub const TELEGRAM_ALLOWED_USERS_ENV: &str = "TELEGRAM_ALLOWED_USERS";

/// The allowlist env var for `platform` (its `allowed_users_env`), or `None`
/// for a platform without one.
#[must_use]
pub fn allowlist_env_for_platform(platform: &str) -> Option<&'static str> {
    match platform.trim().to_ascii_lowercase().as_str() {
        "telegram" => Some("TELEGRAM_ALLOWED_USERS"),
        "discord" => Some("DISCORD_ALLOWED_USERS"),
        "whatsapp" | "whatsapp_cloud" => Some("WHATSAPP_ALLOWED_USERS"),
        _ => None,
    }
}

/// Split a comma-separated allowlist into its trimmed, non-empty entries.
#[must_use]
pub fn split_allowlist(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .map(str::to_owned)
        .collect()
}

/// True when two user ids represent the same principal under `platform`'s
/// identity rules (approve mirrors a normalized phone while revoke is often
/// given a device form, so matching uses alias rules).
#[must_use]
pub fn user_ids_match(platform: &str, left: &str, right: &str) -> bool {
    let left_aliases = user_id_aliases(platform, left);
    !left_aliases.is_empty()
        && left_aliases
            .iter()
            .any(|alias| user_id_aliases(platform, right).contains(alias))
}

fn user_id_aliases(platform: &str, user_id: &str) -> BTreeSet<String> {
    let raw = user_id.trim();
    if raw.is_empty() {
        return BTreeSet::new();
    }
    let mut aliases = BTreeSet::from([raw.to_owned(), normalize_user_id(platform, raw)]);
    if platform_uses_whatsapp_identity(platform) {
        let digits: String = raw.chars().filter(char::is_ascii_digit).collect();
        let base = raw.split(':').next().unwrap_or(raw).trim().to_owned();
        aliases.extend([digits, base]);
    }
    aliases.remove("");
    aliases
}

fn normalize_user_id(platform: &str, user_id: &str) -> String {
    let raw = user_id.trim();
    if platform_uses_whatsapp_identity(platform) {
        let digits: String = raw.chars().filter(char::is_ascii_digit).collect();
        return if digits.is_empty() {
            raw.to_owned()
        } else {
            digits
        };
    }
    raw.to_owned()
}

fn platform_uses_whatsapp_identity(platform: &str) -> bool {
    matches!(
        platform.trim().to_ascii_lowercase().as_str(),
        "whatsapp" | "whatsapp_cloud"
    )
}

/// Drop alias-equivalent allowlist entries while preserving `*`.
#[must_use]
pub fn purge_allowlist_entries(entries: &[String], platform: &str, user_id: &str) -> Vec<String> {
    entries
        .iter()
        .filter(|entry| entry.trim() == "*" || !user_ids_match(platform, entry, user_id))
        .cloned()
        .collect()
}

/// True when `value` is shaped like a `list_pending` request id (16 hex
/// characters); pairing codes are 8 uppercase characters.
#[must_use]
pub fn looks_like_request_id(value: &str) -> bool {
    let trimmed = value.trim();
    trimmed.len() == 16
        && trimmed
            .chars()
            .all(|character| character.is_ascii_hexdigit())
}

/// A live platform adapter snapshot whose allowlist a revoke must clear.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MockBot {
    /// The platform name the adapter serves, lower-case.
    pub platform: String,
    /// The principals the adapter still authorizes.
    pub allowed_user_ids: BTreeSet<String>,
}

impl MockBot {
    /// A telegram adapter listing `users`.
    #[must_use]
    pub fn telegram(users: &[&str]) -> Self {
        Self {
            platform: "telegram".to_owned(),
            allowed_user_ids: users.iter().map(|user| (*user).to_owned()).collect(),
        }
    }

    /// True when the adapter still authorizes `user_id`.
    #[must_use]
    pub fn allows(&self, user_id: &str) -> bool {
        self.allowed_user_ids.contains(user_id)
    }
}

/// The in-process gateway runner's adapter maps, keyed by profile folder name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GatewayRunner {
    /// The primary map: the default profile's, or the launch profile's on a
    /// single-profile gateway.
    pub adapters: BTreeMap<String, MockBot>,
    /// Per-profile maps for every other served profile.
    pub profile_adapters: BTreeMap<String, BTreeMap<String, MockBot>>,
    /// The profile the primary map belongs to; empty means `default`.
    pub primary_profile_name: String,
}

/// What a pairing store or HTTP handler refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PairingError {
    /// A named profile does not exist (HTTP 404).
    UnknownProfile(String),
    /// The pairing store could not be read or written.
    Store(String),
}

impl fmt::Display for PairingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownProfile(name) => write!(formatter, "profile '{name}' does not exist"),
            Self::Store(detail) => write!(formatter, "pairing store failure: {detail}"),
        }
    }
}

impl std::error::Error for PairingError {}

/// A `POST /api/pairing/approve` body.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ApproveBody {
    /// The platform to approve on.
    pub platform: String,
    /// The pairing code, when approving by code.
    pub code: Option<String>,
    /// The server-side request id, when approving without revealing the code.
    pub request_id: Option<String>,
    /// The profile whose store and allowlist the grant belongs to.
    pub profile: Option<String>,
}

/// A `POST /api/pairing/revoke` body.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RevokeBody {
    /// The platform to revoke on.
    pub platform: String,
    /// The user to revoke.
    pub user_id: String,
    /// The profile whose store and allowlist the revoke belongs to.
    pub profile: Option<String>,
}

/// A completed approval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Approval {
    /// The approved user id.
    pub user_id: String,
    /// The approved user name.
    pub user_name: String,
}

/// A pending pairing request with its server-side id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingRequest {
    /// The request id an admin surface approves by.
    pub request_id: String,
    /// The requesting user id.
    pub user_id: String,
    /// The requesting user name.
    pub user_name: String,
}

#[derive(Debug)]
struct BoundScope {
    home: PathBuf,
    scope: BTreeMap<String, String>,
}

#[derive(Debug)]
enum AdapterMap {
    Primary,
    Profile(String),
}

/// The pairing runtime: per-profile stores, allowlist mirrors, the process env,
/// the frozen launch env, and the live gateway adapters, with the profile
/// scoping every grant and revoke runs under.
#[derive(Debug)]
pub struct PairingRuntime {
    root: PathBuf,
    process_home: PathBuf,
    process_env: BTreeMap<String, String>,
    launch_snapshot: BTreeMap<String, String>,
    launch_snapshot_frozen: bool,
    multiplex_active: bool,
    disowned_launch_values: BTreeSet<String>,
    bound: Option<BoundScope>,
    runner: Option<GatewayRunner>,
}

impl PairingRuntime {
    /// A runtime whose launch home is `process_home` under the default root
    /// `root` (a `default` profile maps to the root itself).
    #[must_use]
    pub fn new(root: &Path, process_home: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            process_home: process_home.to_path_buf(),
            process_env: BTreeMap::new(),
            launch_snapshot: BTreeMap::new(),
            launch_snapshot_frozen: false,
            multiplex_active: false,
            disowned_launch_values: BTreeSet::new(),
            bound: None,
            runner: None,
        }
    }

    /// Install the in-process gateway runner snapshot.
    pub fn set_runner(&mut self, runner: GatewayRunner) {
        self.runner = Some(runner);
    }

    /// The installed runner, when a gateway is running.
    #[must_use]
    pub fn runner(&self) -> Option<&GatewayRunner> {
        self.runner.as_ref()
    }

    /// The installed runner, mutably.
    pub fn runner_mut(&mut self) -> Option<&mut GatewayRunner> {
        self.runner.as_mut()
    }

    /// Set a process environment variable.
    pub fn set_process_env(&mut self, name: &str, value: &str) {
        self.process_env.insert(name.to_owned(), value.to_owned());
    }

    /// Remove a process environment variable.
    pub fn remove_process_env(&mut self, name: &str) {
        self.process_env.remove(name);
    }

    /// Read a process environment variable.
    #[must_use]
    pub fn process_env_value(&self, name: &str) -> Option<String> {
        self.process_env.get(name).cloned()
    }

    /// The home this process launched with.
    #[must_use]
    pub fn process_hermes_home(&self) -> &Path {
        &self.process_home
    }

    /// The effective home: a scoped run's profile home, else the launch home.
    #[must_use]
    pub fn hermes_home(&self) -> &Path {
        let bound = self.bound.as_ref();
        bound.map_or(&self.process_home, |scope| &scope.home)
    }

    /// True when `home` is the profile this process serves as its own, compared
    /// through resolved home keys so a linked folder matches its target.
    #[must_use]
    pub fn is_process_home(&self, home: &Path) -> bool {
        home_key(home) == home_key(&self.process_home)
    }

    /// Resolve a profile name to its directory: `default` is the root itself,
    /// anything else lives under `profiles/`. A name that could escape that
    /// folder (an absolute path, a separator, `..`, a Windows drive letter) is
    /// refused as unknown, so no caller ever joins it onto the root.
    pub fn profile_dir(&self, name: &str) -> Result<PathBuf, PairingError> {
        let trimmed = name.trim();
        if trimmed.eq_ignore_ascii_case("default") {
            return Ok(self.root.clone());
        }
        if !is_safe_profile_name(trimmed) {
            return Err(PairingError::UnknownProfile(trimmed.to_owned()));
        }
        Ok(self.root.join("profiles").join(trimmed))
    }

    /// Resolve a profile name to an existing directory, or refuse (HTTP 404).
    /// An unknown profile is refused before anything creates its store, so a
    /// grant can never fabricate the directory that would then pass the gate.
    pub fn resolve_profile_dir(&self, name: &str) -> Result<PathBuf, PairingError> {
        let dir = self.profile_dir(name)?;
        if dir.is_dir() {
            Ok(dir)
        } else {
            Err(PairingError::UnknownProfile(name.trim().to_owned()))
        }
    }

    /// This process now hosts a profile home other than its launch home:
    /// freeze the launch env so the launch profile's own change can follow it.
    pub fn activate_multi_profile_hosting(&mut self) {
        if !self.launch_snapshot_frozen {
            self.launch_snapshot.clone_from(&self.process_env);
            self.launch_snapshot_frozen = true;
        }
        self.multiplex_active = true;
    }

    /// True once the process serves more than one profile.
    #[must_use]
    pub fn is_multiplex_active(&self) -> bool {
        self.multiplex_active
    }

    /// True once `name` has been disowned from the frozen launch env (the
    /// `.env` owns it now, as after a single-profile save).
    #[must_use]
    pub fn launch_env_disowned(&self, name: &str) -> bool {
        self.disowned_launch_values.contains(name)
    }

    /// The settings page env write: persist into the effective home's `.env`
    /// and update the process env.
    pub fn put_env(&mut self, name: &str, value: &str) -> std::io::Result<()> {
        save_env_value(self.hermes_home(), name, Some(value))?;
        self.process_env.insert(name.to_owned(), value.to_owned());
        Ok(())
    }

    /// Read one key out of `home`'s `.env`.
    #[must_use]
    pub fn env_file_value(&self, home: &Path, name: &str) -> Option<String> {
        let text = std::fs::read_to_string(home.join(".env")).ok()?;
        parse_dotenv(&text).remove(name)
    }

    /// Parse `home`'s `.env`, empty when it is missing or unreadable.
    #[must_use]
    pub fn read_home_env(&self, home: &Path) -> BTreeMap<String, String> {
        std::fs::read_to_string(home.join(".env")).map_or_default(|text| parse_dotenv(&text))
    }

    /// The launch profile's list for `env_var`: its `.env` ahead of the frozen
    /// launch env and the process env, with `${VAR}` references expanded
    /// against the process env.
    #[must_use]
    pub fn launch_scope_value(&self, home: &Path, env_var: &str) -> String {
        if let Some(value) = self.env_file_value(home, env_var) {
            return expand_env_refs(&value, &self.process_env);
        }
        if self.launch_snapshot_frozen
            && let Some(value) = self.launch_snapshot.get(env_var)
        {
            return expand_env_refs(value, &self.process_env);
        }
        self.process_env.get(env_var).cloned().unwrap_or_default()
    }

    fn build_profile_scope(&self, home: &Path) -> BTreeMap<String, String> {
        self.read_home_env(home)
    }

    /// Reload a bound scope before an allowlist is changed: it was built before
    /// the wait for the store lock and may predate another request's change.
    fn refresh_bound_scope(&mut self) {
        let Some(mut bound) = self.bound.take() else {
            return;
        };
        bound.scope = self.read_home_env(&bound.home);
        self.bound = Some(bound);
    }

    /// `POST /api/pairing/approve`: run the grant in the named profile's scope,
    /// because it is mirrored into that profile's own `.env` allowlist and live
    /// bots. The launch profile, named or not, runs without a scope.
    pub fn approve_pairing(
        &mut self,
        body: &ApproveBody,
    ) -> Result<Option<Approval>, PairingError> {
        // Resolve the named profile before creating anything: an unknown name must
        // not fabricate the directory that would then pass the existence gate, and
        // an escaping one must never be joined onto the root.
        let store_home = self.store_home(body.profile.as_deref())?;
        std::fs::create_dir_all(store_dir(&store_home))
            .map_err(|error| PairingError::Store(error.to_string()))?;
        let target = body
            .request_id
            .as_deref()
            .filter(|value| !value.trim().is_empty())
            .or(body.code.as_deref())
            .unwrap_or_default()
            .to_owned();
        let by_request_id = body
            .request_id
            .as_deref()
            .is_some_and(|value| !value.trim().is_empty())
            || looks_like_request_id(&target);
        self.pairing_change(body.profile.as_deref(), |scoped| {
            if by_request_id {
                scoped.store_approve_request(&body.platform, &target)
            } else {
                scoped.store_approve_code(&body.platform, &target)
            }
        })?
    }

    /// `POST /api/pairing/revoke`: run the revoke in the named profile's scope.
    pub fn revoke_pairing(&mut self, body: &RevokeBody) -> Result<bool, PairingError> {
        self.pairing_change(body.profile.as_deref(), |scoped| {
            scoped.store_revoke(&body.platform, &body.user_id)
        })?
    }

    /// Run `change` in the named profile's scope: a bound home plus that
    /// profile's `.env` scope. `None`, empty, and `current` mean the effective
    /// home; a name resolving to the process home runs without a scope; any
    /// other name flips the process to multi-profile hosting first.
    pub fn pairing_change<T>(
        &mut self,
        profile: Option<&str>,
        change: impl FnOnce(&mut Self) -> T,
    ) -> Result<T, PairingError> {
        let requested = profile.unwrap_or("").trim().to_owned();
        let home = if requested.is_empty() || requested.eq_ignore_ascii_case("current") {
            None
        } else {
            Some(self.resolve_profile_dir(&requested)?)
        };
        let Some(home) = home else {
            return Ok(change(self));
        };
        if self.is_process_home(&home) {
            return Ok(change(self));
        }
        self.activate_multi_profile_hosting();
        let scope = self.build_profile_scope(&home);
        let previous = self.bound.replace(BoundScope { home, scope });
        let result = change(self);
        self.bound = previous;
        Ok(result)
    }

    /// The home whose store a change for `profile` uses: the effective home for
    /// no name (or `current`), and a named profile only once it exists.
    fn store_home(&self, profile: Option<&str>) -> Result<PathBuf, PairingError> {
        let named = profile
            .map(str::trim)
            .filter(|name| !name.is_empty() && !name.eq_ignore_ascii_case("current"));
        match named {
            Some(name) => self.resolve_profile_dir(name),
            None => Ok(self.hermes_home().to_path_buf()),
        }
    }

    /// Generate a pairing code for `user_id` in `profile`'s store. Only a
    /// salted SHA-256 hash of the code is persisted.
    pub fn generate_code(
        &self,
        profile: Option<&str>,
        platform: &str,
        user_id: &str,
        user_name: &str,
    ) -> Result<String, PairingError> {
        let home = self.store_home(profile)?;
        std::fs::create_dir_all(store_dir(&home))
            .map_err(|error| PairingError::Store(error.to_string()))?;
        let mut pending = read_json_object(&pending_path(&home, platform));
        let code = random_code();
        let salt = random_salt_hex();
        pending.insert(
            random_entry_id(),
            serde_json::json!({
                "hash": hash_code(&salt, &code),
                "salt": salt,
                "user_id": normalize_user_id(platform, user_id),
                "user_name": user_name,
                "created_at": 0,
            }),
        );
        write_json_map(&pending_path(&home, platform), &pending)?;
        Ok(code)
    }

    /// List a profile store's pending requests.
    #[must_use]
    pub fn list_pending(&self, profile: Option<&str>, platform: &str) -> Vec<PendingRequest> {
        let Ok(home) = self.store_home(profile) else {
            return Vec::new(); // an unknown profile has no store to list
        };
        read_json_object(&pending_path(&home, platform))
            .into_iter()
            .filter(|(_entry_id, entry)| entry.get("hash").is_some())
            .map(|(entry_id, entry)| PendingRequest {
                request_id: entry_id,
                user_id: entry
                    .get("user_id")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                user_name: entry
                    .get("user_name")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
            })
            .collect()
    }

    /// Add a user to the approved list and mirror the grant into the
    /// operator's allowlist when one is configured. Runs inside a scope.
    pub fn store_approve_user(
        &mut self,
        platform: &str,
        user_id: &str,
        user_name: &str,
    ) -> Result<(), PairingError> {
        let home = self.hermes_home().to_path_buf();
        std::fs::create_dir_all(store_dir(&home))
            .map_err(|error| PairingError::Store(error.to_string()))?;
        let mut approved = read_json_object(&approved_path(&home, platform));
        let normalized = normalize_user_id(platform, user_id);
        let matching: Vec<String> = approved
            .keys()
            .filter(|key| user_ids_match(platform, key, &normalized))
            .cloned()
            .collect();
        for key in matching {
            approved.remove(&key);
        }
        approved.insert(
            normalized.clone(),
            serde_json::json!({"user_name": user_name, "approved_at": 0}),
        );
        write_json_map(&approved_path(&home, platform), &approved)?;
        self.sync_allowlist_add(platform, &normalized);
        Ok(())
    }

    /// Approve a pairing code and add its user to the approved list. Runs
    /// inside a scope; the allowlist mirror reads the current list under the
    /// store lock, so an overlapping revoke is kept.
    pub fn store_approve_code(
        &mut self,
        platform: &str,
        code: &str,
    ) -> Result<Option<Approval>, PairingError> {
        let home = self.hermes_home().to_path_buf();
        let mut pending = read_json_object(&pending_path(&home, platform));
        let cleaned: String = code
            .chars()
            .filter(|character| !character.is_whitespace())
            .map(|character| character.to_ascii_uppercase())
            .collect();
        let snapshot = pending.clone();
        for (entry_id, entry) in snapshot {
            let Some(entry_hash) = entry.get("hash").and_then(serde_json::Value::as_str) else {
                continue;
            };
            let Some(salt) = entry.get("salt").and_then(serde_json::Value::as_str) else {
                continue;
            };
            if entry_hash.eq_ignore_ascii_case(&hash_code(salt, &cleaned)) {
                pending.remove(&entry_id);
                write_json_map(&pending_path(&home, platform), &pending)?;
                return self.finish_approval(&home, platform, entry).map(Some);
            }
        }
        Ok(None)
    }

    /// Approve a pending request by its server-side request id. Runs inside a
    /// scope; a request id is only obtainable by an authenticated admin, so a
    /// stale id is "the row expired", not an attack.
    pub fn store_approve_request(
        &mut self,
        platform: &str,
        request_id: &str,
    ) -> Result<Option<Approval>, PairingError> {
        let home = self.hermes_home().to_path_buf();
        let mut pending = read_json_object(&pending_path(&home, platform));
        let wanted = request_id.trim().to_ascii_lowercase();
        if wanted.is_empty() {
            return Ok(None);
        }
        let snapshot = pending.clone();
        for (entry_id, entry) in snapshot {
            if entry_id.trim().to_ascii_lowercase() == wanted {
                pending.remove(&entry_id);
                write_json_map(&pending_path(&home, platform), &pending)?;
                return self.finish_approval(&home, platform, entry).map(Some);
            }
        }
        Ok(None)
    }

    #[allow(clippy::needless_pass_by_value)]
    fn finish_approval(
        &mut self,
        home: &Path,
        platform: &str,
        entry: serde_json::Value,
    ) -> Result<Approval, PairingError> {
        let user_id = entry
            .get("user_id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let user_name = entry
            .get("user_name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let mut approved = read_json_object(&approved_path(home, platform));
        let matching: Vec<String> = approved
            .keys()
            .filter(|key| user_ids_match(platform, key, &user_id))
            .cloned()
            .collect();
        for key in matching {
            approved.remove(&key);
        }
        approved.insert(
            user_id.clone(),
            serde_json::json!({"user_name": user_name, "approved_at": 0}),
        );
        write_json_map(&approved_path(home, platform), &approved)?;
        self.sync_allowlist_add(platform, &user_id);
        Ok(Approval { user_id, user_name })
    }

    /// Remove a user and invalidate their pending codes; returns whether the
    /// user was found. Runs inside a scope; the allowlist mirror is kept in
    /// sync under the same lock.
    pub fn store_revoke(&mut self, platform: &str, user_id: &str) -> Result<bool, PairingError> {
        let home = self.hermes_home().to_path_buf();
        let mut approved = read_json_object(&approved_path(&home, platform));
        let matching: Vec<String> = approved
            .keys()
            .filter(|key| user_ids_match(platform, key, user_id))
            .cloned()
            .collect();
        if matching.is_empty() {
            return Ok(false);
        }
        let mut pending = read_json_object(&pending_path(&home, platform));
        let stale: Vec<String> = pending
            .iter()
            .filter(|(_entry_id, entry)| {
                entry
                    .get("user_id")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|entry_user| user_ids_match(platform, entry_user, user_id))
            })
            .map(|(entry_id, _entry)| entry_id.clone())
            .collect();
        for entry_id in stale {
            pending.remove(&entry_id);
        }
        write_json_map(&pending_path(&home, platform), &pending)?;
        for key in matching {
            approved.remove(&key);
        }
        write_json_map(&approved_path(&home, platform), &approved)?;
        self.sync_allowlist_remove(platform, user_id);
        Ok(true)
    }

    fn sync_allowlist_add(&mut self, platform: &str, user_id: &str) {
        self.refresh_bound_scope();
        let Some(env_var) = allowlist_env_for_platform(platform) else {
            return;
        };
        let current = self.read_allowlist_env(env_var);
        if current.trim().is_empty() {
            return; // an unconfigured allowlist is never materialized
        }
        let ids = split_allowlist(&current);
        if ids.iter().any(|entry| entry.as_str() == "*")
            || ids.iter().any(|entry| entry.as_str() == user_id)
        {
            return;
        }
        let mut updated = ids;
        updated.push(user_id.to_owned());
        self.write_allowlist_env(env_var, &updated);
    }

    fn sync_allowlist_remove(&mut self, platform: &str, user_id: &str) {
        let Some(env_var) = allowlist_env_for_platform(platform) else {
            return;
        };
        self.refresh_bound_scope();
        for source in [AllowlistSource::SavedLaunch, AllowlistSource::Scoped] {
            let raw = match source {
                AllowlistSource::SavedLaunch => self.read_saved_launch_allowlist(env_var),
                AllowlistSource::Scoped => self.read_allowlist_env(env_var),
            };
            let ids = split_allowlist(&raw);
            let remaining = purge_allowlist_entries(&ids, platform, user_id);
            if remaining.len() < ids.len() {
                self.write_allowlist_env(env_var, &remaining);
                self.sync_live_adapter_allowlist_remove(platform, user_id);
                return;
            }
        }
    }

    /// Read a platform allowlist env var through the profile secret scope:
    /// under multiplexing the process env may hold another profile's list, so
    /// a scoped miss returns empty rather than borrowing it.
    fn read_allowlist_env(&self, env_var: &str) -> String {
        match &self.bound {
            Some(bound) => bound
                .scope
                .get(env_var)
                .cloned()
                .unwrap_or_default()
                .trim()
                .to_owned(),
            None => self
                .process_env
                .get(env_var)
                .cloned()
                .unwrap_or_default()
                .trim()
                .to_owned(),
        }
    }

    /// The launch profile's list with its `.env` ahead of the process env, or
    /// empty under a bound scope: the process env misses a user that another
    /// process or a settings page added to `.env`.
    fn read_saved_launch_allowlist(&self, env_var: &str) -> String {
        if self.bound.is_some() || !self.is_process_home(self.hermes_home()) {
            return String::new();
        }
        self.launch_scope_value(self.hermes_home(), env_var)
    }

    /// Best-effort persist (an empty list removes the key); the pairing store
    /// grant still authorizes via the union, so a mirror that cannot be written
    /// never turns a grant or revoke whose store was already committed into an
    /// error. The launch profile's own change also follows the process env and
    /// the frozen launch env, or the next one starts from the old list.
    fn write_allowlist_env(&mut self, env_var: &str, ids: &[String]) {
        let home = self.hermes_home().to_path_buf();
        let joined = ids.join(",");
        let value = if ids.is_empty() {
            None
        } else {
            Some(joined.as_str())
        };
        if let Err(error) = save_env_value(&home, env_var, value) {
            tracing::warn!("could not mirror the allowlist into {home:?}: {error}");
            return;
        }
        if self.bound.is_none() && self.is_process_home(&home) {
            self.publish_launch_env_edit(env_var, value);
        }
    }

    /// The launch profile saved or removed `name` in its own `.env` outside any
    /// scope: the process env and the frozen launch env must follow, or the old
    /// value would stay there and supply every name the `.env` lacks. Never
    /// called for another profile's value.
    fn publish_launch_env_edit(&mut self, name: &str, value: Option<&str>) {
        self.disowned_launch_values.insert(name.to_owned());
        match value {
            Some(value) => {
                self.process_env.insert(name.to_owned(), value.to_owned());
            }
            None => {
                self.process_env.remove(name);
            }
        }
        if self.launch_snapshot_frozen {
            match value {
                Some(value) => {
                    self.launch_snapshot
                        .insert(name.to_owned(), value.to_owned());
                }
                None => {
                    self.launch_snapshot.remove(name);
                }
            }
        }
    }

    fn sync_live_adapter_allowlist_remove(&mut self, platform: &str, user_id: &str) {
        let platform_name = platform.trim().to_ascii_lowercase();
        if platform_name.is_empty() || user_id.trim().is_empty() {
            return;
        }
        let Some(target) = self.live_adapter_mapping_target() else {
            return;
        };
        let Some(runner) = self.runner.as_mut() else {
            return;
        };
        let bots: Vec<&mut MockBot> = match target {
            AdapterMap::Primary => runner.adapters.values_mut().collect(),
            AdapterMap::Profile(name) => runner
                .profile_adapters
                .get_mut(&name)
                .into_iter()
                .flat_map(|mapping| mapping.values_mut())
                .collect(),
        };
        for bot in bots {
            if bot.platform.trim().to_ascii_lowercase() != platform_name {
                continue;
            }
            let remaining: Vec<String> = bot
                .allowed_user_ids
                .iter()
                .filter(|entry| {
                    entry.as_str() == "*" || !user_ids_match(&platform_name, entry, user_id)
                })
                .cloned()
                .collect();
            bot.allowed_user_ids = remaining.into_iter().collect();
        }
    }

    /// The active profile's own adapter map: matched by resolved directory (the
    /// runner keys the maps by folder name, and that folder may be a link), or
    /// the primary map when it belongs to this very profile.
    fn live_adapter_mapping_target(&self) -> Option<AdapterMap> {
        let runner = self.runner.as_ref()?;
        let home = self.hermes_home().to_path_buf();
        for name in runner.profile_adapters.keys() {
            let Ok(directory) = self.profile_dir(name) else {
                continue;
            };
            if home_key(&directory) == home_key(&home) {
                return Some(AdapterMap::Profile(name.clone()));
            }
        }
        let profile_name = profile_name_for_home(&home, &self.root);
        let launched = self.is_process_home(&home);
        let primary = if runner.primary_profile_name.is_empty() {
            "default"
        } else {
            runner.primary_profile_name.as_str()
        };
        let take_primary = if primary == "default" {
            profile_name.as_deref() == Some("default") || (profile_name.is_none() && launched)
        } else {
            launched
        };
        take_primary.then_some(AdapterMap::Primary)
    }
}

#[derive(Debug)]
enum AllowlistSource {
    SavedLaunch,
    Scoped,
}

/// True for a bare profile folder name: not empty, not `.`/`..` and not a dot
/// entry, no path separator, no drive-letter colon and no NUL or control
/// character, so joining it under `profiles/` cannot name another directory.
fn is_safe_profile_name(name: &str) -> bool {
    let trimmed = name.trim();
    !trimmed.is_empty()
        && !trimmed.starts_with('.')
        && !trimmed.contains(['/', '\\', ':', '\0'])
        && !trimmed.chars().any(char::is_control)
}

fn store_dir(home: &Path) -> PathBuf {
    home.join("platforms").join("pairing")
}

fn approved_path(home: &Path, platform: &str) -> PathBuf {
    store_dir(home).join(format!("{platform}-approved.json"))
}

fn pending_path(home: &Path, platform: &str) -> PathBuf {
    store_dir(home).join(format!("{platform}-pending.json"))
}

fn read_json_object(path: &Path) -> BTreeMap<String, serde_json::Value> {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    serde_json::from_str(&text).unwrap_or_default()
}

fn write_json_map(
    path: &Path,
    values: &BTreeMap<String, serde_json::Value>,
) -> Result<(), PairingError> {
    let object: serde_json::Map<String, serde_json::Value> = values
        .iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let body = serde_json::to_string(&serde_json::Value::Object(object))
        .map_err(|error| PairingError::Store(error.to_string()))?;
    std::fs::write(path, body).map_err(|error| PairingError::Store(error.to_string()))
}

fn hash_code(salt_hex: &str, code: &str) -> String {
    let mut material = salt_bytes(salt_hex);
    material.extend_from_slice(code.as_bytes());
    Redactor::sha256_hex(&material)
}

fn salt_bytes(salt_hex: &str) -> Vec<u8> {
    (0..salt_hex.len() / 2)
        .filter_map(|index| {
            let pair = salt_hex.get(index * 2..index * 2 + 2)?;
            u8::from_str_radix(pair, 16).ok()
        })
        .collect()
}

fn random_code() -> String {
    const ALPHABET: [u8; 32] = *b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
    uuid::Uuid::new_v4()
        .as_bytes()
        .iter()
        .take(8)
        .filter_map(|byte| ALPHABET.get(usize::from(*byte) % ALPHABET.len()).copied())
        .map(char::from)
        .collect()
}

fn random_entry_id() -> String {
    let hex = uuid::Uuid::new_v4().simple().to_string();
    hex.chars().take(16).collect()
}

fn random_salt_hex() -> String {
    let hex = uuid::Uuid::new_v4().simple().to_string();
    hex.chars().take(32).collect()
}

/// The canonical profile id owning `path`, or `None` when it is not a profile
/// home: the default home is the root itself, a named profile lives under
/// `profiles/`, anything else is no profile's folder.
#[must_use]
pub fn profile_name_for_home(path: &Path, root: &Path) -> Option<String> {
    if path.as_os_str().is_empty() {
        return None;
    }
    if home_key(path) == home_key(root) {
        return Some("default".to_owned());
    }
    let cleaned = lexical_clean(path);
    let name = cleaned
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())?;
    let parent_is_profiles = cleaned.parent().is_some_and(|parent| {
        parent
            .file_name()
            .is_some_and(|parent_name| parent_name == "profiles")
    });
    if parent_is_profiles && !name.starts_with('.') {
        return Some(name);
    }
    None
}

/// The temp-directory prefix for a staged inline notary key.
pub const NOTARY_TEMP_DIR_PREFIX: &str = "hermes-notary-";

/// The file name of a staged inline notary key inside its private directory.
pub const NOTARY_KEY_FILE_NAME: &str = "key.p8";

/// What staging a notary key refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotaryAuthError {
    /// `APPLE_API_KEY` was set but is neither an existing file path nor inline
    /// key content.
    InvalidKey,
    /// The key could not be staged in a private temporary directory.
    Io(String),
}

impl fmt::Display for NotaryAuthError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidKey => write!(
                formatter,
                "APPLE_API_KEY must be a file path or inline .p8 key content"
            ),
            Self::Io(detail) => write!(formatter, "could not stage the notary key: {detail}"),
        }
    }
}

impl std::error::Error for NotaryAuthError {}

/// The notarytool authentication arguments plus the cleanup of any staged key.
#[derive(Debug)]
pub struct NotaryAuth {
    args: Vec<String>,
    temp_dir: Option<PathBuf>,
}

impl NotaryAuth {
    /// The arguments to hand to `xcrun notarytool`.
    #[must_use]
    pub fn args(&self) -> &[String] {
        &self.args
    }

    /// The key file path, when the arguments carry `--key`.
    #[must_use]
    pub fn key_path(&self) -> Option<&Path> {
        let index = self.args.iter().position(|argument| argument == "--key")?;
        self.args.get(index + 1).map(String::as_str).map(Path::new)
    }

    /// Remove the staged key's whole private directory. A caller-provided key
    /// file is never touched.
    pub fn cleanup(self) -> std::io::Result<()> {
        match self.temp_dir {
            Some(temp_dir) => std::fs::remove_dir_all(&temp_dir),
            None => Ok(()),
        }
    }
}

/// True when `value` looks like inline `.p8` key content.
#[must_use]
pub fn inline_key_looks_valid(value: &str) -> bool {
    value.contains("BEGIN PRIVATE KEY") && value.contains("END PRIVATE KEY")
}

/// A staged notary key: either the caller's own file or an owner-only temp copy.
#[derive(Debug)]
pub struct StagedKey {
    /// The path notarytool reads the key from.
    pub path: PathBuf,
    temp_dir: Option<PathBuf>,
}

/// Stage `raw_value` as the notary key: an existing file passes through; key
/// content is written into a fresh owner-only temporary directory behind an
/// exclusive-create owner-only file, so another account can neither read the
/// key nor plant a file or link at its path.
pub fn stage_notary_key(raw_value: &str, temp_root: &Path) -> Result<StagedKey, NotaryAuthError> {
    let mut write_key: fn(&Path, &str) -> std::io::Result<PathBuf> = write_owner_only_key_file;
    stage_notary_key_with(raw_value, temp_root, &mut write_key)
}

/// [`stage_notary_key`] with an injectable key-file writer, so a refused write is
/// observable. The temporary directory is a guard until the write succeeds: a
/// failure removes it with the guard instead of leaving the staged directory
/// (and its path) behind.
pub fn stage_notary_key_with(
    raw_value: &str,
    temp_root: &Path,
    write_key: &mut dyn FnMut(&Path, &str) -> std::io::Result<PathBuf>,
) -> Result<StagedKey, NotaryAuthError> {
    let value = raw_value.trim();
    if value.is_empty() {
        return Err(NotaryAuthError::InvalidKey);
    }
    if Path::new(value).exists() {
        return Ok(StagedKey {
            path: PathBuf::from(value),
            temp_dir: None,
        });
    }
    if !inline_key_looks_valid(value) {
        return Err(NotaryAuthError::InvalidKey);
    }
    let mut builder = tempfile::Builder::new();
    builder.prefix(NOTARY_TEMP_DIR_PREFIX);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o700));
    }
    let temp_dir = builder
        .tempdir_in(temp_root)
        .map_err(|error| NotaryAuthError::Io(error.to_string()))?;
    let path = write_key(temp_dir.path(), value)
        .map_err(|error| NotaryAuthError::Io(error.to_string()))?;
    Ok(StagedKey {
        path,
        temp_dir: Some(temp_dir.keep()),
    })
}

/// Write `contents` to `dir/key.p8` with `create_new` semantics (a link or file
/// already at the path is refused) and owner-only permissions on Unix.
pub fn write_owner_only_key_file(dir: &Path, contents: &str) -> std::io::Result<PathBuf> {
    let key_path = dir.join(NOTARY_KEY_FILE_NAME);
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&key_path)?;
    file.write_all(contents.as_bytes())?;
    Ok(key_path)
}

/// Resolve the notarytool authentication from `env`: a keychain profile wins,
/// then key file or inline key content with its id and issuer, else `None`.
pub fn resolve_notary_auth(
    env: &BTreeMap<String, String>,
) -> Result<Option<NotaryAuth>, NotaryAuthError> {
    resolve_notary_auth_in(env, &std::env::temp_dir())
}

/// [`resolve_notary_auth`] with an explicit temporary root (the shared temp
/// directory in production, a private one in tests).
pub fn resolve_notary_auth_in(
    env: &BTreeMap<String, String>,
    temp_root: &Path,
) -> Result<Option<NotaryAuth>, NotaryAuthError> {
    let profile = env
        .get("APPLE_NOTARY_PROFILE")
        .map(String::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty());
    if let Some(profile) = profile {
        return Ok(Some(NotaryAuth {
            args: vec!["--keychain-profile".to_owned(), profile.to_owned()],
            temp_dir: None,
        }));
    }
    let key_id = env
        .get("APPLE_API_KEY_ID")
        .map(String::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let issuer = env
        .get("APPLE_API_ISSUER")
        .map(String::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let raw_key = env
        .get("APPLE_API_KEY")
        .map(String::as_str)
        .filter(|value| !value.trim().is_empty());
    let (Some(key_id), Some(issuer), Some(raw_key)) = (key_id, issuer, raw_key) else {
        return Ok(None);
    };
    let staged = stage_notary_key(raw_key, temp_root)?;
    Ok(Some(NotaryAuth {
        args: vec![
            "--key".to_owned(),
            staged.path.to_string_lossy().into_owned(),
            "--key-id".to_owned(),
            key_id.to_owned(),
            "--issuer".to_owned(),
            issuer.to_owned(),
        ],
        temp_dir: staged.temp_dir,
    }))
}

/// The `xcrun notarytool submit` invocation for `artifact`, ending with `--wait`.
#[must_use]
pub fn notarytool_submit_args(artifact: &Path, auth: &NotaryAuth) -> Vec<String> {
    let mut args = vec![
        "notarytool".to_owned(),
        "submit".to_owned(),
        artifact.to_string_lossy().into_owned(),
    ];
    args.extend_from_slice(auth.args());
    args.push("--wait".to_owned());
    args
}

/// Launcher command names, in lockstep with the installer and repair surfaces.
pub const WINDOWS_BIN_LAUNCHERS: [&str; 2] = ["hermes", "hermes-acp"];

/// The convenience commands a user bin exposes, including the agent forwarder.
pub const CONVENIENCE_COMMANDS: [&str; 3] = ["hermes", "hermes-acp", "hermes-agent"];

const OWNED_LAUNCHER_PATHS: [&str; 7] = [
    "hermes",
    "run_agent.py",
    "venv/bin/python",
    "venv/bin/python3",
    "venv/bin/hermes",
    ".hermes/bin/hermes",
    ".hermes/bin/hermes-acp",
];

/// What a launcher publication did with each command.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Publication {
    /// Each command that starts this install mapped to whether it was
    /// rewritten. One that belongs to another account stays as it is and still
    /// counts: it is not a failure.
    pub published: BTreeMap<PathBuf, bool>,
    /// Commands left untouched because another account owns them.
    pub left_for_other_account: Vec<PathBuf>,
}

/// What refused a launcher operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LauncherError {
    /// The install's own launchers could not be published.
    Publication(String),
    /// A launcher file operation failed.
    Io(String),
}

impl fmt::Display for LauncherError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Publication(detail) => write!(formatter, "{detail}"),
            Self::Io(detail) => write!(formatter, "launcher publication failed: {detail}"),
        }
    }
}

impl std::error::Error for LauncherError {}

/// The user-bin environment launcher publication runs in: the user's home, the
/// default Hermes root, the effective uid, and ownership overrides standing in
/// for another account's files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LauncherEnvironment {
    /// The user's home directory.
    pub home: PathBuf,
    /// The default Hermes root (`get_default_hermes_root`).
    pub default_root: PathBuf,
    /// The effective uid, when the platform has one.
    pub euid: Option<u32>,
    /// Ownership overrides for files whose real owner cannot be arranged in a
    /// test (the patched `lstat` of the upstream suite).
    pub uid_overrides: BTreeMap<PathBuf, u32>,
}

impl LauncherEnvironment {
    /// The environment of the running user.
    #[must_use]
    pub fn new(home: PathBuf, default_root: PathBuf) -> Self {
        Self {
            home,
            default_root,
            euid: current_euid(),
            uid_overrides: BTreeMap::new(),
        }
    }

    fn uid_of(&self, path: &Path, follow: bool) -> Option<u32> {
        if let Some(uid) = self.uid_overrides.get(path) {
            return Some(*uid);
        }
        let metadata = if follow {
            std::fs::metadata(path).ok()
        } else {
            std::fs::symlink_metadata(path).ok()
        };
        metadata.as_ref().and_then(uid_of_metadata)
    }

    /// A system wrapper can dispatch to this install without being this user's
    /// to replace. In a directory the user owns (the home bin after one
    /// privileged run) every entry is; root may replace any launcher.
    #[must_use]
    pub fn may_replace(&self, target: &Path) -> bool {
        let Some(euid) = self.euid else {
            return true; // no geteuid on this platform
        };
        if euid == 0 {
            return true;
        }
        if self.uid_of(target, false) == Some(euid) {
            return true;
        }
        target
            .parent()
            .is_some_and(|parent| self.uid_of(parent, true) == Some(euid))
    }
}

#[cfg(unix)]
#[allow(clippy::unnecessary_wraps)]
fn uid_of_metadata(metadata: &std::fs::Metadata) -> Option<u32> {
    use std::os::unix::fs::MetadataExt;
    Some(metadata.uid())
}

#[cfg(not(unix))]
fn uid_of_metadata(_metadata: &std::fs::Metadata) -> Option<u32> {
    None
}

/// The effective uid of this process, or `None` where the platform has none.
#[must_use]
pub fn current_euid() -> Option<u32> {
    #[cfg(unix)]
    {
        Some(rustix::process::geteuid().as_raw())
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// The user's home directory.
#[must_use]
pub fn user_home() -> PathBuf {
    #[cfg(unix)]
    {
        std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from)
    }
    #[cfg(not(unix))]
    {
        std::env::var_os("USERPROFILE").map_or_else(|| PathBuf::from("."), PathBuf::from)
    }
}

/// The default Hermes root under the user's home.
#[must_use]
pub fn default_hermes_root() -> PathBuf {
    user_home().join(".hermes")
}

/// Whether this user may replace `target`, reading the real ownership.
#[must_use]
pub fn may_replace_launcher(target: &Path) -> bool {
    LauncherEnvironment {
        home: user_home(),
        default_root: default_hermes_root(),
        euid: current_euid(),
        uid_overrides: BTreeMap::new(),
    }
    .may_replace(target)
}

/// Quote one shell word the way `shlex.join` does.
fn shell_quote(argument: &str) -> String {
    let plain = !argument.is_empty()
        && !argument.chars().any(|character| {
            matches!(
                character,
                '\'' | '"'
                    | ' '
                    | '\t'
                    | '\n'
                    | '$'
                    | '*'
                    | '?'
                    | '\\'
                    | '#'
                    | ';'
                    | '&'
                    | '|'
                    | '('
                    | ')'
                    | '<'
                    | '>'
                    | '`'
            )
        });
    if plain {
        return argument.to_owned();
    }
    format!("'{}'", argument.replace('\'', r"'\''"))
}

/// The `#!/bin/sh` forwarder body for `command`.
#[must_use]
pub fn shell_launcher_body(command: &[String]) -> String {
    let joined = command
        .iter()
        .map(|argument| shell_quote(argument))
        .collect::<Vec<_>>()
        .join(" ");
    format!("#!/bin/sh\nexec {joined} \"$@\"\n")
}

/// Split a shell script the way `shlex.split` with comments does, or `None`
/// on an unterminated quote or escape. A `#` that starts a word comments out the
/// rest of that line only: every launcher this module mints opens with
/// `#!/bin/sh`, and the commands after it still have to be read.
fn shell_split(text: &str) -> Option<Vec<String>> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut characters = text.chars();
    while let Some(character) = characters.next() {
        match character {
            '\\' => {
                let escaped = characters.next()?;
                current.push(escaped);
                in_token = true;
            }
            '\'' => {
                in_token = true;
                for quoted in characters.by_ref() {
                    if quoted == '\'' {
                        break;
                    }
                    current.push(quoted);
                }
            }
            '"' => {
                in_token = true;
                for quoted in characters.by_ref() {
                    if quoted == '"' {
                        break;
                    }
                    current.push(quoted);
                }
            }
            '#' if !in_token => {
                for skipped in characters.by_ref() {
                    if skipped == '\n' {
                        break;
                    }
                }
            }
            separator if separator.is_whitespace() => {
                if in_token {
                    tokens.push(std::mem::take(&mut current));
                    in_token = false;
                }
            }
            other => {
                current.push(other);
                in_token = true;
            }
        }
    }
    if in_token {
        tokens.push(current);
    }
    Some(tokens)
}

fn is_executable(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path).is_ok_and(|metadata| metadata.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file())
    }
}

fn make_executable(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Ok(())
    }
}

/// Write a launcher body through a staging file, keeping an identical,
/// executable target as it is.
fn write_launcher_body(target: &Path, body: &str) -> std::io::Result<()> {
    if !target.is_symlink()
        && let Ok(existing) = std::fs::read(target)
        && existing == body.as_bytes()
        && is_executable(target)
    {
        return Ok(());
    }
    let staging = target.with_extension("hermes-staging");
    std::fs::write(&staging, body)?;
    let result = make_executable(&staging).and_then(|()| std::fs::rename(&staging, target));
    if result.is_err() {
        let _ = std::fs::remove_file(&staging);
    }
    result
}

/// Write a shell forwarder for `command` at `target`.
pub fn write_shell_launcher(target: &Path, command: &[String]) -> std::io::Result<()> {
    write_launcher_body(target, &shell_launcher_body(command))
}

/// The store launcher body for `name`: it starts this install's own Python with
/// the checkout on `sys.path`, which is exactly what the ownership check
/// recognizes later.
#[must_use]
pub fn mint_store_launcher_body(name: &str, store_python: &Path, root: &Path) -> String {
    let root_text = display_path(root);
    let bootstrap = format!(
        "import sys; sys.path.insert(0, \"{root_text}\"); from hermes_cli.main import main; main()"
    );
    let command = vec![
        store_python.to_string_lossy().into_owned(),
        "-I".to_owned(),
        "-c".to_owned(),
        bootstrap,
    ];
    let _ = name;
    shell_launcher_body(&command)
}

/// The committed Python tool of the checkout's store, when it exists.
#[must_use]
pub fn resolve_store_python(repo_root: &Path) -> Option<PathBuf> {
    #[cfg(unix)]
    {
        let candidate = repo_root.join("venv").join("bin").join("python");
        candidate.is_file().then_some(candidate)
    }
    #[cfg(not(unix))]
    {
        let candidate = repo_root.join("venv").join("Scripts").join("python.exe");
        candidate.is_file().then_some(candidate)
    }
}

/// Publish one launcher bound to the store Python, or `None` when the tools or
/// the write are missing.
#[must_use]
pub fn stage_launcher(name: &str, repo_root: &Path, out_dir: &Path) -> Option<PathBuf> {
    let store_python = resolve_store_python(repo_root)?;
    let target = out_dir.join(name);
    let body = mint_store_launcher_body(name, &store_python, repo_root);
    write_launcher_body(&target, &body).ok()?;
    Some(target)
}

fn path_equals(left: &Path, right: &Path) -> bool {
    real_path(left) == real_path(right)
}

/// What one launcher synchronization published.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct LauncherSync {
    /// Paths published for the requested output, whether rewritten or left to
    /// another account.
    pub published: Vec<PathBuf>,
    /// Paths left untouched because another account owns them.
    pub left_for_other_account: Vec<PathBuf>,
}

/// Publish the exact-install commands into the checkout's own bin, then the
/// conveniences into `out_dir` (unless it is the same directory). A publication
/// that cannot name every command returns nothing, so callers fail closed.
#[must_use]
pub fn ensure_install_launchers(
    repo_root: &Path,
    out_dir: &Path,
    environment: &LauncherEnvironment,
) -> LauncherSync {
    let root = real_path(repo_root);
    let local = root.join(".hermes").join("bin");
    // A checkout bin that cannot be created has no commands to publish here, so
    // the caller fails closed instead of reporting a partial publication.
    if std::fs::create_dir_all(&local).is_err() {
        return LauncherSync::default();
    }
    let mut published: Vec<PathBuf> = Vec::new();
    for name in WINDOWS_BIN_LAUNCHERS {
        if let Some(path) = stage_launcher(name, &root, &local) {
            published.push(path);
        }
    }
    if path_equals(out_dir, &local) {
        return LauncherSync {
            published,
            left_for_other_account: Vec::new(),
        };
    }
    if published.len() != WINDOWS_BIN_LAUNCHERS.len() {
        return LauncherSync::default();
    }
    let names: Vec<&str> = WINDOWS_BIN_LAUNCHERS.to_vec();
    match publish_conveniences(&root, out_dir, &names, true, environment) {
        Ok(publication) => LauncherSync {
            published: publication.published.into_keys().collect(),
            left_for_other_account: publication.left_for_other_account,
        },
        Err(_) => LauncherSync::default(),
    }
}

/// User-bin commands forward to durable local launchers, not a Python pin:
/// each command that starts this install is rewritten unless it belongs to
/// another account, in which case it stays as it is and still counts.
pub fn publish_conveniences(
    root: &Path,
    out_dir: &Path,
    names: &[&str],
    create: bool,
    environment: &LauncherEnvironment,
) -> Result<Publication, LauncherError> {
    if create {
        std::fs::create_dir_all(out_dir).map_err(|error| LauncherError::Io(error.to_string()))?;
    } else if !out_dir.is_dir() {
        return Ok(Publication::default());
    }
    let mut publication = Publication::default();
    for name in names {
        let target = out_dir.join(name);
        if !create || target.exists() || target.is_symlink() {
            if !owns_launcher(&target, root) {
                continue;
            }
            if !environment.may_replace(&target) {
                publication.left_for_other_account.push(target.clone());
                publication.published.insert(target, false);
                continue;
            }
        }
        let was_symlink = target.is_symlink();
        let before = (!was_symlink)
            .then(|| std::fs::read(&target).ok())
            .flatten();
        let command = if *name == "hermes-agent" {
            vec![
                root.join(".hermes")
                    .join("bin")
                    .join("hermes")
                    .to_string_lossy()
                    .into_owned(),
                "--run-module".to_owned(),
                "run_agent".to_owned(),
            ]
        } else {
            vec![
                root.join(".hermes")
                    .join("bin")
                    .join(name)
                    .to_string_lossy()
                    .into_owned(),
            ]
        };
        write_shell_launcher(&target, &command)
            .map_err(|error| LauncherError::Io(error.to_string()))?;
        let after = std::fs::read(&target).ok();
        let changed = was_symlink || before != after;
        publication.published.insert(target, changed);
    }
    Ok(publication)
}

/// Recognize our old source and store launchers, never a mere mention in a
/// comment: a symlink into the checkout, a token naming one of the checkout's
/// entry points, the Python bootstrap, or the sibling-hermes ACP forwarder.
/// A checkout reached through a symlinked prefix, as macOS reaches `/var`
/// through `/private/var`, has two spellings; both name the same checkout.
#[must_use]
pub fn owns_launcher(target: &Path, root: &Path) -> bool {
    let root_real = real_path(root);
    if target.is_symlink() {
        return path_within(&real_path(target), &root_real);
    }
    let Ok(text) = std::fs::read_to_string(target) else {
        return false;
    };
    let Some(tokens) = shell_split(&text) else {
        return false;
    };
    let roots = [display_path(root), display_path(&root_real)];
    let owned: BTreeSet<String> = roots
        .iter()
        .flat_map(|base| {
            OWNED_LAUNCHER_PATHS.iter().map(move |relative| {
                Path::new(base)
                    .join(relative)
                    .to_string_lossy()
                    .into_owned()
            })
        })
        .collect();
    if tokens.iter().any(|token| owned.contains(token)) {
        return true;
    }
    if tokens.iter().any(|token| {
        (token.contains('/') || token.contains('\\'))
            && owned.contains(&display_path(&real_path(Path::new(token))))
    }) {
        return true;
    }
    if tokens.iter().any(|token| {
        roots
            .iter()
            .any(|base| token.contains(&format!("sys.path.insert(0, \"{base}\")")))
    }) {
        return true;
    }
    if target.file_name().is_some_and(|name| name == "hermes-acp") {
        let sibling = target.with_file_name("hermes");
        return tokens
            == vec![
                "exec".to_owned(),
                sibling.to_string_lossy().into_owned(),
                "acp".to_owned(),
                "$@".to_owned(),
            ]
            && owns_launcher(&sibling, root);
    }
    false
}

/// Expose this install's commands: the user bin always gains or repairs them,
/// while an existing FHS or custom-home exposure is repaired only when it is
/// ours, and beside another account's hermes the commands that are ours are
/// repaired but none are added.
pub fn expose_cli_in(
    root: &Path,
    create: bool,
    environment: &LauncherEnvironment,
) -> Result<Vec<String>, LauncherError> {
    let local = root.join(".hermes").join("bin");
    let sync = ensure_install_launchers(root, &local, environment);
    if sync.published.len() != WINDOWS_BIN_LAUNCHERS.len() {
        return Err(LauncherError::Publication(
            "source launcher publication failed".to_owned(),
        ));
    }
    let mut directories: Vec<(PathBuf, bool)> =
        vec![(environment.home.join(".local").join("bin"), create)];
    #[cfg(unix)]
    let candidates = vec![
        environment.default_root.join("bin"),
        PathBuf::from("/usr/local/bin"),
    ];
    #[cfg(not(unix))]
    let candidates = vec![environment.default_root.join("bin")];
    for directory in candidates {
        if directories
            .iter()
            .any(|(existing, _add)| path_equals(existing, &directory))
        {
            continue;
        }
        let hermes = directory.join("hermes");
        if !create || owns_launcher(&hermes, root) {
            let add = create && environment.may_replace(&hermes);
            directories.push((directory, add));
        }
    }
    let mut written: Vec<String> = Vec::new();
    let names: Vec<&str> = CONVENIENCE_COMMANDS.to_vec();
    for (directory, add) in &directories {
        let publication = publish_conveniences(root, directory, &names, *add, environment)?;
        for (path, changed) in &publication.published {
            if *changed {
                written.push(
                    path.file_name()
                        .map_or_default(|name| name.to_string_lossy().into_owned()),
                );
            }
        }
    }
    Ok(written)
}

/// [`expose_cli_in`] for the running user's real environment.
pub fn expose_cli(root: &Path, create: bool) -> Result<Vec<String>, LauncherError> {
    expose_cli_in(
        root,
        create,
        &LauncherEnvironment::new(user_home(), default_hermes_root()),
    )
}

/// What the launcher materializer printed or refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaterializerRun {
    /// The published launcher paths, as the CLI prints them.
    pub written: Vec<PathBuf>,
    /// Launchers left to another account, as the CLI logs them.
    pub left_for_other_account: Vec<PathBuf>,
}

/// A materializer exit: the message the CLI prints before failing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaterializerFailure {
    /// The process exit code.
    pub exit_code: i32,
    /// The refusal message.
    pub message: String,
}

/// The source launcher publication CLI: setup stops when this command fails,
/// so a launcher left to its owner is not a failure while a publication that
/// cannot name every command exits nonzero.
pub fn run_launcher_materializer(
    repo_root: &Path,
    out_dir: &Path,
    environment: &LauncherEnvironment,
) -> Result<MaterializerRun, MaterializerFailure> {
    if resolve_store_python(repo_root).is_none() {
        return Err(MaterializerFailure {
            exit_code: 1,
            message: "hermes: store interpreter is missing; finish pm install before publishing launchers".to_owned(),
        });
    }
    // The output directory has to exist before anything can be published into it;
    // a failure here is a publication failure the caller sees, never a silent one.
    if std::fs::create_dir_all(out_dir).is_err() {
        return Err(MaterializerFailure {
            exit_code: 1,
            message: "hermes: launcher publication failed".to_owned(),
        });
    }
    let sync = ensure_install_launchers(repo_root, out_dir, environment);
    if sync.published.len() != WINDOWS_BIN_LAUNCHERS.len() {
        return Err(MaterializerFailure {
            exit_code: 1,
            message: "hermes: launcher publication failed".to_owned(),
        });
    }
    Ok(MaterializerRun {
        written: sync.published,
        left_for_other_account: sync.left_for_other_account,
    })
}

/// An inspection of a managed source install on this machine.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SourceInstallInspection {
    /// Whether a source checkout was found.
    pub found: bool,
    /// The checkout root, when found.
    pub source_root: Option<String>,
    /// The CLI shims the checkout owns, another account's included.
    pub cli_shims: Vec<String>,
}

/// Read-only inspection of any managed source install: the default checkout
/// first, then shim-derived candidates, and every CLI shim the chosen checkout
/// owns regardless of which account created it.
#[must_use]
pub fn inspect_source_install(hermes_home: &Path, user_bin: &Path) -> SourceInstallInspection {
    match detect_source_root(hermes_home, user_bin) {
        Some(source_root) => SourceInstallInspection {
            found: true,
            source_root: Some(display_path(&source_root)),
            cli_shims: find_source_cli_shims(&source_root, user_bin)
                .iter()
                .map(|path| display_path(path.as_path()))
                .collect(),
        },
        None => SourceInstallInspection::default(),
    }
}

/// Locate a managed source checkout: the default checkout when it is valid,
/// else the first shim-derived candidate that is one.
#[must_use]
pub fn detect_source_root(hermes_home: &Path, user_bin: &Path) -> Option<PathBuf> {
    let default_checkout = hermes_home.join("hermes-agent");
    if is_valid_source_checkout(&default_checkout) {
        return Some(real_path(&default_checkout));
    }
    for shim in candidate_shim_paths(user_bin) {
        let Some((reference, _dangling)) = source_root_from_shim(&shim) else {
            continue;
        };
        if is_valid_source_checkout(&reference) {
            return Some(real_path(&reference));
        }
    }
    None
}

fn is_valid_source_checkout(candidate: &Path) -> bool {
    candidate.join("hermes_cli").join("__init__.py").is_file()
        || candidate.join("hermes_cli").join("main.py").is_file()
}

/// The CLI shim paths inspection considers, per platform.
#[must_use]
pub fn candidate_shim_paths(user_bin: &Path) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    #[cfg(not(windows))]
    {
        for name in ["hermes", "hermes-acp", "hermes-agent"] {
            candidates.push(user_bin.join(name));
        }
    }
    #[cfg(windows)]
    {
        for name in ["hermes", "hermes-acp", "hermes-agent"] {
            for extension in [".exe", ".cmd", ".ps1"] {
                candidates.push(user_bin.join(format!("{name}{extension}")));
            }
        }
    }
    candidates
}

/// `(referenced checkout, is dangling)` for a CLI shim file or symlink.
#[must_use]
pub fn source_root_from_shim(shim: &Path) -> Option<(PathBuf, bool)> {
    if !shim.exists() && !shim.is_symlink() {
        return None;
    }
    if shim.is_symlink() {
        let raw_target = std::fs::read_link(shim).ok()?;
        let target = if raw_target.is_absolute() {
            raw_target
        } else {
            shim.parent()
                .map(|parent| parent.join(&raw_target))
                .unwrap_or(raw_target)
        };
        let resolved_exists = shim.exists();
        let mut current = Some(target.as_path());
        while let Some(candidate) = current {
            if candidate
                .file_name()
                .is_some_and(|name| name == "venv" || name == ".venv" || name == ".hermes")
            {
                let root = candidate.parent()?;
                return Some((root.to_path_buf(), !resolved_exists));
            }
            if candidate.file_name().is_some_and(|name| name == "hermes")
                && candidate
                    .parent()
                    .is_some_and(|parent| parent.file_name().is_some_and(|name| name == "bin"))
            {
                let root = candidate.parent().and_then(Path::parent)?;
                return Some((root.to_path_buf(), !resolved_exists));
            }
            current = candidate.parent();
        }
        return None;
    }
    if !shim.is_file() {
        return None;
    }
    let text = std::fs::read_to_string(shim).ok()?;
    text_token_checkout(&text)
}

fn text_token_checkout(text: &str) -> Option<(PathBuf, bool)> {
    let tokens = shell_split(text)?;
    for token in tokens {
        let candidate = PathBuf::from(&token);
        if !candidate.is_absolute() {
            continue;
        }
        let mut current = Some(candidate.as_path());
        while let Some(part) = current {
            if part
                .file_name()
                .is_some_and(|name| name == "venv" || name == ".venv" || name == ".hermes")
                && let Some(root) = part.parent()
            {
                return Some((root.to_path_buf(), !root.is_dir()));
            }
            current = part.parent();
        }
    }
    None
}

/// The existing CLI shims owned by `source_root` (never bundle symlinks):
/// matched by referenced checkout first, then by launcher ownership, so another
/// account's link and forwarder for the checkout are still listed.
#[must_use]
pub fn find_source_cli_shims(source_root: &Path, user_bin: &Path) -> Vec<PathBuf> {
    let mut shims = Vec::new();
    let source_key = home_key(source_root);
    for candidate in candidate_shim_paths(user_bin) {
        if !candidate.exists() && !candidate.is_symlink() {
            continue;
        }
        if let Some((reference, _dangling)) = source_root_from_shim(&candidate)
            && home_key(&reference) == source_key
        {
            shims.push(candidate);
            continue;
        }
        if owns_launcher(&candidate, source_root) {
            shims.push(candidate);
        }
    }
    shims
}

/// One 512-byte tar block.
pub const TAR_BLOCK_BYTES: usize = 512;

const ZIP_CENTRAL_SIGNATURE: u32 = 0x0201_4b50;
const ZIP_END_SIGNATURE: u32 = 0x0605_4b50;
const ZIP_LOCAL_HEADER_SIGNATURE: u32 = 0x0403_4b50;
const ZIP_METHOD_STORED: u16 = 0;

/// What an archive operation refused.
#[derive(Debug)]
pub enum ArchiveError {
    /// The archive name has no supported container.
    UnsupportedArchive(String),
    /// The byte stream is not a readable tar or zip.
    Malformed(String),
    /// A member names a path that resolves outside the destination.
    OutsideDestination {
        /// Archive member name.
        member: String,
        /// Resolved target path outside destination.
        path: String,
    },
    /// A symlink member targets an absolute path.
    AbsoluteLink {
        /// Archive member name.
        member: String,
    },
    /// A symlink member resolves outside the destination.
    LinkOutsideDestination {
        /// Archive member name.
        member: String,
        /// Resolved link target outside destination.
        path: String,
    },
    /// The host refused a file operation.
    Io(std::io::Error),
}

impl fmt::Display for ArchiveError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedArchive(name) => write!(formatter, "unsupported archive: {name}"),
            Self::Malformed(detail) => write!(formatter, "malformed archive: {detail}"),
            Self::OutsideDestination { member, path } => {
                write!(
                    formatter,
                    "member {member} would resolve to {path}, outside the destination"
                )
            }
            Self::AbsoluteLink { member } => {
                write!(formatter, "member {member} carries an absolute link target")
            }
            Self::LinkOutsideDestination { member, path } => {
                write!(
                    formatter,
                    "member {member} links to {path}, outside the destination"
                )
            }
            Self::Io(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for ArchiveError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for ArchiveError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// The kinds of tar member the reader produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TarMemberKind {
    /// A regular file.
    File,
    /// A directory.
    Directory,
    /// A symbolic link.
    SymLink,
}

/// One parsed tar member.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TarMember {
    /// The member name, without a trailing slash.
    pub name: String,
    /// The member kind.
    pub kind: TarMemberKind,
    /// The link target for symlink members.
    pub link_name: String,
    /// The declared payload size.
    pub size: usize,
    /// The payload bytes.
    pub data: Vec<u8>,
    /// The declared mode bits.
    pub mode: u32,
}

fn header_string(block: &[u8]) -> String {
    let end = block.iter().take_while(|byte| **byte != 0).count();
    String::from_utf8_lossy(block.get(..end).unwrap_or(block)).into_owned()
}

fn parse_octal(text: &str) -> Result<usize, ArchiveError> {
    let trimmed = text.trim().trim_end_matches('\u{0}').trim();
    usize::from_str_radix(trimmed, 8)
        .map_err(|_| ArchiveError::Malformed(format!("bad tar number: {trimmed}")))
}

/// Read a POSIX ustar byte stream into its members, in archive order.
pub fn read_tar(bytes: &[u8]) -> Result<Vec<TarMember>, ArchiveError> {
    let mut members = Vec::new();
    let mut offset = 0usize;
    while offset + TAR_BLOCK_BYTES <= bytes.len() {
        let header = bytes
            .get(offset..offset + TAR_BLOCK_BYTES)
            .ok_or_else(|| ArchiveError::Malformed("truncated tar header".to_owned()))?;
        if header.iter().all(|byte| *byte == 0) {
            break;
        }
        let name = header_string(
            header
                .get(0..100)
                .ok_or_else(|| ArchiveError::Malformed("tar name".to_owned()))?,
        );
        let size_text = header_string(
            header
                .get(124..136)
                .ok_or_else(|| ArchiveError::Malformed("tar size".to_owned()))?,
        );
        let size = parse_octal(&size_text)?;
        let type_flag = header
            .get(156..157)
            .and_then(|slice| slice.first())
            .copied()
            .unwrap_or(b'0');
        let link_name = header_string(
            header
                .get(157..257)
                .ok_or_else(|| ArchiveError::Malformed("tar link".to_owned()))?,
        );
        let mode = parse_octal(&header_string(
            header
                .get(100..108)
                .ok_or_else(|| ArchiveError::Malformed("tar mode".to_owned()))?,
        ))
        .unwrap_or(0o644);
        offset += TAR_BLOCK_BYTES;
        let data = if size > 0 {
            let end = offset
                .checked_add(size)
                .ok_or_else(|| ArchiveError::Malformed("tar size overflow".to_owned()))?;
            let chunk = bytes
                .get(offset..end)
                .ok_or_else(|| ArchiveError::Malformed("truncated tar payload".to_owned()))?
                .to_vec();
            offset = end;
            offset += (TAR_BLOCK_BYTES - (size % TAR_BLOCK_BYTES)) % TAR_BLOCK_BYTES;
            chunk
        } else {
            Vec::new()
        };
        let kind = match type_flag {
            b'2' => TarMemberKind::SymLink,
            b'5' => TarMemberKind::Directory,
            _ => TarMemberKind::File,
        };
        members.push(TarMember {
            name: name.trim_end_matches('/').to_owned(),
            kind,
            link_name,
            size,
            data,
            mode: u32::try_from(mode).unwrap_or(0o644),
        });
    }
    Ok(members)
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for byte in data {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn verify_crc32(data: &[u8], expected: u32) -> Result<(), ArchiveError> {
    let actual = crc32(data);
    if actual == expected {
        return Ok(());
    }
    Err(ArchiveError::Malformed(format!(
        "zip crc mismatch: {actual:08x} != {expected:08x}"
    )))
}

fn read_u16(bytes: &[u8], offset: usize) -> Option<u16> {
    let low = u16::from(*bytes.get(offset)?);
    let high = u16::from(*bytes.get(offset + 1)?);
    Some(low | (high << 8))
}

fn read_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let low = u32::from(read_u16(bytes, offset)?);
    let high = u32::from(read_u16(bytes, offset + 2)?);
    Some(low | (high << 16))
}

fn locate_zip_end(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 22 {
        return None;
    }
    let mut position = bytes.len() - 22;
    loop {
        if read_u32(bytes, position) == Some(ZIP_END_SIGNATURE) {
            return Some(position);
        }
        if position == 0 {
            return None;
        }
        position -= 1;
    }
}

/// One parsed zip member (stored entries only; compressed containers are
/// inflated before this module sees them).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZipMember {
    /// The entry name.
    pub name: String,
    /// The Unix mode bits from the central directory's external attributes.
    pub mode: u32,
    /// The entry payload.
    pub data: Vec<u8>,
}

/// True when a zip member name is a relative path that cannot leave the
/// directory it is joined to on any platform: no root or UNC prefix, no Windows
/// drive letter, no NUL and no `..` component. Backslashes are read as
/// separators, so a Windows archive cannot smuggle a traversal past a Unix host.
/// Leading `./` components name the joined directory itself and are stripped
/// before the check, so `./ok.txt` and `./sub/ok.txt` are contained while `.`,
/// `./`, and `./../evil` (no `Normal` component left, or a `..` after the
/// strip) stay refused.
#[must_use]
pub fn is_contained_member_name(name: &str) -> bool {
    if name.is_empty() || name.contains('\0') {
        return false;
    }
    let normalized = name.replace('\\', "/");
    let bytes = normalized.as_bytes();
    let first = bytes.first().copied();
    let drive_letter =
        bytes.get(1) == Some(&b':') && first.is_some_and(|byte| byte.is_ascii_alphabetic());
    if first == Some(b'/') || drive_letter {
        return false;
    }
    let relative = Path::new(&normalized);
    let mut components = relative.components();
    while matches!(components.clone().next(), Some(Component::CurDir)) {
        components.next();
    }
    let has_normal = components
        .clone()
        .any(|component| matches!(component, Component::Normal(_)));
    has_normal && components.all(|component| matches!(component, Component::Normal(_)))
}

/// Read a stored-entry zip byte stream into its members: every local header is
/// checked against its signature, every member name has to be placeable inside
/// a destination, and every CRC is verified against the central directory rather
/// than the attacker-controlled local header.
pub fn read_zip(bytes: &[u8]) -> Result<Vec<ZipMember>, ArchiveError> {
    let end_position = locate_zip_end(bytes)
        .ok_or_else(|| ArchiveError::Malformed("missing zip end record".to_owned()))?;
    let entry_count = read_u16(bytes, end_position + 10)
        .ok_or_else(|| ArchiveError::Malformed("zip entry count".to_owned()))?;
    let directory_offset = read_u32(bytes, end_position + 16)
        .ok_or_else(|| ArchiveError::Malformed("zip directory offset".to_owned()))?;
    let mut members = Vec::new();
    let mut cursor = directory_offset as usize;
    for _ in 0..entry_count {
        if read_u32(bytes, cursor) != Some(ZIP_CENTRAL_SIGNATURE) {
            return Err(ArchiveError::Malformed(
                "bad zip central directory".to_owned(),
            ));
        }
        let flags = read_u16(bytes, cursor + 8).unwrap_or(0);
        let method = read_u16(bytes, cursor + 10).unwrap_or(0);
        let compressed_size = read_u32(bytes, cursor + 20).unwrap_or(0) as usize;
        let name_length = read_u16(bytes, cursor + 28).unwrap_or(0) as usize;
        let extra_length = read_u16(bytes, cursor + 30).unwrap_or(0) as usize;
        let comment_length = read_u16(bytes, cursor + 32).unwrap_or(0) as usize;
        let external_attributes = read_u32(bytes, cursor + 38).unwrap_or(0);
        let local_offset = read_u32(bytes, cursor + 42).unwrap_or(0) as usize;
        let name_bytes = bytes
            .get(cursor + 46..cursor + 46 + name_length)
            .ok_or_else(|| ArchiveError::Malformed("zip name".to_owned()))?;
        let name = String::from_utf8_lossy(name_bytes).into_owned();
        if !is_contained_member_name(&name) {
            return Err(ArchiveError::Malformed(format!(
                "zip member name escapes the destination: {name}"
            )));
        }
        if flags & 0x8 != 0 {
            return Err(ArchiveError::Malformed(
                "zip data descriptors are unsupported".to_owned(),
            ));
        }
        if method != ZIP_METHOD_STORED {
            return Err(ArchiveError::Malformed(
                "compressed zip entries are unsupported".to_owned(),
            ));
        }
        if read_u32(bytes, local_offset) != Some(ZIP_LOCAL_HEADER_SIGNATURE) {
            return Err(ArchiveError::Malformed("bad zip local header".to_owned()));
        }
        let local_name_length = read_u16(bytes, local_offset + 26).unwrap_or(0) as usize;
        let local_extra_length = read_u16(bytes, local_offset + 28).unwrap_or(0) as usize;
        let data_start = local_offset + 30 + local_name_length + local_extra_length;
        let data_end = data_start
            .checked_add(compressed_size)
            .ok_or_else(|| ArchiveError::Malformed("zip size overflow".to_owned()))?;
        let raw = bytes
            .get(data_start..data_end)
            .ok_or_else(|| ArchiveError::Malformed("truncated zip payload".to_owned()))?
            .to_vec();
        // The central directory is the authority; the local header is a copy an
        // attacker can rewrite without invalidating its own CRC.
        let crc = read_u32(bytes, cursor + 16).unwrap_or(0);
        verify_crc32(&raw, crc)?;
        members.push(ZipMember {
            name,
            mode: external_attributes >> 16,
            data: raw,
        });
        cursor += 46 + name_length + extra_length + comment_length;
    }
    Ok(members)
}

fn is_symlink_mode(mode: u32) -> bool {
    mode & 0o170_000 == 0o120_000
}

/// Apply POSIX mode bits where the platform has them.
pub fn apply_mode(path: &Path, mode: u32) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
    }
    #[cfg(not(unix))]
    {
        let _ = (path, mode);
        Ok(())
    }
}

/// Create `link` pointing at `target`, falling back to a plain file holding the
/// target text where link creation is unavailable or refused.
fn make_symlink(link: &Path, target: &str) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link)
    }
    #[cfg(not(unix))]
    {
        std::fs::write(link, target)
    }
}

/// How a link is removed; the production implementation is `remove_file`.
pub trait LinkUnlinker {
    /// Remove `path`.
    fn unlink(&mut self, path: &Path) -> std::io::Result<()>;
}

/// The real file-system unlinker.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FsUnlinker;

impl LinkUnlinker for FsUnlinker {
    fn unlink(&mut self, path: &Path) -> std::io::Result<()> {
        std::fs::remove_file(path)
    }
}

/// Remove every link under `dest` whose real path leaves it, and return them
/// with that path. A link's target is judged when it is created, but a later
/// link can change what it resolves through, so the finished tree is judged
/// again. The walk follows no link, so only entries inside `dest` are removed;
/// it repeats because removing one link changes what the others resolve through.
pub fn drop_escaping_links(dest: &Path) -> std::io::Result<Vec<(PathBuf, String)>> {
    drop_escaping_links_with(dest, &mut FsUnlinker)
}

/// [`drop_escaping_links`] with an injectable unlink, so a refused removal is
/// observable without hiding the caller's own error.
pub fn drop_escaping_links_with(
    dest: &Path,
    unlinker: &mut dyn LinkUnlinker,
) -> std::io::Result<Vec<(PathBuf, String)>> {
    let root = real_path(dest);
    let mut dropped: Vec<(PathBuf, String)> = Vec::new();
    loop {
        let mut links = Vec::new();
        collect_symlinks(&root, &mut links);
        let mut escaping = Vec::new();
        for link in links {
            let real = real_path(&link);
            if !path_within(&real, &root) {
                escaping.push((link, display_path(&real)));
            }
        }
        if escaping.is_empty() {
            return Ok(dropped);
        }
        for (link, _real) in &escaping {
            unlinker.unlink(link)?;
        }
        dropped.append(&mut escaping);
    }
}

fn collect_symlinks(root: &Path, links: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if file_type.is_symlink() {
            links.push(path);
        } else if file_type.is_dir() {
            collect_symlinks(&path, links);
        }
    }
}

/// The stdlib data filter plus the one containment policy every tar consumer
/// shares: a symlink's target is resolved from the link's own directory, and
/// both the placed name and the resolved target must stay inside `dest`.
pub fn tar_filter(member: &TarMember, dest: &Path) -> Result<(), ArchiveError> {
    let real_dest = real_path(dest);
    if member.kind == TarMemberKind::SymLink {
        if Path::new(&member.link_name).is_absolute() {
            return Err(ArchiveError::AbsoluteLink {
                member: member.name.clone(),
            });
        }
        let placed = real_path(&dest.join(&member.name));
        let link_dir = Path::new(&member.name)
            .parent()
            .map_or_default(Path::to_path_buf);
        let target = real_path(&dest.join(link_dir).join(&member.link_name));
        for path in [&placed, &target] {
            if !path_within(path, &real_dest) {
                return Err(ArchiveError::LinkOutsideDestination {
                    member: member.name.clone(),
                    path: display_path(path),
                });
            }
        }
        return Ok(());
    }
    let placed = real_path(&dest.join(&member.name));
    if !path_within(&placed, &real_dest) {
        return Err(ArchiveError::OutsideDestination {
            member: member.name.clone(),
            path: display_path(&placed),
        });
    }
    Ok(())
}

/// Remove the entry at `path` without following it, so an earlier member's link
/// is never written or unlinked through: only the directory entry itself is
/// touched. A directory is left in place for the write to refuse.
fn remove_entry(path: &Path) -> std::io::Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_dir() => Ok(()),
        Ok(_) => std::fs::remove_file(path),
        Err(_) => Ok(()),
    }
}

fn extract_tar_members(
    entries: &[TarMember],
    dest: &Path,
    real_dest: &Path,
) -> Result<(), ArchiveError> {
    for member in entries {
        tar_filter(member, real_dest)?;
        let target_path = dest.join(&member.name);
        match member.kind {
            TarMemberKind::Directory => {
                std::fs::create_dir_all(&target_path)?;
            }
            TarMemberKind::File => {
                if let Some(parent) = target_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                // A regular member replaces the entry at its name instead of
                // writing through it, so a link member cannot redirect the payload.
                remove_entry(&target_path)?;
                std::fs::write(&target_path, &member.data)?;
            }
            TarMemberKind::SymLink => {
                if let Some(parent) = target_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                remove_entry(&target_path)?;
                make_symlink(&target_path, &member.link_name)?;
            }
        }
    }
    Ok(())
}

/// Extract tar members into `dest` with the shared containment policy: a failed
/// extraction leaves no escaping link behind, and a finished tree whose links
/// escape raises the same refusal a member would have.
pub fn extract_tar_entries_with(
    entries: &[TarMember],
    dest: &Path,
    unlinker: &mut dyn LinkUnlinker,
) -> Result<(), ArchiveError> {
    std::fs::create_dir_all(dest)?;
    let real_dest = real_path(dest);
    if let Err(error) = extract_tar_members(entries, dest, &real_dest) {
        let _ = drop_escaping_links_with(dest, unlinker);
        return Err(error);
    }
    let dropped = drop_escaping_links_with(dest, unlinker)?;
    if let Some((link, real)) = dropped.into_iter().next() {
        let member = Path::new(&link)
            .strip_prefix(&real_dest)
            .map_or_else(|_| display_path(&link), display_path);
        return Err(ArchiveError::LinkOutsideDestination { member, path: real });
    }
    Ok(())
}

/// Extract an uncompressed tar byte stream into `dest`.
pub fn extract_tar_bytes(archive: &[u8], dest: &Path) -> Result<(), ArchiveError> {
    let entries = read_tar(archive)?;
    extract_tar_entries_with(&entries, dest, &mut FsUnlinker)
}

/// The in-destination path a zip member is placed at, or the refusal. The name
/// is judged by shape first, so a caller-built [`ZipMember`] cannot skip the
/// check, and the resolved target is judged again, so an existing link under
/// `dest` cannot carry the write outside it.
fn zip_member_path(name: &str, dest: &Path, real_dest: &Path) -> Result<PathBuf, ArchiveError> {
    let normalized = name.replace('\\', "/");
    if !is_contained_member_name(name) {
        return Err(ArchiveError::OutsideDestination {
            member: name.to_owned(),
            path: display_path(&dest.join(&normalized)),
        });
    }
    let candidate = dest.join(&normalized);
    let resolved = real_path(&candidate);
    if !path_within(&resolved, real_dest) {
        return Err(ArchiveError::OutsideDestination {
            member: name.to_owned(),
            path: display_path(&resolved),
        });
    }
    Ok(candidate)
}

fn zip_symlink(link: &Path, target: &str, root: &Path) -> Result<(), ArchiveError> {
    if !path_within(&real_path(link), root) {
        return Ok(());
    }
    if Path::new(target).is_absolute() {
        return Ok(());
    }
    let resolved = real_path(
        &link
            .parent()
            .map_or_else(|| PathBuf::from(target), |parent| parent.join(target)),
    );
    if !path_within(&resolved, root) {
        return Ok(());
    }
    if let Some(parent) = link.parent() {
        std::fs::create_dir_all(parent)?;
    }
    remove_entry(link)?;
    if make_symlink(link, target).is_err() {
        std::fs::write(link, target)?;
    }
    Ok(())
}

fn extract_zip_members(members: &[ZipMember], dest: &Path) -> Result<(), ArchiveError> {
    let real_dest = real_path(dest);
    // Every name is judged before the first directory is created or the first
    // byte is written, so one traversing member cannot leave a partial tree.
    let mut planned: Vec<(&ZipMember, PathBuf)> = Vec::with_capacity(members.len());
    for member in members {
        planned.push((member, zip_member_path(&member.name, dest, &real_dest)?));
    }
    let mut symlinks: Vec<(&ZipMember, PathBuf, String)> = Vec::new();
    for (member, written) in planned {
        if is_symlink_mode(member.mode) {
            symlinks.push((
                member,
                written,
                String::from_utf8_lossy(&member.data).into_owned(),
            ));
            continue;
        }
        if member.mode & 0o170_000 == 0o040_000
            || member.name.ends_with('/')
            || member.name.ends_with('\\')
        {
            std::fs::create_dir_all(&written)?;
            continue;
        }
        if let Some(parent) = written.parent() {
            std::fs::create_dir_all(parent)?;
        }
        remove_entry(&written)?;
        std::fs::write(&written, &member.data)?;
        if member.mode & 0o111 != 0 && written.is_file() {
            apply_mode(&written, member.mode & 0o777)?;
        }
    }
    for (_member, link, target) in symlinks {
        zip_symlink(&link, &target, &real_dest)?;
    }
    Ok(())
}

/// Extract zip members into `dest`: every member name is validated against the
/// destination before anything is created, files come first, then the symlinks,
/// then the finished tree is judged again with the same silent skip a single
/// out-of-tree link gets. A failed extraction (including a failed archive
/// finalization through `finish`) leaves no escaping link behind and its own
/// error is the one the caller sees.
pub fn extract_zip_entries_with(
    members: &[ZipMember],
    dest: &Path,
    unlinker: &mut dyn LinkUnlinker,
    finish: &mut dyn FnMut() -> Result<(), ArchiveError>,
) -> Result<(), ArchiveError> {
    std::fs::create_dir_all(dest)?;
    let outcome = extract_zip_members(members, dest).and_then(|()| finish());
    if outcome.is_err() {
        let _ = drop_escaping_links_with(dest, unlinker);
        return outcome;
    }
    drop_escaping_links_with(dest, unlinker)?;
    Ok(())
}

/// Extract a stored-entry zip byte stream into `dest`.
pub fn extract_zip_bytes(archive: &[u8], dest: &Path) -> Result<(), ArchiveError> {
    let members = read_zip(archive)?;
    let mut finish = || -> Result<(), ArchiveError> { Ok(()) };
    extract_zip_entries_with(&members, dest, &mut FsUnlinker, &mut finish)
}

/// Extract `archive` into `dest`, replacing whatever was there. The container
/// is judged by name; compressed tar variants are decompressed upstream of
/// this module, and the containment policy is compression-agnostic. A
/// destination that cannot be cleaned is refused rather than merged with the
/// new extraction.
pub fn extract_archive(archive: &Path, dest: &Path) -> Result<(), ArchiveError> {
    if let Err(error) = std::fs::remove_dir_all(dest)
        && error.kind() != std::io::ErrorKind::NotFound
    {
        return Err(ArchiveError::Io(error));
    }
    std::fs::create_dir_all(dest)?;
    let name = archive
        .file_name()
        .map_or_default(|name| name.to_string_lossy().into_owned())
        .to_ascii_lowercase();
    let bytes = std::fs::read(archive)?;
    if Path::new(&name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("tar"))
    {
        extract_tar_bytes(&bytes, dest)
    } else if Path::new(&name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"))
    {
        extract_zip_bytes(&bytes, dest)
    } else {
        Err(ArchiveError::UnsupportedArchive(
            archive
                .file_name()
                .map_or_default(|name| name.to_string_lossy().into_owned()),
        ))
    }
}

const JUNK_NAMES: [&str; 4] = [".DS_Store", "Thumbs.db", "desktop.ini", ".localized"];

/// Only inert regular metadata files are excluded, never links or directories:
/// a directory or executable that happens to carry one of these names is
/// payload, not metadata.
fn is_os_metadata(path: &Path) -> bool {
    let name = path
        .file_name()
        .map_or_default(|name| name.to_string_lossy().into_owned());
    if !JUNK_NAMES.contains(&name.as_str()) && !name.starts_with("._") {
        return false;
    }
    let Ok(metadata) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o111 == 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Hoist a lone top-level directory's contents unless it IS the layout
/// (`bin/`, `cmd/`, `lib/`). Refuses on name collisions. Each link moves up one
/// level, so a wrapper's `a -> ..` was inside `dest` until now: the hoisted
/// tree is judged again and a link that now escapes is dropped.
pub fn flatten_single_dir(dest: &Path) -> std::io::Result<()> {
    const KEEP: [&str; 7] = ["bin", "cmd", "lib", "libexec", "share", "etc", "usr"];
    let mut entries: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(dest)?.flatten() {
        if !is_os_metadata(&entry.path()) {
            entries.push(entry.path());
        }
    }
    let Some(inner) = entries.first().cloned() else {
        return Ok(());
    };
    let inner_name = inner
        .file_name()
        .map_or_default(|name| name.to_string_lossy().into_owned());
    if entries.len() != 1 || !inner.is_dir() || KEEP.contains(&inner_name.as_str()) {
        return Ok(());
    }
    let items: Vec<PathBuf> = std::fs::read_dir(&inner)?
        .flatten()
        .map(|entry| entry.path())
        .collect();
    for item in &items {
        let target = dest.join(
            item.file_name()
                .map_or_else(Default::default, OsStr::to_os_string),
        );
        if lexists(&target) && (!is_os_metadata(item) || !is_os_metadata(&target)) {
            return Ok(());
        }
    }
    for item in &items {
        let target = dest.join(
            item.file_name()
                .map_or_else(Default::default, OsStr::to_os_string),
        );
        if lexists(&target) {
            std::fs::remove_file(&target)?;
        }
        std::fs::rename(item, &target)?;
    }
    std::fs::remove_dir(&inner)?;
    drop_escaping_links(dest)?;
    Ok(())
}

/// The environment setting that opts a mirror in as the checksum authority.
pub const REMOTE_CHECKSUMS_ENV: &str = "electron_use_remote_checksums";

/// The npm spelling of the same setting, which outranks the mirror variable.
pub const NPM_CONFIG_REMOTE_CHECKSUMS_ENV: &str = "npm_config_electron_use_remote_checksums";

/// The digest list the lock-pinned package ships for its release files.
pub const ELECTRON_LOCK_CHECKSUMS_FILE: &str = "checksums.json";

/// The release-host checksum list a mirror would otherwise vouch for itself.
pub const SHASUMS_FILE_NAME: &str = "SHASUMS256.txt";

/// The refusal detail a digest mismatch carries.
pub const CHECKSUM_MISMATCH_DETAIL: &str = "did not match expected checksum";

/// What a verified download refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DownloadError {
    /// The mirror could not be reached or answered unusably.
    Fetch(String),
    /// The bytes do not match the authority's digest.
    Checksum(String),
}

impl fmt::Display for DownloadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fetch(detail) => write!(formatter, "download failed: {detail}"),
            Self::Checksum(detail) => write!(formatter, "{detail}"),
        }
    }
}

impl std::error::Error for DownloadError {}

/// True when an explicit opt-out asks the mirror to vouch for its own bytes.
#[must_use]
pub fn remote_checksums_requested(env: &BTreeMap<String, String>) -> bool {
    env.keys().any(|name| {
        (name.eq_ignore_ascii_case(REMOTE_CHECKSUMS_ENV)
            || name.eq_ignore_ascii_case(NPM_CONFIG_REMOTE_CHECKSUMS_ENV))
            && env.get(name).is_some_and(|value| !value.trim().is_empty())
    })
}

/// The digests the lock-pinned electron package ships for its release files,
/// which its own install checks downloads against. Without them the release
/// host's own checksum list would be fetched, so a mirror would vouch for
/// itself. The opt-out for a mirror that serves its own build applies here too.
#[must_use]
pub fn locked_electron_checksums(
    env: &BTreeMap<String, String>,
    lock: &BTreeMap<String, String>,
) -> Option<BTreeMap<String, String>> {
    if remote_checksums_requested(env) {
        return None;
    }
    Some(lock.clone())
}

/// Check `bytes` against the authority's digest for `file_name`.
pub fn verify_archive_digest(
    file_name: &str,
    bytes: &[u8],
    expected: &str,
) -> Result<(), DownloadError> {
    let actual = Redactor::sha256_hex(bytes);
    if actual.eq_ignore_ascii_case(expected) {
        return Ok(());
    }
    Err(DownloadError::Checksum(format!(
        "{file_name} {CHECKSUM_MISMATCH_DETAIL}"
    )))
}

/// Parse a `SHASUMS256.txt` body into `name -> digest` pairs.
#[must_use]
pub fn parse_shasums(text: &str) -> BTreeMap<String, String> {
    let mut digests = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((digest, name)) = line.split_once(char::is_whitespace) else {
            continue;
        };
        let name = name.trim_start_matches('*').trim();
        digests.insert(name.to_owned(), digest.trim().to_owned());
    }
    digests
}

/// Download the release file `file_name` from `mirror` and judge it against the
/// locked digest list. With the digests the mirror's own checksum list is never
/// even fetched, so it cannot vouch for the bytes it serves; with the explicit
/// opt-out the mirror is trusted for both.
pub fn fetch_electron_zip_verified(
    mirror: &str,
    file_name: &str,
    digests: Option<&BTreeMap<String, String>>,
    fetch: &mut dyn FnMut(&str) -> Result<Vec<u8>, DownloadError>,
) -> Result<Vec<u8>, DownloadError> {
    let bytes = fetch(&format!("{mirror}{file_name}"))?;
    if let Some(digests) = digests {
        let expected = digests.get(file_name).ok_or_else(|| {
            DownloadError::Checksum(format!(
                "{file_name} is missing from the locked digest list"
            ))
        })?;
        verify_archive_digest(file_name, &bytes, expected)?;
        Ok(bytes)
    } else {
        let shasums_text = fetch(&format!("{mirror}{SHASUMS_FILE_NAME}"))?;
        let shasums = parse_shasums(
            std::str::from_utf8(&shasums_text)
                .map_err(|error| DownloadError::Fetch(error.to_string()))?,
        );
        let expected = shasums.get(file_name).ok_or_else(|| {
            DownloadError::Checksum(format!("{SHASUMS_FILE_NAME} does not list {file_name}"))
        })?;
        verify_archive_digest(file_name, &bytes, expected)?;
        Ok(bytes)
    }
}

/// The SQLite sidecar suffixes a snapshot restore leaves out: a board's live
/// WAL files, which the snapshot's `.db` is complete without.
pub const SQLITE_SIDECAR_SUFFIXES: [&str; 3] = [".db-wal", ".db-shm", ".db-journal"];

/// The mode a restored database that did not exist before gets.
pub const OWNER_ONLY_MODE: u32 = 0o600;

/// The widest mode a freshly created restored database may carry.
pub const RESTORED_NEW_MODE: u32 = 0o700;

/// The mask an existing destination's mode is narrowed through: the group bits
/// a shared-group home relies on stay, the world bits never do.
pub const RESTORED_EXISTING_MASK: u32 = 0o770;

/// True for a manifest entry naming a live WAL sidecar.
#[must_use]
pub fn is_sqlite_sidecar(relative: &str) -> bool {
    SQLITE_SIDECAR_SUFFIXES
        .iter()
        .any(|suffix| relative.ends_with(suffix))
}

/// The page size of a toy database image: its leading little-endian word.
#[must_use]
pub fn db_page_size(bytes: &[u8]) -> u32 {
    match bytes.first_chunk::<4>() {
        Some(header) => u32::from_le_bytes(*header),
        None => 0,
    }
}

/// The payload rows of a toy database image, after the page-size word.
#[must_use]
pub fn db_payload(bytes: &[u8]) -> &[u8] {
    bytes.get(4..).unwrap_or(&[])
}

/// Build a toy database image with `page_size` and `payload`.
#[must_use]
pub fn db_bytes(page_size: u32, payload: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(4 + payload.len());
    bytes.extend_from_slice(&page_size.to_le_bytes());
    bytes.extend_from_slice(payload);
    bytes
}

/// The bounded integrity check a staged copy must pass before it may replace a
/// live database file.
#[must_use]
pub fn db_is_valid(bytes: &[u8]) -> bool {
    let page_size = db_page_size(bytes);
    (512..=65_536).contains(&page_size) && page_size.is_power_of_two()
}

/// The `-wal`, `-shm`, or `-journal` path beside a database file.
#[must_use]
pub fn sidecar_path(database: &Path, suffix: &str) -> PathBuf {
    let name = database
        .file_name()
        .map_or_default(|name| name.to_string_lossy().into_owned());
    database.parent().map_or_else(
        || PathBuf::from(format!("{name}{suffix}")),
        |parent| parent.join(format!("{name}{suffix}")),
    )
}

/// Append one row to a database's live WAL, creating the sidecars an open
/// writer would have.
pub fn db_insert_wal_row(path: &Path, row: &[u8]) -> std::io::Result<()> {
    let main_bytes = std::fs::read(path)?;
    let raw_page_size = db_page_size(&main_bytes);
    let page_size = if raw_page_size == 0 {
        4_096
    } else {
        raw_page_size
    };
    let wal = sidecar_path(path, "-wal");
    let mut rows = db_payload(&std::fs::read(&wal).unwrap_or_default()).to_vec();
    rows.extend_from_slice(row);
    std::fs::write(&wal, db_bytes(page_size, &rows))?;
    let shm = sidecar_path(path, "-shm");
    if !shm.exists() {
        std::fs::write(&shm, b"")?;
    }
    Ok(())
}

/// The checkpointed image a snapshot stores for a `.db` file: the main file's
/// payload with the live WAL's rows folded in, so the snapshot's main file is
/// complete without its sidecars.
fn snapshot_db_image(path: &Path) -> std::io::Result<Vec<u8>> {
    let main_bytes = std::fs::read(path)?;
    let raw_page_size = db_page_size(&main_bytes);
    let page_size = if raw_page_size == 0 {
        4_096
    } else {
        raw_page_size
    };
    let wal_bytes = std::fs::read(sidecar_path(path, "-wal")).unwrap_or_default();
    let mut payload = db_payload(&main_bytes).to_vec();
    payload.extend_from_slice(db_payload(&wal_bytes));
    Ok(db_bytes(page_size, &payload))
}

/// Why a restore connection could not be established.
#[derive(Debug)]
pub enum ConnectFailure {
    /// The connection was interrupted: the interruption must surface to the
    /// caller instead of being converted into a fallback restore.
    Interrupted,
    /// The open failed; the unlink+move fallback may still run.
    Io(std::io::Error),
}

/// A tracked connection to the destination database, holding the file open for
/// the lifetime of the restore.
#[derive(Debug)]
pub struct TrackedDb {
    file: std::fs::File,
    path: PathBuf,
    sidecars_to_drop: bool,
}

impl TrackedDb {
    /// Open (creating) the database file for writing and recover any live WAL
    /// beside it, the way SQLite replays a WAL on open.
    pub fn open(path: &Path) -> Result<Self, ConnectFailure> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(ConnectFailure::Io)?;
        let mut database = Self {
            file,
            path: path.to_path_buf(),
            sidecars_to_drop: false,
        };
        database.recover_sidecars();
        Ok(database)
    }

    fn recover_sidecars(&mut self) {
        let wal = sidecar_path(&self.path, "-wal");
        let Ok(wal_bytes) = std::fs::read(&wal) else {
            return;
        };
        if db_payload(&wal_bytes).is_empty() {
            return;
        }
        let main_bytes = std::fs::read(&self.path).unwrap_or_default();
        let raw_page_size = db_page_size(&main_bytes);
        let page_size = if raw_page_size == 0 {
            db_page_size(&wal_bytes)
        } else {
            raw_page_size
        };
        let mut payload = db_payload(&main_bytes).to_vec();
        payload.extend_from_slice(db_payload(&wal_bytes));
        if std::fs::write(&self.path, db_bytes(page_size, &payload)).is_ok() {
            let _ = std::fs::write(&wal, b"");
            self.sidecars_to_drop = true;
        }
    }

    /// Copy the snapshot's pages into the live database. A destination of
    /// another page size is refused: SQLite cannot copy pages into a database
    /// of another page size, and the caller falls back to replacing the file.
    pub fn copy_pages_from(&self, source: &Path) -> Result<(), DbRestoreError> {
        let source_bytes = std::fs::read(source).map_err(DbRestoreError::Io)?;
        let destination_bytes = std::fs::read(&self.path).map_err(DbRestoreError::Io)?;
        let source_pages = db_page_size(&source_bytes);
        let destination_pages = db_page_size(&destination_bytes);
        if destination_pages != 0 && source_pages != destination_pages {
            return Err(DbRestoreError::PageMismatch {
                source: source_pages,
                destination: destination_pages,
            });
        }
        std::fs::write(&self.path, &source_bytes).map_err(DbRestoreError::Io)
    }

    /// Close the connection. A clean close of the last connection drops the
    /// WAL sidecars it checkpointed through.
    pub fn close(self) {
        drop(self.file);
        if self.sidecars_to_drop {
            let _ = std::fs::remove_file(sidecar_path(&self.path, "-wal"));
            let _ = std::fs::remove_file(sidecar_path(&self.path, "-shm"));
        }
    }
}

/// Why a page copy refused.
#[derive(Debug)]
pub enum DbRestoreError {
    /// The destination lives at another page size.
    PageMismatch {
        /// Source database page size in bytes.
        source: u32,
        /// Destination database page size in bytes.
        destination: u32,
    },
    /// The host refused a file operation.
    Io(std::io::Error),
}

impl fmt::Display for DbRestoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PageMismatch {
                source,
                destination,
            } => write!(
                formatter,
                "cannot copy pages into a database of another page size ({source} -> {destination})"
            ),
            Self::Io(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for DbRestoreError {}

/// The marker for an interrupted restore: it must surface to the caller rather
/// than be reported as a refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RestoreInterrupted;

impl fmt::Display for RestoreInterrupted {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("the restore was interrupted")
    }
}

impl std::error::Error for RestoreInterrupted {}

/// The POSIX mode bits of `path`, or the owner-only policy where the platform
/// has no mode bits.
#[must_use]
pub fn file_mode(path: &Path) -> u32 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path).map_or(OWNER_ONLY_MODE, |metadata| {
            metadata.permissions().mode() & 0o777
        })
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        OWNER_ONLY_MODE
    }
}

/// Create the destination a missing database will be restored into, owner-only,
/// at the resolved path: an exclusive create refuses a link, and the file a
/// dangling link names is the one that gets created. SQLite would otherwise
/// create it with the umask's mode, and an interrupted restore would leave it
/// that way.
pub fn prepare_restore_destination(destination: &Path) -> std::io::Result<()> {
    let resolved = real_path(destination);
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(OWNER_ONLY_MODE);
    }
    let file = options.open(&resolved)?;
    drop(file);
    Ok(())
}

fn staging_db_path(destination: &Path) -> PathBuf {
    let name = destination
        .file_name()
        .map_or_default(|name| name.to_string_lossy().into_owned());
    destination.parent().map_or_else(
        || PathBuf::from(format!(".{name}.snap_restore")),
        |parent| parent.join(format!(".{name}.snap_restore")),
    )
}

/// The unlink+move fallback of a page restore: the staged copy is verified
/// first, narrowed to the widest mode the live file may carry, and installed
/// after the destination and its sidecars are gone.
pub fn replace_db_file(source: &Path, destination: &Path, widest_mode: u32) -> bool {
    let staging = staging_db_path(destination);
    let _ = std::fs::remove_file(&staging);
    let Ok(source_bytes) = std::fs::read(source) else {
        tracing::error!(
            "refusing unlink+move restore of {destination:?}: {source:?} is unreadable"
        );
        return false;
    };
    if std::fs::write(&staging, &source_bytes).is_err() {
        let _ = std::fs::remove_file(&staging);
        tracing::error!(
            "refusing unlink+move restore of {destination:?}: the staged copy could not be written"
        );
        return false;
    }
    if !db_is_valid(&source_bytes) {
        let _ = std::fs::remove_file(&staging);
        tracing::error!(
            "refusing unlink+move restore of {destination:?}: no verified copy of {source:?}"
        );
        return false;
    }
    let _ = apply_mode(&staging, file_mode(source) & widest_mode);
    if lexists(destination)
        && let Err(error) = std::fs::remove_file(destination)
    {
        tracing::error!("could not remove {destination:?} before the snapshot install: {error}");
        let _ = std::fs::remove_file(&staging);
        return false;
    }
    for suffix in ["-wal", "-shm", "-journal"] {
        let _ = std::fs::remove_file(sidecar_path(destination, suffix));
    }
    match std::fs::rename(&staging, destination) {
        Ok(()) => true,
        Err(error) => {
            tracing::error!("fallback restore also failed for {destination:?}: {error}");
            let _ = std::fs::remove_file(&staging);
            false
        }
    }
}

/// Restore a SQLite database from the snapshot `source` into the live
/// `destination`, preserving the file's identity so other holders see the
/// restored data, and never widening the file: snapshots written by older
/// releases hold wider modes and would open up a live owner-only database.
pub fn restore_db_pages(source: &Path, destination: &Path) -> bool {
    matches!(
        restore_db_pages_with(source, destination, &mut |path| TrackedDb::open(path)),
        Ok(true)
    )
}

/// [`restore_db_pages`] with an injectable connection, so an interrupted
/// restore is observable: the interruption surfaces, everything else falls
/// back to the unlink+move restore.
pub fn restore_db_pages_with(
    source: &Path,
    destination: &Path,
    connect: &mut dyn FnMut(&Path) -> Result<TrackedDb, ConnectFailure>,
) -> Result<bool, RestoreInterrupted> {
    let mut widest_mode = RESTORED_NEW_MODE;
    if destination.exists() {
        widest_mode = file_mode(destination) & RESTORED_EXISTING_MASK;
    } else if let Err(error) = prepare_restore_destination(destination) {
        tracing::warn!("could not reserve {destination:?} owner-only before the restore: {error}");
        return Ok(replace_db_file(source, destination, widest_mode));
    }
    let connection = match connect(destination) {
        Ok(connection) => connection,
        Err(ConnectFailure::Interrupted) => return Err(RestoreInterrupted),
        Err(ConnectFailure::Io(error)) => {
            tracing::warn!("SQLite safe restore failed for {destination:?}: {error}");
            return Ok(replace_db_file(source, destination, widest_mode));
        }
    };
    if let Err(error) = connection.copy_pages_from(source) {
        connection.close();
        tracing::warn!("SQLite safe restore failed for {destination:?}: {error}");
        return Ok(replace_db_file(source, destination, widest_mode));
    }
    connection.close();
    let mode = file_mode(source) & widest_mode;
    let _ = apply_mode(destination, mode);
    Ok(true)
}

/// Publish one snapshot file over `destination`: databases go through the
/// page restore, a config copy keeps the snapshot's mode narrowed of world
/// access, and the secrets file lands owner-only.
pub fn restore_snapshot_entry(
    relative: &str,
    source: &Path,
    destination: &Path,
) -> Result<bool, RestoreInterrupted> {
    if Path::new(relative)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("db"))
    {
        return restore_db_pages_with(source, destination, &mut |path| TrackedDb::open(path));
    }
    match std::fs::copy(source, destination) {
        Ok(_) => {
            let name = destination
                .file_name()
                .map_or_default(|name| name.to_string_lossy().into_owned());
            if name == "config.yaml" {
                let _ = drop_other_access(destination);
            } else if name == ".env" {
                let _ = apply_mode(destination, OWNER_ONLY_MODE);
            }
            Ok(true)
        }
        Err(error) => {
            tracing::error!("failed to restore {relative}: {error}");
            Ok(false)
        }
    }
}

fn drop_other_access(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let metadata = std::fs::metadata(path)?;
        let mode = metadata.permissions().mode() & 0o770;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Ok(())
    }
}

/// The directory quick snapshots live under.
#[must_use]
pub fn snapshot_root(home: &Path) -> PathBuf {
    home.join("state-snapshots")
}

/// Snapshot every regular file under `home` (the snapshot's own directory
/// excluded) into a fresh snapshot, databases as complete checkpointed images,
/// and return its id.
pub fn create_quick_snapshot(home: &Path) -> std::io::Result<String> {
    let snapshot_id = uuid::Uuid::new_v4().simple().to_string();
    let snap_dir = snapshot_root(home).join(&snapshot_id);
    std::fs::create_dir_all(&snap_dir)?;
    let mut files: Vec<String> = Vec::new();
    collect_snapshot_files(home, home, &mut files)?;
    files.sort();
    for relative in &files {
        let source = home.join(relative);
        let staged = snap_dir.join(relative);
        if let Some(parent) = staged.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if Path::new(relative)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("db"))
        {
            std::fs::write(&staged, snapshot_db_image(&source)?)?;
        } else {
            std::fs::copy(&source, &staged)?;
        }
    }
    let manifest = serde_json::json!({ "files": files });
    let body = serde_json::to_string(&manifest)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error.to_string()))?;
    std::fs::write(snap_dir.join("manifest.json"), body)?;
    Ok(snapshot_id)
}

fn collect_snapshot_files(
    root: &Path,
    current: &Path,
    files: &mut Vec<String>,
) -> std::io::Result<()> {
    for entry in std::fs::read_dir(current)?.flatten() {
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            if path
                .file_name()
                .is_some_and(|name| name == "state-snapshots")
            {
                continue;
            }
            collect_snapshot_files(root, &path, files)?;
        } else if file_type.is_file()
            && let Ok(relative) = path.strip_prefix(root)
        {
            files.push(display_path(relative).replace('\\', "/"));
        }
    }
    Ok(())
}

/// Restore the whole snapshot offline: overwrites the current state files with
/// the snapshot's copies, leaving a board's live WAL sidecars out, and refuses
/// manifest traversals. Returns whether at least one file was restored; an
/// interruption surfaces to the caller.
pub fn restore_quick_snapshot(snapshot_id: &str, home: &Path) -> Result<bool, RestoreInterrupted> {
    if snapshot_id.is_empty()
        || snapshot_id.contains('/')
        || snapshot_id.contains('\\')
        || snapshot_id == "."
        || snapshot_id == ".."
    {
        tracing::error!("invalid snapshot_id: {snapshot_id}");
        return Ok(false);
    }
    let snap_dir = snapshot_root(home).join(snapshot_id);
    if !path_within(&real_path(&snap_dir), &real_path(&snapshot_root(home))) {
        tracing::error!("snapshot path traversal blocked for id: {snapshot_id}");
        return Ok(false);
    }
    let manifest_path = snap_dir.join("manifest.json");
    if !snap_dir.is_dir() || !manifest_path.exists() {
        tracing::error!("missing snapshot: {snapshot_id}");
        return Ok(false);
    }
    let manifest_text = match std::fs::read_to_string(&manifest_path) {
        Ok(text) => text,
        Err(error) => {
            tracing::error!("could not read the snapshot manifest: {error}");
            return Ok(false);
        }
    };
    let manifest: serde_json::Value = match serde_json::from_str(&manifest_text) {
        Ok(value) => value,
        Err(error) => {
            tracing::error!("could not parse the snapshot manifest: {error}");
            return Ok(false);
        }
    };
    let Some(files) = manifest.get("files").and_then(serde_json::Value::as_array) else {
        tracing::error!("snapshot manifest without files: {snapshot_id}");
        return Ok(false);
    };
    let snap_resolved = real_path(&snap_dir);
    let home_resolved = real_path(home);
    let mut restored = 0usize;
    for file in files {
        let Some(relative) = file.as_str() else {
            continue;
        };
        if is_sqlite_sidecar(relative) {
            continue; // a board's live WAL files; the snapshot's .db is complete without them
        }
        let source = snap_dir.join(relative);
        let destination = home.join(relative);
        if !path_within(&real_path(&source), &snap_resolved)
            || !path_within(&real_path(&destination), &home_resolved)
        {
            tracing::error!("manifest path traversal blocked: {relative}");
            continue;
        }
        if !source.exists() {
            continue;
        }
        if let Some(parent) = destination.parent()
            && let Err(error) = std::fs::create_dir_all(parent)
        {
            tracing::error!("could not prepare {destination:?}: {error}");
            continue;
        }
        match restore_snapshot_entry(relative, &source, &destination) {
            Ok(true) => restored += 1,
            Ok(false) => {}
            Err(interrupted) => return Err(interrupted),
        }
    }
    Ok(restored > 0)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::needless_pass_by_value,
    clippy::similar_names,
    clippy::indexing_slicing,
    clippy::shadow_unrelated
)]
mod tests {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    use tempfile::TempDir;

    use super::*;

    // ------------------------------------------------------------------ helpers

    fn temp_home() -> TempDir {
        TempDir::new().unwrap()
    }

    fn write_file(path: &Path, contents: &str) {
        std::fs::write(path, contents).unwrap();
    }

    fn write_bytes(path: &Path, contents: &[u8]) {
        std::fs::write(path, contents).unwrap();
    }

    #[cfg(unix)]
    fn mode_of(path: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[cfg(unix)]
    fn file_uid(path: &Path) -> Option<u32> {
        use std::os::unix::fs::MetadataExt;
        std::fs::symlink_metadata(path)
            .ok()
            .map(|metadata| metadata.uid())
    }

    fn allowlist_of(home: &Path) -> Option<String> {
        let text = std::fs::read_to_string(home.join(".env")).ok()?;
        parse_dotenv(&text).get(TELEGRAM_ALLOWED_USERS_ENV).cloned()
    }

    fn approve_body(profile: Option<&str>, code: &str) -> ApproveBody {
        ApproveBody {
            platform: "telegram".to_owned(),
            code: Some(code.to_owned()),
            request_id: None,
            profile: profile.map(str::to_owned),
        }
    }

    fn revoke_body(profile: Option<&str>, user_id: &str) -> RevokeBody {
        RevokeBody {
            platform: "telegram".to_owned(),
            user_id: user_id.to_owned(),
            profile: profile.map(str::to_owned),
        }
    }

    fn runtime_for(home: &TempDir) -> PairingRuntime {
        PairingRuntime::new(home.path(), home.path())
    }

    fn runner_with(primary_bot: MockBot, work_bot: Option<MockBot>) -> GatewayRunner {
        let mut runner = GatewayRunner::default();
        runner.adapters.insert("telegram".to_owned(), primary_bot);
        if let Some(work_bot) = work_bot {
            let mut bots = BTreeMap::new();
            bots.insert("telegram".to_owned(), work_bot);
            runner.profile_adapters.insert("work".to_owned(), bots);
        }
        runner
    }

    fn seed_profile(home: &TempDir, name: &str) -> PathBuf {
        let profile = home.path().join("profiles").join(name);
        std::fs::create_dir_all(&profile).unwrap();
        write_file(&profile.join("config.yaml"), "{}\n");
        profile
    }

    // --------------------------------------------------- pairing grant scoping

    #[test]
    fn pairing_grant_and_revoke_edit_only_the_named_profiles_allowlist() {
        for via in ["code", "request_id"] {
            let home = temp_home();
            let mut runtime = runtime_for(&home);
            let root = home.path().to_path_buf();
            let work = seed_profile(&home, "work");
            write_file(&root.join(".env"), "TELEGRAM_ALLOWED_USERS=111,333\n");
            write_file(&work.join(".env"), "TELEGRAM_ALLOWED_USERS=222\n");
            runtime.set_process_env(TELEGRAM_ALLOWED_USERS_ENV, "111,333");
            runtime.set_runner(runner_with(
                MockBot::telegram(&["111", "333"]),
                Some(MockBot::telegram(&["222", "333"])),
            ));
            let code = runtime
                .generate_code(Some("work"), "telegram", "333", "Eve")
                .unwrap();
            let body = if via == "code" {
                approve_body(Some("work"), &code)
            } else {
                let pending = runtime.list_pending(Some("work"), "telegram");
                ApproveBody {
                    platform: "telegram".to_owned(),
                    code: None,
                    request_id: Some(pending.first().unwrap().request_id.clone()),
                    profile: Some("work".to_owned()),
                }
            };
            assert!(runtime.approve_pairing(&body).unwrap().is_some(), "{via}");
            assert_eq!(allowlist_of(&root).as_deref(), Some("111,333"), "{via}");
            assert_eq!(allowlist_of(&work).as_deref(), Some("222,333"), "{via}");
            assert!(!runtime.launch_env_disowned(TELEGRAM_ALLOWED_USERS_ENV));

            let revoked = runtime
                .revoke_pairing(&revoke_body(Some("work"), "333"))
                .unwrap();
            assert!(revoked, "{via}");
            assert_eq!(allowlist_of(&root).as_deref(), Some("111,333"), "{via}");
            assert_eq!(allowlist_of(&work).as_deref(), Some("222"), "{via}");
            let runner = runtime.runner().unwrap();
            assert!(runner.adapters["telegram"].allows("333"), "{via}");
            assert!(!runner.profile_adapters["work"]["telegram"].allows("333"));
            assert!(runner.profile_adapters["work"]["telegram"].allows("222"));
        }
    }

    #[test]
    fn pairing_grant_and_revoke_without_a_profile_edits_the_dashboards_own_allowlist() {
        let home = temp_home();
        let mut runtime = runtime_for(&home);
        let root = home.path().to_path_buf();
        write_file(&root.join(".env"), "TELEGRAM_ALLOWED_USERS=111\n");
        runtime.set_process_env(TELEGRAM_ALLOWED_USERS_ENV, "111");
        runtime.set_runner(runner_with(MockBot::telegram(&["111", "444"]), None));
        let code = runtime
            .generate_code(None, "telegram", "444", "Dan")
            .unwrap();
        assert!(
            runtime
                .approve_pairing(&approve_body(None, &code))
                .unwrap()
                .is_some()
        );
        assert_eq!(allowlist_of(&root).as_deref(), Some("111,444"));
        assert_eq!(
            runtime
                .process_env_value(TELEGRAM_ALLOWED_USERS_ENV)
                .as_deref(),
            Some("111,444")
        );
        assert!(runtime.revoke_pairing(&revoke_body(None, "444")).unwrap());
        assert_eq!(allowlist_of(&root).as_deref(), Some("111"));
        assert_eq!(
            runtime
                .process_env_value(TELEGRAM_ALLOWED_USERS_ENV)
                .as_deref(),
            Some("111")
        );
        assert!(!runtime.runner().unwrap().adapters["telegram"].allows("444"));

        // A user only the running process still lists is cleared from the live
        // bot too, however the file was edited since.
        runtime.store_approve_user("telegram", "555", "").unwrap();
        write_file(&root.join(".env"), "TELEGRAM_ALLOWED_USERS=111\n");
        runtime.set_process_env(TELEGRAM_ALLOWED_USERS_ENV, "111,555");
        runtime
            .runner_mut()
            .unwrap()
            .adapters
            .get_mut("telegram")
            .unwrap()
            .allowed_user_ids
            .insert("555".to_owned());
        assert!(runtime.revoke_pairing(&revoke_body(None, "555")).unwrap());
        assert_eq!(allowlist_of(&root).as_deref(), Some("111"));
        assert_eq!(
            runtime
                .process_env_value(TELEGRAM_ALLOWED_USERS_ENV)
                .as_deref(),
            Some("111")
        );
        assert!(!runtime.runner().unwrap().adapters["telegram"].allows("555"));
    }

    #[test]
    fn pairing_revoke_naming_the_launch_profile_clears_a_user_only_the_process_lists() {
        for profile in ["default", "current"] {
            let home = temp_home();
            let mut runtime = runtime_for(&home);
            let root = home.path().to_path_buf();
            write_file(&root.join(".env"), "TELEGRAM_ALLOWED_USERS=111\n");
            runtime.set_process_env(TELEGRAM_ALLOWED_USERS_ENV, "111,555");
            runtime.set_runner(runner_with(MockBot::telegram(&["111", "555"]), None));
            runtime.store_approve_user("telegram", "555", "").unwrap();
            assert!(
                runtime
                    .revoke_pairing(&revoke_body(Some(profile), "555"))
                    .unwrap()
            );
            assert_eq!(
                runtime
                    .process_env_value(TELEGRAM_ALLOWED_USERS_ENV)
                    .as_deref(),
                Some("111"),
                "{profile}"
            );
            assert!(!runtime.runner().unwrap().adapters["telegram"].allows("555"));
        }
    }

    #[test]
    fn pairing_revoke_clears_a_user_only_the_env_file_lists() {
        let cases = [
            ("111", "111,444", "111"),
            ("", "111,444", "111"),
            ("*,222", "111,444", "111"),
            ("111", "${OWNER_ID},444", "111"),
        ];
        for (process, saved, left) in cases {
            let home = temp_home();
            let mut runtime = runtime_for(&home);
            let root = home.path().to_path_buf();
            runtime.store_approve_user("telegram", "444", "").unwrap();
            runtime.set_process_env("OWNER_ID", "111");
            runtime.remove_process_env(TELEGRAM_ALLOWED_USERS_ENV);
            if !process.is_empty() {
                runtime.set_process_env(TELEGRAM_ALLOWED_USERS_ENV, process);
            }
            write_file(
                &root.join(".env"),
                &format!("TELEGRAM_ALLOWED_USERS={saved}\n"),
            );
            assert!(
                runtime
                    .revoke_pairing(&revoke_body(Some("default"), "444"))
                    .unwrap()
            );
            assert_eq!(allowlist_of(&root).as_deref(), Some(left), "{saved}");
        }
    }

    #[test]
    fn pairing_revoke_keeps_entries_the_settings_page_removed_out() {
        let home = temp_home();
        let mut runtime = runtime_for(&home);
        let root = home.path().to_path_buf();
        let work = seed_profile(&home, "work");
        write_file(&root.join(".env"), "TELEGRAM_ALLOWED_USERS=111,222\n");
        runtime.set_process_env(TELEGRAM_ALLOWED_USERS_ENV, "111,222");
        runtime.pairing_change(Some("work"), |_scoped| {}).unwrap();
        assert!(runtime.is_multiplex_active());
        runtime.store_approve_user("telegram", "444", "").unwrap();
        runtime
            .put_env(TELEGRAM_ALLOWED_USERS_ENV, "111,444")
            .unwrap();
        assert!(runtime.revoke_pairing(&revoke_body(None, "444")).unwrap());
        assert_eq!(allowlist_of(&root).as_deref(), Some("111"));
        // The mirror edits only the launch profile's own `.env`; the other
        // profile's file is never created or touched.
        assert_eq!(allowlist_of(&work), None);
    }

    #[test]
    fn pairing_refuses_an_unknown_profile_before_creating_its_store() {
        let home = temp_home();
        let mut runtime = runtime_for(&home);
        let root = home.path().to_path_buf();
        let ghost = root.join("profiles").join("ghost");
        let error = runtime
            .approve_pairing(&approve_body(Some("ghost"), "CODE"))
            .unwrap_err();
        assert_eq!(error, PairingError::UnknownProfile("ghost".to_owned()));
        assert!(!ghost.exists());
        assert!(
            runtime
                .generate_code(Some("ghost"), "telegram", "1", "")
                .is_err()
        );
        assert_eq!(
            runtime.list_pending(Some("ghost"), "telegram"),
            Vec::<PendingRequest>::new()
        );
        assert!(runtime.pairing_change(Some("ghost"), |_scoped| ()).is_err());
        assert!(!ghost.exists());
    }

    #[test]
    fn profile_dir_keeps_the_validated_name_case() {
        let home = temp_home();
        let runtime = runtime_for(&home);
        let work = home.path().join("profiles").join("Work");
        std::fs::create_dir_all(&work).unwrap();
        assert_eq!(runtime.profile_dir("Work").unwrap(), work);
        assert_eq!(runtime.resolve_profile_dir("Work").unwrap(), work);
        assert_eq!(
            profile_name_for_home(&work, home.path()),
            Some("Work".to_owned())
        );
    }

    #[test]
    fn pairing_refuses_a_profile_name_that_escapes_the_profiles_folder() {
        let home = temp_home();
        let sandbox = home.path().join("sandbox");
        let root = sandbox.join("root");
        std::fs::create_dir_all(&root).unwrap();
        let absolute = sandbox.join("absolute");
        let names = [
            absolute.to_string_lossy().into_owned(),
            "../outside".to_owned(),
            "../../outside".to_owned(),
            "a/b".to_owned(),
            "..\\..\\outside".to_owned(),
            "C:\\outside".to_owned(),
            "..".to_owned(),
        ];
        let mut runtime = PairingRuntime::new(&root, &root);
        for name in &names {
            let error = runtime
                .approve_pairing(&approve_body(Some(name.as_str()), "CODE"))
                .unwrap_err();
            assert!(
                matches!(error, PairingError::UnknownProfile(_)),
                "{name}: {error}"
            );
            assert!(
                runtime
                    .generate_code(Some(name.as_str()), "telegram", "1", "")
                    .is_err(),
                "{name}"
            );
        }
        assert!(!sandbox.join("outside").exists());
        assert!(!absolute.exists());
        assert!(!root.join("profiles").exists());
    }

    #[test]
    fn a_failed_allowlist_mirror_never_fails_a_committed_grant() {
        let home = temp_home();
        let mut runtime = runtime_for(&home);
        let root = home.path().to_path_buf();
        // An `.env` that cannot be written: the path is a directory.
        std::fs::create_dir_all(root.join(".env")).unwrap();
        runtime.set_process_env(TELEGRAM_ALLOWED_USERS_ENV, "111");
        let code = runtime
            .generate_code(None, "telegram", "444", "Dan")
            .unwrap();
        let approval = runtime
            .approve_pairing(&approve_body(None, &code))
            .unwrap()
            .unwrap();
        assert_eq!(approval.user_id, "444");
        assert!(
            root.join("platforms")
                .join("pairing")
                .join("telegram-approved.json")
                .is_file()
        );
        // The failed mirror is not published as if it had been saved.
        assert_eq!(
            runtime
                .process_env_value(TELEGRAM_ALLOWED_USERS_ENV)
                .as_deref(),
            Some("111")
        );
    }

    #[test]
    fn saving_one_env_key_edits_it_in_place_and_keeps_the_rest() {
        let home = temp_home();
        let root = home.path();
        let env_path = root.join(".env");
        write_file(
            &env_path,
            "# pairing allowlist\nTELEGRAM_ALLOWED_USERS=111 # only Alice\n\nOTHER=kept\n",
        );

        save_env_value(root, TELEGRAM_ALLOWED_USERS_ENV, Some("111,444")).unwrap();
        assert_eq!(
            std::fs::read_to_string(&env_path).unwrap(),
            "# pairing allowlist\nTELEGRAM_ALLOWED_USERS=111,444\n\nOTHER=kept\n"
        );

        save_env_value(root, "OTHER", None).unwrap();
        assert_eq!(
            std::fs::read_to_string(&env_path).unwrap(),
            "# pairing allowlist\nTELEGRAM_ALLOWED_USERS=111,444\n\n"
        );

        save_env_value(root, "NEW_KEY", Some("value")).unwrap();
        assert_eq!(
            std::fs::read_to_string(&env_path).unwrap(),
            "# pairing allowlist\nTELEGRAM_ALLOWED_USERS=111,444\n\nNEW_KEY=value\n"
        );
    }

    #[test]
    fn saving_a_dotenv_key_rewrites_every_assignment_of_it() {
        let home = temp_home();
        let root = home.path();
        let env_path = root.join(".env");
        write_file(&env_path, "export EXPORTED=one\nexport EXPORTED=two\n");
        save_env_value(root, "EXPORTED", Some("three")).unwrap();
        assert_eq!(
            std::fs::read_to_string(&env_path).unwrap(),
            "export EXPORTED=three\nexport EXPORTED=three\n"
        );
    }

    #[test]
    fn dotenv_values_drop_only_an_unquoted_inline_comment() {
        let values = parse_dotenv("A=1 # note\nB=\"2 # kept\"\nC=3#fused\n#D=4\n");
        assert_eq!(values.get("A").map(String::as_str), Some("1"));
        assert_eq!(values.get("B").map(String::as_str), Some("2 # kept"));
        assert_eq!(values.get("C").map(String::as_str), Some("3#fused"));
        assert!(!values.contains_key("D"));
    }

    #[test]
    fn pairing_revoke_of_a_user_named_through_a_template_holds() {
        let home = temp_home();
        let mut runtime = runtime_for(&home);
        let root = home.path().to_path_buf();
        runtime.store_approve_user("telegram", "111", "").unwrap();
        runtime.set_process_env("OWNER_ID", "111");
        runtime.set_process_env(TELEGRAM_ALLOWED_USERS_ENV, "111,444");
        write_file(
            &root.join(".env"),
            "TELEGRAM_ALLOWED_USERS=${OWNER_ID},444\n",
        );
        assert!(runtime.revoke_pairing(&revoke_body(None, "111")).unwrap());
        assert_eq!(allowlist_of(&root).as_deref(), Some("444"));
    }

    #[test]
    fn pairing_launch_revoke_holds_once_another_profile_is_served() {
        for profile in [None, Some("default")] {
            for others in ["111", ""] {
                let home = temp_home();
                let mut runtime = runtime_for(&home);
                let root = home.path().to_path_buf();
                let work = seed_profile(&home, "work");
                write_file(&work.join(".env"), "TELEGRAM_ALLOWED_USERS=222\n");
                let listed = if others.is_empty() {
                    "444".to_owned()
                } else {
                    format!("{others},444")
                };
                write_file(
                    &root.join(".env"),
                    &format!("TELEGRAM_ALLOWED_USERS={listed}\n"),
                );
                runtime.set_process_env(TELEGRAM_ALLOWED_USERS_ENV, &listed);
                let code = runtime
                    .generate_code(profile, "telegram", "444", "")
                    .unwrap();
                runtime
                    .approve_pairing(&approve_body(profile, &code))
                    .unwrap()
                    .unwrap();
                let code = runtime
                    .generate_code(Some("work"), "telegram", "333", "")
                    .unwrap();
                runtime
                    .approve_pairing(&approve_body(Some("work"), &code))
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    runtime
                        .process_env_value(TELEGRAM_ALLOWED_USERS_ENV)
                        .as_deref(),
                    Some(listed.as_str())
                );

                assert!(
                    runtime
                        .revoke_pairing(&revoke_body(profile, "444"))
                        .unwrap()
                );
                assert_eq!(
                    runtime.launch_scope_value(&root, TELEGRAM_ALLOWED_USERS_ENV),
                    others
                );
                assert!(runtime.launch_env_disowned(TELEGRAM_ALLOWED_USERS_ENV));

                let code = runtime
                    .generate_code(profile, "telegram", "555", "")
                    .unwrap();
                runtime
                    .approve_pairing(&approve_body(profile, &code))
                    .unwrap()
                    .unwrap();
                let expected = if others.is_empty() {
                    None
                } else {
                    Some(format!("{others},555"))
                };
                assert_eq!(allowlist_of(&root), expected, "{others}");
                assert_eq!(allowlist_of(&work).as_deref(), Some("222,333"));
            }
        }
    }

    #[test]
    fn pairing_overlapping_changes_of_a_named_profile_keep_the_revoke() {
        let home = temp_home();
        let mut runtime = runtime_for(&home);
        let work = seed_profile(&home, "work");
        write_file(&work.join(".env"), "TELEGRAM_ALLOWED_USERS=222\n");
        let first = runtime
            .generate_code(Some("work"), "telegram", "333", "")
            .unwrap();
        runtime
            .approve_pairing(&approve_body(Some("work"), &first))
            .unwrap()
            .unwrap();
        let second = runtime
            .generate_code(Some("work"), "telegram", "444", "")
            .unwrap();
        let approved = runtime
            .pairing_change(Some("work"), |scoped| {
                assert!(scoped.store_revoke("telegram", "333").unwrap());
                scoped.store_approve_code("telegram", &second)
            })
            .unwrap()
            .unwrap();
        assert_eq!(approved.unwrap().user_id, "444");
        assert_eq!(allowlist_of(&work).as_deref(), Some("222,444"));
    }

    #[test]
    fn pairing_overlapping_changes_of_a_named_profile_keep_the_approval() {
        let home = temp_home();
        let mut runtime = runtime_for(&home);
        let work = seed_profile(&home, "work");
        write_file(&work.join(".env"), "TELEGRAM_ALLOWED_USERS=222\n");
        let first = runtime
            .generate_code(Some("work"), "telegram", "333", "")
            .unwrap();
        runtime
            .approve_pairing(&approve_body(Some("work"), &first))
            .unwrap()
            .unwrap();
        let revoked = runtime
            .pairing_change(Some("work"), |scoped| {
                assert!(scoped.store_approve_user("telegram", "444", "").is_ok());
                scoped.store_revoke("telegram", "333")
            })
            .unwrap()
            .unwrap();
        assert!(revoked);
        assert_eq!(allowlist_of(&work).as_deref(), Some("222,444"));
    }

    #[cfg(unix)]
    #[test]
    fn pairing_revoke_reaches_the_bot_of_a_linked_profile_folder() {
        for launched in [false, true] {
            let home = temp_home();
            let elsewhere = temp_home();
            let root = home.path().to_path_buf();
            let real = elsewhere.path().to_path_buf();
            write_file(&real.join("config.yaml"), "{}\n");
            write_file(&real.join(".env"), "TELEGRAM_ALLOWED_USERS=222\n");
            std::fs::create_dir_all(root.join("profiles")).unwrap();
            std::os::unix::fs::symlink(&real, root.join("profiles").join("work")).unwrap();
            let launch_home = if launched {
                root.join("profiles").join("work")
            } else {
                root.clone()
            };
            let mut runtime = PairingRuntime::new(&root, &launch_home);
            if launched {
                runtime.set_process_env(TELEGRAM_ALLOWED_USERS_ENV, "222");
            }
            runtime.set_runner(runner_with(
                MockBot::telegram(&["333"]),
                Some(MockBot::telegram(&["222", "333"])),
            ));
            let profile = if launched { None } else { Some("work") };
            let code = runtime
                .generate_code(profile, "telegram", "333", "")
                .unwrap();
            runtime
                .approve_pairing(&approve_body(profile, &code))
                .unwrap()
                .unwrap();
            assert!(
                runtime
                    .revoke_pairing(&revoke_body(profile, "333"))
                    .unwrap()
            );
            assert_eq!(allowlist_of(&real).as_deref(), Some("222"), "{launched}");
            let runner = runtime.runner().unwrap();
            assert!(runner.adapters["telegram"].allows("333"), "{launched}");
            assert!(!runner.profile_adapters["work"]["telegram"].allows("333"));
            assert!(runner.profile_adapters["work"]["telegram"].allows("222"));
        }
    }

    #[test]
    fn pairing_revoke_reaches_the_primary_bots_only_for_their_own_profile() {
        let cases = [
            ("other", "default", true),
            ("other", "custom", true),
            ("profiles/work", "work", true),
            ("profiles/work", "default", false),
        ];
        for (home_relative, primary, reached) in cases {
            let home = temp_home();
            let root = home.path().to_path_buf();
            let launch = root.join(home_relative);
            std::fs::create_dir_all(&launch).unwrap();
            write_file(&launch.join("config.yaml"), "{}\n");
            let mut runtime = PairingRuntime::new(&root, &launch);
            runtime.set_process_env(TELEGRAM_ALLOWED_USERS_ENV, "111");
            let mut runner = GatewayRunner {
                primary_profile_name: primary.to_owned(),
                ..GatewayRunner::default()
            };
            runner
                .adapters
                .insert("telegram".to_owned(), MockBot::telegram(&["111", "444"]));
            runtime.set_runner(runner);
            runtime.store_approve_user("telegram", "444", "").unwrap();
            assert!(runtime.revoke_pairing(&revoke_body(None, "444")).unwrap());
            let bot = &runtime.runner().unwrap().adapters["telegram"];
            assert_eq!(bot.allows("444"), !reached, "{home_relative}/{primary}");
            assert!(bot.allows("111"));
        }
    }

    // -------------------------------------------------- scoped credential names

    #[test]
    fn served_profile_reads_its_own_credential_value_or_none() {
        let credentials = [
            "HERMES_TELEGRAM_TOKEN",
            "HERMES_TELEGRAM_CUSTOM_SECRET",
            "HERMES_KANBAN_CUSTOM_KEY",
            "HERMES_KANBAN_DB_PASSWORD",
        ];
        for name in credentials {
            let home = temp_home();
            let served = home.path().join("profiles").join("served");
            std::fs::create_dir_all(&served).unwrap();
            let mut process_env = BTreeMap::new();
            process_env.insert(name.to_owned(), "launch-value".to_owned());
            let with_value = format!("{name}=served-value\n");
            for (dotenv, expected) in [("", None), (with_value.as_str(), Some("served-value"))] {
                write_file(&served.join(".env"), dotenv);
                let scope = parse_dotenv(dotenv);
                assert_eq!(
                    scoped_secret(name, Some(&scope), &process_env).as_deref(),
                    expected,
                    "{name}"
                );
                assert_eq!(
                    env_ref_lookup(name, Some(&scope), &process_env).as_deref(),
                    expected,
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn settings_stay_process_wide_under_a_bound_scope() {
        let names = [
            "HERMES_TELEGRAM_HTTP_POOL_SIZE",
            "HERMES_KANBAN_CLAIM_LOCK",
            "HERMES_KANBAN_SPECIFY_MAX_TOKENS",
            "TERMINAL_SSH_KEY",
            "TERMINAL_DOCKER_SHARED_CONTAINER_KEY",
        ];
        let mut process_env = BTreeMap::new();
        for name in names {
            process_env.insert((*name).to_owned(), "deployment".to_owned());
        }
        let scope = BTreeMap::new();
        for name in names {
            assert_eq!(
                scoped_secret(name, Some(&scope), &process_env).as_deref(),
                Some("deployment"),
                "{name}"
            );
            assert!(is_global_env(name), "{name}");
        }
        assert!(is_credential_under_knob_prefix("HERMES_KANBAN_DB_PASSWORD"));
        assert!(!is_credential_under_knob_prefix("TERMINAL_SSH_KEY"));
        assert!(!is_credential_under_knob_prefix(
            "HERMES_TELEGRAM_HTTP_POOL_SIZE"
        ));
        assert!(is_global_env("HERMES_MANAGED_DIR"));
        assert!(is_launch_only_env_key("hermes_managed_dir"));
    }

    // ------------------------------------------------------- launcher ownership

    #[cfg(unix)]
    fn fake_install(home: &TempDir) -> (PathBuf, PathBuf) {
        let fake_home = home.path().join("home");
        let root = home.path().join("checkout");
        std::fs::create_dir_all(root.join(".hermes").join("bin")).unwrap();
        std::fs::create_dir_all(root.join("venv").join("bin")).unwrap();
        write_file(&root.join("venv").join("bin").join("python"), "#!/bin/sh\n");
        (fake_home, root)
    }

    #[cfg(unix)]
    fn wrapper_body(root: &Path, relative: &[&str]) -> String {
        let mut target = root.to_path_buf();
        for part in relative {
            target = target.join(part);
        }
        format!("#!/bin/sh\nexec \"{}\" \"$@\"\n", target.display())
    }

    #[cfg(unix)]
    #[test]
    fn expose_cli_preserves_another_users_launchers_for_this_install() {
        for create in [true, false] {
            let home = temp_home();
            let (fake_home, root) = fake_install(&home);
            let directory = fake_home.join("bin");
            std::fs::create_dir_all(&directory).unwrap();
            let wrapper = directory.join("hermes");
            let body = wrapper_body(&root, &[".hermes", "bin", "hermes"]);
            write_file(&wrapper, &body);
            let link = directory.join("hermes-acp");
            std::os::unix::fs::symlink(root.join("venv").join("bin").join("hermes-acp"), &link)
                .unwrap();
            let other_uid = file_uid(&wrapper).unwrap() + 1;
            // `default_root` is the custom home the fixture's `home/bin` stands
            // for, so the candidate loop actually visits the directory under test.
            let mut environment = LauncherEnvironment::new(fake_home.clone(), fake_home.clone());
            environment.euid = Some(other_uid);

            let result = expose_cli_in(&root, create, &environment);
            assert!(result.is_ok(), "{result:?}");
            assert_eq!(std::fs::read(&wrapper).unwrap(), body.as_bytes());
            assert_eq!(
                std::fs::read_link(&link).unwrap(),
                root.join("venv").join("bin").join("hermes-acp")
            );
            assert!(!directory.join("hermes-agent").exists());
        }
    }

    #[cfg(unix)]
    #[test]
    fn expose_cli_repairs_the_users_own_launcher_beside_another_users() {
        for create in [true, false] {
            let home = temp_home();
            let (fake_home, root) = fake_install(&home);
            let directory = fake_home.join("bin");
            std::fs::create_dir_all(&directory).unwrap();
            let theirs = directory.join("hermes");
            let ours = directory.join("hermes-acp");
            let body = wrapper_body(&root, &["venv", "bin", "hermes"]);
            let default = fake_home.join(".local").join("bin").join("hermes");
            std::fs::create_dir_all(default.parent().unwrap()).unwrap();
            for wrapper in [&theirs, &ours, &default] {
                write_file(wrapper, &body);
            }
            let user = file_uid(&theirs).unwrap() + 1;
            // As above: `fake_home/bin` is the default root's bin candidate.
            let mut environment = LauncherEnvironment::new(fake_home.clone(), fake_home.clone());
            environment.euid = Some(user);
            environment.uid_overrides.insert(ours.clone(), user);

            let result = expose_cli_in(&root, create, &environment).unwrap();
            let mut expected = Vec::new();
            if create {
                expected.push("hermes-acp".to_owned());
                expected.push("hermes-agent".to_owned());
            }
            expected.push("hermes-acp".to_owned());
            expected.sort();
            let mut written = result.clone();
            written.sort();
            assert_eq!(written, expected, "{create}");
            assert_eq!(std::fs::read_to_string(&theirs).unwrap(), body);
            assert_eq!(std::fs::read_to_string(&default).unwrap(), body);
            let repaired = root
                .join(".hermes")
                .join("bin")
                .join("hermes-acp")
                .to_string_lossy()
                .into_owned();
            assert!(std::fs::read_to_string(&ours).unwrap().contains(&repaired));
            assert!(!directory.join("hermes-agent").exists());
        }
    }

    #[cfg(unix)]
    #[test]
    fn expose_cli_repairs_a_launcher_sudo_left_in_the_users_own_directory() {
        for create in [true, false] {
            let home = temp_home();
            let (fake_home, root) = fake_install(&home);
            let wrapper = fake_home.join(".local").join("bin").join("hermes");
            std::fs::create_dir_all(wrapper.parent().unwrap()).unwrap();
            write_file(&wrapper, &wrapper_body(&root, &["venv", "bin", "hermes"]));
            // Fixed owners, none of them root: root may replace any launcher,
            // whoever owns the directory.
            let user = current_euid().unwrap() + 1;
            let mut environment =
                LauncherEnvironment::new(fake_home.clone(), root.join("default-root"));
            environment.euid = Some(user);
            environment.uid_overrides.insert(wrapper.clone(), user + 1);
            environment
                .uid_overrides
                .insert(wrapper.parent().unwrap().to_path_buf(), user);

            let result = expose_cli_in(&root, create, &environment).unwrap();
            assert!(result.contains(&"hermes".to_owned()), "{result:?}");
            let repaired = root
                .join(".hermes")
                .join("bin")
                .join("hermes")
                .to_string_lossy()
                .into_owned();
            assert!(
                std::fs::read_to_string(&wrapper)
                    .unwrap()
                    .contains(&repaired)
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn materializer_accepts_another_users_launchers() {
        for launchers in ["current", "stale"] {
            for local_bin in ["published", "blocked"] {
                let home = temp_home();
                let repo = home.path().join("repo");
                std::fs::create_dir_all(repo.join("venv").join("bin")).unwrap();
                std::fs::create_dir_all(repo.join(".hermes").join("bin")).unwrap();
                write_file(&repo.join("venv").join("bin").join("python"), "#!/bin/sh\n");
                let out = home.path().join("bin");
                std::fs::create_dir_all(&out).unwrap();
                let environment =
                    LauncherEnvironment::new(home.path().to_path_buf(), repo.join("default-root"));
                let kept = ensure_install_launchers(&repo, &out, &environment).published;
                assert_eq!(kept.len(), WINDOWS_BIN_LAUNCHERS.len());
                if launchers == "stale" {
                    for path in &kept {
                        write_file(path, &wrapper_body(&repo, &["venv", "bin", "hermes"]));
                    }
                }
                let before: Vec<Vec<u8>> = kept
                    .iter()
                    .map(|path| std::fs::read(path).unwrap())
                    .collect();
                if local_bin == "blocked" {
                    std::fs::remove_file(repo.join(".hermes").join("bin").join("hermes")).unwrap();
                    std::fs::create_dir(repo.join(".hermes").join("bin").join("hermes")).unwrap();
                }
                let mut other =
                    LauncherEnvironment::new(home.path().to_path_buf(), repo.join("default-root"));
                other.euid = Some(file_uid(&out).unwrap() + 1);
                let result = run_launcher_materializer(&repo, &out, &other);
                if local_bin == "blocked" {
                    let failure = result.unwrap_err();
                    assert_eq!(failure.exit_code, 1);
                    assert_eq!(failure.message, "hermes: launcher publication failed");
                } else {
                    let run = result.unwrap();
                    for path in &kept {
                        assert!(
                            run.left_for_other_account.contains(path),
                            "{path:?} was not reported as left alone"
                        );
                    }
                }
                let after: Vec<Vec<u8>> = kept
                    .iter()
                    .map(|path| std::fs::read(path).unwrap())
                    .collect();
                assert_eq!(after, before, "{launchers}/{local_bin}");
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn launcher_ownership_follows_a_symlinked_checkout_prefix() {
        let home = temp_home();
        let repo = home.path().join("repo");
        std::fs::create_dir_all(repo.join("venv").join("bin")).unwrap();
        std::fs::create_dir_all(repo.join(".hermes").join("bin")).unwrap();
        write_file(&repo.join("venv").join("bin").join("python"), "#!/bin/sh\n");
        // macOS serves `/var/folders` through a link to `/private/var`; an alias
        // parent reproduces that spelling split on every Unix.
        let alias = home.path().join("alias");
        std::os::unix::fs::symlink(&repo, &alias).unwrap();
        let out = home.path().join("bin");
        std::fs::create_dir_all(&out).unwrap();
        let environment =
            LauncherEnvironment::new(home.path().to_path_buf(), repo.join("default-root"));
        let kept = ensure_install_launchers(&alias, &out, &environment).published;
        assert_eq!(kept.len(), WINDOWS_BIN_LAUNCHERS.len());
        let stale = wrapper_body(&alias, &["venv", "bin", "hermes"]);
        for path in &kept {
            write_file(path, &stale);
        }
        // The same checkout is recognized through the canonical root and the
        // aliased root that named the stale launchers.
        assert!(owns_launcher(&out.join("hermes"), &repo));
        assert!(owns_launcher(&out.join("hermes"), &alias));
        let mut other =
            LauncherEnvironment::new(home.path().to_path_buf(), repo.join("default-root"));
        other.euid = Some(file_uid(&out).unwrap() + 1);
        let run = run_launcher_materializer(&alias, &out, &other).unwrap();
        let canonical = run_launcher_materializer(&repo, &out, &other).unwrap();
        assert_eq!(canonical.left_for_other_account, run.left_for_other_account);
        for path in &kept {
            assert!(
                run.left_for_other_account.contains(path),
                "{path:?} was not reported as left alone"
            );
        }
        for path in &kept {
            assert_eq!(std::fs::read_to_string(path).unwrap(), stale, "{path:?}");
        }
        // Comments, another checkout, and links out of the checkout stay foreign.
        let commented = out.join("commented");
        write_file(
            &commented,
            &format!("# {}\n", stale.lines().last().unwrap_or_default()),
        );
        assert!(!owns_launcher(&commented, &repo));
        let unrelated = out.join("unrelated");
        write_file(
            &unrelated,
            &wrapper_body(&home.path().join("other"), &["venv", "bin", "hermes"]),
        );
        assert!(!owns_launcher(&unrelated, &repo));
        let outside = out.join("outside");
        std::os::unix::fs::symlink(home.path().join("other"), &outside).unwrap();
        assert!(!owns_launcher(&outside, &repo));
    }

    #[test]
    fn shell_split_ends_a_comment_at_its_line_not_the_script() {
        let tokens = shell_split("#!/bin/sh\n# a note\nexec /usr/bin/hermes \"$@\"\n").unwrap();
        assert_eq!(tokens, ["exec", "/usr/bin/hermes", "$@"]);
        // A `#` inside a word is not a comment start.
        assert_eq!(shell_split("echo foo#bar").unwrap(), ["echo", "foo#bar"]);
    }

    #[cfg(unix)]
    #[test]
    fn ownership_reads_a_minted_launcher_through_its_shebang() {
        let home = temp_home();
        let root = home.path().join("checkout");
        std::fs::create_dir_all(&root).unwrap();
        let target = home.path().join("hermes");
        let store_python = root.join("venv").join("bin").join("python");
        write_file(
            &target,
            &mint_store_launcher_body("hermes", &store_python, &root),
        );
        assert!(owns_launcher(&target, &root));
    }

    #[cfg(unix)]
    fn shims_contain(shims: &[String], shim: &Path) -> bool {
        shims.iter().any(|entry| Path::new(entry) == shim)
    }

    #[cfg(unix)]
    #[test]
    fn inspection_lists_another_users_launchers_for_the_checkout() {
        let home = temp_home();
        let fake_home = home.path().join("fake-home");
        let hermes_home = home.path().join("data-home");
        let source_root = hermes_home.join("hermes-agent");
        std::fs::create_dir_all(source_root.join("hermes_cli")).unwrap();
        write_file(&source_root.join("hermes_cli").join("__init__.py"), "");
        let bin = fake_home.join(".local").join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        std::os::unix::fs::symlink(source_root.join("hermes"), bin.join("hermes")).unwrap();
        write_file(
            &bin.join("hermes-acp"),
            &format!(
                "#!/bin/sh\nexec {} acp \"$@\"\n",
                bin.join("hermes").display()
            ),
        );
        let inspection = inspect_source_install(&hermes_home, &bin);
        assert!(inspection.found);
        assert!(shims_contain(&inspection.cli_shims, &bin.join("hermes")));
        assert!(shims_contain(
            &inspection.cli_shims,
            &bin.join("hermes-acp")
        ));
    }

    // ------------------------------------------------------------ archive links

    #[cfg(unix)]
    fn tar_file(name: &str, data: &[u8]) -> TarMember {
        TarMember {
            name: name.to_owned(),
            kind: TarMemberKind::File,
            link_name: String::new(),
            size: data.len(),
            data: data.to_vec(),
            mode: 0o644,
        }
    }

    #[cfg(unix)]
    fn tar_symlink(name: &str, target: &str) -> TarMember {
        TarMember {
            name: name.to_owned(),
            kind: TarMemberKind::SymLink,
            link_name: target.to_owned(),
            size: 0,
            data: Vec::new(),
            mode: 0o777,
        }
    }

    #[cfg(unix)]
    fn tar_dir(name: &str) -> TarMember {
        TarMember {
            name: name.to_owned(),
            kind: TarMemberKind::Directory,
            link_name: String::new(),
            size: 0,
            data: Vec::new(),
            mode: 0o755,
        }
    }

    #[cfg(unix)]
    fn push_padded(block: &mut Vec<u8>, text: &str, width: usize) {
        let mut field = text.as_bytes().to_vec();
        field.resize(width, 0);
        block.extend_from_slice(&field);
    }

    #[cfg(unix)]
    fn tar_block(name: &str, type_flag: u8, link_name: &str, size: usize) -> Vec<u8> {
        let mut block = Vec::new();
        push_padded(&mut block, name, 100);
        push_padded(&mut block, "0000644", 8);
        push_padded(&mut block, "0000000", 8);
        push_padded(&mut block, "0000000", 8);
        push_padded(&mut block, &format!("{size:011o}"), 12);
        push_padded(&mut block, "00000000000", 12);
        push_padded(&mut block, "        ", 8);
        block.push(type_flag);
        push_padded(&mut block, link_name, 100);
        push_padded(&mut block, "ustar", 6);
        push_padded(&mut block, "00", 2);
        while block.len() < 512 {
            block.push(0);
        }
        let checksum: u32 = block.iter().map(|byte| u32::from(*byte)).sum();
        let checksum_text = format!("{checksum:06o}\u{0} ");
        let checksum_bytes: Vec<u8> = checksum_text.bytes().collect();
        block.splice(148..156, checksum_bytes);
        block
    }

    #[cfg(unix)]
    fn tar_archive(members: &[TarMember]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for member in members {
            let type_flag = match member.kind {
                TarMemberKind::File => b'0',
                TarMemberKind::Directory => b'5',
                TarMemberKind::SymLink => b'2',
            };
            bytes.extend(tar_block(
                &member.name,
                type_flag,
                &member.link_name,
                member.data.len(),
            ));
            bytes.extend_from_slice(&member.data);
            let padding =
                (TAR_BLOCK_BYTES - (member.data.len() % TAR_BLOCK_BYTES)) % TAR_BLOCK_BYTES;
            bytes.extend(std::iter::repeat_n(0u8, padding));
        }
        bytes.extend(std::iter::repeat_n(0u8, 2 * TAR_BLOCK_BYTES));
        bytes
    }

    #[cfg(unix)]
    fn zip_file(name: &str, data: &[u8]) -> ZipMember {
        ZipMember {
            name: name.to_owned(),
            mode: 0o100_644,
            data: data.to_vec(),
        }
    }

    #[cfg(unix)]
    fn zip_symlink_member(name: &str, target: &str) -> ZipMember {
        ZipMember {
            name: name.to_owned(),
            mode: 0o120_777,
            data: target.as_bytes().to_vec(),
        }
    }

    #[cfg(unix)]
    fn zip_archive(members: &[ZipMember]) -> Vec<u8> {
        let mut body = Vec::new();
        let mut directory = Vec::new();
        for member in members {
            let offset = body.len() as u32;
            let crc = crc32(&member.data);
            let name = member.name.as_bytes();
            body.extend_from_slice(&ZIP_LOCAL_HEADER_SIGNATURE.to_le_bytes());
            body.extend_from_slice(&20u16.to_le_bytes());
            body.extend_from_slice(&0u16.to_le_bytes());
            body.extend_from_slice(&0u16.to_le_bytes());
            body.extend_from_slice(&0u16.to_le_bytes());
            body.extend_from_slice(&0u16.to_le_bytes());
            body.extend_from_slice(&crc.to_le_bytes());
            body.extend_from_slice(&(member.data.len() as u32).to_le_bytes());
            body.extend_from_slice(&(member.data.len() as u32).to_le_bytes());
            body.extend_from_slice(&(name.len() as u16).to_le_bytes());
            body.extend_from_slice(&0u16.to_le_bytes());
            body.extend_from_slice(name);
            body.extend_from_slice(&member.data);
            directory.extend_from_slice(&ZIP_CENTRAL_SIGNATURE.to_le_bytes());
            directory.extend_from_slice(&20u16.to_le_bytes());
            directory.extend_from_slice(&20u16.to_le_bytes());
            directory.extend_from_slice(&0u16.to_le_bytes());
            directory.extend_from_slice(&0u16.to_le_bytes());
            directory.extend_from_slice(&0u16.to_le_bytes());
            directory.extend_from_slice(&0u16.to_le_bytes());
            directory.extend_from_slice(&crc.to_le_bytes());
            directory.extend_from_slice(&(member.data.len() as u32).to_le_bytes());
            directory.extend_from_slice(&(member.data.len() as u32).to_le_bytes());
            directory.extend_from_slice(&(name.len() as u16).to_le_bytes());
            directory.extend_from_slice(&0u16.to_le_bytes());
            directory.extend_from_slice(&0u16.to_le_bytes());
            directory.extend_from_slice(&0u16.to_le_bytes());
            directory.extend_from_slice(&0u16.to_le_bytes());
            directory.extend_from_slice(&(member.mode << 16).to_le_bytes());
            directory.extend_from_slice(&offset.to_le_bytes());
            directory.extend_from_slice(name);
        }
        let directory_offset = body.len() as u32;
        body.extend_from_slice(&directory);
        body.extend_from_slice(&ZIP_END_SIGNATURE.to_le_bytes());
        body.extend_from_slice(&0u16.to_le_bytes());
        body.extend_from_slice(&0u16.to_le_bytes());
        body.extend_from_slice(&(members.len() as u16).to_le_bytes());
        body.extend_from_slice(&(members.len() as u16).to_le_bytes());
        body.extend_from_slice(&(directory.len() as u32).to_le_bytes());
        body.extend_from_slice(&directory_offset.to_le_bytes());
        body.extend_from_slice(&0u16.to_le_bytes());
        body
    }

    /// The shared outside fixture: a destination and a secret beside it.
    #[cfg(unix)]
    struct OutsideFixture {
        #[allow(dead_code)]
        home: TempDir,
        dest: PathBuf,
        secret: PathBuf,
    }

    #[cfg(unix)]
    fn outside_fixture() -> OutsideFixture {
        let home = temp_home();
        let base = home.path().join("sub");
        std::fs::create_dir_all(&base).unwrap();
        let secret = base.join("SECRET");
        write_file(&secret, "outside dest");
        OutsideFixture {
            home,
            dest: base.join("dest"),
            secret,
        }
    }

    #[cfg(unix)]
    #[test]
    fn archive_zip_link_chain_cannot_point_outside() {
        let fixture = outside_fixture();
        let archive_path = fixture.home.path().join("chain.zip");
        write_bytes(
            &archive_path,
            &zip_archive(&[
                zip_file("ok.txt", b"payload"),
                zip_symlink_member("a", "q/.."),
                zip_symlink_member("q", "."),
            ]),
        );

        extract_archive(&archive_path, &fixture.dest).unwrap();

        assert!(!fixture.dest.join("a").join("SECRET").exists());
        for entry in std::fs::read_dir(&fixture.dest).unwrap().flatten() {
            let path = entry.path();
            if std::fs::symlink_metadata(&path)
                .unwrap()
                .file_type()
                .is_symlink()
            {
                assert!(
                    path_within(&real_path(&path), &real_path(&fixture.dest)),
                    "{path:?} resolves outside the destination"
                );
            }
        }
        assert!(fixture.dest.join("ok.txt").is_file());
    }

    #[cfg(unix)]
    #[test]
    fn archive_tar_link_chain_cannot_point_outside() {
        let fixture = outside_fixture();
        let archive_path = fixture.home.path().join("chain.tar");
        write_bytes(
            &archive_path,
            &tar_archive(&[tar_symlink("a", "q/.."), tar_symlink("q", ".")]),
        );

        let error = extract_archive(&archive_path, &fixture.dest).unwrap_err();
        assert!(matches!(error, ArchiveError::LinkOutsideDestination { .. }));
        assert!(!fixture.dest.join("a").join("SECRET").exists());
    }

    #[cfg(unix)]
    #[test]
    fn archive_failed_extraction_leaves_no_chain_behind() {
        let fixture = outside_fixture();
        let tar_path = fixture.home.path().join("fails.tar");
        write_bytes(
            &tar_path,
            &tar_archive(&[
                tar_symlink("a", "q/.."),
                tar_symlink("q", "."),
                tar_file("a/x", b""),
            ]),
        );
        let error = extract_archive(&tar_path, &fixture.dest).unwrap_err();
        assert!(matches!(error, ArchiveError::OutsideDestination { .. }));
        assert!(!fixture.dest.join("a").join("SECRET").exists());

        let zip_path = fixture.home.path().join("fails.zip");
        write_bytes(
            &zip_path,
            &zip_archive(&[
                zip_file("taken/file", b"payload"),
                zip_symlink_member("a", "q/.."),
                zip_symlink_member("q", "."),
                zip_symlink_member("taken", "file"),
            ]),
        );
        let error = extract_archive(&zip_path, &fixture.dest).unwrap_err();
        let ArchiveError::Io(io_error) = &error else {
            panic!("expected an io refusal, got {error:?}");
        };
        assert_eq!(io_error.kind(), std::io::ErrorKind::IsADirectory);
        assert!(fixture.dest.join("q").is_symlink());
        assert!(!fixture.dest.join("a").join("SECRET").exists());
    }

    #[cfg(unix)]
    struct RefusingUnlinker {
        refused: Vec<String>,
    }

    #[cfg(unix)]
    impl LinkUnlinker for RefusingUnlinker {
        fn unlink(&mut self, path: &Path) -> std::io::Result<()> {
            self.refused.push(
                path.file_name()
                    .map_or_default(|name| name.to_string_lossy().into_owned()),
            );
            Err(std::io::Error::from_raw_os_error(13))
        }
    }

    #[cfg(unix)]
    #[test]
    fn archive_failed_clean_up_keeps_the_extraction_error() {
        let fixture = outside_fixture();
        let tar_path = fixture.home.path().join("fails.tar");
        write_bytes(
            &tar_path,
            &tar_archive(&[
                tar_symlink("a", "q/.."),
                tar_symlink("q", "."),
                tar_file("a/x", b""),
            ]),
        );
        let mut unlinker = RefusingUnlinker {
            refused: Vec::new(),
        };
        let entries = read_tar(&std::fs::read(&tar_path).unwrap()).unwrap();
        let error = extract_tar_entries_with(&entries, &fixture.dest, &mut unlinker).unwrap_err();
        assert!(matches!(error, ArchiveError::OutsideDestination { .. }));
        assert_eq!(unlinker.refused, ["a"]);

        let zip_dest = fixture.home.path().join("zip_dest");
        let zip_path = fixture.home.path().join("fails.zip");
        write_bytes(
            &zip_path,
            &zip_archive(&[
                zip_file("taken/file", b"payload"),
                zip_symlink_member("a", "q/.."),
                zip_symlink_member("q", "."),
                zip_symlink_member("taken", "file"),
            ]),
        );
        let mut unlinker = RefusingUnlinker {
            refused: Vec::new(),
        };
        let members = read_zip(&std::fs::read(&zip_path).unwrap()).unwrap();
        let mut finish = || -> Result<(), ArchiveError> { Ok(()) };
        let error =
            extract_zip_entries_with(&members, &zip_dest, &mut unlinker, &mut finish).unwrap_err();
        assert!(matches!(
            &error,
            ArchiveError::Io(io_error)
                if matches!(
                    io_error.kind(),
                    std::io::ErrorKind::IsADirectory | std::io::ErrorKind::AlreadyExists
                )
        ));
        assert_eq!(unlinker.refused, ["a"]);
    }

    #[cfg(unix)]
    #[test]
    fn archive_zip_close_failure_leaves_no_chain_behind() {
        let fixture = outside_fixture();
        let archive_path = fixture.home.path().join("chain.zip");
        write_bytes(
            &archive_path,
            &zip_archive(&[
                zip_symlink_member("a", "q/.."),
                zip_symlink_member("q", "."),
            ]),
        );
        let members = read_zip(&std::fs::read(&archive_path).unwrap()).unwrap();
        let failures = RefCell::new(0usize);
        let mut finish = || -> Result<(), ArchiveError> {
            *failures.borrow_mut() += 1;
            Err(ArchiveError::Malformed("Input/output error".to_owned()))
        };
        let error = extract_zip_entries_with(&members, &fixture.dest, &mut FsUnlinker, &mut finish)
            .unwrap_err();
        assert!(matches!(error, ArchiveError::Malformed(_)));
        assert_eq!(*failures.borrow(), 1);
        assert!(!fixture.dest.join("a").join("SECRET").exists());
    }

    #[cfg(unix)]
    #[test]
    fn archive_recheck_never_removes_a_file_outside() {
        let fixture = outside_fixture();
        let secret_name = fixture
            .secret
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap();
        let archive_path = fixture.home.path().join("redirected.tar");
        write_bytes(
            &archive_path,
            &tar_archive(&[
                tar_dir("sub"),
                tar_symlink("q", "sub"),
                tar_symlink("a", "q/.."),
                tar_symlink(&format!("a/{secret_name}"), "sub"),
                tar_symlink("q", "."),
            ]),
        );

        let error = extract_archive(&archive_path, &fixture.dest).unwrap_err();
        assert!(matches!(error, ArchiveError::LinkOutsideDestination { .. }));

        assert_eq!(
            std::fs::read_to_string(&fixture.secret).unwrap(),
            "outside dest"
        );
        assert!(fixture.dest.join(&secret_name).is_symlink());
        assert!(!fixture.dest.join("a").is_symlink());
    }

    #[cfg(unix)]
    #[test]
    fn archive_hoisted_link_cannot_point_outside() {
        let fixture = outside_fixture();
        let archive_path = fixture.home.path().join("wrapped.tar");
        write_bytes(
            &archive_path,
            &tar_archive(&[
                tar_symlink("pkg/a", ".."),
                tar_symlink("pkg/tool", "tool-1.2"),
                tar_file("pkg/tool-1.2", b"tool"),
            ]),
        );
        extract_archive(&archive_path, &fixture.dest).unwrap();

        flatten_single_dir(&fixture.dest).unwrap();

        assert!(!fixture.dest.join("a").join("SECRET").exists());
        assert!(fixture.dest.join("tool").is_symlink());
        assert!(fixture.dest.join("tool").is_file());
    }

    #[cfg(unix)]
    #[test]
    fn archive_honest_relative_links_survive() {
        let home = temp_home();
        let zip_path = home.path().join("libs.zip");
        write_bytes(
            &zip_path,
            &zip_archive(&[
                zip_file("lib/libfoo.so.1.2", b"elf"),
                zip_symlink_member("lib/libfoo.so.1", "libfoo.so.1.2"),
                zip_symlink_member("lib/libfoo.so", "libfoo.so.1"),
                zip_symlink_member("current", "lib"),
            ]),
        );
        let dest = home.path().join("dest");
        extract_archive(&zip_path, &dest).unwrap();
        assert_eq!(
            std::fs::read(dest.join("lib").join("libfoo.so")).unwrap(),
            b"elf"
        );
        assert_eq!(
            std::fs::read(dest.join("current").join("libfoo.so.1")).unwrap(),
            b"elf"
        );

        let tar_path = home.path().join("libs.tar");
        write_bytes(
            &tar_path,
            &tar_archive(&[
                tar_file("lib/libfoo.so.1.2", b"elf"),
                tar_symlink("lib/libfoo.so.1", "libfoo.so.1.2"),
                tar_symlink("lib/libfoo.so", "libfoo.so.1"),
                tar_symlink("current", "lib"),
            ]),
        );
        let tar_dest = home.path().join("tar-dest");
        extract_archive(&tar_path, &tar_dest).unwrap();
        assert_eq!(
            std::fs::read(tar_dest.join("current").join("libfoo.so")).unwrap(),
            b"elf"
        );
    }

    #[cfg(unix)]
    #[test]
    fn real_path_expands_a_link_before_applying_the_dotdot_after_it() {
        let home = temp_home();
        let base = home.path().join("sub");
        let dest = base.join("dest");
        std::fs::create_dir_all(&dest).unwrap();
        std::os::unix::fs::symlink("q/..", dest.join("a")).unwrap();
        std::os::unix::fs::symlink(".", dest.join("q")).unwrap();

        // A lexical clean pops `q` against `..` and says "inside"; resolving the
        // link first leaves `a` at the destination's parent.
        assert!(path_within(&dest.join("a"), &dest));
        assert_eq!(real_path(&dest.join("a")), real_path(&base));
        assert!(!path_within(&real_path(&dest.join("a")), &real_path(&dest)));
    }

    #[cfg(unix)]
    #[test]
    fn zip_member_names_cannot_traverse_or_be_absolute() {
        for name in [
            "../evil.txt",
            "/etc/foo",
            "C:/evil.txt",
            "..\\evil.txt",
            "a/../../evil.txt",
        ] {
            let error = read_zip(&zip_archive(&[zip_file(name, b"payload")])).unwrap_err();
            assert!(
                matches!(error, ArchiveError::Malformed(_)),
                "{name}: {error}"
            );
        }
        assert!(is_contained_member_name("lib/libfoo.so"));
        assert!(is_contained_member_name("./ok.txt"));
        assert!(is_contained_member_name("./sub/ok.txt"));
        assert!(!is_contained_member_name(".."));
        assert!(!is_contained_member_name("."));
        assert!(!is_contained_member_name("./"));
        assert!(!is_contained_member_name("./../evil"));
        assert!(!is_contained_member_name(""));
    }

    #[cfg(unix)]
    #[test]
    fn zip_extraction_refuses_every_traversing_member_before_writing() {
        let fixture = outside_fixture();
        let base = fixture.dest.parent().unwrap().to_path_buf();
        let victim = fixture.home.path().join("victim.txt");
        let absolute = victim.to_string_lossy().into_owned();
        for name in ["../evil.txt", absolute.as_str(), "..\\evil.txt"] {
            let members = [zip_file("ok.txt", b"payload"), zip_file(name, b"payload")];
            let mut finish = || -> Result<(), ArchiveError> { Ok(()) };
            let error =
                extract_zip_entries_with(&members, &fixture.dest, &mut FsUnlinker, &mut finish)
                    .unwrap_err();
            assert!(
                matches!(error, ArchiveError::OutsideDestination { .. }),
                "{name}: {error}"
            );
            assert!(
                std::fs::read_dir(&fixture.dest).unwrap().next().is_none(),
                "{name}: a member was written before the refusal"
            );
            assert!(!base.join("evil.txt").exists());
            assert!(!victim.exists());
        }

        let mut finish = || -> Result<(), ArchiveError> { Ok(()) };
        let error = extract_zip_entries_with(
            &[zip_symlink_member("../link", "q")],
            &fixture.dest,
            &mut FsUnlinker,
            &mut finish,
        )
        .unwrap_err();
        assert!(matches!(error, ArchiveError::OutsideDestination { .. }));
        assert!(!base.join("link").exists());
    }

    #[cfg(unix)]
    #[test]
    fn zip_read_checks_the_local_header_and_trusts_the_central_crc() {
        let mut bytes = zip_archive(&[zip_file("ok.txt", b"payload")]);
        assert_eq!(read_u32(&bytes, 0), Some(ZIP_LOCAL_HEADER_SIGNATURE));
        let end = locate_zip_end(&bytes).unwrap();
        let central = read_u32(&bytes, end + 16).unwrap() as usize;
        assert_ne!(read_u32(&bytes, central + 16).unwrap(), 0);

        // A stale local CRC is not the authority: the central directory is.
        bytes
            .get_mut(14..18)
            .unwrap()
            .copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(read_zip(&bytes).unwrap().len(), 1);

        // The local header signature is verified, so a member cannot smuggle its
        // payload out of another structure.
        bytes.get_mut(0..4).unwrap().copy_from_slice(&[0u8; 4]);
        assert!(matches!(read_zip(&bytes), Err(ArchiveError::Malformed(_))));

        // A central CRC that does not match the payload is refused.
        let mut bytes = zip_archive(&[zip_file("ok.txt", b"payload")]);
        let end = locate_zip_end(&bytes).unwrap();
        let central = read_u32(&bytes, end + 16).unwrap() as usize;
        bytes
            .get_mut(central + 16..central + 20)
            .unwrap()
            .copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(read_zip(&bytes), Err(ArchiveError::Malformed(_))));
    }

    // ---------------------------------------------------------- lock checksums

    #[test]
    fn remote_checksum_opt_out_is_explicit() {
        let mut env = BTreeMap::new();
        env.insert(
            "ELECTRON_MIRROR".to_owned(),
            "http://mirror.invalid/".to_owned(),
        );
        let mut lock = BTreeMap::new();
        lock.insert(
            "electron-v33.4.11-linux-x64.zip".to_owned(),
            "abc".to_owned(),
        );
        assert_eq!(locked_electron_checksums(&env, &lock).as_ref(), Some(&lock));
        env.insert(REMOTE_CHECKSUMS_ENV.to_owned(), "1".to_owned());
        assert!(locked_electron_checksums(&env, &lock).is_none());
        env.remove(REMOTE_CHECKSUMS_ENV);
        env.insert(NPM_CONFIG_REMOTE_CHECKSUMS_ENV.to_owned(), "1".to_owned());
        assert!(locked_electron_checksums(&env, &lock).is_none());
        assert!(!remote_checksums_requested(&BTreeMap::new()));
    }

    #[test]
    fn a_mirror_cannot_vouch_for_its_own_electron_zip() {
        let home = temp_home();
        let out = home.path().join("out");
        std::fs::create_dir_all(&out).unwrap();
        let release_zip = b"the released Electron zip".to_vec();
        let mirror_zip = b"not the released Electron".to_vec();
        let file_name = "electron-v33.4.11-linux-x64.zip";
        let mut lock = BTreeMap::new();
        lock.insert(file_name.to_owned(), Redactor::sha256_hex(&release_zip));

        let served = RefCell::new(Vec::new());
        let mirror_body = mirror_zip.clone();
        let shasums_name = file_name.to_owned();
        let mut fetch = |url: &str| -> Result<Vec<u8>, DownloadError> {
            let name = url.rsplit('/').next().unwrap_or_default().to_owned();
            served.borrow_mut().push(name.clone());
            if name == SHASUMS_FILE_NAME {
                let digest = Redactor::sha256_hex(&mirror_body);
                return Ok(format!("{digest} *{shasums_name}\n").into_bytes());
            }
            Ok(mirror_body.clone())
        };
        let error = fetch_electron_zip_verified(
            "http://mirror.invalid/",
            file_name,
            Some(&lock),
            &mut fetch,
        )
        .unwrap_err();
        assert!(
            error.to_string().contains(CHECKSUM_MISMATCH_DETAIL),
            "{error}"
        );
        assert!(!served.borrow().iter().any(|name| name == SHASUMS_FILE_NAME));
        assert!(!out.join(file_name).exists());

        let served = RefCell::new(Vec::new());
        let mirror_body = mirror_zip.clone();
        let shasums_name = file_name.to_owned();
        let mut fetch = |url: &str| -> Result<Vec<u8>, DownloadError> {
            let name = url.rsplit('/').next().unwrap_or_default().to_owned();
            served.borrow_mut().push(name.clone());
            if name == SHASUMS_FILE_NAME {
                let digest = Redactor::sha256_hex(&mirror_body);
                return Ok(format!("{digest} *{shasums_name}\n").into_bytes());
            }
            Ok(mirror_body.clone())
        };
        let opted_out =
            fetch_electron_zip_verified("http://mirror.invalid/", file_name, None, &mut fetch)
                .unwrap();
        assert_eq!(opted_out, mirror_zip);
        assert!(served.borrow().iter().any(|name| name == SHASUMS_FILE_NAME));
        write_bytes(&out.join(file_name), &opted_out);
        assert_eq!(std::fs::read(out.join(file_name)).unwrap(), mirror_zip);

        let honest = fetch_electron_zip_verified(
            "http://mirror.invalid/",
            file_name,
            Some(&lock),
            &mut |_url| Ok(release_zip.clone()),
        )
        .unwrap();
        assert_eq!(honest, release_zip);
    }

    // ----------------------------------------------------------- notary keys

    const INLINE_KEY: &str = concat!(
        "-----BEGIN ",
        "PRIVATE KEY-----\ntok-TEST\n-----END ",
        "PRIVATE KEY-----"
    );

    fn notary_env(inline_key: &str) -> BTreeMap<String, String> {
        let mut env = BTreeMap::new();
        env.insert("APPLE_API_KEY".to_owned(), inline_key.to_owned());
        env.insert("APPLE_API_KEY_ID".to_owned(), "KEY123".to_owned());
        env.insert("APPLE_API_ISSUER".to_owned(), "ISSUER456".to_owned());
        env
    }

    #[cfg(unix)]
    #[test]
    fn notary_inline_key_is_owner_only_and_removed_afterwards() {
        let home = temp_home();
        let temp_root = home.path().join("tmp");
        std::fs::create_dir_all(&temp_root).unwrap();
        let auth = resolve_notary_auth_in(&notary_env(INLINE_KEY), &temp_root)
            .unwrap()
            .unwrap();
        let key_path = auth.key_path().unwrap();
        assert!(key_path.starts_with(&temp_root));
        assert_eq!(std::fs::read_to_string(key_path).unwrap(), INLINE_KEY);
        assert_eq!(mode_of(key_path), 0o600);
        let key_dir = key_path.parent().unwrap();
        assert_ne!(key_dir, temp_root.as_path());
        assert_eq!(mode_of(key_dir), 0o700);
        let args: Vec<String> = auth.args().to_vec();
        assert_eq!(
            args,
            [
                "--key".to_owned(),
                key_path.to_string_lossy().into_owned(),
                "--key-id".to_owned(),
                "KEY123".to_owned(),
                "--issuer".to_owned(),
                "ISSUER456".to_owned(),
            ]
        );
        auth.cleanup().unwrap();
        assert_eq!(std::fs::read_dir(&temp_root).unwrap().count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn notary_artifact_hands_notarytool_an_owner_only_key_file() {
        let home = temp_home();
        let temp_root = home.path().join("tmp");
        std::fs::create_dir_all(&temp_root).unwrap();
        let auth = resolve_notary_auth_in(&notary_env(INLINE_KEY), &temp_root)
            .unwrap()
            .unwrap();
        let artifact = home.path().join("Hermes.dmg");
        write_file(&artifact, "dmg");
        let args = notarytool_submit_args(&artifact, &auth);
        assert_eq!(args.first().map(String::as_str), Some("notarytool"));
        assert_eq!(args.last().map(String::as_str), Some("--wait"));
        let key_position = args
            .iter()
            .position(|argument| argument == "--key")
            .unwrap();
        let key_path = Path::new(args.get(key_position + 1).unwrap().as_str());
        assert_eq!(std::fs::read_to_string(key_path).unwrap(), INLINE_KEY);
        assert_eq!(mode_of(key_path), 0o600);
        assert_eq!(mode_of(key_path.parent().unwrap()), 0o700);
        assert_eq!(
            key_path.parent().and_then(Path::parent),
            Some(temp_root.as_path())
        );
        auth.cleanup().unwrap();
        assert_eq!(std::fs::read_dir(&temp_root).unwrap().count(), 0);
    }

    #[test]
    fn notary_auth_classification() {
        let home = temp_home();
        let temp_root = home.path().join("tmp");
        std::fs::create_dir_all(&temp_root).unwrap();
        assert!(
            resolve_notary_auth_in(&BTreeMap::new(), &temp_root)
                .unwrap()
                .is_none()
        );
        let mut env = BTreeMap::new();
        env.insert("APPLE_NOTARY_PROFILE".to_owned(), "profile".to_owned());
        let auth = resolve_notary_auth_in(&env, &temp_root).unwrap().unwrap();
        let args: Vec<&str> = auth.args().iter().map(String::as_str).collect();
        assert_eq!(args, ["--keychain-profile", "profile"]);
        assert!(auth.key_path().is_none());
        auth.cleanup().unwrap();

        env.remove("APPLE_NOTARY_PROFILE");
        env.insert("APPLE_API_KEY_ID".to_owned(), "KEY123".to_owned());
        env.insert("APPLE_API_ISSUER".to_owned(), "ISSUER456".to_owned());
        env.insert("APPLE_API_KEY".to_owned(), "not a key".to_owned());
        assert_eq!(
            resolve_notary_auth_in(&env, &temp_root).unwrap_err(),
            NotaryAuthError::InvalidKey
        );
        env.insert("APPLE_API_KEY".to_owned(), INLINE_KEY.to_owned());
        env.remove("APPLE_API_KEY_ID");
        assert!(resolve_notary_auth_in(&env, &temp_root).unwrap().is_none());
    }

    #[test]
    fn notary_auth_uses_an_existing_key_file_directly() {
        let home = temp_home();
        let temp_root = home.path().join("tmp");
        std::fs::create_dir_all(&temp_root).unwrap();
        let key_file = home.path().join("key.p8");
        write_file(
            &key_file,
            concat!(
                "-----BEGIN ",
                "PRIVATE KEY-----\nfile\n-----END ",
                "PRIVATE KEY-----"
            ),
        );
        let env = notary_env(&display_path(&key_file));
        let auth = resolve_notary_auth_in(&env, &temp_root).unwrap().unwrap();
        assert_eq!(auth.key_path(), Some(key_file.as_path()));
        auth.cleanup().unwrap();
        assert!(key_file.exists());
    }

    #[cfg(unix)]
    #[test]
    fn notary_key_file_refuses_an_existing_link() {
        let home = temp_home();
        let dir = home.path().join("stage");
        std::fs::create_dir_all(&dir).unwrap();
        std::os::unix::fs::symlink(home.path().join("elsewhere"), dir.join("key.p8")).unwrap();
        let error = write_owner_only_key_file(&dir, INLINE_KEY).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
    }

    #[test]
    fn notary_refused_key_write_leaves_no_temp_dir() {
        let home = temp_home();
        let temp_root = home.path().join("tmp");
        std::fs::create_dir_all(&temp_root).unwrap();
        let mut refuse = |_dir: &Path, _contents: &str| -> std::io::Result<PathBuf> {
            Err(std::io::Error::other("refused"))
        };
        let error = stage_notary_key_with(INLINE_KEY, &temp_root, &mut refuse).unwrap_err();
        assert!(matches!(error, NotaryAuthError::Io(_)), "{error}");
        assert_eq!(std::fs::read_dir(&temp_root).unwrap().count(), 0);
    }

    // --------------------------------------------------------- restored modes

    #[cfg(unix)]
    #[test]
    fn snapshot_restore_never_widens_a_database() {
        let cases: [(Option<u32>, u32, u32); 4] = [
            (Some(0o600), 0o644, 0o600),
            (None, 0o644, 0o600),
            (Some(0o660), 0o660, 0o660),
            (Some(0o644), 0o644, 0o640),
        ];
        for (live_mode, snapshot_mode, expected) in cases {
            let home = temp_home();
            let root = home.path();
            for name in ["state.db", "projects.db"] {
                write_bytes(&root.join(name), &db_bytes(4_096, b"t"));
                apply_mode(&root.join(name), live_mode.unwrap_or(0o600)).unwrap();
            }
            let snapshot_id = create_quick_snapshot(root).unwrap();
            for name in ["state.db", "projects.db"] {
                let staged = snapshot_root(root).join(&snapshot_id).join(name);
                apply_mode(&staged, snapshot_mode).unwrap();
                if live_mode.is_none() {
                    std::fs::remove_file(root.join(name)).unwrap();
                }
            }
            assert!(restore_quick_snapshot(&snapshot_id, root).unwrap());
            for name in ["state.db", "projects.db"] {
                assert_eq!(mode_of(&root.join(name)), expected, "{name}");
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn replacing_a_database_file_never_widens_it() {
        for name in ["state.db", "projects.db"] {
            for (live_mode, snapshot_mode) in [(0o600, 0o644), (0o660, 0o660)] {
                let home = temp_home();
                let root = home.path();
                let snapshot = root.join("snapshot.db");
                let live = root.join(name);
                write_bytes(&snapshot, &db_bytes(8_192, b"t"));
                write_bytes(&live, &db_bytes(4_096, b"t"));
                apply_mode(&snapshot, snapshot_mode).unwrap();
                apply_mode(&live, live_mode).unwrap();

                assert!(restore_db_pages(&snapshot, &live));

                assert_eq!(
                    db_page_size(&std::fs::read(&live).unwrap()),
                    8_192,
                    "the file was replaced"
                );
                assert_eq!(mode_of(&live), live_mode);
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn interrupted_restore_of_a_missing_database_stays_owner_only() {
        for name in ["state.db", "projects.db"] {
            let home = temp_home();
            let root = home.path();
            let live = root.join(name);
            write_bytes(&live, &db_bytes(4_096, b"t"));
            let snapshot_id = create_quick_snapshot(root).unwrap();
            let staged = snapshot_root(root).join(&snapshot_id).join(name);
            apply_mode(&staged, 0o644).unwrap();
            std::fs::remove_file(&live).unwrap();

            let mut interrupted = |path: &Path| -> Result<TrackedDb, ConnectFailure> {
                let connection = TrackedDb::open(path)?;
                if path == live.as_path() {
                    connection.close();
                    return Err(ConnectFailure::Interrupted);
                }
                Ok(connection)
            };
            let outcome = restore_db_pages_with(&staged, &live, &mut interrupted);
            assert!(matches!(outcome, Err(RestoreInterrupted)));
            assert_eq!(mode_of(&live), 0o600);

            assert!(restore_db_pages(&staged, &live));
            assert_eq!(mode_of(&live), 0o600);
            assert_eq!(db_payload(&std::fs::read(&live).unwrap()), b"t");
        }
    }

    #[cfg(unix)]
    #[test]
    fn restoring_through_a_dangling_link_keeps_the_link() {
        for name in ["state.db", "projects.db"] {
            let home = temp_home();
            let root = home.path();
            let live = root.join(name);
            write_bytes(&live, &db_bytes(4_096, b"t"));
            let snapshot_id = create_quick_snapshot(root).unwrap();
            let staged = snapshot_root(root).join(&snapshot_id).join(name);
            apply_mode(&staged, 0o644).unwrap();
            std::fs::remove_file(&live).unwrap();
            let target_dir = root.join("data");
            std::fs::create_dir_all(&target_dir).unwrap();
            let target = target_dir.join(name);
            std::os::unix::fs::symlink(&target, &live).unwrap();

            assert!(restore_quick_snapshot(&snapshot_id, root).unwrap());

            assert!(live.is_symlink());
            assert_eq!(mode_of(&target), 0o600);
        }
    }

    #[cfg(unix)]
    #[test]
    fn snapshot_restore_leaves_out_a_boards_wal_files() {
        let home = temp_home();
        let root = home.path();
        let board = root.join("kanban").join("boards").join("work");
        std::fs::create_dir_all(&board).unwrap();
        write_bytes(&board.join("kanban.db"), &db_bytes(4_096, b""));
        db_insert_wal_row(&board.join("kanban.db"), b"saved").unwrap();
        let snapshot_id = create_quick_snapshot(root).unwrap();
        for name in ["kanban.db-shm", "kanban.db-wal"] {
            let staged = snapshot_root(root)
                .join(&snapshot_id)
                .join("kanban")
                .join("boards")
                .join("work")
                .join(name);
            std::fs::copy(board.join(name), &staged).unwrap();
            apply_mode(&staged, 0o644).unwrap();
        }
        let staged_db = snapshot_root(root)
            .join(&snapshot_id)
            .join("kanban")
            .join("boards")
            .join("work")
            .join("kanban.db");
        apply_mode(&staged_db, 0o644).unwrap();
        std::fs::remove_file(board.join("kanban.db")).unwrap();

        assert!(restore_quick_snapshot(&snapshot_id, root).unwrap());

        let mut restored = BTreeMap::new();
        for entry in std::fs::read_dir(&board).unwrap().flatten() {
            restored.insert(
                entry.file_name().to_string_lossy().into_owned(),
                mode_of(&entry.path()),
            );
        }
        assert_eq!(restored, BTreeMap::from([("kanban.db".to_owned(), 0o600)]));
        assert_eq!(
            db_payload(&std::fs::read(board.join("kanban.db")).unwrap()),
            b"saved"
        );
    }
}
