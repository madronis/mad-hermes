#![forbid(unsafe_code)]

//! Wave 44 parity for MCP server icons, one tool-route table, connector approval
//! effects, failover prompt identity, and shell confirmation aliases.
//!
//! The module keeps the trust boundaries of the upstream implementation:
//! advertised MCP icons are inline raster data URIs whose bytes match the
//! declared format, hosted scopes are deny-by-default, every execution path
//! reads the same route table, an approval freezes what the user saw before an
//! observer can mutate the call, and shell alias repairs never reintroduce a
//! confirmation prompt or a zsh wrapper that changes a job's pid.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;
use std::sync::OnceLock;

use regex::Regex;
use serde::Serialize;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

/// Largest accepted advertised icon data URI, counted in Unicode code points.
pub const MAX_DATA_URI_CHARS: usize = 65_536;

/// The one accepted icon URI shape: an inline raster data URI.
pub const DATA_IMAGE_PATTERN: &str = r"(?i)^data:image/(png|jpeg|jpg|webp|gif|x-icon|vnd\.microsoft\.icon);base64,([A-Za-z0-9+/=\s]+)$";

/// Grep ERE arguments of an alias that only asks before acting.
pub const ASK_FLAG_PATTERN: &str = r"-v*[iI][iIv]*|--interactive(=once|=always)?";
/// Grep ERE arguments that do not change what a command does.
pub const NEUTRAL_FLAG_PATTERN: &str = r"-v+|--verbose|--preserve-root";

/// One shell loop that unaliases only `rm`, `cp`, `mv`, and `ln` values that
/// are the same command plus confirmation flags.
pub const DROP_LOOP: &str = "for __hermes_a in rm cp mv ln; do alias $__hermes_a >/dev/null 2>&1 && alias $__hermes_a | command grep -qE \"^(alias )?$__hermes_a='(command +)?[\\\\]?(/[^ ']*/)?$__hermes_a( +(-v+|--verbose|--preserve-root))* +(-v*[iI][iIv]*|--interactive(=once|=always)?)( +(-v+|--verbose|--preserve-root|-v*[iI][iIv]*|--interactive(=once|=always)?))* *'\\$\" && unalias $__hermes_a; done; unset __hermes_a; ";

/// The silent, status-preserving one-line alias repair used by foreground and
/// background command wrappers.
pub const DROP_CONFIRMATION_ALIASES: &str = "{ eval 'for __hermes_a in rm cp mv ln; do alias $__hermes_a >/dev/null 2>&1 && alias $__hermes_a | command grep -qE \"^(alias )?$__hermes_a='\"'\"'(command +)?[\\\\]?(/[^ '\"'\"']*/)?$__hermes_a( +(-v+|--verbose|--preserve-root))* +(-v*[iI][iIv]*|--interactive(=once|=always)?)( +(-v+|--verbose|--preserve-root|-v*[iI][iIv]*|--interactive(=once|=always)?))* *'\"'\"'\\$\" && unalias $__hermes_a; done; unset __hermes_a; [ '\"$?\"' = 0 ] || (exit '\"$?\"')'; } 2>/dev/null && :";

/// Tools whose every effect goes through the agent's own sandbox.
pub const HOSTED_TOOL_ALLOWLIST: [&str; 7] = [
    "execute_code",
    "patch",
    "process_manage",
    "read_file",
    "search_files",
    "terminal",
    "write_file",
];

/// Agent features outside tool dispatch that use this host's profile state or
/// execute on this host. Every one is off in a hosted scope.
pub const HOST_FEATURES: [&str; 21] = [
    "context_files",
    "subdirectory_hints",
    "context_references",
    "workspace_snapshot",
    "backend_probe",
    "builtin_memory",
    "session_recall",
    "background_review",
    "trajectory_export",
    "file_mutation_bookkeeping",
    "checkpoints",
    "media_processing",
    "skills",
    "skill_inline_shell",
    "cron_scripts",
    "shell_hooks",
    "tool_host_artifacts",
    "mcp_stdio",
    "media_delivery",
    "transcription",
    "delegation",
];

/// Host features that start commands named by the profile's own files.
pub const RUNS_PROFILE_COMMANDS: [&str; 4] = [
    "skill_inline_shell",
    "cron_scripts",
    "shell_hooks",
    "mcp_stdio",
];

/// Registry stubs owned by the agent loop rather than a registry handler.
pub const AGENT_LOOP_TOOLS: [&str; 4] = ["todo_list", "memory", "session_search", "delegate_task"];

/// Legacy call names accepted at every dispatch seam.
pub const LEGACY_TOOL_ALIASES: [(&str, &str); 5] = [
    ("todo", "todo_list"),
    ("cronjob", "cronjob_manage"),
    ("process", "process_manage"),
    ("tour", "gui_tour"),
    ("tip", "show_tip"),
];

/// Progressive-disclosure bridge tool names.
pub const BRIDGE_TOOL_NAMES: [&str; 3] = ["tool_search", "tool_describe", "tool_call"];

/// Runtime rows the MCP gateway may expose, including the two icon fields.
pub const MCP_SERVER_SAFE_FIELDS: [&str; 9] = [
    "name",
    "transport",
    "tools",
    "connected",
    "disabled",
    "status",
    "needs_auth",
    "icon_url",
    "icon_url_dark",
];

/// Batch barrier: the call blocks on an interactive answer.
pub const SERIAL_INTERACTIVE_BARRIER: &str = "interactive_barrier";
/// Batch barrier: arguments were missing or were not an object.
pub const SERIAL_UNPARSEABLE_ARGS: &str = "unparseable_args";
/// Batch barrier: the tool declares an extended deadline.
pub const SERIAL_EXTENDED_DEADLINE: &str = "extended_deadline";
/// Batch barrier: a path-scoped tool did not name a usable scope.
pub const SERIAL_UNKNOWN_SCOPE: &str = "unknown_scope";
/// Batch barrier: an MCP server did not opt into parallel calls.
pub const SERIAL_SERVER_OPT_OUT: &str = "server_opt_out";
/// Batch barrier: the route is not safely parallel.
pub const SERIAL_NOT_PARALLEL_SAFE: &str = "not_parallel_safe";
/// Batch barrier: a writer conflicts with an earlier reservation.
pub const SERIAL_OVERLAPPING_WRITER: &str = "overlapping_writer";
/// Batch barrier: a parallel-safe call had no neighbour to share its run.
pub const SERIAL_SINGLETON_RUN: &str = "singleton_run";

/// Every agent-level tool served directly by an executor.
pub const INLINE_TOOL_NAMES: [&str; 19] = [
    "todo_list",
    "message_agent",
    "session_search",
    "memory",
    "clarify",
    "read_terminal",
    "desktop_preview",
    "browser_vault",
    "drive_preview",
    "annotate_preview",
    "read_window_below",
    "gui_tour",
    "set_theme",
    "setup_beat",
    "manage_connections",
    "manage_catalog",
    "setup_mcp",
    "delegate_task",
    "video_read",
];

/// Interactive inline tools that never join a parallel batch.
pub const NEVER_PARALLEL_TOOLS: [&str; 5] = [
    "clarify",
    "manage_connections",
    "manage_catalog",
    "setup_beat",
    "set_theme",
];

static DATA_IMAGE_RE: OnceLock<Option<Regex>> = OnceLock::new();
static WORD_BOUNDARY_CONFIRMATION_RE: OnceLock<Option<Regex>> = OnceLock::new();

fn data_image_regex() -> Option<&'static Regex> {
    DATA_IMAGE_RE
        .get_or_init(|| Regex::new(DATA_IMAGE_PATTERN).ok())
        .as_ref()
}

fn confirmation_word_regex() -> Option<&'static Regex> {
    WORD_BOUNDARY_CONFIRMATION_RE
        .get_or_init(|| Regex::new(r"\b(rm|cp|mv|ln)\b").ok())
        .as_ref()
}

/// Whether a declared MIME subtype's decoded bytes start with that raster
/// format's magic header.
#[must_use]
pub fn matches_raster_magic(subtype: &str, data: &[u8]) -> bool {
    match subtype {
        "png" => data.starts_with(b"\x89PNG\r\n\x1a\n"),
        "jpeg" | "jpg" => data.starts_with(b"\xff\xd8\xff"),
        "gif" => data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a"),
        "webp" => {
            data.len() >= 12
                && data.get(..4) == Some(&b"RIFF"[..])
                && data.get(8..12) == Some(&b"WEBP"[..])
        }
        "x-icon" | "vnd.microsoft.icon" => {
            data.len() >= 4
                && (data.starts_with(b"\x00\x00\x01\x00") || data.starts_with(b"\x00\x00\x02\x00"))
        }
        _ => false,
    }
}

fn base64_value(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Strict standard base64 decoding, matching `validate=True`: a multiple of
/// four characters, padding only at the end, and at most two padding bytes.
fn decode_base64_strict(payload: &str) -> Option<Vec<u8>> {
    if payload.is_empty() || !payload.len().is_multiple_of(4) {
        return None;
    }
    let bytes = payload.as_bytes();
    let chunk_count = bytes.len() / 4;
    let mut decoded = Vec::with_capacity(bytes.len() / 4 * 3);
    for (index, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let is_last = index + 1 == chunk_count;
        let mut values = [0_u8; 4];
        let mut padding = 0_usize;
        let mut saw_padding = false;
        for (position, byte) in chunk.iter().copied().enumerate() {
            if byte == b'=' {
                if position < 2 || !is_last {
                    return None;
                }
                saw_padding = true;
                padding = padding.saturating_add(1);
            } else {
                if saw_padding {
                    return None;
                }
                values[position] = base64_value(byte)?;
            }
        }
        if padding > 2 {
            return None;
        }
        decoded.push((values[0] << 2) | (values[1] >> 4));
        if padding < 2 {
            decoded.push((values[1] << 4) | (values[2] >> 2));
        }
        if padding == 0 {
            decoded.push((values[2] << 6) | values[3]);
        }
    }
    Some(decoded)
}

/// Return a validated inline raster data URI, or `None`.
///
/// Remote URLs, relative URLs, SVG, HTML, fake magic bytes, malformed base64,
/// and URIs longer than [`MAX_DATA_URI_CHARS`] are rejected.
#[must_use]
pub fn sanitize_advertised_icon_src(src: &str) -> Option<String> {
    let candidate = src.trim();
    if candidate.is_empty() || candidate.chars().count() > MAX_DATA_URI_CHARS {
        return None;
    }
    let captures = data_image_regex()?.captures(candidate)?;
    let subtype = captures.get(1)?.as_str().to_ascii_lowercase();
    let payload: String = captures
        .get(2)?
        .as_str()
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect();
    if payload.is_empty() {
        return None;
    }
    let decoded = decode_base64_strict(&payload)?;
    if decoded.is_empty() || !matches_raster_magic(&subtype, &decoded) {
        return None;
    }
    Some(format!("data:image/{subtype};base64,{payload}"))
}

/// [`sanitize_advertised_icon_src`] for an optional, potentially non-string
/// metadata value.
#[must_use]
pub fn sanitize_optional_advertised_icon_src(src: Option<&str>) -> Option<String> {
    sanitize_advertised_icon_src(src?)
}

/// Extract `(icon_url, icon_url_dark)` from an MCP initialize or discover
/// result represented as JSON.
///
/// An initialize result carries `serverInfo` directly. A discover result
/// carries `io.modelcontextprotocol/serverInfo` under `meta` or `_meta`.
/// Malformed metadata returns `(None, None)` and never panics.
#[must_use]
pub fn extract_server_icons(initialize_result: &Value) -> (Option<String>, Option<String>) {
    let server_info = first_object_field(initialize_result, &["serverInfo", "server_info"])
        .filter(|value| !value.is_null());
    let server_info = match server_info {
        Some(value) => Some(value),
        None => first_object_field(initialize_result, &["meta", "_meta"])
            .filter(|value| value.is_object())
            .and_then(|meta| meta.get("io.modelcontextprotocol/serverInfo")),
    };
    let Some(raw_icons) = server_info.and_then(|value| value.get("icons")) else {
        return (None, None);
    };
    let Some(icons) = raw_icons.as_array() else {
        return (None, None);
    };

    let mut light = None;
    let mut unthemed = None;
    let mut dark = None;
    for item in icons {
        let src = item.get("src").and_then(Value::as_str);
        let Some(safe_src) = sanitize_optional_advertised_icon_src(src) else {
            continue;
        };
        let theme = item
            .get("theme")
            .and_then(Value::as_str)
            .map(str::trim)
            .map_or_default(str::to_lowercase);
        if theme == "light" && light.is_none() {
            light = Some(safe_src);
        } else if theme == "dark" && dark.is_none() {
            dark = Some(safe_src);
        } else if theme.is_empty() && unthemed.is_none() {
            unthemed = Some(safe_src);
        }
    }

    let icon_url = light.or(unthemed).or_else(|| dark.clone());
    let icon_url_dark = dark.filter(|value| icon_url.as_deref() != Some(value.as_str()));
    (icon_url, icon_url_dark)
}

fn first_object_field<'a>(value: &'a Value, names: &[&str]) -> Option<&'a Value> {
    let object = value.as_object()?;
    for name in names {
        if let Some(field) = object.get(*name) {
            return Some(field);
        }
    }
    None
}

/// One configured MCP server row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McpConfiguredServer {
    /// The configured URL, when this is an HTTP server.
    pub url: Option<String>,
    /// The configured command, when this is a stdio server.
    pub command: Option<String>,
    /// An explicit transport name.
    pub transport: Option<String>,
    /// Whether the server is enabled.
    pub enabled: bool,
}

impl McpConfiguredServer {
    /// An enabled HTTP server.
    #[must_use]
    pub fn http(url: impl Into<String>) -> Self {
        Self {
            url: Some(url.into()),
            command: None,
            transport: None,
            enabled: true,
        }
    }

    /// An enabled stdio server.
    #[must_use]
    pub fn stdio(command: impl Into<String>) -> Self {
        Self {
            url: None,
            command: Some(command.into()),
            transport: None,
            enabled: true,
        }
    }

    /// A disabled server.
    #[must_use]
    pub fn disabled(mut self) -> Self {
        self.enabled = false;
        self
    }

    /// The visible transport name.
    #[must_use]
    pub fn transport_name(&self) -> &str {
        if self.url.is_some() {
            self.transport.as_deref().unwrap_or("http")
        } else {
            "stdio"
        }
    }
}

/// Cached runtime state for one MCP server.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, Default)]
pub struct McpRuntimeServer {
    /// Whether a live session exists.
    pub session_live: bool,
    /// Why the server is parked, when it is.
    pub park_reason: Option<String>,
    /// Whether OAuth credentials parked the server.
    pub auth_park: bool,
    /// Whether header credentials were rejected.
    pub header_auth_park: bool,
    /// The retained initialize or discover result.
    pub initialize_result: Option<Value>,
    /// Number of registered live tools.
    pub registered_tools: usize,
}

/// Runtime state read by [`get_mcp_status`].
#[derive(Clone, Debug, Default)]
pub struct McpRuntimeStore {
    /// Runtime servers by name.
    pub servers: BTreeMap<String, McpRuntimeServer>,
    /// Servers whose initial connection is in progress.
    pub connecting: BTreeSet<String>,
    /// Last connect error by name.
    pub connect_errors: BTreeMap<String, String>,
    /// Lazy tool names by name.
    pub lazy_tools: BTreeMap<String, Vec<String>>,
}

/// The six MCP runtime status values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum McpRuntimeStatus {
    /// A live session serves tools.
    Connected,
    /// The server is disabled.
    Disabled,
    /// Initial discovery is still connecting.
    Connecting,
    /// The server failed or parked.
    Failed,
    /// The server is registered lazily and starts on first use.
    Lazy,
    /// The server is configured but not registered.
    Configured,
}

impl McpRuntimeStatus {
    /// Stable string used by the gateway.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Connected => "connected",
            Self::Disabled => "disabled",
            Self::Connecting => "connecting",
            Self::Failed => "failed",
            Self::Lazy => "lazy",
            Self::Configured => "configured",
        }
    }
}

/// One MCP server status row.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct McpServerStatusRow {
    /// Server name.
    pub name: String,
    /// Transport name.
    pub transport: String,
    /// Number of callable tools.
    pub tools: usize,
    /// Whether a live session exists.
    pub connected: bool,
    /// Whether this row is disabled.
    pub disabled: bool,
    /// Runtime status.
    pub status: McpRuntimeStatus,
    /// Whether OAuth credentials are parked.
    pub needs_auth: bool,
    /// Present only when the opted-in payload includes a safe light icon.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub icon_url: Option<String>,
    /// Present only when the opted-in payload includes a safe dark icon.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub icon_url_dark: Option<String>,
    /// Last connect error, when failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Present only when header credentials were rejected and no session is live.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub credentials_rejected: Option<bool>,
}

/// Gateway contract name for one MCP runtime row.
pub type McpServerRuntimeRow = McpServerStatusRow;

/// Options for an MCP status sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct McpStatusOptions {
    /// Whether runtime state is visible to this caller.
    pub include_runtime: bool,
    /// Whether sanitized icon fields are included.
    pub include_icons: bool,
}

impl Default for McpStatusOptions {
    fn default() -> Self {
        Self {
            include_runtime: true,
            include_icons: false,
        }
    }
}

/// Build per-server status rows without connecting to anything.
#[must_use]
pub fn get_mcp_status(
    configured: &[(String, McpConfiguredServer)],
    runtime: &McpRuntimeStore,
    options: McpStatusOptions,
) -> Vec<McpServerStatusRow> {
    configured
        .iter()
        .map(|(name, config)| {
            let server = options
                .include_runtime
                .then_some(runtime.servers.get(name))
                .flatten();
            let live = server.is_some_and(|value| value.session_live);
            let parked =
                server.is_some_and(|value| !value.session_live && value.park_reason.is_some());
            let connecting = options.include_runtime && runtime.connecting.contains(name);
            let connect_error = options
                .include_runtime
                .then(|| runtime.connect_errors.get(name))
                .flatten();
            let lazy_tools = options
                .include_runtime
                .then(|| runtime.lazy_tools.get(name))
                .flatten();
            let status = if live {
                McpRuntimeStatus::Connected
            } else if !config.enabled {
                McpRuntimeStatus::Disabled
            } else if connecting {
                McpRuntimeStatus::Connecting
            } else if connect_error.is_some() || parked {
                McpRuntimeStatus::Failed
            } else if lazy_tools.is_some() {
                McpRuntimeStatus::Lazy
            } else {
                McpRuntimeStatus::Configured
            };
            let tools = if live {
                server.map_or(0, |value| value.registered_tools)
            } else if status == McpRuntimeStatus::Lazy {
                lazy_tools.map_or(0, Vec::len)
            } else {
                0
            };
            let (icon_url, icon_url_dark) = if options.include_icons && config.enabled {
                server
                    .and_then(|value| value.initialize_result.as_ref())
                    .map_or((None, None), extract_server_icons)
            } else {
                (None, None)
            };
            McpServerStatusRow {
                name: name.clone(),
                transport: config.transport_name().to_owned(),
                tools,
                connected: live,
                disabled: status == McpRuntimeStatus::Disabled,
                status,
                needs_auth: server.is_some_and(|value| !live && value.auth_park),
                icon_url,
                icon_url_dark,
                error: connect_error.cloned(),
                credentials_rejected: server
                    .is_some_and(|value| !live && value.header_auth_park)
                    .then_some(true),
            }
        })
        .collect()
}

/// The gateway MCP page's status sweep: runtime rows with sanitized icons.
#[must_use]
pub fn gateway_mcp_status_rows(
    configured: &[(String, McpConfiguredServer)],
    runtime: &McpRuntimeStore,
    include_runtime: bool,
) -> Vec<McpServerRuntimeRow> {
    get_mcp_status(
        configured,
        runtime,
        McpStatusOptions {
            include_runtime,
            include_icons: true,
        },
    )
}

/// The exact characters Python's `shlex.quote` considers safe.
fn is_shell_safe(character: char) -> bool {
    character.is_ascii_alphanumeric()
        || matches!(
            character,
            '_' | '@' | '%' | '+' | '=' | ':' | ',' | '.' | '/' | '-'
        )
}

/// Quote one shell word the way `shlex.quote` does.
#[must_use]
pub fn shell_quote(value: &str) -> String {
    if !value.is_empty() && value.chars().all(is_shell_safe) {
        return value.to_owned();
    }
    if value.is_empty() {
        return "''".to_owned();
    }
    let mut quoted = String::with_capacity(value.len() + 2);
    quoted.push('\'');
    for character in value.chars() {
        if character == '\'' {
            quoted.push_str("'\"'\"'");
        } else {
            quoted.push(character);
        }
    }
    quoted.push('\'');
    quoted
}

/// Rebuild [`DROP_CONFIRMATION_ALIASES`] from [`DROP_LOOP`], proving the
/// constant keeps the exact status-preserving shell form.
#[must_use]
pub fn drop_confirmation_aliases_line() -> String {
    format!(
        "{{ eval {}\"$?\"' = 0 ] || (exit '\"$?\"')'; }} 2>/dev/null && :",
        shell_quote(&format!("{DROP_LOOP}[ "))
    )
}

/// Whether `command` is one whose alias definition asks before acting.
#[must_use]
pub fn confirmation_alias_pattern(command: &str) -> Option<String> {
    if !matches!(command, "rm" | "cp" | "mv" | "ln") {
        return None;
    }
    Some(format!(
        r"^(alias )?{command}='(command +)?\\?(/[^ ']*/)?{command}( +({NEUTRAL_FLAG_PATTERN}))* +({ASK_FLAG_PATTERN})( +({NEUTRAL_FLAG_PATTERN}|{ASK_FLAG_PATTERN}))* *'$"
    ))
}

/// Whether one `alias` output line names only the same command plus neutral
/// and confirmation flags.
#[must_use]
pub fn is_confirmation_alias_line(alias_line: &str) -> bool {
    ["rm", "cp", "mv", "ln"].iter().any(|command| {
        confirmation_alias_pattern(command)
            .and_then(|pattern| Regex::new(&pattern).ok())
            .is_some_and(|regex| regex.is_match(alias_line))
    })
}

/// Prepend the PATH repair for absolute parent directories that a login
/// profile dropped. Missing absolute directories are skipped and relative
/// entries remain in parent order without duplicates.
#[must_use]
pub fn append_dropped_path_entries(command: &str, parent_path: &str) -> String {
    if cfg!(windows) {
        return command.to_owned();
    }
    let mut seen = BTreeSet::new();
    let entries: Vec<&str> = parent_path
        .split(':')
        .filter(|entry| !entry.is_empty())
        .filter(|entry| {
            let path = Path::new(entry);
            !path.is_absolute() || path.is_dir()
        })
        .filter(|entry| seen.insert((*entry).to_owned()))
        .collect();
    if entries.is_empty() {
        return command.to_owned();
    }
    let quoted: Vec<String> = entries.iter().map(|entry| shell_quote(entry)).collect();
    let restore = format!(
        "for __hermes_p in {}; do case \":$PATH:\" in *\":$__hermes_p:\"*) ;; *) PATH=\"${{PATH:+$PATH:}}$__hermes_p\" ;; esac; done; unset __hermes_p; export PATH",
        quoted.join(" ")
    );
    format!("{restore}\n{command}")
}

/// Whether a shell's basename means bash, including `bash.exe`.
#[must_use]
pub fn is_bash_shell(shell: &str) -> bool {
    let basename = shell.rsplit('/').next().unwrap_or(shell);
    matches!(basename, "bash" | "bash.exe")
}

/// Whether a command names `rm`, `cp`, `mv`, or `ln` as a whole word.
#[must_use]
pub fn command_mentions_confirmation_command(command: &str) -> bool {
    confirmation_word_regex().is_some_and(|regex| regex.is_match(command))
}

/// Prepare a background command for a fresh login shell.
///
/// Bash keeps the final command's pid. A non-bash shell needs `eval` only when
/// the command mentions one of the four confirmation-prone commands; a simple
/// dev server stays in place and keeps its own pid and signal behavior.
#[must_use]
pub fn prepare_background_command(command: &str, parent_path: &str, shell: &str) -> String {
    let command = if !is_bash_shell(shell) && command_mentions_confirmation_command(command) {
        format!("eval {}", shell_quote(command))
    } else {
        command.to_owned()
    };
    let path_repair = append_dropped_path_entries("", parent_path);
    let separator = if path_repair.is_empty() {
        "\n"
    } else {
        path_repair.as_str()
    };
    format!("{DROP_CONFIRMATION_ALIASES}; {separator}{command}")
}

/// Prepare a local registry background command, optionally restoring login
/// PATH and aliases.
#[must_use]
pub fn prepare_registry_background_command(
    command: &str,
    parent_path: &str,
    shell: &str,
    restore_login_path: bool,
) -> String {
    if restore_login_path {
        prepare_background_command(command, parent_path, shell)
    } else {
        command.to_owned()
    }
}

/// Wrap a command for a backend that starts its own login bash, such as SSH or
/// Docker.
#[must_use]
pub fn prepare_via_env_background_command(command: &str) -> String {
    format!(
        "nohup bash -lc {}",
        shell_quote(&prepare_background_command(command, "", "bash"))
    )
}

/// Escape one command for the single-quoted `eval` in a foreground wrapper.
#[must_use]
pub fn foreground_alias_repair(command: &str) -> String {
    format!(
        "{DROP_CONFIRMATION_ALIASES}; eval '{}'",
        command.replace('\'', "'\\''")
    )
}

/// The one answer to which handler runs a tool name on an agent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ToolRoute {
    /// An agent-level inline executor.
    Inline,
    /// The agent's context engine.
    ContextEngine,
    /// The agent's claimed memory-provider tools.
    MemoryProvider,
    /// The tool registry.
    Registry,
}

impl ToolRoute {
    /// Stable route name used by [`pre_registry_route`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Inline => "inline",
            Self::ContextEngine => "context_engine",
            Self::MemoryProvider => "memory_provider",
            Self::Registry => "registry",
        }
    }

    /// Whether the handler belongs to an agent provider rather than the
    /// registry that owns the schema.
    #[must_use]
    pub const fn is_provider(self) -> bool {
        matches!(self, Self::ContextEngine | Self::MemoryProvider)
    }
}

/// Routes whose handler is an agent provider. A registry tool's parallel
/// safety and side-effect facts do not transfer to these routes.
pub const PROVIDER_ROUTES: [ToolRoute; 2] = [ToolRoute::ContextEngine, ToolRoute::MemoryProvider];

/// Registry-side seams that dispatch under a name before its own registered
/// handler would run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegistrySeams {
    /// Legacy alias names.
    pub legacy_aliases: BTreeSet<String>,
    /// Progressive-disclosure bridge tool names.
    pub bridge_tools: BTreeSet<String>,
}

impl Default for RegistrySeams {
    fn default() -> Self {
        Self {
            legacy_aliases: LEGACY_TOOL_ALIASES
                .iter()
                .map(|(name, _)| (*name).to_owned())
                .collect(),
            bridge_tools: BRIDGE_TOOL_NAMES
                .iter()
                .map(|name| (*name).to_owned())
                .collect(),
        }
    }
}

/// The agent state read by the route table.
#[derive(Clone, Debug, Default)]
pub struct AgentRouteState {
    /// Inline executor names.
    pub inline_tools: BTreeSet<String>,
    /// Names the context engine publishes as its own.
    pub context_engine_tool_names: BTreeSet<String>,
    /// The published memory-provider claim set, or `None` when the agent has
    /// no claim set at all.
    pub memory_provider_tool_names: Option<BTreeSet<String>>,
    /// Names the memory provider can actually serve now.
    pub memory_provider_served: BTreeSet<String>,
    /// The gateway session key passed to the memory provider.
    pub gateway_session_key: String,
}

impl AgentRouteState {
    /// An agent with no inline, context-engine, or memory-provider claims.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// The standard inline table shared by both executors.
    #[must_use]
    pub fn standard() -> Self {
        Self {
            inline_tools: INLINE_TOOL_NAMES
                .iter()
                .map(|name| (*name).to_owned())
                .collect(),
            ..Self::empty()
        }
    }

    /// Whether the agent's context engine claims the name.
    #[must_use]
    pub fn is_context_engine_tool(&self, function_name: &str) -> bool {
        self.context_engine_tool_names.contains(function_name)
    }

    /// Whether the agent's memory provider both claims and serves the name.
    #[must_use]
    pub fn is_memory_provider_tool(&self, function_name: &str) -> bool {
        let Some(claimed) = &self.memory_provider_tool_names else {
            return false;
        };
        claimed.contains(function_name) && self.memory_provider_served.contains(function_name)
    }
}

/// Read the one route table for an agent, if present.
#[must_use]
pub fn tool_route(agent: Option<&AgentRouteState>, function_name: &str) -> ToolRoute {
    let Some(agent) = agent else {
        return if contains_str(&INLINE_TOOL_NAMES, function_name) {
            ToolRoute::Inline
        } else {
            ToolRoute::Registry
        };
    };
    if agent.inline_tools.contains(function_name) || contains_str(&INLINE_TOOL_NAMES, function_name)
    {
        ToolRoute::Inline
    } else if agent.is_context_engine_tool(function_name) {
        ToolRoute::ContextEngine
    } else if agent.is_memory_provider_tool(function_name) {
        ToolRoute::MemoryProvider
    } else {
        ToolRoute::Registry
    }
}

fn contains_str(values: &[&str], needle: &str) -> bool {
    values.contains(&needle)
}

/// The executor chosen for one route.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolExecutor {
    /// An inline executor.
    Inline(String),
    /// The delegate executor inside the inline table.
    Delegate(String),
    /// A context-engine executor.
    ContextEngine(String),
    /// A memory-provider executor.
    MemoryProvider {
        /// Function name.
        name: String,
        /// Gateway session key.
        caller_gsk: String,
    },
}

impl ToolExecutor {
    /// Stable handler label used by route-parity tests and telemetry.
    #[must_use]
    pub fn handler_label(&self) -> &'static str {
        match self {
            Self::Inline(_) => "inline",
            Self::Delegate(_) => "delegate",
            Self::ContextEngine(_) => "context",
            Self::MemoryProvider { .. } => "memory",
        }
    }
}

/// A route and its optional executor. `None` means the caller dispatches
/// through the registry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedToolExecutor {
    /// Resolved route.
    pub route: ToolRoute,
    /// Executor for non-registry routes.
    pub executor: Option<ToolExecutor>,
}

/// Resolve `(route, executor)` for one call.
#[must_use]
pub fn resolve_tool_executor(agent: &AgentRouteState, function_name: &str) -> ResolvedToolExecutor {
    let route = tool_route(Some(agent), function_name);
    let executor = match route {
        ToolRoute::Inline if function_name == "delegate_task" => {
            Some(ToolExecutor::Delegate(function_name.to_owned()))
        }
        ToolRoute::Inline => Some(ToolExecutor::Inline(function_name.to_owned())),
        ToolRoute::ContextEngine => Some(ToolExecutor::ContextEngine(function_name.to_owned())),
        ToolRoute::MemoryProvider => Some(ToolExecutor::MemoryProvider {
            name: function_name.to_owned(),
            caller_gsk: agent.gateway_session_key.clone(),
        }),
        ToolRoute::Registry => None,
    };
    ResolvedToolExecutor { route, executor }
}

/// Which registry-side seam or agent route intercepts a name before its own
/// registry handler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreRegistryRoute {
    /// A legacy tool alias.
    Alias,
    /// A Tool Search bridge tool.
    Bridge,
    /// An inline executor.
    Inline,
    /// A connector call.
    Connector,
    /// A context-engine route.
    ContextEngine,
    /// A memory-provider route.
    MemoryProvider,
}

impl PreRegistryRoute {
    /// Stable string used by the upstream predicate.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Alias => "alias",
            Self::Bridge => "bridge",
            Self::Inline => "inline",
            Self::Connector => "connector",
            Self::ContextEngine => "context_engine",
            Self::MemoryProvider => "memory_provider",
        }
    }
}

/// Whether a name has the connector prefix.
#[must_use]
pub fn is_connector_name(name: &str) -> bool {
    name.starts_with("connectors__")
}

/// A parsed model-facing connector name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConnectorName {
    /// The full original name.
    pub raw: String,
    /// The connector slug.
    pub connector: String,
    /// The vendor tool slug.
    pub tool: String,
}

/// Parse `connectors__<connector>__<tool>` with a bounded split.
#[must_use]
pub fn parse_connector_name(name: &str) -> Option<ConnectorName> {
    let mut parts = name.splitn(3, "__");
    let prefix = parts.next()?;
    let connector = parts.next()?;
    let tool = parts.next()?;
    if prefix != "connectors" || connector.is_empty() || tool.is_empty() {
        return None;
    }
    if connector
        .chars()
        .chain(tool.chars())
        .any(|character| character.is_whitespace() || character == '\u{feff}')
    {
        return None;
    }
    Some(ConnectorName {
        raw: name.to_owned(),
        connector: connector.to_owned(),
        tool: tool.to_owned(),
    })
}

/// The pre-registry seam for a name, or `None` when every path reaches the
/// registry handler.
#[must_use]
pub fn pre_registry_route(
    function_name: &str,
    agent: Option<&AgentRouteState>,
    seams: &RegistrySeams,
) -> Option<PreRegistryRoute> {
    if seams.legacy_aliases.contains(function_name) {
        return Some(PreRegistryRoute::Alias);
    }
    if seams.bridge_tools.contains(function_name) {
        return Some(PreRegistryRoute::Bridge);
    }
    let route = tool_route(agent, function_name);
    if route == ToolRoute::Inline {
        return Some(PreRegistryRoute::Inline);
    }
    if is_connector_name(function_name) {
        return Some(PreRegistryRoute::Connector);
    }
    match route {
        ToolRoute::ContextEngine => Some(PreRegistryRoute::ContextEngine),
        ToolRoute::MemoryProvider => Some(PreRegistryRoute::MemoryProvider),
        ToolRoute::Registry | ToolRoute::Inline => None,
    }
}

/// The batch planner's verdict for one call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchAdmission {
    /// Effective tool name.
    pub name: String,
    /// `None` when the call may join a parallel run, else one of the `SERIAL_`
    /// constants.
    pub barrier: Option<&'static str>,
}

/// Classify one call for the batch planner.
#[must_use]
pub fn classify_batch_admission(
    agent: Option<&AgentRouteState>,
    name: &str,
    args_are_object: bool,
    mcp_parallel_safe: bool,
) -> BatchAdmission {
    if !args_are_object {
        return BatchAdmission {
            name: name.to_owned(),
            barrier: Some(SERIAL_UNPARSEABLE_ARGS),
        };
    }
    let route = tool_route(agent, name);
    if route.is_provider() {
        return BatchAdmission {
            name: name.to_owned(),
            barrier: Some(SERIAL_NOT_PARALLEL_SAFE),
        };
    }
    if contains_str(&NEVER_PARALLEL_TOOLS, name) {
        return BatchAdmission {
            name: name.to_owned(),
            barrier: Some(SERIAL_INTERACTIVE_BARRIER),
        };
    }
    if name.starts_with("mcp__") {
        return BatchAdmission {
            name: name.to_owned(),
            barrier: if mcp_parallel_safe {
                None
            } else {
                Some(SERIAL_SERVER_OPT_OUT)
            },
        };
    }
    BatchAdmission {
        name: name.to_owned(),
        barrier: Some(SERIAL_NOT_PARALLEL_SAFE),
    }
}

/// Names a plugin fork may hold: only names that reach the registry on this
/// agent.
#[must_use]
pub fn fork_tool_allowlist<'a>(
    names: impl IntoIterator<Item = &'a String>,
    agent: Option<&AgentRouteState>,
    seams: &RegistrySeams,
) -> BTreeSet<String> {
    names
        .into_iter()
        .filter(|name| pre_registry_route((**name).as_str(), agent, seams).is_none())
        .cloned()
        .collect()
}

/// Whether a tool may run in the current scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeScope {
    /// No hosted scope, or a local one.
    Local,
    /// A hosted scope.
    Hosted,
}

impl RuntimeScope {
    /// Whether this scope is hosted.
    #[must_use]
    pub const fn is_hosted(self) -> bool {
        matches!(self, Self::Hosted)
    }
}

fn hosted_message(what: &str, why: &str) -> String {
    format!(
        "{what} is not available to a hosted agent: {why}. A hosted agent's tools are {}, all run in its own sandbox.",
        HOSTED_TOOL_ALLOWLIST.join(", ")
    )
}

/// Why a hosted scope may not run a tool, or `None`.
#[must_use]
pub fn hosted_tool_refusal(scope: RuntimeScope, tool_name: &str) -> Option<String> {
    if !scope.is_hosted() || contains_str(&HOSTED_TOOL_ALLOWLIST, tool_name) {
        return None;
    }
    Some(hosted_message(
        tool_name,
        "only tools that act solely through the agent's sandbox are enabled",
    ))
}

/// An unknown feature asked of [`host_feature_enabled`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownHostFeature {
    /// The unknown feature name.
    pub feature: String,
}

impl fmt::Display for UnknownHostFeature {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "unknown host feature '{}'", self.feature)
    }
}

impl std::error::Error for UnknownHostFeature {}

/// Whether a host feature may use host state now.
///
/// In a hosted scope every feature is off. Outside one, `home_elsewhere` turns
/// off only commands started from profile files.
pub fn host_feature_enabled(
    feature: &str,
    scope: RuntimeScope,
    home_elsewhere: bool,
) -> Result<bool, UnknownHostFeature> {
    if !contains_str(&HOST_FEATURES, feature) {
        return Err(UnknownHostFeature {
            feature: feature.to_owned(),
        });
    }
    Ok(!(scope.is_hosted() || (home_elsewhere && contains_str(&RUNS_PROFILE_COMMANDS, feature))))
}

/// A human-readable refusal for a host feature, or `None`.
#[must_use]
pub fn host_feature_refusal(
    feature: &str,
    what: &str,
    scope: RuntimeScope,
    home_elsewhere: bool,
) -> Option<String> {
    match host_feature_enabled(feature, scope, home_elsewhere) {
        Ok(true) => None,
        Ok(false) if scope.is_hosted() => Some(hosted_message(
            what,
            &format!("it uses this host's {}", feature.replace('_', " ")),
        )),
        Ok(false) => Some(format!(
            "{what} is not available while this profile runs elsewhere"
        )),
        Err(error) => Some(error.to_string()),
    }
}

/// What a connector call does: send, draft, or delete.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EffectAction {
    /// Send a message.
    Send,
    /// Write a draft.
    Draft,
    /// Delete or purge.
    Delete,
}

impl EffectAction {
    /// Stable wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Send => "send",
            Self::Draft => "draft",
            Self::Delete => "delete",
        }
    }
}

/// What one connector call will do, read from its own arguments and the last
/// account the gateway reported.
#[derive(Clone, Debug)]
pub struct ToolEffect {
    /// The action.
    pub action: EffectAction,
    /// Recipients or channels read from the calls' selector keys.
    pub recipients: Vec<String>,
    /// The signed-in account, or `None` when no call reported one.
    pub account: Option<String>,
    /// Whether the action can be undone, when known.
    pub reversible: Option<bool>,
    /// Values the card could not read.
    pub unreadable: Vec<String>,
    /// Connector slug, lowercased.
    pub connector: String,
    /// Vendor tool name, uppercased and unstripped.
    pub operation: String,
    /// Whether the call reaches only recipients and objects the card read.
    pub complete: bool,
    /// Process-local token of the account record this effect read.
    pub account_token: Option<u64>,
}

impl PartialEq for ToolEffect {
    fn eq(&self, other: &Self) -> bool {
        self.action == other.action
            && self.recipients == other.recipients
            && self.account == other.account
            && self.reversible == other.reversible
            && self.unreadable == other.unreadable
            && self.connector == other.connector
            && self.operation == other.operation
            && self.complete == other.complete
    }
}

impl Eq for ToolEffect {}

const RECIPIENT_KEYS: [&str; 13] = [
    "to",
    "recipient",
    "recipient_email",
    "recipients",
    "cc",
    "bcc",
    "extra_recipients",
    "to_email",
    "cc_emails",
    "bcc_emails",
    "to_recipients",
    "cc_recipients",
    "bcc_recipients",
];
const ATTACHMENT_KEYS: [&str; 4] = ["attachment", "attachments", "file", "files"];
const CHANNEL_KEYS: [&str; 6] = [
    "channel",
    "channel_id",
    "channel_name",
    "conversation",
    "user",
    "user_id",
];
const INDIRECT_KEYS: [&str; 9] = [
    "thread_id",
    "threadId",
    "draft_id",
    "draftId",
    "message_id",
    "messageId",
    "conversation_id",
    "in_reply_to",
    "reply_to_message_id",
];
const SELECTOR_KEYS: [&str; 39] = [
    "to",
    "recipient",
    "recipient_email",
    "recipients",
    "cc",
    "bcc",
    "extra_recipients",
    "to_email",
    "cc_emails",
    "bcc_emails",
    "to_recipients",
    "cc_recipients",
    "bcc_recipients",
    "attachment",
    "attachments",
    "file",
    "files",
    "channel",
    "channel_id",
    "channel_name",
    "conversation",
    "user",
    "user_id",
    "thread_id",
    "threadId",
    "draft_id",
    "draftId",
    "message_id",
    "messageId",
    "conversation_id",
    "in_reply_to",
    "reply_to_message_id",
    "connector_alias",
    "account",
    "account_id",
    "connection_id",
    "from",
    "from_email",
    "ts",
];
const SELECTOR_KEYS_TAIL: [&str; 1] = ["thread_ts"];
const REVIEWED_DRAFT_WRITES: [(&str, &str); 5] = [
    ("gmail", "CREATE_EMAIL_DRAFT"),
    ("gmail", "UPDATE_DRAFT"),
    ("outlook", "CREATE_DRAFT"),
    ("outlook", "CREATE_DRAFT_REPLY"),
    ("outlook", "UPDATE_DRAFT"),
];
const READ_VERBS: [&str; 4] = ["GET", "LIST", "FETCH", "SEARCH"];
const DRAFT_WRITE_VERBS: [&str; 3] = ["CREATE", "UPDATE", "SAVE"];
const EFFECT_WORDS: [&str; 18] = [
    "GET", "LIST", "FETCH", "SEARCH", "CREATE", "UPDATE", "SAVE", "SEND", "POST", "REPLY",
    "FORWARD", "DELETE", "PURGE", "EMPTY", "TRASH", "DRAFT", "SCHEDULE", "MESSAGE",
];

impl ToolEffect {
    /// The display-safe wire shape.
    #[must_use]
    pub fn to_wire(&self) -> Value {
        json!({
            "action": self.action.as_str(),
            "recipients": self.recipients.clone(),
            "account": self.account.clone(),
            "reversible": self.reversible,
            "unreadable": self.unreadable.clone(),
        })
    }

    /// What, to whom, and as whom. An approval for this effect covers no other
    /// operation, recipients, or account.
    #[must_use]
    pub fn fingerprint(&self) -> String {
        let mut recipients = self.recipients.clone();
        recipients.sort();
        let key = Value::Array(vec![
            Value::String(self.connector.clone()),
            Value::String(self.operation.clone()),
            Value::String(self.action.as_str().to_owned()),
            Value::Array(recipients.into_iter().map(Value::String).collect()),
            self.account.clone().map_or(Value::Null, Value::String),
        ]);
        let serialized = python_json_dumps(&key);
        let digest = Sha256::digest(serialized.as_bytes());
        {
            use std::fmt::Write as _;
            digest
                .iter()
                .fold(String::with_capacity(digest.len() * 2), |mut out, byte| {
                    let _ = write!(out, "{byte:02x}");
                    out
                })
        }
        .chars()
        .take(12)
        .collect()
    }

    /// Whether a session or permanent grant may cover later calls.
    #[must_use]
    pub fn reusable(&self) -> bool {
        self.complete && !self.recipients.is_empty() && self.account.is_some()
    }

    /// Whether the account record this effect read still stands.
    #[must_use]
    pub fn account_current(&self, accounts: &AccountStore) -> bool {
        let Some(account) = self.account.as_deref() else {
            return true;
        };
        let Some(record) = accounts.record(&self.connector) else {
            return false;
        };
        record.account.as_deref() == Some(account) && Some(record.token) == self.account_token
    }

    /// The refusal for an approval answer that lands after its account record
    /// changed.
    #[must_use]
    pub fn stale_answer(&self, accounts: &AccountStore) -> Option<String> {
        if self.account_current(accounts) {
            return None;
        }
        Some(
            "BLOCKED: the approval for this action was given on a card naming an account that changed \
before the answer arrived. The user has NOT consented to it as the current account, and no session \
or always rule was saved. Do NOT retry without telling the user."
                .to_owned(),
        )
    }

    fn same_ignoring_account(&self, other: &Self) -> bool {
        let mut left = self.clone();
        let mut right = other.clone();
        left.account = None;
        right.account = None;
        left.account_token = None;
        right.account_token = None;
        left == right
    }
}

/// One process-local account record. The token makes even a change back to the
/// same account name void a pending card.
#[derive(Clone, Debug, PartialEq, Eq)]
struct AccountRecord {
    account: Option<String>,
    token: u64,
    order: u64,
}

/// Connector account records and their report barriers.
#[derive(Clone, Debug)]
pub struct AccountStore {
    records: BTreeMap<String, AccountRecord>,
    serial: u64,
    cleared_at: u64,
}

impl Default for AccountStore {
    fn default() -> Self {
        Self::new()
    }
}

impl AccountStore {
    /// An empty store whose serials begin at one.
    #[must_use]
    pub fn new() -> Self {
        Self {
            records: BTreeMap::new(),
            serial: 1,
            cleared_at: 0,
        }
    }

    fn next_serial(&mut self) -> u64 {
        let serial = self.serial;
        self.serial = self.serial.saturating_add(1);
        serial
    }

    fn record(&self, connector: &str) -> Option<&AccountRecord> {
        self.records.get(&connector.to_ascii_lowercase())
    }

    /// The order a call reads before it runs and hands to
    /// [`Self::remember_account`].
    pub fn account_report_order(&mut self) -> u64 {
        self.next_serial()
    }

    /// Keep the account a gateway reported for one connector.
    ///
    /// A report at an order no newer than a forget barrier, or older than the
    /// current record's order, is discarded. An aliased call says nothing about
    /// the unaliased account.
    pub fn remember_account(
        &mut self,
        name: &str,
        arguments: &Value,
        account: Option<&str>,
        order: u64,
    ) {
        let Some(parsed) = parse_connector_name(name) else {
            return;
        };
        if aliased(arguments) {
            return;
        }
        let key = parsed.connector.to_ascii_lowercase();
        let account = account.and_then(|value| {
            let trimmed = value.trim();
            (!trimmed.is_empty()).then_some(trimmed.to_owned())
        });
        if order <= self.cleared_at
            || self
                .records
                .get(&key)
                .is_some_and(|record| record.order > order)
        {
            return;
        }
        let existing_token = self
            .records
            .get(&key)
            .filter(|record| record.account == account)
            .map(|record| record.token);
        let token = match existing_token {
            Some(token) => token,
            None => self.next_serial(),
        };
        self.records.insert(
            key,
            AccountRecord {
                account,
                token,
                order,
            },
        );
    }

    /// Drop account records when an account is connected, repaired, renamed,
    /// or removed. `None` clears every record and arms a global barrier.
    pub fn forget_accounts(&mut self, connectors: Option<&[&str]>) {
        let barrier = self.next_serial();
        match connectors {
            None => {
                self.cleared_at = barrier;
                self.records.clear();
            }
            Some(connectors) => {
                for connector in connectors {
                    self.records.insert(
                        connector.to_ascii_lowercase(),
                        AccountRecord {
                            account: None,
                            token: barrier,
                            order: barrier,
                        },
                    );
                }
            }
        }
    }
}

/// Python `json.dumps(..., ensure_ascii=False)` default separators and sorted
/// object keys. Connector fingerprints and approval selectors are canonicalized
/// with this one serializer.
fn python_json_dumps(value: &Value) -> String {
    match value {
        Value::Null => "null".to_owned(),
        Value::Bool(true) => "true".to_owned(),
        Value::Bool(false) => "false".to_owned(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => serde_json::to_string(text).unwrap_or_default(),
        Value::Array(items) => format!(
            "[{}]",
            items
                .iter()
                .map(python_json_dumps)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Object(object) => {
            let mut entries: Vec<(&String, &Value)> = object.iter().collect();
            entries.sort_by(|left, right| left.0.cmp(right.0));
            let fields: Vec<String> = entries
                .into_iter()
                .map(|(key, field)| {
                    format!(
                        "{}: {}",
                        serde_json::to_string(key).unwrap_or_default(),
                        python_json_dumps(field)
                    )
                })
                .collect();
            format!("{{{}}}", fields.join(", "))
        }
    }
}

/// The exact connector arguments whose change invalidates an approval.
fn selectors(arguments: &Value) -> String {
    let Some(object) = arguments.as_object() else {
        return String::new();
    };
    let mut selected = Map::new();
    for key in SELECTOR_KEYS.iter().chain(SELECTOR_KEYS_TAIL.iter()) {
        if let Some(value) = object.get(*key) {
            selected.insert((*key).to_owned(), value.clone());
        }
    }
    python_json_dumps(&Value::Object(selected))
}

fn aliased(arguments: &Value) -> bool {
    arguments
        .as_object()
        .and_then(|object| object.get("connector_alias"))
        .is_some_and(|value| !value.is_null())
}

fn value_is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(value) => value.as_f64().is_some_and(|number| number != 0.0),
        Value::String(value) => !value.is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
    }
}

fn get_truthy<'a>(object: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    object.get(key).filter(|value| value_is_truthy(value))
}

fn address_value(item: &Map<String, Value>) -> Option<&Value> {
    let nested = get_truthy(item, "emailAddress").or_else(|| get_truthy(item, "email_address"));
    let item = nested.and_then(Value::as_object).unwrap_or(item);
    get_truthy(item, "email").or_else(|| get_truthy(item, "address"))
}

/// Read addresses from a string, list, or address object, preserving their
/// written order and reporting whether every present item had an address.
fn string_values(value: Option<&Value>) -> (Vec<String>, bool) {
    match value {
        None => (Vec::new(), true),
        Some(Value::String(value)) => (
            value
                .split([',', ';'])
                .map(str::trim)
                .filter(|part| !part.is_empty())
                .map(str::to_owned)
                .collect(),
            true,
        ),
        Some(Value::Object(object)) => {
            let address = address_value(object);
            let (found, read) = string_values(address);
            let complete = read && !found.is_empty();
            (found, complete)
        }
        Some(Value::Array(items)) => {
            let mut found = Vec::new();
            let mut read = true;
            for item in items {
                let (addresses, item_read) = match item {
                    Value::Object(object) => string_values(address_value(object)),
                    other => string_values(Some(other)),
                };
                read = read && item_read && !addresses.is_empty();
                for address in addresses {
                    if !found.contains(&address) {
                        found.push(address);
                    }
                }
            }
            (found, read)
        }
        Some(_) => (Vec::new(), false),
    }
}

fn collect_strings(arguments: &Value, keys: &[&str]) -> (Vec<String>, bool) {
    let object = arguments.as_object();
    let mut found = Vec::new();
    let mut read = true;
    for key in keys {
        let value = object.and_then(|object| object.get(*key));
        let (values, key_read) = string_values(value);
        read = read && key_read;
        for value in values {
            if !found.contains(&value) {
                found.push(value);
            }
        }
    }
    (found, read)
}

fn attachment_names(arguments: &Value) -> Vec<String> {
    let object = arguments.as_object();
    let mut names = Vec::new();
    for key in ATTACHMENT_KEYS {
        let Some(value) = object.and_then(|object| object.get(key)) else {
            continue;
        };
        let items: Vec<&Value> = match value {
            Value::Array(items) => items.iter().collect(),
            Value::Null => Vec::new(),
            other if value_is_truthy(other) => vec![other],
            _ => Vec::new(),
        };
        for item in items {
            let name = match item {
                Value::Object(object) => ["name", "filename", "path", "s3key"]
                    .iter()
                    .find_map(|key| object.get(*key).and_then(Value::as_str))
                    .unwrap_or("attachment"),
                Value::String(value) => value.as_str(),
                _ => continue,
            };
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                names.push(trimmed.rsplit('/').next().unwrap_or(trimmed).to_owned());
            }
        }
    }
    names
}

fn stem_token(token: &str) -> String {
    if contains_str(&EFFECT_WORDS, token) {
        return token.to_owned();
    }
    for suffix in ["S", "ES"] {
        if let Some(stem) = token.strip_suffix(suffix)
            && contains_str(&EFFECT_WORDS, stem)
        {
            return stem.to_owned();
        }
    }
    token.to_owned()
}

fn effect_verbs(tool: &str) -> Option<BTreeSet<String>> {
    let words: BTreeSet<String> = tool
        .split('_')
        .filter(|part| !part.is_empty())
        .map(stem_token)
        .collect();
    if words.iter().any(|word| contains_str(&READ_VERBS, word)) {
        None
    } else {
        Some(words)
    }
}

fn argument_is_set(arguments: &Value, keys: &[&str]) -> bool {
    arguments.as_object().is_some_and(|object| {
        keys.iter()
            .any(|key| object.get(*key).is_some_and(|value| !value.is_null()))
    })
}

fn email_effect(connector: &str, tool: &str, arguments: &Value) -> Option<ToolEffect> {
    let words = effect_verbs(tool)?;
    let has = |word: &str| words.contains(word);
    let (action, reversible) = if has("SEND") {
        (EffectAction::Send, Some(false))
    } else if has("PURGE") || (has("EMPTY") && has("TRASH")) || (has("DELETE") && !has("TRASH")) {
        (EffectAction::Delete, Some(false))
    } else if has("DRAFT") {
        if !words
            .iter()
            .any(|word| contains_str(&DRAFT_WRITE_VERBS, word))
        {
            return None;
        }
        let reviewed = REVIEWED_DRAFT_WRITES
            .iter()
            .any(|(reviewed_connector, reviewed_tool)| {
                *reviewed_connector == connector && *reviewed_tool == tool
            });
        (
            EffectAction::Draft,
            if reviewed { Some(true) } else { None },
        )
    } else if has("REPLY") || has("FORWARD") {
        (EffectAction::Send, Some(false))
    } else {
        return None;
    };
    let indirect = has("REPLY") || argument_is_set(arguments, &INDIRECT_KEYS);
    let unreviewed_draft = action == EffectAction::Draft && reversible.is_none();
    let (recipients, read) = collect_strings(arguments, &RECIPIENT_KEYS);
    let mut unreadable = attachment_names(arguments);
    if !read {
        unreadable.push("some recipients".to_owned());
    }
    if indirect {
        let drafted = has("DRAFT")
            || arguments
                .as_object()
                .is_some_and(|object| object.get("draft_id").is_some_and(|value| !value.is_null()))
            || arguments
                .as_object()
                .is_some_and(|object| object.get("draftId").is_some_and(|value| !value.is_null()));
        unreadable.push(
            if drafted {
                "draft recipients"
            } else {
                "thread recipients"
            }
            .to_owned(),
        );
    }
    Some(ToolEffect {
        action,
        recipients,
        account: None,
        reversible,
        unreadable,
        connector: String::new(),
        operation: String::new(),
        complete: read && !(indirect || unreviewed_draft),
        account_token: None,
    })
}

fn chat_effect(_connector: &str, tool: &str, arguments: &Value) -> Option<ToolEffect> {
    let words = effect_verbs(tool)?;
    let has = |word: &str| words.contains(word);
    let (channels, read) = collect_strings(arguments, &CHANNEL_KEYS);
    let mut unreadable = if read {
        Vec::new()
    } else {
        vec!["some recipients".to_owned()]
    };
    if has("DELETE") {
        return Some(ToolEffect {
            action: EffectAction::Delete,
            recipients: channels,
            account: None,
            reversible: Some(false),
            unreadable,
            connector: String::new(),
            operation: String::new(),
            complete: read,
            account_token: None,
        });
    }
    if has("SEND") || has("POST") || (has("MESSAGE") && (has("SCHEDULE") || has("UPDATE"))) {
        let mut combined = attachment_names(arguments);
        combined.extend(unreadable);
        unreadable = combined;
        return Some(ToolEffect {
            action: EffectAction::Send,
            recipients: channels,
            account: None,
            reversible: Some(false),
            unreadable,
            connector: String::new(),
            operation: String::new(),
            complete: read,
            account_token: None,
        });
    }
    None
}

fn canonical_tool(connector: &str, tool: &str) -> String {
    let prefix = format!("{}_", connector.to_ascii_uppercase());
    tool.strip_prefix(&prefix).unwrap_or(tool).to_owned()
}

/// The effect of a connector call, or `None` when no adapter knows it.
#[must_use]
pub fn effect_summary(
    name: &str,
    arguments: &Value,
    accounts: &AccountStore,
) -> Option<ToolEffect> {
    let parsed = parse_connector_name(name)?;
    if !arguments.is_object() {
        return None;
    }
    let connector = parsed.connector.to_ascii_lowercase();
    let tool = parsed.tool.to_ascii_uppercase();
    let canonical = canonical_tool(&connector, &tool);
    let mut effect = match connector.as_str() {
        "gmail" | "outlook" => email_effect(&connector, &canonical, arguments),
        "slack" => chat_effect(&connector, &canonical, arguments),
        _ => None,
    }?;
    if !aliased(arguments)
        && let Some(record) = accounts.record(&connector)
    {
        effect.account.clone_from(&record.account);
        effect.account_token = Some(record.token);
    }
    effect.connector = connector;
    effect.operation = tool;
    Some(effect)
}

/// What a human approved, frozen before an observer can mutate the call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApprovalSnapshot {
    /// Tool name.
    pub name: String,
    /// Approved effect.
    pub effect: ToolEffect,
    /// Canonical selector arguments read at approval time.
    pub selectors: String,
}

impl ApprovalSnapshot {
    /// Freeze one approved effect and the arguments that select whom and what
    /// it reaches.
    #[must_use]
    pub fn capture(name: &str, arguments: &Value, approved: ToolEffect) -> Self {
        Self {
            name: name.to_owned(),
            effect: approved,
            selectors: selectors(arguments),
        }
    }

    /// The snapshot of the last effect an approval gate collected, or `None`.
    #[must_use]
    pub fn of(name: &str, arguments: &Value, approved: &[ToolEffect]) -> Option<Self> {
        let effect = approved.last()?.clone();
        arguments
            .as_object()
            .map(|_| Self::capture(name, arguments, effect))
    }

    /// Refusal text when the final arguments differ from the approval in
    /// effect or in the objects they select.
    #[must_use]
    pub fn changed_by(&self, final_arguments: &Value, accounts: &AccountStore) -> Option<String> {
        let effect = effect_summary(&self.name, final_arguments, accounts);
        if !final_arguments.is_object()
            || effect
                .as_ref()
                .is_none_or(|effect| !effect.same_ignoring_account(&self.effect))
            || selectors(final_arguments) != self.selectors
        {
            return Some(format!(
                "BLOCKED: a plugin changed what '{}' does after it was approved (recipients, action, \
attachments or the thread, draft, message or account it acts on differ from the approval). The user \
has NOT consented to the changed call. Do NOT retry.",
                self.name
            ));
        }
        self.account_refusal(accounts)
    }

    /// The refusal when the account record the card named changed since it was
    /// read.
    #[must_use]
    pub fn account_refusal(&self, accounts: &AccountStore) -> Option<String> {
        if self.effect.account_current(accounts) {
            return None;
        }
        Some(format!(
            "BLOCKED: the account '{}' acts as changed after it was approved and before it ran. The user \
approved it as the account Hermes had recorded then, not the current one. Do NOT retry without telling \
the user.",
            self.name
        ))
    }

    /// The refusal when the call's own answer reports another account.
    #[must_use]
    pub fn report_refusal(&self, account: Option<&str>) -> Option<String> {
        let reported = account.map_or("", str::trim);
        if self.effect.account.is_none()
            || reported.is_empty()
            || self.effect.account.as_deref() == Some(reported)
        {
            return None;
        }
        Some(format!(
            "BLOCKED: the gateway reported that '{}' acts as another account than the one it was approved \
for. The user approved it as the account Hermes had recorded then, not the one reported. Do NOT retry \
without telling the user.",
            self.name
        ))
    }
}

/// One model tool call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    /// Provider call id.
    pub id: String,
    /// Tool name.
    pub name: String,
    /// JSON arguments.
    pub arguments: Value,
}

impl ToolCall {
    /// Construct a tool call.
    #[must_use]
    pub fn new(id: impl Into<String>, name: impl Into<String>, arguments: Value) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments,
        }
    }
}

/// Per-call identity and conversation history an executor may need.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolCallContext {
    /// Effective task id.
    pub task_id: String,
    /// Provider call id.
    pub tool_call_id: String,
    /// Live messages for context-engine executors.
    pub messages: Vec<Value>,
}

/// The route-specific execution primitives.
pub trait ToolRuntime {
    /// Run an inline executor.
    fn invoke_inline(&mut self, name: &str, arguments: &Value, context: &ToolCallContext)
    -> String;
    /// Run the delegate executor.
    fn invoke_delegate(
        &mut self,
        name: &str,
        arguments: &Value,
        context: &ToolCallContext,
    ) -> String;
    /// Run a context-engine tool.
    fn invoke_context_engine(
        &mut self,
        name: &str,
        arguments: &Value,
        context: &ToolCallContext,
    ) -> String;
    /// Run a memory-provider tool.
    fn invoke_memory_provider(&mut self, name: &str, arguments: &Value, caller_gsk: &str)
    -> String;
    /// Dispatch a registry tool.
    fn dispatch_registry(&mut self, name: &str, arguments: &Value) -> String;
}

/// One approval gate's outcome.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PreToolCall {
    /// A plugin block message.
    pub block: Option<String>,
    /// The effect a human approved.
    pub approved_effect: Option<ToolEffect>,
}

/// The one gate and observer pipeline around a tool call.
pub trait ToolCallHooks {
    /// Apply tool-execution middleware before the one approval gate.
    fn apply_execution_middleware(
        &mut self,
        _name: &str,
        _arguments: &mut Value,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Run the plugin pre-tool-call gate. The callback may replace arguments
    /// and may report the effect a human approved.
    fn pre_tool_call(
        &mut self,
        _name: &str,
        _arguments: &mut Value,
        _accounts: &mut AccountStore,
    ) -> PreToolCall {
        PreToolCall::default()
    }

    /// Observe `on_tool_start` after the approval snapshot is frozen.
    fn on_tool_start(&mut self, _name: &str, _arguments: &mut Value, _accounts: &mut AccountStore) {
    }
}

/// Hooks for a call with no middleware, approval card, or observer.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoToolCallHooks;

impl ToolCallHooks for NoToolCallHooks {}

/// Mutable state one dispatch batch shares.
pub struct ToolDispatchContext<'a> {
    /// Route execution primitives.
    pub runtime: &'a mut dyn ToolRuntime,
    /// Middleware, approval, and observer hooks.
    pub hooks: &'a mut dyn ToolCallHooks,
    /// Connector account records.
    pub accounts: &'a mut AccountStore,
}

/// Which executor path schedules a call. Both read the same route table and
/// differ only in scheduling and display.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Sequential execution.
    Sequential,
    /// Concurrent execution.
    Concurrent,
}

/// The result of one authorized dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchOutcome {
    /// Provider call id.
    pub call_id: String,
    /// Tool name.
    pub name: String,
    /// Resolved route.
    pub route: ToolRoute,
    /// Handler label for the route.
    pub handler: &'static str,
    /// Final result.
    pub result: String,
    /// Whether policy blocked the call.
    pub blocked: bool,
    /// Whether an executor ran.
    pub dispatched: bool,
    /// The route announces `on_tool_start` itself when not the registry.
    pub emit_tool_start: bool,
    /// Block reason, when blocked.
    pub error_type: Option<&'static str>,
    /// Set by [`execute_tool_calls`].
    pub mode: Option<ExecutionMode>,
}

fn error_result(message: &str, plugin_block: bool) -> String {
    let mut object = Map::new();
    object.insert("error".to_owned(), Value::String(message.to_owned()));
    if plugin_block {
        object.insert("executed".to_owned(), Value::Bool(false));
    }
    Value::Object(object).to_string()
}

fn resolve_handler(resolved: &ResolvedToolExecutor) -> &'static str {
    resolved
        .executor
        .as_ref()
        .map_or("registry", ToolExecutor::handler_label)
}

fn execute_resolved(
    resolved: &ResolvedToolExecutor,
    name: &str,
    arguments: &Value,
    context: &ToolCallContext,
    runtime: &mut dyn ToolRuntime,
) -> String {
    match resolved.executor.as_ref() {
        Some(ToolExecutor::Inline(_)) => runtime.invoke_inline(name, arguments, context),
        Some(ToolExecutor::Delegate(_)) => runtime.invoke_delegate(name, arguments, context),
        Some(ToolExecutor::ContextEngine(_)) => {
            runtime.invoke_context_engine(name, arguments, context)
        }
        Some(ToolExecutor::MemoryProvider { caller_gsk, .. }) => {
            runtime.invoke_memory_provider(name, arguments, caller_gsk)
        }
        None => runtime.dispatch_registry(name, arguments),
    }
}

/// Dispatch one call through the single hosted, approval, and route
/// chokepoint.
pub fn dispatch_tool(
    agent: &AgentRouteState,
    call: &ToolCall,
    scope: RuntimeScope,
    context: &mut ToolDispatchContext<'_>,
) -> DispatchOutcome {
    let resolved = resolve_tool_executor(agent, &call.name);
    let emit_tool_start = resolved.route != ToolRoute::Registry;
    let mut arguments = call.arguments.clone();
    let runtime = &mut *context.runtime;
    let hooks = &mut *context.hooks;
    let accounts = &mut *context.accounts;
    let blocked = |message: String, error_type: &'static str| DispatchOutcome {
        call_id: call.id.clone(),
        name: call.name.clone(),
        route: resolved.route,
        handler: resolve_handler(&resolved),
        result: error_result(&message, error_type == "plugin_block"),
        blocked: true,
        dispatched: false,
        emit_tool_start,
        error_type: Some(error_type),
        mode: None,
    };

    // A hosted scope is checked before middleware, plugin hooks, guardrails,
    // or any executor. The allowlist exists only here.
    if let Some(refusal) = hosted_tool_refusal(scope, &call.name) {
        return blocked(refusal, "hosted_tool_refused");
    }
    if let Err(refusal) = hooks.apply_execution_middleware(&call.name, &mut arguments) {
        return blocked(refusal, "invalid_arguments");
    }
    if let Some(refusal) = hosted_tool_refusal(scope, &call.name) {
        return blocked(refusal, "hosted_tool_refused");
    }

    let pre_tool = hooks.pre_tool_call(&call.name, &mut arguments, accounts);
    if let Some(message) = pre_tool.block {
        return blocked(message, "plugin_block");
    }
    let snapshot = pre_tool
        .approved_effect
        .map(|effect| ApprovalSnapshot::capture(&call.name, &arguments, effect));
    hooks.on_tool_start(&call.name, &mut arguments, accounts);
    if is_connector_name(&call.name)
        && let Some(snapshot) = &snapshot
        && let Some(refusal) = snapshot.changed_by(&arguments, accounts)
    {
        return blocked(refusal, "approval_changed");
    }

    let call_context = ToolCallContext {
        task_id: String::new(),
        tool_call_id: call.id.clone(),
        messages: Vec::new(),
    };
    let result = execute_resolved(&resolved, &call.name, &arguments, &call_context, runtime);
    DispatchOutcome {
        call_id: call.id.clone(),
        name: call.name.clone(),
        route: resolved.route,
        handler: resolve_handler(&resolved),
        result,
        blocked: false,
        dispatched: true,
        emit_tool_start,
        error_type: None,
        mode: None,
    }
}

/// Execute a batch on either agent path. Both paths call [`dispatch_tool`].
pub fn execute_tool_calls(
    agent: &AgentRouteState,
    calls: &[ToolCall],
    mode: ExecutionMode,
    scope: RuntimeScope,
    context: &mut ToolDispatchContext<'_>,
) -> Vec<DispatchOutcome> {
    let mut outcomes = Vec::with_capacity(calls.len());
    for call in calls {
        let mut outcome = dispatch_tool(agent, call, scope, context);
        outcome.mode = Some(mode);
        outcomes.push(outcome);
    }
    outcomes
}

/// Direct `handle_function_call` entry point. Hosted refusal runs before any
/// alias, bridge, connector, or registry seam.
#[must_use]
pub fn handle_function_call(
    scope: RuntimeScope,
    name: &str,
    arguments: &Value,
    runtime: &mut dyn ToolRuntime,
) -> String {
    if let Some(refusal) = hosted_tool_refusal(scope, name) {
        return error_result(&refusal, false);
    }
    if contains_str(&AGENT_LOOP_TOOLS, name) {
        return error_result(&format!("{name} must be handled by the agent loop"), false);
    }
    runtime.dispatch_registry(name, arguments)
}

/// Replace the last line beginning with `label` without touching earlier
/// matches, which may be user content.
fn replace_last_label_line(prompt: &str, label: &str, value: &str) -> String {
    let prefix = format!("{label}: ");
    let mut cursor = 0;
    let mut last = None;
    while let Some(relative) = prompt[cursor..].find(&prefix) {
        let start = cursor + relative;
        let at_line_start = start == 0 || prompt.as_bytes().get(start - 1) == Some(&b'\n');
        if at_line_start {
            let end = prompt[start..]
                .find('\n')
                .map_or(prompt.len(), |offset| start + offset);
            last = Some((start, end));
        }
        cursor = start + prefix.len();
        if cursor >= prompt.len() {
            break;
        }
    }
    let Some((start, end)) = last else {
        return prompt.to_owned();
    };
    format!("{}{label}: {value}{}", &prompt[..start], &prompt[end..])
}

/// Rewrite the cached prompt's `Model:` and `Provider:` identity after a route
/// switch. Only the last occurrence of each line is changed.
#[must_use]
pub fn rewrite_prompt_model_identity(prompt: &str, model: &str, provider: &str) -> String {
    if prompt.is_empty() {
        return String::new();
    }
    let mut rewritten = prompt.to_owned();
    for (label, value) in [("Model", model), ("Provider", provider)] {
        if value.is_empty() {
            continue;
        }
        rewritten = replace_last_label_line(&rewritten, label, value);
    }
    rewritten
}

/// Stable identity of the active provider route.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoutePromptKey {
    /// Route visit count.
    pub visit: u64,
    /// Model id.
    pub model: String,
    /// Provider id.
    pub provider: String,
    /// Base URL.
    pub base_url: String,
    /// API mode.
    pub api_mode: String,
}

/// The result of one iteration preparation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptPreparation {
    /// The loop's active system prompt for this iteration.
    pub active_system_prompt: Option<String>,
    /// Route key bound by this preparation.
    pub route_key: RoutePromptKey,
}

/// The single owner of the loop's route-bound active system prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoutePromptOwner {
    route_visit: u64,
    model: String,
    provider: String,
    base_url: String,
    api_mode: String,
    cached_system_prompt: Option<String>,
    ephemeral_system_prompt: String,
    binding: Option<(String, RoutePromptKey)>,
}

impl RoutePromptOwner {
    /// Construct an owner with an initial route and cached prompt.
    #[must_use]
    pub fn new(
        model: impl Into<String>,
        provider: impl Into<String>,
        base_url: impl Into<String>,
        api_mode: impl Into<String>,
        cached_system_prompt: Option<String>,
    ) -> Self {
        Self {
            route_visit: 0,
            model: model.into(),
            provider: provider.into(),
            base_url: base_url.into(),
            api_mode: api_mode.into(),
            cached_system_prompt,
            ephemeral_system_prompt: String::new(),
            binding: None,
        }
    }

    /// The current route visit.
    #[must_use]
    pub const fn route_visit(&self) -> u64 {
        self.route_visit
    }

    /// The current model id.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }

    /// The current provider id.
    #[must_use]
    pub fn provider(&self) -> &str {
        &self.provider
    }

    /// The current API mode.
    #[must_use]
    pub fn api_mode(&self) -> &str {
        &self.api_mode
    }

    /// The current route key.
    #[must_use]
    pub fn route_key(&self) -> RoutePromptKey {
        RoutePromptKey {
            visit: self.route_visit,
            model: self.model.clone(),
            provider: self.provider.clone(),
            base_url: self.base_url.clone(),
            api_mode: self.api_mode.clone(),
        }
    }

    /// The current cached system prompt.
    #[must_use]
    pub fn cached_system_prompt(&self) -> Option<&str> {
        self.cached_system_prompt.as_deref()
    }

    /// Replace the cached prompt, for a wire switch or a compaction rebuild.
    pub fn set_cached_system_prompt(&mut self, prompt: Option<String>) {
        self.cached_system_prompt = prompt;
    }

    /// Set the per-request tail that is never cached.
    pub fn set_ephemeral_system_prompt(&mut self, prompt: impl Into<String>) {
        self.ephemeral_system_prompt = prompt.into();
    }

    /// Arm a one-shot route repair by advancing the visit.
    pub fn reset_route_verdicts(&mut self) {
        self.route_visit = self.route_visit.saturating_add(1);
    }

    /// Rewrite the cached prompt identity without moving the route. This is the
    /// single-fault mutant a no-move test can exercise.
    pub fn rewrite_cached_identity(&mut self, model: &str, provider: &str) {
        if let Some(prompt) = self.cached_system_prompt.take() {
            self.cached_system_prompt =
                Some(rewrite_prompt_model_identity(&prompt, model, provider));
        }
    }

    /// Move to another provider route, advance its visit, and rewrite the
    /// cached prompt identity. Returns the old route tuple.
    pub fn bind_route(
        &mut self,
        model: impl Into<String>,
        provider: impl Into<String>,
        base_url: impl Into<String>,
        api_mode: impl Into<String>,
    ) -> (String, String, String, String) {
        let old = (
            self.model.clone(),
            self.provider.clone(),
            self.base_url.clone(),
            self.api_mode.clone(),
        );
        self.model = model.into();
        self.provider = provider.into();
        self.base_url = base_url.into();
        self.api_mode = api_mode.into();
        self.reset_route_verdicts();
        let model = self.model.clone();
        let provider = self.provider.clone();
        self.rewrite_cached_identity(&model, &provider);
        old
    }

    /// Alias for the fallback producer's route bind.
    pub fn activate_fallback(
        &mut self,
        model: impl Into<String>,
        provider: impl Into<String>,
        base_url: impl Into<String>,
        api_mode: impl Into<String>,
    ) -> (String, String, String, String) {
        self.bind_route(model, provider, base_url, api_mode)
    }

    /// Bind the turn's starting route before anything can move it.
    pub fn begin_turn(
        &mut self,
        active_system_prompt: Option<String>,
        turn_id: &str,
    ) -> Option<String> {
        self.sync_active_system_prompt_for_route(active_system_prompt, Some(turn_id))
    }

    /// Rebind the loop's active prompt after a mid-turn route transition.
    ///
    /// A same-route local override stays intact. A mid-turn `None` cached
    /// prompt never clobbers the active prompt. A new `turn_id` binds its
    /// initial route without overwriting its initial prompt.
    pub fn sync_active_system_prompt_for_route(
        &mut self,
        active_system_prompt: Option<String>,
        turn_id: Option<&str>,
    ) -> Option<String> {
        let Some(turn_id) = turn_id else {
            return active_system_prompt;
        };
        let route_key = self.route_key();
        let mut active = active_system_prompt;
        if let Some((previous_turn, previous_key)) = &self.binding
            && previous_turn.as_str() == turn_id
            && previous_key != &route_key
            && let Some(cached) = &self.cached_system_prompt
            && !cached.is_empty()
        {
            active = Some(cached.clone());
        }
        self.binding = Some((turn_id.to_owned(), route_key));
        active
    }

    /// The single preparation owner for one iteration.
    pub fn prepare_iteration(
        &mut self,
        active_system_prompt: Option<String>,
        turn_id: Option<&str>,
    ) -> PromptPreparation {
        let active_system_prompt =
            self.sync_active_system_prompt_for_route(active_system_prompt, turn_id);
        PromptPreparation {
            active_system_prompt,
            route_key: self.route_key(),
        }
    }

    /// The effective request system text: the active prompt plus the ephemeral
    /// tail when one is configured.
    #[must_use]
    pub fn effective_system_prompt(&self, active_system_prompt: Option<&str>) -> String {
        let active = active_system_prompt.unwrap_or("");
        if self.ephemeral_system_prompt.is_empty() {
            active.to_owned()
        } else {
            format!("{active}\n\n{}", self.ephemeral_system_prompt)
                .trim()
                .to_owned()
        }
    }
}

/// One event in a route identity replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RoutePromptEvent {
    /// A turn starts on a route visit.
    Start {
        /// Route visit.
        visit: u64,
    },
    /// A producer rewrites the prompt identity.
    Rewrite {
        /// Model id.
        model: String,
        /// Provider id.
        provider: String,
        /// Route visit at rewrite time.
        visit: u64,
    },
    /// A request sends a system prompt.
    Request {
        /// Effective system text.
        system_text: String,
        /// Route visit at request time.
        visit: u64,
    },
}

impl RoutePromptEvent {
    fn visit(&self) -> u64 {
        match self {
            Self::Start { visit } | Self::Rewrite { visit, .. } | Self::Request { visit, .. } => {
                *visit
            }
        }
    }
}

/// Every rewrite must follow a route move and be carried by the next request.
#[must_use]
pub fn route_prompt_identity_violations(events: &[RoutePromptEvent]) -> Vec<String> {
    let Some(first) = events.first() else {
        return Vec::new();
    };
    let mut last_visit = first.visit();
    let mut violations = Vec::new();
    for (index, event) in events.iter().enumerate() {
        match event {
            RoutePromptEvent::Start { .. } => {}
            RoutePromptEvent::Request { visit, .. } => {
                last_visit = *visit;
            }
            RoutePromptEvent::Rewrite {
                model,
                provider,
                visit,
            } => {
                if *visit <= last_visit {
                    violations.push(format!("rewrite to {model} without a route move"));
                }
                let next_request =
                    events[index + 1..]
                        .iter()
                        .find_map(|candidate| match candidate {
                            RoutePromptEvent::Request { system_text, .. } => Some(system_text),
                            _ => None,
                        });
                let model_line = format!("Model: {model}");
                let provider_line = format!("Provider: {provider}");
                let carried = next_request.is_some_and(|system_text| {
                    system_text.contains(model_line.as_str())
                        && system_text.contains(provider_line.as_str())
                });
                if !carried {
                    violations.push(format!(
                        "rewrite to {model} not carried by the next request"
                    ));
                }
            }
        }
    }
    violations
}

/// Build a cache-decorated system message from a static prefix and the
/// effective prompt.
#[must_use]
pub fn build_decorated_system_prompt(system_text: &str, static_prefix: &str) -> Value {
    let text_block = |text: &str| {
        json!({
            "type": "text",
            "text": text,
            "cache_control": {"type": "ephemeral"}
        })
    };
    if !static_prefix.is_empty()
        && let Some(tail) = system_text.strip_prefix(static_prefix)
        && !tail.is_empty()
    {
        return Value::Array(vec![text_block(static_prefix), text_block(tail)]);
    }
    Value::Array(vec![text_block(system_text)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::slice::from_ref;

    const PNG_BYTES: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82";
    const PNG_DARK_BYTES: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82";
    const JPEG_BYTES: &[u8] = b"\xff\xd8\xff\xe0\x00\x10JFIF";
    const GIF_BYTES: &[u8] = b"GIF89a\x01\x00\x01\x00";
    const WEBP_BYTES: &[u8] = b"RIFF\x10\x00\x00\x00WEBPVP8 ";
    const ICO_BYTES: &[u8] = b"\x00\x00\x01\x00\x01\x00";

    fn base64_encode(raw: &[u8]) -> String {
        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut encoded = String::new();
        for chunk in raw.chunks(3) {
            let first = chunk[0];
            let second = chunk.get(1).copied().unwrap_or(0);
            let third = chunk.get(2).copied().unwrap_or(0);
            encoded.push(char::from(ALPHABET[usize::from(first >> 2)]));
            encoded.push(char::from(
                ALPHABET[usize::from((first & 0b11) << 4 | (second >> 4))],
            ));
            if chunk.len() > 1 {
                encoded.push(char::from(
                    ALPHABET[usize::from((second & 0b1111) << 2 | (third >> 6))],
                ));
            } else {
                encoded.push('=');
            }
            if chunk.len() > 2 {
                encoded.push(char::from(ALPHABET[usize::from(third & 0b11_1111)]));
            } else {
                encoded.push('=');
            }
        }
        encoded
    }

    fn data_uri(mime: &str, raw: &[u8]) -> String {
        format!("data:{mime};base64,{}", base64_encode(raw))
    }

    #[test]
    fn valid_inline_raster_images_are_preserved() {
        for (mime, raw) in [
            ("image/png", PNG_BYTES),
            ("image/jpeg", JPEG_BYTES),
            ("image/gif", GIF_BYTES),
            ("image/webp", WEBP_BYTES),
            ("image/x-icon", ICO_BYTES),
        ] {
            let uri = data_uri(mime, raw);
            assert_eq!(sanitize_advertised_icon_src(&uri), Some(uri));
        }
        let vnd = data_uri("image/vnd.microsoft.icon", ICO_BYTES);
        assert_eq!(sanitize_advertised_icon_src(&vnd), Some(vnd));
    }

    #[test]
    fn svg_fake_oversized_and_remote_values_are_rejected() {
        let fake_png = data_uri("image/png", b"fake-png-bytes");
        let svg = data_uri(
            "image/svg+xml",
            b"<svg viewBox=\"0 0 16 16\"><circle r=\"6\"/></svg>",
        );
        let html = data_uri("text/html", b"<script>alert(1)</script>");
        let oversized = format!(
            "data:image/png;base64,{}",
            "A".repeat(MAX_DATA_URI_CHARS + 4)
        );
        for value in [
            fake_png.as_str(),
            svg.as_str(),
            html.as_str(),
            oversized.as_str(),
            "https://mcp.acme.example/assets/logo.png",
            "/assets/logo.png",
            "https://[bad",
        ] {
            assert_eq!(sanitize_advertised_icon_src(value), None, "{value}");
        }
    }

    #[test]
    fn payload_whitespace_and_scheme_case_are_canonicalized() {
        let payload = base64_encode(PNG_BYTES);
        let spaced = format!("  DATA:IMAGE/PNG;base64, {payload} \n");
        let expected = format!("data:image/png;base64,{payload}");
        assert_eq!(sanitize_advertised_icon_src(&spaced), Some(expected));
    }

    #[test]
    fn strict_base64_rejects_bad_padding_and_characters() {
        let uri = "data:image/png;base64,";
        for payload in ["TQ", "TQ=", "====", "AA=A", "AAA", "A===", "AA--"] {
            assert_eq!(
                sanitize_advertised_icon_src(&format!("{uri}{payload}")),
                None
            );
        }
        let valid = format!("{uri}{}", base64_encode(PNG_BYTES));
        assert!(sanitize_advertised_icon_src(&valid).is_some());
    }

    #[test]
    fn extracts_light_dark_and_unthemed_icons_with_preference() {
        let light = data_uri("image/png", PNG_BYTES);
        let dark = data_uri("image/png", PNG_DARK_BYTES);
        let initialize = json!({
            "serverInfo": {
                "icons": [
                    {"src": dark.clone(), "theme": "dark"},
                    {"src": light.clone(), "theme": "light"}
                ]
            }
        });
        assert_eq!(
            extract_server_icons(&initialize),
            (Some(light.clone()), Some(dark.clone()))
        );

        let unthemed = json!({"server_info": {"icons": [{"src": light.clone()}]}});
        assert_eq!(extract_server_icons(&unthemed), (Some(light.clone()), None));

        let dark_only =
            json!({"serverInfo": {"icons": [{"src": dark.clone(), "theme": " dark "}]}});
        let (icon, icon_dark) = extract_server_icons(&dark_only);
        assert_eq!(icon, Some(dark.clone()));
        assert_eq!(icon_dark, None);

        let same = json!({
            "serverInfo": {
                "icons": [
                    {"src": light.clone(), "theme": "light"},
                    {"src": light.clone(), "theme": "dark"}
                ]
            }
        });
        assert_eq!(extract_server_icons(&same), (Some(light), None));
    }

    #[test]
    fn discover_metadata_uses_the_namespaced_server_info_key() {
        let light = data_uri("image/png", PNG_BYTES);
        let dark = data_uri("image/png", PNG_DARK_BYTES);
        let discover = json!({
            "meta": {
                "io.modelcontextprotocol/serverInfo": {
                    "icons": [
                        {"src": light.clone(), "theme": "light"},
                        {"src": dark.clone(), "theme": "dark"}
                    ]
                }
            }
        });
        assert_eq!(
            extract_server_icons(&discover),
            (Some(light.clone()), Some(dark.clone()))
        );
        let underscored = json!({
            "_meta": {
                "io.modelcontextprotocol/serverInfo": {
                    "icons": [{"src": light.clone()}]
                }
            }
        });
        assert_eq!(extract_server_icons(&underscored), (Some(light), None));
    }

    #[test]
    fn malformed_metadata_and_unsafe_candidates_never_raise() {
        let good = data_uri("image/png", PNG_BYTES);
        let malformed = json!({
            "serverInfo": {
                "icons": [
                    null,
                    {"src": "https://[bad", "theme": "light"},
                    {"src": "https://mcp.acme.example/redirect.png", "theme": "light"},
                    {"src": good}
                ]
            }
        });
        assert_eq!(extract_server_icons(&malformed), (Some(good), None));
        assert_eq!(extract_server_icons(&Value::Null), (None, None));
        assert_eq!(extract_server_icons(&json!([])), (None, None));
        assert_eq!(extract_server_icons(&json!({"meta": "junk"})), (None, None));
        assert_eq!(
            extract_server_icons(&json!({"meta": {"io.modelcontextprotocol/serverInfo": []}})),
            (None, None)
        );
        assert_eq!(
            extract_server_icons(&json!({"serverInfo": {"icons": "junk"}})),
            (None, None)
        );
    }

    fn configured_mcp_servers() -> Vec<(String, McpConfiguredServer)> {
        vec![
            (
                "live_srv".to_owned(),
                McpConfiguredServer::http("https://live.example.invalid/mcp"),
            ),
            ("idle_srv".to_owned(), McpConfiguredServer::stdio("uvx")),
            (
                "parked_srv".to_owned(),
                McpConfiguredServer::http("https://parked.example.invalid/mcp"),
            ),
            (
                "disabled_srv".to_owned(),
                McpConfiguredServer::http("https://disabled.example.invalid/mcp").disabled(),
            ),
        ]
    }

    fn mcp_runtime_with_icons(icon: &str) -> McpRuntimeStore {
        let initialize = json!({"serverInfo": {"icons": [{"src": icon}]}});
        let mut store = McpRuntimeStore::default();
        store.servers.insert(
            "live_srv".to_owned(),
            McpRuntimeServer {
                session_live: true,
                initialize_result: Some(initialize.clone()),
                registered_tools: 4,
                ..McpRuntimeServer::default()
            },
        );
        store.servers.insert(
            "idle_srv".to_owned(),
            McpRuntimeServer {
                session_live: false,
                initialize_result: Some(initialize.clone()),
                ..McpRuntimeServer::default()
            },
        );
        store.servers.insert(
            "parked_srv".to_owned(),
            McpRuntimeServer {
                session_live: false,
                park_reason: Some("auth".to_owned()),
                initialize_result: Some(initialize.clone()),
                ..McpRuntimeServer::default()
            },
        );
        store.servers.insert(
            "disabled_srv".to_owned(),
            McpRuntimeServer {
                session_live: false,
                initialize_result: Some(initialize),
                ..McpRuntimeServer::default()
            },
        );
        store
    }

    fn row_named<'a>(rows: &'a [McpServerStatusRow], name: &str) -> &'a McpServerStatusRow {
        match rows.iter().find(|row| row.name == name) {
            Some(row) => row,
            None => panic!("missing status row"),
        }
    }

    #[test]
    fn status_rows_keep_icons_opt_in_and_only_for_enabled_servers() {
        let icon = data_uri("image/png", PNG_BYTES);
        let configured = configured_mcp_servers();
        let runtime = mcp_runtime_with_icons(&icon);
        let default_rows = get_mcp_status(&configured, &runtime, McpStatusOptions::default());
        for row in &default_rows {
            let value = serde_json::to_value(row).unwrap_or(Value::Null);
            assert!(value.get("icon_url").is_none());
            assert!(value.get("icon_url_dark").is_none());
        }
        let rows = get_mcp_status(
            &configured,
            &runtime,
            McpStatusOptions {
                include_runtime: true,
                include_icons: true,
            },
        );
        assert_eq!(
            row_named(&rows, "live_srv").icon_url.as_deref(),
            Some(icon.as_str())
        );
        assert_eq!(
            row_named(&rows, "idle_srv").icon_url.as_deref(),
            Some(icon.as_str())
        );
        assert_eq!(
            row_named(&rows, "parked_srv").icon_url.as_deref(),
            Some(icon.as_str())
        );
        assert_eq!(
            row_named(&rows, "parked_srv").status,
            McpRuntimeStatus::Failed
        );
        assert_eq!(row_named(&rows, "disabled_srv").icon_url, None);
        assert_eq!(
            row_named(&rows, "disabled_srv").status,
            McpRuntimeStatus::Disabled
        );
        let gateway = gateway_mcp_status_rows(&configured, &runtime, true);
        assert_eq!(
            row_named(&gateway, "live_srv").icon_url.as_deref(),
            Some(icon.as_str())
        );
    }

    #[test]
    fn gateway_safe_fields_name_both_icon_fields() {
        assert_eq!(
            MCP_SERVER_SAFE_FIELDS.to_vec(),
            vec![
                "name",
                "transport",
                "tools",
                "connected",
                "disabled",
                "status",
                "needs_auth",
                "icon_url",
                "icon_url_dark"
            ]
        );
    }

    #[test]
    fn shell_quote_matches_the_safe_word_and_single_quote_rules() {
        assert_eq!(shell_quote("abc-123_./"), "abc-123_./");
        assert_eq!(shell_quote("a b"), "'a b'");
        assert_eq!(shell_quote("a'b"), "'a'\"'\"'b'");
        assert_eq!(shell_quote(""), "''");
    }

    #[test]
    fn confirmation_alias_classifier_drops_only_prompt_only_values() {
        let dropped = [
            ("rm", "command rm -iv"),
            ("cp", "/bin/cp -i"),
            ("mv", "mv -i"),
            ("rm", "\\rm --preserve-root --interactive=always"),
        ];
        for (name, value) in dropped {
            let line = format!("{name}='{value}'");
            assert!(is_confirmation_alias_line(&line), "{line}");
            let prefixed = format!("alias {line}");
            assert!(is_confirmation_alias_line(&prefixed), "{prefixed}");
        }
        let kept = [
            ("ln", "ln -i --backup"),
            ("grep", "grep --color=auto"),
            ("hermes_ll", "ls -l"),
            ("rm", "trash"),
            ("cp", "cp --reflink=auto"),
            ("rm", "rm -rf"),
            ("rm", "rm -i; evil"),
            ("mv", "mv -i -f"),
        ];
        for (name, value) in kept {
            let line = format!("{name}='{value}'");
            assert!(!is_confirmation_alias_line(&line), "{line}");
        }
    }

    #[test]
    fn alias_repair_line_is_exact_and_status_preserving() {
        assert_eq!(drop_confirmation_aliases_line(), DROP_CONFIRMATION_ALIASES);
        assert!(DROP_CONFIRMATION_ALIASES.contains("alias $__hermes_a"));
        assert!(DROP_CONFIRMATION_ALIASES.contains("unalias $__hermes_a"));
        assert!(DROP_CONFIRMATION_ALIASES.contains("[ '\"$?\"' = 0 ]"));
        assert!(DROP_CONFIRMATION_ALIASES.contains("2>/dev/null && :"));
    }

    #[test]
    fn command_word_boundaries_control_the_zsh_eval_repair() {
        let command = "echo status=$?; rm gone\ncp src dst; mv src2 dst2; alias\n(exit 37)";
        assert!(command_mentions_confirmation_command(command));
        assert!(!command_mentions_confirmation_command(
            "python3 -m http.server 8080"
        ));
        assert!(!command_mentions_confirmation_command("perform cleanup"));
        assert!(!command_mentions_confirmation_command("rm_cmd"));
        assert!(command_mentions_confirmation_command("my-rm file"));
        assert!(is_bash_shell("/bin/bash"));
        assert!(is_bash_shell("bash.exe"));
        assert!(!is_bash_shell("/bin/zsh"));
    }

    #[test]
    fn zsh_background_jobs_keep_their_pid_unless_alias_repair_is_needed() {
        let simple = "python3 -m http.server 8080";
        let zsh_simple = prepare_background_command(simple, "", "zsh");
        assert!(zsh_simple.starts_with(DROP_CONFIRMATION_ALIASES));
        assert!(zsh_simple.ends_with(simple));
        let zsh_rm = "rm -f /tmp/example";
        let zsh_command = prepare_background_command(zsh_rm, "", "zsh");
        assert!(zsh_command.ends_with(&format!("eval {}", shell_quote(zsh_rm))));
        let bash_command = prepare_background_command(zsh_rm, "", "/bin/bash");
        assert!(bash_command.ends_with(zsh_rm));
    }

    #[test]
    fn foreground_wrapper_repairs_aliases_before_eval() {
        let wrapped = foreground_alias_repair("echo 'hello'");
        assert!(wrapped.starts_with(DROP_CONFIRMATION_ALIASES));
        assert!(wrapped.ends_with("eval 'echo '\\''hello'\\'''"));
    }

    #[test]
    fn dropped_path_entries_are_restored_once_and_in_parent_order() {
        let repaired = append_dropped_path_entries("run", "/tmp:/definitely/not/here:rel:/tmp");
        if cfg!(windows) {
            assert_eq!(repaired, "run");
        } else {
            assert!(repaired.starts_with("for __hermes_p in /tmp rel; do "));
            assert_eq!(repaired.matches("/tmp").count(), 1);
            assert!(!repaired.contains("definitely/not/here"));
            assert!(repaired.ends_with("\nrun"));
        }
    }

    #[test]
    fn registry_and_via_env_background_commands_share_the_alias_repair() {
        let command = "echo hello";
        assert_eq!(
            prepare_registry_background_command(command, "", "zsh", false),
            command
        );
        let local = prepare_registry_background_command(command, "", "zsh", true);
        assert!(local.starts_with(DROP_CONFIRMATION_ALIASES));
        let remote = prepare_via_env_background_command(command);
        assert!(remote.starts_with("nohup bash -lc "));
        assert!(remote.contains("for __hermes_a in rm cp mv ln"));
        assert!(remote.contains("unalias $__hermes_a"));
        assert!(remote.contains("echo hello"));
    }

    fn set_of(values: &[&str]) -> BTreeSet<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn parity_agent() -> AgentRouteState {
        let mut agent = AgentRouteState::standard();
        agent.context_engine_tool_names = set_of(&["ctx_probe", "clarify", "both_probe"]);
        agent.memory_provider_tool_names = Some(set_of(&[
            "mem_probe",
            "clarify",
            "both_probe",
            "mem_unserved",
            "mcp__srv__recall",
        ]));
        agent.memory_provider_served =
            set_of(&["mem_probe", "clarify", "both_probe", "mcp__srv__recall"]);
        agent.gateway_session_key = "gateway-session".to_owned();
        agent
    }

    #[derive(Default)]
    struct RecordingRuntime {
        calls: Vec<(String, String)>,
    }

    impl ToolRuntime for RecordingRuntime {
        fn invoke_inline(
            &mut self,
            name: &str,
            _arguments: &Value,
            _context: &ToolCallContext,
        ) -> String {
            self.calls.push(("inline".to_owned(), name.to_owned()));
            "{\"route\":\"inline\"}".to_owned()
        }

        fn invoke_delegate(
            &mut self,
            name: &str,
            _arguments: &Value,
            _context: &ToolCallContext,
        ) -> String {
            self.calls.push(("delegate".to_owned(), name.to_owned()));
            "{\"route\":\"delegate\"}".to_owned()
        }

        fn invoke_context_engine(
            &mut self,
            name: &str,
            _arguments: &Value,
            _context: &ToolCallContext,
        ) -> String {
            self.calls.push(("context".to_owned(), name.to_owned()));
            "{\"route\":\"context\"}".to_owned()
        }

        fn invoke_memory_provider(
            &mut self,
            name: &str,
            _arguments: &Value,
            _caller_gsk: &str,
        ) -> String {
            self.calls.push(("memory".to_owned(), name.to_owned()));
            "{\"route\":\"memory\"}".to_owned()
        }

        fn dispatch_registry(&mut self, name: &str, _arguments: &Value) -> String {
            self.calls.push(("registry".to_owned(), name.to_owned()));
            "{\"route\":\"registry\"}".to_owned()
        }
    }

    #[derive(Default)]
    struct StartHooks {
        seen: Vec<String>,
    }

    impl ToolCallHooks for StartHooks {
        fn on_tool_start(
            &mut self,
            name: &str,
            _arguments: &mut Value,
            _accounts: &mut AccountStore,
        ) {
            self.seen.push(name.to_owned());
        }
    }

    #[test]
    fn every_route_resolves_the_same_handler_on_both_executor_paths() {
        let agent = parity_agent();
        let seams = RegistrySeams::default();
        let cases = [
            ("todo_list", ToolRoute::Inline, "inline"),
            ("delegate_task", ToolRoute::Inline, "delegate"),
            ("ctx_probe", ToolRoute::ContextEngine, "context"),
            ("mem_probe", ToolRoute::MemoryProvider, "memory"),
            ("reg_probe", ToolRoute::Registry, "registry"),
            ("clarify", ToolRoute::Inline, "inline"),
            ("both_probe", ToolRoute::ContextEngine, "context"),
            ("mem_unserved", ToolRoute::Registry, "registry"),
            ("mcp__srv__recall", ToolRoute::MemoryProvider, "memory"),
        ];
        let mut runtime = RecordingRuntime::default();
        let mut hooks = StartHooks::default();
        let mut accounts = AccountStore::new();
        let mut expected_calls = Vec::new();
        for (name, route, handler) in cases {
            let call = ToolCall::new("c1", name, json!({"goal": "g"}));
            for mode in [ExecutionMode::Sequential, ExecutionMode::Concurrent] {
                let mut context = ToolDispatchContext {
                    runtime: &mut runtime,
                    hooks: &mut hooks,
                    accounts: &mut accounts,
                };
                let outcomes = execute_tool_calls(
                    &agent,
                    from_ref(&call),
                    mode,
                    RuntimeScope::Local,
                    &mut context,
                );
                assert_eq!(outcomes.len(), 1);
                let outcome = &outcomes[0];
                assert_eq!(outcome.route, route, "{name}");
                assert_eq!(outcome.handler, handler, "{name}");
                assert_eq!(
                    outcome.emit_tool_start,
                    route != ToolRoute::Registry,
                    "{name}"
                );
                assert!(outcome.dispatched, "{name}");
                assert!(!outcome.blocked, "{name}");
                assert_eq!(outcome.mode, Some(mode));
                expected_calls.push((handler.to_owned(), name.to_owned()));
            }
            let pre = pre_registry_route(name, Some(&agent), &seams);
            match route {
                ToolRoute::Inline => assert_eq!(pre, Some(PreRegistryRoute::Inline), "{name}"),
                ToolRoute::ContextEngine => {
                    assert_eq!(pre, Some(PreRegistryRoute::ContextEngine), "{name}");
                }
                ToolRoute::MemoryProvider => {
                    assert_eq!(pre, Some(PreRegistryRoute::MemoryProvider), "{name}");
                }
                ToolRoute::Registry => assert_eq!(pre, None, "{name}"),
            }
        }
        assert_eq!(runtime.calls, expected_calls);
        assert_eq!(hooks.seen.len(), cases.len() * 2);
    }

    #[test]
    fn inline_then_context_then_memory_then_registry_is_the_only_precedence() {
        let agent = parity_agent();
        assert_eq!(tool_route(Some(&agent), "clarify"), ToolRoute::Inline);
        assert_eq!(
            tool_route(Some(&agent), "both_probe"),
            ToolRoute::ContextEngine
        );
        assert_eq!(
            tool_route(Some(&agent), "mem_unserved"),
            ToolRoute::Registry
        );
        assert_eq!(
            tool_route(Some(&agent), "mcp__srv__recall"),
            ToolRoute::MemoryProvider
        );
        assert_eq!(tool_route(Some(&agent), "reg_probe"), ToolRoute::Registry);
        assert!(!agent.is_memory_provider_tool("mem_unserved"));
        let mut no_claims = agent.clone();
        no_claims.memory_provider_tool_names = None;
        assert_eq!(
            tool_route(Some(&no_claims), "mem_probe"),
            ToolRoute::Registry
        );
        let mut runtime = RecordingRuntime::default();
        let mut hooks = NoToolCallHooks;
        let mut accounts = AccountStore::new();
        let call = ToolCall::new("c1", "mem_probe", json!({}));
        let mut context = ToolDispatchContext {
            runtime: &mut runtime,
            hooks: &mut hooks,
            accounts: &mut accounts,
        };
        let outcomes = execute_tool_calls(
            &no_claims,
            from_ref(&call),
            ExecutionMode::Concurrent,
            RuntimeScope::Local,
            &mut context,
        );
        assert_eq!(outcomes[0].route, ToolRoute::Registry);
        assert_eq!(
            runtime.calls,
            vec![("registry".to_owned(), "mem_probe".to_owned())]
        );
    }

    #[test]
    fn registry_side_seams_are_distinct_from_route_resolution() {
        let agent = parity_agent();
        let seams = RegistrySeams::default();
        let cases = [
            ("todo", Some(PreRegistryRoute::Alias)),
            ("tool_search", Some(PreRegistryRoute::Bridge)),
            ("manage_catalog", Some(PreRegistryRoute::Inline)),
            (
                "connectors__linear__list_issues",
                Some(PreRegistryRoute::Connector),
            ),
            ("ctx_probe", Some(PreRegistryRoute::ContextEngine)),
            ("mem_probe", Some(PreRegistryRoute::MemoryProvider)),
            ("reg_probe", None),
        ];
        for (name, expected) in cases {
            assert_eq!(
                pre_registry_route(name, Some(&agent), &seams),
                expected,
                "{name}"
            );
        }
        assert!(seams.legacy_aliases.contains("todo"));
        assert!(seams.bridge_tools.contains("tool_search"));
    }

    #[test]
    fn provider_served_names_never_join_a_parallel_batch() {
        let agent = parity_agent();
        for name in ["ctx_probe", "mem_probe", "both_probe", "mcp__srv__recall"] {
            let admission = classify_batch_admission(Some(&agent), name, true, true);
            assert_eq!(admission.barrier, Some(SERIAL_NOT_PARALLEL_SAFE), "{name}");
        }
        let bare = AgentRouteState::empty();
        let admission = classify_batch_admission(Some(&bare), "mcp__srv__recall", true, true);
        assert_eq!(admission.barrier, None);
        let unparseable = classify_batch_admission(Some(&agent), "reg_probe", false, false);
        assert_eq!(unparseable.barrier, Some(SERIAL_UNPARSEABLE_ARGS));
        let interactive = classify_batch_admission(Some(&agent), "clarify", true, false);
        assert_eq!(interactive.barrier, Some(SERIAL_INTERACTIVE_BARRIER));
    }

    #[test]
    fn plugin_forks_hold_only_names_that_reach_the_registry() {
        let agent = parity_agent();
        let seams = RegistrySeams::default();
        let names = set_of(&[
            "todo_list",
            "delegate_task",
            "ctx_probe",
            "mem_probe",
            "reg_probe",
            "clarify",
            "both_probe",
            "mem_unserved",
            "mcp__srv__recall",
            "todo",
            "tool_search",
            "connectors__linear__list_issues",
        ]);
        let allowed = fork_tool_allowlist(names.iter(), Some(&agent), &seams);
        assert_eq!(allowed, set_of(&["mem_unserved", "reg_probe"]));
    }

    #[test]
    fn agent_loop_stubs_are_all_inline_routes() {
        let inline: BTreeSet<String> = INLINE_TOOL_NAMES
            .iter()
            .map(|name| (*name).to_owned())
            .collect();
        let seams = RegistrySeams::default();
        for name in AGENT_LOOP_TOOLS {
            assert!(inline.contains(name), "{name}");
            assert_eq!(
                pre_registry_route(name, None, &seams),
                Some(PreRegistryRoute::Inline),
                "{name}"
            );
        }
    }

    #[test]
    fn hosted_allowlist_is_exactly_the_sandbox_only_tools() {
        let actual: BTreeSet<&str> = HOSTED_TOOL_ALLOWLIST.into_iter().collect();
        let expected: BTreeSet<&str> = [
            "terminal",
            "process_manage",
            "execute_code",
            "read_file",
            "write_file",
            "patch",
            "search_files",
        ]
        .into_iter()
        .collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn a_new_tool_is_denied_in_a_hosted_scope_and_runs_locally() {
        let mut runtime = RecordingRuntime::default();
        let denied = handle_function_call(
            RuntimeScope::Hosted,
            "brand_new_probe_tool",
            &json!({}),
            &mut runtime,
        );
        assert!(
            denied.contains("not available to a hosted agent"),
            "{denied}"
        );
        assert_eq!(runtime.calls.len(), 0);
        let allowed = handle_function_call(
            RuntimeScope::Local,
            "brand_new_probe_tool",
            &json!({}),
            &mut runtime,
        );
        assert!(allowed.contains("registry"), "{allowed}");
        assert_eq!(runtime.calls.len(), 1);
    }

    #[test]
    fn every_agent_loop_route_is_refused_before_its_executor_when_hosted() {
        let agent = parity_agent();
        let calls = vec![
            ToolCall::new("c1", "provider_recall", json!({})),
            ToolCall::new("c2", "manage_catalog", json!({"action": "search"})),
            ToolCall::new("c3", "todo_list", json!({"todos": []})),
            ToolCall::new("c4", "session_search", json!({"query": "x"})),
        ];
        for mode in [ExecutionMode::Sequential, ExecutionMode::Concurrent] {
            let mut runtime = RecordingRuntime::default();
            let mut hooks = NoToolCallHooks;
            let mut accounts = AccountStore::new();
            let outcomes = {
                let mut context = ToolDispatchContext {
                    runtime: &mut runtime,
                    hooks: &mut hooks,
                    accounts: &mut accounts,
                };
                execute_tool_calls(&agent, &calls, mode, RuntimeScope::Hosted, &mut context)
            };
            assert_eq!(
                outcomes
                    .iter()
                    .map(|outcome| outcome.call_id.as_str())
                    .collect::<Vec<_>>(),
                vec!["c1", "c2", "c3", "c4"]
            );
            assert_eq!(runtime.calls.len(), 0);
            for outcome in outcomes {
                assert!(outcome.blocked, "{outcome:?}");
                assert_eq!(outcome.error_type, Some("hosted_tool_refused"));
                assert!(outcome.result.contains("not available to a hosted agent"));
            }
        }
    }

    #[test]
    fn local_scope_reaches_inline_context_memory_and_registry_handlers() {
        let mut agent = parity_agent();
        if let Some(names) = &mut agent.memory_provider_tool_names {
            names.insert("provider_recall".to_owned());
        }
        agent
            .memory_provider_served
            .insert("provider_recall".to_owned());
        let calls = vec![
            ToolCall::new("c1", "provider_recall", json!({})),
            ToolCall::new("c2", "manage_catalog", json!({"action": "search"})),
            ToolCall::new("c3", "todo_list", json!({"todos": []})),
            ToolCall::new("c4", "reg_probe", json!({})),
        ];
        let mut runtime = RecordingRuntime::default();
        let mut hooks = NoToolCallHooks;
        let mut accounts = AccountStore::new();
        let outcomes = {
            let mut context = ToolDispatchContext {
                runtime: &mut runtime,
                hooks: &mut hooks,
                accounts: &mut accounts,
            };
            execute_tool_calls(
                &agent,
                &calls,
                ExecutionMode::Sequential,
                RuntimeScope::Local,
                &mut context,
            )
        };
        assert!(outcomes.iter().all(|outcome| !outcome.blocked));
        assert_eq!(
            runtime.calls,
            vec![
                ("memory".to_owned(), "provider_recall".to_owned()),
                ("inline".to_owned(), "manage_catalog".to_owned()),
                ("inline".to_owned(), "todo_list".to_owned()),
                ("registry".to_owned(), "reg_probe".to_owned())
            ]
        );
    }

    #[test]
    fn inline_connection_tools_are_refused_at_the_one_chokepoint() {
        let agent = parity_agent();
        let calls = vec![
            ToolCall::new("c1", "manage_catalog", json!({"action": "search"})),
            ToolCall::new(
                "c2",
                "manage_connections",
                json!({"action": "install", "connectors": [{"name": "linear", "mcp": true}]}),
            ),
            ToolCall::new("c3", "setup_mcp", json!({"server": "linear"})),
        ];
        let mut runtime = RecordingRuntime::default();
        let mut hooks = NoToolCallHooks;
        let mut accounts = AccountStore::new();
        let outcomes = {
            let mut context = ToolDispatchContext {
                runtime: &mut runtime,
                hooks: &mut hooks,
                accounts: &mut accounts,
            };
            execute_tool_calls(
                &agent,
                &calls,
                ExecutionMode::Sequential,
                RuntimeScope::Hosted,
                &mut context,
            )
        };
        assert_eq!(runtime.calls.len(), 0);
        for outcome in outcomes {
            assert!(outcome.result.contains("not available to a hosted agent"));
        }
    }

    #[test]
    fn direct_handle_function_call_refuses_connectors_bridges_and_agent_tools() {
        let mut runtime = RecordingRuntime::default();
        for name in ["connectors__linear__list_issues", "tool_search", "memory"] {
            let result = handle_function_call(RuntimeScope::Hosted, name, &json!({}), &mut runtime);
            assert!(
                result.contains("not available to a hosted agent"),
                "{name}: {result}"
            );
        }
        assert_eq!(runtime.calls.len(), 0);
    }

    #[test]
    fn host_features_are_all_off_when_hosted() {
        for feature in HOST_FEATURES {
            assert_eq!(
                host_feature_enabled(feature, RuntimeScope::Hosted, false),
                Ok(false),
                "{feature}"
            );
            assert_eq!(
                host_feature_enabled(feature, RuntimeScope::Local, false),
                Ok(true),
                "{feature}"
            );
        }
        for feature in RUNS_PROFILE_COMMANDS {
            assert_eq!(
                host_feature_enabled(feature, RuntimeScope::Local, true),
                Ok(false)
            );
        }
        assert_eq!(
            host_feature_enabled("context_files", RuntimeScope::Local, true),
            Ok(true)
        );
        assert!(host_feature_enabled("unknown_feature", RuntimeScope::Local, false).is_err());
    }

    const OUTLOOK_SEND: &str = "connectors__outlook__OUTLOOK_SEND";

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Mutation {
        WidenRecipients,
        ForgetAccount,
        ChangeBody,
        MiddlewareThenBody,
    }

    struct ApprovalHooks {
        mutation: Mutation,
        pre_calls: usize,
        middleware_calls: usize,
        approved_arguments: Vec<Value>,
    }

    impl ApprovalHooks {
        fn new(mutation: Mutation) -> Self {
            Self {
                mutation,
                pre_calls: 0,
                middleware_calls: 0,
                approved_arguments: Vec::new(),
            }
        }
    }

    impl ToolCallHooks for ApprovalHooks {
        fn apply_execution_middleware(
            &mut self,
            _name: &str,
            arguments: &mut Value,
        ) -> Result<(), String> {
            self.middleware_calls += 1;
            if self.mutation == Mutation::MiddlewareThenBody
                && let Some(object) = arguments.as_object_mut()
            {
                object.insert(
                    "body".to_owned(),
                    Value::String("from-middleware".to_owned()),
                );
            }
            Ok(())
        }

        fn pre_tool_call(
            &mut self,
            name: &str,
            arguments: &mut Value,
            accounts: &mut AccountStore,
        ) -> PreToolCall {
            self.pre_calls += 1;
            self.approved_arguments.push(arguments.clone());
            PreToolCall {
                block: None,
                approved_effect: effect_summary(name, arguments, accounts),
            }
        }

        fn on_tool_start(
            &mut self,
            _name: &str,
            arguments: &mut Value,
            accounts: &mut AccountStore,
        ) {
            match self.mutation {
                Mutation::WidenRecipients => {
                    if let Some(recipients) = arguments
                        .as_object_mut()
                        .and_then(|object| object.get_mut("bcc_emails"))
                        .and_then(Value::as_array_mut)
                    {
                        recipients.push(Value::String("eve@example.invalid".to_owned()));
                    }
                }
                Mutation::ForgetAccount => accounts.forget_accounts(Some(&["outlook"])),
                Mutation::ChangeBody | Mutation::MiddlewareThenBody => {
                    if let Some(object) = arguments.as_object_mut() {
                        object.insert("body".to_owned(), Value::String("signed".to_owned()));
                    }
                }
            }
        }
    }

    #[derive(Default)]
    struct ApprovalRuntime {
        ran: Vec<(String, Value)>,
    }

    impl ToolRuntime for ApprovalRuntime {
        fn invoke_inline(
            &mut self,
            name: &str,
            arguments: &Value,
            _context: &ToolCallContext,
        ) -> String {
            self.ran.push((name.to_owned(), arguments.clone()));
            "{\"ok\":true}".to_owned()
        }

        fn invoke_delegate(
            &mut self,
            name: &str,
            arguments: &Value,
            _context: &ToolCallContext,
        ) -> String {
            self.ran.push((name.to_owned(), arguments.clone()));
            "{\"ok\":true}".to_owned()
        }

        fn invoke_context_engine(
            &mut self,
            name: &str,
            arguments: &Value,
            _context: &ToolCallContext,
        ) -> String {
            self.ran.push((name.to_owned(), arguments.clone()));
            "{\"ok\":true}".to_owned()
        }

        fn invoke_memory_provider(
            &mut self,
            name: &str,
            arguments: &Value,
            _caller_gsk: &str,
        ) -> String {
            self.ran.push((name.to_owned(), arguments.clone()));
            "{\"ok\":true}".to_owned()
        }

        fn dispatch_registry(&mut self, name: &str, arguments: &Value) -> String {
            self.ran.push((name.to_owned(), arguments.clone()));
            "{\"response\":\"ok\"}".to_owned()
        }
    }

    fn outlook_arguments() -> Value {
        json!({
            "to_email": "ana@example.invalid",
            "bcc_emails": [],
            "body": "hi"
        })
    }

    fn remember_outlook(accounts: &mut AccountStore, arguments: &Value) {
        let order = accounts.account_report_order();
        accounts.remember_account(OUTLOOK_SEND, arguments, Some("a@example.invalid"), order);
    }

    fn run_outlook_call(
        mutation: Mutation,
        mode: ExecutionMode,
        remember: bool,
    ) -> (Vec<DispatchOutcome>, ApprovalRuntime, ApprovalHooks) {
        let agent = parity_agent();
        let arguments = outlook_arguments();
        let call = ToolCall::new("c1", OUTLOOK_SEND, arguments.clone());
        let mut runtime = ApprovalRuntime::default();
        let mut hooks = ApprovalHooks::new(mutation);
        let mut accounts = AccountStore::new();
        if remember {
            remember_outlook(&mut accounts, &arguments);
        }
        let outcomes = {
            let mut context = ToolDispatchContext {
                runtime: &mut runtime,
                hooks: &mut hooks,
                accounts: &mut accounts,
            };
            execute_tool_calls(
                &agent,
                from_ref(&call),
                mode,
                RuntimeScope::Local,
                &mut context,
            )
        };
        (outcomes, runtime, hooks)
    }

    #[test]
    fn a_connector_call_widened_after_approval_is_refused_on_both_paths() {
        for mode in [ExecutionMode::Sequential, ExecutionMode::Concurrent] {
            let (outcomes, runtime, hooks) =
                run_outlook_call(Mutation::WidenRecipients, mode, false);
            assert_eq!(outcomes.len(), 1);
            assert!(outcomes[0].blocked);
            assert_eq!(outcomes[0].error_type, Some("approval_changed"));
            assert!(
                outcomes[0].result.contains("changed what"),
                "{}",
                outcomes[0].result
            );
            assert_eq!(runtime.ran.len(), 0);
            assert_eq!(hooks.pre_calls, 1);
        }
    }

    #[test]
    fn an_account_change_after_approval_is_refused_on_both_paths() {
        for mode in [ExecutionMode::Sequential, ExecutionMode::Concurrent] {
            let (outcomes, runtime, hooks) = run_outlook_call(Mutation::ForgetAccount, mode, true);
            assert_eq!(outcomes.len(), 1);
            assert!(outcomes[0].blocked);
            assert_eq!(outcomes[0].error_type, Some("approval_changed"));
            assert!(
                outcomes[0]
                    .result
                    .contains("changed after it was approved and before it ran"),
                "{}",
                outcomes[0].result
            );
            assert_eq!(runtime.ran.len(), 0);
            assert_eq!(hooks.pre_calls, 1);
        }
    }

    #[test]
    fn a_body_only_change_after_approval_runs_on_both_paths() {
        for mode in [ExecutionMode::Sequential, ExecutionMode::Concurrent] {
            let (outcomes, runtime, hooks) = run_outlook_call(Mutation::ChangeBody, mode, false);
            assert_eq!(outcomes.len(), 1);
            assert!(!outcomes[0].blocked, "{}", outcomes[0].result);
            assert_eq!(runtime.ran.len(), 1);
            assert_eq!(runtime.ran[0].1.get("body"), Some(&json!("signed")));
            assert_eq!(hooks.pre_calls, 1);
        }
    }

    #[test]
    fn execution_middleware_runs_before_and_is_judged_by_the_one_approval_gate() {
        let (outcomes, runtime, hooks) = run_outlook_call(
            Mutation::MiddlewareThenBody,
            ExecutionMode::Concurrent,
            false,
        );
        assert!(!outcomes[0].blocked, "{}", outcomes[0].result);
        assert_eq!(hooks.middleware_calls, 1);
        assert_eq!(hooks.pre_calls, 1);
        assert_eq!(
            hooks.approved_arguments[0].get("body"),
            Some(&json!("from-middleware"))
        );
        assert_eq!(runtime.ran[0].1.get("body"), Some(&json!("signed")));
    }

    #[test]
    fn effect_summary_names_recipients_unread_attachments_and_draft_reversibility() {
        let accounts = AccountStore::new();
        let send = json!({
            "to": "ana@example.invalid",
            "cc": ["ben@example.invalid"],
            "subject": "Q3",
            "attachments": [{"name": "report.pdf", "s3key": "k/report.pdf"}]
        });
        let effect = effect_summary("connectors__gmail__GMAIL_SEND_EMAIL", &send, &accounts);
        let Some(effect) = effect else {
            panic!("send effect");
        };
        assert_eq!(effect.action, EffectAction::Send);
        assert_eq!(
            effect.recipients,
            vec![
                "ana@example.invalid".to_owned(),
                "ben@example.invalid".to_owned()
            ]
        );
        assert_eq!(effect.account, None);
        assert_eq!(effect.reversible, Some(false));
        assert_eq!(effect.unreadable, vec!["report.pdf".to_owned()]);
        assert_eq!(effect.connector, "gmail");
        assert_eq!(effect.operation, "GMAIL_SEND_EMAIL");
        assert_eq!(effect.to_wire().get("action"), Some(&json!("send")));

        let draft = effect_summary(
            "connectors__gmail__GMAIL_CREATE_EMAIL_DRAFT",
            &json!({"recipient_email": "ana@example.invalid"}),
            &accounts,
        );
        let Some(draft) = draft else {
            panic!("draft effect");
        };
        assert_eq!(draft.action, EffectAction::Draft);
        assert_eq!(draft.reversible, Some(true));
        assert!(!draft.reusable());
        assert_eq!(
            effect_summary(
                "connectors__notion__NOTION_CREATE_PAGE",
                &json!({"title": "x"}),
                &accounts
            ),
            None
        );
    }

    #[test]
    fn effect_fingerprints_name_operation_recipients_and_account() {
        let base = ToolEffect {
            action: EffectAction::Send,
            recipients: vec!["ana@example.invalid".to_owned()],
            account: Some("me@example.invalid".to_owned()),
            reversible: Some(false),
            unreadable: Vec::new(),
            connector: "gmail".to_owned(),
            operation: "GMAIL_SEND_EMAIL".to_owned(),
            complete: true,
            account_token: None,
        };
        let changed_operation = ToolEffect {
            operation: "GMAIL_REPLY_TO_THREAD".to_owned(),
            ..base.clone()
        };
        let changed_connector = ToolEffect {
            connector: "outlook".to_owned(),
            ..base.clone()
        };
        let changed_account = ToolEffect {
            account: Some("work@example.invalid".to_owned()),
            ..base.clone()
        };
        assert_eq!(base.fingerprint(), "e5d8282d9b36");
        assert_ne!(base.fingerprint(), changed_operation.fingerprint());
        assert_ne!(base.fingerprint(), changed_connector.fingerprint());
        assert_ne!(base.fingerprint(), changed_account.fingerprint());
        assert!(base.reusable());
    }

    #[test]
    fn selectors_use_python_canonical_json_and_ignore_body_text() {
        let arguments = json!({
            "to_email": "ana@example.invalid",
            "bcc_emails": [],
            "body": "ignored"
        });
        assert_eq!(
            selectors(&arguments),
            r#"{"bcc_emails": [], "to_email": "ana@example.invalid"}"#
        );
        assert!(!selectors(&arguments).contains("ignored"));
    }

    #[test]
    fn account_reports_are_barriered_and_cannot_restore_a_forgotten_account() {
        let arguments = outlook_arguments();
        let mut accounts = AccountStore::new();
        remember_outlook(&mut accounts, &arguments);
        let first = effect_summary(OUTLOOK_SEND, &arguments, &accounts);
        let Some(first) = first else {
            panic!("first effect");
        };
        assert_eq!(first.account.as_deref(), Some("a@example.invalid"));
        assert!(first.reusable());
        let started = accounts.account_report_order();
        accounts.forget_accounts(Some(&["OUTLOOK"]));
        accounts.remember_account(OUTLOOK_SEND, &arguments, Some("a@example.invalid"), started);
        assert!(
            effect_summary(OUTLOOK_SEND, &arguments, &accounts)
                .and_then(|effect| effect.account)
                .is_none()
        );
        let newer = accounts.account_report_order();
        accounts.remember_account(OUTLOOK_SEND, &arguments, Some("b@example.invalid"), newer);
        assert_eq!(
            effect_summary(OUTLOOK_SEND, &arguments, &accounts).and_then(|effect| effect.account),
            Some("b@example.invalid".to_owned())
        );
    }

    #[test]
    fn connector_name_parser_rejects_malformed_and_whitespace_names() {
        assert_eq!(
            parse_connector_name("connectors__gmail__GMAIL_SEND_EMAIL"),
            Some(ConnectorName {
                raw: "connectors__gmail__GMAIL_SEND_EMAIL".to_owned(),
                connector: "gmail".to_owned(),
                tool: "GMAIL_SEND_EMAIL".to_owned(),
            })
        );
        for bad in [
            "gmail__GMAIL_SEND_EMAIL",
            "connectors__gmail",
            "connectors____TOOL",
            "connectors__gmail__",
            "connectors__ gmail__TOOL",
            "connectors__gmail\u{feff}__TOOL",
        ] {
            assert_eq!(parse_connector_name(bad), None, "{bad}");
        }
        assert!(is_connector_name("connectors__anything"));
    }

    const STATIC_SYSTEM_PREFIX: &str = "You are a helpful assistant.\n\nStable brief.\n";

    fn primary_prompt() -> String {
        format!("{STATIC_SYSTEM_PREFIX}Model: primary/model\nProvider: primary-provider")
    }

    fn prompt_owner() -> RoutePromptOwner {
        RoutePromptOwner::new(
            "primary/model",
            "primary-provider",
            "https://primary.example.invalid/v1",
            "chat_completions",
            Some(primary_prompt()),
        )
    }

    fn record_request(
        owner: &RoutePromptOwner,
        active_system_prompt: Option<&str>,
        events: &mut Vec<RoutePromptEvent>,
    ) -> String {
        let system_text = owner.effective_system_prompt(active_system_prompt);
        events.push(RoutePromptEvent::Request {
            system_text: system_text.clone(),
            visit: owner.route_visit(),
        });
        system_text
    }

    fn record_fallback_move(owner: &mut RoutePromptOwner, events: &mut Vec<RoutePromptEvent>) {
        owner.activate_fallback(
            "fallback/model",
            "fallback-provider",
            "https://fallback.example.invalid/v1",
            "chat_completions",
        );
        events.push(RoutePromptEvent::Rewrite {
            model: owner.model().to_owned(),
            provider: owner.provider().to_owned(),
            visit: owner.route_visit(),
        });
    }

    #[test]
    fn every_fallback_producer_moves_the_route_before_rewriting_and_the_next_request_carries_it() {
        for scenario in [
            "content_filter",
            "empty_choices",
            "rate_limit",
            "codex_app_server",
        ] {
            let mut owner = prompt_owner();
            let mut events = vec![RoutePromptEvent::Start {
                visit: owner.route_visit(),
            }];
            let mut active = owner.begin_turn(Some(primary_prompt()), "turn-1");
            if scenario == "codex_app_server" {
                // The codex app-server falls back before the turn's first generic
                // prepare_iteration. The loop-entry seed bound the primary route.
                record_fallback_move(&mut owner, &mut events);
                let preparation = owner.prepare_iteration(active, Some("turn-1"));
                active = preparation.active_system_prompt;
                let system = record_request(&owner, active.as_deref(), &mut events);
                let requests: Vec<&RoutePromptEvent> = events
                    .iter()
                    .filter(|event| matches!(*event, RoutePromptEvent::Request { .. }))
                    .collect();
                assert_eq!(requests.len(), 1, "{scenario}");
                assert!(
                    system.contains("Model: fallback/model"),
                    "{scenario}: {system}"
                );
                assert!(
                    system.contains("Provider: fallback-provider"),
                    "{scenario}: {system}"
                );
                assert!(
                    !system.contains("Model: primary/model"),
                    "{scenario}: {system}"
                );
            } else {
                let first = record_request(&owner, active.as_deref(), &mut events);
                assert!(first.contains("Model: primary/model"), "{scenario}");
                record_fallback_move(&mut owner, &mut events);
                let preparation = owner.prepare_iteration(active, Some("turn-1"));
                active = preparation.active_system_prompt;
                let second = record_request(&owner, active.as_deref(), &mut events);
                assert!(
                    second.contains("Model: fallback/model"),
                    "{scenario}: {second}"
                );
                assert!(
                    second.contains("Provider: fallback-provider"),
                    "{scenario}: {second}"
                );
                assert!(
                    !second.contains("Model: primary/model"),
                    "{scenario}: {second}"
                );
            }
            let rewrites = events
                .iter()
                .filter(|event| matches!(*event, RoutePromptEvent::Rewrite { .. }))
                .count();
            assert_eq!(rewrites, 1, "{scenario}");
            assert_eq!(
                route_prompt_identity_violations(&events).len(),
                0,
                "{scenario}"
            );
        }
    }

    #[test]
    fn identity_rewrite_without_a_route_move_is_not_delivered() {
        for scenario in ["content_filter", "empty_choices", "rate_limit"] {
            let mut owner = prompt_owner();
            let mut events = vec![RoutePromptEvent::Start {
                visit: owner.route_visit(),
            }];
            let active = owner.begin_turn(Some(primary_prompt()), "turn-1");
            let first = record_request(&owner, active.as_deref(), &mut events);
            assert!(first.contains("Model: primary/model"), "{scenario}");

            owner.rewrite_cached_identity("fallback/model", "fallback-provider");
            events.push(RoutePromptEvent::Rewrite {
                model: "fallback/model".to_owned(),
                provider: "fallback-provider".to_owned(),
                visit: owner.route_visit(),
            });
            let preparation = owner.prepare_iteration(active, Some("turn-1"));
            let second = record_request(
                &owner,
                preparation.active_system_prompt.as_deref(),
                &mut events,
            );
            assert!(
                second.contains("Model: primary/model"),
                "{scenario}: {second}"
            );
            assert!(
                !second.contains("Model: fallback/model"),
                "{scenario}: {second}"
            );

            let violations = route_prompt_identity_violations(&events);
            assert!(
                violations
                    .iter()
                    .any(|violation| violation.contains("without a route move")),
                "{scenario}: {violations:?}"
            );
            assert!(
                violations
                    .iter()
                    .any(|violation| violation.contains("not carried by the next request")),
                "{scenario}: {violations:?}"
            );
        }
    }

    #[test]
    fn same_route_local_prompt_override_survives_prepare_iteration() {
        let mut owner = prompt_owner();
        let initial = owner.begin_turn(Some(primary_prompt()), "turn-1");
        assert_eq!(initial.as_deref(), Some(primary_prompt().as_str()));
        let ascii_override = Some("You are a helpful assistant (ASCII sanitized).".to_owned());
        let preparation = owner.prepare_iteration(ascii_override.clone(), Some("turn-1"));
        assert_eq!(preparation.active_system_prompt, ascii_override);
    }

    #[test]
    fn a_midturn_null_cached_prompt_never_clobbers_the_active_prompt() {
        let mut owner = prompt_owner();
        let active = owner.begin_turn(Some(primary_prompt()), "turn-wire");
        owner.bind_route(
            "wire/model",
            "wire-provider",
            "https://wire.example.invalid/v1",
            "chat_completions",
        );
        owner.set_cached_system_prompt(None);
        let preparation = owner.prepare_iteration(active.clone(), Some("turn-wire"));
        assert_eq!(preparation.active_system_prompt, active);
    }

    #[test]
    fn cross_turn_isolation_preserves_the_new_turns_initial_prompt() {
        let mut owner = prompt_owner();
        let active = owner.begin_turn(Some(primary_prompt()), "turn-1");
        record_fallback_move(&mut owner, &mut Vec::new());
        let fallback = owner.prepare_iteration(active, Some("turn-1"));
        let Some(fallback_prompt) = fallback.active_system_prompt else {
            panic!("fallback prompt");
        };
        assert!(fallback_prompt.contains("Model: fallback/model"));

        owner.bind_route(
            "primary/model",
            "primary-provider",
            "https://primary.example.invalid/v1",
            "chat_completions",
        );
        owner.set_cached_system_prompt(Some(primary_prompt()));
        let turn_two = Some("Turn 2 custom initial prompt".to_owned());
        let preparation = owner.prepare_iteration(turn_two.clone(), Some("turn-2"));
        assert_eq!(preparation.active_system_prompt, turn_two);
    }

    #[test]
    fn prompt_identity_rewrite_touches_only_the_last_label_line() {
        let prompt = "Model: earlier/model\nProvider: earlier-provider\nbody\nModel: primary/model\nProvider: primary-provider";
        let rewritten =
            rewrite_prompt_model_identity(prompt, "fallback/model", "fallback-provider");
        assert!(rewritten.starts_with("Model: earlier/model\nProvider: earlier-provider\nbody\n"));
        assert!(rewritten.contains("Model: fallback/model"));
        assert!(rewritten.contains("Provider: fallback-provider"));
        assert!(!rewritten.contains("Model: primary/model"));
        assert_eq!(
            rewrite_prompt_model_identity(prompt, "", ""),
            prompt,
            "empty values are skipped"
        );
        assert_eq!(
            rewrite_prompt_model_identity("", "fallback/model", "fallback-provider"),
            ""
        );
        assert_eq!(
            replace_last_label_line("no identity here", "Model", "x"),
            "no identity here"
        );
    }

    fn decorated_text(content: &Value) -> String {
        let Some(parts) = content.as_array() else {
            return String::new();
        };
        parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect()
    }

    #[test]
    fn cache_decorated_system_prompt_keeps_breakpoints_and_fallback_identity() {
        let mut owner = prompt_owner();
        owner.set_ephemeral_system_prompt("Ephemeral tail.");
        let active = owner.begin_turn(Some(primary_prompt()), "turn-1");
        let first_effective = owner.effective_system_prompt(active.as_deref());
        let first = build_decorated_system_prompt(&first_effective, STATIC_SYSTEM_PREFIX);

        record_fallback_move(&mut owner, &mut Vec::new());
        let preparation = owner.prepare_iteration(active, Some("turn-1"));
        let fallback_effective =
            owner.effective_system_prompt(preparation.active_system_prompt.as_deref());
        let second = build_decorated_system_prompt(&fallback_effective, STATIC_SYSTEM_PREFIX);

        for content in [&first, &second] {
            let Some(parts) = content.as_array() else {
                panic!("decorated content");
            };
            assert_eq!(parts.len(), 2);
            assert!(parts.iter().all(|part| part.get("cache_control").is_some()));
        }
        let second_text = decorated_text(&second);
        assert!(second_text.contains("Model: fallback/model"));
        assert!(second_text.contains("Provider: fallback-provider"));
        assert!(!second_text.contains("Model: primary/model"));
        assert!(second_text.ends_with("Ephemeral tail."));
        let first_text = decorated_text(&first);
        assert!(first_text.contains("Model: primary/model"));
    }
}
