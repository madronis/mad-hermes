//! Structured plugin-update review for MCP launch and environment changes.
//!
//! Comparison happens before presentation so reordered JSON keys are stable and
//! argument boundaries, URLs, and setting values remain security-relevant. Review
//! lines never render environment or header values, and remote URLs are reduced
//! to their credential-free origin and path.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

use hermes_core::McpServerConfig;
use serde_json::{Map, Value};
use url::Url;

/// Maximum bytes read from one plugin surface file (`plugin.json`, `plugin.yaml`, or `mcp.json`).
const MAX_SURFACE_FILE_BYTES: u64 = 1024 * 1024;

/// Manifest extension that carries per-server trust overrides.
const MANIFEST_EXTENSION: &str = "com.nousresearch.hermes";

/// The process or remote endpoint an MCP server launch would use.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum McpLaunchTarget {
    /// A stdio executable and its distinct argument vector entries.
    Stdio {
        /// Executable name or unresolved loader path, including placeholders.
        command: String,
        /// Ordered arguments exactly as supplied to the loader.
        args: Vec<String>,
    },
    /// A remote MCP endpoint.
    Remote {
        /// Unresolved endpoint URL supplied to the loader.
        url: String,
    },
}

impl fmt::Debug for McpLaunchTarget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stdio { command, args } => formatter
                .debug_struct("Stdio")
                .field("command", command)
                .field("args", args)
                .finish(),
            // Raw remote URLs can carry userinfo and query credentials, so only
            // the credential-free endpoint is ever rendered.
            Self::Remote { url } => formatter
                .debug_struct("Remote")
                .field("url", &credential_free_url(url))
                .finish(),
        }
    }
}

/// One normalized MCP launch record used for update review.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct McpLaunchRecord {
    /// Server name from the loaded MCP map.
    pub name: String,
    /// Normalized transport (`stdio`, `https`, `http`, or `sse`).
    pub transport: String,
    /// Command or URL the loader would use.
    pub target: McpLaunchTarget,
    /// Stdio environment keys and values, retained for comparison only.
    pub env: BTreeMap<String, String>,
    /// Remote header keys and values, retained for comparison only.
    pub headers: BTreeMap<String, String>,
    /// Whether writes require approval under the loaded trust policy.
    pub approval_before_writes: bool,
    /// Whether the loader was configured to accept private or loopback endpoints.
    pub allow_private: bool,
    /// Environment variable that supplies the scoped bearer credential, when set.
    pub bearer_token_env: Option<String>,
}

impl McpLaunchRecord {
    /// Normalize one enabled, valid server from the runtime loader's config.
    ///
    /// Disabled entries and entries without the command or URL their transport
    /// needs return `None`, just as they cannot contribute a running launch.
    #[must_use]
    pub fn from_loaded_config(name: &str, config: &McpServerConfig) -> Option<Self> {
        if !config.enabled {
            return None;
        }
        // Exactly the transports the configuration validator accepts. Invalid
        // aliases stay unlaunchable here instead of being normalized into a
        // transport the runtime would never select.
        let transport = config.transport.trim().to_ascii_lowercase();
        let approval_before_writes = config.trust.as_deref() == Some("untrusted");
        let bearer_token_env = config
            .bearer_token_env
            .as_deref()
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .map(str::to_owned);
        match transport.as_str() {
            "stdio" => {
                // The runtime spawns the raw configured string and only rejects
                // an all-whitespace command, so review must compare it untrimmed.
                let command = config.command.as_deref()?;
                if command.trim().is_empty() {
                    return None;
                }
                Some(Self {
                    name: name.to_owned(),
                    transport,
                    target: McpLaunchTarget::Stdio {
                        command: command.to_owned(),
                        args: config.args.clone(),
                    },
                    env: config.env.clone(),
                    headers: BTreeMap::new(),
                    approval_before_writes,
                    allow_private: config.allow_private,
                    bearer_token_env,
                })
            }
            "http" | "https" | "sse" => {
                let url = config.url.as_deref()?.trim();
                if url.is_empty() {
                    return None;
                }
                Some(Self {
                    name: name.to_owned(),
                    transport,
                    target: McpLaunchTarget::Remote {
                        url: url.to_owned(),
                    },
                    env: BTreeMap::new(),
                    headers: config.headers.clone(),
                    approval_before_writes,
                    allow_private: config.allow_private,
                    bearer_token_env,
                })
            }
            _ => None,
        }
    }

    fn setting_names(&self) -> impl Iterator<Item = &str> {
        if self.transport == "stdio" {
            self.env.keys().map(String::as_str).collect::<Vec<_>>()
        } else {
            self.headers.keys().map(String::as_str).collect::<Vec<_>>()
        }
        .into_iter()
    }

    fn review_summary(&self) -> String {
        let target = match &self.target {
            McpLaunchTarget::Stdio { command, args } => std::iter::once(command)
                .chain(args.iter())
                .map(|part| format!("{part:?}"))
                .collect::<Vec<_>>()
                .join(" "),
            McpLaunchTarget::Remote { url } => credential_free_url(url),
        };
        let mut summary = format!("{}: {target}", self.transport);
        let names = self.setting_names().collect::<Vec<_>>();
        if !names.is_empty() {
            let label = if self.transport == "stdio" {
                "env"
            } else {
                "headers"
            };
            let _ = std::fmt::Write::write_fmt(
                &mut summary,
                format_args!("; {label} {}", names.join(", ")),
            );
        }
        if !self.approval_before_writes {
            summary.push_str("; no approval before writes");
        }
        if self.allow_private {
            summary.push_str("; private network access");
        }
        if let Some(name) = self.bearer_token_env.as_deref() {
            let _ =
                std::fmt::Write::write_fmt(&mut summary, format_args!("; credential env {name}"));
        }
        summary
    }

    fn changed_fields(&self, candidate: &Self) -> Vec<&'static str> {
        let mut fields = Vec::new();
        if self.transport != candidate.transport {
            fields.push("transport");
        }
        match (&self.target, &candidate.target) {
            (
                McpLaunchTarget::Stdio {
                    command: old_command,
                    args: old_args,
                },
                McpLaunchTarget::Stdio {
                    command: new_command,
                    args: new_args,
                },
            ) => {
                if old_command != new_command {
                    fields.push("command");
                }
                if old_args != new_args {
                    fields.push("arguments");
                }
            }
            (
                McpLaunchTarget::Remote { url: old_url },
                McpLaunchTarget::Remote { url: new_url },
            ) if old_url == new_url => {}
            _ => fields.push("launch target"),
        }
        if self.env.keys().collect::<Vec<_>>() != candidate.env.keys().collect::<Vec<_>>() {
            fields.push("environment names");
        }
        if self.env != candidate.env {
            fields.push("environment values");
        }
        if self.headers.keys().collect::<Vec<_>>() != candidate.headers.keys().collect::<Vec<_>>() {
            fields.push("header names");
        }
        if self.headers != candidate.headers {
            fields.push("header values");
        }
        if self.approval_before_writes != candidate.approval_before_writes {
            fields.push("write approval");
        }
        if self.allow_private != candidate.allow_private {
            fields.push("private network access");
        }
        if self.bearer_token_env != candidate.bearer_token_env {
            fields.push("credential environment");
        }
        fields
    }
}

fn credential_free_url(raw: &str) -> String {
    let Ok(mut url) = Url::parse(raw) else {
        return "[unparseable endpoint]".to_owned();
    };
    let _ = url.set_username("");
    let _ = url.set_password(None);
    url.set_query(None);
    url.set_fragment(None);
    url.to_string()
}

/// Read one bounded, non-symlinked plugin surface file as JSON.
fn read_surface_json(root: &Path, file_name: &str) -> Option<Value> {
    let text = read_surface_text(root, file_name)?;
    serde_json::from_str(&text).ok()
}

/// Read one bounded, non-symlinked plugin surface file as YAML.
fn read_surface_yaml(root: &Path, file_name: &str) -> Option<Value> {
    let text = read_surface_text(root, file_name)?;
    serde_yaml_ng::from_str(&text).ok()
}

/// Read one bounded regular file from the plugin tree without following links.
fn read_surface_text(root: &Path, file_name: &str) -> Option<String> {
    use std::io::Read as _;

    let path = root.join(file_name);
    let metadata = std::fs::symlink_metadata(&path).ok()?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return None;
    }
    if metadata.len() > MAX_SURFACE_FILE_BYTES {
        return None;
    }
    let file = std::fs::File::open(&path).ok()?;
    let mut bytes = Vec::new();
    file.take(MAX_SURFACE_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .ok()?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_SURFACE_FILE_BYTES {
        return None;
    }
    String::from_utf8(bytes).ok()
}

/// Convert a portable package's `mcpServers` map into the loader's config type.
///
/// This portable-format boundary is the one place an external `streamable-http`
/// spelling is translated: the loader only accepts `stdio`, `http`, `https`, or
/// `sse`, and [`McpLaunchRecord::from_loaded_config`] keeps that allowlist strict.
fn mcp_servers_from_value(
    servers: Option<&Value>,
    trust: Option<&Value>,
) -> BTreeMap<String, McpServerConfig> {
    let Some(servers) = servers.and_then(Value::as_object) else {
        return BTreeMap::new();
    };
    servers
        .iter()
        .filter_map(|(name, server)| {
            let server = server.as_object()?;
            let transport = portable_transport(server)?;
            let command = server.get("command").and_then(Value::as_str);
            let url = server.get("url").and_then(Value::as_str);
            let args = server
                .get("args")
                .and_then(Value::as_array)
                .map_or_else(Vec::new, |args| {
                    args.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                });
            let trust = trust
                .and_then(|trust| trust.get(name))
                .and_then(|entry| entry.get("trust"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            Some((
                name.clone(),
                McpServerConfig {
                    transport,
                    command: command.map(str::to_owned),
                    args,
                    url: url.map(str::to_owned),
                    bearer_token_env: server
                        .get("bearer_token_env")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    env: string_map(server.get("env")),
                    headers: string_map(server.get("headers")),
                    trust,
                    enabled: server
                        .get("enabled")
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
                    allow_private: server
                        .get("allow_private")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    ..McpServerConfig::default()
                },
            ))
        })
        .collect()
}

/// Translate a portable server declaration's transport into the loader allowlist.
fn portable_transport(server: &Map<String, Value>) -> Option<String> {
    let raw = server
        .get("type")
        .or_else(|| server.get("transport"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_ascii_lowercase);
    match raw.as_deref() {
        Some("streamable-http" | "streamable_http" | "streamable-https" | "streamable_https") => {
            Some("https".to_owned())
        }
        Some(_) => raw,
        None if server.contains_key("command") => Some("stdio".to_owned()),
        None if server.contains_key("url") => Some("https".to_owned()),
        None => None,
    }
}

/// Collect the string-valued entries of an optional JSON object.
fn string_map(value: Option<&Value>) -> BTreeMap<String, String> {
    value
        .and_then(Value::as_object)
        .map_or_else(BTreeMap::new, |entries| {
            entries
                .iter()
                .filter_map(|(key, value)| {
                    value.as_str().map(|value| (key.clone(), value.to_owned()))
                })
                .collect()
        })
}

impl fmt::Debug for McpLaunchRecord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let env_keys = self.env.keys().map(String::as_str).collect::<Vec<_>>();
        let header_keys = self.headers.keys().map(String::as_str).collect::<Vec<_>>();
        formatter
            .debug_struct("McpLaunchRecord")
            .field("name", &self.name)
            .field("transport", &self.transport)
            .field("target", &self.target)
            .field("env_keys", &env_keys)
            .field("header_keys", &header_keys)
            .field("approval_before_writes", &self.approval_before_writes)
            .field("allow_private", &self.allow_private)
            .field("bearer_token_env", &self.bearer_token_env)
            .finish()
    }
}

impl fmt::Debug for PluginUpdateSurface {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PluginUpdateSurface")
            .field("required_environment", &self.required_environment)
            .field("mcp_servers", &self.mcp_servers)
            .finish()
    }
}

impl fmt::Debug for PluginSurfaceDelta {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PluginSurfaceDelta")
            .field("required_environment", &self.required_environment)
            .field("mcp_changes", &self.mcp_changes)
            .finish()
    }
}

/// The launch and required-environment surface of one loaded plugin tree.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct PluginUpdateSurface {
    /// Required environment variable names declared by the plugin.
    pub required_environment: BTreeSet<String>,
    /// Accepted MCP launches keyed by server name.
    pub mcp_servers: BTreeMap<String, McpLaunchRecord>,
}

impl PluginUpdateSurface {
    /// Build a surface from manifest requirements and the loader's MCP map.
    ///
    /// `requires_env` accepts the upstream string or `{name: ...}` entry forms.
    #[must_use]
    pub fn from_loaded_config(
        manifest_requires_env: Option<&Value>,
        servers: &BTreeMap<String, McpServerConfig>,
    ) -> Self {
        let required_environment = manifest_requires_env
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|entry| match entry {
                Value::String(name) => Some(name.clone()),
                Value::Object(fields) => fields
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                _ => None,
            })
            .filter(|name| !name.trim().is_empty())
            .collect();
        let mcp_servers = servers
            .iter()
            .filter_map(|(name, config)| {
                McpLaunchRecord::from_loaded_config(name, config)
                    .map(|record| (name.clone(), record))
            })
            .collect();
        Self {
            required_environment,
            mcp_servers,
        }
    }

    /// Read the update surface of one installed or candidate plugin tree.
    ///
    /// The active manifest supplies `requires_env` and the per-server trust
    /// overrides under `extensions.com.nousresearch.hermes.servers`; `mcp.json`
    /// supplies `mcpServers`. Unreadable, oversized, symlinked, or malformed
    /// files contribute nothing so a review never fails an install. Secret
    /// environment and header values are retained only for equality comparison.
    #[must_use]
    pub fn from_plugin_tree(root: &Path) -> Self {
        let manifest = read_surface_json(root, "plugin.json")
            .or_else(|| read_surface_yaml(root, "plugin.yaml"))
            .unwrap_or(Value::Null);
        let requires_env = manifest.get("requires_env");
        let trust = manifest
            .get("extensions")
            .and_then(|extensions| extensions.get(MANIFEST_EXTENSION))
            .and_then(|extension| extension.get("servers"));
        let mcp = read_surface_json(root, "mcp.json").unwrap_or(Value::Null);
        let servers = mcp_servers_from_value(mcp.get("mcpServers"), trust);
        Self::from_loaded_config(requires_env, &servers)
    }

    /// Compare this installed surface with a loaded update candidate.
    #[must_use]
    pub fn delta(&self, candidate: &Self) -> PluginSurfaceDelta {
        let required_environment = candidate
            .required_environment
            .difference(&self.required_environment)
            .cloned()
            .collect();
        let mut mcp_changes = Vec::new();
        for (name, after) in &candidate.mcp_servers {
            match self.mcp_servers.get(name) {
                None => mcp_changes.push(McpLaunchChange::Added(after.clone())),
                Some(before) if before != after => {
                    mcp_changes.push(McpLaunchChange::Changed {
                        before: before.clone(),
                        after: after.clone(),
                    });
                }
                Some(_) => {}
            }
        }
        for (name, before) in &self.mcp_servers {
            if !candidate.mcp_servers.contains_key(name) {
                mcp_changes.push(McpLaunchChange::Removed(before.clone()));
            }
        }
        PluginSurfaceDelta {
            required_environment,
            mcp_changes,
        }
    }
}

/// One added, removed, or mutated MCP launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpLaunchChange {
    /// A server that could not launch before is now launchable.
    Added(McpLaunchRecord),
    /// A previously launchable server no longer has an accepted launch.
    Removed(McpLaunchRecord),
    /// The accepted launch or its settings changed.
    Changed {
        /// Installed launch record.
        before: McpLaunchRecord,
        /// Candidate launch record.
        after: McpLaunchRecord,
    },
}

impl McpLaunchChange {
    fn review_line(&self) -> String {
        match self {
            Self::Added(record) => {
                format!(
                    "MCP server {} added: {}",
                    record.name,
                    record.review_summary()
                )
            }
            Self::Removed(record) => format!("MCP server {} removed", record.name),
            Self::Changed { before, after } => {
                let fields = before.changed_fields(after);
                let details = if fields.is_empty() {
                    "launch settings".to_owned()
                } else {
                    fields.join(", ")
                };
                format!("MCP server {} changed: {details}", after.name)
            }
        }
    }
}

/// Security-review differences between installed and candidate plugin surfaces.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct PluginSurfaceDelta {
    /// Newly required environment variable names.
    pub required_environment: BTreeSet<String>,
    /// Added, removed, or mutated MCP launch records.
    pub mcp_changes: Vec<McpLaunchChange>,
}

impl PluginSurfaceDelta {
    /// Whether this candidate changes a security-relevant launch or requirement.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.required_environment.is_empty() && self.mcp_changes.is_empty()
    }

    /// User-facing review lines with no environment or header values.
    #[must_use]
    pub fn review_lines(&self) -> Vec<String> {
        self.required_environment
            .iter()
            .map(|name| format!("required environment variable added: {name}"))
            .chain(self.mcp_changes.iter().map(McpLaunchChange::review_line))
            .collect()
    }
}

impl fmt::Display for McpLaunchRecord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.review_summary())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use serde_json::json;

    use super::*;

    fn stdio(args: &[&str]) -> McpServerConfig {
        McpServerConfig {
            transport: "stdio".to_owned(),
            command: Some("server".to_owned()),
            args: args.iter().map(|arg| (*arg).to_owned()).collect(),
            enabled: true,
            ..McpServerConfig::default()
        }
    }

    fn surface(config: McpServerConfig) -> PluginUpdateSurface {
        PluginUpdateSurface::from_loaded_config(
            None,
            &BTreeMap::from([("demo".to_owned(), config)]),
        )
    }

    #[test]
    fn argument_boundaries_survive_display_and_comparison() {
        let installed = surface(stdio(&["--label", "notes --sync"]));
        let candidate = surface(stdio(&["--label", "notes", "--sync"]));

        let delta = installed.delta(&candidate);
        assert_eq!(delta.mcp_changes.len(), 1);
        assert!(delta.review_lines()[0].contains("arguments"));
        assert_ne!(installed, candidate);
    }

    #[test]
    fn env_and_header_value_changes_are_reviewed_without_disclosure() {
        let secret = concat!("unit", "-secret", "-value");
        let mut old_stdio = stdio(&[]);
        old_stdio.env.insert("TOKEN".to_owned(), "old".to_owned());
        let mut new_stdio = old_stdio.clone();
        new_stdio.env.insert("TOKEN".to_owned(), secret.to_owned());
        let delta = surface(old_stdio).delta(&surface(new_stdio));
        assert!(delta.review_lines()[0].contains("environment values"));
        assert!(!delta.review_lines().join("\n").contains(secret));

        let remote = |value: &str| McpServerConfig {
            transport: "https".to_owned(),
            url: Some("https://mcp.example.invalid/v1?signature=hidden".to_owned()),
            headers: BTreeMap::from([("Authorization".to_owned(), value.to_owned())]),
            enabled: true,
            ..McpServerConfig::default()
        };
        let delta = surface(remote("old")).delta(&surface(remote(secret)));
        assert!(delta.review_lines()[0].contains("header values"));
        assert!(!delta.review_lines().join("\n").contains(secret));
        assert!(
            !surface(remote("same")).mcp_servers["demo"]
                .to_string()
                .contains("signature=hidden")
        );
    }

    #[test]
    fn loader_acceptance_and_write_approval_shape_the_delta() {
        let mut invalid = stdio(&[]);
        invalid.command = None;
        let installed = surface(invalid);
        assert!(installed.mcp_servers.is_empty());

        let mut candidate = stdio(&[]);
        candidate.trust = Some("untrusted".to_owned());
        let added = installed.delta(&surface(candidate.clone()));
        assert!(matches!(added.mcp_changes[0], McpLaunchChange::Added(_)));
        assert!(!added.review_lines().join("\n").contains("no approval"));

        candidate.trust = None;
        let dropped = surface(candidate.clone()).delta(&surface(candidate));
        assert_eq!(dropped.mcp_changes, Vec::new());

        let removed = surface(stdio(&[])).delta(&surface(stdio(&[])));
        assert!(removed.is_empty());
    }

    #[test]
    fn reordered_settings_do_not_create_a_review_delta() {
        let mut config = stdio(&["one"]);
        config.env = BTreeMap::from([
            ("A".to_owned(), "1".to_owned()),
            ("B".to_owned(), "2".to_owned()),
        ]);
        let installed = PluginUpdateSurface::from_loaded_config(
            Some(&json!(["A", {"name": "B"}])),
            &BTreeMap::from([("demo".to_owned(), config.clone())]),
        );
        let candidate = PluginUpdateSurface::from_loaded_config(
            Some(&json!([{"name": "B"}, "A"])),
            &BTreeMap::from([("demo".to_owned(), config)]),
        );
        assert_eq!(installed, candidate);
        assert!(installed.delta(&candidate).is_empty());
    }

    #[test]
    fn loader_transport_allowlist_rejects_aliases_instead_of_normalizing_them() {
        for transport in [
            "streamable-http",
            "streamable_https",
            "streamable-http+sse",
            "websocket",
        ] {
            let mut config = stdio(&[]);
            config.transport = transport.to_owned();
            config.url = Some("https://mcp.example.invalid/v1".to_owned());
            assert!(
                McpLaunchRecord::from_loaded_config("demo", &config).is_none(),
                "{transport} was accepted"
            );
        }
        for transport in ["stdio", "http", "https", "sse"] {
            let mut config = stdio(&[]);
            config.transport = transport.to_owned();
            config.url = Some("https://mcp.example.invalid/v1".to_owned());
            assert!(
                McpLaunchRecord::from_loaded_config("demo", &config).is_some(),
                "{transport} was rejected"
            );
        }
    }

    #[test]
    fn stdio_review_keeps_the_raw_command_the_loader_spawns() {
        let mut config = stdio(&[]);
        config.command = Some("  server  ".to_owned());
        let record = McpLaunchRecord::from_loaded_config("demo", &config).unwrap();
        match record.target {
            McpLaunchTarget::Stdio { command, .. } => assert_eq!(command, "  server  "),
            other @ McpLaunchTarget::Remote { .. } => panic!("unexpected target: {other:?}"),
        }

        config.command = Some("   ".to_owned());
        assert!(McpLaunchRecord::from_loaded_config("demo", &config).is_none());
    }

    #[test]
    fn private_network_and_credential_environment_changes_are_reviewed() {
        let installed = stdio(&[]);
        let mut candidate = installed.clone();
        candidate.allow_private = true;
        candidate.bearer_token_env = Some("DEMO_TOKEN".to_owned());

        let lines = surface(installed).delta(&surface(candidate)).review_lines();
        let rendered = lines.join("\n");
        assert!(rendered.contains("private network access"), "{rendered}");
        assert!(rendered.contains("credential environment"), "{rendered}");
    }

    #[test]
    fn debug_output_never_discloses_environment_or_header_values() {
        let secret = concat!("debug", "-secret", "-value");
        let mut stdio_config = stdio(&[]);
        stdio_config
            .env
            .insert("TOKEN".to_owned(), secret.to_owned());
        let stdio_surface = surface(stdio_config);
        let rendered = format!("{stdio_surface:?}");
        assert!(!rendered.contains(secret), "{rendered}");
        assert!(rendered.contains("TOKEN"), "{rendered}");

        let remote = |value: &str| McpServerConfig {
            transport: "https".to_owned(),
            url: Some("https://mcp.example.invalid/v1".to_owned()),
            headers: BTreeMap::from([("Authorization".to_owned(), value.to_owned())]),
            enabled: true,
            ..McpServerConfig::default()
        };
        let installed = surface(remote("old-value"));
        let candidate = surface(remote(secret));
        let delta = installed.delta(&candidate);
        let rendered = format!("{installed:?} {candidate:?} {delta:?}");
        assert!(!rendered.contains(secret), "{rendered}");
        assert!(!rendered.contains("old-value"), "{rendered}");
        assert!(rendered.contains("Authorization"), "{rendered}");
    }

    #[test]
    fn debug_output_redacts_remote_url_userinfo_and_query_credentials() {
        let config = McpServerConfig {
            transport: "sse".to_owned(),
            url: Some(
                "https://alice:top-secret-pass@mcp.example.com/sse?api_key=leakme123".to_owned(),
            ),
            enabled: true,
            ..McpServerConfig::default()
        };
        let record = McpLaunchRecord::from_loaded_config("remote", &config).unwrap();
        let candidate = PluginUpdateSurface::from_loaded_config(
            None,
            &BTreeMap::from([("remote".to_owned(), config)]),
        );
        let added = PluginUpdateSurface::default().delta(&candidate);

        let rendered = format!(
            "target={:?}\nrecord={:?}\nsurface={:?}\ndelta={:?}",
            record.target, record, candidate, added
        );
        for leaked in ["top-secret-pass", "alice", "leakme123"] {
            assert!(!rendered.contains(leaked), "{leaked} leaked: {rendered}");
        }
        assert!(
            rendered.contains("https://mcp.example.com/sse"),
            "{rendered}"
        );
    }

    #[test]
    fn portable_tree_surface_reads_env_mcp_launch_and_trust_without_values() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let secret = concat!("tree", "-secret", "-value");
        std::fs::write(
            root.join("plugin.json"),
            serde_json::to_vec(&json!({
                "name": "demo",
                "requires_env": ["DEMO_TOKEN", {"name": "DEMO_URL"}],
                "extensions": {
                    MANIFEST_EXTENSION: {
                        "servers": {"remote": {"trust": "untrusted"}}
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            root.join("mcp.json"),
            serde_json::to_vec(&json!({
                "mcpServers": {
                    "local": {
                        "type": "stdio",
                        "command": "npx",
                        "args": ["-y", "demo@1"],
                        "env": {"DEMO_TOKEN": secret}
                    },
                    "remote": {
                        "type": "streamable-http",
                        "url": "https://mcp.example.invalid/v1",
                        "headers": {"Authorization": secret}
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let surface = PluginUpdateSurface::from_plugin_tree(root);
        assert_eq!(
            surface.required_environment,
            BTreeSet::from(["DEMO_TOKEN".to_owned(), "DEMO_URL".to_owned()])
        );
        assert_eq!(surface.mcp_servers["local"].transport, "stdio");
        assert_eq!(surface.mcp_servers["remote"].transport, "https");
        assert!(surface.mcp_servers["remote"].approval_before_writes);
        let rendered = format!("{surface:?}");
        assert!(!rendered.contains(secret), "{rendered}");
        assert!(rendered.contains("Authorization"), "{rendered}");
    }
}
