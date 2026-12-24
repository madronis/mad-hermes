//! Hardened plugin SDK configuration, secrets, and backend services.
//!
//! This module widens the plugin SDK's host services with four fail-closed
//! configuration surfaces:
//!
//! * [`HostSettingsPolicy`] / [`HostSettingsService`] gate `host_settings`
//!   reads: a plugin may read an explicit allowlist of non-secret host keys
//!   across the `display`, `terminal`, `browser`, `web`, `gateway`, `voice`,
//!   and `auxiliary.vision` sections, plus its own `terminal.<plugin>_*` and
//!   `browser.<plugin>.*` namespace. Namespace ownership is judged against
//!   every installed or configured plugin regardless of enabled state or
//!   load order, so one plugin can never read a key another plugin owns.
//!   Mapping and sequence values are recursively refused when they contain a
//!   credential-bearing key or a URL the public-URL filter rejects.
//! * [`LegacyConfigKeyPolicy`] adds the manifest `legacy_config_key`
//!   read-only fallback for `settings.get`: a plugin's former top-level
//!   config section answers reads its primary settings do not, while every
//!   reserved section the host or a bundled component reads is refused.
//!   Sibling plugin slugs, including hyphen/underscore-normalized
//!   equivalents, are refused as fallbacks.
//! * [`PluginSettingsService`] answers `settings.get` with that fallback and
//!   `settings.provider(...)` reads against the family's config section
//!   (`transcription` reads `stt`), sharing one unified URL filter with
//!   provider listings. Provider subtrees are recursively refused when any
//!   nested key names a credential or any nested URL is not public.
//! * [`PluginSecretsService`] hardens `secrets.set` / `secrets.delete` over
//!   the profile `.env`: declared `requires_env` and `optional_env` names
//!   only, the env writer's full denylist, and cross-plugin ownership fencing,
//!   with values wrapped in `Zeroizing<String>` and a `NotPresent` receipt
//!   for a delete of a value the `.env` never held.
//! * [`PluginBackendsService`] makes `backends.select` and
//!   `backends.update_config` transactional for a plugin's own `tts`,
//!   `transcription`, `web`, and `browser` backend families: they refuse an
//!   active model turn or tool call, a hosted call with no action in flight,
//!   a pin that differs from the user's config file (judged on expanded
//!   values while raw `${VAR}` placeholders stay untouched in the persisted
//!   file), a backend name the host resolves to something else, and a Remote
//!   Config lock - and a combined settings-plus-selection update commits
//!   atomically. Settings may never carry the family's own selection key.
//!
//! Every surface fails closed: oversized or control-bearing keys and values,
//! path traversal, secret-bearing keys, and unknown sections are refused, and
//! no secret value ever reaches a `Debug` dump or an error message.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::PathBuf;

use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::is_dangerous_env_key;
use hermes_security::ssrf::SsrfPolicy;
use serde_yaml_ng::Value;
use zeroize::Zeroizing;

use crate::support::validate_slug;

// ── Shared setting-key and value bounds ────────────────────────────────────────────

/// Longest dotted setting key any service in this module accepts.
pub const MAX_SETTING_KEY_BYTES: usize = 256;

/// Largest serialized setting value a read may return or a write may accept.
pub const MAX_SETTING_VALUE_BYTES: usize = 8 * 1024;

/// Largest secret value [`PluginSecretsService::set`] accepts.
pub const MAX_SECRET_VALUE_BYTES: usize = 4 * 1024;

/// Most backend settings one `backends.update_config` call may change.
pub const MAX_BACKEND_SETTINGS: usize = 64;

/// Longest environment variable name the secrets service accepts.
pub const MAX_ENV_NAME_BYTES: usize = 128;

/// Most URL-shaped provider values one provider listing validates.
pub const MAX_PROVIDER_URLS: usize = 64;

/// Deepest provider settings nesting the shared URL filter walks.
pub const MAX_PROVIDER_SETTING_DEPTH: usize = 6;

/// Deepest host or provider settings subtree the recursive value guard walks.
pub const MAX_NESTED_SETTING_DEPTH: usize = 6;

/// Most nodes the recursive value guard visits in one setting subtree.
pub const MAX_NESTED_SETTING_NODES: usize = 1024;

/// Whether `key` is a dotted setting key a service accepts: non-empty, within
/// the key bound, free of control characters, and made only of non-empty
/// segments that carry no path separator - a dotted key cannot express a
/// `..` component without an empty segment or a `/`, so no traversal or
/// path-shaped fragment rides into a lookup or a log line.
fn validate_setting_key(key: &str) -> HermesResult<()> {
    if key.is_empty() {
        return Err(HermesError::Validation(
            "a setting key is required".to_owned(),
        ));
    }
    if key.len() > MAX_SETTING_KEY_BYTES {
        return Err(HermesError::Validation(format!(
            "setting key exceeds the limit of {MAX_SETTING_KEY_BYTES} bytes"
        )));
    }
    if key.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "setting key must not contain control characters".to_owned(),
        ));
    }
    for segment in key.split('.') {
        if segment.is_empty() {
            return Err(HermesError::Validation(
                "setting key must not contain empty segments".to_owned(),
            ));
        }
        if segment.contains('/') || segment.contains('\\') {
            return Err(HermesError::Security(
                "setting key must not contain path separators".to_owned(),
            ));
        }
    }
    Ok(())
}

/// Whether `value` serializes within the setting-value bound, failing closed
/// on a measurement error: a value that cannot be measured is never handed
/// out.
fn validate_setting_value(value: &Value) -> HermesResult<()> {
    let serialized = serde_json::to_string(value).map_err(|err| {
        HermesError::Serialization(format!("setting value cannot be measured: {err}"))
    })?;
    if serialized.len() > MAX_SETTING_VALUE_BYTES {
        return Err(HermesError::Security(format!(
            "setting value exceeds the limit of {MAX_SETTING_VALUE_BYTES} bytes"
        )));
    }
    Ok(())
}

/// Resolve a dotted `key` against the nested mappings of `root`: `None` when
/// any segment is missing or a non-mapping sits on the path.
fn lookup_dotted<'a>(root: &'a Value, key: &str) -> Option<&'a Value> {
    let mut current = root;
    for segment in key.split('.') {
        current = current.as_mapping()?.get(Value::from(segment))?;
    }
    Some(current)
}

/// Segment markers that mark a dotted setting key as secret-bearing: a key
/// with any segment containing one of these (ASCII case-insensitive) is
/// never readable through host or provider settings and never writable
/// through backend config updates.
pub const SECRET_SETTING_MARKERS: &[&str] = &[
    "access_key",
    "api_key",
    "apikey",
    "api_token",
    "auth",
    "bearer",
    "client_secret",
    "cookie",
    "credential",
    "header",
    "passwd",
    "password",
    "private_key",
    "secret",
    "signing_key",
    "token",
    "webhook_secret",
];

/// Whether any segment of `key` carries a secret marker.
#[must_use]
pub fn is_secret_bearing_key(key: &str) -> bool {
    key.split('.').any(|segment| {
        let lowercase = segment.to_ascii_lowercase();
        SECRET_SETTING_MARKERS
            .iter()
            .any(|marker| lowercase.contains(marker))
    })
}

/// Whether `key` names credential-bearing material, including a bare `key`
/// token: nested mappings use this stricter check so names such as
/// `api-key`, `headers`, or `credentials` cannot smuggle a value through a
/// container the caller is otherwise allowed to read. Camel-case and compact
/// spellings are recognized. Only exact `tokenizer` and `tokenizers` stems are
/// exempt from token detection; non-secret host bindings and counters are
/// admitted solely by their full-path host allowlist.
#[must_use]
pub fn is_secret_key(key: &str) -> bool {
    key.split('.').any(|segment| {
        let normalized = normalize_secret_key_segment(segment);
        is_normalized_secret_key(&normalized)
    })
}

fn normalize_secret_key_segment(segment: &str) -> String {
    let mut normalized = String::with_capacity(segment.len() + 4);
    let mut chars = segment.chars().peekable();
    let mut previous = None;
    while let Some(ch) = chars.next() {
        if ch.is_ascii_alphanumeric() {
            let starts_word = ch.is_ascii_uppercase()
                && previous.is_some_and(|before: char| {
                    before.is_ascii_lowercase()
                        || before.is_ascii_digit()
                        || (before.is_ascii_uppercase()
                            && chars.peek().is_some_and(char::is_ascii_lowercase))
                });
            if starts_word {
                normalized.push('_');
            }
            normalized.push(ch.to_ascii_lowercase());
        } else {
            normalized.push('_');
        }
        previous = Some(ch);
    }
    normalized
}

fn is_normalized_secret_key(normalized: &str) -> bool {
    let candidate = normalized.trim_matches('_');
    if candidate.is_empty() {
        return false;
    }
    if is_secret_key_stem(candidate) {
        return true;
    }
    let stem = candidate.trim_end_matches(|ch: char| ch.is_ascii_digit());
    !stem.is_empty() && stem.len() != candidate.len() && is_secret_key_stem(stem)
}

const SECRET_TOKENS: &[&str] = &[
    "secret",
    "secrets",
    "password",
    "passwords",
    "passwd",
    "passphrase",
    "passphrases",
    "credential",
    "credentials",
    "apikey",
    "apikeys",
    "privatekey",
    "privatekeys",
    "signingkey",
    "signingkeys",
    "accesskey",
    "accesskeys",
    "sshkey",
    "sshkeys",
    "secretkey",
    "secretkeys",
    "authtoken",
    "authtokens",
    "accesstoken",
    "accesstokens",
    "refreshtoken",
    "refreshtokens",
    "bearertoken",
    "bearertokens",
    "sessiontoken",
    "sessiontokens",
    "clientsecret",
    "clientsecrets",
    "auth",
    "authorization",
    "bearer",
    "cookie",
    "cookies",
    "header",
    "headers",
    "token",
    "tokens",
];
const SECRET_PAIR_PREFIXES: &[&str] = &[
    "api",
    "private",
    "signing",
    "access",
    "ssh",
    "secret",
    "auth",
    "bearer",
    "session",
    "client",
    "encryption",
    "master",
    "hmac",
    "jwt",
    "oauth",
    "webhook",
    "refresh",
    "bot",
    "app",
];
const SECRET_PAIR_SUFFIXES: &[&str] = &["key", "keys", "token", "tokens", "secret", "secrets"];
const SUFFIXES: &[&str] = &[
    "access_key",
    "access_keys",
    "access_token",
    "access_tokens",
    "api_key",
    "api_keys",
    "api_token",
    "api_tokens",
    "auth",
    "auth_token",
    "auth_tokens",
    "bearer",
    "bearer_token",
    "bearer_tokens",
    "client_secret",
    "cookie",
    "cookies",
    "credential",
    "credentials",
    "header",
    "headers",
    "key",
    "keys",
    "passphrase",
    "passwd",
    "password",
    "private_key",
    "private_keys",
    "refresh_token",
    "refresh_tokens",
    "secret",
    "secret_key",
    "secret_keys",
    "secrets",
    "session_token",
    "session_tokens",
    "signing_key",
    "signing_keys",
    "ssh_key",
    "ssh_keys",
    "token",
    "webhook_secret",
];
const COMPACT: &[&str] = &[
    "accesskey",
    "accesskeys",
    "accesstoken",
    "accesstokens",
    "apikey",
    "apikeys",
    "apitoken",
    "apitokens",
    "authorization",
    "authtoken",
    "authtokens",
    "bearertoken",
    "bearertokens",
    "clientsecret",
    "clientsecrets",
    "credential",
    "credentials",
    "passphrase",
    "passphrases",
    "passwd",
    "password",
    "passwords",
    "privatekey",
    "privatekeys",
    "refreshtoken",
    "refreshtokens",
    "secret",
    "secretkey",
    "secretkeys",
    "secrets",
    "sessiontoken",
    "sessiontokens",
    "signingkey",
    "signingkeys",
    "sshkey",
    "sshkeys",
    "token",
    "tokens",
];
fn is_secret_key_stem(candidate: &str) -> bool {
    if matches!(candidate, "tokenizer" | "tokenizers") {
        return false;
    }
    let tokens: Vec<&str> = candidate
        .split('_')
        .filter(|token| !token.is_empty())
        .collect();
    if tokens.iter().any(|token| SECRET_TOKENS.contains(token))
        || tokens.windows(2).any(|pair| {
            SECRET_PAIR_PREFIXES.contains(&pair[0]) && SECRET_PAIR_SUFFIXES.contains(&pair[1])
        })
    {
        return true;
    }
    if SUFFIXES.iter().any(|&suffix| {
        candidate == suffix
            || candidate
                .strip_suffix(suffix)
                .is_some_and(|prefix| prefix.ends_with('_'))
    }) {
        return true;
    }
    let compact: String = candidate
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect();
    COMPACT.iter().any(|&word| compact.contains(word))
}

// ── Host settings read policy ──────────────────────────────────────────────────────

/// The explicit allowlist of non-secret host settings a plugin may read:
/// every non-secret key of the `display`, `terminal`, `browser`, `web`,
/// `gateway`, `voice`, and `auxiliary.vision` sections of the default schema.
/// Secret bearers - `auxiliary.vision.api_key`, the live-voice `auth` blocks -
/// are left out on purpose; a plugin's own namespace answers below.
pub const HOST_SETTINGS_ALLOWLIST: &[&str] = &[
    // auxiliary.vision
    "auxiliary.vision.base_url",
    "auxiliary.vision.download_timeout",
    "auxiliary.vision.extra_body",
    "auxiliary.vision.model",
    "auxiliary.vision.provider",
    "auxiliary.vision.reasoning_effort",
    "auxiliary.vision.timeout",
    // browser
    "browser.allow_private_urls",
    "browser.auto_local_for_private_urls",
    "browser.chromium_args",
    "browser.command_timeout",
    "browser.dialog_policy",
    "browser.dialog_timeout_s",
    "browser.engine",
    "browser.executable_path",
    "browser.headed",
    "browser.inactivity_timeout",
    "browser.real_profile_autoclose",
    "browser.real_profile_browser",
    "browser.real_profile_pin",
    "browser.use_real_profile",
    "browser.user_data_dir",
    // display
    "display.language",
    // gateway
    "gateway.allow_all_users",
    "gateway.api_port",
    "gateway.api_server",
    "gateway.api_server.history_tool_output_max_chars",
    "gateway.api_server.max_concurrent_runs",
    "gateway.auto_multiplex_migration",
    "gateway.bot_loop_guard",
    "gateway.bot_loop_guard.bot_replies_expect_reply",
    "gateway.bot_loop_guard.cooldown_seconds",
    "gateway.bot_loop_guard.enabled",
    "gateway.bot_loop_guard.max_events",
    "gateway.bot_loop_guard.max_hops",
    "gateway.bot_loop_guard.window_seconds",
    "gateway.delivery_ledger",
    "gateway.loop_watchdog",
    "gateway.loop_watchdog_max_strikes",
    "gateway.loop_watchdog_probe_interval_s",
    "gateway.loop_watchdog_probe_timeout_s",
    "gateway.max_inbound_media_bytes",
    "gateway.media_delivery_allow_dirs",
    "gateway.message_timestamps",
    "gateway.message_timestamps.enabled",
    "gateway.multiplex_profiles",
    "gateway.platform_connect_timeout",
    "gateway.profile_routes",
    "gateway.respawn_storm",
    "gateway.respawn_storm.max_starts",
    "gateway.respawn_storm.window_seconds",
    "gateway.restart_loop_guard",
    "gateway.restart_loop_guard.max_gap_seconds",
    "gateway.restart_loop_guard.max_restarts",
    "gateway.restart_loop_guard.window_seconds",
    "gateway.scale_to_zero",
    "gateway.scale_to_zero.idle_timeout_minutes",
    "gateway.service_install_choice",
    "gateway.sessiondb_loop_guard",
    "gateway.signal_interrupt_grace_timeout",
    "gateway.startup_watchdog",
    "gateway.startup_watchdog_timeout_seconds",
    "gateway.strict",
    "gateway.trust_env",
    "gateway.trust_recent_files",
    "gateway.trust_recent_files_seconds",
    "gateway.unmanaged_idle_exit_seconds",
    "gateway.write_sessions_json",
    // terminal
    "terminal.auto_source_bashrc",
    "terminal.backend",
    "terminal.client_env_passthrough",
    "terminal.container_cpu",
    "terminal.container_disk",
    "terminal.container_memory",
    "terminal.container_persistent",
    "terminal.cwd",
    "terminal.daemon_term_grace_seconds",
    "terminal.daytona_image",
    "terminal.degraded_mode",
    "terminal.docker_extra_args",
    "terminal.docker_forward_env",
    "terminal.docker_image",
    "terminal.docker_mount_cwd_to_workspace",
    "terminal.docker_network",
    "terminal.docker_run_as_host_user",
    "terminal.docker_shared_container_key",
    "terminal.docker_shm_size",
    "terminal.docker_snap_compat",
    "terminal.docker_volumes",
    "terminal.env_passthrough",
    "terminal.font_family",
    "terminal.home_mode",
    "terminal.modal_image",
    "terminal.modal_mode",
    "terminal.oneshot_completion_wait_seconds",
    "terminal.persistent_shell",
    "terminal.process_wait_auto_notify",
    "terminal.shell_init_files",
    "terminal.ssh_passthrough_env",
    "terminal.ssh_sync_files",
    "terminal.sync_back_max_bytes",
    "terminal.temp_dir",
    "terminal.timeout",
    "terminal.vercel_image",
    "terminal.vercel_runtime",
    // voice
    "voice.auto_tts",
    "voice.auto_tts_mode",
    "voice.barge_in",
    "voice.barge_in_grace_seconds",
    "voice.barge_in_threshold_multiplier",
    "voice.beep_enabled",
    "voice.beep_volume",
    "voice.client_direct",
    "voice.concise_responses",
    "voice.elevenlabs_live",
    "voice.elevenlabs_live.instructions",
    "voice.elevenlabs_live.model",
    "voice.elevenlabs_live.voice",
    "voice.endpoint_max_ms",
    "voice.endpoint_ms",
    "voice.gemini_live",
    "voice.gemini_live.google_search",
    "voice.gemini_live.instructions",
    "voice.gemini_live.model",
    "voice.gemini_live.turn_detection",
    "voice.gemini_live.voice",
    "voice.gpt_live.instructions",
    "voice.gpt_live.model",
    "voice.gpt_live.voice",
    "voice.greeting",
    "voice.grok_live.discord",
    "voice.grok_live.discord_text_mirror",
    "voice.grok_live.full_duplex",
    "voice.grok_live.idle_pause_seconds",
    "voice.grok_live.instructions",
    "voice.grok_live.model",
    "voice.grok_live.require_wake_name",
    "voice.grok_live.voice",
    "voice.grok_live.wake_names",
    "voice.input_device",
    "voice.instructions",
    "voice.max_recording_seconds",
    "voice.output_device",
    "voice.record_key",
    "voice.silence_duration",
    "voice.silence_threshold",
    "voice.stop_phrases",
    "voice.streaming_stt",
    "voice.submit_mode",
    "voice.thinking_sound",
    "voice.voice_chat_mode",
    // web
    "web.backend",
    "web.cache_enabled",
    "web.cache_exempt_hosts",
    "web.cache_ttl_minutes",
    "web.extract_backend",
    "web.extract_char_limit",
    "web.keyless_fallback",
    "web.keyless_rescue",
    "web.provider_tier",
    "web.search_backend",
];

/// Read policy for host settings: which dotted keys a plugin may read.
///
/// Beyond the [`HOST_SETTINGS_ALLOWLIST`], a plugin may read only its own
/// `terminal.<plugin>_*` and `browser.<plugin>.*` namespace. Namespace
/// ownership is judged against every installed or configured plugin -
/// regardless of enabled/disabled state or load order - so one plugin can
/// never read a key another installed or configured plugin owns, and a
/// disabled or not-yet-loaded sibling still fences its own namespace.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HostSettingsPolicy {
    plugins: BTreeSet<String>,
}

/// Host settings that can carry a credential or an attacker-controlled
/// nested tree and are therefore refused with a security error rather than a
/// merely unlisted-key error.
const FORBIDDEN_HOST_SETTINGS: &[&str] = &[
    "browser.camofox",
    "browser.cdp_url",
    "terminal.docker_env",
    "voice.gpt_live",
    "voice.grok_live",
];

/// The fixed refusal for a key outside the allowlist and every plugin
/// namespace.
fn unlisted_host_key(key: &str) -> HermesError {
    HermesError::NotFound(format!("host setting '{key}' is not readable by plugins"))
}

/// The hyphen-normalized spelling shared by terminal namespaces and plugin
/// slug collision checks: `voice-kit` and `voice_kit` normalize identically.
fn normalized_namespace_slug(plugin: &str) -> String {
    plugin.replace('-', "_")
}

/// Whether `segment` is a `terminal.<plugin>_*` namespace claim by `plugin`:
/// the segment is the plugin's normalized name plus `_` plus at least one more
/// character.
fn segment_names_plugin(segment: &str, plugin: &str) -> bool {
    let plugin = normalized_namespace_slug(plugin);
    segment.len() > plugin.len() + 1
        && segment.starts_with(plugin.as_str())
        && segment.as_bytes()[plugin.len()] == b'_'
}

impl HostSettingsPolicy {
    /// An empty policy: no plugin namespace exists yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// A policy over the names of every installed or configured plugin -
    /// enabled or disabled, loaded or not. Every name is validated before
    /// any is recorded, so a malformed entry never leaves a partial policy.
    pub fn with_plugins<I, S>(names: I) -> HermesResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let collected: Vec<String> = names.into_iter().map(Into::into).collect();
        for (index, name) in collected.iter().enumerate() {
            validate_slug(name, "plugin")?;
            let normalized = normalized_namespace_slug(name);
            if let Some(other) = collected[..index].iter().find(|other| {
                other.as_str() != name.as_str()
                    && normalized_namespace_slug(other.as_str()) == normalized
            }) {
                return Err(HermesError::Security(format!(
                    "plugins '{other}' and '{name}' claim the same terminal namespace prefix"
                )));
            }
        }
        Ok(Self {
            plugins: collected.into_iter().collect(),
        })
    }

    /// Record one more installed or configured plugin, closing the load-order
    /// gap: a plugin registered after the caller still fences its namespace.
    /// A plugin whose normalized terminal prefix another plugin already owns
    /// is refused, so ambiguous ownership can never be installed.
    pub fn install_plugin(&mut self, name: &str) -> HermesResult<()> {
        validate_slug(name, "plugin")?;
        let normalized = normalized_namespace_slug(name);
        if let Some(other) = self.plugins.iter().find(|other| {
            other.as_str() != name && normalized_namespace_slug(other.as_str()) == normalized
        }) {
            return Err(HermesError::Security(format!(
                "plugins '{other}' and '{name}' claim the same terminal namespace prefix"
            )));
        }
        self.plugins.insert(name.to_owned());
        Ok(())
    }

    /// Forget one plugin's namespace (an uninstall).
    pub fn forget_plugin(&mut self, name: &str) {
        self.plugins.remove(name);
    }

    /// The installed or configured plugin names the policy judges against.
    pub fn plugins(&self) -> &BTreeSet<String> {
        &self.plugins
    }

    /// Whether `plugin` may read `key` from the host settings.
    ///
    /// The key must be a bounded, control-free dotted key without traversal
    /// or path separators. Exact non-secret host paths answer from the
    /// allowlist before generic secret-key classification, keeping exemptions
    /// scoped to those full paths. Every other secret-bearing key is refused;
    /// a namespace key must be the calling plugin's own, judged against every
    /// installed or configured plugin.
    pub fn may_read(&self, plugin: &str, key: &str) -> HermesResult<()> {
        validate_slug(plugin, "plugin")?;
        validate_setting_key(key)?;
        if FORBIDDEN_HOST_SETTINGS.contains(&key) {
            return Err(HermesError::Security(format!(
                "host setting '{key}' is not readable by plugins"
            )));
        }
        if HOST_SETTINGS_ALLOWLIST.contains(&key) {
            return Ok(());
        }
        if is_secret_key(key) {
            return Err(HermesError::Security(format!(
                "host setting '{key}' can carry a secret and is not readable"
            )));
        }
        let Some((section, rest)) = key.split_once('.') else {
            return Err(unlisted_host_key(key));
        };
        match section {
            "terminal" if !rest.contains('.') => self.check_terminal_namespace(plugin, rest, key),
            "browser" => self.check_browser_namespace(plugin, rest, key),
            _ => Err(unlisted_host_key(key)),
        }
    }

    /// Guard one `terminal.<segment>` namespace key: the segment must name
    /// the calling plugin, and no installed or configured plugin may own a
    /// longer matching prefix of it.
    fn check_terminal_namespace(&self, plugin: &str, segment: &str, key: &str) -> HermesResult<()> {
        match self.terminal_owner(segment) {
            Some(owner) if owner == plugin => Ok(()),
            Some(owner) => Err(HermesError::Security(format!(
                "terminal setting '{key}' belongs to plugin '{owner}'"
            ))),
            None => Err(unlisted_host_key(key)),
        }
    }

    /// The installed or configured plugin whose normalized `terminal.<plugin>_`
    /// namespace `segment` names: the longest matching plugin wins, so a plugin
    /// whose name is a strict prefix of another's never claims the longer
    /// plugin's keys. Registration rejects two distinct plugins that normalize
    /// to the same prefix, so no tie can remain.
    fn terminal_owner(&self, segment: &str) -> Option<&str> {
        self.plugins
            .iter()
            .filter(|plugin| segment_names_plugin(segment, plugin.as_str()))
            .max_by_key(|plugin| normalized_namespace_slug(plugin.as_str()).len())
            .map(String::as_str)
    }

    /// Guard one `browser.<plugin>.<...>` namespace key: the second segment
    /// must name the calling plugin, and any installed or configured plugin
    /// it names instead refuses the read.
    fn check_browser_namespace(&self, plugin: &str, rest: &str, key: &str) -> HermesResult<()> {
        let Some((owner, _)) = rest.split_once('.') else {
            return Err(unlisted_host_key(key));
        };
        match self.plugins.get(owner) {
            Some(found) if found.as_str() == plugin => Ok(()),
            Some(found) => Err(HermesError::Security(format!(
                "browser setting '{key}' belongs to plugin '{found}'"
            ))),
            None => Err(unlisted_host_key(key)),
        }
    }
}

/// Read-only host settings under a [`HostSettingsPolicy`].
///
/// The configuration document never reaches a `Debug` dump: it can hold
/// values outside the allowlist this service enforces.
pub struct HostSettingsService {
    policy: HostSettingsPolicy,
    root: Value,
}

impl fmt::Debug for HostSettingsService {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostSettingsService")
            .field("policy", &self.policy)
            .finish_non_exhaustive()
    }
}

impl HostSettingsService {
    /// Bind a read policy to a configuration document.
    pub fn new(policy: HostSettingsPolicy, root: Value) -> Self {
        Self { policy, root }
    }

    /// Read one host setting for `plugin`, after the policy check.
    ///
    /// A key the policy allows but the document does not configure answers
    /// `None`; an oversized value fails closed instead of being handed out.
    /// A mapping or sequence is walked before it is returned, and is refused
    /// when any nested key names a credential, when any nested URL fails the
    /// shared public-URL filter, or when the subtree exceeds its depth or node
    /// bound. A scalar URL-shaped value must pass the same public-URL filter.
    pub fn get(&self, plugin: &str, key: &str) -> HermesResult<Option<Value>> {
        self.policy.may_read(plugin, key)?;
        match lookup_dotted(&self.root, key) {
            Some(value) => {
                validate_setting_value(value)?;
                if matches!(
                    value,
                    Value::Mapping(_) | Value::Sequence(_) | Value::Tagged(_)
                ) {
                    validate_nested_setting_value(value, "host setting")?;
                } else if let Some(url) = url_text(value) {
                    validate_provider_url(url)?;
                }
                Ok(Some(value.clone()))
            }
            None => Ok(None),
        }
    }
}

// ── Legacy config key fallback ─────────────────────────────────────────────────────

/// Top-level config sections reserved for the host and its bundled
/// components: a manifest `legacy_config_key` may never name one of these.
/// The denylist is explicit and cross-checked against the default schema's
/// key registry by test, so a new reserved section cannot slip through.
pub const RESERVED_LEGACY_CONFIG_SECTIONS: &[&str] = &[
    "_config_version",
    "a2a_agents",
    "agent",
    "approvals",
    "attachments",
    "auth",
    "auxiliary",
    "bedrock",
    "bot_desktop",
    "bot_mode",
    "bot_peers",
    "browser",
    "checkpoints",
    "code_execution",
    "command_allowlist",
    "compression",
    "computer_use",
    "context",
    "context_file_max_chars",
    "context_file_read_timeout",
    "credential_pool_strategies",
    "cron",
    "curator",
    "dashboard",
    "dashboard_auth",
    "database",
    "delegation",
    "desktop",
    "discord",
    "display",
    "doctor",
    "fallback",
    "fallback_providers",
    "file_read_max_chars",
    "file_tools",
    "gateway",
    "goals",
    "hooks",
    "hooks_auto_accept",
    "hosted_rooms",
    "human_delay",
    "irc",
    "kanban",
    "line",
    "local_runtime",
    "logging",
    "loops",
    "lsp",
    "matrix",
    "mattermost",
    "max_concurrent_sessions",
    "max_live_sessions",
    "mcp",
    "mcp_discovery_timeout",
    "mcp_servers",
    "mcp_single_query_discovery_timeout",
    "memory",
    "moa",
    "model",
    "model_catalog",
    "model_overrides",
    "models_dev",
    "monitoring",
    "network",
    "nous",
    "onboarding",
    "openrouter",
    "paste_collapse_char_threshold",
    "paste_collapse_threshold",
    "paste_collapse_threshold_fallback",
    "personalities",
    "platform_hints",
    "plugins",
    "prefill_messages_file",
    "privacy",
    "prompt_caching",
    "provider_routing",
    "providers",
    "proxy",
    "quick_commands",
    "runtime",
    "secrets",
    "security",
    "session",
    "sessions",
    "simplex",
    "skills",
    "slack",
    "streaming",
    "stt",
    "teams",
    "telegram",
    "telemetry",
    "terminal",
    "timezone",
    "tool_loop_guardrails",
    "tool_output",
    "tools",
    "toolsets",
    "tts",
    "updates",
    "vault",
    "vertex",
    "vision",
    "voice",
    "wake_word",
    "web",
    "webapp",
    "whatsapp",
    "whatsapp_cloud",
    "worktree_min_free_gb",
    "worktree_sync",
    "worktrees",
    "x_search",
];

/// Host-owned subkeys of the `plugins` section. A plugin slug that matches
/// one of these names is a host/plugin-registry control surface, never a
/// plugin's private settings mapping.
pub const RESERVED_PLUGINS_SUBKEYS: &[&str] = &[
    "allow",
    "catalog",
    "deny",
    "disabled",
    "enabled",
    "host",
    "install_records",
    "mcp_tools",
    "overrides",
    "paths",
    "policy",
    "safe_mode",
    "settings",
    "system_prompt_sections_max_chars",
    "trusted",
];

/// Whether `section` is a reserved top-level config section.
#[must_use]
pub fn is_reserved_config_section(section: &str) -> bool {
    RESERVED_LEGACY_CONFIG_SECTIONS.contains(&section)
}

/// Whether `subkey` is a host-owned `plugins.*` control surface.
#[must_use]
pub fn is_reserved_plugins_subkey(subkey: &str) -> bool {
    RESERVED_PLUGINS_SUBKEYS.contains(&subkey)
}

/// A manifest's `legacy_config_key`: the plugin's own former top-level config
/// section, kept as a read-only fallback for `settings.get`.
///
/// The section must be a slug and must not name any reserved top-level
/// section the host or a bundled component reads - those fail closed. The
/// fallback only ever answers reads; nothing is written back to it, and it
/// never alters any unrelated configuration warning list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegacyConfigKeyPolicy {
    section: String,
}

impl LegacyConfigKeyPolicy {
    /// Validate and build the read-only fallback for `section`.
    ///
    /// This constructor has no plugin identity or sibling set, so it enforces
    /// only the reserved-host-section rule. Callers that know the plugin set
    /// must use [`Self::new_for_plugin`].
    pub fn new(section: &str) -> HermesResult<Self> {
        validate_slug(section, "legacy config section")?;
        if is_reserved_config_section(section) {
            return Err(HermesError::Security(format!(
                "legacy config section '{section}' is reserved for the host"
            )));
        }
        Ok(Self {
            section: section.to_owned(),
        })
    }

    /// Build a fallback for `section` after fencing it against every other
    /// installed or configured plugin: a plugin may reuse its own slug, but
    /// never another plugin's slug or any hyphen/underscore-equivalent
    /// spelling of one.
    pub fn new_for_plugin(
        plugin: &str,
        section: &str,
        known_plugins: &BTreeSet<String>,
    ) -> HermesResult<Self> {
        let policy = Self::new(section)?;
        policy.validate_for_plugin(plugin, known_plugins)?;
        Ok(policy)
    }

    /// Alias for [`Self::new_for_plugin`] that makes the ownership set part of
    /// the call site's vocabulary.
    pub fn with_known_plugins(
        plugin: &str,
        section: &str,
        known_plugins: &BTreeSet<String>,
    ) -> HermesResult<Self> {
        Self::new_for_plugin(plugin, section, known_plugins)
    }

    /// Constructor-spelled alias for [`Self::new_for_plugin`].
    pub fn new_with_known_plugins(
        plugin: &str,
        section: &str,
        known_plugins: &BTreeSet<String>,
    ) -> HermesResult<Self> {
        Self::new_for_plugin(plugin, section, known_plugins)
    }

    /// Refuse `known_plugins` that normalize to this policy's legacy section,
    /// except the calling plugin itself: one plugin must never claim another
    /// plugin's slug as a legacy config fallback.
    pub fn validate_for_plugin(
        &self,
        plugin: &str,
        known_plugins: &BTreeSet<String>,
    ) -> HermesResult<()> {
        validate_slug(plugin, "plugin")?;
        let normalized_section = normalized_namespace_slug(&self.section);
        for other in known_plugins {
            validate_slug(other, "plugin")?;
            if other.as_str() == plugin {
                continue;
            }
            if normalized_namespace_slug(other.as_str()) == normalized_section {
                return Err(HermesError::Security(format!(
                    "legacy config section '{}' collides with plugin '{other}'",
                    self.section
                )));
            }
        }
        Ok(())
    }

    /// The validated legacy section name.
    pub fn section(&self) -> &str {
        &self.section
    }

    /// Resolve `key` against the legacy section of `root`: the read-only
    /// fallback for a primary setting the plugin's own section does not hold.
    pub fn resolve<'a>(&self, root: &'a Value, key: &str) -> HermesResult<Option<&'a Value>> {
        validate_setting_key(key)?;
        Ok(lookup_dotted(root, &self.section).and_then(|section| lookup_dotted(section, key)))
    }
}

/// Read a manifest's optional `legacy_config_key` declaration without a
/// sibling-plugin ownership set.
///
/// The field must be a string or absent; anything else fails closed rather
/// than reading as undeclared, and a reserved section name is refused. Callers
/// that know the installed plugin set must use
/// [`parse_legacy_config_key_with_plugins`].
pub fn parse_legacy_config_key(manifest: &Value) -> HermesResult<Option<LegacyConfigKeyPolicy>> {
    match parse_legacy_config_section(manifest)? {
        Some(section) => LegacyConfigKeyPolicy::new(section).map(Some),
        None => Ok(None),
    }
}

/// Read and bind a manifest's optional `legacy_config_key` declaration against
/// every other installed or configured plugin slug.
pub fn parse_legacy_config_key_with_plugins(
    manifest: &Value,
    plugin: &str,
    known_plugins: &BTreeSet<String>,
) -> HermesResult<Option<LegacyConfigKeyPolicy>> {
    match parse_legacy_config_section(manifest)? {
        Some(section) => {
            LegacyConfigKeyPolicy::new_for_plugin(plugin, section, known_plugins).map(Some)
        }
        None => Ok(None),
    }
}

/// Alias for [`parse_legacy_config_key_with_plugins`] using the
/// `known_plugins` spelling.
pub fn parse_legacy_config_key_with_known_plugins(
    manifest: &Value,
    plugin: &str,
    known_plugins: &BTreeSet<String>,
) -> HermesResult<Option<LegacyConfigKeyPolicy>> {
    parse_legacy_config_key_with_plugins(manifest, plugin, known_plugins)
}

fn parse_legacy_config_section(manifest: &Value) -> HermesResult<Option<&str>> {
    let Some(root) = manifest.as_mapping() else {
        return Ok(None);
    };
    let Some(raw) = root.get(Value::from("legacy_config_key")) else {
        return Ok(None);
    };
    let Some(section) = raw.as_str() else {
        return Err(HermesError::Validation(
            "legacy_config_key must be a section name".to_owned(),
        ));
    };
    Ok(Some(section))
}

// ── Provider settings & the unified URL filter ─────────────────────────────────────

/// Provider family aliases to the config section their settings live in:
/// `transcription` settings live under `stt`, and so on.
pub const PROVIDER_SECTION_ALIASES: &[(&str, &str)] = &[
    ("browser", "browser"),
    ("speech_to_text", "stt"),
    ("stt", "stt"),
    ("text_to_speech", "tts"),
    ("transcription", "stt"),
    ("tts", "tts"),
    ("vision", "auxiliary.vision"),
    ("web", "web"),
];

/// The config section provider settings of `family` live in.
pub fn provider_section(family: &str) -> HermesResult<&'static str> {
    PROVIDER_SECTION_ALIASES
        .iter()
        .find(|(alias, _)| *alias == family)
        .map(|(_, section)| *section)
        .ok_or_else(|| {
            HermesError::NotFound(format!(
                "provider family '{family}' has no settings section"
            ))
        })
}

/// The one URL filter provider listings and provider settings share: only
/// public `http(s)` URLs without embedded credentials pass - exactly what the
/// outbound fetch policy validates - so a non-`http(s)` scheme, credentials in
/// the URL, or a loopback or private target is refused. Control characters and
/// forms without an explicit `://` authority are refused before URL parsing.
pub fn validate_provider_url(raw: &str) -> HermesResult<()> {
    if raw.len() > MAX_SETTING_VALUE_BYTES {
        return Err(HermesError::Validation(format!(
            "provider url exceeds the limit of {MAX_SETTING_VALUE_BYTES} bytes"
        )));
    }
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Security(
            "provider url must not contain control characters".to_owned(),
        ));
    }
    if !raw.contains("://") {
        return Err(HermesError::Security(
            "provider url must use an explicit :// authority".to_owned(),
        ));
    }
    SsrfPolicy::validate_url(raw, false).map(|_| ())
}

/// The URL a scalar value carries, when it is URL-shaped at all: any text with
/// an ASCII scheme followed by slash or backslash separators, or network-scheme
/// text with a non-empty payload that does not begin with whitespace. ASCII
/// tabs and newlines are stripped for this probe, mirroring WHATWG URL
/// preprocessing. The shared filter then judges the original text.
fn url_text(value: &Value) -> Option<&str> {
    let text = value.as_str()?.trim();
    let stripped: String = text
        .chars()
        .filter(|ch| !matches!(ch, '\t' | '\r' | '\n'))
        .collect();
    let (scheme, remainder) = stripped.split_once(':')?;
    let mut scheme_chars = scheme.chars();
    if !scheme_chars
        .next()
        .is_some_and(|ch| ch.is_ascii_alphabetic())
        || !scheme_chars.all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '+' | '.' | '-'))
    {
        return None;
    }
    let network_scheme = ["http", "https", "ws", "wss", "ftp"]
        .iter()
        .any(|candidate| scheme.eq_ignore_ascii_case(candidate));
    let network_payload = remainder
        .chars()
        .next()
        .is_some_and(|ch| !ch.is_whitespace());
    let separated = remainder
        .as_bytes()
        .first()
        .is_some_and(|byte| matches!(*byte, b'/' | b'\\'));
    ((network_scheme && network_payload) || separated).then_some(text)
}

/// Collect every URL-shaped scalar nested in `value`, within the URL-count
/// and depth bounds, for the shared filter to judge.
fn collect_provider_urls<'a>(
    value: &'a Value,
    depth: usize,
    urls: &mut Vec<&'a str>,
) -> HermesResult<()> {
    if urls.len() >= MAX_PROVIDER_URLS {
        return Err(HermesError::Security(format!(
            "provider settings exceed the limit of {MAX_PROVIDER_URLS} urls"
        )));
    }
    if depth > MAX_PROVIDER_SETTING_DEPTH {
        return Err(HermesError::Security(format!(
            "provider settings exceed the depth limit of {MAX_PROVIDER_SETTING_DEPTH}"
        )));
    }
    match value {
        Value::Mapping(mapping) => {
            for (_, child) in mapping {
                collect_provider_urls(child, depth + 1, urls)?;
            }
        }
        Value::Sequence(items) => {
            for child in items {
                collect_provider_urls(child, depth + 1, urls)?;
            }
        }
        Value::Tagged(_) => {
            return Err(HermesError::Security(
                "provider settings must not contain tagged YAML values".to_owned(),
            ));
        }
        other => {
            if let Some(url) = url_text(other) {
                urls.push(url);
            }
        }
    }
    Ok(())
}

/// Validate one nested host or provider setting subtree before it is handed
/// back: every nested mapping key must be non-secret text, every URL-shaped
/// scalar must pass [`validate_provider_url`], and the walk is bounded by both
/// depth and total nodes. A refusal is always [`HermesError::Security`] and
/// never echoes a nested value.
fn validate_nested_setting_value(value: &Value, context: &str) -> HermesResult<()> {
    let mut nodes = 0usize;
    let mut urls = Vec::new();
    collect_nested_setting_value(value, 0, context, &mut nodes, &mut urls)?;
    for url in urls {
        if validate_provider_url(url).is_err() {
            return Err(HermesError::Security(format!(
                "{context} contains a URL that is not a public http(s) URL"
            )));
        }
    }
    Ok(())
}

fn collect_nested_setting_value<'a>(
    value: &'a Value,
    depth: usize,
    context: &str,
    nodes: &mut usize,
    urls: &mut Vec<&'a str>,
) -> HermesResult<()> {
    *nodes += 1;
    if *nodes > MAX_NESTED_SETTING_NODES {
        return Err(HermesError::Security(format!(
            "{context} exceeds the node limit of {MAX_NESTED_SETTING_NODES}"
        )));
    }
    if depth > MAX_NESTED_SETTING_DEPTH {
        return Err(HermesError::Security(format!(
            "{context} exceeds the depth limit of {MAX_NESTED_SETTING_DEPTH}"
        )));
    }
    match value {
        Value::Mapping(mapping) => {
            for (key, child) in mapping {
                let Some(key) = key.as_str() else {
                    return Err(HermesError::Security(format!(
                        "{context} contains a nested key that is not text"
                    )));
                };
                if is_secret_key(key) {
                    return Err(HermesError::Security(format!(
                        "{context} contains credential-bearing nested key '{key}'"
                    )));
                }
                collect_nested_setting_value(child, depth + 1, context, nodes, urls)?;
            }
        }
        Value::Sequence(items) => {
            for child in items {
                collect_nested_setting_value(child, depth + 1, context, nodes, urls)?;
            }
        }
        Value::Tagged(_) => {
            return Err(HermesError::Security(format!(
                "{context} must not contain tagged YAML values"
            )));
        }
        other => match url_text(other) {
            Some(_) if urls.len() >= MAX_PROVIDER_URLS => {
                return Err(HermesError::Security(format!(
                    "{context} exceeds the URL limit of {MAX_PROVIDER_URLS}"
                )));
            }
            Some(url) => urls.push(url),
            None => {}
        },
    }
    Ok(())
}

/// `settings` reads of one plugin: its own section first, the manifest's
/// `legacy_config_key` as a read-only fallback, and provider settings through
/// the family's config section with the shared URL filter.
///
/// The configuration document never reaches a `Debug` dump: it can hold
/// values outside the sections this service reads.
pub struct PluginSettingsService {
    root: Value,
    primary: Value,
    legacy: Option<LegacyConfigKeyPolicy>,
}

impl fmt::Debug for PluginSettingsService {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PluginSettingsService")
            .field("legacy", &self.legacy)
            .finish_non_exhaustive()
    }
}

/// Configured plugin slugs from a document's `plugins` mapping, excluding the
/// host-owned control subkeys. Used when a caller cannot supply the full
/// installed-plugin set: configured siblings still fence a legacy section.
fn configured_plugin_slugs(root: &Value) -> BTreeSet<String> {
    let Some(plugins) = lookup_dotted(root, "plugins").and_then(Value::as_mapping) else {
        return BTreeSet::new();
    };
    plugins
        .keys()
        .filter_map(Value::as_str)
        .filter(|slug| {
            let slug = *slug;
            !is_reserved_plugins_subkey(slug) && validate_slug(slug, "plugin").is_ok()
        })
        .map(str::to_owned)
        .collect()
}

impl PluginSettingsService {
    /// Build the settings reader for `plugin` out of the configuration
    /// document `root`.
    ///
    /// The plugin's primary settings are its `plugins.<name>` mapping; when
    /// the manifest declares a `legacy_config_key` it is validated here
    /// against the configured sibling plugins, so neither a reserved host
    /// section nor another configured plugin's slug can become a fallback.
    /// Host-owned `plugins.*` control subkeys are never readable as a plugin's
    /// primary settings.
    pub fn new(root: Value, plugin: &str, legacy_section: Option<&str>) -> HermesResult<Self> {
        let known_plugins = configured_plugin_slugs(&root);
        Self::build(root, plugin, legacy_section, &known_plugins)
    }

    /// Build the settings reader with the complete installed-or-configured
    /// plugin set, including plugins that are installed but not configured.
    /// Configured siblings are merged into the caller's set.
    pub fn new_with_known_plugins(
        root: Value,
        plugin: &str,
        legacy_section: Option<&str>,
        known_plugins: &BTreeSet<String>,
    ) -> HermesResult<Self> {
        let mut merged = configured_plugin_slugs(&root);
        merged.extend(known_plugins.iter().cloned());
        Self::build(root, plugin, legacy_section, &merged)
    }

    fn build(
        root: Value,
        plugin: &str,
        legacy_section: Option<&str>,
        known_plugins: &BTreeSet<String>,
    ) -> HermesResult<Self> {
        validate_slug(plugin, "plugin")?;
        if is_reserved_plugins_subkey(plugin) {
            return Err(HermesError::Security(format!(
                "plugin '{plugin}' collides with a host-owned 'plugins.{plugin}' subkey"
            )));
        }
        let legacy = match legacy_section {
            Some(section) => Some(LegacyConfigKeyPolicy::new_for_plugin(
                plugin,
                section,
                known_plugins,
            )?),
            None => None,
        };
        let primary = match lookup_dotted(&root, &format!("plugins.{plugin}")) {
            Some(section) => {
                if !section.is_mapping() {
                    return Err(HermesError::Config(format!(
                        "settings of plugin '{plugin}' must be a mapping"
                    )));
                }
                section.clone()
            }
            None => Value::Mapping(serde_yaml_ng::Mapping::new()),
        };
        Ok(Self {
            root,
            primary,
            legacy,
        })
    }

    /// `settings.get`: the plugin's primary settings answer first; when they
    /// do not contain the key and the manifest declared a `legacy_config_key`,
    /// the legacy section answers read-only.
    ///
    /// Secret-bearing keys are refused: values that name credentials travel
    /// through the secrets service, never through configuration reads. Returned
    /// subtrees are recursively checked for nested credentials and unsafe URLs;
    /// scalar URL-shaped values must pass the same public-URL filter.
    pub fn get(&self, key: &str) -> HermesResult<Option<Value>> {
        validate_setting_key(key)?;
        if is_secret_key(key) {
            return Err(HermesError::Security(format!(
                "setting '{key}' can carry a secret; use the secrets service"
            )));
        }
        if let Some(value) = lookup_dotted(&self.primary, key) {
            validate_setting_value(value)?;
            if matches!(
                value,
                Value::Mapping(_) | Value::Sequence(_) | Value::Tagged(_)
            ) {
                validate_nested_setting_value(value, "plugin setting")?;
            } else if let Some(url) = url_text(value) {
                validate_provider_url(url)?;
            }
            return Ok(Some(value.clone()));
        }
        let Some(legacy) = &self.legacy else {
            return Ok(None);
        };
        match legacy.resolve(&self.root, key)? {
            Some(value) => {
                validate_setting_value(value)?;
                if matches!(
                    value,
                    Value::Mapping(_) | Value::Sequence(_) | Value::Tagged(_)
                ) {
                    validate_nested_setting_value(value, "plugin setting")?;
                } else if let Some(url) = url_text(value) {
                    validate_provider_url(url)?;
                }
                Ok(Some(value.clone()))
            }
            None => Ok(None),
        }
    }

    /// `settings.provider(family, key)`: read one provider setting of
    /// `family` from its config section - `transcription` reads `stt` - and
    /// validate the returned subtree through the same filter as
    /// [`Self::providers`]: every nested key must be non-secret and every
    /// nested URL-shaped value must be a public `http(s)` URL without embedded
    /// credentials.
    pub fn provider(&self, family: &str, key: &str) -> HermesResult<Option<Value>> {
        let section = provider_section(family)?;
        validate_setting_key(key)?;
        if is_secret_key(key) {
            return Err(HermesError::Security(format!(
                "provider setting '{key}' can carry a secret; use the secrets service"
            )));
        }
        let Some(value) = lookup_dotted(&self.root, &format!("{section}.{key}")) else {
            return Ok(None);
        };
        validate_setting_value(value)?;
        if matches!(
            value,
            Value::Mapping(_) | Value::Sequence(_) | Value::Tagged(_)
        ) {
            validate_nested_setting_value(value, "provider setting")?;
        } else if let Some(url) = url_text(value) {
            validate_provider_url(url)?;
        }
        Ok(Some(value.clone()))
    }

    /// `settings.providers(family)`: the provider names configured in the
    /// family's section - its sub-mappings - each validated through the
    /// shared URL filter: one bad provider URL refuses the whole listing
    /// instead of quietly hiding the entry.
    pub fn providers(&self, family: &str) -> HermesResult<Vec<String>> {
        let section = provider_section(family)?;
        let Some(block) = lookup_dotted(&self.root, section) else {
            return Ok(Vec::new());
        };
        if !block.is_mapping() {
            return Err(HermesError::Config(format!(
                "provider section '{section}' must be a mapping"
            )));
        }
        let mut urls = Vec::new();
        collect_provider_urls(block, 0, &mut urls)?;
        for url in urls.iter().copied() {
            validate_provider_url(url)?;
        }
        let mut names: Vec<String> = block.as_mapping().map_or_else(Vec::new, |mapping| {
            mapping
                .iter()
                .filter(|(_, settings)| settings.is_mapping())
                .filter_map(|(name, _)| name.as_str())
                .map(str::to_owned)
                .collect()
        });
        names.sort();
        Ok(names)
    }
}

// ── Hardened secrets.set / secrets.delete ──────────────────────────────────────────

/// Hermes-internal environment name prefixes no plugin declaration may ever
/// claim: host runtime, gateway, platform delivery, and core provider
/// families the host reads without any plugin declaration.
pub const RESERVED_HERMES_ENV_PREFIXES: &[&str] = &[
    "ANTHROPIC_",
    "BEDROCK_",
    "BRAVE_",
    "DASHSCOPE_",
    "DAYTONA_",
    "DEEPINFRA_",
    "DEEPSEEK_",
    "DISCORD_",
    "ELEVENLABS_",
    "FAL_",
    "FIREWORKS_",
    "GATEWAY_",
    "GROK_",
    "GROQ_",
    "HERMES_",
    "LINE_",
    "LMSTUDIO_",
    "MATRIX_",
    "MATTERMOST_",
    "MINIMAX_",
    "MODAL_",
    "MSGRAPH_",
    "NOUS_",
    "NTFY_",
    "OLLAMA_",
    "OPENAI_",
    "OPENROUTER_",
    "SIGNAL_",
    "SIMPLEX_",
    "SLACK_",
    "SMS_",
    "TAVILY_",
    "TELEGRAM_",
    "TOGETHER_",
    "VERCEL_",
    "VERTEX_",
    "WECOM_",
    "WEIXIN_",
    "WHATSAPP_",
    "XAI_",
    "ZAI_",
];

/// Exact Hermes-internal environment names no plugin declaration may claim:
/// core provider, platform, and auxiliary credentials the host reads itself.
pub const RESERVED_HERMES_ENV_NAMES: &[&str] = &[
    "ANTHROPIC_API_KEY",
    "BLUEBUBBLES_WEBHOOK_TOKEN",
    "BRAVE_API_KEY",
    "COMPATIBLE_API_KEY",
    "DASHSCOPE_API_KEY",
    "DAYTONA_API_KEY",
    "DEEPINFRA_API_KEY",
    "DEEPSEEK_API_KEY",
    "DINGTALK_WEBHOOK_TOKEN",
    "DISCORD_BOT_TOKEN",
    "EMAIL_WEBHOOK_TOKEN",
    "ELEVENLABS_API_KEY",
    "FAL_KEY",
    "FEISHU_WEBHOOK_TOKEN",
    "FIREWORKS_API_KEY",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_CHAT_WEBHOOK_TOKEN",
    "GROQ_API_KEY",
    "GROK_API_KEY",
    "HF_TOKEN",
    "HINDSIGHT_LLM_API_KEY",
    "HOME_ASSISTANT_WEBHOOK_TOKEN",
    "IRC_WEBHOOK_TOKEN",
    "LINE_CHANNEL_SECRET",
    "LMSTUDIO_API_KEY",
    "LOCAL_API_KEY",
    "MATTERMOST_WEBHOOK_TOKEN",
    "MATRIX_WEBHOOK_TOKEN",
    "MINIMAX_API_KEY",
    "MODAL_BEARER_TOKEN",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "MSGRAPH_ACCESS_TOKEN",
    "MSGRAPH_CLIENT_STATE",
    "NOUS_API_KEY",
    "NTFY_WEBHOOK_TOKEN",
    "OLLAMA_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "QQ_WEBHOOK_TOKEN",
    "SIGNAL_WEBHOOK_TOKEN",
    "SIMPLEX_WEBHOOK_TOKEN",
    "SLACK_APP_TOKEN",
    "SLACK_BOT_TOKEN",
    "SMS_WEBHOOK_TOKEN",
    "TAVILY_API_KEY",
    "TELEGRAM_ALLOWED_CHATS",
    "TELEGRAM_ALLOWED_USERS",
    "TELEGRAM_BOT_TOKEN",
    "TOGETHER_API_KEY",
    "VERCEL_TOKEN",
    "WECOM_WEBHOOK_TOKEN",
    "WEIXIN_WEBHOOK_TOKEN",
    "WHATSAPP_ACCESS_TOKEN",
    "WHATSAPP_APP_SECRET",
    "WHATSAPP_VERIFY_TOKEN",
    "XAI_API_KEY",
    "ZAI_API_KEY",
];

/// Whether `name` is denied to plugin secret writes: the env writer's own
/// denylist plus the explicit Hermes-internal names and prefixes.
#[must_use]
pub fn is_denied_plugin_env_name(name: &str) -> bool {
    is_dangerous_env_key(name)
        || RESERVED_HERMES_ENV_PREFIXES
            .iter()
            .any(|prefix| name.starts_with(prefix))
        || RESERVED_HERMES_ENV_NAMES.contains(&name)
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

/// Whether `name` is a bounded `UPPER_SNAKE` environment variable name.
fn validate_env_name(name: &str) -> HermesResult<()> {
    if name.len() > MAX_ENV_NAME_BYTES {
        return Err(HermesError::Validation(format!(
            "environment name exceeds the limit of {MAX_ENV_NAME_BYTES} bytes"
        )));
    }
    if !is_upper_snake(name) {
        return Err(HermesError::Validation(format!(
            "'{name}' is not an UPPER_SNAKE environment variable name"
        )));
    }
    Ok(())
}

/// One installed plugin's declaration of the environment names it uses.
///
/// `requires_env` names the plugin fails without, `optional_env` names it
/// merely prefers, and `schema_secrets` names the secrets its config schema
/// marks required. A name another plugin requires is fenced; a name that is
/// optional everywhere stays shareable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginEnvDeclaration {
    /// The declaring plugin's slug.
    pub plugin: String,
    /// Environment names the plugin requires.
    pub requires_env: BTreeSet<String>,
    /// Environment names the plugin optionally uses.
    pub optional_env: BTreeSet<String>,
    /// Secret names the plugin's config schema marks required.
    pub schema_secrets: BTreeSet<String>,
}

impl PluginEnvDeclaration {
    /// Validate one declaration up front: the plugin is a slug and every name
    /// is a bounded `UPPER_SNAKE` environment name. The denylist and the
    /// cross-plugin fences are enforced per call by
    /// [`PluginSecretsService`], so a refusal never depends on declaration
    /// order.
    pub fn new(
        plugin: &str,
        requires_env: &[&str],
        optional_env: &[&str],
        schema_secrets: &[&str],
    ) -> HermesResult<Self> {
        validate_slug(plugin, "plugin")?;
        for name in requires_env
            .iter()
            .chain(optional_env)
            .chain(schema_secrets)
        {
            validate_env_name(name)?;
        }
        Ok(Self {
            plugin: plugin.to_owned(),
            requires_env: requires_env.iter().copied().map(str::to_owned).collect(),
            optional_env: optional_env.iter().copied().map(str::to_owned).collect(),
            schema_secrets: schema_secrets.iter().copied().map(str::to_owned).collect(),
        })
    }

    /// Whether the plugin requires `name` itself: a `requires_env` entry or a
    /// required config-schema secret.
    fn requires(&self, name: &str) -> bool {
        self.requires_env.contains(name) || self.schema_secrets.contains(name)
    }

    /// Whether the plugin declared `name` at all.
    fn declares(&self, name: &str) -> bool {
        self.requires(name) || self.optional_env.contains(name)
    }
}

/// Receipt of one `secrets.delete` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SecretsDeleteReceipt {
    /// The declared value was present and has been removed.
    Removed,
    /// The profile `.env` never held the value: nothing was cleared, nothing
    /// was written, and no delete was emitted.
    NotPresent,
}

/// Hardened `secrets.set` / `secrets.delete` over the calling profile's
/// `.env`.
///
/// A plugin may only store or remove a name it declared - in `requires_env`,
/// `optional_env`, or as a required config-schema secret - and never a name
/// the env writer's denylist or the Hermes-internal denylist reserves, and
/// never a name another installed plugin requires; names that are optional
/// everywhere stay shareable. Values travel in [`Zeroizing<String>`], never
/// reach a `Debug` dump, and never reach an error message.
pub struct PluginSecretsService {
    env_path: PathBuf,
    declarations: BTreeMap<String, PluginEnvDeclaration>,
}

impl fmt::Debug for PluginSecretsService {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PluginSecretsService")
            .field("plugins", &self.declarations.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl PluginSecretsService {
    /// An empty service bound to the profile `.env` at `env_path`.
    pub fn new(env_path: impl Into<PathBuf>) -> Self {
        Self {
            env_path: env_path.into(),
            declarations: BTreeMap::new(),
        }
    }

    /// Register one installed plugin's declaration; a second declaration for
    /// the same plugin is refused rather than quietly merged.
    pub fn declare(&mut self, declaration: PluginEnvDeclaration) -> HermesResult<()> {
        if self.declarations.contains_key(&declaration.plugin) {
            return Err(HermesError::Conflict(format!(
                "plugin '{}' already declared its environment names",
                declaration.plugin
            )));
        }
        self.declarations
            .insert(declaration.plugin.clone(), declaration);
        Ok(())
    }

    /// The shared guards of `secrets.set` and `secrets.delete`: the name must
    /// survive the env writer's full denylist, must be one the calling plugin
    /// declared, and must not be a name another installed plugin requires.
    fn check_access(&self, plugin: &str, name: &str) -> HermesResult<()> {
        validate_slug(plugin, "plugin")?;
        validate_env_name(name)?;
        if is_denied_plugin_env_name(name) {
            return Err(HermesError::Security(format!(
                "'{name}' is a variable the host reads itself; declare the plugin's own"
            )));
        }
        let declaration = self.declarations.get(plugin).ok_or_else(|| {
            HermesError::NotFound(format!(
                "plugin '{plugin}' has no environment declaration in this profile"
            ))
        })?;
        if !declaration.declares(name) {
            return Err(HermesError::NotFound(format!(
                "'{name}' is not declared by plugin '{plugin}' in requires_env or optional_env"
            )));
        }
        for other in self.declarations.values() {
            if other.plugin != plugin && other.requires(name) {
                return Err(HermesError::Security(format!(
                    "'{name}' is required by plugin '{}'; it is not shareable",
                    other.plugin
                )));
            }
        }
        Ok(())
    }

    /// Check whether `plugin` declared and may read `name` in this profile.
    ///
    /// The exact declaration and cross-plugin ownership guards used for writes
    /// also apply to reads. A caller still needs to choose its owning profile's
    /// scope before reading the value itself.
    pub fn check_read(&self, plugin: &str, name: &str) -> HermesResult<()> {
        self.check_access(plugin, name)
    }

    /// `secrets.set`: store one declared value of `plugin` in the profile
    /// `.env`, atomically under the file's mutation lock.
    pub fn set(&self, plugin: &str, name: &str, value: &Zeroizing<String>) -> HermesResult<()> {
        self.check_access(plugin, name)?;
        if value.len() > MAX_SECRET_VALUE_BYTES {
            return Err(HermesError::Validation(format!(
                "secret value exceeds the limit of {MAX_SECRET_VALUE_BYTES} bytes"
            )));
        }
        SecretScope::mutate_locked(&self.env_path, false, |scope| {
            scope.set(name, value.as_str())?;
            Ok((true, ()))
        })
    }

    /// `secrets.delete`: remove one declared value of `plugin` from the
    /// profile `.env`, under the exact guards of [`Self::set`].
    ///
    /// A value the `.env` never held is a clean no-op with a
    /// [`SecretsDeleteReceipt::NotPresent`] receipt: nothing is mutated, the
    /// file is not rewritten, and no bogus delete is emitted.
    pub fn delete(&self, plugin: &str, name: &str) -> HermesResult<SecretsDeleteReceipt> {
        self.check_access(plugin, name)?;
        SecretScope::mutate_locked(&self.env_path, false, |scope| {
            let removed = scope.remove(name);
            let receipt = if removed {
                SecretsDeleteReceipt::Removed
            } else {
                SecretsDeleteReceipt::NotPresent
            };
            Ok((removed, receipt))
        })
    }
}

// ── Transactional backends service ──────────────────────────────────────────────────

/// Expand `${NAME}` placeholders in a raw config value through `lookup`.
///
/// A placeholder whose name is not a bounded ASCII `UPPER_SNAKE`
/// environment name, or that `lookup` cannot answer, is left untouched - so
/// an unresolvable pin never silently becomes an empty one, and the raw
/// `${VAR}` text always survives verbatim in the persisted config file.
pub fn expand_config_value(raw: &str, lookup: impl Fn(&str) -> Option<String>) -> String {
    let mut expanded = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find("${") {
        expanded.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find('}') else {
            expanded.push_str(&rest[start..]);
            return expanded;
        };
        let name = &after[..end];
        let token_end = start + 2 + end + 1;
        if is_placeholder_name(name) {
            if let Some(value) = lookup(name) {
                expanded.push_str(&value);
            } else {
                expanded.push_str(&rest[..token_end]);
            }
        } else {
            expanded.push_str(&rest[..token_end]);
        }
        rest = &rest[token_end..];
    }
    expanded.push_str(rest);
    expanded
}

/// Whether `name` is a bounded ASCII `UPPER_SNAKE` placeholder name.
fn is_placeholder_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_ENV_NAME_BYTES
        && name
            .bytes()
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_')
}

/// The backend families a plugin's own backends belong to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum BackendFamily {
    /// Text-to-speech backends, configured under the `tts` section.
    Tts,
    /// Transcription backends, configured under the `stt` section.
    Transcription,
    /// Web search and extraction backends, under the `web` section.
    Web,
    /// Browser automation backends, under the `browser` section.
    Browser,
}

impl BackendFamily {
    /// The family's canonical name, as `backends.select` addresses it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tts => "tts",
            Self::Transcription => "transcription",
            Self::Web => "web",
            Self::Browser => "browser",
        }
    }

    /// The config section the family's backends and settings live in.
    pub fn config_section(self) -> &'static str {
        match self {
            Self::Tts => "tts",
            Self::Transcription => "stt",
            Self::Web => "web",
            Self::Browser => "browser",
        }
    }

    /// The dotted config key that pins the family's backend in the user's
    /// config file.
    pub fn selection_key(self) -> &'static str {
        match self {
            Self::Tts => "tts.provider",
            Self::Transcription => "stt.provider",
            Self::Web => "web.backend",
            Self::Browser => "browser.engine",
        }
    }

    /// Whether `key` names this family's backend selection: the exact key
    /// [`Self::selection_key`] writes, its relative leaf (`provider`,
    /// `backend`, `engine`), or the family-spelled equivalent
    /// (`transcription.provider` for the `stt.provider` pin).
    pub fn is_selection_setting_key(self, key: &str) -> bool {
        let selection_key = self.selection_key();
        let Some((_, leaf)) = selection_key.rsplit_once('.') else {
            return key == selection_key;
        };
        if key == selection_key || key == leaf {
            return true;
        }
        let family_key = format!("{}.{}", self.as_str(), leaf);
        let section_key = format!("{}.{}", self.config_section(), leaf);
        key == family_key.as_str() || key == section_key.as_str()
    }

    /// Parse the family name `backends.select` addresses.
    pub fn parse(family: &str) -> HermesResult<Self> {
        match family {
            "tts" => Ok(Self::Tts),
            "transcription" | "stt" => Ok(Self::Transcription),
            "web" => Ok(Self::Web),
            "browser" => Ok(Self::Browser),
            _ => Err(HermesError::Validation(format!(
                "unknown backend family '{family}'"
            ))),
        }
    }
}

/// The host runtime's execution phase when a backends call arrives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionPhase {
    /// No model turn or tool call is active.
    Idle,
    /// A model turn is streaming or awaiting completion.
    ModelTurn,
    /// A tool call is in flight.
    ToolCall,
}

/// The human label of one execution phase.
fn phase_label(phase: ExecutionPhase) -> &'static str {
    match phase {
        ExecutionPhase::Idle => "idle",
        ExecutionPhase::ModelTurn => "model turn",
        ExecutionPhase::ToolCall => "tool call",
    }
}

/// The hosted action a backends call belongs to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InFlightAction {
    /// The call belongs to no action in flight.
    None,
    /// The host delegated the call to the plugin.
    Delegation,
    /// The call serves the hosted action it names.
    Hosted(String),
}

/// The context one backends call runs under: the execution phase and the
/// in-flight action it belongs to.
///
/// Backend selection is refused while a model turn or tool call is active,
/// and a hosted call outside a delegation must belong to an action in
/// flight.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendCallContext {
    /// Execution phase at the time of the call.
    pub phase: ExecutionPhase,
    /// The action the call belongs to.
    pub action: InFlightAction,
}

impl BackendCallContext {
    /// A context with its phase and action.
    pub fn new(phase: ExecutionPhase, action: InFlightAction) -> Self {
        Self { phase, action }
    }
}

/// Remote Config lock over backend families and selections.
///
/// A locked family refuses every selection and settings update for it; a
/// locked selection refuses selecting that backend. Both are honored before
/// anything is committed, so a settings update never lands while its
/// selection is locked.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct RemoteConfigLock {
    families: BTreeSet<BackendFamily>,
    selections: BTreeSet<(BackendFamily, String)>,
}

impl RemoteConfigLock {
    /// An empty lock.
    pub fn new() -> Self {
        Self::default()
    }

    /// Lock every selection of `family`.
    pub fn lock_family(&mut self, family: BackendFamily) {
        self.families.insert(family);
    }

    /// Lock one `family` selection to `backend`.
    pub fn lock_selection(&mut self, family: BackendFamily, backend: &str) {
        self.selections.insert((family, backend.to_owned()));
    }

    /// Whether the whole family is locked.
    pub fn is_family_locked(&self, family: BackendFamily) -> bool {
        self.families.contains(&family)
    }

    /// Whether the family's selection of `backend` is locked.
    pub fn is_selection_locked(&self, family: BackendFamily, backend: &str) -> bool {
        self.selections.contains(&(family, backend.to_owned()))
    }

    /// Whether selecting `backend` of `family` is locked: the family, or the
    /// selection itself.
    pub fn is_locked(&self, family: BackendFamily, backend: &str) -> bool {
        self.is_family_locked(family) || self.is_selection_locked(family, backend)
    }

    /// Whether nothing is locked.
    pub fn is_empty(&self) -> bool {
        self.families.is_empty() && self.selections.is_empty()
    }
}

/// Receipt of one committed backend selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendSelectionReceipt {
    /// The family whose selection changed.
    pub family: BackendFamily,
    /// The backend now selected.
    pub backend: String,
    /// The backend committed before, when one was.
    pub previous: Option<String>,
}

/// Receipt of one committed `backends.update_config` transaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendConfigReceipt {
    /// The family whose settings were updated.
    pub family: BackendFamily,
    /// The setting keys written, in sorted order.
    pub updated: Vec<String>,
    /// The selection committed with the settings, when one was requested.
    pub selection: Option<BackendSelectionReceipt>,
}

/// Validate the settings of one `backends.update_config` call: every key
/// stays under the family's config section, never writes the family's backend
/// selection, carries no secret marker, and every value is bounded text
/// without NUL bytes.
fn validate_backend_settings(
    family: BackendFamily,
    settings: &BTreeMap<String, String>,
) -> HermesResult<Vec<(String, String)>> {
    if settings.len() > MAX_BACKEND_SETTINGS {
        return Err(HermesError::Validation(format!(
            "backend settings exceed the limit of {MAX_BACKEND_SETTINGS} keys"
        )));
    }
    let section_prefix = format!("{}.", family.config_section());
    let mut validated = Vec::with_capacity(settings.len());
    for (key, value) in settings {
        validate_setting_key(key)?;
        if family.is_selection_setting_key(key) {
            return Err(HermesError::Security(format!(
                "backend setting '{key}' is the '{}' selection key; use backends.select",
                family.as_str()
            )));
        }
        if !key.starts_with(section_prefix.as_str()) {
            return Err(HermesError::Validation(format!(
                "backend setting '{key}' does not belong to the '{}' section",
                family.config_section()
            )));
        }
        if is_secret_key(key) {
            return Err(HermesError::Security(format!(
                "backend setting '{key}' can carry a secret; use the secrets service"
            )));
        }
        if value.len() > MAX_SETTING_VALUE_BYTES {
            return Err(HermesError::Validation(format!(
                "backend setting '{key}' exceeds the limit of {MAX_SETTING_VALUE_BYTES} bytes"
            )));
        }
        if value.contains('\0') {
            return Err(HermesError::Validation(format!(
                "backend setting '{key}' must not contain NUL bytes"
            )));
        }
        validated.push((key.clone(), value.clone()));
    }
    Ok(validated)
}

/// Transactional `backends` service over a plugin's own backend families.
///
/// `backends.select` and `backends.update_config` share one guard chain: the
/// call context refuses an active model turn or tool call and a hosted call
/// with no action in flight; a Remote Config lock refuses the family or
/// selection; the requested backend must be the name the host resolves it to
/// (judged on expanded config); and when the user's config file already pins
/// the family, the pin - judged on its expanded value - must match, while the
/// raw `${VAR}` placeholder stays untouched in the persisted file. A
/// combined settings-and-selection update commits in one transaction: every
/// guard runs before the first mutation, so a refusal leaves the document
/// and the committed selections exactly as they were.
pub struct PluginBackendsService {
    plugin: String,
    families: BTreeSet<BackendFamily>,
    document: BTreeMap<String, String>,
    selections: BTreeMap<BackendFamily, String>,
    remote: RemoteConfigLock,
    resolution: BTreeMap<BackendFamily, BTreeMap<String, String>>,
    env: BTreeMap<String, String>,
}

impl fmt::Debug for PluginBackendsService {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PluginBackendsService")
            .field("plugin", &self.plugin)
            .field("families", &self.families)
            .field("selections", &self.selections)
            .finish_non_exhaustive()
    }
}

impl PluginBackendsService {
    /// A service for `plugin` covering its own `families`; the persisted
    /// document starts empty.
    pub fn new(plugin: &str, families: &[BackendFamily]) -> HermesResult<Self> {
        validate_slug(plugin, "plugin")?;
        if families.is_empty() {
            return Err(HermesError::Validation(
                "a backends service needs at least one backend family".to_owned(),
            ));
        }
        Ok(Self {
            plugin: plugin.to_owned(),
            families: families.iter().copied().collect(),
            document: BTreeMap::new(),
            selections: BTreeMap::new(),
            remote: RemoteConfigLock::new(),
            resolution: BTreeMap::new(),
            env: BTreeMap::new(),
        })
    }

    /// Seed one raw persisted config value - the user's own pin or setting -
    /// placeholder text included.
    pub fn with_config_value(mut self, key: &str, raw_value: &str) -> HermesResult<Self> {
        validate_setting_key(key)?;
        if raw_value.len() > MAX_SETTING_VALUE_BYTES {
            return Err(HermesError::Validation(format!(
                "config value exceeds the limit of {MAX_SETTING_VALUE_BYTES} bytes"
            )));
        }
        if raw_value.contains('\0') {
            return Err(HermesError::Validation(
                "config value must not contain NUL bytes".to_owned(),
            ));
        }
        self.document.insert(key.to_owned(), raw_value.to_owned());
        Ok(self)
    }

    /// Seed one expansion source for `${VAR}` placeholders.
    pub fn with_env_value(mut self, name: &str, value: &str) -> HermesResult<Self> {
        if !is_placeholder_name(name) {
            return Err(HermesError::Validation(format!(
                "'{name}' is not an environment placeholder name"
            )));
        }
        self.env.insert(name.to_owned(), value.to_owned());
        Ok(self)
    }

    /// Set the Remote Config lock the service honors.
    pub fn with_remote_lock(mut self, lock: RemoteConfigLock) -> Self {
        self.remote = lock;
        self
    }

    /// Teach the service one host resolution: `alias` of `family` resolves to
    /// `canonical`, so a selection of the alias is refused. The alias is a
    /// backend slug; the canonical name is raw config text - a `${VAR}`
    /// placeholder included - expanded when the resolution is judged.
    pub fn with_resolution(
        mut self,
        family: BackendFamily,
        alias: &str,
        canonical: &str,
    ) -> HermesResult<Self> {
        validate_slug(alias, "backend")?;
        if canonical.is_empty()
            || canonical.len() > MAX_SETTING_VALUE_BYTES
            || canonical.contains('\0')
        {
            return Err(HermesError::Validation(
                "the resolved backend name must be bounded non-empty text".to_owned(),
            ));
        }
        self.resolution
            .entry(family)
            .or_default()
            .insert(alias.to_owned(), canonical.to_owned());
        Ok(self)
    }

    /// The committed selection of `family`, when one was committed.
    pub fn selection(&self, family: BackendFamily) -> Option<&str> {
        self.selections.get(&family).map(String::as_str)
    }

    /// The raw persisted config value of `key`, placeholder text untouched.
    pub fn config_value(&self, key: &str) -> Option<&str> {
        self.document.get(key).map(String::as_str)
    }

    /// The raw persisted config document, placeholder text untouched.
    pub fn document(&self) -> &BTreeMap<String, String> {
        &self.document
    }

    /// The shared call-context guard: no selection or settings change may run
    /// while a model turn or tool call is active, a hosted call outside a
    /// delegation must belong to an action in flight, and the plugin must
    /// cover the family.
    fn check_call_context(
        &self,
        ctx: &BackendCallContext,
        family: BackendFamily,
    ) -> HermesResult<()> {
        if matches!(
            ctx.phase,
            ExecutionPhase::ModelTurn | ExecutionPhase::ToolCall
        ) {
            return Err(HermesError::Conflict(format!(
                "backend changes for '{}' are refused while a {} is active",
                family.as_str(),
                phase_label(ctx.phase)
            )));
        }
        if ctx.action == InFlightAction::None {
            return Err(HermesError::Conflict(format!(
                "a hosted backend call for '{}' must belong to an action in flight",
                family.as_str()
            )));
        }
        if !self.families.contains(&family) {
            return Err(HermesError::Validation(format!(
                "plugin '{}' provides no '{}' backends",
                self.plugin,
                family.as_str()
            )));
        }
        Ok(())
    }

    /// The shared selection guard: the Remote Config lock, the host
    /// resolution of the requested backend name, and the user's existing pin -
    /// judged on expanded values - all run before anything commits.
    fn check_selection(&self, family: BackendFamily, backend: &str) -> HermesResult<()> {
        validate_slug(backend, "backend")?;
        if self.remote.is_locked(family, backend) {
            return Err(HermesError::Conflict(format!(
                "remote config locks the '{}' selection of '{}'",
                backend,
                family.as_str()
            )));
        }
        let resolved = self.resolve_backend(family, backend);
        if resolved != backend {
            return Err(HermesError::Conflict(format!(
                "the host resolves backend '{backend}' of '{}' to '{resolved}'",
                family.as_str()
            )));
        }
        if let Some(raw) = self.document.get(family.selection_key()) {
            let expanded = expand_config_value(raw, |name| self.env.get(name).cloned());
            if expanded != backend {
                return Err(HermesError::Conflict(format!(
                    "the user's config pins '{}' to '{expanded}'",
                    family.selection_key()
                )));
            }
        }
        Ok(())
    }

    /// The backend name the host resolves `name` to for `family`, judged on
    /// expanded config values.
    fn resolve_backend(&self, family: BackendFamily, name: &str) -> String {
        let canonical = self
            .resolution
            .get(&family)
            .and_then(|aliases| aliases.get(name))
            .map_or_else(|| name.to_owned(), String::clone);
        expand_config_value(&canonical, |env_name| self.env.get(env_name).cloned())
    }

    /// Commit one selection after every guard passed: the selection is
    /// recorded and - only when the user's config file does not already pin
    /// the family - written into the document as a literal, so a raw
    /// `${VAR}` pin is never rewritten with its expanded value.
    fn commit_selection(
        &mut self,
        family: BackendFamily,
        backend: &str,
    ) -> BackendSelectionReceipt {
        let previous = self.selections.get(&family).cloned();
        let key = family.selection_key();
        if !self.document.contains_key(key) {
            self.document.insert(key.to_owned(), backend.to_owned());
        }
        self.selections.insert(family, backend.to_owned());
        BackendSelectionReceipt {
            family,
            backend: backend.to_owned(),
            previous,
        }
    }

    /// `backends.select`: select `backend` of `family`.
    pub fn select(
        &mut self,
        ctx: &BackendCallContext,
        family: BackendFamily,
        backend: &str,
    ) -> HermesResult<BackendSelectionReceipt> {
        self.check_call_context(ctx, family)?;
        self.check_selection(family, backend)?;
        Ok(self.commit_selection(family, backend))
    }

    /// `backends.update_config`: change the plugin's backend settings of
    /// `family` and - when `select` names a backend - commit the selection
    /// with them in one transaction.
    ///
    /// Every guard runs before the first mutation: the call context, the
    /// family lock (and, with a selection, the selection lock), the settings
    /// keys and values, the host resolution of the selected name, and the
    /// user's existing pin. A settings entry that names the family's own
    /// selection key is refused, so this path can never bypass
    /// [`Self::select`] or a Remote Config selection lock. A refusal leaves
    /// the document and the committed selections exactly as they were - the
    /// settings are never partially saved while a selection is locked.
    pub fn update_config(
        &mut self,
        ctx: &BackendCallContext,
        family: BackendFamily,
        settings: &BTreeMap<String, String>,
        select: Option<&str>,
    ) -> HermesResult<BackendConfigReceipt> {
        self.check_call_context(ctx, family)?;
        if self.remote.is_family_locked(family) {
            return Err(HermesError::Conflict(format!(
                "remote config locks the '{}' family",
                family.as_str()
            )));
        }
        let validated = validate_backend_settings(family, settings)?;
        if let Some(backend) = select {
            self.check_selection(family, backend)?;
        }
        for (key, value) in validated {
            self.document.insert(key, value);
        }
        let selection = select.map(|backend| self.commit_selection(family, backend));
        Ok(BackendConfigReceipt {
            family,
            updated: settings.keys().cloned().collect(),
            selection,
        })
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::similar_names,
    clippy::too_many_lines
)]
mod tests {
    use std::collections::BTreeSet;

    use hermes_core::config::UPSTREAM_CONFIG_KEYS;
    use hermes_core::{
        HermesError, SecretScope, is_known_env_secret_key, is_known_upstream_config_key,
        parse_and_classify_config_keys,
    };
    use tempfile::tempdir;
    use zeroize::Zeroizing;

    use super::*;

    fn yaml(raw: &str) -> Value {
        serde_yaml_ng::from_str(raw).unwrap()
    }

    fn idle_delegated() -> BackendCallContext {
        BackendCallContext::new(ExecutionPhase::Idle, InFlightAction::Delegation)
    }

    fn idle_hosted() -> BackendCallContext {
        BackendCallContext::new(
            ExecutionPhase::Idle,
            InFlightAction::Hosted("action-1".to_owned()),
        )
    }

    const CAMEL_AND_COMPACT_SECRET_KEYS: &[&str] = &[
        "privateKey",
        "privatekey",
        "privatekeys",
        "signingKey",
        "accessKey",
        "sshKey",
        "apiKey",
        "clientSecret",
    ];

    // ── Host settings ─────────────────────────────────────────────────────────────

    #[test]
    fn host_settings_read_allowlist_namespaces_and_refusals() {
        let policy = HostSettingsPolicy::with_plugins(["alpha", "beta"]).unwrap();
        let root = yaml(
            "terminal:\n  backend: local\n  alpha_shell: zsh\nbrowser:\n  engine: chromium\n  \
             alpha:\n    engine: gecko\ngateway:\n  strict: true\nvoice:\n  barge_in: true\nweb:\n  \
             search_backend: searxng\nauxiliary:\n  vision:\n    model: vision-model\n",
        );
        let service = HostSettingsService::new(policy, root);

        // Allowlisted non-secret keys across all six sections.
        assert_eq!(
            service.get("alpha", "terminal.backend").unwrap().unwrap(),
            Value::from("local")
        );
        assert_eq!(
            service.get("alpha", "browser.engine").unwrap().unwrap(),
            Value::from("chromium")
        );
        assert_eq!(
            service.get("alpha", "gateway.strict").unwrap().unwrap(),
            Value::from(true)
        );
        assert_eq!(
            service.get("alpha", "voice.barge_in").unwrap().unwrap(),
            Value::from(true)
        );
        assert_eq!(
            service.get("alpha", "web.search_backend").unwrap().unwrap(),
            Value::from("searxng")
        );
        assert_eq!(
            service
                .get("alpha", "auxiliary.vision.model")
                .unwrap()
                .unwrap(),
            Value::from("vision-model")
        );

        // The plugin's own namespace, at any depth below `browser.<plugin>.`.
        assert_eq!(
            service
                .get("alpha", "terminal.alpha_shell")
                .unwrap()
                .unwrap(),
            Value::from("zsh")
        );
        assert_eq!(
            service
                .get("alpha", "browser.alpha.engine")
                .unwrap()
                .unwrap(),
            Value::from("gecko")
        );

        // An allowlisted key the document does not configure answers None.
        assert!(service.get("alpha", "terminal.cwd").unwrap().is_none());

        // Unlisted host keys are refused.
        for key in ["model", "security.mode", "terminal.not_a_thing", "plugins"] {
            assert!(service.get("alpha", key).is_err(), "read {key}");
        }

        // Secret-bearing keys are refused, allowlisted sections included.
        for key in [
            "auxiliary.vision.api_key",
            "voice.gpt_live.auth",
            "terminal.alpha_api_key",
            "browser.alpha.client_secret",
        ] {
            let err = service.get("alpha", key).unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{key}: {err:?}");
        }

        // Malformed keys - empty, control-bearing, traversal-shaped - are
        // refused before any lookup.
        for key in [
            "",
            "terminal.",
            "terminal..backend",
            "terminal...\nx",
            "terminal.alpha\nshell",
            "browser.alpha/../engine",
            "terminal.../../etc",
            "terminal.../etc/passwd",
        ] {
            assert!(service.get("alpha", key).is_err(), "read {key:?}");
        }

        // Path separators inside a segment are refused as traversal.
        for key in [
            "terminal.al/pha",
            "terminal.al\\pha",
            "browser.al/pha",
            "browser.al\\pha",
        ] {
            let err = service.get("alpha", key).unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{key}: {err:?}");
        }

        // Oversized keys and values fail closed.
        let oversized_key = format!("terminal.{}", "a".repeat(MAX_SETTING_KEY_BYTES));
        assert!(service.get("alpha", &oversized_key).is_err());
        let huge_root = yaml(&format!(
            "terminal:\n  backend: {}\n",
            "x".repeat(MAX_SETTING_VALUE_BYTES + 1)
        ));
        let huge = HostSettingsService::new(
            HostSettingsPolicy::with_plugins(["alpha"]).unwrap(),
            huge_root,
        );
        let err = huge.get("alpha", "terminal.backend").unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err:?}");
    }

    #[test]
    fn host_settings_cross_plugin_ownership_spans_every_installed_plugin() {
        // `sleepy` is installed but disabled and never loaded: the policy
        // judges against the installed-or-configured set, so its namespace
        // stays fenced no matter its enabled state or load order.
        let policy = HostSettingsPolicy::with_plugins(["alpha", "sleepy", "foo", "foo_x"]).unwrap();

        // One plugin can never claim another installed plugin's namespace.
        let stolen = policy.may_read("alpha", "terminal.sleepy_cmd").unwrap_err();
        assert!(matches!(stolen, HermesError::Security(_)), "{stolen:?}");
        let stolen_browser = policy
            .may_read("alpha", "browser.sleepy.engine")
            .unwrap_err();
        assert!(
            matches!(stolen_browser, HermesError::Security(_)),
            "{stolen_browser:?}"
        );

        // The owning plugin reads its own keys, even while disabled.
        assert!(policy.may_read("sleepy", "terminal.sleepy_cmd").is_ok());
        assert!(policy.may_read("sleepy", "browser.sleepy.engine").is_ok());
        assert!(policy.may_read("alpha", "terminal.alpha_cmd").is_ok());
        assert!(policy.may_read("alpha", "browser.alpha.engine").is_ok());

        // The longest matching plugin owns a `terminal.<plugin>_*` key, so a
        // plugin whose name is a strict prefix of another's cannot claim the
        // longer plugin's keys.
        let stolen_prefix = policy.may_read("foo", "terminal.foo_x_cmd").unwrap_err();
        assert!(
            matches!(stolen_prefix, HermesError::Security(_)),
            "{stolen_prefix:?}"
        );
        assert!(policy.may_read("foo_x", "terminal.foo_x_cmd").is_ok());
        assert!(policy.may_read("foo", "terminal.foo_cmd").is_ok());

        // A namespace naming no installed or configured plugin is unlisted.
        for key in [
            "terminal.unknown_cmd",
            "browser.unknown.engine",
            "browser.alpha",
            "terminal.alpha",
        ] {
            assert!(policy.may_read("alpha", key).is_err(), "read {key}");
        }

        // Registering a plugin after construction fences its namespace at
        // once - the load-order gap stays closed.
        let mut late = HostSettingsPolicy::with_plugins(["alpha"]).unwrap();
        assert!(late.may_read("alpha", "terminal.beta_cmd").is_err());
        late.install_plugin("beta").unwrap();
        let fenced = late.may_read("alpha", "terminal.beta_cmd").unwrap_err();
        assert!(matches!(fenced, HermesError::Security(_)), "{fenced:?}");
        assert!(late.may_read("beta", "terminal.beta_cmd").is_ok());
        late.forget_plugin("beta");
        assert!(late.may_read("beta", "terminal.beta_cmd").is_err());

        // Malformed plugin names never reach the namespace checks.
        assert!(HostSettingsPolicy::with_plugins(["Not-A-Slug"]).is_err());
    }

    #[test]
    fn host_settings_refuse_removed_entries_and_unsafe_nested_values() {
        let policy = HostSettingsPolicy::with_plugins(["alpha"]).unwrap();
        let root = yaml(
            "browser:\n  cdp_url: http://127.0.0.1:9222\n  camofox:\n    api_key: camofox-secret\n  \
             chromium_args:\n    - --headless\nterminal:\n  docker_env:\n    SERVICE_TOKEN: secret\n\
             voice:\n  gpt_live:\n    model: gpt-live\n    auth:\n      token: secret\n  grok_live:\n    \
             model: grok-live\n    voice: grok\n  elevenlabs_live:\n    model: eleven\n    proxy_url: \
             http://127.0.0.1:8080\ngateway:\n  api_server:\n    history_tool_output_max_chars: 128\n    \
             credentials:\n      value: secret\n",
        );
        let service = HostSettingsService::new(policy, root);

        // Container maps and credential-bearing entries are no longer in the
        // raw allowlist.
        for key in [
            "browser.cdp_url",
            "browser.camofox",
            "terminal.docker_env",
            "voice.gpt_live",
            "voice.grok_live",
        ] {
            let err = service.get("alpha", key).unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{key}: {err:?}");
        }

        // Non-secret leaves of those sections remain readable.
        assert_eq!(
            service
                .get("alpha", "voice.gpt_live.model")
                .unwrap()
                .unwrap(),
            Value::from("gpt-live")
        );
        assert_eq!(
            service
                .get("alpha", "voice.grok_live.voice")
                .unwrap()
                .unwrap(),
            Value::from("grok")
        );

        // An allowlisted container hiding a nested credential key is refused.
        let nested_secret = service.get("alpha", "gateway.api_server").unwrap_err();
        assert!(
            matches!(nested_secret, HermesError::Security(_)),
            "{nested_secret:?}"
        );

        // An allowlisted container carrying a private/loopback URL is refused.
        let nested_url = service.get("alpha", "voice.elevenlabs_live").unwrap_err();
        assert!(
            matches!(nested_url, HermesError::Security(_)),
            "{nested_url:?}"
        );

        // Sequences are walked too: a mapping inside one cannot hide a key.
        let sequence_root =
            yaml("browser:\n  chromium_args:\n    - args:\n        api_key: nested-secret\n");
        let sequence = HostSettingsService::new(
            HostSettingsPolicy::with_plugins(["alpha"]).unwrap(),
            sequence_root,
        );
        let sequence_err = sequence.get("alpha", "browser.chromium_args").unwrap_err();
        assert!(
            matches!(sequence_err, HermesError::Security(_)),
            "{sequence_err:?}"
        );
    }

    #[test]
    fn host_settings_refuse_secret_key_spellings_and_unsafe_scalar_urls() {
        let root = yaml(
            "terminal:\n  alpha_api-key: nested-value\n  alpha_signing-key: nested-value\n  \
             alpha_ssh_key: nested-value\n  alpha_key: nested-value\n  alpha_keys: nested-value\n",
        );
        let service =
            HostSettingsService::new(HostSettingsPolicy::with_plugins(["alpha"]).unwrap(), root);
        for suffix in ["api-key", "signing-key", "ssh_key", "key", "keys"] {
            let key = format!("terminal.alpha_{suffix}");
            let error = service.get("alpha", &key).unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{key}");
        }

        for bad in [
            "https://user:pass@api.example.invalid/v1",
            "http://169.254.169.254/latest/meta-data",
        ] {
            let root = yaml(&format!("auxiliary:\n  vision:\n    base_url: {bad}\n"));
            let service = HostSettingsService::new(
                HostSettingsPolicy::with_plugins(["alpha"]).unwrap(),
                root,
            );
            let error = service
                .get("alpha", "auxiliary.vision.base_url")
                .unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{bad}");
        }

        let safe = HostSettingsService::new(
            HostSettingsPolicy::with_plugins(["alpha"]).unwrap(),
            yaml("auxiliary:\n  vision:\n    base_url: https://api.example.invalid/v1\n"),
        );
        assert_eq!(
            safe.get("alpha", "auxiliary.vision.base_url")
                .unwrap()
                .unwrap(),
            Value::from("https://api.example.invalid/v1")
        );
    }

    #[test]
    fn host_terminal_namespaces_normalize_hyphens_and_reject_ambiguous_plugins() {
        let policy = HostSettingsPolicy::with_plugins(["voice-kit", "alpha"]).unwrap();

        // `voice-kit` owns the normalized `terminal.voice_kit_*` prefix.
        assert!(
            policy
                .may_read("voice-kit", "terminal.voice_kit_foo")
                .is_ok()
        );
        assert!(policy.may_read("alpha", "terminal.alpha_foo").is_ok());

        // Another plugin cannot claim the normalized prefix.
        let stolen = policy
            .may_read("alpha", "terminal.voice_kit_foo")
            .unwrap_err();
        assert!(matches!(stolen, HermesError::Security(_)), "{stolen:?}");

        // Two distinct plugins normalizing to one terminal prefix are refused
        // at registration, and a later install cannot create the ambiguity.
        let ambiguous = HostSettingsPolicy::with_plugins(["voice-kit", "voice_kit"]).unwrap_err();
        assert!(
            matches!(ambiguous, HermesError::Security(_)),
            "{ambiguous:?}"
        );
        let mut single = HostSettingsPolicy::with_plugins(["voice-kit"]).unwrap();
        let install_err = single.install_plugin("voice_kit").unwrap_err();
        assert!(
            matches!(install_err, HermesError::Security(_)),
            "{install_err:?}"
        );
        assert_eq!(single.plugins().len(), 1);
        assert!(
            single
                .may_read("voice-kit", "terminal.voice_kit_foo")
                .is_ok()
        );
    }

    // ── Legacy config key fallback ────────────────────────────────────────────────

    #[test]
    fn legacy_config_key_fallback_reads_read_only_and_refuses_reserved_sections() {
        // Reserved top-level sections fail closed.
        for section in [
            "terminal", "stt", "plugins", "gateway", "voice", "web", "browser", "secrets",
        ] {
            let err = LegacyConfigKeyPolicy::new(section).unwrap_err();
            assert!(
                matches!(err, HermesError::Security(_)),
                "{section}: {err:?}"
            );
            assert!(is_reserved_config_section(section));
        }
        assert!(LegacyConfigKeyPolicy::new("my-plugin").is_ok());

        let raw = "myplugin:\n  greeting: legacy-hello\n  nested:\n    value: seven\nplugins:\n  \
                   alpha:\n    greeting: primary-hello\n";
        // The read-only fallback never alters the configuration warning
        // lists: classification is identical before and after every read.
        let before = parse_and_classify_config_keys(raw).unwrap();
        let reader = PluginSettingsService::new(yaml(raw), "alpha", Some("myplugin")).unwrap();

        // The primary section wins; the legacy section answers the rest.
        assert_eq!(
            reader.get("greeting").unwrap().unwrap(),
            Value::from("primary-hello")
        );
        assert_eq!(
            reader.get("nested.value").unwrap().unwrap(),
            Value::from("seven")
        );
        assert!(reader.get("missing").unwrap().is_none());
        let after = parse_and_classify_config_keys(raw).unwrap();
        assert_eq!(before, after);

        // Secret-bearing keys never travel through settings reads.
        let err = reader.get("my_api_key").unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err:?}");

        // Without a legacy declaration, the missing primary key is None.
        let bare = PluginSettingsService::new(yaml(raw), "alpha", None).unwrap();
        assert!(bare.get("nested.value").unwrap().is_none());

        // A plugin whose primary section is absent falls back wholesale.
        let orphan = PluginSettingsService::new(yaml(raw), "nomad", Some("myplugin")).unwrap();
        assert_eq!(
            orphan.get("greeting").unwrap().unwrap(),
            Value::from("legacy-hello")
        );

        // The manifest declaration parses, and fails closed on reserved or
        // malformed entries.
        let manifest = yaml("name: alpha\nlegacy_config_key: myplugin\n");
        assert_eq!(
            parse_legacy_config_key(&manifest)
                .unwrap()
                .unwrap()
                .section(),
            "myplugin"
        );
        assert!(
            parse_legacy_config_key(&yaml("name: alpha\n"))
                .unwrap()
                .is_none()
        );
        assert!(parse_legacy_config_key(&yaml("name: alpha\nlegacy_config_key: stt\n")).is_err());
        assert!(parse_legacy_config_key(&yaml("name: alpha\nlegacy_config_key: [stt]\n")).is_err());
    }

    #[test]
    fn legacy_config_key_refuses_new_reserved_sections_and_sibling_plugin_slugs() {
        for section in [
            "a2a_agents",
            "bot_peers",
            "dashboard_auth",
            "file_tools",
            "irc",
            "line",
            "mcp_servers",
            "provider_routing",
            "simplex",
            "teams",
            "whatsapp_cloud",
            "worktree_sync",
        ] {
            let err = LegacyConfigKeyPolicy::new(section).unwrap_err();
            assert!(
                matches!(err, HermesError::Security(_)),
                "{section}: {err:?}"
            );
            assert!(is_reserved_config_section(section));
        }

        let known: BTreeSet<String> = ["alpha", "voice-kit"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        for (plugin, collision) in [("voice-kit", "alpha"), ("alpha", "voice_kit")] {
            let err = LegacyConfigKeyPolicy::new_for_plugin(plugin, collision, &known).unwrap_err();
            assert!(
                matches!(err, HermesError::Security(_)),
                "{plugin}/{collision}: {err:?}"
            );
        }

        // A plugin may reuse its own slug, including the normalized spelling,
        // as long as no other installed plugin normalizes to it.
        let own_known: BTreeSet<String> = ["voice-kit".to_owned()].into_iter().collect();
        assert_eq!(
            LegacyConfigKeyPolicy::new_for_plugin("voice-kit", "voice_kit", &own_known)
                .unwrap()
                .section(),
            "voice_kit"
        );

        // Configured siblings fence the fallback even through the three-arg
        // constructor.
        let configured =
            yaml("plugins:\n  beta:\n    greeting: hi\nlegacy-sibling:\n  greeting: stale\n");
        let configured_err =
            PluginSettingsService::new(configured, "alpha", Some("beta")).unwrap_err();
        assert!(
            matches!(configured_err, HermesError::Security(_)),
            "{configured_err:?}"
        );

        // Installed-but-not-configured siblings are fenced when the caller
        // supplies the complete known-plugin set.
        let installed_only: BTreeSet<String> = ["beta".to_owned()].into_iter().collect();
        let installed_err = PluginSettingsService::new_with_known_plugins(
            yaml("alpha: {}\n"),
            "alpha",
            Some("beta"),
            &installed_only,
        )
        .unwrap_err();
        assert!(
            matches!(installed_err, HermesError::Security(_)),
            "{installed_err:?}"
        );

        let manifest = yaml("name: alpha\nlegacy_config_key: beta\n");
        let parsed_err =
            parse_legacy_config_key_with_plugins(&manifest, "alpha", &installed_only).unwrap_err();
        assert!(
            matches!(parsed_err, HermesError::Security(_)),
            "{parsed_err:?}"
        );
    }

    #[test]
    fn plugin_settings_refuse_host_owned_plugins_subkeys() {
        // Every host-owned `plugins.*` control surface is fenced, including
        // the two most sensitive registry/configuration names.
        for slug in RESERVED_PLUGINS_SUBKEYS {
            let root = yaml(&format!("plugins:\n  {slug}:\n    value: host-owned\n"));
            let err = PluginSettingsService::new(root, slug, None).unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{slug}: {err:?}");
        }

        // A normal plugin mapping remains readable.
        let root = yaml("plugins:\n  alpha:\n    greeting: hi\n");
        let reader = PluginSettingsService::new(root, "alpha", None).unwrap();
        assert_eq!(reader.get("greeting").unwrap().unwrap(), Value::from("hi"));
    }

    #[test]
    fn plugin_settings_refuse_nested_secrets_in_primary_and_legacy() {
        for (raw, legacy) in [
            (
                "plugins:\n  alpha:\n    client:\n      api_key: nested-value\n",
                None,
            ),
            (
                "plugins:\n  alpha: {}\nlegacy_alpha:\n  client:\n    api_key: nested-value\n",
                Some("legacy_alpha"),
            ),
        ] {
            let reader = PluginSettingsService::new(yaml(raw), "alpha", legacy).unwrap();
            let error = reader.get("client").unwrap_err();
            assert!(matches!(error, HermesError::Security(_)));
            assert!(!error.to_string().contains("nested-value"));
        }

        let clean = PluginSettingsService::new(
            yaml("plugins:\n  alpha:\n    client:\n      model: vision-model\n"),
            "alpha",
            None,
        )
        .unwrap();
        let client = clean.get("client").unwrap().unwrap();
        assert_eq!(
            lookup_dotted(&client, "model"),
            Some(&Value::from("vision-model"))
        );
    }

    #[test]
    fn plugin_settings_refuse_secret_key_spellings() {
        let root = yaml(
            "plugins:\n  alpha:\n    api-key: nested-value\n    signing-key: nested-value\n    \
             ssh_key: nested-value\n    key: nested-value\n    keys: nested-value\n",
        );
        let reader = PluginSettingsService::new(root, "alpha", None).unwrap();
        for key in ["api-key", "signing-key", "ssh_key", "key", "keys"] {
            let error = reader.get(key).unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{key}");
        }
    }

    #[test]
    fn plugin_settings_refuse_unsafe_scalar_urls_in_primary_and_legacy() {
        for bad in [
            "https://user:pass@api.example.invalid/v1",
            "http://169.254.169.254/latest/meta-data",
        ] {
            let primary = PluginSettingsService::new(
                yaml(&format!("plugins:\n  alpha:\n    client: {bad}\n")),
                "alpha",
                None,
            )
            .unwrap();
            let legacy = PluginSettingsService::new(
                yaml(&format!(
                    "plugins:\n  alpha: {{}}\nlegacy_alpha:\n  client: {bad}\n"
                )),
                "alpha",
                Some("legacy_alpha"),
            )
            .unwrap();
            for reader in [primary, legacy] {
                let error = reader.get("client").unwrap_err();
                assert!(matches!(error, HermesError::Security(_)), "{bad}");
            }
        }

        let primary = PluginSettingsService::new(
            yaml("plugins:\n  alpha:\n    client: https://api.example.invalid/v1\n"),
            "alpha",
            None,
        )
        .unwrap();
        let legacy = PluginSettingsService::new(
            yaml(
                "plugins:\n  alpha: {}\nlegacy_alpha:\n  client: https://api.example.invalid/v1\n",
            ),
            "alpha",
            Some("legacy_alpha"),
        )
        .unwrap();
        for reader in [primary, legacy] {
            assert_eq!(
                reader.get("client").unwrap().unwrap(),
                Value::from("https://api.example.invalid/v1")
            );
        }
    }

    #[test]
    fn whatwg_url_variants_fail_closed_across_settings_reads() {
        for bad in [
            r"https:\\169.254.169.254\latest",
            r"https:/\169.254.169.254/latest",
            r"https:\/\/169.254.169.254/latest",
            r"https:\\user:pass@api.example.invalid\v1",
            "https:169.254.169.254/latest",
            "https:user:pass@api.example.invalid/v1",
            "https:\t//169.254.169.254/latest",
            "https:\r//169.254.169.254/latest",
            "https:\n//169.254.169.254/latest",
            "h\tt\ntps:169.254.169.254/latest",
        ] {
            assert_eq!(
                url_text(&Value::from(bad)),
                Some(bad),
                "URL detection {bad:?}"
            );
            let validator_err = validate_provider_url(bad).unwrap_err();
            assert!(
                matches!(validator_err, HermesError::Security(_)),
                "validator {bad}: {validator_err:?}"
            );

            for (root, key) in [
                (
                    yaml(&format!("auxiliary:\n  vision:\n    base_url: {bad:?}\n")),
                    "auxiliary.vision.base_url",
                ),
                (
                    yaml(&format!(
                        "auxiliary:\n  vision:\n    extra_body:\n      endpoint: {bad:?}\n"
                    )),
                    "auxiliary.vision.extra_body",
                ),
            ] {
                let host = HostSettingsService::new(
                    HostSettingsPolicy::with_plugins(["alpha"]).unwrap(),
                    root,
                );
                let host_err = host.get("alpha", key).unwrap_err();
                assert!(
                    matches!(host_err, HermesError::Security(_)),
                    "host {key} {bad}: {host_err:?}"
                );
            }

            for (raw, legacy) in [
                (format!("plugins:\n  alpha:\n    client: {bad:?}\n"), None),
                (
                    format!("plugins:\n  alpha: {{}}\nlegacy_alpha:\n  client: {bad:?}\n"),
                    Some("legacy_alpha"),
                ),
                (
                    format!("plugins:\n  alpha:\n    client:\n      endpoint: {bad:?}\n"),
                    None,
                ),
                (
                    format!(
                        "plugins:\n  alpha: {{}}\nlegacy_alpha:\n  client:\n    endpoint: {bad:?}\n"
                    ),
                    Some("legacy_alpha"),
                ),
            ] {
                let reader = PluginSettingsService::new(yaml(&raw), "alpha", legacy).unwrap();
                let read_err = reader.get("client").unwrap_err();
                assert!(
                    matches!(read_err, HermesError::Security(_)),
                    "plugin {legacy:?} {bad}: {read_err:?}"
                );
            }
        }

        for benign in ["https: enabled", "http: 8080"] {
            let value = Value::from(benign);
            assert_eq!(url_text(&value), None, "{benign}");
            validate_nested_setting_value(&value, "benign scalar").unwrap();
        }
    }

    #[test]
    fn path_like_and_loopback_scalar_urls_fail_closed_in_host_settings() {
        for raw in [r"C:\path", "file:/path", "http://localhost:11434"] {
            assert_eq!(url_text(&Value::from(raw)), Some(raw), "{raw:?}");
            let host = HostSettingsService::new(
                HostSettingsPolicy::with_plugins(["alpha"]).unwrap(),
                yaml(&format!("auxiliary:\n  vision:\n    base_url: {raw:?}\n")),
            );
            let error = host.get("alpha", "auxiliary.vision.base_url").unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{raw:?}");
        }
    }

    #[test]
    fn provider_urls_reject_all_control_characters() {
        for control in ['\x00', '\x1b', '\u{0085}', '\x7f'] {
            let raw = format!("https://api.example.invalid/v1{control}");
            let error = validate_provider_url(&raw).unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(message) if message == "provider url must not contain control characters"),
                "{raw:?}: {error:?}"
            );
        }
    }

    // ── Provider settings & the unified URL filter ─────────────────────────────────

    #[test]
    fn settings_provider_reads_stt_section_through_the_unified_url_filter() {
        let root = yaml(
            "stt:\n  language: en\n  enabled: true\n  openai:\n    model: whisper-1\n    base_url: \
             https://api.example.invalid/v1\n  local:\n    model: local-model\ntts:\n  provider: \
             piper\n",
        );
        let reader = PluginSettingsService::new(root, "alpha", None).unwrap();

        // `transcription` transparently reads the `stt` section, section
        // level and per provider alike.
        assert_eq!(
            reader
                .provider("transcription", "language")
                .unwrap()
                .unwrap(),
            Value::from("en")
        );
        assert_eq!(
            reader
                .provider("transcription", "openai.model")
                .unwrap()
                .unwrap(),
            Value::from("whisper-1")
        );
        assert_eq!(
            reader.provider("stt", "openai.model").unwrap().unwrap(),
            Value::from("whisper-1")
        );
        assert_eq!(
            reader.provider("tts", "provider").unwrap().unwrap(),
            Value::from("piper")
        );
        assert!(
            reader
                .provider("transcription", "missing")
                .unwrap()
                .is_none()
        );

        // The listing names the configured providers, URL filter included.
        assert_eq!(
            reader.providers("transcription").unwrap(),
            vec!["local".to_owned(), "openai".to_owned()]
        );
        assert_eq!(reader.providers("vision").unwrap(), Vec::<String>::new());

        // Unknown families are refused.
        assert!(reader.provider("nosuch", "language").is_err());
        assert!(reader.providers("nosuch").is_err());

        // One unified URL filter backs listings and settings reads alike.
        for bad in [
            "http://127.0.0.1:8080/v1",
            "https://user:pass@api.example.invalid",
            "ftp://files.example.invalid",
            "http://192.168.1.10/v1",
        ] {
            let err = validate_provider_url(bad).unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{bad}: {err:?}");
        }
        validate_provider_url("https://api.example.invalid/v1").unwrap();

        // A provider block with a bad URL refuses the listing and the read.
        for bad in [
            "http://127.0.0.1:8080/v1",
            "https://user:pass@api.example.invalid",
            "ftp://files.example.invalid",
        ] {
            let poisoned = yaml(&format!("stt:\n  openai:\n    base_url: {bad}\n"));
            let reader = PluginSettingsService::new(poisoned, "alpha", None).unwrap();
            let listing_err = reader.providers("transcription").unwrap_err();
            assert!(
                matches!(listing_err, HermesError::Security(_)),
                "{bad}: {listing_err:?}"
            );
            let read_err = reader
                .provider("transcription", "openai.base_url")
                .unwrap_err();
            assert!(
                matches!(read_err, HermesError::Security(_)),
                "{bad}: {read_err:?}"
            );
        }

        // Secret-bearing provider keys never travel through settings reads.
        let err = reader
            .provider("transcription", "openai.api_key")
            .unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err:?}");
    }

    #[test]
    fn settings_provider_refuses_nested_secrets_and_invalid_nested_urls() {
        let root = yaml(
            "stt:\n  openai:\n    model: whisper-1\n    auth:\n      api_key: nested-secret\n  \
             userinfo:\n    base_url: https://user:pass@api.example.invalid/v1\n  loopback:\n    \
             nested:\n      base_url: http://127.0.0.1:8080/v1\n  bare_key:\n    key: bare-secret\n  \
             valid:\n    model: whisper-1\n    base_url: https://api.example.invalid/v1\n",
        );
        let reader = PluginSettingsService::new(root, "alpha", None).unwrap();

        // Returning the whole provider mapping must recursively reject a
        // nested credential key, including a bare `key`.
        for provider in ["openai", "bare_key"] {
            let nested_secret = reader.provider("transcription", provider).unwrap_err();
            assert!(
                matches!(nested_secret, HermesError::Security(_)),
                "{provider}: {nested_secret:?}"
            );
        }

        // Every nested URL is judged by the shared filter, including
        // credentials in the userinfo and a loopback target.
        for provider in ["userinfo", "loopback"] {
            let err = reader.provider("transcription", provider).unwrap_err();
            assert!(
                matches!(err, HermesError::Security(_)),
                "{provider}: {err:?}"
            );
        }

        // A clean subtree still returns.
        let valid = reader.provider("transcription", "valid").unwrap().unwrap();
        assert_eq!(
            lookup_dotted(&valid, "model"),
            Some(&Value::from("whisper-1"))
        );
    }

    // ── Hardened secrets.set / secrets.delete ─────────────────────────────────────

    #[test]
    fn secrets_set_and_delete_share_guards_and_zeroize_values() {
        let dir = tempdir().unwrap();
        let env_path = dir.path().join(".env");
        let mut service = PluginSecretsService::new(env_path.clone());
        service
            .declare(
                PluginEnvDeclaration::new(
                    "alpha",
                    &["ALPHA_TOKEN"],
                    &["ALPHA_OPTIONAL", "SHARED_OPTIONAL", "BETA_TOKEN"],
                    &["ALPHA_SCHEMA_KEY"],
                )
                .unwrap(),
            )
            .unwrap();
        service
            .declare(
                PluginEnvDeclaration::new("beta", &["BETA_TOKEN"], &["SHARED_OPTIONAL"], &[])
                    .unwrap(),
            )
            .unwrap();

        // requires_env, optional_env and schema-required names all store.
        service
            .set(
                "alpha",
                "ALPHA_TOKEN",
                &Zeroizing::new("token-value-1".to_owned()),
            )
            .unwrap();
        service
            .set(
                "alpha",
                "ALPHA_OPTIONAL",
                &Zeroizing::new("optional-value".to_owned()),
            )
            .unwrap();
        service
            .set(
                "alpha",
                "ALPHA_SCHEMA_KEY",
                &Zeroizing::new("schema-value".to_owned()),
            )
            .unwrap();
        // A name that is optional everywhere stays shareable.
        service
            .set(
                "alpha",
                "SHARED_OPTIONAL",
                &Zeroizing::new("shared-value".to_owned()),
            )
            .unwrap();

        // A name another installed plugin requires is fenced.
        let stolen = service
            .set(
                "alpha",
                "BETA_TOKEN",
                &Zeroizing::new("never-stored-value".to_owned()),
            )
            .unwrap_err();
        assert!(matches!(stolen, HermesError::Security(_)), "{stolen:?}");
        assert!(stolen.to_string().contains("beta"), "{stolen}");

        // The env writer's full denylist is shared: runtime variables,
        // Hermes-internal names, and core provider keys are refused.
        for name in [
            "PATH",
            "HOME",
            "LD_PRELOAD",
            "HERMES_HOME",
            "GATEWAY_BEARER",
            "OPENAI_API_KEY",
            "TELEGRAM_BOT_TOKEN",
            "HF_TOKEN",
        ] {
            let err = service
                .set("alpha", name, &Zeroizing::new("x".to_owned()))
                .unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{name}: {err:?}");
        }

        // Undeclared and undeclaring callers are refused.
        let undeclared = service
            .set("alpha", "ALPHA_UNDECLARED", &Zeroizing::new("x".to_owned()))
            .unwrap_err();
        assert!(matches!(undeclared, HermesError::NotFound(_)));
        let unknown = service
            .set("gamma", "ALPHA_TOKEN", &Zeroizing::new("x".to_owned()))
            .unwrap_err();
        assert!(matches!(unknown, HermesError::NotFound(_)));

        // Values are bounded and error messages never echo them.
        let oversized = Zeroizing::new("x".repeat(MAX_SECRET_VALUE_BYTES + 1));
        assert!(service.set("alpha", "ALPHA_TOKEN", &oversized).is_err());
        let leaked = service
            .set(
                "beta",
                "ALPHA_TOKEN",
                &Zeroizing::new("super-secret-value".to_owned()),
            )
            .unwrap_err();
        assert!(
            !leaked.to_string().contains("super-secret-value"),
            "{leaked}"
        );
        let dumped = format!("{service:?}");
        assert!(!dumped.contains("token-value-1"), "{dumped}");

        // The stored values round-trip zeroized.
        let scope = SecretScope::load(&env_path, false).unwrap();
        assert_eq!(scope.get("ALPHA_TOKEN").unwrap().as_str(), "token-value-1");
        assert_eq!(
            scope.get("ALPHA_SCHEMA_KEY").unwrap().as_str(),
            "schema-value"
        );

        // Delete removes a declared value under the same guards.
        assert_eq!(
            service.delete("alpha", "ALPHA_TOKEN").unwrap(),
            SecretsDeleteReceipt::Removed
        );
        let fenced_delete = service.delete("alpha", "BETA_TOKEN").unwrap_err();
        assert!(matches!(fenced_delete, HermesError::Security(_)));
        let denied_delete = service.delete("alpha", "PATH").unwrap_err();
        assert!(matches!(denied_delete, HermesError::Security(_)));
        let undeclared_delete = service.delete("alpha", "ALPHA_UNDECLARED").unwrap_err();
        assert!(matches!(undeclared_delete, HermesError::NotFound(_)));

        // A duplicate declaration for the same plugin is refused.
        let duplicate = PluginEnvDeclaration::new("alpha", &[], &[], &[]).unwrap();
        assert!(service.declare(duplicate).is_err());
        // Malformed declarations never register.
        assert!(PluginEnvDeclaration::new("alpha", &["bad-name"], &[], &[]).is_err());
    }

    #[test]
    fn secrets_delete_of_a_value_env_never_held_is_a_clean_noop() {
        let dir = tempdir().unwrap();
        let env_path = dir.path().join(".env");
        let mut service = PluginSecretsService::new(env_path.clone());
        service
            .declare(PluginEnvDeclaration::new("alpha", &["ALPHA_TOKEN"], &[], &[]).unwrap())
            .unwrap();

        // The `.env` does not exist yet: the delete is a no-op that creates
        // nothing.
        assert_eq!(
            service.delete("alpha", "ALPHA_TOKEN").unwrap(),
            SecretsDeleteReceipt::NotPresent
        );
        assert!(!env_path.exists());

        // After a store and a removal, a second delete leaves the file's
        // bytes exactly as they were: no rewrite, no bogus tombstone.
        service
            .set(
                "alpha",
                "ALPHA_TOKEN",
                &Zeroizing::new("gone-soon".to_owned()),
            )
            .unwrap();
        assert_eq!(
            service.delete("alpha", "ALPHA_TOKEN").unwrap(),
            SecretsDeleteReceipt::Removed
        );
        let before = std::fs::read(&env_path).unwrap();
        assert_eq!(
            service.delete("alpha", "ALPHA_TOKEN").unwrap(),
            SecretsDeleteReceipt::NotPresent
        );
        let after = std::fs::read(&env_path).unwrap();
        assert_eq!(before, after, "a NotPresent delete must not rewrite .env");
    }

    // ── Transactional backends ─────────────────────────────────────────────────────

    fn tts_service() -> PluginBackendsService {
        PluginBackendsService::new("alpha", &[BackendFamily::Tts])
            .unwrap()
            .with_config_value("tts.provider", "${TTS_PROVIDER}")
            .unwrap()
            .with_env_value("TTS_PROVIDER", "piper")
            .unwrap()
    }

    fn tts_settings() -> BTreeMap<String, String> {
        BTreeMap::from([
            ("tts.piper.volume".to_owned(), "11".to_owned()),
            ("tts.piper.rate".to_owned(), "1.2".to_owned()),
        ])
    }

    #[test]
    fn backends_select_refuses_active_phases_missing_actions_and_bad_pins() {
        let model_turn =
            BackendCallContext::new(ExecutionPhase::ModelTurn, InFlightAction::Delegation);
        let tool_call = BackendCallContext::new(
            ExecutionPhase::ToolCall,
            InFlightAction::Hosted("action-2".to_owned()),
        );
        let orphan = BackendCallContext::new(ExecutionPhase::Idle, InFlightAction::None);

        // An active model turn or tool call refuses the selection.
        for ctx in [model_turn, tool_call, orphan] {
            let mut service = tts_service();
            let err = service
                .select(&ctx, BackendFamily::Tts, "piper")
                .unwrap_err();
            assert!(matches!(err, HermesError::Conflict(_)), "{err:?}");
            assert!(service.selection(BackendFamily::Tts).is_none());
        }

        // A hosted call with an action in flight, and a delegation, commit.
        let mut service = tts_service();
        let receipt = service
            .select(&idle_hosted(), BackendFamily::Tts, "piper")
            .unwrap();
        assert_eq!(receipt.backend, "piper");
        assert!(receipt.previous.is_none());
        assert_eq!(service.selection(BackendFamily::Tts), Some("piper"));
        // The raw `${VAR}` pin stays untouched in the persisted document.
        assert_eq!(
            service.config_value("tts.provider"),
            Some("${TTS_PROVIDER}")
        );

        // A pin that already differs from the user's config file - judged on
        // the expanded value - is refused.
        let mut mismatched = tts_service();
        let err = mismatched
            .select(&idle_delegated(), BackendFamily::Tts, "elevenlabs")
            .unwrap_err();
        assert!(matches!(err, HermesError::Conflict(_)), "{err:?}");
        assert!(mismatched.selection(BackendFamily::Tts).is_none());
        assert_eq!(
            mismatched.config_value("tts.provider"),
            Some("${TTS_PROVIDER}")
        );

        // A matching expanded pin commits while the placeholder survives.
        let mut matched = tts_service();
        matched
            .select(&idle_delegated(), BackendFamily::Tts, "piper")
            .unwrap();
        assert_eq!(
            matched.config_value("tts.provider"),
            Some("${TTS_PROVIDER}")
        );
        assert_eq!(matched.selection(BackendFamily::Tts), Some("piper"));

        // A literal pin behaves identically.
        let mut literal = PluginBackendsService::new("alpha", &[BackendFamily::Tts])
            .unwrap()
            .with_config_value("tts.provider", "piper")
            .unwrap();
        literal
            .select(&idle_delegated(), BackendFamily::Tts, "piper")
            .unwrap();
        assert_eq!(literal.config_value("tts.provider"), Some("piper"));
        assert!(
            literal
                .select(&idle_delegated(), BackendFamily::Tts, "edge")
                .is_err()
        );

        // An unresolvable placeholder pin fails closed: the pin cannot be
        // proven to match, so no selection is committed.
        let mut unresolvable = PluginBackendsService::new("alpha", &[BackendFamily::Tts])
            .unwrap()
            .with_config_value("tts.provider", "${TTS_PROVIDER}")
            .unwrap();
        assert!(
            unresolvable
                .select(&idle_delegated(), BackendFamily::Tts, "piper")
                .is_err()
        );

        // A fresh pin is written as a literal when the file has none.
        let mut fresh = PluginBackendsService::new("alpha", &[BackendFamily::Tts]).unwrap();
        fresh
            .select(&idle_delegated(), BackendFamily::Tts, "piper")
            .unwrap();
        assert_eq!(fresh.config_value("tts.provider"), Some("piper"));

        // A backend name the host resolves to something else is refused,
        // judged on expanded config.
        let mut aliased = tts_service()
            .with_resolution(BackendFamily::Tts, "piper-fast", "piper")
            .unwrap();
        let err = aliased
            .select(&idle_delegated(), BackendFamily::Tts, "piper-fast")
            .unwrap_err();
        assert!(matches!(err, HermesError::Conflict(_)), "{err:?}");
        // The canonical name itself still commits.
        aliased
            .select(&idle_delegated(), BackendFamily::Tts, "piper")
            .unwrap();
        // A resolution through a placeholder is expanded before judging.
        let mut resolved_env = tts_service()
            .with_resolution(BackendFamily::Tts, "piper-fast", "${CANONICAL_TTS}")
            .unwrap()
            .with_env_value("CANONICAL_TTS", "piper")
            .unwrap();
        assert!(
            resolved_env
                .select(&idle_delegated(), BackendFamily::Tts, "piper-fast")
                .is_err()
        );

        // The plugin only selects families it covers, and family names and
        // selection keys map to their config sections.
        let mut service = tts_service();
        let err = service
            .select(&idle_delegated(), BackendFamily::Web, "searxng")
            .unwrap_err();
        assert!(matches!(err, HermesError::Validation(_)), "{err:?}");
        assert_eq!(
            BackendFamily::parse("transcription").unwrap(),
            BackendFamily::Transcription
        );
        assert_eq!(
            BackendFamily::parse("stt").unwrap(),
            BackendFamily::Transcription
        );
        assert!(BackendFamily::parse("nosuch").is_err());
        assert_eq!(BackendFamily::Tts.selection_key(), "tts.provider");
        assert_eq!(BackendFamily::Transcription.selection_key(), "stt.provider");
        assert_eq!(BackendFamily::Web.selection_key(), "web.backend");
        assert_eq!(BackendFamily::Browser.selection_key(), "browser.engine");

        // Malformed service inputs fail closed.
        assert!(PluginBackendsService::new("alpha", &[]).is_err());
        assert!(PluginBackendsService::new("Not-A-Slug", &[BackendFamily::Tts]).is_err());
        let mut bad_name = tts_service();
        assert!(
            bad_name
                .select(&idle_delegated(), BackendFamily::Tts, "Bad_Backend")
                .is_err()
        );
    }

    #[test]
    fn backends_update_config_commits_settings_and_selection_atomically() {
        // The happy path commits the settings and the selection together,
        // while the raw `${VAR}` pin stays untouched in the persisted file.
        let mut service = tts_service();
        let receipt = service
            .update_config(
                &idle_hosted(),
                BackendFamily::Tts,
                &tts_settings(),
                Some("piper"),
            )
            .unwrap();
        assert_eq!(
            receipt.updated,
            vec!["tts.piper.rate".to_owned(), "tts.piper.volume".to_owned()]
        );
        assert!(receipt.selection.is_some());
        assert_eq!(service.config_value("tts.piper.volume"), Some("11"));
        assert_eq!(service.config_value("tts.piper.rate"), Some("1.2"));
        assert_eq!(
            service.config_value("tts.provider"),
            Some("${TTS_PROVIDER}")
        );
        assert_eq!(service.selection(BackendFamily::Tts), Some("piper"));

        // A settings-only update commits without a selection.
        let mut settings_only = tts_service();
        settings_only
            .update_config(&idle_hosted(), BackendFamily::Tts, &tts_settings(), None)
            .unwrap();
        assert_eq!(settings_only.config_value("tts.piper.volume"), Some("11"));
        assert!(settings_only.selection(BackendFamily::Tts).is_none());

        // A refused update commits nothing beyond the seeded pin: wrong
        // section, secret-bearing key, NUL-bearing value, malformed key, or
        // a pin mismatch.
        let refused: Vec<(&str, &str)> = vec![
            ("stt.language", "en"),
            ("tts.piper.api_key", "nested-value"),
            ("tts.piper.api-key", "nested-value"),
            ("tts.piper.signing-key", "nested-value"),
            ("tts.piper.ssh_key", "nested-value"),
            ("tts.piper.key", "nested-value"),
            ("tts.piper.keys", "nested-value"),
            ("tts.piper.notes", "nul\0byte"),
            ("tts..volume", "y"),
        ];
        for (key, value) in refused {
            let mut service = tts_service();
            let settings = BTreeMap::from([(key.to_owned(), value.to_owned())]);
            assert!(
                service
                    .update_config(&idle_hosted(), BackendFamily::Tts, &settings, None)
                    .is_err(),
                "update with {key}"
            );
            assert_eq!(
                service.document().len(),
                1,
                "refused update with {key} left {:?}",
                service.document()
            );
            assert!(service.selection(BackendFamily::Tts).is_none());
        }
        let mut oversized_value = tts_service();
        let big = BTreeMap::from([(
            "tts.piper.volume".to_owned(),
            "x".repeat(MAX_SETTING_VALUE_BYTES + 1),
        )]);
        assert!(
            oversized_value
                .update_config(&idle_hosted(), BackendFamily::Tts, &big, None)
                .is_err()
        );
        assert_eq!(oversized_value.document().len(), 1);
        let mut too_many = tts_service();
        let many: BTreeMap<String, String> = (0..=MAX_BACKEND_SETTINGS)
            .map(|index| (format!("tts.piper.k{index}"), "v".to_owned()))
            .collect();
        assert!(
            too_many
                .update_config(&idle_hosted(), BackendFamily::Tts, &many, None)
                .is_err()
        );
        assert_eq!(too_many.document().len(), 1);
        let mut pin_mismatch = tts_service();
        assert!(
            pin_mismatch
                .update_config(
                    &idle_hosted(),
                    BackendFamily::Tts,
                    &tts_settings(),
                    Some("elevenlabs")
                )
                .is_err()
        );
        assert_eq!(pin_mismatch.document().len(), 1);
        assert!(pin_mismatch.selection(BackendFamily::Tts).is_none());

        // An active phase refuses the whole transaction.
        let mut active = tts_service();
        let model_turn = BackendCallContext::new(
            ExecutionPhase::ModelTurn,
            InFlightAction::Hosted("action-3".to_owned()),
        );
        assert!(
            active
                .update_config(
                    &model_turn,
                    BackendFamily::Tts,
                    &tts_settings(),
                    Some("piper")
                )
                .is_err()
        );
        assert_eq!(active.document().len(), 1);
        assert!(active.config_value("tts.piper.volume").is_none());
    }

    #[test]
    fn backends_update_config_refuses_the_family_selection_key_from_settings() {
        let mut service = PluginBackendsService::new(
            "alpha",
            &[
                BackendFamily::Tts,
                BackendFamily::Transcription,
                BackendFamily::Web,
                BackendFamily::Browser,
            ],
        )
        .unwrap();

        // Relative and fully-qualified spellings are both the family's own
        // selection key, with and without a simultaneous selection.
        for (family, key) in [
            (BackendFamily::Tts, "provider"),
            (BackendFamily::Tts, "tts.provider"),
            (BackendFamily::Transcription, "provider"),
            (BackendFamily::Transcription, "stt.provider"),
            (BackendFamily::Transcription, "transcription.provider"),
            (BackendFamily::Web, "backend"),
            (BackendFamily::Web, "web.backend"),
            (BackendFamily::Browser, "engine"),
            (BackendFamily::Browser, "browser.engine"),
        ] {
            for select in [None, Some("piper")] {
                let settings = BTreeMap::from([(key.to_owned(), "elevenlabs".to_owned())]);
                let err = service
                    .update_config(&idle_hosted(), family, &settings, select)
                    .unwrap_err();
                assert!(
                    matches!(err, HermesError::Security(_)),
                    "{family:?} {key} {select:?}: {err:?}"
                );
                assert_eq!(service.document(), &BTreeMap::new(), "{family:?} {key}");
                assert!(service.selection(family).is_none(), "{family:?} {key}");
            }
        }

        // A selection-key entry refuses the whole settings transaction, so a
        // valid sibling key is never partially committed.
        let mixed = BTreeMap::from([
            ("tts.piper.volume".to_owned(), "11".to_owned()),
            ("tts.provider".to_owned(), "piper".to_owned()),
        ]);
        let mixed_err = service
            .update_config(&idle_hosted(), BackendFamily::Tts, &mixed, None)
            .unwrap_err();
        assert!(matches!(mixed_err, HermesError::Security(_)));
        assert_eq!(service.document(), &BTreeMap::new());
        assert!(service.selection(BackendFamily::Tts).is_none());

        // Ordinary settings still commit.
        service
            .update_config(&idle_hosted(), BackendFamily::Tts, &tts_settings(), None)
            .unwrap();
        assert_eq!(service.config_value("tts.piper.volume"), Some("11"));
    }

    #[test]
    fn backends_remote_config_lock_refuses_settings_and_selection_together() {
        // A locked selection refuses the combined update atomically: the
        // settings are never partially saved while the selection is locked.
        let mut lock = RemoteConfigLock::new();
        lock.lock_selection(BackendFamily::Tts, "piper");
        let mut service = tts_service().with_remote_lock(lock);
        let err = service
            .update_config(
                &idle_hosted(),
                BackendFamily::Tts,
                &tts_settings(),
                Some("piper"),
            )
            .unwrap_err();
        assert!(matches!(err, HermesError::Conflict(_)), "{err:?}");
        assert!(service.config_value("tts.piper.volume").is_none());
        assert!(service.selection(BackendFamily::Tts).is_none());
        let select_err = service
            .select(&idle_hosted(), BackendFamily::Tts, "piper")
            .unwrap_err();
        assert!(matches!(select_err, HermesError::Conflict(_)));

        // A locked family refuses even a settings-only update.
        let mut family_lock = RemoteConfigLock::new();
        family_lock.lock_family(BackendFamily::Tts);
        let mut family = tts_service().with_remote_lock(family_lock);
        let family_err = family
            .update_config(&idle_hosted(), BackendFamily::Tts, &tts_settings(), None)
            .unwrap_err();
        assert!(
            matches!(family_err, HermesError::Conflict(_)),
            "{family_err:?}"
        );
        assert!(family.config_value("tts.piper.volume").is_none());

        // A selection lock does not fence a different selection.
        let mut other_lock = RemoteConfigLock::new();
        other_lock.lock_selection(BackendFamily::Tts, "piper");
        let mut other = PluginBackendsService::new("alpha", &[BackendFamily::Tts])
            .unwrap()
            .with_config_value("tts.provider", "edge")
            .unwrap()
            .with_remote_lock(other_lock);
        other
            .update_config(
                &idle_hosted(),
                BackendFamily::Tts,
                &tts_settings(),
                Some("edge"),
            )
            .unwrap();
        assert_eq!(other.selection(BackendFamily::Tts), Some("edge"));

        // Lock state is observable and an empty lock locks nothing.
        let mut probe = RemoteConfigLock::new();
        assert_eq!(probe, RemoteConfigLock::new());
        assert!(!probe.is_locked(BackendFamily::Tts, "piper"));
        probe.lock_family(BackendFamily::Browser);
        assert!(probe.is_family_locked(BackendFamily::Browser));
        assert!(probe.is_locked(BackendFamily::Browser, "gecko"));
        assert!(!probe.is_locked(BackendFamily::Tts, "piper"));
        assert_ne!(probe, RemoteConfigLock::new());
    }

    // ── Placeholder expansion ──────────────────────────────────────────────────────

    #[test]
    fn expand_config_value_leaves_unresolvable_placeholders_untouched() {
        let lookup = |name: &str| (name == "A").then(|| "1".to_owned());
        assert_eq!(expand_config_value("plain", lookup), "plain");
        assert_eq!(expand_config_value("${A}", lookup), "1");
        assert_eq!(expand_config_value("x${A}y${A}z", lookup), "x1y1z");
        // Unresolvable and non-placeholder names stay verbatim.
        assert_eq!(expand_config_value("${B}", lookup), "${B}");
        assert_eq!(expand_config_value("${bad-name}", lookup), "${bad-name}");
        assert_eq!(expand_config_value("${}", lookup), "${}");
        assert_eq!(expand_config_value("$A", lookup), "$A");
        assert_eq!(expand_config_value("${UNCLOSED", lookup), "${UNCLOSED");
        assert_eq!(expand_config_value("", lookup), "");
        assert_eq!(expand_config_value("a${A", lookup), "a${A");
    }

    // ── Denylist comprehensiveness ─────────────────────────────────────────────────

    #[test]
    fn camel_and_compact_secret_keys_fail_closed_across_settings_surfaces() {
        let policy = HostSettingsPolicy::with_plugins(["alpha"]).unwrap();
        let reader =
            PluginSettingsService::new(yaml("plugins:\n  alpha: {}\n"), "alpha", None).unwrap();
        for key in CAMEL_AND_COMPACT_SECRET_KEYS {
            assert!(is_secret_key(key), "{key}");

            let read_err = reader.get(key).unwrap_err();
            assert!(
                matches!(read_err, HermesError::Security(_)),
                "plugin read {key}: {read_err:?}"
            );

            let policy_err = policy.may_read("alpha", key).unwrap_err();
            assert!(
                matches!(policy_err, HermesError::Security(_)),
                "host policy {key}: {policy_err:?}"
            );

            let mut mapping = serde_yaml_ng::Mapping::new();
            mapping.insert(Value::from(*key), Value::from("nested-value"));
            let nested_err =
                validate_nested_setting_value(&Value::Mapping(mapping), "regression setting")
                    .unwrap_err();
            assert!(
                matches!(nested_err, HermesError::Security(_)),
                "nested value {key}: {nested_err:?}"
            );

            let qualified = format!("tts.piper.{key}");
            let settings = BTreeMap::from([(qualified, "nested-value".to_owned())]);
            let backend_err = validate_backend_settings(BackendFamily::Tts, &settings).unwrap_err();
            assert!(
                matches!(backend_err, HermesError::Security(_)),
                "backend setting {key}: {backend_err:?}"
            );
        }
    }

    #[test]
    fn secret_stems_before_other_tokens_fail_closed_across_settings_surfaces() {
        let policy = HostSettingsPolicy::with_plugins(["alpha"]).unwrap();
        for key in [
            "secretValue",
            "apiKeyValue",
            "privateKeyValue",
            "clientSecretValue",
            "passwordValue",
            "secret_key_value",
            "apiKeyBackup",
        ] {
            assert!(is_secret_key(key), "{key}");

            let policy_err = policy.may_read("alpha", key).unwrap_err();
            assert!(
                matches!(policy_err, HermesError::Security(_)),
                "host policy {key}: {policy_err:?}"
            );

            let host = HostSettingsService::new(
                policy.clone(),
                yaml(&format!(
                    "browser:\n  alpha:\n    client:\n      {key}: nested-value\n"
                )),
            );
            let nested_err = host.get("alpha", "browser.alpha.client").unwrap_err();
            assert!(
                matches!(nested_err, HermesError::Security(_)),
                "nested host value {key}: {nested_err:?}"
            );

            for (raw, source, legacy) in [
                (
                    format!("plugins:\n  alpha:\n    {key}: nested-value\n"),
                    "primary",
                    None,
                ),
                (
                    format!("plugins:\n  alpha: {{}}\nlegacy_alpha:\n  {key}: nested-value\n"),
                    "legacy",
                    Some("legacy_alpha"),
                ),
            ] {
                let reader = PluginSettingsService::new(yaml(&raw), "alpha", legacy).unwrap();
                let read_err = reader.get(key).unwrap_err();
                assert!(
                    matches!(read_err, HermesError::Security(_)),
                    "{source} plugin read {key}: {read_err:?}"
                );
            }

            let qualified = format!("tts.piper.{key}");
            let settings = BTreeMap::from([(qualified, "nested-value".to_owned())]);
            let backend_err = validate_backend_settings(BackendFamily::Tts, &settings).unwrap_err();
            assert!(
                matches!(backend_err, HermesError::Security(_)),
                "backend setting {key}: {backend_err:?}"
            );
        }
    }

    #[test]
    fn secret_key_normalization_covers_compact_stems_and_benign_names() {
        for key in [
            "privateKey",
            "privatekey",
            "privatekeys",
            "signingKey",
            "signingkey",
            "signingkeys",
            "accessKey",
            "accesskey",
            "accesskeys",
            "sshKey",
            "sshkey",
            "sshkeys",
            "sshAPIKey",
            "apiKey",
            "apikey",
            "apikeys",
            "secretKey",
            "secretkey",
            "secretkeys",
            "authToken",
            "authTokens",
            "authtoken",
            "authtokens",
            "accessToken",
            "accessTokens",
            "accesstoken",
            "accesstokens",
            "refreshToken",
            "refreshTokens",
            "refreshtoken",
            "refreshtokens",
            "bearerToken",
            "bearerTokens",
            "bearertoken",
            "bearertokens",
            "sessionToken",
            "sessionTokens",
            "sessiontoken",
            "sessiontokens",
            "clientSecret",
            "clientSecrets",
            "clientsecret",
            "clientsecrets",
            "myPrivateKey",
            "my_privatekey",
            "privateKey2",
            "privatekey2",
            "password",
            "passwd",
            "passphrase",
            "secret",
            "secrets",
            "token",
            "tokens",
            "credential",
            "credentials",
        ] {
            assert!(is_secret_key(key), "{key}");
        }

        let mut benign_mapping = serde_yaml_ng::Mapping::new();
        for key in [
            "monkey",
            "hotkey",
            "keyboard",
            "key_binding",
            "keybindings",
            "tokenizer",
            "tokenizers",
            "key_count",
        ] {
            assert!(!is_secret_key(key), "{key}");
            benign_mapping.insert(Value::from(key), Value::from("1"));
        }
        validate_nested_setting_value(&Value::Mapping(benign_mapping), "benign settings").unwrap();
    }

    #[test]
    fn compact_token_spellings_fail_closed_across_settings_surfaces() {
        assert!(is_secret_key("tts.piper.mytoken"));
        assert!(is_secret_key("terminal.alpha_tokenvalue"));

        let policy = HostSettingsPolicy::with_plugins(["alpha"]).unwrap();
        let reader = PluginSettingsService::new(
            yaml("plugins:\n  alpha: {}\ntts:\n  piper: {}\n"),
            "alpha",
            None,
        )
        .unwrap();
        for key in [
            "mytoken",
            "mytokens",
            "MYTOKEN",
            "tokenvalue",
            "tokensvalue",
            "memorytoken",
            "token2value",
            "authorization",
            "token_value",
        ] {
            assert!(is_secret_key(key), "{key}");

            let host_key = format!("terminal.alpha_{key}");
            let policy_err = policy.may_read("alpha", &host_key).unwrap_err();
            assert!(
                matches!(policy_err, HermesError::Security(_)),
                "host policy {host_key}: {policy_err:?}"
            );

            let read_err = reader.get(key).unwrap_err();
            assert!(
                matches!(read_err, HermesError::Security(_)),
                "plugin read {key}: {read_err:?}"
            );

            let provider_key = format!("piper.{key}");
            let provider_err = reader.provider("tts", &provider_key).unwrap_err();
            assert!(
                matches!(provider_err, HermesError::Security(_)),
                "provider read tts.{provider_key}: {provider_err:?}"
            );

            let nested = yaml(&format!("{key}: nested-value\n"));
            let nested_err =
                validate_nested_setting_value(&nested, "regression setting").unwrap_err();
            assert!(
                matches!(nested_err, HermesError::Security(_)),
                "nested setting {key}: {nested_err:?}"
            );

            let backend_key = format!("tts.piper.{key}");
            let settings = BTreeMap::from([(backend_key, "nested-value".to_owned())]);
            let backend_err = validate_backend_settings(BackendFamily::Tts, &settings).unwrap_err();
            assert!(
                matches!(backend_err, HermesError::Security(_)),
                "backend setting {key}: {backend_err:?}"
            );
        }

        for key in [
            "proxy_authorization",
            "proxy-authorization",
            "proxyAuthorization",
            "proxyauthorization",
            "auth_header",
            "token_secret",
            "token_id",
            "my_token",
            "tokenValue",
        ] {
            assert!(is_secret_key(key), "{key}");
        }
    }

    #[test]
    fn host_key_exemptions_stay_scoped_to_exact_allowlisted_paths() {
        let policy = HostSettingsPolicy::with_plugins(["alpha"]).unwrap();
        let host = HostSettingsService::new(
            policy.clone(),
            yaml(
                "terminal:\n  docker_shared_container_key: shared-container\nvoice:\n  record_key: space\n",
            ),
        );
        for (key, expected) in [
            ("terminal.docker_shared_container_key", "shared-container"),
            ("voice.record_key", "space"),
        ] {
            assert!(HOST_SETTINGS_ALLOWLIST.contains(&key), "{key}");
            assert!(is_secret_key(key), "{key}");
            assert_eq!(
                host.get("alpha", key).unwrap().unwrap(),
                Value::from(expected)
            );
        }

        let reader =
            PluginSettingsService::new(yaml("plugins:\n  alpha: {}\n"), "alpha", None).unwrap();
        for key in [
            "record_key",
            "docker_shared_container_key",
            "token_budget",
            "token_count",
        ] {
            assert!(is_secret_key(key), "{key}");

            let read_err = reader.get(key).unwrap_err();
            assert!(
                matches!(read_err, HermesError::Security(_)),
                "plugin read {key}: {read_err:?}"
            );

            let nested = yaml(&format!("{key}: nested-value\n"));
            let nested_err =
                validate_nested_setting_value(&nested, "regression setting").unwrap_err();
            assert!(
                matches!(nested_err, HermesError::Security(_)),
                "nested setting {key}: {nested_err:?}"
            );

            let backend_key = format!("tts.piper.{key}");
            let settings = BTreeMap::from([(backend_key, "nested-value".to_owned())]);
            let backend_err = validate_backend_settings(BackendFamily::Tts, &settings).unwrap_err();
            assert!(
                matches!(backend_err, HermesError::Security(_)),
                "backend setting {key}: {backend_err:?}"
            );
        }

        for key in [
            "terminal.alpha_record_key",
            "terminal.alpha_docker_shared_container_key",
            "browser.alpha.token_budget",
            "browser.alpha.token_count",
        ] {
            let policy_err = policy.may_read("alpha", key).unwrap_err();
            assert!(
                matches!(policy_err, HermesError::Security(_)),
                "host policy {key}: {policy_err:?}"
            );
        }
    }

    #[test]
    fn token_count_stems_fail_closed_outside_host_allowlist() {
        for key in [
            "max_tokens",
            "maxTokens",
            "max_output_tokens",
            "maxOutputTokens",
            "max_completion_tokens",
            "max_input_tokens",
            "prompt_tokens",
            "output_tokens",
            "input_tokens",
            "completion_tokens",
            "total_tokens",
            "context_tokens",
            "budget_tokens",
            "thinking_tokens",
            "cached_tokens",
            "reasoning_tokens",
            "token_budget",
            "token_count",
            "token_limit",
        ] {
            assert!(is_secret_key(key), "{key}");
            let nested = yaml(&format!("{key}: 1\n"));
            let nested_err =
                validate_nested_setting_value(&nested, "regression setting").unwrap_err();
            assert!(
                matches!(nested_err, HermesError::Security(_)),
                "nested setting {key}: {nested_err:?}"
            );
        }
    }

    #[test]
    fn allowlist_and_reserved_sections_stay_comprehensive() {
        // The host settings allowlist is sorted, unique, non-secret, and
        // every entry is a real key of the default schema.
        assert!(HOST_SETTINGS_ALLOWLIST.is_sorted());
        let mut sorted = HOST_SETTINGS_ALLOWLIST.to_vec();
        sorted.dedup();
        assert_eq!(sorted.len(), HOST_SETTINGS_ALLOWLIST.len());
        for key in HOST_SETTINGS_ALLOWLIST {
            assert!(is_known_upstream_config_key(key), "{key}");
            assert!(
                !is_secret_key(key)
                    || matches!(
                        *key,
                        "terminal.docker_shared_container_key" | "voice.record_key"
                    ),
                "{key}"
            );
        }
        // The credential-bearing containers removed from the raw allowlist
        // cannot reappear unnoticed.
        for removed in [
            "browser.camofox",
            "browser.cdp_url",
            "terminal.docker_env",
            "voice.gpt_live",
            "voice.grok_live",
        ] {
            assert!(!HOST_SETTINGS_ALLOWLIST.contains(&removed), "{removed}");
        }
        assert!(is_secret_key("api_key"));
        assert!(is_secret_key("X-Api-Key"));
        assert!(is_secret_key("openai.key"));
        assert!(is_secret_key("headers"));
        assert!(is_secret_key("cookies"));
        assert!(!is_secret_key("model"));

        // Every top-level section of the default schema is a reserved legacy
        // section, so a manifest fallback can never shadow one.
        let top_level: BTreeSet<&str> = UPSTREAM_CONFIG_KEYS
            .iter()
            .filter_map(|path| path.split('.').next())
            .collect();
        assert_ne!(top_level.len(), 0);
        for section in top_level {
            assert!(
                is_reserved_config_section(section),
                "section {section} is missing from the reserved denylist"
            );
        }
        let mut sections = RESERVED_LEGACY_CONFIG_SECTIONS.to_vec();
        assert!(
            sections.is_sorted(),
            "reserved legacy sections must stay sorted"
        );
        let section_count = sections.len();
        sections.sort_unstable();
        sections.dedup();
        assert_eq!(sections.len(), section_count);

        // The plugins control-surface denylist is explicit, sorted, and
        // unique.
        assert!(RESERVED_PLUGINS_SUBKEYS.is_sorted());
        let mut plugins_subkeys = RESERVED_PLUGINS_SUBKEYS.to_vec();
        let subkey_count = plugins_subkeys.len();
        plugins_subkeys.sort_unstable();
        plugins_subkeys.dedup();
        assert_eq!(plugins_subkeys.len(), subkey_count);
        for subkey in [
            "allow",
            "catalog",
            "deny",
            "disabled",
            "enabled",
            "host",
            "install_records",
            "mcp_tools",
            "overrides",
            "paths",
            "policy",
            "safe_mode",
            "settings",
            "system_prompt_sections_max_chars",
            "trusted",
        ] {
            assert!(is_reserved_plugins_subkey(subkey), "{subkey}");
        }

        // The env denylist covers core provider, platform, and host runtime
        // secret names the host reads without plugin declaration.
        for name in [
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENROUTER_API_KEY",
            "GROQ_API_KEY",
            "TELEGRAM_BOT_TOKEN",
            "SLACK_BOT_TOKEN",
            "DISCORD_BOT_TOKEN",
            "WHATSAPP_APP_SECRET",
            "MSGRAPH_ACCESS_TOKEN",
            "HF_TOKEN",
            "FAL_KEY",
            "HERMES_GATEWAY_BEARER_TOKEN",
            "HERMES_MCP_TOKEN",
        ] {
            assert!(is_known_env_secret_key(name), "{name}");
            assert!(is_denied_plugin_env_name(name), "{name}");
        }
        // Gateway and host-runtime families are denied without being core
        // secret keys themselves.
        for name in ["GATEWAY_BEARER", "GATEWAY_SECRET", "HERMES_ANYTHING"] {
            assert!(is_denied_plugin_env_name(name), "{name}");
        }
        assert!(is_dangerous_env_key("LD_PRELOAD"));
        assert!(is_denied_plugin_env_name("LD_PRELOAD"));
        assert!(!is_denied_plugin_env_name("MY_PLUGIN_TOKEN"));

        // Provider aliases are sorted, unique, and resolve to real sections.
        let mut aliases = PROVIDER_SECTION_ALIASES.to_vec();
        aliases.sort_unstable();
        aliases.dedup();
        assert_eq!(aliases.len(), PROVIDER_SECTION_ALIASES.len());
        assert_eq!(provider_section("transcription").unwrap(), "stt");
        assert_eq!(provider_section("tts").unwrap(), "tts");
        assert_eq!(provider_section("web").unwrap(), "web");
        assert_eq!(provider_section("browser").unwrap(), "browser");
        assert_eq!(provider_section("vision").unwrap(), "auxiliary.vision");
    }

    #[test]
    fn yaml_tagged_subtrees_are_refused_in_host_and_provider_settings() {
        let host_doc: Value = serde_yaml_ng::from_str(
            "terminal:\n  alpha_opts: !x { api_key: leaked, base_url: http://127.0.0.1:8080 }\n",
        )
        .unwrap();
        let host = HostSettingsService::new(
            HostSettingsPolicy::with_plugins(["alpha"]).unwrap(),
            host_doc,
        );
        let host_err = host.get("alpha", "terminal.alpha_opts").unwrap_err();
        assert!(matches!(host_err, HermesError::Security(_)), "{host_err:?}");

        let provider_doc: Value = serde_yaml_ng::from_str(
            "stt:\n  openai: !x { api_key: leaked }\n  local:\n    base_url: !x \"http://127.0.0.1:8080/v1\"\n",
        )
        .unwrap();
        let reader = PluginSettingsService::new(provider_doc, "alpha", None).unwrap();
        let prov_err = reader.provider("transcription", "openai").unwrap_err();
        assert!(matches!(prov_err, HermesError::Security(_)), "{prov_err:?}");
        let nested_url_err = reader.provider("transcription", "local").unwrap_err();
        assert!(
            matches!(nested_url_err, HermesError::Security(_)),
            "{nested_url_err:?}"
        );
        let list_err = reader.providers("transcription").unwrap_err();
        assert!(matches!(list_err, HermesError::Security(_)), "{list_err:?}");
    }
}
