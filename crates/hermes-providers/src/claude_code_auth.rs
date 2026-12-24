//! Claude Code (Anthropic OAuth) credential handling for the borrowed login.
//!
//! The orchestration layer in the style of [`crate::auth_health`] is I/O-free:
//! callers inject the two Claude Code credential stores (the macOS Keychain
//! item and the credentials file), the token endpoint, and deterministic
//! timestamps. It ports the upstream behavior for four failure and recovery
//! scenarios:
//!
//! 1. a macOS Keychain item too large for one `security -i` update line
//!    refuses a refresh before the single-use grant is spent, while a
//!    renewal the owner already committed can still rescue the attempt;
//! 2. the bearer the provider rejected, not the row a locked sync just
//!    adopted, stays the comparison key across a pool refresh;
//! 3. renewal is bound to the selected login (account plus organization),
//!    so a login switch stops a bound refresh instead of following it;
//! 4. a re-login replaces a benched row only on a fresh selection, and
//!    in-flight or retired row bindings never follow the new account.
//!
//! The final section adds the production store, refresh operations, and
//! [`crate::CredentialReload`] the router attaches when an adopted Claude Code
//! login serves Anthropic traffic.
//!
//! Secrets are zeroized ([`zeroize::Zeroizing`]), redacted from debug and
//! display output, and never serialized into persisted row snapshots.
#![forbid(unsafe_code)]

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures_util::StreamExt;
use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use serde_json::{Map, Value};
use zeroize::Zeroizing;

use crate::credential_reload::{CredentialReload, credential_reload_refusal};

/// The macOS Keychain generic-password service Claude Code stores its login in.
pub const CLAUDE_CODE_KEYCHAIN_SERVICE: &str = "Claude Code-credentials";

/// Maximum line length the `security -i` tool reads as a single command.
///
/// A longer mirror line is split in two and the first fragment runs as the
/// command, which would overwrite the Keychain item with a truncated payload.
pub const SECURITY_I_LINE_LIMIT: usize = 4095;

/// Headroom for a rotated token pair longer than the pair it replaces.
///
/// Hex encoding doubles every JSON byte, so the guard keeps this margin
/// before refusing a rotation of an item near the line limit.
pub const KEYCHAIN_ROTATION_HEADROOM: usize = 512;

/// Validity buffer applied to a stored Claude Code access token expiry.
pub const CLAUDE_CODE_TOKEN_EXPIRY_BUFFER_MS: i64 = 60_000;

/// Ahead-of-expiry window in which a pooled OAuth row is due for refresh.
pub const CLAUDE_CODE_REFRESH_SKEW_MS: i64 = 120_000;

/// Stable refusal code for a Claude Code refresh blocked by the local guard.
pub const CLAUDE_CODE_REFRESH_BLOCKED_CODE: &str = "claude_code_refresh_blocked";

/// Operator-facing copy for a blocked Claude Code refresh.
pub const CLAUDE_CODE_RENEWAL_MESSAGE: &str = "Hermes cannot safely update this large macOS \
     Keychain item. Renew your login in Claude Code on the Mac running Hermes, then retry. Or \
     sign in to Anthropic separately in Hermes.";

/// Anthropic OAuth token endpoint Claude Code refreshes its login through.
///
/// `platform.claude.com` is the live token host; `console.anthropic.com`
/// returns 404 for refresh grants.
pub const CLAUDE_CODE_TOKEN_ENDPOINT: &str = "https://platform.claude.com/v1/oauth/token";

/// User-Agent Claude Code sends on token-endpoint requests.
///
/// Anthropic rejects refresh requests whose User-Agent starts with
/// `claude-code/`; the real CLI presents a bare axios identifier here.
pub const CLAUDE_CODE_TOKEN_USER_AGENT: &str = "axios/1.7.9";

/// Public OAuth client id Claude Code presents on its refresh grants.
pub const CLAUDE_CODE_OAUTH_CLIENT_ID: &str = "9d1c250a-e61b-44d9-88ed-5944d1962f5e";

/// Environment override for the `auth.adopt_external_logins` configuration key.
///
/// The configuration file is authoritative; this override exists so an
/// operator (or a container entrypoint) can refuse to borrow the external
/// login without editing `config.yaml`.
pub const CLAUDE_CODE_ADOPT_ENV: &str = "HERMES_AUTH_ADOPT_EXTERNAL_LOGINS";

/// The only Anthropic host ambient Claude Code OAuth may be presented to.
///
/// A borrowed login belongs to Anthropic, not to whatever endpoint an operator
/// configured, so a custom `base_url` must never receive it.
pub const ANTHROPIC_OFFICIAL_HOST: &str = "api.anthropic.com";

/// `anthropic-beta` value a Claude Code OAuth bearer requires.
///
/// Anthropic only accepts an OAuth bearer for the inference API when the
/// Claude Code identity betas ride along; without them the request is refused
/// even though the token is valid.
pub const CLAUDE_CODE_OAUTH_BETA: &str = "claude-code-20250219,oauth-2025-04-20";

/// Largest token-endpoint response body read into memory.
const MAX_OAUTH_RESPONSE_BYTES: usize = 64 * 1024;

/// Shortest token-shaped run rewritten to `[REDACTED]` in endpoint error fields.
///
/// [`Redactor`] covers well-known credential prefixes (`sk-ant-...`); a bare
/// base64url run of this length counts as credential material too, so a
/// truncated or re-encoded token echoed by the endpoint never reaches a log.
const MIN_REDACTED_RUN_CHARS: usize = 24;

/// Largest stdout or stderr capture retained from one `security` invocation.
#[cfg_attr(all(not(target_os = "macos"), not(test)), allow(dead_code))]
const MAX_SECURITY_OUTPUT_BYTES: usize = 4 * 1024 * 1024;

/// Largest `config.yaml` read while resolving the adoption policy.
const MAX_CONFIG_BYTES: u64 = 8 * 1024 * 1024;

/// Wall-clock ceiling for one `security` subprocess invocation.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const SECURITY_COMMAND_TIMEOUT: Duration = Duration::from_secs(10);

/// Wall-clock ceiling for the Keychain metadata read.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
const KEYCHAIN_READ_TIMEOUT: Duration = Duration::from_secs(5);

/// How long a refresh waits for the cross-process lock before failing closed.
const REFRESH_LOCK_TIMEOUT: Duration = Duration::from_secs(15);

/// How long a refresh waits between attempts to take the cross-process lock.
const REFRESH_LOCK_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Suffix of the cross-process refresh lock beside the credentials file.
///
/// The file is a permanent, owner-only anchor for the kernel lock: it is
/// created on first use and never removed, so the lock's identity is stable
/// for the life of the installation, and its holder is always the process the
/// kernel says holds it, never whatever an mtime claims.
const REFRESH_LOCK_SUFFIX: &str = ".hermes-claude-refresh.lock";

/// Deadline for one queued token-endpoint refresh job to report its result.
const REFRESH_JOB_TIMEOUT: Duration = Duration::from_secs(30);

/// Bounded token-endpoint request timeout.
const OAUTH_HTTP_TIMEOUT: Duration = Duration::from_secs(10);

/// Concurrent blocking Claude Code credential resolutions.
///
/// A cancelled 401 retry cannot abort an in-flight blocking resolution, so
/// unbounded `spawn_blocking` calls on a stalled Keychain or file read could
/// exhaust Tokio's blocking pool.
const MAX_CONCURRENT_RESOLUTIONS: usize = 2;

/// Longest OAuth `error` code retained after sanitization.
const MAX_OAUTH_ERROR_CODE_CHARS: usize = 64;

/// Longest OAuth `error_description` retained after sanitization.
const MAX_OAUTH_ERROR_DESCRIPTION_CHARS: usize = 200;

/// Default access-token lifetime assumed when the endpoint omits `expires_in`.
const DEFAULT_EXPIRES_IN_SECS: f64 = 3600.0;

/// Largest `expires_in` the endpoint may report before it reads as corrupt.
const MAX_EXPIRES_IN_SECS: f64 = 315_360_000.0;

/// Default bench window after a non-terminal failed refresh.
const EXHAUSTED_TTL_MS: i64 = 3_600_000;

/// Shortened bench window when the pool has no other row to rotate to.
const SOLE_CREDENTIAL_TTL_MS: i64 = 60_000;

/// OAuth error codes after which replaying the same refresh token cannot
/// succeed; only a fresh login recovers.
const OAUTH_GRANT_DEAD_CODES: &[&str] = &["invalid_grant", "invalid_token", "refresh_token_reused"];

/// Provider slug reported on the auth refusal surface.
const ANTHROPIC_PROVIDER: &str = "anthropic";

/// Auth kind reported on the auth refusal surface.
const OAUTH_AUTH_KIND: &str = "oauth";

// ===== Endpoint and adoption policy =========================================

/// Whether `base_url` is exactly the official Anthropic API origin.
///
/// The check is deliberately literal: scheme `https`, host
/// [`ANTHROPIC_OFFICIAL_HOST`], an absent or `443` port, no embedded userinfo,
/// and no query or fragment. Anything else (a proxy, a gateway, a lookalike
/// host, plaintext HTTP, a URL smuggling extra parameters) is a custom endpoint
/// that must never receive a borrowed Claude Code login.
#[must_use]
pub fn is_official_anthropic_origin(base_url: &str) -> bool {
    let Ok(parsed) = url::Url::parse(base_url.trim()) else {
        return false;
    };
    parsed.scheme() == "https"
        && parsed.host_str() == Some(ANTHROPIC_OFFICIAL_HOST)
        && matches!(parsed.port(), None | Some(443))
        && parsed.username().is_empty()
        && parsed.password().is_none()
        && parsed.query().is_none()
        && parsed.fragment().is_none()
}

/// Runtime policy for borrowing the external Claude Code login.
///
/// Upstream exposes `auth.adopt_external_logins` because a borrowed login is
/// shared with another program: both spend single-use refresh tokens, so
/// borrowing can sign the other program out. `auth.adopt_external_logins:
/// false` disables adoption, refresh, and write-back entirely; a serving
/// plugin that suppressed the `claude_code` source disables the same surface;
/// and a store that cannot safely take a write-back never spends a grant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClaudeCodeAdoptionPolicy {
    adoption: bool,
    suppressed: bool,
    write_back: bool,
}

impl Default for ClaudeCodeAdoptionPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl ClaudeCodeAdoptionPolicy {
    /// The default policy: adoption, write-back, and no suppression.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            adoption: true,
            suppressed: false,
            write_back: true,
        }
    }

    /// A policy that borrows nothing from the external Claude Code login.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            adoption: false,
            suppressed: false,
            write_back: false,
        }
    }

    /// Overrides whether borrowing the external login is enabled.
    #[must_use]
    pub const fn with_adoption(mut self, adoption: bool) -> Self {
        self.adoption = adoption;
        if !adoption {
            self.write_back = false;
        }
        self
    }

    /// Overrides whether a serving plugin suppressed the `claude_code` source.
    #[must_use]
    pub const fn with_source_suppressed(mut self, suppressed: bool) -> Self {
        self.suppressed = suppressed;
        if suppressed {
            self.write_back = false;
        }
        self
    }

    /// Overrides whether rotations may be written back into the borrowed
    /// login's stores.
    #[must_use]
    pub const fn with_write_back(mut self, write_back: bool) -> Self {
        self.write_back = write_back && self.adoption && !self.suppressed;
        self
    }

    /// Whether borrowing the external login is enabled.
    #[must_use]
    pub const fn adoption_enabled(self) -> bool {
        self.adoption
    }

    /// Whether a serving plugin suppressed the `claude_code` source.
    #[must_use]
    pub const fn source_suppressed(self) -> bool {
        self.suppressed
    }

    /// Whether a rotation may be committed back into the borrowed login.
    #[must_use]
    pub const fn write_back_enabled(self) -> bool {
        self.adoption && !self.suppressed && self.write_back
    }

    /// Applies the boolean value of `auth.adopt_external_logins`.
    #[must_use]
    pub const fn from_adopt_flag(adopt: bool) -> Self {
        Self::new().with_adoption(adopt)
    }

    /// Resolves the policy from a parsed configuration document and the
    /// process-environment override.
    ///
    /// The configuration file wins when it declares the key; otherwise the
    /// [`CLAUDE_CODE_ADOPT_ENV`] override applies; otherwise borrowing stays
    /// enabled (the upstream default).
    #[must_use]
    pub fn from_config_text(config: &str, environment_override: Option<&str>) -> Self {
        let configured = declared_adopt_external_logins(config)
            .or_else(|| environment_override.and_then(parse_boolean_switch));
        match configured {
            Some(adopt) => Self::from_adopt_flag(adopt),
            None => Self::new(),
        }
    }

    /// Resolves the policy from the live configuration file and environment.
    #[must_use]
    pub fn resolve() -> Self {
        let config = hermes_core::paths::HermesHome::resolve(None, None)
            .ok()
            .and_then(|home| read_config_text(&home.config_file()))
            .unwrap_or_default();
        let environment = std::env::var(CLAUDE_CODE_ADOPT_ENV).ok();
        Self::from_config_text(&config, environment.as_deref())
    }
}

/// Reads a bounded `config.yaml` for the adoption key.
///
/// Symlinks and non-regular files are refused, and the read never exceeds
/// [`MAX_CONFIG_BYTES`] even when the file grows between the metadata check and
/// the read: a swapped or oversized configuration reads as absent, leaving the
/// environment override and the upstream default to decide the policy.
fn read_config_text(path: &Path) -> Option<String> {
    let link_metadata = std::fs::symlink_metadata(path).ok()?;
    if link_metadata.file_type().is_symlink() || !link_metadata.is_file() {
        return None;
    }
    let file = std::fs::File::open(path).ok()?;
    let opened = file.metadata().ok()?;
    if !opened.is_file() || opened.len() > MAX_CONFIG_BYTES {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(MAX_CONFIG_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 > MAX_CONFIG_BYTES {
        return None;
    }
    String::from_utf8(bytes).ok()
}

/// Strips a trailing YAML comment from one configuration line.
///
/// A `#` starts a comment only outside single- or double-quoted spans, and only
/// when it is preceded by whitespace or starts the line, matching the YAML
/// plain-scalar rule: a `#` glued to a value (`false#keep`) is part of it. A `#`
/// inside quotes never truncates the value, and inside double quotes a
/// backslash escapes the following character so an escaped quote cannot end the
/// quoted span early.
fn strip_yaml_comment(line: &str) -> &str {
    let mut in_single_quotes = false;
    let mut in_double_quotes = false;
    let mut escaped = false;
    let mut previous_was_space = true;
    for (index, character) in line.char_indices() {
        if escaped {
            escaped = false;
            previous_was_space = false;
            continue;
        }
        match character {
            '\'' if !in_double_quotes => in_single_quotes = !in_single_quotes,
            '"' if !in_single_quotes => in_double_quotes = !in_double_quotes,
            '\\' if in_double_quotes => escaped = true,
            '#' if !in_single_quotes && !in_double_quotes && previous_was_space => {
                return &line[..index];
            }
            _ => {}
        }
        previous_was_space = character.is_whitespace();
    }
    line
}

/// Finds `auth.adopt_external_logins` in a configuration document.
///
/// A full YAML parse would pull in the whole configuration schema for one
/// boolean, so this scans only the top-level `auth:` block mapping: the key at
/// the indentation of the block's direct children (`adopt_external_logins: no`).
/// Only a column-zero `auth:` opens the block, so an `auth:` mapping nested
/// inside another section never applies. Comments, nested blocks, and
/// non-boolean values are ignored so a malformed entry leaves the upstream
/// default (enabled) in place.
#[must_use]
pub fn declared_adopt_external_logins(config: &str) -> Option<bool> {
    const KEY: &str = "adopt_external_logins";
    let mut in_auth = false;
    let mut child_indent: Option<usize> = None;
    for raw_line in config.lines() {
        let line = strip_yaml_comment(raw_line).trim_end();
        let trimmed = line.trim_start();
        if trimmed.is_empty() {
            continue;
        }
        let indent = line.len().saturating_sub(trimmed.len());
        if !in_auth {
            if indent == 0 && trimmed == "auth:" {
                in_auth = true;
                child_indent = None;
            }
            continue;
        }
        match child_indent {
            None => {
                if indent == 0 {
                    // An empty `auth:` block closed before any child.
                    in_auth = false;
                    continue;
                }
                child_indent = Some(indent);
            }
            Some(expected) if indent < expected => {
                // A sibling section of `auth:` started.
                in_auth = false;
                continue;
            }
            Some(expected) if indent > expected => {
                // A nested mapping of a different `auth:` child.
                continue;
            }
            Some(_) => {}
        }
        if let Some(value) = trimmed
            .strip_prefix(KEY)
            .and_then(|rest| rest.strip_prefix(':'))
        {
            return parse_boolean_switch(value);
        }
    }
    None
}

/// Parses a boolean configuration switch.
///
/// Only recognized spellings resolve; anything else reads as absent so a typo
/// cannot silently change a security policy.
fn parse_boolean_switch(raw: &str) -> Option<bool> {
    let value = raw
        .trim()
        .trim_matches(|character| character == '"' || character == '\'')
        .trim()
        .to_ascii_lowercase();
    match value.as_str() {
        "true" | "yes" | "on" | "1" => Some(true),
        "false" | "no" | "off" | "0" => Some(false),
        _ => None,
    }
}

// ===== Owner identity =======================================================

/// Identity of one Anthropic login inside the Claude Code stores.
///
/// The Keychain account names the macOS user, not the Anthropic login, so
/// account and organization UUIDs together identify the login a renewal or
/// adoption must stay bound to.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ClaudeCodeOwner {
    account: String,
    organization: String,
}

impl ClaudeCodeOwner {
    /// Builds an owner from an account and organization UUID.
    #[must_use]
    pub fn new(account: impl Into<String>, organization: impl Into<String>) -> Self {
        Self {
            account: account.into(),
            organization: organization.into(),
        }
    }

    /// The `accountUuid` of the login.
    #[must_use]
    pub fn account(&self) -> &str {
        &self.account
    }

    /// The `organizationUuid` of the login, or an empty string when the login
    /// carries none.
    #[must_use]
    pub fn organization(&self) -> &str {
        &self.organization
    }
}

/// Extracts the login identity from a `claudeAiOauth` object.
///
/// A missing and a JSON `null` organization both leave the account identity
/// intact; a blank account, a non-string account, or a non-string organization
/// yields `None` so an unidentifiable login can never be adopted.
#[must_use]
pub fn claude_owner(oauth: &Value) -> Option<ClaudeCodeOwner> {
    let fields = oauth.as_object()?;
    let account = fields.get("accountUuid").and_then(Value::as_str)?;
    let organization = match fields.get("organizationUuid") {
        None | Some(Value::Null) => "",
        Some(Value::String(text)) => text.as_str(),
        Some(_) => return None,
    };
    if account.trim().is_empty() {
        return None;
    }
    Some(ClaudeCodeOwner {
        account: account.to_owned(),
        organization: organization.to_owned(),
    })
}

// ===== Normalized credential records ========================================

/// Which Claude Code store a credential record was read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClaudeCodeSource {
    /// The `Claude Code-credentials` macOS Keychain item.
    MacosKeychain,
    /// The `~/.claude/.credentials.json` file.
    CredentialsFile,
}

impl ClaudeCodeSource {
    /// The stable store name used in diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MacosKeychain => "macos_keychain",
            Self::CredentialsFile => "claude_code_credentials_file",
        }
    }
}

/// One normalized Claude Code OAuth record read from a store.
///
/// Token fields are zeroized on drop and redacted from debug output.
#[derive(Clone)]
pub struct ClaudeOauthRecord {
    access_token: Zeroizing<String>,
    refresh_token: Zeroizing<String>,
    expires_at_ms: i64,
    owner: Option<ClaudeCodeOwner>,
    source: ClaudeCodeSource,
}

impl fmt::Debug for ClaudeOauthRecord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ClaudeOauthRecord")
            .field("access_token", &"[REDACTED]")
            .field(
                "refresh_token",
                if self.refresh_token.is_empty() {
                    &"absent"
                } else {
                    &"[REDACTED]"
                },
            )
            .field("expires_at_ms", &self.expires_at_ms)
            .field("owner", &self.owner)
            .field("source", &self.source.as_str())
            .finish()
    }
}

impl ClaudeOauthRecord {
    /// Assembles a record directly, normalizing an absent refresh token.
    ///
    /// Used by seeders and tests; store reads go through
    /// [`claude_oauth_record`].
    #[must_use]
    pub fn new(
        access_token: &str,
        refresh_token: Option<&str>,
        expires_at_ms: i64,
        owner: Option<ClaudeCodeOwner>,
        source: ClaudeCodeSource,
    ) -> Self {
        Self {
            access_token: Zeroizing::new(access_token.to_owned()),
            refresh_token: Zeroizing::new(refresh_token.unwrap_or_default().to_owned()),
            expires_at_ms,
            owner,
            source,
        }
    }

    /// The bearer access token.
    #[must_use]
    pub fn access_token(&self) -> &str {
        &self.access_token
    }

    /// The refresh token, or an empty string when the record has none.
    #[must_use]
    pub fn refresh_token(&self) -> &str {
        &self.refresh_token
    }

    /// The stored expiry in epoch milliseconds.
    ///
    /// Zero means an absent expiry (a managed key); negative values mark a
    /// corrupt stamp that reads as expired.
    #[must_use]
    pub const fn expires_at_ms(&self) -> i64 {
        self.expires_at_ms
    }

    /// The login identity, when the record carries a usable one.
    #[must_use]
    pub fn owner(&self) -> Option<&ClaudeCodeOwner> {
        self.owner.as_ref()
    }

    /// The store the record was read from.
    #[must_use]
    pub const fn source(&self) -> ClaudeCodeSource {
        self.source
    }

    /// Whether the access token is unexpired at `now_ms` with a buffer.
    ///
    /// A record with no expiry (a managed key) counts as valid whenever it
    /// holds a bearer; a corrupt negative stamp reads as expired.
    #[must_use]
    pub fn is_token_valid_at(&self, now_ms: i64) -> bool {
        if self.expires_at_ms == 0 {
            return !self.access_token.is_empty();
        }
        now_ms
            < self
                .expires_at_ms
                .saturating_sub(CLAUDE_CODE_TOKEN_EXPIRY_BUFFER_MS)
    }
}

/// Normalizes a stored `expiresAt` into epoch milliseconds.
///
/// An absent value yields `0` (a managed key). A positive finite number is
/// truncated and floored at `1`; corrupt values (non-numbers, booleans,
/// negatives, infinities) yield `-1` so they read as expired.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
#[must_use]
pub fn stored_expires_at_ms(value: Option<&Value>) -> i64 {
    let Some(value) = value else {
        return 0;
    };
    match value {
        Value::Null => 0,
        Value::Number(number) => {
            let parsed = number.as_f64();
            match parsed {
                Some(0.0) => 0,
                Some(seconds) if seconds.is_finite() && seconds > 0.0 => {
                    seconds.trunc().max(1.0) as i64
                }
                _ => -1,
            }
        }
        _ => -1,
    }
}

/// Normalizes a `{"claudeAiOauth": {...}}` payload into a record.
///
/// Returns `None` when the wrapper or the `claudeAiOauth` object is missing,
/// or when the access token is absent or not a string, so a malformed
/// credential file never produces a usable record.
#[must_use]
pub fn claude_oauth_record(data: &Value, source: ClaudeCodeSource) -> Option<ClaudeOauthRecord> {
    claude_oauth_record_from_map(data.as_object()?, source)
}

/// Normalizes the `claudeAiOauth` field of a payload map into a record.
fn claude_oauth_record_from_map(
    fields: &Map<String, Value>,
    source: ClaudeCodeSource,
) -> Option<ClaudeOauthRecord> {
    let oauth = fields.get("claudeAiOauth")?;
    let oauth_fields = oauth.as_object()?;
    let access_token = oauth_fields.get("accessToken").and_then(Value::as_str)?;
    if access_token.is_empty() {
        return None;
    }
    let refresh_token = oauth_fields
        .get("refreshToken")
        .and_then(Value::as_str)
        .unwrap_or_default();
    Some(ClaudeOauthRecord {
        access_token: Zeroizing::new(access_token.to_owned()),
        refresh_token: Zeroizing::new(refresh_token.to_owned()),
        expires_at_ms: stored_expires_at_ms(oauth_fields.get("expiresAt")),
        owner: claude_owner(oauth),
        source,
    })
}

// ===== Keychain item model ==================================================

/// The macOS Keychain item holding the Claude Code login.
///
/// The payload is the full JSON the item stores, including sibling keys such
/// as `mcpOAuth` whose size decides whether the item can take a rotation.
#[derive(Clone, PartialEq, Eq)]
pub struct KeychainItem {
    account: String,
    payload: Map<String, Value>,
}

impl fmt::Debug for KeychainItem {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("KeychainItem")
            .field("account", &self.account)
            .field("payload", &"[REDACTED]")
            .finish()
    }
}

impl KeychainItem {
    /// Builds an item from its Keychain account and JSON payload.
    ///
    /// Returns `None` when the payload is not a JSON object, mirroring the
    /// unreadable-item refusal: a non-object payload can never hold a login.
    #[must_use]
    pub fn new(account: impl Into<String>, payload: Value) -> Option<Self> {
        let Value::Object(payload) = payload else {
            return None;
        };
        Some(Self {
            account: account.into(),
            payload,
        })
    }

    /// The Keychain account (the macOS user) of the item.
    #[must_use]
    pub fn account(&self) -> &str {
        &self.account
    }

    /// The full JSON payload stored in the item.
    #[must_use]
    pub fn payload(&self) -> &Map<String, Value> {
        &self.payload
    }

    /// The `claudeAiOauth` object of the item, when present and well-formed.
    #[must_use]
    pub fn claude_oauth(&self) -> Option<&Value> {
        self.payload
            .get("claudeAiOauth")
            .filter(|value| value.is_object())
    }

    /// Whether the item's login holds `refresh_token` as its grant.
    #[must_use]
    pub fn holds_refresh_token(&self, refresh_token: &str) -> bool {
        self.claude_oauth()
            .and_then(|oauth| oauth.get("refreshToken"))
            .and_then(Value::as_str)
            == Some(refresh_token)
    }

    /// The size of the `security -i` update line for this item in bytes.
    ///
    /// The command line hex-encodes the compact JSON payload, so every payload
    /// byte costs two line bytes. A serialization failure reads as unbounded,
    /// and an argument that cannot be quoted in one line (a control character
    /// in the account or service) reads the same way: both are the fail-closed
    /// direction for the size guard.
    #[must_use]
    pub fn mirror_line_bytes(&self) -> usize {
        let Ok(serialized) = serde_json::to_string(&self.payload) else {
            return usize::MAX;
        };
        let (Some(account_quoted), Some(service_quoted)) = (
            quote_security_i_argument(&self.account),
            quote_security_i_argument(CLAUDE_CODE_KEYCHAIN_SERVICE),
        ) else {
            return usize::MAX;
        };
        let prefix = "add-generic-password -U -a ".len()
            + " -s ".len()
            + " -X ".len()
            + account_quoted.len()
            + service_quoted.len();
        prefix + serialized.len().saturating_mul(2)
    }

    /// Whether the item is too large to take a rotated token pair safely.
    #[must_use]
    pub fn too_large_for_rotation(&self) -> bool {
        self.mirror_line_bytes()
            .saturating_add(KEYCHAIN_ROTATION_HEADROOM)
            > SECURITY_I_LINE_LIMIT
    }

    /// The normalized login record the item holds, when it holds one.
    #[must_use]
    pub fn oauth_record(&self) -> Option<ClaudeOauthRecord> {
        claude_oauth_record_from_map(&self.payload, ClaudeCodeSource::MacosKeychain)
    }
}

/// Quotes one argument for the `security -i` tokenizer.
///
/// The tokenizer reads double quotes with backslash escapes; the account and
/// service names appear in the line so their byte length must match what the
/// tool would read. An argument containing a control character (newline,
/// carriage return, NUL, or any other control code) cannot stay inside one
/// command line: `security -i` splits its input on lines, so a control
/// character would break the single-line command framing and run a truncated
/// fragment as its own command. Quoting therefore refuses such an argument
/// and returns `None`, the fail-closed result.
fn quote_security_i_argument(value: &str) -> Option<String> {
    if value.chars().any(char::is_control) {
        return None;
    }
    let mut quoted = String::with_capacity(value.len() + 2);
    quoted.push('"');
    for character in value.chars() {
        if character == '\\' || character == '"' {
            quoted.push('\\');
        }
        quoted.push(character);
    }
    quoted.push('"');
    Some(quoted)
}

/// The Keychain item exists, or may exist, but could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeychainUnreadable {
    detail: String,
}

impl KeychainUnreadable {
    /// Records the sanitized reason the item could not be read.
    #[must_use]
    pub fn new(detail: impl Into<String>) -> Self {
        Self {
            detail: detail.into(),
        }
    }

    /// The sanitized reason the item could not be read.
    #[must_use]
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl fmt::Display for KeychainUnreadable {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Claude Code Keychain item unreadable: {}",
            self.detail
        )
    }
}

/// Why the local guard refused to spend a Claude Code refresh token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClaudeCodeKeychainRefusal {
    /// The item exists but cannot be read while the grant belongs to the
    /// borrowed login, so a refresh might sign Claude Code out.
    UnreadableItem,
    /// The item holds the grant but is too large for one `security -i`
    /// update line; refreshing without updating it would spend the grant and
    /// sign Claude Code out.
    TooLarge {
        /// The Keychain account of the oversized item.
        account: String,
        /// The login identity the item held at the refusal.
        owner: Option<ClaudeCodeOwner>,
    },
}

impl ClaudeCodeKeychainRefusal {
    /// The login identity the refusal is bound to, when known.
    #[must_use]
    pub fn owner(&self) -> Option<&ClaudeCodeOwner> {
        match self {
            Self::UnreadableItem => None,
            Self::TooLarge { owner, .. } => owner.as_ref(),
        }
    }
}

impl fmt::Display for ClaudeCodeKeychainRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnreadableItem => formatter.write_str(
                "Claude Code Keychain item cannot take the rotated token; refresh refused",
            ),
            Self::TooLarge { .. } => formatter
                .write_str("Claude Code Keychain item too large to update safely; refresh refused"),
        }
    }
}

// ===== Injected stores and refresh operations ==============================

/// The Claude Code credential stores and spent-rotation verdicts.
///
/// Implementations perform I/O; unit tests supply deterministic fakes. Read
/// methods are pure observations of the current store state, while
/// [`Self::mark_rotation_consumed`] records the fail-closed verdict for a
/// rotation that never committed.
pub trait ClaudeCodeCredentialStore {
    /// The `Claude Code-credentials` Keychain item, if present.
    ///
    /// `Err` marks an item that exists, or may exist, but cannot be read. A
    /// missing item is `Ok(None)`.
    fn find_keychain_item(&self) -> Result<Option<KeychainItem>, KeychainUnreadable>;

    /// The normalized `~/.claude/.credentials.json` record, if the file
    /// exists, parses, and holds a login.
    fn file_record(&self) -> Option<ClaudeOauthRecord>;

    /// Whether a secret belongs to a rotation spent server-side but never
    /// durably committed.
    fn is_rotation_consumed_uncommitted(&self, secret: &str) -> bool;

    /// Whether borrowing the external Claude Code login is enabled.
    fn adoption_enabled(&self) -> bool {
        true
    }

    /// Whether a serving plugin suppressed the `claude_code` source.
    fn source_suppressed(&self) -> bool {
        false
    }

    /// Whether a rotation may be written back into the borrowed login.
    ///
    /// A store that borrows but must not write back would spend the single-use
    /// grant and strand it, so the refresh path refuses before the POST.
    fn write_back_enabled(&self) -> bool {
        self.adoption_enabled() && !self.source_suppressed()
    }

    /// Records that the listed secrets belong to an uncommitted rotation.
    ///
    /// Implementations must treat the values as secrets; the default drops
    /// the verdict for stores without a spent-rotation registry.
    fn mark_rotation_consumed(&self, _secrets: &[&str]) {}
}

/// The raw token-endpoint response for one refresh POST.
#[derive(Clone)]
pub struct AnthropicTokenEndpointResponse {
    access_token: Zeroizing<String>,
    refresh_token: Zeroizing<String>,
    expires_in_secs: Option<f64>,
}

impl AnthropicTokenEndpointResponse {
    /// Assembles a token-endpoint response.
    ///
    /// An absent or corrupt `expires_in` is normalized later; an empty
    /// `refresh_token` falls back to the spent one.
    #[must_use]
    pub fn new(access_token: &str, refresh_token: &str, expires_in_secs: Option<f64>) -> Self {
        Self {
            access_token: Zeroizing::new(access_token.to_owned()),
            refresh_token: Zeroizing::new(refresh_token.to_owned()),
            expires_in_secs,
        }
    }

    /// The bearer the endpoint issued.
    #[must_use]
    pub fn access_token(&self) -> &str {
        &self.access_token
    }

    /// The rotated refresh token, possibly empty.
    #[must_use]
    pub fn refresh_token(&self) -> &str {
        &self.refresh_token
    }

    /// The reported `expires_in`, when the endpoint sent a usable one.
    #[must_use]
    pub const fn expires_in_secs(&self) -> Option<f64> {
        self.expires_in_secs
    }
}

/// Sanitizes one endpoint-reported OAuth field for storage and display.
///
/// The token endpoint's `error` and `error_description` fields are remote
/// input: strip control and bidi characters, redact credential-shaped values
/// (including a bare base64url run long enough to be a token), and bound the
/// retained length before the value can reach a log or error surface.
fn sanitized_oauth_field(input: &str, max_chars: usize) -> String {
    let redacted = Redactor::redact_text(input, None);
    let stripped: String = redacted
        .chars()
        .filter(|character| {
            !character.is_control()
                && !matches!(
                    character,
                    '\u{061C}'
                        | '\u{200E}'
                        | '\u{200F}'
                        | '\u{2028}'
                        | '\u{2029}'
                        | '\u{202A}'..='\u{202E}'
                        | '\u{2066}'..='\u{2069}'
                )
        })
        .collect();
    redact_token_runs(stripped.trim())
        .chars()
        .take(max_chars)
        .collect()
}

/// Replaces every long base64url-shaped run with `[REDACTED]`.
///
/// `Redactor` recognizes well-known credential prefixes; this closes the gap
/// for a token the endpoint echoes without its prefix (or after re-encoding)
/// so a raw token fragment can never be logged.
fn redact_token_runs(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut run_start: Option<usize> = None;
    for (offset, character) in input.char_indices() {
        let token_character =
            character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.');
        match (token_character, run_start) {
            (true, None) => run_start = Some(offset),
            (false, Some(start)) => {
                push_redacted_run(&mut output, &input[start..offset], offset - start);
                output.push(character);
                run_start = None;
            }
            _ => {}
        }
    }
    if let Some(start) = run_start {
        push_redacted_run(&mut output, &input[start..], input.len() - start);
    }
    output
}

/// Appends `run`, redacted when it is long enough to be credential material.
fn push_redacted_run(output: &mut String, run: &str, run_chars: usize) {
    if run_chars >= MIN_REDACTED_RUN_CHARS {
        output.push_str("[REDACTED]");
    } else {
        output.push_str(run);
    }
}

/// The token endpoint rejected a refresh request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnthropicOAuthError {
    status: u16,
    code: String,
    description: String,
}

impl AnthropicOAuthError {
    /// Records the endpoint's HTTP status and sanitized OAuth error fields.
    #[must_use]
    pub fn new(status: u16, code: &str, description: &str) -> Self {
        Self {
            status,
            code: sanitized_oauth_field(code, MAX_OAUTH_ERROR_CODE_CHARS),
            description: sanitized_oauth_field(description, MAX_OAUTH_ERROR_DESCRIPTION_CHARS),
        }
    }

    /// The HTTP status the endpoint returned.
    #[must_use]
    pub const fn status(&self) -> u16 {
        self.status
    }

    /// The sanitized OAuth `error` code of the response body.
    #[must_use]
    pub fn code(&self) -> &str {
        &self.code
    }

    /// The sanitized OAuth `error_description` of the response body.
    #[must_use]
    pub fn description(&self) -> &str {
        &self.description
    }

    /// Whether retrying the same refresh token can never succeed.
    #[must_use]
    pub fn is_relogin_required(&self) -> bool {
        matches!(self.status, 400 | 401) && OAUTH_GRANT_DEAD_CODES.contains(&self.code.as_str())
    }
}

impl fmt::Display for AnthropicOAuthError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Anthropic token refresh failed: HTTP {} {}",
            self.status,
            if self.code.is_empty() {
                "error"
            } else {
                &self.code
            }
        )?;
        if !self.description.is_empty() {
            write!(formatter, " ({})", self.description)?;
        }
        Ok(())
    }
}

/// Whether an endpoint failure means the refresh token is terminally dead.
#[must_use]
pub fn is_terminal_anthropic_refresh_error(error: &AnthropicOAuthError) -> bool {
    error.is_relogin_required()
}

/// A rotated Claude Code grant produced by a successful refresh POST.
#[derive(Clone)]
pub struct ClaudeCodeRotatedGrant {
    access_token: Zeroizing<String>,
    refresh_token: Zeroizing<String>,
    expires_at_ms: i64,
}

impl ClaudeCodeRotatedGrant {
    /// Assembles a rotated grant from its token pair and expiry.
    #[must_use]
    pub fn new(access_token: &str, refresh_token: &str, expires_at_ms: i64) -> Self {
        Self {
            access_token: Zeroizing::new(access_token.to_owned()),
            refresh_token: Zeroizing::new(refresh_token.to_owned()),
            expires_at_ms,
        }
    }

    /// The new bearer.
    #[must_use]
    pub fn access_token(&self) -> &str {
        &self.access_token
    }

    /// The new single-use refresh token.
    #[must_use]
    pub fn refresh_token(&self) -> &str {
        &self.refresh_token
    }

    /// The new expiry in epoch milliseconds.
    #[must_use]
    pub const fn expires_at_ms(&self) -> i64 {
        self.expires_at_ms
    }
}

impl fmt::Debug for ClaudeCodeRotatedGrant {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ClaudeCodeRotatedGrant")
            .field("access_token", &"[REDACTED]")
            .field("refresh_token", &"[REDACTED]")
            .field("expires_at_ms", &self.expires_at_ms)
            .finish()
    }
}

/// A durably-committed rotation could not be persisted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClaudeCodeCommitError {
    detail: String,
    keychain_refused: bool,
}

impl ClaudeCodeCommitError {
    /// Records the sanitized reason the commit failed.
    #[must_use]
    pub fn new(detail: impl Into<String>) -> Self {
        Self {
            detail: Redactor::redact_text(&detail.into(), None),
            keychain_refused: false,
        }
    }

    /// Records a Keychain write the local size guard refused before sending.
    #[must_use]
    pub fn keychain_refused(detail: impl Into<String>) -> Self {
        Self {
            detail: Redactor::redact_text(&detail.into(), None),
            keychain_refused: true,
        }
    }

    /// Whether the failure is a structured local Keychain write refusal.
    #[must_use]
    pub const fn is_keychain_refusal(&self) -> bool {
        self.keychain_refused
    }

    /// The sanitized failure detail.
    #[must_use]
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl fmt::Display for ClaudeCodeCommitError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "rotated Claude Code credential could not be durably committed: {}",
            self.detail
        )
    }
}

/// The Anthropic token endpoint and the durable commit for one rotation.
pub trait ClaudeCodeRefreshOps {
    /// POSTs a refresh grant to the token endpoint.
    ///
    /// The Keychain guard has already passed when this is called.
    fn post_refresh(
        &self,
        refresh_token: &str,
    ) -> Result<AnthropicTokenEndpointResponse, AnthropicOAuthError>;

    /// Durably commits a rotated grant to the borrowed login's stores.
    ///
    /// `expected_refresh_token` is the single-use grant the POST spent and
    /// `expected_owner` is the login selected before the POST. Implementations
    /// must compare-and-swap: when either store no longer holds that grant for
    /// that login, a concurrent login switch happened and the rotation must
    /// never overwrite it.
    ///
    /// Returning `Err` fails closed: the spent pair is quarantined and the
    /// rotation is never reported as successful.
    fn commit_rotation(
        &self,
        grant: &ClaudeCodeRotatedGrant,
        expected_refresh_token: &str,
        expected_owner: Option<&ClaudeCodeOwner>,
    ) -> Result<(), ClaudeCodeCommitError>;

    /// Serializes one read-post-commit refresh across processes.
    ///
    /// The returned guard holds the lock until it is dropped. Implementations
    /// without a shared store may return `Ok(None)`.
    fn acquire_refresh_lock(&self) -> Result<Option<Box<dyn Send + Sync>>, AnthropicOAuthError> {
        Ok(None)
    }
}

// ===== Pre-POST Keychain size guard ========================================

/// Whether `refresh_token` is the grant in the credentials file.
///
/// The borrowed login's grant may sit in that file even when the Keychain
/// copy cannot be read.
fn is_claude_code_file_token(refresh_token: &str, store: &dyn ClaudeCodeCredentialStore) -> bool {
    store
        .file_record()
        .is_some_and(|record| record.refresh_token() == refresh_token)
}

/// Refuses to spend `refresh_token` when its Keychain item cannot take the rotation.
///
/// Checked before the refresh POST: the item holds `refresh_token` but is too
/// big for one `security -i` update line, or the item exists but cannot be
/// read while `refresh_token` is the borrowed login's grant. Refusing keeps
/// Claude Code's login whole; the owner's own renewal is adopted once it
/// lands in a store.
pub fn check_claude_code_keychain_refresh(
    refresh_token: &str,
    store: &dyn ClaudeCodeCredentialStore,
) -> Result<(), ClaudeCodeKeychainRefusal> {
    if refresh_token.is_empty() {
        return Ok(());
    }
    let item = match store.find_keychain_item() {
        Ok(item) => item,
        Err(unreadable) => {
            if !is_claude_code_file_token(refresh_token, store) {
                return Ok(());
            }
            tracing::warn!(
                "Not refreshing the Claude Code login: its macOS Keychain item could not be \
                 read ({}), so a refresh might sign Claude Code out",
                unreadable
            );
            return Err(ClaudeCodeKeychainRefusal::UnreadableItem);
        }
    };
    let Some(item) = item.filter(|item| item.holds_refresh_token(refresh_token)) else {
        return Ok(());
    };
    if !item.too_large_for_rotation() {
        return Ok(());
    }
    tracing::warn!(
        "Not refreshing the Claude Code login: its macOS Keychain item is too large to update \
         safely (security -i line limit {} bytes), and refreshing without updating it would sign \
         Claude Code out",
        SECURITY_I_LINE_LIMIT
    );
    let owner = item.claude_oauth().and_then(claude_owner);
    Err(ClaudeCodeKeychainRefusal::TooLarge {
        account: item.account().to_owned(),
        owner,
    })
}

/// Boolean preflight for callers that do not need the specific refusal.
#[must_use]
pub fn claude_code_keychain_blocks_refresh(
    refresh_token: &str,
    store: &dyn ClaudeCodeCredentialStore,
) -> bool {
    check_claude_code_keychain_refresh(refresh_token, store).is_err()
}

// ===== Renewal lookup =======================================================

/// Reads the merged Claude Code login from both stores.
///
/// With both stores present, the only valid one wins (Claude Code refreshes
/// one source but not the other); otherwise the later expiry is used so the
/// freshest grant serves. An unreadable Keychain contributes no record.
#[must_use]
pub fn read_claude_code_credentials(
    store: &dyn ClaudeCodeCredentialStore,
    now_ms: i64,
) -> Option<ClaudeOauthRecord> {
    if !store.adoption_enabled() || store.source_suppressed() {
        return None;
    }
    let keychain = match store.find_keychain_item() {
        Ok(Some(item)) => item.oauth_record(),
        Ok(None) | Err(_) => None,
    };
    let file = store.file_record();
    match (keychain, file) {
        (Some(keychain), Some(file)) => {
            let keychain_valid = keychain.is_token_valid_at(now_ms);
            let file_valid = file.is_token_valid_at(now_ms);
            if keychain_valid != file_valid {
                return Some(if keychain_valid { keychain } else { file });
            }
            Some(if keychain.expires_at_ms() >= file.expires_at_ms() {
                keychain
            } else {
                file
            })
        }
        (Some(keychain), None) => Some(keychain),
        (None, Some(file)) => Some(file),
        (None, None) => None,
    }
}

/// Whether a replacement record is safe to adopt.
///
/// Only a replacement with a known future expiry, a non-blank bearer, and
/// unspent tokens can replace the login a request selected.
#[must_use]
pub fn usable_claude_code_login(
    record: &ClaudeOauthRecord,
    store: &dyn ClaudeCodeCredentialStore,
    now_ms: i64,
) -> bool {
    if record.expires_at_ms() == 0 || !record.is_token_valid_at(now_ms) {
        return false;
    }
    let mut values = vec![record.access_token()];
    if !record.refresh_token().is_empty() {
        values.push(record.refresh_token());
    }
    values
        .iter()
        .all(|value| !value.trim().is_empty() && !store.is_rotation_consumed_uncommitted(value))
}

/// Looks for a renewal the owner already committed, without spending a grant.
///
/// Re-reads both stores once. The Keychain item must be the same account and
/// the same login; a missing item can mean the owner moved to the file, but
/// an item holding a different login must never be bypassed via a stale
/// file. The newest usable record wins, and only a different bearer than
/// `rejected_access` counts as a renewal.
#[must_use]
pub fn renewed_claude_code_login(
    blocked: &ClaudeCodeKeychainRefusal,
    rejected_access: &str,
    store: &dyn ClaudeCodeCredentialStore,
    now_ms: i64,
) -> Option<ClaudeOauthRecord> {
    let (blocked_account, blocked_owner) = match blocked {
        ClaudeCodeKeychainRefusal::TooLarge { account, owner } => (account, owner),
        ClaudeCodeKeychainRefusal::UnreadableItem => return None,
    };
    let blocked_owner = blocked_owner.as_ref()?;
    if !store.adoption_enabled() || store.source_suppressed() {
        return None;
    }
    let Ok(item) = store.find_keychain_item() else {
        return None;
    };
    let keychain = match item {
        None => None,
        Some(item) => {
            // An unreadable item or a different login must not be bypassed
            // via a stale file; a missing item can mean the owner moved to
            // the file.
            let missing_oauth = Value::Null;
            let oauth = item.claude_oauth().unwrap_or(&missing_oauth);
            if item.account() != blocked_account
                || claude_owner(oauth).as_ref() != Some(blocked_owner)
            {
                return None;
            }
            item.oauth_record()
        }
    };
    let file = store
        .file_record()
        .filter(|record| record.owner() == Some(blocked_owner));
    let mut newest: Option<ClaudeOauthRecord> = None;
    let mut newest_rank = (i64::MIN, false);
    for record in [keychain, file].into_iter().flatten() {
        if !usable_claude_code_login(&record, store, now_ms) {
            continue;
        }
        let rank = (
            record.expires_at_ms(),
            record.access_token() != rejected_access,
        );
        if newest.is_none() || rank > newest_rank {
            newest = Some(record);
            newest_rank = rank;
        }
    }
    newest.filter(|record| record.access_token() != rejected_access)
}

// ===== Refresh POST with the pre-POST guard ================================

/// Why a refresh POST never reached the token endpoint or produced a grant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnthropicRefreshPostError {
    /// The caller supplied no refresh grant to spend.
    MissingGrant,
    /// The local Keychain guard refused before any POST took place.
    KeychainRefused(ClaudeCodeKeychainRefusal),
    /// The token endpoint rejected the request.
    OAuth(AnthropicOAuthError),
    /// The endpoint answered without a usable access token.
    InvalidResponse,
    /// The store's adoption policy forbids borrowing, refreshing, or writing
    /// the rotation back; no POST took place.
    AdoptionDisabled,
}

impl fmt::Display for AnthropicRefreshPostError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingGrant => formatter.write_str("no refresh token available"),
            Self::KeychainRefused(refusal) => write!(formatter, "{refusal}"),
            Self::OAuth(error) => write!(formatter, "{error}"),
            Self::InvalidResponse => {
                formatter.write_str("Anthropic refresh response was missing access_token")
            }
            Self::AdoptionDisabled => formatter
                .write_str("borrowing the Claude Code login is disabled by the adoption policy"),
        }
    }
}

/// Normalizes an endpoint `expires_in` into seconds.
///
/// A missing or out-of-range value (negative or beyond the cap) reads as the
/// one-hour default; NaN and infinities are excluded by the range check.
fn normalized_expires_in_secs(expires_in_secs: Option<f64>) -> f64 {
    expires_in_secs
        .filter(|seconds| (0.0..=MAX_EXPIRES_IN_SECS).contains(seconds))
        .unwrap_or(DEFAULT_EXPIRES_IN_SECS)
}

/// POSTs one refresh grant after the Keychain guard has passed.
///
/// Both the direct resolver path and the pooled path POST through here, so
/// the guard always runs before the single-use grant is spent. The returned
/// grant carries the endpoint's token pair and an absolute expiry computed
/// from `now_ms`.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn post_anthropic_refresh(
    refresh_token: &str,
    store: &dyn ClaudeCodeCredentialStore,
    ops: &dyn ClaudeCodeRefreshOps,
    now_ms: i64,
) -> Result<ClaudeCodeRotatedGrant, AnthropicRefreshPostError> {
    if refresh_token.is_empty() {
        return Err(AnthropicRefreshPostError::MissingGrant);
    }
    // Every POST funnel passes through here, so the adoption policy is
    // enforced once more even if a caller skipped its own gate: spending a
    // single-use grant a store may not receive back loses the login.
    if !store.adoption_enabled() || store.source_suppressed() || !store.write_back_enabled() {
        return Err(AnthropicRefreshPostError::AdoptionDisabled);
    }
    check_claude_code_keychain_refresh(refresh_token, store)
        .map_err(AnthropicRefreshPostError::KeychainRefused)?;
    let response = ops
        .post_refresh(refresh_token)
        .map_err(AnthropicRefreshPostError::OAuth)?;
    if response.access_token().is_empty() {
        return Err(AnthropicRefreshPostError::InvalidResponse);
    }
    let expires_at_ms = now_ms
        .saturating_add((normalized_expires_in_secs(response.expires_in_secs()) * 1000.0) as i64);
    let rotated_refresh = if response.refresh_token().is_empty() {
        refresh_token
    } else {
        response.refresh_token()
    };
    Ok(ClaudeCodeRotatedGrant::new(
        response.access_token(),
        rotated_refresh,
        expires_at_ms,
    ))
}

// ===== Locked refresh state machine ========================================

/// The outcome of one attempt to refresh the borrowed login.
pub enum ClaudeCodeRefreshOutcome {
    /// The store already holds a different usable token; no POST took place.
    Adopted(Zeroizing<String>),
    /// The refresh POST succeeded and the rotation was durably committed.
    Rotated(ClaudeCodeRotatedGrant),
    /// The operator changed logins after this request selected its
    /// credential; the bound refresh stopped without a POST.
    LoginChanged,
    /// The Keychain size guard refused the refresh and no usable renewal
    /// existed; the caller surfaces the renewal message.
    KeychainRefused,
    /// The refresh failed; `terminal` marks a dead grant needing re-login.
    Failed {
        /// Whether retrying the same grant can never succeed.
        terminal: bool,
    },
}

impl fmt::Debug for ClaudeCodeRefreshOutcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Adopted(_) => formatter
                .debug_tuple("Adopted")
                .field(&"[REDACTED]")
                .finish(),
            Self::Rotated(_) => formatter
                .debug_tuple("Rotated")
                .field(&"[REDACTED]")
                .finish(),
            Self::LoginChanged => formatter.write_str("LoginChanged"),
            Self::KeychainRefused => formatter.write_str("KeychainRefused"),
            Self::Failed { terminal } => formatter
                .debug_struct("Failed")
                .field("terminal", terminal)
                .finish(),
        }
    }
}
/// Refreshes an expired Claude Code token, returning the new access token.
///
/// Read, adopt decision, guard, POST, and commit run as one sequence: an
/// already-rotated token is adopted instead of racing Claude Code into a
/// spent grant, the pre-POST guard refuses an unrotatable Keychain item
/// before the POST, and a committed rotation whose durable write failed is
/// marked spent so it is never replayed. Renewal after a refusal is bound to
/// the verified login, not to a particular generation of its grant.
pub fn refresh_claude_code_token(
    selected: &ClaudeOauthRecord,
    store: &dyn ClaudeCodeCredentialStore,
    ops: &dyn ClaudeCodeRefreshOps,
    now_ms: i64,
) -> ClaudeCodeRefreshOutcome {
    if !store.adoption_enabled() || store.source_suppressed() || !store.write_back_enabled() {
        return ClaudeCodeRefreshOutcome::Failed { terminal: false };
    }
    // Serialize the read-adopt-post-commit sequence across processes: two
    // profiles sharing one login must not spend the same single-use grant.
    let _lock = match ops.acquire_refresh_lock() {
        Ok(lock) => lock,
        Err(error) => {
            tracing::warn!(
                "Claude Code refresh lock unavailable ({}); failing closed",
                error
            );
            return ClaudeCodeRefreshOutcome::Failed { terminal: false };
        }
    };
    let current = read_claude_code_credentials(store, now_ms);
    if let Some(current) = &current {
        // The operator changed logins after this request selected its
        // credential.
        if current.owner() != selected.owner() {
            return ClaudeCodeRefreshOutcome::LoginChanged;
        }
        // Adopt only a DIFFERENT token with a real future expiry; a managed
        // key (absent expiry) never counts as a committed rotation. A token
        // the store already recorded as spent by an uncommitted rotation is
        // never re-adopted: the spent-rotation verdict is authoritative, so
        // the refresh path continues instead of serving a dead bearer.
        let current_token = current.access_token();
        if !current_token.is_empty()
            && current_token != selected.access_token()
            && current.expires_at_ms() > 0
            && current.is_token_valid_at(now_ms)
            && !store.is_rotation_consumed_uncommitted(current_token)
        {
            return ClaudeCodeRefreshOutcome::Adopted(Zeroizing::new(current_token.to_owned()));
        }
    }
    let current_refresh = current
        .as_ref()
        .map_or_default(ClaudeOauthRecord::refresh_token);
    let refresh_token = if current_refresh.is_empty() {
        selected.refresh_token()
    } else {
        current_refresh
    };
    if refresh_token.is_empty() {
        return ClaudeCodeRefreshOutcome::Failed { terminal: false };
    }
    // Another process may have spent this token and lost the commit; the
    // spent-rotation verdict is authoritative.
    if store.is_rotation_consumed_uncommitted(refresh_token) {
        tracing::debug!(
            "Refresh token was already consumed by an uncommitted rotation; refusing to replay it"
        );
        return ClaudeCodeRefreshOutcome::Failed { terminal: false };
    }
    let current_access = current
        .as_ref()
        .map_or_default(ClaudeOauthRecord::access_token);
    match post_anthropic_refresh(refresh_token, store, ops, now_ms) {
        Ok(grant) => {
            // The POST spent the grant; the durable write is the commit
            // step. Compare-and-swap on the spent grant and selected owner so
            // a concurrent login switch is never overwritten. On failure,
            // fail closed and mark the pre-rotation pair as spent.
            if let Err(error) = ops.commit_rotation(&grant, refresh_token, selected.owner()) {
                tracing::error!(
                    "Anthropic OAuth refresh rotated the single-use token but could not commit \
                     it ({}); treating the refresh as failed",
                    error
                );
                let mut spent = vec![refresh_token, selected.access_token(), current_access];
                if !current_refresh.is_empty() {
                    spent.push(current_refresh);
                }
                store.mark_rotation_consumed(&spent);
                if error.is_keychain_refusal() {
                    return ClaudeCodeRefreshOutcome::KeychainRefused;
                }
                return ClaudeCodeRefreshOutcome::Failed { terminal: false };
            }
            ClaudeCodeRefreshOutcome::Rotated(grant)
        }
        Err(AnthropicRefreshPostError::KeychainRefused(
            refusal @ ClaudeCodeKeychainRefusal::TooLarge { .. },
        )) => {
            // A second rotation can replace the grant between selection and
            // preflight. Bind to the verified login, not a particular
            // generation of its grant.
            let selected_owner = selected.owner();
            if let Some(blocked_owner) = refusal.owner()
                && Some(blocked_owner) == selected_owner
            {
                let rejected = if current_access.is_empty() {
                    selected.access_token()
                } else {
                    current_access
                };
                if let Some(renewed) = renewed_claude_code_login(&refusal, rejected, store, now_ms)
                    && renewed.access_token() != selected.access_token()
                {
                    return ClaudeCodeRefreshOutcome::Adopted(Zeroizing::new(
                        renewed.access_token().to_owned(),
                    ));
                }
            }
            ClaudeCodeRefreshOutcome::KeychainRefused
        }
        Err(AnthropicRefreshPostError::OAuth(error)) => {
            if is_terminal_anthropic_refresh_error(&error) {
                tracing::warn!(
                    "Claude Code OAuth refresh token is terminally invalid ({}); the login \
                     cannot be used without signing in again",
                    error
                );
            }
            ClaudeCodeRefreshOutcome::Failed {
                terminal: is_terminal_anthropic_refresh_error(&error),
            }
        }
        Err(_) => ClaudeCodeRefreshOutcome::Failed { terminal: false },
    }
}

// ===== Resolver with refusal capture =======================================

/// The resolved Claude Code token plus the unresolved-refusal bit.
///
/// The public token resolver is fail-soft and can still find another source,
/// so only the refusal bit is carried out, never an exception or a
/// credential.
pub struct ClaudeCodeTokenResolution {
    token: Option<Zeroizing<String>>,
    keychain_refused: bool,
}

impl fmt::Debug for ClaudeCodeTokenResolution {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ClaudeCodeTokenResolution")
            .field("token", &self.token.as_deref().map(|_| "[REDACTED]"))
            .field("keychain_refused", &self.keychain_refused)
            .finish()
    }
}

impl ClaudeCodeTokenResolution {
    /// The resolved bearer, when the login yielded one.
    #[must_use]
    pub fn token(&self) -> Option<&str> {
        self.token.as_ref().map(|token| token.as_str())
    }

    /// Whether a local Keychain refusal blocked the borrowed login.
    #[must_use]
    pub const fn keychain_refused(&self) -> bool {
        self.keychain_refused
    }
}

/// Resolves a token from the Claude Code credential stores, refreshing if needed.
///
/// The adoption policy gates every source, including a caller-supplied
/// `initial` record. A record whose bearer belongs to a spent-but-uncommitted
/// rotation is refused; a valid bearer is returned as-is; otherwise the locked
/// refresh state machine runs. The refusal bit is set only when the Keychain
/// guard refused the refresh and no usable renewal of the same login existed.
pub fn resolve_claude_code_token(
    initial: Option<ClaudeOauthRecord>,
    store: &dyn ClaudeCodeCredentialStore,
    ops: &dyn ClaudeCodeRefreshOps,
    now_ms: i64,
) -> ClaudeCodeTokenResolution {
    // The adoption policy gates every source, including a caller-supplied
    // record: a valid bearer from the borrowed login must never be served when
    // borrowing is disabled or a serving plugin suppressed the source.
    if !store.adoption_enabled() || store.source_suppressed() {
        return ClaudeCodeTokenResolution {
            token: None,
            keychain_refused: false,
        };
    }
    let creds = initial.or_else(|| read_claude_code_credentials(store, now_ms));
    let Some(creds) = creds else {
        return ClaudeCodeTokenResolution {
            token: None,
            keychain_refused: false,
        };
    };
    // The store may still hold the spent pre-rotation copy of a failed
    // commit.
    if store.is_rotation_consumed_uncommitted(creds.access_token()) {
        tracing::debug!("Claude Code credentials hold a rotated-but-uncommitted token; refusing");
        return ClaudeCodeTokenResolution {
            token: None,
            keychain_refused: false,
        };
    }
    if creds.is_token_valid_at(now_ms) {
        return ClaudeCodeTokenResolution {
            token: Some(Zeroizing::new(creds.access_token().to_owned())),
            keychain_refused: false,
        };
    }
    match refresh_claude_code_token(&creds, store, ops, now_ms) {
        ClaudeCodeRefreshOutcome::Adopted(token) => ClaudeCodeTokenResolution {
            token: Some(token),
            keychain_refused: false,
        },
        ClaudeCodeRefreshOutcome::Rotated(grant) => ClaudeCodeTokenResolution {
            token: Some(Zeroizing::new(grant.access_token().to_owned())),
            keychain_refused: false,
        },
        ClaudeCodeRefreshOutcome::KeychainRefused => ClaudeCodeTokenResolution {
            token: None,
            keychain_refused: true,
        },
        ClaudeCodeRefreshOutcome::LoginChanged | ClaudeCodeRefreshOutcome::Failed { .. } => {
            ClaudeCodeTokenResolution {
                token: None,
                keychain_refused: false,
            }
        }
    }
}

// ===== Refusal surface ======================================================

/// The stable auth-refusal surface for a blocked Claude Code refresh.
///
/// Ports the upstream error surface: the refusal is an auth-layer verdict
/// pinned to the `anthropic` provider, classified as OAuth (a pre-request
/// refusal has no sent bearer to infer the auth kind from), and reported
/// with the renewal message so clients offer the real fix instead of blaming
/// an API key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClaudeCodeRefusalVerdict {
    /// The stable refusal code.
    pub code: &'static str,
    /// The operator-facing renewal message.
    pub message: &'static str,
    /// The provider the refusal is pinned to.
    pub provider: &'static str,
    /// The authentication kind the recovery flow must use.
    pub auth_kind: &'static str,
    /// Whether another attempt can succeed without operator action.
    pub retryable: bool,
}

/// Builds the auth verdict for an unresolved Claude Code refresh refusal.
#[must_use]
pub const fn claude_code_refusal_verdict() -> ClaudeCodeRefusalVerdict {
    ClaudeCodeRefusalVerdict {
        code: CLAUDE_CODE_REFRESH_BLOCKED_CODE,
        message: CLAUDE_CODE_RENEWAL_MESSAGE,
        provider: ANTHROPIC_PROVIDER,
        auth_kind: OAUTH_AUTH_KIND,
        retryable: false,
    }
}

/// Why a Claude Code resolution produced no usable token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClaudeCodeResolutionFailure {
    /// The local Keychain refusal blocked the borrowed login; the caller
    /// surfaces the renewal message and code.
    RefreshBlocked,
    /// No Claude Code credential was available at all.
    NoCredentials,
}

/// Classifies a resolution that produced no token.
///
/// Ports the runtime refusal rule: with no token in hand, an unresolved
/// Keychain refusal wins over the generic no-credentials verdict so the
/// operator is told to renew the login in Claude Code rather than chase a
/// missing credential or a cooldown.
#[must_use]
pub const fn claude_code_auth_failure(
    resolution: &ClaudeCodeTokenResolution,
) -> ClaudeCodeResolutionFailure {
    if resolution.keychain_refused {
        ClaudeCodeResolutionFailure::RefreshBlocked
    } else {
        ClaudeCodeResolutionFailure::NoCredentials
    }
}

// ===== Credential pool for the borrowed login ==============================

/// Lifecycle status of one borrowed-login pool row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClaudeCodeRowStatus {
    /// Usable and not benched.
    Ready,
    /// Temporarily benched after a failed refresh, until the given epoch
    /// milliseconds.
    Exhausted {
        /// When the bench lifts, in epoch milliseconds.
        until_epoch_ms: i64,
    },
    /// Terminally rejected; only a write-side re-auth clears it, never a TTL.
    Dead,
}

impl ClaudeCodeRowStatus {
    /// The stable persisted status name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "ok",
            Self::Exhausted { .. } => "exhausted",
            Self::Dead => "dead",
        }
    }
}

/// One pooled row of the borrowed Claude Code login.
///
/// Token fields are zeroized on drop and redacted from debug output. The
/// runtime login binding ([`Self::claude_owner`]) is deliberately omitted
/// from debug output and from the persisted row: it never reaches the
/// credential store, and requests for a retired row id must never follow a
/// new account.
#[derive(Clone)]
pub struct ClaudeCodePoolEntry {
    id: String,
    access_token: Zeroizing<String>,
    refresh_token: Option<Zeroizing<String>>,
    expires_at_ms: i64,
    claude_owner: Option<ClaudeCodeOwner>,
    status: ClaudeCodeRowStatus,
}

impl fmt::Debug for ClaudeCodePoolEntry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ClaudeCodePoolEntry")
            .field("id", &self.id)
            .field("access_token", &"[REDACTED]")
            .field(
                "refresh_token",
                if self.refresh_token.is_some() {
                    &"[REDACTED]"
                } else {
                    &"absent"
                },
            )
            .field("expires_at_ms", &self.expires_at_ms)
            .field("status", &self.status)
            .finish_non_exhaustive()
    }
}

impl ClaudeCodePoolEntry {
    /// The stable row identity.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The bearer the row serves.
    #[must_use]
    pub fn access_token(&self) -> &str {
        &self.access_token
    }

    /// The single-use refresh grant, when the row holds one.
    #[must_use]
    pub fn refresh_token(&self) -> Option<&str> {
        self.refresh_token.as_ref().map(|token| token.as_str())
    }

    /// The grant expiry in epoch milliseconds.
    #[must_use]
    pub const fn expires_at_ms(&self) -> i64 {
        self.expires_at_ms
    }

    /// The runtime login binding, when the seeding read carried one.
    #[must_use]
    pub fn claude_owner(&self) -> Option<&ClaudeCodeOwner> {
        self.claude_owner.as_ref()
    }

    /// The lifecycle status of the row.
    #[must_use]
    pub const fn status(&self) -> ClaudeCodeRowStatus {
        self.status
    }

    /// The sanitized persisted row for the credential store.
    ///
    /// Carries no tokens and no login identity: a borrowed row persists as a
    /// metadata-only reference, so neither the bearer nor the account UUID
    /// can leak into the store or its debug output.
    #[must_use]
    pub fn to_persisted_row(&self) -> Value {
        let mut row = Map::new();
        row.insert("id".to_owned(), Value::String(self.id.clone()));
        row.insert("source".to_owned(), Value::String("claude_code".to_owned()));
        row.insert("auth_type".to_owned(), Value::String("oauth".to_owned()));
        row.insert(
            "expires_at_ms".to_owned(),
            Value::Number(serde_json::Number::from(self.expires_at_ms)),
        );
        row.insert(
            "has_refresh_token".to_owned(),
            Value::Bool(self.refresh_token.is_some()),
        );
        row.insert(
            "last_status".to_owned(),
            Value::String(self.status.as_str().to_owned()),
        );
        Value::Object(row)
    }
}

/// Outcome of syncing one pool row against the credential stores.
#[derive(Debug)]
enum RowSync {
    /// No newer login data; the row is unchanged.
    Unchanged,
    /// The row was replaced by an adopted rotation or login.
    Adopted(ClaudeCodePoolEntry),
    /// The login changed; a bound refresh must stop rather than follow it.
    Stopped,
}

/// Outcome of one pooled refresh attempt against the token authority.
#[derive(Debug)]
enum RefreshAttempt {
    /// The attempt resolved; the row to hand back, when one is usable.
    Done(Option<ClaudeCodePoolEntry>),
    /// The POST failed and the recovery path must run.
    Failed(AnthropicRefreshPostError),
}

/// Injected store, refresh operations, and clock for one pool interaction.
pub struct ClaudeCodePoolContext<'a> {
    store: &'a dyn ClaudeCodeCredentialStore,
    ops: &'a dyn ClaudeCodeRefreshOps,
    now_ms: i64,
}

impl<'a> ClaudeCodePoolContext<'a> {
    /// Binds one interaction to its store, operations, and `now_ms` clock.
    #[must_use]
    pub const fn new(
        store: &'a dyn ClaudeCodeCredentialStore,
        ops: &'a dyn ClaudeCodeRefreshOps,
        now_ms: i64,
    ) -> Self {
        Self { store, ops, now_ms }
    }

    /// The deterministic evaluation time in epoch milliseconds.
    #[must_use]
    pub const fn now_ms(&self) -> i64 {
        self.now_ms
    }
}

/// In-memory credential pool for the borrowed Claude Code login.
///
/// The pool follows rotations of the selected login, binds renewal to that
/// login's identity, and adopts a different login only on a fresh selection,
/// retiring the previous row so in-flight bindings cannot follow the new
/// account.
#[derive(Default)]
pub struct ClaudeCodeCredentialPool {
    rows: Vec<ClaudeCodePoolEntry>,
    current_id: Option<String>,
    row_seq: u64,
    keychain_refused: bool,
}

impl ClaudeCodeCredentialPool {
    /// Creates an empty pool.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            rows: Vec::new(),
            current_id: None,
            row_seq: 0,
            keychain_refused: false,
        }
    }

    /// Whether the latest pooled refresh was blocked by a Keychain refusal.
    #[must_use]
    pub const fn keychain_refused(&self) -> bool {
        self.keychain_refused
    }

    /// Clears the refusal captured by a previous interaction.
    pub fn clear_keychain_refusal(&mut self) {
        self.keychain_refused = false;
    }

    /// Seeds one row from a login record and returns the seeded row.
    #[must_use]
    pub fn seed_login(&mut self, record: &ClaudeOauthRecord) -> ClaudeCodePoolEntry {
        let entry = ClaudeCodePoolEntry {
            id: self.next_row_id(),
            access_token: Zeroizing::new(record.access_token().to_owned()),
            refresh_token: (!record.refresh_token().is_empty())
                .then(|| Zeroizing::new(record.refresh_token().to_owned())),
            expires_at_ms: record.expires_at_ms(),
            claude_owner: record.owner().cloned(),
            status: ClaudeCodeRowStatus::Ready,
        };
        self.rows.push(entry.clone());
        entry
    }

    /// Seeds a row from the merged store login, the way a pool load does.
    ///
    /// Returns the seeded row, or `None` when no login is readable or a row
    /// already serves the same bearer.
    pub fn seed_from_store(
        &mut self,
        ctx: &ClaudeCodePoolContext<'_>,
    ) -> Option<ClaudeCodePoolEntry> {
        let record = read_claude_code_credentials(ctx.store, ctx.now_ms)?;
        if self
            .rows
            .iter()
            .any(|row| row.access_token() == record.access_token())
        {
            return None;
        }
        Some(self.seed_login(&record))
    }

    /// Every row, in pool order.
    #[must_use]
    pub fn entries(&self) -> Vec<ClaudeCodePoolEntry> {
        self.rows.clone()
    }

    /// The row id serving `key` as its bearer, when one exists.
    #[must_use]
    pub fn entry_id_for_api_key(&self, key: &str) -> Option<String> {
        self.rows
            .iter()
            .find(|row| row.access_token() == key)
            .map(|row| row.id.clone())
    }

    /// The row serving `key` as its bearer, when one exists.
    #[must_use]
    pub fn entry_for_api_key(&self, key: &str) -> Option<ClaudeCodePoolEntry> {
        self.rows
            .iter()
            .find(|row| row.access_token() == key)
            .cloned()
    }

    /// Whether the pool holds no row.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The sanitized persisted rows for the credential store.
    #[must_use]
    pub fn export_persisted_rows(&self) -> Vec<Value> {
        self.rows
            .iter()
            .map(ClaudeCodePoolEntry::to_persisted_row)
            .collect()
    }

    /// Imports one sanitized persisted row as an unhydrated placeholder.
    ///
    /// The row keeps its persisted identity and status; tokens and login
    /// identity are hydrated from the live stores by
    /// [`Self::hydrate_from_store`]. A malformed row is ignored.
    pub fn import_persisted_row(&mut self, row: &Value) {
        let Some(fields) = row.as_object() else {
            return;
        };
        let Some(id) = fields.get("id").and_then(Value::as_str) else {
            return;
        };
        if self.rows.iter().any(|existing| existing.id == id) {
            return;
        }
        let status = match fields.get("last_status").and_then(Value::as_str) {
            Some("dead") => ClaudeCodeRowStatus::Dead,
            // An imported exhausted row carries no stored deadline here, so
            // its window reads as already elapsed and selection clears it.
            Some("exhausted") => ClaudeCodeRowStatus::Exhausted { until_epoch_ms: 0 },
            _ => ClaudeCodeRowStatus::Ready,
        };
        self.rows.push(ClaudeCodePoolEntry {
            id: id.to_owned(),
            access_token: Zeroizing::new(String::new()),
            refresh_token: None,
            expires_at_ms: 0,
            claude_owner: None,
            status,
        });
    }

    /// Hydrates one unhydrated row from the merged store login.
    ///
    /// A reloaded row is metadata-only until the live login fills in its
    /// tokens and login identity; the persisted status is kept so a benched
    /// or dead row does not re-enter rotation through a reload.
    pub fn hydrate_from_store(&mut self, ctx: &ClaudeCodePoolContext<'_>) {
        let Some(record) = read_claude_code_credentials(ctx.store, ctx.now_ms) else {
            return;
        };
        let Some(index) = self
            .rows
            .iter()
            .position(|row| row.access_token().trim().is_empty())
        else {
            return;
        };
        let id = self.rows[index].id.clone();
        let status = self.rows[index].status;
        self.rows[index] = ClaudeCodePoolEntry {
            id,
            access_token: Zeroizing::new(record.access_token().to_owned()),
            refresh_token: (!record.refresh_token().is_empty())
                .then(|| Zeroizing::new(record.refresh_token().to_owned())),
            expires_at_ms: record.expires_at_ms(),
            claude_owner: record.owner().cloned(),
            status,
        };
    }

    /// Selects the best available row, refreshing due grants first.
    ///
    /// Only a fresh pick can adopt a different Claude Code login; a bound
    /// lookup, a reclaim, or a pre-pass must keep the selected identity.
    pub fn select(&mut self, ctx: &ClaudeCodePoolContext<'_>) -> Option<ClaudeCodePoolEntry> {
        self.clear_keychain_refusal();
        self.select_with(ctx, true)
    }

    /// Force-refreshes the row that supplied a failed request.
    ///
    /// Direct callers may reload the pool after a request failed, so the row
    /// is found by its id or by the rejected bearer. With a credential id
    /// whose row is gone, the refresh stops: a new Claude Code login may
    /// have retired the requested row.
    pub fn try_refresh_matching(
        &mut self,
        api_key_hint: Option<&str>,
        credential_id: Option<&str>,
        ctx: &ClaudeCodePoolContext<'_>,
    ) -> Option<ClaudeCodePoolEntry> {
        self.clear_keychain_refusal();
        let target_id = match credential_id {
            Some(credential_id) => match self.find_index(credential_id) {
                Some(index) => Some(self.rows[index].id.clone()),
                // A new Claude Code login may have retired the row.
                None => self.entry_id_for_api_key(api_key_hint?),
            },
            None => match api_key_hint {
                Some(hint) => self.entry_id_for_api_key(hint),
                None => self
                    .current_id
                    .clone()
                    .or_else(|| self.select_with(ctx, false).map(|entry| entry.id)),
            },
        };
        let target_id = target_id?;
        self.current_id = Some(target_id.clone());
        let refreshed = self.refresh_entry(&target_id, true, api_key_hint, true, ctx)?;
        self.current_id = Some(refreshed.id.clone());
        Some(refreshed)
    }

    /// Renews the bound row in place; `None` when it is gone or benched.
    ///
    /// `None` means "keep the key in hand": the reactive recovery owns benched
    /// rows. The cursor is never moved, so the caller keeps its binding, and
    /// a login change stops the renewal instead of following it.
    pub fn refresh_bound_entry(
        &mut self,
        credential_id: &str,
        ctx: &ClaudeCodePoolContext<'_>,
    ) -> Option<ClaudeCodePoolEntry> {
        self.clear_keychain_refusal();
        self.find_index(credential_id)?;
        // The initial Claude Code read stays outside the pool lock.
        let claude_code_creds = read_claude_code_credentials(ctx.store, ctx.now_ms);
        let index = self.find_index(credential_id)?;
        let row = self.rows[index].clone();
        if ctx.store.source_suppressed() || !ctx.store.write_back_enabled() {
            return None;
        }
        let current = match self.sync_row_from_credentials_file(
            &row.id,
            claude_code_creds.as_ref(),
            false,
            ctx,
        ) {
            RowSync::Stopped => return None,
            RowSync::Unchanged => row.clone(),
            RowSync::Adopted(synced) => synced,
        };
        if Self::row_is_benched(&current, ctx.now_ms) {
            return None;
        }
        if current.refresh_token().is_none() || !Self::row_needs_refresh(&current, ctx.now_ms) {
            return Some(current);
        }
        self.refresh_entry(&current.id, false, None, true, ctx)
    }

    /// Returns the named row once its cooldown has lifted, the way a fresh
    /// selection would clear and refresh it.
    ///
    /// A reclaim never takes a different Claude Code login: only a fresh
    /// selection may replace a retired row's login.
    pub fn reclaim(
        &mut self,
        credential_id: &str,
        ctx: &ClaudeCodePoolContext<'_>,
    ) -> Option<ClaudeCodePoolEntry> {
        self.clear_keychain_refusal();
        let available = self.available_entries(ctx, true, true, false);
        available.into_iter().find(|row| row.id == credential_id)
    }

    // ---- internals --------------------------------------------------------

    fn find_index(&self, id: &str) -> Option<usize> {
        self.rows.iter().position(|row| row.id == id)
    }

    fn next_row_id(&mut self) -> String {
        self.row_seq = self.row_seq.saturating_add(1);
        format!("cc{:06x}", self.row_seq)
    }

    fn remove_row(&mut self, id: &str) {
        self.rows.retain(|row| row.id != id);
        if self.current_id.as_deref() == Some(id) {
            self.current_id = None;
        }
    }

    fn select_with(
        &mut self,
        ctx: &ClaudeCodePoolContext<'_>,
        refresh: bool,
    ) -> Option<ClaudeCodePoolEntry> {
        let available = self.available_entries(ctx, true, refresh, refresh);
        let picked = available.into_iter().next()?;
        self.current_id = Some(picked.id.clone());
        Some(picked)
    }

    /// Whether a row's OAuth grant is due for refresh within the skew.
    fn row_needs_refresh(entry: &ClaudeCodePoolEntry, now_ms: i64) -> bool {
        entry.expires_at_ms <= now_ms.saturating_add(CLAUDE_CODE_REFRESH_SKEW_MS)
    }

    /// Whether a row is dead or still inside its exhaustion window.
    fn row_is_benched(entry: &ClaudeCodePoolEntry, now_ms: i64) -> bool {
        match entry.status {
            ClaudeCodeRowStatus::Dead => true,
            ClaudeCodeRowStatus::Exhausted { until_epoch_ms } => now_ms < until_epoch_ms,
            ClaudeCodeRowStatus::Ready => false,
        }
    }

    fn available_entries(
        &mut self,
        ctx: &ClaudeCodePoolContext<'_>,
        clear_expired: bool,
        refresh: bool,
        new_selection: bool,
    ) -> Vec<ClaudeCodePoolEntry> {
        let ids: Vec<String> = self.rows.iter().map(|row| row.id.clone()).collect();
        let mut prune: Vec<String> = Vec::new();
        let mut available: Vec<ClaudeCodePoolEntry> = Vec::new();
        for id in ids {
            if ctx.store.source_suppressed() || !ctx.store.write_back_enabled() {
                continue;
            }
            let Some(index) = self.find_index(&id) else {
                continue;
            };
            let mut entry = self.rows[index].clone();
            // Re-read a benched row from its token authority: the user may
            // have re-authed, leaving fresh tokens in the stores while the
            // row sits frozen behind a bench.
            if matches!(
                entry.status,
                ClaudeCodeRowStatus::Exhausted { .. } | ClaudeCodeRowStatus::Dead
            ) && let RowSync::Adopted(synced) =
                self.sync_row_from_credentials_file(&id, None, new_selection, ctx)
            {
                if synced.id != id {
                    // A verified different login replaced the benched row.
                    prune.push(id);
                }
                entry = synced;
            }
            if entry.status == ClaudeCodeRowStatus::Dead {
                continue;
            }
            if let ClaudeCodeRowStatus::Exhausted { until_epoch_ms } = entry.status {
                if ctx.now_ms < until_epoch_ms {
                    continue;
                }
                if clear_expired {
                    if let Some(live_index) = self.find_index(entry.id()) {
                        self.rows[live_index].status = ClaudeCodeRowStatus::Ready;
                    }
                    entry.status = ClaudeCodeRowStatus::Ready;
                } else {
                    continue;
                }
            }
            if refresh && Self::row_needs_refresh(&entry, ctx.now_ms) {
                match self.refresh_entry(entry.id(), false, None, true, ctx) {
                    Some(refreshed) => entry = refreshed,
                    None => continue,
                }
            }
            // A borrowed OAuth row that failed to hydrate must never lease an
            // empty bearer.
            if entry.access_token().trim().is_empty() {
                continue;
            }
            available.push(entry);
        }
        for id in prune {
            self.remove_row(&id);
        }
        available
    }

    /// Adopts a complete replacement login, never a mixture of a new bearer
    /// and the dead grant.
    fn adopt_claude_login(
        &mut self,
        id: &str,
        creds: &ClaudeOauthRecord,
        ctx: &ClaudeCodePoolContext<'_>,
    ) -> Option<ClaudeCodePoolEntry> {
        let index = self.find_index(id)?;
        let row = self.rows[index].clone();
        let owner = creds.owner()?;
        if creds.access_token() == row.access_token()
            || ctx.store.source_suppressed()
            || !ctx.store.write_back_enabled()
        {
            return None;
        }
        if !usable_claude_code_login(creds, ctx.store, ctx.now_ms) {
            return None;
        }
        // On an owner change the caller retires the old id; requests for the
        // old id must never follow the new account.
        let changed_owner = row.claude_owner.as_ref() != Some(owner);
        let updated = ClaudeCodePoolEntry {
            id: if changed_owner {
                self.next_row_id()
            } else {
                row.id.clone()
            },
            access_token: Zeroizing::new(creds.access_token().to_owned()),
            refresh_token: (!creds.refresh_token().is_empty())
                .then(|| Zeroizing::new(creds.refresh_token().to_owned())),
            expires_at_ms: creds.expires_at_ms(),
            claude_owner: Some(owner.clone()),
            status: ClaudeCodeRowStatus::Ready,
        };
        self.rows[index] = updated.clone();
        Some(updated)
    }

    /// Follows rotations of the selected login only.
    ///
    /// `Stopped` halts a bound refresh on an owner change (a different login
    /// never inherits the binding), unless `new_selection` allows adopting
    /// the complete replacement login.
    fn sync_row_from_credentials_file(
        &mut self,
        id: &str,
        creds: Option<&ClaudeOauthRecord>,
        new_selection: bool,
        ctx: &ClaudeCodePoolContext<'_>,
    ) -> RowSync {
        let Some(index) = self.find_index(id) else {
            return RowSync::Stopped;
        };
        let row = self.rows[index].clone();
        let creds = match creds {
            Some(record) => Some(record.clone()),
            None => read_claude_code_credentials(ctx.store, ctx.now_ms),
        };
        let Some(creds) = creds else {
            return RowSync::Unchanged;
        };
        if row.claude_owner.as_ref() != creds.owner() {
            if !new_selection {
                return RowSync::Stopped;
            }
            return match self.adopt_claude_login(id, &creds, ctx) {
                Some(entry) => RowSync::Adopted(entry),
                None => RowSync::Stopped,
            };
        }
        let file_refresh = creds.refresh_token();
        // A dead row whose file holds no grant can only be revived by a
        // complete replacement login.
        if row.status == ClaudeCodeRowStatus::Dead && file_refresh.is_empty() {
            return match self.adopt_claude_login(id, &creds, ctx) {
                Some(entry) => RowSync::Adopted(entry),
                None => RowSync::Stopped,
            };
        }
        let file_access = creds.access_token();
        let row_refresh = row.refresh_token().unwrap_or_default();
        // Access tokens can be re-issued without a new refresh token, so
        // checking only the grant would leave a stale bearer in the pool.
        if (!file_access.is_empty() || !file_refresh.is_empty())
            && ((!file_access.is_empty() && file_access != row.access_token())
                || (!file_refresh.is_empty() && file_refresh != row_refresh))
        {
            let updated = ClaudeCodePoolEntry {
                id: row.id.clone(),
                access_token: if file_access.is_empty() {
                    row.access_token.clone()
                } else {
                    Zeroizing::new(file_access.to_owned())
                },
                refresh_token: if file_refresh.is_empty() {
                    row.refresh_token.clone()
                } else {
                    Some(Zeroizing::new(file_refresh.to_owned()))
                },
                expires_at_ms: if file_access.is_empty() {
                    row.expires_at_ms
                } else {
                    creds.expires_at_ms()
                },
                claude_owner: row.claude_owner.clone(),
                status: ClaudeCodeRowStatus::Ready,
            };
            self.rows[index] = updated.clone();
            return RowSync::Adopted(updated);
        }
        RowSync::Unchanged
    }

    /// Refreshes one row the way a forced or proactive refresh would.
    fn refresh_entry(
        &mut self,
        id: &str,
        force: bool,
        failed_key: Option<&str>,
        allow_post: bool,
        ctx: &ClaudeCodePoolContext<'_>,
    ) -> Option<ClaudeCodePoolEntry> {
        let index = self.find_index(id)?;
        let entry = self.rows[index].clone();
        if entry.refresh_token().is_none()
            || ctx.store.source_suppressed()
            || !ctx.store.write_back_enabled()
        {
            if force {
                self.mark_exhausted(&entry.id, ctx);
            }
            return None;
        }
        // The locked sync: a changed stored row is adopted on the rules
        // below; an unchanged one lets a late failure take the bearer a
        // sibling already rotated in memory.
        let (synced, adopted) = match self.sync_row_from_credentials_file(id, None, false, ctx) {
            // The login changed: stop this bound refresh.
            RowSync::Stopped => return None,
            RowSync::Unchanged => (entry.clone(), false),
            RowSync::Adopted(synced) => (synced, true),
        };
        let adopt = if adopted {
            // claude_code: only a new grant counts.
            synced.refresh_token() != entry.refresh_token()
        } else {
            failed_key.is_some_and(|failed| Self::replaces_failed_key(&entry, failed, ctx))
        };
        if adopt {
            // A different grant alone cannot repair a rejected bearer.
            let rejected = failed_key.unwrap_or(entry.access_token());
            if force && synced.access_token() == rejected {
                return None;
            }
            return Some(synced);
        }
        if !allow_post {
            return None;
        }
        // Claude Code can renew just the bearer before the locked sync. The
        // synced row then holds the replacement, not the key that failed.
        let previous_key = failed_key.unwrap_or(entry.access_token()).to_owned();
        match self.refresh_anthropic_impl(&synced, Some(previous_key.as_str()), ctx) {
            RefreshAttempt::Done(result) => result,
            RefreshAttempt::Failed(error) => {
                self.recover_anthropic_refresh(synced.id(), &error, Some(&previous_key), ctx)
            }
        }
    }

    /// Whether `synced` holds a bearer other than the failed one that is not
    /// dead, benched, due for refresh, or a spent rotation.
    fn replaces_failed_key(
        synced: &ClaudeCodePoolEntry,
        failed_key: &str,
        ctx: &ClaudeCodePoolContext<'_>,
    ) -> bool {
        !synced.access_token().is_empty()
            && synced.access_token() != failed_key
            && !matches!(
                synced.status,
                ClaudeCodeRowStatus::Dead | ClaudeCodeRowStatus::Exhausted { .. }
            )
            && !Self::row_needs_refresh(synced, ctx.now_ms)
            && !Self::entry_rotation_is_spent(synced, ctx)
    }

    /// Whether the row's tokens belong to a spent-but-uncommitted rotation.
    fn entry_rotation_is_spent(
        entry: &ClaudeCodePoolEntry,
        ctx: &ClaudeCodePoolContext<'_>,
    ) -> bool {
        ctx.store
            .is_rotation_consumed_uncommitted(entry.access_token())
            || entry
                .refresh_token()
                .is_some_and(|token| ctx.store.is_rotation_consumed_uncommitted(token))
    }

    /// POSTs the refresh, commits the rotation, and resolves refusals.
    fn refresh_anthropic_impl(
        &mut self,
        entry: &ClaudeCodePoolEntry,
        failed_key: Option<&str>,
        ctx: &ClaudeCodePoolContext<'_>,
    ) -> RefreshAttempt {
        // A store that may not receive the rotation back must never spend the
        // single-use grant: the refreshed pair would be lost.
        if ctx.store.source_suppressed() || !ctx.store.write_back_enabled() {
            return RefreshAttempt::Done(None);
        }
        // Never POST a refresh token another process already spent.
        if Self::entry_rotation_is_spent(entry, ctx) {
            self.fail_closed_unpersisted_rotation(
                entry,
                "credential pair was rotated by another process but the rotation never committed",
                ctx,
            );
            return RefreshAttempt::Done(None);
        }
        // Serialize the read-post-commit window across processes. The direct
        // resolver takes the same lock, so two profiles sharing one borrowed
        // login can never spend the same single-use grant. The guard is held
        // until this function returns, covering both the POST and the commit.
        let lock = match ctx.ops.acquire_refresh_lock() {
            Ok(lock) => lock,
            Err(error) => {
                tracing::warn!(
                    "Claude Code refresh lock unavailable ({}); failing closed",
                    error
                );
                return RefreshAttempt::Done(None);
            }
        };
        // Re-read the stores under the lock: a sibling process may already
        // have rotated the single-use grant. Its committed pair is used instead
        // of replaying the stale grant whenever it can serve the request.
        let mut entry = ClaudeCodePoolEntry::clone(entry);
        if lock.is_some() {
            match self.sync_row_from_credentials_file(entry.id(), None, false, ctx) {
                RowSync::Stopped => return RefreshAttempt::Done(None),
                RowSync::Unchanged => {}
                RowSync::Adopted(synced) => {
                    if synced.refresh_token() != entry.refresh_token() {
                        let synced_record = ClaudeOauthRecord::new(
                            synced.access_token(),
                            synced.refresh_token(),
                            synced.expires_at_ms(),
                            synced.claude_owner().cloned(),
                            ClaudeCodeSource::CredentialsFile,
                        );
                        if !usable_claude_code_login(&synced_record, ctx.store, ctx.now_ms) {
                            tracing::warn!(
                                "the Claude Code grant changed under the refresh lock but the \
                                 replacement is not usable; failing closed without spending it"
                            );
                            return RefreshAttempt::Done(None);
                        }
                        // The sibling's committed pair is authoritative unless
                        // its bearer is exactly the one the provider rejected;
                        // then the current grant must mint a new bearer.
                        let rejected = failed_key.unwrap_or(entry.access_token());
                        if synced.access_token() != rejected {
                            tracing::debug!(
                                "adopting the Claude Code rotation a sibling process committed under \
                                 the refresh lock"
                            );
                            return RefreshAttempt::Done(Some(synced));
                        }
                    }
                    entry = synced;
                }
            }
        }
        let refresh_token = entry.refresh_token().unwrap_or_default().to_owned();
        match post_anthropic_refresh(&refresh_token, ctx.store, ctx.ops, ctx.now_ms) {
            Ok(grant) => {
                // The commit to the singleton store is part of the refresh; a
                // failed write must not report the rotation as successful.
                // The commit compare-and-swaps on the grant this POST spent
                // and on the login the row is bound to, so a concurrent login
                // switch is never overwritten.
                if let Err(error) =
                    ctx.ops
                        .commit_rotation(&grant, &refresh_token, entry.claude_owner.as_ref())
                {
                    self.fail_closed_unpersisted_rotation(&entry, &error.to_string(), ctx);
                    return RefreshAttempt::Done(None);
                }
                let updated = ClaudeCodePoolEntry {
                    id: entry.id.clone(),
                    access_token: Zeroizing::new(grant.access_token().to_owned()),
                    refresh_token: Some(Zeroizing::new(grant.refresh_token().to_owned())),
                    expires_at_ms: grant.expires_at_ms(),
                    claude_owner: entry.claude_owner.clone(),
                    status: ClaudeCodeRowStatus::Ready,
                };
                if let Some(index) = self.find_index(entry.id()) {
                    self.rows[index] = updated.clone();
                }
                RefreshAttempt::Done(Some(updated))
            }
            Err(AnthropicRefreshPostError::KeychainRefused(
                refusal @ ClaudeCodeKeychainRefusal::TooLarge { .. },
            )) => {
                // No POST took place. Never retry a fresh grant or bench a
                // local size refusal, but keep the structured refusal so the
                // runtime surface can offer the real fix.
                if refusal.owner() != entry.claude_owner.as_ref() {
                    return RefreshAttempt::Done(None);
                }
                let rejected = failed_key.unwrap_or(entry.access_token());
                if let Some(renewed) =
                    renewed_claude_code_login(&refusal, rejected, ctx.store, ctx.now_ms)
                {
                    // The owner already committed the renewal. Never pair
                    // a bearer-only replacement with the old grant or
                    // write it back to either store.
                    let updated = ClaudeCodePoolEntry {
                        id: entry.id.clone(),
                        access_token: Zeroizing::new(renewed.access_token().to_owned()),
                        refresh_token: (!renewed.refresh_token().is_empty())
                            .then(|| Zeroizing::new(renewed.refresh_token().to_owned())),
                        expires_at_ms: renewed.expires_at_ms(),
                        claude_owner: entry.claude_owner.clone(),
                        status: ClaudeCodeRowStatus::Ready,
                    };
                    if let Some(index) = self.find_index(entry.id()) {
                        self.rows[index] = updated.clone();
                    }
                    RefreshAttempt::Done(Some(updated))
                } else {
                    self.keychain_refused = true;
                    RefreshAttempt::Done(None)
                }
            }
            Err(error) => RefreshAttempt::Failed(error),
        }
    }

    /// Checks the relevant store before attributing a refresh failure to a grant.
    fn recover_anthropic_refresh(
        &mut self,
        entry_id: &str,
        error: &AnthropicRefreshPostError,
        failed_key: Option<&str>,
        ctx: &ClaudeCodePoolContext<'_>,
    ) -> Option<ClaudeCodePoolEntry> {
        let index = self.find_index(entry_id)?;
        let entry = self.rows[index].clone();
        let synced = match self.sync_row_from_credentials_file(entry_id, None, false, ctx) {
            RowSync::Stopped => return None,
            RowSync::Unchanged => entry.clone(),
            RowSync::Adopted(synced) => synced,
        };
        if synced.refresh_token() != entry.refresh_token() {
            let rejected = failed_key.unwrap_or(entry.access_token());
            if synced.claude_owner().is_some()
                && synced.expires_at_ms() != 0
                && Self::replaces_failed_key(&synced, rejected, ctx)
            {
                // Already committed by Claude Code. Do not spend the new
                // grant.
                return Some(synced);
            }
            match self.refresh_anthropic_impl(&synced, Some(rejected), ctx) {
                RefreshAttempt::Done(result) => return result,
                RefreshAttempt::Failed(retry_error) => {
                    // Only a failure of the replacement can quarantine it.
                    return self.finish_failed_refresh(&synced, &retry_error, ctx);
                }
            }
        } else if !Self::row_needs_refresh(&synced, ctx.now_ms) {
            // The store has a valid token; use it without a refresh.
            return Some(synced);
        }
        self.finish_failed_refresh(&entry, error, ctx)
    }

    /// Quarantines a dead grant or benches the row after a failed refresh.
    fn finish_failed_refresh(
        &mut self,
        entry: &ClaudeCodePoolEntry,
        error: &AnthropicRefreshPostError,
        ctx: &ClaudeCodePoolContext<'_>,
    ) -> Option<ClaudeCodePoolEntry> {
        if let AnthropicRefreshPostError::OAuth(oauth_error) = error
            && is_terminal_anthropic_refresh_error(oauth_error)
        {
            // A dead grant is not exhausted: benching it for a TTL
            // replays the dead token, so the lost login leaves a trace.
            tracing::warn!(
                "Anthropic OAuth refresh token is terminally invalid ({}); the credential \
                 leaves rotation until a new sign-in",
                oauth_error
            );
            self.mark_dead_refresh_grant(entry.id());
            return None;
        }
        self.mark_exhausted(entry.id(), ctx);
        None
    }

    /// Benches the row after a non-terminal failure, for the sole-credential
    /// window when nothing else can rotate.
    fn mark_exhausted(&mut self, id: &str, ctx: &ClaudeCodePoolContext<'_>) {
        let Some(index) = self.find_index(id) else {
            return;
        };
        if self.rows[index].status == ClaudeCodeRowStatus::Dead {
            return;
        }
        let sole = self
            .rows
            .iter()
            .filter(|row| row.status != ClaudeCodeRowStatus::Dead)
            .count()
            <= 1;
        let ttl_ms = if sole {
            SOLE_CREDENTIAL_TTL_MS
        } else {
            EXHAUSTED_TTL_MS
        };
        self.rows[index].status = ClaudeCodeRowStatus::Exhausted {
            until_epoch_ms: ctx.now_ms.saturating_add(ttl_ms),
        };
    }

    /// Marks a row whose refresh token was terminally rejected as dead.
    fn mark_dead_refresh_grant(&mut self, id: &str) {
        let Some(index) = self.find_index(id) else {
            return;
        };
        if self.rows[index].status == ClaudeCodeRowStatus::Dead {
            return;
        }
        self.rows[index].status = ClaudeCodeRowStatus::Dead;
    }

    /// Quarantines a row whose rotated pair never reached its store.
    fn fail_closed_unpersisted_rotation(
        &mut self,
        entry: &ClaudeCodePoolEntry,
        detail: &str,
        ctx: &ClaudeCodePoolContext<'_>,
    ) {
        tracing::error!(
            "Anthropic claude_code refresh rotated the single-use token but could not commit it \
             ({detail}); failing closed and quarantining the credential"
        );
        let mut spent = vec![entry.access_token()];
        if let Some(token) = entry.refresh_token() {
            spent.push(token);
        }
        ctx.store.mark_rotation_consumed(&spent);
        self.mark_exhausted(entry.id(), ctx);
    }
}

// ===== Production stores, refresh operations, and reload wiring ============

/// Reads and commits the live Claude Code credential stores.
///
/// The macOS Keychain is consulted on macOS and the
/// `~/.claude/.credentials.json` file everywhere. Rotations that were spent
/// server-side but never committed are quarantined in memory by SHA-256 digest,
/// so the registry holds no extra cleartext copy of a grant.
pub struct SystemClaudeCodeStore {
    credentials_path: Option<PathBuf>,
    spent: Mutex<BTreeSet<String>>,
    policy: ClaudeCodeAdoptionPolicy,
}

impl fmt::Debug for SystemClaudeCodeStore {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SystemClaudeCodeStore")
            .field("credentials_path", &self.credentials_path)
            .field("spent", &self.spent.lock().map_or(0, |spent| spent.len()))
            .field("policy", &self.policy)
            .finish()
    }
}

impl Default for SystemClaudeCodeStore {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemClaudeCodeStore {
    /// Opens the stores for the current user's Claude Code installation.
    ///
    /// The adoption policy is resolved from `auth.adopt_external_logins`, its
    /// [`CLAUDE_CODE_ADOPT_ENV`] override, and the serving-plugin suppression
    /// state, so an opted-out configuration never borrows the login.
    #[must_use]
    pub fn new() -> Self {
        Self {
            credentials_path: default_credentials_path(),
            spent: Mutex::new(BTreeSet::new()),
            policy: ClaudeCodeAdoptionPolicy::resolve(),
        }
    }

    /// Opens the stores for the current installation under `policy`.
    #[must_use]
    pub fn with_policy(policy: ClaudeCodeAdoptionPolicy) -> Self {
        Self {
            credentials_path: default_credentials_path(),
            spent: Mutex::new(BTreeSet::new()),
            policy,
        }
    }

    /// Opens the credentials file at `path` while leaving Keychain reads enabled.
    #[must_use]
    pub fn with_credentials_path(path: impl Into<PathBuf>) -> Self {
        Self {
            credentials_path: Some(path.into()),
            spent: Mutex::new(BTreeSet::new()),
            policy: ClaudeCodeAdoptionPolicy::resolve(),
        }
    }

    /// Overrides the adoption policy of these stores.
    #[must_use]
    pub fn with_adoption_policy(mut self, policy: ClaudeCodeAdoptionPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// The adoption policy these stores enforce.
    #[must_use]
    pub const fn policy(&self) -> ClaudeCodeAdoptionPolicy {
        self.policy
    }

    /// The credentials file these stores read and write, when configured.
    #[must_use]
    pub fn credentials_path(&self) -> Option<&Path> {
        self.credentials_path.as_deref()
    }
}

impl ClaudeCodeCredentialStore for SystemClaudeCodeStore {
    fn find_keychain_item(&self) -> Result<Option<KeychainItem>, KeychainUnreadable> {
        #[cfg(target_os = "macos")]
        {
            read_macos_keychain_item()
        }
        #[cfg(not(target_os = "macos"))]
        {
            Ok(None)
        }
    }

    fn file_record(&self) -> Option<ClaudeOauthRecord> {
        let path = self.credentials_path.as_ref()?;
        system_file_record(path)
    }

    fn is_rotation_consumed_uncommitted(&self, secret: &str) -> bool {
        let digest = Redactor::sha256_hex(secret.as_bytes());
        self.spent.lock().is_ok_and(|spent| spent.contains(&digest))
    }

    fn adoption_enabled(&self) -> bool {
        self.policy.adoption_enabled()
    }

    fn source_suppressed(&self) -> bool {
        self.policy.source_suppressed()
    }

    fn write_back_enabled(&self) -> bool {
        self.policy.write_back_enabled()
    }

    fn mark_rotation_consumed(&self, secrets: &[&str]) {
        let Ok(mut spent) = self.spent.lock() else {
            return;
        };
        for secret in secrets {
            if !secret.is_empty() {
                spent.insert(Redactor::sha256_hex(secret.as_bytes()));
            }
        }
    }
}

fn default_credentials_path() -> Option<PathBuf> {
    if let Some(directory) = std::env::var_os("CLAUDE_CONFIG_DIR") {
        return Some(PathBuf::from(directory).join(".credentials.json"));
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    Some(
        PathBuf::from(home)
            .join(".claude")
            .join(".credentials.json"),
    )
}

fn system_file_record(path: &Path) -> Option<ClaudeOauthRecord> {
    let raw = hermes_core::read_file_backed_secret(path, "CLAUDE_CODE_CREDENTIALS").ok()?;
    let value: Value = serde_json::from_str(raw.as_str()).ok()?;
    claude_oauth_record(&value, ClaudeCodeSource::CredentialsFile)
}

/// One bounded subprocess capture.
#[cfg_attr(all(not(target_os = "macos"), not(test)), allow(dead_code))]
#[derive(Debug)]
struct BoundedCommandOutput {
    success: bool,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    status: String,
    stdout: Vec<u8>,
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    stderr: Vec<u8>,
    timed_out: bool,
}

/// Runs `program` with bounded output and a wall-clock ceiling.
///
/// `security` may block on a locked login Keychain, so every invocation needs
/// a deadline, and its stdout/stderr are truncated at `output_cap` bytes each:
/// unbounded `Command::output` would let a wedged or hostile tool exhaust
/// memory in the provider process. Every helper reader is joined before this
/// returns, so no thread outlives the call.
#[cfg_attr(all(not(target_os = "macos"), not(test)), allow(dead_code))]
fn run_bounded_command(
    program: &str,
    arguments: &[&str],
    stdin_data: Option<&[u8]>,
    timeout: Duration,
    output_cap: usize,
) -> std::io::Result<BoundedCommandOutput> {
    use std::process::Stdio;

    let mut command = std::process::Command::new(program);
    command
        .args(arguments)
        .stdin(if stdin_data.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn()?;
    if let Some(data) = stdin_data
        && let Some(mut stdin) = child.stdin.take()
    {
        let write = stdin.write_all(data).and_then(|()| stdin.flush());
        drop(stdin);
        if let Err(error) = write {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error);
        }
    }
    // Drain both pipes on helper threads so a chatty child cannot fill a pipe
    // buffer and deadlock while the parent waits for its exit status. The
    // readers stop at the cap, which also bounds the memory they retain.
    let mut stdout_reader = child
        .stdout
        .take()
        .map(|pipe| std::thread::spawn(move || read_bounded_bytes(pipe, output_cap)));
    let mut stderr_reader = child
        .stderr
        .take()
        .map(|pipe| std::thread::spawn(move || read_bounded_bytes(pipe, output_cap)));

    let deadline = Instant::now() + timeout;
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {}
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                for reader in [stdout_reader.take(), stderr_reader.take()]
                    .into_iter()
                    .flatten()
                {
                    let _ = reader.join();
                }
                return Err(error);
            }
        }
        if Instant::now() >= deadline {
            timed_out = true;
            let _ = child.kill();
            break child.wait().ok();
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let stdout = stdout_reader
        .and_then(|reader| reader.join().ok())
        .unwrap_or_default();
    let stderr = stderr_reader
        .and_then(|reader| reader.join().ok())
        .unwrap_or_default();
    Ok(BoundedCommandOutput {
        success: status.is_some_and(|status| status.success()) && !timed_out,
        status: status.map_or_else(|| "killed".to_owned(), |status| status.to_string()),
        stdout,
        stderr,
        timed_out,
    })
}

/// Reads at most `cap` bytes from `reader`.
#[cfg_attr(all(not(target_os = "macos"), not(test)), allow(dead_code))]
fn read_bounded_bytes(mut reader: impl Read, cap: usize) -> Vec<u8> {
    let mut collected = Vec::new();
    let mut buffer = [0_u8; 8 * 1024];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) | Err(_) => break,
            Ok(read) => {
                let remaining = cap.saturating_sub(collected.len());
                if remaining == 0 {
                    break;
                }
                collected.extend_from_slice(&buffer[..read.min(remaining)]);
                if collected.len() >= cap {
                    break;
                }
            }
        }
    }
    collected
}

/// Reads the `acct` attribute of a Keychain item from `security`'s listing.
///
/// `security find-generic-password -s <service>` prints each attribute as
/// `    "acct"<blob>="the-account"`. The account is what an update must target:
/// guessing `$USER` targets a different item whenever the login was created by
/// another account, which would rewrite the wrong Keychain entry.
///
/// The value is everything after the first `=` on the line, parsed with the
/// complete `security` grammar: a double-quoted string, whose account may
/// itself contain `=` and backslash escapes, or a `0x`-prefixed hex blob. An
/// `acct` line that does not parse completely yields no account at all: a
/// truncated or half-read account would target the wrong Keychain entry.
#[must_use]
#[cfg_attr(all(not(target_os = "macos"), not(test)), allow(dead_code))]
fn parse_keychain_account(listing: &str) -> Option<String> {
    for line in listing.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("\"acct\"") else {
            continue;
        };
        // Split at the first `=` only: everything after it is the value, so
        // an account name may itself contain `=` without being truncated by
        // an earlier split.
        let (type_tag, value) = rest.split_once('=')?;
        if type_tag != "<blob>" {
            return None;
        }
        return parse_security_attribute_value(value);
    }
    None
}

/// Parses one `security` attribute value: a `"quoted"` string or a hex blob.
///
/// A quoted value must close on an unescaped `"` with nothing after it, may
/// contain `=` freely, and may escape only `\"` and `\\`. An empty, unclosed,
/// or trailing-junk value, a value that is neither quoted nor a hex blob, or
/// a hex blob that is not an even run of hex digits decoding to UTF-8 is
/// malformed and rejected whole.
#[cfg_attr(all(not(target_os = "macos"), not(test)), allow(dead_code))]
fn parse_security_attribute_value(value: &str) -> Option<String> {
    let account = match value.strip_prefix('"') {
        Some(quoted) => parse_quoted_security_attribute(quoted)?,
        None => decode_hex_blob(value)?,
    };
    if account.is_empty() {
        None
    } else {
        Some(account)
    }
}

/// Parses the body of a quoted `security` attribute value, without its quotes.
///
/// The body must end at an unescaped closing `"` with zero trailing content;
/// an escape character that is neither `\"` nor `\\` is malformed.
#[cfg_attr(all(not(target_os = "macos"), not(test)), allow(dead_code))]
fn parse_quoted_security_attribute(quoted: &str) -> Option<String> {
    let mut account = String::new();
    let mut characters = quoted.chars();
    loop {
        match characters.next()? {
            '"' => break,
            '\\' => match characters.next()? {
                '"' => account.push('"'),
                '\\' => account.push('\\'),
                _ => return None,
            },
            character => account.push(character),
        }
    }
    if characters.next().is_some() {
        // Trailing junk after the closing quote.
        return None;
    }
    Some(account)
}

/// Decodes a `0x`-prefixed, even-length hex blob into its UTF-8 text.
#[cfg_attr(all(not(target_os = "macos"), not(test)), allow(dead_code))]
fn decode_hex_blob(value: &str) -> Option<String> {
    let hex = value.strip_prefix("0x")?;
    if hex.is_empty() || hex.len() % 2 != 0 {
        return None;
    }
    let mut bytes = Vec::with_capacity(hex.len() / 2);
    for &[high, low] in hex.as_bytes().as_chunks::<2>().0 {
        bytes.push((hex_digit(high)? << 4) | hex_digit(low)?);
    }
    String::from_utf8(bytes).ok()
}

/// The value of one ASCII hex digit.
#[cfg_attr(all(not(target_os = "macos"), not(test)), allow(dead_code))]
fn hex_digit(digit: u8) -> Option<u8> {
    match digit {
        b'0'..=b'9' => Some(digit - b'0'),
        b'a'..=b'f' => Some(digit - b'a' + 10),
        b'A'..=b'F' => Some(digit - b'A' + 10),
        _ => None,
    }
}

/// Resolves the read Keychain item's account, refusing to guess one.
///
/// An absent, empty, or unparsable `acct` attribute leaves no verified update
/// target. Falling back to `$USER` (or to an empty account) would rewrite a
/// different Keychain entry, so a write-back must fail closed with a structured
/// refusal instead.
#[cfg_attr(all(not(target_os = "macos"), not(test)), allow(dead_code))]
fn keychain_account_from_listing(listing: &str) -> Result<String, ClaudeCodeCommitError> {
    parse_keychain_account(listing)
        .filter(|account| !account.trim().is_empty())
        .ok_or_else(|| {
            ClaudeCodeCommitError::keychain_refused(
                "the Claude Code Keychain item account (acct) could not be read; refusing to \
                 guess a Keychain account",
            )
        })
}

/// Builds the `security -i` line that rewrites the Keychain item.
///
/// The whole encoded command line is length-checked here, before the tool is
/// started: `security -i` reads input in lines of at most
/// [`SECURITY_I_LINE_LIMIT`] bytes and would run a truncated first fragment as
/// the command, overwriting the item with a mangled payload.
#[cfg_attr(all(not(target_os = "macos"), not(test)), allow(dead_code))]
fn security_i_add_line(item: &KeychainItem) -> Result<Zeroizing<String>, ClaudeCodeCommitError> {
    // An empty account is not a verified update target: `security -i` would
    // either create a new item under an empty account or rewrite an unrelated
    // one. Refuse before the tool starts.
    if item.account().trim().is_empty() {
        return Err(ClaudeCodeCommitError::keychain_refused(
            "the Claude Code Keychain item account is empty; refusing to overwrite a guessed \
             Keychain account",
        ));
    }
    let payload = Zeroizing::new(serde_json::to_vec(&item.payload).map_err(|error| {
        ClaudeCodeCommitError::new(format!("Keychain payload serialization failed: {error}"))
    })?);
    // A control character in an argument would split the `security -i` input
    // into a truncated command plus trailing fragments, so an unquotable
    // argument refuses the write before the tool starts.
    let account = quote_security_i_argument(item.account()).ok_or_else(|| {
        ClaudeCodeCommitError::keychain_refused(
            "the Claude Code Keychain item account contains a control character; refusing to \
             break security -i command framing",
        )
    })?;
    let service = quote_security_i_argument(CLAUDE_CODE_KEYCHAIN_SERVICE).ok_or_else(|| {
        ClaudeCodeCommitError::keychain_refused(
            "the Claude Code Keychain service name contains a control character; refusing to \
             break security -i command framing",
        )
    })?;
    let encoded = Zeroizing::new(hex_encode(payload.as_slice()));
    let encoded_str = encoded.as_str();
    let line = Zeroizing::new(format!(
        "add-generic-password -U -a {account} -s {service} -X {encoded_str}\n"
    ));
    let line_bytes = line.len().saturating_sub(1);
    if line_bytes > SECURITY_I_LINE_LIMIT {
        return Err(ClaudeCodeCommitError::keychain_refused(format!(
            "Claude Code Keychain update line would be {line_bytes} bytes, over the \
             security -i limit of {SECURITY_I_LINE_LIMIT}"
        )));
    }
    Ok(line)
}

#[cfg_attr(all(not(target_os = "macos"), not(test)), allow(dead_code))]
fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(bytes.len().saturating_mul(2));
    for byte in bytes {
        encoded.push(char::from(HEX[usize::from(byte >> 4)]));
        encoded.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    encoded
}

#[cfg(target_os = "macos")]
fn read_macos_keychain_item() -> Result<Option<KeychainItem>, KeychainUnreadable> {
    let output = run_bounded_command(
        "security",
        &[
            "find-generic-password",
            "-s",
            CLAUDE_CODE_KEYCHAIN_SERVICE,
            "-w",
        ],
        None,
        KEYCHAIN_READ_TIMEOUT,
        MAX_SECURITY_OUTPUT_BYTES,
    )
    .map_err(|error| {
        KeychainUnreadable::new(format!(
            "security find-generic-password could not run: {error}"
        ))
    })?;
    if !output.success {
        // The not-found exit is the normal "no borrowed login" case. Never
        // surface stderr verbatim: it can name local accounts.
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("could not be found") {
            return Ok(None);
        }
        return Err(KeychainUnreadable::new(format!(
            "security find-generic-password exited with {}",
            output.status
        )));
    }
    let payload: Value = serde_json::from_slice(&output.stdout)
        .map_err(|_| KeychainUnreadable::new("Keychain payload is not valid JSON"))?;
    // Never guess the account: an item whose `acct` cannot be read has no
    // verified update target, so it is unreadable rather than writable.
    let account = read_macos_keychain_account()?;
    let item = KeychainItem::new(account, payload)
        .ok_or_else(|| KeychainUnreadable::new("Keychain payload is not a JSON object"))?;
    Ok(Some(item))
}

/// Reads the Keychain item's real `acct` attribute.
///
/// The password read (`-w`) returns only the payload, so the account is read
/// separately from the attribute listing. There is deliberately no `$USER`
/// fallback: guessing the account would rewrite a different Keychain entry.
#[cfg(target_os = "macos")]
fn read_macos_keychain_account() -> Result<String, KeychainUnreadable> {
    let output = run_bounded_command(
        "security",
        &["find-generic-password", "-s", CLAUDE_CODE_KEYCHAIN_SERVICE],
        None,
        KEYCHAIN_READ_TIMEOUT,
        MAX_SECURITY_OUTPUT_BYTES,
    )
    .map_err(|error| {
        KeychainUnreadable::new(format!(
            "security find-generic-password attribute listing could not run: {error}"
        ))
    })?;
    if !output.success {
        // Never surface stderr verbatim: it can name local accounts.
        return Err(KeychainUnreadable::new(format!(
            "security find-generic-password attribute listing exited with {}",
            output.status
        )));
    }
    let listing = String::from_utf8_lossy(&output.stdout);
    keychain_account_from_listing(&listing)
        .map_err(|error| KeychainUnreadable::new(error.detail().to_owned()))
}

#[cfg(target_os = "macos")]
fn write_system_keychain_item(item: &KeychainItem) -> Result<(), ClaudeCodeCommitError> {
    // The line is built and length-checked before the tool starts so an
    // oversized payload fails cleanly instead of truncating the item.
    let line = security_i_add_line(item)?;
    let output = run_bounded_command(
        "security",
        &["-i"],
        Some(line.as_bytes()),
        SECURITY_COMMAND_TIMEOUT,
        MAX_SECURITY_OUTPUT_BYTES,
    )
    .map_err(|error| ClaudeCodeCommitError::new(format!("security -i could not run: {error}")))?;
    if output.success {
        Ok(())
    } else if output.timed_out {
        Err(ClaudeCodeCommitError::new(
            "security -i timed out while updating the Keychain item",
        ))
    } else {
        Err(ClaudeCodeCommitError::new(format!(
            "security -i exited with {}",
            output.status
        )))
    }
}

#[cfg(not(target_os = "macos"))]
fn write_system_keychain_item(_item: &KeychainItem) -> Result<(), ClaudeCodeCommitError> {
    Err(ClaudeCodeCommitError::new(
        "the macOS Keychain is not available on this platform",
    ))
}

fn apply_rotated_grant(payload: &mut Map<String, Value>, grant: &ClaudeCodeRotatedGrant) {
    let mut oauth = payload
        .remove("claudeAiOauth")
        .and_then(|value| match value {
            Value::Object(fields) => Some(fields),
            _ => None,
        })
        .unwrap_or_default();
    oauth.insert(
        "accessToken".to_owned(),
        Value::String(grant.access_token().to_owned()),
    );
    oauth.insert(
        "refreshToken".to_owned(),
        Value::String(grant.refresh_token().to_owned()),
    );
    oauth.insert(
        "expiresAt".to_owned(),
        Value::Number(serde_json::Number::from(grant.expires_at_ms())),
    );
    payload.insert("claudeAiOauth".to_owned(), Value::Object(oauth));
}

fn write_credentials_payload(
    path: &Path,
    payload: &Map<String, Value>,
) -> Result<(), ClaudeCodeCommitError> {
    let serialized = Zeroizing::new(serde_json::to_vec(payload).map_err(|error| {
        ClaudeCodeCommitError::new(format!("credentials serialization failed: {error}"))
    })?);
    let symlinked =
        std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_symlink());
    if symlinked {
        return Err(ClaudeCodeCommitError::new(
            "refusing to replace a symlinked Claude Code credentials file",
        ));
    }
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent).map_err(|error| {
            ClaudeCodeCommitError::new(format!(
                "credentials directory could not be created: {error}"
            ))
        })?;
    }
    let file_name = path
        .file_name()
        .ok_or_else(|| ClaudeCodeCommitError::new("credentials path has no file name"))?;
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    let process_id = std::process::id();
    let mut temp_name = file_name.to_os_string();
    temp_name.push(format!(".{process_id}.{unique}.tmp"));
    let temp_path = path.with_file_name(temp_name);
    let result = write_and_rename(path, &temp_path, serialized.as_slice());
    if result.is_err() {
        let _ = std::fs::remove_file(temp_path.as_path());
    }
    result
}

fn write_and_rename(
    path: &Path,
    temp_path: &Path,
    bytes: &[u8],
) -> Result<(), ClaudeCodeCommitError> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(temp_path).map_err(|error| {
        ClaudeCodeCommitError::new(format!(
            "credentials temp file could not be opened: {error}"
        ))
    })?;
    file.write_all(bytes).map_err(|error| {
        ClaudeCodeCommitError::new(format!(
            "credentials temp file could not be written: {error}"
        ))
    })?;
    file.sync_all().map_err(|error| {
        ClaudeCodeCommitError::new(format!(
            "credentials temp file could not be synced: {error}"
        ))
    })?;
    drop(file);
    std::fs::rename(temp_path, path).map_err(|error| {
        ClaudeCodeCommitError::new(format!("credentials file could not be replaced: {error}"))
    })
}

/// Which stores a rotation may still write, after the compare-and-swap check.
#[derive(Debug, Clone, Copy)]
struct RotationTargets {
    keychain: bool,
    file: bool,
}

/// Selects the stores that still hold the grant this rotation spent.
///
/// A refresh token is single-use: another process (or the login's owner) can
/// rotate it between the POST and the write-back. A store whose grant or login
/// changed under the rotation is refused; a store that cannot prove it still
/// holds the spent grant (a malformed Keychain record or a credentials file
/// without the grant) is never a write target, and when neither store
/// qualifies the commit fails closed.
fn rotation_targets(
    store: &SystemClaudeCodeStore,
    expected_refresh_token: &str,
    expected_owner: Option<&ClaudeCodeOwner>,
) -> Result<RotationTargets, ClaudeCodeCommitError> {
    let keychain = store
        .find_keychain_item()
        .map_err(|error| ClaudeCodeCommitError::new(error.to_string()))?;
    let file = store.file_record();
    rotation_targets_from(
        keychain.as_ref(),
        file.as_ref(),
        expected_refresh_token,
        expected_owner,
    )
}

/// Compares one store record with the grant and login a rotation spent.
fn record_still_holds_spent_grant(
    record: &ClaudeOauthRecord,
    expected_refresh_token: &str,
    expected_owner: Option<&ClaudeCodeOwner>,
    store_name: &str,
) -> Result<(), ClaudeCodeCommitError> {
    if record.refresh_token() != expected_refresh_token {
        return Err(ClaudeCodeCommitError::new(format!(
            "the Claude Code {store_name} changed while the rotation was in flight"
        )));
    }
    if let Some(expected) = expected_owner
        && record.owner() != Some(expected)
    {
        return Err(ClaudeCodeCommitError::new(format!(
            "the Claude Code {store_name} now holds a different login"
        )));
    }
    Ok(())
}

/// Pure compare-and-swap decision over the two candidate stores.
///
/// Extracted from [`rotation_targets`] so the fail-closed verdicts can be
/// exercised without a live macOS Keychain.
fn rotation_targets_from(
    keychain: Option<&KeychainItem>,
    file: Option<&ClaudeOauthRecord>,
    expected_refresh_token: &str,
    expected_owner: Option<&ClaudeCodeOwner>,
) -> Result<RotationTargets, ClaudeCodeCommitError> {
    if expected_refresh_token.is_empty() {
        return Err(ClaudeCodeCommitError::new(
            "no spent refresh token was recorded for the rotation",
        ));
    }
    let mut targets = RotationTargets {
        keychain: false,
        file: false,
    };
    if let Some(item) = keychain {
        // A malformed item or one without the spent grant cannot prove it is
        // the login this rotation belongs to, so it is never a write target.
        if let Some(record) = item.oauth_record()
            && !record.refresh_token().is_empty()
        {
            record_still_holds_spent_grant(
                &record,
                expected_refresh_token,
                expected_owner,
                "Keychain item",
            )?;
            targets.keychain = true;
        }
    }
    if let Some(record) = file
        && !record.refresh_token().is_empty()
    {
        record_still_holds_spent_grant(
            record,
            expected_refresh_token,
            expected_owner,
            "credentials file",
        )?;
        targets.file = true;
    }
    if !targets.keychain && !targets.file {
        return Err(ClaudeCodeCommitError::new(
            "no Claude Code credential store still holds the spent refresh token",
        ));
    }
    Ok(targets)
}

/// One read of the credentials file, kept as the compare-and-swap baseline.
///
/// `raw` is the exact byte slice both the validated [`ClaudeOauthRecord`]
/// and the written payload parse from; `metadata` records which file that
/// baseline read and is mandatory: a snapshot whose file identity could not
/// be established never exists, so the compare-and-swap never falls back to
/// comparing bytes alone.
struct CredentialsFileSnapshot {
    raw: Zeroizing<String>,
    metadata: std::fs::Metadata,
}

impl fmt::Debug for CredentialsFileSnapshot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CredentialsFileSnapshot")
            .field("raw", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

impl CredentialsFileSnapshot {
    /// Parses the validated record and the write payload from the one read.
    fn parse(&self) -> Result<(ClaudeOauthRecord, Map<String, Value>), ClaudeCodeCommitError> {
        let value: Value = serde_json::from_str(self.raw.as_str()).map_err(|_| {
            ClaudeCodeCommitError::new("the Claude Code credentials file is not valid JSON")
        })?;
        let record =
            claude_oauth_record(&value, ClaudeCodeSource::CredentialsFile).ok_or_else(|| {
                ClaudeCodeCommitError::new(
                    "the Claude Code credentials file holds no Claude Code login",
                )
            })?;
        let Value::Object(payload) = value else {
            return Err(ClaudeCodeCommitError::new(
                "the Claude Code credentials file is not a JSON object",
            ));
        };
        Ok((record, payload))
    }
}

/// Reads the credentials file once through the owner-only secret reader.
///
/// The identity is stat'ed after the read and is mandatory: a file that
/// vanished or was replaced between its read and its stat fails the whole
/// snapshot, and a symlink or non-regular file that took the path in that
/// window is refused, so a metadata-less baseline can never fall open on
/// equal bytes.
fn read_credentials_snapshot(
    path: &Path,
) -> Result<CredentialsFileSnapshot, ClaudeCodeCommitError> {
    let raw =
        hermes_core::read_file_backed_secret(path, "CLAUDE_CODE_CREDENTIALS").map_err(|error| {
            ClaudeCodeCommitError::new(format!(
                "the Claude Code credentials file could not be read: {error}"
            ))
        })?;
    let metadata = std::fs::symlink_metadata(path).map_err(|error| {
        ClaudeCodeCommitError::new(format!(
            "the Claude Code credentials file identity could not be read: {error}"
        ))
    })?;
    if !metadata.file_type().is_file() {
        return Err(ClaudeCodeCommitError::new(
            "the Claude Code credentials file is not a regular file",
        ));
    }
    Ok(CredentialsFileSnapshot { raw, metadata })
}

/// Fails closed unless the credentials file is still exactly the baseline.
///
/// The file must still read as the baseline's raw bytes and, when the platform
/// exposes a stable file identity, still be that same file: a concurrent
/// writer's newer credential is never overwritten by a rotation validated
/// against older bytes.
fn credentials_file_matches(
    path: &Path,
    snapshot: &CredentialsFileSnapshot,
) -> Result<(), ClaudeCodeCommitError> {
    let current = read_credentials_snapshot(path).map_err(|error| {
        ClaudeCodeCommitError::new(format!(
            "the Claude Code credentials file changed while the rotation was in flight: {}",
            error.detail()
        ))
    })?;
    if current.raw.as_str() != snapshot.raw.as_str() || !identity_still_matches(&current, snapshot)
    {
        return Err(ClaudeCodeCommitError::new(
            "the Claude Code credentials file changed while the rotation was in flight",
        ));
    }
    Ok(())
}

/// Whether the baseline and the current read still name the same file.
///
/// Both sides carry a mandatory identity, so a snapshot that could not be
/// identified never passes: the identities must match on top of the
/// raw-byte equality, never instead of it.
fn identity_still_matches(
    current: &CredentialsFileSnapshot,
    baseline: &CredentialsFileSnapshot,
) -> bool {
    same_file_identity(&current.metadata, &baseline.metadata)
}

/// Whether two stat results describe the same file.
///
/// Unix compares the immutable device and inode pair. Platforms without
/// that identity compare the file length and modified time, and a modified
/// time that cannot be read is a mismatch: the comparison never falls open
/// on a missing identity.
fn same_file_identity(lmeta: &std::fs::Metadata, fmeta: &std::fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        (lmeta.dev(), lmeta.ino()) == (fmeta.dev(), fmeta.ino())
    }
    #[cfg(not(unix))]
    {
        match (lmeta.modified(), fmeta.modified()) {
            (Ok(current), Ok(baseline)) => lmeta.len() == fmeta.len() && current == baseline,
            _ => false,
        }
    }
}

fn commit_system_rotation(
    store: &SystemClaudeCodeStore,
    grant: &ClaudeCodeRotatedGrant,
    expected_refresh_token: &str,
    expected_owner: Option<&ClaudeCodeOwner>,
) -> Result<(), ClaudeCodeCommitError> {
    if !store.policy().write_back_enabled() {
        return Err(ClaudeCodeCommitError::new(
            "borrowing the Claude Code login is disabled; refusing to write the rotation back",
        ));
    }
    // Hold the cross-process refresh lock across the whole commit: the state
    // machine's locked window is re-entered when it already holds the lock,
    // and a direct call takes the lock from scratch.
    let _refresh_lock =
        take_refresh_lock_reentrant(store, REFRESH_LOCK_TIMEOUT).map_err(|error| {
            ClaudeCodeCommitError::new(format!(
                "the Claude Code refresh lock could not be taken for the commit: {error}"
            ))
        })?;
    // Compare-and-swap: the stores must still hold the grant this rotation
    // spent, for the same login, before anything is overwritten.
    let targets = rotation_targets(store, expected_refresh_token, expected_owner)?;
    // Re-verify every target immediately before writing anything, so a store
    // that changed under the rotation never receives a partial commit.
    let keychain_item = if targets.keychain {
        let Some(item) = store
            .find_keychain_item()
            .map_err(|error| ClaudeCodeCommitError::new(error.to_string()))?
        else {
            return Err(ClaudeCodeCommitError::new(
                "the Claude Code Keychain item disappeared while the rotation was in flight",
            ));
        };
        let record = item.oauth_record().ok_or_else(|| {
            ClaudeCodeCommitError::new(
                "the Claude Code Keychain item became malformed before the write",
            )
        })?;
        record_still_holds_spent_grant(
            &record,
            expected_refresh_token,
            expected_owner,
            "Keychain item",
        )?;
        Some(item)
    } else {
        None
    };
    let file_write = if targets.file {
        let path = store.credentials_path().ok_or_else(|| {
            ClaudeCodeCommitError::new("no Claude Code credentials file path is available")
        })?;
        // One snapshot is both the validation and the write: the record that
        // must still hold the spent grant and the payload the rotation writes
        // are parsed from the same byte slice, so nothing can change between
        // validating the file and assembling what overwrites it.
        let snapshot = read_credentials_snapshot(path)?;
        let (record, payload) = snapshot.parse()?;
        record_still_holds_spent_grant(
            &record,
            expected_refresh_token,
            expected_owner,
            "credentials file",
        )?;
        Some((path, snapshot, payload))
    } else {
        None
    };
    let mut committed = false;
    if let Some(mut item) = keychain_item {
        apply_rotated_grant(&mut item.payload, grant);
        write_system_keychain_item(&item)?;
        committed = true;
    }
    // Update only a file that still holds the spent grant. A file that
    // disappeared or changed is never recreated from scratch: that would
    // overwrite an unknown login.
    if let Some((path, snapshot, mut payload)) = file_write {
        // The final compare-and-swap: the file on disk must still be exactly
        // the snapshot the rotation validated, so a concurrent writer's newer
        // credential is never overwritten.
        #[cfg(test)]
        run_commit_interleave(path);
        credentials_file_matches(path, &snapshot)?;
        apply_rotated_grant(&mut payload, grant);
        write_credentials_payload(path, &payload)?;
        committed = true;
    }
    if !committed {
        return Err(ClaudeCodeCommitError::new(
            "no Claude Code credential store was available to commit the rotation",
        ));
    }
    Ok(())
}

/// Test-only writers interleaved between the commit's validation and its write.
///
/// Keyed by credentials path, so parallel tests in their own temp
/// directories never trigger each other's interleaving.
#[cfg(test)]
type CommitInterleaveWriter = Box<dyn Fn(&Path) + Send + Sync>;

#[cfg(test)]
type CommitInterleaveMap = HashMap<PathBuf, CommitInterleaveWriter>;

#[cfg(test)]
static COMMIT_INTERLEAVES: OnceLock<Mutex<CommitInterleaveMap>> = OnceLock::new();

/// The interleaves registered by the currently running tests.
#[cfg(test)]
fn commit_interleaves() -> &'static Mutex<CommitInterleaveMap> {
    COMMIT_INTERLEAVES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// An installed test interleave, cleared when dropped (even on panic), so one
/// failing test never leaks its writer into another's commit.
#[cfg(test)]
struct CommitInterleave {
    path: PathBuf,
}

#[cfg(test)]
impl CommitInterleave {
    /// Installs `hook` to run inside commits writing `path`.
    fn install(path: &Path, hook: Box<dyn Fn(&Path) + Send + Sync>) -> Self {
        commit_interleaves()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(path.to_owned(), hook);
        Self {
            path: path.to_owned(),
        }
    }
}

#[cfg(test)]
impl Drop for CommitInterleave {
    fn drop(&mut self) {
        commit_interleaves()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&self.path);
    }
}

/// Runs the interleave installed for `path`, if any.
///
/// Hooks must not commit a rotation themselves: the registry lock is held
/// while a hook runs.
#[cfg(test)]
fn run_commit_interleave(path: &Path) {
    let hooks = commit_interleaves()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(hook) = hooks.get(path) {
        hook(path);
    }
}

// ===== Cross-process refresh lock ==========================================

/// A held cross-process refresh lock, released when dropped.
///
/// The lock is an exclusive kernel lock on an open description of the lock
/// file beside the credentials file, taken with [`std::fs::File::try_lock`]
/// (advisory `flock` semantics). The kernel releases it when the guard drops
/// and when the holding process dies, so a lock is never orphaned: it cannot
/// outlive its holder, it is never broken by the file's age, and the lock
/// file is never removed, so a live holder can never have its lock stolen.
#[derive(Debug)]
struct RefreshLockGuard {
    path: PathBuf,
    /// The locked handle, or `None` when this guard re-entered a lock the
    /// calling thread already holds, which stays owned by the outer guard.
    file: Option<std::fs::File>,
}

impl Drop for RefreshLockGuard {
    fn drop(&mut self) {
        // Deregister before the handle drops: a thread looking for a lock to
        // re-enter must never find a registration the kernel has released.
        // A re-entered guard leaves its owner's registration in place.
        if self.file.is_some() {
            let mut registry = held_refresh_locks()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            registry.remove(&self.path);
        }
        // Dropping the handle closes its open description, and the kernel
        // releases the lock. The lock file itself is never unlinked, so a
        // successor's lock is never stolen by an unlink race.
    }
}

/// The refresh locks this process holds, and the thread holding each one.
///
/// Only the commit's re-entrant acquisition reads this: the commit runs both
/// standalone and inside the state machine's locked window, and re-entering
/// its own thread's lock keeps it atomic without deadlocking against its own
/// process. Any other thread or process still contends on the kernel lock.
static HELD_REFRESH_LOCKS: OnceLock<Mutex<HashMap<PathBuf, std::thread::ThreadId>>> =
    OnceLock::new();

/// The process-wide refresh-lock registry.
fn held_refresh_locks() -> &'static Mutex<HashMap<PathBuf, std::thread::ThreadId>> {
    HELD_REFRESH_LOCKS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Reports that the refresh lock could not be taken; the refresh fails closed.
fn refresh_lock_unavailable(detail: impl fmt::Display) -> AnthropicOAuthError {
    AnthropicOAuthError::new(0, "refresh_lock_unavailable", &detail.to_string())
}

/// Takes the cross-process refresh lock for `store`, waiting up to `timeout`.
///
/// Returns `Ok(None)` when the store has no on-disk credentials file: every
/// process then owns its own copy, with nothing to serialize against.
fn take_refresh_lock(
    store: &SystemClaudeCodeStore,
    timeout: Duration,
) -> Result<Option<RefreshLockGuard>, AnthropicOAuthError> {
    let Some(lock_path) = refresh_lock_path(store) else {
        // A store with no on-disk credentials file has nothing to serialize
        // against: every process owns its own copy.
        return Ok(None);
    };
    ensure_refresh_lock_parent(&lock_path)?;
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(file) = try_acquire_refresh_lock(&lock_path)? {
            let mut registry = held_refresh_locks()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            registry.insert(lock_path.clone(), std::thread::current().id());
            return Ok(Some(RefreshLockGuard {
                path: lock_path,
                file: Some(file),
            }));
        }
        // Another process holds the kernel lock, or the lock file was removed
        // or replaced between opens: poll until the deadline. The lock is
        // never broken by age and the file is never unlinked.
        if Instant::now() >= deadline {
            return Err(AnthropicOAuthError::new(
                0,
                "refresh_lock_timeout",
                "another process holds the Claude Code refresh lock",
            ));
        }
        std::thread::sleep(REFRESH_LOCK_POLL_INTERVAL);
    }
}

/// Takes the refresh lock, re-entering one the calling thread already holds.
///
/// [`commit_system_rotation`] runs both standalone and inside the state
/// machine's locked window; this keeps the commit serialized in both without
/// deadlocking against its own thread. A lock held by any other thread is
/// treated exactly like another process's: real kernel contention.
fn take_refresh_lock_reentrant(
    store: &SystemClaudeCodeStore,
    timeout: Duration,
) -> Result<Option<RefreshLockGuard>, AnthropicOAuthError> {
    if let Some(lock_path) = refresh_lock_path(store) {
        let held_by_this_thread = {
            let registry = held_refresh_locks()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            registry
                .get(&lock_path)
                .is_some_and(|holder| *holder == std::thread::current().id())
        };
        if held_by_this_thread {
            return Ok(Some(RefreshLockGuard {
                path: lock_path,
                file: None,
            }));
        }
    }
    take_refresh_lock(store, timeout)
}

/// One attempt to take the kernel lock: the locked handle on success.
///
/// `Ok(None)` means the attempt found contention, or the lock file was
/// removed or replaced between the creation attempt and the re-open, and
/// should be retried after the poll interval.
fn try_acquire_refresh_lock(
    lock_path: &Path,
) -> Result<Option<std::fs::File>, AnthropicOAuthError> {
    let Some(file) = open_refresh_lock_file(lock_path)? else {
        return Ok(None);
    };
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(std::fs::TryLockError::Error(error)) => Err(refresh_lock_unavailable(&error)),
    }
}

/// Verifies the lock file's parent directory exists, so a missing credentials
/// directory reports a clear refusal instead of a bare creation error.
fn ensure_refresh_lock_parent(lock_path: &Path) -> Result<(), AnthropicOAuthError> {
    let Some(parent) = lock_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    else {
        return Ok(());
    };
    match std::fs::metadata(parent) {
        Ok(metadata) if metadata.is_dir() => Ok(()),
        Ok(_) => Err(refresh_lock_unavailable(format!(
            "the Claude Code credentials directory {} is not a directory",
            parent.display()
        ))),
        Err(error) => Err(refresh_lock_unavailable(format!(
            "the Claude Code credentials directory {} could not be read: {error}",
            parent.display()
        ))),
    }
}

/// Opens the file the kernel refresh lock lives on, creating it on first use.
///
/// The file is created owner-only and never removed, so the lock's identity
/// is stable for the life of the installation. An existing file is re-opened
/// only after it proves to be the same regular, non-symlink file: a symlink
/// would let a local write redirect the lock onto another file.
fn open_refresh_lock_file(lock_path: &Path) -> Result<Option<std::fs::File>, AnthropicOAuthError> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    match options.open(lock_path) {
        Ok(file) => Ok(Some(file)),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            reopen_refresh_lock_file(lock_path)
        }
        Err(error) => Err(refresh_lock_unavailable(&error)),
    }
}

/// Re-opens an existing lock file without following symlinks or swaps.
///
/// `Ok(None)` means the file vanished or was replaced between the creation
/// attempt and this open; the caller retries with a fresh creation.
fn reopen_refresh_lock_file(
    lock_path: &Path,
) -> Result<Option<std::fs::File>, AnthropicOAuthError> {
    let lmeta = match std::fs::symlink_metadata(lock_path) {
        Ok(lmeta) => lmeta,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(refresh_lock_unavailable(&error)),
    };
    if lmeta.file_type().is_symlink() {
        return Err(refresh_lock_unavailable(format!(
            "refusing the symlinked Claude Code refresh lock at {}",
            lock_path.display()
        )));
    }
    if !lmeta.is_file() {
        return Err(refresh_lock_unavailable(format!(
            "the Claude Code refresh lock at {} is not a regular file",
            lock_path.display()
        )));
    }
    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = match options.open(lock_path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(refresh_lock_unavailable(&error)),
    };
    let fmeta = file
        .metadata()
        .map_err(|error| refresh_lock_unavailable(&error))?;
    if !fmeta.is_file() {
        return Err(refresh_lock_unavailable(format!(
            "the Claude Code refresh lock at {} is not a regular file",
            lock_path.display()
        )));
    }
    if !same_file_identity(&lmeta, &fmeta) {
        // The file was replaced between the stat and the open: retry.
        return Ok(None);
    }
    Ok(Some(file))
}

/// The lock file path for `store`'s credentials file.
fn refresh_lock_path(store: &SystemClaudeCodeStore) -> Option<PathBuf> {
    let credentials = store.credentials_path()?;
    let file_name = credentials.file_name()?;
    let mut lock_name = file_name.to_os_string();
    lock_name.push(REFRESH_LOCK_SUFFIX);
    Some(credentials.with_file_name(lock_name))
}

/// POSTs Claude Code refresh grants and commits rotations to the live stores.
pub struct SystemClaudeCodeRefreshOps {
    store: Arc<SystemClaudeCodeStore>,
    endpoint: String,
    client_id: String,
    /// Test-only: permit a loopback plaintext token endpoint.
    allow_loopback_endpoint: bool,
}

impl fmt::Debug for SystemClaudeCodeRefreshOps {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SystemClaudeCodeRefreshOps")
            .field("endpoint", &self.endpoint)
            .field("client_id", &self.client_id)
            .field("store", &self.store)
            .finish_non_exhaustive()
    }
}

impl SystemClaudeCodeRefreshOps {
    /// Builds operations that commit through `store` to Anthropic's token endpoint.
    #[must_use]
    pub fn new(store: Arc<SystemClaudeCodeStore>) -> Self {
        Self {
            store,
            endpoint: CLAUDE_CODE_TOKEN_ENDPOINT.to_owned(),
            client_id: CLAUDE_CODE_OAUTH_CLIENT_ID.to_owned(),
            allow_loopback_endpoint: false,
        }
    }

    /// Overrides the token endpoint for compatible deployments.
    ///
    /// The endpoint is still validated on every POST: it must be HTTPS and
    /// must not resolve to a private or metadata address.
    #[must_use]
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = endpoint.into();
        self
    }

    /// Test-only: allow a loopback plaintext endpoint for a local test server.
    ///
    /// Private and metadata addresses stay blocked; only `127.0.0.1` /
    /// `[::1]` over plaintext HTTP is admitted, and no production constructor
    /// can turn this on.
    #[cfg(test)]
    #[must_use]
    fn with_loopback_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = endpoint.into();
        self.allow_loopback_endpoint = true;
        self
    }
}

impl ClaudeCodeRefreshOps for SystemClaudeCodeRefreshOps {
    fn post_refresh(
        &self,
        refresh_token: &str,
    ) -> Result<AnthropicTokenEndpointResponse, AnthropicOAuthError> {
        if !self.store.policy().write_back_enabled() {
            return Err(AnthropicOAuthError::new(
                0,
                "adoption_disabled",
                "borrowing the Claude Code login is disabled",
            ));
        }
        run_refresh_job(
            self.endpoint.clone(),
            self.client_id.clone(),
            Zeroizing::new(refresh_token.to_owned()),
            self.allow_loopback_endpoint,
        )
    }

    fn commit_rotation(
        &self,
        grant: &ClaudeCodeRotatedGrant,
        expected_refresh_token: &str,
        expected_owner: Option<&ClaudeCodeOwner>,
    ) -> Result<(), ClaudeCodeCommitError> {
        // The commit takes (or re-enters) the cross-process refresh lock, so
        // it stays serialized even when called outside the state machine's
        // locked window, and compare-and-swaps on the spent grant regardless.
        commit_system_rotation(&self.store, grant, expected_refresh_token, expected_owner)
    }

    fn acquire_refresh_lock(&self) -> Result<Option<Box<dyn Send + Sync>>, AnthropicOAuthError> {
        let guard = take_refresh_lock(&self.store, REFRESH_LOCK_TIMEOUT)?;
        Ok(guard.map(|guard| Box::new(guard) as Box<dyn Send + Sync>))
    }
}

/// One queued token-endpoint refresh and the channel its result returns on.
struct RefreshJob {
    endpoint: String,
    client_id: String,
    refresh_token: Zeroizing<String>,
    allow_loopback_endpoint: bool,
    reply: mpsc::Sender<Result<AnthropicTokenEndpointResponse, AnthropicOAuthError>>,
}

impl fmt::Debug for RefreshJob {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RefreshJob")
            .field("endpoint", &self.endpoint)
            .field("client_id", &self.client_id)
            .field("refresh_token", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

/// Number of refresh worker threads started by this process.
///
/// Exposed for the regression test that proves repeated refreshes reuse one
/// worker instead of spawning a thread per refresh.
static REFRESH_WORKERS_STARTED: AtomicUsize = AtomicUsize::new(0);

/// The process-wide refresh worker's job queue, started on first use.
///
/// The synchronous refresh state machine needs a runtime to drive the HTTP
/// POST, and spawning a thread per refresh would let a burst of 401 reloads
/// create unbounded OS threads. One lazily-started worker instead runs one job
/// at a time: the caller blocks on its reply with [`REFRESH_JOB_TIMEOUT`], so a
/// wedged endpoint cannot hang the refresh path.
///
/// `mpsc::Sender` is not `Sync`, so the queue lives behind a mutex and callers
/// clone the sender out of it.
static REFRESH_WORKER: OnceLock<Mutex<Option<mpsc::Sender<RefreshJob>>>> = OnceLock::new();

/// The shared refresh worker's job queue, started on first use.
fn refresh_worker_sender() -> Option<mpsc::Sender<RefreshJob>> {
    let slot = REFRESH_WORKER.get_or_init(|| Mutex::new(None));
    let Ok(mut slot) = slot.lock() else {
        return None;
    };
    if let Some(sender) = slot.as_ref() {
        return Some(sender.clone());
    }
    let (sender, receiver) = mpsc::channel::<RefreshJob>();
    let started = std::thread::Builder::new()
        .name("claude-code-refresh".to_owned())
        .spawn(move || refresh_worker_loop(&receiver));
    if started.is_err() {
        return None;
    }
    REFRESH_WORKERS_STARTED.fetch_add(1, Ordering::SeqCst);
    *slot = Some(sender.clone());
    Some(sender)
}

/// Runs queued refreshes until the queue's sender is dropped.
fn refresh_worker_loop(receiver: &mpsc::Receiver<RefreshJob>) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build();
    for job in receiver {
        let RefreshJob {
            endpoint,
            client_id,
            refresh_token,
            allow_loopback_endpoint,
            reply,
        } = job;
        let result = match &runtime {
            Ok(runtime) => runtime.block_on(post_anthropic_refresh_http(
                &endpoint,
                &client_id,
                refresh_token.as_str(),
                allow_loopback_endpoint,
            )),
            Err(error) => Err(AnthropicOAuthError::new(
                0,
                "runtime_unavailable",
                &error.to_string(),
            )),
        };
        let _ = reply.send(result);
    }
}

/// Queues one refresh on the shared worker and waits for its reply.
fn run_refresh_job(
    endpoint: String,
    client_id: String,
    refresh_token: Zeroizing<String>,
    allow_loopback_endpoint: bool,
) -> Result<AnthropicTokenEndpointResponse, AnthropicOAuthError> {
    let Some(sender) = refresh_worker_sender() else {
        return Err(AnthropicOAuthError::new(
            0,
            "worker_unavailable",
            "the Claude Code refresh worker could not start",
        ));
    };
    let (reply, reply_receiver) = mpsc::channel();
    sender
        .send(RefreshJob {
            endpoint,
            client_id,
            refresh_token,
            allow_loopback_endpoint,
            reply,
        })
        .map_err(|_| {
            AnthropicOAuthError::new(
                0,
                "worker_unavailable",
                "the Claude Code refresh worker is gone",
            )
        })?;
    reply_receiver
        .recv_timeout(REFRESH_JOB_TIMEOUT)
        .unwrap_or_else(|_| {
            Err(AnthropicOAuthError::new(
                0,
                "worker_timeout",
                "the Claude Code refresh worker did not report a result",
            ))
        })
}

/// Builds the form-encoded refresh grant body upstream sends.
///
/// The endpoint reads `application/x-www-form-urlencoded`; a JSON body is
/// rejected as an invalid request.
fn refresh_grant_form_body(refresh_token: &str, client_id: &str) -> Zeroizing<String> {
    let mut serializer = url::form_urlencoded::Serializer::new(String::new());
    serializer.append_pair("grant_type", "refresh_token");
    serializer.append_pair("refresh_token", refresh_token);
    serializer.append_pair("client_id", client_id);
    Zeroizing::new(serializer.finish())
}

/// Validates the token endpoint before any credential is sent to it.
///
/// The endpoint must be HTTPS, carry no embedded credentials, query, or
/// fragment, and resolve to a public address. `allow_loopback` exists only for
/// the test-only constructor that points at a local server: it admits plaintext
/// HTTP solely for a loopback host and never relaxes the private-address and
/// metadata checks for anything else.
///
/// Resolution is validated, not merely parsed: [`SsrfPolicy::resolve_and_validate_url`]
/// resolves the host and rejects every non-public address, so a domain that
/// points at a private or metadata address can never receive a refresh grant.
/// The returned addresses are the exact set the caller must pin.
fn validate_token_endpoint(
    endpoint: &str,
    allow_loopback: bool,
) -> Result<(url::Url, Vec<SocketAddr>), AnthropicOAuthError> {
    let trimmed = endpoint.trim();
    let parsed = url::Url::parse(trimmed).map_err(|error| {
        AnthropicOAuthError::new(
            0,
            "invalid_endpoint",
            &format!("the token endpoint is not a URL: {error}"),
        )
    })?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(AnthropicOAuthError::new(
            0,
            "invalid_endpoint",
            "the token endpoint must not embed credentials",
        ));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(AnthropicOAuthError::new(
            0,
            "invalid_endpoint",
            "the token endpoint must not carry a query or fragment",
        ));
    }
    // Only the test-only constructor may point at a plaintext loopback server;
    // every other endpoint must be HTTPS.
    let loopback_test_endpoint =
        allow_loopback && parsed.scheme() == "http" && crate::is_loopback_url(&parsed);
    if parsed.scheme() != "https" && !loopback_test_endpoint {
        return Err(AnthropicOAuthError::new(
            0,
            "invalid_endpoint",
            "the token endpoint must use https",
        ));
    }
    // `allow_private` is true only for the explicit loopback test hatch, so
    // every production endpoint must resolve to public addresses.
    let (validated, resolved) =
        SsrfPolicy::resolve_and_validate_url(trimmed, loopback_test_endpoint)
            .map_err(|error| AnthropicOAuthError::new(0, "invalid_endpoint", &error.to_string()))?;
    validate_resolved_token_endpoint(&resolved, loopback_test_endpoint)?;
    Ok((validated, resolved))
}

/// Re-checks the concrete addresses DNS returned for the token endpoint.
///
/// [`SsrfPolicy::resolve_and_validate_url`] already rejects private addresses
/// unless private targeting is explicitly allowed. This independent check keeps
/// the pinning step fail-closed: an empty resolution or a non-public address
/// that ever slipped through resolver validation is refused before a client is
/// built around it.
fn validate_resolved_token_endpoint(
    resolved: &[SocketAddr],
    allow_private: bool,
) -> Result<(), AnthropicOAuthError> {
    if resolved.is_empty() {
        return Err(AnthropicOAuthError::new(
            0,
            "invalid_endpoint",
            "the token endpoint host resolved to no addresses",
        ));
    }
    if !allow_private {
        for address in resolved {
            // A host name must have concrete addresses to pin; an IP literal
            // is already concrete but still passes the public-address check.
            SsrfPolicy::validate_ip(address.ip()).map_err(|error| {
                AnthropicOAuthError::new(0, "invalid_endpoint", &error.to_string())
            })?;
        }
    }
    Ok(())
}

/// Builds the token-endpoint client pinned to the validated addresses.
///
/// DNS is resolved exactly once by [`validate_token_endpoint`]; the client
/// overrides its resolver with that set via `resolve_to_addrs`, so a second
/// lookup (and a rebinding window) cannot redirect the POST to another host.
/// Redirects are disabled, so no `3xx` response can move the request either.
fn build_pinned_token_endpoint_client(
    validated: &url::Url,
    resolved: &[SocketAddr],
) -> Result<reqwest::Client, AnthropicOAuthError> {
    // A named host with no resolved address would build an unpinned client
    // that falls back to a fresh lookup; refuse instead.
    if validated.domain().is_some() && resolved.is_empty() {
        return Err(AnthropicOAuthError::new(
            0,
            "invalid_endpoint",
            "a named token endpoint must resolve to addresses that can be pinned",
        ));
    }
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .connect_timeout(OAUTH_HTTP_TIMEOUT)
        .timeout(OAUTH_HTTP_TIMEOUT);
    // An IP-literal endpoint is already concrete; only a named host needs the
    // resolved set pinned over its resolver.
    if let Some(host) = validated.domain() {
        builder = builder.resolve_to_addrs(host, resolved);
    }
    builder.build().map_err(|error| {
        AnthropicOAuthError::new(0, "client_unavailable", &error.without_url().to_string())
    })
}

/// Reads the token-endpoint body under a hard size cap.
async fn read_token_endpoint_body(
    response: reqwest::Response,
    status: u16,
) -> Result<Zeroizing<Vec<u8>>, AnthropicOAuthError> {
    if let Some(length) = response.content_length()
        && length > MAX_OAUTH_RESPONSE_BYTES as u64
    {
        return Err(AnthropicOAuthError::new(
            status,
            "response_too_large",
            "the token endpoint response exceeded the size cap",
        ));
    }
    let mut collected = Zeroizing::new(Vec::new());
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|error| {
            AnthropicOAuthError::new(status, "invalid_response", &error.without_url().to_string())
        })?;
        let remaining = MAX_OAUTH_RESPONSE_BYTES.saturating_sub(collected.len());
        if remaining == 0 {
            break;
        }
        collected.extend_from_slice(&chunk[..chunk.len().min(remaining)]);
        if collected.len() >= MAX_OAUTH_RESPONSE_BYTES {
            break;
        }
    }
    Ok(collected)
}

async fn post_anthropic_refresh_http(
    endpoint: &str,
    client_id: &str,
    refresh_token: &str,
    allow_loopback_endpoint: bool,
) -> Result<AnthropicTokenEndpointResponse, AnthropicOAuthError> {
    // Resolution is blocking; bound it so a wedged resolver can never hold the
    // shared refresh worker open. The returned addresses are the exact set the
    // client is pinned to below.
    let endpoint_owned = endpoint.to_owned();
    let resolution = tokio::time::timeout(
        OAUTH_HTTP_TIMEOUT,
        tokio::task::spawn_blocking(move || {
            validate_token_endpoint(&endpoint_owned, allow_loopback_endpoint)
        }),
    )
    .await
    .map_err(|_| {
        AnthropicOAuthError::new(
            0,
            "transport_timeout",
            "the token endpoint host did not resolve before the request deadline",
        )
    })?;
    let (validated, resolved) = resolution.map_err(|error| {
        AnthropicOAuthError::new(
            0,
            "resolution_unavailable",
            &format!("the token endpoint resolution worker failed: {error}"),
        )
    })??;
    let client = build_pinned_token_endpoint_client(&validated, &resolved)?;
    let request_body = refresh_grant_form_body(refresh_token, client_id);
    let response = tokio::time::timeout(
        OAUTH_HTTP_TIMEOUT,
        client
            .post(validated)
            // Anthropic rejects a refresh whose User-Agent starts with
            // `claude-code/`; the real CLI presents a bare axios identifier on
            // this endpoint only.
            .header(reqwest::header::USER_AGENT, CLAUDE_CODE_TOKEN_USER_AGENT)
            .header(
                reqwest::header::CONTENT_TYPE,
                "application/x-www-form-urlencoded",
            )
            .body(request_body.as_bytes().to_vec())
            .send(),
    )
    .await
    .map_err(|_| {
        AnthropicOAuthError::new(
            0,
            "transport_timeout",
            "the token endpoint did not answer before the request deadline",
        )
    })?
    .map_err(|error| {
        AnthropicOAuthError::new(0, "transport_error", &error.without_url().to_string())
    })?;
    let status = response.status();
    // The body read carries its own deadline as well as the size cap, so a
    // trickling endpoint cannot hold the refresh thread open.
    let response_body = tokio::time::timeout(
        OAUTH_HTTP_TIMEOUT,
        read_token_endpoint_body(response, status.as_u16()),
    )
    .await
    .map_err(|_| {
        AnthropicOAuthError::new(
            status.as_u16(),
            "transport_timeout",
            "the token endpoint response body was not read before the deadline",
        )
    })??;
    let value: Value = serde_json::from_slice(response_body.as_slice()).unwrap_or_default();
    if !status.is_success() {
        let code = value
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("oauth_error");
        let description = value
            .get("error_description")
            .and_then(Value::as_str)
            .unwrap_or_default();
        return Err(AnthropicOAuthError::new(status.as_u16(), code, description));
    }
    Ok(AnthropicTokenEndpointResponse::new(
        value
            .get("access_token")
            .and_then(Value::as_str)
            .unwrap_or_default(),
        value
            .get("refresh_token")
            .and_then(Value::as_str)
            .unwrap_or_default(),
        value.get("expires_in").and_then(Value::as_f64),
    ))
}

/// A bearer this state handed out, bound to the login that supplied it.
#[derive(Clone)]
struct ServedCredential {
    token: Zeroizing<String>,
    owner: Option<ClaudeCodeOwner>,
}

impl fmt::Debug for ServedCredential {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ServedCredential")
            .field("token", &"[REDACTED]")
            .field("owner", &self.owner)
            .finish()
    }
}

/// Shared state for the borrowed Claude Code login and its reload path.
pub struct ClaudeCodeAuth<S, O> {
    store: Arc<S>,
    ops: Arc<O>,
    pool: Mutex<ClaudeCodeCredentialPool>,
    last_served: Mutex<Option<ServedCredential>>,
    /// The structured verdict of the latest resolution.
    last_failure: Mutex<Option<ClaudeCodeResolutionFailure>>,
    now_ms: Box<dyn Fn() -> i64 + Send + Sync>,
}

impl<S, O> fmt::Debug for ClaudeCodeAuth<S, O> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ClaudeCodeAuth")
            .field(
                "last_served",
                &self.last_served.lock().is_ok_and(|served| served.is_some()),
            )
            .finish_non_exhaustive()
    }
}

impl<S, O> ClaudeCodeAuth<S, O>
where
    S: ClaudeCodeCredentialStore,
    O: ClaudeCodeRefreshOps,
{
    /// Builds shared auth state with the process clock.
    #[must_use]
    pub fn new(store: Arc<S>, ops: Arc<O>) -> Self {
        Self::with_clock(store, ops, system_now_ms)
    }

    /// Builds shared auth state with an injected clock.
    #[must_use]
    pub fn with_clock(
        store: Arc<S>,
        ops: Arc<O>,
        now_ms: impl Fn() -> i64 + Send + Sync + 'static,
    ) -> Self {
        Self {
            store,
            ops,
            pool: Mutex::new(ClaudeCodeCredentialPool::new()),
            last_served: Mutex::new(None),
            last_failure: Mutex::new(None),
            now_ms: Box::new(now_ms),
        }
    }

    /// Records the bearer the router already adopted.
    pub fn remember_served(&self, token: &str) {
        let owner = read_claude_code_credentials(self.store.as_ref(), (self.now_ms)())
            .filter(|record| record.access_token() == token)
            .and_then(|record| record.owner().cloned());
        if let Ok(mut served) = self.last_served.lock() {
            *served = Some(ServedCredential {
                token: Zeroizing::new(token.to_owned()),
                owner,
            });
        }
    }

    /// Reads the live login for initial adoption, without refreshing it.
    #[must_use]
    pub fn valid_login(&self) -> Option<ClaudeOauthRecord> {
        let now_ms = (self.now_ms)();
        read_claude_code_credentials(self.store.as_ref(), now_ms)
            .filter(|record| record.expires_at_ms() > 0 && record.is_token_valid_at(now_ms))
    }

    /// Seeds the pool with the login the router is about to adopt.
    ///
    /// The first HTTP 401 reload must already know which account and row it
    /// serves: seeding only at reload time would let a login that changed in
    /// between silently rebind the in-flight request to the new account.
    #[must_use]
    pub fn adopt_login(&self) -> Option<ClaudeOauthRecord> {
        let login = self.valid_login()?;
        if let Ok(mut pool) = self.pool.lock()
            && pool.entry_id_for_api_key(login.access_token()).is_none()
        {
            let _ = pool.seed_login(&login);
        }
        if let Ok(mut served) = self.last_served.lock() {
            *served = Some(ServedCredential {
                token: Zeroizing::new(login.access_token().to_owned()),
                owner: login.owner().cloned(),
            });
        }
        Some(login)
    }

    /// The structured verdict of the latest failed resolution.
    #[must_use]
    pub fn last_failure(&self) -> Option<ClaudeCodeResolutionFailure> {
        self.last_failure.lock().ok().and_then(|failure| *failure)
    }

    fn record_failure(&self, failure: Option<ClaudeCodeResolutionFailure>) {
        if let Ok(mut slot) = self.last_failure.lock() {
            *slot = failure;
        }
    }

    /// Resolves a bearer, force-refreshing the row that served a rejected request.
    #[must_use]
    pub fn resolve(&self) -> ClaudeCodeTokenResolution {
        let now_ms = (self.now_ms)();
        let ctx = ClaudeCodePoolContext::new(self.store.as_ref(), self.ops.as_ref(), now_ms);
        let Ok(mut pool) = self.pool.lock() else {
            self.record_failure(Some(ClaudeCodeResolutionFailure::NoCredentials));
            return ClaudeCodeTokenResolution {
                token: None,
                keychain_refused: false,
            };
        };
        if !self.store.adoption_enabled() || self.store.source_suppressed() {
            self.record_failure(Some(ClaudeCodeResolutionFailure::NoCredentials));
            return ClaudeCodeTokenResolution {
                token: None,
                keychain_refused: false,
            };
        }
        let served = self
            .last_served
            .lock()
            .ok()
            .and_then(|served| served.as_ref().cloned());
        if pool.is_empty() {
            let _ = pool.seed_from_store(&ctx);
        }
        let rejected_token = served.as_ref().map(|served| served.token.as_str());
        let selected = pool.select(&ctx);
        // A login switch must stop the bound request instead of following it:
        // the bearer that request carried belongs to the login it selected, so
        // a row that now holds another account must never serve it.
        if let Some(served_owner) = served.as_ref().and_then(|served| served.owner.as_ref())
            && let Some(entry) = selected.as_ref()
            && entry
                .claude_owner()
                .is_some_and(|owner| owner != served_owner)
        {
            tracing::warn!(
                "the Claude Code login changed after this request selected its credential; \
                 refusing to rebind the in-flight request to the new account"
            );
            self.record_failure(Some(ClaudeCodeResolutionFailure::NoCredentials));
            return ClaudeCodeTokenResolution {
                token: None,
                keychain_refused: false,
            };
        }
        let same_as_rejected = selected
            .as_ref()
            .is_none_or(|entry| rejected_token.is_some_and(|last| last == entry.access_token()));
        let picked = if same_as_rejected {
            pool.try_refresh_matching(rejected_token, None, &ctx)
        } else {
            selected
        };
        // The Keychain refusal is a structured verdict, not a silent skip: it
        // must reach the runtime surface through this resolution.
        let keychain_refused = pool.keychain_refused();
        let Some(entry) = picked else {
            self.record_failure(Some(if keychain_refused {
                ClaudeCodeResolutionFailure::RefreshBlocked
            } else {
                ClaudeCodeResolutionFailure::NoCredentials
            }));
            return ClaudeCodeTokenResolution {
                token: None,
                keychain_refused,
            };
        };
        let token = Zeroizing::new(entry.access_token().to_owned());
        if let Ok(mut served) = self.last_served.lock() {
            *served = Some(ServedCredential {
                token: token.clone(),
                owner: entry.claude_owner().cloned(),
            });
        }
        self.record_failure(None);
        ClaudeCodeTokenResolution {
            token: Some(token),
            keychain_refused: false,
        }
    }
}

fn system_now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| {
            i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX)
        })
}

/// Reloads the borrowed Claude Code login after an HTTP 401.
pub struct ClaudeCodeCredentialReload<S = SystemClaudeCodeStore, O = SystemClaudeCodeRefreshOps> {
    auth: Arc<ClaudeCodeAuth<S, O>>,
}

impl<S, O> fmt::Debug for ClaudeCodeCredentialReload<S, O> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ClaudeCodeCredentialReload")
            .finish_non_exhaustive()
    }
}

impl<S, O> ClaudeCodeCredentialReload<S, O>
where
    S: ClaudeCodeCredentialStore,
    O: ClaudeCodeRefreshOps,
{
    /// Wraps shared auth state as a 401 credential reload source.
    #[must_use]
    pub fn new(auth: Arc<ClaudeCodeAuth<S, O>>) -> Self {
        Self { auth }
    }

    /// The shared auth state this source reloads through.
    #[must_use]
    pub fn auth(&self) -> &Arc<ClaudeCodeAuth<S, O>> {
        &self.auth
    }
}

/// Bounds concurrent blocking Claude Code resolutions.
static RESOLUTION_PERMITS: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(MAX_CONCURRENT_RESOLUTIONS);

#[async_trait]
impl<S, O> CredentialReload for ClaudeCodeCredentialReload<S, O>
where
    S: ClaudeCodeCredentialStore + Send + Sync + 'static,
    O: ClaudeCodeRefreshOps + Send + Sync + 'static,
{
    async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
        let auth = Arc::clone(&self.auth);
        // The permit is moved into the blocking closure and released only when
        // the Keychain or file read actually returns, so a cancelled 401 retry
        // cannot leave an unbounded number of resolutions running.
        let permit = RESOLUTION_PERMITS.acquire().await.map_err(|_| {
            HermesError::Provider("Claude Code credential reload is shutting down".to_owned())
        })?;
        let resolution = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            auth.resolve()
        })
        .await
        .map_err(|error| {
            HermesError::Provider(format!(
                "Claude Code credential reload worker failed: {error}"
            ))
        })?;
        if let Some(token) = resolution.token() {
            return Ok(Some(Zeroizing::new(token.to_owned())));
        }
        // Never discard the structured verdict: an unresolved Keychain refusal
        // is reported with its stable code and the operator-facing renewal
        // message instead of a silent `None`. The terminal-refusal marker lets
        // `reload_rotated_credential` propagate it through the Anthropic 401
        // retry path instead of collapsing it into the generic 401.
        let verdict = claude_code_refusal_verdict();
        match claude_code_auth_failure(&resolution) {
            ClaudeCodeResolutionFailure::RefreshBlocked => {
                Err(credential_reload_refusal(verdict.code, verdict.message))
            }
            ClaudeCodeResolutionFailure::NoCredentials => Ok(None),
        }
    }
}

/// Adopts the live Claude Code login as an Anthropic credential and reload source.
///
/// Returns the initial bearer and the reload source bound to the same stores.
/// Adoption is refused unless `base_url` is the official Anthropic origin, the
/// store's adoption policy allows borrowing, and the login is inside its
/// validity buffer, so a custom endpoint never receives the borrowed login and
/// the existing `ANTHROPIC_API_KEY` behavior is untouched.
#[must_use]
pub fn adopt_system_claude_code_login(
    base_url: &str,
) -> Option<(Zeroizing<String>, Arc<dyn CredentialReload>)> {
    if !is_official_anthropic_origin(base_url) {
        tracing::debug!(
            "not adopting the Claude Code login: the configured Anthropic base_url is not the \
             official origin"
        );
        return None;
    }
    let store = Arc::new(SystemClaudeCodeStore::new());
    if !store.policy().adoption_enabled() || store.policy().source_suppressed() {
        return None;
    }
    let ops = Arc::new(SystemClaudeCodeRefreshOps::new(Arc::clone(&store)));
    let auth = ClaudeCodeAuth::new(store, ops);
    // Seeding the pool row at adoption time keeps the first 401 reload bound to
    // the login this request actually carried.
    let login = auth.adopt_login()?;
    let token = Zeroizing::new(login.access_token().to_owned());
    Some((
        token,
        Arc::new(ClaudeCodeCredentialReload::new(Arc::new(auth))),
    ))
}

// ===== Tests ================================================================

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::{HashSet, VecDeque};

    use serde_json::json;

    /// Deterministic evaluation time shared by every scenario.
    const NOW: i64 = 1_700_000_000_000;

    /// A comfortably future expiry.
    const FUTURE: i64 = NOW + 3_600_000;

    /// One scripted Keychain read: the item's payload, a missing item, an
    /// unreadable item, or an item whose pop also disables adoption.
    #[derive(Clone)]
    enum Read {
        Item(Value),
        Missing,
        Unreadable,
        DisableAdoption(Value),
    }

    /// Deterministic Claude Code stores with scripted reads.
    struct FakeStore {
        find: RefCell<VecDeque<Read>>,
        file: RefCell<VecDeque<Option<Value>>>,
        spent: RefCell<HashSet<String>>,
        adoption: Cell<bool>,
        suppressed: Cell<bool>,
        write_back: Cell<bool>,
        marked: RefCell<Vec<String>>,
    }

    impl FakeStore {
        fn new(find: Vec<Read>, file: Vec<Option<Value>>) -> Self {
            Self {
                find: RefCell::new(find.into()),
                file: RefCell::new(file.into()),
                spent: RefCell::new(HashSet::new()),
                adoption: Cell::new(true),
                suppressed: Cell::new(false),
                write_back: Cell::new(true),
                marked: RefCell::new(Vec::new()),
            }
        }

        fn with_spent(self, tokens: &[&str]) -> Self {
            self.spent
                .borrow_mut()
                .extend(tokens.iter().map(|token| (*token).to_owned()));
            self
        }

        fn marked_spent(&self) -> Vec<String> {
            self.marked.borrow().clone()
        }
    }

    impl ClaudeCodeCredentialStore for FakeStore {
        fn find_keychain_item(&self) -> Result<Option<KeychainItem>, KeychainUnreadable> {
            let step = {
                let mut script = self.find.borrow_mut();
                if script.len() > 1 {
                    script.pop_front()
                } else {
                    script.front().cloned()
                }
            };
            match step {
                Some(Read::Item(payload)) => Ok(KeychainItem::new("example", payload)),
                Some(Read::Missing) | None => Ok(None),
                Some(Read::Unreadable) => Err(KeychainUnreadable::new(
                    "security find-generic-password exited 51",
                )),
                Some(Read::DisableAdoption(payload)) => {
                    self.adoption.set(false);
                    Ok(KeychainItem::new("example", payload))
                }
            }
        }

        fn file_record(&self) -> Option<ClaudeOauthRecord> {
            let data = {
                let mut script = self.file.borrow_mut();
                if script.len() > 1 {
                    script.pop_front()
                } else {
                    script.front().cloned()
                }
            };
            data.as_ref()
                .and_then(Option::as_ref)
                .and_then(|value| claude_oauth_record(value, ClaudeCodeSource::CredentialsFile))
        }

        fn is_rotation_consumed_uncommitted(&self, secret: &str) -> bool {
            self.spent.borrow().contains(secret)
        }

        fn adoption_enabled(&self) -> bool {
            self.adoption.get()
        }

        fn source_suppressed(&self) -> bool {
            self.suppressed.get()
        }

        fn write_back_enabled(&self) -> bool {
            self.write_back.get() && self.adoption.get() && !self.suppressed.get()
        }

        fn mark_rotation_consumed(&self, secrets: &[&str]) {
            self.marked
                .borrow_mut()
                .extend(secrets.iter().map(|secret| (*secret).to_owned()));
        }
    }

    /// Deterministic token endpoint and commit target.
    struct FakeOps {
        responses: RefCell<VecDeque<Result<AnthropicTokenEndpointResponse, AnthropicOAuthError>>>,
        posted: RefCell<Vec<String>>,
        commit_fails: Cell<bool>,
        commits: Cell<usize>,
        /// The compare-and-swap arguments each commit was handed.
        committed_expectations: RefCell<Vec<(String, Option<ClaudeCodeOwner>)>>,
        /// Whether `acquire_refresh_lock` reports a held cross-process lock.
        lock_available: Cell<bool>,
        locks: Cell<usize>,
        /// The order in which lock, POST, and commit were observed.
        events: RefCell<Vec<&'static str>>,
    }

    impl FakeOps {
        fn empty() -> Self {
            Self {
                responses: RefCell::new(VecDeque::new()),
                posted: RefCell::new(Vec::new()),
                commit_fails: Cell::new(false),
                commits: Cell::new(0),
                committed_expectations: RefCell::new(Vec::new()),
                lock_available: Cell::new(false),
                locks: Cell::new(0),
                events: RefCell::new(Vec::new()),
            }
        }

        fn with_responses(
            responses: Vec<Result<AnthropicTokenEndpointResponse, AnthropicOAuthError>>,
        ) -> Self {
            Self {
                responses: RefCell::new(responses.into()),
                ..Self::empty()
            }
        }

        fn always_error(error: AnthropicOAuthError) -> Self {
            Self::with_responses(vec![Err(error)])
        }

        fn failing_commit(response: AnthropicTokenEndpointResponse) -> Self {
            Self {
                responses: RefCell::new(vec![Ok(response)].into()),
                commit_fails: Cell::new(true),
                ..Self::empty()
            }
        }

        /// Reports a held cross-process lock, as the production ops do.
        fn with_lock_available(self) -> Self {
            self.lock_available.set(true);
            self
        }

        fn posted_tokens(&self) -> Vec<String> {
            self.posted.borrow().clone()
        }

        fn lock_events(&self) -> Vec<&'static str> {
            self.events.borrow().clone()
        }
    }

    impl ClaudeCodeRefreshOps for FakeOps {
        fn post_refresh(
            &self,
            refresh_token: &str,
        ) -> Result<AnthropicTokenEndpointResponse, AnthropicOAuthError> {
            self.events.borrow_mut().push("post");
            self.posted.borrow_mut().push(refresh_token.to_owned());
            let response = {
                let mut responses = self.responses.borrow_mut();
                if responses.len() > 1 {
                    responses.pop_front()
                } else {
                    responses.front().cloned()
                }
            };
            response.unwrap_or_else(|| {
                Err(AnthropicOAuthError::new(
                    500,
                    "unexpected_post",
                    "no scripted response",
                ))
            })
        }

        fn commit_rotation(
            &self,
            _grant: &ClaudeCodeRotatedGrant,
            expected_refresh_token: &str,
            expected_owner: Option<&ClaudeCodeOwner>,
        ) -> Result<(), ClaudeCodeCommitError> {
            self.events.borrow_mut().push("commit");
            self.commits.set(self.commits.get() + 1);
            self.committed_expectations
                .borrow_mut()
                .push((expected_refresh_token.to_owned(), expected_owner.cloned()));
            if self.commit_fails.get() {
                Err(ClaudeCodeCommitError::new("store refused the write"))
            } else {
                Ok(())
            }
        }

        fn acquire_refresh_lock(
            &self,
        ) -> Result<Option<Box<dyn Send + Sync>>, AnthropicOAuthError> {
            self.locks.set(self.locks.get() + 1);
            self.events.borrow_mut().push("lock");
            if self.lock_available.get() {
                Ok(Some(Box::new(())))
            } else {
                Ok(None)
            }
        }
    }

    /// Builds a `claudeAiOauth` login object.
    fn oauth_login(
        access: &str,
        refresh: Option<&str>,
        expires_at: i64,
        account: Option<&str>,
        organization: Option<&str>,
    ) -> Value {
        let mut oauth = Map::new();
        oauth.insert("accessToken".to_owned(), Value::String(access.to_owned()));
        if let Some(refresh) = refresh {
            oauth.insert("refreshToken".to_owned(), Value::String(refresh.to_owned()));
        }
        oauth.insert("expiresAt".to_owned(), json!(expires_at));
        if let Some(account) = account {
            oauth.insert("accountUuid".to_owned(), Value::String(account.to_owned()));
        }
        if let Some(organization) = organization {
            oauth.insert(
                "organizationUuid".to_owned(),
                Value::String(organization.to_owned()),
            );
        }
        Value::Object(oauth)
    }

    /// Sets the login's organization to an explicit JSON null.
    fn with_null_organization(mut oauth: Value) -> Value {
        if let Some(fields) = oauth.as_object_mut() {
            fields.insert("organizationUuid".to_owned(), Value::Null);
        }
        oauth
    }

    /// Sets the login's account to an explicit JSON null.
    fn with_null_account(mut oauth: Value) -> Value {
        if let Some(fields) = oauth.as_object_mut() {
            fields.insert("accountUuid".to_owned(), Value::Null);
        }
        oauth
    }

    /// A Keychain item payload whose `mcpOAuth` padding pushes it past the
    /// `security -i` line budget.
    fn oversized_item(oauth: &Value) -> Value {
        json!({
            "claudeAiOauth": oauth,
            "mcpOAuth": {"example": {"padding": "x".repeat(4096)}},
        })
    }

    /// A Keychain item payload without padding.
    fn plain_item(oauth: &Value) -> Value {
        json!({"claudeAiOauth": oauth})
    }

    /// A credentials-file wrapper around a login.
    fn file_wrapper(oauth: &Value) -> Value {
        json!({"claudeAiOauth": oauth})
    }

    fn item(payload: Value) -> Read {
        Read::Item(payload)
    }

    /// Reads the login a Keychain item holds as a record.
    fn record_of(oauth: &Value, source: ClaudeCodeSource) -> ClaudeOauthRecord {
        let wrapper = match source {
            ClaudeCodeSource::MacosKeychain => plain_item(oauth),
            ClaudeCodeSource::CredentialsFile => file_wrapper(oauth),
        };
        claude_oauth_record(&wrapper, source).unwrap()
    }

    // ---- pure helpers -----------------------------------------------------

    #[test]
    fn stored_expiry_normalizes_absent_zero_and_corrupt_values() {
        assert_eq!(stored_expires_at_ms(None), 0);
        assert_eq!(stored_expires_at_ms(Some(&Value::Null)), 0);
        assert_eq!(stored_expires_at_ms(Some(&json!(0))), 0);
        assert_eq!(stored_expires_at_ms(Some(&json!(0.0))), 0);
        assert_eq!(stored_expires_at_ms(Some(&json!(0.9))), 1);
        assert_eq!(stored_expires_at_ms(Some(&json!(1234.9))), 1234);
        for corrupt in [json!(-5), json!("soon"), json!(true), json!([1]), json!({})] {
            assert_eq!(stored_expires_at_ms(Some(&corrupt)), -1);
        }
    }

    #[test]
    fn owner_identity_treats_missing_and_null_organization_the_same() {
        let account_only = oauth_login("A", Some("R"), 1, Some("acct-A"), None);
        let null_organization = with_null_organization(account_only.clone());
        assert_eq!(
            claude_owner(&account_only),
            claude_owner(&null_organization)
        );
        assert_eq!(
            claude_owner(&account_only),
            Some(ClaudeCodeOwner::new("acct-A", ""))
        );
        // Owner extraction is independent of bearer validity: a blank token
        // still identifies the login, while a blank account cannot.
        assert_eq!(
            claude_owner(&oauth_login("  ", Some("R"), 1, Some("acct-A"), None)),
            Some(ClaudeCodeOwner::new("acct-A", ""))
        );
        assert_eq!(
            claude_owner(&oauth_login("A", Some("R"), 1, Some("  "), None)),
            None
        );
        assert_eq!(claude_owner(&json!({"accountUuid": 5})), None);
        assert_eq!(
            claude_owner(&json!({"accountUuid": "a", "organizationUuid": 7})),
            None
        );
        assert_eq!(claude_owner(&Value::Null), None);
    }

    #[test]
    fn malformed_credential_files_never_produce_records() {
        assert!(claude_oauth_record(&Value::Null, ClaudeCodeSource::CredentialsFile).is_none());
        assert!(claude_oauth_record(&json!({}), ClaudeCodeSource::CredentialsFile).is_none());
        assert!(
            claude_oauth_record(
                &json!({"claudeAiOauth": 5}),
                ClaudeCodeSource::CredentialsFile
            )
            .is_none()
        );
        assert!(
            claude_oauth_record(
                &json!({"claudeAiOauth": {"refreshToken": "R"}}),
                ClaudeCodeSource::CredentialsFile
            )
            .is_none()
        );
        let record = record_of(
            &oauth_login("A", Some("R"), 1, Some("acct-A"), None),
            ClaudeCodeSource::CredentialsFile,
        );
        assert_eq!(record.access_token(), "A");
        assert_eq!(record.refresh_token(), "R");
        assert_eq!(record.expires_at_ms(), 1);
    }

    #[test]
    fn token_validity_uses_the_sixty_second_buffer() {
        let record = |expires_at| {
            ClaudeOauthRecord::new(
                "A",
                Some("R"),
                expires_at,
                None,
                ClaudeCodeSource::MacosKeychain,
            )
        };
        assert!(record(FUTURE).is_token_valid_at(NOW));
        assert!(!record(NOW + 30_000).is_token_valid_at(NOW));
        assert!(record(0).is_token_valid_at(NOW));
        assert!(!record(-1).is_token_valid_at(NOW));
        let empty = ClaudeOauthRecord::new("", None, 0, None, ClaudeCodeSource::MacosKeychain);
        assert!(!empty.is_token_valid_at(NOW));
    }

    #[test]
    fn oversized_items_follow_the_security_i_line_budget() {
        let small = KeychainItem::new(
            "bob",
            plain_item(&oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None)),
        )
        .unwrap();
        assert!(!small.too_large_for_rotation());
        assert!(small.mirror_line_bytes() > 0);

        let padded = KeychainItem::new(
            "bob",
            oversized_item(&oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None)),
        )
        .unwrap();
        assert!(padded.too_large_for_rotation());

        assert!(KeychainItem::new("bob", json!([])).is_none());
        assert_eq!(
            quote_security_i_argument("a\"b").as_deref(),
            Some("\"a\\\"b\"")
        );
        assert_eq!(
            quote_security_i_argument("a\\b").as_deref(),
            Some("\"a\\\\b\"")
        );
    }

    #[test]
    fn keychain_size_guard_refuses_only_the_holding_oversized_item() {
        let oversized = oversized_item(&oauth_login("A0", Some("R0"), 1, Some("acct-A"), None));
        let small = plain_item(&oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None));

        let store = FakeStore::new(vec![item(oversized.clone())], vec![None]);
        let refusal = check_claude_code_keychain_refresh("R0", &store).unwrap_err();
        match &refusal {
            ClaudeCodeKeychainRefusal::TooLarge { account, owner } => {
                assert_eq!(account, "example");
                assert_eq!(owner.as_ref(), Some(&ClaudeCodeOwner::new("acct-A", "")));
            }
            ClaudeCodeKeychainRefusal::UnreadableItem => panic!("expected a size refusal"),
        }
        assert!(claude_code_keychain_blocks_refresh("R0", &store));
        assert_eq!(
            refusal.to_string(),
            "Claude Code Keychain item too large to update safely; refresh refused"
        );

        let store = FakeStore::new(vec![item(small)], vec![None]);
        assert!(check_claude_code_keychain_refresh("R0", &store).is_ok());
        assert!(!claude_code_keychain_blocks_refresh("R0", &store));
        // An item holding a newer grant is not the refused one.
        assert!(check_claude_code_keychain_refresh("R9", &store).is_ok());
        assert!(check_claude_code_keychain_refresh("", &store).is_ok());
        // A non-object payload cannot build an item, so nothing is refused.
        let store = FakeStore::new(vec![item(json!([]))], vec![None]);
        assert!(check_claude_code_keychain_refresh("R0", &store).is_ok());
        let _ = oversized;
    }

    #[test]
    fn unreadable_keychain_refuses_only_the_borrowed_file_login() {
        let file = file_wrapper(&oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None));
        let store = FakeStore::new(vec![Read::Unreadable], vec![Some(file)]);
        assert!(matches!(
            check_claude_code_keychain_refresh("R0", &store),
            Err(ClaudeCodeKeychainRefusal::UnreadableItem)
        ));

        let store = FakeStore::new(vec![Read::Unreadable], vec![None]);
        assert!(check_claude_code_keychain_refresh("R0", &store).is_ok());
    }

    #[test]
    fn merged_read_prefers_the_only_valid_login_then_the_later_expiry() {
        let keychain = plain_item(&oauth_login(
            "A0",
            Some("R0"),
            NOW + 120_000,
            Some("acct-A"),
            None,
        ));
        let expired_file = file_wrapper(&oauth_login("A1", Some("R0"), 1, Some("acct-A"), None));
        let fresh_file = file_wrapper(&oauth_login(
            "A1",
            Some("R0"),
            NOW + 180_000,
            Some("acct-A"),
            None,
        ));

        let store = FakeStore::new(vec![item(keychain.clone())], vec![Some(expired_file)]);
        assert_eq!(
            read_claude_code_credentials(&store, NOW)
                .unwrap()
                .access_token(),
            "A0"
        );

        let store = FakeStore::new(vec![item(keychain)], vec![Some(fresh_file)]);
        assert_eq!(
            read_claude_code_credentials(&store, NOW)
                .unwrap()
                .access_token(),
            "A1"
        );

        let store = FakeStore::new(vec![Read::Unreadable], vec![None]);
        assert!(read_claude_code_credentials(&store, NOW).is_none());
    }

    #[test]
    fn usable_logins_require_known_future_expiry_and_unspent_tokens() {
        let clean = FakeStore::new(vec![], vec![]);
        let fresh = record_of(
            &oauth_login("A1", Some("R1"), FUTURE, Some("acct-A"), None),
            ClaudeCodeSource::CredentialsFile,
        );
        assert!(usable_claude_code_login(&fresh, &clean, NOW));

        let bearer_only = record_of(
            &oauth_login("A1", None, FUTURE, Some("acct-A"), None),
            ClaudeCodeSource::CredentialsFile,
        );
        assert!(usable_claude_code_login(&bearer_only, &clean, NOW));

        let expired = record_of(
            &oauth_login("A1", Some("R1"), 1, Some("acct-A"), None),
            ClaudeCodeSource::CredentialsFile,
        );
        assert!(!usable_claude_code_login(&expired, &clean, NOW));

        let unknown_expiry = record_of(
            &oauth_login("A1", Some("R1"), 0, Some("acct-A"), None),
            ClaudeCodeSource::CredentialsFile,
        );
        assert!(!usable_claude_code_login(&unknown_expiry, &clean, NOW));

        let whitespace_grant = record_of(
            &oauth_login("A1", Some(" "), FUTURE, Some("acct-A"), None),
            ClaudeCodeSource::CredentialsFile,
        );
        assert!(!usable_claude_code_login(&whitespace_grant, &clean, NOW));

        let spent = FakeStore::new(vec![], vec![]).with_spent(&["A1"]);
        assert!(!usable_claude_code_login(&fresh, &spent, NOW));

        let spent_grant = FakeStore::new(vec![], vec![]).with_spent(&["R1"]);
        assert!(!usable_claude_code_login(&fresh, &spent_grant, NOW));
    }

    #[test]
    fn refreshed_grant_normalizes_expiry_and_falls_back_to_the_spent_grant() {
        let store = FakeStore::new(vec![], vec![]);
        let ops = FakeOps::with_responses(vec![Ok(AnthropicTokenEndpointResponse::new(
            "A1", "", None,
        ))]);
        let grant = post_anthropic_refresh("R0", &store, &ops, NOW).unwrap();
        assert_eq!(grant.access_token(), "A1");
        assert_eq!(grant.refresh_token(), "R0");
        assert_eq!(grant.expires_at_ms(), NOW + 3_600_000);
        assert_eq!(ops.posted_tokens(), vec!["R0".to_owned()]);

        for corrupt in [-5.0, 1.0e12] {
            let ops = FakeOps::with_responses(vec![Ok(AnthropicTokenEndpointResponse::new(
                "A1",
                "R1",
                Some(corrupt),
            ))]);
            let grant = post_anthropic_refresh("R0", &store, &ops, NOW).unwrap();
            assert_eq!(grant.expires_at_ms(), NOW + 3_600_000);
        }

        let ops = FakeOps::with_responses(vec![Ok(AnthropicTokenEndpointResponse::new(
            "",
            "R1",
            Some(1800.0),
        ))]);
        assert!(matches!(
            post_anthropic_refresh("R0", &store, &ops, NOW),
            Err(AnthropicRefreshPostError::InvalidResponse)
        ));
        assert!(matches!(
            post_anthropic_refresh("", &store, &ops, NOW),
            Err(AnthropicRefreshPostError::MissingGrant)
        ));
    }

    #[test]
    fn refusal_surface_pins_the_oauth_recovery_flow() {
        let verdict = claude_code_refusal_verdict();
        assert_eq!(verdict.code, CLAUDE_CODE_REFRESH_BLOCKED_CODE);
        assert_eq!(verdict.code, "claude_code_refresh_blocked");
        assert_eq!(verdict.message, CLAUDE_CODE_RENEWAL_MESSAGE);
        assert_eq!(verdict.provider, "anthropic");
        assert_eq!(verdict.auth_kind, "oauth");
        assert!(!verdict.retryable);
        assert!(verdict.message.contains("Renew your login in Claude Code"));
    }

    #[test]
    fn debug_and_persisted_rows_never_expose_tokens_or_owners() {
        let owner = Some(ClaudeCodeOwner::new("acct-A", "team-A"));
        let record = ClaudeOauthRecord::new(
            "secret-access",
            Some("secret-refresh"),
            FUTURE,
            owner.clone(),
            ClaudeCodeSource::CredentialsFile,
        );
        let rendered = format!("{record:?}");
        assert!(!rendered.contains("secret-access"));
        assert!(!rendered.contains("secret-refresh"));

        let mut pool = ClaudeCodeCredentialPool::new();
        let entry = pool.seed_login(&record);
        let rendered = format!("{entry:?}");
        assert!(!rendered.contains("secret-access"));
        assert!(!rendered.contains("secret-refresh"));
        assert!(!rendered.contains("acct-A"));

        let serialized = entry.to_persisted_row().to_string();
        assert!(!serialized.contains("secret-access"));
        assert!(!serialized.contains("secret-refresh"));
        assert!(!serialized.contains("acct-A"));
        assert!(serialized.contains("claude_code"));
        assert!(serialized.contains("has_refresh_token"));

        let outcome = ClaudeCodeRefreshOutcome::Adopted(Zeroizing::new("secret-access".to_owned()));
        assert!(!format!("{outcome:?}").contains("secret-access"));

        let outcome = ClaudeCodeRefreshOutcome::Rotated(ClaudeCodeRotatedGrant::new(
            "secret-access",
            "secret-refresh",
            FUTURE,
        ));
        assert!(!format!("{outcome:?}").contains("secret"));

        let resolution = ClaudeCodeTokenResolution {
            token: Some(Zeroizing::new("secret-access".to_owned())),
            keychain_refused: false,
        };
        assert!(!format!("{resolution:?}").contains("secret-access"));

        let refusal = ClaudeCodeKeychainRefusal::TooLarge {
            account: "example".to_owned(),
            owner,
        };
        assert!(!format!("{refusal}").contains("secret"));
    }

    // ---- commit 1: recover the login after a Keychain size refusal -------

    /// The replacement login each rotation variant installs.
    fn oversize_rotation_login(rotation: &str) -> Value {
        let (access, grant, expires_at, account) = match rotation {
            "access_only" | "early_access" | "moved_to_file" | "split_file" => {
                ("A1", "R0", FUTURE, "acct-A")
            }
            "another_login" => ("A1", "R1", FUTURE, "acct-B"),
            "unknown_expiry" => ("A1", "R1", 0, "acct-A"),
            "no_grant" => ("A1", "", FUTURE, "acct-A"),
            _ => ("A1", "R1", FUTURE, "acct-A"),
        };
        let grant = if grant.is_empty() { None } else { Some(grant) };
        oauth_login(access, grant, expires_at, Some(account), None)
    }

    /// The scripted Keychain reads for one rotation variant.
    fn oversize_rotation_find(
        rotation: &str,
        pooled: bool,
        old_item: &Value,
        new_item: &Value,
        conflict_item: &Value,
    ) -> Vec<Read> {
        if pooled {
            // find reads in order: seed, locked sync, guard, renewal.
            match rotation {
                "early_access" => vec![
                    item(old_item.clone()),
                    item(old_item.clone()),
                    // The owner's renewal preceded the guard snapshot.
                    item(new_item.clone()),
                ],
                "keychain" | "access_only" | "another_login" | "unknown_owner" | "spent"
                | "unknown_expiry" => vec![
                    item(old_item.clone()),
                    item(old_item.clone()),
                    item(old_item.clone()),
                    item(new_item.clone()),
                ],
                "moved_to_file" => vec![
                    item(old_item.clone()),
                    item(old_item.clone()),
                    item(old_item.clone()),
                    Read::Missing,
                ],
                "conflict" => vec![
                    item(old_item.clone()),
                    item(old_item.clone()),
                    item(old_item.clone()),
                    item(conflict_item.clone()),
                ],
                "opt_out" => vec![
                    item(old_item.clone()),
                    item(old_item.clone()),
                    Read::DisableAdoption(old_item.clone()),
                ],
                _ => vec![item(old_item.clone()), item(old_item.clone())],
            }
        } else {
            // find reads: locked read, guard, renewal
            match rotation {
                "early_access" => vec![
                    item(old_item.clone()),
                    item(new_item.clone()),
                    item(new_item.clone()),
                ],
                "keychain" | "access_only" | "another_login" | "unknown_owner" | "spent"
                | "unknown_expiry" => vec![
                    item(old_item.clone()),
                    item(old_item.clone()),
                    item(new_item.clone()),
                ],
                "moved_to_file" => vec![
                    item(old_item.clone()),
                    item(old_item.clone()),
                    Read::Missing,
                ],
                "conflict" => vec![
                    item(old_item.clone()),
                    item(old_item.clone()),
                    item(conflict_item.clone()),
                ],
                "opt_out" => vec![
                    item(old_item.clone()),
                    Read::DisableAdoption(old_item.clone()),
                ],
                _ => vec![item(old_item.clone()), item(old_item.clone())],
            }
        }
    }

    /// The scripted credentials-file reads for one rotation variant.
    fn oversize_rotation_file(
        rotation: &str,
        pooled: bool,
        new: &Value,
        stale_file: &Value,
    ) -> Vec<Option<Value>> {
        if pooled {
            match rotation {
                "split_file" => vec![
                    Some(file_wrapper(stale_file)),
                    Some(file_wrapper(stale_file)),
                    Some(file_wrapper(new)),
                ],
                "file" | "no_grant" | "moved_to_file" | "conflict" => {
                    vec![None, None, Some(file_wrapper(new))]
                }
                _ => vec![None],
            }
        } else {
            match rotation {
                "split_file" => vec![Some(file_wrapper(stale_file)), Some(file_wrapper(new))],
                "file" | "no_grant" | "moved_to_file" | "conflict" => {
                    vec![None, Some(file_wrapper(new))]
                }
                _ => vec![None],
            }
        }
    }

    /// Runs one store through the pooled or direct refresh path.
    fn oversize_rotation_result(
        rotation: &str,
        pooled: bool,
        store: &FakeStore,
        ops: &FakeOps,
        old: &Value,
        stale_file: &Value,
        selected_access: &str,
    ) -> (Option<String>, bool) {
        let ctx = ClaudeCodePoolContext::new(store, ops, NOW);
        if pooled {
            let mut pool = ClaudeCodeCredentialPool::new();
            pool.seed_from_store(&ctx);
            assert!(pool.entry_id_for_api_key(selected_access).is_some());
            let selected = pool.try_refresh_matching(Some(selected_access), None, &ctx);
            if rotation == "no_grant" {
                let selected = selected.as_ref().unwrap();
                assert!(selected.refresh_token().is_none());
            }
            return (selected.map(|entry| entry.access_token().to_owned()), false);
        }
        let source = if rotation == "split_file" {
            stale_file
        } else {
            old
        };
        let initial = record_of(source, ClaudeCodeSource::MacosKeychain);
        let resolution = resolve_claude_code_token(Some(initial), store, ops, NOW);
        (
            resolution.token().map(str::to_owned),
            resolution.keychain_refused(),
        )
    }

    /// Runs one `rotation` variant through the pooled or direct refresh
    /// path, returning the resolved token and the refusal bit.
    fn rotation_during_oversize(rotation: &str, pooled: bool) -> (Option<String>, bool) {
        let (old, new) = if rotation == "unknown_owner" {
            (
                oauth_login("A0", Some("R0"), 1, None, None),
                oauth_login("A1", Some("R1"), FUTURE, None, None),
            )
        } else {
            (
                oauth_login("A0", Some("R0"), 1, Some("acct-A"), None),
                oversize_rotation_login(rotation),
            )
        };
        let old_item = oversized_item(&old);
        let new_item = oversized_item(&new);
        let conflict_item = oversized_item(&oauth_login("A0", Some("R0"), 1, Some("acct-B"), None));
        let stale_file = oauth_login("stale-file", Some("R0"), 2, Some("acct-A"), None);
        let selected_access = if rotation == "split_file" {
            "stale-file"
        } else {
            "A0"
        };

        let find = oversize_rotation_find(rotation, pooled, &old_item, &new_item, &conflict_item);
        let file = oversize_rotation_file(rotation, pooled, &new, &stale_file);
        let store = FakeStore::new(find, file);
        let store = if rotation == "spent" {
            store.with_spent(&["R1"])
        } else {
            store
        };
        let ops = FakeOps::empty();
        let (token, refused) = oversize_rotation_result(
            rotation,
            pooled,
            &store,
            &ops,
            &old,
            &stale_file,
            selected_access,
        );
        // The recovery never spends a grant or writes either store.
        assert_eq!(
            ops.posted_tokens().len(),
            0,
            "rotation {rotation} pooled={pooled}"
        );
        assert_eq!(ops.commits.get(), 0, "rotation {rotation} pooled={pooled}");
        (token, refused)
    }

    #[test]
    fn rotation_during_oversize_preflight_pooled() {
        for rotation in [
            "keychain",
            "file",
            "split_file",
            "access_only",
            "early_access",
            "another_login",
            "unknown_owner",
            "spent",
            "unknown_expiry",
            "opt_out",
            "no_grant",
            "moved_to_file",
            "conflict",
        ] {
            let (token, _) = rotation_during_oversize(rotation, true);
            let file_renewal = matches!(
                rotation,
                "file" | "split_file" | "no_grant" | "moved_to_file" | "conflict"
            );
            let success = (file_renewal && rotation != "conflict")
                || matches!(rotation, "keychain" | "access_only" | "early_access");
            assert_eq!(
                token.as_deref(),
                if success { Some("A1") } else { None },
                "pooled rotation {rotation}"
            );
        }
    }

    #[test]
    fn rotation_during_oversize_preflight_direct() {
        for rotation in [
            "keychain",
            "file",
            "split_file",
            "access_only",
            "early_access",
            "another_login",
            "unknown_owner",
            "spent",
            "unknown_expiry",
            "opt_out",
            "no_grant",
            "moved_to_file",
            "conflict",
        ] {
            let (token, refused) = rotation_during_oversize(rotation, false);
            let file_renewal = matches!(
                rotation,
                "file" | "split_file" | "no_grant" | "moved_to_file" | "conflict"
            );
            let success = (file_renewal && rotation != "conflict")
                || matches!(rotation, "keychain" | "access_only" | "early_access");
            assert_eq!(
                token.as_deref(),
                if success { Some("A1") } else { None },
                "direct rotation {rotation}"
            );
            // An unrecovered refusal is captured for the runtime surface.
            assert_eq!(refused, !success, "direct rotation {rotation}");
        }
    }

    #[test]
    fn oversize_preflight_does_not_follow_a_login_switch_under_lock() {
        let selected = record_of(
            &oauth_login("A0", Some("R0"), 1, None, None),
            ClaudeCodeSource::MacosKeychain,
        );
        let other = oversized_item(&oauth_login("B0", Some("R2"), 1, Some("acct-B"), None));
        let store = FakeStore::new(vec![item(other)], vec![None]);
        let ops = FakeOps::empty();
        let outcome = refresh_claude_code_token(&selected, &store, &ops, NOW);
        assert!(matches!(outcome, ClaudeCodeRefreshOutcome::LoginChanged));
        assert_eq!(ops.posted_tokens().len(), 0);
        assert_eq!(ops.commits.get(), 0);
    }

    // ---- commit 2: keep the failed bearer across the pool sync -----------

    #[test]
    fn oversize_preflight_after_locked_bearer_sync_keeps_the_rejected_key() {
        for source in ["keychain", "file"] {
            for with_hint in [true, false] {
                let old_expires_at = if source == "keychain" {
                    1
                } else {
                    NOW + 180_000
                };
                let old = oversized_item(&oauth_login(
                    "A0",
                    Some("R0"),
                    old_expires_at,
                    Some("acct-A"),
                    None,
                ));
                let fresh = oauth_login("A1", Some("R0"), FUTURE, Some("acct-A"), None);
                let (find, file) = if source == "keychain" {
                    // The owner renewed the item before the locked sync.
                    (
                        vec![item(old.clone()), item(oversized_item(&fresh))],
                        vec![None],
                    )
                } else {
                    // A0 still looks valid in the Keychain even though the
                    // provider rejected it; the renewal is in the file.
                    (
                        vec![item(old.clone())],
                        vec![None, Some(file_wrapper(&fresh)), Some(file_wrapper(&fresh))],
                    )
                };
                let store = FakeStore::new(find, file);
                let ops = FakeOps::empty();
                let ctx = ClaudeCodePoolContext::new(&store, &ops, NOW);
                let mut pool = ClaudeCodeCredentialPool::new();
                pool.seed_from_store(&ctx);
                let row_id = pool.entry_id_for_api_key("A0").unwrap();

                let hint = if with_hint { Some("A0") } else { None };
                let selected = pool
                    .try_refresh_matching(hint, Some(row_id.as_str()), &ctx)
                    .unwrap_or_else(|| {
                        panic!("source {source} with_hint {with_hint} lost the login")
                    });

                assert_eq!(ops.posted_tokens().len(), 0);
                assert_eq!(ops.commits.get(), 0);
                assert_eq!(selected.id(), row_id);
                // The renewal is adopted without ever retrying the rejected bearer.
                assert_eq!(selected.access_token(), "A1");
                assert_eq!(selected.refresh_token(), Some("R0"));
            }
        }
    }

    // ---- commit 3: bind the renewal to the selected login -----------------

    #[test]
    fn oversize_renewal_prefers_the_newest_owner_bearer() {
        for timing in ["before", "during", "unchanged"] {
            let old_item = oversized_item(&oauth_login(
                "A0",
                Some("R0"),
                NOW + 1_200_000,
                Some("acct-A"),
                None,
            ));
            let initial_file = file_wrapper(&oauth_login(
                "A1",
                Some("R0"),
                NOW + 1_800_000,
                Some("acct-A"),
                None,
            ));
            let fresh_file =
                file_wrapper(&oauth_login("A2", Some("R0"), FUTURE, Some("acct-A"), None));
            let file = match timing {
                "before" => vec![
                    Some(initial_file.clone()),
                    Some(fresh_file.clone()),
                    Some(fresh_file.clone()),
                ],
                "during" => vec![
                    Some(initial_file.clone()),
                    Some(initial_file.clone()),
                    Some(fresh_file.clone()),
                ],
                _ => vec![Some(initial_file.clone())],
            };
            let store = FakeStore::new(vec![item(old_item)], file);
            let ops = FakeOps::empty();
            let ctx = ClaudeCodePoolContext::new(&store, &ops, NOW);
            let mut pool = ClaudeCodeCredentialPool::new();
            pool.seed_from_store(&ctx);
            assert!(pool.entry_id_for_api_key("A1").is_some());

            let selected = pool.try_refresh_matching(Some("A1"), None, &ctx);
            assert_eq!(ops.posted_tokens().len(), 0);
            assert_eq!(ops.commits.get(), 0);
            match timing {
                "unchanged" => {
                    assert!(selected.is_none());
                    // A size refusal is never benched: the row stays usable.
                    assert_eq!(pool.entries()[0].status(), ClaudeCodeRowStatus::Ready);
                    assert_eq!(pool.entries()[0].access_token(), "A1");
                }
                _ => assert_eq!(selected.unwrap().access_token(), "A2"),
            }
        }
    }

    #[test]
    fn owner_at_selection_binds_renewal() {
        for path in ["direct", "reactive", "bound"] {
            for change in [
                "account",
                "null_org_account",
                "organization",
                "missing",
                "same",
            ] {
                let old = oauth_login("A0", Some("R0"), 1, Some("acct-A"), Some("org-A"));
                let old = if change == "null_org_account" {
                    with_null_organization(old)
                } else {
                    old
                };
                let fresh = match change {
                    "account" => {
                        oauth_login("A1", Some("R1"), FUTURE, Some("acct-B"), Some("org-A"))
                    }
                    "null_org_account" => with_null_organization(oauth_login(
                        "A1",
                        Some("R1"),
                        FUTURE,
                        Some("acct-B"),
                        None,
                    )),
                    "organization" => {
                        oauth_login("A1", Some("R1"), FUTURE, Some("acct-A"), Some("org-B"))
                    }
                    "missing" => oauth_login("A1", Some("R1"), FUTURE, None, Some("org-A")),
                    _ => oauth_login("A1", Some("R1"), FUTURE, Some("acct-A"), Some("org-A")),
                };
                // The login can change before the lock is acquired, not only
                // between preflight reads.
                let store = FakeStore::new(vec![item(oversized_item(&fresh))], vec![None]);
                let ops = FakeOps::empty();
                let ctx = ClaudeCodePoolContext::new(&store, &ops, NOW);
                let initial = record_of(&old, ClaudeCodeSource::MacosKeychain);
                let mut pool = ClaudeCodeCredentialPool::new();
                let _ = pool.seed_login(&initial);
                let row_id = pool.entry_id_for_api_key("A0").unwrap();

                let token = match path {
                    "direct" => match refresh_claude_code_token(&initial, &store, &ops, NOW) {
                        ClaudeCodeRefreshOutcome::Adopted(token) => Some(token.as_str().to_owned()),
                        _ => None,
                    },
                    "reactive" => pool
                        .try_refresh_matching(Some("A0"), Some(row_id.as_str()), &ctx)
                        .map(|entry| entry.access_token().to_owned()),
                    _ => pool
                        .refresh_bound_entry(&row_id, &ctx)
                        .map(|entry| entry.access_token().to_owned()),
                };
                assert_eq!(ops.posted_tokens().len(), 0);
                assert_eq!(ops.commits.get(), 0);
                assert_eq!(
                    token.as_deref(),
                    if change == "same" { Some("A1") } else { None },
                    "path {path} change {change}"
                );
                if change != "same" {
                    assert_eq!(pool.entry_id_for_api_key("A0"), Some(row_id));
                }
                // The runtime binding never reaches the persisted row.
                let rows = pool.export_persisted_rows();
                let serialized = rows
                    .iter()
                    .map(std::string::ToString::to_string)
                    .collect::<String>();
                assert!(!serialized.contains("acct-A"), "path {path}");
                assert!(!serialized.contains("org-A"), "path {path}");
            }
        }
    }

    /// A current bearer the store already recorded as spent by an uncommitted
    /// rotation is never re-adopted: the spent-rotation verdict is
    /// authoritative, so the refresh continues to the grant path instead of
    /// serving a dead bearer.
    #[test]
    fn refresh_never_adopts_a_consumed_uncommitted_rotation_token() {
        let old = oauth_login("A0", Some("R0"), 1, Some("acct-A"), None);
        let fresh = oauth_login("A1", Some("R1"), FUTURE, Some("acct-A"), None);
        let selected = record_of(&old, ClaudeCodeSource::MacosKeychain);

        // Control: an unspent sibling rotation is adopted under the lock.
        let store = FakeStore::new(vec![item(plain_item(&fresh))], vec![None]);
        let ops = FakeOps::empty();
        match refresh_claude_code_token(&selected, &store, &ops, NOW) {
            ClaudeCodeRefreshOutcome::Adopted(token) => assert_eq!(token.as_str(), "A1"),
            other => panic!("expected an adopted rotation, got {other:?}"),
        }
        assert_eq!(ops.posted_tokens(), Vec::<String>::new());

        // A current token marked spent by an uncommitted rotation is refused:
        // no adoption, and its equally spent refresh grant never replays.
        let spent =
            FakeStore::new(vec![item(plain_item(&fresh))], vec![None]).with_spent(&["A1", "R1"]);
        let ops = FakeOps::empty();
        match refresh_claude_code_token(&selected, &spent, &ops, NOW) {
            ClaudeCodeRefreshOutcome::Failed { terminal: false } => {}
            other => panic!("expected a failed refresh, got {other:?}"),
        }
        assert_eq!(ops.posted_tokens(), Vec::<String>::new());
        assert_eq!(ops.commits.get(), 0);
    }

    #[test]
    fn rejected_grant_does_not_quarantine_its_replacement() {
        for replacement in [
            "fresh",
            "expired",
            "different_owner",
            "same_bearer",
            "unknown",
            "no_expiry",
        ] {
            let (old, new) = if replacement == "unknown" {
                (
                    oauth_login("A0", Some("R0"), 1, None, None),
                    oauth_login("A1", Some("R1"), FUTURE, None, None),
                )
            } else if replacement == "no_expiry" {
                (
                    oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None),
                    oauth_login("A1", Some("R1"), 0, Some("acct-A"), None),
                )
            } else {
                let new = match replacement {
                    "expired" => oauth_login("A1", Some("R1"), 1, Some("acct-A"), None),
                    "different_owner" => {
                        oauth_login("A1", Some("R1"), FUTURE, Some("acct-B"), None)
                    }
                    "same_bearer" => oauth_login("A0", Some("R1"), FUTURE, Some("acct-A"), None),
                    _ => oauth_login("A1", Some("R1"), FUTURE, Some("acct-A"), None),
                };
                (oauth_login("A0", Some("R0"), 1, Some("acct-A"), None), new)
            };
            // The owner rotates the oversized item between the sync read and
            // the preflight.
            let store = FakeStore::new(
                vec![
                    item(oversized_item(&old)),
                    item(oversized_item(&old)),
                    item(oversized_item(&new)),
                ],
                vec![None],
            );
            let ops = FakeOps::always_error(AnthropicOAuthError::new(
                400,
                "invalid_grant",
                "old grant already spent",
            ));
            let ctx = ClaudeCodePoolContext::new(&store, &ops, NOW);
            let mut pool = ClaudeCodeCredentialPool::new();
            pool.seed_from_store(&ctx);
            assert!(pool.entry_id_for_api_key("A0").is_some());

            let selected = pool.try_refresh_matching(Some("A0"), None, &ctx);
            // Only the old grant was ever POSTed.
            assert_eq!(ops.posted_tokens(), vec!["R0".to_owned()]);
            assert_eq!(ops.commits.get(), 0);
            // Neither the terminal failure nor a local refusal benched the row.
            let rows = pool.entries();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].status(), ClaudeCodeRowStatus::Ready);
            if replacement == "fresh" {
                let selected = selected.unwrap();
                assert_eq!(selected.access_token(), "A1");
                assert_eq!(selected.refresh_token(), Some("R1"));
            } else {
                assert!(selected.is_none(), "replacement {replacement}");
            }
        }
    }

    #[test]
    fn rotating_only_the_grant_does_not_replay_a_failed_bearer() {
        let store = FakeStore::new(
            vec![
                item(oversized_item(&oauth_login(
                    "A0",
                    Some("R0"),
                    FUTURE,
                    Some("acct-A"),
                    None,
                ))),
                item(oversized_item(&oauth_login(
                    "A0",
                    Some("R1"),
                    FUTURE,
                    Some("acct-A"),
                    None,
                ))),
            ],
            vec![None],
        );
        let ops = FakeOps::empty();
        let ctx = ClaudeCodePoolContext::new(&store, &ops, NOW);
        let mut pool = ClaudeCodeCredentialPool::new();
        pool.seed_from_store(&ctx);
        assert!(pool.entry_id_for_api_key("A0").is_some());

        assert!(pool.try_refresh_matching(Some("A0"), None, &ctx).is_none());
        assert_eq!(ops.posted_tokens().len(), 0);
        assert_eq!(ops.commits.get(), 0);
        // The rejected bearer stays the row's: a different grant alone cannot
        // repair it.
        assert_eq!(pool.entries()[0].access_token(), "A0");
        assert_eq!(pool.entries()[0].status(), ClaudeCodeRowStatus::Ready);
    }

    // ---- commit 4: recover a re-login without rebinding old requests -----

    /// Seeds a pool whose row was marked dead by a terminally rejected
    /// grant, with the live Keychain item still holding that dead login.
    fn dead_claude_login(known: bool) -> (FakeStore, FakeOps, ClaudeCodeCredentialPool, String) {
        let account = if known { Some("acct-A") } else { None };
        let dead_login = oauth_login("A0", Some("R0"), 1, account, Some("team-A"));
        // The item is small, so the guard passes and the POST is rejected.
        let store = FakeStore::new(
            vec![item(plain_item(&dead_login)), item(plain_item(&dead_login))],
            vec![None],
        );
        let ops = FakeOps::always_error(AnthropicOAuthError::new(
            400,
            "invalid_grant",
            "old grant rejected",
        ));
        let ctx = ClaudeCodePoolContext::new(&store, &ops, NOW);
        let mut pool = ClaudeCodeCredentialPool::new();
        pool.seed_from_store(&ctx);
        let ident = pool.entry_id_for_api_key("A0").unwrap();
        assert!(
            pool.try_refresh_matching(Some("A0"), Some(ident.as_str()), &ctx)
                .is_none()
        );
        assert_eq!(pool.entries()[0].status(), ClaudeCodeRowStatus::Dead);
        (store, ops, pool, ident)
    }

    #[test]
    fn same_owner_bearer_cannot_inherit_a_dead_grant() {
        for replacement in ["fresh", "expired", "spent"] {
            let (store, ops, mut pool, ident) = dead_claude_login(true);
            // The owner removed the dead grant and re-issued just the bearer.
            let mut revived = oauth_login("A1", None, FUTURE, Some("acct-A"), Some("team-A"));
            if replacement == "expired" {
                revived = oauth_login("A1", None, 1, Some("acct-A"), Some("team-A"));
            }
            if let Some(step) = store.find.borrow_mut().front_mut() {
                *step = item(plain_item(&revived));
            }
            if replacement == "spent" {
                store.spent.borrow_mut().insert("A1".to_owned());
            }

            let selected = pool.select(&ClaudeCodePoolContext::new(&store, &ops, NOW));
            assert_eq!(ops.posted_tokens(), vec!["R0".to_owned()]);
            assert_eq!(ops.commits.get(), 0);
            if replacement == "fresh" {
                let selected = selected.unwrap();
                assert_eq!(selected.access_token(), "A1");
                assert_eq!(selected.id(), ident);
                assert_eq!(selected.refresh_token(), None);
                assert_eq!(
                    selected.claude_owner(),
                    Some(&ClaudeCodeOwner::new("acct-A", "team-A"))
                );
            } else {
                assert!(selected.is_none());
                assert_eq!(pool.entries()[0].status(), ClaudeCodeRowStatus::Dead);
            }
        }
    }

    #[test]
    fn only_new_selection_can_replace_a_dead_claude_login() {
        for login in [
            "account",
            "organization",
            "metadata",
            "bearer_only",
            "expired",
            "unknown",
            "same_bearer",
            "spent",
        ] {
            let (store, ops, mut pool, ident) = dead_claude_login(login != "metadata");
            let mut new = oauth_login("A1", Some("R1"), FUTURE, Some("acct-B"), Some("team-A"));
            match login {
                "organization" => {
                    new = oauth_login("A1", Some("R1"), FUTURE, Some("acct-A"), Some("team-B"));
                }
                "expired" => {
                    new = oauth_login("A1", Some("R1"), 1, Some("acct-B"), Some("team-A"));
                }
                "unknown" => {
                    new = with_null_account(new);
                }
                "same_bearer" => {
                    new = oauth_login("A0", Some("R1"), FUTURE, Some("acct-B"), Some("team-A"));
                }
                _ => {}
            }
            if login == "bearer_only" {
                new = oauth_login("A1", None, FUTURE, Some("acct-B"), Some("team-A"));
            }
            if login == "spent" {
                store.spent.borrow_mut().insert("R1".to_owned());
            }
            if let Some(step) = store.find.borrow_mut().front_mut() {
                *step = item(plain_item(&new));
            }

            // A bound lookup never follows the new login.
            assert!(
                pool.try_refresh_matching(Some("A0"), Some(ident.as_str()), &ctx_of(&store, &ops))
                    .is_none()
            );
            assert!(
                pool.refresh_bound_entry(&ident, &ctx_of(&store, &ops))
                    .is_none()
            );
            // Neither does a reclaim.
            assert!(pool.reclaim(&ident, &ctx_of(&store, &ops)).is_none());

            let selected = pool.select(&ctx_of(&store, &ops));
            assert_eq!(ops.posted_tokens(), vec!["R0".to_owned()]);
            assert_eq!(ops.commits.get(), 0);
            if matches!(login, "expired" | "unknown" | "same_bearer" | "spent") {
                assert!(selected.is_none(), "login {login}");
                assert_eq!(pool.entry_id_for_api_key("A0"), Some(ident));
            } else {
                let expected_owner = claude_owner(&new);
                let selected = selected.unwrap();
                assert_eq!(selected.access_token(), "A1");
                assert_ne!(selected.id(), ident);
                assert_eq!(selected.claude_owner(), expected_owner.as_ref());
                assert_eq!(
                    selected.refresh_token(),
                    if login == "bearer_only" {
                        None
                    } else {
                        Some("R1")
                    }
                );
                // The retired row never comes back, and old ids never follow
                // the new account.
                assert!(
                    pool.refresh_bound_entry(&ident, &ctx_of(&store, &ops))
                        .is_none()
                );
                assert!(
                    pool.try_refresh_matching(
                        Some("A0"),
                        Some(ident.as_str()),
                        &ctx_of(&store, &ops)
                    )
                    .is_none()
                );
                assert!(
                    pool.try_refresh_matching(None, Some(ident.as_str()), &ctx_of(&store, &ops))
                        .is_none()
                );
                // A reload keeps exactly the replacement row and its id.
                let persisted = pool.export_persisted_rows();
                let mut reloaded = ClaudeCodeCredentialPool::new();
                for row in &persisted {
                    reloaded.import_persisted_row(row);
                }
                reloaded.hydrate_from_store(&ctx_of(&store, &ops));
                let again = reloaded.select(&ctx_of(&store, &ops));
                assert_eq!(reloaded.entries().len(), 1);
                assert_eq!(again.unwrap().id(), selected.id());
                assert_eq!(reloaded.entries()[0].access_token(), "A1");
            }
        }
    }

    #[test]
    fn direct_renewal_after_two_grant_changes() {
        for renewal in ["same", "account", "organization", "original"] {
            let initial_login = oauth_login("A0", Some("R0"), 1, Some("acct-A"), Some("team-A"));
            let intermediate_item = oversized_item(&oauth_login(
                "A1",
                Some("R1"),
                1,
                Some("acct-A"),
                Some("team-A"),
            ));
            let mut final_login =
                oauth_login("A2", Some("R2"), FUTURE, Some("acct-A"), Some("team-A"));
            match renewal {
                "account" => {
                    final_login =
                        oauth_login("A2", Some("R2"), FUTURE, Some("acct-B"), Some("team-A"));
                }
                "organization" => {
                    final_login =
                        oauth_login("A2", Some("R2"), FUTURE, Some("acct-A"), Some("team-B"));
                }
                "original" => {
                    final_login =
                        oauth_login("A0", Some("R2"), FUTURE, Some("acct-A"), Some("team-A"));
                }
                _ => {}
            }
            // The locked read sees the intermediate pair; the preflight
            // races the final renewal.
            let store = FakeStore::new(
                vec![
                    item(intermediate_item.clone()),
                    item(intermediate_item),
                    item(oversized_item(&final_login)),
                ],
                vec![None],
            );
            let ops = FakeOps::empty();
            let selected = record_of(&initial_login, ClaudeCodeSource::MacosKeychain);
            let resolution = resolve_claude_code_token(Some(selected), &store, &ops, NOW);
            assert_eq!(
                resolution.token(),
                if renewal == "same" { Some("A2") } else { None },
                "renewal {renewal}"
            );
            assert_eq!(resolution.keychain_refused(), renewal != "same");
            assert_eq!(ops.posted_tokens().len(), 0);
            assert_eq!(ops.commits.get(), 0);
        }
    }

    /// A context bound to `NOW` for stores driven outside a helper.
    fn ctx_of<'a>(store: &'a FakeStore, ops: &'a FakeOps) -> ClaudeCodePoolContext<'a> {
        ClaudeCodePoolContext::new(store, ops, NOW)
    }

    // ---- rotation commit and fail-closed paths ---------------------------

    #[test]
    fn resolver_returns_the_rotated_token_after_a_committed_refresh() {
        let login = plain_item(&oauth_login("A0", Some("R0"), 1, Some("acct-A"), None));
        let store = FakeStore::new(vec![item(login)], vec![None]);
        let ops = FakeOps::with_responses(vec![Ok(AnthropicTokenEndpointResponse::new(
            "A1",
            "R1",
            Some(1800.0),
        ))]);
        let selected = record_of(
            &oauth_login("A0", Some("R0"), 1, Some("acct-A"), None),
            ClaudeCodeSource::MacosKeychain,
        );
        let resolution = resolve_claude_code_token(Some(selected), &store, &ops, NOW);
        assert_eq!(resolution.token(), Some("A1"));
        assert!(!resolution.keychain_refused());
        assert_eq!(ops.posted_tokens(), vec!["R0".to_owned()]);
        assert_eq!(ops.commits.get(), 1);
    }

    #[test]
    fn uncommitted_rotation_marks_the_spent_pair_and_fails_closed() {
        let login = plain_item(&oauth_login("A0", Some("R0"), 1, Some("acct-A"), None));
        let store = FakeStore::new(vec![item(login)], vec![None]);
        let ops = FakeOps::failing_commit(AnthropicTokenEndpointResponse::new(
            "A1",
            "R1",
            Some(1800.0),
        ));
        let selected = record_of(
            &oauth_login("A0", Some("R0"), 1, Some("acct-A"), None),
            ClaudeCodeSource::MacosKeychain,
        );
        let resolution = resolve_claude_code_token(Some(selected), &store, &ops, NOW);
        assert_eq!(resolution.token(), None);
        assert!(!resolution.keychain_refused());
        assert_eq!(ops.posted_tokens(), vec!["R0".to_owned()]);
        assert_eq!(ops.commits.get(), 1);
        let marked = store.marked_spent();
        assert!(marked.contains(&"R0".to_owned()));
        assert!(marked.contains(&"A0".to_owned()));
    }

    #[test]
    fn spent_rotation_quarantines_the_row_without_posting() {
        let store = FakeStore::new(vec![], vec![None]).with_spent(&["R0"]);
        let ops = FakeOps::empty();
        let ctx = ClaudeCodePoolContext::new(&store, &ops, NOW);
        let mut pool = ClaudeCodeCredentialPool::new();
        let _ = pool.seed_login(&record_of(
            &oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None),
            ClaudeCodeSource::MacosKeychain,
        ));
        assert!(pool.entry_id_for_api_key("A0").is_some());

        assert!(pool.try_refresh_matching(Some("A0"), None, &ctx).is_none());
        assert_eq!(ops.posted_tokens().len(), 0);
        assert_eq!(ops.commits.get(), 0);
        assert_eq!(
            pool.entries()[0].status(),
            ClaudeCodeRowStatus::Exhausted {
                until_epoch_ms: NOW + SOLE_CREDENTIAL_TTL_MS,
            }
        );
        let marked = store.marked_spent();
        assert!(marked.contains(&"A0".to_owned()));
        assert!(marked.contains(&"R0".to_owned()));
    }

    #[test]
    fn unreadable_item_failure_is_not_a_size_refusal_and_benches_the_row() {
        let file = file_wrapper(&oauth_login("A0", Some("R0"), 1, Some("acct-A"), None));
        let store = FakeStore::new(vec![Read::Unreadable], vec![Some(file)]);
        let ops = FakeOps::empty();
        let ctx = ClaudeCodePoolContext::new(&store, &ops, NOW);
        let mut pool = ClaudeCodeCredentialPool::new();
        let _ = pool.seed_login(&record_of(
            &oauth_login("A0", Some("R0"), 1, Some("acct-A"), None),
            ClaudeCodeSource::CredentialsFile,
        ));

        assert!(pool.try_refresh_matching(Some("A0"), None, &ctx).is_none());
        // No POST took place: the guard refused before spending the grant.
        assert_eq!(ops.posted_tokens().len(), 0);
        assert_eq!(ops.commits.get(), 0);
        // Unlike a size refusal, an unreadable item is an ordinary failure:
        // the row is benched, not silently skipped.
        assert_eq!(
            pool.entries()[0].status(),
            ClaudeCodeRowStatus::Exhausted {
                until_epoch_ms: NOW + SOLE_CREDENTIAL_TTL_MS,
            }
        );
    }

    #[test]
    fn pooled_refresh_commits_the_rotation_and_selects_it() {
        let login = plain_item(&oauth_login("A0", Some("R0"), 1, Some("acct-A"), None));
        let store = FakeStore::new(vec![item(login)], vec![None]);
        let ops = FakeOps::with_responses(vec![Ok(AnthropicTokenEndpointResponse::new(
            "A1",
            "R1",
            Some(3600.0),
        ))]);
        let ctx = ClaudeCodePoolContext::new(&store, &ops, NOW);
        let mut pool = ClaudeCodeCredentialPool::new();
        pool.seed_from_store(&ctx);
        assert!(pool.entry_id_for_api_key("A0").is_some());

        // The row is due for refresh, so selection renews it first.
        let picked = pool.select(&ctx).unwrap();
        assert_eq!(ops.posted_tokens(), vec!["R0".to_owned()]);
        assert_eq!(ops.commits.get(), 1);
        assert_eq!(picked.access_token(), "A1");
        assert_eq!(picked.refresh_token(), Some("R1"));
        assert_eq!(picked.expires_at_ms(), NOW + 3_600_000);
        assert_eq!(picked.status(), ClaudeCodeRowStatus::Ready);
        assert_eq!(pool.entries()[0].access_token(), "A1");
    }

    #[test]
    fn non_terminal_refresh_failure_benches_then_recovers_after_the_window() {
        let login = plain_item(&oauth_login("A0", Some("R0"), 1, Some("acct-A"), None));
        let store = FakeStore::new(vec![item(login)], vec![None]);
        let ops = FakeOps::with_responses(vec![
            Err(AnthropicOAuthError::new(
                500,
                "server_error",
                "upstream unavailable",
            )),
            Ok(AnthropicTokenEndpointResponse::new(
                "A1",
                "R1",
                Some(3600.0),
            )),
        ]);
        let ctx = ClaudeCodePoolContext::new(&store, &ops, NOW);
        let mut pool = ClaudeCodeCredentialPool::new();
        pool.seed_from_store(&ctx);

        assert!(pool.select(&ctx).is_none());
        assert_eq!(ops.posted_tokens(), vec!["R0".to_owned()]);
        assert_eq!(
            pool.entries()[0].status(),
            ClaudeCodeRowStatus::Exhausted {
                until_epoch_ms: NOW + SOLE_CREDENTIAL_TTL_MS,
            }
        );

        // The sole-credential bench lifts and the retry rotates the grant.
        let later = ClaudeCodePoolContext::new(&store, &ops, NOW + SOLE_CREDENTIAL_TTL_MS + 1);
        let picked = pool.select(&later).unwrap();
        assert_eq!(ops.posted_tokens(), vec!["R0".to_owned(), "R0".to_owned()]);
        assert_eq!(picked.access_token(), "A1");
        assert_eq!(picked.status(), ClaudeCodeRowStatus::Ready);
    }

    #[test]
    fn access_only_rows_never_post_and_bound_refresh_keeps_them() {
        let login = plain_item(&oauth_login("A1", None, FUTURE, Some("acct-A"), None));
        let store = FakeStore::new(vec![item(login)], vec![None]);
        let ops = FakeOps::empty();
        let ctx = ClaudeCodePoolContext::new(&store, &ops, NOW);
        let mut pool = ClaudeCodeCredentialPool::new();
        pool.seed_from_store(&ctx);
        let ident = pool.entry_id_for_api_key("A1").unwrap();

        let bound = pool.refresh_bound_entry(&ident, &ctx).unwrap();
        assert_eq!(bound.access_token(), "A1");
        assert!(bound.refresh_token().is_none());
        assert_eq!(ops.posted_tokens().len(), 0);
        assert_eq!(ops.commits.get(), 0);
    }

    #[test]
    fn an_empty_credential_id_lookup_never_reselects() {
        let (store, ops, _pool, _ident) = dead_claude_login(true);
        let ctx = ctx_of(&store, &ops);
        // A credential id with no row and no hint never reselects: a new
        // Claude Code login may have retired the requested row.
        let mut fresh = ClaudeCodeCredentialPool::new();
        assert!(
            fresh
                .try_refresh_matching(None, Some("gone-row"), &ctx)
                .is_none()
        );
        // The dead-login setup POSTed once; the retired-row lookup never did.
        assert_eq!(ops.posted_tokens(), vec!["R0".to_owned()]);
    }

    // ---- production reload wiring ----------------------------------------

    /// Thread-safe adapter so the production reload future stays `Send`.
    struct SyncFakeStore(Mutex<FakeStore>);

    impl SyncFakeStore {
        fn new(find: Vec<Read>, file: Vec<Option<Value>>) -> Self {
            Self(Mutex::new(FakeStore::new(find, file)))
        }

        fn marked_spent(&self) -> Vec<String> {
            let Ok(store) = self.0.lock() else {
                return Vec::new();
            };
            store.marked_spent()
        }
    }

    impl ClaudeCodeCredentialStore for SyncFakeStore {
        fn find_keychain_item(&self) -> Result<Option<KeychainItem>, KeychainUnreadable> {
            let Ok(store) = self.0.lock() else {
                return Err(KeychainUnreadable::new("fake store lock poisoned"));
            };
            store.find_keychain_item()
        }

        fn file_record(&self) -> Option<ClaudeOauthRecord> {
            let Ok(store) = self.0.lock() else {
                return None;
            };
            store.file_record()
        }

        fn is_rotation_consumed_uncommitted(&self, secret: &str) -> bool {
            let Ok(store) = self.0.lock() else {
                return false;
            };
            store.is_rotation_consumed_uncommitted(secret)
        }

        fn adoption_enabled(&self) -> bool {
            let Ok(store) = self.0.lock() else {
                return false;
            };
            store.adoption_enabled()
        }

        fn source_suppressed(&self) -> bool {
            let Ok(store) = self.0.lock() else {
                return false;
            };
            store.source_suppressed()
        }

        fn write_back_enabled(&self) -> bool {
            let Ok(store) = self.0.lock() else {
                return false;
            };
            store.write_back_enabled()
        }

        fn mark_rotation_consumed(&self, secrets: &[&str]) {
            let Ok(store) = self.0.lock() else {
                return;
            };
            store.mark_rotation_consumed(secrets);
        }
    }

    /// Thread-safe adapter around the scripted refresh operations.
    struct SyncFakeOps(Mutex<FakeOps>);

    impl SyncFakeOps {
        fn new(ops: FakeOps) -> Self {
            Self(Mutex::new(ops))
        }

        fn posted_tokens(&self) -> Vec<String> {
            let Ok(ops) = self.0.lock() else {
                return Vec::new();
            };
            ops.posted_tokens()
        }

        fn commits(&self) -> usize {
            let Ok(ops) = self.0.lock() else {
                return 0;
            };
            ops.commits.get()
        }

        fn lock_events(&self) -> Vec<&'static str> {
            let Ok(ops) = self.0.lock() else {
                return Vec::new();
            };
            ops.lock_events()
        }

        fn locks(&self) -> usize {
            let Ok(ops) = self.0.lock() else {
                return 0;
            };
            ops.locks.get()
        }
    }

    impl ClaudeCodeRefreshOps for SyncFakeOps {
        fn post_refresh(
            &self,
            refresh_token: &str,
        ) -> Result<AnthropicTokenEndpointResponse, AnthropicOAuthError> {
            let Ok(ops) = self.0.lock() else {
                return Err(AnthropicOAuthError::new(
                    0,
                    "lock_failed",
                    "fake ops lock poisoned",
                ));
            };
            ops.post_refresh(refresh_token)
        }

        fn commit_rotation(
            &self,
            grant: &ClaudeCodeRotatedGrant,
            expected_refresh_token: &str,
            expected_owner: Option<&ClaudeCodeOwner>,
        ) -> Result<(), ClaudeCodeCommitError> {
            let Ok(ops) = self.0.lock() else {
                return Err(ClaudeCodeCommitError::new("fake ops lock poisoned"));
            };
            ops.commit_rotation(grant, expected_refresh_token, expected_owner)
        }

        fn acquire_refresh_lock(
            &self,
        ) -> Result<Option<Box<dyn Send + Sync>>, AnthropicOAuthError> {
            let Ok(ops) = self.0.lock() else {
                return Err(AnthropicOAuthError::new(
                    0,
                    "lock_failed",
                    "fake ops lock poisoned",
                ));
            };
            ops.acquire_refresh_lock()
        }
    }

    #[tokio::test]
    async fn production_credential_reload_refreshes_through_claude_code_auth() {
        let login = oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None);
        let store = Arc::new(SyncFakeStore::new(
            vec![item(plain_item(&login))],
            vec![None],
        ));
        let ops = Arc::new(SyncFakeOps::new(FakeOps::with_responses(vec![Ok(
            AnthropicTokenEndpointResponse::new("A1", "R1", Some(3600.0)),
        )])));
        let auth = Arc::new(ClaudeCodeAuth::with_clock(
            Arc::clone(&store),
            Arc::clone(&ops),
            || NOW,
        ));
        let initial = auth.adopt_login().expect("live login");
        assert_eq!(initial.access_token(), "A0");
        let reload = ClaudeCodeCredentialReload::new(auth);

        let fresh = reload.reload().await.unwrap().expect("refreshed bearer");

        assert_eq!(fresh.as_str(), "A1");
        assert_eq!(ops.posted_tokens(), vec!["R0".to_owned()]);
        assert_eq!(ops.commits(), 1);
        assert_eq!(store.marked_spent(), Vec::<String>::new());
    }

    // ---- F1: the official-origin gate ------------------------------------

    #[test]
    fn official_anthropic_origin_is_exact() {
        for allowed in [
            "https://api.anthropic.com",
            "https://api.anthropic.com/v1",
            "https://api.anthropic.com:443/v1",
            "  https://api.anthropic.com/v1  ",
            "https://API.anthropic.com/v1",
        ] {
            assert!(is_official_anthropic_origin(allowed), "{allowed}");
        }
        for refused in [
            "http://api.anthropic.com/v1",
            "https://api.anthropic.com:8443/v1",
            "https://api.anthropic.com.evil.invalid/v1",
            "https://api.anthropic.com@evil.invalid/v1",
            "https://platform.claude.com/v1",
            "https://api.anthropic.com/v1?x=1",
            "",
            "api.anthropic.com",
        ] {
            assert!(!is_official_anthropic_origin(refused), "{refused}");
        }
    }

    // ---- F2: adoption policy ---------------------------------------------

    #[test]
    fn adoption_policy_reads_the_config_key_and_the_environment_override() {
        assert_eq!(
            declared_adopt_external_logins("auth:\n  adopt_external_logins: false\n"),
            Some(false)
        );
        assert_eq!(
            declared_adopt_external_logins(
                "auth:\n  adopt_external_logins: true\n  codex_login_flow: device_code\n"
            ),
            Some(true)
        );
        // A look-alike key outside the `auth` block never applies.
        assert_eq!(
            declared_adopt_external_logins("agent:\n  adopt_external_logins: false\n"),
            None
        );
        // Comments and malformed values keep the default.
        assert_eq!(
            declared_adopt_external_logins(
                "auth:\n  # adopt_external_logins: false\n  adopt_external_logins: maybe\n"
            ),
            None
        );
        // A nested mapping is not the `auth` child itself.
        assert_eq!(
            declared_adopt_external_logins("auth:\n  adopt_external_logins:\n    nested: false\n"),
            None
        );
        // The block ends at the next top-level section.
        assert_eq!(
            declared_adopt_external_logins(
                "auth:\n  codex_login_flow: browser\nupdates:\n  adopt_external_logins: false\n"
            ),
            None
        );

        let config_disabled = ClaudeCodeAdoptionPolicy::from_config_text(
            "auth:\n  adopt_external_logins: no\n",
            None,
        );
        assert!(!config_disabled.adoption_enabled());
        assert!(!config_disabled.write_back_enabled());

        // The environment override applies only when the config is silent.
        let env_disabled = ClaudeCodeAdoptionPolicy::from_config_text("", Some("0"));
        assert!(!env_disabled.adoption_enabled());
        let config_wins = ClaudeCodeAdoptionPolicy::from_config_text(
            "auth:\n  adopt_external_logins: true\n",
            Some("false"),
        );
        assert!(config_wins.adoption_enabled());
        assert!(ClaudeCodeAdoptionPolicy::from_config_text("", None).adoption_enabled());

        let suppressed = ClaudeCodeAdoptionPolicy::new().with_source_suppressed(true);
        assert!(suppressed.adoption_enabled());
        assert!(suppressed.source_suppressed());
        assert!(!suppressed.write_back_enabled());

        let no_write_back = ClaudeCodeAdoptionPolicy::new().with_write_back(false);
        assert!(no_write_back.adoption_enabled());
        assert!(!no_write_back.write_back_enabled());

        // Disabling adoption also disables write-back.
        assert!(
            !ClaudeCodeAdoptionPolicy::new()
                .with_adoption(false)
                .write_back_enabled()
        );
    }

    /// F2: only a top-level `auth:` section applies, and an inline YAML
    /// comment never hides a declared key: without comment stripping,
    /// `adopt_external_logins: false # keep disabled` would fail open to the
    /// upstream default (adoption enabled, write-back enabled).
    #[test]
    fn adopt_key_requires_a_top_level_auth_section_and_strips_inline_comments() {
        // An inline comment on the section header or the value never hides
        // the declared key.
        assert_eq!(
            declared_adopt_external_logins(
                "auth: # login borrowing\n  adopt_external_logins: false # keep disabled\n"
            ),
            Some(false)
        );
        assert_eq!(
            declared_adopt_external_logins(
                "auth:\n  adopt_external_logins: false # keep disabled\n"
            ),
            Some(false)
        );
        assert_eq!(
            declared_adopt_external_logins("auth:\n  adopt_external_logins: true # re-enable\n"),
            Some(true)
        );
        // A `#` inside quotes is part of the value, not a comment.
        assert_eq!(
            declared_adopt_external_logins("auth:\n  adopt_external_logins: \"false\" # off\n"),
            Some(false)
        );
        // A `#` glued to the value is part of it, so the value stays unknown.
        assert_eq!(
            declared_adopt_external_logins("auth:\n  adopt_external_logins: false#keep\n"),
            None
        );

        // A nested `auth:` mapping belongs to another section and never
        // applies, whether or not it carries an inline comment.
        assert_eq!(
            declared_adopt_external_logins("mcp:\n  auth:\n    adopt_external_logins: false\n"),
            None
        );
        assert_eq!(
            declared_adopt_external_logins(
                "gateway:\n  auth: # nested\n    adopt_external_logins: false\n"
            ),
            None
        );
        // A deeper `auth:` inside the top-level block stays a nested mapping
        // of another child, not a second `auth` block.
        assert_eq!(
            declared_adopt_external_logins(
                "auth:\n  mcp:\n    auth:\n      adopt_external_logins: false\n"
            ),
            None
        );
        // The comment stripping is proven load-bearing: without it the
        // disabled key would be missed and the policy would fail open.
        let disabled = ClaudeCodeAdoptionPolicy::from_config_text(
            "auth:\n  adopt_external_logins: false # keep disabled\n",
            None,
        );
        assert!(!disabled.adoption_enabled());
        assert!(!disabled.write_back_enabled());
    }

    /// The configuration read refuses symlinks and non-regular files, and
    /// never reads past the byte cap: a swapped or oversized file reads as
    /// absent so the environment override and the upstream default decide.
    #[test]
    fn config_reads_refuse_symlinks_and_bound_the_read() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let config = directory.path().join("config.yaml");

        std::fs::write(&config, "auth:\n  adopt_external_logins: false\n")
            .expect("regular config write");
        assert_eq!(
            read_config_text(&config).as_deref(),
            Some("auth:\n  adopt_external_logins: false\n")
        );

        // A symlink to the same regular file is refused.
        #[cfg(unix)]
        {
            let link = directory.path().join("config-link.yaml");
            std::os::unix::fs::symlink(&config, &link).expect("config symlink");
            assert_eq!(read_config_text(&link), None);
        }

        // A directory is not a regular file.
        assert_eq!(read_config_text(directory.path()), None);

        // A file over the cap is refused.
        let oversized = usize::try_from(MAX_CONFIG_BYTES).expect("config cap fits usize") + 1;
        std::fs::write(&config, vec![b'x'; oversized]).expect("oversized config write");
        assert_eq!(read_config_text(&config), None);

        // Invalid UTF-8 is refused.
        std::fs::write(&config, [0xff, 0xfe]).expect("invalid UTF-8 config write");
        assert_eq!(read_config_text(&config), None);

        // A missing file reads as absent.
        let missing = directory.path().join("missing.yaml");
        assert_eq!(read_config_text(&missing), None);
    }

    /// F2: a disabled or write-back-less store never spends a refresh token.
    #[test]
    fn adoption_policy_blocks_refresh_posts_and_write_back() {
        for (adoption, suppressed, write_back) in [
            (false, false, true),
            (true, true, true),
            (true, false, false),
        ] {
            let login = plain_item(&oauth_login("A0", Some("R0"), 1, Some("acct-A"), None));
            let store = FakeStore::new(vec![item(login)], vec![None]);
            store.adoption.set(adoption);
            store.suppressed.set(suppressed);
            store.write_back.set(write_back);
            let ops = FakeOps::with_responses(vec![Ok(AnthropicTokenEndpointResponse::new(
                "A1",
                "R1",
                Some(1800.0),
            ))]);
            let selected = record_of(
                &oauth_login("A0", Some("R0"), 1, Some("acct-A"), None),
                ClaudeCodeSource::MacosKeychain,
            );
            let outcome = refresh_claude_code_token(&selected, &store, &ops, NOW);
            assert!(
                matches!(
                    outcome,
                    ClaudeCodeRefreshOutcome::Failed { terminal: false }
                ),
                "adoption {adoption} suppressed {suppressed} write-back {write_back}"
            );
            assert_eq!(ops.posted_tokens().len(), 0);
            assert_eq!(ops.commits.get(), 0);
            // The single POST funnel refuses on its own as well.
            assert!(matches!(
                post_anthropic_refresh("R0", &store, &ops, NOW),
                Err(AnthropicRefreshPostError::AdoptionDisabled)
            ));
            // The resolver surfaces no credential instead of borrowing one.
            assert!(
                resolve_claude_code_token(Some(selected.clone()), &store, &ops, NOW)
                    .token()
                    .is_none()
            );
        }
    }

    /// F2: the adoption policy also gates a caller-supplied record. A valid,
    /// unexpired bearer must never be served when borrowing is disabled or a
    /// serving plugin suppressed the source.
    #[test]
    fn valid_initial_record_is_refused_when_adoption_is_disabled_or_suppressed() {
        let valid = record_of(
            &oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None),
            ClaudeCodeSource::MacosKeychain,
        );
        assert!(valid.is_token_valid_at(NOW));
        for (adoption, suppressed) in [(false, false), (true, true)] {
            let store = FakeStore::new(vec![], vec![]);
            store.adoption.set(adoption);
            store.suppressed.set(suppressed);
            let ops = FakeOps::empty();
            let resolution = resolve_claude_code_token(Some(valid.clone()), &store, &ops, NOW);
            assert!(
                resolution.token().is_none(),
                "adoption {adoption} suppressed {suppressed} must refuse a valid initial record"
            );
            assert!(!resolution.keychain_refused());
            assert_eq!(ops.posted_tokens().len(), 0);
            assert_eq!(ops.commits.get(), 0);
        }
    }

    // ---- F4: the upstream token endpoint and request shape ---------------

    #[test]
    fn token_refresh_uses_the_upstream_endpoint_and_form_encoding() {
        assert_eq!(
            CLAUDE_CODE_TOKEN_ENDPOINT,
            "https://platform.claude.com/v1/oauth/token"
        );
        assert_eq!(CLAUDE_CODE_TOKEN_USER_AGENT, "axios/1.7.9");
        let body = refresh_grant_form_body("refresh value&x", "client-id");
        assert_eq!(
            body.as_str(),
            "grant_type=refresh_token&refresh_token=refresh+value%26x&client_id=client-id"
        );
        assert!(!body.contains('{'), "the body must not be JSON");
    }

    /// F4 + F10: a loopback token server sees the form body and the axios
    /// User-Agent, and its response is read through the bounded path.
    #[tokio::test]
    async fn token_endpoint_post_uses_form_encoding_and_the_upstream_user_agent() {
        use std::sync::Mutex as StdMutex;

        use axum::{
            Router, extract::State, http::HeaderMap, response::IntoResponse, routing::post,
        };

        #[derive(Clone)]
        struct Capture {
            seen: Arc<StdMutex<Vec<(String, String, String)>>>,
        }

        async fn handler(
            State(capture): State<Capture>,
            headers: HeaderMap,
            body: String,
        ) -> impl IntoResponse {
            let header = |name: &str| {
                headers
                    .get(name)
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or_default()
                    .to_owned()
            };
            capture
                .seen
                .lock()
                .unwrap()
                .push((header("content-type"), header("user-agent"), body));
            (
                axum::http::StatusCode::OK,
                [("content-type", "application/json")],
                json!({"access_token": "A1", "refresh_token": "R1", "expires_in": 1800})
                    .to_string(),
            )
        }

        let capture = Capture {
            seen: Arc::new(StdMutex::new(Vec::new())),
        };
        let app = Router::new()
            .route("/v1/oauth/token", post(handler))
            .with_state(capture.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let endpoint = format!("http://{address}/v1/oauth/token");
        let response = post_anthropic_refresh_http(
            &endpoint,
            CLAUDE_CODE_OAUTH_CLIENT_ID,
            "refresh-token-value",
            true,
        )
        .await
        .unwrap();

        assert_eq!(response.access_token(), "A1");
        assert_eq!(response.refresh_token(), "R1");
        assert_eq!(response.expires_in_secs(), Some(1800.0));
        let seen = capture.seen.lock().unwrap();
        let (content_type, user_agent, body) = seen.first().expect("one token request");
        assert_eq!(content_type, "application/x-www-form-urlencoded");
        assert_eq!(user_agent, CLAUDE_CODE_TOKEN_USER_AGENT);
        assert!(body.contains("grant_type=refresh_token"));
        assert!(body.contains("refresh_token=refresh-token-value"));
        assert!(!body.starts_with('{'));
    }

    /// F10: the endpoint validator refuses anything but HTTPS and a public host.
    #[test]
    fn token_endpoint_validation_refuses_plaintext_private_and_decorated_urls() {
        for refused in [
            "http://platform.claude.com/v1/oauth/token",
            "https://10.0.0.5/v1/oauth/token",
            "https://169.254.169.254/latest/meta-data",
            "https://user:pass@platform.claude.com/v1/oauth/token",
            "https://platform.claude.com/v1/oauth/token?x=1",
            "https://platform.claude.com/v1/oauth/token#frag",
            "not-a-url",
        ] {
            let error = validate_token_endpoint(refused, false).unwrap_err();
            assert_eq!(error.code(), "invalid_endpoint", "{refused}");
        }
        let (validated, resolved) =
            validate_token_endpoint("https://1.1.1.1/v1/oauth/token", false).unwrap();
        assert_eq!(validated.scheme(), "https");
        assert_eq!(
            resolved,
            vec![SocketAddr::from(([1, 1, 1, 1], 443))],
            "an IP literal resolves to its concrete socket address"
        );

        // Only the explicit test flag admits a plaintext loopback endpoint.
        let (loopback, loopback_addrs) =
            validate_token_endpoint("http://127.0.0.1:9/v1/oauth/token", true).unwrap();
        assert_eq!(loopback.scheme(), "http");
        assert_eq!(loopback_addrs, vec![SocketAddr::from(([127, 0, 0, 1], 9))]);
        assert!(
            validate_token_endpoint("http://10.0.0.5/v1/oauth/token", true).is_err(),
            "the test flag must not relax private addresses"
        );
    }

    /// F10: a DNS answer that lands on a private, loopback, or metadata address
    /// is rejected before any client is pinned to it.
    #[test]
    fn token_endpoint_rejects_a_dns_result_with_a_private_address() {
        for private in [
            "10.0.0.5:443",
            "172.16.0.9:443",
            "192.168.1.10:443",
            "127.0.0.1:443",
            "169.254.169.254:443",
            "100.64.0.1:443",
            "[::1]:443",
            "[fd00::1]:443",
        ] {
            let address: SocketAddr = private.parse().unwrap();
            let error = validate_resolved_token_endpoint(&[address], false).unwrap_err();
            assert_eq!(error.code(), "invalid_endpoint", "{private}");
        }
        assert!(
            validate_resolved_token_endpoint(&[], false).is_err(),
            "an empty resolution cannot be pinned"
        );
        let public: SocketAddr = "1.1.1.1:443".parse().unwrap();
        assert!(validate_resolved_token_endpoint(&[public], false).is_ok());
        // The loopback test hatch may resolve privately; nothing else may.
        let loopback: SocketAddr = "127.0.0.1:9".parse().unwrap();
        assert!(validate_resolved_token_endpoint(&[loopback], true).is_ok());
    }

    /// F10: the token-endpoint client is pinned to the validated socket
    /// addresses, so a hostname cannot be re-resolved (and rebound) after
    /// validation. A fake domain that only the pinned address can serve proves
    /// the client never falls back to DNS.
    #[tokio::test]
    async fn pinned_token_endpoint_client_uses_only_the_validated_addresses() {
        use axum::{Router, routing::get};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new().route("/v1/oauth/token", get(|| async { "pinned" }));
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let host = format!(
            "http://token.example.invalid:{}/v1/oauth/token",
            address.port()
        );
        let validated = url::Url::parse(&host).unwrap();
        assert!(
            build_pinned_token_endpoint_client(&validated, &[]).is_err(),
            "a named endpoint without resolved addresses must never fall back to DNS"
        );
        let client = build_pinned_token_endpoint_client(&validated, &[address])
            .expect("the pinned client builds");

        let body = tokio::time::timeout(Duration::from_secs(5), client.get(validated).send())
            .await
            .expect("the pinned request must not wait on DNS")
            .expect("the pinned address serves the request")
            .text()
            .await
            .expect("the response body reads");

        assert_eq!(body, "pinned");
    }

    /// The plaintext-loopback hatch is reachable only through its test setter.
    #[test]
    fn loopback_token_endpoint_hatch_requires_the_explicit_test_setter() {
        let store = Arc::new(SystemClaudeCodeStore::with_policy(
            ClaudeCodeAdoptionPolicy::new(),
        ));
        let production = SystemClaudeCodeRefreshOps::new(Arc::clone(&store));
        assert!(!production.allow_loopback_endpoint);
        assert_eq!(production.endpoint, CLAUDE_CODE_TOKEN_ENDPOINT);
        let test_ops = production.with_loopback_endpoint("http://127.0.0.1:9/v1/oauth/token");
        assert!(test_ops.allow_loopback_endpoint);
        assert_eq!(test_ops.endpoint, "http://127.0.0.1:9/v1/oauth/token");
    }

    // ---- F5: cross-process lock and compare-and-swap ---------------------

    /// Writes a credentials file with the owner-only mode the store requires.
    #[cfg(not(target_os = "macos"))]
    fn write_private_credentials(path: &Path, oauth: &Value) {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(path).unwrap();
        let payload = json!({"claudeAiOauth": oauth}).to_string();
        file.write_all(payload.as_bytes()).unwrap();
        file.sync_all().unwrap();
    }

    #[test]
    // The store consults the real Keychain on macOS, so keep these file-store
    // assertions on the platforms where the file is the only store.
    #[cfg(not(target_os = "macos"))]
    fn refresh_lock_is_exclusive_and_commit_compare_and_swaps_the_spent_grant() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".credentials.json");
        write_private_credentials(
            &path,
            &oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None),
        );
        let store = SystemClaudeCodeStore::with_credentials_path(&path)
            .with_adoption_policy(ClaudeCodeAdoptionPolicy::new());

        // One holder of the lock keeps every other process out.
        let held = take_refresh_lock(&store, Duration::from_millis(10))
            .unwrap()
            .expect("the first holder takes the lock");
        assert!(
            take_refresh_lock(&store, Duration::from_millis(60)).is_err(),
            "a second holder must not take the lock"
        );
        drop(held);
        assert!(
            take_refresh_lock(&store, Duration::from_millis(10))
                .unwrap()
                .is_some(),
            "the lock is released when its guard drops"
        );

        // A rotation that spent R0 commits.
        let owner = ClaudeCodeOwner::new("acct-A", "");
        let grant = ClaudeCodeRotatedGrant::new("A1", "R1", FUTURE);
        commit_system_rotation(&store, &grant, "R0", Some(&owner)).unwrap();
        let record = store.file_record().expect("the committed file");
        assert_eq!(record.access_token(), "A1");
        assert_eq!(record.refresh_token(), "R1");

        // A second writer that still believes R0 is current is refused, so a
        // concurrent rotation cannot clobber or revive a spent grant.
        let error = commit_system_rotation(
            &store,
            &ClaudeCodeRotatedGrant::new("A2", "R2", FUTURE),
            "R0",
            Some(&owner),
        )
        .unwrap_err();
        assert!(error.detail().contains("changed"), "{error}");
        assert_eq!(store.file_record().unwrap().refresh_token(), "R1");
    }

    /// F5-A: the lock is a kernel lock, so an aged lock file (mtime backdated
    /// far past the retired 120-second stale threshold) cannot be broken or
    /// stolen while a live guard still holds it.
    #[test]
    fn an_aged_refresh_lock_file_is_not_broken_while_held() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".credentials.json");
        let store = SystemClaudeCodeStore::with_credentials_path(&path)
            .with_adoption_policy(ClaudeCodeAdoptionPolicy::new());
        let held = take_refresh_lock(&store, Duration::from_millis(100))
            .unwrap()
            .expect("the first holder takes the lock");
        let lock_path = refresh_lock_path(&store).expect("the lock path");

        // Backdate the lock file far past the retired stale threshold while
        // its holder is alive: the kernel lock, not the file's mtime, decides
        // ownership now, so aging the file must change nothing.
        let aged = std::fs::OpenOptions::new()
            .write(true)
            .open(&lock_path)
            .unwrap();
        aged.set_times(
            std::fs::FileTimes::new()
                .set_accessed(std::time::SystemTime::now() - Duration::from_secs(600))
                .set_modified(std::time::SystemTime::now() - Duration::from_secs(600)),
        )
        .unwrap();
        drop(aged);

        // A second acquirer, through a fresh open of the lock file (exactly
        // what another process does), cannot take the aged lock.
        let second = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap();
        assert!(
            second.try_lock().is_err(),
            "an aged lock file must not be breakable while its holder lives"
        );
        drop(second);

        // Through the taking API too: an acquirer on another thread, playing
        // another process's role, times out against the aged lock.
        let contended = SystemClaudeCodeStore::with_credentials_path(&path)
            .with_adoption_policy(ClaudeCodeAdoptionPolicy::new());
        let second_thread = std::thread::spawn(move || {
            take_refresh_lock(&contended, Duration::from_millis(50)).is_err()
        });
        assert!(
            second_thread.join().unwrap(),
            "the aged lock must not be stealable through the taking API"
        );

        drop(held);
    }

    /// F5-A: dropping the guard releases the kernel lock cleanly for the next
    /// acquirer, and the lock file is never unlinked, so a successor's lock is
    /// never stolen by the old unconditional-unlink ABA race.
    #[test]
    fn dropping_the_refresh_lock_hands_over_without_unlinking() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".credentials.json");
        let store = SystemClaudeCodeStore::with_credentials_path(&path)
            .with_adoption_policy(ClaudeCodeAdoptionPolicy::new());
        let first = take_refresh_lock(&store, Duration::from_millis(100))
            .unwrap()
            .expect("the first holder takes the lock");
        let lock_path = refresh_lock_path(&store).expect("the lock path");

        drop(first);
        assert!(
            lock_path.exists(),
            "releasing the lock must not unlink the lock file"
        );

        let successor = take_refresh_lock(&store, Duration::from_millis(100))
            .unwrap()
            .expect("the successor takes over the same lock file");
        // The successor holds a real lock on the file the first holder left
        // in place: a fresh open (another process's view) cannot take it.
        let handle = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap();
        assert!(
            handle.try_lock().is_err(),
            "the successor's lock must be intact after the handover"
        );
        drop(handle);
        drop(successor);

        assert!(
            take_refresh_lock(&store, Duration::from_millis(100))
                .unwrap()
                .is_some(),
            "the successor's drop releases the lock for the next acquirer"
        );
    }

    /// F5-A/F5-B: the commit re-enters the refresh lock its own thread already
    /// holds, while any other thread still contends on the kernel lock.
    #[test]
    #[cfg(not(target_os = "macos"))]
    fn commit_reenters_its_threads_refresh_lock_while_others_wait() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".credentials.json");
        write_private_credentials(
            &path,
            &oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None),
        );
        let store = SystemClaudeCodeStore::with_credentials_path(&path)
            .with_adoption_policy(ClaudeCodeAdoptionPolicy::new());
        let owner = ClaudeCodeOwner::new("acct-A", "");

        // The state machine's locked window: the commit runs under the lock
        // on the same thread and must re-enter it, not deadlock on it.
        let outer = take_refresh_lock(&store, Duration::from_millis(100))
            .unwrap()
            .expect("the outer holder takes the lock");
        commit_system_rotation(
            &store,
            &ClaudeCodeRotatedGrant::new("A1", "R1", FUTURE),
            "R0",
            Some(&owner),
        )
        .expect("the commit re-enters its own thread's lock");
        let record = store.file_record().expect("the committed file");
        assert_eq!(record.access_token(), "A1");
        assert_eq!(record.refresh_token(), "R1");
        drop(outer);

        // Another thread is a real contender: while this thread holds the
        // kernel lock, the other thread's (re-entrant) acquisition fails
        // closed on timeout instead of re-entering across threads.
        let held = take_refresh_lock(&store, Duration::from_millis(100))
            .unwrap()
            .expect("the lock is free after the window closes");
        let contended = SystemClaudeCodeStore::with_credentials_path(&path)
            .with_adoption_policy(ClaudeCodeAdoptionPolicy::new());
        let second_thread = std::thread::spawn(move || {
            take_refresh_lock_reentrant(&contended, Duration::from_millis(50)).is_err()
        });
        assert!(
            second_thread.join().unwrap(),
            "another thread must contend on the kernel lock, not re-enter it"
        );
        drop(held);
    }

    /// F5-B: a writer that lands between the commit's validation and its
    /// write loses nothing: the stale rotation fails closed instead of
    /// overwriting the newer credential.
    #[test]
    #[cfg(not(target_os = "macos"))]
    fn commit_fails_closed_when_the_file_changes_under_validation() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".credentials.json");
        write_private_credentials(
            &path,
            &oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None),
        );
        let store = SystemClaudeCodeStore::with_credentials_path(&path)
            .with_adoption_policy(ClaudeCodeAdoptionPolicy::new());
        let owner = ClaudeCodeOwner::new("acct-A", "");

        let hooked_path = path.clone();
        let _interleave = CommitInterleave::install(
            &path,
            Box::new(move |hooked: &Path| {
                assert_eq!(hooked, hooked_path.as_path());
                // A concurrent writer commits a NEWER credential after this
                // rotation validated the spent grant R0.
                write_private_credentials(
                    hooked,
                    &oauth_login("A9", Some("R9"), FUTURE, Some("acct-A"), None),
                );
            }),
        );
        let error = commit_system_rotation(
            &store,
            &ClaudeCodeRotatedGrant::new("A1", "R1", FUTURE),
            "R0",
            Some(&owner),
        )
        .unwrap_err();
        assert!(error.detail().contains("changed"), "{error}");

        // The newer credential survives untouched.
        let record = store.file_record().expect("the newer credential");
        assert_eq!(record.access_token(), "A9");
        assert_eq!(record.refresh_token(), "R9");
    }

    /// F5-B: a replacement is a conflict even when the bytes are identical:
    /// the file the commit validated must be the very file it writes.
    #[test]
    #[cfg(all(unix, not(target_os = "macos")))]
    fn commit_fails_closed_when_the_file_is_replaced_under_validation() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".credentials.json");
        write_private_credentials(
            &path,
            &oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None),
        );
        let store = SystemClaudeCodeStore::with_credentials_path(&path)
            .with_adoption_policy(ClaudeCodeAdoptionPolicy::new());
        let owner = ClaudeCodeOwner::new("acct-A", "");

        let _interleave = CommitInterleave::install(
            &path,
            Box::new(|hooked: &Path| {
                // Replace the file through a temp-and-rename with owner-only
                // mode, exactly how every writer rotates it, but keep the
                // content byte-identical.
                let raw = std::fs::read(hooked).unwrap();
                let temp = hooked.with_extension("replaced.tmp");
                let mut options = std::fs::OpenOptions::new();
                options.write(true).create_new(true);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::OpenOptionsExt;
                    options.mode(0o600);
                }
                let mut file = options.open(&temp).unwrap();
                file.write_all(&raw).unwrap();
                drop(file);
                std::fs::rename(&temp, hooked).unwrap();
            }),
        );
        let error = commit_system_rotation(
            &store,
            &ClaudeCodeRotatedGrant::new("A1", "R1", FUTURE),
            "R0",
            Some(&owner),
        )
        .unwrap_err();
        assert!(error.detail().contains("changed"), "{error}");

        // The login is untouched: the rotation was validated against a file
        // that no longer exists at the path, so nothing was committed.
        let record = store.file_record().expect("the untouched login");
        assert_eq!(record.access_token(), "A0");
        assert_eq!(record.refresh_token(), "R0");
    }

    /// F5-B: a deletion that lands between the commit's validation and its
    /// write fails the commit closed, and the vanished file is never
    /// recreated to receive the rotation: a path whose validated file is
    /// gone holds nothing the rotation may overwrite, and the mandatory
    /// snapshot identity leaves no metadata-less baseline to fall open on
    /// equal bytes.
    #[test]
    #[cfg(not(target_os = "macos"))]
    fn commit_fails_closed_when_the_file_is_deleted_under_validation() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".credentials.json");
        write_private_credentials(
            &path,
            &oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None),
        );
        let store = SystemClaudeCodeStore::with_credentials_path(&path)
            .with_adoption_policy(ClaudeCodeAdoptionPolicy::new());
        let owner = ClaudeCodeOwner::new("acct-A", "");

        let _interleave = CommitInterleave::install(
            &path,
            Box::new(|hooked: &Path| {
                // The credentials file is deleted after this rotation
                // validated the spent grant R0 against it.
                std::fs::remove_file(hooked).unwrap();
            }),
        );
        let error = commit_system_rotation(
            &store,
            &ClaudeCodeRotatedGrant::new("A1", "R1", FUTURE),
            "R0",
            Some(&owner),
        )
        .unwrap_err();
        assert!(error.detail().contains("changed"), "{error}");

        // The deleted file stays deleted: the commit neither recreates the
        // credentials file, nor leaves a login the store can read, nor
        // writes any temp file beside where the validated one was.
        assert!(
            !path.exists(),
            "the deleted credentials file must not be recreated"
        );
        assert!(
            store.file_record().is_none(),
            "no login may be written to the deleted path"
        );
        assert!(
            !std::fs::read_dir(directory.path())
                .unwrap()
                .any(|entry| entry
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .ends_with(".tmp")),
            "no temp file may remain beside the deleted credentials file"
        );
    }

    #[test]
    #[cfg(not(target_os = "macos"))]
    fn write_back_refusal_never_touches_the_store() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".credentials.json");
        write_private_credentials(
            &path,
            &oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None),
        );
        let policy = ClaudeCodeAdoptionPolicy::new().with_write_back(false);
        let store =
            SystemClaudeCodeStore::with_credentials_path(&path).with_adoption_policy(policy);
        let error = commit_system_rotation(
            &store,
            &ClaudeCodeRotatedGrant::new("A1", "R1", FUTURE),
            "R0",
            None,
        )
        .unwrap_err();
        assert!(error.detail().contains("disabled"), "{error}");
        assert_eq!(store.file_record().unwrap().refresh_token(), "R0");
    }

    /// F5: the production pool path (ClaudeCodeAuth::resolve -> pooled reload)
    /// takes the cross-process refresh lock before the POST and the commit.
    #[test]
    fn production_pool_resolve_takes_the_refresh_lock_before_posting() {
        let login = plain_item(&oauth_login("A0", Some("R0"), 1, Some("acct-A"), None));
        let store = Arc::new(SyncFakeStore::new(vec![item(login)], vec![None]));
        let ops = Arc::new(SyncFakeOps::new(
            FakeOps::with_responses(vec![Ok(AnthropicTokenEndpointResponse::new(
                "A1",
                "R1",
                Some(3600.0),
            ))])
            .with_lock_available(),
        ));
        let auth = ClaudeCodeAuth::with_clock(Arc::clone(&store), Arc::clone(&ops), || NOW);

        let resolution = auth.resolve();

        assert_eq!(resolution.token(), Some("A1"));
        assert_eq!(ops.lock_events(), vec!["lock", "post", "commit"]);
        assert_eq!(ops.locks(), 1);
        assert_eq!(ops.posted_tokens(), vec!["R0".to_owned()]);
        assert_eq!(ops.commits(), 1);
    }

    /// F5: under the lock, a grant a sibling process already rotated is
    /// adopted instead of spending the stale single-use grant.
    #[test]
    fn production_pool_resolve_adopts_a_sibling_rotation_under_the_lock() {
        let old = plain_item(&oauth_login("A0", Some("R0"), 1, Some("acct-A"), None));
        let sibling = plain_item(&oauth_login("A1", Some("R1"), FUTURE, Some("acct-A"), None));
        // Reads: seed, pre-POST sync, then the authoritative re-read under the
        // lock that observes the sibling's committed rotation.
        let store = Arc::new(SyncFakeStore::new(
            vec![item(old.clone()), item(old), item(sibling)],
            vec![None],
        ));
        let ops = Arc::new(SyncFakeOps::new(FakeOps::empty().with_lock_available()));
        let auth = ClaudeCodeAuth::with_clock(Arc::clone(&store), Arc::clone(&ops), || NOW);

        let resolution = auth.resolve();

        assert_eq!(resolution.token(), Some("A1"));
        assert_eq!(ops.lock_events(), vec!["lock"]);
        assert!(
            ops.posted_tokens().is_empty(),
            "the stale grant must never be spent"
        );
        assert_eq!(ops.commits(), 0);
    }

    /// F5: a well-formed record that still holds the spent grant remains a
    /// valid compare-and-swap target for the same login.
    #[test]
    fn rotation_cas_accepts_a_record_holding_the_spent_grant() {
        let owner = ClaudeCodeOwner::new("acct-A", "");
        let keychain = KeychainItem::new(
            "alice",
            plain_item(&oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None)),
        )
        .unwrap();
        let targets = rotation_targets_from(Some(&keychain), None, "R0", Some(&owner)).unwrap();
        assert!(targets.keychain);
        assert!(!targets.file);

        let other_owner = ClaudeCodeOwner::new("acct-B", "");
        let error =
            rotation_targets_from(Some(&keychain), None, "R0", Some(&other_owner)).unwrap_err();
        assert!(error.detail().contains("different login"), "{error}");
    }

    /// F5: a malformed Keychain record proves nothing about the spent grant and
    /// must never become a compare-and-swap target.
    #[test]
    fn rotation_cas_refuses_a_malformed_keychain_record() {
        let malformed =
            KeychainItem::new("alice", json!({"claudeAiOauth": {"refreshToken": "R0"}})).unwrap();
        assert!(malformed.oauth_record().is_none());
        let error = rotation_targets_from(Some(&malformed), None, "R0", None).unwrap_err();
        assert!(error.detail().contains("spent refresh token"), "{error}");

        // A valid file can still persist the rotation; the malformed Keychain
        // item is skipped rather than overwritten.
        let file = record_of(
            &oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None),
            ClaudeCodeSource::CredentialsFile,
        );
        let targets = rotation_targets_from(Some(&malformed), Some(&file), "R0", None).unwrap();
        assert!(!targets.keychain);
        assert!(targets.file);
    }

    /// F5: a credentials file without the spent refresh grant is not a valid
    /// compare-and-swap target, even when it parses as a login.
    #[test]
    fn rotation_cas_refuses_a_file_without_the_spent_refresh_grant() {
        let no_grant = record_of(
            &oauth_login("A0", None, FUTURE, Some("acct-A"), None),
            ClaudeCodeSource::CredentialsFile,
        );
        assert_eq!(no_grant.refresh_token(), "");
        let error = rotation_targets_from(None, Some(&no_grant), "R0", None).unwrap_err();
        assert!(error.detail().contains("spent refresh token"), "{error}");

        // A valid Keychain item can still persist the rotation; the file
        // without the spent grant is skipped rather than overwritten.
        let keychain = KeychainItem::new(
            "alice",
            plain_item(&oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None)),
        )
        .unwrap();
        let targets = rotation_targets_from(Some(&keychain), Some(&no_grant), "R0", None).unwrap();
        assert!(targets.keychain);
        assert!(!targets.file);
    }

    /// F5: the system commit path refuses the same file end to end and leaves
    /// the store untouched.
    #[test]
    #[cfg(not(target_os = "macos"))]
    fn commit_refuses_a_file_without_the_spent_refresh_grant() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".credentials.json");
        write_private_credentials(
            &path,
            &oauth_login("A0", None, FUTURE, Some("acct-A"), None),
        );
        let store = SystemClaudeCodeStore::with_credentials_path(&path)
            .with_adoption_policy(ClaudeCodeAdoptionPolicy::new());
        let error = commit_system_rotation(
            &store,
            &ClaudeCodeRotatedGrant::new("A1", "R1", FUTURE),
            "R0",
            None,
        )
        .unwrap_err();
        assert!(error.detail().contains("spent refresh token"), "{error}");
        assert_eq!(store.file_record().unwrap().refresh_token(), "");
    }

    // ---- F6: the Keychain command line and its account --------------------

    #[test]
    fn oversized_keychain_lines_are_refused_before_the_tool_runs() {
        let small = KeychainItem::new(
            "alice",
            plain_item(&oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None)),
        )
        .unwrap();
        let line = security_i_add_line(&small).unwrap();
        assert!(line.starts_with("add-generic-password -U -a \"alice\""));
        assert!(line.contains("-s \"Claude Code-credentials\""));
        assert!(line.contains(" -X "));
        assert!(line.ends_with('\n'));
        assert!(line.len() - 1 <= SECURITY_I_LINE_LIMIT);

        let padded = KeychainItem::new(
            "alice",
            oversized_item(&oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None)),
        )
        .unwrap();
        let error = security_i_add_line(&padded).unwrap_err();
        assert!(error.is_keychain_refusal(), "{error}");
        assert!(error.detail().contains("security -i limit"), "{error}");
    }

    /// A control character in a `security -i` argument (newline, carriage
    /// return, NUL, or any other control code) refuses the write before the
    /// tool runs: `security -i` splits its input on lines, so such an account
    /// would break the single-line command framing and run a truncated
    /// fragment as its own command.
    #[test]
    fn keychain_arguments_with_control_characters_fail_closed() {
        for account in [
            "with\nnewline",
            "with\rreturn",
            "with\0nul",
            "with\u{1}control",
            "with\ttab",
        ] {
            let item = KeychainItem::new(
                account,
                plain_item(&oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None)),
            )
            .unwrap();
            // The size guard reads an unquotable argument as unbounded.
            assert_eq!(item.mirror_line_bytes(), usize::MAX, "{account:?}");
            assert!(item.too_large_for_rotation(), "{account:?}");
            // The line builder refuses before the tool starts.
            let error = security_i_add_line(&item).unwrap_err();
            assert!(error.is_keychain_refusal(), "{error}");
            assert!(error.detail().contains("control character"), "{error}");
        }
        // Quoting refuses control characters outright.
        assert_eq!(quote_security_i_argument("a\nb"), None);
        assert_eq!(quote_security_i_argument("a\rb"), None);
        assert_eq!(quote_security_i_argument("a\0b"), None);
        // An ordinary account still quotes.
        assert_eq!(
            quote_security_i_argument("alice").as_deref(),
            Some("\"alice\"")
        );
    }

    #[test]
    fn keychain_account_comes_from_the_item_attribute() {
        let listing = concat!(
            "keychain: \"/Users/bob/Library/Keychains/login.keychain-db\"\n",
            "    \"acct\"<blob>=\"alice\"\n",
            "    \"svce\"<blob>=\"Claude Code-credentials\"\n"
        );
        assert_eq!(parse_keychain_account(listing).as_deref(), Some("alice"));
        assert_eq!(
            parse_keychain_account("    \"svce\"<blob>=\"Claude Code-credentials\"\n"),
            None
        );
        assert_eq!(parse_keychain_account(""), None);
        // An empty attribute value never becomes the update target.
        assert_eq!(parse_keychain_account("    \"acct\"<blob>=\"\"\n"), None);
        // An account may contain `=` without being truncated at it.
        assert_eq!(
            parse_keychain_account("    \"acct\"<blob>=\"alice=admin\"\n").as_deref(),
            Some("alice=admin")
        );
        // Escaped quotes and backslashes are part of the account.
        assert_eq!(
            parse_keychain_account("    \"acct\"<blob>=\"a\\\"b\\\\c\"\n").as_deref(),
            Some("a\"b\\c")
        );
        // A hex blob value decodes to its bytes.
        assert_eq!(
            parse_keychain_account("    \"acct\"<blob>=0x616c696365\n").as_deref(),
            Some("alice")
        );
    }

    /// F6: only a complete, well-formed `acct` line names an update target.
    /// Trailing junk, unclosed quotes, unknown escapes, odd hex runs, unquoted
    /// values, foreign type tags, and non-UTF-8 blobs are rejected whole
    /// instead of silently truncating the account.
    #[test]
    fn malformed_keychain_account_lines_fail_closed_whole() {
        for listing in [
            // Trailing junk after the closing quote.
            "    \"acct\"<blob>=\"alice\" trailing\n",
            // An unclosed quote.
            "    \"acct\"<blob>=\"alice\n",
            // An escape the format does not define.
            "    \"acct\"<blob>=\"ali\\xce\"\n",
            // An odd hex run.
            "    \"acct\"<blob>=0x616c69636\n",
            // A value that is neither quoted nor a hex blob.
            "    \"acct\"<blob>=alice\n",
            // A type tag other than <blob>.
            "    \"acct\"<string>=\"alice\"\n",
            // A hex blob that is not UTF-8 text.
            "    \"acct\"<blob>=0xffff\n",
            // No value delimiter at all.
            "    \"acct\"<blob>\n",
        ] {
            assert_eq!(parse_keychain_account(listing), None, "{listing}");
            let error = keychain_account_from_listing(listing).unwrap_err();
            assert!(error.is_keychain_refusal(), "{error}");
        }
        // The account never silently loses content after an embedded `=`.
        assert_ne!(
            parse_keychain_account("    \"acct\"<blob>=\"alice=admin\"\n").as_deref(),
            Some("alice")
        );
    }

    /// F6: a missing or unparsable `acct` fails closed. The account is never
    /// guessed from `$USER` and never substituted with an empty string, so no
    /// Keychain write-back can target the wrong item.
    #[test]
    fn unreadable_keychain_account_fails_closed_without_guessing_the_user() {
        for listing in [
            "",
            "    \"svce\"<blob>=\"Claude Code-credentials\"\n",
            "    \"acct\"<blob>=\"\"\n",
            "    \"acct\"<blob>=\"   \"\n",
            "    \"acct\"<blob>\n",
        ] {
            let error = keychain_account_from_listing(listing).unwrap_err();
            assert!(error.is_keychain_refusal(), "{error}");
            assert!(error.detail().contains("account"), "{error}");
            // The process user is never a fallback target, even though one is
            // available in the test environment.
            let user = std::env::var("USER").unwrap_or_default();
            if !user.trim().is_empty() {
                assert_ne!(
                    keychain_account_from_listing(listing).ok().as_deref(),
                    Some(user.as_str()),
                    "the process user must never become the Keychain account"
                );
            }
        }
        assert_eq!(
            keychain_account_from_listing("    \"acct\"<blob>=\"alice\"\n").unwrap(),
            "alice"
        );

        // A blank account can never reach `security -i`: the line builder
        // refuses before any write-back runs.
        let blank = KeychainItem::new(
            "",
            plain_item(&oauth_login("A0", Some("R0"), FUTURE, Some("acct-A"), None)),
        )
        .unwrap();
        let error = security_i_add_line(&blank).unwrap_err();
        assert!(error.is_keychain_refusal(), "{error}");
        assert!(error.detail().contains("account"), "{error}");
    }

    // ---- F7: token redaction ---------------------------------------------

    #[test]
    fn debug_and_display_never_render_tokens() {
        let item = KeychainItem::new(
            "alice",
            plain_item(&oauth_login(
                "secret-access-token",
                Some("secret-refresh-token"),
                FUTURE,
                Some("acct-A"),
                None,
            )),
        )
        .unwrap();
        let rendered = format!("{item:?}");
        assert!(!rendered.contains("secret-access-token"), "{rendered}");
        assert!(!rendered.contains("secret-refresh-token"), "{rendered}");
        assert!(rendered.contains("[REDACTED]"));

        let error = AnthropicOAuthError::new(
            400,
            "invalid_grant",
            "token sk-ant-oat01-SECRETSECRETSECRET and bare deadbeefdeadbeefdeadbeefdeadbeef \
             were rejected",
        );
        let display = format!("{error}");
        let debug = format!("{error:?}");
        for rendered in [&display, &debug] {
            assert!(!rendered.contains("SECRETSECRETSECRET"), "{rendered}");
            assert!(!rendered.contains("deadbeefdeadbeef"), "{rendered}");
        }
        // The diagnostic code still reaches the operator.
        assert!(display.contains("invalid_grant"), "{display}");

        // A long base64url run without a known prefix is redacted too.
        assert_eq!(
            redact_token_runs("see abcdefghijklmnopqrstuvwxyz012345 now"),
            "see [REDACTED] now"
        );
        assert_eq!(redact_token_runs("short abc"), "short abc");

        let grant =
            ClaudeCodeRotatedGrant::new("secret-access-token", "secret-refresh-token", FUTURE);
        let rendered = format!("{grant:?}");
        assert!(!rendered.contains("secret-access-token"), "{rendered}");
        assert!(!rendered.contains("secret-refresh-token"), "{rendered}");
    }

    // ---- F8: seeding the pool at adoption -------------------------------

    #[test]
    fn adoption_seeds_the_pool_and_a_login_switch_never_rebinds() {
        let first = plain_item(&oauth_login(
            "A0",
            Some("R0"),
            FUTURE,
            Some("acct-A"),
            Some("team-A"),
        ));
        let switched = plain_item(&oauth_login(
            "B0",
            Some("R1"),
            FUTURE,
            Some("acct-B"),
            Some("team-A"),
        ));
        let store = Arc::new(SyncFakeStore::new(
            vec![item(first), item(switched)],
            vec![None],
        ));
        let ops = Arc::new(SyncFakeOps::new(FakeOps::empty()));
        let auth = ClaudeCodeAuth::with_clock(Arc::clone(&store), Arc::clone(&ops), || NOW);

        let adopted = auth.adopt_login().expect("live login");
        assert_eq!(adopted.access_token(), "A0");
        assert_eq!(
            adopted.owner(),
            Some(&ClaudeCodeOwner::new("acct-A", "team-A"))
        );
        // The row exists before the first 401, so the reload is bound to it.
        assert!(auth.pool.lock().unwrap().entry_for_api_key("A0").is_some());

        // The operator switched logins before the first 401 reload.
        let resolution = auth.resolve();
        assert_eq!(resolution.token(), None);
        assert_eq!(
            auth.last_failure(),
            Some(ClaudeCodeResolutionFailure::NoCredentials)
        );
        assert_eq!(ops.posted_tokens().len(), 0);
        assert_eq!(ops.commits(), 0);
    }

    // ---- F9: structured Keychain refusal propagation --------------------

    #[tokio::test]
    async fn pool_keychain_refusal_becomes_a_structured_resolution_verdict() {
        let padded = oversized_item(&oauth_login(
            "A0",
            Some("R0"),
            NOW + 120_000,
            Some("acct-A"),
            Some("team-A"),
        ));
        // Reads: adopt, locked sync, guard, renewal lookup.
        let store = Arc::new(SyncFakeStore::new(
            vec![
                item(padded.clone()),
                item(padded.clone()),
                item(padded.clone()),
                item(padded),
            ],
            vec![None],
        ));
        let ops = Arc::new(SyncFakeOps::new(FakeOps::empty()));
        let auth = Arc::new(ClaudeCodeAuth::with_clock(
            Arc::clone(&store),
            Arc::clone(&ops),
            || NOW,
        ));
        auth.adopt_login().expect("live login");

        let resolution = auth.resolve();
        assert_eq!(resolution.token(), None);
        assert!(
            resolution.keychain_refused(),
            "the size refusal must reach the resolution"
        );
        assert_eq!(
            auth.last_failure(),
            Some(ClaudeCodeResolutionFailure::RefreshBlocked)
        );
        assert_eq!(ops.posted_tokens().len(), 0);

        // The reload source reports the structured refusal instead of silently
        // returning `None`.
        let reload = ClaudeCodeCredentialReload::new(Arc::clone(&auth));
        let error = reload.reload().await.unwrap_err();
        let rendered = error.to_string();
        assert!(
            rendered.contains(CLAUDE_CODE_REFRESH_BLOCKED_CODE),
            "{rendered}"
        );
        assert!(
            rendered.contains("Renew your login in Claude Code"),
            "{rendered}"
        );
    }

    // ---- F11: bounded subprocess and worker concurrency -----------------

    #[test]
    fn bounded_command_enforces_the_timeout_and_the_output_cap() {
        // `/bin/sh` does not exist on Windows, so exercise the same bounded
        // subprocess path through `cmd /C` there. The echo output keeps the
        // asserted cap prefix identical on both platforms.
        #[cfg(unix)]
        let quick = run_bounded_command(
            "/bin/sh",
            &["-c", "printf 'hello'"],
            None,
            Duration::from_secs(5),
            64,
        )
        .unwrap();
        #[cfg(windows)]
        let quick = run_bounded_command(
            "cmd",
            &["/C", "echo", "hello"],
            None,
            Duration::from_secs(5),
            64,
        )
        .unwrap();
        assert!(quick.success);
        #[cfg(unix)]
        assert_eq!(quick.stdout, b"hello".to_vec());
        #[cfg(windows)]
        assert_eq!(quick.stdout, b"hello\r\n".to_vec());
        assert!(!quick.timed_out);

        #[cfg(unix)]
        let capped = run_bounded_command(
            "/bin/sh",
            &["-c", "printf 'abcdefghij'"],
            None,
            Duration::from_secs(5),
            4,
        )
        .unwrap();
        #[cfg(windows)]
        let capped = run_bounded_command(
            "cmd",
            &["/C", "echo", "abcdefghij"],
            None,
            Duration::from_secs(5),
            4,
        )
        .unwrap();
        assert_eq!(capped.stdout, b"abcd".to_vec());

        #[cfg(unix)]
        let slow = run_bounded_command(
            "/bin/sh",
            &["-c", "sleep 5"],
            None,
            Duration::from_millis(120),
            MAX_SECURITY_OUTPUT_BYTES,
        )
        .unwrap();
        #[cfg(windows)]
        let slow = run_bounded_command(
            "cmd",
            &["/C", "ping", "-n", "3", "127.0.0.1"],
            None,
            Duration::from_millis(120),
            MAX_SECURITY_OUTPUT_BYTES,
        )
        .unwrap();
        assert!(!slow.success);
        assert!(slow.timed_out, "a blocked command must time out");
    }

    #[test]
    fn refresh_worker_is_started_once_for_many_jobs() {
        assert!(refresh_worker_sender().is_some());
        let started = REFRESH_WORKERS_STARTED.load(Ordering::SeqCst);
        assert!(refresh_worker_sender().is_some());
        assert_eq!(
            REFRESH_WORKERS_STARTED.load(Ordering::SeqCst),
            started,
            "a second refresh must reuse the shared worker"
        );
        assert_eq!(started, 1, "the worker starts exactly once per process");
    }
}
