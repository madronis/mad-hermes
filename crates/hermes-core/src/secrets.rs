//! Profile-scoped `.env` secret store backed by `zeroize::Zeroizing`.
//!
//! Secrets are kept strictly per-profile and never mutated into global process
//! `std::env`, eliminating cross-profile secret leakage in multiplexed gateways.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc, Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard, Weak,
};

use zeroize::Zeroizing;

use crate::error::{HermesError, HermesResult};

const SECRET_REVISION_PREFIX: &str = "# hermes-secret-revision-v1:";

/// Process-environment keys whose values are treated as secrets by
/// [`SecretScope::redact`] whenever the process-env fallback is active.
const KNOWN_ENV_SECRET_KEYS: &[&str] = &[
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
    "NOUS_API_KEY",
    "LOCAL_API_KEY",
    "COMPATIBLE_API_KEY",
    "HINDSIGHT_LLM_API_KEY",
    "DEEPSEEK_API_KEY",
    "XAI_API_KEY",
    "GROQ_API_KEY",
    "FIREWORKS_API_KEY",
    "DEEPINFRA_API_KEY",
    "TOGETHER_API_KEY",
    "HF_TOKEN",
    "DASHSCOPE_API_KEY",
    "MINIMAX_API_KEY",
    "ZAI_API_KEY",
    "OLLAMA_API_KEY",
    "LMSTUDIO_API_KEY",
    "HERMES_API_KEY",
    "HERMES_GATEWAY_BEARER_TOKEN",
    "HERMES_WEBHOOK_SECRET",
    "HERMES_GATEWAY_WEBHOOK_SECRET",
    "HERMES_PAIRING_SECRET",
    "HERMES_PEER_PASS_SECRET",
    "HERMES_PEER_PASS_PROVIDER_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "PERPLEXITY_API_KEY",
    "FIRECRAWL_API_KEY",
    "EXA_API_KEY",
    "BROWSERBASE_API_KEY",
    "E2B_API_KEY",
    "MISTRAL_API_KEY",
    "COHERE_API_KEY",
    "VOYAGE_API_KEY",
    "DEEPGRAM_API_KEY",
    "CARTESIA_API_KEY",
    "REPLICATE_API_TOKEN",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "SLACK_SIGNING_SECRET",
    "DISCORD_WEBHOOK_URL",
    "TAVILY_API_KEY",
    "BRAVE_API_KEY",
    "ELEVENLABS_API_KEY",
    "FAL_KEY",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "MODAL_BEARER_TOKEN",
    "DAYTONA_API_KEY",
    "VERCEL_TOKEN",
    "WHATSAPP_ACCESS_TOKEN",
    "WHATSAPP_APP_SECRET",
    "WHATSAPP_VERIFY_TOKEN",
    "MSGRAPH_ACCESS_TOKEN",
    "MSGRAPH_CLIENT_STATE",
    "MATRIX_WEBHOOK_TOKEN",
    "MATTERMOST_WEBHOOK_TOKEN",
    "SIGNAL_WEBHOOK_TOKEN",
    "GOOGLE_CHAT_WEBHOOK_TOKEN",
    "LINE_CHANNEL_SECRET",
    "BLUEBUBBLES_WEBHOOK_TOKEN",
    "NTFY_WEBHOOK_TOKEN",
    "DINGTALK_WEBHOOK_TOKEN",
    "FEISHU_WEBHOOK_TOKEN",
    "WECOM_WEBHOOK_TOKEN",
    "WEIXIN_WEBHOOK_TOKEN",
    "QQ_WEBHOOK_TOKEN",
    "SMS_WEBHOOK_TOKEN",
    "EMAIL_WEBHOOK_TOKEN",
    "IRC_WEBHOOK_TOKEN",
    "SIMPLEX_WEBHOOK_TOKEN",
    "HOME_ASSISTANT_WEBHOOK_TOKEN",
    "TELEGRAM_BOT_TOKEN",
    "DISCORD_BOT_TOKEN",
    "SLACK_BOT_TOKEN",
    "SLACK_APP_TOKEN",
    "HERMES_MCP_TOKEN",
    "TELEGRAM_ALLOWED_USERS",
    "TELEGRAM_ALLOWED_CHATS",
];

/// Return whether `key` names a process-environment secret understood by the
/// built-in secret redactor. Comparisons are ASCII case-insensitive.
#[must_use]
pub fn is_known_env_secret_key(key: &str) -> bool {
    KNOWN_ENV_SECRET_KEYS
        .iter()
        .any(|known| known.eq_ignore_ascii_case(key))
}

/// Environment keys that can be supplied by an owner-readable `<KEY>_FILE`
/// mount rather than a literal secret environment variable.
pub const FILE_BACKED_ENV_KEYS: &[&str] = &[
    "HERMES_GATEWAY_BEARER_TOKEN",
    "HERMES_PAIRING_SECRET",
    "HERMES_PEER_PASS_SECRET",
    "HERMES_PEER_PASS_PROVIDER_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
    "NOUS_API_KEY",
    "LOCAL_API_KEY",
    "COMPATIBLE_API_KEY",
    "DEEPSEEK_API_KEY",
    "XAI_API_KEY",
    "GROQ_API_KEY",
    "FIREWORKS_API_KEY",
    "DEEPINFRA_API_KEY",
    "TOGETHER_API_KEY",
    "HF_TOKEN",
    "DASHSCOPE_API_KEY",
    "MINIMAX_API_KEY",
    "ZAI_API_KEY",
    "OLLAMA_API_KEY",
    "LMSTUDIO_API_KEY",
    "HERMES_MCP_TOKEN",
    "TELEGRAM_BOT_TOKEN",
    "SLACK_APP_TOKEN",
    "TELEGRAM_ALLOWED_USERS",
    "TELEGRAM_ALLOWED_CHATS",
    "HERMES_GATEWAY_WEBHOOK_SECRET",
    "WHATSAPP_APP_SECRET",
    "WHATSAPP_VERIFY_TOKEN",
    "MSGRAPH_CLIENT_STATE",
    "MATRIX_WEBHOOK_TOKEN",
    "MATTERMOST_WEBHOOK_TOKEN",
    "SIGNAL_WEBHOOK_TOKEN",
    "GOOGLE_CHAT_WEBHOOK_TOKEN",
    "LINE_CHANNEL_SECRET",
    "BLUEBUBBLES_WEBHOOK_TOKEN",
    "NTFY_WEBHOOK_TOKEN",
    "DINGTALK_WEBHOOK_TOKEN",
    "FEISHU_WEBHOOK_TOKEN",
    "WECOM_WEBHOOK_TOKEN",
    "WEIXIN_WEBHOOK_TOKEN",
    "QQ_WEBHOOK_TOKEN",
    "SMS_WEBHOOK_TOKEN",
    "EMAIL_WEBHOOK_TOKEN",
    "IRC_WEBHOOK_TOKEN",
    "SIMPLEX_WEBHOOK_TOKEN",
    "HOME_ASSISTANT_WEBHOOK_TOKEN",
];

const MAX_SECRET_FILE_BYTES: u64 = 64 * 1024;
const MAX_ENV_FILE_BYTES: u64 = 1024 * 1024;

/// Scoped in-memory secret store synchronized with `<HERMES_HOME>/.env`.
#[derive(Clone)]
pub struct SecretScope {
    path: Option<PathBuf>,
    entries: BTreeMap<String, Zeroizing<String>>,
    file_entries: BTreeMap<String, Zeroizing<String>>,
    revisions: BTreeMap<String, u64>,
    fallback_process_env: bool,
    /// Whether credential pools for this profile may use the default
    /// profile's lent logins (`auth.inherit_default_logins`).
    inherits_default_logins: bool,
    /// Key names whose values this scope reads through the process-environment
    /// fallback - a `<KEY>_FILE` mount or a literal variable with no entry of
    /// this profile's own - so credential pools can stop serving them once
    /// [`Self::set_inherits_default_logins`] turns the lending off.
    lent_keys: BTreeSet<String>,
    /// Values captured interactively during this process, shared by every
    /// clone of the scope. A captured value is persisted to the `.env` file
    /// when the scope is file-backed, and stays readable through `get` even
    /// when a caller only holds a shared `Arc<SecretScope>`.
    captured: Arc<RwLock<BTreeMap<String, Zeroizing<String>>>>,
}

#[allow(clippy::missing_fields_in_debug)]
impl fmt::Debug for SecretScope {
    /// Debug-print only the backing path, key names, entry count, and fallback
    /// state - never cleartext secret values.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let keys = self.keys();
        f.debug_struct("SecretScope")
            .field("path", &self.path)
            .field("keys", &keys)
            .field("count", &keys.len())
            .field("revisions", &self.revisions)
            .field("fallback_process_env", &self.fallback_process_env)
            .field("inherits_default_logins", &self.inherits_default_logins)
            .field("lent_keys", &self.lent_keys)
            .finish()
    }
}

impl Default for SecretScope {
    fn default() -> Self {
        Self::in_memory()
    }
}

impl SecretScope {
    /// Create an empty, isolated in-memory secret scope (for tests or air-gapped sessions).
    pub fn in_memory() -> Self {
        Self {
            path: None,
            entries: BTreeMap::new(),
            file_entries: BTreeMap::new(),
            revisions: BTreeMap::new(),
            fallback_process_env: false,
            inherits_default_logins: true,
            lent_keys: BTreeSet::new(),
            captured: Arc::new(RwLock::new(BTreeMap::new())),
        }
    }

    /// Load a profile-scoped `.env` file. When `fallback_process_env` is true, keys
    /// missing from `.env` fall back to the launching process environment (default profile)
    /// and `<KEY>_FILE` mounts from the process environment are loaded into this scope.
    pub fn load(path: &Path, fallback_process_env: bool) -> HermesResult<Self> {
        Self::load_with_file_env(path, fallback_process_env, |key| std::env::var_os(key))
    }

    /// Load, mutate, and optionally persist a file-backed scope while holding
    /// both the in-process path mutex and the OS advisory lock on `<path>.lock`.
    ///
    /// `mutate` returns whether the scope should be saved and the caller-visible
    /// value. The lock remains held across loading, mutation, and the atomic
    /// write, so concurrent writers cannot interleave reads and saves.
    pub fn mutate_locked<T>(
        path: &Path,
        fallback_process_env: bool,
        mutate: impl FnOnce(&mut SecretScope) -> HermesResult<(bool, T)>,
    ) -> HermesResult<T> {
        let process_lock = file_mutation_lock(path);
        let _file_guard = acquire_file_mutation_lock(Some(process_lock.as_ref()), path)?;
        let mut scope = Self::load(path, fallback_process_env)?;
        let (should_save, value) = mutate(&mut scope)?;
        if should_save {
            scope.save_atomic()?;
        }
        Ok(value)
    }

    fn load_with_file_env<F>(
        path: &Path,
        fallback_process_env: bool,
        file_env: F,
    ) -> HermesResult<Self>
    where
        F: Fn(&str) -> Option<std::ffi::OsString>,
    {
        reject_symlink_path_or_parent(path)?;
        let lexical_path = lexically_normalize(path);
        reject_symlink_path_or_parent(&lexical_path)?;
        let normalized_path = canonical_lock_key(path);
        reject_symlink_path_or_parent(&normalized_path)?;
        #[cfg(unix)]
        let allow_insecure_env_perms =
            file_env("HERMES_ALLOW_INSECURE_ENV_PERMS").is_some_and(|value| value == "1");
        let mut entries = BTreeMap::new();
        let mut revisions = BTreeMap::new();
        match std::fs::symlink_metadata(&normalized_path) {
            Ok(lmeta) => {
                if lmeta.file_type().is_symlink() {
                    return Err(HermesError::Security(format!(
                        "refusing symlink .env file: {}",
                        normalized_path.display()
                    )));
                }
                if !lmeta.is_file() {
                    return Err(HermesError::Security(format!(
                        ".env is not a regular file: {}",
                        normalized_path.display()
                    )));
                }
                let file = open_env_file(&normalized_path)?;
                let meta = file.metadata()?;
                if !meta.is_file() {
                    return Err(HermesError::Security(format!(
                        ".env is not a regular file: {}",
                        normalized_path.display()
                    )));
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt;

                    if (meta.dev(), meta.ino()) != (lmeta.dev(), lmeta.ino()) {
                        return Err(HermesError::Security(format!(
                            ".env changed while it was being opened: {}",
                            normalized_path.display()
                        )));
                    }
                    let mode = meta.mode() & 0o777;
                    if mode & 0o077 != 0 && !allow_insecure_env_perms {
                        return Err(HermesError::Security(format!(
                            ".env permissions are too open (mode {mode:o}); use 0600 or set HERMES_ALLOW_INSECURE_ENV_PERMS=1: {}",
                            normalized_path.display()
                        )));
                    }
                }
                let mut bytes = Zeroizing::new(Vec::new());
                (&file)
                    .take(MAX_ENV_FILE_BYTES + 1)
                    .read_to_end(&mut bytes)?;
                if (bytes.len() as u64) > MAX_ENV_FILE_BYTES {
                    return Err(HermesError::Security(format!(
                        ".env exceeds the {MAX_ENV_FILE_BYTES}-byte limit: {}",
                        normalized_path.display()
                    )));
                }
                let raw = Zeroizing::new(String::from_utf8(std::mem::take(&mut *bytes)).map_err(
                    |_| {
                        HermesError::Validation(format!(
                            ".env must contain valid UTF-8: {}",
                            normalized_path.display()
                        ))
                    },
                )?);
                for (line_no, line) in raw.lines().enumerate() {
                    let trimmed = line.trim();
                    if let Some(encoded) = trimmed.strip_prefix(SECRET_REVISION_PREFIX) {
                        let Some((name, raw_revision)) = encoded.split_once('=') else {
                            return Err(HermesError::Config(format!(
                                "malformed secret revision at {}:{}",
                                normalized_path.display(),
                                line_no + 1
                            )));
                        };
                        let key = validate_env_key(name)?;
                        let revision = raw_revision.parse::<u64>().map_err(|_| {
                            HermesError::Config(format!(
                                "invalid secret revision for '{key}' at {}:{}",
                                normalized_path.display(),
                                line_no + 1
                            ))
                        })?;
                        if revisions.insert(key.clone(), revision).is_some() {
                            return Err(HermesError::Config(format!(
                                "duplicate secret revision for '{key}' at {}:{}",
                                normalized_path.display(),
                                line_no + 1
                            )));
                        }
                        continue;
                    }
                    if trimmed.is_empty() || trimmed.starts_with('#') {
                        continue;
                    }
                    let stripped = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim();
                    let Some((k, v)) = stripped.split_once('=') else {
                        return Err(HermesError::Config(format!(
                            "malformed .env entry at {}:{}",
                            normalized_path.display(),
                            line_no + 1
                        )));
                    };
                    let key = validate_env_key(k.trim())?;
                    let val = unquote_env_value(v.trim());
                    entries.insert(key, val);
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
        let mut scope = Self {
            path: Some(normalized_path),
            entries,
            file_entries: BTreeMap::new(),
            revisions,
            fallback_process_env,
            inherits_default_logins: true,
            lent_keys: BTreeSet::new(),
            captured: Arc::new(RwLock::new(BTreeMap::new())),
        };
        if fallback_process_env {
            scope.load_file_secrets_with(&file_env)?;
            scope.record_process_env_lent_keys(&file_env);
        }
        scope.validate_telegram_chat_allowlist()?;
        Ok(scope)
    }

    /// Whether this scope is permitted to read fallback secrets and `<KEY>_FILE`
    /// mounts from the launching process environment (true only for the default profile).
    #[must_use]
    pub const fn allows_process_env_fallback(&self) -> bool {
        self.fallback_process_env
    }

    /// Record whether credential pools for this profile may use the default
    /// profile's lent logins (`auth.inherit_default_logins`).
    pub fn set_inherits_default_logins(&mut self, inherits: bool) {
        self.inherits_default_logins = inherits;
    }

    /// Whether credential pools for this profile may use the default profile's
    /// lent logins. Defaults to `true`; the default profile always keeps it on.
    #[must_use]
    pub const fn inherits_default_logins(&self) -> bool {
        self.inherits_default_logins
    }

    /// Record `key` as read through the process-environment fallback rather
    /// than this profile's own `.env`.
    pub fn mark_lent_key(&mut self, key: &str) {
        self.lent_keys.insert(key.to_owned());
    }

    /// Replace the recorded lent key names (a lending snapshot computed by the
    /// loader that knows the whole set up front).
    pub fn set_lent_keys(&mut self, keys: BTreeSet<String>) {
        self.lent_keys = keys;
    }

    /// Whether `key` resolves through the process-environment fallback rather
    /// than this profile's own store.
    ///
    /// A value captured interactively in this process is this profile's own, so
    /// it never counts as lent.
    #[must_use]
    pub fn is_lent_key(&self, key: &str) -> bool {
        let captured = self
            .captured
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.lent_keys.contains(key) && !captured.contains_key(key)
    }

    /// The key names that currently resolve through the process-environment
    /// fallback, never their values.
    #[must_use]
    pub fn lent_keys(&self) -> BTreeSet<String> {
        let captured = self
            .captured
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.lent_keys
            .iter()
            .filter(|key| !captured.contains_key(*key))
            .cloned()
            .collect()
    }

    /// Record every key whose value this scope reads through the process
    /// environment: a `<KEY>_FILE` mount, or a literal variable that this
    /// profile's own store does not shadow. A pool that stopped inheriting must
    /// not serve those process-environment fallback values.
    fn record_process_env_lent_keys<F>(&mut self, file_env: &F)
    where
        F: Fn(&str) -> Option<std::ffi::OsString>,
    {
        let mut lent = BTreeSet::new();
        for key in FILE_BACKED_ENV_KEYS {
            if file_env(&format!("{key}_FILE")).is_some() {
                lent.insert((*key).to_owned());
            }
        }
        for key in KNOWN_ENV_SECRET_KEYS {
            if !self.entries.contains_key(*key)
                && !self.file_entries.contains_key(*key)
                && file_env(key).is_some_and(|value| !value.is_empty())
            {
                lent.insert((*key).to_owned());
            }
        }
        self.lent_keys = lent;
    }

    /// Re-evaluate one key's provenance after a mutation: the process
    /// environment only supplies it when this profile holds no entry of its own.
    fn refresh_lent_key(&mut self, key: &str) {
        let lent = self.fallback_process_env
            && !self.entries.contains_key(key)
            && !self.file_entries.contains_key(key)
            && self.captured_entry(key).is_none()
            && std::env::var_os(key).is_some_and(|value| !value.is_empty());
        if lent {
            self.lent_keys.insert(key.to_owned());
        } else {
            self.lent_keys.remove(key);
        }
    }

    /// Load configured Kubernetes-style `<KEY>_FILE` mounts into this scope,
    /// consulting `file_env` instead of the process environment so callers
    /// (and tests) can inject the mount paths deterministically.
    /// File contents replace literal values and trailing CR/LF bytes are removed;
    /// whitespace inside the secret itself is preserved. A malformed or unreadable
    /// configured file is an error rather than an empty credential fallback.
    pub fn load_file_secrets(&mut self) -> HermesResult<()> {
        self.load_file_secrets_with(|key| std::env::var_os(key))
    }

    /// [`Self::load_file_secrets`] with an injectable `<KEY>_FILE` path lookup.
    pub fn load_file_secrets_with<F>(&mut self, file_env: F) -> HermesResult<()>
    where
        F: Fn(&str) -> Option<std::ffi::OsString>,
    {
        #[cfg(unix)]
        let allow_insecure_env_perms =
            file_env("HERMES_ALLOW_INSECURE_ENV_PERMS").is_some_and(|value| value == "1");
        #[cfg(not(unix))]
        let allow_insecure_env_perms = false;
        for key in FILE_BACKED_ENV_KEYS {
            let file_key = format!("{key}_FILE");
            let Some(path) = file_env(&file_key) else {
                continue;
            };
            let value =
                read_secret_file_with_permissions(Path::new(&path), key, allow_insecure_env_perms)?;
            self.file_entries.insert((*key).to_owned(), value);
        }
        Ok(())
    }

    fn validate_stored_telegram_chat_allowlist(&self) -> HermesResult<()> {
        const KEY: &str = "TELEGRAM_ALLOWED_CHATS";
        if let Some(value) = self.entries.get(KEY)
            && telegram_chat_list_is_empty(value.as_str())
        {
            return Err(HermesError::Config(format!(
                "{KEY} must contain at least one numeric Telegram chat ID when configured"
            )));
        }
        Ok(())
    }

    fn validate_telegram_chat_allowlist(&self) -> HermesResult<()> {
        const KEY: &str = "TELEGRAM_ALLOWED_CHATS";
        let configured = self.file_entries.contains_key(KEY)
            || self.entries.contains_key(KEY)
            || (self.fallback_process_env && std::env::var_os(KEY).is_some());
        let value = self.get_respecting_empty(KEY);
        if configured
            && value
                .as_ref()
                .is_none_or(|value| telegram_chat_list_is_empty(value.as_str()))
        {
            return Err(HermesError::Config(format!(
                "{KEY} must contain at least one numeric Telegram chat ID when configured"
            )));
        }
        Ok(())
    }

    fn effective_entry(&self, key: &str) -> Option<&Zeroizing<String>> {
        self.file_entries.get(key).or_else(|| self.entries.get(key))
    }

    /// Retrieve a secret value wrapped in `Zeroizing<String>`.
    pub fn get(&self, key: &str) -> Option<Zeroizing<String>> {
        if let Some(val) = self.file_entries.get(key).filter(|value| !value.is_empty()) {
            return Some(val.clone());
        }
        if let Some(val) = self.captured_entry(key) {
            return Some(val);
        }
        if let Some(val) = self.entries.get(key).filter(|value| !value.is_empty()) {
            return Some(val.clone());
        }
        if self.fallback_process_env
            && let Ok(val) = std::env::var(key)
            && !val.is_empty()
        {
            return Some(Zeroizing::new(val));
        }
        None
    }

    /// Retrieve a value while preserving an explicitly configured empty string.
    ///
    /// A file-backed, interactively captured, or persistent entry present in
    /// this scope always wins, including an empty entry. Process-environment
    /// fallback is consulted only when the key is absent.
    pub fn get_respecting_empty(&self, key: &str) -> Option<Zeroizing<String>> {
        if let Some(value) = self.file_entries.get(key) {
            return Some(value.clone());
        }
        if let Some(value) = self.captured_entry(key) {
            return Some(value);
        }
        if let Some(value) = self.entries.get(key) {
            return Some(value.clone());
        }
        if self.fallback_process_env {
            return std::env::var(key).ok().map(Zeroizing::new);
        }
        None
    }

    /// One interactively captured value, when present.
    fn captured_entry(&self, key: &str) -> Option<Zeroizing<String>> {
        self.captured
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(key)
            .cloned()
    }

    /// Insert or update a value in memory, advancing its revision.
    ///
    /// Blank credentials are refused so a failed save cannot erase the previous
    /// key. Blank non-credential configuration values remain supported, and
    /// explicit credential deletion remains available through [`Self::remove`].
    pub fn set(&mut self, key: &str, value: impl Into<String>) -> HermesResult<()> {
        let key = validate_env_key(key)?;
        let value = Zeroizing::new(value.into());
        if is_credential_key(&key) {
            validate_secret_value(&key, &value)?;
        }
        self.set_zeroizing(key, value)
    }

    /// Insert one key and zeroizing value after validating its contents.
    ///
    /// NUL bytes are rejected before any in-memory entry is changed, matching
    /// the validation contract of [`Self::set`] and keeping invalid values out
    /// of the backing `.env` file. Credential stores validate blank values
    /// before calling this mutation barrier.
    fn set_zeroizing(&mut self, key: String, value: Zeroizing<String>) -> HermesResult<()> {
        if value.contains('\0') {
            return Err(HermesError::Validation(format!(
                "secret value for '{key}' must not contain NUL bytes"
            )));
        }
        self.captured
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&key);
        self.file_entries.remove(&key);
        self.advance_revision(&key);
        self.lent_keys.remove(&key);
        self.entries.insert(key, value);
        Ok(())
    }

    /// Store one nonblank value captured from an interactive skill-secret prompt.
    ///
    /// The value is persisted atomically to the profile `.env` file when this
    /// scope is file-backed, then exposed through [`Self::get`] for the skill
    /// and environment lookup path. Callers must never log the value; this
    /// method only reports validation and storage errors by key.
    pub fn set_captured(&self, key: &str, value: impl Into<String>) -> HermesResult<()> {
        let key = validate_env_key(key)?;
        let value = Zeroizing::new(value.into());
        validate_secret_value(&key, &value)?;
        if let Some(path) = self.path.clone() {
            let persisted = value.clone();
            Self::mutate_locked(&path, self.fallback_process_env, |scope| {
                scope.set_zeroizing(key.clone(), persisted)?;
                Ok((true, ()))
            })?;
        }
        self.captured
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(key, value);
        Ok(())
    }

    /// Remove a secret key from memory, retaining a revision tombstone.
    pub fn remove(&mut self, key: &str) -> bool {
        let removed_persistent = self.entries.remove(key).is_some();
        let removed_file = self.file_entries.remove(key).is_some();
        let removed_captured = self
            .captured
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(key)
            .is_some();
        let removed = removed_persistent || removed_file || removed_captured;
        if removed {
            self.advance_revision(key);
            self.refresh_lent_key(key);
        }
        removed
    }

    fn advance_revision(&mut self, key: &str) {
        let next = self
            .revisions
            .get(key)
            .copied()
            .unwrap_or(0)
            .saturating_add(1);
        self.revisions.insert(key.to_owned(), next);
    }

    fn current_revision(&self, key: &str) -> u64 {
        self.revisions.get(key).copied().unwrap_or(0)
    }

    /// List configured secret key names (never values).
    pub fn keys(&self) -> Vec<String> {
        let captured = self
            .captured
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.entries
            .keys()
            .chain(self.file_entries.keys())
            .chain(captured.keys())
            .cloned()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// Return the longest byte length among values (length >= 6) and encoded
    /// variants this scope may redact.
    ///
    /// Process-environment fallback values are included only when this scope
    /// permits that fallback, and only values long enough for text redaction.
    #[must_use]
    pub fn max_secret_len(&self) -> usize {
        let captured = self
            .captured
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let stored = self
            .entries
            .values()
            .chain(self.file_entries.values())
            .chain(captured.values())
            .filter(|value| value.len() >= 6)
            .flat_map(|value| secret_redaction_variants(value.as_str()))
            .map(|variant| variant.len())
            .fold(0, usize::max);
        drop(captured);
        if !self.fallback_process_env {
            return stored;
        }
        let from_process_env = KNOWN_ENV_SECRET_KEYS
            .iter()
            .filter_map(|key| std::env::var(key).ok().map(Zeroizing::new))
            .filter(|value| value.len() >= 6)
            .flat_map(|value| secret_redaction_variants(&value))
            .map(|variant| variant.len())
            .fold(0, usize::max);
        stored.max(from_process_env)
    }

    /// Return the longest continuation byte count among the raw and encoded
    /// variants for which `prefix` is a proper prefix.
    ///
    /// Streaming redaction uses this to discard exactly the secret-bearing
    /// tail that has not arrived yet. Checking every variant, not only the raw
    /// value, keeps a percent-encoded or base64-encoded form from leaving a
    /// suffix behind when it is longer than the raw form.
    #[must_use]
    pub fn max_secret_variant_continuation(&self, prefix: &str) -> Option<usize> {
        let captured = self
            .captured
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let continuation = self
            .entries
            .values()
            .chain(self.file_entries.values())
            .chain(captured.values())
            .flat_map(|value| secret_redaction_variants(value.as_str()))
            .filter(|variant| variant.len() > prefix.len() && variant.starts_with(prefix))
            .map(|variant| variant.len() - prefix.len())
            .max();
        drop(captured);
        if !self.fallback_process_env {
            return continuation;
        }
        let from_process_env = KNOWN_ENV_SECRET_KEYS
            .iter()
            .filter_map(|key| self.get_respecting_empty(key))
            .flat_map(|value| secret_redaction_variants(value.as_str()))
            .filter(|variant| variant.len() > prefix.len() && variant.starts_with(prefix))
            .map(|variant| variant.len() - prefix.len())
            .max();
        match (continuation, from_process_env) {
            (Some(stored), Some(environment)) => Some(stored.max(environment)),
            (stored, environment) => stored.or(environment),
        }
    }

    /// Clamp a streaming split point so no active secret value is bisected.
    ///
    /// A split is moved left to the start of a complete occurrence that would
    /// otherwise cross it, or to the start of a trailing prefix of a value that
    /// is still arriving. The returned index is always a UTF-8 character
    /// boundary and never exceeds the requested split point.
    #[must_use]
    pub fn clamp_split_for_secrets(&self, text: &str, split: usize) -> usize {
        let mut split = text.floor_char_boundary(split.min(text.len()));
        if split == 0 {
            return 0;
        }

        let captured = self
            .captured
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut values: Vec<Zeroizing<String>> = self
            .entries
            .values()
            .chain(self.file_entries.values())
            .chain(captured.values())
            .filter(|value| value.len() >= 6)
            .flat_map(|value| secret_redaction_variants(value.as_str()))
            .collect();
        drop(captured);
        if self.fallback_process_env {
            for key in KNOWN_ENV_SECRET_KEYS {
                if let Ok(value) = std::env::var(key).map(Zeroizing::new)
                    && value.len() >= 6
                {
                    values.extend(secret_redaction_variants(&value));
                }
            }
        }

        for secret in values {
            clamp_split_for_secret(text, &secret, &mut split);
            if split == 0 {
                break;
            }
        }
        split
    }

    /// Whether `haystack` contains any scoped or fallback secret value or a
    /// percent-encoded or base64-encoded variant of one.
    ///
    /// Every stored entry is checked regardless of length. With the process-environment
    /// fallback active, every known environment secret key is checked through
    /// [`Self::get_respecting_empty`], so an explicitly stored empty value
    /// suppresses the fallback instead of leaking it.
    #[must_use]
    pub fn contains_secret_bytes(&self, haystack: &[u8]) -> bool {
        let captured = self
            .captured
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let stored = self
            .entries
            .values()
            .chain(self.file_entries.values())
            .chain(captured.values())
            .any(|value| secret_value_occurs(haystack, value.as_str()));
        drop(captured);
        if stored {
            return true;
        }
        if !self.fallback_process_env {
            return false;
        }
        KNOWN_ENV_SECRET_KEYS.iter().any(|key| {
            self.get_respecting_empty(key)
                .is_some_and(|value| secret_value_occurs(haystack, value.as_str()))
        })
    }

    /// Persist effective persistent entries atomically to the owning `.env` file with `0600` permissions.
    ///
    /// Entries captured interactively in this process replace their persistent
    /// twins, and one `# hermes-secret-revision-v1:` line per tracked key
    /// carries the monotonic CAS revision, delete tombstones included. The
    /// rendered text is published through the shared atomic writer, so a
    /// symlinked `.env` path is refused and the replacement file is owner-only
    /// from its first byte.
    pub fn save_atomic(&self) -> HermesResult<()> {
        let Some(path) = &self.path else {
            return Err(HermesError::Config(
                "in-memory SecretScope has no file path".to_owned(),
            ));
        };
        self.validate_stored_telegram_chat_allowlist()?;
        let captured = self
            .captured
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut buf = Zeroizing::new(String::new());
        for (k, v) in self
            .entries
            .iter()
            .filter(|(key, _)| !captured.contains_key(*key))
        {
            buf.push_str(k);
            buf.push('=');
            buf.push_str(&quote_env_value(v));
            buf.push('\n');
        }
        for (k, v) in captured.iter() {
            buf.push_str(k);
            buf.push('=');
            buf.push_str(&quote_env_value(v));
            buf.push('\n');
        }
        drop(captured);
        for (key, revision) in &self.revisions {
            buf.push_str(SECRET_REVISION_PREFIX);
            buf.push_str(key);
            buf.push('=');
            buf.push_str(&revision.to_string());
            buf.push('\n');
        }
        if (buf.len() as u64) > MAX_ENV_FILE_BYTES {
            return Err(HermesError::Security(format!(
                ".env exceeds the {MAX_ENV_FILE_BYTES}-byte limit"
            )));
        }
        Self::write_env_file_atomic(path, buf.as_str())
    }

    /// Atomically publish `contents` at `path` with owner-only `0600` permissions.
    ///
    /// The temporary file is created directly with owner-only `0600` permissions
    /// (via [`std::fs::OpenOptions::create_new`] plus `mode(0o600)` on Unix) before
    /// any secret bytes are written, eliminating the `0644 -> 0600` umask race of
    /// create-then-chmod. File contents are synced before the rename, the parent
    /// directory is synced on Unix after publication, and a symlinked `.env` path
    /// is refused before anything is written.
    fn write_env_file_atomic(path: &Path, contents: &str) -> HermesResult<()> {
        match std::fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(HermesError::Security(format!(
                    "refusing symlink .env file: {}",
                    path.display()
                )));
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            crate::paths::ensure_private_dir(parent)?;
        }
        let tmp = path.with_extension(format!("env.tmp.{}", uuid::Uuid::new_v4()));
        let mut file = {
            #[cfg(unix)]
            use std::os::unix::fs::OpenOptionsExt as _;
            let mut options = std::fs::OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            options.mode(0o600);
            options.open(&tmp)?
        };
        let mut guard = crate::paths::TempFileGuard::new(&tmp);
        file.write_all(contents.as_bytes())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, path)?;
        guard.disarm();
        #[cfg(unix)]
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::File::open(parent)?.sync_all()?;
        }
        Ok(())
    }

    /// Return every distinct secret value (length >= 6) this scope redacts:
    /// both persistent and `<KEY>_FILE`-backed entries, longest first.
    ///
    /// A persistent value shadowed by a `<KEY>_FILE` mount is still returned,
    /// because [`Self::redact`] substitutes both - callers building an
    /// overlap-safe single-pass redactor must see the same complete surface,
    /// or the shadowed value's uncovered prefix could survive.
    #[must_use]
    pub fn redaction_values(&self) -> Vec<Zeroizing<String>> {
        let captured = self
            .captured
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut values: Vec<Zeroizing<String>> = self
            .entries
            .values()
            .chain(self.file_entries.values())
            .chain(captured.values())
            .filter(|value| value.len() >= 6)
            .cloned()
            .collect();
        drop(captured);
        values.sort_by(|left, right| {
            right
                .len()
                .cmp(&left.len())
                .then_with(|| left.as_str().cmp(right.as_str()))
        });
        values.dedup_by(|left, right| left.as_str() == right.as_str());
        values
    }

    /// Replace every known secret value (length >= 6) and its percent-encoded
    /// and base64-encoded variants in `text` with `[REDACTED]`.
    ///
    /// All match spans of all values are collected on the original input and
    /// coalesced into maximal covered intervals in a single pass, so partially
    /// overlapping secrets - one value covering the tail of another - cannot
    /// leak an uncovered remainder, and a short secret can never match inside
    /// an already-emitted `[REDACTED]` placeholder.
    ///
    /// When this scope was loaded with `fallback_process_env`, the current values of
    /// well-known environment secret keys (provider and gateway API keys, webhook
    /// secrets, search API keys) are redacted as well, since the fallback could
    /// resolve them for callers.
    pub fn redact(&self, text: &str) -> String {
        redact_spans(text, &self.redaction_spans(text))
    }

    /// Return the byte spans of every known secret value and encoded variant in `text`.
    ///
    /// Spans are sorted by their start and end offsets and are valid UTF-8 boundaries
    /// in the original input. Overlapping spans are retained so callers can combine
    /// them with matches from other detectors before rendering replacements.
    #[must_use]
    pub fn redaction_spans(&self, text: &str) -> Vec<(usize, usize)> {
        self.redaction_spans_with_env(text, |key| std::env::var(key).ok().map(Zeroizing::new))
    }

    #[cfg(test)]
    fn redact_with_env<F>(&self, text: &str, env: F) -> String
    where
        F: Fn(&str) -> Option<Zeroizing<String>>,
    {
        redact_spans(text, &self.redaction_spans_with_env(text, env))
    }

    fn redaction_spans_with_env<F>(&self, text: &str, env: F) -> Vec<(usize, usize)>
    where
        F: Fn(&str) -> Option<Zeroizing<String>>,
    {
        let mut values: Vec<Zeroizing<String>> = self
            .redaction_values()
            .into_iter()
            .flat_map(|value| secret_redaction_variants(value.as_str()))
            .collect();
        if self.fallback_process_env {
            for key in KNOWN_ENV_SECRET_KEYS {
                if let Some(value) = env(key)
                    && value.len() >= 6
                {
                    values.extend(secret_redaction_variants(&value));
                }
            }
        }
        values.sort_by(|left, right| {
            right
                .len()
                .cmp(&left.len())
                .then_with(|| left.as_str().cmp(right.as_str()))
        });
        values.dedup_by(|left, right| left.as_str() == right.as_str());
        secret_redaction_spans(text, &values)
    }
}

/// Collect every occurrence of `values` against the original input.
///
/// Overlapping occurrences coalesce into clusters during scanning, bounding the
/// collected spans by the number of separated match clusters rather than by the
/// number of byte offsets. The returned spans are sorted by start and end.
fn secret_redaction_spans(text: &str, values: &[Zeroizing<String>]) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for value in values {
        if value.is_empty() {
            continue;
        }
        let mut cluster: Option<(usize, usize)> = None;
        let mut cursor = 0_usize;
        while let Some(found) = text
            .get(cursor..)
            .and_then(|rest| rest.find(value.as_str()))
        {
            let start = cursor + found;
            let Some(end) = start.checked_add(value.len()) else {
                break;
            };
            match cluster {
                Some((cluster_start, cluster_end)) if start < cluster_end => {
                    cluster = Some((cluster_start, cluster_end.max(end)));
                }
                _ => {
                    if let Some(span) = cluster.take() {
                        spans.push(span);
                    }
                    cluster = Some((start, end));
                }
            }
            // Advance one character so self-overlapping values contribute every
            // match while the cursor remains on a UTF-8 boundary.
            let advance = text[start..].chars().next().map_or(1, char::len_utf8);
            cursor = start.saturating_add(advance);
        }
        if let Some(span) = cluster.take() {
            spans.push(span);
        }
    }
    spans.sort_unstable();
    spans
}

/// Replace the union of sorted secret spans with maximal redacted intervals.
fn redact_spans(text: &str, spans: &[(usize, usize)]) -> String {
    if spans.is_empty() {
        return text.to_owned();
    }
    let mut rendered = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    let mut pending: Option<(usize, usize)> = None;
    for &(start, end) in spans {
        match pending {
            Some((pending_start, pending_end)) if start < pending_end => {
                pending = Some((pending_start, pending_end.max(end)));
            }
            _ => {
                if let Some((pending_start, pending_end)) = pending.take() {
                    if let Some(kept) = text.get(cursor..pending_start) {
                        rendered.push_str(kept);
                    }
                    rendered.push_str("[REDACTED]");
                    cursor = pending_end;
                }
                pending = Some((start, end));
            }
        }
    }
    if let Some((pending_start, pending_end)) = pending.take() {
        if let Some(kept) = text.get(cursor..pending_start) {
            rendered.push_str(kept);
        }
        rendered.push_str("[REDACTED]");
        cursor = pending_end;
    }
    if let Some(tail) = text.get(cursor..) {
        rendered.push_str(tail);
    }
    rendered
}

/// Move `split` left when `secret` would otherwise be bisected by it.
///
/// Overlapping complete matches are detected without allocating a prefix table,
/// and the longest prefix of `secret` that is a suffix of `text` covers a value
/// that is still arriving.
fn clamp_split_for_secret(text: &str, secret: &str, split: &mut usize) {
    if secret.is_empty() {
        return;
    }

    let mut cursor = 0_usize;
    while let Some(found) = text.get(cursor..).and_then(|rest| rest.find(secret)) {
        let start = cursor + found;
        let Some(end) = start.checked_add(secret.len()) else {
            break;
        };
        if start < *split && end > *split {
            *split = start;
        }
        let advance = text[start..].chars().next().map_or(1, char::len_utf8);
        cursor = start.saturating_add(advance);
    }

    let suffix_start = text.ceil_char_boundary(text.len().saturating_sub(secret.len()));
    let candidate = text.get(suffix_start..).and_then(|tail| {
        tail.char_indices().find_map(|(offset, _)| {
            let index = suffix_start + offset;
            let suffix = text.get(index..)?;
            (suffix.len() <= secret.len() && secret.starts_with(suffix)).then_some(index)
        })
    });
    if let Some(candidate) = candidate
        && candidate < *split
    {
        *split = candidate;
    }
}

fn secret_value_occurs(haystack: &[u8], secret: &str) -> bool {
    secret_redaction_variants(secret)
        .iter()
        .any(|variant| contains_byte_slice(haystack, variant.as_bytes()))
}

/// Return a secret's raw form plus the common encodings that can appear in
/// URLs, form bodies, JSON payloads, and logs.
///
/// Variants are ordered longest-first so redaction cannot leave a shorter
/// encoded prefix behind after a longer match has already been replaced.
fn secret_redaction_variants(secret: &str) -> Vec<Zeroizing<String>> {
    if secret.is_empty() {
        return Vec::new();
    }

    let mut variants = Vec::with_capacity(7);
    variants.push(Zeroizing::new(secret.to_owned()));
    variants.push(percent_encode_secret(secret, true));
    variants.push(percent_encode_secret(secret, false));
    variants.extend([
        base64_encode_secret(secret, false, true),
        base64_encode_secret(secret, false, false),
        base64_encode_secret(secret, true, true),
        base64_encode_secret(secret, true, false),
    ]);

    variants.sort_by(|left, right| {
        right
            .len()
            .cmp(&left.len())
            .then_with(|| left.as_str().cmp(right.as_str()))
    });
    variants.dedup_by(|left, right| left.as_str() == right.as_str());
    variants
}

fn percent_encode_secret(value: &str, uppercase: bool) -> Zeroizing<String> {
    const UPPER_HEX: &[u8; 16] = b"0123456789ABCDEF";
    const LOWER_HEX: &[u8; 16] = b"0123456789abcdef";
    let hex = if uppercase { UPPER_HEX } else { LOWER_HEX };
    let mut encoded = Zeroizing::new(String::with_capacity(value.len()));
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            encoded.push(char::from(byte));
        } else {
            encoded.push('%');
            encoded.push(char::from(hex[usize::from(byte >> 4)]));
            encoded.push(char::from(hex[usize::from(byte & 0x0f)]));
        }
    }
    encoded
}

fn base64_encode_secret(value: &str, url_safe: bool, padding: bool) -> Zeroizing<String> {
    const STANDARD: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const URL_SAFE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let table = if url_safe { URL_SAFE } else { STANDARD };
    let bytes = value.as_bytes();
    let mut encoded = Zeroizing::new(String::with_capacity(
        bytes
            .len()
            .saturating_mul(4)
            .saturating_div(3)
            .saturating_add(4),
    ));

    for chunk in bytes.chunks(3) {
        let Some((&first, rest)) = chunk.split_first() else {
            continue;
        };
        let second = rest.first().copied();
        let third = rest.get(1).copied();

        encoded.push(char::from(table[usize::from(first >> 2)]));
        let second_sextet = (first & 0x03) << 4;
        if let Some(second) = second {
            encoded.push(char::from(
                table[usize::from(second_sextet | (second >> 4))],
            ));
            let third_sextet = (second & 0x0f) << 2;
            if let Some(third) = third {
                encoded.push(char::from(table[usize::from(third_sextet | (third >> 6))]));
                encoded.push(char::from(table[usize::from(third & 0x3f)]));
            } else {
                encoded.push(char::from(table[usize::from(third_sextet)]));
                if padding {
                    encoded.push('=');
                }
            }
        } else {
            encoded.push(char::from(table[usize::from(second_sextet)]));
            if padding {
                encoded.push_str("==");
            }
        }
    }

    encoded
}

fn contains_byte_slice(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack.len() >= needle.len()
        && haystack
            .windows(needle.len())
            .any(|window| window == needle)
}

/// Ownership level requested for a secret-store mutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SecretLevel {
    /// The single agent profile bound to the store.
    Agent,
    /// The profile owner's shared secrets.
    Owner,
    /// Tenant-wide shared secrets.
    Tenant,
}

/// Object-safe interface exposed by a store permanently bound to one profile.
///
/// Keys are environment-variable identifiers, never paths. Implementations do
/// not accept caller-supplied scope identifiers or fall back to another store.
pub trait SecretStore: Send + Sync {
    /// Read one key from the bound profile.
    fn get(&self, name: &str) -> HermesResult<Option<Zeroizing<String>>>;

    /// Read a key's current revision, or `None` when the key is absent.
    fn revision(&self, name: &str) -> HermesResult<Option<u64>>;

    /// Read a key's monotonic CAS revision, including delete tombstones (`0` if never written).
    fn current_revision(&self, name: &str) -> HermesResult<u64>;

    /// List key names visible in the bound profile, sorted and unique.
    fn names(&self) -> HermesResult<Vec<String>>;

    /// Create or replace a key at `level` in the bound profile.
    fn set(&self, name: &str, value: Zeroizing<String>, level: SecretLevel) -> HermesResult<()>;

    /// Replace a key when `expected_revision` still matches and return its new revision.
    /// Passing `None` performs a legacy write that still advances the revision.
    fn set_with_revision(
        &self,
        name: &str,
        value: Zeroizing<String>,
        level: SecretLevel,
        expected_revision: Option<u64>,
    ) -> HermesResult<u64>;

    /// Delete a key at `level`, returning whether this store contained it.
    fn delete(&self, name: &str, level: SecretLevel) -> HermesResult<bool>;
}

pub(crate) struct FileMutationGuard<'a> {
    lock_file: std::fs::File,
    _process_guard: Option<MutexGuard<'a, ()>>,
}

impl Drop for FileMutationGuard<'_> {
    fn drop(&mut self) {
        let _ = self.lock_file.unlock();
    }
}

/// Acquire the process-local path mutex and the OS advisory lock on `<path>.lock`.
///
/// The returned guard keeps both locks held until it is dropped. The lock file is
/// opened without following symlinks, checked to be a regular file, and forced to
/// owner-only permissions before the advisory lock is taken.
fn acquire_file_mutation_lock<'a>(
    process_lock: Option<&'a Mutex<()>>,
    path: &Path,
) -> HermesResult<FileMutationGuard<'a>> {
    let process_guard = process_lock.map(|lock| match lock.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    });
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        crate::paths::ensure_private_dir(parent)?;
    }
    let mut lock_path = path.as_os_str().to_os_string();
    lock_path.push(".lock");
    let lock_path = PathBuf::from(lock_path);
    #[cfg(unix)]
    let lock_file = open_private_lock_file(&lock_path)?;
    #[cfg(not(unix))]
    let lock_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)?;
    if !lock_file.metadata()?.is_file() {
        return Err(HermesError::Security(
            "secret mutation lock is not a regular file".to_owned(),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        lock_file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    lock_file.lock()?;
    Ok(FileMutationGuard {
        lock_file,
        _process_guard: process_guard,
    })
}

/// Acquire only the OS advisory lock on `<path>.lock`.
///
/// The returned guard keeps the lock held until it is dropped, so a concurrent
/// writer in another process cannot interleave its read and save with this
/// one. The caller holds any process-local mutex separately.
pub(crate) fn acquire_file_os_lock(path: &Path) -> HermesResult<FileMutationGuard<'static>> {
    acquire_file_mutation_lock(None, path)
}

/// A profile-pinned view of a [`SecretScope`].
///
/// Clones share only the exact scope from which they were created. Reads never
/// consult process-environment fallback, and every mutation is validated,
/// persisted before becoming visible, and confined to the same backing scope.
#[derive(Clone)]
pub struct ScopeBoundSecretStore {
    scope: Arc<RwLock<SecretScope>>,
    file_mutation_lock: Option<Arc<Mutex<()>>>,
    file_mutation_path: Option<PathBuf>,
}

impl fmt::Debug for ScopeBoundSecretStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let scope = self.read_scope();
        f.debug_struct("ScopeBoundSecretStore")
            .field("path", &scope.path)
            .field("keys", &scope.keys())
            .finish()
    }
}

impl ScopeBoundSecretStore {
    fn from_scope(scope: SecretScope) -> Self {
        let file_mutation_lock = scope.path.as_deref().map(file_mutation_lock);
        let file_mutation_path = scope.path.clone();
        Self {
            scope: Arc::new(RwLock::new(scope)),
            file_mutation_lock,
            file_mutation_path,
        }
    }

    fn read_scope(&self) -> RwLockReadGuard<'_, SecretScope> {
        match self.scope.read() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn write_scope(&self) -> RwLockWriteGuard<'_, SecretScope> {
        match self.scope.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn lock_file_mutation(&self) -> HermesResult<Option<FileMutationGuard<'_>>> {
        let Some(process_lock) = self.file_mutation_lock.as_deref() else {
            return Ok(None);
        };
        let path = self.file_mutation_path.as_deref().ok_or_else(|| {
            HermesError::Config("file-backed secret store has no mutation lock path".to_owned())
        })?;
        acquire_file_mutation_lock(Some(process_lock), path).map(Some)
    }

    fn latest_scope(scope: &SecretScope) -> HermesResult<SecretScope> {
        match scope.path.as_deref() {
            Some(path) => SecretScope::load(path, false),
            None => Ok(scope.clone()),
        }
    }

    fn refresh_if_file_backed(scope: &mut SecretScope) -> HermesResult<()> {
        if scope.path.is_some() {
            *scope = Self::latest_scope(scope)?;
        }
        Ok(())
    }
}

impl SecretStore for ScopeBoundSecretStore {
    fn get(&self, name: &str) -> HermesResult<Option<Zeroizing<String>>> {
        let key = validate_env_key(name)?;
        if self.file_mutation_lock.is_some() {
            let mut scope = self.write_scope();
            let _file_guard = self.lock_file_mutation()?;
            Self::refresh_if_file_backed(&mut scope)?;
            return Ok(scope
                .effective_entry(&key)
                .filter(|value| !value.is_empty())
                .cloned());
        }
        let scope = self.read_scope();
        Ok(scope
            .effective_entry(&key)
            .filter(|value| !value.is_empty())
            .cloned())
    }

    fn revision(&self, name: &str) -> HermesResult<Option<u64>> {
        let key = validate_env_key(name)?;
        let mut scope = self.write_scope();
        let _file_guard = self.lock_file_mutation()?;
        Self::refresh_if_file_backed(&mut scope)?;
        Ok(scope
            .entries
            .contains_key(&key)
            .then(|| scope.current_revision(&key)))
    }

    fn current_revision(&self, name: &str) -> HermesResult<u64> {
        let key = validate_env_key(name)?;
        let mut scope = self.write_scope();
        let _file_guard = self.lock_file_mutation()?;
        Self::refresh_if_file_backed(&mut scope)?;
        Ok(scope.current_revision(&key))
    }

    fn names(&self) -> HermesResult<Vec<String>> {
        if self.file_mutation_lock.is_some() {
            let mut scope = self.write_scope();
            let _file_guard = self.lock_file_mutation()?;
            Self::refresh_if_file_backed(&mut scope)?;
            return Ok(scope.keys());
        }
        Ok(self.read_scope().keys())
    }

    fn set(&self, name: &str, value: Zeroizing<String>, level: SecretLevel) -> HermesResult<()> {
        self.set_with_revision(name, value, level, None).map(|_| ())
    }

    fn set_with_revision(
        &self,
        name: &str,
        value: Zeroizing<String>,
        level: SecretLevel,
        expected_revision: Option<u64>,
    ) -> HermesResult<u64> {
        require_agent_level(level)?;
        let key = validate_env_key(name)?;
        if value.trim().is_empty() {
            return Err(HermesError::Validation(format!(
                "refusing to save a blank value for secret '{key}'; remove the key instead of overwriting it with an empty value"
            )));
        }
        let mut scope = self.write_scope();
        let _file_guard = self.lock_file_mutation()?;
        let mut next = Self::latest_scope(&scope)?;
        let current_revision = next.current_revision(&key);
        if expected_revision.is_some_and(|expected| expected != current_revision) {
            return Err(HermesError::Conflict(format!(
                "secret '{key}' changed before the edit; re-read it before saving"
            )));
        }
        next.set_zeroizing(key.clone(), value)?;
        let new_revision = next.current_revision(&key);
        persist_mutation(&next, "set", &key)?;
        *scope = next;
        Ok(new_revision)
    }

    fn delete(&self, name: &str, level: SecretLevel) -> HermesResult<bool> {
        require_agent_level(level)?;
        let key = validate_env_key(name)?;
        let mut scope = self.write_scope();
        let _file_guard = self.lock_file_mutation()?;
        let mut next = Self::latest_scope(&scope)?;
        let removed = next.remove(&key);
        if !removed {
            *scope = next;
            return Ok(false);
        }
        persist_mutation(&next, "delete", &key)?;
        *scope = next;
        Ok(true)
    }
}

/// Local file-backed storage for exactly one profile's `.env` file.
#[derive(Debug, Clone)]
pub struct LocalSecretStore {
    bound: ScopeBoundSecretStore,
}

impl LocalSecretStore {
    /// Open `env_path` without inheriting secrets from process environment.
    pub fn load(env_path: &Path) -> HermesResult<Self> {
        Ok(Self::from_scope(SecretScope::load(env_path, false)?))
    }

    /// Create an isolated in-memory local store.
    pub fn in_memory() -> Self {
        Self::from_scope(SecretScope::in_memory())
    }

    /// Bind an existing scope without permitting later scope changes.
    pub fn from_scope(scope: SecretScope) -> Self {
        Self {
            bound: ScopeBoundSecretStore::from_scope(scope),
        }
    }

    /// Return another handle pinned to this same profile.
    pub fn bind(&self) -> ScopeBoundSecretStore {
        self.bound.clone()
    }
}

impl SecretStore for LocalSecretStore {
    fn get(&self, name: &str) -> HermesResult<Option<Zeroizing<String>>> {
        self.bound.get(name)
    }

    fn revision(&self, name: &str) -> HermesResult<Option<u64>> {
        self.bound.revision(name)
    }

    fn current_revision(&self, name: &str) -> HermesResult<u64> {
        self.bound.current_revision(name)
    }

    fn names(&self) -> HermesResult<Vec<String>> {
        self.bound.names()
    }

    fn set(&self, name: &str, value: Zeroizing<String>, level: SecretLevel) -> HermesResult<()> {
        self.bound.set(name, value, level)
    }

    fn set_with_revision(
        &self,
        name: &str,
        value: Zeroizing<String>,
        level: SecretLevel,
        expected_revision: Option<u64>,
    ) -> HermesResult<u64> {
        self.bound
            .set_with_revision(name, value, level, expected_revision)
    }

    fn delete(&self, name: &str, level: SecretLevel) -> HermesResult<bool> {
        self.bound.delete(name, level)
    }
}

/// Backend registered for exclusive, named secret-store selection.
pub trait SecretStoreProvider: Send + Sync {
    /// Stable, short provider identifier.
    fn name(&self) -> &str;

    /// Check local prerequisites without performing network operations.
    fn is_available(&self) -> bool {
        true
    }

    /// Levels supported by this backend.
    fn levels(&self) -> &'static [SecretLevel] {
        &[SecretLevel::Agent]
    }

    /// Verify tenant/profile isolation before a handle can be opened.
    fn assert_isolating(&self) -> HermesResult<()>;

    /// Open a store pinned to `profile_home`.
    fn open(&self, profile_home: &Path) -> HermesResult<ScopeBoundSecretStore>;
}

/// Built-in provider for profile-local `.env` storage.
#[derive(Debug, Clone, Copy, Default)]
pub struct LocalSecretStoreProvider;

impl SecretStoreProvider for LocalSecretStoreProvider {
    fn name(&self) -> &'static str {
        "local"
    }

    fn assert_isolating(&self) -> HermesResult<()> {
        Ok(())
    }

    fn open(&self, profile_home: &Path) -> HermesResult<ScopeBoundSecretStore> {
        Ok(LocalSecretStore::load(&profile_home.join(".env"))?.bind())
    }
}

fn open_env_file(path: &Path) -> std::io::Result<std::fs::File> {
    crate::paths::open_readonly_nofollow(path)
}

#[cfg(unix)]
fn open_private_lock_file(path: &Path) -> HermesResult<std::fs::File> {
    if let Some((file, _metadata)) =
        crate::paths::open_regular_nofollow(path, ".env mutation lock", false)?
    {
        return Ok(file);
    }
    match crate::paths::write_private_new(path, b"") {
        Ok(()) => {}
        Err(HermesError::Io(error)) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error),
    }
    crate::paths::open_regular_nofollow(path, ".env mutation lock", false)?
        .map(|(file, _metadata)| file)
        .ok_or_else(|| {
            HermesError::Security(".env mutation lock disappeared while being opened".to_owned())
        })
}

fn lexically_normalize(path: &Path) -> PathBuf {
    use std::path::Component;

    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => match normalized.components().next_back() {
                Some(Component::Normal(_)) => {
                    normalized.pop();
                }
                Some(Component::RootDir | Component::Prefix(_)) => {}
                None | Some(Component::ParentDir | Component::CurDir) => {
                    normalized.push(Component::ParentDir.as_os_str());
                }
            },
            Component::Prefix(_) | Component::RootDir | Component::Normal(_) => {
                normalized.push(component.as_os_str());
            }
        }
    }
    normalized
}

fn reject_symlink_path_or_parent(path: &Path) -> HermesResult<()> {
    use std::path::Component;

    let (anchor, tail) = crate::paths::split_trusted_os_prefix(path);
    let mut current = anchor;
    for component in tail.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir | Component::Prefix(_) | Component::RootDir => {
                current.push(component.as_os_str());
            }
            Component::Normal(part) => {
                current.push(part);
                match std::fs::symlink_metadata(&current) {
                    Ok(meta) if meta.file_type().is_symlink() => {
                        let kind = if current == path {
                            ".env file"
                        } else {
                            "ancestor directory for .env file"
                        };
                        return Err(HermesError::Security(format!(
                            "refusing symlink {kind}: {}",
                            current.display()
                        )));
                    }
                    Ok(_) => {}
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => break,
                    Err(err) => return Err(err.into()),
                }
            }
        }
    }
    Ok(())
}

fn canonical_lock_key(path: &Path) -> PathBuf {
    use std::path::Component;

    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
    };
    if let Ok(canonical) = std::fs::canonicalize(&absolute) {
        return canonical;
    }
    let mut resolved = PathBuf::new();
    let mut missing_prefix = false;
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !missing_prefix {
                    let candidate = resolved.join(component.as_os_str());
                    if let Ok(canonical) = std::fs::canonicalize(&candidate) {
                        resolved = canonical;
                        continue;
                    }
                    missing_prefix = true;
                }
                if !matches!(
                    resolved.components().next_back(),
                    None | Some(Component::RootDir | Component::Prefix(_))
                ) {
                    resolved.pop();
                    if let Ok(canonical) = std::fs::canonicalize(&resolved) {
                        resolved = canonical;
                        missing_prefix = false;
                    }
                }
            }
            Component::Prefix(_) | Component::RootDir => {
                resolved.push(component.as_os_str());
            }
            Component::Normal(segment) => {
                resolved.push(segment);
                if !missing_prefix {
                    if let Ok(canonical) = std::fs::canonicalize(&resolved) {
                        resolved = canonical;
                    } else {
                        missing_prefix = true;
                    }
                }
            }
        }
    }
    resolved
}

fn file_mutation_lock(path: &Path) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<BTreeMap<PathBuf, Weak<Mutex<()>>>>> = OnceLock::new();
    let key = canonical_lock_key(path);
    let locks = LOCKS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut locks = match locks.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    locks.retain(|_, lock| lock.strong_count() > 0);
    if let Some(lock) = locks.get(&key).and_then(Weak::upgrade) {
        return lock;
    }
    let lock = Arc::new(Mutex::new(()));
    locks.insert(key, Arc::downgrade(&lock));
    lock
}

fn require_agent_level(level: SecretLevel) -> HermesResult<()> {
    if level == SecretLevel::Agent {
        Ok(())
    } else {
        Err(HermesError::Security(
            "the local secret store holds the agent level only".to_owned(),
        ))
    }
}

fn persist_mutation(scope: &SecretScope, operation: &str, key: &str) -> HermesResult<()> {
    if scope.path.is_some() {
        scope.save_atomic().map_err(|_| {
            HermesError::Storage(format!("credential write failed: {operation} {key}"))
        })?;
    }
    Ok(())
}

fn telegram_chat_list_is_empty(value: &str) -> bool {
    let mut count = 0_usize;
    for chat in value
        .split(',')
        .map(str::trim)
        .filter(|chat| !chat.is_empty())
    {
        if chat.parse::<i64>().is_err() {
            return true;
        }
        count += 1;
    }
    count == 0
}

/// Re-read an owner-only `<KEY>_FILE` mount into zeroizing memory.
///
/// This performs the same size, regular-file, UTF-8, and permission checks as startup
/// file-secret loading and never puts the value in an error.
pub fn read_file_backed_secret(path: &Path, key: &str) -> HermesResult<Zeroizing<String>> {
    read_secret_file(path, key)
}

fn read_secret_file(path: &Path, key: &str) -> HermesResult<Zeroizing<String>> {
    #[cfg(unix)]
    let allow_insecure_env_perms =
        std::env::var_os("HERMES_ALLOW_INSECURE_ENV_PERMS").is_some_and(|value| value == "1");
    #[cfg(not(unix))]
    let allow_insecure_env_perms = false;
    read_secret_file_with_permissions(path, key, allow_insecure_env_perms)
}

fn read_secret_file_with_permissions(
    path: &Path,
    key: &str,
    allow_insecure_env_perms: bool,
) -> HermesResult<Zeroizing<String>> {
    #[cfg(not(unix))]
    let _ = allow_insecure_env_perms;
    if path.as_os_str().is_empty() {
        return Err(HermesError::Validation(format!(
            "{key}_FILE must name a nonempty path"
        )));
    }
    let lmeta = std::fs::symlink_metadata(path)
        .map_err(|error| HermesError::Config(format!("cannot read {key}_FILE: {error}")))?;
    if lmeta.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink {key}_FILE"
        )));
    }
    if !lmeta.is_file() {
        return Err(HermesError::Security(format!(
            "{key}_FILE is not a regular file"
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        if lmeta.permissions().mode() & 0o400 == 0 {
            return Err(HermesError::Security(format!(
                "{key}_FILE must be owner-readable"
            )));
        }
    }
    let file = open_env_file(path).map_err(|error| {
        HermesError::Security(format!("cannot safely open {key}_FILE: {error}"))
    })?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(HermesError::Security(format!(
            "{key}_FILE is not a regular file"
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        if (metadata.dev(), metadata.ino()) != (lmeta.dev(), lmeta.ino()) {
            return Err(HermesError::Security(format!(
                "{key}_FILE changed while it was being opened"
            )));
        }
        let mode = metadata.mode() & 0o777;
        if mode & 0o400 == 0 {
            return Err(HermesError::Security(format!(
                "{key}_FILE must be owner-readable"
            )));
        }
        if mode & 0o077 != 0 && !allow_insecure_env_perms {
            return Err(HermesError::Security(format!(
                "{key}_FILE permissions are too open (mode {mode:o}); use 0600 or set HERMES_ALLOW_INSECURE_ENV_PERMS=1"
            )));
        }
    }
    if metadata.len() > MAX_SECRET_FILE_BYTES {
        return Err(HermesError::Security(format!(
            "{key}_FILE exceeds the {MAX_SECRET_FILE_BYTES}-byte limit"
        )));
    }
    let mut bytes = Zeroizing::new(Vec::new());
    file.take(MAX_SECRET_FILE_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_SECRET_FILE_BYTES {
        return Err(HermesError::Security(format!(
            "{key}_FILE exceeded the {MAX_SECRET_FILE_BYTES}-byte limit while reading"
        )));
    }
    std::str::from_utf8(bytes.as_slice())
        .map_err(|_| HermesError::Validation(format!("{key}_FILE must contain valid UTF-8")))?;
    let mut value =
        Zeroizing::new(String::from_utf8(std::mem::take(&mut *bytes)).map_err(|_| {
            HermesError::Validation(format!("{key}_FILE must contain valid UTF-8"))
        })?);
    let trimmed_len = value.trim_end_matches(['\r', '\n']).len();
    value.truncate(trimmed_len);
    if key == "TELEGRAM_ALLOWED_CHATS" && telegram_chat_list_is_empty(value.as_str()) {
        return Err(HermesError::Config(format!(
            "{key}_FILE must not be empty and must contain only numeric Telegram chat IDs"
        )));
    }
    if value.contains('\0') {
        return Err(HermesError::Security(format!(
            "{key}_FILE must not contain NUL bytes"
        )));
    }
    Ok(value)
}

/// Whether a scope key holds a credential rather than optional configuration.
fn is_credential_key(key: &str) -> bool {
    let key = key.to_ascii_uppercase();
    is_known_env_secret_key(&key)
        || matches!(key.as_str(), "TOKEN" | "PASSWORD" | "SECRET" | "API_KEY")
        || [
            "_API_KEY",
            "_TOKEN",
            "_SECRET",
            "_PASSWORD",
            "_PASS",
            "_BEARER",
            "_CREDENTIALS",
        ]
        .iter()
        .any(|suffix| key.ends_with(suffix))
}

/// Validate a credential before any in-memory or persistent mutation.
fn validate_secret_value(key: &str, value: &str) -> HermesResult<()> {
    if value.trim().is_empty() {
        return Err(HermesError::Validation(format!(
            "refusing to save a blank value for secret '{key}'; remove the key instead of overwriting it with an empty value"
        )));
    }
    if value.contains('\0') {
        return Err(HermesError::Validation(format!(
            "secret value for '{key}' must not contain NUL bytes"
        )));
    }
    Ok(())
}

fn validate_env_key(raw: &str) -> HermesResult<String> {
    const RULE: &str = "secret key must match [A-Za-z_][A-Za-z0-9_]* and be 1..=128 bytes";
    let Some((first, rest)) = raw.as_bytes().split_first() else {
        return Err(HermesError::Validation(RULE.to_owned()));
    };
    if raw.len() > 128
        || !(first.is_ascii_alphabetic() || *first == b'_')
        || !rest
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
    {
        return Err(HermesError::Validation(RULE.to_owned()));
    }
    Ok(raw.to_owned())
}

fn unquote_env_value(raw: &str) -> Zeroizing<String> {
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        return unescape_env_value(&raw[1..raw.len() - 1]);
    }
    if raw.len() >= 2 && raw.starts_with('\'') && raw.ends_with('\'') {
        return Zeroizing::new(raw[1..raw.len() - 1].to_owned());
    }
    Zeroizing::new(raw.to_owned())
}

/// Unescape a quoted `.env` value in a single left-to-right character pass.
///
/// Recognized sequences: `\\` -> `\`, `\n` -> newline, `\r` -> CR, `\t` -> tab,
/// `\"` -> `"`, `\$` -> `$`, `` \` `` -> `` ` ``. Any other sequence is preserved
/// verbatim. A single pass means a literal `\\n` (escaped backslash followed by
/// `n`) correctly yields the two characters `\n` instead of an
/// escaped-backslash-plus-newline.
fn unescape_env_value(inner: &str) -> Zeroizing<String> {
    let mut out = Zeroizing::new(String::with_capacity(inner.len()));
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('\\') | None => out.push('\\'),
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some('"') => out.push('"'),
            Some('$') => out.push('$'),
            Some('`') => out.push('`'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
        }
    }
    out
}

/// Characters a sourcing shell (`set -a; . file`) acts on outside quotes: it
/// expands `$NAME` and `` `...` ``, tilde-expands a leading `~`, word-splits
/// on the rest, and runs `$(...)` and `` `...` ``. A value carrying any of
/// them takes the single-quote form, which every reader of the file keeps
/// byte-exact.
const SHELL_ACTIVE_CHARS: &[char] = &['$', '`', '~', ';', '&', '|', '<', '>', '(', ')'];

/// Whether a shell sourcing the `.env` file would expand, split, or run part of
/// `value`, and single quotes keep it byte-exact for the shell and for this
/// loader alike.
///
/// A `${NAME}` / `${NAME:-default}` template is kept out of them: a shell not
/// inside single quotes expands it, and this loader reads it verbatim either
/// way, so quoting would only hide the template from the shell. A value
/// holding such a span therefore never takes the single-quote form; when
/// shell-active text also sits outside the span it takes the double-quote
/// form instead. A value holding a single quote cannot take them, and a value
/// whose backslashes the readers
/// read differently (dotenv dialects unescape `\\` and `\'` inside single quotes
/// while a shell does not) keeps the caller's double-quote form. Line breaks
/// keep it too: this loader reads the file line by line, so a raw break inside
/// single quotes would split the entry instead of staying in the value. The
/// double-quote form those values take escapes every `$` and backtick that is
/// not part of a template span, so the shell reads the value byte-exact there
/// instead of expanding or running part of it.
fn takes_literal_env_quotes(value: &str) -> bool {
    if value.contains('\'')
        || value.contains("\\\\")
        || value.ends_with('\\')
        || value.contains(['\n', '\r'])
    {
        return false;
    }
    if has_expanding_env_template(value) {
        // The span must stay expandable for a sourcing shell, so the value
        // keeps the bare or double-quote form, where the span stays verbatim
        // while the escaping keeps the text around it inert.
        return false;
    }
    let without_templates = strip_env_templates(value);
    if value
        .chars()
        .any(|ch| ch == '#' || ch == '"' || ch.is_whitespace())
    {
        // The value takes the double-quote form anyway, where only `$` and a
        // backtick act on the text.
        without_templates.chars().any(|ch| ch == '$' || ch == '`')
    } else if value.contains("\\${") {
        // Unquoted, the shell reads a plain dollar here, not a template.
        true
    } else {
        without_templates
            .chars()
            .any(|ch| SHELL_ACTIVE_CHARS.contains(&ch))
    }
}

/// Remove every `${NAME}` / `${NAME:-default}` template a shell expands outside
/// single quotes, leaving all other text untouched.
///
/// A default stops at the characters that would end it for one of the readers
/// (`}`, `$`, a backtick, quotes, a backslash, `~`, `<`, `>`), so text such as
/// `${BASE:-<(id)}` stays whole and its `$` keeps the value quoted, and a raw
/// line break makes the whole `${...}` text a non-span so no physical line
/// ever splits. The copy
/// carries secret bytes, so it is wiped on drop.
fn strip_env_templates(value: &str) -> Zeroizing<String> {
    let bytes = value.as_bytes();
    let mut out = Zeroizing::new(String::with_capacity(value.len()));
    let mut index = 0usize;
    while index < bytes.len() {
        let Some(offset) = value[index..].find("${") else {
            out.push_str(&value[index..]);
            break;
        };
        let start = index + offset;
        out.push_str(&value[index..start]);
        if let Some(end) = env_template_end(bytes, start + 2) {
            index = end;
        } else {
            out.push_str("${");
            index = start + 2;
        }
    }
    out
}

/// The byte index just past a `${NAME}` or `${NAME:-default}` template whose
/// name starts at `name_start`, or `None` when the text is not a template this
/// grammar matches. A raw line break inside the default ends the match: the
/// span would be copied verbatim into one physical `.env` line, and the break
/// would split that line into entries a line-oriented reader parses separately.
fn env_template_end(bytes: &[u8], name_start: usize) -> Option<usize> {
    let mut index = name_start;
    let first = *bytes.get(index)?;
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return None;
    }
    index += 1;
    while bytes
        .get(index)
        .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
    {
        index += 1;
    }
    if bytes.get(index) == Some(&b':') && bytes.get(index + 1) == Some(&b'-') {
        index += 2;
        while let Some(byte) = bytes.get(index) {
            if matches!(byte, b'\n' | b'\r' | 0x0b | 0x0c | 0x1c..=0x1e) {
                return None;
            }
            if *byte == 0xc2 && bytes.get(index + 1) == Some(&0x85) {
                return None;
            }
            if *byte == 0xe2
                && bytes.get(index + 1) == Some(&0x80)
                && matches!(bytes.get(index + 2), Some(0xa8 | 0xa9))
            {
                return None;
            }
            if matches!(
                byte,
                b'}' | b'$' | b'`' | b'\'' | b'"' | b'\\' | b'~' | b'<' | b'>'
            ) {
                break;
            }
            index += 1;
        }
    }
    (bytes.get(index) == Some(&b'}')).then_some(index + 1)
}

/// The byte index just past the `${NAME}` / `${NAME:-default}` span the `$`
/// at `dollar_index` opens, or `None` when a sourcing shell would not expand
/// it: an odd run of backslashes before the dollar keeps it inert (`\$` reads
/// as a literal dollar), an even run leaves the dollar active.
fn expanding_env_template_end(bytes: &[u8], dollar_index: usize) -> Option<usize> {
    let escapes = bytes[..dollar_index]
        .iter()
        .rev()
        .take_while(|byte| **byte == b'\\')
        .count();
    if escapes % 2 == 1 {
        return None;
    }
    env_template_end(bytes, dollar_index + 2)
}

/// Whether `value` holds a `${NAME}` / `${NAME:-default}` span a sourcing
/// shell expands, so the value must keep the bare or double-quote form where
/// the span stays verbatim.
fn has_expanding_env_template(value: &str) -> bool {
    let bytes = value.as_bytes();
    (0..bytes.len()).any(|index| {
        bytes[index] == b'$'
            && bytes.get(index + 1) == Some(&b'{')
            && expanding_env_template_end(bytes, index).is_some()
    })
}

/// Encode one value as the right-hand side of a `.env` assignment every reader
/// of the file agrees on.
///
/// A value a sourcing shell would expand, split, or run takes the single-quote
/// form, which the shell and this loader read byte-exact. A value holding a
/// `${NAME}` / `${NAME:-default}` span never takes it: the span stays
/// expandable for the shell, and when shell-active text sits outside the span
/// the value takes the double-quote form, where the metacharacters around the
/// span stay inert. A value carrying
/// whitespace, `#`, a quote, or a backslash takes the double-quote form, where
/// `\\`, `\"`, `\n`, `\r`, and `\t` keep those bytes and `\$` and `` \` `` keep
/// every `$` and backtick inert that is not part of a template span; a sourcing
/// shell would otherwise run `$(...)` or `` `...` `` while reading the
/// assignment. Template spans stay
/// verbatim so the shell still expands them, exactly where this loader reads
/// the line verbatim. Anything else stays bare.
fn quote_env_value(raw: &str) -> Zeroizing<String> {
    if takes_literal_env_quotes(raw) {
        let mut encoded = Zeroizing::new(String::with_capacity(raw.len().saturating_add(2)));
        encoded.push('\'');
        encoded.push_str(raw);
        encoded.push('\'');
        return encoded;
    }
    let quoted = raw
        .chars()
        .any(|ch| ch.is_whitespace() || matches!(ch, '#' | '"' | '\'' | '\\'))
        || {
            // Shell-active text outside a template span would act on a bare
            // assignment (`${BASE}/v1?x=1&y=2` loses everything past `&`).
            // The double-quote form keeps it literal while a span inside
            // stays expandable for a sourcing shell.
            strip_env_templates(raw)
                .chars()
                .any(|ch| SHELL_ACTIVE_CHARS.contains(&ch))
        };
    let mut encoded = Zeroizing::new(String::with_capacity(raw.len().saturating_add(2)));
    if quoted {
        encoded.push('"');
    }
    let bytes = raw.as_bytes();
    let mut index = 0usize;
    while index < bytes.len() {
        if bytes[index] == b'$'
            && bytes.get(index + 1) == Some(&b'{')
            && let Some(end) = expanding_env_template_end(bytes, index)
        {
            encoded.push_str(&raw[index..end]);
            index = end;
            continue;
        }
        let Some(ch) = raw[index..].chars().next() else {
            break;
        };
        match ch {
            '\\' => encoded.push_str("\\\\"),
            '"' => encoded.push_str("\\\""),
            '\n' => encoded.push_str("\\n"),
            '\r' => encoded.push_str("\\r"),
            '\t' => encoded.push_str("\\t"),
            '$' => encoded.push_str("\\$"),
            '`' => encoded.push_str("\\`"),
            other => encoded.push(other),
        }
        index += ch.len_utf8();
    }
    if quoted {
        encoded.push('"');
    }
    encoded
}

/// The UTF-8 byte order mark a `.env` file may open with, preserved verbatim
/// across saves.
const UTF8_BOM: &str = "\u{feff}";

/// One physical line of `.env` text and the byte range it occupies.
struct DotenvPhysicalLine {
    /// Byte index of the line's first content byte.
    start: usize,
    /// Byte index just past the line's content, before its line terminator.
    end: usize,
    /// Terminator byte length: `2` for `\r\n`, `1` for `\n`, `0` at end of file.
    terminator: usize,
}

/// A span of physical lines to rewrite or drop while saving one key.
struct DotenvSpanAction {
    /// Index of the span's first physical line.
    first: usize,
    /// Index of the span's last physical line, inclusive.
    last: usize,
    /// Whether the span is replaced by the new assignment; `false` drops it.
    replace: bool,
}

/// Split `.env` text into physical lines without their line terminators.
fn split_dotenv_physical_lines(body: &str) -> Vec<DotenvPhysicalLine> {
    let bytes = body.as_bytes();
    let mut lines = Vec::new();
    let mut start = 0usize;
    for (index, byte) in bytes.iter().enumerate() {
        if *byte != b'\n' {
            continue;
        }
        let crlf = index > start && bytes[index - 1] == b'\r';
        let (end, terminator) = if crlf { (index - 1, 2) } else { (index, 1) };
        lines.push(DotenvPhysicalLine {
            start,
            end,
            terminator,
        });
        start = index + 1;
    }
    if start < bytes.len() {
        lines.push(DotenvPhysicalLine {
            start,
            end: bytes.len(),
            terminator: 0,
        });
    }
    lines
}

/// The head of one `.env` assignment parsed from a physical line: the entry's
/// key and the text that starts its value.
struct DotenvAssignmentHead<'a> {
    key: &'a str,
    value: &'a str,
}

/// Parse the `KEY=value` head of one physical `.env` line.
///
/// Recognizes an optional `export` prefix, single- or double-quoted key names,
/// and whitespace around the `=`. Comments, blank lines, and anything else
/// that does not start an assignment yield `None`.
fn parse_dotenv_assignment_head(line: &str) -> Option<DotenvAssignmentHead<'_>> {
    let mut rest = line.trim_start();
    if let Some(after_export) = rest.strip_prefix("export")
        && after_export.starts_with(char::is_whitespace)
    {
        rest = after_export.trim_start();
    }
    let bytes = rest.as_bytes();
    let &first = bytes.first()?;
    if first == b'"' || first == b'\'' {
        let mut index = 1;
        while index < bytes.len() && bytes[index] != first {
            index += 1;
        }
        if index >= bytes.len() {
            return None;
        }
        let key = &rest[1..index];
        let value = rest[index + 1..].trim_start().strip_prefix('=')?;
        return Some(DotenvAssignmentHead { key, value });
    }
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return None;
    }
    let mut index = 1;
    while index < bytes.len() && (bytes[index].is_ascii_alphanumeric() || bytes[index] == b'_') {
        index += 1;
    }
    let key = &rest[..index];
    let value = rest[index..].trim_start().strip_prefix('=')?;
    Some(DotenvAssignmentHead { key, value })
}

/// Whether `quote` closes within `text` from byte offset `from`, honoring
/// backslash escapes inside double-quoted values.
fn dotenv_quote_closes_within(text: &[u8], from: usize, quote: u8) -> bool {
    let mut index = from;
    while index < text.len() {
        if quote == b'"' && text[index] == b'\\' {
            index += 2;
            continue;
        }
        if text[index] == quote {
            return true;
        }
        index += 1;
    }
    false
}

/// The quote style still open at the end of one `.env` assignment value, when
/// the value opens a quote it does not close on the same physical line.
fn dotenv_value_quote_open_at_end(value: &str) -> Option<u8> {
    let bytes = value.trim_start().as_bytes();
    let quote = *bytes.first()?;
    if quote != b'"' && quote != b'\'' {
        return None;
    }
    if dotenv_quote_closes_within(bytes, 1, quote) {
        return None;
    }
    Some(quote)
}

/// The last physical line of the assignment that starts at `first` with the
/// value text `value`.
///
/// A value that opens a quote without closing it on the same physical line
/// continues across the following lines until the quote closes or a line
/// starts a new assignment; a broken unclosed quote must never swallow the
/// unrelated entries that follow it.
fn dotenv_assignment_last_physical_line(
    lines: &[DotenvPhysicalLine],
    body: &str,
    first: usize,
    value: &str,
) -> usize {
    let Some(quote) = dotenv_value_quote_open_at_end(value) else {
        return first;
    };
    let mut last = first;
    let mut cursor = first + 1;
    while cursor < lines.len() {
        let line = &body[lines[cursor].start..lines[cursor].end];
        if parse_dotenv_assignment_head(line.trim()).is_some() {
            break;
        }
        last = cursor;
        if dotenv_quote_closes_within(line.as_bytes(), 0, quote) {
            break;
        }
        cursor += 1;
    }
    last
}

/// Whether `file_key` names the same `.env` entry as the key being saved.
///
/// Windows treats environment variable names case-insensitively, so a saved
/// value must replace `export token=...` and `TOKEN=...` alike there; every
/// other platform matches the exact name byte for byte.
fn dotenv_keys_match(file_key: &str, key: &str) -> bool {
    if cfg!(windows) {
        file_key.eq_ignore_ascii_case(key)
    } else {
        file_key == key
    }
}

/// The line ending a newly appended assignment uses: the file's own trailing
/// line-ending style, so a CRLF file stays uniformly CRLF.
fn dotenv_append_line_ending(body: &str) -> &'static str {
    let ends_crlf = body
        .rfind('\n')
        .is_some_and(|index| body[..index].ends_with('\r'));
    if ends_crlf { "\r\n" } else { "\n" }
}

/// Rewrite `raw` so `key` holds exactly one assignment with `encoded_value`.
///
/// Assignment scanning follows the crate's line-based `.env` loader, so stale
/// look-alike lines cannot survive and take precedence when the file is reloaded.
///
/// The first assignment of `key` is replaced in place with `key=encoded_value`
/// and every later assignment of the same key is dropped, so no stale duplicate
/// can shadow the saved value. Comments, blank lines, unrelated keys, the UTF-8
/// byte order mark, and each physical line's own `\r\n` or `\n` ending are
/// preserved verbatim. When no assignment of `key` exists, the new one is
/// appended, with one leading newline added only when the file does not already
/// end with one.
fn render_dotenv_with_assignment(raw: &str, key: &str, encoded_value: &str) -> String {
    let (bom, body) = raw
        .strip_prefix(UTF8_BOM)
        .map_or(("", raw), |rest| (UTF8_BOM, rest));
    let lines = split_dotenv_physical_lines(body);
    let replacement = Zeroizing::new(format!("{key}={encoded_value}"));
    let mut actions: Vec<DotenvSpanAction> = Vec::new();
    let mut replaced = false;
    let mut index = 0usize;
    while index < lines.len() {
        let line = &body[lines[index].start..lines[index].end];
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            index += 1;
            continue;
        }
        let Some(head) = parse_dotenv_assignment_head(trimmed) else {
            index += 1;
            continue;
        };
        let last = dotenv_assignment_last_physical_line(&lines, body, index, head.value);
        if dotenv_keys_match(head.key, key) {
            actions.push(DotenvSpanAction {
                first: index,
                last,
                replace: !replaced,
            });
            replaced = true;
        }
        index = last + 1;
    }

    let mut rendered = String::with_capacity(raw.len() + replacement.len() + 2);
    rendered.push_str(bom);
    if actions.is_empty() {
        rendered.push_str(body);
        let newline = dotenv_append_line_ending(body);
        if !body.is_empty() && !body.ends_with('\n') {
            rendered.push_str(newline);
        }
        rendered.push_str(&replacement);
        rendered.push_str(newline);
        return rendered;
    }
    let mut emitted_until = 0usize;
    for action in &actions {
        rendered.push_str(&body[emitted_until..lines[action.first].start]);
        if action.replace {
            rendered.push_str(&replacement);
            let first = &lines[action.first];
            rendered.push_str(&body[first.end..first.end + first.terminator]);
        }
        let last = &lines[action.last];
        emitted_until = last.end + last.terminator;
    }
    rendered.push_str(&body[emitted_until..]);
    rendered
}

/// Read the whole `.env` file at `path` as UTF-8, or an empty string when the
/// file does not exist yet.
fn read_env_file_text(path: &Path) -> HermesResult<Zeroizing<String>> {
    let Some((file, metadata)) = crate::paths::open_regular_nofollow(path, ".env", false)? else {
        return Ok(Zeroizing::new(String::new()));
    };
    if metadata.len() > MAX_ENV_FILE_BYTES {
        return Err(HermesError::Security(format!(
            ".env exceeds the {MAX_ENV_FILE_BYTES}-byte limit: {}",
            path.display()
        )));
    }
    let mut bytes = Zeroizing::new(Vec::new());
    (&file)
        .take(MAX_ENV_FILE_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_ENV_FILE_BYTES {
        return Err(HermesError::Security(format!(
            ".env exceeds the {MAX_ENV_FILE_BYTES}-byte limit: {}",
            path.display()
        )));
    }
    String::from_utf8(std::mem::take(&mut *bytes))
        .map(Zeroizing::new)
        .map_err(|err| {
            let _zeroized = Zeroizing::new(err.into_bytes());
            HermesError::Validation(format!(".env must contain valid UTF-8: {}", path.display()))
        })
}

/// Save one whole `KEY=value` assignment into the `.env` file at `path`.
///
/// The first assignment of `key` in the file is replaced in place with the
/// encoded new value and every later assignment of the same key is dropped, so
/// a stale duplicate can never shadow what was saved: a plain repeat, an
/// `export KEY=...` line, a quoted key name, a multiline quoted value, and a
/// line whose quote never closes all count as assignments of `key`. Comments,
/// blank lines, unrelated keys, the UTF-8 byte order mark, and each physical
/// line's own `\r\n` or `\n` ending are preserved verbatim. When the file holds
/// no assignment of `key`, the new one is appended, with one leading newline
/// added only when the file does not already end with one.
///
/// The value is encoded with the same quoting rules the [`SecretScope`]
/// persistence path uses, the result is published atomically with owner-only
/// `0600` permissions, and symlinked `.env` paths are refused. An OS advisory
/// lock on `<path>.lock` serializes concurrent read-modify-write cycles.
pub fn save_whole_dotenv_assignment(path: &Path, key: &str, value: &str) -> HermesResult<()> {
    let key = validate_env_key(key)?;
    if value.contains('\0') {
        return Err(HermesError::Validation(format!(
            "secret value for '{key}' must not contain NUL bytes"
        )));
    }
    reject_symlink_path_or_parent(path)?;
    let _mutation_lock = acquire_file_os_lock(path)?;
    let raw = read_env_file_text(path)?;
    let encoded = quote_env_value(value);
    let rendered = Zeroizing::new(render_dotenv_with_assignment(&raw, &key, encoded.as_str()));
    if (rendered.len() as u64) > MAX_ENV_FILE_BYTES {
        return Err(HermesError::Security(format!(
            ".env exceeds the {MAX_ENV_FILE_BYTES}-byte limit"
        )));
    }
    SecretScope::write_env_file_atomic(path, rendered.as_str())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{KNOWN_ENV_SECRET_KEYS, read_secret_file};

    fn write_test_env(path: &std::path::Path, contents: impl AsRef<[u8]>) {
        std::fs::write(path, contents).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
    }

    /// The `bash` a sourcing-shell test drives: `bash.exe` on Windows (Git Bash
    /// exposes no extensionless `bash`), `bash` elsewhere, or `None` when the
    /// host has neither.
    fn bash_executable() -> Option<std::path::PathBuf> {
        let name = if cfg!(windows) { "bash.exe" } else { "bash" };
        std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
            .map(|dir| dir.join(name))
            .find(|candidate| candidate.is_file())
    }

    /// Source a saved `.env` the way credential helpers do and print one value.
    /// The file path travels as a positional argument, so spaces, backslashes,
    /// and drive letters in it never touch the shell text; `SOME_BASE` is set
    /// so a `${SOME_BASE}` template in the value still expands.
    fn sourced_env_value(
        bash: &std::path::Path,
        env_path: &std::path::Path,
    ) -> std::process::Output {
        std::process::Command::new(bash)
            .arg("-c")
            .arg("set -euo pipefail; set -a; source \"$1\"; printf %s \"$SOME_SECRET\"")
            .arg("_")
            .arg(env_path)
            .env("SOME_BASE", "x")
            .output()
            .unwrap()
    }

    #[test]
    fn contains_secret_bytes_matches_short_values_in_text_and_binary() {
        let mut scope = super::SecretScope::in_memory();
        let short_value = ["98", "76"].concat();
        scope
            .set("SHORT_SCANNED_VALUE", short_value.clone())
            .unwrap();

        assert!(scope.contains_secret_bytes(format!("prefix {short_value} suffix").as_bytes()));
        let mut binary = b"header\0".to_vec();
        binary.extend_from_slice(short_value.as_bytes());
        binary.extend_from_slice(b"\xff\n");
        assert!(scope.contains_secret_bytes(&binary));
        assert!(!scope.contains_secret_bytes(b"prefix 98 suffix"));
        assert!(!scope.contains_secret_bytes(b""));
    }

    #[test]
    fn captured_values_are_readable_redacted_and_persisted_to_the_env_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        write_test_env(&path, "EXISTING_KEY=keep-me\n");
        let scope = super::SecretScope::load(&path, false).unwrap();
        scope
            .set_captured("CAPTURED_KEY", "captured-value-123")
            .unwrap();

        assert_eq!(
            scope
                .get("CAPTURED_KEY")
                .as_ref()
                .map(|value| value.as_str()),
            Some("captured-value-123")
        );
        assert!(
            scope
                .redaction_values()
                .iter()
                .any(|value| { value.as_str() == "captured-value-123" })
        );
        assert_eq!(
            scope.keys(),
            vec!["CAPTURED_KEY".to_owned(), "EXISTING_KEY".to_owned()]
        );

        let reloaded = super::SecretScope::load(&path, false).unwrap();
        assert_eq!(
            reloaded
                .get("CAPTURED_KEY")
                .as_ref()
                .map(|value| value.as_str()),
            Some("captured-value-123")
        );
        assert_eq!(
            reloaded
                .get("EXISTING_KEY")
                .as_ref()
                .map(|value| value.as_str()),
            Some("keep-me")
        );
    }

    #[test]
    fn redaction_covers_short_percent_encoded_and_base64_variants() {
        let mut scope = super::SecretScope::in_memory();
        scope.set("SHORT_VALUE", "abcde").unwrap();
        scope.set("ENCODED_VALUE", "a/b+c=").unwrap();
        scope.set("BASE64_VALUE", "base64-secret").unwrap();
        scope.set("URLSAFE_VALUE", "??>>??").unwrap();

        assert_eq!(scope.redact("x abcde y"), "x abcde y");
        assert!(scope.contains_secret_bytes(b"x abcde y"));
        assert_eq!(
            scope.redact("x a%2Fb%2Bc%3D y"),
            "x [REDACTED] y",
            "uppercase percent escapes must be redacted"
        );
        assert_eq!(
            scope.redact("x a%2fb%2bc%3d y"),
            "x [REDACTED] y",
            "lowercase percent escapes must be redacted"
        );
        assert_eq!(scope.redact("x YmFzZTY0LXNlY3JldA== y"), "x [REDACTED] y");
        assert_eq!(scope.redact("x YmFzZTY0LXNlY3JldA y"), "x [REDACTED] y");
        assert_eq!(scope.redact("x Pz8+Pj8/ y"), "x [REDACTED] y");
        assert_eq!(scope.redact("x Pz8-Pj8_ y"), "x [REDACTED] y");

        assert!(scope.contains_secret_bytes(b"a%2Fb%2Bc%3D"));
        assert!(scope.contains_secret_bytes(b"YmFzZTY0LXNlY3JldA=="));
        assert!(scope.max_secret_len() >= "YmFzZTY0LXNlY3JldA==".len());

        let encoded = "YmFzZTY0LXNlY3JldA==";
        let text = format!("prefix {encoded} suffix");
        let start = text.find(encoded).unwrap();
        let clamped = scope.clamp_split_for_secrets(&text, start + 3);
        assert!(
            clamped <= start,
            "split crossed an encoded secret at {start}"
        );
    }

    #[test]
    fn captured_values_are_included_in_streaming_split_protection() {
        const KEY: &str = "CAPTURED_STREAM_KEY";
        const CAPTURED: &str = "captured-stream-secret-314159";

        let scope = super::SecretScope::in_memory();
        let prefix = &CAPTURED[..12];
        assert_eq!(
            scope.max_secret_variant_continuation(prefix),
            None,
            "nothing is stored before the capture"
        );

        scope.set_captured(KEY, CAPTURED).unwrap();

        let continuation = scope
            .max_secret_variant_continuation(prefix)
            .expect("the captured value must guard a proper prefix");
        assert!(
            continuation >= CAPTURED.len() - prefix.len(),
            "captured continuation was {continuation}"
        );

        let text = format!("prefix {CAPTURED} suffix");
        let start = text.find(CAPTURED).unwrap();
        let requested = start + 9;
        assert_eq!(
            scope.max_secret_variant_continuation(&text[start..requested]),
            Some(CAPTURED.len() - 9),
            "the arriving tail must include the remainder of the capture"
        );
        let clamped = scope.clamp_split_for_secrets(&text, requested);
        assert_eq!(
            clamped, start,
            "the split must move to the start of the captured secret"
        );
        let (head, tail) = text.split_at(clamped);
        let streamed = format!("{}{}", scope.redact(head), scope.redact(tail));
        assert!(
            !streamed.contains(CAPTURED),
            "a captured value leaked across chunks: {streamed}"
        );
        assert_eq!(streamed, "prefix [REDACTED] suffix");
    }

    #[test]
    fn set_replaces_captured_values_and_persists_the_rotation() {
        const KEY: &str = "ROTATION_KEY";
        fn assignments(contents: &str) -> Vec<&str> {
            contents
                .lines()
                .filter(|line| line.starts_with("ROTATION_KEY="))
                .collect()
        }
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        write_test_env(&path, "ROTATION_KEY=before\n");
        let mut scope = super::SecretScope::load(&path, false).unwrap();

        scope.set_captured(KEY, "captured-value").unwrap();
        scope.save_atomic().unwrap();
        let on_disk = std::fs::read_to_string(&path).unwrap();
        assert_eq!(assignments(&on_disk), ["ROTATION_KEY=captured-value"]);

        scope.set(KEY, "rotated-value").unwrap();
        assert_eq!(scope.get(KEY).unwrap().as_str(), "rotated-value");
        assert_eq!(
            scope.get_respecting_empty(KEY).unwrap().as_str(),
            "rotated-value"
        );
        scope.save_atomic().unwrap();
        let on_disk = std::fs::read_to_string(&path).unwrap();
        assert_eq!(assignments(&on_disk), ["ROTATION_KEY=rotated-value"]);
        assert_eq!(
            super::SecretScope::load(&path, false)
                .unwrap()
                .get(KEY)
                .unwrap()
                .as_str(),
            "rotated-value"
        );
    }

    #[test]
    fn secret_scope_refuses_blank_credentials_without_erasing_the_previous_value() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        write_test_env(&path, "OPENROUTER_API_KEY=working-key\n");
        let before = std::fs::read(&path).unwrap();
        let mut scope = super::SecretScope::load(&path, false).unwrap();

        for blank in ["", "   ", "\n\t"] {
            let error = scope.set("OPENROUTER_API_KEY", blank).unwrap_err();
            assert!(error.to_string().contains("blank value"), "{error}");
            assert_eq!(
                scope.get("OPENROUTER_API_KEY").unwrap().as_str(),
                "working-key"
            );
            let error = scope.set_captured("OPENROUTER_API_KEY", blank).unwrap_err();
            assert!(error.to_string().contains("blank value"), "{error}");
            assert_eq!(
                scope.get("OPENROUTER_API_KEY").unwrap().as_str(),
                "working-key"
            );
            assert_eq!(std::fs::read(&path).unwrap(), before);
        }
        for key in [
            "token",
            "PASSWORD",
            "secret",
            "api_key",
            "service_api_key",
            "Service_ToKeN",
            "SERVICE_SECRET",
            "service_password",
        ] {
            let error = scope.set(key, "  ").unwrap_err();
            assert!(error.to_string().contains("blank value"), "{key}: {error}");
        }

        scope.set("SEARCH_ENDPOINT", "").unwrap();
        assert_eq!(
            scope
                .get_respecting_empty("SEARCH_ENDPOINT")
                .unwrap()
                .as_str(),
            ""
        );
        scope.remove("OPENROUTER_API_KEY");
        assert!(scope.get("OPENROUTER_API_KEY").is_none());
    }

    #[test]
    fn split_clamping_covers_overlapping_matches_and_trailing_prefixes() {
        let mut split = 4_usize;
        super::clamp_split_for_secret("aaaaa", "aaaa", &mut split);
        assert_eq!(split, 1);

        let mut split = 6_usize;
        super::clamp_split_for_secret("xxaaaa", "aaaaaa", &mut split);
        assert_eq!(split, 2);

        let mut split = 4_usize;
        super::clamp_split_for_secret("plain", "different", &mut split);
        assert_eq!(split, 4);
    }

    #[test]
    fn base64_encoding_matches_standard_vectors() {
        assert_eq!(
            super::base64_encode_secret("base64-secret", false, true).as_str(),
            "YmFzZTY0LXNlY3JldA=="
        );
        assert_eq!(
            super::base64_encode_secret("base64-secret", false, false).as_str(),
            "YmFzZTY0LXNlY3JldA"
        );
        assert_eq!(
            super::base64_encode_secret("~~~", false, true).as_str(),
            "fn5+"
        );
        assert_eq!(
            super::base64_encode_secret("~~~", true, true).as_str(),
            "fn5-"
        );
    }

    #[test]
    fn env_keys_are_strict_ascii_identifiers() {
        for valid in ["A", "_", "_A1", "OPENAI_API_KEY", "a_b_9"] {
            assert_eq!(super::validate_env_key(valid).unwrap().as_str(), valid);
        }

        for invalid in [
            "", "1A", "A-B", "A B", "A\tB", "A\rB", "A\nB", "A=B", "A.B", "A/B", "A\0B", "Aé", "Ａ",
        ] {
            let error = super::validate_env_key(invalid).unwrap_err();
            assert!(matches!(error, super::HermesError::Validation(_)));
            let message = error.to_string();
            assert!(message.contains("must match [A-Za-z_]"), "{message:?}");
            if !invalid.is_empty() {
                assert!(!message.contains(invalid), "unsafe key echoed: {message:?}");
            }
        }

        let max_len = format!("A{}", "B".repeat(127));
        assert!(super::validate_env_key(&max_len).is_ok());
        let too_long = format!("A{}", "B".repeat(128));
        assert!(super::validate_env_key(&too_long).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn env_loader_enforces_owner_only_permissions_with_explicit_override() {
        use std::os::unix::fs::PermissionsExt;

        use super::{HermesError, SecretScope};

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        let marker = "synthetic-secret-never-print";
        write_test_env(&path, format!("OPENAI_API_KEY={marker}\n"));
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();

        let error = SecretScope::load_with_file_env(&path, false, |_| None).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error:?}");
        assert!(error.to_string().contains("mode 644"));
        assert!(!error.to_string().contains(marker));

        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let private = SecretScope::load_with_file_env(&path, false, |_| None).unwrap();
        assert_eq!(private.get("OPENAI_API_KEY").unwrap().as_str(), marker);

        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let overridden = SecretScope::load_with_file_env(&path, false, |key| {
            (key == "HERMES_ALLOW_INSECURE_ENV_PERMS").then(|| std::ffi::OsString::from("1"))
        })
        .unwrap();
        assert_eq!(overridden.get("OPENAI_API_KEY").unwrap().as_str(), marker);
    }

    #[cfg(unix)]
    #[test]
    fn env_loader_rejects_fifos_without_blocking() {
        use std::process::Command;

        use super::{HermesError, SecretScope};

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        let status = Command::new("mkfifo").arg(&path).status().unwrap();
        assert!(status.success());

        let error = SecretScope::load_with_file_env(&path, false, |_| None).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error:?}");
        assert!(error.to_string().contains("not a regular file"));
    }

    #[test]
    fn file_backed_secrets_trim_newlines_and_require_owner_readability() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("telegram-token");
        write_test_env(&path, "synthetic-token\r\n\n");
        assert_eq!(
            read_secret_file(&path, "TELEGRAM_BOT_TOKEN")
                .unwrap()
                .as_str(),
            "synthetic-token"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o200)).unwrap();
            let error = read_secret_file(&path, "TELEGRAM_BOT_TOKEN").err();
            assert!(error.is_some_and(|error| error.to_string().contains("owner-readable")));
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
    }

    #[test]
    fn secret_file_loader_rejects_invalid_utf8() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("invalid-utf8-secret");
        write_test_env(&path, [0xff, 0xfe, 0xfd]);
        let error = read_secret_file(&path, "OPENAI_API_KEY").unwrap_err();
        assert!(
            matches!(error, super::HermesError::Validation(_)),
            "{error:?}"
        );
        assert!(error.to_string().contains("valid UTF-8"));
    }

    #[cfg(unix)]
    #[test]
    fn secret_file_loader_rejects_symlink_paths() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("secret-target");
        let marker = "symlink-target-secret";
        write_test_env(&target, marker);
        let link = directory.path().join("secret-link");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let error = read_secret_file(&link, "OPENAI_API_KEY").unwrap_err();
        assert!(
            matches!(error, super::HermesError::Security(_)),
            "{error:?}"
        );
        assert!(error.to_string().contains("symlink"));
        assert!(!error.to_string().contains(marker));
    }

    #[cfg(unix)]
    #[test]
    fn secret_file_loader_enforces_owner_only_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("secret-value");
        let marker = "private-mode-secret";
        write_test_env(&path, marker);
        assert_eq!(
            read_secret_file(&path, "OPENAI_API_KEY").unwrap().as_str(),
            marker
        );

        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let error = read_secret_file(&path, "OPENAI_API_KEY").unwrap_err();
        assert!(
            matches!(error, super::HermesError::Security(_)),
            "{error:?}"
        );
        assert!(error.to_string().contains("mode 644"));
        assert!(!error.to_string().contains(marker));
    }

    #[test]
    fn file_backed_values_remain_transient_and_explicit_writes_override_them() {
        let directory = tempfile::tempdir().unwrap();
        let mounted_path = directory.path().join("mounted-secret");
        let mounted_value = "mounted-file-secret-123456";
        write_test_env(&mounted_path, format!("{mounted_value}\n"));
        let env_path = directory.path().join(".env");
        write_test_env(&env_path, "OPENAI_API_KEY=persistent-original\n");
        let mut scope = super::SecretScope::load_with_file_env(&env_path, true, |key| {
            (key == "OPENAI_API_KEY_FILE").then(|| mounted_path.as_os_str().to_os_string())
        })
        .unwrap();

        assert_eq!(scope.get("OPENAI_API_KEY").unwrap().as_str(), mounted_value);
        assert_eq!(
            scope
                .get_respecting_empty("OPENAI_API_KEY")
                .unwrap()
                .as_str(),
            mounted_value
        );
        assert_eq!(
            scope.redact(&format!("value={mounted_value}")),
            "value=[REDACTED]"
        );
        assert!(scope.contains_secret_bytes(mounted_value.as_bytes()));
        let debug = format!("{scope:?}");
        assert!(debug.contains("OPENAI_API_KEY"));
        assert!(!debug.contains(mounted_value));

        scope.set("PERSISTED_KEY", "persistent-test-value").unwrap();
        scope.save_atomic().unwrap();
        let on_disk = std::fs::read_to_string(&env_path).unwrap();
        assert!(on_disk.contains("OPENAI_API_KEY=persistent-original"));
        assert!(on_disk.contains("PERSISTED_KEY=persistent-test-value"));
        assert!(!on_disk.contains(mounted_value));

        scope.set("OPENAI_API_KEY", "explicit-replacement").unwrap();
        assert_eq!(
            scope.get("OPENAI_API_KEY").unwrap().as_str(),
            "explicit-replacement"
        );
        scope.save_atomic().unwrap();
        let on_disk = std::fs::read_to_string(&env_path).unwrap();
        assert!(on_disk.contains("OPENAI_API_KEY=explicit-replacement"));
        assert!(!on_disk.contains(mounted_value));
    }

    #[test]
    fn redaction_values_include_file_shadowed_persistent_values() {
        let directory = tempfile::tempdir().unwrap();
        let mounted_path = directory.path().join("mounted-secret");
        write_test_env(&mounted_path, "ABCDEF_123456\n");
        let env_path = directory.path().join(".env");
        write_test_env(&env_path, "OPENAI_API_KEY=token_ABCDEF\n");
        let scope = super::SecretScope::load_with_file_env(&env_path, true, |key| {
            (key == "OPENAI_API_KEY_FILE").then(|| mounted_path.as_os_str().to_os_string())
        })
        .unwrap();

        // The `<KEY>_FILE` mount shadows the persistent value for lookups...
        assert_eq!(
            scope.get("OPENAI_API_KEY").unwrap().as_str(),
            "ABCDEF_123456"
        );
        // ...but the redaction surface still exposes BOTH values, so an
        // overlap of the shadowed and the effective secret cannot leak the
        // shadowed value's uncovered prefix.
        let values = scope.redaction_values();
        assert!(
            values.iter().any(|value| value.as_str() == "token_ABCDEF"),
            "{values:?}"
        );
        assert!(
            values.iter().any(|value| value.as_str() == "ABCDEF_123456"),
            "{values:?}"
        );
        assert_eq!(scope.redact("token_ABCDEF_123456"), "[REDACTED]");
    }

    #[test]
    fn redaction_spans_expose_original_input_byte_offsets() {
        let mut scope = super::SecretScope::in_memory();
        scope.set("TEST_SECRET", "abcdef!tail").unwrap();
        let input = "prefix abcdef!tail suffix";
        let spans = scope.redaction_spans(input);
        assert_eq!(spans, vec![(7, 18)]);
        assert!(
            spans
                .iter()
                .all(|&(start, end)| input.get(start..end).is_some())
        );
        assert_eq!(scope.redact(input), "prefix [REDACTED] suffix");
    }

    #[test]
    fn explicit_empty_slack_entries_override_conflicting_process_environment() {
        const CHILD: &str = "HERMES_TEST_SLACK_EMPTY_ENV_CHILD";
        const ENV_PATH: &str = "HERMES_TEST_SLACK_EMPTY_ENV_PATH";

        if std::env::var_os(CHILD).is_some() {
            let path = std::path::PathBuf::from(std::env::var_os(ENV_PATH).unwrap());
            let scope = super::SecretScope::load(&path, true).unwrap();
            assert_eq!(
                scope
                    .get_respecting_empty("SLACK_ALLOWED_USERS")
                    .unwrap()
                    .as_str(),
                "U-from-dotenv"
            );
            for key in [
                "SLACK_APP_TOKEN",
                "SLACK_ALLOWED_CHANNELS",
                "SLACK_ALLOWED_TEAMS",
            ] {
                assert!(
                    scope
                        .get_respecting_empty(key)
                        .is_some_and(|value| value.is_empty()),
                    "{key} did not preserve its explicit empty value"
                );
            }
            assert_eq!(
                scope
                    .get_respecting_empty("SLACK_TEST_PROCESS_ONLY")
                    .unwrap()
                    .as_str(),
                "process-fallback"
            );
            let process_token = std::env::var("SLACK_APP_TOKEN").unwrap();
            assert_eq!(
                scope.redact(&format!("token={process_token}")),
                "token=[REDACTED]"
            );
            return;
        }

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        write_test_env(
            &path,
            concat!(
                "SLACK_APP_TOKEN=\n",
                "SLACK_ALLOWED_USERS=U-from-dotenv\n",
                "SLACK_ALLOWED_CHANNELS=\n",
                "SLACK_ALLOWED_TEAMS=\n",
            ),
        );
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("secrets::tests::explicit_empty_slack_entries_override_conflicting_process_environment")
            .arg("--exact")
            .arg("--nocapture")
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env(CHILD, "1")
            .env(ENV_PATH, &path)
            .env(
                "SLACK_APP_TOKEN",
                ["xapp", "process", "secret", "123456"].join("-"),
            )
            .env("SLACK_ALLOWED_USERS", "U-from-process")
            .env("SLACK_ALLOWED_CHANNELS", "C-from-process")
            .env("SLACK_ALLOWED_TEAMS", "T-from-process")
            .env("SLACK_TEST_PROCESS_ONLY", "process-fallback")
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
    fn slack_app_token_file_is_loaded_and_redacted() {
        let directory = tempfile::tempdir().unwrap();
        let token_path = directory.path().join("slack-app-token");
        let token = ["xapp", "file", "fixture", "123456"].join("-");
        write_test_env(&token_path, format!("{token}\r\n"));
        let env_path = directory.path().join(".env");
        let scope = super::SecretScope::load_with_file_env(&env_path, true, |key| {
            (key == "SLACK_APP_TOKEN_FILE").then(|| token_path.as_os_str().to_os_string())
        })
        .unwrap();

        assert!(KNOWN_ENV_SECRET_KEYS.contains(&"SLACK_APP_TOKEN"));
        assert!(super::FILE_BACKED_ENV_KEYS.contains(&"SLACK_APP_TOKEN"));
        assert_eq!(scope.get("SLACK_APP_TOKEN").unwrap().as_str(), token);
        assert_eq!(scope.redact(&format!("token={token}")), "token=[REDACTED]");
    }

    #[test]
    fn hindsight_llm_process_env_key_is_redacted_only_with_fallback() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        let input = "provider output: synthetic-hindsight-secret";
        let env = |key: &str| {
            (key == "HINDSIGHT_LLM_API_KEY")
                .then(|| super::Zeroizing::new("synthetic-hindsight-secret".to_owned()))
        };

        let fallback = super::SecretScope::load_with_file_env(&path, true, |_| None).unwrap();
        assert_eq!(
            fallback.redact_with_env(input, env),
            "provider output: [REDACTED]"
        );

        let isolated = super::SecretScope::load_with_file_env(&path, false, |_| None).unwrap();
        assert_eq!(isolated.redact_with_env(input, env), input);
    }

    #[test]
    fn phase_two_environment_secret_keys_are_registered() {
        for key in [
            "ELEVENLABS_API_KEY",
            "FAL_KEY",
            "MODAL_TOKEN_ID",
            "MODAL_TOKEN_SECRET",
            "MODAL_BEARER_TOKEN",
            "DAYTONA_API_KEY",
            "VERCEL_TOKEN",
            "WHATSAPP_ACCESS_TOKEN",
            "WHATSAPP_APP_SECRET",
            "WHATSAPP_VERIFY_TOKEN",
            "MSGRAPH_ACCESS_TOKEN",
            "MSGRAPH_CLIENT_STATE",
            "TELEGRAM_BOT_TOKEN",
            "DISCORD_BOT_TOKEN",
            "SLACK_BOT_TOKEN",
        ] {
            assert!(KNOWN_ENV_SECRET_KEYS.contains(&key), "missing {key}");
        }
        for key in [
            "WHATSAPP_APP_SECRET",
            "WHATSAPP_VERIFY_TOKEN",
            "MSGRAPH_CLIENT_STATE",
            "DEEPSEEK_API_KEY",
            "XAI_API_KEY",
            "GROQ_API_KEY",
            "FIREWORKS_API_KEY",
            "DEEPINFRA_API_KEY",
            "TOGETHER_API_KEY",
            "HF_TOKEN",
            "DASHSCOPE_API_KEY",
            "MINIMAX_API_KEY",
            "ZAI_API_KEY",
            "OLLAMA_API_KEY",
            "LMSTUDIO_API_KEY",
        ] {
            assert!(KNOWN_ENV_SECRET_KEYS.contains(&key), "missing {key}");
            assert!(
                super::FILE_BACKED_ENV_KEYS.contains(&key),
                "missing file-backed {key}"
            );
        }
    }

    #[test]
    fn telegram_allowed_chats_rejects_blank_and_comma_only_configuration() {
        assert!(KNOWN_ENV_SECRET_KEYS.contains(&"TELEGRAM_ALLOWED_CHATS"));
        assert!(super::FILE_BACKED_ENV_KEYS.contains(&"TELEGRAM_ALLOWED_CHATS"));

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("allowed-chats");
        for value in ["  \r\n", ",", ", ,"] {
            write_test_env(&path, value);
            let error = read_secret_file(&path, "TELEGRAM_ALLOWED_CHATS").unwrap_err();
            assert!(error.to_string().contains("must not be empty"));
        }
        write_test_env(&path, "7,-100\n");
        assert_eq!(
            read_secret_file(&path, "TELEGRAM_ALLOWED_CHATS")
                .unwrap()
                .as_str(),
            "7,-100"
        );

        let env_path = directory.path().join(".env");
        for value in ["   ", ",", ", ,"] {
            write_test_env(&env_path, format!("TELEGRAM_ALLOWED_CHATS={value}\n"));
            assert!(super::SecretScope::load(&env_path, false).is_err());
        }
        let missing = directory.path().join("missing");
        assert!(read_secret_file(&missing, "TELEGRAM_ALLOWED_CHATS").is_err());
    }

    #[test]
    fn scope_bound_stores_isolate_crud_and_persist_only_their_profile() {
        use super::{LocalSecretStore, SecretLevel, SecretStore};
        use zeroize::Zeroizing;

        let directory = tempfile::tempdir().unwrap();
        let first = LocalSecretStore::load(&directory.path().join("first.env")).unwrap();
        let second = LocalSecretStore::load(&directory.path().join("second.env")).unwrap();
        let first_bound = first.bind();
        let second_bound = second.bind();

        first_bound
            .set(
                "SHARED_KEY",
                Zeroizing::new("first-secret".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap();
        second_bound
            .set(
                "SHARED_KEY",
                Zeroizing::new("second-secret".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap();
        first_bound
            .set(
                "FIRST_ONLY",
                Zeroizing::new("first-only-secret".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap();

        assert_eq!(
            first_bound.get("SHARED_KEY").unwrap().unwrap().as_str(),
            "first-secret"
        );
        assert_eq!(
            second_bound.get("SHARED_KEY").unwrap().unwrap().as_str(),
            "second-secret"
        );
        assert!(second_bound.get("FIRST_ONLY").unwrap().is_none());
        assert_eq!(
            first_bound.names().unwrap(),
            vec!["FIRST_ONLY", "SHARED_KEY"]
        );
        assert_eq!(
            first.get("SHARED_KEY").unwrap().unwrap().as_str(),
            "first-secret",
            "all handles must share only their original scope"
        );

        let first_reloaded = LocalSecretStore::load(&directory.path().join("first.env")).unwrap();
        let second_reloaded = LocalSecretStore::load(&directory.path().join("second.env")).unwrap();
        assert_eq!(
            first_reloaded.get("SHARED_KEY").unwrap().unwrap().as_str(),
            "first-secret"
        );
        assert_eq!(
            second_reloaded.get("SHARED_KEY").unwrap().unwrap().as_str(),
            "second-secret"
        );

        assert!(
            first_bound
                .delete("SHARED_KEY", SecretLevel::Agent)
                .unwrap()
        );
        assert!(
            !first_bound
                .delete("SHARED_KEY", SecretLevel::Agent)
                .unwrap()
        );
        assert!(first_bound.get("SHARED_KEY").unwrap().is_none());
        assert_eq!(
            second_bound.get("SHARED_KEY").unwrap().unwrap().as_str(),
            "second-secret"
        );
    }

    #[test]
    fn scope_bound_stores_reject_path_keys_and_non_agent_levels() {
        use super::{LocalSecretStore, SecretLevel, SecretStore};
        use zeroize::Zeroizing;

        let directory = tempfile::tempdir().unwrap();
        let store = LocalSecretStore::load(&directory.path().join("scope.env")).unwrap();
        let bound = store.bind();
        bound
            .set(
                "LOCAL_KEY",
                Zeroizing::new("local-secret".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap();

        for key in [
            "../other/LOCAL_KEY",
            "/tmp/foreign",
            "other/LOCAL_KEY",
            "..",
            "OTHER.KEY",
            "other\\LOCAL_KEY",
        ] {
            assert!(bound.get(key).is_err(), "read accepted {key}");
            assert!(
                bound
                    .set(
                        key,
                        Zeroizing::new("foreign-secret".to_owned()),
                        SecretLevel::Agent,
                    )
                    .is_err(),
                "write accepted {key}"
            );
            assert!(bound.delete(key, SecretLevel::Agent).is_err());
        }
        for level in [SecretLevel::Owner, SecretLevel::Tenant] {
            assert!(
                bound
                    .set(
                        "FOREIGN_LEVEL",
                        Zeroizing::new("foreign-secret".to_owned()),
                        level,
                    )
                    .is_err()
            );
            assert!(bound.delete("LOCAL_KEY", level).is_err());
        }
        assert_eq!(bound.names().unwrap(), vec!["LOCAL_KEY"]);
        assert_eq!(
            bound.get("LOCAL_KEY").unwrap().unwrap().as_str(),
            "local-secret"
        );
        assert!(!directory.path().join("other").exists());
        assert!(!directory.path().join("tmp").exists());

        let debug = format!("{bound:?}");
        assert!(!debug.contains("local-secret"), "{debug}");
        assert!(debug.contains("LOCAL_KEY"), "{debug}");
    }

    #[test]
    fn secret_store_writes_reject_nul_values_without_touching_the_env_file() {
        use super::{HermesError, LocalSecretStore, SecretLevel, SecretStore};
        use zeroize::Zeroizing;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        write_test_env(&path, "EXISTING_KEY=keep-me\n");
        let before = std::fs::read(&path).unwrap();
        let store = LocalSecretStore::load(&path).unwrap();

        let error = store
            .set(
                "NUL_KEY",
                Zeroizing::new("prefix\0suffix".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)));
        assert!(error.to_string().contains("must not contain NUL bytes"));
        assert!(!error.to_string().contains("prefix"));
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert!(store.get("NUL_KEY").unwrap().is_none());

        let error = store
            .set_with_revision(
                "NUL_KEY",
                Zeroizing::new("prefix\0suffix".to_owned()),
                SecretLevel::Agent,
                None,
            )
            .unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)));
        assert!(error.to_string().contains("must not contain NUL bytes"));
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert!(store.get("NUL_KEY").unwrap().is_none());

        let reopened = LocalSecretStore::load(&path).unwrap();
        assert!(reopened.get("NUL_KEY").unwrap().is_none());
        assert_eq!(
            reopened.get("EXISTING_KEY").unwrap().unwrap().as_str(),
            "keep-me"
        );
    }

    #[test]
    fn blank_credentials_are_refused_instead_of_wiping_the_key() {
        use super::{HermesError, LocalSecretStore, SecretLevel, SecretStore};
        use zeroize::Zeroizing;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        write_test_env(&path, "OPENROUTER_API_KEY=working-key\n");
        let before = std::fs::read(&path).unwrap();
        let store = LocalSecretStore::load(&path).unwrap();

        for blank in ["", "   ", "\n\t"] {
            let error = store
                .set(
                    "OPENROUTER_API_KEY",
                    Zeroizing::new(blank.to_owned()),
                    SecretLevel::Agent,
                )
                .unwrap_err();
            assert!(matches!(&error, HermesError::Validation(_)));
            assert!(error.to_string().contains("blank value"), "{error}");
            assert_eq!(std::fs::read(&path).unwrap(), before);
            assert_eq!(
                store.get("OPENROUTER_API_KEY").unwrap().unwrap().as_str(),
                "working-key"
            );
        }

        store
            .delete("OPENROUTER_API_KEY", SecretLevel::Agent)
            .unwrap();
        assert!(store.get("OPENROUTER_API_KEY").unwrap().is_none());
        let saved = std::fs::read_to_string(&path).unwrap();
        assert!(!saved.contains("working-key"));
        assert!(
            !saved
                .lines()
                .any(|line| line.starts_with("OPENROUTER_API_KEY="))
        );
        assert!(
            LocalSecretStore::load(&path)
                .unwrap()
                .get("OPENROUTER_API_KEY")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn secret_updates_check_revisions_and_preserve_delete_tombstones() {
        use super::{HermesError, LocalSecretStore, SecretLevel, SecretStore};
        use zeroize::Zeroizing;

        let store = LocalSecretStore::in_memory();
        let first = store
            .set_with_revision(
                "TOKEN",
                Zeroizing::new("first".to_owned()),
                SecretLevel::Agent,
                None,
            )
            .unwrap();
        assert_eq!(first, 1);
        assert_eq!(
            store
                .set_with_revision(
                    "TOKEN",
                    Zeroizing::new("second".to_owned()),
                    SecretLevel::Agent,
                    Some(first),
                )
                .unwrap(),
            2
        );
        let stale = store
            .set_with_revision(
                "TOKEN",
                Zeroizing::new("stale".to_owned()),
                SecretLevel::Agent,
                Some(first),
            )
            .unwrap_err();
        assert!(matches!(stale, HermesError::Conflict(_)));
        assert!(stale.to_string().contains("revision conflict"));
        assert!(!stale.to_string().contains("second"));
        assert_eq!(store.get("TOKEN").unwrap().unwrap().as_str(), "second");

        store
            .set(
                "TOKEN",
                Zeroizing::new("legacy".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap();
        assert_eq!(store.revision("TOKEN").unwrap(), Some(3));
        assert!(store.delete("TOKEN", SecretLevel::Agent).unwrap());
        assert_eq!(store.revision("TOKEN").unwrap(), None);
        let tombstone_revision = store.current_revision("TOKEN").unwrap();
        assert_eq!(tombstone_revision, 4);
        assert!(
            store
                .set_with_revision(
                    "TOKEN",
                    Zeroizing::new("stale recreation".to_owned()),
                    SecretLevel::Agent,
                    Some(3),
                )
                .is_err()
        );
        assert_eq!(
            store
                .set_with_revision(
                    "TOKEN",
                    Zeroizing::new("recreated".to_owned()),
                    SecretLevel::Agent,
                    Some(tombstone_revision),
                )
                .unwrap(),
            5
        );
    }

    #[test]
    fn secret_revisions_survive_atomic_file_reloads() {
        use super::{LocalSecretStore, SecretLevel, SecretStore};
        use zeroize::Zeroizing;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("scope.env");
        let store = LocalSecretStore::load(&path).unwrap();
        for (expected, value) in [(None, "first"), (Some(1), "second")] {
            store
                .set_with_revision(
                    "TOKEN",
                    Zeroizing::new(value.to_owned()),
                    SecretLevel::Agent,
                    expected,
                )
                .unwrap();
        }
        assert_eq!(store.revision("TOKEN").unwrap(), Some(2));
        let on_disk = std::fs::read_to_string(&path).unwrap();
        assert!(on_disk.contains("# hermes-secret-revision-v1:TOKEN=2"));

        let reopened = LocalSecretStore::load(&path).unwrap();
        assert_eq!(reopened.revision("TOKEN").unwrap(), Some(2));
        assert_eq!(
            reopened
                .set_with_revision(
                    "TOKEN",
                    Zeroizing::new("third".to_owned()),
                    SecretLevel::Agent,
                    Some(2),
                )
                .unwrap(),
            3
        );
        assert_eq!(
            LocalSecretStore::load(&path)
                .unwrap()
                .get("TOKEN")
                .unwrap()
                .unwrap()
                .as_str(),
            "third"
        );
    }

    #[test]
    fn only_one_independent_file_handle_saves_a_revision() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        use super::{HermesError, LocalSecretStore, SecretLevel, SecretStore};
        use zeroize::Zeroizing;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("shared.env");
        let first = LocalSecretStore::load(&path).unwrap();
        first
            .set(
                "TOKEN",
                Zeroizing::new("initial".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap();
        let second = LocalSecretStore::load(&path).unwrap();
        let barrier = Arc::new(Barrier::new(2));
        let writers = [(first.clone(), "first"), (second, "second")].map(|(store, value)| {
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                match store.set_with_revision(
                    "TOKEN",
                    Zeroizing::new(value.to_owned()),
                    SecretLevel::Agent,
                    Some(1),
                ) {
                    Ok(revision) => revision,
                    Err(HermesError::Conflict(_)) => 0,
                    Err(error) => panic!("unexpected write failure: {error}"),
                }
            })
        });
        let mut revisions = writers.map(|writer| writer.join().unwrap());
        revisions.sort_unstable();
        assert_eq!(revisions, [0, 2]);
        assert_eq!(first.revision("TOKEN").unwrap(), Some(2));
        assert!(["first", "second"].contains(&first.get("TOKEN").unwrap().unwrap().as_str()));
    }

    #[cfg(unix)]
    #[test]
    fn mutate_locked_holds_exclusive_lock_and_persists_and_clears_entries() {
        use std::fs::TryLockError;

        use super::SecretScope;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        let lock_path = directory.path().join(".env.lock");

        let stored = SecretScope::mutate_locked(&path, false, |scope| {
            let probe = std::fs::File::open(&lock_path).unwrap();
            assert!(
                matches!(probe.try_lock(), Err(TryLockError::WouldBlock)),
                "mutation lock was not held for the whole callback"
            );
            scope.set("TOKEN", "locked-secret")?;
            Ok((true, scope.get("TOKEN").is_some()))
        })
        .unwrap();
        assert!(stored);
        assert_eq!(
            SecretScope::load(&path, false)
                .unwrap()
                .get("TOKEN")
                .unwrap()
                .as_str(),
            "locked-secret"
        );
        std::fs::File::open(&lock_path).unwrap().try_lock().unwrap();

        let removed = SecretScope::mutate_locked(&path, false, |scope| {
            let probe = std::fs::File::open(&lock_path).unwrap();
            assert!(
                matches!(probe.try_lock(), Err(TryLockError::WouldBlock)),
                "mutation lock was not held while clearing an entry"
            );
            let existed = scope.remove("TOKEN");
            Ok((true, existed))
        })
        .unwrap();
        assert!(removed);
        assert!(
            SecretScope::load(&path, false)
                .unwrap()
                .get("TOKEN")
                .is_none()
        );
    }

    #[test]
    fn independent_file_handles_observe_cross_handle_updates_and_deletes_immediately() {
        use super::{LocalSecretStore, SecretLevel, SecretStore};
        use zeroize::Zeroizing;

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("shared.env");
        let handle_a = LocalSecretStore::load(&path).unwrap();
        let handle_b = LocalSecretStore::load(&path).unwrap();

        handle_b
            .set(
                "TOKEN",
                Zeroizing::new("from-b".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap();
        assert_eq!(handle_a.get("TOKEN").unwrap().unwrap().as_str(), "from-b");
        assert_eq!(handle_a.names().unwrap(), vec!["TOKEN".to_owned()]);

        assert!(handle_b.delete("TOKEN", SecretLevel::Agent).unwrap());
        assert_eq!(handle_a.get("TOKEN").unwrap(), None);
        assert_eq!(handle_a.names().unwrap(), Vec::<String>::new());
        assert!(!handle_a.delete("TOKEN", SecretLevel::Agent).unwrap());
        let tombstone_rev = handle_a.current_revision("TOKEN").unwrap();
        assert_eq!(tombstone_rev, 2);
        assert_eq!(
            handle_a
                .set_with_revision(
                    "TOKEN",
                    Zeroizing::new("recreated-by-a".to_owned()),
                    SecretLevel::Agent,
                    Some(tombstone_rev),
                )
                .unwrap(),
            3
        );
        assert_eq!(
            handle_b.get("TOKEN").unwrap().unwrap().as_str(),
            "recreated-by-a"
        );
    }

    #[test]
    fn aliased_paths_and_symlinked_parents_share_file_mutation_lock() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        use super::{HermesError, LocalSecretStore, SecretLevel, SecretStore, file_mutation_lock};
        use zeroize::Zeroizing;

        let directory = tempfile::tempdir().unwrap();
        let real_root = directory.path().join("real");
        let profile_dir = real_root.join("profile");
        std::fs::create_dir_all(&profile_dir).unwrap();
        let canonical_path = profile_dir.join("shared.env");
        let dotdot_path = profile_dir.join("sub").join("..").join("shared.env");

        let lock_canonical = file_mutation_lock(&canonical_path);
        let lock_dotdot = file_mutation_lock(&dotdot_path);
        assert!(Arc::ptr_eq(&lock_canonical, &lock_dotdot));

        #[cfg(unix)]
        {
            let link_root = directory.path().join("link");
            std::os::unix::fs::symlink(&real_root, &link_root).unwrap();
            // Direct symlink parent directory is refused symmetrically on load.
            let direct_symlink_parent = link_root.join("direct.env");
            let err = LocalSecretStore::load(&direct_symlink_parent).unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{err:?}");

            // `file_mutation_lock` still canonicalizes through symlinked ancestors, while
            // `LocalSecretStore::load` refuses symlinked ancestors symmetrically with `save_atomic`.
            let linked_profile_path = link_root.join("profile").join("shared.env");
            let lock_linked = file_mutation_lock(&linked_profile_path);
            assert!(Arc::ptr_eq(&lock_canonical, &lock_linked));
            let ancestor_err = LocalSecretStore::load(&linked_profile_path).unwrap_err();
            assert!(
                matches!(ancestor_err, HermesError::Security(_)),
                "{ancestor_err:?}"
            );

            let first = LocalSecretStore::load(&dotdot_path).unwrap();
            let second = LocalSecretStore::load(&canonical_path).unwrap();

            // Verify both handles can persist individually.
            let rev1 = first
                .set_with_revision(
                    "TOKEN",
                    Zeroizing::new("from-dotdot".to_owned()),
                    SecretLevel::Agent,
                    Some(0),
                )
                .unwrap();
            assert_eq!(rev1, 1);
            assert!(!profile_dir.join("sub").exists());
            let rev2 = second
                .set_with_revision(
                    "TOKEN",
                    Zeroizing::new("from-linked".to_owned()),
                    SecretLevel::Agent,
                    Some(1),
                )
                .unwrap();
            assert_eq!(rev2, 2);

            // Verify concurrent CAS races across aliased paths serialize cleanly on every round.
            for expected in 2..7 {
                let barrier = Arc::new(Barrier::new(2));
                let writers = [(first.clone(), "dotdot"), (second.clone(), "linked")].map(
                    |(store, value)| {
                        let barrier = Arc::clone(&barrier);
                        thread::spawn(move || {
                            barrier.wait();
                            match store.set_with_revision(
                                "TOKEN",
                                Zeroizing::new(format!("{value}-{expected}")),
                                SecretLevel::Agent,
                                Some(expected),
                            ) {
                                Ok(revision) => revision,
                                Err(HermesError::Conflict(_)) => 0,
                                Err(error) => panic!("unexpected write failure: {error}"),
                            }
                        })
                    },
                );
                let mut revisions = writers.map(|writer| writer.join().unwrap());
                revisions.sort_unstable();
                assert_eq!(revisions, [0, expected + 1]);
            }
            assert_eq!(first.revision("TOKEN").unwrap(), Some(7));
            assert_eq!(second.revision("TOKEN").unwrap(), Some(7));
            assert!(!profile_dir.join("sub").exists());
        }
    }

    #[test]
    fn isolated_scopes_ignore_ambient_file_env_and_reject_dangling_symlinks_and_preserve_cr() {
        use super::{SecretScope, quote_env_value, unquote_env_value};

        let directory = tempfile::tempdir().unwrap();
        let host_secret_file = directory.path().join("host-gateway-token");
        write_test_env(&host_secret_file, "host-super-secret-token\n");

        let isolated_path = directory.path().join("isolated.env");
        let mut isolated = SecretScope::load_with_file_env(&isolated_path, false, |env_key| {
            (env_key == "HERMES_GATEWAY_BEARER_TOKEN_FILE")
                .then(|| host_secret_file.as_os_str().to_os_string())
        })
        .unwrap();
        assert!(!isolated.allows_process_env_fallback());
        assert!(isolated.get("HERMES_GATEWAY_BEARER_TOKEN").is_none());
        isolated.set("TENANT_KEY", "line1\rline2\\end").unwrap();
        isolated.save_atomic().unwrap();

        let on_disk = std::fs::read_to_string(&isolated_path).unwrap();
        assert!(!on_disk.contains("host-super-secret-token"));
        let reloaded = SecretScope::load(&isolated_path, false).unwrap();
        assert_eq!(
            reloaded.get("TENANT_KEY").unwrap().as_str(),
            "line1\rline2\\end"
        );
        assert_eq!(
            unquote_env_value(&quote_env_value("a\rb\nc\\d\te")).as_str(),
            "a\rb\nc\\d\te"
        );

        let default_path = directory.path().join("default.env");
        let default_scope = SecretScope::load_with_file_env(&default_path, true, |env_key| {
            (env_key == "HERMES_GATEWAY_BEARER_TOKEN_FILE")
                .then(|| host_secret_file.as_os_str().to_os_string())
        })
        .unwrap();
        assert!(default_scope.allows_process_env_fallback());
        assert_eq!(
            default_scope
                .get("HERMES_GATEWAY_BEARER_TOKEN")
                .unwrap()
                .as_str(),
            "host-super-secret-token"
        );

        #[cfg(unix)]
        {
            let dangling = directory.path().join("dangling.env");
            std::os::unix::fs::symlink(directory.path().join("nonexistent-target"), &dangling)
                .unwrap();
            let err = SecretScope::load(&dangling, false).unwrap_err();
            assert!(err.to_string().contains("refusing symlink"), "{err}");

            // save_atomic must also refuse symlink destination and leave no temp files behind.
            let scope_to_symlink = SecretScope {
                path: Some(dangling.clone()),
                entries: std::collections::BTreeMap::new(),
                file_entries: std::collections::BTreeMap::new(),
                revisions: std::collections::BTreeMap::new(),
                fallback_process_env: false,
                inherits_default_logins: true,
                lent_keys: std::collections::BTreeSet::new(),
                captured: std::sync::Arc::new(std::sync::RwLock::new(
                    std::collections::BTreeMap::new(),
                )),
            };
            let save_err = scope_to_symlink.save_atomic().unwrap_err();
            assert!(
                save_err.to_string().contains("refusing symlink"),
                "{save_err}"
            );
            let leftover_temps: Vec<_> = std::fs::read_dir(directory.path())
                .unwrap()
                .filter_map(Result::ok)
                .filter(|entry| entry.file_name().to_string_lossy().contains(".env.tmp."))
                .collect();
            assert!(leftover_temps.is_empty());
        }
    }

    #[test]
    fn hr15_and_hr18_save_atomic_limits_symlink_ancestors_error_paths_and_quotes() {
        use super::{
            LocalSecretStore, MAX_ENV_FILE_BYTES, SecretLevel, SecretScope, SecretStore,
            unquote_env_value,
        };
        use zeroize::Zeroizing;

        // Single-quoted values are verbatim; double-quoted values unescape.
        assert_eq!(
            unquote_env_value(r#"'a\nb\"c\\d'"#).as_str(),
            r#"a\nb\"c\\d"#
        );
        assert_eq!(unquote_env_value(r#""a\nb\"c\\d""#).as_str(), "a\nb\"c\\d");

        let dir = tempfile::tempdir().unwrap();
        let env_path = dir.path().join(".env");
        let store = LocalSecretStore::load(&env_path).unwrap();
        store
            .set(
                "TELEGRAM_ALLOWED_CHATS",
                Zeroizing::new("7,-100".to_owned()),
                SecretLevel::Agent,
            )
            .unwrap();
        let before = std::fs::read_to_string(&env_path).unwrap();

        // Invalid TELEGRAM_ALLOWED_CHATS and > 1 MiB writes fail without overwriting `.env`.
        for bad in ["", "   ", ",", "abc", "7,abc"] {
            assert!(
                store
                    .set(
                        "TELEGRAM_ALLOWED_CHATS",
                        Zeroizing::new(bad.to_owned()),
                        SecretLevel::Agent,
                    )
                    .is_err(),
                "expected rejection for '{bad}'"
            );
            assert_eq!(std::fs::read_to_string(&env_path).unwrap(), before);
        }
        let oversized = "x".repeat(usize::try_from(MAX_ENV_FILE_BYTES).unwrap() + 1);
        assert!(
            store
                .set("BIG_KEY", Zeroizing::new(oversized), SecretLevel::Agent)
                .is_err()
        );
        assert_eq!(std::fs::read_to_string(&env_path).unwrap(), before);
        assert!(SecretScope::load(&env_path, false).is_ok());

        // read_secret_file omits raw file paths from error messages.
        let secret_marker = "secret-mount-path-marker-991";
        let missing = dir.path().join(secret_marker);
        let err = read_secret_file(&missing, "OPENAI_API_KEY")
            .unwrap_err()
            .to_string();
        assert!(err.contains("OPENAI_API_KEY_FILE"));
        assert!(!err.contains(secret_marker), "{err}");

        let as_dir = dir.path().join(format!("{secret_marker}-dir"));
        std::fs::create_dir(&as_dir).unwrap();
        let err = read_secret_file(&as_dir, "OPENAI_API_KEY")
            .unwrap_err()
            .to_string();
        assert!(!err.contains(secret_marker), "{err}");

        let bad_chats = dir.path().join(format!("{secret_marker}-chats"));
        write_test_env(&bad_chats, "abc\n");
        let err = read_secret_file(&bad_chats, "TELEGRAM_ALLOWED_CHATS")
            .unwrap_err()
            .to_string();
        assert!(err.contains("TELEGRAM_ALLOWED_CHATS_FILE"));
        assert!(!err.contains(secret_marker), "{err}");

        #[cfg(unix)]
        {
            use std::os::unix::fs::{PermissionsExt, symlink};

            let unreadable = dir.path().join(format!("{secret_marker}-mode0"));
            std::fs::write(&unreadable, "val").unwrap();
            std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o000)).unwrap();
            let err = read_secret_file(&unreadable, "OPENAI_API_KEY")
                .unwrap_err()
                .to_string();
            assert!(!err.contains(secret_marker), "{err}");

            // Grandparent symlink ancestor is rejected on SecretScope::load.
            let real_anc = dir.path().join("real-anc");
            std::fs::create_dir_all(real_anc.join("sub")).unwrap();
            let link_anc = dir.path().join("link-anc");
            symlink(&real_anc, &link_anc).unwrap();
            let err = SecretScope::load(&link_anc.join("sub").join(".env"), false)
                .unwrap_err()
                .to_string();
            assert!(err.contains("refusing symlink"), "{err}");

            // Nonexistent component before `..` cannot mask a symlink ancestor prior to canonicalization.
            let masked = dir
                .path()
                .join("missing")
                .join("..")
                .join("link-anc")
                .join(".env");
            assert!(matches!(
                LocalSecretStore::load(&masked),
                Err(super::HermesError::Security(_))
            ));
        }
    }

    #[test]
    fn expanded_env_secret_keys_and_file_backed_keys_are_registered_and_unique() {
        use std::collections::BTreeSet;

        let unique_known: BTreeSet<&str> = KNOWN_ENV_SECRET_KEYS.iter().copied().collect();
        assert_eq!(
            unique_known.len(),
            KNOWN_ENV_SECRET_KEYS.len(),
            "KNOWN_ENV_SECRET_KEYS must not contain duplicates"
        );
        let unique_file_backed: BTreeSet<&str> =
            super::FILE_BACKED_ENV_KEYS.iter().copied().collect();
        assert_eq!(
            unique_file_backed.len(),
            super::FILE_BACKED_ENV_KEYS.len(),
            "FILE_BACKED_ENV_KEYS must not contain duplicates"
        );

        for key in [
            "HERMES_PEER_PASS_SECRET",
            "HERMES_PEER_PASS_PROVIDER_KEY",
            "LANGFUSE_SECRET_KEY",
            "LANGFUSE_PUBLIC_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "AZURE_OPENAI_API_KEY",
            "PERPLEXITY_API_KEY",
            "FIRECRAWL_API_KEY",
            "EXA_API_KEY",
            "BROWSERBASE_API_KEY",
            "E2B_API_KEY",
            "MISTRAL_API_KEY",
            "COHERE_API_KEY",
            "VOYAGE_API_KEY",
            "DEEPGRAM_API_KEY",
            "CARTESIA_API_KEY",
            "REPLICATE_API_TOKEN",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "GITHUB_TOKEN",
            "GH_TOKEN",
            "SLACK_SIGNING_SECRET",
            "DISCORD_WEBHOOK_URL",
        ] {
            assert!(
                super::is_known_env_secret_key(key),
                "missing known env secret key {key}"
            );
        }
        for key in [
            "HERMES_PEER_PASS_SECRET",
            "HERMES_PEER_PASS_PROVIDER_KEY",
            "LANGFUSE_SECRET_KEY",
            "LANGFUSE_PUBLIC_KEY",
        ] {
            assert!(
                super::FILE_BACKED_ENV_KEYS.contains(&key),
                "missing file-backed env key {key}"
            );
        }
    }

    #[test]
    fn peer_pass_and_langfuse_env_keys_are_redacted_only_with_fallback() {
        let directory = tempfile::tempdir().unwrap();
        let env_path = directory.path().join(".env");
        let fallback = super::SecretScope::load_with_file_env(&env_path, true, |_| None).unwrap();
        let isolated = super::SecretScope::load_with_file_env(&env_path, false, |_| None).unwrap();

        let cases = [
            (
                "HERMES_PEER_PASS_SECRET",
                concat!("synthetic-peer-pass-", "value-01"),
            ),
            (
                "HERMES_PEER_PASS_PROVIDER_KEY",
                concat!("synthetic-peer-provider-", "value-02"),
            ),
            (
                "LANGFUSE_SECRET_KEY",
                concat!("synthetic-langfuse-", "value-03"),
            ),
            (
                "LANGFUSE_PUBLIC_KEY",
                concat!("synthetic-langfuse-", "value-04"),
            ),
        ];
        for (target_key, secret_value) in cases {
            let input = format!("trace payload {secret_value} end");
            let env = |key: &str| {
                (key == target_key).then(|| super::Zeroizing::new(secret_value.to_owned()))
            };
            assert_eq!(
                fallback.redact_with_env(&input, env),
                "trace payload [REDACTED] end",
                "{target_key} was not redacted with env fallback"
            );
            assert_eq!(
                isolated.redact_with_env(&input, env),
                input,
                "{target_key} leaked env fallback into isolated scope"
            );
        }
    }

    #[test]
    fn clamp_split_for_secret_matches_full_scan_on_ascii_and_multibyte_boundaries() {
        fn reference_clamp(text: &str, secret: &str, mut split: usize) -> usize {
            if secret.is_empty() {
                return split;
            }
            let mut cursor = 0_usize;
            while let Some(found) = text.get(cursor..).and_then(|rest| rest.find(secret)) {
                let start = cursor + found;
                let Some(end) = start.checked_add(secret.len()) else {
                    break;
                };
                if start < split && end > split {
                    split = start;
                }
                let advance = text[start..].chars().next().map_or(1, char::len_utf8);
                cursor = start.saturating_add(advance);
            }
            let candidate = text.char_indices().find_map(|(index, _)| {
                let suffix = text.get(index..)?;
                (suffix.len() <= secret.len() && secret.starts_with(suffix)).then_some(index)
            });
            if let Some(candidate) = candidate
                && candidate < split
            {
                split = candidate;
            }
            split
        }

        let long_prefix = format!("{}éésec", "x".repeat(4_096));
        let cases: &[(&str, &str)] = &[
            ("", "secret"),
            ("plain", ""),
            ("aaaaa", "aaaa"),
            ("xxaaaa", "aaaaaa"),
            ("é", "a"),
            ("aé", "éx"),
            ("éé", "é"),
            ("xxxxéab", "ab1"),
            ("xxxxéab", "éab1"),
            ("prefix-日本語-tok", "token-secret"),
            (long_prefix.as_str(), "secret-token"),
        ];
        for &(text, secret) in cases {
            let mut splits: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
            splits.push(text.len());
            for split in splits {
                let mut actual = split;
                super::clamp_split_for_secret(text, secret, &mut actual);
                let expected = reference_clamp(text, secret, split);
                assert_eq!(
                    actual,
                    expected,
                    "mismatch for text len {}, secret '{secret}', split {split}",
                    text.len()
                );
                assert!(text.is_char_boundary(actual));
            }
        }
    }

    /// Values a sourcing shell would expand, split, or run take the
    /// single-quote form, which every reader of the file keeps byte-exact.
    #[test]
    fn shell_active_values_take_the_single_quote_form() {
        use super::{quote_env_value, unquote_env_value};

        for token in [
            "pw$Qr123",
            "run`id`",
            "sp ace $(id)",
            "abc;id",
            "https://hooks.example/x?a=1&b=2",
            "a|b",
            "a<b",
            "a>b",
            "a(b",
            "a)b",
            "a\\$b",
            "~root",
        ] {
            let expected = format!("'{token}'");
            assert_eq!(quote_env_value(token).as_str(), expected, "{token}");
            assert_eq!(unquote_env_value(&expected).as_str(), token, "{token}");
        }
    }

    /// Values single quotes would change keep a form both readers of the file
    /// read back byte-exact. A value whose only shell-active text sits inside a
    /// `${NAME}` / `${NAME:-default}` template stays bare, so a sourcing shell
    /// expands it exactly where this loader reads the line verbatim; a space
    /// keeps the double quotes around `;` and parentheses; a value whose
    /// backslashes dotenv dialects would unescape inside single quotes, one
    /// ending in a backslash, and one holding a single quote take the
    /// double-quote form, where the escaped `$` keeps the value inert for a
    /// sourcing shell too; a plain value stays bare.
    #[test]
    fn values_single_quotes_would_change_keep_their_form() {
        use super::quote_env_value;

        let cases: &[(&str, &str)] = &[
            ("${SOME_BASE}/v1", "SOME_SECRET=${SOME_BASE}/v1"),
            (
                "${SOME_BASE:-http://localhost:1}/v1",
                "SOME_SECRET=${SOME_BASE:-http://localhost:1}/v1",
            ),
            (
                "${SOME_URL:-https://h/x?a=1&b=(2)}",
                "SOME_SECRET=${SOME_URL:-https://h/x?a=1&b=(2)}",
            ),
            (
                "${SOME_BASE} (prod);",
                "SOME_SECRET=\"${SOME_BASE} (prod);\"",
            ),
            ("\\${SOME_BASE:-a;id}", "SOME_SECRET='\\${SOME_BASE:-a;id}'"),
            ("${SOME_BASE:-<(id)}", "SOME_SECRET='${SOME_BASE:-<(id)}'"),
            ("a\\\\b$c", "SOME_SECRET=\"a\\\\\\\\b\\$c\""),
            ("a$b\\", "SOME_SECRET=\"a\\$b\\\\\""),
            ("a$b'c", "SOME_SECRET=\"a\\$b'c\""),
            ("plain-token_1.2", "SOME_SECRET=plain-token_1.2"),
            ("", "SOME_SECRET="),
        ];
        for &(value, line) in cases {
            let quoted = quote_env_value(value);
            assert_eq!(format!("SOME_SECRET={}", quoted.as_str()), line, "{value}");
        }
    }

    /// A template beside a static shell metacharacter never takes the
    /// single-quote form, which would hide the span from a sourcing shell: the
    /// double-quote form keeps the span expandable while the metacharacter
    /// outside it stays inert.
    #[test]
    fn template_beside_a_static_metacharacter_takes_the_double_quote_form() {
        use super::quote_env_value;

        assert_eq!(
            quote_env_value("${BASE}/v1?x=1&y=2").as_str(),
            "\"${BASE}/v1?x=1&y=2\""
        );
        assert_eq!(
            quote_env_value("${BASE}/v1;x=1").as_str(),
            "\"${BASE}/v1;x=1\""
        );
    }

    /// A raw line break inside a `${NAME:-default}` span ends the span, so the
    /// value takes the double-quote form with the dollar and the breaks
    /// escaped: one physical `.env` line that reloads to the original bytes,
    /// with no `EVIL=1` entry a line-oriented reader could pick up.
    #[test]
    fn newline_inside_a_template_span_never_splits_the_env_line() {
        use super::SecretScope;

        let value = "${X:-x\nEVIL=1\n#}";
        let directory = tempfile::tempdir().unwrap();
        let env_path = directory.path().join(".env");
        let mut scope = SecretScope::load(&env_path, false).unwrap();
        scope.set("SOME_SECRET", value).unwrap();
        scope.save_atomic().unwrap();

        let saved = std::fs::read_to_string(&env_path).unwrap();
        let entries: Vec<&str> = saved
            .lines()
            .filter(|line| !line.starts_with('#'))
            .collect();
        assert_eq!(
            entries,
            ["SOME_SECRET=\"\\${X:-x\\nEVIL=1\\n#}\""],
            "the entry must stay on one physical line: {saved:?}"
        );

        let reloaded = SecretScope::load(&env_path, false).unwrap();
        assert_eq!(
            reloaded.get("SOME_SECRET").as_deref().map(String::as_str),
            Some(value)
        );
        assert!(reloaded.get("EVIL").is_none());
        assert_eq!(reloaded.keys(), ["SOME_SECRET"]);
    }

    /// A saved value survives being sourced by a shell byte-exact, and a
    /// `${NAME}` template stays expandable by that shell.
    #[test]
    fn saved_values_survive_being_sourced_by_a_shell() {
        use super::SecretScope;

        let Some(bash) = bash_executable() else {
            return;
        };

        for token in [
            "pw$Qr123",
            "run`id`",
            "sp ace $(id)",
            "abc;id",
            "https://hooks.example/x?a=1&b=2",
            "~root",
        ] {
            let directory = tempfile::tempdir().unwrap();
            let env_path = directory.path().join(".env");
            let mut scope = SecretScope::load(&env_path, false).unwrap();
            scope.set("SOME_SECRET", token).unwrap();
            scope.save_atomic().unwrap();

            let sourced = sourced_env_value(&bash, &env_path);
            assert!(
                sourced.status.success(),
                "{token}: {}",
                String::from_utf8_lossy(&sourced.stderr)
            );
            assert_eq!(String::from_utf8_lossy(&sourced.stdout), token, "{token}");
        }

        // A template stays out of the single quotes so a sourcing shell still
        // expands it, exactly like the loader that reads the line verbatim;
        // shell-active text beside the span takes the double-quote form,
        // which keeps the metacharacters inert while the span still expands.
        for (token, sourced_value) in [
            ("${SOME_BASE}/v1", "x/v1"),
            ("${SOME_BASE}/v1?x=1&y=2", "x/v1?x=1&y=2"),
        ] {
            let directory = tempfile::tempdir().unwrap();
            let env_path = directory.path().join(".env");
            let mut scope = SecretScope::load(&env_path, false).unwrap();
            scope.set("SOME_SECRET", token).unwrap();
            scope.save_atomic().unwrap();
            let sourced = sourced_env_value(&bash, &env_path);
            assert!(
                sourced.status.success(),
                "{token}: {}",
                String::from_utf8_lossy(&sourced.stderr)
            );
            assert_eq!(
                String::from_utf8_lossy(&sourced.stdout),
                sourced_value,
                "{token}"
            );
        }
    }

    /// A single quote beside a command substitution takes the double-quote
    /// form, where the escaped `$` and backtick keep the value byte-exact for a
    /// sourcing shell: nothing runs, the loader reads the same bytes back, and
    /// a template span in such a value still expands.
    #[test]
    fn command_substitution_beside_a_single_quote_never_executes_when_sourced() {
        use super::SecretScope;

        let Some(bash) = bash_executable() else {
            return;
        };

        for (token, sourced_value) in [
            ("a'$(id)", "a'$(id)"),
            ("a'`id`", "a'`id`"),
            ("a'${SOME_BASE}/v1", "a'x/v1"),
        ] {
            let directory = tempfile::tempdir().unwrap();
            let env_path = directory.path().join(".env");
            let mut scope = SecretScope::load(&env_path, false).unwrap();
            scope.set("SOME_SECRET", token).unwrap();
            scope.save_atomic().unwrap();

            let reloaded = SecretScope::load(&env_path, false).unwrap();
            assert_eq!(
                reloaded.get("SOME_SECRET").as_deref().map(String::as_str),
                Some(token),
                "{token}"
            );

            let sourced = sourced_env_value(&bash, &env_path);
            assert!(
                sourced.status.success(),
                "{token}: {}",
                String::from_utf8_lossy(&sourced.stderr)
            );
            let output = String::from_utf8_lossy(&sourced.stdout);
            assert_eq!(output, sourced_value, "{token}");
            assert!(!output.contains("uid="), "{token}: {output}");
        }
    }

    /// The double-quote form a single quote forces escapes every `$` and
    /// backtick outside a template span, so a sourcing shell reads the value
    /// byte-exact instead of expanding or running part of it, while a valid
    /// template span stays expandable.
    #[test]
    fn double_quote_form_escapes_dollars_and_backticks_but_keeps_templates() {
        use super::quote_env_value;

        let cases: &[(&str, &str)] = &[
            ("a'$(id)", "SOME_SECRET=\"a'\\$(id)\""),
            ("a'`id`", "SOME_SECRET=\"a'\\`id\\`\""),
            ("a'${SOME_BASE}/v1", "SOME_SECRET=\"a'${SOME_BASE}/v1\""),
            (
                "a'${SOME_BASE:-b$(id)}",
                "SOME_SECRET=\"a'\\${SOME_BASE:-b\\$(id)}\"",
            ),
        ];
        for &(value, line) in cases {
            assert_eq!(
                format!("SOME_SECRET={}", quote_env_value(value).as_str()),
                line,
                "{value}"
            );
        }
    }

    /// A saved value replaces the first assignment of its key in place and
    /// drops every later duplicate: a plain repeat, an `export` line, and two
    /// multiline quoted values all count as assignments of the same key, and
    /// no stale copy of the key survives the save.
    #[test]
    fn save_whole_dotenv_assignment_replaces_the_first_match_and_drops_later_duplicates() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        write_test_env(
            &path,
            concat!(
                "# provider credentials\n",
                "OTHER=keep\n",
                "TOKEN=\"alpha\n",
                "beta\"\n",
                "export TOKEN=stale-export\n",
                "TOKEN=\"gamma\n",
                "delta\"\n",
                "UNRELATED=keep-too\n",
            ),
        );

        super::save_whole_dotenv_assignment(&path, "TOKEN", "new-value").unwrap();

        let saved = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            saved,
            concat!(
                "# provider credentials\n",
                "OTHER=keep\n",
                "TOKEN=new-value\n",
                "UNRELATED=keep-too\n",
            )
        );
        let reloaded = super::SecretScope::load(&path, false).unwrap();
        assert_eq!(reloaded.get("TOKEN").unwrap().as_str(), "new-value");
        assert_eq!(reloaded.keys(), ["OTHER", "TOKEN", "UNRELATED"]);
    }

    /// Quoted key names, `export` prefixes, and whitespace around the `=` all
    /// count as assignments of the key, so a saved value replaces the first
    /// and drops the rest.
    #[test]
    fn save_whole_dotenv_assignment_collapses_quoted_key_names_and_export_prefixes() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        write_test_env(
            &path,
            concat!(
                "\"TOKEN\"=quoted-old\n",
                "export TOKEN=exported-old\n",
                "TOKEN  =  spaced-old\n",
                "KEEP=1\n",
            ),
        );

        super::save_whole_dotenv_assignment(&path, "TOKEN", "new-value").unwrap();

        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "TOKEN=new-value\nKEEP=1\n"
        );
    }

    /// An entry whose quote never closes is an assignment of its key: saving
    /// that key drops the broken entry without eating the unrelated keys that
    /// follow it, and saving another key next to it leaves the broken entry
    /// untouched.
    #[test]
    fn save_whole_dotenv_assignment_drops_an_unclosed_quote_without_eating_later_keys() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        write_test_env(&path, "BROKEN=\"never closed\nOTHER=keep\nMORE=also-keep\n");

        super::save_whole_dotenv_assignment(&path, "BROKEN", "fixed").unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "BROKEN=fixed\nOTHER=keep\nMORE=also-keep\n"
        );

        write_test_env(&path, "BROKEN=\"never closed\nOTHER=old\n");
        super::save_whole_dotenv_assignment(&path, "OTHER", "new").unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "BROKEN=\"never closed\nOTHER=new\n"
        );

        // A broken entry at end of file keeps the file's missing final newline.
        write_test_env(&path, "BROKEN=\"oops\nOTHER=keep");
        super::save_whole_dotenv_assignment(&path, "BROKEN", "fixed").unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "BROKEN=fixed\nOTHER=keep"
        );
    }

    /// A UTF-8 byte order mark, `\r\n` line endings, comments, and unrelated
    /// keys survive a save verbatim, and a brand-new key appends cleanly: one
    /// leading newline is added only when the file lacks a trailing newline,
    /// and the appended line reuses the file's own line-ending style.
    #[test]
    fn save_whole_dotenv_assignment_preserves_bom_and_crlf_and_appends_new_keys() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        write_test_env(
            &path,
            "\u{feff}# credentials\r\nEXISTING=one\r\nTOKEN=old\r\n",
        );

        super::save_whole_dotenv_assignment(&path, "TOKEN", "new").unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "\u{feff}# credentials\r\nEXISTING=one\r\nTOKEN=new\r\n"
        );

        super::save_whole_dotenv_assignment(&path, "FRESH_KEY", "added").unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "\u{feff}# credentials\r\nEXISTING=one\r\nTOKEN=new\r\nFRESH_KEY=added\r\n"
        );

        write_test_env(&path, "EXISTING=one");
        super::save_whole_dotenv_assignment(&path, "FRESH_KEY", "added").unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "EXISTING=one\nFRESH_KEY=added\n"
        );
    }

    /// The key policy matches names case-insensitively only where the
    /// operating system itself treats environment variable names that way.
    #[test]
    fn dotenv_key_policy_matches_case_insensitively_only_where_the_os_does() {
        assert!(super::dotenv_keys_match("TOKEN", "TOKEN"));
        assert!(super::dotenv_keys_match("_A1", "_A1"));
        assert!(!super::dotenv_keys_match("TOKEN", "TOKEN2"));
        assert!(!super::dotenv_keys_match("OTHER", "TOKEN"));
        #[cfg(windows)]
        {
            assert!(super::dotenv_keys_match("token", "TOKEN"));
            assert!(super::dotenv_keys_match("Token", "TOKEN"));
        }
        #[cfg(not(windows))]
        {
            assert!(!super::dotenv_keys_match("token", "TOKEN"));
        }
    }

    /// Saving into a missing `.env` creates it owner-only, and a symlinked
    /// `.env` path is refused without touching the link target.
    #[test]
    fn save_whole_dotenv_assignment_creates_missing_files_and_refuses_symlinks() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        super::save_whole_dotenv_assignment(&path, "TOKEN", "first").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "TOKEN=first\n");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        #[cfg(unix)]
        {
            let link = directory.path().join("linked.env");
            std::os::unix::fs::symlink(&path, &link).unwrap();
            let error = super::save_whole_dotenv_assignment(&link, "TOKEN", "second").unwrap_err();
            assert!(error.to_string().contains("symlink"), "{error}");
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "TOKEN=first\n");
        }
    }

    /// Invalid keys and NUL-bearing values are refused before the file is
    /// touched at all.
    #[test]
    fn save_whole_dotenv_assignment_rejects_invalid_keys_and_nul_values_without_writing() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".env");
        write_test_env(&path, "TOKEN=old\n");
        let before = std::fs::read(&path).unwrap();

        let error = super::save_whole_dotenv_assignment(&path, "1BAD", "x").unwrap_err();
        assert!(
            error.to_string().contains("must match [A-Za-z_]"),
            "{error}"
        );
        let error = super::save_whole_dotenv_assignment(&path, "TOKEN", "nul\0byte").unwrap_err();
        assert!(error.to_string().contains("NUL"), "{error}");
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }
}
