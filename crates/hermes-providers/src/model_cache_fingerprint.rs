//! Canonical model-list cache fingerprints, disk row integrity, and bounded
//! model-list caching.
//!
//! A provider plugin may build its model list from its saved settings. The
//! model-list cache therefore keys each row on both the provider's credential
//! material and, when present, the settings of the owning plugin and the parent
//! plugin of a companion provider. Settings are reduced to a canonical,
//! type-preserving digest before they are added to a fingerprint, so raw
//! settings never enter a cache row or its debug output.
//!
//! The credential scope is resolved once ([`cache_credential_scope`]): the
//! legacy OpenAI picker row is bound through the direct API provider
//! (`openai-api`), so a row written under one API key is never served to an
//! unauthenticated or differently keyed picker. The disk row helpers that read
//! and write `provider_models_cache.json` rows sit together below the
//! fingerprint, so row shape and row validity have one owner.
//!
//! Canonical settings encoding is deterministic and bounded:
//!
//! - maps are ordered by a length-prefixed, type-tagged key and value encoding,
//! - sets are ordered by their canonical child encoding and de-duplicated,
//! - sequences keep their order,
//! - every variable-length field is length-prefixed,
//! - non-finite floats, excessive depth, and excessive node or byte counts are
//!   rejected with [`hermes_core::HermesError`].
//!
//! The cache is configured with a TTL (one hour by default) and is bounded to
//! [`MAX_CACHED_PROVIDERS`] entries. When a cached row's fingerprint differs
//! from the current fingerprint, the cache clears the provider's own model memo
//! through [`ProviderMemoHook`] before fetching, so a memoized stale list cannot
//! be written back as current.

use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::fmt;
use std::time::{Duration, Instant};

use hermes_core::{HermesError, HermesResult};
use hermes_security::Redactor;
use serde_json::{Map, Value};
use zeroize::Zeroizing;

/// Maximum nesting depth accepted by the canonical settings encoder.
///
/// The root value is at depth zero. Deeper trees are rejected fail-closed
/// before recursion can exhaust the stack.
pub const MAX_SETTINGS_DEPTH: usize = 64;

/// Maximum number of value nodes and map keys accepted in one settings tree.
pub const MAX_SETTINGS_NODES: usize = 16_384;

/// Maximum canonical byte length accepted for one settings tree.
pub const MAX_SETTINGS_BYTES: usize = 1_048_576;

/// Maximum number of providers retained in a [`ModelListCache`].
pub const MAX_CACHED_PROVIDERS: usize = 128;

/// Default lifetime of one cached model list.
pub const DEFAULT_MODEL_LIST_CACHE_TTL: Duration = Duration::from_hours(1);

const FRAME_BYTES: usize = 8;
const SETTINGS_DIGEST_DOMAIN: &[u8] = b"hermes.model-list.settings.v1";
const FINGERPRINT_DOMAIN: &[u8] = b"hermes.model-list.cache-fingerprint.v1";

const VALUE_TAG_NULL: u8 = 0x00;
const VALUE_TAG_BOOL: u8 = 0x01;
const VALUE_TAG_INT: u8 = 0x02;
const VALUE_TAG_UINT: u8 = 0x03;
const VALUE_TAG_FLOAT: u8 = 0x04;
const VALUE_TAG_STR: u8 = 0x05;
const VALUE_TAG_SEQ: u8 = 0x06;
const VALUE_TAG_SET: u8 = 0x07;
const VALUE_TAG_MAP: u8 = 0x08;

const KEY_TAG_NULL: u8 = 0x80;
const KEY_TAG_BOOL: u8 = 0x81;
const KEY_TAG_INT: u8 = 0x82;
const KEY_TAG_UINT: u8 = 0x83;
const KEY_TAG_FLOAT: u8 = 0x84;
const KEY_TAG_STR: u8 = 0x85;

/// A type-preserving canonical settings value.
///
/// The enum keeps scalar kinds distinct: `Int(1)`, `Uint(1)`, `Float(1.0)`,
/// `Str("1")`, and `Bool(true)` all encode differently. Maps use
/// [`SettingsKey`] so keys that differ only by type remain distinct entries.
///
/// The [`fmt::Debug`] implementation deliberately reports structure without
/// scalar contents because settings values can be secrets.
#[derive(Clone, PartialEq)]
pub enum SettingsValue {
    /// Absent or null settings value.
    Null,
    /// Boolean value.
    Bool(bool),
    /// Signed integer value.
    Int(i64),
    /// Unsigned integer value.
    Uint(u64),
    /// Finite floating-point value.
    ///
    /// Non-finite values are rejected when canonicalized or when constructed
    /// through [`SettingsValue::float`].
    Float(f64),
    /// UTF-8 string value.
    Str(String),
    /// Ordered sequence; element order is significant.
    Seq(Vec<SettingsValue>),
    /// Unordered set; element order is insignificant and duplicates collapse.
    Set(Vec<SettingsValue>),
    /// Map with type-preserving keys; entry order is insignificant.
    Map(Vec<(SettingsKey, SettingsValue)>),
}

/// A type-preserving canonical settings map key.
///
/// Keys are restricted to scalar kinds because nested collection keys are not
/// portable across settings formats. `Int(1)` and `Str("1")` are distinct keys
/// and both remain present in a [`SettingsValue::Map`].
///
/// The [`fmt::Debug`] implementation deliberately reports structure without
/// scalar contents because settings keys can carry sensitive identifiers.
#[derive(Clone, PartialEq)]
pub enum SettingsKey {
    /// Null key.
    Null,
    /// Boolean key.
    Bool(bool),
    /// Signed integer key.
    Int(i64),
    /// Unsigned integer key.
    Uint(u64),
    /// Finite floating-point key.
    Float(f64),
    /// UTF-8 string key.
    Str(String),
}

impl fmt::Debug for SettingsValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => formatter.write_str("Null"),
            Self::Bool(_) => formatter.write_str("Bool(..)"),
            Self::Int(_) => formatter.write_str("Int(..)"),
            Self::Uint(_) => formatter.write_str("Uint(..)"),
            Self::Float(_) => formatter.write_str("Float(..)"),
            Self::Str(_) => formatter.write_str("Str([REDACTED])"),
            Self::Seq(values) => formatter.debug_tuple("Seq").field(&values.len()).finish(),
            Self::Set(values) => formatter.debug_tuple("Set").field(&values.len()).finish(),
            Self::Map(entries) => formatter.debug_tuple("Map").field(&entries.len()).finish(),
        }
    }
}

impl fmt::Debug for SettingsKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => formatter.write_str("Null"),
            Self::Bool(_) => formatter.write_str("Bool(..)"),
            Self::Int(_) => formatter.write_str("Int(..)"),
            Self::Uint(_) => formatter.write_str("Uint(..)"),
            Self::Float(_) => formatter.write_str("Float(..)"),
            Self::Str(_) => formatter.write_str("Str([REDACTED])"),
        }
    }
}

impl SettingsValue {
    /// Construct a finite floating-point settings value.
    ///
    /// Returns [`HermesError::Validation`] for NaN or an infinity.
    pub fn float(value: f64) -> HermesResult<Self> {
        if value.is_finite() {
            Ok(Self::Float(value))
        } else {
            Err(non_finite_float_error())
        }
    }

    /// Convert a JSON value into canonical settings form.
    ///
    /// Accepts an owned [`Value`] or a reference to one. JSON objects become
    /// [`SettingsValue::Map`] with string keys, arrays become
    /// [`SettingsValue::Seq`], and every numeric kind keeps its own
    /// [`SettingsValue`] variant. The conversion enforces the same depth, node,
    /// and byte bounds as the canonical encoder.
    #[allow(clippy::needless_pass_by_value)]
    pub fn from_json(value: impl Borrow<Value>) -> HermesResult<Self> {
        let mut budget = SettingsBudget::default();
        convert_json(value.borrow(), 0, &mut budget)
    }
}

impl SettingsKey {
    /// Construct a finite floating-point settings key.
    ///
    /// Returns [`HermesError::Validation`] for NaN or an infinity.
    pub fn float(value: f64) -> HermesResult<Self> {
        if value.is_finite() {
            Ok(Self::Float(value))
        } else {
            Err(non_finite_float_error())
        }
    }
}

impl TryFrom<&Value> for SettingsValue {
    type Error = HermesError;

    fn try_from(value: &Value) -> Result<Self, Self::Error> {
        Self::from_json(value)
    }
}

impl TryFrom<Value> for SettingsValue {
    type Error = HermesError;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        Self::from_json(value)
    }
}

/// Compute the SHA-256 digest of a canonical settings tree.
///
/// The digest is deterministic across map and set iteration order, keeps
/// `Int(1)` and `Str("1")` distinct, length-prefixes every canonical field, and
/// rejects non-finite floats, nesting deeper than [`MAX_SETTINGS_DEPTH`], more
/// than [`MAX_SETTINGS_NODES`] nodes, or more than [`MAX_SETTINGS_BYTES`]
/// canonical bytes.
pub fn canonical_settings_digest(settings: &SettingsValue) -> HermesResult<String> {
    let mut budget = SettingsBudget::default();
    let mut encoded = Vec::new();
    encode_value(settings, 0, &mut budget, &mut encoded)?;
    let mut canonical = Vec::new();
    push_field(&mut canonical, SETTINGS_DIGEST_DOMAIN)?;
    push_field(&mut canonical, &encoded)?;
    if canonical.len() > MAX_SETTINGS_BYTES {
        return Err(byte_budget_error());
    }
    Ok(Redactor::sha256_hex(&canonical))
}

/// Opaque credential material folded into a model-list cache fingerprint.
///
/// The material is zeroized on drop and its [`fmt::Debug`] implementation never
/// prints the stored bytes. Callers that already hold a credential fingerprint
/// can use [`Self::from_prehashed`] instead of passing the raw secret.
pub struct CredentialFingerprintMaterial(Zeroizing<Vec<u8>>);

impl CredentialFingerprintMaterial {
    /// Wrap raw credential bytes.
    ///
    /// The bytes are copied into zeroizing storage, though the caller still
    /// owns the input it passed by reference.
    #[allow(clippy::needless_pass_by_value)]
    pub fn from_secret(secret: impl AsRef<[u8]>) -> Self {
        Self(Zeroizing::new(secret.as_ref().to_vec()))
    }

    /// Wrap already-hashed or otherwise opaque credential fingerprint material.
    ///
    /// The material is still zeroized on drop and is folded into the cache
    /// fingerprint with the same length-prefixed encoding as a raw secret.
    pub fn from_prehashed(material: impl Into<String>) -> Self {
        Self(Zeroizing::new(material.into().into_bytes()))
    }

    fn bytes(&self) -> &[u8] {
        self.0.as_slice()
    }
}

impl fmt::Debug for CredentialFingerprintMaterial {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("CredentialFingerprintMaterial([REDACTED])")
    }
}

impl From<&str> for CredentialFingerprintMaterial {
    fn from(value: &str) -> Self {
        Self::from_secret(value)
    }
}

impl From<String> for CredentialFingerprintMaterial {
    fn from(value: String) -> Self {
        Self(Zeroizing::new(value.into_bytes()))
    }
}

impl From<Vec<u8>> for CredentialFingerprintMaterial {
    fn from(value: Vec<u8>) -> Self {
        Self(Zeroizing::new(value))
    }
}

/// Canonical provider whose credentials bind one disk cache row.
///
/// The legacy OpenAI picker row (`openai`) is authenticated by the same API key
/// as the direct API provider (`openai-api`), which is the provider the
/// credential registry knows. Every other provider is its own scope, and a
/// blank provider keeps a blank scope rather than borrowing another's.
#[must_use]
pub fn cache_credential_scope(provider: &str) -> &str {
    let provider = provider.trim();
    if provider.eq_ignore_ascii_case("openai") {
        "openai-api"
    } else {
        provider
    }
}

/// Credential material that binds one provider's disk cache rows.
///
/// The material is the scope from [`cache_credential_scope`] followed by the
/// provider's live credential, with the scope length-prefixed so a provider name
/// can never merge into its credential. An unauthenticated provider keeps a
/// distinct, non-empty material of its own, so a row cached under a credential
/// never validates without it.
#[must_use]
pub fn cache_credential_material(
    provider: &str,
    credential: Option<&str>,
) -> CredentialFingerprintMaterial {
    let scope = cache_credential_scope(provider);
    let scope_len = u64::try_from(scope.len()).unwrap_or(u64::MAX);
    let mut material = Vec::new();
    material.extend_from_slice(&scope_len.to_be_bytes());
    material.extend_from_slice(scope.as_bytes());
    material.extend_from_slice(credential.unwrap_or_default().as_bytes());
    CredentialFingerprintMaterial::from(material)
}

/// SHA-256 fingerprint identifying one model-list cache row's inputs.
///
/// The fingerprint covers a digest of the credential material and, when they
/// carry settings, canonical digests of the owning plugin's settings and the
/// parent plugin's settings. Empty maps and null settings are treated as
/// absent, so built-in providers and plugins without settings share the
/// credential-only baseline.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct ModelListCacheFingerprint {
    digest: String,
}

impl ModelListCacheFingerprint {
    /// Compute the fingerprint for one provider configuration.
    ///
    /// Empty settings maps and null settings are treated as absent so a plugin
    /// that stores no settings keeps the unchanged credential-only baseline.
    /// Every input field is length-prefixed before the SHA-256 digest is
    /// computed.
    pub fn compute(
        credentials: &CredentialFingerprintMaterial,
        owning_plugin_settings: Option<&SettingsValue>,
        parent_plugin_settings: Option<&SettingsValue>,
    ) -> HermesResult<Self> {
        let mut material = Vec::new();
        push_field(&mut material, FINGERPRINT_DOMAIN)?;
        push_field(&mut material, b"credentials")?;
        let credential_digest = Redactor::sha256_hex(credentials.bytes());
        push_field(&mut material, credential_digest.as_bytes())?;

        if let Some(settings) = present_settings(owning_plugin_settings) {
            push_field(&mut material, b"owning_plugin_settings")?;
            let digest = canonical_settings_digest(settings)?;
            push_field(&mut material, digest.as_bytes())?;
        }
        if let Some(settings) = present_settings(parent_plugin_settings) {
            push_field(&mut material, b"parent_plugin_settings")?;
            let digest = canonical_settings_digest(settings)?;
            push_field(&mut material, digest.as_bytes())?;
        }

        Ok(Self {
            digest: Redactor::sha256_hex(&material),
        })
    }

    /// Lowercase hexadecimal SHA-256 digest of the fingerprint preimage.
    pub fn as_hex(&self) -> &str {
        &self.digest
    }

    /// Compute the fingerprint of one provider's disk cache row.
    ///
    /// `credential` is the provider's live API credential, if any. The legacy
    /// OpenAI picker row is bound through the direct API provider's scope (see
    /// [`cache_credential_scope`]), so a row written under one API key is never
    /// served to an unauthenticated or differently keyed picker. Settings bind
    /// exactly as they do in [`Self::compute`].
    pub fn compute_for_provider(
        provider: &str,
        credential: Option<&str>,
        owning_plugin_settings: Option<&SettingsValue>,
        parent_plugin_settings: Option<&SettingsValue>,
    ) -> HermesResult<Self> {
        let material = cache_credential_material(provider, credential);
        Self::compute(&material, owning_plugin_settings, parent_plugin_settings)
    }
}

impl fmt::Debug for ModelListCacheFingerprint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("ModelListCacheFingerprint")
            .field(&self.digest)
            .finish()
    }
}

/// Whether a disk cache row is a well-formed row for `fingerprint`.
///
/// A corrupt row degrades to a cache miss instead of raising: the row must name
/// `fingerprint`, carry a list of model ids, and carry a numeric write time. An
/// empty model list counts only when `allow_empty` opts in to an authoritative
/// empty catalog.
#[must_use]
pub fn disk_cache_row_valid(entry: &Value, fingerprint: &str, allow_empty: bool) -> bool {
    entry.get("fp").and_then(Value::as_str) == Some(fingerprint)
        && entry
            .get("models")
            .and_then(Value::as_array)
            .is_some_and(|models| allow_empty || !models.is_empty())
        && entry.get("at").is_some_and(Value::is_number)
}

/// The disk cache row to store for one fetched model list.
///
/// The row records the fingerprint, the write time, and the model ids. A curated
/// fallback is flagged so it expires on the short fallback lifetime, and it
/// never replaces an existing row the same credentials already filled from the
/// account's own catalog: `None` means keep that row. A corrupt or
/// differently-fingerprinted existing row is replaced by the fallback.
#[must_use]
pub fn disk_cache_row(
    fingerprint: &str,
    models: &[String],
    written_at: f64,
    existing: Option<&Value>,
    curated_fallback: bool,
) -> Option<Value> {
    if curated_fallback
        && existing.is_some_and(|row| {
            disk_cache_row_valid(row, fingerprint, false) && !disk_cache_row_is_fallback(row)
        })
    {
        return None;
    }
    let mut row = Map::new();
    row.insert("fp".to_owned(), Value::String(fingerprint.to_owned()));
    row.insert("at".to_owned(), Value::from(written_at));
    row.insert(
        "models".to_owned(),
        Value::Array(models.iter().cloned().map(Value::String).collect()),
    );
    if curated_fallback {
        row.insert("fallback".to_owned(), Value::Bool(true));
    }
    Some(Value::Object(row))
}

fn disk_cache_row_is_fallback(entry: &Value) -> bool {
    entry.get("fallback") == Some(&Value::Bool(true))
}

/// Hook that clears a provider's own in-process model-list memo.
///
/// A cache row whose fingerprint differs from the current fingerprint invokes
/// this hook before fetching, so a provider that memoizes its list cannot
/// return the list built from the previous settings.
pub trait ProviderMemoHook {
    /// Drop any memoized model list for the provider.
    fn clear_memo(&self);
}

impl<F> ProviderMemoHook for F
where
    F: Fn(),
{
    fn clear_memo(&self) {
        self();
    }
}

/// One cached model list together with the fingerprint it was fetched under.
#[derive(Clone, Debug)]
pub struct CachedModelList {
    models: Vec<String>,
    fingerprint: ModelListCacheFingerprint,
    fetched_at: Instant,
    last_used: Instant,
}

impl CachedModelList {
    /// Model identifiers in fetch order.
    pub fn models(&self) -> &[String] {
        &self.models
    }

    /// Fingerprint captured when the row was fetched.
    pub fn fingerprint(&self) -> &ModelListCacheFingerprint {
        &self.fingerprint
    }

    /// Instant when the row was fetched.
    pub fn fetched_at(&self) -> Instant {
        self.fetched_at
    }

    /// Whether the row is younger than `ttl` at `now`.
    ///
    /// A zero TTL makes every row stale immediately.
    pub fn is_fresh(&self, now: Instant, ttl: Duration) -> bool {
        ttl > Duration::ZERO && now.saturating_duration_since(self.fetched_at) < ttl
    }
}

/// Bounded in-memory model-list cache keyed by provider ID.
///
/// Rows are evicted when the cache reaches [`MAX_CACHED_PROVIDERS`]: the row
/// with the oldest last-used stamp leaves first, and equal stamps are broken by
/// lexicographically smallest provider ID. Eviction depends only on the access
/// sequence, so an untrusted provider ID cannot grow the cache without bound.
#[derive(Debug)]
pub struct ModelListCache {
    entries: BTreeMap<String, CachedModelList>,
    ttl: Duration,
    max_entries: usize,
}

impl ModelListCache {
    /// Create a cache with `ttl` and [`MAX_CACHED_PROVIDERS`] capacity.
    pub fn new(ttl: Duration) -> Self {
        Self {
            entries: BTreeMap::new(),
            ttl,
            max_entries: MAX_CACHED_PROVIDERS,
        }
    }

    /// Configured row lifetime.
    pub fn ttl(&self) -> Duration {
        self.ttl
    }

    /// Maximum number of retained providers.
    pub fn capacity(&self) -> usize {
        self.max_entries
    }

    /// Number of cached providers.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no providers are cached.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Look up a row without changing its recency stamp.
    pub fn get(&self, provider: &str) -> Option<&CachedModelList> {
        self.entries.get(provider)
    }

    /// Cached model identifiers for `provider`, if a row exists.
    pub fn cached_models(&self, provider: &str) -> Option<&[String]> {
        self.entries
            .get(provider)
            .map(|entry| entry.models.as_slice())
    }

    /// Remove every cached row.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Return a fresh matching row or fetch and store a replacement.
    ///
    /// When an existing row has a different fingerprint, `clear_memo` is
    /// invoked before `fetch`, regardless of whether the row is still young
    /// enough to be served. A matching row that has merely expired is refetched
    /// without clearing the provider memo because its inputs did not change.
    pub fn get_or_fetch_blocking<F>(
        &mut self,
        provider: &str,
        fingerprint: &ModelListCacheFingerprint,
        clear_memo: Option<&dyn ProviderMemoHook>,
        fetch: F,
    ) -> HermesResult<Vec<String>>
    where
        F: FnOnce() -> HermesResult<Vec<String>>,
    {
        let now = Instant::now();
        let ttl = self.ttl;
        if let Some(entry) = self.entries.get_mut(provider)
            && entry.fingerprint.as_hex() == fingerprint.as_hex()
            && entry.is_fresh(now, ttl)
        {
            entry.last_used = now;
            return Ok(entry.models.clone());
        }
        self.fetch_and_store(provider, fingerprint, clear_memo, fetch)
    }

    /// Fetch and store a row for a background refresh.
    ///
    /// `pre_fetch_fingerprint` must be captured before the fetch starts. The
    /// refreshed row is stored under that fingerprint rather than a fingerprint
    /// recomputed after the fetch. If settings change while the fetch is in
    /// flight, the next read sees a fingerprint mismatch and refetches instead
    /// of pinning the stale list for the full TTL.
    ///
    /// When an existing row has a different fingerprint, `clear_memo` is
    /// invoked before `fetch`.
    pub fn refresh_background<F>(
        &mut self,
        provider: &str,
        pre_fetch_fingerprint: &ModelListCacheFingerprint,
        clear_memo: Option<&dyn ProviderMemoHook>,
        fetch: F,
    ) -> HermesResult<Vec<String>>
    where
        F: FnOnce() -> HermesResult<Vec<String>>,
    {
        self.fetch_and_store(provider, pre_fetch_fingerprint, clear_memo, fetch)
    }

    /// Warm the cache from a fresh matching row or a fetch.
    ///
    /// If an existing row has a different fingerprint, `clear_memo` is invoked
    /// before `fetch`.
    pub fn prefetch<F>(
        &mut self,
        provider: &str,
        fingerprint: &ModelListCacheFingerprint,
        clear_memo: Option<&dyn ProviderMemoHook>,
        fetch: F,
    ) -> HermesResult<Vec<String>>
    where
        F: FnOnce() -> HermesResult<Vec<String>>,
    {
        self.get_or_fetch_blocking(provider, fingerprint, clear_memo, fetch)
    }

    fn fetch_and_store<F>(
        &mut self,
        provider: &str,
        fingerprint: &ModelListCacheFingerprint,
        clear_memo: Option<&dyn ProviderMemoHook>,
        fetch: F,
    ) -> HermesResult<Vec<String>>
    where
        F: FnOnce() -> HermesResult<Vec<String>>,
    {
        let requires_clear = match self.entries.get(provider) {
            Some(entry) => entry.fingerprint.as_hex() != fingerprint.as_hex(),
            None => true,
        };
        if requires_clear && let Some(hook) = clear_memo {
            hook.clear_memo();
        }

        let models = fetch()?;
        self.store(
            provider,
            ModelListCacheFingerprint::clone(fingerprint),
            models.clone(),
        );
        Ok(models)
    }

    fn store(
        &mut self,
        provider: &str,
        fingerprint: ModelListCacheFingerprint,
        models: Vec<String>,
    ) {
        self.make_room(provider);
        let now = Instant::now();
        self.entries.insert(
            provider.to_owned(),
            CachedModelList {
                models,
                fingerprint,
                fetched_at: now,
                last_used: now,
            },
        );
    }

    fn make_room(&mut self, provider: &str) {
        if self.entries.contains_key(provider) || self.entries.len() < self.max_entries {
            return;
        }
        let victim = self
            .entries
            .iter()
            .min_by(|left, right| {
                left.1
                    .last_used
                    .cmp(&right.1.last_used)
                    .then_with(|| left.0.cmp(right.0))
            })
            .map(|(provider_id, _)| provider_id.to_owned());
        if let Some(provider_id) = victim {
            self.entries.remove(&provider_id);
        }
    }
}

impl Default for ModelListCache {
    fn default() -> Self {
        Self::new(DEFAULT_MODEL_LIST_CACHE_TTL)
    }
}

#[derive(Default)]
struct SettingsBudget {
    nodes: usize,
    bytes: usize,
}

impl SettingsBudget {
    fn enter_node(&mut self, depth: usize) -> HermesResult<()> {
        if depth > MAX_SETTINGS_DEPTH {
            return Err(HermesError::Validation(format!(
                "settings nesting exceeds the maximum depth of {MAX_SETTINGS_DEPTH}"
            )));
        }
        self.enter_item()
    }

    fn enter_key(&mut self) -> HermesResult<()> {
        self.enter_item()
    }

    fn enter_item(&mut self) -> HermesResult<()> {
        self.nodes = self.nodes.saturating_add(1);
        if self.nodes > MAX_SETTINGS_NODES {
            return Err(node_budget_error());
        }
        self.charge_bytes(1)
    }

    fn charge_bytes(&mut self, additional: usize) -> HermesResult<()> {
        let next = self
            .bytes
            .checked_add(additional)
            .ok_or_else(byte_budget_error)?;
        if next > MAX_SETTINGS_BYTES {
            return Err(byte_budget_error());
        }
        self.bytes = next;
        Ok(())
    }
}

fn node_budget_error() -> HermesError {
    HermesError::Validation(format!(
        "settings exceed the maximum of {MAX_SETTINGS_NODES} nodes"
    ))
}

fn byte_budget_error() -> HermesError {
    HermesError::Validation(format!(
        "settings exceed the maximum of {MAX_SETTINGS_BYTES} canonical bytes"
    ))
}

fn non_finite_float_error() -> HermesError {
    HermesError::Validation("settings floats must be finite".to_owned())
}

fn push_field(output: &mut Vec<u8>, field: &[u8]) -> HermesResult<()> {
    let length = u64::try_from(field.len()).map_err(|_| {
        HermesError::Validation("settings field length does not fit in u64".to_owned())
    })?;
    output.extend_from_slice(&length.to_be_bytes());
    output.extend_from_slice(field);
    Ok(())
}

fn push_count(output: &mut Vec<u8>, count: usize) -> HermesResult<()> {
    let count = u64::try_from(count).map_err(|_| {
        HermesError::Validation("settings collection length does not fit in u64".to_owned())
    })?;
    push_field(output, &count.to_be_bytes())
}

fn present_settings(settings: Option<&SettingsValue>) -> Option<&SettingsValue> {
    match settings {
        Some(SettingsValue::Null) => None,
        Some(SettingsValue::Map(entries)) if entries.is_empty() => None,
        other => other,
    }
}

fn convert_json(
    value: &Value,
    depth: usize,
    budget: &mut SettingsBudget,
) -> HermesResult<SettingsValue> {
    budget.enter_node(depth)?;
    match value {
        Value::Null => Ok(SettingsValue::Null),
        Value::Bool(boolean) => {
            budget.charge_bytes(FRAME_BYTES + 1)?;
            Ok(SettingsValue::Bool(*boolean))
        }
        Value::Number(number) => {
            budget.charge_bytes(FRAME_BYTES + 8)?;
            if let Some(integer) = number.as_i64() {
                Ok(SettingsValue::Int(integer))
            } else if let Some(integer) = number.as_u64() {
                Ok(SettingsValue::Uint(integer))
            } else if let Some(float) = number.as_f64() {
                SettingsValue::float(float)
            } else {
                Err(HermesError::Serialization(
                    "unsupported JSON number in settings".to_owned(),
                ))
            }
        }
        Value::String(text) => {
            budget.charge_bytes(text.len().saturating_add(FRAME_BYTES))?;
            Ok(SettingsValue::Str(text.clone()))
        }
        Value::Array(values) => {
            budget.charge_bytes(FRAME_BYTES + 8)?;
            let mut converted = Vec::new();
            for child in values {
                converted.push(convert_json(child, depth.saturating_add(1), budget)?);
            }
            Ok(SettingsValue::Seq(converted))
        }
        Value::Object(map) => {
            budget.charge_bytes(FRAME_BYTES + 8)?;
            let mut entries = Vec::new();
            for (key, child) in map {
                budget.enter_key()?;
                budget.charge_bytes(key.len().saturating_add(FRAME_BYTES))?;
                entries.push((
                    SettingsKey::Str(key.clone()),
                    convert_json(child, depth.saturating_add(1), budget)?,
                ));
            }
            Ok(SettingsValue::Map(entries))
        }
    }
}

#[allow(clippy::too_many_lines)]
fn encode_value(
    value: &SettingsValue,
    depth: usize,
    budget: &mut SettingsBudget,
    output: &mut Vec<u8>,
) -> HermesResult<()> {
    budget.enter_node(depth)?;
    match value {
        SettingsValue::Null => {
            output.push(VALUE_TAG_NULL);
            Ok(())
        }
        SettingsValue::Bool(boolean) => {
            budget.charge_bytes(FRAME_BYTES + 1)?;
            output.push(VALUE_TAG_BOOL);
            push_field(output, &[u8::from(*boolean)])
        }
        SettingsValue::Int(integer) => {
            budget.charge_bytes(FRAME_BYTES + 8)?;
            output.push(VALUE_TAG_INT);
            push_field(output, &integer.to_be_bytes())
        }
        SettingsValue::Uint(integer) => {
            budget.charge_bytes(FRAME_BYTES + 8)?;
            output.push(VALUE_TAG_UINT);
            push_field(output, &integer.to_be_bytes())
        }
        SettingsValue::Float(float) => {
            if !float.is_finite() {
                return Err(non_finite_float_error());
            }
            budget.charge_bytes(FRAME_BYTES + 8)?;
            output.push(VALUE_TAG_FLOAT);
            push_field(output, &float.to_bits().to_be_bytes())
        }
        SettingsValue::Str(text) => {
            budget.charge_bytes(text.len().saturating_add(FRAME_BYTES))?;
            output.push(VALUE_TAG_STR);
            push_field(output, text.as_bytes())
        }
        SettingsValue::Seq(values) => {
            budget.charge_bytes(FRAME_BYTES + 8)?;
            output.push(VALUE_TAG_SEQ);
            push_count(output, values.len())?;
            for value in values {
                let mut child = Vec::new();
                encode_value(value, depth.saturating_add(1), budget, &mut child)?;
                budget.charge_bytes(FRAME_BYTES)?;
                push_field(output, &child)?;
            }
            Ok(())
        }
        SettingsValue::Set(values) => {
            let mut children: Vec<Vec<u8>> = Vec::new();
            for value in values {
                let mut child = Vec::new();
                encode_value(value, depth.saturating_add(1), budget, &mut child)?;
                children.push(child);
            }
            children.sort_unstable();
            children.dedup();
            budget.charge_bytes(FRAME_BYTES + 8)?;
            output.push(VALUE_TAG_SET);
            push_count(output, children.len())?;
            for child in children {
                budget.charge_bytes(FRAME_BYTES)?;
                push_field(output, &child)?;
            }
            Ok(())
        }
        SettingsValue::Map(entries) => {
            let mut encoded_entries: Vec<Vec<u8>> = Vec::new();
            for (key, value) in entries {
                let mut key_bytes = Vec::new();
                encode_key(key, budget, &mut key_bytes)?;
                let mut value_bytes = Vec::new();
                encode_value(value, depth.saturating_add(1), budget, &mut value_bytes)?;
                let mut entry = Vec::new();
                budget.charge_bytes(FRAME_BYTES * 2)?;
                push_field(&mut entry, &key_bytes)?;
                push_field(&mut entry, &value_bytes)?;
                encoded_entries.push(entry);
            }
            encoded_entries.sort_unstable();
            budget.charge_bytes(FRAME_BYTES + 8)?;
            output.push(VALUE_TAG_MAP);
            push_count(output, encoded_entries.len())?;
            for entry in encoded_entries {
                budget.charge_bytes(FRAME_BYTES)?;
                push_field(output, &entry)?;
            }
            Ok(())
        }
    }
}

fn encode_key(
    key: &SettingsKey,
    budget: &mut SettingsBudget,
    output: &mut Vec<u8>,
) -> HermesResult<()> {
    budget.enter_key()?;
    match key {
        SettingsKey::Null => {
            output.push(KEY_TAG_NULL);
            Ok(())
        }
        SettingsKey::Bool(boolean) => {
            budget.charge_bytes(FRAME_BYTES + 1)?;
            output.push(KEY_TAG_BOOL);
            push_field(output, &[u8::from(*boolean)])
        }
        SettingsKey::Int(integer) => {
            budget.charge_bytes(FRAME_BYTES + 8)?;
            output.push(KEY_TAG_INT);
            push_field(output, &integer.to_be_bytes())
        }
        SettingsKey::Uint(integer) => {
            budget.charge_bytes(FRAME_BYTES + 8)?;
            output.push(KEY_TAG_UINT);
            push_field(output, &integer.to_be_bytes())
        }
        SettingsKey::Float(float) => {
            if !float.is_finite() {
                return Err(non_finite_float_error());
            }
            budget.charge_bytes(FRAME_BYTES + 8)?;
            output.push(KEY_TAG_FLOAT);
            push_field(output, &float.to_bits().to_be_bytes())
        }
        SettingsKey::Str(text) => {
            budget.charge_bytes(text.len().saturating_add(FRAME_BYTES))?;
            output.push(KEY_TAG_STR);
            push_field(output, text.as_bytes())
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::field_reassign_with_default
)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use hermes_core::HermesError;
    use serde_json::json;

    use super::*;

    const TEST_SECRET: &str = "sk-live-model-cache-secret";

    fn settings_with_presets(preset: &str) -> SettingsValue {
        SettingsValue::Map(vec![(
            SettingsKey::Str("presets".to_owned()),
            SettingsValue::Seq(vec![SettingsValue::Str(preset.to_owned())]),
        )])
    }

    fn parent_settings(route: &str) -> SettingsValue {
        SettingsValue::Map(vec![(
            SettingsKey::Str("route".to_owned()),
            SettingsValue::Str(route.to_owned()),
        )])
    }

    fn digest(settings: &SettingsValue) -> String {
        canonical_settings_digest(settings).unwrap()
    }

    #[test]
    fn builtin_and_plugin_without_settings_share_the_credential_only_baseline() {
        let material = CredentialFingerprintMaterial::from_secret(TEST_SECRET);
        let builtin = ModelListCacheFingerprint::compute(&material, None, None).unwrap();
        let plugin_without = ModelListCacheFingerprint::compute(&material, None, None).unwrap();
        assert_eq!(builtin, plugin_without);

        let empty = SettingsValue::Map(Vec::new());
        let explicitly_empty =
            ModelListCacheFingerprint::compute(&material, Some(&empty), Some(&empty)).unwrap();
        assert_eq!(builtin, explicitly_empty);

        let null = SettingsValue::Null;
        let explicitly_null =
            ModelListCacheFingerprint::compute(&material, Some(&null), Some(&null)).unwrap();
        assert_eq!(builtin, explicitly_null);

        let other_material = CredentialFingerprintMaterial::from_secret("another-credential");
        let other = ModelListCacheFingerprint::compute(&other_material, None, None).unwrap();
        assert_ne!(builtin, other);
    }

    #[test]
    fn the_legacy_openai_picker_binds_the_direct_api_provider_credentials() {
        assert_eq!(cache_credential_scope("openai"), "openai-api");
        assert_eq!(cache_credential_scope(" OPENAI "), "openai-api");
        assert_eq!(cache_credential_scope("openai-api"), "openai-api");
        assert_eq!(cache_credential_scope("openai-codex"), "openai-codex");
        assert_eq!(cache_credential_scope(" custom "), "custom");
        assert_eq!(cache_credential_scope(""), "");

        let picker = ModelListCacheFingerprint::compute_for_provider(
            "openai",
            Some(TEST_SECRET),
            None,
            None,
        )
        .unwrap();
        let direct = ModelListCacheFingerprint::compute_for_provider(
            "openai-api",
            Some(TEST_SECRET),
            None,
            None,
        )
        .unwrap();
        assert_eq!(picker, direct);

        // A mismatched credential and an unauthenticated picker both miss the
        // row the direct API key wrote.
        let rotated = ModelListCacheFingerprint::compute_for_provider(
            "openai",
            Some("sk-rotated"),
            None,
            None,
        )
        .unwrap();
        assert_ne!(picker, rotated);
        let anonymous =
            ModelListCacheFingerprint::compute_for_provider("openai", None, None, None).unwrap();
        assert_ne!(picker, anonymous);
        assert_eq!(
            anonymous,
            ModelListCacheFingerprint::compute_for_provider("openai", Some(""), None, None)
                .unwrap()
        );
        // Another provider never shares the direct API provider's row.
        let codex =
            ModelListCacheFingerprint::compute_for_provider("openai-codex", None, None, None)
                .unwrap();
        assert_ne!(anonymous, codex);
    }

    #[test]
    fn a_disk_row_only_serves_the_credentials_and_settings_that_wrote_it() {
        let fingerprint = ModelListCacheFingerprint::compute_for_provider(
            "openai",
            Some(TEST_SECRET),
            None,
            None,
        )
        .unwrap();
        let models = vec!["gpt-6.3-astra".to_owned(), "gpt-6.1-terra".to_owned()];
        let row =
            disk_cache_row(fingerprint.as_hex(), &models, 1_700_000_000.0, None, false).unwrap();
        assert_eq!(row["fp"], fingerprint.as_hex());
        assert_eq!(row["at"], 1_700_000_000.0);
        assert_eq!(row["models"], json!(models));
        assert!(disk_cache_row_valid(&row, fingerprint.as_hex(), false));
        assert!(!disk_cache_row_is_fallback(&row));

        let rotated = ModelListCacheFingerprint::compute_for_provider(
            "openai",
            Some("sk-rotated"),
            None,
            None,
        )
        .unwrap();
        assert!(!disk_cache_row_valid(&row, rotated.as_hex(), false));
        let anonymous =
            ModelListCacheFingerprint::compute_for_provider("openai", None, None, None).unwrap();
        assert!(!disk_cache_row_valid(&row, anonymous.as_hex(), false));

        // Corrupt rows degrade to a cache miss instead of raising.
        for broken in [
            json!({"fp": fingerprint.as_hex(), "at": 1.0}),
            json!({"fp": fingerprint.as_hex(), "models": "gpt-5", "at": 1.0}),
            json!({"fp": fingerprint.as_hex(), "models": ["gpt-5"], "at": "now"}),
            json!({"fp": fingerprint.as_hex(), "models": ["gpt-5"], "at": true}),
            json!({"models": ["gpt-5"], "at": 1.0}),
        ] {
            assert!(
                !disk_cache_row_valid(&broken, fingerprint.as_hex(), false),
                "{broken}"
            );
        }

        // An authoritative empty catalog counts only when the caller opts in.
        let empty_row = disk_cache_row(fingerprint.as_hex(), &[], 1.0, None, false).unwrap();
        assert!(!disk_cache_row_valid(
            &empty_row,
            fingerprint.as_hex(),
            false
        ));
        assert!(disk_cache_row_valid(&empty_row, fingerprint.as_hex(), true));
    }

    #[test]
    fn a_curated_fallback_never_replaces_the_accounts_own_row() {
        let fingerprint = ModelListCacheFingerprint::compute_for_provider(
            "openai",
            Some(TEST_SECRET),
            None,
            None,
        )
        .unwrap();
        let live = vec!["gpt-6.3-astra".to_owned()];
        let curated = vec!["gpt-4o".to_owned()];
        let existing = disk_cache_row(fingerprint.as_hex(), &live, 10.0, None, false).unwrap();

        // The account's own catalog stays, whatever the fallback would offer.
        assert_eq!(
            disk_cache_row(fingerprint.as_hex(), &curated, 20.0, Some(&existing), true),
            None
        );

        // A row cached under another credential is replaced, and flagged so it
        // expires on the short fallback lifetime.
        let rotated = ModelListCacheFingerprint::compute_for_provider(
            "openai",
            Some("sk-rotated"),
            None,
            None,
        )
        .unwrap();
        let replacement =
            disk_cache_row(rotated.as_hex(), &curated, 20.0, Some(&existing), true).unwrap();
        assert!(disk_cache_row_is_fallback(&replacement));
        assert_eq!(replacement["fp"], rotated.as_hex());
        assert!(disk_cache_row_valid(&replacement, rotated.as_hex(), false));

        // An empty row is replaced as well.
        let empty = disk_cache_row(fingerprint.as_hex(), &[], 10.0, None, false).unwrap();
        assert!(disk_cache_row(fingerprint.as_hex(), &curated, 20.0, Some(&empty), true).is_some());

        // A live catalog replaces whatever was there, unflagged.
        let refreshed =
            disk_cache_row(fingerprint.as_hex(), &live, 30.0, Some(&existing), false).unwrap();
        assert!(!disk_cache_row_is_fallback(&refreshed));
        assert_eq!(refreshed["at"], 30.0);
    }

    #[test]
    fn owning_and_parent_plugin_settings_change_the_fingerprint() {
        let material = CredentialFingerprintMaterial::from_secret(TEST_SECRET);
        let owning_one = settings_with_presets("one");
        let owning_two = settings_with_presets("two");
        let owning_fingerprint_one =
            ModelListCacheFingerprint::compute(&material, Some(&owning_one), None).unwrap();
        let owning_fingerprint_two =
            ModelListCacheFingerprint::compute(&material, Some(&owning_two), None).unwrap();
        assert_ne!(owning_fingerprint_one, owning_fingerprint_two);

        let parent_one = parent_settings("one");
        let parent_two = parent_settings("two");
        let with_parent_one =
            ModelListCacheFingerprint::compute(&material, Some(&owning_one), Some(&parent_one))
                .unwrap();
        let with_parent_two =
            ModelListCacheFingerprint::compute(&material, Some(&owning_one), Some(&parent_two))
                .unwrap();
        assert_ne!(with_parent_one, with_parent_two);
        assert_ne!(with_parent_one, owning_fingerprint_one);
        assert_eq!(
            with_parent_one,
            ModelListCacheFingerprint::compute(&material, Some(&owning_one), Some(&parent_one))
                .unwrap()
        );
    }

    #[test]
    fn a_parent_settings_change_clears_the_companion_memo() {
        let material = CredentialFingerprintMaterial::from_secret(TEST_SECRET);
        let owning = settings_with_presets("own");
        let parent_one = parent_settings("one");
        let parent_two = parent_settings("two");
        let old_fingerprint =
            ModelListCacheFingerprint::compute(&material, Some(&owning), Some(&parent_one))
                .unwrap();
        let new_fingerprint =
            ModelListCacheFingerprint::compute(&material, Some(&owning), Some(&parent_two))
                .unwrap();
        assert_ne!(old_fingerprint, new_fingerprint);

        let mut cache = ModelListCache::default();
        cache
            .get_or_fetch_blocking("companion", &old_fingerprint, None, || {
                Ok(vec!["old".to_owned()])
            })
            .unwrap();

        let (hook, events) = MemoLog::new();
        let events_for_fetch = Arc::clone(&events);
        let fetch = move || {
            record(&events_for_fetch, "fetch");
            Ok(vec!["new".to_owned()])
        };
        let clear_hook: &dyn ProviderMemoHook = &hook;
        let result =
            cache.get_or_fetch_blocking("companion", &new_fingerprint, Some(clear_hook), fetch);

        assert_eq!(result.unwrap(), vec!["new".to_owned()]);
        assert_eq!(hook.clears.load(Ordering::SeqCst), 1);
        assert_eq!(hook.events(), vec!["clear", "fetch"]);
        assert_eq!(
            cache.get("companion").map(CachedModelList::fingerprint),
            Some(&new_fingerprint)
        );
    }

    #[test]
    fn type_distinct_map_keys_both_count_without_colliding() {
        let int_entry = SettingsValue::Map(vec![(
            SettingsKey::Int(1),
            SettingsValue::Str("route-a".to_owned()),
        )]);
        let str_entry = SettingsValue::Map(vec![(
            SettingsKey::Str("1".to_owned()),
            SettingsValue::Str("route-b".to_owned()),
        )]);
        let both = SettingsValue::Map(vec![
            (
                SettingsKey::Int(1),
                SettingsValue::Str("route-a".to_owned()),
            ),
            (
                SettingsKey::Str("1".to_owned()),
                SettingsValue::Str("route-b".to_owned()),
            ),
        ]);
        let both_reversed = SettingsValue::Map(vec![
            (
                SettingsKey::Str("1".to_owned()),
                SettingsValue::Str("route-b".to_owned()),
            ),
            (
                SettingsKey::Int(1),
                SettingsValue::Str("route-a".to_owned()),
            ),
        ]);

        assert_eq!(digest(&both), digest(&both_reversed));
        assert_ne!(digest(&both), digest(&int_entry));
        assert_ne!(digest(&both), digest(&str_entry));

        let mut changed_int = both.clone();
        if let SettingsValue::Map(entries) = &mut changed_int {
            for (key, value) in entries {
                if *key == SettingsKey::Int(1) {
                    *value = SettingsValue::Str("changed".to_owned());
                }
            }
        }
        assert_ne!(digest(&both), digest(&changed_int));

        let mut changed_str = both.clone();
        if let SettingsValue::Map(entries) = &mut changed_str {
            for (key, value) in entries {
                if *key == SettingsKey::Str("1".to_owned()) {
                    *value = SettingsValue::Str("changed".to_owned());
                }
            }
        }
        assert_ne!(digest(&both), digest(&changed_str));

        let bool_key = SettingsValue::Map(vec![(SettingsKey::Bool(true), SettingsValue::Null)]);
        let int_key = SettingsValue::Map(vec![(SettingsKey::Int(1), SettingsValue::Null)]);
        assert_ne!(digest(&bool_key), digest(&int_key));
    }

    #[test]
    fn set_order_is_irrelevant_and_sequence_order_is_significant() {
        let a = SettingsValue::Str("a".to_owned());
        let b = SettingsValue::Str("b".to_owned());
        let first = SettingsValue::Set(vec![a.clone(), b.clone()]);
        let second = SettingsValue::Set(vec![b.clone(), a.clone()]);
        assert_eq!(digest(&first), digest(&second));
        assert_ne!(
            digest(&first),
            digest(&SettingsValue::Set(vec![
                a.clone(),
                SettingsValue::Str("c".to_owned())
            ]))
        );

        let duplicate = SettingsValue::Set(vec![a.clone(), a.clone()]);
        let single = SettingsValue::Set(vec![a.clone()]);
        assert_eq!(digest(&duplicate), digest(&single));

        let seq_first = SettingsValue::Seq(vec![a, b.clone()]);
        let seq_second = SettingsValue::Seq(vec![b, SettingsValue::Str("a".to_owned())]);
        assert_ne!(digest(&seq_first), digest(&seq_second));

        let map_first = SettingsValue::Map(vec![
            (SettingsKey::Str("a".to_owned()), SettingsValue::Int(1)),
            (SettingsKey::Str("b".to_owned()), SettingsValue::Int(2)),
        ]);
        let map_second = SettingsValue::Map(vec![
            (SettingsKey::Str("b".to_owned()), SettingsValue::Int(2)),
            (SettingsKey::Str("a".to_owned()), SettingsValue::Int(1)),
        ]);
        assert_eq!(digest(&map_first), digest(&map_second));
    }

    #[test]
    fn scalar_types_and_field_boundaries_are_distinct() {
        assert_ne!(
            digest(&SettingsValue::Int(1)),
            digest(&SettingsValue::Uint(1))
        );
        assert_ne!(
            digest(&SettingsValue::Int(1)),
            digest(&SettingsValue::Float(1.0))
        );
        assert_ne!(
            digest(&SettingsValue::Int(1)),
            digest(&SettingsValue::Str("1".to_owned()))
        );
        assert_ne!(
            digest(&SettingsValue::Bool(true)),
            digest(&SettingsValue::Int(1))
        );

        let left = SettingsValue::Seq(vec![
            SettingsValue::Str("ab".to_owned()),
            SettingsValue::Str("c".to_owned()),
        ]);
        let right = SettingsValue::Seq(vec![
            SettingsValue::Str("a".to_owned()),
            SettingsValue::Str("bc".to_owned()),
        ]);
        assert_ne!(digest(&left), digest(&right));
    }

    #[test]
    fn depth_node_and_byte_bounds_fail_closed() {
        let within_depth = nested_settings(MAX_SETTINGS_DEPTH);
        assert!(canonical_settings_digest(&within_depth).is_ok());
        let too_deep = nested_settings(MAX_SETTINGS_DEPTH.saturating_add(1));
        assert!(matches!(
            canonical_settings_digest(&too_deep),
            Err(HermesError::Validation(_))
        ));

        let within_nodes = SettingsValue::Seq(vec![
            SettingsValue::Null;
            MAX_SETTINGS_NODES.saturating_sub(1)
        ]);
        assert!(canonical_settings_digest(&within_nodes).is_ok());
        let too_many_nodes = SettingsValue::Seq(vec![SettingsValue::Null; MAX_SETTINGS_NODES]);
        assert!(matches!(
            canonical_settings_digest(&too_many_nodes),
            Err(HermesError::Validation(_))
        ));

        let oversized = SettingsValue::Str("x".repeat(MAX_SETTINGS_BYTES));
        assert!(matches!(
            canonical_settings_digest(&oversized),
            Err(HermesError::Validation(_))
        ));

        let mut deeply_nested_json = json!(null);
        for _ in 0..=MAX_SETTINGS_DEPTH {
            deeply_nested_json = json!([deeply_nested_json]);
        }
        assert!(matches!(
            SettingsValue::from_json(&deeply_nested_json),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn non_finite_floats_and_keys_fail_closed() {
        assert!(SettingsValue::float(f64::NAN).is_err());
        assert!(SettingsValue::float(f64::INFINITY).is_err());
        assert!(SettingsValue::float(f64::NEG_INFINITY).is_err());
        assert!(SettingsKey::float(f64::NAN).is_err());

        let nan_value = SettingsValue::Float(f64::NAN);
        assert!(matches!(
            canonical_settings_digest(&nan_value),
            Err(HermesError::Validation(_))
        ));
        let infinite_value = SettingsValue::Float(f64::INFINITY);
        assert!(matches!(
            canonical_settings_digest(&infinite_value),
            Err(HermesError::Validation(_))
        ));

        let nan_key = SettingsValue::Map(vec![(SettingsKey::Float(f64::NAN), SettingsValue::Null)]);
        assert!(matches!(
            canonical_settings_digest(&nan_key),
            Err(HermesError::Validation(_))
        ));
        let infinite_key = SettingsValue::Map(vec![(
            SettingsKey::Float(f64::INFINITY),
            SettingsValue::Null,
        )]);
        assert!(matches!(
            canonical_settings_digest(&infinite_key),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn json_values_convert_with_deterministic_structure() {
        let first = json!({
            "presets": ["one", "two"],
            "count": 2,
            "enabled": true,
            "empty": null
        });
        let second = json!({
            "empty": null,
            "enabled": true,
            "count": 2,
            "presets": ["one", "two"]
        });
        let first = SettingsValue::from_json(&first).unwrap();
        let second = SettingsValue::try_from(&second).unwrap();
        assert_eq!(digest(&first), digest(&second));

        let owned = SettingsValue::try_from(json!({"presets": ["one", "two"]})).unwrap();
        assert!(canonical_settings_digest(&owned).is_ok());

        let owned_constructor =
            SettingsValue::from_json(json!({"presets": ["one", "two"]})).unwrap();
        assert_eq!(digest(&owned), digest(&owned_constructor));
    }

    #[test]
    fn redacted_debug_never_prints_raw_credentials_or_settings() {
        let material = CredentialFingerprintMaterial::from_secret(TEST_SECRET);
        let material_debug = format!("{material:?}");
        assert!(!material_debug.contains(TEST_SECRET));
        assert!(material_debug.contains("REDACTED"));

        let settings = SettingsValue::Str(TEST_SECRET.to_owned());
        let settings_debug = format!("{settings:?}");
        assert!(!settings_debug.contains(TEST_SECRET));

        let fingerprint =
            ModelListCacheFingerprint::compute(&material, Some(&settings), None).unwrap();
        let fingerprint_debug = format!("{fingerprint:?}");
        assert!(!fingerprint_debug.contains(TEST_SECRET));
    }

    #[derive(Clone, Copy, Debug)]
    enum RefreshPath {
        Blocking,
        Background,
        Prefetch,
    }

    #[test]
    fn a_settings_change_clears_the_memo_before_every_fetch_path() {
        for path in [
            RefreshPath::Blocking,
            RefreshPath::Background,
            RefreshPath::Prefetch,
        ] {
            let material = CredentialFingerprintMaterial::from_secret("test-credential");
            let old_settings = settings_with_presets("one");
            let new_settings = settings_with_presets("two");
            let old_fingerprint =
                ModelListCacheFingerprint::compute(&material, Some(&old_settings), None).unwrap();
            let new_fingerprint =
                ModelListCacheFingerprint::compute(&material, Some(&new_settings), None).unwrap();
            assert_ne!(old_fingerprint, new_fingerprint);

            let mut cache = ModelListCache::default();
            cache
                .get_or_fetch_blocking("provider", &old_fingerprint, None, || {
                    Ok(vec!["old".to_owned()])
                })
                .unwrap();

            let (hook, events) = MemoLog::new();
            let events_for_fetch = Arc::clone(&events);
            let fetch = move || {
                record(&events_for_fetch, "fetch");
                Ok(vec!["new".to_owned()])
            };
            let clear_hook: &dyn ProviderMemoHook = &hook;
            let result = match path {
                RefreshPath::Blocking => cache.get_or_fetch_blocking(
                    "provider",
                    &new_fingerprint,
                    Some(clear_hook),
                    fetch,
                ),
                RefreshPath::Background => {
                    cache.refresh_background("provider", &new_fingerprint, Some(clear_hook), fetch)
                }
                RefreshPath::Prefetch => {
                    cache.prefetch("provider", &new_fingerprint, Some(clear_hook), fetch)
                }
            };

            assert_eq!(result.unwrap(), vec!["new".to_owned()]);
            assert_eq!(hook.clears.load(Ordering::SeqCst), 1, "path {path:?}");
            assert_eq!(hook.events(), vec!["clear", "fetch"], "path {path:?}");
            assert_eq!(
                cache.get("provider").map(CachedModelList::fingerprint),
                Some(&new_fingerprint)
            );
        }
    }

    #[test]
    fn background_refresh_keeps_the_pre_fetch_fingerprint() {
        let material = CredentialFingerprintMaterial::from_secret("test-credential");
        let old_settings = settings_with_presets("one");
        let new_settings = settings_with_presets("two");
        let old_fingerprint =
            ModelListCacheFingerprint::compute(&material, Some(&old_settings), None).unwrap();
        let new_fingerprint =
            ModelListCacheFingerprint::compute(&material, Some(&new_settings), None).unwrap();

        let mut cache = ModelListCache::default();
        cache
            .get_or_fetch_blocking("companion", &old_fingerprint, None, || {
                Ok(vec!["one".to_owned()])
            })
            .unwrap();

        let (hook, events) = MemoLog::new();
        let current = Arc::new(Mutex::new(old_fingerprint.clone()));
        let current_during_fetch = Arc::clone(&current);
        let fingerprint_during_fetch = new_fingerprint.clone();
        let events_for_first_fetch = Arc::clone(&events);
        let clear_hook: &dyn ProviderMemoHook = &hook;
        let first_result = cache
            .refresh_background("companion", &old_fingerprint, Some(clear_hook), move || {
                *current_during_fetch.lock().unwrap() = fingerprint_during_fetch;
                record(&events_for_first_fetch, "fetch");
                Ok(vec!["one".to_owned()])
            })
            .unwrap();

        assert_eq!(first_result, vec!["one".to_owned()]);
        assert_eq!(hook.clears.load(Ordering::SeqCst), 0);
        assert_eq!(
            cache.get("companion").map(CachedModelList::fingerprint),
            Some(&old_fingerprint)
        );
        let next_fingerprint = {
            let guard = current.lock().unwrap();
            ModelListCacheFingerprint::clone(&*guard)
        };
        assert_eq!(next_fingerprint, new_fingerprint);
        assert_ne!(
            cache.get("companion").map(CachedModelList::fingerprint),
            Some(&next_fingerprint)
        );

        let events_for_second_fetch = Arc::clone(&events);
        let clear_hook: &dyn ProviderMemoHook = &hook;
        let second_result = cache
            .get_or_fetch_blocking(
                "companion",
                &next_fingerprint,
                Some(clear_hook),
                move || {
                    record(&events_for_second_fetch, "fetch");
                    Ok(vec!["two".to_owned()])
                },
            )
            .unwrap();

        assert_eq!(second_result, vec!["two".to_owned()]);
        assert_eq!(hook.clears.load(Ordering::SeqCst), 1);
        assert_eq!(hook.events(), vec!["fetch", "clear", "fetch"]);
        assert_eq!(
            cache.get("companion").map(CachedModelList::fingerprint),
            Some(&new_fingerprint)
        );
    }

    #[test]
    fn an_expired_row_with_the_same_fingerprint_fetches_without_clearing_the_memo() {
        let material = CredentialFingerprintMaterial::from_secret("test-credential");
        let settings = settings_with_presets("one");
        let fingerprint =
            ModelListCacheFingerprint::compute(&material, Some(&settings), None).unwrap();
        let mut cache = ModelListCache::new(Duration::ZERO);
        cache
            .get_or_fetch_blocking("provider", &fingerprint, None, || {
                Ok(vec!["one".to_owned()])
            })
            .unwrap();

        let (hook, _events) = MemoLog::new();
        let clear_hook: &dyn ProviderMemoHook = &hook;
        let result = cache
            .get_or_fetch_blocking("provider", &fingerprint, Some(clear_hook), || {
                Ok(vec!["two".to_owned()])
            })
            .unwrap();

        assert_eq!(result, vec!["two".to_owned()]);
        assert_eq!(hook.clears.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_fresh_matching_row_is_served_without_fetching_or_clearing() {
        let material = CredentialFingerprintMaterial::from_secret("test-credential");
        let settings = settings_with_presets("one");
        let fingerprint =
            ModelListCacheFingerprint::compute(&material, Some(&settings), None).unwrap();
        let mut cache = ModelListCache::default();
        cache
            .get_or_fetch_blocking("provider", &fingerprint, None, || {
                Ok(vec!["one".to_owned()])
            })
            .unwrap();

        let (hook, _events) = MemoLog::new();
        let clear_hook: &dyn ProviderMemoHook = &hook;
        let mut fetched = false;
        let result = cache
            .get_or_fetch_blocking("provider", &fingerprint, Some(clear_hook), || {
                fetched = true;
                Ok(vec!["two".to_owned()])
            })
            .unwrap();

        assert_eq!(result, vec!["one".to_owned()]);
        assert!(!fetched);
        assert_eq!(hook.clears.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn cache_capacity_evicts_deterministically() {
        let material = CredentialFingerprintMaterial::from_secret("test-credential");
        let fingerprint = ModelListCacheFingerprint::compute(&material, None, None).unwrap();
        let mut cache = ModelListCache::default();
        assert_eq!(cache.ttl(), DEFAULT_MODEL_LIST_CACHE_TTL);
        assert_eq!(cache.capacity(), MAX_CACHED_PROVIDERS);
        cache.max_entries = 2;

        for provider in ["a", "b", "c"] {
            cache
                .get_or_fetch_blocking(provider, &fingerprint, None, move || {
                    Ok(vec![provider.to_owned()])
                })
                .unwrap();
        }

        assert_eq!(cache.len(), 2);
        assert!(cache.get("a").is_none());
        assert!(cache.get("b").is_some());
        assert!(cache.get("c").is_some());
    }

    #[test]
    fn eviction_followed_by_settings_change_clears_the_memo_on_every_fetch_path() {
        for path in [
            RefreshPath::Blocking,
            RefreshPath::Background,
            RefreshPath::Prefetch,
        ] {
            let material = CredentialFingerprintMaterial::from_secret("test-credential");
            let old_settings = settings_with_presets("one");
            let new_settings = settings_with_presets("two");
            let old_fp =
                ModelListCacheFingerprint::compute(&material, Some(&old_settings), None).unwrap();
            let new_fp =
                ModelListCacheFingerprint::compute(&material, Some(&new_settings), None).unwrap();
            let other_fp = ModelListCacheFingerprint::compute(&material, None, None).unwrap();

            let mut cache = ModelListCache::default();
            cache.max_entries = 1;
            cache
                .get_or_fetch_blocking("a", &old_fp, None, || Ok(vec!["stale".to_owned()]))
                .unwrap();
            // Evict "a" by inserting another provider at capacity = 1.
            cache
                .get_or_fetch_blocking("b", &other_fp, None, || Ok(vec!["other".to_owned()]))
                .unwrap();
            assert!(cache.get("a").is_none());

            let (hook, events) = MemoLog::new();
            let events_for_fetch = Arc::clone(&events);
            let fetch = move || {
                record(&events_for_fetch, "fetch");
                Ok(vec!["fresh".to_owned()])
            };
            let clear_hook: &dyn ProviderMemoHook = &hook;
            let result = match path {
                RefreshPath::Blocking => {
                    cache.get_or_fetch_blocking("a", &new_fp, Some(clear_hook), fetch)
                }
                RefreshPath::Background => {
                    cache.refresh_background("a", &new_fp, Some(clear_hook), fetch)
                }
                RefreshPath::Prefetch => cache.prefetch("a", &new_fp, Some(clear_hook), fetch),
            };
            assert_eq!(result.unwrap(), vec!["fresh".to_owned()]);
            assert_eq!(hook.clears.load(Ordering::SeqCst), 1, "path {path:?}");
            assert_eq!(hook.events(), vec!["clear", "fetch"], "path {path:?}");
            assert_eq!(
                cache.get("a").map(CachedModelList::fingerprint),
                Some(&new_fp)
            );
        }
    }

    fn nested_settings(levels: usize) -> SettingsValue {
        let mut value = SettingsValue::Null;
        for _ in 0..levels {
            value = SettingsValue::Seq(vec![value]);
        }
        value
    }

    struct MemoLog {
        events: Arc<Mutex<Vec<&'static str>>>,
        clears: AtomicUsize,
    }

    impl MemoLog {
        fn new() -> (Self, Arc<Mutex<Vec<&'static str>>>) {
            let events = Arc::new(Mutex::new(Vec::new()));
            (
                Self {
                    events: Arc::clone(&events),
                    clears: AtomicUsize::new(0),
                },
                events,
            )
        }

        fn events(&self) -> Vec<&'static str> {
            match self.events.lock() {
                Ok(events) => events.clone(),
                Err(poisoned) => poisoned.into_inner().clone(),
            }
        }
    }

    impl ProviderMemoHook for MemoLog {
        fn clear_memo(&self) {
            self.clears.fetch_add(1, Ordering::SeqCst);
            record(&self.events, "clear");
        }
    }

    fn record(events: &Arc<Mutex<Vec<&'static str>>>, event: &'static str) {
        match events.lock() {
            Ok(mut events) => events.push(event),
            Err(poisoned) => poisoned.into_inner().push(event),
        }
    }
}
