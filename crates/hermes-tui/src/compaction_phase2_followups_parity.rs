//! Typed compaction configuration, turn bookkeeping, and gateway presentation state.
//!
//! Configuration is assembled from current host values on every read. Turn latches
//! have one owner, closing manual compaction edges retain their precise outcome,
//! and an unbound session prefers current mirrored usage over its refreshed row.

#![forbid(unsafe_code)]

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;

/// Largest accepted per-turn compaction attempt budget.
pub const MAX_COMPRESSION_ATTEMPTS_CAP: u32 = 10;

/// Every loose host setting that contributes to [`CompactionConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CompactionField {
    /// Whether compaction is enabled.
    CompressionEnabled,
    /// Whether committed compaction replaces history in place.
    CompressionInPlace,
    /// Whether a checkpoint is required before compaction.
    CompressionCheckpointRequired,
    /// Maximum attempts admitted in one turn.
    MaxCompressionAttempts,
    /// Idle delay before compaction, with zero disabling it.
    CompressionIdleCompactAfterSeconds,
    /// Native response compaction mode.
    ResponsesNativeCompaction,
    /// Optional native response compaction threshold.
    ResponsesCompactThreshold,
    /// Application-server automatic compaction mode.
    AppServerAutoCompaction,
    /// Optional lock refresh interval.
    CompressionLockRefreshInterval,
    /// Activity heartbeat interval.
    CompressionActivityHeartbeatInterval,
    /// Optional auxiliary context window.
    AuxCompressionContextLengthConfig,
    /// Optional route context-window pin.
    ConfigContextLength,
    /// Whether persistence is disabled.
    PersistDisabled,
    /// Whether memory is enabled.
    MemoryEnabled,
    /// Whether user profiles are enabled.
    UserProfileEnabled,
    /// Delegation nesting depth.
    DelegateDepth,
}

impl CompactionField {
    /// All fields in deterministic assembly order.
    pub const ALL: [Self; 16] = [
        Self::CompressionEnabled,
        Self::CompressionInPlace,
        Self::CompressionCheckpointRequired,
        Self::MaxCompressionAttempts,
        Self::CompressionIdleCompactAfterSeconds,
        Self::ResponsesNativeCompaction,
        Self::ResponsesCompactThreshold,
        Self::AppServerAutoCompaction,
        Self::CompressionLockRefreshInterval,
        Self::CompressionActivityHeartbeatInterval,
        Self::AuxCompressionContextLengthConfig,
        Self::ConfigContextLength,
        Self::PersistDisabled,
        Self::MemoryEnabled,
        Self::UserProfileEnabled,
        Self::DelegateDepth,
    ];

    /// Stable configuration field name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CompressionEnabled => "compression_enabled",
            Self::CompressionInPlace => "compression_in_place",
            Self::CompressionCheckpointRequired => "compression_checkpoint_required",
            Self::MaxCompressionAttempts => "max_compression_attempts",
            Self::CompressionIdleCompactAfterSeconds => "compression_idle_compact_after_seconds",
            Self::ResponsesNativeCompaction => "codex_responses_native_compaction",
            Self::ResponsesCompactThreshold => "codex_responses_compact_threshold",
            Self::AppServerAutoCompaction => "codex_app_server_auto_compaction",
            Self::CompressionLockRefreshInterval => "compression_lock_refresh_interval",
            Self::CompressionActivityHeartbeatInterval => "compression_activity_heartbeat_interval",
            Self::AuxCompressionContextLengthConfig => "aux_compression_context_length_config",
            Self::ConfigContextLength => "config_context_length",
            Self::PersistDisabled => "persist_disabled",
            Self::MemoryEnabled => "memory_enabled",
            Self::UserProfileEnabled => "user_profile_enabled",
            Self::DelegateDepth => "delegate_depth",
        }
    }
}

/// A dynamically supplied host value, including values validation must refuse.
#[derive(Debug, Clone, PartialEq)]
pub enum CompactionValue {
    /// An explicitly cleared optional value.
    None,
    /// A Boolean value.
    Bool(bool),
    /// An integer value.
    Integer(i64),
    /// A floating-point value.
    Number(f64),
    /// A string value.
    Text(String),
    /// A value outside the supported scalar types.
    Unsupported,
}

impl CompactionValue {
    /// Construct a string value without repeating the conversion boilerplate.
    #[must_use]
    pub fn text(value: impl Into<String>) -> Self {
        Self::Text(value.into())
    }
}

/// Native response compaction selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NativeCompactionMode {
    /// Select according to route capabilities.
    #[default]
    Auto,
    /// Explicitly enabled.
    Enabled,
    /// Explicitly disabled.
    Disabled,
}

/// Application-server automatic compaction selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AppServerAutoCompaction {
    /// Use native compaction.
    #[default]
    Native,
    /// Use local compaction.
    Hermes,
    /// Disable automatic compaction.
    Off,
}

/// Fully typed, validated compaction settings.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionConfig {
    /// Whether compaction is enabled.
    pub compression_enabled: bool,
    /// Whether committed compaction replaces history in place.
    pub compression_in_place: bool,
    /// Whether a checkpoint is required before compaction.
    pub compression_checkpoint_required: bool,
    /// Maximum attempts admitted in one turn.
    pub max_compression_attempts: u32,
    /// Idle delay before compaction, with zero disabling it.
    pub compression_idle_compact_after_seconds: u64,
    /// Native response compaction mode.
    pub responses_native_compaction: NativeCompactionMode,
    /// Optional native response compaction threshold.
    pub responses_compact_threshold: Option<u64>,
    /// Application-server automatic compaction mode.
    pub app_server_auto_compaction: AppServerAutoCompaction,
    /// Optional lock refresh interval in seconds.
    pub compression_lock_refresh_interval: Option<f64>,
    /// Activity heartbeat interval in seconds.
    pub compression_activity_heartbeat_interval: f64,
    /// Optional auxiliary context window.
    pub aux_compression_context_length_config: Option<u64>,
    /// Optional route context-window pin.
    pub config_context_length: Option<u64>,
    /// Whether persistence is disabled.
    pub persist_disabled: bool,
    /// Whether memory is enabled.
    pub memory_enabled: bool,
    /// Whether user profiles are enabled.
    pub user_profile_enabled: bool,
    /// Delegation nesting depth.
    pub delegate_depth: u64,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            compression_enabled: true,
            compression_in_place: true,
            compression_checkpoint_required: false,
            max_compression_attempts: 3,
            compression_idle_compact_after_seconds: 0,
            responses_native_compaction: NativeCompactionMode::Auto,
            responses_compact_threshold: None,
            app_server_auto_compaction: AppServerAutoCompaction::Native,
            compression_lock_refresh_interval: None,
            compression_activity_heartbeat_interval: 60.0,
            aux_compression_context_length_config: None,
            config_context_length: None,
            persist_disabled: false,
            memory_enabled: false,
            user_profile_enabled: false,
            delegate_depth: 0,
        }
    }
}

/// A refused field value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactionConfigError {
    /// Field whose value was refused.
    pub field: CompactionField,
    /// Validation rule the value violated.
    pub rule: &'static str,
}

impl fmt::Display for CompactionConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "invalid {}: {}", self.field.as_str(), self.rule)
    }
}

impl Error for CompactionConfigError {}

fn is_positive_seconds(value: &CompactionValue) -> bool {
    match value {
        CompactionValue::Integer(seconds) => *seconds > 0,
        CompactionValue::Number(seconds) => seconds.is_finite() && *seconds > 0.0,
        _ => false,
    }
}

fn is_optional_positive_integer(value: &CompactionValue) -> bool {
    match value {
        CompactionValue::None => true,
        CompactionValue::Integer(number) => *number > 0,
        _ => false,
    }
}

fn valid_value(field: CompactionField, value: &CompactionValue) -> bool {
    match field {
        CompactionField::CompressionEnabled
        | CompactionField::CompressionInPlace
        | CompactionField::CompressionCheckpointRequired
        | CompactionField::PersistDisabled
        | CompactionField::MemoryEnabled
        | CompactionField::UserProfileEnabled => {
            matches!(value, CompactionValue::Bool(_))
        }
        CompactionField::MaxCompressionAttempts => {
            matches!(value, CompactionValue::Integer(attempts) if (1..=i64::from(MAX_COMPRESSION_ATTEMPTS_CAP)).contains(attempts))
        }
        CompactionField::CompressionIdleCompactAfterSeconds | CompactionField::DelegateDepth => {
            matches!(value, CompactionValue::Integer(number) if *number >= 0)
        }
        CompactionField::ResponsesNativeCompaction => {
            matches!(value, CompactionValue::Bool(_))
                || matches!(value, CompactionValue::Text(mode) if mode == "auto")
        }
        CompactionField::ResponsesCompactThreshold
        | CompactionField::AuxCompressionContextLengthConfig
        | CompactionField::ConfigContextLength => is_optional_positive_integer(value),
        CompactionField::AppServerAutoCompaction => {
            matches!(value, CompactionValue::Text(mode) if matches!(mode.as_str(), "native" | "hermes" | "off"))
        }
        CompactionField::CompressionLockRefreshInterval => {
            matches!(value, CompactionValue::None) || is_positive_seconds(value)
        }
        CompactionField::CompressionActivityHeartbeatInterval => is_positive_seconds(value),
    }
}

fn validation_rule(field: CompactionField) -> &'static str {
    match field {
        CompactionField::CompressionEnabled
        | CompactionField::CompressionInPlace
        | CompactionField::CompressionCheckpointRequired
        | CompactionField::PersistDisabled
        | CompactionField::MemoryEnabled
        | CompactionField::UserProfileEnabled => "expected a Boolean",
        CompactionField::MaxCompressionAttempts => "expected an integer in 1..=10",
        CompactionField::CompressionIdleCompactAfterSeconds | CompactionField::DelegateDepth => {
            "expected a nonnegative integer"
        }
        CompactionField::ResponsesNativeCompaction => "expected a Boolean or auto",
        CompactionField::ResponsesCompactThreshold
        | CompactionField::AuxCompressionContextLengthConfig
        | CompactionField::ConfigContextLength => "expected none or a positive integer",
        CompactionField::AppServerAutoCompaction => "expected native, hermes, or off",
        CompactionField::CompressionLockRefreshInterval => {
            "expected none or a finite positive number"
        }
        CompactionField::CompressionActivityHeartbeatInterval => {
            "expected a finite positive number"
        }
    }
}

fn positive_integer(value: &CompactionValue) -> Option<u64> {
    match value {
        CompactionValue::Integer(number) => u64::try_from(*number).ok().filter(|v| *v > 0),
        _ => None,
    }
}

fn nonnegative_integer(value: &CompactionValue) -> Option<u64> {
    match value {
        CompactionValue::Integer(number) => u64::try_from(*number).ok(),
        _ => None,
    }
}

#[allow(clippy::cast_precision_loss)]
fn seconds(value: &CompactionValue) -> Option<f64> {
    match value {
        CompactionValue::Integer(number) => Some(*number as f64),
        CompactionValue::Number(number) => Some(*number),
        _ => None,
    }
}

impl CompactionConfig {
    /// Apply one dynamically supplied value, leaving the config unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`CompactionConfigError`] when the value violates the field's rule.
    pub fn apply_value(
        &mut self,
        field: CompactionField,
        value: &CompactionValue,
    ) -> Result<(), CompactionConfigError> {
        if !valid_value(field, value) {
            return Err(CompactionConfigError {
                field,
                rule: validation_rule(field),
            });
        }
        match field {
            CompactionField::CompressionEnabled => {
                if let CompactionValue::Bool(enabled) = value {
                    self.compression_enabled = *enabled;
                }
            }
            CompactionField::CompressionInPlace => {
                if let CompactionValue::Bool(enabled) = value {
                    self.compression_in_place = *enabled;
                }
            }
            CompactionField::CompressionCheckpointRequired => {
                if let CompactionValue::Bool(required) = value {
                    self.compression_checkpoint_required = *required;
                }
            }
            CompactionField::MaxCompressionAttempts => {
                if let CompactionValue::Integer(attempts) = value {
                    self.max_compression_attempts = u32::try_from(*attempts).unwrap_or(1);
                }
            }
            CompactionField::CompressionIdleCompactAfterSeconds => {
                self.compression_idle_compact_after_seconds =
                    nonnegative_integer(value).unwrap_or(0);
            }
            CompactionField::ResponsesNativeCompaction => {
                self.responses_native_compaction = match value {
                    CompactionValue::Bool(true) => NativeCompactionMode::Enabled,
                    CompactionValue::Bool(false) => NativeCompactionMode::Disabled,
                    _ => NativeCompactionMode::Auto,
                };
            }
            CompactionField::ResponsesCompactThreshold => {
                self.responses_compact_threshold = if matches!(value, CompactionValue::None) {
                    None
                } else {
                    positive_integer(value)
                };
            }
            CompactionField::AppServerAutoCompaction => {
                self.app_server_auto_compaction = match value {
                    CompactionValue::Text(mode) if mode == "hermes" => {
                        AppServerAutoCompaction::Hermes
                    }
                    CompactionValue::Text(mode) if mode == "off" => AppServerAutoCompaction::Off,
                    _ => AppServerAutoCompaction::Native,
                };
            }
            CompactionField::CompressionLockRefreshInterval => {
                self.compression_lock_refresh_interval = if matches!(value, CompactionValue::None) {
                    None
                } else {
                    seconds(value)
                };
            }
            CompactionField::CompressionActivityHeartbeatInterval => {
                self.compression_activity_heartbeat_interval = seconds(value).unwrap_or(60.0);
            }
            CompactionField::AuxCompressionContextLengthConfig => {
                self.aux_compression_context_length_config =
                    if matches!(value, CompactionValue::None) {
                        None
                    } else {
                        positive_integer(value)
                    };
            }
            CompactionField::ConfigContextLength => {
                self.config_context_length = if matches!(value, CompactionValue::None) {
                    None
                } else {
                    positive_integer(value)
                };
            }
            CompactionField::PersistDisabled => {
                if let CompactionValue::Bool(disabled) = value {
                    self.persist_disabled = *disabled;
                }
            }
            CompactionField::MemoryEnabled => {
                if let CompactionValue::Bool(enabled) = value {
                    self.memory_enabled = *enabled;
                }
            }
            CompactionField::UserProfileEnabled => {
                if let CompactionValue::Bool(enabled) = value {
                    self.user_profile_enabled = *enabled;
                }
            }
            CompactionField::DelegateDepth => {
                self.delegate_depth = nonnegative_integer(value).unwrap_or(0);
            }
        }
        Ok(())
    }

    /// Build a new validated config with one changed field.
    ///
    /// # Errors
    ///
    /// Returns [`CompactionConfigError`] when the value violates the field's rule.
    pub fn replacing(
        &self,
        field: CompactionField,
        value: &CompactionValue,
    ) -> Result<Self, CompactionConfigError> {
        let mut changed = self.clone();
        changed.apply_value(field, value)?;
        Ok(changed)
    }

    /// Whether idle compaction is enabled.
    #[must_use]
    pub const fn idle_compaction_enabled(&self) -> bool {
        self.compression_idle_compact_after_seconds > 0
    }

    /// Whether this config belongs to a delegated context.
    #[must_use]
    pub const fn is_delegate(&self) -> bool {
        self.delegate_depth > 0
    }

    /// Whether another attempt fits the current turn budget.
    #[must_use]
    pub fn admits_attempt(&self, attempts_so_far: i64) -> bool {
        self.compression_enabled
            && attempts_so_far.max(0) < i64::from(self.max_compression_attempts)
    }
}

/// Live host flags and their single turn-state slot.
#[derive(Debug, Default)]
pub struct CompactionHost {
    flags: BTreeMap<CompactionField, CompactionValue>,
    compaction_state: Option<CompactionTurnState>,
}

impl CompactionHost {
    /// A host whose absent fields use config and turn-state defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Write one current flag value.
    pub fn set_flag(&mut self, field: CompactionField, value: CompactionValue) {
        self.flags.insert(field, value);
    }

    /// Remove one flag so its typed default applies again.
    pub fn clear_flag(&mut self, field: CompactionField) {
        self.flags.remove(&field);
    }

    /// Read one loose flag without creating state.
    #[must_use]
    pub fn flag(&self, field: CompactionField) -> Option<&CompactionValue> {
        self.flags.get(&field)
    }

    /// Derive the typed view from all current flags.
    #[must_use]
    pub fn compaction_config(&self) -> CompactionConfig {
        assemble_compaction_config(self)
    }

    /// Reset all compaction turn bookkeeping.
    pub fn reset_turn_state(&mut self) {
        turn_state_of(self).reset();
    }
}

/// Assemble a config field by field, refusing only invalid fields.
#[must_use]
pub fn assemble_compaction_config(host: &CompactionHost) -> CompactionConfig {
    let mut config = CompactionConfig::default();
    for field in CompactionField::ALL {
        if let Some(value) = host.flag(field) {
            let _ = config.apply_value(field, value);
        }
    }
    config
}

/// Shared downstream config reader.
#[must_use]
pub fn compaction_config_of(host: &CompactionHost) -> CompactionConfig {
    assemble_compaction_config(host)
}

/// Turn-admission config reader, deliberately sharing the same assembly.
#[must_use]
pub fn admission_compaction_config(host: &CompactionHost) -> CompactionConfig {
    compaction_config_of(host)
}

/// Four values rewritten by a live settings reload.
#[derive(Debug, Default)]
pub struct LiveCompactionSettings {
    /// Optional enabled flag.
    pub enabled: Option<CompactionValue>,
    /// Optional checkpoint requirement.
    pub checkpoint_required: Option<CompactionValue>,
    /// Optional native response mode.
    pub responses_native: Option<CompactionValue>,
    /// Optional native response threshold.
    pub responses_compact_threshold: Option<CompactionValue>,
}

/// Apply a live settings write without replacing unrelated fields.
pub fn apply_live_compaction_settings(host: &mut CompactionHost, settings: LiveCompactionSettings) {
    for (field, value) in [
        (CompactionField::CompressionEnabled, settings.enabled),
        (
            CompactionField::CompressionCheckpointRequired,
            settings.checkpoint_required,
        ),
        (
            CompactionField::ResponsesNativeCompaction,
            settings.responses_native,
        ),
        (
            CompactionField::ResponsesCompactThreshold,
            settings.responses_compact_threshold,
        ),
    ] {
        if let Some(current) = value {
            host.set_flag(field, current);
        }
    }
}

/// Route identity used to scope route-offload checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteIdentity {
    /// Provider name.
    pub provider: String,
    /// Endpoint URL.
    pub base_url: String,
    /// Route model or deployment identifier.
    pub deployment: String,
}

impl RouteIdentity {
    fn normalized_key(&self) -> (String, String, String) {
        (
            self.provider.clone(),
            normalize_route_base_url(Some(self.base_url.as_str())),
            self.deployment.clone(),
        )
    }
}

/// One prompt-cache clock reading and the route that produced it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptCacheClockEvent {
    /// Monotonic event identity.
    pub sequence: u64,
    /// Route that produced this event.
    pub route: RouteIdentity,
}

/// Record of a route-offload check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteOffloadCheck {
    /// Clock event already checked.
    pub clock_sequence: u64,
    /// Current route already checked.
    pub current_route: RouteIdentity,
}

/// Single owner of compaction latches and route-offload bookkeeping.
#[derive(Debug, Default)]
pub struct CompactionTurnState {
    /// Whether an attempt ran since the turn began.
    pub last_compression_attempt_recorded: bool,
    /// Last attempt boundary: in place, rotated, or aborted.
    pub last_compression_attempt_in_place: Option<bool>,
    /// Whole-turn in-place compatibility latch.
    pub last_compaction_in_place: bool,
    /// Last clock event and route checked for offload.
    pub route_offload_checked: Option<RouteOffloadCheck>,
    /// Current overflow-deferral streak.
    pub overflow_deferral_streak: u32,
}

impl CompactionTurnState {
    /// Restore every latch to its turn-start value.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Record another ordinary overflow deferral.
    pub fn note_overflow_progress(&mut self) {
        self.overflow_deferral_streak = self.overflow_deferral_streak.saturating_add(1);
    }
}

/// A host with a lazily created compaction turn-state slot.
pub trait TurnStateHolder {
    /// Access the slot, which remains empty until the first turn-state read.
    fn turn_state_slot(&mut self) -> &mut Option<CompactionTurnState>;
}

impl TurnStateHolder for CompactionHost {
    fn turn_state_slot(&mut self) -> &mut Option<CompactionTurnState> {
        &mut self.compaction_state
    }
}

/// Create the current state on first use and retain the same allocation afterward.
///
/// The accessor depends only on the slot contract, so callers initialized with an
/// older surrounding layout do not need any newly added state methods.
pub fn turn_state_of<H: TurnStateHolder + ?Sized>(host: &mut H) -> &mut CompactionTurnState {
    host.turn_state_slot()
        .get_or_insert_with(CompactionTurnState::default)
}

/// Record all attempt latches on the centralized state.
pub fn set_attempt_latches(
    host: &mut CompactionHost,
    recorded: bool,
    in_place: Option<bool>,
    compacted_in_place: bool,
) {
    let state = turn_state_of(host);
    state.last_compression_attempt_recorded = recorded;
    state.last_compression_attempt_in_place = in_place;
    state.last_compaction_in_place = compacted_in_place;
}

/// Select the history flush baseline from centralized attempt latches.
#[must_use]
pub fn conversation_history_after_compression<T: Clone>(
    host: &CompactionHost,
    messages: &[T],
    previous_history: Option<Vec<T>>,
) -> Option<Vec<T>> {
    let (recorded, in_place, legacy) =
        host.compaction_state
            .as_ref()
            .map_or((false, None, false), |state| {
                (
                    state.last_compression_attempt_recorded,
                    state.last_compression_attempt_in_place,
                    state.last_compaction_in_place,
                )
            });
    if recorded {
        return match in_place {
            Some(true) => Some(messages.to_vec()),
            Some(false) => None,
            None => previous_history,
        };
    }
    if legacy {
        Some(messages.to_vec())
    } else {
        None
    }
}

/// Whether a changed route should offload a clock event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteOffloadDecision {
    /// The event already belongs to the current route.
    UnchangedRoute,
    /// This event and route were checked before.
    AlreadyChecked,
    /// Run exactly one offload for this event and route.
    Prune,
}

/// Check each clock event once on a changed route.
pub fn route_change_offload(
    host: &mut CompactionHost,
    event: &PromptCacheClockEvent,
    current_route: &RouteIdentity,
) -> RouteOffloadDecision {
    let current_key = current_route.normalized_key();
    if event.route.normalized_key() == current_key {
        return RouteOffloadDecision::UnchangedRoute;
    }
    let state = turn_state_of(host);
    if state.route_offload_checked.as_ref().is_some_and(|checked| {
        checked.clock_sequence == event.sequence
            && checked.current_route.normalized_key() == current_key
    }) {
        return RouteOffloadDecision::AlreadyChecked;
    }
    state.route_offload_checked = Some(RouteOffloadCheck {
        clock_sequence: event.sequence,
        current_route: current_route.clone(),
    });
    RouteOffloadDecision::Prune
}

/// Partial host fields used for main-route credential adoption.
#[derive(Debug, Default)]
pub struct RouteCredentialHost {
    /// Wire protocol name.
    pub api_mode: Option<String>,
    /// Main route credential.
    pub api_key: Option<String>,
    /// Native Anthropic route credential.
    pub anthropic_api_key: Option<String>,
    /// Provider name.
    pub provider: Option<String>,
    /// Endpoint URL.
    pub base_url: Option<String>,
}

/// Credential copy retained by a compressor.
#[derive(Debug, Default)]
pub struct CompressorCredential {
    /// Currently retained credential.
    pub api_key: Option<String>,
    /// Provider this copy belongs to.
    pub provider: Option<String>,
    /// Endpoint this copy belongs to.
    pub base_url: Option<String>,
}

/// Return the nonempty credential the host sends on its current wire.
#[must_use]
pub fn live_main_credential(host: &RouteCredentialHost) -> Option<&str> {
    let native = host.api_mode.as_deref() == Some("anthropic_messages");
    let preferred = if native {
        host.anthropic_api_key.as_deref()
    } else {
        None
    };
    preferred
        .filter(|key| !key.is_empty())
        .or(host.api_key.as_deref().filter(|key| !key.is_empty()))
}

/// Canonicalize proven-equivalent endpoint URL components (scheme/host case,
/// default HTTP/HTTPS ports, fragment stripping, and path-only trailing slash),
/// failing closed to the raw input on whitespace or malformed URLs.
#[must_use]
pub fn normalize_route_base_url(base_url: Option<&str>) -> String {
    let raw = base_url.unwrap_or_default();
    if raw.is_empty() || raw.chars().any(|ch| ch <= ' ') {
        return raw.to_owned();
    }
    let before_fragment = raw.split('#').next().unwrap_or(raw);
    let had_query_delimiter = before_fragment.contains('?');
    let (before_query, query) = before_fragment
        .split_once('?')
        .map_or((before_fragment, None), |(head, tail)| (head, Some(tail)));
    let Some((raw_scheme, after_scheme)) = before_query.split_once("://") else {
        return raw.to_owned();
    };
    let mut scheme_chars = raw_scheme.chars();
    let valid_scheme = scheme_chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        && scheme_chars.all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '+' | '-' | '.'));
    if !valid_scheme {
        return raw.to_owned();
    }
    let scheme = raw_scheme.to_ascii_lowercase();
    let (netloc, raw_path) = after_scheme
        .find('/')
        .map_or((after_scheme, ""), |slash| after_scheme.split_at(slash));
    if netloc.is_empty() {
        return raw.to_owned();
    }
    let (userinfo, route_host) = netloc
        .rsplit_once('@')
        .map_or((None, netloc), |(user, host)| (Some(user), host));
    let Some((mut host, port, bracketed)) = parse_route_host_port(route_host) else {
        return raw.to_owned();
    };
    if bracketed || host.contains(':') {
        host = format!("[{host}]");
    }
    let is_default_port =
        (scheme == "http" && port == Some(80)) || (scheme == "https" && port == Some(443));
    if let Some(port_num) = port
        && !is_default_port
    {
        host = format!("{host}:{port_num}");
    }
    if let Some(user) = userinfo {
        host = format!("{user}@{host}");
    }
    let path = if had_query_delimiter {
        raw_path
    } else {
        raw_path.strip_suffix('/').unwrap_or(raw_path)
    };
    let mut normalized = format!("{scheme}://{host}{path}");
    if had_query_delimiter {
        normalized.push('?');
        if let Some(query_str) = query {
            normalized.push_str(query_str);
        }
    }
    normalized
}

fn parse_route_host_port(route_host: &str) -> Option<(String, Option<u16>, bool)> {
    if route_host.is_empty() {
        return None;
    }
    if let Some(after_open) = route_host.strip_prefix('[') {
        let (raw_inner, after_close) = after_open.split_once(']')?;
        if raw_inner.is_empty() || raw_inner.contains('[') {
            return None;
        }
        let port = if after_close.is_empty() {
            None
        } else {
            let port_str = after_close.strip_prefix(':')?;
            if port_str.is_empty() {
                None
            } else {
                Some(port_str.parse::<u16>().ok()?)
            }
        };
        return Some((lowercase_host_preserving_zone(raw_inner), port, true));
    }
    if route_host.contains('[') || route_host.contains(']') {
        return None;
    }
    let (raw_host, port) = match route_host.rsplit_once(':') {
        Some((host_part, port_str)) if !host_part.contains(':') => {
            let parsed_port = if port_str.is_empty() {
                None
            } else {
                Some(port_str.parse::<u16>().ok()?)
            };
            (host_part, parsed_port)
        }
        Some(_) => return None,
        None => (route_host, None),
    };
    if raw_host.is_empty() {
        return None;
    }
    Some((lowercase_host_preserving_zone(raw_host), port, false))
}

fn lowercase_host_preserving_zone(hostname: &str) -> String {
    hostname.split_once('%').map_or_else(
        || hostname.to_ascii_lowercase(),
        |(address, zone)| format!("{}%{zone}", address.to_ascii_lowercase()),
    )
}

/// Adopt a changed live credential only when provider and endpoint still match.
pub fn adopt_main_credential(compressor: &mut CompressorCredential, host: &RouteCredentialHost) {
    let Some(live) = live_main_credential(host) else {
        return;
    };
    if compressor.api_key.as_deref() == Some(live) {
        return;
    }
    let same_provider = compressor
        .provider
        .as_deref()
        .unwrap_or_default()
        .trim()
        .to_lowercase()
        == host
            .provider
            .as_deref()
            .unwrap_or_default()
            .trim()
            .to_lowercase();
    if same_provider
        && normalize_route_base_url(compressor.base_url.as_deref())
            == normalize_route_base_url(host.base_url.as_deref())
    {
        compressor.api_key = Some(live.to_owned());
    }
}

/// Precise result of one compaction attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionOutcomeKind {
    /// A compacted history was committed.
    Committed,
    /// The attempt was deferred without changing history.
    Deferred,
    /// The attempt intentionally changed nothing.
    Skipped,
    /// A retryable failure changed nothing.
    FailedTransient,
    /// A nonretryable failure changed nothing.
    FailedFatal,
}

impl CompactionOutcomeKind {
    /// Stable wire-independent outcome name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Committed => "committed",
            Self::Deferred => "deferred",
            Self::Skipped => "skipped",
            Self::FailedTransient => "failed_transient",
            Self::FailedFatal => "failed_fatal",
        }
    }

    /// Whether this result is an error rather than a skip or deferral.
    #[must_use]
    pub const fn is_error(self) -> bool {
        matches!(self, Self::FailedTransient | Self::FailedFatal)
    }

    /// Closing lifecycle event that reports this result.
    #[must_use]
    pub const fn event_kind(self) -> CompactionEventKind {
        match self {
            Self::Committed => CompactionEventKind::Compacted,
            Self::Deferred => CompactionEventKind::Deferred,
            Self::Skipped => CompactionEventKind::Skipped,
            Self::FailedTransient | Self::FailedFatal => CompactionEventKind::Failed,
        }
    }
}

/// One compaction lifecycle edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionEventKind {
    /// Work is in progress.
    Compacting,
    /// Work committed a compacted history.
    Compacted,
    /// Work was deferred.
    Deferred,
    /// Work was skipped.
    Skipped,
    /// Work failed.
    Failed,
}

impl CompactionEventKind {
    /// Stable event name used as the closing payload's outcome.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compacting => "compacting",
            Self::Compacted => "compacted",
            Self::Deferred => "deferred",
            Self::Skipped => "skipped",
            Self::Failed => "failed",
        }
    }

    /// Viewer status kind for this lifecycle edge.
    #[must_use]
    pub const fn status_kind(self) -> CompactionStatusKind {
        if matches!(self, Self::Compacting) {
            CompactionStatusKind::Compacting
        } else {
            CompactionStatusKind::Compacted
        }
    }
}

/// Status kind shared by manual and automatic compaction viewers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionStatusKind {
    /// The compaction status is opening.
    Compacting,
    /// The compaction status is closing.
    Compacted,
}

impl CompactionStatusKind {
    /// Stable gateway status kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compacting => "compacting",
            Self::Compacted => "compacted",
        }
    }
}

/// Typed compaction result used to format a terminal edge.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionOutcome {
    /// Precise attempt result.
    pub kind: CompactionOutcomeKind,
    /// Optional short display reason.
    pub reason: String,
    /// Measured tokens before a local commit.
    pub before_tokens: Option<u64>,
    /// Measured tokens after a local commit.
    pub after_tokens: Option<u64>,
    /// Committed compaction count when measured.
    pub compression_count: Option<u64>,
}

impl CompactionOutcome {
    /// An outcome with no unmeasured fields filled in.
    #[must_use]
    pub fn new(kind: CompactionOutcomeKind) -> Self {
        Self {
            kind,
            reason: String::new(),
            before_tokens: None,
            after_tokens: None,
            compression_count: None,
        }
    }

    /// Attach a display reason.
    #[must_use]
    pub fn with_reason(mut self, reason: impl Into<String>) -> Self {
        self.reason = reason.into();
        self
    }

    /// Attach both measured token counts.
    #[must_use]
    pub const fn with_tokens(mut self, before: u64, after: u64) -> Self {
        self.before_tokens = Some(before);
        self.after_tokens = Some(after);
        self
    }

    /// Whether the result must be styled as an error.
    #[must_use]
    pub const fn is_error(&self) -> bool {
        self.kind.is_error()
    }

    /// Closing event kind for this result.
    #[must_use]
    pub const fn event_kind(&self) -> CompactionEventKind {
        self.kind.event_kind()
    }
}

/// Gateway status payload, with an outcome only on a closing edge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatusUpdate {
    /// Opening or closing status kind.
    pub kind: CompactionStatusKind,
    /// Nonempty viewer text.
    pub text: String,
    /// Precise result on a closing edge.
    pub outcome: Option<CompactionEventKind>,
}

/// Empty status text is not deliverable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmptyStatusText;

impl fmt::Display for EmptyStatusText {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a status update needs nonempty text")
    }
}

impl Error for EmptyStatusText {}

/// One typed lifecycle event.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionEvent {
    /// Lifecycle edge kind.
    pub kind: CompactionEventKind,
    /// Attempt mode, such as manual.
    pub mode: String,
    /// Optional precise event reason.
    pub reason: String,
    /// Measured tokens before compaction.
    pub before_tokens: Option<u64>,
    /// Measured tokens after compaction.
    pub after_tokens: Option<u64>,
    /// Event timestamp supplied by the caller.
    pub timestamp: f64,
}

impl CompactionEvent {
    /// A manual event without token measurements.
    #[must_use]
    pub fn manual(kind: CompactionEventKind, timestamp: f64) -> Self {
        Self {
            kind,
            mode: "manual".to_owned(),
            reason: String::new(),
            before_tokens: None,
            after_tokens: None,
            timestamp,
        }
    }

    /// Convert this edge to its gateway status payload.
    ///
    /// # Errors
    ///
    /// Returns [`EmptyStatusText`] when viewers would ignore the supplied text.
    pub fn status_update(&self, text: impl Into<String>) -> Result<StatusUpdate, EmptyStatusText> {
        let text = text.into();
        if text.trim().is_empty() {
            return Err(EmptyStatusText);
        }
        Ok(StatusUpdate {
            kind: self.kind.status_kind(),
            text,
            outcome: if matches!(self.kind, CompactionEventKind::Compacting) {
                None
            } else {
                Some(self.kind)
            },
        })
    }
}

fn grouped_number(value: u64) -> String {
    let digits = value.to_string();
    let mut grouped = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(digit);
    }
    grouped
}

/// Format the only viewer notice for an outcome.
#[must_use]
pub fn compaction_outcome_notice(outcome: &CompactionOutcome) -> String {
    let reason = if outcome.reason.is_empty() {
        String::new()
    } else {
        format!(" ({})", outcome.reason)
    };
    match outcome.kind {
        CompactionOutcomeKind::Committed => match (outcome.before_tokens, outcome.after_tokens) {
            (Some(before), Some(after)) => format!(
                "Compressed{reason}: ~{} → ~{} tokens",
                grouped_number(before),
                grouped_number(after)
            ),
            _ => format!("Compressed{reason}."),
        },
        CompactionOutcomeKind::Deferred => {
            format!("Compression deferred{reason}: the conversation continues unchanged.")
        }
        CompactionOutcomeKind::Skipped => {
            format!("Compression skipped{reason}: no messages were removed.")
        }
        CompactionOutcomeKind::FailedTransient | CompactionOutcomeKind::FailedFatal => {
            let retry = if matches!(outcome.kind, CompactionOutcomeKind::FailedFatal) {
                match outcome.reason.as_str() {
                    "summary_auth_failure" => {
                        "Check the summary model's credentials, permissions and quota, then retry with /compress."
                    }
                    "empty_transcript" => "You can continue this conversation unchanged.",
                    _ => "Run /new to start a fresh session.",
                }
            } else {
                "Run /compress to retry."
            };
            format!("⚠ Compression failed{reason}. No messages were dropped. {retry}")
        }
    }
}

/// Opening status for a manual compaction.
#[must_use]
pub fn manual_compacting_status(message_count: usize, timestamp: f64) -> StatusUpdate {
    let event = CompactionEvent::manual(CompactionEventKind::Compacting, timestamp);
    StatusUpdate {
        kind: event.kind.status_kind(),
        text: format!("⠋ compressing {message_count} messages…"),
        outcome: None,
    }
}

/// Typed closing status for a manual compaction.
#[must_use]
pub fn manual_compaction_done_status(outcome: &CompactionOutcome, timestamp: f64) -> StatusUpdate {
    let event = CompactionEvent::manual(outcome.event_kind(), timestamp);
    StatusUpdate {
        kind: event.kind.status_kind(),
        text: compaction_outcome_notice(outcome),
        outcome: Some(event.kind),
    }
}

/// Summary flags supplied after a manual compaction attempt.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ManualCompressionSummary {
    /// The history save rolled back.
    pub commit_failed: bool,
    /// The candidate was deliberately aborted.
    pub aborted: bool,
    /// No local rows needed removal.
    pub noop: bool,
}

/// Convert summary flags to their precise result, with save failure taking precedence.
#[must_use]
pub fn manual_compress_outcome(
    summary: ManualCompressionSummary,
    tokens: Option<(u64, u64)>,
) -> CompactionOutcome {
    if summary.commit_failed {
        return CompactionOutcome::new(CompactionOutcomeKind::FailedTransient)
            .with_reason("could not save history");
    }
    if summary.aborted {
        return CompactionOutcome::new(CompactionOutcomeKind::Skipped).with_reason("aborted");
    }
    if summary.noop {
        return CompactionOutcome::new(CompactionOutcomeKind::Skipped);
    }
    let committed = CompactionOutcome::new(CompactionOutcomeKind::Committed);
    if let Some((before, after)) = tokens {
        committed.with_tokens(before, after)
    } else {
        committed
    }
}

/// Result summary returned by a remote compaction host.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostCompressResult {
    /// Whether the host explicitly aborted the attempt.
    pub aborted: bool,
    /// Summary details supplied by the host.
    pub summary: ManualCompressionSummary,
    /// Measured tokens before compaction.
    pub before_tokens: Option<u64>,
    /// Measured tokens after compaction.
    pub after_tokens: Option<u64>,
}

/// Terminal status for a late host acknowledgement or control failure.
#[must_use]
pub fn late_compress_ack_terminal(
    result: Option<&HostCompressResult>,
    control_failed: bool,
    timestamp: f64,
) -> StatusUpdate {
    if control_failed {
        return manual_compaction_done_status(
            &CompactionOutcome::new(CompactionOutcomeKind::FailedTransient),
            timestamp,
        );
    }
    let outcome = result.map_or_else(
        || CompactionOutcome::new(CompactionOutcomeKind::Committed),
        |host_result| {
            let summary = ManualCompressionSummary {
                aborted: host_result.aborted || host_result.summary.aborted,
                ..host_result.summary
            };
            let tokens = host_result.before_tokens.zip(host_result.after_tokens);
            manual_compress_outcome(summary, tokens)
        },
    );
    manual_compaction_done_status(&outcome, timestamp)
}

/// Session ownership flag for pinned manual status edges.
#[derive(Debug, Default)]
pub struct ManualEdgeOwner {
    pinned: Cell<bool>,
}

impl ManualEdgeOwner {
    /// Whether a pinned manual compaction currently owns status edges.
    #[must_use]
    pub fn is_pinned(&self) -> bool {
        self.pinned.get()
    }
}

/// Thread-confined deterministic status sink used by the gateway state machine.
#[derive(Debug, Default)]
pub struct CompactionEventLog {
    statuses: RefCell<Vec<StatusUpdate>>,
}

impl CompactionEventLog {
    /// Append one status unless a nested reader currently holds the log.
    pub fn emit(&self, status: StatusUpdate) {
        if let Ok(mut statuses) = self.statuses.try_borrow_mut() {
            statuses.push(status);
        }
    }

    /// Snapshot all statuses in emission order.
    #[must_use]
    pub fn snapshot(&self) -> Vec<StatusUpdate> {
        self.statuses
            .try_borrow()
            .map_or_else(|_| Vec::new(), |statuses| statuses.clone())
    }
}

/// Pinned opening and closing statuses, closed automatically on every scope exit.
#[derive(Debug)]
pub struct ManualCompactionEdges<'session> {
    owner: &'session ManualEdgeOwner,
    sink: &'session CompactionEventLog,
    outcome: CompactionOutcome,
    closing_timestamp: f64,
    /// Whether this guard emits and owns edges.
    pub pinned: bool,
}

impl<'session> ManualCompactionEdges<'session> {
    /// Open a pinned guard for four or more messages; shorter runs emit nothing.
    pub fn new(
        message_count: usize,
        timestamp: f64,
        owner: &'session ManualEdgeOwner,
        sink: &'session CompactionEventLog,
    ) -> Self {
        let pinned = message_count >= 4;
        if pinned {
            owner.pinned.set(true);
            sink.emit(manual_compacting_status(message_count, timestamp));
        }
        Self {
            owner,
            sink,
            outcome: CompactionOutcome::new(CompactionOutcomeKind::FailedTransient),
            closing_timestamp: timestamp,
            pinned,
        }
    }

    /// Close as a deliberate skip, such as when another holder is compacting.
    pub fn skip(&mut self) {
        self.outcome = CompactionOutcome::new(CompactionOutcomeKind::Skipped);
    }

    /// Set the precise closing outcome.
    pub fn set_outcome(&mut self, outcome: CompactionOutcome) {
        self.outcome = outcome;
    }

    /// Supply the terminal edge timestamp before scope exit.
    pub fn set_closing_timestamp(&mut self, timestamp: f64) {
        self.closing_timestamp = timestamp;
    }
}

impl Drop for ManualCompactionEdges<'_> {
    fn drop(&mut self) {
        if self.pinned {
            self.owner.pinned.set(false);
            self.sink.emit(manual_compaction_done_status(
                &self.outcome,
                self.closing_timestamp,
            ));
        }
    }
}

/// Forward the engine's untyped closing callback unless manual edges own it.
pub fn forward_agent_compacted(
    owner: &ManualEdgeOwner,
    text: impl Into<String>,
    sink: &CompactionEventLog,
) {
    let raw = text.into();
    let trimmed = raw.trim();
    if owner.is_pinned() || trimmed.is_empty() {
        return;
    }
    sink.emit(StatusUpdate {
        kind: CompactionStatusKind::Compacted,
        text: trimmed.to_owned(),
        outcome: None,
    });
}

/// Presentation severity for a deferred manual compaction completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressToastKind {
    /// Failed compaction.
    Error,
    /// Skipped or deferred compaction.
    Info,
    /// Committed compaction, including older payloads without an outcome.
    Success,
}

/// Map closing outcomes to presentation severity.
#[must_use]
pub const fn compress_toast_kind(outcome: Option<CompactionEventKind>) -> CompressToastKind {
    match outcome {
        Some(CompactionEventKind::Failed) => CompressToastKind::Error,
        Some(CompactionEventKind::Skipped | CompactionEventKind::Deferred) => {
            CompressToastKind::Info
        }
        _ => CompressToastKind::Success,
    }
}

/// Usage as carried by runtime info, with omitted fields retaining their identity.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UsageSnapshot {
    /// API call count, omitted for a stored row.
    pub calls: Option<u64>,
    /// Committed compaction count.
    pub compressions: Option<u64>,
    /// Input token total.
    pub input: Option<u64>,
    /// Output token total.
    pub output: Option<u64>,
    /// Combined token total.
    pub total: Option<u64>,
    /// Current context occupancy.
    pub context_used: Option<u64>,
    /// Average throughput when measured.
    pub avg_tps: Option<f64>,
    /// Cache hit percentage when measured.
    pub cache_hit_pct: Option<f64>,
}

/// Fully projected usage shown by a client.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UsageStats {
    /// API call count.
    pub calls: u64,
    /// Committed compaction count, absent clearing a stale tile.
    pub compressions: Option<u64>,
    /// Input token total.
    pub input: u64,
    /// Output token total.
    pub output: u64,
    /// Combined token total.
    pub total: u64,
    /// Current context occupancy.
    pub context_used: Option<u64>,
    /// Average throughput when measured.
    pub avg_tps: Option<f64>,
    /// Cache hit percentage when measured.
    pub cache_hit_pct: Option<f64>,
}

/// Runtime info fields relevant to usage projection.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RuntimeInfo {
    /// No runtime is bound and the row supplied this usage.
    pub lazy: bool,
    /// Optional usage snapshot.
    pub usage: Option<UsageSnapshot>,
}

/// Whether runtime info contains stored-row usage rather than a full live snapshot.
#[must_use]
pub fn stored_row_usage(info: &RuntimeInfo) -> bool {
    info.lazy
        && info
            .usage
            .as_ref()
            .is_some_and(|usage| usage.calls.is_none())
}

/// Project runtime usage, overlaying only stored-row counts on the same session's readings.
#[must_use]
pub fn runtime_info_usage(info: &RuntimeInfo, own: Option<&UsageStats>) -> Option<UsageStats> {
    let usage = info.usage.as_ref()?;
    let base = if stored_row_usage(info) { own } else { None };
    Some(UsageStats {
        calls: usage.calls.or(base.map(|stats| stats.calls)).unwrap_or(0),
        compressions: usage.compressions,
        input: usage.input.or(base.map(|stats| stats.input)).unwrap_or(0),
        output: usage.output.or(base.map(|stats| stats.output)).unwrap_or(0),
        total: usage.total.or(base.map(|stats| stats.total)).unwrap_or(0),
        context_used: usage
            .context_used
            .or(base.and_then(|stats| stats.context_used)),
        avg_tps: usage.avg_tps.or(base.and_then(|stats| stats.avg_tps)),
        cache_hit_pct: usage
            .cache_hit_pct
            .or(base.and_then(|stats| stats.cache_hit_pct)),
    })
}

/// Dynamically read stored usage values.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredSessionRow {
    /// Stored committed compaction count.
    pub compression_count: CompactionValue,
    /// Stored input token total.
    pub input_tokens: CompactionValue,
    /// Stored output token total.
    pub output_tokens: CompactionValue,
}

impl Default for StoredSessionRow {
    fn default() -> Self {
        Self {
            compression_count: CompactionValue::None,
            input_tokens: CompactionValue::None,
            output_tokens: CompactionValue::None,
        }
    }
}

fn stored_compression_count(value: &CompactionValue) -> Option<u64> {
    match value {
        CompactionValue::Integer(count) if *count >= 0 => u64::try_from(*count).ok(),
        _ => None,
    }
}

fn stored_token_count(value: &CompactionValue) -> u64 {
    match value {
        CompactionValue::Integer(count) if *count > 0 => u64::try_from(*count).unwrap_or(0),
        _ => 0,
    }
}

/// Project a stored row only when its compression count is known.
#[must_use]
pub fn stored_resume_usage(row: Option<&StoredSessionRow>) -> Option<UsageSnapshot> {
    let row = row?;
    let compressions = stored_compression_count(&row.compression_count)?;
    let input = stored_token_count(&row.input_tokens);
    let output = stored_token_count(&row.output_tokens);
    Some(UsageSnapshot {
        calls: None,
        compressions: Some(compressions),
        input: Some(input),
        output: Some(output),
        total: Some(input.saturating_add(output)),
        ..UsageSnapshot::default()
    })
}

/// Stored and mirrored usage retained while a session is unbound.
#[derive(Debug, Default)]
pub struct SessionUsageState {
    /// Whether a live runtime has bound to the session.
    pub agent_bound: bool,
    /// Latest usage read from a resumed row.
    pub stored_usage: Option<UsageSnapshot>,
    /// Current mirrored usage, newer than any stored row.
    pub mirrored_usage: Option<UsageSnapshot>,
}

impl SessionUsageState {
    /// Refresh an unbound record from the exact row read by this reattach.
    pub fn refresh_unbound_usage(&mut self, row: Option<&StoredSessionRow>) {
        if self.agent_bound {
            return;
        }
        let Some(current_row) = row else {
            return;
        };
        self.stored_usage = stored_resume_usage(Some(current_row));
    }

    /// Prefer mirrored usage, then the latest stored-row usage.
    #[must_use]
    pub fn unbound_session_usage(&self) -> Option<UsageSnapshot> {
        self.mirrored_usage
            .clone()
            .or_else(|| self.stored_usage.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AppServerAutoCompaction, CompactionConfig, CompactionEvent, CompactionEventKind,
        CompactionEventLog, CompactionField, CompactionHost, CompactionOutcome,
        CompactionOutcomeKind, CompactionStatusKind, CompactionTurnState, CompactionValue,
        CompressToastKind, CompressorCredential, HostCompressResult, LiveCompactionSettings,
        ManualCompactionEdges, ManualCompressionSummary, ManualEdgeOwner, NativeCompactionMode,
        PromptCacheClockEvent, RouteCredentialHost, RouteIdentity, RouteOffloadDecision,
        RuntimeInfo, SessionUsageState, StoredSessionRow, TurnStateHolder, UsageSnapshot,
        UsageStats, admission_compaction_config, adopt_main_credential,
        apply_live_compaction_settings, assemble_compaction_config, compaction_config_of,
        compaction_outcome_notice, compress_toast_kind, conversation_history_after_compression,
        forward_agent_compacted, late_compress_ack_terminal, live_main_credential,
        manual_compacting_status, manual_compaction_done_status, manual_compress_outcome,
        route_change_offload, runtime_info_usage, set_attempt_latches, stored_resume_usage,
        turn_state_of,
    };

    struct Sequence(u64);

    impl Sequence {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn valid_value(field: CompactionField, variant: u64) -> CompactionValue {
        match field {
            CompactionField::CompressionEnabled
            | CompactionField::CompressionInPlace
            | CompactionField::CompressionCheckpointRequired
            | CompactionField::PersistDisabled
            | CompactionField::MemoryEnabled
            | CompactionField::UserProfileEnabled => {
                CompactionValue::Bool(variant.is_multiple_of(2))
            }
            CompactionField::MaxCompressionAttempts => {
                CompactionValue::Integer(i64::try_from(variant % 10 + 1).unwrap_or(1))
            }
            CompactionField::CompressionIdleCompactAfterSeconds => {
                CompactionValue::Integer(i64::try_from(variant % 86_401).unwrap_or(0))
            }
            CompactionField::ResponsesNativeCompaction => match variant % 3 {
                0 => CompactionValue::Bool(true),
                1 => CompactionValue::Bool(false),
                _ => CompactionValue::text("auto"),
            },
            CompactionField::ResponsesCompactThreshold
            | CompactionField::AuxCompressionContextLengthConfig
            | CompactionField::ConfigContextLength => {
                if variant.is_multiple_of(4) {
                    CompactionValue::None
                } else {
                    CompactionValue::Integer(i64::try_from(variant % 2_000_000 + 1).unwrap_or(1))
                }
            }
            CompactionField::AppServerAutoCompaction => match variant % 3 {
                0 => CompactionValue::text("native"),
                1 => CompactionValue::text("hermes"),
                _ => CompactionValue::text("off"),
            },
            CompactionField::CompressionLockRefreshInterval => {
                if variant.is_multiple_of(4) {
                    CompactionValue::None
                } else {
                    CompactionValue::Number(0.001 + variant as f64)
                }
            }
            CompactionField::CompressionActivityHeartbeatInterval => {
                CompactionValue::Number(0.001 + variant as f64)
            }
            CompactionField::DelegateDepth => {
                CompactionValue::Integer(i64::try_from(variant % 9).unwrap_or(0))
            }
        }
    }

    fn route(provider: &str, base_url: &str, deployment: &str) -> RouteIdentity {
        RouteIdentity {
            provider: provider.to_owned(),
            base_url: base_url.to_owned(),
            deployment: deployment.to_owned(),
        }
    }

    #[test]
    fn config_defaults_and_attempt_budget_match_the_contract() {
        let config = CompactionConfig::default();
        assert!(config.compression_enabled);
        assert!(config.compression_in_place);
        assert!(!config.compression_checkpoint_required);
        assert_eq!(config.max_compression_attempts, 3);
        assert_eq!(config.compression_activity_heartbeat_interval, 60.0);
        assert!(config.admits_attempt(-4));
        assert!(config.admits_attempt(2));
        assert!(!config.admits_attempt(3));
        assert!(!config.idle_compaction_enabled());
        assert!(!config.is_delegate());
    }

    #[test]
    fn typed_config_follows_every_write_and_refuses_only_invalid_fields() {
        let invalid = [
            CompactionValue::Integer(-7),
            CompactionValue::text("nope"),
            CompactionValue::Number(f64::NAN),
            CompactionValue::Unsupported,
        ];
        let mut random = Sequence(36);
        for _case in 0..60 {
            let mut host = CompactionHost::new();
            let mut expected = CompactionConfig::default();
            for step in 0..24 {
                let field_index =
                    usize::try_from(random.next()).unwrap_or(0) % CompactionField::ALL.len();
                let field = CompactionField::ALL[field_index];
                let candidate = if random.next().is_multiple_of(3) {
                    let invalid_index = usize::try_from(random.next()).unwrap_or(0) % invalid.len();
                    invalid[invalid_index].clone()
                } else {
                    valid_value(field, random.next())
                };
                host.set_flag(field, candidate.clone());
                let default_config = CompactionConfig::default();
                if default_config.replacing(field, &candidate).is_ok() {
                    assert!(expected.apply_value(field, &candidate).is_ok());
                } else {
                    expected = CompactionConfig::default();
                    for other_field in CompactionField::ALL {
                        if other_field == field {
                            continue;
                        }
                        if let Some(value) = host.flag(other_field) {
                            let _ = expected.apply_value(other_field, value);
                        }
                    }
                }
                let config = host.compaction_config();
                assert_eq!(config, expected, "write {step} for {field:?}");
                assert_eq!(compaction_config_of(&host), config);
                assert_eq!(admission_compaction_config(&host), config);
                assert_eq!(assemble_compaction_config(&host), config);
            }
        }
    }

    #[test]
    fn a_host_with_all_fields_gets_one_consistent_typed_view() {
        let mut host = CompactionHost::new();
        for field in CompactionField::ALL {
            host.set_flag(field, valid_value(field, 7));
        }
        let config = host.compaction_config();
        assert_eq!(
            config.responses_native_compaction,
            NativeCompactionMode::Disabled
        );
        assert_eq!(
            config.app_server_auto_compaction,
            AppServerAutoCompaction::Hermes
        );
        assert_eq!(config.max_compression_attempts, 8);
        assert_eq!(config.delegate_depth, 7);
        assert_eq!(config, assemble_compaction_config(&host));
    }

    #[test]
    fn live_reload_and_pin_reset_are_visible_on_the_next_read() {
        let mut host = CompactionHost::new();
        host.set_flag(CompactionField::DelegateDepth, CompactionValue::Integer(4));
        host.set_flag(
            CompactionField::ConfigContextLength,
            CompactionValue::Integer(128_000),
        );
        apply_live_compaction_settings(
            &mut host,
            LiveCompactionSettings {
                enabled: Some(CompactionValue::Bool(false)),
                checkpoint_required: Some(CompactionValue::Bool(true)),
                responses_native: Some(CompactionValue::Bool(false)),
                responses_compact_threshold: Some(CompactionValue::Integer(90_000)),
            },
        );
        let config = host.compaction_config();
        assert!(!config.compression_enabled);
        assert!(config.compression_checkpoint_required);
        assert_eq!(
            config.responses_native_compaction,
            NativeCompactionMode::Disabled
        );
        assert_eq!(config.responses_compact_threshold, Some(90_000));
        assert_eq!(config.delegate_depth, 4);
        assert_eq!(config.config_context_length, Some(128_000));

        host.set_flag(CompactionField::ConfigContextLength, CompactionValue::None);
        assert_eq!(host.compaction_config().config_context_length, None);
        host.clear_flag(CompactionField::DelegateDepth);
        assert_eq!(host.compaction_config().delegate_depth, 0);
    }

    #[test]
    fn attempt_latches_drive_the_history_baseline_and_reset_together() {
        let messages = [1, 2, 3];
        for recorded in [false, true] {
            for boundary in [None, Some(false), Some(true)] {
                for legacy in [false, true] {
                    let mut host = CompactionHost::new();
                    set_attempt_latches(&mut host, recorded, boundary, legacy);
                    let expected = if recorded {
                        match boundary {
                            Some(true) => Some(messages.to_vec()),
                            Some(false) => None,
                            None => Some(vec![9]),
                        }
                    } else if legacy {
                        Some(messages.to_vec())
                    } else {
                        None
                    };
                    assert_eq!(
                        conversation_history_after_compression(&host, &messages, Some(vec![9])),
                        expected
                    );
                }
            }
        }

        let mut host = CompactionHost::new();
        set_attempt_latches(&mut host, true, Some(true), true);
        turn_state_of(&mut host).route_offload_checked = Some(super::RouteOffloadCheck {
            clock_sequence: 4,
            current_route: route("p", "u", "d"),
        });
        host.reset_turn_state();
        let state = turn_state_of(&mut host);
        assert!(!state.last_compression_attempt_recorded);
        assert_eq!(state.last_compression_attempt_in_place, None);
        assert!(!state.last_compaction_in_place);
        assert_eq!(state.route_offload_checked, None);
        assert_eq!(
            conversation_history_after_compression(&CompactionHost::new(), &messages, None),
            None
        );
    }

    #[test]
    fn rolling_accessor_creates_once_and_supports_an_older_host_surface() {
        struct OlderHost {
            slot: Option<CompactionTurnState>,
            max_attempts: CompactionValue,
        }

        impl TurnStateHolder for OlderHost {
            fn turn_state_slot(&mut self) -> &mut Option<CompactionTurnState> {
                &mut self.slot
            }
        }

        let mut host = OlderHost {
            slot: None,
            max_attempts: CompactionValue::Integer(5),
        };
        turn_state_of(&mut host).note_overflow_progress();
        turn_state_of(&mut host).note_overflow_progress();
        assert_eq!(turn_state_of(&mut host).overflow_deferral_streak, 2);
        assert_eq!(host.max_attempts, CompactionValue::Integer(5));

        let mut current = CompactionHost::new();
        turn_state_of(&mut current).note_overflow_progress();
        assert_eq!(turn_state_of(&mut current).overflow_deferral_streak, 1);
    }

    #[test]
    fn route_offload_prunes_once_per_clock_event_and_route() {
        let old_route = route("anthropic", "https://api.anthropic.com", "primary");
        let current_route = route("openrouter", "https://openrouter.ai/api/v1", "fallback");
        let mut host = CompactionHost::new();
        let mut prune_calls = 0;
        for sequence in 1..=3 {
            let event = PromptCacheClockEvent {
                sequence,
                route: old_route.clone(),
            };
            for _retry in 0..4 {
                if route_change_offload(&mut host, &event, &current_route)
                    == RouteOffloadDecision::Prune
                {
                    prune_calls += 1;
                }
            }
            assert_eq!(prune_calls, sequence);
            let checked = &turn_state_of(&mut host).route_offload_checked;
            assert!(checked.as_ref().is_some_and(|entry| {
                entry.clock_sequence == sequence && entry.current_route == current_route
            }));
        }
        let same_route_event = PromptCacheClockEvent {
            sequence: 4,
            route: current_route.clone(),
        };
        assert_eq!(
            route_change_offload(&mut host, &same_route_event, &current_route),
            RouteOffloadDecision::UnchangedRoute
        );
        assert_eq!(prune_calls, 3);
    }

    #[test]
    fn same_route_adoption_uses_the_key_the_current_wire_sends() {
        for native in [false, true] {
            let host = RouteCredentialHost {
                api_mode: Some(
                    if native {
                        "anthropic_messages"
                    } else {
                        "chat_completions"
                    }
                    .to_owned(),
                ),
                api_key: Some("main-current".to_owned()),
                anthropic_api_key: Some("native-current".to_owned()),
                provider: Some("anthropic".to_owned()),
                base_url: Some("https://api.anthropic.com/".to_owned()),
            };
            let mut compressor = CompressorCredential {
                api_key: Some("old-copy".to_owned()),
                provider: Some(" Anthropic ".to_owned()),
                base_url: Some("https://api.anthropic.com".to_owned()),
            };
            adopt_main_credential(&mut compressor, &host);
            assert_eq!(
                live_main_credential(&host),
                Some(if native {
                    "native-current"
                } else {
                    "main-current"
                })
            );
            assert_eq!(
                compressor.api_key.as_deref(),
                Some(if native {
                    "native-current"
                } else {
                    "main-current"
                })
            );
        }
    }

    #[test]
    fn partial_or_different_route_hosts_never_adopt_a_credential() {
        let held = Some("unchanged".to_owned());
        for host in [
            RouteCredentialHost::default(),
            RouteCredentialHost {
                api_key: Some("different".to_owned()),
                provider: Some("other".to_owned()),
                base_url: Some("https://openrouter.ai/api/v1".to_owned()),
                ..RouteCredentialHost::default()
            },
            RouteCredentialHost {
                api_key: Some(String::new()),
                anthropic_api_key: Some(String::new()),
                api_mode: Some("anthropic_messages".to_owned()),
                ..RouteCredentialHost::default()
            },
        ] {
            let mut compressor = CompressorCredential {
                api_key: held.clone(),
                provider: Some("anthropic".to_owned()),
                base_url: Some("https://api.anthropic.com".to_owned()),
            };
            adopt_main_credential(&mut compressor, &host);
            assert_eq!(compressor.api_key, held);
        }
    }

    #[test]
    fn each_closing_edge_names_failed_exactly_for_an_error() {
        for kind in [
            CompactionOutcomeKind::Committed,
            CompactionOutcomeKind::Deferred,
            CompactionOutcomeKind::Skipped,
            CompactionOutcomeKind::FailedTransient,
            CompactionOutcomeKind::FailedFatal,
        ] {
            let outcome = CompactionOutcome::new(kind).with_reason("r");
            let status = manual_compaction_done_status(&outcome, 12.0);
            assert_eq!(status.kind, CompactionStatusKind::Compacted);
            assert_eq!(status.outcome, Some(kind.event_kind()));
            assert_eq!(
                kind.is_error(),
                status.outcome == Some(CompactionEventKind::Failed)
            );
            assert!(compaction_outcome_notice(&outcome).contains("(r)"));
        }
        let opening = CompactionEvent::manual(CompactionEventKind::Compacting, 0.0)
            .status_update("working")
            .ok();
        assert!(opening.is_some_and(|status| status.outcome.is_none()));
        assert!(
            CompactionEvent::manual(CompactionEventKind::Compacted, 0.0)
                .status_update("  \n")
                .is_err()
        );
    }

    #[test]
    fn rollback_and_abort_never_close_as_success() {
        let failed = manual_compress_outcome(
            ManualCompressionSummary {
                commit_failed: true,
                aborted: true,
                noop: true,
            },
            Some((100, 20)),
        );
        assert_eq!(failed.kind, CompactionOutcomeKind::FailedTransient);
        let aborted = manual_compress_outcome(
            ManualCompressionSummary {
                aborted: true,
                ..ManualCompressionSummary::default()
            },
            None,
        );
        assert_eq!(aborted.kind, CompactionOutcomeKind::Skipped);
        assert_eq!(aborted.reason, "aborted");
    }

    #[test]
    fn late_host_acknowledgements_retain_their_precise_terminal_outcome() {
        let cases = [
            (
                Some(HostCompressResult {
                    before_tokens: Some(9_000),
                    after_tokens: Some(1_200),
                    ..HostCompressResult::default()
                }),
                "Compressed: ~9,000 → ~1,200 tokens",
                CompactionEventKind::Compacted,
            ),
            (
                Some(HostCompressResult {
                    aborted: true,
                    ..HostCompressResult::default()
                }),
                "Compression skipped (aborted): no messages were removed.",
                CompactionEventKind::Skipped,
            ),
            (
                Some(HostCompressResult {
                    summary: ManualCompressionSummary {
                        noop: true,
                        ..ManualCompressionSummary::default()
                    },
                    ..HostCompressResult::default()
                }),
                "Compression skipped: no messages were removed.",
                CompactionEventKind::Skipped,
            ),
            (None, "Compressed.", CompactionEventKind::Compacted),
        ];
        for (result, text, event) in cases {
            let status = late_compress_ack_terminal(result.as_ref(), false, 0.0);
            assert_eq!(status.text, text);
            assert_eq!(status.outcome, Some(event));
        }
        let control_error = late_compress_ack_terminal(None, true, 0.0);
        assert_eq!(control_error.outcome, Some(CompactionEventKind::Failed));
        assert_eq!(
            control_error.text,
            "⚠ Compression failed. No messages were dropped. Run /compress to retry."
        );
    }

    #[test]
    fn cold_usage_requires_a_known_count_and_carries_token_totals() {
        for count in -5..=50 {
            let row = StoredSessionRow {
                compression_count: CompactionValue::Integer(count),
                input_tokens: CompactionValue::Integer(700),
                output_tokens: CompactionValue::Integer(80),
            };
            let usage = stored_resume_usage(Some(&row));
            if count < 0 {
                assert_eq!(usage, None);
            } else {
                let expected_count = u64::try_from(count).unwrap_or(0);
                assert!(usage.is_some_and(|snapshot| {
                    snapshot.compressions == Some(expected_count)
                        && snapshot.input == Some(700)
                        && snapshot.output == Some(80)
                        && snapshot.total == Some(780)
                        && snapshot.calls.is_none()
                }));
            }
        }
        for unknown in [
            CompactionValue::None,
            CompactionValue::Bool(false),
            CompactionValue::Number(2.0),
            CompactionValue::text("2"),
            CompactionValue::Unsupported,
        ] {
            let row = StoredSessionRow {
                compression_count: unknown,
                ..StoredSessionRow::default()
            };
            assert_eq!(stored_resume_usage(Some(&row)), None);
        }
        assert_eq!(stored_resume_usage(None), None);
    }

    #[test]
    fn reattach_refreshes_stored_usage_and_mirrored_usage_wins() {
        let mut state = SessionUsageState::default();
        assert_eq!(state.unbound_session_usage(), None);
        for count in 1..=2 {
            state.refresh_unbound_usage(Some(&StoredSessionRow {
                compression_count: CompactionValue::Integer(count),
                input_tokens: CompactionValue::Integer(100),
                output_tokens: CompactionValue::Integer(20),
            }));
            assert!(state.unbound_session_usage().is_some_and(|usage| {
                usage.compressions == Some(u64::try_from(count).unwrap_or(0))
                    && usage.total == Some(120)
            }));
        }
        state.mirrored_usage = Some(UsageSnapshot {
            calls: Some(3),
            compressions: Some(7),
            total: Some(5_000),
            context_used: Some(900),
            ..UsageSnapshot::default()
        });
        assert_eq!(state.unbound_session_usage(), state.mirrored_usage);

        state.agent_bound = true;
        state.refresh_unbound_usage(Some(&StoredSessionRow {
            compression_count: CompactionValue::Integer(99),
            ..StoredSessionRow::default()
        }));
        assert!(
            state
                .stored_usage
                .as_ref()
                .is_some_and(|usage| { usage.compressions == Some(2) })
        );
    }

    #[test]
    fn lazy_usage_overlays_only_the_same_sessions_own_readings() {
        let own = UsageStats {
            calls: 3,
            compressions: Some(1),
            input: 30,
            output: 9,
            total: 39,
            context_used: Some(40_000),
            avg_tps: Some(12.0),
            cache_hit_pct: Some(55.0),
        };
        let lazy = RuntimeInfo {
            lazy: true,
            usage: Some(UsageSnapshot {
                compressions: Some(2),
                input: Some(700),
                output: Some(80),
                total: Some(780),
                ..UsageSnapshot::default()
            }),
        };
        let overlaid = runtime_info_usage(&lazy, Some(&own));
        assert_eq!(
            overlaid,
            Some(UsageStats {
                calls: 3,
                compressions: Some(2),
                input: 700,
                output: 80,
                total: 780,
                context_used: Some(40_000),
                avg_tps: Some(12.0),
                cache_hit_pct: Some(55.0),
            })
        );

        let complete_zero = RuntimeInfo {
            lazy: true,
            usage: Some(UsageSnapshot {
                calls: Some(0),
                compressions: Some(0),
                input: Some(0),
                output: Some(0),
                total: Some(0),
                ..UsageSnapshot::default()
            }),
        };
        assert_eq!(
            runtime_info_usage(&complete_zero, Some(&own)),
            Some(UsageStats {
                compressions: Some(0),
                ..UsageStats::default()
            })
        );
        assert_eq!(
            runtime_info_usage(&RuntimeInfo::default(), Some(&own)),
            None
        );
    }

    #[test]
    fn rejected_manual_compaction_closes_once_with_its_typed_failure() {
        for message_count in 4..=9 {
            let owner = ManualEdgeOwner::default();
            let sink = CompactionEventLog::default();
            {
                let edges = ManualCompactionEdges::new(message_count, 1.0, &owner, &sink);
                for _engine_edge in 0..3 {
                    forward_agent_compacted(&owner, "Context compacted", &sink);
                }
                assert!(edges.pinned);
                assert!(owner.is_pinned());
            }
            assert!(!owner.is_pinned());
            let statuses = sink.snapshot();
            let closing: Vec<_> = statuses
                .iter()
                .filter(|status| status.kind == CompactionStatusKind::Compacted)
                .map(|status| status.outcome)
                .collect();
            assert_eq!(closing, vec![Some(CompactionEventKind::Failed)]);
        }
    }

    #[test]
    fn only_pinned_edges_claim_ownership_and_automatic_callbacks_resume() {
        for message_count in 0..=8 {
            let owner = ManualEdgeOwner::default();
            let sink = CompactionEventLog::default();
            {
                let edges = ManualCompactionEdges::new(message_count, 1.0, &owner, &sink);
                assert_eq!(edges.pinned, message_count >= 4);
                assert_eq!(owner.is_pinned(), message_count >= 4);
            }
            assert!(!owner.is_pinned());
            assert_eq!(
                sink.snapshot().len(),
                if message_count >= 4 { 2 } else { 0 }
            );
        }

        let owner = ManualEdgeOwner::default();
        let sink = CompactionEventLog::default();
        forward_agent_compacted(&owner, "Context compacted", &sink);
        let statuses = sink.snapshot();
        assert_eq!(statuses.len(), 1);
        assert_eq!(statuses.first().and_then(|status| status.outcome), None);
    }

    #[test]
    fn closing_outcomes_map_to_toast_severity() {
        assert_eq!(
            compress_toast_kind(Some(CompactionEventKind::Failed)),
            CompressToastKind::Error
        );
        for outcome in [CompactionEventKind::Skipped, CompactionEventKind::Deferred] {
            assert_eq!(compress_toast_kind(Some(outcome)), CompressToastKind::Info);
        }
        for outcome in [None, Some(CompactionEventKind::Compacted)] {
            assert_eq!(compress_toast_kind(outcome), CompressToastKind::Success);
        }
        let opening = manual_compacting_status(4, 0.0);
        assert_eq!(opening.kind, CompactionStatusKind::Compacting);
        assert_eq!(opening.outcome, None);
    }

    #[test]
    fn route_url_normalization_matches_equivalent_case_default_ports_and_queries() {
        use super::normalize_route_base_url;
        assert_eq!(
            normalize_route_base_url(Some("HTTPS://Example.COM:443/v1/")),
            "https://example.com/v1"
        );
        assert_eq!(
            normalize_route_base_url(Some("http://Example.COM:80/v1/")),
            "http://example.com/v1"
        );
        assert_eq!(
            normalize_route_base_url(Some("https://Example.com/v1?x=1#frag")),
            "https://example.com/v1?x=1"
        );
        assert_eq!(
            normalize_route_base_url(Some("https://Example.com/v1/?#frag")),
            "https://example.com/v1/?"
        );
        assert_eq!(
            normalize_route_base_url(Some("https://[2001:DB8::1%25Eth0]:443/v1/")),
            "https://[2001:db8::1%25Eth0]/v1"
        );
        assert_eq!(
            normalize_route_base_url(Some("https://user:Pass@Example.COM:8443/v1/")),
            "https://user:Pass@example.com:8443/v1"
        );
        assert_eq!(
            normalize_route_base_url(Some("https://example.com:badport/v1")),
            "https://example.com:badport/v1"
        );

        let mut compressor = CompressorCredential {
            api_key: Some("old-key".to_owned()),
            provider: Some("anthropic".to_owned()),
            base_url: Some("https://api.anthropic.com/v1".to_owned()),
        };
        let host = RouteCredentialHost {
            api_mode: Some("anthropic_messages".to_owned()),
            api_key: Some("fallback-key".to_owned()),
            anthropic_api_key: Some("rotated-key".to_owned()),
            provider: Some("Anthropic".to_owned()),
            base_url: Some("HTTPS://API.ANTHROPIC.COM:443/v1/".to_owned()),
        };
        adopt_main_credential(&mut compressor, &host);
        assert_eq!(compressor.api_key.as_deref(), Some("rotated-key"));

        let mut offload_host = CompactionHost::default();
        let event = PromptCacheClockEvent {
            sequence: 7,
            route: RouteIdentity {
                provider: "anthropic".to_owned(),
                base_url: "HTTPS://API.ANTHROPIC.COM:443/v1/".to_owned(),
                deployment: "claude-sonnet".to_owned(),
            },
        };
        let equivalent = RouteIdentity {
            provider: "anthropic".to_owned(),
            base_url: "https://api.anthropic.com/v1".to_owned(),
            deployment: "claude-sonnet".to_owned(),
        };
        assert_eq!(
            route_change_offload(&mut offload_host, &event, &equivalent),
            RouteOffloadDecision::UnchangedRoute
        );
    }

    #[test]
    fn fatal_advice_and_trimmed_callbacks_match_contract() {
        let auth_fail = CompactionOutcome::new(CompactionOutcomeKind::FailedFatal)
            .with_reason("summary_auth_failure");
        assert!(
            compaction_outcome_notice(&auth_fail)
                .contains("Check the summary model's credentials, permissions and quota")
        );
        let empty_fail = CompactionOutcome::new(CompactionOutcomeKind::FailedFatal)
            .with_reason("empty_transcript");
        assert!(
            compaction_outcome_notice(&empty_fail)
                .contains("You can continue this conversation unchanged.")
        );
        let owner = ManualEdgeOwner::default();
        let sink = CompactionEventLog::default();
        forward_agent_compacted(&owner, "  Context compacted  \n", &sink);
        assert_eq!(
            sink.snapshot().first().map(|status| status.text.as_str()),
            Some("Context compacted")
        );
    }
}
