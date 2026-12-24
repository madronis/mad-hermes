//! Plugin SDK event delivery, fail-closed policy gating, model-request byte projection,
//! per-session callback gating, and withheld-output finality.
//!
//! The plugin host cannot represent every value a live Hermes turn can produce. When an
//! event cannot be built or rebuilt, the failure must never silently bypass a plugin that
//! could have blocked or rewritten the guarded action. [`SdkEventDelivery`] therefore
//! separates [`HookAuthority::Policy`] hooks, which refuse the action or withhold the
//! output, from [`HookAuthority::Observer`] hooks, which are skipped with one
//! deduplicated warning.
//!
//! Model requests may contain raw Bedrock Converse bytes or integer `logit_bias` token
//! IDs. They are shown to plugins as base64 strings and decimal string keys, and are
//! restored only after the whole replacement has passed bounded validation. A replacement
//! that does not decode is refused rather than dropped.
//!
//! Callback gates are keyed by `(session_id, call_id)`, so identical call IDs in
//! different sessions do not interfere. A call missing either identifier receives a
//! unique monotonic anonymous key. Gates are bounded and released by RAII.
//!
//! Terminal output, tool results, and replies can be withheld when their policy
//! transforms cannot inspect them. Withholding is final: later transforms are never
//! invoked and cannot replace the notice. Replies held for streaming keep their own hold
//! rules instead of being routed through the withheld-notice gate.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use hermes_core::HermesError;
use serde_json::{Map, Number, Value};

/// Maximum number of values one projected event or middleware replacement may hold.
pub const MAX_PROJECTED_VALUES: usize = 1_000_000;

/// Maximum nesting depth one projected event field may hold.
///
/// A value at exactly this depth is accepted. A value one level deeper is refused.
pub const MAX_PROJECTED_DEPTH: usize = 64;

/// Maximum number of simultaneously active callback gates.
pub const MAX_ACTIVE_CALLBACK_GATES: usize = 1024;

/// Maximum byte length of one callback-gate session or call identifier.
pub const MAX_CALLBACK_GATE_ID_BYTES: usize = 256;

/// Maximum decoded byte length of one projected model request blob (16 MiB).
pub const MAX_DECODED_MODEL_BLOB_BYTES: usize = 16 * 1024 * 1024;

/// Maximum decoded byte length of every model request blob in one request (64 MiB).
pub const MAX_DECODED_MODEL_BYTES: usize = 64 * 1024 * 1024;

/// Back-off applied after a plugin exceeds its callback execution timeout (60 seconds).
pub const PLUGIN_TIMEOUT_BACKOFF: Duration = Duration::from_secs(60);

/// Default callback execution timeout used by [`PluginBackoffTracker`].
pub const DEFAULT_PLUGIN_CALLBACK_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum number of distinct delivery warnings retained for deduplication.
const MAX_DEDUPLICATED_DELIVERY_WARNINGS: usize = 1024;

/// Maximum characters of untrusted plugin or error text reflected into a notice.
const MAX_NOTICE_REASON_CHARS: usize = 512;

/// Maximum characters of a plugin identifier reflected into a notice.
const MAX_NOTICE_PLUGIN_CHARS: usize = 64;

/// Absolute field path of Bedrock Converse image bytes in the plugin view.
const IMAGE_BYTES_FIELD: &str = "image.source.bytes";

/// Absolute field path of Bedrock Converse redacted reasoning bytes in the plugin view.
const REDACTED_BYTES_FIELD: &str = "reasoningContent.redactedContent";

/// Structured failure returned by projection, replacement, gate, and delivery operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeliveryError {
    /// A value sits below [`ProjectionLimits::max_depth`].
    TooDeep {
        /// Observed depth of the offending value.
        depth: usize,
        /// Configured maximum depth.
        limit: usize,
    },
    /// An event or replacement holds more values than its configured limit.
    TooManyValues {
        /// Number of values observed before the refusal.
        observed: usize,
        /// Configured maximum number of values.
        limit: usize,
    },
    /// A floating-point value is NaN or an infinity and cannot be represented as JSON.
    NonFiniteNumber,
    /// Raw bytes appeared outside a known model request blob path.
    RawBytesUnsupported,
    /// The plugin host cannot reconstruct a projected event within its limits.
    HostCannotRebuild {
        /// Stable reason for the host-side refusal.
        reason: String,
    },
    /// The host could not deliver an event before its delivery deadline.
    EventDeliveryTimedOut {
        /// Stable reason for the delivery timeout.
        reason: String,
    },
    /// A middleware replacement is not an object of the declared schema.
    InvalidMiddlewareReplacement {
        /// Stable reason for the schema refusal.
        reason: String,
    },
    /// A model request byte field is not a valid standard base64 string.
    InvalidBase64 {
        /// Absolute field path of the offending value.
        field: &'static str,
    },
    /// A decoded model request blob exceeds its bounded size.
    ModelBlobTooLarge {
        /// Total decoded bytes observed, or the pre-decode bound when it was exceeded.
        bytes: usize,
        /// Configured limit for the blob or request.
        limit: usize,
    },
    /// A `logit_bias` key is not a canonical non-negative decimal token ID.
    InvalidLogitBiasKey {
        /// Bounded key text that failed validation.
        key: String,
    },
    /// A `logit_bias` value is not a finite JSON number.
    InvalidLogitBiasValue,
    /// A model request body or replacement is structurally unusable.
    InvalidModelRequest {
        /// Stable reason for the model-request refusal.
        reason: String,
    },
    /// A callback gate for the same `(session_id, call_id)` is already active.
    CallbackGateAlreadyActive,
    /// The active callback gate set has reached its configured cap.
    CallbackGateCapacity {
        /// Configured maximum number of active gates.
        limit: usize,
    },
    /// A callback gate identifier exceeds [`MAX_CALLBACK_GATE_ID_BYTES`].
    CallbackGateIdTooLong,
    /// The anonymous callback gate nonce space is exhausted.
    CallbackGateNonceExhausted,
    /// The callback gate lock was poisoned by a panicking thread.
    CallbackGatePoisoned,
}

impl fmt::Display for DeliveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooDeep { depth, limit } => {
                write!(
                    f,
                    "value depth {depth} exceeds the projection limit {limit}"
                )
            }
            Self::TooManyValues { observed, limit } => write!(
                f,
                "event holds at least {observed} values, above the projection limit {limit}"
            ),
            Self::NonFiniteNumber => f.write_str("value is not finite JSON data"),
            Self::RawBytesUnsupported => {
                f.write_str("raw bytes are not representable outside a model request byte field")
            }
            Self::HostCannotRebuild { reason } => {
                write!(f, "the plugin host cannot rebuild the event: {reason}")
            }
            Self::EventDeliveryTimedOut { reason } => {
                write!(f, "the host could not deliver the event in time: {reason}")
            }
            Self::InvalidMiddlewareReplacement { reason } => {
                write!(f, "the middleware replacement is not usable: {reason}")
            }
            Self::InvalidBase64 { field } => {
                write!(f, "{field} must be a valid standard base64 string")
            }
            Self::ModelBlobTooLarge { bytes, limit } => write!(
                f,
                "model request blob holds {bytes} decoded bytes, above the limit {limit}"
            ),
            Self::InvalidLogitBiasKey { key } => write!(
                f,
                "logit_bias key '{key}' is not a canonical non-negative decimal token ID"
            ),
            Self::InvalidLogitBiasValue => {
                f.write_str("logit_bias values must be finite JSON numbers")
            }
            Self::InvalidModelRequest { reason } => {
                write!(f, "the model request is not usable: {reason}")
            }
            Self::CallbackGateAlreadyActive => {
                f.write_str("a callback gate for this session and call is already active")
            }
            Self::CallbackGateCapacity { limit } => {
                write!(f, "the active callback gate limit {limit} has been reached")
            }
            Self::CallbackGateIdTooLong => write!(
                f,
                "callback gate identifiers must not exceed {MAX_CALLBACK_GATE_ID_BYTES} bytes"
            ),
            Self::CallbackGateNonceExhausted => {
                f.write_str("the anonymous callback gate nonce space is exhausted")
            }
            Self::CallbackGatePoisoned => f.write_str("the callback gate lock is poisoned"),
        }
    }
}

impl std::error::Error for DeliveryError {}

impl From<DeliveryError> for HermesError {
    fn from(error: DeliveryError) -> Self {
        Self::Security(error.to_string())
    }
}

impl DeliveryError {
    /// Stable category used to deduplicate repeated delivery warnings.
    fn warning_category(&self) -> &'static str {
        match self {
            Self::TooDeep { .. } => "too-deep",
            Self::TooManyValues { .. } => "too-many-values",
            Self::NonFiniteNumber => "non-finite",
            Self::RawBytesUnsupported => "raw-bytes",
            Self::HostCannotRebuild { .. } => "host-cannot-rebuild",
            Self::EventDeliveryTimedOut { .. } => "delivery-timeout",
            Self::InvalidMiddlewareReplacement { .. } => "invalid-replacement",
            Self::InvalidBase64 { .. } => "invalid-base64",
            Self::ModelBlobTooLarge { .. } => "blob-too-large",
            Self::InvalidLogitBiasKey { .. } => "invalid-logit-key",
            Self::InvalidLogitBiasValue => "invalid-logit-value",
            Self::InvalidModelRequest { .. } => "invalid-model-request",
            Self::CallbackGateAlreadyActive => "gate-active",
            Self::CallbackGateCapacity { .. } => "gate-capacity",
            Self::CallbackGateIdTooLong => "gate-id-too-long",
            Self::CallbackGateNonceExhausted => "gate-nonce-exhausted",
            Self::CallbackGatePoisoned => "gate-poisoned",
        }
    }
}

/// Result type for plugin SDK delivery operations.
pub type DeliveryResult<T> = Result<T, DeliveryError>;

/// A bounded, JSON-shaped value that can also carry raw model request bytes.
///
/// Ordinary event projection never accepts [`SdkValue::Bytes`]. The model request path
/// converts bytes at its documented Bedrock Converse field paths into base64 before
/// asking for a JSON projection. [`SdkValue::Float`] exists so non-finite candidates
/// can be represented and refused explicitly instead of being silently lost.
#[derive(Clone, PartialEq)]
pub enum SdkValue {
    /// JSON null.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON signed integer.
    Integer(i64),
    /// JSON unsigned integer.
    Unsigned(u64),
    /// JSON floating-point number; must be finite to project.
    Float(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<SdkValue>),
    /// JSON object with deterministic key order.
    Object(BTreeMap<String, SdkValue>),
    /// Raw bytes that only the model request byte paths may translate to base64.
    Bytes(Vec<u8>),
}

impl fmt::Debug for SdkValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => f.write_str("Null"),
            Self::Bool(value) => f.debug_tuple("Bool").field(value).finish(),
            Self::Integer(value) => f.debug_tuple("Integer").field(value).finish(),
            Self::Unsigned(value) => f.debug_tuple("Unsigned").field(value).finish(),
            Self::Float(value) => f.debug_tuple("Float").field(value).finish(),
            Self::String(value) => f.debug_tuple("String").field(value).finish(),
            Self::Array(value) => f.debug_tuple("Array").field(value).finish(),
            Self::Object(value) => f.debug_tuple("Object").field(value).finish(),
            Self::Bytes(value) => write!(f, "Bytes(<{} bytes>)", value.len()),
        }
    }
}

impl SdkValue {
    /// Convert a JSON value into the SDK value tree.
    ///
    /// `serde_json` cannot represent a non-finite number, so that unreachable fallback
    /// becomes NaN and is refused by projection rather than being silently changed.
    pub fn from_json(value: &Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(value) => Self::Bool(*value),
            Value::Number(value) => {
                if let Some(value) = value.as_i64() {
                    Self::Integer(value)
                } else if let Some(value) = value.as_u64() {
                    Self::Unsigned(value)
                } else if let Some(value) = value.as_f64() {
                    Self::Float(value)
                } else {
                    Self::Float(f64::NAN)
                }
            }
            Value::String(value) => Self::String(value.clone()),
            Value::Array(values) => {
                Self::Array(values.iter().map(Self::from_json).collect::<Vec<_>>())
            }
            Value::Object(values) => Self::Object(
                values
                    .iter()
                    .map(|(key, value)| (key.clone(), Self::from_json(value)))
                    .collect::<BTreeMap<_, _>>(),
            ),
        }
    }

    /// Convert this value into JSON, refusing raw bytes and non-finite numbers.
    ///
    /// The conversion applies [`MAX_PROJECTED_DEPTH`] so a hand-built value cannot make
    /// this convenience path recurse without bound.
    pub fn to_json_value(&self) -> DeliveryResult<Value> {
        self.to_json_value_at(0)
    }

    fn to_json_value_at(&self, depth: usize) -> DeliveryResult<Value> {
        if depth > MAX_PROJECTED_DEPTH {
            return Err(DeliveryError::TooDeep {
                depth,
                limit: MAX_PROJECTED_DEPTH,
            });
        }
        match self {
            Self::Null => Ok(Value::Null),
            Self::Bool(value) => Ok(Value::Bool(*value)),
            Self::Integer(value) => Ok(Value::Number(Number::from(*value))),
            Self::Unsigned(value) => Ok(Value::Number(Number::from(*value))),
            Self::Float(value) => Number::from_f64(*value)
                .map(Value::Number)
                .ok_or(DeliveryError::NonFiniteNumber),
            Self::String(value) => Ok(Value::String(value.clone())),
            Self::Array(values) => values
                .iter()
                .map(|value| value.to_json_value_at(depth.saturating_add(1)))
                .collect::<DeliveryResult<Vec<_>>>()
                .map(Value::Array),
            Self::Object(values) => {
                let mut object = Map::new();
                for (key, value) in values {
                    object.insert(
                        key.clone(),
                        value.to_json_value_at(depth.saturating_add(1))?,
                    );
                }
                Ok(Value::Object(object))
            }
            Self::Bytes(_) => Err(DeliveryError::RawBytesUnsupported),
        }
    }

    /// Borrow the object map, when this value is an object.
    pub fn as_object(&self) -> Option<&BTreeMap<String, SdkValue>> {
        match self {
            Self::Object(value) => Some(value),
            _ => None,
        }
    }

    /// Borrow the array, when this value is an array.
    pub fn as_array(&self) -> Option<&[SdkValue]> {
        match self {
            Self::Array(value) => Some(value),
            _ => None,
        }
    }

    /// Borrow the string, when this value is a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    /// Borrow the raw bytes, when this value holds bytes.
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(value) => Some(value),
            _ => None,
        }
    }

    /// Look up an object member.
    pub fn get(&self, key: &str) -> Option<&SdkValue> {
        self.as_object().and_then(|object| object.get(key))
    }

    /// Look up an array element by zero-based index.
    pub fn get_index(&self, index: usize) -> Option<&SdkValue> {
        self.as_array().and_then(|array| array.get(index))
    }

    /// Mutably look up an object member.
    pub fn get_mut(&mut self, key: &str) -> Option<&mut SdkValue> {
        match self {
            Self::Object(object) => object.get_mut(key),
            _ => None,
        }
    }
}

impl From<&Value> for SdkValue {
    fn from(value: &Value) -> Self {
        Self::from_json(value)
    }
}

impl From<Value> for SdkValue {
    fn from(value: Value) -> Self {
        Self::from_json(&value)
    }
}

impl From<&SdkValue> for SdkValue {
    fn from(value: &SdkValue) -> Self {
        SdkValue::clone(value)
    }
}

impl From<String> for SdkValue {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}

impl From<&str> for SdkValue {
    fn from(value: &str) -> Self {
        Self::String(value.to_owned())
    }
}

impl From<bool> for SdkValue {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<i64> for SdkValue {
    fn from(value: i64) -> Self {
        Self::Integer(value)
    }
}

impl From<u64> for SdkValue {
    fn from(value: u64) -> Self {
        Self::Unsigned(value)
    }
}

impl From<f64> for SdkValue {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

impl From<Vec<SdkValue>> for SdkValue {
    fn from(value: Vec<SdkValue>) -> Self {
        Self::Array(value)
    }
}

impl From<BTreeMap<String, SdkValue>> for SdkValue {
    fn from(value: BTreeMap<String, SdkValue>) -> Self {
        Self::Object(value)
    }
}

/// Limits applied while building a plugin event or middleware replacement.
///
/// Values above [`MAX_PROJECTED_VALUES`] or [`MAX_PROJECTED_DEPTH`] are clamped to the
/// module ceilings before projection, so a caller cannot disable the hard bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProjectionLimits {
    /// Maximum number of values in the tree, including the root.
    pub max_values: usize,
    /// Maximum nesting depth; a value exactly at this depth is accepted.
    pub max_depth: usize,
}

impl ProjectionLimits {
    /// Construct projection limits from explicit values.
    pub const fn new(max_values: usize, max_depth: usize) -> Self {
        Self {
            max_values,
            max_depth,
        }
    }
}

impl Default for ProjectionLimits {
    fn default() -> Self {
        Self {
            max_values: MAX_PROJECTED_VALUES,
            max_depth: MAX_PROJECTED_DEPTH,
        }
    }
}

/// Limits the plugin host wire must satisfy to rebuild a projected event.
///
/// Values above [`MAX_PROJECTED_VALUES`] or [`MAX_PROJECTED_DEPTH`] are clamped to the
/// module ceilings before reconstruction, so a caller cannot disable the hard bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PluginHostLimits {
    /// Maximum number of values the host wire can reconstruct.
    pub max_values: usize,
    /// Maximum reconstruction depth; a value exactly at this depth is accepted.
    pub max_depth: usize,
}

impl PluginHostLimits {
    /// Construct host limits from explicit values.
    pub const fn new(max_values: usize, max_depth: usize) -> Self {
        Self {
            max_values,
            max_depth,
        }
    }
}

impl Default for PluginHostLimits {
    fn default() -> Self {
        Self {
            max_values: MAX_PROJECTED_VALUES,
            max_depth: MAX_PROJECTED_DEPTH,
        }
    }
}

/// Counts observed while projecting a value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProjectionStats {
    /// Number of values in the tree, including the root.
    pub values: usize,
    /// Maximum observed nesting depth.
    pub depth: usize,
}

/// A projected JSON event together with its measured shape.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedEvent {
    /// JSON-safe event value.
    pub value: Value,
    /// Measured value count and depth.
    pub stats: ProjectionStats,
}

struct ProjectionBudget {
    values: usize,
    max_values: usize,
    max_depth: usize,
    observed_depth: usize,
}

impl ProjectionBudget {
    fn new(limits: ProjectionLimits) -> Self {
        Self {
            values: 0,
            max_values: limits.max_values.min(MAX_PROJECTED_VALUES),
            max_depth: limits.max_depth.min(MAX_PROJECTED_DEPTH),
            observed_depth: 0,
        }
    }

    fn charge(&mut self, depth: usize) -> DeliveryResult<()> {
        if depth > self.max_depth {
            return Err(DeliveryError::TooDeep {
                depth,
                limit: self.max_depth,
            });
        }
        self.values = self.values.saturating_add(1);
        self.observed_depth = self.observed_depth.max(depth);
        if self.values > self.max_values {
            return Err(DeliveryError::TooManyValues {
                observed: self.values,
                limit: self.max_values,
            });
        }
        Ok(())
    }

    fn project(&mut self, value: &SdkValue, depth: usize) -> DeliveryResult<Value> {
        self.charge(depth)?;
        match value {
            SdkValue::Null => Ok(Value::Null),
            SdkValue::Bool(value) => Ok(Value::Bool(*value)),
            SdkValue::Integer(value) => Ok(Value::Number(Number::from(*value))),
            SdkValue::Unsigned(value) => Ok(Value::Number(Number::from(*value))),
            SdkValue::Float(value) => Number::from_f64(*value)
                .map(Value::Number)
                .ok_or(DeliveryError::NonFiniteNumber),
            SdkValue::String(value) => Ok(Value::String(value.clone())),
            SdkValue::Array(values) => {
                let mut projected = Vec::with_capacity(values.len());
                for item in values {
                    projected.push(self.project(item, depth.saturating_add(1))?);
                }
                Ok(Value::Array(projected))
            }
            SdkValue::Object(values) => {
                let mut projected = Map::new();
                for (key, item) in values {
                    projected.insert(key.clone(), self.project(item, depth.saturating_add(1))?);
                }
                Ok(Value::Object(projected))
            }
            SdkValue::Bytes(_) => Err(DeliveryError::RawBytesUnsupported),
        }
    }

    const fn stats(&self) -> ProjectionStats {
        ProjectionStats {
            values: self.values,
            depth: self.observed_depth,
        }
    }
}

/// Project a plugin event into finite JSON under the supplied limits.
///
/// Raw bytes and non-finite numbers are refused. The root is at depth zero; every array
/// element or object member adds one. A value at exactly [`ProjectionLimits::max_depth`]
/// is accepted and a value at [`ProjectionLimits::max_depth`] plus one is refused.
pub fn project_sdk_event<T: Into<SdkValue>>(
    event: T,
    limits: ProjectionLimits,
) -> DeliveryResult<Value> {
    project_sdk_event_with_stats(event, limits).map(|projected| projected.value)
}

/// Project a plugin event and return its measured value count and depth.
pub fn project_sdk_event_with_stats<T: Into<SdkValue>>(
    event: T,
    limits: ProjectionLimits,
) -> DeliveryResult<ProjectedEvent> {
    let event: SdkValue = event.into();
    let mut budget = ProjectionBudget::new(limits);
    let value = budget.project(&event, 0)?;
    Ok(ProjectedEvent {
        value,
        stats: budget.stats(),
    })
}

struct HostBudget {
    values: usize,
    max_values: usize,
    max_depth: usize,
    observed_depth: usize,
}

impl HostBudget {
    fn new(limits: PluginHostLimits) -> Self {
        Self {
            values: 0,
            max_values: limits.max_values.min(MAX_PROJECTED_VALUES),
            max_depth: limits.max_depth.min(MAX_PROJECTED_DEPTH),
            observed_depth: 0,
        }
    }

    fn inspect(&mut self, value: &Value, depth: usize) -> DeliveryResult<()> {
        if depth > self.max_depth {
            return Err(DeliveryError::HostCannotRebuild {
                reason: format!(
                    "value depth {depth} exceeds the host limit {}",
                    self.max_depth
                ),
            });
        }
        self.values = self.values.saturating_add(1);
        self.observed_depth = self.observed_depth.max(depth);
        if self.values > self.max_values {
            return Err(DeliveryError::HostCannotRebuild {
                reason: format!(
                    "event holds at least {} values, above the host limit {}",
                    self.values, self.max_values
                ),
            });
        }
        match value {
            Value::Number(number) => match number.as_f64() {
                Some(number) if number.is_finite() => Ok(()),
                _ => Err(DeliveryError::HostCannotRebuild {
                    reason: "event contains a number the host cannot reconstruct".to_owned(),
                }),
            },
            Value::Array(values) => {
                for item in values {
                    self.inspect(item, depth.saturating_add(1))?;
                }
                Ok(())
            }
            Value::Object(values) => {
                for item in values.values() {
                    self.inspect(item, depth.saturating_add(1))?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    const fn stats(&self) -> ProjectionStats {
        ProjectionStats {
            values: self.values,
            depth: self.observed_depth,
        }
    }
}

/// Check that the plugin host can rebuild an already projected event.
///
/// This refuses shapes that exceeded the host's own wire depth or value budget even when
/// the event satisfied [`ProjectionLimits`]. Policy delivery converts such a failure into
/// a guarded-action refusal instead of skipping the plugin.
pub fn validate_host_rebuild(
    event: &Value,
    limits: PluginHostLimits,
) -> DeliveryResult<ProjectionStats> {
    let mut budget = HostBudget::new(limits);
    budget.inspect(event, 0)?;
    Ok(budget.stats())
}

/// Authority a hook holds over the guarded action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HookAuthority {
    /// The hook may block or rewrite the action; it must never be skipped silently.
    Policy,
    /// The hook observes or gates a path and may be skipped with one warning.
    Observer,
}

/// SDK hook families whose failure semantics differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HookKind {
    /// A model request policy hook that may block the request.
    BlockRequest,
    /// A turn-start policy hook that may block the turn.
    BlockTurn,
    /// A tool-argument sanitizer that may rewrite arguments.
    SanitizeArguments,
    /// A tool-argument editor that may rewrite arguments.
    EditArguments,
    /// A tool-result scrubber that may rewrite or withhold the result.
    ScrubToolResult,
    /// A terminal-output transform that may rewrite or withhold the output.
    TransformTerminalOutput,
    /// A reply transform that may rewrite or withhold the reply.
    TransformReply,
    /// A gateway dispatch observer, invoked before admission.
    GatewayBeforeDispatch,
    /// A gateway admission observer, invoked after admission.
    GatewayAdmitted,
    /// A tool-call observer that must not block the call.
    ObserveToolCall,
    /// A model-request lifecycle observer.
    ModelRequestStarted,
}

impl HookKind {
    /// Authority this hook exercises over the guarded action.
    pub const fn authority(self) -> HookAuthority {
        match self {
            Self::BlockRequest
            | Self::BlockTurn
            | Self::SanitizeArguments
            | Self::EditArguments
            | Self::ScrubToolResult
            | Self::TransformTerminalOutput
            | Self::TransformReply => HookAuthority::Policy,
            Self::GatewayBeforeDispatch
            | Self::GatewayAdmitted
            | Self::ObserveToolCall
            | Self::ModelRequestStarted => HookAuthority::Observer,
        }
    }

    /// Output surface withheld when this hook cannot inspect its event.
    pub const fn withheld_surface(self) -> Option<OutputSurface> {
        match self {
            Self::ScrubToolResult => Some(OutputSurface::ToolResult),
            Self::TransformTerminalOutput => Some(OutputSurface::TerminalOutput),
            Self::TransformReply => Some(OutputSurface::Reply),
            _ => None,
        }
    }

    /// Stable short hook label used in diagnostics and warning deduplication.
    pub const fn label(self) -> &'static str {
        match self {
            Self::BlockRequest => "block_request",
            Self::BlockTurn => "block_turn",
            Self::SanitizeArguments => "sanitize_arguments",
            Self::EditArguments => "edit_arguments",
            Self::ScrubToolResult => "scrub_tool_result",
            Self::TransformTerminalOutput => "transform_terminal_output",
            Self::TransformReply => "transform_reply",
            Self::GatewayBeforeDispatch => "gateway_before_dispatch",
            Self::GatewayAdmitted => "gateway_admitted",
            Self::ObserveToolCall => "observe_tool_call",
            Self::ModelRequestStarted => "model_request_started",
        }
    }
}

fn sanitize_identifier(raw: &str) -> String {
    raw.chars()
        .take(MAX_NOTICE_PLUGIN_CHARS)
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.' | ':') {
                character
            } else {
                '_'
            }
        })
        .collect()
}

fn sanitize_reason(raw: &str) -> String {
    raw.chars()
        .take(MAX_NOTICE_REASON_CHARS.saturating_mul(4))
        .filter(|character| !character.is_control())
        .take(MAX_NOTICE_REASON_CHARS)
        .collect()
}

fn plugin_phrase(plugin_id: Option<&str>) -> String {
    match plugin_id.map(str::trim).filter(|value| !value.is_empty()) {
        Some(plugin_id) => format!("plugin '{}'", sanitize_identifier(plugin_id)),
        None => "a plugin".to_owned(),
    }
}

/// User-visible surface whose output may be withheld.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum OutputSurface {
    /// A tool result returned to the model.
    ToolResult,
    /// Terminal or command output returned to the caller.
    TerminalOutput,
    /// A model reply returned to the user.
    Reply,
}

impl OutputSurface {
    const fn withheld_subject(self) -> &'static str {
        match self {
            Self::ToolResult => "The tool ran, but its result",
            Self::TerminalOutput => "The output of this command",
            Self::Reply => "This reply",
        }
    }
}

/// Final notice that replaces an output a policy hook could not inspect.
///
/// Installing the notice drops the original output. The notice is immutable and
/// [`OutputWithholdPipeline`] never invokes a later transform on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WithheldNotice {
    surface: OutputSurface,
    plugin_id: Option<String>,
    reason: String,
    message: String,
}

impl WithheldNotice {
    /// Build a final withheld notice for one output surface.
    pub fn new(surface: OutputSurface, plugin_id: Option<&str>, reason: &str) -> Self {
        let plugin_id = plugin_id
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(sanitize_identifier);
        let reason = sanitize_reason(reason);
        let message = format!(
            "{} was withheld because {} could not inspect it: {reason}",
            surface.withheld_subject(),
            plugin_phrase(plugin_id.as_deref())
        );
        Self {
            surface,
            plugin_id,
            reason,
            message,
        }
    }

    /// Output surface that was withheld.
    pub fn surface(&self) -> OutputSurface {
        self.surface
    }

    /// Sanitized identifier of the policy plugin, when one was known.
    pub fn plugin_id(&self) -> Option<&str> {
        self.plugin_id.as_deref()
    }

    /// Bounded, control-free reason for the refusal.
    pub fn reason(&self) -> &str {
        &self.reason
    }

    /// Complete user-visible notice.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for WithheldNotice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

/// Current output disposition after a withdrawal or held-stream decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputDisposition {
    /// Output is available and may be delivered.
    Deliver(String),
    /// Output was replaced by a final withheld notice.
    Withheld(WithheldNotice),
    /// A streaming reply is held by its own `hold_stream` rule.
    HeldForStream(String),
}

impl OutputDisposition {
    /// Whether this disposition is a final withheld notice.
    pub fn is_withheld(&self) -> bool {
        matches!(self, Self::Withheld(_))
    }

    /// Borrow the final withheld notice, when present.
    pub fn withheld_notice(&self) -> Option<&WithheldNotice> {
        match self {
            Self::Withheld(notice) => Some(notice),
            Self::Deliver(_) | Self::HeldForStream(_) => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum OutputState {
    Active(String),
    Withheld(WithheldNotice),
}

/// Stateful pipeline that makes withheld output final.
///
/// A withheld pipeline never invokes a later transform and never replaces its notice.
/// A reply explicitly marked `hold_stream` keeps its streaming hold rule until
/// [`OutputWithholdPipeline::release_stream`]. A policy failure during the hold is
/// latched and installed on release instead of exposing uninspected output.
#[derive(Debug, Clone)]
pub struct OutputWithholdPipeline {
    surface: OutputSurface,
    hold_stream: bool,
    stream_released: bool,
    pending_withhold: Option<WithheldNotice>,
    state: OutputState,
    transforms: usize,
}

impl OutputWithholdPipeline {
    /// Start a pipeline for one output surface and its original text.
    pub fn new(surface: OutputSurface, text: impl Into<String>) -> Self {
        Self {
            surface,
            hold_stream: false,
            stream_released: false,
            pending_withhold: None,
            state: OutputState::Active(text.into()),
            transforms: 0,
        }
    }

    /// Mark this reply as explicitly held for streaming.
    pub fn with_hold_stream(mut self, hold_stream: bool) -> Self {
        self.hold_stream = hold_stream;
        self
    }

    /// Output surface governed by this pipeline.
    pub const fn surface(&self) -> OutputSurface {
        self.surface
    }

    /// Whether this pipeline was explicitly marked `hold_stream`.
    pub fn hold_stream(&self) -> bool {
        self.hold_stream
    }

    /// Whether the streaming hold is still active.
    pub fn is_holding_stream(&self) -> bool {
        self.hold_stream && !self.stream_released
    }

    /// Release a streaming hold so its held transforms may run, or install a
    /// policy failure latched while the hold was active.
    pub fn release_stream(&mut self) {
        self.stream_released = true;
        if let Some(notice) = self.pending_withhold.take() {
            self.state = OutputState::Withheld(notice);
        }
    }

    /// Number of transforms invoked by this pipeline.
    pub fn transform_count(&self) -> usize {
        self.transforms
    }

    /// Whether a final withheld notice is installed.
    pub fn is_withheld(&self) -> bool {
        matches!(&self.state, OutputState::Withheld(_))
    }

    /// Borrow the final withheld notice, when installed.
    pub fn withheld_notice(&self) -> Option<&WithheldNotice> {
        match &self.state {
            OutputState::Withheld(notice) => Some(notice),
            OutputState::Active(_) => None,
        }
    }

    /// Current output disposition without changing state.
    pub fn current(&self) -> OutputDisposition {
        match &self.state {
            OutputState::Withheld(notice) => {
                OutputDisposition::Withheld(WithheldNotice::clone(notice))
            }
            OutputState::Active(text) if self.is_holding_stream() => {
                OutputDisposition::HeldForStream(String::clone(text))
            }
            OutputState::Active(text) => OutputDisposition::Deliver(String::clone(text)),
        }
    }

    /// Withhold the output because a policy hook could not inspect it.
    ///
    /// The first notice is final. A later request cannot replace it. An unreleased
    /// reply marked `hold_stream` keeps its streaming rule and latches the notice,
    /// which release installs before any transform or delivery can occur.
    pub fn withhold(&mut self, plugin_id: Option<&str>, reason: &str) -> OutputDisposition {
        if let OutputState::Withheld(notice) = &self.state {
            return OutputDisposition::Withheld(WithheldNotice::clone(notice));
        }
        if self.surface == OutputSurface::Reply && self.is_holding_stream() {
            if self.pending_withhold.is_none() {
                self.pending_withhold = Some(WithheldNotice::new(self.surface, plugin_id, reason));
            }
            return self.current();
        }
        let notice = WithheldNotice::new(self.surface, plugin_id, reason);
        self.state = OutputState::Withheld(notice.clone());
        OutputDisposition::Withheld(notice)
    }

    /// Run one policy transform, unless output is withheld, or a streaming hold applies.
    ///
    /// The closure is not called for withheld output or while a streaming hold is active.
    /// A transform failure withholds normal output fail closed. An unreleased reply
    /// marked `hold_stream` keeps its independent streaming behavior; after release,
    /// a failed transform installs a withheld notice.
    pub fn apply_transform<F>(&mut self, plugin_id: Option<&str>, transform: F) -> OutputDisposition
    where
        F: FnOnce(&str) -> DeliveryResult<Option<String>>,
    {
        match &self.state {
            OutputState::Withheld(notice) => {
                return OutputDisposition::Withheld(WithheldNotice::clone(notice));
            }
            OutputState::Active(text) if self.is_holding_stream() => {
                return OutputDisposition::HeldForStream(String::clone(text));
            }
            OutputState::Active(_) => {}
        }
        let current = match &self.state {
            OutputState::Active(text) => String::clone(text),
            OutputState::Withheld(_) => return self.current(),
        };
        self.transforms = self.transforms.saturating_add(1);
        match transform(&current) {
            Ok(Some(replacement)) => {
                self.state = OutputState::Active(replacement.clone());
                OutputDisposition::Deliver(replacement)
            }
            Ok(None) => OutputDisposition::Deliver(current),
            Err(error) => {
                if self.surface == OutputSurface::Reply && self.is_holding_stream() {
                    self.current()
                } else {
                    self.withhold(plugin_id, &error.to_string())
                }
            }
        }
    }
}

/// Refusal of a guarded action because a policy plugin could not inspect its event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeliveryFailure {
    /// Hook whose policy guarantee could not be applied.
    pub hook: HookKind,
    /// Sanitized plugin identifier, empty when the plugin was anonymous.
    pub plugin_id: String,
    /// Bounded, control-free reason for the refusal.
    pub reason: String,
    /// Complete user-visible refusal message.
    pub message: String,
}

/// One deduplicated warning emitted when an observer hook is skipped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeliveryWarning {
    /// Hook that was skipped.
    pub hook: HookKind,
    /// Sanitized plugin identifier, empty when the plugin was anonymous.
    pub plugin_id: String,
    /// Complete warning message.
    pub message: String,
    /// Whether this call actually appended the warning to its ledger.
    pub emitted_now: bool,
}

/// Delivery decision for one plugin event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeliveryDisposition {
    /// The event was projected and the plugin host can rebuild it.
    Deliver,
    /// The guarded action must not proceed because a policy plugin never saw it.
    RefuseAction(DeliveryFailure),
    /// The guarded output must be replaced by a final withheld notice.
    WithholdOutput(WithheldNotice),
    /// An observer hook was skipped with a deduplicated warning.
    SkipWithSingleWarning(DeliveryWarning),
}

impl DeliveryDisposition {
    /// Whether the guarded action was refused.
    pub fn is_refusal(&self) -> bool {
        matches!(self, Self::RefuseAction(_))
    }

    /// Whether the output was withheld.
    pub fn is_withheld(&self) -> bool {
        matches!(self, Self::WithholdOutput(_))
    }

    /// Whether an observer hook was skipped.
    pub fn is_skipped(&self) -> bool {
        matches!(self, Self::SkipWithSingleWarning(_))
    }

    /// Borrow the withheld notice, when present.
    pub fn withheld_notice(&self) -> Option<&WithheldNotice> {
        match self {
            Self::WithholdOutput(notice) => Some(notice),
            Self::Deliver | Self::RefuseAction(_) | Self::SkipWithSingleWarning(_) => None,
        }
    }
}

#[derive(Debug, Default)]
struct DeliveryWarningLedger {
    seen: BTreeSet<String>,
    warnings: Vec<String>,
}

impl DeliveryWarningLedger {
    fn warn_once(&mut self, key: &str, message: &str) -> bool {
        if self.seen.contains(key) {
            return false;
        }
        if self.seen.len() >= MAX_DEDUPLICATED_DELIVERY_WARNINGS {
            return false;
        }
        self.seen.insert(key.to_owned());
        self.warnings.push(message.to_owned());
        true
    }

    fn warnings(&self) -> &[String] {
        &self.warnings
    }

    fn len(&self) -> usize {
        self.warnings.len()
    }
}

fn refusal_message(hook: HookKind, plugin_id: &str, reason: &str) -> String {
    let plugin = plugin_phrase(Some(plugin_id));
    match hook {
        HookKind::BlockRequest => {
            format!(
                "The model request was not sent because {plugin} could not inspect it: {reason}"
            )
        }
        HookKind::BlockTurn => {
            format!("This turn was not started because {plugin} could not inspect it: {reason}")
        }
        HookKind::SanitizeArguments | HookKind::EditArguments => {
            format!("The tool call was not run because {plugin} could not inspect it: {reason}")
        }
        HookKind::ScrubToolResult
        | HookKind::TransformTerminalOutput
        | HookKind::TransformReply => format!(
            "The guarded output was withheld because {plugin} could not inspect it: {reason}"
        ),
        HookKind::GatewayBeforeDispatch
        | HookKind::GatewayAdmitted
        | HookKind::ObserveToolCall
        | HookKind::ModelRequestStarted => {
            format!(
                "The observing hook was skipped because {plugin} could not inspect it: {reason}"
            )
        }
    }
}

fn warning_message(hook: HookKind, plugin_id: &str, reason: &str) -> String {
    let plugin = plugin_phrase(Some(plugin_id));
    match hook.authority() {
        HookAuthority::Policy => format!(
            "Refused {} for {plugin} because its event could not be delivered: {reason}",
            hook.label()
        ),
        HookAuthority::Observer => format!(
            "Skipped {} for {plugin} because its event could not be delivered: {reason}",
            hook.label()
        ),
    }
}

/// Delivery coordinator that applies policy-versus-observer failure semantics.
///
/// Policy projection failures refuse the action or withhold output. Observer failures are
/// skipped and recorded once per `(hook, plugin, failure category)`.
#[derive(Debug, Default)]
pub struct SdkEventDelivery {
    limits: ProjectionLimits,
    host_limits: PluginHostLimits,
    warnings: DeliveryWarningLedger,
}

impl SdkEventDelivery {
    /// Construct a delivery coordinator with explicit projection and host limits.
    pub fn new(limits: ProjectionLimits, host_limits: PluginHostLimits) -> Self {
        Self {
            limits,
            host_limits,
            warnings: DeliveryWarningLedger {
                seen: BTreeSet::new(),
                warnings: Vec::new(),
            },
        }
    }

    /// Projected event limits.
    pub fn limits(&self) -> ProjectionLimits {
        self.limits
    }

    /// Plugin host reconstruction limits.
    pub fn host_limits(&self) -> PluginHostLimits {
        self.host_limits
    }

    /// Bounded warning messages emitted so far.
    pub fn warnings(&self) -> &[String] {
        self.warnings.warnings()
    }

    /// Number of warning messages emitted so far.
    pub fn warning_count(&self) -> usize {
        self.warnings.len()
    }

    /// Project and deliver one event to a hook.
    pub fn deliver<T: Into<SdkValue>>(
        &mut self,
        plugin_id: &str,
        hook: HookKind,
        event: T,
    ) -> DeliveryDisposition {
        let projected = match project_sdk_event_with_stats(event, self.limits) {
            Ok(projected) => projected,
            Err(error) => return self.failure(plugin_id, hook, &error),
        };
        match validate_host_rebuild(&projected.value, self.host_limits) {
            Ok(_) => DeliveryDisposition::Deliver,
            Err(error) => self.failure(plugin_id, hook, &error),
        }
    }

    /// Record a host-side delivery timeout for one hook.
    ///
    /// A policy hook refuses its guarded action or withholds its output; an observer
    /// hook is skipped with one deduplicated warning. Host delivery time is never
    /// charged to a plugin's execution timeout.
    pub fn record_delivery_timeout(
        &mut self,
        plugin_id: &str,
        hook: HookKind,
        reason: &str,
    ) -> DeliveryDisposition {
        let error = DeliveryError::EventDeliveryTimedOut {
            reason: sanitize_reason(reason),
        };
        self.failure(plugin_id, hook, &error)
    }

    fn failure(
        &mut self,
        plugin_id: &str,
        hook: HookKind,
        error: &DeliveryError,
    ) -> DeliveryDisposition {
        let plugin_id = sanitize_identifier(plugin_id);
        let reason = sanitize_reason(&error.to_string());
        let warning_key = format!(
            "{}|{}|{}",
            hook.label(),
            plugin_id,
            error.warning_category()
        );
        let message = warning_message(hook, &plugin_id, &reason);
        let emitted_now = self.warnings.warn_once(&warning_key, &message);
        if emitted_now {
            tracing::warn!(
                target: "hermes_ecosystem.plugin_sdk_delivery",
                "{message}"
            );
        }
        match hook.authority() {
            HookAuthority::Policy => match hook.withheld_surface() {
                Some(surface) => DeliveryDisposition::WithholdOutput(WithheldNotice::new(
                    surface,
                    Some(plugin_id.as_str()),
                    &reason,
                )),
                None => DeliveryDisposition::RefuseAction(DeliveryFailure {
                    hook,
                    plugin_id: plugin_id.clone(),
                    reason: reason.clone(),
                    message: refusal_message(hook, &plugin_id, &reason),
                }),
            },
            HookAuthority::Observer => {
                DeliveryDisposition::SkipWithSingleWarning(DeliveryWarning {
                    hook,
                    plugin_id,
                    message,
                    emitted_now,
                })
            }
        }
    }
}

/// Identity of one active callback gate.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum CallbackGateKey {
    /// A call with both a session identifier and a call identifier.
    SessionCall {
        /// Session that owns the call.
        session_id: String,
        /// Call identifier unique within that session.
        call_id: String,
    },
    /// A call missing either identifier, keyed by a unique monotonic nonce.
    Anonymous(u64),
}

impl CallbackGateKey {
    /// Whether this key belongs to a call with both identifiers present.
    pub fn is_session_bound(&self) -> bool {
        matches!(self, Self::SessionCall { .. })
    }

    /// Anonymous nonce, when this key was generated for an unidentified call.
    pub fn anonymous_nonce(&self) -> Option<u64> {
        match self {
            Self::Anonymous(nonce) => Some(*nonce),
            Self::SessionCall { .. } => None,
        }
    }
}

#[derive(Debug, Default)]
struct CallbackGateState {
    active: BTreeSet<CallbackGateKey>,
    next_nonce: u64,
}

/// Bounded registry of active `(session_id, call_id)` callback gates.
///
/// Identical call IDs in different sessions receive different keys. A call missing either
/// identifier receives a unique monotonic anonymous key, so anonymous concurrent calls
/// never collide. Guards release their key on drop; [`CallbackGateGuard::release`] does the
/// same explicitly.
#[derive(Debug)]
pub struct CallbackGateRegistry {
    state: Mutex<CallbackGateState>,
    capacity: usize,
}

impl CallbackGateRegistry {
    /// Construct a registry with [`MAX_ACTIVE_CALLBACK_GATES`] capacity.
    pub fn new() -> Self {
        Self::with_capacity(MAX_ACTIVE_CALLBACK_GATES)
    }

    /// Construct a registry with a smaller active-gate cap.
    ///
    /// The requested cap is clamped to [`MAX_ACTIVE_CALLBACK_GATES`].
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            state: Mutex::new(CallbackGateState::default()),
            capacity: capacity.min(MAX_ACTIVE_CALLBACK_GATES),
        }
    }

    /// Configured maximum number of active gates.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    fn lock(&self) -> DeliveryResult<MutexGuard<'_, CallbackGateState>> {
        self.state
            .lock()
            .map_err(|_| DeliveryError::CallbackGatePoisoned)
    }

    /// Acquire a callback gate for one call.
    ///
    /// Returns [`DeliveryError::CallbackGateAlreadyActive`] when the same
    /// `(session_id, call_id)` is already held, never waiting for it.
    pub fn acquire(
        &self,
        session_id: Option<&str>,
        call_id: Option<&str>,
    ) -> DeliveryResult<CallbackGateGuard<'_>> {
        let session_id = session_id.filter(|value| !value.is_empty());
        let call_id = call_id.filter(|value| !value.is_empty());
        let mut state = self.lock()?;
        let key = match (session_id, call_id) {
            (Some(session_id), Some(call_id)) => {
                if session_id.len() > MAX_CALLBACK_GATE_ID_BYTES
                    || call_id.len() > MAX_CALLBACK_GATE_ID_BYTES
                {
                    return Err(DeliveryError::CallbackGateIdTooLong);
                }
                CallbackGateKey::SessionCall {
                    session_id: session_id.to_owned(),
                    call_id: call_id.to_owned(),
                }
            }
            _ => CallbackGateKey::Anonymous(next_anonymous_nonce(&mut state)?),
        };
        if state.active.contains(&key) {
            return Err(DeliveryError::CallbackGateAlreadyActive);
        }
        if state.active.len() >= self.capacity {
            return Err(DeliveryError::CallbackGateCapacity {
                limit: self.capacity,
            });
        }
        state.active.insert(key.clone());
        drop(state);
        Ok(CallbackGateGuard {
            registry: self,
            key,
            released: false,
        })
    }

    /// Number of currently active gates.
    pub fn active_len(&self) -> DeliveryResult<usize> {
        Ok(self.lock()?.active.len())
    }

    /// Whether one key currently has an active gate.
    pub fn is_active(&self, key: &CallbackGateKey) -> DeliveryResult<bool> {
        Ok(self.lock()?.active.contains(key))
    }

    fn remove(&self, key: &CallbackGateKey) -> DeliveryResult<()> {
        let mut state = self.lock()?;
        state.active.remove(key);
        Ok(())
    }

    fn remove_best_effort(&self, key: &CallbackGateKey) {
        if let Ok(mut state) = self.state.lock() {
            state.active.remove(key);
        }
    }
}

impl Default for CallbackGateRegistry {
    fn default() -> Self {
        Self::new()
    }
}

fn next_anonymous_nonce(state: &mut CallbackGateState) -> DeliveryResult<u64> {
    loop {
        let next = state
            .next_nonce
            .checked_add(1)
            .ok_or(DeliveryError::CallbackGateNonceExhausted)?;
        state.next_nonce = next;
        if !state.active.contains(&CallbackGateKey::Anonymous(next)) {
            return Ok(next);
        }
    }
}

/// RAII guard for one active callback gate.
#[derive(Debug)]
pub struct CallbackGateGuard<'a> {
    registry: &'a CallbackGateRegistry,
    key: CallbackGateKey,
    released: bool,
}

impl CallbackGateGuard<'_> {
    /// Key held by this guard.
    pub fn key(&self) -> &CallbackGateKey {
        &self.key
    }

    /// Release the gate explicitly and consume the guard.
    pub fn release(mut self) -> DeliveryResult<()> {
        self.released = true;
        self.registry.remove(&self.key)
    }
}

impl Drop for CallbackGateGuard<'_> {
    fn drop(&mut self) {
        if !self.released {
            self.registry.remove_best_effort(&self.key);
        }
    }
}

/// Time spent delivering one plugin event and then executing the plugin.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PluginCallbackTiming {
    /// Host-side projection, serialization, transport, and rebuild time.
    ///
    /// This duration is never charged against the plugin's execution timeout or back-off.
    pub delivery_elapsed: Duration,
    /// Plugin execution time measured after the plugin received its event.
    pub plugin_elapsed: Duration,
}

impl PluginCallbackTiming {
    /// Construct callback timing from delivery and plugin execution durations.
    pub const fn new(delivery_elapsed: Duration, plugin_elapsed: Duration) -> Self {
        Self {
            delivery_elapsed,
            plugin_elapsed,
        }
    }

    /// Construct callback timing from total wall time and host delivery time.
    ///
    /// Host delivery is subtracted from the observed total so only the plugin's own
    /// execution remains chargeable.
    pub fn from_observed(observed_elapsed: Duration, delivery_elapsed: Duration) -> Self {
        Self {
            delivery_elapsed,
            plugin_elapsed: observed_elapsed.saturating_sub(delivery_elapsed),
        }
    }

    /// Total callback wall time, including host-side delivery.
    pub fn observed_elapsed(&self) -> Duration {
        self.delivery_elapsed.saturating_add(self.plugin_elapsed)
    }

    /// Time that may be charged to the plugin.
    ///
    /// Host delivery is deliberately excluded, so a healthy plugin is not backed off for
    /// slow event serialization.
    pub fn charged_to_plugin(&self) -> Duration {
        self.plugin_elapsed
    }
}

/// Result of accounting one completed plugin callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackoffDecision {
    /// The plugin completed within its execution timeout.
    Completed {
        /// Plugin execution time charged against the timeout.
        plugin_elapsed: Duration,
    },
    /// The plugin exceeded its execution timeout and is now backed off.
    Suppressed {
        /// Instant at which the plugin may run again.
        until: Instant,
        /// Plugin execution time that exceeded the timeout.
        plugin_elapsed: Duration,
    },
    /// The plugin is still in an earlier back-off window and must not be invoked.
    AlreadySuppressed {
        /// Instant at which the plugin may run again.
        until: Instant,
    },
}

impl BackoffDecision {
    /// Whether this decision prevents starting the plugin.
    pub const fn suppresses_execution(&self) -> bool {
        matches!(
            self,
            Self::Suppressed { .. } | Self::AlreadySuppressed { .. }
        )
    }
}

/// Accounts plugin execution time and applies the timeout back-off.
///
/// Host-side delivery time is excluded from every timeout decision. Only plugin execution
/// that exceeds the configured timeout starts a [`PLUGIN_TIMEOUT_BACKOFF`] window.
#[derive(Debug)]
pub struct PluginBackoffTracker {
    callback_timeout: Duration,
    backoff: Duration,
    suppressed_until: BTreeMap<String, Instant>,
}

impl PluginBackoffTracker {
    /// Construct a tracker with the default callback timeout and standard back-off.
    pub fn new(callback_timeout: Duration) -> Self {
        Self::with_backoff(callback_timeout, PLUGIN_TIMEOUT_BACKOFF)
    }

    /// Construct a tracker with explicit timeout and back-off durations.
    pub fn with_backoff(callback_timeout: Duration, backoff: Duration) -> Self {
        Self {
            callback_timeout,
            backoff,
            suppressed_until: BTreeMap::new(),
        }
    }

    /// Configured plugin execution timeout.
    pub fn callback_timeout(&self) -> Duration {
        self.callback_timeout
    }

    /// Configured back-off duration.
    pub fn backoff(&self) -> Duration {
        self.backoff
    }

    /// Account one callback completion and update the plugin's back-off state.
    pub fn record(
        &mut self,
        plugin_id: &str,
        timing: PluginCallbackTiming,
        now: Instant,
    ) -> BackoffDecision {
        self.prune_expired(now);
        if let Some(until) = self.suppressed_until.get(plugin_id).copied()
            && until > now
        {
            return BackoffDecision::AlreadySuppressed { until };
        }
        let plugin_elapsed = timing.charged_to_plugin();
        if plugin_elapsed > self.callback_timeout {
            let until = match now.checked_add(self.backoff) {
                Some(until) => until,
                None => now,
            };
            self.suppressed_until.insert(plugin_id.to_owned(), until);
            return BackoffDecision::Suppressed {
                until,
                plugin_elapsed,
            };
        }
        BackoffDecision::Completed { plugin_elapsed }
    }

    /// Whether a plugin is currently inside a timeout back-off window.
    pub fn is_suppressed(&self, plugin_id: &str, now: Instant) -> bool {
        self.suppressed_until
            .get(plugin_id)
            .is_some_and(|until| *until > now)
    }

    /// Remaining back-off for a plugin, when one is active.
    pub fn retry_after(&self, plugin_id: &str, now: Instant) -> Option<Duration> {
        self.suppressed_until
            .get(plugin_id)
            .filter(|until| **until > now)
            .map(|until| until.saturating_duration_since(now))
    }

    /// Clear one plugin's back-off state.
    pub fn clear(&mut self, plugin_id: &str) {
        self.suppressed_until.remove(plugin_id);
    }

    /// Number of plugins currently tracked in the back-off map.
    pub fn tracked_plugins(&self) -> usize {
        self.suppressed_until.len()
    }

    fn prune_expired(&mut self, now: Instant) {
        self.suppressed_until.retain(|_, until| *until > now);
    }
}

/// Declared schema of a middleware replacement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MiddlewareReplacementSchema {
    /// Tool arguments, which must be a JSON object.
    ToolArguments,
    /// A model request, which must be a JSON object with a model request shape.
    ModelRequest,
}

/// A model request that may contain raw Bedrock Converse bytes and integer `logit_bias` keys.
///
/// The body never contains `logit_bias`; token IDs are kept in a separate integer-keyed map
/// and projected as decimal string keys only in the plugin view. Without a replacement the
/// original payload is reused unchanged.
#[derive(Clone, PartialEq)]
pub struct ModelRequestPayload {
    body: SdkValue,
    logit_bias: Option<BTreeMap<i64, SdkValue>>,
}

impl fmt::Debug for ModelRequestPayload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelRequestPayload")
            .field("body", &self.body)
            .field(
                "logit_bias_keys",
                &self
                    .logit_bias
                    .as_ref()
                    .map(|bias| bias.keys().copied().collect::<Vec<_>>()),
            )
            .finish()
    }
}

impl ModelRequestPayload {
    /// Construct a model request payload, extracting integer-keyed `logit_bias` data.
    pub fn new(body: SdkValue) -> DeliveryResult<Self> {
        if !matches!(body, SdkValue::Object(_)) {
            return Err(DeliveryError::InvalidModelRequest {
                reason: "the request body must be a JSON object".to_owned(),
            });
        }
        let mut body = body;
        let logit_bias = take_logit_bias(&mut body)?;
        Ok(Self { body, logit_bias })
    }

    /// Construct a model request payload from JSON.
    pub fn from_json(value: &Value) -> DeliveryResult<Self> {
        Self::new(SdkValue::from_json(value))
    }

    /// Complete request body after `logit_bias` extraction.
    pub fn body(&self) -> &SdkValue {
        &self.body
    }

    /// Integer-keyed token bias map, when the request carries one.
    pub fn logit_bias(&self) -> Option<&BTreeMap<i64, SdkValue>> {
        self.logit_bias.as_ref()
    }

    /// Model identifier from the request body, when present.
    pub fn model(&self) -> Option<&str> {
        self.body.get("model").and_then(SdkValue::as_str)
    }

    /// Replace the integer-keyed token bias map after validating every key and value.
    pub fn with_logit_bias(mut self, logit_bias: BTreeMap<i64, SdkValue>) -> DeliveryResult<Self> {
        validate_logit_bias_map(&logit_bias)?;
        self.logit_bias = Some(logit_bias);
        Ok(self)
    }
}

/// Project a model request into the plugin's JSON view.
///
/// Raw bytes at `image.source.bytes` and `reasoningContent.redactedContent` become
/// standard base64 strings, and integer `logit_bias` keys become decimal strings. The
/// projected shape still obeys the ordinary event projection limits.
pub fn project_model_request_for_plugin(
    request: &ModelRequestPayload,
    limits: ProjectionLimits,
) -> DeliveryResult<Value> {
    let mut body = project_model_bytes(&request.body)?;
    if let Some(logit_bias) = &request.logit_bias {
        let mut projected = BTreeMap::new();
        for (token_id, value) in logit_bias {
            projected.insert(token_id.to_string(), SdkValue::clone(value));
        }
        match &mut body {
            SdkValue::Object(object) => {
                object.insert("logit_bias".to_owned(), SdkValue::Object(projected));
            }
            _ => {
                return Err(DeliveryError::InvalidModelRequest {
                    reason: "the request body must be a JSON object".to_owned(),
                });
            }
        }
    }
    project_sdk_event(body, limits)
}

/// Apply an optional middleware replacement to a model request payload.
///
/// `None` returns the original payload unchanged, including every raw byte. A JSON
/// replacement from the plugin host can be converted with [`SdkValue::from_json`]. A
/// replacement must validate as a [`MiddlewareReplacementSchema::ModelRequest`] object
/// before any base64 or `logit_bias` decoding occurs. A single undecodable base64 string
/// or token ID refuses the whole replacement; no partially decoded value is ever returned.
pub fn apply_model_request_replacement(
    original: &ModelRequestPayload,
    replacement: Option<&SdkValue>,
    limits: ProjectionLimits,
) -> DeliveryResult<ModelRequestPayload> {
    let Some(replacement) = replacement else {
        return Ok(ModelRequestPayload::clone(original));
    };
    validate_middleware_replacement(
        replacement,
        MiddlewareReplacementSchema::ModelRequest,
        limits,
    )?;
    let mut body = SdkValue::clone(replacement);
    let logit_bias = take_logit_bias(&mut body)?;
    restore_model_bytes(&mut body)?;
    if !matches!(body, SdkValue::Object(_)) {
        return Err(DeliveryError::InvalidModelRequest {
            reason: "the request replacement must be a JSON object".to_owned(),
        });
    }
    Ok(ModelRequestPayload { body, logit_bias })
}

/// Validate a middleware replacement before it is applied.
///
/// The replacement must be a finite JSON object under the projection limits. Model
/// request replacements must also have a `messages` array, numeric `logit_bias` values
/// with canonical decimal keys, and valid bounded base64 at every known byte field.
/// Invalid replacements are refused instead of being silently dropped.
pub fn validate_middleware_replacement<T: Into<SdkValue>>(
    replacement: T,
    schema: MiddlewareReplacementSchema,
    limits: ProjectionLimits,
) -> DeliveryResult<()> {
    let replacement: SdkValue = replacement.into();
    let projected = project_sdk_event(replacement, limits)?;
    let object =
        projected
            .as_object()
            .ok_or_else(|| DeliveryError::InvalidMiddlewareReplacement {
                reason: "the replacement must be a JSON object".to_owned(),
            })?;
    if schema == MiddlewareReplacementSchema::ToolArguments {
        return Ok(());
    }
    let messages = object
        .get("messages")
        .ok_or_else(|| DeliveryError::InvalidMiddlewareReplacement {
            reason: "model request replacement must include a messages array".to_owned(),
        })?
        .as_array()
        .ok_or_else(|| DeliveryError::InvalidMiddlewareReplacement {
            reason: "model request messages must be an array".to_owned(),
        })?;
    for message in messages {
        if !message.is_object() {
            return Err(DeliveryError::InvalidMiddlewareReplacement {
                reason: "every model request message must be an object".to_owned(),
            });
        }
    }
    if let Some(logit_bias) = object.get("logit_bias") {
        validate_logit_bias_json(logit_bias)?;
    }
    let mut total_blob_bytes = 0usize;
    for_each_model_byte_field_json(&projected, |field, value| {
        validate_model_blob_json(field, value, &mut total_blob_bytes)
    })?;
    Ok(())
}

fn validate_logit_bias_json(value: &Value) -> DeliveryResult<()> {
    let object = value
        .as_object()
        .ok_or(DeliveryError::InvalidLogitBiasValue)?;
    for (key, value) in object {
        if parse_token_id(key).is_err() {
            return Err(DeliveryError::InvalidLogitBiasKey {
                key: sanitize_reason(key),
            });
        }
        match value {
            Value::Number(number) => {
                if number.as_f64().is_none_or(|value| !value.is_finite()) {
                    return Err(DeliveryError::InvalidLogitBiasValue);
                }
            }
            _ => return Err(DeliveryError::InvalidLogitBiasValue),
        }
    }
    Ok(())
}

fn validate_model_blob_json(
    field: &'static str,
    value: &Value,
    total_blob_bytes: &mut usize,
) -> DeliveryResult<()> {
    let encoded = value
        .as_str()
        .ok_or(DeliveryError::InvalidBase64 { field })?;
    decode_model_blob(encoded, field, total_blob_bytes).map(|_| ())
}

fn take_logit_bias(body: &mut SdkValue) -> DeliveryResult<Option<BTreeMap<i64, SdkValue>>> {
    let SdkValue::Object(object) = body else {
        return Err(DeliveryError::InvalidModelRequest {
            reason: "the request body must be a JSON object".to_owned(),
        });
    };
    let Some(value) = object.remove("logit_bias") else {
        return Ok(None);
    };
    match value {
        SdkValue::Null => Ok(None),
        SdkValue::Object(bias) => {
            let mut parsed = BTreeMap::new();
            for (key, value) in bias {
                let token_id = parse_token_id(&key)?;
                validate_logit_bias_value(&value)?;
                parsed.insert(token_id, value);
            }
            Ok(Some(parsed))
        }
        _ => Err(DeliveryError::InvalidLogitBiasValue),
    }
}

fn validate_logit_bias_map(logit_bias: &BTreeMap<i64, SdkValue>) -> DeliveryResult<()> {
    for (token_id, value) in logit_bias {
        if *token_id < 0 {
            return Err(DeliveryError::InvalidLogitBiasKey {
                key: token_id.to_string(),
            });
        }
        validate_logit_bias_value(value)?;
    }
    Ok(())
}

fn validate_logit_bias_value(value: &SdkValue) -> DeliveryResult<()> {
    match value {
        SdkValue::Integer(_) | SdkValue::Unsigned(_) => Ok(()),
        SdkValue::Float(value) if value.is_finite() => Ok(()),
        SdkValue::Float(_)
        | SdkValue::Bytes(_)
        | SdkValue::Null
        | SdkValue::Bool(_)
        | SdkValue::String(_)
        | SdkValue::Array(_)
        | SdkValue::Object(_) => Err(DeliveryError::InvalidLogitBiasValue),
    }
}

fn parse_token_id(key: &str) -> DeliveryResult<i64> {
    let invalid = || DeliveryError::InvalidLogitBiasKey {
        key: sanitize_reason(key),
    };
    if key.is_empty() || key.len() > 19 || !key.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(invalid());
    }
    if key.len() > 1 && key.starts_with('0') {
        return Err(invalid());
    }
    let token_id = key.parse::<u64>().map_err(|_| invalid())?;
    let token_id = i64::try_from(token_id).map_err(|_| invalid())?;
    Ok(token_id)
}

fn project_model_bytes(body: &SdkValue) -> DeliveryResult<SdkValue> {
    let mut body = SdkValue::clone(body);
    let mut total_blob_bytes = 0usize;
    for_each_model_byte_field_mut(&mut body, |field, value| {
        match value {
            SdkValue::Bytes(bytes) => {
                total_blob_bytes = total_blob_bytes.checked_add(bytes.len()).ok_or(
                    DeliveryError::ModelBlobTooLarge {
                        bytes: usize::MAX,
                        limit: MAX_DECODED_MODEL_BYTES,
                    },
                )?;
                if bytes.len() > MAX_DECODED_MODEL_BLOB_BYTES {
                    return Err(DeliveryError::ModelBlobTooLarge {
                        bytes: bytes.len(),
                        limit: MAX_DECODED_MODEL_BLOB_BYTES,
                    });
                }
                if total_blob_bytes > MAX_DECODED_MODEL_BYTES {
                    return Err(DeliveryError::ModelBlobTooLarge {
                        bytes: total_blob_bytes,
                        limit: MAX_DECODED_MODEL_BYTES,
                    });
                }
                let encoded = STANDARD.encode(bytes.as_slice());
                *value = SdkValue::String(encoded);
            }
            SdkValue::String(encoded) => {
                let decoded = decode_model_blob(encoded.as_str(), field, &mut total_blob_bytes)?;
                *value = SdkValue::String(STANDARD.encode(decoded.as_slice()));
            }
            _ => {
                return Err(DeliveryError::InvalidModelRequest {
                    reason: format!("{field} must be raw bytes or a base64 string"),
                });
            }
        }
        Ok(())
    })?;
    Ok(body)
}

fn restore_model_bytes(body: &mut SdkValue) -> DeliveryResult<()> {
    let mut total_blob_bytes = 0usize;
    for_each_model_byte_field_mut(body, |field, value| {
        let decoded = match value {
            SdkValue::String(encoded) => {
                decode_model_blob(encoded.as_str(), field, &mut total_blob_bytes)?
            }
            _ => return Err(DeliveryError::InvalidBase64 { field }),
        };
        *value = SdkValue::Bytes(decoded);
        Ok(())
    })
}

fn decode_model_blob(
    encoded: &str,
    field: &'static str,
    total_blob_bytes: &mut usize,
) -> DeliveryResult<Vec<u8>> {
    let max_encoded_len = (MAX_DECODED_MODEL_BLOB_BYTES / 3 + 1) * 4 + 4;
    if encoded.len() > max_encoded_len {
        return Err(DeliveryError::ModelBlobTooLarge {
            bytes: encoded.len(),
            limit: MAX_DECODED_MODEL_BLOB_BYTES,
        });
    }
    let decoded = STANDARD
        .decode(encoded.as_bytes())
        .map_err(|_| DeliveryError::InvalidBase64 { field })?;
    if decoded.len() > MAX_DECODED_MODEL_BLOB_BYTES {
        return Err(DeliveryError::ModelBlobTooLarge {
            bytes: decoded.len(),
            limit: MAX_DECODED_MODEL_BLOB_BYTES,
        });
    }
    let observed_bytes =
        (*total_blob_bytes)
            .checked_add(decoded.len())
            .ok_or(DeliveryError::ModelBlobTooLarge {
                bytes: usize::MAX,
                limit: MAX_DECODED_MODEL_BYTES,
            })?;
    *total_blob_bytes = observed_bytes;
    if *total_blob_bytes > MAX_DECODED_MODEL_BYTES {
        return Err(DeliveryError::ModelBlobTooLarge {
            bytes: *total_blob_bytes,
            limit: MAX_DECODED_MODEL_BYTES,
        });
    }
    Ok(decoded)
}

fn for_each_model_byte_field_mut<F>(body: &mut SdkValue, mut apply: F) -> DeliveryResult<()>
where
    F: FnMut(&'static str, &mut SdkValue) -> DeliveryResult<()>,
{
    let SdkValue::Object(root) = body else {
        return Ok(());
    };
    let Some(SdkValue::Array(messages)) = root.get_mut("messages") else {
        return Ok(());
    };
    for message in messages {
        let SdkValue::Object(message) = message else {
            continue;
        };
        let Some(SdkValue::Array(content)) = message.get_mut("content") else {
            continue;
        };
        for block in content {
            let SdkValue::Object(block) = block else {
                continue;
            };
            if let Some(SdkValue::Object(image)) = block.get_mut("image")
                && let Some(SdkValue::Object(source)) = image.get_mut("source")
                && let Some(value) = source.get_mut("bytes")
            {
                apply(IMAGE_BYTES_FIELD, value)?;
            }
            if let Some(SdkValue::Object(reasoning)) = block.get_mut("reasoningContent")
                && let Some(value) = reasoning.get_mut("redactedContent")
            {
                apply(REDACTED_BYTES_FIELD, value)?;
            }
        }
    }
    Ok(())
}

fn for_each_model_byte_field_json<F>(body: &Value, mut apply: F) -> DeliveryResult<()>
where
    F: FnMut(&'static str, &Value) -> DeliveryResult<()>,
{
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        return Ok(());
    };
    for message in messages {
        let Some(content) = message.get("content").and_then(Value::as_array) else {
            continue;
        };
        for block in content {
            if let Some(value) = block
                .get("image")
                .and_then(|image| image.get("source"))
                .and_then(|source| source.get("bytes"))
            {
                apply(IMAGE_BYTES_FIELD, value)?;
            }
            if let Some(value) = block
                .get("reasoningContent")
                .and_then(|reasoning| reasoning.get("redactedContent"))
            {
                apply(REDACTED_BYTES_FIELD, value)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::too_many_lines)]
mod tests {
    use super::*;
    use base64::engine::general_purpose::STANDARD;
    use serde_json::json;

    fn object(entries: Vec<(&str, SdkValue)>) -> SdkValue {
        SdkValue::Object(
            entries
                .into_iter()
                .map(|(key, value)| (key.to_owned(), value))
                .collect(),
        )
    }

    fn nested(levels: usize) -> SdkValue {
        let mut value = SdkValue::String("leaf".to_owned());
        for _ in 0..levels {
            value = SdkValue::Array(vec![value]);
        }
        value
    }

    fn model_request_fixture() -> DeliveryResult<ModelRequestPayload> {
        let image = object(vec![
            ("type", SdkValue::String("image".to_owned())),
            (
                "image",
                object(vec![(
                    "source",
                    object(vec![(
                        "bytes",
                        SdkValue::Bytes(vec![0x89, 0x50, 0x4e, 0x47]),
                    )]),
                )]),
            ),
        ]);
        let reasoning = object(vec![(
            "reasoningContent",
            object(vec![("redactedContent", SdkValue::Bytes(vec![0, 1, 2]))]),
        )]);
        let body = object(vec![
            ("model", SdkValue::String("m".to_owned())),
            (
                "messages",
                SdkValue::Array(vec![object(vec![
                    ("role", SdkValue::String("user".to_owned())),
                    (
                        "content",
                        SdkValue::Array(vec![
                            object(vec![("text", SdkValue::String("describe".to_owned()))]),
                            image,
                            reasoning,
                        ]),
                    ),
                ])]),
            ),
        ]);
        let mut bias: BTreeMap<i64, SdkValue> = BTreeMap::new();
        bias.insert(123, SdkValue::Integer(-1));
        bias.insert(456, SdkValue::Unsigned(2));
        ModelRequestPayload::new(body)?.with_logit_bias(bias)
    }

    fn fixture_image_bytes(body: &SdkValue) -> Option<&[u8]> {
        body.get("messages")?
            .get_index(0)?
            .get("content")?
            .get_index(1)?
            .get("image")?
            .get("source")?
            .get("bytes")?
            .as_bytes()
    }

    fn fixture_reasoning_bytes(body: &SdkValue) -> Option<&[u8]> {
        body.get("messages")?
            .get_index(0)?
            .get("content")?
            .get_index(2)?
            .get("reasoningContent")?
            .get("redactedContent")?
            .as_bytes()
    }

    #[test]
    fn projection_accepts_exact_depth_and_refuses_past_it() -> DeliveryResult<()> {
        let limits = ProjectionLimits::default();
        let projected = project_sdk_event_with_stats(nested(MAX_PROJECTED_DEPTH), limits)?;
        assert_eq!(projected.stats.depth, MAX_PROJECTED_DEPTH);
        assert_eq!(projected.stats.values, MAX_PROJECTED_DEPTH + 1);

        let refused = project_sdk_event_with_stats(nested(MAX_PROJECTED_DEPTH + 1), limits);
        assert!(matches!(
            refused,
            Err(DeliveryError::TooDeep { depth, limit })
                if depth == MAX_PROJECTED_DEPTH + 1 && limit == MAX_PROJECTED_DEPTH
        ));
        Ok(())
    }

    #[test]
    fn projection_value_limit_allows_the_exact_limit_and_refuses_one_more() -> DeliveryResult<()> {
        let limits = ProjectionLimits::new(4, MAX_PROJECTED_DEPTH);
        let projected = project_sdk_event_with_stats(nested(3), limits)?;
        assert_eq!(projected.stats.values, 4);

        let refused = project_sdk_event_with_stats(nested(4), limits);
        assert!(matches!(
            refused,
            Err(DeliveryError::TooManyValues {
                observed: 5,
                limit: 4
            })
        ));
        Ok(())
    }

    #[test]
    fn policy_and_output_hooks_refuse_instead_of_skipping() {
        for hook in [
            HookKind::BlockRequest,
            HookKind::BlockTurn,
            HookKind::SanitizeArguments,
            HookKind::EditArguments,
        ] {
            let mut delivery = SdkEventDelivery::default();
            for _ in 0..3 {
                let disposition = delivery.deliver("guard", hook, nested(MAX_PROJECTED_DEPTH + 1));
                match disposition {
                    DeliveryDisposition::RefuseAction(failure) => {
                        assert_eq!(failure.hook, hook);
                        assert!(failure.message.contains("could not inspect it"));
                        assert_ne!(failure.message, "");
                    }
                    other => panic!("policy hook {hook:?} was not refused: {other:?}"),
                }
            }
            assert_eq!(delivery.warning_count(), 1);
            assert_eq!(
                delivery.deliver("guard", hook, nested(MAX_PROJECTED_DEPTH)),
                DeliveryDisposition::Deliver
            );
        }

        let expected_surfaces = [
            (HookKind::ScrubToolResult, OutputSurface::ToolResult),
            (
                HookKind::TransformTerminalOutput,
                OutputSurface::TerminalOutput,
            ),
            (HookKind::TransformReply, OutputSurface::Reply),
        ];
        for (hook, surface) in expected_surfaces {
            let mut delivery = SdkEventDelivery::default();
            let disposition = delivery.deliver("policy", hook, nested(MAX_PROJECTED_DEPTH + 1));
            match disposition {
                DeliveryDisposition::WithholdOutput(notice) => {
                    assert_eq!(notice.surface(), surface);
                    assert!(
                        notice
                            .message()
                            .contains("was withheld because plugin 'policy'")
                    );
                }
                other => panic!("output hook {hook:?} was not withheld: {other:?}"),
            }
            assert_eq!(delivery.warning_count(), 1);
        }
    }

    #[test]
    fn policy_value_limit_refusal_never_skips_the_plugin() {
        let mut delivery = SdkEventDelivery::new(
            ProjectionLimits::new(3, MAX_PROJECTED_DEPTH),
            PluginHostLimits::default(),
        );
        let disposition = delivery.deliver("limit", HookKind::SanitizeArguments, nested(3));
        match disposition {
            DeliveryDisposition::RefuseAction(failure) => {
                assert!(failure.message.contains("tool call was not run"));
                assert!(failure.message.contains("plugin 'limit'"));
                assert!(failure.reason.contains("projection limit"));
            }
            other => panic!("oversized policy event was skipped: {other:?}"),
        }
    }

    #[test]
    fn observer_hooks_skip_with_one_deduplicated_warning() {
        let mut delivery = SdkEventDelivery::default();
        for expected_emission in [true, false, false] {
            let disposition = delivery.deliver(
                "gateway",
                HookKind::GatewayBeforeDispatch,
                nested(MAX_PROJECTED_DEPTH + 1),
            );
            match disposition {
                DeliveryDisposition::SkipWithSingleWarning(warning) => {
                    assert_eq!(warning.emitted_now, expected_emission);
                    assert!(warning.message.contains("Skipped gateway_before_dispatch"));
                }
                other => panic!("observer hook was not skipped: {other:?}"),
            }
        }
        assert_eq!(delivery.warning_count(), 1);
        assert_eq!(
            delivery.deliver(
                "gateway",
                HookKind::GatewayBeforeDispatch,
                nested(MAX_PROJECTED_DEPTH)
            ),
            DeliveryDisposition::Deliver
        );

        let mut limited = SdkEventDelivery::new(
            ProjectionLimits::new(3, MAX_PROJECTED_DEPTH),
            PluginHostLimits::default(),
        );
        for expected_emission in [true, false] {
            let disposition =
                limited.deliver("limit-observer", HookKind::GatewayAdmitted, nested(3));
            assert!(matches!(
                disposition,
                DeliveryDisposition::SkipWithSingleWarning(DeliveryWarning {
                    emitted_now,
                    ..
                }) if emitted_now == expected_emission
            ));
        }
        assert_eq!(limited.warning_count(), 1);
    }

    #[test]
    fn host_rebuild_failure_refuses_policy_and_skips_observer() {
        let host_limits = PluginHostLimits::new(MAX_PROJECTED_VALUES, MAX_PROJECTED_DEPTH - 1);
        let mut delivery = SdkEventDelivery::new(ProjectionLimits::default(), host_limits);
        let policy = delivery.deliver(
            "guard",
            HookKind::SanitizeArguments,
            nested(MAX_PROJECTED_DEPTH),
        );
        match policy {
            DeliveryDisposition::RefuseAction(failure) => {
                assert!(failure.reason.contains("plugin host cannot rebuild"));
            }
            other => panic!("host rebuild failure did not refuse policy: {other:?}"),
        }
        let observer = delivery.deliver(
            "gateway",
            HookKind::GatewayAdmitted,
            nested(MAX_PROJECTED_DEPTH),
        );
        assert!(matches!(
            observer,
            DeliveryDisposition::SkipWithSingleWarning(DeliveryWarning {
                emitted_now: true,
                ..
            })
        ));
    }

    #[test]
    fn delivery_timeout_refuses_policy_and_skips_observer() {
        let mut policy = SdkEventDelivery::default();
        for _ in 0..2 {
            let disposition = policy.record_delivery_timeout(
                "guard",
                HookKind::BlockTurn,
                "callback deadline reached",
            );
            match disposition {
                DeliveryDisposition::RefuseAction(failure) => {
                    assert!(
                        failure
                            .message
                            .contains("could not deliver the event in time")
                    );
                    assert!(failure.message.contains("callback deadline reached"));
                }
                other => panic!("delivery timeout did not refuse policy: {other:?}"),
            }
        }
        assert_eq!(policy.warning_count(), 1);

        let mut observer = SdkEventDelivery::default();
        for expected_emission in [true, false] {
            let disposition = observer.record_delivery_timeout(
                "gateway",
                HookKind::GatewayBeforeDispatch,
                "callback deadline reached",
            );
            assert!(matches!(
                disposition,
                DeliveryDisposition::SkipWithSingleWarning(DeliveryWarning {
                    emitted_now,
                    ..
                }) if emitted_now == expected_emission
            ));
        }
        assert_eq!(observer.warning_count(), 1);
    }

    #[test]
    fn delivery_time_is_not_charged_but_slow_plugin_execution_is() {
        let now = Instant::now();
        let mut tracker = PluginBackoffTracker::new(Duration::from_secs(2));

        let split =
            PluginCallbackTiming::from_observed(Duration::from_secs(5), Duration::from_secs(4));
        assert_eq!(split.charged_to_plugin(), Duration::from_secs(1));
        assert_eq!(split.observed_elapsed(), Duration::from_secs(5));

        let fast_plugin = tracker.record(
            "delivery-heavy",
            PluginCallbackTiming::new(Duration::from_secs(70), Duration::from_millis(10)),
            now,
        );
        assert!(matches!(
            fast_plugin,
            BackoffDecision::Completed { plugin_elapsed } if plugin_elapsed == Duration::from_millis(10)
        ));
        assert!(!tracker.is_suppressed("delivery-heavy", now));

        let slow_plugin = tracker.record(
            "execution-heavy",
            PluginCallbackTiming::new(Duration::from_secs(70), Duration::from_secs(3)),
            now,
        );
        match slow_plugin {
            BackoffDecision::Suppressed { until, .. } => {
                assert_eq!(until, now + PLUGIN_TIMEOUT_BACKOFF);
            }
            other => panic!("slow plugin execution was not backed off: {other:?}"),
        }
        assert!(tracker.is_suppressed("execution-heavy", now));
        assert!(tracker.is_suppressed("execution-heavy", now + Duration::from_secs(59)));
        assert!(!tracker.is_suppressed("execution-heavy", now + Duration::from_secs(61)));
        assert_eq!(
            tracker.retry_after("execution-heavy", now),
            Some(PLUGIN_TIMEOUT_BACKOFF)
        );
        assert!(matches!(
            tracker.record(
                "execution-heavy",
                PluginCallbackTiming::new(Duration::ZERO, Duration::from_millis(1)),
                now + Duration::from_secs(1),
            ),
            BackoffDecision::AlreadySuppressed { .. }
        ));
    }

    #[test]
    fn non_finite_middleware_replacements_are_refused() {
        let replacement = object(vec![(
            "args",
            object(vec![("value", SdkValue::Float(f64::NAN))]),
        )]);
        let result = validate_middleware_replacement(
            &replacement,
            MiddlewareReplacementSchema::ToolArguments,
            ProjectionLimits::default(),
        );
        assert!(matches!(result, Err(DeliveryError::NonFiniteNumber)));

        let nested_infinity = object(vec![(
            "args",
            SdkValue::Array(vec![SdkValue::Float(f64::INFINITY)]),
        )]);
        let result = validate_middleware_replacement(
            &nested_infinity,
            MiddlewareReplacementSchema::ToolArguments,
            ProjectionLimits::default(),
        );
        assert!(matches!(result, Err(DeliveryError::NonFiniteNumber)));
    }

    #[test]
    fn middleware_replacements_obey_depth_value_and_schema_limits() {
        let too_deep = object(vec![("args", nested(MAX_PROJECTED_DEPTH + 1))]);
        let result = validate_middleware_replacement(
            &too_deep,
            MiddlewareReplacementSchema::ToolArguments,
            ProjectionLimits::default(),
        );
        assert!(matches!(result, Err(DeliveryError::TooDeep { .. })));

        let too_many = object(vec![("args", nested(3))]);
        let result = validate_middleware_replacement(
            &too_many,
            MiddlewareReplacementSchema::ToolArguments,
            ProjectionLimits::new(3, MAX_PROJECTED_DEPTH),
        );
        assert!(matches!(
            result,
            Err(DeliveryError::TooManyValues {
                observed: 4,
                limit: 3
            })
        ));

        let not_an_object = SdkValue::Array(vec![SdkValue::Integer(1)]);
        let result = validate_middleware_replacement(
            &not_an_object,
            MiddlewareReplacementSchema::ToolArguments,
            ProjectionLimits::default(),
        );
        assert!(matches!(
            result,
            Err(DeliveryError::InvalidMiddlewareReplacement { .. })
        ));
    }

    #[test]
    fn model_request_bytes_project_to_base64_and_round_trip() -> DeliveryResult<()> {
        let request = model_request_fixture()?;
        let view = project_model_request_for_plugin(&request, ProjectionLimits::default())?;
        let image = STANDARD.encode([0x89_u8, 0x50, 0x4e, 0x47]);
        let reasoning = STANDARD.encode([0_u8, 1, 2]);
        assert_eq!(
            view["messages"][0]["content"][1]["image"]["source"]["bytes"].as_str(),
            Some(image.as_str())
        );
        assert_eq!(
            view["messages"][0]["content"][2]["reasoningContent"]["redactedContent"].as_str(),
            Some(reasoning.as_str())
        );
        assert_eq!(view["logit_bias"]["123"], json!(-1));
        assert_eq!(view["logit_bias"]["456"], json!(2));

        let unchanged =
            apply_model_request_replacement(&request, None, ProjectionLimits::default())?;
        assert_eq!(unchanged, request);
        assert_eq!(
            fixture_image_bytes(unchanged.body()),
            Some(&[0x89_u8, 0x50, 0x4e, 0x47][..])
        );
        assert_eq!(
            fixture_reasoning_bytes(unchanged.body()),
            Some(&[0_u8, 1, 2][..])
        );

        let mut replacement = view;
        replacement["messages"][0]["content"][0]["text"] = json!("rewritten");
        replacement["messages"][0]["content"][1]["image"]["source"]["bytes"] =
            json!(STANDARD.encode(b"new"));
        replacement["messages"][0]["content"][2]["reasoningContent"]["redactedContent"] =
            json!(STANDARD.encode([3_u8, 4]));
        replacement["logit_bias"] = json!({"789": 0.5});
        let replacement = SdkValue::from(replacement);
        let applied = apply_model_request_replacement(
            &request,
            Some(&replacement),
            ProjectionLimits::default(),
        )?;
        assert_eq!(
            applied
                .body()
                .get("messages")
                .and_then(|messages| messages.get_index(0))
                .and_then(|message| message.get("content"))
                .and_then(|content| content.get_index(0))
                .and_then(|block| block.get("text"))
                .and_then(SdkValue::as_str),
            Some("rewritten")
        );
        assert_eq!(fixture_image_bytes(applied.body()), Some(&b"new"[..]));
        assert_eq!(
            fixture_reasoning_bytes(applied.body()),
            Some(&[3_u8, 4][..])
        );
        assert_eq!(
            applied.logit_bias().and_then(|bias| bias.get(&789)),
            Some(&SdkValue::Float(0.5))
        );
        Ok(())
    }

    #[test]
    fn invalid_model_replacements_are_refused_without_partial_application() -> DeliveryResult<()> {
        let request = model_request_fixture()?;
        let view = project_model_request_for_plugin(&request, ProjectionLimits::default())?;

        let mut bad_base64 = view.clone();
        bad_base64["messages"][0]["content"][1]["image"]["source"]["bytes"] = json!("not base64!");
        let bad_base64 = SdkValue::from(bad_base64);
        let result = apply_model_request_replacement(
            &request,
            Some(&bad_base64),
            ProjectionLimits::default(),
        );
        assert!(matches!(
            result,
            Err(DeliveryError::InvalidBase64 { field }) if field == IMAGE_BYTES_FIELD
        ));

        let mut bad_key = view.clone();
        bad_key["logit_bias"] = json!({"01": 1});
        let bad_key = SdkValue::from(bad_key);
        let result =
            apply_model_request_replacement(&request, Some(&bad_key), ProjectionLimits::default());
        assert!(matches!(
            result,
            Err(DeliveryError::InvalidLogitBiasKey { key }) if key == "01"
        ));

        let mut bad_value = view;
        bad_value["logit_bias"] = json!({"123": "high"});
        let bad_value = SdkValue::from(bad_value);
        let result = apply_model_request_replacement(
            &request,
            Some(&bad_value),
            ProjectionLimits::default(),
        );
        assert!(matches!(result, Err(DeliveryError::InvalidLogitBiasValue)));
        Ok(())
    }

    #[test]
    fn logit_bias_integer_keys_decode_strictly() -> DeliveryResult<()> {
        let request = model_request_fixture()?;
        let view = project_model_request_for_plugin(&request, ProjectionLimits::default())?;
        let mut replacement = view;
        replacement["logit_bias"] = json!({"0": -2, "456": 2});
        let replacement = SdkValue::from(replacement);
        let applied = apply_model_request_replacement(
            &request,
            Some(&replacement),
            ProjectionLimits::default(),
        )?;
        let bias = applied
            .logit_bias()
            .ok_or(DeliveryError::InvalidLogitBiasValue)?;
        assert_eq!(bias.get(&0), Some(&SdkValue::Integer(-2)));
        assert_eq!(bias.get(&456), Some(&SdkValue::Integer(2)));
        assert!(!bias.contains_key(&123));
        Ok(())
    }

    #[test]
    fn callback_gates_are_scoped_by_session_and_anonymous_calls_are_unique() -> DeliveryResult<()> {
        let registry = CallbackGateRegistry::new();
        let first = registry.acquire(Some("session-a"), Some("call-0"))?;
        let second = registry.acquire(Some("session-b"), Some("call-0"))?;
        assert_ne!(first.key(), second.key());
        assert_eq!(registry.active_len()?, 2);

        let duplicate = registry.acquire(Some("session-a"), Some("call-0"));
        assert!(matches!(
            duplicate,
            Err(DeliveryError::CallbackGateAlreadyActive)
        ));
        drop(first);
        drop(second);
        assert_eq!(registry.active_len()?, 0);

        let anonymous = registry.acquire(None, None)?;
        let missing_session = registry.acquire(None, Some("call-0"))?;
        let missing_call = registry.acquire(Some("session-a"), None)?;
        assert_ne!(anonymous.key(), missing_session.key());
        assert_ne!(anonymous.key(), missing_call.key());
        assert_ne!(missing_session.key(), missing_call.key());
        assert!(anonymous.key().anonymous_nonce().is_some());
        assert!(missing_session.key().anonymous_nonce().is_some());
        assert!(missing_call.key().anonymous_nonce().is_some());
        drop((anonymous, missing_session, missing_call));
        assert_eq!(registry.active_len()?, 0);
        Ok(())
    }

    #[test]
    fn callback_gate_cap_and_explicit_release_never_leak() -> DeliveryResult<()> {
        let registry = CallbackGateRegistry::with_capacity(2);
        let first = registry.acquire(Some("session-a"), Some("call-0"))?;
        let second = registry.acquire(Some("session-a"), Some("call-1"))?;
        assert_eq!(registry.active_len()?, 2);

        let overflow = registry.acquire(Some("session-a"), Some("call-2"));
        assert!(matches!(
            overflow,
            Err(DeliveryError::CallbackGateCapacity { limit: 2 })
        ));
        drop(first);
        let third = registry.acquire(Some("session-a"), Some("call-2"))?;
        third.release()?;
        assert_eq!(registry.active_len()?, 1);
        drop(second);
        assert_eq!(registry.active_len()?, 0);
        Ok(())
    }

    #[test]
    fn withheld_output_is_final_and_later_transforms_never_run() {
        let mut pipeline = OutputWithholdPipeline::new(OutputSurface::TerminalOutput, "SECRET");
        let notice = match pipeline.withhold(Some("terminal"), "event delivery timed out") {
            OutputDisposition::Withheld(notice) => notice,
            other => panic!("terminal output was not withheld: {other:?}"),
        };
        assert!(notice.message().contains(
            "The output of this command was withheld because plugin 'terminal' could not inspect it"
        ));
        assert!(!notice.message().contains("SECRET"));

        let mut called = false;
        let after = pipeline.apply_transform(Some("later"), |_| {
            called = true;
            Ok(Some("replacement".to_owned()))
        });
        assert!(!called);
        assert_eq!(
            after,
            OutputDisposition::Withheld(WithheldNotice::clone(&notice))
        );
        assert_eq!(pipeline.transform_count(), 0);

        let replaced = pipeline.withhold(Some("other"), "different reason");
        assert_eq!(replaced, OutputDisposition::Withheld(notice));
        assert!(pipeline.is_withheld());

        let mut reply = OutputWithholdPipeline::new(OutputSurface::Reply, "SECRET");
        match reply.withhold(Some("reply"), "event delivery timed out") {
            OutputDisposition::Withheld(notice) => {
                assert!(notice.message().contains(
                    "This reply was withheld because plugin 'reply' could not inspect it"
                ));
            }
            other => panic!("reply was not withheld: {other:?}"),
        }

        let mut tool = OutputWithholdPipeline::new(OutputSurface::ToolResult, "SECRET");
        match tool.withhold(Some("scrub"), "event delivery timed out") {
            OutputDisposition::Withheld(notice) => assert!(notice.message().contains(
                "The tool ran, but its result was withheld because plugin 'scrub' could not inspect it"
            )),
            other => panic!("tool result was not withheld: {other:?}"),
        }
    }

    #[test]
    fn held_stream_reply_keeps_its_own_behavior() {
        let mut held =
            OutputWithholdPipeline::new(OutputSurface::Reply, "SECRET").with_hold_stream(true);
        assert!(!held.is_withheld());
        assert!(held.is_holding_stream());

        let mut invoked = false;
        let early = held.apply_transform(Some("reply"), |_| {
            invoked = true;
            Ok(Some("early".to_owned()))
        });
        assert!(matches!(early, OutputDisposition::HeldForStream(_)));
        assert!(!invoked);

        held.release_stream();
        let transformed = held.apply_transform(Some("reply"), |text| {
            invoked = true;
            Ok(Some(format!("{text}-transformed")))
        });
        assert!(invoked);
        assert_eq!(
            transformed,
            OutputDisposition::Deliver("SECRET-transformed".to_owned())
        );
        assert!(!held.is_withheld());
        assert_eq!(
            held.current(),
            OutputDisposition::Deliver("SECRET-transformed".to_owned())
        );
    }

    #[test]
    fn held_stream_withhold_is_latched_on_release_and_never_delivered() {
        let original = "uninspected reply text";
        let mut held =
            OutputWithholdPipeline::new(OutputSurface::Reply, original).with_hold_stream(true);
        let before_release = held.withhold(Some("policy"), "first policy failure");
        assert_eq!(
            before_release,
            OutputDisposition::HeldForStream(original.to_owned())
        );
        assert!(!held.is_withheld());
        let first_notice_is_kept = held.withhold(Some("later"), "later policy failure");
        assert_eq!(
            first_notice_is_kept,
            OutputDisposition::HeldForStream(original.to_owned())
        );

        held.release_stream();
        assert!(!held.is_holding_stream());
        assert!(held.is_withheld());
        let current = held.current();
        assert_ne!(current, OutputDisposition::Deliver(original.to_owned()));
        match &current {
            OutputDisposition::Withheld(notice) => {
                assert_eq!(notice.plugin_id(), Some("policy"));
                assert_eq!(notice.reason(), "first policy failure");
                assert!(!notice.message().contains(original));
            }
            other => panic!("latched policy failure was not withheld: {other:?}"),
        }

        let mut invoked = false;
        let after = held.apply_transform(Some("later"), |_| {
            invoked = true;
            Ok(Some("replacement".to_owned()))
        });
        assert!(!invoked);
        assert_eq!(after, current);
        assert_eq!(held.transform_count(), 0);
    }

    #[test]
    fn released_stream_reply_withholds_direct_and_policy_transform_failures() {
        let unscrubbed = "unscrubbed reply text";
        let mut direct =
            OutputWithholdPipeline::new(OutputSurface::Reply, unscrubbed).with_hold_stream(true);
        direct.release_stream();
        let direct_result = direct.withhold(Some("policy"), "policy inspection failed");
        match direct_result {
            OutputDisposition::Withheld(notice) => {
                assert!(!notice.message().contains(unscrubbed));
            }
            other => panic!("released reply was not withheld: {other:?}"),
        }
        assert!(direct.is_withheld());
        assert!(!direct.is_holding_stream());

        assert_eq!(HookKind::TransformReply.authority(), HookAuthority::Policy);
        let mut transformed =
            OutputWithholdPipeline::new(OutputSurface::Reply, unscrubbed).with_hold_stream(true);
        transformed.release_stream();
        let failed = transformed.apply_transform(Some("policy"), |_| {
            Err(DeliveryError::EventDeliveryTimedOut {
                reason: "policy transform failed".to_owned(),
            })
        });
        match failed {
            OutputDisposition::Withheld(notice) => {
                assert!(!notice.message().contains(unscrubbed));
            }
            other => panic!("failed policy transform released unscrubbed output: {other:?}"),
        }
        assert!(transformed.is_withheld());
        assert_eq!(transformed.transform_count(), 1);
    }

    #[test]
    fn event_value_conversion_refuses_raw_bytes_outside_model_fields() -> DeliveryResult<()> {
        let event = object(vec![(
            "payload",
            object(vec![("bytes", SdkValue::Bytes(vec![1, 2, 3]))]),
        )]);
        let result = project_sdk_event(event, ProjectionLimits::default());
        assert!(matches!(result, Err(DeliveryError::RawBytesUnsupported)));

        let value = SdkValue::from(&json!({"ok": true, "n": 3}));
        assert_eq!(value.to_json_value()?, json!({"ok": true, "n": 3}));
        Ok(())
    }

    #[test]
    fn model_request_requires_messages_and_validates_preencoded_blobs() -> DeliveryResult<()> {
        let request = model_request_fixture()?;
        let empty = SdkValue::from(json!({}));
        let missing_messages =
            apply_model_request_replacement(&request, Some(&empty), ProjectionLimits::default());
        assert!(matches!(
            missing_messages,
            Err(DeliveryError::InvalidMiddlewareReplacement { .. })
        ));

        let malformed = ModelRequestPayload::from_json(&json!({
            "messages": [{
                "content": [{
                    "image": {"source": {"bytes": "not-valid-base64!"}}
                }]
            }]
        }))?;
        let projected = project_model_request_for_plugin(&malformed, ProjectionLimits::default());
        assert!(matches!(
            projected,
            Err(DeliveryError::InvalidBase64 { field }) if field == IMAGE_BYTES_FIELD
        ));
        Ok(())
    }
}
