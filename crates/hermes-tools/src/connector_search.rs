//! Hosted connector search merge semantics.
//!
//! A gateway search reply is deliberately tolerant of new fields, but it must
//! never make an unreadable answer look like a definitive empty one. An absent
//! or null `tools` list is not `tools: []`, an omitted `schemas` map defaults to
//! an empty map only during entry lookup, and a group that names no query is
//! matched by position only when the whole batch lines up and no sibling group
//! echoes a different query.
//!
//! The merge logic is deterministic and performs no network request. It
//! cannot panic on hostile JSON: malformed wire values become deserialization
//! errors, a missing definition marks only its own query as degraded, and
//! usable sibling hits are kept.

#![forbid(unsafe_code)]
#![allow(clippy::similar_names)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::marker::PhantomData;

use serde::de::{Error as DeError, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::connector_read::{ConnectorSettings, vendor_slug_candidates};

/// Prefix carried by every model-facing hosted connector tool name.
pub const CONNECTOR_NAME_PREFIX: &str = "connectors__";

/// Maximum number of search queries one hosted search call may carry.
///
/// Matches the upstream `_MAX_QUERIES_PER_CALL` batch bound in
/// `tools/deferral.py`: the hosted gateway answers HTTP 502 for batches of
/// eight or more use cases, so every larger batch is rejected with an
/// explicit validation error before a request is sent.
pub const MAX_QUERIES_PER_CALL: usize = 7;
/// Maximum number of search queries one merge may process.
///
/// Kept equal to [`MAX_QUERIES_PER_CALL`] so the merge bound and the hosted
/// per-call bound can never drift apart.
pub const MAX_QUERIES: usize = MAX_QUERIES_PER_CALL;
/// Maximum number of result groups one gateway reply may carry.
pub const MAX_RESULTS: usize = 256;
/// Maximum number of slugs in one result list (`tools`, `relatedTools`, or `connectors`).
pub const MAX_SLUGS_PER_RESULT: usize = 256;
/// Maximum number of tool definitions one gateway reply may carry.
pub const MAX_SCHEMAS: usize = 512;
/// Maximum number of connected account rows one gateway reply may carry.
pub const MAX_CONNECTIONS: usize = 256;
/// Maximum number of known-connector rows one gateway reply may carry.
pub const MAX_KNOWN_CONNECTORS: usize = 256;
/// Maximum number of source status rows one gateway reply may carry.
pub const MAX_SOURCES: usize = 64;
/// Maximum number of slugs across every result group in one reply.
pub const MAX_TOTAL_SLUGS: usize = 4096;
/// Maximum accepted raw JSON size for one hosted connector search reply.
pub const MAX_SEARCH_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
/// Maximum number of top-level keys in one tool `inputSchema`.
const MAX_INPUT_SCHEMA_KEYS: usize = 256;
/// Maximum number of JSON nodes in one tool `inputSchema`.
const MAX_INPUT_SCHEMA_NODES: usize = 2048;
/// Maximum nesting depth in one tool `inputSchema`.
const MAX_INPUT_SCHEMA_DEPTH: usize = 16;

/// Failure returned when a query batch is larger than [`MAX_QUERIES`].
pub const QUERY_BATCH_TOO_LARGE: &str = "connector search query batch exceeds maximum size";

/// Maximum number of characters retained from untrusted text in a log field.
const MAX_LOG_TOKEN_CHARS: usize = 64;

/// Degraded label used when a hosted connector answer could not be read whole.
pub const CONNECTORS_DEGRADED: &str = "connectors";

/// Degraded label used when the vendor search reported its own failure.
pub const COMPOSIO_DEGRADED: &str = "composio";

/// Exact characters JavaScript `trim()` removes from an echoed query.
///
/// Python's default `strip()` would also remove U+0085 and U+001C through
/// U+001F, while keeping U+FEFF. Matching that broader set would let distinct
/// control characters silently alias a different query.
pub const QUERY_TRIM_CHARS: [char; 25] = [
    ' ', '\t', '\n', '\u{000B}', '\u{000C}', '\r', '\u{00A0}', '\u{1680}', '\u{2000}', '\u{2001}',
    '\u{2002}', '\u{2003}', '\u{2004}', '\u{2005}', '\u{2006}', '\u{2007}', '\u{2008}', '\u{2009}',
    '\u{200A}', '\u{2028}', '\u{2029}', '\u{202F}', '\u{205F}', '\u{3000}', '\u{FEFF}',
];

/// Trim one echoed query with exactly [`QUERY_TRIM_CHARS`].
///
/// U+0085 and U+001C through U+001F are intentionally preserved so a reply
/// that echoes a different control character cannot be accepted as this query.
#[must_use]
pub fn trim_query_echo(query: &str) -> &str {
    query.trim_matches(is_query_trim)
}

fn is_query_trim(character: char) -> bool {
    QUERY_TRIM_CHARS.contains(&character)
}

/// Compose the callable name for one hosted connector tool.
///
/// A definition may name its tool with or without the app prefix; both forms
/// compose to the same callable name.
#[must_use]
pub fn format_connector_name(connector: &str, tool: &str) -> String {
    let prefix = format!("{}_", connector.to_uppercase());
    let tool = tool.strip_prefix(prefix.as_str()).unwrap_or(tool);
    format!("{CONNECTOR_NAME_PREFIX}{connector}__{tool}")
}

/// Strict schema provenance accepted from the gateway.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ConnectorToolSource {
    /// Built-in connector definition.
    Native,
    /// Vendor definition.
    Composio,
}

fn default_connector_tool_source() -> ConnectorToolSource {
    ConnectorToolSource::Composio
}

/// One tool definition returned beside a hosted search reply.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConnectorToolSchema {
    /// Hosted app that owns the tool.
    pub connector: String,
    /// Tool slug the definition names, with or without the app prefix.
    ///
    /// The upstream wire model requires this field; missing or explicit null
    /// is a malformed definition, never an unnamed tool.
    pub tool: String,
    /// Human-readable description shown to the model.
    #[serde(default)]
    pub description: String,
    /// JSON Schema for the tool arguments.
    #[serde(
        default,
        alias = "input_schema",
        deserialize_with = "deserialize_input_schema"
    )]
    pub input_schema: Map<String, Value>,
    /// Whether the tool accepts a staged file input.
    #[serde(
        default,
        alias = "file_downloadable",
        skip_serializing_if = "Option::is_none"
    )]
    pub file_downloadable: Option<bool>,
    /// Schema provenance; omitted defaults to [`ConnectorToolSource::Composio`].
    #[serde(default = "default_connector_tool_source")]
    pub source: ConnectorToolSource,
    /// Optional search hint supplied by the gateway.
    #[serde(
        default,
        alias = "search_hint",
        skip_serializing_if = "Option::is_none"
    )]
    pub search_hint: Option<String>,
    /// Optional display name supplied by the gateway.
    #[serde(
        default,
        alias = "display_name",
        skip_serializing_if = "Option::is_none"
    )]
    pub display_name: Option<String>,
}

/// One result group from a hosted connector search reply.
///
/// Correlate groups by position, never by the wire `index`. An absent
/// `use_case` is [`None`]; an explicit JSON null is rejected during
/// deserialization because it is not the same thing as an absent echo.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConnectorSearchResult {
    /// Wire position hint. Correlation is strictly positional and never uses it.
    pub index: i64,
    /// Echo of the query this group answers, when the gateway echoes one.
    #[serde(
        default,
        alias = "use_case",
        deserialize_with = "deserialize_optional_use_case",
        skip_serializing_if = "Option::is_none"
    )]
    pub use_case: Option<String>,
    /// Tool slugs in this group; absent or null is not the same thing as an empty list.
    #[serde(
        default,
        deserialize_with = "deserialize_optional_tool_slugs",
        skip_serializing_if = "Option::is_none"
    )]
    pub tools: Option<Vec<String>>,
    /// Related slugs the gateway suggests beside the results; absent is not empty.
    #[serde(
        default,
        alias = "related_tools",
        deserialize_with = "deserialize_optional_related_slugs",
        skip_serializing_if = "Option::is_none"
    )]
    pub related_tools: Option<Vec<String>>,
    /// Connector names this group says it drew from.
    #[serde(default, deserialize_with = "deserialize_result_connectors")]
    pub connectors: Vec<String>,
    /// Per-group vendor failure, if the gateway reported one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

fn deserialize_optional_use_case<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let Some(value) = Option::<String>::deserialize(deserializer)? else {
        return Err(serde::de::Error::custom(
            "useCase must be a string when present",
        ));
    };
    Ok(Some(value))
}

/// One connected account row from a hosted search reply.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConnectorConnection {
    /// Hosted app slug.
    pub connector: String,
    /// Whether the account is connected, when the gateway says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connected: Option<bool>,
    /// Human-readable account description.
    #[serde(default)]
    pub description: String,
    /// Optional display name for the app.
    #[serde(
        default,
        alias = "display_name",
        skip_serializing_if = "Option::is_none"
    )]
    pub display_name: Option<String>,
}

/// A known connector, which the wire may send as a bare name or a row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ConnectorKnown {
    /// A bare connector slug.
    Name(String),
    /// A connected account row.
    Row(ConnectorConnection),
}

/// One source status from a hosted search reply.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConnectorSearchSourceStatus {
    /// Source state; only the exact value `ok` counts as healthy.
    pub status: String,
    /// Optional machine-readable source code.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

/// A hosted connector search reply.
///
/// Unknown fields are ignored so a newer gateway can add data without making
/// an otherwise usable reply unreadable. The `schemas` map remains [`None`]
/// when the field is absent or renamed; the merge treats an omitted map as an
/// empty definition set, while an explicit null is rejected as unreadable.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[allow(clippy::manual_non_exhaustive)]
#[serde(rename_all = "camelCase")]
pub struct ConnectorSearchResponse {
    /// Result groups in the order the gateway returned them.
    #[serde(default, deserialize_with = "deserialize_results")]
    pub results: Vec<ConnectorSearchResult>,
    /// Tool definitions keyed by slug, or [`None`] when the field is absent.
    #[serde(
        default,
        deserialize_with = "deserialize_optional_schemas",
        skip_serializing_if = "Option::is_none"
    )]
    pub schemas: Option<BTreeMap<String, ConnectorToolSchema>>,
    /// Per-source status rows in wire insertion order.
    #[serde(
        default,
        deserialize_with = "deserialize_sources",
        serialize_with = "serialize_sources"
    )]
    pub sources: Vec<(String, ConnectorSearchSourceStatus)>,
    /// Connectors the gateway knows about.
    #[serde(
        default,
        alias = "known_connectors",
        deserialize_with = "deserialize_known_connectors"
    )]
    pub known_connectors: Vec<ConnectorKnown>,
    /// Connected account rows.
    #[serde(default, deserialize_with = "deserialize_connections")]
    pub connections: Vec<ConnectorConnection>,
    /// Rejects any top-level `error` key, including an explicit JSON null.
    #[serde(
        default,
        rename = "error",
        deserialize_with = "reject_top_level_error",
        skip_serializing
    )]
    _reject_error: (),
}

/// Parse one hosted connector search reply from its raw JSON text.
///
/// Parsing the text directly (never through [`serde_json::Value`]) lets the
/// `sources` visitor reject duplicate keys and preserve the exact wire
/// insertion order of every source row. Unknown fields are tolerated; required
/// wire fields (`index`, `tool`) must be present and non-null. An explicit JSON
/// null for `useCase`, `relatedTools`, or `schemas` is rejected, while `tools`
/// accepts both an absent key and explicit null as [`None`]. Oversized
/// collections are rejected before they can amplify memory.
pub fn parse_connector_search_response(
    raw: &str,
) -> Result<ConnectorSearchResponse, serde_json::Error> {
    if raw.len() > MAX_SEARCH_RESPONSE_BYTES {
        return Err(<serde_json::Error as serde::de::Error>::custom(
            "connector search reply exceeds the maximum byte size",
        ));
    }
    let response: ConnectorSearchResponse = serde_json::from_str(raw)?;
    if let Err(reason) = validate_response_bounds(&response) {
        return Err(<serde_json::Error as serde::de::Error>::custom(reason));
    }
    Ok(response)
}

fn reject_top_level_error<'de, D>(deserializer: D) -> Result<(), D::Error>
where
    D: Deserializer<'de>,
{
    use serde::de::IgnoredAny;

    let _: IgnoredAny = IgnoredAny::deserialize(deserializer)?;
    Err(D::Error::custom(
        "connector search reply must not contain a top-level error field",
    ))
}

struct JsonBudget {
    nodes: usize,
    depth: usize,
}

impl JsonBudget {
    fn bump<E>(&mut self) -> Result<(), E>
    where
        E: DeError,
    {
        self.nodes = self
            .nodes
            .checked_add(1)
            .ok_or_else(|| E::custom("inputSchema node count overflowed"))?;
        if self.nodes > MAX_INPUT_SCHEMA_NODES {
            return Err(E::custom("inputSchema exceeds the maximum node count"));
        }
        Ok(())
    }

    fn enter<E>(&mut self) -> Result<(), E>
    where
        E: DeError,
    {
        self.depth += 1;
        if self.depth > MAX_INPUT_SCHEMA_DEPTH {
            return Err(E::custom("inputSchema exceeds the maximum nesting depth"));
        }
        Ok(())
    }

    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
}

struct BoundedJsonSeed<'a> {
    budget: &'a mut JsonBudget,
}

impl<'de> serde::de::DeserializeSeed<'de> for BoundedJsonSeed<'_> {
    type Value = Value;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(BoundedJsonVisitor {
            budget: self.budget,
        })
    }
}

struct BoundedJsonVisitor<'a> {
    budget: &'a mut JsonBudget,
}

impl<'de> Visitor<'de> for BoundedJsonVisitor<'_> {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a bounded JSON value")
    }

    fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E>
    where
        E: DeError,
    {
        self.budget.bump()?;
        Ok(Value::Bool(value))
    }

    fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E>
    where
        E: DeError,
    {
        self.budget.bump()?;
        Ok(Value::Number(value.into()))
    }

    fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E>
    where
        E: DeError,
    {
        self.budget.bump()?;
        Ok(Value::Number(value.into()))
    }

    fn visit_f64<E>(self, value: f64) -> Result<Self::Value, E>
    where
        E: DeError,
    {
        self.budget.bump()?;
        serde_json::Number::from_f64(value)
            .map(Value::Number)
            .ok_or_else(|| E::custom("inputSchema contains a non-finite number"))
    }

    fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
    where
        E: DeError,
    {
        self.budget.bump()?;
        Ok(Value::String(value.to_owned()))
    }

    fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
    where
        E: DeError,
    {
        self.budget.bump()?;
        Ok(Value::String(value))
    }

    fn visit_none<E>(self) -> Result<Self::Value, E>
    where
        E: DeError,
    {
        self.budget.bump()?;
        Ok(Value::Null)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: DeError,
    {
        self.budget.bump()?;
        Ok(Value::Null)
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        self.budget.bump()?;
        self.budget.enter()?;
        let mut values = Vec::new();
        while let Some(value) = seq.next_element_seed(BoundedJsonSeed {
            budget: &mut *self.budget,
        })? {
            values.push(value);
        }
        self.budget.leave();
        Ok(Value::Array(values))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        self.budget.bump()?;
        self.budget.enter()?;
        let mut values = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            self.budget.bump()?;
            let value = map.next_value_seed(BoundedJsonSeed {
                budget: &mut *self.budget,
            })?;
            values.insert(key, value);
        }
        self.budget.leave();
        Ok(Value::Object(values))
    }
}

struct InputSchemaVisitor;

impl<'de> Visitor<'de> for InputSchemaVisitor {
    type Value = Map<String, Value>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an object with at most 256 keys")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        if map
            .size_hint()
            .is_some_and(|hint| hint > MAX_INPUT_SCHEMA_KEYS)
        {
            return Err(<A::Error as DeError>::custom(
                "inputSchema exceeds the maximum key count",
            ));
        }
        let mut budget = JsonBudget { nodes: 0, depth: 0 };
        let mut values = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            if values.len() == MAX_INPUT_SCHEMA_KEYS {
                return Err(<A::Error as DeError>::custom(
                    "inputSchema exceeds the maximum key count",
                ));
            }
            budget.bump::<A::Error>()?;
            let value = map.next_value_seed(BoundedJsonSeed {
                budget: &mut budget,
            })?;
            values.insert(key, value);
        }
        Ok(values)
    }
}

fn deserialize_input_schema<'de, D>(deserializer: D) -> Result<Map<String, Value>, D::Error>
where
    D: Deserializer<'de>,
{
    deserializer.deserialize_map(InputSchemaVisitor)
}

struct BoundedVecVisitor<T> {
    max: usize,
    field: &'static str,
    marker: PhantomData<fn() -> T>,
}

impl<'de, T> Visitor<'de> for BoundedVecVisitor<T>
where
    T: Deserialize<'de>,
{
    type Value = Vec<T>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "an array with at most {} entries for {}",
            self.max, self.field
        )
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        if seq.size_hint().is_some_and(|hint| hint > self.max) {
            return Err(<A::Error as DeError>::custom(format_args!(
                "{} exceeds the maximum of {} entries",
                self.field, self.max
            )));
        }
        let mut values = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(self.max));
        while let Some(value) = seq.next_element::<T>()? {
            if values.len() == self.max {
                return Err(<A::Error as DeError>::custom(format_args!(
                    "{} exceeds the maximum of {} entries",
                    self.field, self.max
                )));
            }
            values.push(value);
        }
        Ok(values)
    }
}

fn deserialize_bounded_vec<'de, D, T>(
    deserializer: D,
    max: usize,
    field: &'static str,
) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    deserializer.deserialize_seq(BoundedVecVisitor {
        max,
        field,
        marker: PhantomData,
    })
}

struct OptionalBoundedVecVisitor<T> {
    max: usize,
    field: &'static str,
    allow_null: bool,
    marker: PhantomData<fn() -> T>,
}

impl<'de, T> Visitor<'de> for OptionalBoundedVecVisitor<T>
where
    T: Deserialize<'de>,
{
    type Value = Option<Vec<T>>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.allow_null {
            write!(
                formatter,
                "an array or null with at most {} entries for {}",
                self.max, self.field
            )
        } else {
            write!(
                formatter,
                "a non-null array with at most {} entries for {}",
                self.max, self.field
            )
        }
    }

    fn visit_none<E>(self) -> Result<Self::Value, E>
    where
        E: DeError,
    {
        if self.allow_null {
            Ok(None)
        } else {
            Err(E::custom(format_args!("{} must not be null", self.field)))
        }
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: DeError,
    {
        if self.allow_null {
            Ok(None)
        } else {
            Err(E::custom(format_args!("{} must not be null", self.field)))
        }
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserialize_bounded_vec(deserializer, self.max, self.field).map(Some)
    }
}

fn deserialize_optional_bounded_vec<'de, D, T>(
    deserializer: D,
    max: usize,
    field: &'static str,
    allow_null: bool,
) -> Result<Option<Vec<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    deserializer.deserialize_option(OptionalBoundedVecVisitor {
        max,
        field,
        allow_null,
        marker: PhantomData,
    })
}

fn deserialize_optional_tool_slugs<'de, D>(deserializer: D) -> Result<Option<Vec<String>>, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_optional_bounded_vec(deserializer, MAX_SLUGS_PER_RESULT, "tools", true)
}

fn deserialize_optional_related_slugs<'de, D>(
    deserializer: D,
) -> Result<Option<Vec<String>>, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_optional_bounded_vec(deserializer, MAX_SLUGS_PER_RESULT, "relatedTools", false)
}

fn deserialize_result_connectors<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_bounded_vec(deserializer, MAX_SLUGS_PER_RESULT, "connectors")
}

struct BoundedMapVisitor<K, V> {
    max: usize,
    field: &'static str,
    marker: PhantomData<fn() -> (K, V)>,
}

impl<'de, K, V> Visitor<'de> for BoundedMapVisitor<K, V>
where
    K: Deserialize<'de> + Ord,
    V: Deserialize<'de>,
{
    type Value = BTreeMap<K, V>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "an object with at most {} entries for {}",
            self.max, self.field
        )
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        if map.size_hint().is_some_and(|hint| hint > self.max) {
            return Err(<A::Error as DeError>::custom(format_args!(
                "{} exceeds the maximum of {} entries",
                self.field, self.max
            )));
        }
        let mut values = BTreeMap::new();
        while let Some(key) = map.next_key::<K>()? {
            if values.len() == self.max {
                return Err(<A::Error as DeError>::custom(format_args!(
                    "{} exceeds the maximum of {} entries",
                    self.field, self.max
                )));
            }
            if values.contains_key(&key) {
                return Err(<A::Error as DeError>::custom(format_args!(
                    "{} contains a duplicate key",
                    self.field
                )));
            }
            let value = map.next_value::<V>()?;
            values.insert(key, value);
        }
        Ok(values)
    }
}

fn deserialize_bounded_map<'de, D, K, V>(
    deserializer: D,
    max: usize,
    field: &'static str,
) -> Result<BTreeMap<K, V>, D::Error>
where
    D: Deserializer<'de>,
    K: Deserialize<'de> + Ord,
    V: Deserialize<'de>,
{
    deserializer.deserialize_map(BoundedMapVisitor {
        max,
        field,
        marker: PhantomData,
    })
}

struct OptionalBoundedMapVisitor<K, V> {
    max: usize,
    field: &'static str,
    marker: PhantomData<fn() -> (K, V)>,
}

impl<'de, K, V> Visitor<'de> for OptionalBoundedMapVisitor<K, V>
where
    K: Deserialize<'de> + Ord,
    V: Deserialize<'de>,
{
    type Value = Option<BTreeMap<K, V>>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "a non-null object with at most {} entries for {}",
            self.max, self.field
        )
    }

    fn visit_none<E>(self) -> Result<Self::Value, E>
    where
        E: DeError,
    {
        Err(E::custom(format_args!("{} must not be null", self.field)))
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: DeError,
    {
        Err(E::custom(format_args!("{} must not be null", self.field)))
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserialize_bounded_map(deserializer, self.max, self.field).map(Some)
    }
}

fn deserialize_optional_schemas<'de, D>(
    deserializer: D,
) -> Result<Option<BTreeMap<String, ConnectorToolSchema>>, D::Error>
where
    D: Deserializer<'de>,
{
    deserializer.deserialize_option(OptionalBoundedMapVisitor {
        max: MAX_SCHEMAS,
        field: "schemas",
        marker: PhantomData,
    })
}

struct ResultsVisitor;

impl<'de> Visitor<'de> for ResultsVisitor {
    type Value = Vec<ConnectorSearchResult>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "an array with at most {MAX_RESULTS} results and {MAX_TOTAL_SLUGS} slugs"
        )
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        if seq.size_hint().is_some_and(|hint| hint > MAX_RESULTS) {
            return Err(<A::Error as DeError>::custom(format_args!(
                "results exceeds the maximum of {MAX_RESULTS} entries"
            )));
        }
        let mut results = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(MAX_RESULTS));
        let mut total_slugs = 0usize;
        while let Some(result) = seq.next_element::<ConnectorSearchResult>()? {
            if results.len() == MAX_RESULTS {
                return Err(<A::Error as DeError>::custom(format_args!(
                    "results exceeds the maximum of {MAX_RESULTS} entries"
                )));
            }
            let tools = result.tools.as_ref().map_or(0, Vec::len);
            let related = result.related_tools.as_ref().map_or(0, Vec::len);
            let connectors = result.connectors.len();
            total_slugs = total_slugs
                .checked_add(tools)
                .and_then(|total| total.checked_add(related))
                .and_then(|total| total.checked_add(connectors))
                .ok_or_else(|| <A::Error as DeError>::custom("total slug count overflowed"))?;
            if total_slugs > MAX_TOTAL_SLUGS {
                return Err(<A::Error as DeError>::custom(format_args!(
                    "total slug count exceeds {MAX_TOTAL_SLUGS}"
                )));
            }
            results.push(result);
        }
        Ok(results)
    }
}

fn deserialize_results<'de, D>(deserializer: D) -> Result<Vec<ConnectorSearchResult>, D::Error>
where
    D: Deserializer<'de>,
{
    deserializer.deserialize_seq(ResultsVisitor)
}

fn deserialize_known_connectors<'de, D>(deserializer: D) -> Result<Vec<ConnectorKnown>, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_bounded_vec(deserializer, MAX_KNOWN_CONNECTORS, "knownConnectors")
}

fn deserialize_connections<'de, D>(deserializer: D) -> Result<Vec<ConnectorConnection>, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_bounded_vec(deserializer, MAX_CONNECTIONS, "connections")
}

struct SourcesVisitor;

impl<'de> Visitor<'de> for SourcesVisitor {
    type Value = Vec<(String, ConnectorSearchSourceStatus)>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "an object with at most {MAX_SOURCES} source entries"
        )
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        if map.size_hint().is_some_and(|hint| hint > MAX_SOURCES) {
            return Err(<A::Error as DeError>::custom(format_args!(
                "sources exceeds the maximum of {MAX_SOURCES} entries"
            )));
        }
        let mut sources = Vec::new();
        let mut seen = BTreeSet::new();
        while let Some(name) = map.next_key::<String>()? {
            if sources.len() == MAX_SOURCES {
                return Err(<A::Error as DeError>::custom(format_args!(
                    "sources exceeds the maximum of {MAX_SOURCES} entries"
                )));
            }
            if !seen.insert(name.clone()) {
                return Err(<A::Error as DeError>::custom(format_args!(
                    "sources contains a duplicate key"
                )));
            }
            let status = map.next_value::<ConnectorSearchSourceStatus>()?;
            sources.push((name, status));
        }
        Ok(sources)
    }
}

fn deserialize_sources<'de, D>(
    deserializer: D,
) -> Result<Vec<(String, ConnectorSearchSourceStatus)>, D::Error>
where
    D: Deserializer<'de>,
{
    deserializer.deserialize_map(SourcesVisitor)
}

fn serialize_sources<S>(
    sources: &[(String, ConnectorSearchSourceStatus)],
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    use serde::ser::SerializeMap as _;

    let mut map = serializer.serialize_map(Some(sources.len()))?;
    for (name, status) in sources {
        map.serialize_entry(name, status)?;
    }
    map.end()
}

fn validate_response_bounds(hits: &ConnectorSearchResponse) -> Result<(), &'static str> {
    if hits.results.len() > MAX_RESULTS {
        return Err("results exceeds MAX_RESULTS");
    }
    if hits
        .schemas
        .as_ref()
        .is_some_and(|schemas| schemas.len() > MAX_SCHEMAS)
    {
        return Err("schemas exceeds MAX_SCHEMAS");
    }
    if hits.connections.len() > MAX_CONNECTIONS {
        return Err("connections exceeds MAX_CONNECTIONS");
    }
    if hits.known_connectors.len() > MAX_KNOWN_CONNECTORS {
        return Err("knownConnectors exceeds MAX_KNOWN_CONNECTORS");
    }
    if hits.sources.len() > MAX_SOURCES {
        return Err("sources exceeds MAX_SOURCES");
    }
    let mut total_slugs = 0usize;
    for result in &hits.results {
        let tools = result.tools.as_ref().map_or(0, Vec::len);
        let related = result.related_tools.as_ref().map_or(0, Vec::len);
        let connectors = result.connectors.len();
        if tools > MAX_SLUGS_PER_RESULT
            || related > MAX_SLUGS_PER_RESULT
            || connectors > MAX_SLUGS_PER_RESULT
        {
            return Err("a result slug list exceeds MAX_SLUGS_PER_RESULT");
        }
        total_slugs = total_slugs
            .checked_add(tools)
            .and_then(|total| total.checked_add(related))
            .and_then(|total| total.checked_add(connectors))
            .ok_or("total slug count overflowed")?;
        if total_slugs > MAX_TOTAL_SLUGS {
            return Err("total slug count exceeds MAX_TOTAL_SLUGS");
        }
    }
    Ok(())
}

/// Replace control characters and invisible separators before logging.
///
/// Mirrors the unsafe-character filter used for connector read errors so line
/// separators, bidi controls, and other format characters cannot forge log lines.
fn is_unsafe_log_character(character: char) -> bool {
    character.is_control()
        || matches!(
            character,
            '\u{0085}'
                | '\u{061C}'
                | '\u{200E}'..='\u{200F}'
                | '\u{2028}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
                | '\u{FEFF}'
        )
}

/// Sanitize one untrusted token and bound it before logging.
fn sanitize_log_token(value: &str) -> String {
    let mut sanitized = String::new();
    let mut truncated = false;
    for (index, character) in value.chars().enumerate() {
        if index == MAX_LOG_TOKEN_CHARS {
            truncated = true;
            break;
        }
        sanitized.push(if is_unsafe_log_character(character) {
            '_'
        } else {
            character
        });
    }
    if truncated {
        while sanitized.chars().count() > MAX_LOG_TOKEN_CHARS - 3 {
            sanitized.pop();
        }
        sanitized.push_str("...");
    }
    sanitized
}

/// One callable tool resolved from a hosted connector search group.
#[derive(Debug, Clone, PartialEq)]
pub struct ConnectorToolEntry {
    /// Composed callable name (`connectors__<app>__<TOOL>`).
    pub name: String,
    /// Lowercase hosted app slug.
    pub connector: String,
    /// Human-readable description.
    pub description: String,
    /// JSON Schema for the tool arguments.
    pub parameters: Value,
    /// Whether the tool accepts a staged file input.
    pub file_downloadable: Option<bool>,
    /// Schema provenance, `composio` when the gateway omitted it.
    pub source: String,
    /// Whether search may treat this tool semantically.
    pub semantic: bool,
    /// Display name, empty when the gateway omitted it.
    pub display_name: String,
    /// Search hint, empty when the gateway omitted it.
    pub search_hint: String,
}

/// One service row attached to a search group.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ConnectorService {
    /// Lowercase connector slug.
    pub name: String,
    /// Display name, empty when the gateway omitted it.
    pub display_name: String,
    /// Connection state, when the gateway reported one.
    pub connected: Option<bool>,
}

/// Resolved hits and degradation labels for one query.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ConnectorGroup {
    /// Callable tools resolved for this query.
    pub entries: Vec<ConnectorToolEntry>,
    /// Services discovered beside the batch.
    pub services: BTreeSet<ConnectorService>,
    /// Degradation labels, empty when the group answered completely.
    pub degraded: Vec<String>,
}

impl ConnectorGroup {
    /// Construct the degraded group used when one query has no readable hosted answer.
    #[must_use]
    pub fn degraded_connectors() -> Self {
        Self {
            entries: Vec::new(),
            services: BTreeSet::new(),
            degraded: vec![CONNECTORS_DEGRADED.to_owned()],
        }
    }

    /// Whether this group reports the hosted connector leg as incomplete.
    #[must_use]
    pub fn is_connectors_degraded(&self) -> bool {
        self.degraded
            .iter()
            .any(|label| label == CONNECTORS_DEGRADED)
    }
}

/// Groups to report when a hosted search reply could not be parsed at all.
///
/// The result is capped at [`MAX_QUERIES`] so a caller cannot amplify memory
/// by asking for an unbounded number of degraded groups.
#[must_use]
pub fn unavailable_connector_groups(query_count: usize) -> Vec<ConnectorGroup> {
    vec![ConnectorGroup::degraded_connectors(); query_count.min(MAX_QUERIES)]
}

/// Merge one parsed hosted search reply into one group per query.
///
/// Disabled apps are filtered first. The filter never turns an absent `tools`
/// list, `relatedTools` list, or `schemas` map into a different value. An omitted
/// `schemas` map is treated as empty during entry lookup; an absent or null
/// `tools` list, a missing definition, or a disagreeing name degrades only its
/// own query while every usable sibling definition is kept.
///
/// A query batch larger than [`MAX_QUERIES`] is rejected instead of being
/// silently truncated, so the returned group count always matches the request.
pub fn search_connectors(
    queries: &[String],
    hits: &ConnectorSearchResponse,
    disabled_connectors: &BTreeSet<String>,
) -> Result<Vec<ConnectorGroup>, &'static str> {
    if queries.len() > MAX_QUERIES {
        return Err(QUERY_BATCH_TOO_LARGE);
    }
    if validate_response_bounds(hits).is_err() {
        return Ok(unavailable_connector_groups(queries.len()));
    }
    let disabled = normalized_disabled(disabled_connectors);
    if disabled.is_empty() {
        return Ok(merge_search_response(queries, hits, &disabled));
    }
    let mut masked = hits.clone();
    mask_disabled_with_off(&mut masked, &disabled);
    Ok(merge_search_response(queries, &masked, &disabled))
}

/// Parse one hosted search reply from raw JSON text and merge it into one
/// group per query.
///
/// The raw text is deserialized directly so duplicate `sources` keys are
/// rejected and source insertion order reaches the merge unchanged. A reply
/// that cannot be parsed is treated exactly like a hosted failure:
/// every query is marked [`CONNECTORS_DEGRADED`] and the returned flag is
/// `true`. Pass that flag to [`tool_search_metric_outcome`] so an unreadable
/// reply is reported as `connector_unavailable`, never `no_hits`.
pub fn search_connectors_from_reply(
    queries: &[String],
    raw: &str,
    disabled_connectors: &BTreeSet<String>,
) -> Result<(Vec<ConnectorGroup>, bool), &'static str> {
    if queries.len() > MAX_QUERIES {
        return Err(QUERY_BATCH_TOO_LARGE);
    }
    if let Ok(response) = parse_connector_search_response(raw) {
        let groups = search_connectors(queries, &response, disabled_connectors)?;
        Ok((groups, false))
    } else {
        tracing::warn!("hosted connector search reply could not be read");
        Ok((unavailable_connector_groups(queries.len()), true))
    }
}

fn clear_hosted_entries(hits: &mut ConnectorSearchResponse) {
    hits.results.clear();
    if let Some(schemas) = hits.schemas.as_mut() {
        schemas.clear();
    }
    hits.connections.clear();
    hits.known_connectors.clear();
    hits.sources.clear();
}

/// Filter every disabled hosted app out of one search reply.
///
/// The absent-versus-empty distinction is preserved for `tools`,
/// `relatedTools`, and `schemas`, including while a nonempty disable list is
/// being applied. A reply that exceeds the response bounds is cleared and
/// reported as an error so no unusable entry can survive the filter.
pub fn mask_disabled_apps(
    hits: &mut ConnectorSearchResponse,
    disabled_connectors: &BTreeSet<String>,
) -> Result<(), &'static str> {
    if validate_response_bounds(hits).is_err() {
        clear_hosted_entries(hits);
        return Err("connector search reply exceeds response bounds");
    }
    let disabled = normalized_disabled(disabled_connectors);
    if disabled.is_empty() {
        return Ok(());
    }
    mask_disabled_with_off(hits, &disabled);
    Ok(())
}

/// Filter every disabled hosted app using the active profile's connector settings.
///
/// The same absent-versus-empty preservation as [`mask_disabled_apps`] applies.
/// When the hosted surface is globally disabled the reply is cleared, even when
/// the per-profile disable list is empty.
pub fn mask_disabled_settings(
    hits: &mut ConnectorSearchResponse,
    settings: &ConnectorSettings,
) -> Result<(), &'static str> {
    if !settings.enabled {
        clear_hosted_entries(hits);
        return Ok(());
    }
    mask_disabled_apps(hits, &settings.disabled_connectors)
}

fn normalized_disabled(disabled: &BTreeSet<String>) -> BTreeSet<String> {
    disabled
        .iter()
        .map(|name| name.trim().to_lowercase())
        .filter(|name| !name.is_empty())
        .collect()
}

fn mask_disabled_with_off(hits: &mut ConnectorSearchResponse, off: &BTreeSet<String>) {
    let mut hidden = BTreeSet::new();
    let mut known = off.clone();
    if let Some(schemas) = hits.schemas.as_mut() {
        for (slug, schema) in schemas.iter() {
            let connector = schema.connector.trim().to_lowercase();
            if connector.is_empty() {
                continue;
            }
            known.insert(connector.clone());
            if off.contains(&connector) {
                hidden.insert(slug.clone());
            }
        }
        schemas.retain(|_, schema| !off.contains(&schema.connector.trim().to_lowercase()));
    }
    for result in &hits.results {
        for connector in &result.connectors {
            let connector = connector.trim().to_lowercase();
            if !connector.is_empty() {
                known.insert(connector);
            }
        }
    }
    let mut known_prefixes: Vec<(String, String, bool)> = known
        .into_iter()
        .filter(|name| !name.is_empty())
        .map(|name| {
            let disabled = off.contains(&name);
            let prefix = format!("{}_", name.to_uppercase());
            (name, prefix, disabled)
        })
        .collect();
    // Longest prefix first, then a stable spelling tie-break. Only the single
    // longest matching owner decides whether a slug is disabled: a disabled
    // `slack` must never hide an enabled `slack_pro`'s `SLACK_PRO_SEND`.
    known_prefixes.sort_by(|left, right| {
        right
            .1
            .chars()
            .count()
            .cmp(&left.1.chars().count())
            .then_with(|| right.2.cmp(&left.2))
            .then_with(|| left.1.cmp(&right.1))
            .then_with(|| left.0.cmp(&right.0))
    });
    let off_slug = |slug: &str| {
        if hidden.contains(slug) {
            return true;
        }
        let upper = slug.to_uppercase();
        known_prefixes
            .iter()
            .find(|(_, prefix, _)| upper.starts_with(prefix.as_str()))
            .is_some_and(|(_, _, disabled)| *disabled)
    };
    for result in &mut hits.results {
        if let Some(tools) = result.tools.as_mut() {
            tools.retain(|slug| !off_slug(slug.as_str()));
        }
        if let Some(related) = result.related_tools.as_mut() {
            related.retain(|slug| !off_slug(slug.as_str()));
        }
        result
            .connectors
            .retain(|connector| !off.contains(&connector.trim().to_lowercase()));
    }
    hits.connections
        .retain(|row| !off.contains(&row.connector.trim().to_lowercase()));
    hits.known_connectors.retain(|known| match known {
        ConnectorKnown::Name(name) => !off.contains(&name.trim().to_lowercase()),
        ConnectorKnown::Row(row) => !off.contains(&row.connector.trim().to_lowercase()),
    });
}

fn connector_services(
    hits: &ConnectorSearchResponse,
    off: &BTreeSet<String>,
) -> BTreeSet<ConnectorService> {
    let mut services = BTreeSet::new();
    for known in &hits.known_connectors {
        match known {
            ConnectorKnown::Name(name) => {
                if let Some(service) = service_from_parts(name, "", None, off) {
                    services.insert(service);
                }
            }
            ConnectorKnown::Row(row) => {
                if let Some(service) = service_from_parts(
                    &row.connector,
                    row.display_name.as_deref().unwrap_or_default(),
                    row.connected,
                    off,
                ) {
                    services.insert(service);
                }
            }
        }
    }
    for row in &hits.connections {
        if let Some(service) = service_from_parts(
            &row.connector,
            row.display_name.as_deref().unwrap_or_default(),
            row.connected,
            off,
        ) {
            services.insert(service);
        }
    }
    services
}

fn service_from_parts(
    connector: &str,
    display_name: &str,
    connected: Option<bool>,
    off: &BTreeSet<String>,
) -> Option<ConnectorService> {
    let name = connector.trim().to_lowercase();
    if name.is_empty() || off.contains(&name) {
        return None;
    }
    Some(ConnectorService {
        name,
        display_name: display_name.to_owned(),
        connected,
    })
}

fn merge_search_response(
    queries: &[String],
    hits: &ConnectorSearchResponse,
    off: &BTreeSet<String>,
) -> Vec<ConnectorGroup> {
    if queries.len() > MAX_QUERIES || validate_response_bounds(hits).is_err() {
        return unavailable_connector_groups(queries.len());
    }
    let services = connector_services(hits, off);
    let failures: Vec<String> = hits
        .sources
        .iter()
        .filter(|(_, source)| source.status != "ok")
        .map(|(name, _)| name.clone())
        .collect();
    let answers: Vec<Option<bool>> = hits
        .results
        .iter()
        .zip(queries.iter())
        .map(|(group, query)| echo_answer(group, query))
        .collect();
    // A group that echoes nothing is known only by position: every query
    // needs a group, none may echo another query, and no other group may
    // contradict the batch.
    let positional = hits.results.len() == queries.len() && !answers.contains(&Some(false));
    let mut groups = vec![ConnectorGroup::degraded_connectors(); queries.len()];
    for (index, answered) in answers.iter().enumerate() {
        let accepted = (*answered).unwrap_or(positional);
        if !accepted {
            continue;
        }
        let Some(group) = hits.results.get(index) else {
            continue;
        };
        let slugs = group.tools.as_deref();
        let (entries, complete) = connector_entries(slugs.unwrap_or(&[]), hits.schemas.as_ref());
        let group_failed = group
            .error
            .as_deref()
            .is_some_and(|error| !error.is_empty());
        let mut degraded = if failures.is_empty() {
            if group_failed {
                vec![COMPOSIO_DEGRADED.to_owned()]
            } else {
                Vec::new()
            }
        } else {
            failures.clone()
        };
        if slugs.is_none() || !complete {
            degraded.push(CONNECTORS_DEGRADED.to_owned());
        }
        if let Some(slot) = groups.get_mut(index) {
            *slot = ConnectorGroup {
                entries,
                services: services.clone(),
                degraded,
            };
        }
    }
    groups
}

fn echo_answer(group: &ConnectorSearchResult, query: &str) -> Option<bool> {
    group
        .use_case
        .as_deref()
        .map(|echo| trim_query_echo(echo) == trim_query_echo(query))
}

fn has_unsafe_component(value: &str) -> bool {
    value.is_empty()
        || value.chars().any(|character| {
            character.is_whitespace() || character == '\u{FEFF}' || character.is_control()
        })
}

fn connector_entries(
    slugs: &[String],
    schemas: Option<&BTreeMap<String, ConnectorToolSchema>>,
) -> (Vec<ConnectorToolEntry>, bool) {
    let mut complete = true;
    let mut picked: Vec<(String, String, ConnectorToolEntry)> = Vec::new();
    let mut picked_index: HashMap<String, usize> = HashMap::new();
    for slug in slugs {
        if has_unsafe_component(slug) {
            complete = false;
            continue;
        }
        let Some(schema) = schemas.and_then(|schemas| schemas.get(slug)) else {
            complete = false;
            continue;
        };
        let raw_connector = schema.connector.as_str();
        if has_unsafe_component(raw_connector) || raw_connector.contains("__") {
            complete = false;
            continue;
        }
        let connector = raw_connector.to_lowercase();
        if has_unsafe_component(&schema.tool) {
            complete = false;
            continue;
        }
        let name = format_connector_name(&connector, slug);
        let Some(tool_part) = name.splitn(3, "__").nth(2) else {
            complete = false;
            continue;
        };
        if has_unsafe_component(tool_part) {
            complete = false;
            continue;
        }
        if format_connector_name(&connector, schema.tool.as_str()) != name {
            complete = false;
            continue;
        }
        let mut replace_at = None;
        if let Some(index) = picked_index.get(&name).copied() {
            let Some((_, prior_slug, _)) = picked.get(index) else {
                complete = false;
                continue;
            };
            if prior_slug.as_str() == slug.as_str() {
                continue;
            }
            let tool_part = name.splitn(3, "__").nth(2).unwrap_or_default();
            let [reaches, _] = vendor_slug_candidates(&connector, tool_part);
            tracing::warn!(
                connector = %sanitize_log_token(&connector),
                prior = %sanitize_log_token(prior_slug),
                slug = %sanitize_log_token(slug),
                composed = %sanitize_log_token(&name),
                reaches = %sanitize_log_token(&reaches),
                "connector vendor slugs both compose to one callable name"
            );
            if slug.as_str() != reaches.as_str() {
                continue;
            }
            replace_at = Some(index);
        }
        let entry = connector_entry(&name, &connector, schema);
        if let Some(index) = replace_at
            && let Some(slot) = picked.get_mut(index)
        {
            *slot = (name, slug.clone(), entry);
            continue;
        }
        picked_index.insert(name.clone(), picked.len());
        picked.push((name, slug.clone(), entry));
    }
    (
        picked.into_iter().map(|(_, _, entry)| entry).collect(),
        complete,
    )
}

fn connector_entry(
    name: &str,
    connector: &str,
    schema: &ConnectorToolSchema,
) -> ConnectorToolEntry {
    let (source, semantic) = match schema.source {
        ConnectorToolSource::Native => ("native".to_owned(), false),
        ConnectorToolSource::Composio => ("composio".to_owned(), true),
    };
    ConnectorToolEntry {
        name: name.to_owned(),
        connector: connector.to_owned(),
        description: schema.description.clone(),
        parameters: Value::Object(schema.input_schema.clone()),
        file_downloadable: schema.file_downloadable,
        source,
        semantic,
        display_name: schema.display_name.clone().unwrap_or_default(),
        search_hint: schema.search_hint.clone().unwrap_or_default(),
    }
}

/// Per-query outcome derived from resolved matches and degradation labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchRecordOutcome {
    /// At least one tool resolved.
    Found,
    /// No tool resolved, but the query's search was incomplete.
    Partial,
    /// No tool resolved and the query answered completely.
    NoMatches,
}

impl SearchRecordOutcome {
    /// Stable wire spelling used by the search result record.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Found => "found",
            Self::Partial => "partial",
            Self::NoMatches => "none",
        }
    }
}

/// Derive one query's outcome from its resolved match count and degradation.
#[must_use]
pub fn search_record_outcome(match_count: usize, degraded: &[String]) -> SearchRecordOutcome {
    if match_count > 0 {
        SearchRecordOutcome::Found
    } else if degraded.is_empty() {
        SearchRecordOutcome::NoMatches
    } else {
        SearchRecordOutcome::Partial
    }
}

/// One tool-search metric outcome row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolSearchMetricOutcome {
    /// At least one usable tool resolved.
    Hits,
    /// The search completed and resolved nothing.
    NoHits,
    /// The hosted connector leg was unavailable or unreadable.
    ConnectorUnavailable,
}

impl ToolSearchMetricOutcome {
    /// Stable metric spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hits => "hits",
            Self::NoHits => "no_hits",
            Self::ConnectorUnavailable => "connector_unavailable",
        }
    }
}

/// Decide the one metric outcome for a merged search call.
///
/// `usable_hits` is the number of distinct local and hosted tool names the
/// caller kept. An empty merged map accompanied by any group that degraded the
/// connector leg is `connector_unavailable`, never `no_hits`. A hosted failure
/// keeps that outcome even when local tools matched.
#[must_use]
pub fn tool_search_metric_outcome(
    hosted_failure: bool,
    usable_hits: usize,
    groups: &[ConnectorGroup],
) -> ToolSearchMetricOutcome {
    let unreadable = usable_hits == 0 && groups.iter().any(ConnectorGroup::is_connectors_degraded);
    if hosted_failure || unreadable {
        ToolSearchMetricOutcome::ConnectorUnavailable
    } else if usable_hits > 0 {
        ToolSearchMetricOutcome::Hits
    } else {
        ToolSearchMetricOutcome::NoHits
    }
}

/// Merged outcome of one hosted connector search batch.
///
/// The store ingests the `(groups, hosted_failure)` pair a transport produces
/// and always keeps the `groups.len() == queries.len()` invariant, so a
/// partial or failed hosted leg is reported as unavailable queries instead of
/// silently pretending every connector was searched.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ConnectorSearchStore {
    queries: Vec<String>,
    groups: Vec<ConnectorGroup>,
    hosted_failure: bool,
}

impl ConnectorSearchStore {
    /// Construct an empty store with nothing recorded.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one merged hosted search outcome.
    ///
    /// A group count that disagrees with the query count is replaced with one
    /// degraded group per query, so a truncated merge can never pass for a
    /// complete search.
    pub fn ingest(
        &mut self,
        queries: Vec<String>,
        groups: Vec<ConnectorGroup>,
        hosted_failure: bool,
    ) {
        self.queries = queries;
        self.hosted_failure = hosted_failure;
        self.groups = if groups.len() == self.queries.len() {
            groups
        } else {
            unavailable_connector_groups(self.queries.len())
        };
    }

    /// Whether the hosted leg failed to answer at all.
    #[must_use]
    pub fn hosted_failure(&self) -> bool {
        self.hosted_failure
    }

    /// Queries recorded in request order.
    #[must_use]
    pub fn queries(&self) -> &[String] {
        &self.queries
    }

    /// Merged groups, one per recorded query.
    #[must_use]
    pub fn groups(&self) -> &[ConnectorGroup] {
        &self.groups
    }

    /// Whether every recorded query answered completely.
    ///
    /// A reported hosted failure keeps the store incomplete even when the
    /// groups themselves carry no degradation labels.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        !self.hosted_failure
            && self
                .queries
                .iter()
                .zip(&self.groups)
                .all(|(_, group)| group.degraded.is_empty())
    }

    /// Recorded queries whose hosted answer is degraded or missing, in request
    /// order.
    #[must_use]
    pub fn unavailable_queries(&self) -> Vec<&str> {
        self.queries
            .iter()
            .zip(&self.groups)
            .filter(|(_, group)| !group.degraded.is_empty())
            .map(|(query, _)| query.as_str())
            .collect()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use serde_json::{Map, Value, json};

    use super::*;
    use crate::connector_read::ConnectorSettings;

    fn json_text(body: &Value) -> String {
        serde_json::to_string(body).expect("search fixture must serialize")
    }

    fn parse(body: &Value) -> ConnectorSearchResponse {
        parse_connector_search_response(&json_text(body)).expect("search fixture must parse")
    }

    fn queries(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    fn disabled(items: &[&str]) -> BTreeSet<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    fn gmail_schemas() -> Value {
        json!({
            "GMAIL_SEND_EMAIL": {
                "connector": "gmail",
                "tool": "GMAIL_SEND_EMAIL",
                "description": "Send an email"
            }
        })
    }

    fn entry_names(group: &ConnectorGroup) -> Vec<String> {
        group
            .entries
            .iter()
            .map(|entry| entry.name.clone())
            .collect()
    }

    fn degraded_names(group: &ConnectorGroup) -> Vec<&str> {
        group.degraded.iter().map(String::as_str).collect()
    }

    fn merge(
        query_list: &[String],
        hits: &ConnectorSearchResponse,
        disabled_connectors: &BTreeSet<String>,
    ) -> Vec<ConnectorGroup> {
        search_connectors(query_list, hits, disabled_connectors)
            .expect("bounded connector search must succeed")
    }

    fn from_reply(
        query_list: &[String],
        raw: &str,
        disabled_connectors: &BTreeSet<String>,
    ) -> (Vec<ConnectorGroup>, bool) {
        search_connectors_from_reply(query_list, raw, disabled_connectors)
            .expect("bounded connector reply must succeed")
    }

    fn schema_map(entries: &[(&str, Value)]) -> Value {
        let mut schemas = Map::new();
        for (slug, schema) in entries {
            schemas.insert((*slug).to_owned(), schema.clone());
        }
        Value::Object(schemas)
    }

    #[test]
    fn query_trim_matches_javascript_and_keeps_distinct_controls() {
        assert_eq!(QUERY_TRIM_CHARS.len(), 25);
        for character in QUERY_TRIM_CHARS {
            let raw = format!("{character}send mail{character}");
            assert_eq!(
                trim_query_echo(&raw),
                "send mail",
                "U+{:04X} must be trimmed",
                u32::from(character)
            );
        }
        for character in ['\u{0085}', '\u{001C}', '\u{001D}', '\u{001E}', '\u{001F}'] {
            let raw = format!("{character}send mail");
            assert_eq!(
                trim_query_echo(&raw),
                raw.as_str(),
                "U+{:04X} must stay significant",
                u32::from(character)
            );
        }
        assert_eq!(trim_query_echo("\u{FEFF}send mail"), "send mail");
        assert_eq!(trim_query_echo(" \t\r\nsend mail \t\r\n"), "send mail");
    }

    #[test]
    fn wire_keeps_absent_empty_and_blank_echoes_distinct() {
        let parsed = parse(&json!({
            "results": [
                {"index": 0, "tools": []},
                {"index": 1, "useCase": "", "tools": []},
                {"index": 2, "useCase": "send mail"}
            ],
            "schemas": {}
        }));
        assert_eq!(parsed.schemas, Some(BTreeMap::new()));
        assert_eq!(parsed.results[0].use_case, None);
        assert_eq!(parsed.results[0].tools, Some(Vec::new()));
        assert_eq!(parsed.results[1].use_case.as_deref(), Some(""));
        assert_eq!(parsed.results[1].tools, Some(Vec::new()));
        assert_eq!(parsed.results[2].use_case.as_deref(), Some("send mail"));
        assert_eq!(parsed.results[2].tools, None);

        let missing = parse(&json!({
            "results": [{"index": 0, "useCase": "send mail"}]
        }));
        assert!(missing.schemas.is_none());
        assert!(missing.results[0].tools.is_none());
        assert!(missing.results[0].related_tools.is_none());

        let snake_case = parse(&json!({
            "results": [{"index": 0, "use_case": "send mail", "tools": [], "related_tools": []}],
            "known_connectors": ["gmail"],
            "schemas": {
                "GMAIL_SEND_EMAIL": {
                    "connector": "gmail",
                    "tool": "GMAIL_SEND_EMAIL",
                    "input_schema": {"type": "object"},
                    "file_downloadable": true,
                    "search_hint": "mail",
                    "display_name": "Gmail"
                }
            }
        }));
        assert_eq!(snake_case.results[0].use_case.as_deref(), Some("send mail"));
        assert_eq!(snake_case.results[0].related_tools, Some(Vec::new()));
        assert_eq!(snake_case.known_connectors.len(), 1);
        let schema = snake_case
            .schemas
            .as_ref()
            .and_then(|schemas| schemas.get("GMAIL_SEND_EMAIL"))
            .expect("snake-case schema must parse");
        assert_eq!(schema.file_downloadable, Some(true));
        assert_eq!(schema.search_hint.as_deref(), Some("mail"));
        assert_eq!(schema.display_name.as_deref(), Some("Gmail"));

        let null_echo = parse_connector_search_response(&json_text(&json!({
            "results": [{"index": 0, "useCase": null, "tools": []}],
            "schemas": gmail_schemas()
        })));
        assert!(null_echo.is_err());
    }

    #[test]
    fn readable_reply_does_not_report_a_hosted_failure() {
        let (groups, hosted_failure) = from_reply(
            &queries(&["send mail"]),
            &json_text(&json!({
                "results": [{"index": 0, "useCase": "send mail", "tools": []}],
                "schemas": gmail_schemas()
            })),
            &BTreeSet::new(),
        );
        assert!(!hosted_failure);
        assert_eq!(groups[0].entries, Vec::new());
        assert_eq!(groups[0].degraded, Vec::<String>::new());
        assert_eq!(
            tool_search_metric_outcome(hosted_failure, 0, &groups),
            ToolSearchMetricOutcome::NoHits
        );
    }

    #[test]
    fn unreadable_replies_are_never_reported_as_no_hits() {
        struct Case {
            name: &'static str,
            group: Value,
            schemas_key: &'static str,
            outcome: SearchRecordOutcome,
            degraded: &'static [&'static str],
            metric: ToolSearchMetricOutcome,
        }

        let cases = [
            Case {
                name: "empty",
                group: json!({"index": 0, "useCase": "send mail", "tools": []}),
                schemas_key: "schemas",
                outcome: SearchRecordOutcome::NoMatches,
                degraded: &[],
                metric: ToolSearchMetricOutcome::NoHits,
            },
            Case {
                name: "schemas-renamed",
                group: json!({"index": 0, "useCase": "send mail", "tools": ["GMAIL_SEND_EMAIL"]}),
                schemas_key: "definitions",
                outcome: SearchRecordOutcome::Partial,
                degraded: &["connectors"],
                metric: ToolSearchMetricOutcome::ConnectorUnavailable,
            },
            Case {
                name: "schemas-omitted-with-empty-tools",
                group: json!({"index": 0, "useCase": "send mail", "tools": []}),
                schemas_key: "definitions",
                outcome: SearchRecordOutcome::NoMatches,
                degraded: &[],
                metric: ToolSearchMetricOutcome::NoHits,
            },
            Case {
                name: "tools-renamed",
                group: json!({"index": 0, "useCase": "send mail", "primaryTools": ["GMAIL_SEND_EMAIL"]}),
                schemas_key: "schemas",
                outcome: SearchRecordOutcome::Partial,
                degraded: &["connectors"],
                metric: ToolSearchMetricOutcome::ConnectorUnavailable,
            },
            Case {
                name: "other-query",
                group: json!({"index": 0, "useCase": "read mail", "tools": ["GMAIL_SEND_EMAIL"]}),
                schemas_key: "schemas",
                outcome: SearchRecordOutcome::Partial,
                degraded: &["connectors"],
                metric: ToolSearchMetricOutcome::ConnectorUnavailable,
            },
            Case {
                name: "distinct-control-character",
                group: json!({"index": 0, "useCase": "\u{0085}send mail", "tools": []}),
                schemas_key: "schemas",
                outcome: SearchRecordOutcome::Partial,
                degraded: &["connectors"],
                metric: ToolSearchMetricOutcome::ConnectorUnavailable,
            },
        ];

        for case in cases {
            let mut body = json!({"results": [case.group]});
            body[case.schemas_key] = gmail_schemas();
            let response = parse(&body);
            let groups = merge(&queries(&["send mail"]), &response, &disabled(&["slack"]));
            assert_eq!(groups.len(), 1, "{}", case.name);
            let group = &groups[0];
            assert!(group.entries.is_empty(), "{}", case.name);
            assert_eq!(
                degraded_names(group),
                case.degraded.to_vec(),
                "{}",
                case.name
            );
            assert_eq!(
                search_record_outcome(0, &group.degraded),
                case.outcome,
                "{}",
                case.name
            );
            assert_eq!(
                tool_search_metric_outcome(false, 0, &groups),
                case.metric,
                "{}",
                case.name
            );
        }
    }

    #[test]
    fn missing_definition_degrades_only_that_query_and_keeps_usable_hits() {
        let mut schemas = gmail_schemas();
        schemas["GMAIL_READ_EMAIL"] = json!({
            "connector": "gmail",
            "tool": "GMAIL_TRASH_EMAIL",
            "description": "Trash an email"
        });
        let response = parse(&json!({
            "schemas": schemas,
            "futureField": 1,
            "results": [
                {"index": 9, "useCase": "archive project", "tools": ["GMAIL_GONE"]},
                {
                    "index": 9,
                    "useCase": "send mail",
                    "tools": ["GMAIL_SEND_EMAIL"],
                    "relatedTools": ["GMAIL_GONE"],
                    "new": {}
                },
                {"index": 9, "useCase": "both mail tools",
                 "tools": ["GMAIL_READ_EMAIL", "GMAIL_SEND_EMAIL"]},
                {"index": 9, "useCase": "zebra", "tools": []}
            ]
        }));
        let query_list = queries(&[
            "archive project",
            "\u{FEFF}send mail",
            "both mail tools",
            "zebra",
        ]);
        let groups = merge(&query_list, &response, &disabled(&["slack"]));
        assert_eq!(groups.len(), 4);
        let mail = "connectors__gmail__SEND_EMAIL".to_owned();
        assert_eq!(entry_names(&groups[0]), Vec::<String>::new());
        assert_eq!(entry_names(&groups[1]), vec![mail.clone()]);
        assert_eq!(entry_names(&groups[2]), vec![mail]);
        assert_eq!(entry_names(&groups[3]), Vec::<String>::new());
        assert_eq!(degraded_names(&groups[0]), vec!["connectors"]);
        assert_eq!(groups[1].degraded, Vec::<String>::new());
        assert_eq!(degraded_names(&groups[2]), vec!["connectors"]);
        assert_eq!(groups[3].degraded, Vec::<String>::new());
        assert_eq!(groups[2].entries[0].description, "Send an email");
        assert_eq!(
            search_record_outcome(1, &groups[0].degraded),
            SearchRecordOutcome::Found
        );
        assert_eq!(
            search_record_outcome(1, &groups[1].degraded),
            SearchRecordOutcome::Found
        );
        assert_eq!(
            search_record_outcome(1, &groups[2].degraded),
            SearchRecordOutcome::Found
        );
        assert_eq!(
            search_record_outcome(0, &groups[3].degraded),
            SearchRecordOutcome::NoMatches
        );
        assert_eq!(
            tool_search_metric_outcome(false, 2, &groups),
            ToolSearchMetricOutcome::Hits
        );
    }

    #[test]
    fn unnamed_groups_match_by_position_only_for_a_complete_batch() {
        let query_list = queries(&["read calendar", "send mail"]);
        let aligned = parse(&json!({
            "results": [
                {"index": 0, "tools": []},
                {"index": 1, "tools": ["GMAIL_SEND_EMAIL"]}
            ],
            "schemas": gmail_schemas()
        }));
        let groups = merge(&query_list, &aligned, &BTreeSet::new());
        assert_eq!(groups[0].degraded, Vec::<String>::new());
        assert_eq!(groups[1].degraded, Vec::<String>::new());
        assert_eq!(entry_names(&groups[0]), Vec::<String>::new());
        assert_eq!(
            entry_names(&groups[1]),
            vec!["connectors__gmail__SEND_EMAIL".to_owned()]
        );
        assert_eq!(
            tool_search_metric_outcome(false, 1, &groups),
            ToolSearchMetricOutcome::Hits
        );

        let short = parse(&json!({
            "results": [{"index": 0, "tools": ["GMAIL_SEND_EMAIL"]}],
            "schemas": gmail_schemas()
        }));
        let groups = merge(&query_list, &short, &BTreeSet::new());
        assert_eq!(degraded_names(&groups[0]), vec!["connectors"]);
        assert_eq!(degraded_names(&groups[1]), vec!["connectors"]);
        assert!(groups.iter().all(|group| group.entries.is_empty()));
        assert_eq!(
            tool_search_metric_outcome(false, 0, &groups),
            ToolSearchMetricOutcome::ConnectorUnavailable
        );

        let long = parse(&json!({
            "results": [
                {"index": 0, "tools": []},
                {"index": 1, "tools": ["GMAIL_SEND_EMAIL"]},
                {"index": 2, "tools": []}
            ],
            "schemas": gmail_schemas()
        }));
        let groups = merge(&query_list, &long, &BTreeSet::new());
        assert_eq!(degraded_names(&groups[0]), vec!["connectors"]);
        assert_eq!(degraded_names(&groups[1]), vec!["connectors"]);
        assert!(groups.iter().all(|group| group.entries.is_empty()));
    }

    #[test]
    fn a_mismatched_echo_disables_positional_matching_for_the_whole_batch() {
        let response = parse(&json!({
            "results": [
                {"index": 0, "tools": ["GMAIL_SEND_EMAIL"]},
                {"index": 1, "useCase": "read calendar", "tools": []}
            ],
            "schemas": gmail_schemas()
        }));
        let groups = merge(
            &queries(&["read calendar", "send mail"]),
            &response,
            &BTreeSet::new(),
        );
        assert_eq!(degraded_names(&groups[0]), vec!["connectors"]);
        assert_eq!(degraded_names(&groups[1]), vec!["connectors"]);
        assert!(groups.iter().all(|group| group.entries.is_empty()));
        assert_eq!(
            tool_search_metric_outcome(false, 0, &groups),
            ToolSearchMetricOutcome::ConnectorUnavailable
        );
    }

    #[test]
    fn blank_echo_is_not_an_absent_echo() {
        let response = parse(&json!({
            "results": [
                {"index": 0, "useCase": "read calendar", "tools": []},
                {"index": 1, "useCase": "", "tools": ["GMAIL_SEND_EMAIL"]}
            ],
            "schemas": gmail_schemas()
        }));
        let groups = merge(
            &queries(&["read calendar", "send mail"]),
            &response,
            &BTreeSet::new(),
        );
        assert_eq!(groups[0].degraded, Vec::<String>::new());
        assert_eq!(degraded_names(&groups[1]), vec!["connectors"]);
        assert!(groups.iter().all(|group| group.entries.is_empty()));
        assert_eq!(
            search_record_outcome(0, &groups[0].degraded),
            SearchRecordOutcome::NoMatches
        );
        assert_eq!(
            search_record_outcome(0, &groups[1].degraded),
            SearchRecordOutcome::Partial
        );
        assert_eq!(
            tool_search_metric_outcome(false, 0, &groups),
            ToolSearchMetricOutcome::ConnectorUnavailable
        );
    }

    #[test]
    fn explicit_null_echo_makes_the_whole_reply_unreadable() {
        let raw = json!({
            "results": [
                {"index": 0, "useCase": "read calendar", "tools": []},
                {"index": 1, "useCase": null, "tools": ["GMAIL_SEND_EMAIL"]}
            ],
            "schemas": gmail_schemas()
        });
        let raw_text = json_text(&raw);
        assert!(parse_connector_search_response(&raw_text).is_err());
        let (groups, hosted_failure) = from_reply(
            &queries(&["read calendar", "send mail"]),
            &raw_text,
            &BTreeSet::new(),
        );
        assert!(hosted_failure);
        assert_eq!(groups.len(), 2);
        for group in &groups {
            assert_eq!(degraded_names(group), vec!["connectors"]);
            assert_eq!(
                search_record_outcome(0, &group.degraded),
                SearchRecordOutcome::Partial
            );
        }
        assert_eq!(
            tool_search_metric_outcome(hosted_failure, 0, &groups),
            ToolSearchMetricOutcome::ConnectorUnavailable
        );
        assert_eq!(
            tool_search_metric_outcome(true, 0, &groups),
            ToolSearchMetricOutcome::ConnectorUnavailable
        );
    }

    #[test]
    fn disabled_filtering_preserves_missing_lists_and_schemas() {
        let mut renamed = parse(&json!({
            "results": [{"index": 0, "useCase": "send mail", "tools": ["GMAIL_SEND_EMAIL"]}],
            "definitions": gmail_schemas()
        }));
        assert!(renamed.schemas.is_none());
        let settings = ConnectorSettings {
            enabled: true,
            disabled_connectors: disabled(&["slack"]),
        };
        mask_disabled_settings(&mut renamed, &settings).expect("bounded mask must succeed");
        assert!(renamed.schemas.is_none());
        assert_eq!(
            renamed.results[0].tools,
            Some(vec!["GMAIL_SEND_EMAIL".to_owned()])
        );
        assert!(renamed.results[0].related_tools.is_none());
        let groups = merge(
            &queries(&["send mail"]),
            &renamed,
            &settings.disabled_connectors,
        );
        assert_eq!(groups[0].entries, Vec::new());
        assert_eq!(degraded_names(&groups[0]), vec!["connectors"]);
        assert_eq!(
            search_record_outcome(0, &groups[0].degraded),
            SearchRecordOutcome::Partial
        );
        assert_eq!(
            tool_search_metric_outcome(false, 0, &groups),
            ToolSearchMetricOutcome::ConnectorUnavailable
        );

        let mut absent = parse(&json!({
            "results": [{"index": 0, "useCase": "send mail"}],
            "schemas": {}
        }));
        mask_disabled_apps(&mut absent, &disabled(&["slack"])).expect("bounded mask must succeed");
        assert_eq!(absent.schemas, Some(BTreeMap::new()));
        assert!(absent.results[0].tools.is_none());
        assert!(absent.results[0].related_tools.is_none());

        let mut empty = parse(&json!({
            "results": [{"index": 0, "useCase": "send mail", "tools": [], "relatedTools": []}],
            "schemas": {}
        }));
        mask_disabled_apps(&mut empty, &disabled(&["slack"])).expect("bounded mask must succeed");
        assert_eq!(empty.schemas, Some(BTreeMap::new()));
        assert_eq!(empty.results[0].tools, Some(Vec::new()));
        assert_eq!(empty.results[0].related_tools, Some(Vec::new()));
        let groups = merge(
            &queries(&["send mail"]),
            &empty,
            &settings.disabled_connectors,
        );
        assert_eq!(groups[0].entries, Vec::new());
        assert_eq!(groups[0].degraded, Vec::<String>::new());
        assert_eq!(
            tool_search_metric_outcome(false, 0, &groups),
            ToolSearchMetricOutcome::NoHits
        );
    }

    #[test]
    fn disabled_filtering_removes_only_the_turned_off_app() {
        let mut response = parse(&json!({
            "results": [{
                "index": 0,
                "useCase": "send a message",
                "tools": ["GMAIL_SEND_EMAIL", "SLACK_SEND_MESSAGE"],
                "relatedTools": ["SLACK_SEND_MESSAGE"]
            }],
            "schemas": {
                "GMAIL_SEND_EMAIL": {
                    "connector": "gmail",
                    "tool": "GMAIL_SEND_EMAIL",
                    "description": "Send an email"
                },
                "SLACK_SEND_MESSAGE": {
                    "connector": "slack",
                    "tool": "SLACK_SEND_MESSAGE",
                    "description": "Send a message"
                }
            },
            "connections": [
                {"connector": "gmail"},
                {"connector": "slack"}
            ],
            "knownConnectors": ["gmail", "slack"]
        }));
        mask_disabled_apps(&mut response, &disabled(&["slack"]))
            .expect("bounded mask must succeed");
        let schemas = response.schemas.as_ref().expect("schemas stay present");
        assert_eq!(schemas.len(), 1);
        assert!(schemas.contains_key("GMAIL_SEND_EMAIL"));
        assert_eq!(
            response.results[0].tools,
            Some(vec!["GMAIL_SEND_EMAIL".to_owned()])
        );
        assert_eq!(response.results[0].related_tools, Some(Vec::new()));
        assert_eq!(response.connections.len(), 1);
        assert_eq!(response.connections[0].connector, "gmail");

        let groups = merge(
            &queries(&["send a message"]),
            &response,
            &disabled(&["slack"]),
        );
        assert_eq!(
            entry_names(&groups[0]),
            vec!["connectors__gmail__SEND_EMAIL".to_owned()]
        );
        assert_eq!(groups[0].degraded, Vec::<String>::new());
        let services: Vec<&str> = groups[0]
            .services
            .iter()
            .map(|service| service.name.as_str())
            .collect();
        assert_eq!(services, vec!["gmail"]);
    }

    #[test]
    fn disabled_filtering_drops_prefixed_slugs_without_a_schema() {
        let mut response = parse(&json!({
            "results": [{
                "index": 0,
                "tools": ["SLACK_SEND_MESSAGE", "GMAIL_SEND_EMAIL"]
            }]
        }));
        assert!(response.schemas.is_none());
        mask_disabled_apps(&mut response, &disabled(&["slack"]))
            .expect("bounded mask must succeed");
        assert!(response.schemas.is_none());
        assert_eq!(
            response.results[0].tools,
            Some(vec!["GMAIL_SEND_EMAIL".to_owned()])
        );
    }

    #[test]
    fn longest_prefix_owner_decides_whether_a_slug_is_disabled() {
        let mut response = parse(&json!({
            "results": [{
                "index": 0,
                "useCase": "send a message",
                "tools": ["SLACK_PRO_SEND", "SLACK_SEND"],
                "relatedTools": ["SLACK_PRO_SEND", "SLACK_SEND"]
            }],
            "schemas": {
                "SLACK_PRO_SEND": {
                    "connector": "slack_pro",
                    "tool": "SLACK_PRO_SEND",
                    "description": "Send as a pro workspace"
                },
                "SLACK_SEND": {
                    "connector": "slack",
                    "tool": "SLACK_SEND",
                    "description": "Send as a workspace"
                }
            },
            "knownConnectors": ["slack", "slack_pro"]
        }));
        mask_disabled_apps(&mut response, &disabled(&["slack"]))
            .expect("bounded mask must succeed");

        // Disabled `slack` owns only `SLACK_`; enabled `slack_pro` owns the
        // longer `SLACK_PRO_` prefix and keeps its own tool.
        assert_eq!(
            response.results[0].tools,
            Some(vec!["SLACK_PRO_SEND".to_owned()])
        );
        assert_eq!(
            response.results[0].related_tools,
            Some(vec!["SLACK_PRO_SEND".to_owned()])
        );
        let schemas = response.schemas.as_ref().expect("schemas stay present");
        assert_eq!(schemas.len(), 1);
        assert!(schemas.contains_key("SLACK_PRO_SEND"));

        let groups = merge(
            &queries(&["send a message"]),
            &response,
            &disabled(&["slack"]),
        );
        assert_eq!(
            entry_names(&groups[0]),
            vec!["connectors__slack_pro__SEND".to_owned()]
        );
        assert_eq!(groups[0].degraded, Vec::<String>::new());
        assert_eq!(
            tool_search_metric_outcome(false, groups[0].entries.len(), &groups),
            ToolSearchMetricOutcome::Hits
        );
    }

    #[test]
    fn source_or_group_failure_alone_is_not_connector_unavailable() {
        let response = parse(&json!({
            "results": [{"index": 0, "useCase": "send mail", "tools": []}],
            "schemas": gmail_schemas(),
            "sources": {
                "composio": {"status": "error"},
                "gmail": {"status": "ok"}
            }
        }));
        let groups = merge(&queries(&["send mail"]), &response, &BTreeSet::new());
        assert_eq!(degraded_names(&groups[0]), vec!["composio"]);
        assert_eq!(groups[0].entries, Vec::new());
        assert_eq!(
            search_record_outcome(0, &groups[0].degraded),
            SearchRecordOutcome::Partial
        );
        assert_eq!(
            tool_search_metric_outcome(false, 0, &groups),
            ToolSearchMetricOutcome::NoHits
        );

        let response = parse(&json!({
            "results": [{"index": 0, "useCase": "send mail", "tools": [], "error": "vendor failed"}],
            "schemas": gmail_schemas()
        }));
        let groups = merge(&queries(&["send mail"]), &response, &BTreeSet::new());
        assert_eq!(degraded_names(&groups[0]), vec!["composio"]);
        assert_eq!(
            tool_search_metric_outcome(false, 0, &groups),
            ToolSearchMetricOutcome::NoHits
        );

        let response = parse(&json!({
            "results": [{"index": 0, "useCase": "send mail", "tools": [], "error": ""}],
            "schemas": gmail_schemas()
        }));
        let groups = merge(&queries(&["send mail"]), &response, &BTreeSet::new());
        assert_eq!(groups[0].degraded, Vec::<String>::new());
        assert_eq!(
            tool_search_metric_outcome(false, 0, &groups),
            ToolSearchMetricOutcome::NoHits
        );
    }

    #[test]
    fn connector_damage_beside_a_source_failure_stays_unavailable() {
        let response = parse(&json!({
            "results": [{"index": 0, "useCase": "send mail", "tools": ["GMAIL_SEND_EMAIL"]}],
            "sources": {"composio": {"status": "error"}}
        }));
        let groups = merge(&queries(&["send mail"]), &response, &BTreeSet::new());
        assert_eq!(degraded_names(&groups[0]), vec!["composio", "connectors"]);
        assert_eq!(groups[0].entries, Vec::new());
        assert_eq!(
            tool_search_metric_outcome(false, 0, &groups),
            ToolSearchMetricOutcome::ConnectorUnavailable
        );
    }

    #[test]
    fn hosted_failure_wins_over_local_hits() {
        let response = parse(&json!({
            "results": [{"index": 0, "useCase": "send mail", "tools": []}],
            "schemas": gmail_schemas()
        }));
        let groups = merge(&queries(&["send mail"]), &response, &BTreeSet::new());
        assert_eq!(groups[0].degraded, Vec::<String>::new());
        assert_eq!(
            tool_search_metric_outcome(true, 3, &groups),
            ToolSearchMetricOutcome::ConnectorUnavailable
        );
        assert_eq!(ToolSearchMetricOutcome::Hits.as_str(), "hits");
        assert_eq!(ToolSearchMetricOutcome::NoHits.as_str(), "no_hits");
        assert_eq!(
            ToolSearchMetricOutcome::ConnectorUnavailable.as_str(),
            "connector_unavailable"
        );
        assert_eq!(SearchRecordOutcome::Found.as_str(), "found");
        assert_eq!(SearchRecordOutcome::Partial.as_str(), "partial");
        assert_eq!(SearchRecordOutcome::NoMatches.as_str(), "none");
    }

    #[test]
    fn connector_search_store_reports_unavailable_queries_and_hosted_failures() {
        let mut store = ConnectorSearchStore::new();
        assert_eq!(store.queries(), &[] as &[String]);
        assert_eq!(store.groups(), &[]);
        assert!(store.is_complete());
        assert!(!store.hosted_failure());
        assert_eq!(store.unavailable_queries(), Vec::<&str>::new());

        // A truncated merge degrades every query instead of hiding the loss.
        store.ingest(queries(&["send mail", "read mail"]), vec![], false);
        assert_eq!(store.groups().len(), 2);
        assert!(
            store
                .groups()
                .iter()
                .all(ConnectorGroup::is_connectors_degraded)
        );
        assert!(!store.is_complete());
        assert_eq!(store.unavailable_queries(), vec!["send mail", "read mail"]);

        // A complete batch reports no unavailable queries.
        store.ingest(
            queries(&["send mail"]),
            vec![ConnectorGroup::default()],
            false,
        );
        assert!(store.is_complete());
        assert_eq!(store.unavailable_queries(), Vec::<&str>::new());

        // A reported hosted failure keeps the store incomplete even when the
        // groups themselves carry no degradation labels.
        store.ingest(
            queries(&["send mail"]),
            vec![ConnectorGroup::default()],
            true,
        );
        assert!(store.hosted_failure());
        assert!(!store.is_complete());
        assert_eq!(store.unavailable_queries(), Vec::<&str>::new());
    }

    #[test]
    fn cased_connector_schema_still_composes_a_lowercase_name() {
        let response = parse(&json!({
            "results": [{"index": 0, "useCase": "custom_x read", "tools": ["CUSTOM_X_READ"]}],
            "schemas": {
                "CUSTOM_X_READ": {
                    "connector": "CUSTOM_X",
                    "tool": "CUSTOM_X_READ",
                    "description": "d",
                    "inputSchema": {}
                }
            }
        }));
        let groups = merge(&queries(&["custom_x read"]), &response, &BTreeSet::new());
        assert_eq!(
            entry_names(&groups[0]),
            vec!["connectors__custom_x__READ".to_owned()]
        );
        assert_eq!(groups[0].entries[0].connector, "custom_x");
        assert_eq!(groups[0].degraded, Vec::<String>::new());
    }

    #[test]
    fn prefixed_and_unprefixed_schema_names_compose_alike() {
        for (slug, tool) in [
            ("GMAIL_SEND_EMAIL", "SEND_EMAIL"),
            ("SEND_EMAIL", "GMAIL_SEND_EMAIL"),
            ("SEND_EMAIL", "SEND_EMAIL"),
        ] {
            let schemas = schema_map(&[(
                slug,
                json!({
                    "connector": "gmail",
                    "tool": tool,
                    "description": "Send an email"
                }),
            )]);
            let response = parse(&json!({
                "results": [{"index": 0, "useCase": "send mail", "tools": [slug]}],
                "schemas": schemas
            }));
            let groups = merge(&queries(&["send mail"]), &response, &BTreeSet::new());
            assert_eq!(
                entry_names(&groups[0]),
                vec!["connectors__gmail__SEND_EMAIL".to_owned()],
                "{slug} / {tool}"
            );
            assert!(groups[0].degraded.is_empty(), "{slug} / {tool}");
        }
    }

    #[test]
    fn colliding_vendor_slugs_keep_the_prefixed_twin() {
        for order in [
            ["GMAIL_FETCH_PROFILE", "FETCH_PROFILE"],
            ["FETCH_PROFILE", "GMAIL_FETCH_PROFILE"],
        ] {
            let response = parse(&json!({
                "results": [{"index": 0, "useCase": "gmail fetch profile", "tools": order}],
                "schemas": {
                    "GMAIL_FETCH_PROFILE": {
                        "connector": "gmail",
                        "tool": "GMAIL_FETCH_PROFILE",
                        "description": "prefixed twin"
                    },
                    "FETCH_PROFILE": {
                        "connector": "gmail",
                        "tool": "FETCH_PROFILE",
                        "description": "literal twin"
                    }
                }
            }));
            let groups = merge(
                &queries(&["gmail fetch profile"]),
                &response,
                &BTreeSet::new(),
            );
            assert_eq!(
                entry_names(&groups[0]),
                vec!["connectors__gmail__FETCH_PROFILE".to_owned()]
            );
            assert_eq!(groups[0].entries.len(), 1);
            assert_eq!(groups[0].entries[0].description, "prefixed twin");
            assert_eq!(groups[0].degraded, Vec::<String>::new());
        }
    }

    #[test]
    fn required_tool_and_strict_source_wire_fields() {
        let missing_tool = json!({
            "schemas": {"X_TOOL": {"connector": "x"}}
        });
        assert!(parse_connector_search_response(&json_text(&missing_tool)).is_err());

        let null_tool = json!({
            "schemas": {"X_TOOL": {"connector": "x", "tool": null}}
        });
        assert!(parse_connector_search_response(&json_text(&null_tool)).is_err());

        let source_schema = |source: Value| {
            json!({
                "schemas": {
                    "X_TOOL": {
                        "connector": "x",
                        "tool": "X_TOOL",
                        "source": source
                    }
                }
            })
        };
        let absent = parse(&json!({
            "results": [{"index": 0, "useCase": "x tool", "tools": ["X_TOOL"]}],
            "schemas": {"X_TOOL": {"connector": "x", "tool": "X_TOOL"}}
        }));
        let absent_schema = absent
            .schemas
            .as_ref()
            .and_then(|schemas| schemas.get("X_TOOL"))
            .expect("schema without source must parse");
        assert_eq!(absent_schema.source, ConnectorToolSource::Composio);
        let groups = merge(&queries(&["x tool"]), &absent, &BTreeSet::new());
        assert_eq!(groups[0].entries[0].source, "composio");
        assert!(groups[0].entries[0].semantic);

        for (source, expected) in [
            ("native", ConnectorToolSource::Native),
            ("composio", ConnectorToolSource::Composio),
        ] {
            let parsed = parse(&source_schema(Value::String(source.to_owned())));
            let actual = parsed
                .schemas
                .as_ref()
                .and_then(|schemas| schemas.get("X_TOOL"))
                .expect("source schema must parse")
                .source;
            assert_eq!(actual, expected, "{source}");
        }

        assert!(parse_connector_search_response(&json_text(&source_schema(Value::Null))).is_err());
        assert!(
            parse_connector_search_response(&json_text(&source_schema(Value::String(
                "unknown".to_owned()
            ))))
            .is_err()
        );
    }

    #[test]
    fn explicit_null_tools_degrades_only_that_query_and_keeps_sibling_hits() {
        let raw = json!({
            "results": [
                {"index": 0, "useCase": "read mail", "tools": null},
                {"index": 1, "useCase": "send mail", "tools": ["GMAIL_SEND_EMAIL"]}
            ],
            "schemas": gmail_schemas()
        });
        let parsed = parse(&raw);
        assert_eq!(parsed.results[0].tools, None);
        assert_eq!(
            parsed.results[1].tools,
            Some(vec!["GMAIL_SEND_EMAIL".to_owned()])
        );

        let raw_text = json_text(&raw);
        let (groups, hosted_failure) = from_reply(
            &queries(&["read mail", "send mail"]),
            &raw_text,
            &BTreeSet::new(),
        );
        assert!(!hosted_failure);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].entries, Vec::new());
        assert_eq!(degraded_names(&groups[0]), vec!["connectors"]);
        assert_eq!(
            entry_names(&groups[1]),
            vec!["connectors__gmail__SEND_EMAIL".to_owned()]
        );
        assert_eq!(groups[1].degraded, Vec::<String>::new());
        assert_eq!(
            search_record_outcome(0, &groups[0].degraded),
            SearchRecordOutcome::Partial
        );
        assert_eq!(
            search_record_outcome(1, &groups[1].degraded),
            SearchRecordOutcome::Found
        );
        assert_eq!(
            tool_search_metric_outcome(hosted_failure, 1, &groups),
            ToolSearchMetricOutcome::Hits
        );
    }

    #[test]
    fn explicit_null_collections_make_reply_unreadable() {
        let bodies = [
            (
                "relatedTools",
                json!({"results": [{"index": 0, "relatedTools": null}]}),
            ),
            (
                "schemas",
                json!({"results": [{"index": 0, "tools": []}], "schemas": null}),
            ),
        ];
        for (name, body) in bodies {
            let body_text = json_text(&body);
            assert!(
                parse_connector_search_response(&body_text).is_err(),
                "{name}"
            );
            let (groups, hosted_failure) =
                from_reply(&queries(&["send mail"]), &body_text, &BTreeSet::new());
            assert!(hosted_failure, "{name}");
            assert_eq!(groups.len(), 1, "{name}");
            assert_eq!(degraded_names(&groups[0]), vec!["connectors"], "{name}");
            assert_eq!(
                tool_search_metric_outcome(hosted_failure, 1, &groups),
                ToolSearchMetricOutcome::ConnectorUnavailable,
                "{name}"
            );
        }
    }

    #[test]
    fn oversized_gateway_payloads_are_rejected() {
        let oversized_results: Vec<Value> = (0..=MAX_RESULTS)
            .map(|index| {
                json!({
                    "index": i64::try_from(index).expect("bounded test index"),
                    "tools": []
                })
            })
            .collect();
        let oversized_tools: Vec<String> = (0..=MAX_SLUGS_PER_RESULT)
            .map(|index| format!("S{index}"))
            .collect();
        let total_groups: Vec<Value> = (0..17)
            .map(|index| {
                let tools: Vec<String> = (0..241).map(|n| format!("G{index}_{n}")).collect();
                json!({
                    "index": i64::from(index),
                    "tools": tools
                })
            })
            .collect();
        let mut oversized_schemas = Map::new();
        for index in 0..=MAX_SCHEMAS {
            let slug = format!("SCHEMA_{index}");
            oversized_schemas.insert(slug.clone(), json!({"connector": "x", "tool": slug}));
        }
        let connections: Vec<Value> = (0..=MAX_CONNECTIONS)
            .map(|_| json!({"connector": "gmail"}))
            .collect();
        let known: Vec<String> = (0..=MAX_KNOWN_CONNECTORS)
            .map(|index| format!("known_{index}"))
            .collect();
        let mut sources = Map::new();
        for index in 0..=MAX_SOURCES {
            sources.insert(format!("source_{index}"), json!({"status": "ok"}));
        }
        let cases = [
            ("results", json!({"results": oversized_results})),
            (
                "tools",
                json!({"results": [{"index": 0, "tools": oversized_tools}]}),
            ),
            ("totalSlugs", json!({"results": total_groups})),
            (
                "schemas",
                json!({"schemas": Value::Object(oversized_schemas)}),
            ),
            ("connections", json!({"connections": connections})),
            ("knownConnectors", json!({"knownConnectors": known})),
            ("sources", json!({"sources": Value::Object(sources)})),
        ];
        for (name, body) in cases {
            let body_text = json_text(&body);
            assert!(
                parse_connector_search_response(&body_text).is_err(),
                "{name}"
            );
            let (_, hosted_failure) = from_reply(&queries(&["q"]), &body_text, &BTreeSet::new());
            assert!(hosted_failure, "{name}");
        }

        let too_many_queries: Vec<String> =
            (0..=MAX_QUERIES).map(|index| format!("q{index}")).collect();
        let error = search_connectors_from_reply(&too_many_queries, "{}", &BTreeSet::new())
            .expect_err("an oversized query batch must be rejected");
        assert_eq!(error, QUERY_BATCH_TOO_LARGE);
        let error = search_connectors(
            &too_many_queries,
            &ConnectorSearchResponse::default(),
            &BTreeSet::new(),
        )
        .expect_err("an oversized query batch must be rejected");
        assert_eq!(error, QUERY_BATCH_TOO_LARGE);
    }

    #[test]
    fn constructed_oversized_replies_fail_closed_in_merge_and_mask() {
        let mut response = ConnectorSearchResponse {
            results: (0..=MAX_RESULTS)
                .map(|index| ConnectorSearchResult {
                    index: i64::try_from(index).expect("bounded test index"),
                    ..ConnectorSearchResult::default()
                })
                .collect(),
            ..ConnectorSearchResponse::default()
        };
        let groups = merge(&queries(&["q"]), &response, &BTreeSet::new());
        assert_eq!(groups.len(), 1);
        assert_eq!(degraded_names(&groups[0]), vec!["connectors"]);

        let error = mask_disabled_apps(&mut response, &disabled(&["slack"]))
            .expect_err("an oversized reply must not survive masking");
        assert_eq!(error, "connector search reply exceeds response bounds");
        assert_eq!(response.results.len(), 0);
        assert!(response.schemas.as_ref().is_none_or(BTreeMap::is_empty));
        assert_eq!(response.connections.len(), 0);
        assert_eq!(response.known_connectors.len(), 0);
        assert_eq!(response.sources.len(), 0);
    }

    #[test]
    fn disabled_settings_with_empty_disable_list_clear_every_hosted_entry() {
        let mut response = parse(&json!({
            "results": [{
                "index": 0,
                "useCase": "send mail",
                "tools": ["GMAIL_SEND_EMAIL"],
                "relatedTools": ["GMAIL_READ_EMAIL"],
                "connectors": ["gmail"]
            }],
            "schemas": gmail_schemas(),
            "connections": [{"connector": "gmail"}],
            "knownConnectors": ["gmail"],
            "sources": {"composio": {"status": "ok"}}
        }));
        let settings = ConnectorSettings {
            enabled: false,
            disabled_connectors: BTreeSet::new(),
        };
        mask_disabled_settings(&mut response, &settings).expect("fail-closed masking must succeed");
        assert_eq!(response.results.len(), 0);
        assert!(response.schemas.as_ref().is_none_or(BTreeMap::is_empty));
        assert_eq!(response.connections.len(), 0);
        assert_eq!(response.known_connectors.len(), 0);
        assert_eq!(response.sources.len(), 0);
    }

    #[test]
    fn disabled_matching_normalizes_surrounding_whitespace() {
        let mut response = parse(&json!({
            "results": [{
                "index": 0,
                "useCase": "send a message",
                "tools": ["SLACK_SEND", "GMAIL_SEND"],
                "relatedTools": ["SLACK_RELATED"],
                "connectors": [" slack ", "gmail"]
            }],
            "schemas": {
                "SLACK_SEND": {"connector": " slack ", "tool": "SLACK_SEND"},
                "SLACK_RELATED": {"connector": "slack", "tool": "SLACK_RELATED"},
                "GMAIL_SEND": {"connector": "gmail", "tool": "GMAIL_SEND"}
            },
            "connections": [{"connector": " slack "}, {"connector": "gmail"}],
            "knownConnectors": [" slack ", "gmail"]
        }));
        mask_disabled_apps(&mut response, &disabled(&["slack"]))
            .expect("bounded mask must succeed");
        assert_eq!(
            response.results[0].tools,
            Some(vec!["GMAIL_SEND".to_owned()])
        );
        assert_eq!(response.results[0].related_tools, Some(Vec::new()));
        assert_eq!(response.results[0].connectors, vec!["gmail".to_owned()]);
        let schemas = response.schemas.as_ref().expect("schemas stay present");
        assert_eq!(schemas.len(), 1);
        assert!(schemas.contains_key("GMAIL_SEND"));
        assert_eq!(response.connections.len(), 1);
        assert_eq!(response.connections[0].connector, "gmail");
        assert_eq!(response.known_connectors.len(), 1);
    }

    #[test]
    fn spoofed_connector_components_are_rejected() {
        let double_delimiter = parse(&json!({
            "results": [{"index": 0, "useCase": "q", "tools": ["SLACK_SEND"]}],
            "schemas": {
                "SLACK_SEND": {"connector": "gmail__slack", "tool": "SLACK_SEND"}
            }
        }));
        let groups = merge(&queries(&["q"]), &double_delimiter, &BTreeSet::new());
        assert_eq!(groups[0].entries, Vec::new());
        assert_eq!(degraded_names(&groups[0]), vec!["connectors"]);

        let empty_suffix = parse(&json!({
            "results": [{"index": 0, "useCase": "q", "tools": ["GMAIL_"]}],
            "schemas": {
                "GMAIL_": {"connector": "gmail", "tool": "GMAIL_"}
            }
        }));
        let groups = merge(&queries(&["q"]), &empty_suffix, &BTreeSet::new());
        assert_eq!(groups[0].entries, Vec::new());
        assert_eq!(degraded_names(&groups[0]), vec!["connectors"]);
    }

    #[test]
    fn top_level_error_key_is_rejected_and_reported_as_hosted_failure() {
        for raw in [
            r#"{"error": {"code": "INTERNAL"}}"#,
            r#"{"error": "partial", "results": [{"index": 0, "tools": []}]}"#,
            r#"{"error": null, "results": []}"#,
        ] {
            assert!(parse_connector_search_response(raw).is_err(), "{raw}");
            let (groups, hosted_failure) = from_reply(&queries(&["q"]), raw, &BTreeSet::new());
            assert!(hosted_failure, "{raw}");
            assert_eq!(groups.len(), 1, "{raw}");
            assert_eq!(degraded_names(&groups[0]), vec!["connectors"], "{raw}");
        }
    }

    #[test]
    fn oversized_raw_reply_is_rejected_before_deserialization() {
        let oversized = format!(
            "{{\"padding\":\"{}\"}}",
            "x".repeat(MAX_SEARCH_RESPONSE_BYTES)
        );
        assert!(parse_connector_search_response(&oversized).is_err());
        let (groups, hosted_failure) = from_reply(&queries(&["q"]), &oversized, &BTreeSet::new());
        assert!(hosted_failure);
        assert_eq!(groups.len(), 1);
        assert_eq!(degraded_names(&groups[0]), vec!["connectors"]);
    }

    #[test]
    fn oversized_input_schemas_are_rejected_during_deserialization() {
        let mut too_many_keys = Map::new();
        for index in 0..=MAX_INPUT_SCHEMA_KEYS {
            too_many_keys.insert(format!("key_{index}"), json!({"type": "string"}));
        }
        let mut nested = json!({"type": "object"});
        for _ in 0..=MAX_INPUT_SCHEMA_DEPTH {
            nested = json!({"nested": nested});
        }
        let too_many_nodes: Vec<Value> = (0..=MAX_INPUT_SCHEMA_NODES).map(|_| json!(1)).collect();
        let schemas = [
            Value::Object(too_many_keys),
            nested,
            json!({"items": too_many_nodes}),
        ];
        for schema in schemas {
            let body = json!({
                "schemas": {
                    "X_TOOL": {"connector": "x", "tool": "X_TOOL", "inputSchema": schema}
                }
            });
            assert!(parse_connector_search_response(&json_text(&body)).is_err());
        }
    }

    #[test]
    fn results_deserialization_aborts_above_the_total_slug_limit() {
        let total_groups: Vec<Value> = (0..17)
            .map(|index| {
                let tools: Vec<String> = (0..241).map(|n| format!("G{index}_{n}")).collect();
                json!({
                    "index": i64::from(index),
                    "tools": tools
                })
            })
            .collect();
        let body = json_text(&json!({"results": total_groups}));
        let error = parse_connector_search_response(&body)
            .expect_err("more than MAX_TOTAL_SLUGS must abort during parsing");
        assert!(error.to_string().contains("total slug"), "{error}");
    }

    #[test]
    fn unicode_case_folding_masks_disabled_apps() {
        assert_eq!(
            format_connector_name("ä", "Ä_SEND"),
            "connectors__ä__SEND".to_owned()
        );

        let mut response = parse(&json!({
            "results": [{
                "index": 0,
                "useCase": "read",
                "tools": ["Ä_SEND"],
                "relatedTools": ["Ä_RELATED"],
                "connectors": ["Ä"]
            }],
            "schemas": {
                "Ä_SEND": {"connector": "ä", "tool": "Ä_SEND"}
            },
            "connections": [{"connector": "Ä"}],
            "knownConnectors": ["Ä"]
        }));
        mask_disabled_apps(&mut response, &disabled(&["Ä"])).expect("bounded mask must succeed");

        assert!(response.schemas.as_ref().is_some_and(BTreeMap::is_empty));
        assert_eq!(response.results[0].tools, Some(Vec::new()));
        assert_eq!(response.results[0].related_tools, Some(Vec::new()));
        assert_eq!(response.results[0].connectors, Vec::<String>::new());
        assert_eq!(response.connections, Vec::<ConnectorConnection>::new());
    }

    #[test]
    fn unicode_uppercase_ownership_matches_upstream_case_folding() {
        // Python `.upper()` turns `ß` into `SS`, so the disabled owner prefix
        // is `SS_` and it must mask `SS_ARCHIVE`.
        let mut eszett = parse(&json!({
            "results": [{
                "index": 0,
                "useCase": "archive",
                "tools": ["SS_ARCHIVE"],
                "relatedTools": ["SS_ARCHIVE"]
            }],
            "knownConnectors": ["ß"]
        }));
        mask_disabled_apps(&mut eszett, &disabled(&["ß"])).expect("bounded mask must succeed");
        assert_eq!(eszett.results[0].tools, Some(Vec::new()));
        assert_eq!(eszett.results[0].related_tools, Some(Vec::new()));

        // `ä` uppercases to `Ä`, so both `SEND` and `Ä_SEND` compose to the
        // same callable and the prefixed twin must win in either input order.
        assert_eq!(
            vendor_slug_candidates("ä", "SEND"),
            ["Ä_SEND".to_owned(), "SEND".to_owned()]
        );
        for (direction, order) in [
            ("forward", ["SEND", "Ä_SEND"]),
            ("reverse", ["Ä_SEND", "SEND"]),
        ] {
            let response = parse(&json!({
                "results": [{"index": 0, "useCase": "send", "tools": order}],
                "schemas": {
                    "SEND": {
                        "connector": "ä",
                        "tool": "SEND",
                        "description": "unprefixed twin"
                    },
                    "Ä_SEND": {
                        "connector": "ä",
                        "tool": "Ä_SEND",
                        "description": "uppercase twin"
                    }
                }
            }));
            let groups = merge(&queries(&["send"]), &response, &BTreeSet::new());
            assert_eq!(groups[0].entries.len(), 1, "{direction}");
            assert_eq!(
                groups[0].entries[0].name,
                "connectors__ä__SEND".to_owned(),
                "{direction}"
            );
            assert_eq!(
                groups[0].entries[0].description, "uppercase twin",
                "{direction}"
            );
            assert_eq!(groups[0].degraded, Vec::<String>::new(), "{direction}");
        }
    }

    #[test]
    fn log_tokens_strip_line_separators_and_bidi_controls() {
        assert_eq!(
            sanitize_log_token("a\u{2028}b\u{2029}c\u{202E}d"),
            "a_b_c_d".to_owned()
        );
        assert_eq!(
            sanitize_log_token("\u{0085}\u{061C}\u{200E}\u{200F}\u{2066}\u{2069}\u{FEFF}"),
            "_______".to_owned()
        );
    }

    #[test]
    fn untrusted_log_tokens_are_sanitized_and_bounded() {
        assert_eq!(
            sanitize_log_token("bad\r\n\tname\u{0007}"),
            "bad___name_".to_owned()
        );
        let sanitized = sanitize_log_token(&"x".repeat(100));
        assert!(sanitized.chars().count() <= MAX_LOG_TOKEN_CHARS);
        assert!(sanitized.ends_with("..."));
        assert!(
            sanitize_log_token("\u{0085}line")
                .chars()
                .all(|c| !c.is_control())
        );
    }

    #[test]
    fn index_is_required_and_never_used_for_correlation() {
        let missing = json!({"results": [{"useCase": "x", "tools": []}]});
        assert!(parse_connector_search_response(&json_text(&missing)).is_err());

        let null_index = json!({"results": [{"index": null, "tools": []}]});
        assert!(parse_connector_search_response(&json_text(&null_index)).is_err());

        let response = parse(&json!({
            "results": [
                {"index": 99, "useCase": "first", "tools": []},
                {"index": -1, "useCase": "second", "tools": ["GMAIL_SEND_EMAIL"]}
            ],
            "schemas": gmail_schemas()
        }));
        let groups = merge(&queries(&["first", "second"]), &response, &BTreeSet::new());
        assert_eq!(groups[0].entries, Vec::<ConnectorToolEntry>::new());
        assert_eq!(
            entry_names(&groups[1]),
            vec!["connectors__gmail__SEND_EMAIL".to_owned()]
        );
    }

    #[test]
    fn sources_preserve_wire_insertion_order() {
        let raw = r#"{
            "results": [{"index": 0, "useCase": "q", "tools": []}],
            "schemas": {},
            "sources": {
                "zeta": {"status": "error"},
                "alpha": {"status": "failed"},
                "mike": {"status": "ok"}
            }
        }"#;
        let response: ConnectorSearchResponse =
            serde_json::from_str(raw).expect("ordered sources must parse");
        let names: Vec<&str> = response
            .sources
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(names, vec!["zeta", "alpha", "mike"]);

        let groups = merge(&queries(&["q"]), &response, &BTreeSet::new());
        assert_eq!(degraded_names(&groups[0]), vec!["zeta", "alpha"]);

        let duplicate = r#"{
            "sources": {
                "composio": {"status": "error"},
                "composio": {"status": "ok"}
            }
        }"#;
        assert!(serde_json::from_str::<ConnectorSearchResponse>(duplicate).is_err());
    }

    #[test]
    fn duplicate_source_keys_are_rejected_on_every_raw_entry_point() {
        let duplicate = r#"{
            "results": [{"index": 0, "useCase": "q", "tools": []}],
            "schemas": {},
            "sources": {
                "composio": {"status": "error"},
                "composio": {"status": "ok"}
            }
        }"#;
        let error = parse_connector_search_response(duplicate)
            .expect_err("duplicate source keys must be rejected");
        assert!(error.to_string().contains("duplicate"), "{error}");

        let (groups, hosted_failure) = from_reply(&queries(&["q"]), duplicate, &BTreeSet::new());
        assert!(hosted_failure);
        assert_eq!(groups.len(), 1);
        assert_eq!(degraded_names(&groups[0]), vec!["connectors"]);
        assert_eq!(
            tool_search_metric_outcome(hosted_failure, 0, &groups),
            ToolSearchMetricOutcome::ConnectorUnavailable
        );
    }

    #[test]
    fn multi_source_failure_order_survives_both_raw_entry_points() {
        let raw = r#"{
            "results": [{"index": 0, "useCase": "q", "tools": []}],
            "schemas": {},
            "sources": {
                "zeta": {"status": "error"},
                "alpha": {"status": "error"},
                "mike": {"status": "ok"}
            }
        }"#;
        let parsed = parse_connector_search_response(raw).expect("ordered sources must parse");
        let names: Vec<&str> = parsed
            .sources
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(names, vec!["zeta", "alpha", "mike"]);

        let (groups, hosted_failure) = from_reply(&queries(&["q"]), raw, &BTreeSet::new());
        assert!(!hosted_failure);
        assert_eq!(groups.len(), 1);
        assert_eq!(degraded_names(&groups[0]), vec!["zeta", "alpha"]);
        assert_eq!(
            search_record_outcome(0, &groups[0].degraded),
            SearchRecordOutcome::Partial
        );
    }

    #[test]
    fn duplicate_typed_keys_are_rejected_by_the_raw_parser() {
        let cases = [
            ("response", r#"{"schemas": {}, "schemas": {}}"#),
            (
                "result",
                r#"{"results": [{"index": 0, "index": 1, "tools": []}]}"#,
            ),
            (
                "schema",
                r#"{"schemas": {"X_TOOL": {"connector": "x", "tool": "X_TOOL", "tool": "X_OTHER"}}}"#,
            ),
            (
                "schema-map",
                r#"{"schemas": {"X_TOOL": {"connector": "x", "tool": "X_TOOL"}, "X_TOOL": {"connector": "x", "tool": "X_TOOL"}}}"#,
            ),
        ];
        for (name, raw) in cases {
            let error = parse_connector_search_response(raw)
                .expect_err("duplicate typed keys must be rejected");
            assert!(error.to_string().contains("duplicate"), "{name}: {error}");
        }
    }
}
