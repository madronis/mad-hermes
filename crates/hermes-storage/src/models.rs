//! Public storage records returned by the Hermes SQLite state store.
//!
//! These types are deliberately transport-neutral: every record is
//! serializable so it can be surfaced by the CLI, gateway, or TUI without
//! tying callers to `rusqlite` row types.

use hermes_core::{HermesError, HermesResult, Message, SessionId};
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;

/// One bounded, ordered slice of a session transcript.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MessagePage {
    /// Messages in ascending `(seq, id)` order.
    pub messages: Vec<Message>,
    /// Whether additional rows exist after this page.
    pub has_more: bool,
    /// Continuation cursor for `after_seq`.
    ///
    /// Ordinary pages return the last raw sequence. A display page that ends
    /// between the constituents of a repaired reply returns an opaque negative
    /// cursor carrying the remaining constituent index.
    pub next_after_seq: Option<i64>,
}

/// The visible ends of one session's transcript.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MessageEnds {
    /// `head` leading and `tail` trailing messages in transcript order, or
    /// every message when the transcript holds no more than `head + tail`.
    pub messages: Vec<Message>,
    /// Total rows in the transcript, which may exceed `messages.len()`.
    pub total: usize,
}

/// A durable, first-write-wins stop marker for one parent session.
///
/// Starting a new turn explicitly clears this admission marker. Cancellation
/// tokens held by older delegations remain stopped, so late outcomes cannot be
/// delivered into that new turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionStop {
    /// Parent session whose current delegations were stopped.
    pub session_id: SessionId,
    /// First recorded stop reason.
    pub reason: String,
    /// Time at which the first stop was committed (UTC).
    #[serde(with = "time::serde::rfc3339")]
    pub stopped_at: OffsetDateTime,
}

/// Ordering for transcript search results.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchSort {
    /// Backend relevance order (the default).
    #[default]
    Relevance,
    /// Newest message timestamp first.
    Newest,
    /// Oldest message timestamp first.
    Oldest,
}

impl SearchSort {
    /// Parse a case-insensitive sort name.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "relevance" => Some(Self::Relevance),
            "newest" => Some(Self::Newest),
            "oldest" => Some(Self::Oldest),
            _ => None,
        }
    }

    /// Canonical lowercase sort name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Relevance => "relevance",
            Self::Newest => "newest",
            Self::Oldest => "oldest",
        }
    }
}

/// Exact title of a bot's canonical hidden conversation.
///
/// Bot Mode resolves that conversation by exact-title lookup, so a hidden row
/// carrying this name must never be renamed by automatic or direct title
/// writes.
pub const CANONICAL_BOT_CHAT_TITLE: &str = "Bot Chat";

/// Provenance of a stored session title, ordered `derived < llm < user`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TitleSource {
    /// Deterministic instant title or a replaceable follow-up placeholder.
    Derived,
    /// Final model-generated title.
    Llm,
    /// User-authored title that automatic titling never replaces.
    User,
}

impl TitleSource {
    /// Stable lowercase spelling stored in `sessions.title_source`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Derived => "derived",
            Self::Llm => "llm",
            Self::User => "user",
        }
    }

    /// Parse a stored title source spelling, ignoring surrounding whitespace and case.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "derived" => Some(Self::Derived),
            "llm" => Some(Self::Llm),
            "user" => Some(Self::User),
            _ => None,
        }
    }

    /// Authority rank used for provenance ordering (`derived < llm < user`).
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Derived => 0,
            Self::Llm => 1,
            Self::User => 2,
        }
    }
}

/// How a stored row relates to its session's live transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RowVisibility {
    /// A live row in the session transcript.
    Active,
    /// An original row retired by an in-place compaction.
    CompactionArchived,
    /// A row taken back by a rewind or retry.
    Rewound,
}

/// One stored message located by its SQLite row id.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredMessage {
    /// SQLite row id (or the original id of a compaction-archived copy).
    pub id: i64,
    /// Owning session.
    pub session_id: SessionId,
    /// Decoded message payload.
    pub message: Message,
    /// Live, archived, or taken-back disposition.
    pub visibility: RowVisibility,
}

/// Up to `window` messages on each side of an anchor row.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnchoredWindow {
    /// Matching rows in ascending row-id order.
    pub window: Vec<StoredMessage>,
    /// Number of rows returned before the anchor.
    pub before: usize,
    /// Number of rows returned after the anchor.
    pub after: usize,
}

/// An anchored window with role-slimmed rows and session bookends.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnchoredView {
    /// Window rows after the role projection (the anchor is always kept).
    pub window: Vec<StoredMessage>,
    /// Number of raw rows before the anchor in the anchored window.
    pub before: usize,
    /// Number of raw rows after the anchor in the anchored window.
    pub after: usize,
    /// Leading eligible rows strictly before the window.
    pub bookend_start: Vec<StoredMessage>,
    /// Trailing eligible rows strictly after the window.
    pub bookend_end: Vec<StoredMessage>,
}

/// A full-text session search result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    /// SQLite row id of the matching message.
    pub message_id: i64,
    /// Session containing the matching message.
    pub session_id: SessionId,
    /// Human-readable title of the matching session.
    pub session_title: String,
    /// Matching row role.
    pub role: String,
    /// Matching row creation time as Unix seconds, when parseable.
    pub timestamp: Option<i64>,
    /// Matched excerpt from the message content.
    pub snippet: String,
    /// Raw SQLite FTS5 BM25 rank (lower values sort before higher values).
    pub rank: f64,
}

/// Recall limited to one sender's sessions, judged by each session's stored
/// origin columns.
///
/// A session is in scope when its stored platform (`source`) equals `source`,
/// its stored `user_id` equals `user_id`, and either its stored `chat_id`
/// equals `chat_id` or (`include_dms`) its stored chat type is `dm`. A blank
/// `user_id` admits nothing, and so does a session with no stored `user_id`:
/// an unattributed row is never in anyone's scope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SenderScope {
    /// Owning platform label (`telegram`, `slack`, ...) the session must store.
    pub source: String,
    /// Sender the session must be attributed to.
    pub user_id: String,
    /// Chat the session must belong to (unless `include_dms` admits a DM).
    pub chat_id: String,
    /// Whether the sender's own direct-message sessions are also in scope.
    pub include_dms: bool,
}

impl SenderScope {
    /// Whether a session with these stored columns is in scope; the predicate
    /// the store applies on every search and listing route.
    #[must_use]
    pub fn admits(
        &self,
        source: Option<&str>,
        user_id: Option<&str>,
        chat_id: Option<&str>,
        chat_type: Option<&str>,
    ) -> bool {
        let Some(user_id) = user_id else {
            return false;
        };
        if self.user_id.is_empty()
            || user_id != self.user_id
            || source != Some(self.source.as_str())
        {
            return false;
        }
        chat_id == Some(self.chat_id.as_str()) || (self.include_dms && chat_type == Some("dm"))
    }
}

/// Stored platform origin of one session row: who started it, in which chat,
/// and what kind of chat that was.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionOrigin {
    /// Sender the session is attributed to; `None` when unattributed.
    pub user_id: Option<String>,
    /// Chat the session belongs to; `None` for origin-less sessions.
    pub chat_id: Option<String>,
    /// Platform chat kind (`dm`, `group`, `channel`); `None` when unknown.
    pub chat_type: Option<String>,
}

/// Maximum compact JSON size accepted for one session tool pin.
pub const MAX_TOOL_PIN_BYTES: usize = 4 * 1024 * 1024;
/// Maximum Unicode character length of a pinned tool name.
pub const MAX_TOOL_NAME_CHARS: usize = 256;
/// Maximum Unicode character length of the delegation-backend pin.
pub const MAX_DELEGATION_BACKEND_CHARS: usize = 64;

/// A versioned `session.tools` freeze pin or its legacy list of tool names.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToolPin {
    /// Full tool definitions plus their execution-owner metadata.
    Snapshot(ToolSnapshotPin),
    /// Historical tool-name list, retained for backwards compatibility.
    Legacy(Vec<String>),
}

/// Full `session.tools` freeze pin.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolSnapshotPin {
    /// Identity of the code that produced the tool definitions.
    pub version: String,
    /// Pinned provider-facing tool definitions in request order.
    pub tools: Vec<serde_json::Value>,
    /// Backend from which the pinned delegation tool was built.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_backend"
    )]
    pub delegation_backend: Option<String>,
    /// Advertised names whose execution belongs to the memory provider.
    ///
    /// `None` is a legacy pin with no owner metadata. `Some(vec![])` explicitly
    /// records that every pinned tool belongs to the ordinary registry.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_memory_names"
    )]
    pub memory_provider_tool_names: Option<Vec<String>>,
    /// Output schema an unfinished delegated child still owes on continuation.
    ///
    /// Travels with the persisted session metadata so a fresh process still
    /// enforces the child's machine-validated output contract after a restart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owed_output_schema: Option<serde_json::Value>,
}

impl ToolPin {
    /// Validate the worker `session.tools` contract before persistence.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::Validation`] when a legacy or memory-owned name
    /// is empty or oversized, or the delegation backend exceeds its bound.
    pub fn validate(&self) -> HermesResult<()> {
        match self {
            Self::Legacy(names) => validate_tool_names(names, "legacy tool"),
            Self::Snapshot(snapshot) => {
                if snapshot
                    .delegation_backend
                    .as_deref()
                    .is_some_and(|backend| backend.chars().count() > MAX_DELEGATION_BACKEND_CHARS)
                {
                    return Err(HermesError::Validation(format!(
                        "delegation_backend exceeds {MAX_DELEGATION_BACKEND_CHARS} characters"
                    )));
                }
                if let Some(names) = snapshot.memory_provider_tool_names.as_deref() {
                    validate_tool_names(names, "memory-provider tool")?;
                }
                Ok(())
            }
        }
    }

    /// Encode one validated pin, bounded to [`MAX_TOOL_PIN_BYTES`].
    ///
    /// # Errors
    ///
    /// Returns a validation error for an invalid pin or an oversized encoding,
    /// and a serialization error if JSON encoding fails.
    pub fn to_json(&self) -> HermesResult<String> {
        self.validate()?;
        let encoded = serde_json::to_string(self)?;
        if encoded.len() > MAX_TOOL_PIN_BYTES {
            return Err(HermesError::Validation(format!(
                "session tool pin exceeds {MAX_TOOL_PIN_BYTES} bytes"
            )));
        }
        Ok(encoded)
    }

    /// Decode and validate one persisted pin.
    ///
    /// # Errors
    ///
    /// Returns a validation error for an oversized or invalid pin and a
    /// serialization error for malformed JSON or an unknown snapshot shape.
    pub fn from_json(encoded: &str) -> HermesResult<Self> {
        if encoded.len() > MAX_TOOL_PIN_BYTES {
            return Err(HermesError::Validation(format!(
                "session tool pin exceeds {MAX_TOOL_PIN_BYTES} bytes"
            )));
        }
        let pin: Self = serde_json::from_str(encoded)?;
        pin.validate()?;
        Ok(pin)
    }
}

fn validate_tool_names(names: &[String], kind: &str) -> HermesResult<()> {
    if names
        .iter()
        .any(|name| name.is_empty() || name.chars().count() > MAX_TOOL_NAME_CHARS)
    {
        return Err(HermesError::Validation(format!(
            "{kind} names must contain 1..={MAX_TOOL_NAME_CHARS} characters"
        )));
    }
    Ok(())
}

fn deserialize_backend<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    String::deserialize(deserializer).map(Some)
}

fn deserialize_memory_names<'de, D>(deserializer: D) -> Result<Option<Vec<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Vec::<String>::deserialize(deserializer).map(Some)
}

/// Visibility scope for a persisted memory entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MemoryScope {
    /// Guidance visible to the agent itself, such as working preferences.
    Agent,
    /// Durable facts explicitly scoped to the user.
    User,
}

impl MemoryScope {
    /// Return the canonical lowercase SQLite representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::User => "user",
        }
    }

    /// Parse a case-insensitive canonical scope string.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "agent" => Some(Self::Agent),
            "user" => Some(Self::User),
            _ => None,
        }
    }
}

/// A durable agent or user memory entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEntry {
    /// Stable UUID-like memory identifier.
    pub id: String,
    /// Whether the entry belongs to the agent or the user.
    pub scope: MemoryScope,
    /// Scope-unique memory key.
    pub key: String,
    /// Memory body.
    pub content: String,
    /// Searchable tags attached to the entry.
    pub tags: Vec<String>,
    /// Last update timestamp in UTC.
    #[serde(with = "time::serde::rfc3339")]
    pub updated_at: OffsetDateTime,
}

/// A configured cron job persisted by the state store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CronJobRecord {
    /// Stable job identifier.
    pub id: String,
    /// Human-readable job name.
    pub name: String,
    /// Cron expression controlling execution.
    pub schedule: String,
    /// Prompt sent when the job fires.
    pub prompt: String,
    /// Platform surface that launched or owns the job.
    pub platform: String,
    /// Optional platform-specific delivery target.
    pub target: Option<String>,
    /// Whether the scheduler should execute this job.
    pub enabled: bool,
    /// Next scheduled execution time, when known.
    #[serde(default, with = "time::serde::rfc3339::option")]
    pub next_run_at: Option<OffsetDateTime>,
    /// Last execution time, when the job has run.
    #[serde(default, with = "time::serde::rfc3339::option")]
    pub last_run_at: Option<OffsetDateTime>,
    /// Status of the most recent execution.
    pub last_status: Option<String>,
    /// Creation timestamp in UTC.
    #[serde(with = "time::serde::rfc3339")]
    pub created_at: OffsetDateTime,
}

/// A single execution record for a cron job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CronRunRecord {
    /// SQLite-assigned execution identifier.
    pub id: i64,
    /// Parent cron job identifier.
    pub job_id: String,
    /// Execution start timestamp in UTC.
    #[serde(with = "time::serde::rfc3339")]
    pub started_at: OffsetDateTime,
    /// Execution completion timestamp, or `None` while still running.
    #[serde(default, with = "time::serde::rfc3339::option")]
    pub finished_at: Option<OffsetDateTime>,
    /// Terminal or in-progress status label.
    pub status: String,
    /// Short human-readable execution summary.
    pub summary: String,
}

/// A durable response payload associated with a stored session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredResponse {
    /// Stable response identifier.
    pub id: String,
    /// Session that produced the response.
    pub session_id: SessionId,
    /// Model identifier used to produce the response.
    pub model: String,
    /// Terminal or in-progress response status.
    pub status: String,
    /// Opaque JSON payload, stored without interpretation.
    pub payload_json: String,
    /// Creation timestamp in UTC.
    #[serde(with = "time::serde::rfc3339")]
    pub created_at: OffsetDateTime,
}

/// An audit record for a context compression pass.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompressionRecord {
    /// SQLite-assigned compression identifier.
    pub id: i64,
    /// Session whose transcript was compressed.
    pub session_id: SessionId,
    /// Number of messages before compression.
    pub before_count: usize,
    /// Number of messages retained after compression.
    pub after_count: usize,
    /// Human-readable note describing the compression result.
    pub summary_note: String,
    /// Compression timestamp in UTC.
    #[serde(with = "time::serde::rfc3339")]
    pub created_at: OffsetDateTime,
}

/// The delivery evidence a settled queued-correction transfer carries.
///
/// A transfer that reached a running turn and then ended interrupted settles
/// with the finest evidence known: `consumed` when a response came back from a
/// request carrying it, `needs_confirmation` when it was sent and none came
/// back, and `unknown` when the delivery could not be confirmed at all. The
/// evidence never changes an outcome; it only answers what a receipt may tell
/// the caller that queued the correction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SteerEvidence {
    /// A response came back from a request carrying the correction.
    Consumed,
    /// The correction was sent and no response came back before the turn ended.
    NeedsConfirmation,
    /// The delivery could not be confirmed.
    Unknown,
}

impl SteerEvidence {
    /// The canonical stored spelling of this evidence.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Consumed => "consumed",
            Self::NeedsConfirmation => "needs_confirmation",
            Self::Unknown => "unknown",
        }
    }

    /// Parse the canonical stored spelling, rejecting every other value.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "consumed" => Some(Self::Consumed),
            "needs_confirmation" => Some(Self::NeedsConfirmation),
            "unknown" => Some(Self::Unknown),
            _ => None,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tool_pin_tests {
    use super::*;

    #[test]
    fn missing_memory_owner_metadata_stays_backward_compatible() {
        let pin = ToolPin::from_json(r#"{"version":"v1","tools":[{"name":"registry"}]}"#).unwrap();
        let ToolPin::Snapshot(snapshot) = &pin else {
            unreachable!("versioned JSON object must decode as a snapshot");
        };
        assert_eq!(snapshot.memory_provider_tool_names, None);
        assert!(
            !pin.to_json()
                .unwrap()
                .contains("memory_provider_tool_names")
        );

        let legacy = ToolPin::from_json(r#"["read_file"]"#).unwrap();
        assert_eq!(legacy, ToolPin::Legacy(vec!["read_file".to_owned()]));
    }

    #[test]
    fn explicit_empty_memory_owner_list_survives_round_trip() {
        let pin =
            ToolPin::from_json(r#"{"version":"v1","tools":[],"memory_provider_tool_names":[]}"#)
                .unwrap();
        let encoded = pin.to_json().unwrap();
        assert!(encoded.contains(r#""memory_provider_tool_names":[]"#));
        assert_eq!(ToolPin::from_json(&encoded).unwrap(), pin);
    }

    #[test]
    fn pin_validation_counts_characters_not_utf8_bytes() {
        let valid = ToolSnapshotPin {
            version: "v".to_owned(),
            tools: Vec::new(),
            delegation_backend: Some("b\u{00e9}".repeat(32)),
            memory_provider_tool_names: Some(vec!["m\u{00e9}".repeat(128)]),
            owed_output_schema: None,
        };
        assert!(ToolPin::Snapshot(valid.clone()).to_json().is_ok());

        for invalid in [
            ToolSnapshotPin {
                memory_provider_tool_names: Some(vec!["m\u{00e9}".repeat(129)]),
                ..valid.clone()
            },
            ToolSnapshotPin {
                delegation_backend: Some("b\u{00e9}".repeat(33)),
                ..valid
            },
        ] {
            assert!(ToolPin::Snapshot(invalid).to_json().is_err());
        }
    }

    #[test]
    fn malformed_memory_owner_and_backend_fields_are_rejected() {
        let malformed = vec![
            r#"{"version":"v","tools":[],"memory_provider_tool_names":"bad"}"#.to_owned(),
            r#"{"version":"v","tools":[],"memory_provider_tool_names":null}"#.to_owned(),
            r#"{"version":"v","tools":[],"delegation_backend":null}"#.to_owned(),
            r#"{"version":"v","tools":[],"memory_provider_tool_names":[""]}"#.to_owned(),
            format!(
                r#"{{"version":"v","tools":[],"memory_provider_tool_names":["{}"]}}"#,
                "m".repeat(257)
            ),
            format!(
                r#"{{"version":"v","tools":[],"delegation_backend":"{}"}}"#,
                "b".repeat(65)
            ),
            r#"{"version":"v","tools":[],"extra":true}"#.to_owned(),
            r#"[""]"#.to_owned(),
        ];
        for encoded in malformed {
            assert!(ToolPin::from_json(&encoded).is_err(), "accepted {encoded}");
        }
    }

    #[test]
    fn oversized_pin_is_rejected_after_serialization() {
        let pin = ToolPin::Snapshot(ToolSnapshotPin {
            version: "v".to_owned(),
            tools: vec![serde_json::Value::String("x".repeat(MAX_TOOL_PIN_BYTES))],
            delegation_backend: None,
            memory_provider_tool_names: Some(vec!["mem_recall".to_owned()]),
            owed_output_schema: None,
        });
        assert!(pin.to_json().is_err());
    }
}
