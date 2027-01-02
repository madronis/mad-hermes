//! Planning, persistent state, skills, clarification, and delegation tools.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_core::{
    HermesError, HermesResult, Message, SecretScope, SessionId, validate_subagent_schema_definition,
};
use hermes_security::{Redactor, derived_redaction_generation};
use hermes_skills::{
    SkillFrontmatter, SkillLoadOutcome, SkillRecord, SkillUsageLedger, SkillViewDedup,
    SkillViewOutcome, capture_required_environment_variables, serve_skill_file,
};
use hermes_storage::{
    AnchoredView, CronJobRecord, CronRunRecord, MemoryScope, RowVisibility, SearchHit, SearchSort,
    SenderScope, SessionOrigin, StateStore, StoredMessage,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use time::format_description::well_known::Rfc3339;
use time::{OffsetDateTime, UtcOffset};
use tokio::task::JoinSet;
use uuid::Uuid;

use crate::cronjob_consent::{
    ConsentDisposition, ConsentJob, ScheduleKind, ScheduleSpec, plan_create_in, plan_edit,
};
use crate::trait_def::{ApprovalGrantHandle, PreparedApproval, Tool, ToolContext, ToolResult};

const DEFAULT_SEARCH_LIMIT: usize = 20;
const MAX_SEARCH_LIMIT: usize = 100;
const MAX_SEARCH_QUERY_BYTES: usize = 512;
const DEFAULT_SCROLL_WINDOW: usize = 5;
const MAX_SCROLL_WINDOW: usize = 100;
const LATER_PROMPTS: usize = 8;
const LATER_PROMPT_CHARS: usize = 300;
const HYDRATED_WINDOW_CHARS: usize = 4_000;
const BOOKEND_CHARS: usize = 1_200;
const SCROLL_TOTAL_CHARS: usize = 8_000;
const SCROLL_MESSAGE_CHARS: usize = 4_000;
const MAX_SESSION_ID_ARG_BYTES: usize = 256;
const DEFAULT_MEMORY_LIST_LIMIT: usize = 50;
const MAX_MEMORY_LIST_LIMIT: usize = 100;
const MAX_MEMORY_KEY_BYTES: usize = 128;
const MAX_MEMORY_CONTENT_BYTES: usize = 4_096;
const MAX_MEMORY_TAGS: usize = 16;
const MAX_MEMORY_TAG_BYTES: usize = 48;
const MAX_STRING_ARRAY_ITEMS: usize = 64;
const MAX_STRING_ARRAY_ITEM_BYTES: usize = 256;
const MAX_TODO_SESSIONS: usize = 256;
const MAX_TODO_ITEMS_PER_SESSION: usize = 128;
const MAX_TODO_TEXT_BYTES: usize = 1_024;
const MAX_CRON_JOBS_PER_SESSION: usize = 64;
const MAX_CRON_NAME_BYTES: usize = 128;
const MAX_CRON_SCHEDULE_BYTES: usize = 256;
const MAX_CRON_PROMPT_BYTES: usize = 8_192;
const MAX_CRON_PLATFORM_BYTES: usize = 64;
const MAX_SKILL_VIEW_BYTES: usize = 128 * 1024;
const MAX_DELEGATE_TASK_BYTES: usize = 16 * 1024;
const MAX_DELEGATE_CONTEXT_BYTES: usize = 16 * 1024;
const MAX_DELEGATE_LABEL_BYTES: usize = 64;
const MAX_PARALLEL_DELEGATE_TASKS: usize = 8;
const MAX_DELEGATE_CHILDREN_PER_SESSION: usize = 16;
const MAX_DELEGATE_SESSIONS: usize = 256;
const DELEGATE_CAPPED_TTL: Duration = Duration::from_hours(24);
const MAX_PARENT_WALK_HOPS: usize = 64;
/// Direct session read shape: the first messages of a long session's
/// transcript that a read reply carries.
const READ_HEAD_MESSAGES: usize = 20;
/// Direct session read shape: the last messages of a long session's
/// transcript that a read reply carries.
const READ_TAIL_MESSAGES: usize = 10;
/// Direct session read shape: per-message content budget, so one archived
/// tool result stored as a message cannot come back verbatim. Bounding the
/// message count is not enough when content per message is unbounded.
const READ_MAX_CONTENT_BYTES: usize = 2_000;

/// One item in the in-memory planning checklist.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TodoItem {
    /// Stable, process-local item identifier.
    pub id: u64,
    /// Checklist item text.
    pub text: String,
    /// Whether the item has been completed.
    pub done: bool,
}

#[derive(Debug)]
struct SessionChecklist {
    next_id: u64,
    last_touched: u64,
    items: Vec<TodoItem>,
}

#[derive(Debug, Default)]
struct TodoStore {
    tick: u64,
    sessions: HashMap<SessionId, SessionChecklist>,
}

impl TodoStore {
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn evict_oldest_if_full(&mut self, incoming: &SessionId) {
        if self.sessions.contains_key(incoming) || self.sessions.len() < MAX_TODO_SESSIONS {
            return;
        }
        let oldest = self
            .sessions
            .iter()
            .min_by(|(left_id, left), (right_id, right)| {
                left.last_touched
                    .cmp(&right.last_touched)
                    .then_with(|| left_id.as_str().cmp(right_id.as_str()))
            })
            .map(|(id, _)| id.clone());
        if let Some(id) = oldest {
            self.sessions.remove(&id);
        }
    }
}

/// Bounded, session-scoped task checklists shared by clones of the tool.
#[derive(Debug, Clone)]
pub struct TodoTool {
    sessions: Arc<Mutex<TodoStore>>,
}

impl Default for TodoTool {
    fn default() -> Self {
        Self::new()
    }
}

impl TodoTool {
    /// Construct empty session checklists with 1-based item identifiers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            sessions: Arc::new(Mutex::new(TodoStore::default())),
        }
    }

    /// Remove and discard any checklist stored for `session_id`, returning
    /// `true` when an entry was removed.
    pub fn evict_session(&self, session_id: &SessionId) -> bool {
        self.sessions
            .lock()
            .is_ok_and(|mut store| store.sessions.remove(session_id).is_some())
    }

    fn sessions(&self) -> HermesResult<MutexGuard<'_, TodoStore>> {
        self.sessions
            .lock()
            .map_err(|_| HermesError::Tool("todo checklist mutex is poisoned".to_owned()))
    }
}

#[async_trait]
impl Tool for TodoTool {
    fn name(&self) -> &str {
        "todo"
    }

    fn description(&self) -> &str {
        "Add, list, toggle, or clear items in a session-local planning checklist."
    }

    fn toolset(&self) -> &str {
        "planning"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "list", "toggle", "clear"]},
                "text": {"type": "string", "maxLength": MAX_TODO_TEXT_BYTES},
                "id": {"type": "integer", "minimum": 1}
            },
            "required": ["action"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        match action(&args)? {
            "add" => {
                let raw_text = raw_required_any_string(&args, &["text", "item", "task"])?;
                validate_inline_text("todo", "text", raw_text, MAX_TODO_TEXT_BYTES)?;
                let text = raw_text.trim();
                let mut store = self.sessions()?;
                store.evict_oldest_if_full(&ctx.session_id);
                let touched = store.next_tick();
                let checklist = store
                    .sessions
                    .entry(ctx.session_id.clone())
                    .or_insert_with(|| SessionChecklist {
                        next_id: 1,
                        last_touched: touched,
                        items: Vec::new(),
                    });
                checklist.last_touched = touched;
                if checklist.items.len() >= MAX_TODO_ITEMS_PER_SESSION {
                    return Err(HermesError::Validation(format!(
                        "1 item was not saved: the list already holds {MAX_TODO_ITEMS_PER_SESSION} \
                         items including finished ones. Remove or merge finished work, then add \
                         the item again."
                    )));
                }
                let id = checklist.next_id;
                checklist.next_id = checklist.next_id.checked_add(1).ok_or_else(|| {
                    HermesError::Tool("todo item identifier space exhausted".to_owned())
                })?;
                let item = TodoItem {
                    id,
                    text: text.to_owned(),
                    done: false,
                };
                checklist.items.push(item.clone());
                json_output(json!({"action": "add", "item": item}))
            }
            "list" => {
                let mut store = self.sessions()?;
                let items = if store.sessions.contains_key(&ctx.session_id) {
                    let touched = store.next_tick();
                    store
                        .sessions
                        .get_mut(&ctx.session_id)
                        .map_or_else(Vec::new, |checklist| {
                            checklist.last_touched = touched;
                            checklist.items.clone()
                        })
                } else {
                    Vec::new()
                };
                json_output(json!({"action": "list", "items": items, "count": items.len()}))
            }
            "toggle" => {
                let id = args
                    .get("id")
                    .and_then(Value::as_u64)
                    .filter(|value| *value >= 1)
                    .ok_or_else(|| {
                        HermesError::Validation(
                            "toggle requires a positive integer 'id'".to_owned(),
                        )
                    })?;
                let mut store = self.sessions()?;
                let touched = store.next_tick();
                let Some(checklist) = store.sessions.get_mut(&ctx.session_id) else {
                    return Err(HermesError::NotFound(format!("todo item {id}")));
                };
                checklist.last_touched = touched;
                let item = checklist
                    .items
                    .iter_mut()
                    .find(|item| item.id == id)
                    .ok_or_else(|| HermesError::NotFound(format!("todo item {id}")))?;
                item.done = !item.done;
                json_output(json!({"action": "toggle", "item": item}))
            }
            "clear" => {
                let removed = self
                    .sessions()?
                    .sessions
                    .remove(&ctx.session_id)
                    .map_or(0, |checklist| checklist.items.len());
                json_output(json!({"action": "clear", "removed": removed, "items": []}))
            }
            other => Err(unsupported_action("todo", other)),
        }
    }
}

/// Persistent memory operations backed by the tool context's state store.
#[derive(Debug, Clone, Default)]
pub struct MemoryTool;

impl MemoryTool {
    /// Construct a persistent memory tool.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait]
impl Tool for MemoryTool {
    fn name(&self) -> &str {
        "memory"
    }

    fn description(&self) -> &str {
        "List, upsert, delete, or search durable agent and user memories."
    }

    fn toolset(&self) -> &str {
        "memory"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "upsert", "delete", "search"]},
                "scope": {"type": "string", "enum": ["agent", "user"], "default": "agent"},
                "key": {"type": "string"},
                "content": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "query": {"type": "string", "maxLength": MAX_SEARCH_QUERY_BYTES},
                "limit": {"type": "integer", "minimum": 0, "maximum": MAX_MEMORY_LIST_LIMIT},
                "offset": {"type": "integer", "minimum": 0}
            },
            "required": ["action"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let action = action(&args)?;
        if ctx.delegation_depth > 0 && matches!(action, "upsert" | "delete") {
            return Err(HermesError::Security(format!(
                "subagents cannot modify persistent memory with '{action}'"
            )));
        }
        if !ctx.store.memory_enabled() {
            return Err(HermesError::Tool(
                "persistent memory is disabled by configuration".to_owned(),
            ));
        }
        match action {
            "list" => {
                let scope = optional_scope(&args)?;
                let limit = optional_usize(
                    &args,
                    "limit",
                    DEFAULT_MEMORY_LIST_LIMIT,
                    MAX_MEMORY_LIST_LIMIT,
                )?;
                let offset = optional_usize(&args, "offset", 0, usize::MAX)?;
                let all_entries = ctx.store.list_memory(scope)?;
                let total = all_entries.len();
                let entries: Vec<_> = all_entries.into_iter().skip(offset).take(limit).collect();
                let truncated = offset.saturating_add(entries.len()) < total;
                json_output(json!({
                    "action": "list",
                    "entries": entries,
                    "count": entries.len(),
                    "total": total,
                    "offset": offset,
                    "limit": limit,
                    "truncated": truncated,
                }))
            }
            "upsert" => {
                let scope = optional_scope(&args)?.unwrap_or(MemoryScope::Agent);
                let raw_key = raw_required_string(&args, "key")?;
                validate_memory_key(raw_key)?;
                let key = raw_key.trim();
                let raw_content = raw_required_string(&args, "content")?;
                validate_memory_content(raw_content)?;
                let redacted = Redactor::redact_text(raw_content, Some(ctx.secrets.as_ref()));
                validate_memory_content(&redacted)?;
                if redacted.trim().is_empty() {
                    return Err(HermesError::Validation(
                        "'content' must be a non-empty string".to_owned(),
                    ));
                }
                let content = redacted.trim();
                let tags = validated_memory_tags(args.get("tags"), Some(ctx.secrets.as_ref()))?;
                let entry = ctx.store.upsert_memory_bounded(
                    scope,
                    key,
                    content,
                    &tags,
                    ctx.store.memory_max_entries(),
                )?;
                json_output(json!({"action": "upsert", "entry": entry}))
            }
            "delete" => {
                let scope = optional_scope(&args)?.unwrap_or(MemoryScope::Agent);
                let raw_key = raw_required_string(&args, "key")?;
                validate_memory_key(raw_key)?;
                let key = raw_key.trim();
                let deleted = ctx.store.delete_memory(scope, key)?;
                json_output(
                    json!({"action": "delete", "scope": scope, "key": key, "deleted": deleted}),
                )
            }
            "search" => {
                let query = validated_search_query(&args)?;
                let limit = search_limit(&args)?;
                let entries = ctx.store.search_memory(query, limit)?;
                json_output(
                    json!({"action": "search", "query": query, "entries": entries, "count": entries.len()}),
                )
            }
            other => Err(unsupported_action("memory", other)),
        }
    }
}

/// FTS5-backed transcript search through the state store.
#[derive(Debug, Clone, Default)]
pub struct SessionSearchTool;

impl SessionSearchTool {
    /// Construct a transcript search tool.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

const DERIVED_CACHE_MAX_ENTRIES: usize = 256;
const DERIVED_CACHE_MAX_BYTES: usize = 1_000_000;

enum DerivedCacheValue {
    Same,
    Changed(String),
}

struct DerivedTextCache {
    entries: HashMap<String, DerivedCacheValue>,
    retained_bytes: usize,
    generation: u64,
    full_scans: usize,
}

impl Default for DerivedTextCache {
    fn default() -> Self {
        Self::new()
    }
}

impl DerivedTextCache {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            retained_bytes: 0,
            generation: derived_redaction_generation(),
            full_scans: 0,
        }
    }

    fn redact(&mut self, text: &str, secrets: Option<&SecretScope>) -> String {
        let generation = derived_redaction_generation();
        self.redact_with(text, secrets, generation, Redactor::redact_text)
    }

    fn redact_with(
        &mut self,
        text: &str,
        secrets: Option<&SecretScope>,
        generation: u64,
        scan: impl FnOnce(&str, Option<&SecretScope>) -> String,
    ) -> String {
        let key = Redactor::redact_exact_values(text, secrets);
        if generation != self.generation {
            self.entries.clear();
            self.retained_bytes = 0;
            self.generation = generation;
        }
        if let Some(value) = self.entries.get(&key) {
            return match value {
                DerivedCacheValue::Same => key.clone(),
                DerivedCacheValue::Changed(output) => output.clone(),
            };
        }

        self.full_scans = self.full_scans.saturating_add(1);
        let output = scan(text, secrets);
        let output_cost = if output == key { 0 } else { output.len() };
        let Some(cost) = key.len().checked_add(output_cost) else {
            return output;
        };
        if self.entries.len() < DERIVED_CACHE_MAX_ENTRIES
            && let Some(retained_bytes) = self.retained_bytes.checked_add(cost)
            && retained_bytes <= DERIVED_CACHE_MAX_BYTES
        {
            let value = if output == key {
                DerivedCacheValue::Same
            } else {
                DerivedCacheValue::Changed(output.clone())
            };
            self.entries.insert(key, value);
            self.retained_bytes = retained_bytes;
        }
        output
    }
}

/// How much recall the caller keeps under `group_sessions.recall_scope`.
///
/// A config that cannot be read fails closed: it reads as the sender scope
/// with no operators, so a broken config never reopens shared group recall.
enum RecallConfig {
    /// `group_sessions.recall_scope: shared` (default): unlimited recall.
    Shared,
    /// `group_sessions.recall_scope: sender`, with its operator list.
    Sender { operators: Vec<String> },
}

enum CallerTurnOrigin {
    Found {
        platform: String,
        origin: SessionOrigin,
    },
    UnattributedLocal,
    FailClosed,
}

const fn deny_all_sender_scope() -> SenderScope {
    SenderScope {
        source: String::new(),
        user_id: String::new(),
        chat_id: String::new(),
        include_dms: false,
    }
}

/// The recall limit for this caller, or `None` only for an unattributed local
/// session. Messaging callers are always constrained to their stored sender and
/// platform, including direct messages and every failure case.
fn sender_recall_scope(ctx: &ToolContext, operators: &[String]) -> Option<SenderScope> {
    match caller_turn_origin(ctx) {
        CallerTurnOrigin::UnattributedLocal => None,
        CallerTurnOrigin::FailClosed => Some(deny_all_sender_scope()),
        CallerTurnOrigin::Found { platform, origin } => {
            let Some(chat_type) = origin
                .chat_type
                .as_deref()
                .map(str::trim)
                .filter(|value| !value.is_empty())
            else {
                return Some(deny_all_sender_scope());
            };
            let Some(user_id) = origin
                .user_id
                .as_deref()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(ToOwned::to_owned)
            else {
                return Some(deny_all_sender_scope());
            };
            let is_dm = chat_type.eq_ignore_ascii_case("dm");
            let include_dms = is_dm
                || operators
                    .iter()
                    .any(|operator| operator.trim() == format!("{platform}:{user_id}"));
            Some(SenderScope {
                source: platform,
                user_id,
                chat_id: origin.chat_id.unwrap_or_default(),
                include_dms,
            })
        }
    }
}

/// Resolve the live turn's chat origin without converting incomplete or broken
/// lineage into unlimited recall.
fn caller_turn_origin(ctx: &ToolContext) -> CallerTurnOrigin {
    let mut current = ctx.session_id.clone();
    let mut visited = HashSet::new();
    visited.insert(current.as_str().to_owned());
    for _ in 0..MAX_PARENT_WALK_HOPS {
        let Ok(Some(meta)) = ctx.store.get_session(&current) else {
            return CallerTurnOrigin::FailClosed;
        };
        let Ok(Some(origin)) = ctx.store.get_session_origin(&current) else {
            return CallerTurnOrigin::FailClosed;
        };
        if origin
            .chat_type
            .as_deref()
            .is_some_and(|chat_type| !chat_type.trim().is_empty())
        {
            let attributed = origin
                .user_id
                .as_deref()
                .is_some_and(|user_id| !user_id.trim().is_empty());
            return if attributed && !meta.platform.trim().is_empty() {
                CallerTurnOrigin::Found {
                    platform: meta.platform,
                    origin,
                }
            } else {
                CallerTurnOrigin::FailClosed
            };
        }
        let Some(parent) = meta.parent_session_id else {
            return if is_local_recall_platform(&meta.platform) {
                CallerTurnOrigin::UnattributedLocal
            } else {
                CallerTurnOrigin::FailClosed
            };
        };
        if !visited.insert(parent.as_str().to_owned()) {
            return CallerTurnOrigin::FailClosed;
        }
        current = parent;
    }
    CallerTurnOrigin::FailClosed
}

fn is_local_recall_platform(platform: &str) -> bool {
    matches!(platform.trim(), "cli" | "tui" | "desktop" | "test")
}

/// Load the effective recall config from the caller's profile home.
///
/// An absent config file is the default (shared recall). An unreadable or
/// unparseable one must not silently drop an established
/// `recall_scope: sender`: it reads as the sender scope with no operators.
fn recall_config(ctx: &ToolContext) -> RecallConfig {
    match hermes_core::HermesConfig::load(&ctx.hermes_home.config_file()) {
        Ok(config) => {
            let operators = &config.group_sessions.recall_operators;
            if operators.len() > hermes_core::config::MAX_RECALL_OPERATORS
                || operators
                    .iter()
                    .any(|operator| operator.len() > hermes_core::config::MAX_RECALL_OPERATOR_BYTES)
            {
                tracing::warn!(
                    "session_search: recall operator limits exceeded; scoping recall to the sender"
                );
                return RecallConfig::Sender {
                    operators: Vec::new(),
                };
            }
            if config.group_sessions.recall_scope == hermes_core::RecallScope::Sender {
                RecallConfig::Sender {
                    operators: config.group_sessions.recall_operators,
                }
            } else {
                RecallConfig::Shared
            }
        }
        Err(error) => {
            tracing::warn!(
                error = %error,
                "session_search: config.yaml unreadable; scoping group recall to the sender"
            );
            RecallConfig::Sender {
                operators: Vec::new(),
            }
        }
    }
}

/// The stored `(platform, origin)` pair for one session row, when it exists.
fn session_row_origin(ctx: &ToolContext, session_id: &str) -> Option<(String, SessionOrigin)> {
    let id = SessionId(session_id.to_owned());
    let meta = ctx.store.get_session(&id).ok()??;
    let origin = ctx.store.get_session_origin(&id).ok()??;
    Some((meta.platform, origin))
}

/// Whether `session_id`'s stored row is inside `scope` (`None` = always true).
fn session_in_scope(ctx: &ToolContext, scope: Option<&SenderScope>, session_id: &str) -> bool {
    let Some(scope) = scope else {
        return true;
    };
    session_row_origin(ctx, session_id).is_some_and(|(platform, origin)| {
        scope.admits(
            Some(platform.as_str()),
            origin.user_id.as_deref(),
            origin.chat_id.as_deref(),
            origin.chat_type.as_deref(),
        )
    })
}

/// The validated optional `session_id` argument (present and non-blank, or absent).
fn optional_session_id(args: &Value) -> HermesResult<Option<String>> {
    let Some(raw) = args.get("session_id").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let raw = raw
        .as_str()
        .ok_or_else(|| HermesError::Validation("'session_id' must be a string".to_owned()))?;
    validate_inline_text(
        "session_search",
        "session_id",
        raw,
        MAX_SESSION_ID_ARG_BYTES,
    )?;
    Ok(Some(raw.trim().to_owned()))
}

/// The validated optional `query` argument: absent means browse, present must
/// be non-blank and bounded like a required one.
fn optional_search_query(args: &Value) -> HermesResult<Option<String>> {
    if args.get("query").is_none_or(Value::is_null) {
        return Ok(None);
    }
    validated_search_query(args).map(|query| Some(query.to_owned()))
}

fn redact_search_hit_snippets(
    hits: &mut [hermes_storage::SearchHit],
    secrets: &hermes_core::SecretScope,
    mask: &mut DerivedTextCache,
) {
    for hit in hits {
        hit.snippet = mask.redact(&hit.snippet, Some(secrets));
    }
}

fn optional_sort(args: &Value) -> HermesResult<Option<SearchSort>> {
    let Some(raw) = optional_string(args, "sort")? else {
        return Ok(None);
    };
    validate_inline_text("session_search", "sort", raw, 32)?;
    SearchSort::parse(raw).map(Some).ok_or_else(|| {
        HermesError::Validation("'sort' must be relevance, newest, or oldest".to_owned())
    })
}

fn optional_role_filter(args: &Value) -> HermesResult<Option<Vec<String>>> {
    let Some(value) = args.get("role_filter").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    if let Some(raw) = value.as_str() {
        validate_inline_text("session_search", "role_filter", raw, 64)?;
        let trimmed = raw.trim();
        return Ok((!trimmed.is_empty()).then(|| vec![trimmed.to_owned()]));
    }
    let roles = string_array(Some(value))?;
    Ok((!roles.is_empty()).then_some(roles))
}

fn optional_message_id(args: &Value) -> HermesResult<Option<i64>> {
    match args.get("around_message_id") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let parsed = value.as_i64().filter(|value| *value > 0).ok_or_else(|| {
                HermesError::Validation("'around_message_id' must be a positive integer".to_owned())
            })?;
            Ok(Some(parsed))
        }
    }
}

fn sort_search_hits(hits: &mut [SearchHit], sort: SearchSort) {
    match sort {
        SearchSort::Relevance => hits.sort_by(|left, right| {
            left.rank
                .total_cmp(&right.rank)
                .then_with(|| {
                    right
                        .timestamp
                        .unwrap_or(0)
                        .cmp(&left.timestamp.unwrap_or(0))
                })
                .then_with(|| left.message_id.cmp(&right.message_id))
        }),
        SearchSort::Newest => hits.sort_by(|left, right| {
            right
                .timestamp
                .unwrap_or(0)
                .cmp(&left.timestamp.unwrap_or(0))
                .then_with(|| left.rank.total_cmp(&right.rank))
                .then_with(|| right.message_id.cmp(&left.message_id))
        }),
        SearchSort::Oldest => hits.sort_by(|left, right| {
            left.timestamp
                .unwrap_or(0)
                .cmp(&right.timestamp.unwrap_or(0))
                .then_with(|| left.rank.total_cmp(&right.rank))
                .then_with(|| left.message_id.cmp(&right.message_id))
        }),
    }
}

fn search_hits_for_session(
    store: &StateStore,
    session_id: &SessionId,
    query: &str,
    role_filter: Option<&[String]>,
    limit: usize,
    sort: SearchSort,
    scope: Option<&SenderScope>,
) -> HermesResult<Vec<SearchHit>> {
    let own = [session_id.clone()];
    let mut hits = store.search_messages(
        query,
        Some(own.as_slice()),
        role_filter,
        limit,
        0,
        sort,
        scope,
        false,
    )?;
    if hits.len() >= limit {
        return Ok(hits);
    }
    let lineage = store
        .session_compression_lineage(session_id.as_str())
        .unwrap_or_else(|_| vec![session_id.as_str().to_owned()]);
    let others: Vec<SessionId> = lineage
        .into_iter()
        .filter(|id| id.as_str() != session_id.as_str())
        .map(SessionId)
        .collect();
    if others.is_empty() {
        return Ok(hits);
    }
    let archived = store.search_messages(
        query,
        Some(&others),
        role_filter,
        limit,
        0,
        sort,
        scope,
        true,
    )?;
    for hit in archived {
        if !hits.iter().any(|existing| {
            existing.message_id == hit.message_id && existing.session_id == hit.session_id
        }) {
            hits.push(hit);
        }
    }
    sort_search_hits(&mut hits, sort);
    hits.truncate(limit);
    Ok(hits)
}

fn shaped_stored_message(
    stored: &StoredMessage,
    secrets: &hermes_core::SecretScope,
    max_chars: Option<usize>,
    anchor: bool,
    mask: &mut DerivedTextCache,
) -> Value {
    let redacted = mask.redact(&stored.message.content, Some(secrets));
    let total_chars = redacted.chars().count();
    let (content, truncated) = match max_chars {
        Some(max) if total_chars > max => {
            let mut cut: String = redacted.chars().take(max).collect();
            if max > 0 {
                cut.push('…');
            }
            (cut, true)
        }
        _ => (redacted, false),
    };
    let mut redact = |text: &str| mask.redact(text, Some(secrets));
    let mut entry = json!({
        "id": stored.id,
        "role": stored.message.role,
        "content": content,
        "timestamp": stored.message.created_at.unix_timestamp(),
    });
    if truncated {
        entry["content_truncated"] = json!(true);
        entry["original_content_chars"] = json!(total_chars);
    }
    if let Some(tool_name) = stored
        .message
        .name
        .as_deref()
        .filter(|name| !name.is_empty())
    {
        entry["tool_name"] = json!(redacted_read_field_with(tool_name, &mut redact));
    }
    if let Some(call_id) = stored
        .message
        .tool_call_id
        .as_deref()
        .filter(|call_id| !call_id.is_empty())
    {
        entry["tool_call_id"] = json!(redacted_read_field_with(call_id, &mut redact));
    }
    if !stored.message.tool_calls.is_empty() {
        entry["tool_calls"] = json!(
            stored
                .message
                .tool_calls
                .iter()
                .map(|call| {
                    let arguments =
                        redacted_json_strings_with(&call.arguments, &mut redact).to_string();
                    let mut arguments = redacted_read_field_with(&arguments, &mut redact);
                    if arguments.chars().count() > 1_000 {
                        let mut cut: String = arguments.chars().take(1_000).collect();
                        cut.push('…');
                        arguments = cut;
                    }
                    json!({
                        "id": redacted_read_field_with(&call.id, &mut redact),
                        "name": redacted_read_field_with(&call.name, &mut redact),
                        "arguments": arguments,
                    })
                })
                .collect::<Vec<_>>()
        );
    }
    if anchor {
        entry["anchor"] = json!(true);
    }
    entry
}

/// Session metadata needed to distinguish compression continuation from a new
/// conversation, branch, or delegated child.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionSearchLineage {
    /// Stable session identifier.
    pub session_id: String,
    /// Recorded parent, if any.
    pub parent_session_id: Option<String>,
    /// Recorded end reason.
    pub end_reason: Option<String>,
    /// Platform/source label.
    pub source: Option<String>,
    /// Creator kind, such as `subagent`.
    pub created_source: Option<String>,
    /// Creator-owned lineage markers.
    pub model_config: Option<Value>,
    /// Start time used to choose the newest continuation.
    pub started_at: Option<i64>,
}

/// Whether `child` continues `parent` by compression. `/new`, `/branch`, tool
/// sessions, and chat-level subagents are separate conversations. A subagent's
/// own compressed segments do continue each other, and adoption/reset markers
/// are honored exactly where they were recorded.
#[must_use]
pub fn continues_by_compression(
    child: &SessionSearchLineage,
    parent: &SessionSearchLineage,
) -> bool {
    let child_config = child.model_config.as_ref().and_then(Value::as_object);
    let parent_config = parent.model_config.as_ref().and_then(Value::as_object);
    if child.created_source.as_deref() == Some("subagent")
        && !["_reset_from", "_chat_adopted"]
            .into_iter()
            .any(|key| child_config.is_some_and(|config| config.contains_key(key)))
    {
        let parent_is_subagent = matches!(parent.created_source.as_deref(), Some("subagent"))
            || matches!(parent.source.as_deref(), Some("subagent"))
            || parent_config.is_some_and(|config| config.contains_key("_delegate_from"));
        let parent_was_adopted =
            parent_config.is_some_and(|config| config.contains_key("_chat_adopted"));
        if parent_was_adopted || !parent_is_subagent {
            return false;
        }
    }
    parent.end_reason.as_deref() == Some("compression")
        && child.source.as_deref() != Some("tool")
        && ["_branched_from", "_delegate_from", "_reset_from"]
            .into_iter()
            .all(|marker| {
                child_config
                    .and_then(|config| config.get(marker))
                    .and_then(Value::as_str)
                    != Some(parent.session_id.as_str())
            })
}

fn lineage_map(records: &[SessionSearchLineage]) -> HashMap<&str, &SessionSearchLineage> {
    records
        .iter()
        .map(|record| (record.session_id.as_str(), record))
        .collect()
}

fn conversation_root_with_map(
    session_id: &str,
    records: &HashMap<&str, &SessionSearchLineage>,
) -> String {
    let mut root = session_id;
    let mut visited = HashSet::from([root.to_owned()]);
    while let Some(current) = records.get(root).copied() {
        let Some(parent_id) = current.parent_session_id.as_deref() else {
            break;
        };
        if visited.contains(parent_id) {
            break;
        }
        let Some(parent) = records.get(parent_id).copied() else {
            break;
        };
        if !continues_by_compression(current, parent) {
            break;
        }
        visited.insert(parent_id.to_owned());
        root = parent_id;
    }
    root.to_owned()
}

fn lineage_tip_with_map(
    session_id: &str,
    records: &HashMap<&str, &SessionSearchLineage>,
) -> String {
    let mut tip = session_id.to_owned();
    let mut visited = HashSet::from([tip.clone()]);
    while let Some(parent) = records.get(tip.as_str()).copied() {
        let next = records
            .values()
            .copied()
            .filter(|child| {
                child.parent_session_id.as_deref() == Some(tip.as_str())
                    && continues_by_compression(child, parent)
            })
            .max_by(|left, right| {
                left.started_at
                    .cmp(&right.started_at)
                    .then_with(|| left.session_id.cmp(&right.session_id))
            });
        let Some(next) = next else {
            break;
        };
        if !visited.insert(next.session_id.clone()) {
            break;
        }
        tip.clone_from(&next.session_id);
    }
    tip
}

/// One matched row before conversation-aware search shaping.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionSearchCandidate {
    /// Session that owns the matched message.
    pub session_id: String,
    /// Match payload to retain, including its snippet and match identifier.
    pub payload: Value,
}

/// Shape search rows by the live tip of each compression conversation rather
/// than by an umbrella `/new` lineage root. Every matched conversation remains
/// visible, an archived match points at its old chat's live segment, and every
/// row carries its own `lineage_root`. Only exact duplicate tips are collapsed.
#[must_use]
pub fn shape_session_search_conversations(
    candidates: &[SessionSearchCandidate],
    records: &[SessionSearchLineage],
    limit: usize,
) -> Vec<Value> {
    let records = lineage_map(records);
    let mut seen = HashSet::new();
    let mut results = Vec::new();
    for candidate in candidates {
        if results.len() >= limit {
            break;
        }
        if !candidate.payload.is_object() {
            continue;
        }
        let tip = lineage_tip_with_map(&candidate.session_id, &records);
        if !seen.insert(tip.clone()) {
            continue;
        }
        let root = conversation_root_with_map(&candidate.session_id, &records);
        let lineage_root = if lineage_tip_with_map(&root, &records) == tip {
            root
        } else {
            tip.clone()
        };
        let mut payload = candidate.payload.clone();
        if let Some(object) = payload.as_object_mut() {
            if candidate.session_id != tip {
                object.insert(
                    "match_session_id".to_owned(),
                    Value::String(candidate.session_id.clone()),
                );
            }
            object.insert("session_id".to_owned(), Value::String(tip));
            object.insert("lineage_root".to_owned(), Value::String(lineage_root));
            results.push(payload);
        }
    }
    results
}

#[allow(clippy::too_many_arguments)]
fn build_search_entry(
    ctx: &ToolContext,
    hit: &SearchHit,
    view: &AnchoredView,
    full: bool,
    first: bool,
    sort: SearchSort,
    scope_is_none: bool,
    secrets: &SecretScope,
    mask: &mut DerivedTextCache,
) -> Value {
    let detail_label = if full { "full" } else { "compact" };
    let mut entry = json!({
        "message_id": hit.message_id,
        "match_message_id": hit.message_id,
        "session_id": hit.session_id,
        "session_title": hit.session_title,
        "role": hit.role,
        "matched_role": hit.role,
        "timestamp": hit.timestamp,
        "snippet": hit.snippet,
        "rank": hit.rank,
        "messages_before": view.before,
        "messages_after": view.after,
        "detail": detail_label,
    });
    let lineage_root = ctx
        .store
        .session_compression_lineage(hit.session_id.as_str())
        .ok()
        .and_then(|lineage| lineage.last().cloned())
        .unwrap_or_else(|| hit.session_id.as_str().to_owned());
    entry["lineage_root"] = Value::String(lineage_root);
    entry["messages"] = Value::Array(
        view.window
            .iter()
            .map(|stored| {
                shaped_stored_message(
                    stored,
                    secrets,
                    Some(HYDRATED_WINDOW_CHARS),
                    stored.id == hit.message_id,
                    mask,
                )
            })
            .collect(),
    );
    let bookend_start: &[StoredMessage] = if full {
        view.bookend_start.as_slice()
    } else {
        &[]
    };
    let bookend_end: &[StoredMessage] = if full {
        view.bookend_end.as_slice()
    } else {
        &[]
    };
    entry["bookend_start"] = Value::Array(
        bookend_start
            .iter()
            .map(|stored| shaped_stored_message(stored, secrets, Some(BOOKEND_CHARS), false, mask))
            .collect(),
    );
    entry["bookend_end"] = Value::Array(
        bookend_end
            .iter()
            .map(|stored| {
                shaped_stored_message(
                    stored,
                    secrets,
                    Some(BOOKEND_CHARS),
                    stored.id == hit.message_id,
                    mask,
                )
            })
            .collect(),
    );
    if first
        && hit.role == "user"
        && sort == SearchSort::Relevance
        && scope_is_none
        && view.after >= DEFAULT_SCROLL_WINDOW
    {
        let later_after_id = view
            .window
            .last()
            .map_or(hit.message_id, |stored| stored.id);
        let mut later = ctx
            .store
            .read_later_prompts(&hit.session_id, later_after_id, LATER_PROMPTS + 1)
            .unwrap_or_default();
        if ctx.session_id.as_str() == hit.session_id.as_str()
            && later
                .iter()
                .any(|stored| stored.visibility == RowVisibility::Active)
        {
            later.retain(|stored| stored.visibility != RowVisibility::Active);
        }
        let shown: HashSet<i64> = view
            .window
            .iter()
            .chain(view.bookend_end.iter())
            .map(|stored| stored.id)
            .collect();
        let listed: Vec<Value> = later
            .iter()
            .take(LATER_PROMPTS)
            .filter(|stored| !shown.contains(&stored.id))
            .map(|stored| {
                let mut value =
                    shaped_stored_message(stored, secrets, Some(LATER_PROMPT_CHARS), false, mask);
                if let Some(object) = value.as_object_mut() {
                    object.remove("role");
                    object.remove("timestamp");
                }
                value
            })
            .collect();
        if !listed.is_empty() {
            entry["later_user_messages"] = Value::Array(listed);
        }
        if later.len() > LATER_PROMPTS
            && later
                .last()
                .is_some_and(|stored| !shown.contains(&stored.id))
            && let Some(last) = later.last()
        {
            entry["later_user_messages_continue_at"] = json!(last.id);
        }
    }
    entry
}

fn search_payload(
    ctx: &ToolContext,
    query: &str,
    session_id: Option<&str>,
    hits: Vec<SearchHit>,
    sort: SearchSort,
    detail: &str,
    scope_is_none: bool,
) -> Value {
    let mut mask = DerivedTextCache::new();
    search_payload_using(
        ctx,
        query,
        session_id,
        hits,
        sort,
        detail,
        scope_is_none,
        &mut mask,
        || Arc::clone(&ctx.secrets),
    )
}

#[allow(clippy::too_many_arguments)]
fn search_payload_using(
    ctx: &ToolContext,
    query: &str,
    session_id: Option<&str>,
    mut hits: Vec<SearchHit>,
    sort: SearchSort,
    detail: &str,
    scope_is_none: bool,
    mask: &mut DerivedTextCache,
    after_snippets: impl FnOnce() -> Arc<SecretScope>,
) -> Value {
    redact_search_hit_snippets(&mut hits, ctx.secrets.as_ref(), mask);
    let secrets = after_snippets();
    let total = hits.len();
    let keep_roles = ["user".to_owned(), "assistant".to_owned()];
    let mut full_keys: HashSet<(String, i64)> = HashSet::new();
    let mut grouped: HashMap<String, (SessionId, Vec<i64>, bool)> = HashMap::new();
    for (index, hit) in hits.iter().enumerate() {
        let full = detail == "full" || index == 0;
        if full {
            full_keys.insert((hit.session_id.as_str().to_owned(), hit.message_id));
        }
        let group = grouped
            .entry(hit.session_id.as_str().to_owned())
            .or_insert_with(|| (hit.session_id.clone(), Vec::new(), false));
        group.1.push(hit.message_id);
        if full {
            group.2 = true;
        }
    }
    let mut views: HashMap<(String, i64), AnchoredView> = HashMap::new();
    for (session_key, (session_id, anchors, wants_bookends)) in grouped {
        let bookend = if wants_bookends { 3 } else { 0 };
        let loaded = ctx
            .store
            .read_anchored_views(
                &session_id,
                &anchors,
                DEFAULT_SCROLL_WINDOW,
                bookend,
                Some(&keep_roles),
                true,
            )
            .unwrap_or_default();
        for (anchor, view) in loaded {
            views.insert((session_key.clone(), anchor), view);
        }
    }
    let values: Vec<Value> = hits
        .iter()
        .enumerate()
        .map(|(index, hit)| {
            let first = index == 0;
            let key = (hit.session_id.as_str().to_owned(), hit.message_id);
            let full = full_keys.contains(&key);
            let view = views.remove(&key).unwrap_or_default();
            build_search_entry(
                ctx,
                hit,
                &view,
                full,
                first,
                sort,
                scope_is_none,
                secrets.as_ref(),
                mask,
            )
        })
        .collect();
    let mut payload = json!({
        "query": query,
        "hits": values,
        "count": total,
    });
    if let Some(session_id) = session_id {
        payload["session_id"] = json!(session_id);
    }
    payload
}

fn lineage_related(store: &StateStore, left: &SessionId, right: &SessionId) -> bool {
    if left == right {
        return true;
    }
    let contains = |from: &SessionId, needle: &SessionId| {
        store
            .session_compression_lineage(from.as_str())
            .is_ok_and(|lineage| lineage.iter().any(|id| id.as_str() == needle.as_str()))
    };
    contains(left, right) || contains(right, left)
}

fn scroll_result(
    ctx: &ToolContext,
    requested_id: &SessionId,
    anchor: i64,
    window: usize,
    scope: Option<&SenderScope>,
) -> HermesResult<ToolResult> {
    let mut target = requested_id.clone();
    let mut warning: Option<String> = None;
    let mut view = ctx.store.read_around(&target, anchor, window, true)?;
    if view.window.is_empty()
        && let Some(owner) = ctx.store.message_owner(anchor)?
        && owner != target
        && lineage_related(&ctx.store, &target, &owner)
        && session_in_scope(ctx, scope, owner.as_str())
    {
        warning = Some(format!(
            "around_message_id {anchor} lives in {owner} (child of {requested_id}); rebound transparently"
        ));
        target = owner;
        view = ctx.store.read_around(&target, anchor, window, true)?;
    }
    let mut around = anchor;
    if (view.window.is_empty() || !view.window.iter().any(|stored| stored.id == anchor))
        && let Some(nearest) = ctx.store.nearest_recall_id(&target, anchor)?
    {
        let snapped = ctx.store.read_around(&target, nearest, window, true)?;
        if !snapped.window.is_empty() {
            around = nearest;
            view = snapped;
            let message = format!(
                "around_message_id {anchor} not in session_id {requested_id}; showing nearest message {nearest}"
            );
            warning = Some(match warning {
                Some(existing) => format!("{existing}; {message}"),
                None => message,
            });
        }
    }
    if view.window.is_empty() {
        return Ok(ToolResult {
            output: format!("around_message_id {anchor} not in session_id {requested_id}"),
            is_error: true,
            metadata: json!({
                "error": "message_not_found",
                "session_id": requested_id.as_str(),
                "around_message_id": anchor,
            }),
        });
    }
    let messages = shaped_scroll_messages(&view.window, ctx.secrets.as_ref(), around);
    let mut payload = json!({
        "success": true,
        "mode": "scroll",
        "action": "scroll",
        "session_id": target.as_str(),
        "around_message_id": around,
        "messages": messages,
        "messages_before": view.before,
        "messages_after": view.after,
    });
    if let Some(warning) = warning {
        payload["warning"] = json!(warning);
    }
    json_output(payload)
}

/// Shape scroll rows within one shared character budget so a long window can
/// never return unbounded transcript content.
fn shaped_scroll_messages(
    window: &[StoredMessage],
    secrets: &SecretScope,
    anchor: i64,
) -> Vec<Value> {
    let total = window.len();
    let mut remaining = SCROLL_TOTAL_CHARS;
    let mut messages = Vec::with_capacity(total);
    let mut mask = DerivedTextCache::new();
    for (index, stored) in window.iter().enumerate() {
        let slots_left = total.saturating_sub(index).max(1);
        let share = remaining / slots_left;
        let max_chars = if share > 1 {
            (share - 1).min(SCROLL_MESSAGE_CHARS)
        } else {
            0
        };
        let value = shaped_stored_message(
            stored,
            secrets,
            Some(max_chars),
            stored.id == anchor,
            &mut mask,
        );
        let used = value
            .get("content")
            .and_then(Value::as_str)
            .map_or(0, |content| content.chars().count());
        remaining = remaining.saturating_sub(used);
        messages.push(value);
    }
    messages
}

fn session_not_found(session_id: &str) -> ToolResult {
    ToolResult {
        output: format!("session_id not found: {session_id}"),
        is_error: true,
        metadata: json!({"error": "session_not_found", "session_id": session_id}),
    }
}

/// Redact `content` whole, then bound it to [`READ_MAX_CONTENT_BYTES`] UTF-8
/// bytes without splitting a character, returning whether the bound cut it.
///
/// The complete text is redacted before the cap so a secret straddling the
/// truncation boundary cannot leak as a partial value.
fn redacted_read_content(content: &str, secrets: &SecretScope) -> (String, bool) {
    redacted_read_content_with(content, &mut |text| {
        Redactor::redact_text(text, Some(secrets))
    })
}

fn redacted_read_content_with(
    content: &str,
    redact: &mut dyn FnMut(&str) -> String,
) -> (String, bool) {
    let redacted = redact(content);
    let boundary = redacted.floor_char_boundary(redacted.len().min(READ_MAX_CONTENT_BYTES));
    let truncated = boundary < redacted.len();
    (redacted[..boundary].to_owned(), truncated)
}

/// Redact and bound one read field that carries no separate truncation flag.
fn redacted_read_field(value: &str, secrets: &SecretScope) -> String {
    redacted_read_field_with(value, &mut |text| {
        Redactor::redact_text(text, Some(secrets))
    })
}

fn redacted_read_field_with(value: &str, redact: &mut dyn FnMut(&str) -> String) -> String {
    redacted_read_content_with(value, redact).0
}

/// Recursively redact every string leaf and object key in `value` before it
/// is serialized.
///
/// Redacting after `to_string` would miss a secret stored in a JSON string
/// that contains quotes, backslashes, or newlines: serialization escapes
/// those bytes first, so the raw secret no longer matches. Walking the tree
/// first redacts the raw value, and the caller still bounds the serialized
/// and redacted result.
fn redacted_json_strings(value: &Value, secrets: &SecretScope) -> Value {
    redacted_json_strings_with(value, &mut |text| {
        Redactor::redact_text(text, Some(secrets))
    })
}

fn redacted_json_strings_with(value: &Value, redact: &mut dyn FnMut(&str) -> String) -> Value {
    match value {
        Value::String(text) => Value::String(redact(text)),
        Value::Array(values) => Value::Array(
            values
                .iter()
                .map(|value| redacted_json_strings_with(value, redact))
                .collect(),
        ),
        Value::Object(object) => {
            let mut redacted = serde_json::Map::new();
            for (key, value) in object {
                let key = redact(key);
                let value = redacted_json_strings_with(value, redact);
                redacted.insert(key, value);
            }
            Value::Object(redacted)
        }
        other => other.clone(),
    }
}

/// One direct session read row: role, redacted and bounded content, and the
/// tool identity the row carries.
///
/// Content stays present even when empty, so a tool-call-only turn keeps its
/// place in the transcript. Stored tool-call arguments are uncapped, so each
/// call keeps only its redacted identifier, name, and structurally redacted
/// and bounded arguments.
fn shape_read_message(message: &Message, secrets: &SecretScope) -> Value {
    let (content, content_truncated) = redacted_read_content(&message.content, secrets);
    let mut entry = json!({
        "role": message.role,
        "content": content,
    });
    if content_truncated {
        entry["content_truncated"] = json!(true);
    }
    if let Some(name) = message.name.as_deref().filter(|name| !name.is_empty()) {
        entry["name"] = json!(redacted_read_field(name, secrets));
    }
    if let Some(call_id) = message
        .tool_call_id
        .as_deref()
        .filter(|call_id| !call_id.is_empty())
    {
        entry["tool_call_id"] = json!(redacted_read_field(call_id, secrets));
    }
    if !message.tool_calls.is_empty() {
        entry["tool_calls"] = json!(
            message
                .tool_calls
                .iter()
                .map(|call| {
                    let arguments = redacted_json_strings(&call.arguments, secrets).to_string();
                    json!({
                        "id": redacted_read_field(&call.id, secrets),
                        "name": redacted_read_field(&call.name, secrets),
                        "arguments": redacted_read_field(&arguments, secrets),
                    })
                })
                .collect::<Vec<_>>()
        );
    }
    entry
}

#[async_trait]
impl Tool for SessionSearchTool {
    fn name(&self) -> &str {
        "session_search"
    }

    fn description(&self) -> &str {
        "Search the current session transcript with SQLite FTS5, search another \
         session by id, or list recent sessions for recall."
    }

    fn toolset(&self) -> &str {
        "memory"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {"type": "string", "maxLength": MAX_SEARCH_QUERY_BYTES},
                "session_id": {"type": "string", "maxLength": MAX_SESSION_ID_ARG_BYTES},
                "limit": {"type": "integer", "minimum": 0, "maximum": MAX_SEARCH_LIMIT},
                "sort": {"type": "string", "enum": ["relevance", "newest", "oldest"]},
                "role_filter": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}}
                    ]
                },
                "detail": {"type": "string", "enum": ["adaptive", "full"]},
                "around_message_id": {"type": "integer", "minimum": 1},
                "window": {"type": "integer", "minimum": 0, "maximum": MAX_SCROLL_WINDOW}
            },
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let query = optional_search_query(&args)?;
        let session_id = optional_session_id(&args)?;
        let limit = search_limit(&args)?;
        let sort = optional_sort(&args)?.unwrap_or_default();
        let role_filter = optional_role_filter(&args)?;
        let around_message_id = optional_message_id(&args)?;
        let window = optional_usize(&args, "window", DEFAULT_SCROLL_WINDOW, MAX_SCROLL_WINDOW)?;
        let detail = optional_string(&args, "detail")?.unwrap_or("adaptive");
        if !matches!(detail, "adaptive" | "full") {
            return Err(HermesError::Validation(
                "'detail' must be adaptive or full".to_owned(),
            ));
        }
        if around_message_id.is_some() && session_id.is_none() {
            return Err(HermesError::Validation(
                "'around_message_id' requires 'session_id'".to_owned(),
            ));
        }
        let scope = match recall_config(ctx) {
            RecallConfig::Shared => None,
            RecallConfig::Sender { operators } => sender_recall_scope(ctx, &operators),
        };
        if let Some(session_id) = session_id.as_deref() {
            // An out-of-scope session reads as a miss, not a refusal.
            if !session_in_scope(ctx, scope.as_ref(), session_id) {
                return Ok(session_not_found(session_id));
            }
            if query.is_none()
                && let Some(anchor) = around_message_id
            {
                return scroll_result(
                    ctx,
                    &SessionId(session_id.to_owned()),
                    anchor,
                    window,
                    scope.as_ref(),
                );
            }
            if let Some(query) = query.as_deref() {
                let target = SessionId(session_id.to_owned());
                let hits = search_hits_for_session(
                    &ctx.store,
                    &target,
                    query,
                    role_filter.as_deref(),
                    limit,
                    sort,
                    scope.as_ref(),
                )?;
                let payload = search_payload(
                    ctx,
                    query,
                    Some(session_id),
                    hits,
                    sort,
                    detail,
                    scope.is_none(),
                );
                return json_output(payload);
            }
            // Read shape: the session's stored summary plus the visible ends
            // of its transcript, so a long session's reply never loads the
            // middle it drops.
            let Some(session) = ctx.store.get_session(&SessionId(session_id.to_owned()))? else {
                return Ok(session_not_found(session_id));
            };
            let ends = ctx.store.load_message_ends(
                &SessionId(session_id.to_owned()),
                READ_HEAD_MESSAGES,
                READ_TAIL_MESSAGES,
            )?;
            let returned_messages = ends.messages.len();
            let truncated = returned_messages < ends.total;
            let mut payload = json!({
                "action": "get",
                "session": {
                    "session_id": session.id,
                    "title": session.title,
                    "platform": session.platform,
                    "message_count": session.message_count,
                    "updated_at": session.updated_at
                },
                "message_count": ends.total,
                "truncated": truncated,
                "messages": ends
                    .messages
                    .iter()
                    .map(|message| shape_read_message(message, &ctx.secrets))
                    .collect::<Vec<_>>(),
            });
            if truncated {
                payload["message"] = json!(format!(
                    "Session has {} messages; showing {} messages.",
                    ends.total, returned_messages
                ));
            }
            return json_output(payload);
        }
        if let Some(query) = query.as_deref() {
            if scope.is_some() && !session_in_scope(ctx, scope.as_ref(), ctx.session_id.as_str()) {
                return json_output(json!({"query": query, "hits": [], "count": 0}));
            }
            let hits = search_hits_for_session(
                &ctx.store,
                &ctx.session_id,
                query,
                role_filter.as_deref(),
                limit,
                sort,
                scope.as_ref(),
            )?;
            let payload = search_payload(ctx, query, None, hits, sort, detail, scope.is_none());
            return json_output(payload);
        }
        // Browse shape: recent sessions the caller may recall. The current
        // session's lineage root is already in the caller's live context, so it
        // never occupies a browse row (upstream skips current roots too).
        let sessions =
            ctx.store
                .list_sessions_scoped(limit.saturating_add(1), 0, scope.as_ref())?;
        let current_root = resolve_root_session_id(&ctx.store, &ctx.session_id).ok();
        let mut sessions: Vec<_> = sessions
            .into_iter()
            .filter(|session| Some(&session.id) != current_root.as_ref())
            .collect();
        sessions.truncate(limit);
        let count = sessions.len();
        json_output(json!({
            "action": "list",
            "sessions": sessions,
            "count": count
        }))
    }
}

/// Discover and manage agentskills.io-compatible skills.
#[derive(Debug, Clone, Default)]
pub struct SkillsTool;

impl SkillsTool {
    /// Construct a skill lifecycle tool.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait]
impl Tool for SkillsTool {
    fn name(&self) -> &str {
        "skills"
    }

    fn description(&self) -> &str {
        "List, search, inspect, create, patch, or remove user and discovered skills."
    }

    fn toolset(&self) -> &str {
        "skills"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "search", "get", "create", "patch", "remove"]},
                "name": {"type": "string"},
                "query": {"type": "string"},
                "frontmatter": {"type": "object"},
                "description": {"type": "string"},
                "body": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "category": {"type": "string"}
            },
            "required": ["action"],
            "additionalProperties": true
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let action = action(&args)?;
        if ctx.delegation_depth > 0 && matches!(action, "create" | "patch" | "remove" | "install") {
            return Err(HermesError::Security(format!(
                "subagents cannot modify global skills with '{action}'"
            )));
        }
        match action {
            "list" => {
                let skills = ctx.skills.filter_revoked(ctx.skills.discover()?);
                json_output(json!({"action": "list", "skills": skills, "count": skills.len()}))
            }
            "search" => {
                let query = match raw_optional_string(&args, "query")? {
                    None | Some("") => "",
                    Some(raw) if raw.trim().is_empty() => {
                        if raw.len() > MAX_SEARCH_QUERY_BYTES {
                            return Err(HermesError::Validation(format!(
                                "skills query must not exceed {MAX_SEARCH_QUERY_BYTES} bytes"
                            )));
                        }
                        if raw.chars().any(|character| {
                            character.is_control()
                                || is_unicode_line_break(character)
                                || is_dangerous_invisible(character)
                        }) {
                            return Err(HermesError::Validation(
                                "skills query contains a forbidden control or line-break character"
                                    .to_owned(),
                            ));
                        }
                        ""
                    }
                    Some(raw) => {
                        validate_inline_text("skills", "query", raw, MAX_SEARCH_QUERY_BYTES)?;
                        raw.trim()
                    }
                };
                let skills = ctx.skills.search(query)?;
                json_output(
                    json!({"action": "search", "query": query, "skills": skills, "count": skills.len()}),
                )
            }
            "get" => {
                let name = required_string(&args, "name")?;
                match ctx.skills.load(name)? {
                    SkillLoadOutcome::Found { record, body } => {
                        let redacted = Redactor::redact_text(&body, Some(ctx.secrets.as_ref()));
                        let (body, truncated) = bounded_skill_body(&redacted);
                        json_output(json!({
                            "action": "get",
                            "found": true,
                            "skill": record,
                            "body": body,
                            "truncated": truncated,
                        }))
                    }
                    SkillLoadOutcome::Revoked { record, notice } => json_output(json!({
                        "action": "get",
                        "found": false,
                        "revoked": true,
                        "name": record.name,
                        "error": notice,
                    })),
                    SkillLoadOutcome::Missing => {
                        json_output(json!({"action": "get", "found": false, "name": name}))
                    }
                }
            }
            "create" => {
                let frontmatter_value = args
                    .get("frontmatter")
                    .cloned()
                    .unwrap_or_else(|| args.clone());
                let frontmatter: SkillFrontmatter = serde_json::from_value(frontmatter_value)
                    .map_err(|error| {
                        HermesError::Validation(format!("invalid skill frontmatter: {error}"))
                    })?;
                let body = raw_optional_string(&args, "body")?.unwrap_or("");
                let skill = ctx.skills.create(&frontmatter, body)?;
                json_output(json!({"action": "create", "skill": skill}))
            }
            "patch" => {
                let name = required_string(&args, "name")?;
                let old_text = required_string(&args, "old_text")?;
                let new_text = args
                    .get("new_text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        HermesError::Validation("'new_text' must be a string".to_owned())
                    })?;
                let skill = ctx.skills.patch(name, old_text, new_text)?;
                json_output(json!({"action": "patch", "skill": skill}))
            }
            "remove" => {
                let name = required_string(&args, "name")?;
                let removed = ctx.skills.remove(name)?;
                json_output(json!({"action": "remove", "name": name, "removed": removed}))
            }
            other => Err(unsupported_action("skills", other)),
        }
    }
}

/// Load a skill rulebook by name, or one linked file from its directory.
///
/// Repeated views within one session return the `view_dedup` unchanged stub;
/// linked-file views are keyed by their resolved source inside the owning
/// skill, so aliases share a revision and retargeted links are invalidated.
/// Every instance records through the process-wide registry the agent
/// engine's context compression invalidates.
#[derive(Debug, Clone)]
pub struct SkillViewTool {
    dedup: Arc<SkillViewDedup>,
}

impl SkillViewTool {
    /// Construct a skill-viewing tool sharing the process-wide dedup
    /// registry the engine's context compression invalidates.
    #[must_use]
    pub fn new() -> Self {
        Self {
            dedup: SkillViewDedup::shared(),
        }
    }

    fn json_text_output(text: String) -> ToolResult {
        let metadata = serde_json::from_str::<Value>(&text).unwrap_or(Value::Null);
        ToolResult {
            output: text,
            is_error: false,
            metadata,
        }
    }

    /// Best-effort telemetry: a successful view is also a use, so one locked
    /// sidecar write bumps both counters. A read-only root, a bundled skill
    /// outside the user tree, or a damaged sidecar must never fail the view.
    fn record_usage(ctx: &ToolContext, skill_name: &str) {
        let _ = SkillUsageLedger::open(ctx.skills.skills_root())
            .and_then(|ledger| ledger.record_view_and_use(skill_name));
    }
}

impl Default for SkillViewTool {
    fn default() -> Self {
        Self::new()
    }
}

async fn live_required_environment(ctx: &ToolContext, skill: &SkillRecord) -> Option<Value> {
    let entries = match ctx.skills.required_environment_variables(skill) {
        Ok(entries) => entries,
        Err(error) => {
            tracing::warn!(
                skill = %skill.name,
                error = %Redactor::redact_text(&error.to_string(), Some(ctx.secrets.as_ref())),
                "could not read skill required environment declarations"
            );
            return None;
        }
    };
    if entries.is_empty() {
        return None;
    }
    let present = |name: &str| {
        std::env::var_os(name).is_some_and(|value| !value.is_empty())
            || ctx.secrets.get(name).is_some()
    };
    let capture = capture_required_environment_variables(
        &entries,
        present,
        ctx.secret_prompt_run,
        ctx.secret_capture.is_some(),
    );
    let mut missing = capture.missing_names.clone();
    if capture.prompted
        && let Some(callback) = ctx.secret_capture.as_ref()
    {
        let mut still_missing = Vec::new();
        for entry in &entries {
            if !missing.contains(&entry.name) {
                continue;
            }
            let callback = Arc::clone(callback);
            let entry_owned = entry.clone();
            let captured = tokio::task::spawn_blocking(move || callback(&entry_owned))
                .await
                .ok()
                .flatten();
            match captured {
                Some(value) if !value.trim().is_empty() => {
                    if let Err(error) = ctx.secrets.set_captured(&entry.name, value) {
                        tracing::warn!(
                            variable = %entry.name,
                            error = %Redactor::redact_text(&error.to_string(), Some(ctx.secrets.as_ref())),
                            "could not store the captured skill secret"
                        );
                        still_missing.push(entry.name.clone());
                    }
                }
                _ => still_missing.push(entry.name.clone()),
            }
        }
        missing = still_missing;
    }
    let setup_hint = capture.gateway_setup_hint.then(|| {
        format!(
            "Set {} in your environment or profile secrets, then retry.",
            missing.join(", ")
        )
    });
    Some(json!({
        "missing_names": missing,
        "prompted": capture.prompted,
        "gateway_setup_hint": capture.gateway_setup_hint,
        "setup_hint": setup_hint,
    }))
}

#[async_trait]
impl Tool for SkillViewTool {
    fn name(&self) -> &str {
        "skill_view"
    }

    fn description(&self) -> &str {
        "Load the complete body and metadata of one skill by its declared name, or one linked file from its skill directory."
    }

    fn toolset(&self) -> &str {
        "skills"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 1},
                "file_path": {"type": "string", "minLength": 1}
            },
            "required": ["name"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let name = required_string(&args, "name")?;
        let file_path = optional_string(&args, "file_path")?;
        let (skill, body) = match ctx.skills.load(name)? {
            SkillLoadOutcome::Found { record, body } => (record, body),
            SkillLoadOutcome::Revoked { record, notice } => {
                return json_output(json!({
                    "success": false,
                    "revoked": true,
                    "name": record.name.clone(),
                    "skill": record,
                    "error": notice
                }));
            }
            SkillLoadOutcome::Missing => {
                return json_output(json!({
                    "success": false,
                    "name": name,
                    "error": "skill not found"
                }));
            }
        };
        let required_environment = live_required_environment(ctx, &skill).await;
        if let Some(file_path) = file_path {
            let Some(skill_root) = skill.path.parent() else {
                return Err(HermesError::Tool(format!(
                    "skill '{}' has no containing directory",
                    skill.name
                )));
            };
            let outcome = serve_skill_file(skill_root, file_path, &skill.name, None)?;
            let payload: Value = serde_json::from_str(&outcome.result).map_err(|error| {
                HermesError::Tool(format!("skill file view payload is invalid: {error}"))
            })?;
            let succeeded = payload.get("success") == Some(&Value::Bool(true));
            if succeeded
                && let Some(stub) = self.dedup.dedup_skill_view(
                    Some(ctx.session_id.as_str()),
                    &skill.name,
                    Some(file_path),
                    ctx.call_id.as_deref(),
                    &payload,
                    &outcome,
                )
            {
                return Ok(Self::json_text_output(stub));
            }
            if succeeded {
                Self::record_usage(ctx, &skill.name);
            }
            return Ok(Self::json_text_output(outcome.result));
        }
        let redacted = Redactor::redact_text(&body, Some(ctx.secrets.as_ref()));
        let (content, truncated) = bounded_skill_body(&redacted);
        let skill_name = skill.name.clone();
        let mut payload = json!({
            "success": true,
            "name": skill_name.clone(),
            "skill": skill,
            "content": content,
            "truncated": truncated
        });
        if let Some(environment) = required_environment
            && let Some(object) = payload.as_object_mut()
        {
            object.insert("required_environment".to_owned(), environment);
        }
        let result = json_output(payload.clone())?;
        let outcome = SkillViewOutcome::document(result.output.clone());
        if let Some(stub) = self.dedup.dedup_skill_view(
            Some(ctx.session_id.as_str()),
            &skill_name,
            None,
            ctx.call_id.as_deref(),
            &payload,
            &outcome,
        ) {
            return Ok(Self::json_text_output(stub));
        }
        Self::record_usage(ctx, &skill_name);
        Ok(result)
    }
}

/// Callback that executes one cron job immediately through the active
/// scheduler, receiving the session's store and the job id.
///
/// The runner typically wraps [`hermes_cron::CronScheduler::run_now`] so a
/// manual run reuses the exact scheduled-execution path.
pub type CronManualRunner = Arc<
    dyn Fn(
            Arc<StateStore>,
            String,
        ) -> Pin<Box<dyn Future<Output = HermesResult<CronRunRecord>> + Send>>
        + Send
        + Sync,
>;

/// Maximum byte length of a cron job id accepted by the tool.
const MAX_CRON_ID_BYTES: usize = 128;

/// Maximum byte length of a cron job target accepted by the tool.
const MAX_CRON_TARGET_BYTES: usize = 512;

/// Default number of run history rows returned by the `runs` action.
const DEFAULT_CRON_RUNS_LIMIT: usize = 10;

/// Maximum number of run history rows returned by the `runs` action.
const MAX_CRON_RUNS_LIMIT: usize = 50;

/// Create, list, update, pause, resume, run, and delete durable cron jobs.
#[derive(Clone, Default)]
pub struct CronTool {
    runner: Option<CronManualRunner>,
}

impl std::fmt::Debug for CronTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CronTool").finish_non_exhaustive()
    }
}

impl CronTool {
    /// Construct a cron management tool without a manual-run runner.
    ///
    /// The `run` action fails closed until a runner is attached with
    /// [`CronTool::with_runner`].
    #[must_use]
    pub const fn new() -> Self {
        Self { runner: None }
    }

    /// Attach the runner used by the `run` action.
    #[must_use]
    pub fn with_runner(mut self, runner: CronManualRunner) -> Self {
        self.runner = Some(runner);
        self
    }

    /// Build the approval/consent view for one stored cron record.
    ///
    /// The record's schedule, delivery origin, prompt, and run preview feed the
    /// same capability and card wording used by the schedule-card seam.
    #[must_use]
    pub fn consent_view(job: &CronJobRecord) -> crate::cronjob_consent::ConsentJob {
        crate::cronjob_consent::consent_job_from_record(job)
    }

    /// List cron jobs owned by the current session.
    fn list(ctx: &ToolContext) -> HermesResult<ToolResult> {
        let jobs = ctx
            .store
            .list_cron_jobs()?
            .into_iter()
            .filter(|job| job.target.as_deref() == Some(ctx.session_id.as_str()))
            .collect::<Vec<_>>();
        json_output(json!({"action": "list", "jobs": jobs, "count": jobs.len()}))
    }

    /// Create a new session-owned cron job.
    fn create(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        if args.get("id").is_some_and(|value| !value.is_null()) {
            return Err(HermesError::Validation(
                "'id' is assigned by the server and cannot be supplied".to_owned(),
            ));
        }
        if args.get("deliver").is_some_and(|value| !value.is_null()) {
            return Err(HermesError::Validation(
                "'deliver' is only accepted by the update action".to_owned(),
            ));
        }
        let effective_target = ctx.session_id.as_str();
        if let Some(target) = optional_string(args, "target")? {
            hermes_cron::validate_target_format("cron", target)?;
            if target != effective_target {
                return Err(HermesError::Validation(
                    "'target' must match the current session".to_owned(),
                ));
            }
        }
        hermes_cron::validate_target_format("cron", effective_target)?;
        let raw_name = raw_required_string(args, "name")?;
        validate_inline_text("cron", "name", raw_name, MAX_CRON_NAME_BYTES)?;
        let name = raw_name.trim();
        let raw_schedule = raw_required_string(args, "schedule")?;
        validate_inline_text("cron", "schedule", raw_schedule, MAX_CRON_SCHEDULE_BYTES)?;
        let schedule = hermes_cron::parse_schedule_input(raw_schedule.trim())?;
        let parsed_expr = hermes_cron::CronExpr::parse(&schedule)?;
        let now = OffsetDateTime::now_utc();
        let next_occurrence = parsed_expr.next_after(now).ok_or_else(|| {
            HermesError::Validation(format!(
                "cron schedule '{schedule}' has no future occurrence"
            ))
        })?;
        let raw_prompt = raw_required_string(args, "prompt")?;
        validate_multiline_text("cron", "prompt", raw_prompt, MAX_CRON_PROMPT_BYTES)?;
        let prompt = raw_prompt.trim();
        let platform = match raw_optional_string(args, "platform")? {
            Some(raw_platform) => {
                validate_inline_text("cron", "platform", raw_platform, MAX_CRON_PLATFORM_BYTES)?;
                let trimmed = raw_platform.trim();
                hermes_cron::validate_platform_charset("cron", trimmed)?;
                trimmed
            }
            None => "cli",
        };
        let enabled = optional_bool(args, "enabled", true)?;
        let next_run_at = match optional_string(args, "next_run_at")? {
            Some(raw) => OffsetDateTime::parse(raw, &Rfc3339)
                .map(|value| value.to_offset(UtcOffset::UTC))
                .map_err(|error| {
                    HermesError::Validation(format!("'next_run_at' must be RFC 3339: {error}"))
                })?,
            None => next_occurrence,
        };
        if next_run_at < now {
            return Err(HermesError::Validation(
                "'next_run_at' must not be in the past".to_owned(),
            ));
        }
        let id = format!("cron-{}", Uuid::new_v4());
        let job = CronJobRecord {
            id,
            name: name.to_owned(),
            schedule,
            prompt: prompt.to_owned(),
            platform: platform.to_owned(),
            target: Some(ctx.session_id.as_str().to_owned()),
            enabled,
            next_run_at: Some(next_run_at),
            last_run_at: None,
            last_status: None,
            created_at: now,
        };
        ctx.store.upsert_cron_job_bounded(
            &job,
            hermes_storage::store::DEFAULT_MAX_CRON_JOBS,
            MAX_CRON_JOBS_PER_SESSION,
        )?;
        json_output(json!({"action": "create", "job": job}))
    }

    /// Apply a partial update to a session-owned cron job.
    fn update(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let job = session_cron_job(args, ctx)?;
        if args
            .get("next_run_at")
            .is_some_and(|value| !value.is_null())
        {
            return Err(HermesError::Validation(
                "'next_run_at' cannot be updated; adjust the schedule or use pause/resume"
                    .to_owned(),
            ));
        }
        let mut updated = job.clone();
        let mut changed = false;
        let mut schedule_changed = false;
        if let Some(raw_name) = raw_optional_string(args, "name")? {
            validate_inline_text("cron", "name", raw_name, MAX_CRON_NAME_BYTES)?;
            raw_name.trim().clone_into(&mut updated.name);
            changed = true;
        }
        if let Some(raw_schedule) = raw_optional_string(args, "schedule")? {
            validate_inline_text("cron", "schedule", raw_schedule, MAX_CRON_SCHEDULE_BYTES)?;
            updated.schedule = hermes_cron::parse_schedule_input(raw_schedule.trim())?;
            schedule_changed = true;
            changed = true;
        }
        if let Some(raw_prompt) = raw_optional_string(args, "prompt")? {
            if raw_prompt.trim().is_empty() {
                return Err(HermesError::Validation(
                    "'prompt' must not be empty".to_owned(),
                ));
            }
            validate_multiline_text("cron", "prompt", raw_prompt, MAX_CRON_PROMPT_BYTES)?;
            raw_prompt.trim().clone_into(&mut updated.prompt);
            changed = true;
        }
        if let Some(raw_platform) = raw_optional_string(args, "platform")? {
            validate_inline_text("cron", "platform", raw_platform, MAX_CRON_PLATFORM_BYTES)?;
            let trimmed = raw_platform.trim();
            hermes_cron::validate_platform_charset("cron", trimmed)?;
            trimmed.clone_into(&mut updated.platform);
            changed = true;
        }
        if let Some(raw_target) = raw_optional_string(args, "target")? {
            validate_inline_text("cron", "target", raw_target, MAX_CRON_TARGET_BYTES)?;
            hermes_cron::validate_target_format("cron", raw_target)?;
            if raw_target != ctx.session_id.as_str() {
                return Err(HermesError::Validation(
                    "'target' must match the current session".to_owned(),
                ));
            }
            updated.target = Some(raw_target.to_owned());
            changed = true;
        }
        if let Some(raw_deliver) = raw_optional_string(args, "deliver")? {
            validate_inline_text("cron", "deliver", raw_deliver, MAX_CRON_TARGET_BYTES)?;
            let requested = raw_deliver.trim();
            let resolved = crate::cronjob_consent::resolve_edit_delivery(
                &crate::cronjob_consent::consent_job_with_captured_origin(&updated),
                Some(requested),
                None,
            );
            if resolved
                .as_deref()
                .is_none_or(|value| !value.eq_ignore_ascii_case("origin"))
            {
                return Err(HermesError::Validation(format!(
                    "'deliver' selector '{requested}' would leave this job's own captured origin; only 'origin' is supported by the session-owned scheduler"
                )));
            }
            // The record already carries the job's own platform and target, so
            // preserving the literal origin means leaving both unchanged.
            changed = true;
        }
        let enabled = optional_bool(args, "enabled", updated.enabled)?;
        if enabled != updated.enabled {
            updated.enabled = enabled;
            changed = true;
        }
        if !changed {
            return Err(HermesError::Validation(
                "update requires at least one field to change".to_owned(),
            ));
        }
        // Enabled jobs recompute their next occurrence after a schedule or
        // enable transition; disabled jobs keep no next occurrence.
        if updated.enabled {
            let expression = hermes_cron::CronExpr::parse(&updated.schedule)?;
            if schedule_changed || updated.next_run_at.is_none() {
                updated.next_run_at = Some(
                    expression
                        .next_after(OffsetDateTime::now_utc())
                        .ok_or_else(|| {
                            HermesError::Validation(format!(
                                "cron schedule '{}' has no future occurrence",
                                updated.schedule
                            ))
                        })?,
                );
            }
        } else {
            updated.next_run_at = None;
        }
        ctx.store.upsert_cron_job(&updated)?;
        json_output(json!({"action": "update", "job": updated}))
    }

    /// Pause a session-owned cron job, clearing its next occurrence.
    fn pause(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let job = session_cron_job(args, ctx)?;
        if !job.enabled {
            return json_output(json!({"action": "pause", "job": job, "changed": false}));
        }
        if !ctx.store.set_cron_job_enabled(&job.id, false, None)? {
            return Err(HermesError::NotFound(format!("cron job {}", job.id)));
        }
        let paused = load_cron_job(&job.id, ctx)?;
        json_output(json!({"action": "pause", "job": paused, "changed": true}))
    }

    /// Resume a session-owned cron job from a fresh future occurrence.
    fn resume(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let job = session_cron_job(args, ctx)?;
        if job.enabled && job.next_run_at.is_some() {
            return json_output(json!({"action": "resume", "job": job, "changed": false}));
        }
        let expression = hermes_cron::CronExpr::parse(&job.schedule)?;
        let next_run_at = expression
            .next_after(OffsetDateTime::now_utc())
            .ok_or_else(|| {
                HermesError::Validation(format!(
                    "cron schedule '{}' has no future occurrence",
                    job.schedule
                ))
            })?;
        if !ctx
            .store
            .set_cron_job_enabled(&job.id, true, Some(next_run_at))?
        {
            return Err(HermesError::NotFound(format!("cron job {}", job.id)));
        }
        let resumed = load_cron_job(&job.id, ctx)?;
        json_output(json!({"action": "resume", "job": resumed, "changed": true}))
    }

    /// List a bounded window of recent runs for a session-owned cron job.
    fn runs(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let job = session_cron_job(args, ctx)?;
        let limit = cron_runs_limit(args)?;
        let runs = ctx.store.list_cron_runs(&job.id, limit)?;
        json_output(json!({
            "action": "runs",
            "id": job.id,
            "runs": runs,
            "count": runs.len()
        }))
    }

    /// Execute a session-owned cron job immediately through the attached
    /// runner, reusing the scheduler execution path.
    async fn run(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let job = session_cron_job(args, ctx)?;
        let Some(runner) = self.runner.as_ref() else {
            return Err(HermesError::Tool(
                "manual cron run requires an active scheduler".to_owned(),
            ));
        };
        let run = runner(Arc::clone(&ctx.store), job.id.clone()).await?;
        json_output(json!({"action": "run", "id": job.id, "run": run}))
    }

    /// Delete a session-owned cron job.
    fn delete(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let id = required_cron_id(args)?;
        ctx.store
            .get_cron_job(id)?
            .filter(|job| job.target.as_deref() == Some(ctx.session_id.as_str()))
            .ok_or_else(|| HermesError::NotFound(format!("cron job {id}")))?;
        let deleted = ctx.store.delete_cron_job(id)?;
        json_output(json!({"action": "delete", "id": id, "deleted": deleted}))
    }
}

struct CronApprovalGrant;

impl ApprovalGrantHandle for CronApprovalGrant {
    fn issue(&self) -> HermesResult<()> {
        Ok(())
    }
}

fn cron_consent_job_for_approval(
    args: &Value,
    home: &hermes_core::HermesHome,
) -> Option<(ConsentJob, ConsentDisposition, &'static str)> {
    let action = action(args).ok()?;
    match action {
        "create" => {
            let name = raw_optional_string(args, "name")
                .ok()
                .flatten()
                .unwrap_or("")
                .trim()
                .to_owned();
            let schedule = raw_optional_string(args, "schedule")
                .ok()
                .flatten()
                .unwrap_or("")
                .trim()
                .to_owned();
            let prompt = raw_optional_string(args, "prompt")
                .ok()
                .flatten()
                .unwrap_or("")
                .trim()
                .to_owned();
            let mut job = ConsentJob {
                name,
                schedule_display: schedule.clone(),
                schedule: ScheduleSpec {
                    kind: ScheduleKind::Other,
                    source: (!schedule.is_empty()).then_some(schedule),
                    ..ScheduleSpec::default()
                },
                prompt,
                ..ConsentJob::default()
            };
            let plan = plan_create_in(&mut job, None, false, None, home);
            Some((job, plan.disposition, plan.pattern_key))
        }
        "update" => {
            let id = raw_optional_string(args, "id")
                .ok()
                .flatten()
                .unwrap_or("")
                .trim()
                .to_owned();
            let plan = plan_edit();
            Some((
                ConsentJob {
                    id,
                    ..ConsentJob::default()
                },
                plan.disposition,
                plan.pattern_key,
            ))
        }
        _ => None,
    }
}

#[async_trait]
impl Tool for CronTool {
    fn name(&self) -> &str {
        "cronjob"
    }

    fn description(&self) -> &str {
        "List, create, update, pause, resume, run, inspect runs of, or delete durable cron jobs."
    }

    fn toolset(&self) -> &str {
        "cron"
    }

    fn prepare_approval(
        &self,
        args: &Value,
        ctx: &ToolContext,
    ) -> HermesResult<Option<PreparedApproval>> {
        let Some((_job, disposition, pattern_key)) =
            cron_consent_job_for_approval(args, &ctx.hermes_home)
        else {
            return Ok(None);
        };
        let action = action(args)?;
        let kind = if action == "update" {
            "schedule_edit"
        } else {
            "schedule"
        };
        let proposed = matches!(disposition, ConsentDisposition::Proposed);
        let optional = proposed
            && hermes_cron::shared_routine_offer_ledger().should_offer(ctx.session_id.as_str());
        let mut summary_fields = serde_json::Map::new();
        summary_fields.insert("kind".to_owned(), json!(kind));
        summary_fields.insert("pattern_key".to_owned(), json!(pattern_key));
        summary_fields.insert("optional".to_owned(), json!(optional));
        Ok(Some(PreparedApproval {
            summary_fields,
            grant: Box::new(CronApprovalGrant),
            routine_offer: proposed,
        }))
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "create", "update", "pause", "resume", "run", "runs", "delete"]},
                "id": {"type": "string", "maxLength": MAX_CRON_ID_BYTES, "description": "Job id (required for update, pause, resume, run, runs, and delete)"},
                "name": {"type": "string", "maxLength": MAX_CRON_NAME_BYTES},
                "schedule": {"type": "string", "maxLength": MAX_CRON_SCHEDULE_BYTES, "description": "Five-field cron expression, @ macro, interval, or supported natural-language schedule"},
                "prompt": {"type": "string", "maxLength": MAX_CRON_PROMPT_BYTES},
                "platform": {"type": "string", "default": "cli", "maxLength": MAX_CRON_PLATFORM_BYTES},
                "target": {"type": "string", "maxLength": MAX_CRON_TARGET_BYTES},
                "enabled": {"type": "boolean", "default": true},
                "next_run_at": {"type": "string", "format": "date-time"},
                "deliver": {"type": "string", "maxLength": MAX_CRON_TARGET_BYTES, "description": "Update delivery selector; 'origin' keeps the job's own captured origin"},
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_CRON_RUNS_LIMIT, "default": DEFAULT_CRON_RUNS_LIMIT, "description": "Run history rows returned by the runs action"}
            },
            "required": ["action"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let action = action(&args)?;
        if ctx.delegation_depth > 0 && is_mutating_cron_action(action) {
            return Err(HermesError::Security(format!(
                "subagents cannot modify cron jobs with '{action}'"
            )));
        }
        match action {
            "list" => Self::list(ctx),
            "create" => Self::create(&args, ctx),
            "update" => Self::update(&args, ctx),
            "pause" => Self::pause(&args, ctx),
            "resume" => Self::resume(&args, ctx),
            "run" => self.run(&args, ctx).await,
            "runs" => Self::runs(&args, ctx),
            "delete" => Self::delete(&args, ctx),
            other => Err(unsupported_action("cronjob", other)),
        }
    }
}

/// Cron actions that mutate job state and are therefore blocked for subagents.
fn is_mutating_cron_action(action: &str) -> bool {
    matches!(
        action,
        "create" | "update" | "pause" | "resume" | "run" | "delete"
    )
}

/// Read and validate the required `id` argument for a cron job action.
fn required_cron_id(args: &Value) -> HermesResult<&str> {
    let raw = required_string(args, "id")?;
    validate_inline_text("cron", "id", raw, MAX_CRON_ID_BYTES)?;
    Ok(raw)
}

/// Load the session-owned cron job named by the `id` argument.
fn session_cron_job(args: &Value, ctx: &ToolContext) -> HermesResult<CronJobRecord> {
    let id = required_cron_id(args)?;
    ctx.store
        .get_cron_job(id)?
        .filter(|job| job.target.as_deref() == Some(ctx.session_id.as_str()))
        .ok_or_else(|| HermesError::NotFound(format!("cron job {id}")))
}

/// Load a previously validated job by id.
fn load_cron_job(id: &str, ctx: &ToolContext) -> HermesResult<CronJobRecord> {
    ctx.store
        .get_cron_job(id)?
        .ok_or_else(|| HermesError::NotFound(format!("cron job {id}")))
}

/// Parse the bounded `limit` argument for the `runs` action (`1..=50`).
fn cron_runs_limit(args: &Value) -> HermesResult<usize> {
    let limit = optional_usize(args, "limit", DEFAULT_CRON_RUNS_LIMIT, MAX_CRON_RUNS_LIMIT)?;
    if limit == 0 {
        return Err(HermesError::Validation(
            "'limit' must be between 1 and 50".to_owned(),
        ));
    }
    Ok(limit)
}

const MAX_CLARIFY_QUESTION_BYTES: usize = 4_096;
const MAX_CLARIFY_CONTEXT_BYTES: usize = 16_384;

/// Emit a structured question for a user clarification interaction.
#[derive(Debug, Clone, Default)]
pub struct ClarifyTool;

impl ClarifyTool {
    /// Construct a clarification tool.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait]
impl Tool for ClarifyTool {
    fn name(&self) -> &str {
        "clarify"
    }

    fn description(&self) -> &str {
        "Return a structured question and optional choices when user input is needed."
    }

    fn toolset(&self) -> &str {
        "core"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "maxLength": MAX_CLARIFY_QUESTION_BYTES,
                    "description": "Self-contained: briefly state any findings or plan the user needs to answer. Never refer to text above: they may not see it."
                },
                "options": {"type": "array", "maxItems": MAX_STRING_ARRAY_ITEMS, "items": {"type": "string", "maxLength": MAX_STRING_ARRAY_ITEM_BYTES}},
                "context": {"type": "string", "maxLength": MAX_CLARIFY_CONTEXT_BYTES}
            },
            "required": ["question"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
        let raw_question = raw_required_string(&args, "question")?;
        validate_multiline_text(
            "clarify",
            "question",
            raw_question,
            MAX_CLARIFY_QUESTION_BYTES,
        )?;
        let question = raw_question.trim();
        let options = string_array(args.get("options"))?;
        let context = match raw_optional_string(&args, "context")? {
            Some(raw) => {
                validate_multiline_text("clarify", "context", raw, MAX_CLARIFY_CONTEXT_BYTES)?;
                let trimmed = raw.trim();
                (!trimmed.is_empty()).then_some(trimmed)
            }
            None => None,
        };
        json_output(json!({
            "type": "clarification",
            "question": question,
            "options": options,
            "context": context,
        }))
    }
}

#[derive(Debug, Clone, Copy)]
struct DelegateEntry {
    tick: u64,
    count: usize,
    last_touched_at: Instant,
}

#[derive(Debug, Default)]
struct DelegateTracker {
    tick: u64,
    sessions: HashMap<SessionId, DelegateEntry>,
}

impl DelegateTracker {
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn oldest_matching(&self, predicate: impl Fn(&DelegateEntry) -> bool) -> Option<SessionId> {
        self.sessions
            .iter()
            .filter(|(_, entry)| predicate(entry))
            .min_by(|(left_id, left), (right_id, right)| {
                left.tick
                    .cmp(&right.tick)
                    .then_with(|| left_id.as_str().cmp(right_id.as_str()))
            })
            .map(|(id, _)| id.clone())
    }

    fn record_child(&mut self, root_session_id: &SessionId) -> HermesResult<()> {
        self.record_child_at(root_session_id, Instant::now())
    }

    fn record_child_at(&mut self, root_session_id: &SessionId, now: Instant) -> HermesResult<()> {
        self.record_children_at(root_session_id, 1, now)
    }

    fn record_children(&mut self, root_session_id: &SessionId, count: usize) -> HermesResult<()> {
        self.record_children_at(root_session_id, count, Instant::now())
    }

    fn record_children_at(
        &mut self,
        root_session_id: &SessionId,
        count: usize,
        now: Instant,
    ) -> HermesResult<()> {
        if count == 0 {
            return Err(HermesError::Validation(
                "delegation batch must contain at least one task".to_owned(),
            ));
        }
        if count > MAX_DELEGATE_CHILDREN_PER_SESSION {
            return Err(delegate_fanout_cap_error());
        }
        let current = self
            .sessions
            .get(root_session_id)
            .map_or(0, |entry| entry.count);
        if current.saturating_add(count) > MAX_DELEGATE_CHILDREN_PER_SESSION {
            return Err(delegate_fanout_cap_error());
        }
        let updated_count = current
            .checked_add(count)
            .ok_or_else(delegate_fanout_cap_error)?;
        if !self.sessions.contains_key(root_session_id)
            && self.sessions.len() >= MAX_DELEGATE_SESSIONS
        {
            let victim = self
                .oldest_matching(|entry| entry.count < MAX_DELEGATE_CHILDREN_PER_SESSION)
                .or_else(|| {
                    self.oldest_matching(|entry| {
                        now.saturating_duration_since(entry.last_touched_at) >= DELEGATE_CAPPED_TTL
                    })
                })
                .ok_or_else(|| {
                    HermesError::Validation(
                        "delegation session tracker capacity reached".to_owned(),
                    )
                })?;
            self.sessions.remove(&victim);
        }
        let touched = self.next_tick();
        let entry = self
            .sessions
            .entry(root_session_id.clone())
            .or_insert(DelegateEntry {
                tick: touched,
                count: 0,
                last_touched_at: now,
            });
        entry.tick = touched;
        entry.count = updated_count;
        entry.last_touched_at = now;
        Ok(())
    }
}

fn delegate_fanout_cap_error() -> HermesError {
    HermesError::Tool(format!(
        "delegation fan-out cap reached: maximum \
         {MAX_DELEGATE_CHILDREN_PER_SESSION} subtasks per session"
    ))
}

/// Delegate one task or a parallel batch to a configured subagent runner,
/// subject to depth and per-session fan-out caps.
#[derive(Debug, Clone)]
pub struct DelegateTaskTool {
    tracker: Arc<Mutex<DelegateTracker>>,
}

impl Default for DelegateTaskTool {
    fn default() -> Self {
        Self::new()
    }
}

impl DelegateTaskTool {
    /// Construct a delegation tool with bounded per-session fan-out tracking.
    #[must_use]
    pub fn new() -> Self {
        Self {
            tracker: Arc::new(Mutex::new(DelegateTracker::default())),
        }
    }

    /// Discard tracked delegation fan-out state for `session_id`, returning
    /// `true` when an entry was removed.
    pub fn evict_session(&self, session_id: &SessionId) -> bool {
        self.tracker
            .lock()
            .is_ok_and(|mut tracker| tracker.sessions.remove(session_id).is_some())
    }

    async fn execute_batch(
        &self,
        args: &Value,
        ctx: &ToolContext,
        next_depth: usize,
    ) -> HermesResult<ToolResult> {
        let values = args.get("tasks").and_then(Value::as_array).ok_or_else(|| {
            HermesError::Validation("delegation 'tasks' must be an array".to_owned())
        })?;
        if values.is_empty() {
            return Err(HermesError::Validation(
                "delegation 'tasks' array must not be empty".to_owned(),
            ));
        }
        let cap = hermes_core::HermesConfig::load(&ctx.hermes_home.config_file())
            .map_or(MAX_PARALLEL_DELEGATE_TASKS, |config| {
                config.delegation.max_concurrent_children.max(1)
            });
        if values.len() > cap {
            return Err(HermesError::Validation(format!(
                concat!(
                    "Too many tasks: {} provided, but max_concurrent_children is {}. ",
                    "Either reduce the task count, split into multiple delegate_task calls, ",
                    "or increase delegation.max_concurrent_children."
                ),
                values.len(),
                cap
            )));
        }
        if values.len() > MAX_PARALLEL_DELEGATE_TASKS {
            return Err(HermesError::Validation(format!(
                "delegation 'tasks' exceeds maximum of {MAX_PARALLEL_DELEGATE_TASKS} parallel tasks"
            )));
        }
        let items = values
            .iter()
            .enumerate()
            .map(|(index, value)| parse_delegate_item(value, Some(index), next_depth))
            .collect::<HermesResult<Vec<_>>>()?;
        let root_session_id = resolve_root_session_id(&ctx.store, &ctx.session_id)?;
        self.tracker
            .lock()
            .map_err(|_| HermesError::Tool("delegation tracker mutex is poisoned".to_owned()))?
            .record_children(&root_session_id, items.len())?;
        let Some(runner) = ctx.subagent_runner.as_ref() else {
            let intents = items
                .iter()
                .enumerate()
                .map(|(index, item)| {
                    let mut intent = json!({
                        "index": index,
                        "task": item.task,
                        "label": item.label,
                        "context": item.context_value.clone().unwrap_or(Value::Null),
                    });
                    if item.output_schema.is_some() {
                        intent["has_output_schema"] = Value::Bool(true);
                    }
                    intent
                })
                .collect::<Vec<_>>();
            return json_output(json!({
                "delegated": false,
                "depth": next_depth,
                "count": items.len(),
                "intents": intents,
                "guidance": concat!(
                    "No subagent runner is configured; an orchestrator may execute these ",
                    "intents at the indicated depth."
                )
            }));
        };
        let slots = run_delegate_batch(&items, runner).await?;
        delegate_batch_output(&items, slots, ctx, next_depth)
    }
}

#[async_trait]
impl Tool for DelegateTaskTool {
    fn name(&self) -> &str {
        "delegate_task"
    }

    fn description(&self) -> &str {
        "Delegate bounded subtasks serially or in parallel, or return structured intents."
    }

    fn toolset(&self) -> &str {
        "delegation"
    }

    fn parameters_schema(&self) -> Value {
        let bounded_label = |description| {
            json!({
                "type": "string",
                "maxLength": MAX_DELEGATE_LABEL_BYTES,
                "description": description
            })
        };
        let item = json!({
            "type": "object",
            "properties": {
                "task": {"type": "string", "maxLength": MAX_DELEGATE_TASK_BYTES},
                "context": {"description": "Optional JSON context for the subagent"},
                "role": bounded_label("Optional subagent role label"),
                "label": bounded_label("Optional alias for the subagent label"),
                "output_schema": {
                    "type": "object",
                    "description": concat!(
                        "Optional JSON Schema enforced against the delegated subagent's ",
                        "final response."
                    )
                }
            },
            "required": ["task"],
            "additionalProperties": false
        });
        let mut properties = item["properties"].clone();
        properties["tasks"] = json!({
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_PARALLEL_DELEGATE_TASKS,
            "items": item
        });
        json!({
            "type": "object",
            "properties": properties,
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let Some(obj) = args.as_object() else {
            return Err(HermesError::Validation(
                "delegation arguments must be a JSON object".to_owned(),
            ));
        };
        if obj.keys().any(|key| {
            !matches!(
                key.as_str(),
                "task" | "tasks" | "context" | "role" | "label" | "output_schema"
            )
        }) {
            return Err(HermesError::Validation(
                "unknown delegation argument".to_owned(),
            ));
        }
        let has_task = obj.get("task").is_some_and(|value| !value.is_null());
        let has_tasks = obj.get("tasks").is_some_and(|value| !value.is_null());
        if has_task && has_tasks {
            return Err(HermesError::Validation(
                "specify either 'task' or 'tasks', not both".to_owned(),
            ));
        }
        if !has_task && !has_tasks {
            return Err(HermesError::Validation(
                "missing required 'task' or 'tasks' field".to_owned(),
            ));
        }
        if has_tasks
            && (obj.contains_key("output_schema")
                || ["context", "role", "label"]
                    .iter()
                    .any(|key| obj.get(*key).is_some_and(|value| !value.is_null())))
        {
            return Err(HermesError::Validation(
                "top-level 'context', 'role', 'label', and 'output_schema' cannot be combined with 'tasks'"
                    .to_owned(),
            ));
        }
        if ctx.delegation_depth >= ctx.max_delegation_depth {
            return Err(HermesError::Tool(format!(
                "delegation depth cap reached: current {} maximum {}",
                ctx.delegation_depth, ctx.max_delegation_depth
            )));
        }
        let next_depth = ctx
            .delegation_depth
            .checked_add(1)
            .ok_or_else(|| HermesError::Tool("delegation depth overflow".to_owned()))?;
        if has_tasks {
            return self.execute_batch(&args, ctx, next_depth).await;
        }
        let item = parse_delegate_item(&args, None, next_depth)?;
        let root_session_id = resolve_root_session_id(&ctx.store, &ctx.session_id)?;
        self.tracker
            .lock()
            .map_err(|_| HermesError::Tool("delegation tracker mutex is poisoned".to_owned()))?
            .record_child(&root_session_id)?;
        if let Some(runner) = ctx.subagent_runner.as_ref() {
            let result = runner(
                item.prompt(),
                item.label.clone(),
                item.output_schema.clone(),
            )
            .await?;
            let (result, structured_output) = delegate_result_payload(
                &result,
                item.output_schema.is_some(),
                ctx.secrets.as_ref(),
            )?;
            let mut output = json!({
                "delegated": true,
                "task": item.task,
                "label": item.label,
                "depth": next_depth,
                "result": result,
            });
            if let Some(structured_output) = structured_output {
                output["structured_output"] = structured_output;
            }
            return json_output(output);
        }
        let mut intent = json!({
            "task": item.task,
            "label": item.label,
            "context": item.context_value.unwrap_or(Value::Null),
        });
        if item.output_schema.is_some() {
            intent["has_output_schema"] = Value::Bool(true);
        }
        json_output(json!({
            "delegated": false,
            "depth": next_depth,
            "intent": intent,
            "guidance": concat!(
                "No subagent runner is configured; an orchestrator may execute this ",
                "intent at the indicated depth."
            )
        }))
    }
}

struct ParsedDelegateItem {
    task: String,
    label: String,
    context_value: Option<Value>,
    context_json: Option<String>,
    output_schema: Option<Arc<Value>>,
}

impl ParsedDelegateItem {
    fn prompt(&self) -> String {
        match self.context_json.as_ref() {
            Some(context) => format!(
                "{}\n\n<delegation_context>\n{context}\n</delegation_context>",
                self.task
            ),
            None => self.task.clone(),
        }
    }
}

fn optional_delegate_label(value: &Value, key: &str) -> HermesResult<Option<String>> {
    let Some(raw) = raw_optional_string(value, key)? else {
        return Ok(None);
    };
    validate_inline_text("delegation", key, raw, MAX_DELEGATE_LABEL_BYTES)?;
    Ok(Some(raw.trim().to_owned()))
}

fn parse_delegate_output_schema(value: &Value) -> HermesResult<Option<Arc<Value>>> {
    let Some(schema) = value.get("output_schema") else {
        return Ok(None);
    };
    if !schema.is_object() {
        return Err(HermesError::Validation(
            "delegate_task 'output_schema' must be a JSON object".to_owned(),
        ));
    }
    validate_subagent_schema_definition(schema)?;
    Ok(Some(Arc::new(schema.clone())))
}

fn parse_delegate_item(
    value: &Value,
    index: Option<usize>,
    next_depth: usize,
) -> HermesResult<ParsedDelegateItem> {
    let object = value.as_object().ok_or_else(|| {
        HermesError::Validation("delegation task items must be JSON objects".to_owned())
    })?;
    if index.is_some()
        && object.keys().any(|key| {
            !matches!(
                key.as_str(),
                "task" | "context" | "role" | "label" | "output_schema"
            )
        })
    {
        return Err(HermesError::Validation(
            "unknown delegation task field".to_owned(),
        ));
    }
    let raw_task = raw_required_string(value, "task")?;
    validate_multiline_text("delegation", "task", raw_task, MAX_DELEGATE_TASK_BYTES)?;
    let role = optional_delegate_label(value, "role")?;
    let label_override = optional_delegate_label(value, "label")?;
    let output_schema = parse_delegate_output_schema(value)?;
    let context_value = value
        .get("context")
        .filter(|value| !value.is_null())
        .cloned();
    let context_json = match context_value.as_ref() {
        Some(value) => {
            let compact = crate::bounded_compact_json(
                value,
                MAX_DELEGATE_CONTEXT_BYTES,
                "delegation context",
            )
            .map_err(|error| HermesError::Validation(error.to_string()))?;
            Some(escape_delegation_context_json(&compact)?)
        }
        None => None,
    };
    let label = role.or(label_override).unwrap_or_else(|| {
        index.map_or_else(
            || format!("subagent-d{next_depth}"),
            |index| format!("subagent-d{next_depth}-{}", index + 1),
        )
    });
    Ok(ParsedDelegateItem {
        task: raw_task.trim().to_owned(),
        label,
        context_value,
        context_json,
        output_schema,
    })
}

async fn run_delegate_batch(
    items: &[ParsedDelegateItem],
    runner: &crate::trait_def::SubagentCallback,
) -> HermesResult<Vec<Option<HermesResult<String>>>> {
    let mut tasks = JoinSet::new();
    let mut task_indices = HashMap::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let runner = Arc::clone(runner);
        let prompt = item.prompt();
        let label = item.label.clone();
        let output_schema = item.output_schema.clone();
        let abort_handle =
            tasks.spawn(async move { (index, runner(prompt, label, output_schema).await) });
        task_indices.insert(abort_handle.id(), index);
    }
    let mut slots: Vec<Option<HermesResult<String>>> = (0..items.len()).map(|_| None).collect();
    while let Some(joined) = tasks.join_next().await {
        match joined {
            Ok((_, Err(HermesError::Cancelled(reason)))) => {
                // Dropping `tasks` aborts all remaining sibling subagent tasks.
                return Err(HermesError::Cancelled(reason));
            }
            Ok((index, outcome)) => {
                if let Some(slot) = slots.get_mut(index) {
                    *slot = Some(outcome);
                }
            }
            Err(join_error) if join_error.is_cancelled() => {
                return Err(HermesError::Cancelled(
                    "delegated subagent task cancelled".to_owned(),
                ));
            }
            Err(join_error) => {
                if let Some(slot) = task_indices
                    .remove(&join_error.id())
                    .and_then(|index| slots.get_mut(index))
                {
                    *slot = Some(Err(HermesError::Tool(
                        "delegated subagent task panicked".to_owned(),
                    )));
                }
            }
        }
    }
    Ok(slots)
}

fn delegate_batch_output(
    items: &[ParsedDelegateItem],
    slots: Vec<Option<HermesResult<String>>>,
    ctx: &ToolContext,
    next_depth: usize,
) -> HermesResult<ToolResult> {
    let mut results = Vec::with_capacity(items.len());
    let mut succeeded = 0_usize;
    for (index, (item, outcome)) in items.iter().zip(slots).enumerate() {
        let (ok, payload_key, payload, structured_output) = match outcome {
            Some(Ok(output)) => match delegate_result_payload(
                &output,
                item.output_schema.is_some(),
                ctx.secrets.as_ref(),
            ) {
                Ok((redacted, structured_output)) => {
                    (true, "result", json!(redacted), structured_output)
                }
                Err(error) => (false, "error", json!(error.to_string()), None),
            },
            Some(Err(HermesError::Cancelled(reason))) => {
                return Err(HermesError::Cancelled(reason));
            }
            Some(Err(error)) => {
                let redacted =
                    Redactor::redact_text(&error.to_string(), Some(ctx.secrets.as_ref()));
                (false, "error", json!(redacted), None)
            }
            None => (
                false,
                "error",
                json!("delegated subagent did not report a result"),
                None,
            ),
        };
        succeeded += usize::from(ok);
        let mut result = json!({
            "index": index, "task": item.task, "label": item.label,
            "ok": ok, (payload_key): payload
        });
        if let Some(structured_output) = structured_output {
            result["structured_output"] = structured_output;
        }
        results.push(result);
    }
    json_output(json!({
        "delegated": true,
        "depth": next_depth,
        "count": items.len(),
        "succeeded": succeeded,
        "failed": items.len().saturating_sub(succeeded),
        "results": results,
    }))
}

fn action(args: &Value) -> HermesResult<&str> {
    required_string(args, "action")
}

fn raw_required_string<'a>(args: &'a Value, key: &str) -> HermesResult<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| HermesError::Validation(format!("'{key}' must be a non-empty string")))
}

fn required_string<'a>(args: &'a Value, key: &str) -> HermesResult<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| HermesError::Validation(format!("'{key}' must be a non-empty string")))
}

fn raw_required_any_string<'a>(args: &'a Value, keys: &[&str]) -> HermesResult<&'a str> {
    for key in keys {
        if let Some(value) = args.get(*key)
            && !value.is_null()
        {
            let text = value.as_str().ok_or_else(|| {
                HermesError::Validation(format!("'{key}' must be a non-empty string"))
            })?;
            if text.trim().is_empty() {
                return Err(HermesError::Validation(format!(
                    "'{key}' must be a non-empty string"
                )));
            }
            return Ok(text);
        }
    }
    Err(HermesError::Validation(format!(
        "'{}' must be a non-empty string",
        keys[0]
    )))
}

fn raw_optional_string<'a>(args: &'a Value, key: &str) -> HermesResult<Option<&'a str>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.as_str())),
        Some(_) => Err(HermesError::Validation(format!("'{key}' must be a string"))),
    }
}

fn optional_string<'a>(args: &'a Value, key: &str) -> HermesResult<Option<&'a str>> {
    Ok(raw_optional_string(args, key)?
        .map(str::trim)
        .filter(|value| !value.is_empty()))
}

fn optional_bool(args: &Value, key: &str, default: bool) -> HermesResult<bool> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(HermesError::Validation(format!(
            "'{key}' must be a boolean"
        ))),
    }
}

fn optional_usize(args: &Value, key: &str, default: usize, max: usize) -> HermesResult<usize> {
    let raw = match args.get(key) {
        None | Some(Value::Null) => return Ok(default),
        Some(value) => value.as_u64().ok_or_else(|| {
            HermesError::Validation(format!("'{key}' must be a non-negative integer"))
        })?,
    };
    let parsed = usize::try_from(raw)
        .map_err(|_| HermesError::Validation(format!("'{key}' is too large")))?;
    if parsed > max {
        return Err(HermesError::Validation(format!(
            "'{key}' must not exceed {max}"
        )));
    }
    Ok(parsed)
}

fn validated_search_query(args: &Value) -> HermesResult<&str> {
    let raw = raw_required_string(args, "query")?;
    validate_inline_text("search", "query", raw, MAX_SEARCH_QUERY_BYTES)?;
    Ok(raw.trim())
}

fn validate_memory_key(key: &str) -> HermesResult<()> {
    validate_inline_text("memory", "key", key, MAX_MEMORY_KEY_BYTES)
}

fn validate_memory_content(content: &str) -> HermesResult<()> {
    validate_multiline_text("memory", "content", content, MAX_MEMORY_CONTENT_BYTES)
}

fn validate_multiline_text(
    domain: &str,
    field: &str,
    value: &str,
    max_bytes: usize,
) -> HermesResult<()> {
    if value.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "{domain} {field} must not exceed {max_bytes} bytes"
        )));
    }
    if value.chars().any(|character| {
        (character.is_control() && character != '\n' && character != '\t')
            || is_unicode_line_break(character)
            || is_dangerous_invisible(character)
    }) {
        return Err(HermesError::Validation(format!(
            "{domain} {field} contains a forbidden control or line-break character"
        )));
    }
    Ok(())
}

fn validated_memory_tags(
    value: Option<&Value>,
    secrets: Option<&hermes_core::SecretScope>,
) -> HermesResult<Vec<String>> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let values = value.as_array().ok_or_else(|| {
        HermesError::Validation("expected an array of non-empty strings".to_owned())
    })?;
    if values.len() > MAX_MEMORY_TAGS {
        return Err(HermesError::Validation(format!(
            "memory tags must not contain more than {MAX_MEMORY_TAGS} entries"
        )));
    }
    let mut tags = Vec::with_capacity(values.len());
    for item in values {
        let raw = item.as_str().ok_or_else(|| {
            HermesError::Validation("expected every array item to be a non-empty string".to_owned())
        })?;
        validate_inline_text("memory", "tag", raw, MAX_MEMORY_TAG_BYTES)?;
        let redacted = Redactor::redact_text(raw, secrets);
        validate_inline_text("memory", "tag", &redacted, MAX_MEMORY_TAG_BYTES)?;
        tags.push(redacted.trim().to_owned());
    }
    Ok(tags)
}

fn validate_inline_text(
    domain: &str,
    field: &str,
    value: &str,
    max_bytes: usize,
) -> HermesResult<()> {
    if value.trim().is_empty() {
        return Err(HermesError::Validation(format!(
            "{domain} {field} must not be empty"
        )));
    }
    if value.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "{domain} {field} must not exceed {max_bytes} bytes"
        )));
    }
    if value.chars().any(|character| {
        character.is_control()
            || is_unicode_line_break(character)
            || is_dangerous_invisible(character)
    }) {
        return Err(HermesError::Validation(format!(
            "{domain} {field} contains a forbidden control or line-break character"
        )));
    }
    Ok(())
}

fn is_unicode_line_break(character: char) -> bool {
    matches!(character, '\u{0085}' | '\u{2028}' | '\u{2029}')
}

fn is_dangerous_invisible(character: char) -> bool {
    matches!(
        character,
        '\u{00ad}'
            | '\u{034f}'
            | '\u{061c}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206f}'
            | '\u{feff}'
            | '\u{e0000}'..='\u{e007f}'
    )
}

fn optional_scope(args: &Value) -> HermesResult<Option<MemoryScope>> {
    optional_string(args, "scope")?
        .map(|raw| {
            MemoryScope::parse(raw)
                .ok_or_else(|| HermesError::Validation(format!("unsupported memory scope '{raw}'")))
        })
        .transpose()
}

fn search_limit(args: &Value) -> HermesResult<usize> {
    optional_usize(args, "limit", DEFAULT_SEARCH_LIMIT, MAX_SEARCH_LIMIT)
}

fn string_array(value: Option<&Value>) -> HermesResult<Vec<String>> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let values = value.as_array().ok_or_else(|| {
        HermesError::Validation("expected an array of non-empty strings".to_owned())
    })?;
    if values.len() > MAX_STRING_ARRAY_ITEMS {
        return Err(HermesError::Validation(format!(
            "string array must not contain more than {MAX_STRING_ARRAY_ITEMS} entries"
        )));
    }
    values
        .iter()
        .map(|value| {
            let raw = value.as_str().ok_or_else(|| {
                HermesError::Validation(
                    "expected every array item to be a non-empty string".to_owned(),
                )
            })?;
            validate_inline_text("tool", "option", raw, MAX_STRING_ARRAY_ITEM_BYTES)?;
            Ok(raw.trim().to_owned())
        })
        .collect()
}

fn bounded_skill_body(body: &str) -> (&str, bool) {
    if body.len() > MAX_SKILL_VIEW_BYTES {
        (truncate_to_char_boundary(body, MAX_SKILL_VIEW_BYTES), true)
    } else {
        (body, false)
    }
}

fn resolve_root_session_id(
    store: &hermes_storage::StateStore,
    session_id: &SessionId,
) -> HermesResult<SessionId> {
    let mut current = session_id.clone();
    let mut visited = HashSet::new();
    visited.insert(current.as_str().to_owned());
    for _ in 0..MAX_PARENT_WALK_HOPS {
        let Some(meta) = store.get_session(&current)? else {
            return Ok(current);
        };
        let Some(parent) = meta.parent_session_id else {
            return Ok(current);
        };
        if !visited.insert(parent.as_str().to_owned()) {
            return Err(HermesError::Validation(
                "delegation session lineage contains a cycle".to_owned(),
            ));
        }
        current = parent;
    }
    if store
        .get_session(&current)?
        .is_some_and(|meta| meta.parent_session_id.is_some())
    {
        return Err(HermesError::Validation(format!(
            "delegation session lineage exceeds {MAX_PARENT_WALK_HOPS} hops"
        )));
    }
    Ok(current)
}

fn escape_delegation_context_json(compact_json: &str) -> HermesResult<String> {
    let mut escaped = String::with_capacity(compact_json.len().min(MAX_DELEGATE_CONTEXT_BYTES));
    let mut utf16 = [0_u16; 2];
    for character in compact_json.chars() {
        if character == '<' {
            if escaped.len().saturating_add(6) > MAX_DELEGATE_CONTEXT_BYTES {
                return Err(HermesError::Validation(format!(
                    "delegation context exceeds the {MAX_DELEGATE_CONTEXT_BYTES}-byte limit after escaping"
                )));
            }
            escaped.push_str("\\u003c");
        } else if is_dangerous_invisible(character) || is_unicode_line_break(character) {
            let encoded = character.encode_utf16(&mut utf16);
            if escaped.len().saturating_add(encoded.len() * 6) > MAX_DELEGATE_CONTEXT_BYTES {
                return Err(HermesError::Validation(format!(
                    "delegation context exceeds the {MAX_DELEGATE_CONTEXT_BYTES}-byte limit after escaping"
                )));
            }
            for unit in encoded {
                let _ = write!(escaped, "\\u{unit:04x}");
            }
        } else {
            if escaped.len().saturating_add(character.len_utf8()) > MAX_DELEGATE_CONTEXT_BYTES {
                return Err(HermesError::Validation(format!(
                    "delegation context exceeds the {MAX_DELEGATE_CONTEXT_BYTES}-byte limit after escaping"
                )));
            }
            escaped.push(character);
        }
    }
    Ok(escaped)
}

fn truncate_to_char_boundary(value: &str, max_bytes: usize) -> &str {
    if value.len() <= max_bytes {
        return value;
    }
    let mut end = max_bytes;
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

fn unsupported_action(tool: &str, action: &str) -> HermesError {
    HermesError::Validation(format!("unsupported {tool} action '{action}'"))
}

/// Parse and key-redact structured delegation output before serializing its result string.
fn delegate_result_payload(
    output: &str,
    output_schema_requested: bool,
    secrets: &hermes_core::SecretScope,
) -> HermesResult<(String, Option<Value>)> {
    if !output_schema_requested {
        return Ok((Redactor::redact_text(output, Some(secrets)), None));
    }
    let mut structured = serde_json::from_str::<Value>(output).map_err(|_| {
        HermesError::Tool(
            "delegate_task runner returned non-JSON output while an output_schema was requested"
                .to_owned(),
        )
    })?;
    crate::registry::redact_json_value(&mut structured, Some(secrets));
    let redacted = serde_json::to_string(&structured).map_err(|_| {
        HermesError::Tool("delegate_task structured output could not be serialized".to_owned())
    })?;
    Ok((redacted, Some(structured)))
}

fn json_output(value: Value) -> HermesResult<ToolResult> {
    let text = serde_json::to_string_pretty(&value)
        .map_err(|error| HermesError::Serialization(error.to_string()))?;
    Ok(ToolResult {
        output: text,
        is_error: false,
        metadata: value,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod delegate_tracker_tests {
    use super::*;

    #[test]
    fn expired_capped_entry_is_evicted_only_after_ttl() {
        let mut tracker = DelegateTracker::default();
        let start = Instant::now();
        let second_wave = start + Duration::from_secs(60);

        // Cap session 0 at `start` and sessions 1..256 at `start + 60s`.
        let s0 = SessionId("root-0".to_owned());
        for _ in 0..MAX_DELEGATE_CHILDREN_PER_SESSION {
            tracker.record_child_at(&s0, start).unwrap();
        }
        for i in 1..MAX_DELEGATE_SESSIONS {
            let sid = SessionId(format!("root-{i}"));
            for _ in 0..MAX_DELEGATE_CHILDREN_PER_SESSION {
                tracker.record_child_at(&sid, second_wave).unwrap();
            }
        }

        // Just before 24h TTL expires, all 256 capped entries remain protected.
        let before_expiry = start + DELEGATE_CAPPED_TTL.saturating_sub(Duration::from_secs(1));
        let newcomer = SessionId("root-256".to_owned());
        assert!(matches!(
            tracker.record_child_at(&newcomer, before_expiry),
            Err(HermesError::Validation(_))
        ));
        assert!(tracker.sessions.contains_key(&s0));

        // A rejected retry from s0 does not extend its TTL.
        assert!(tracker.record_child_at(&s0, before_expiry).is_err());

        // At 24h TTL for s0 (while root-1..255 are still unexpired), s0 is evicted
        // for newcomer, and a second newcomer is rejected.
        let at_expiry = start + DELEGATE_CAPPED_TTL;
        tracker.record_child_at(&newcomer, at_expiry).unwrap();
        assert!(!tracker.sessions.contains_key(&s0));
        assert!(tracker.sessions.contains_key(&newcomer));
        assert!(matches!(
            tracker.record_child_at(&SessionId("root-1".to_owned()), at_expiry),
            Err(HermesError::Tool(_))
        ));
        assert_eq!(tracker.sessions.len(), MAX_DELEGATE_SESSIONS);
        // Cap newcomer too so all 256 are again unexpired capped entries.
        for _ in 1..MAX_DELEGATE_CHILDREN_PER_SESSION {
            tracker.record_child_at(&newcomer, at_expiry).unwrap();
        }
        assert!(matches!(
            tracker.record_child_at(&SessionId("root-257".to_owned()), at_expiry),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn batch_reservation_is_atomic_at_caps() {
        let mut tracker = DelegateTracker::default();
        let now = Instant::now();
        let root = SessionId("root-0".to_owned());
        tracker.record_children_at(&root, 14, now).unwrap();
        for index in 1..MAX_DELEGATE_SESSIONS {
            let session = SessionId(format!("root-{index}"));
            tracker.record_children_at(&session, 1, now).unwrap();
        }
        let oldest = SessionId("root-1".to_owned());
        let tick = tracker.tick;

        assert!(tracker.record_children_at(&root, 3, now).is_err());
        assert!(tracker.record_children_at(&root, 0, now).is_err());
        assert_eq!(
            tracker.sessions.get(&root).map(|entry| entry.count),
            Some(14)
        );
        let newcomer = SessionId("newcomer".to_owned());
        assert!(tracker.record_children_at(&newcomer, 17, now).is_err());
        assert_eq!(tracker.sessions.len(), MAX_DELEGATE_SESSIONS);
        assert!(tracker.sessions.contains_key(&oldest));
        assert!(!tracker.sessions.contains_key(&newcomer));
        assert_eq!(tracker.tick, tick);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod state_tool_security_tests {
    use std::path::Path;
    use std::sync::Arc;

    use super::*;

    fn test_context(root: &Path) -> ToolContext {
        let home = hermes_core::HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn hermes_terminal::TerminalBackend> =
            Arc::new(hermes_terminal::LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: None,
            cancel_rx: None,
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
                mode: hermes_core::ApprovalMode::Yolo,
                ..hermes_core::ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(hermes_storage::StateStore::open_in_memory().unwrap()),
            skills: Arc::new(hermes_skills::SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
                root.to_path_buf(),
            )),
            session_id: SessionId::generate(),
            secrets: Arc::new(hermes_core::SecretScope::in_memory()),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
            secret_prompt_run: hermes_skills::SecretPromptRun::default(),
            secret_capture: None,
        }
    }

    const SCOPED_VALUE: &str = concat!("~scoped-", "fixture-", "0123456789abcdef");

    fn context_with_scoped_value(root: &Path) -> ToolContext {
        let mut secrets = hermes_core::SecretScope::in_memory();
        secrets.set("SCOPED_TEST_VALUE", SCOPED_VALUE).unwrap();
        let mut ctx = test_context(root);
        ctx.secrets = Arc::new(secrets);
        ctx
    }

    async fn delegated(tool: &DelegateTaskTool, args: Value, ctx: &ToolContext) -> Value {
        tool.execute(args, ctx).await.unwrap().metadata
    }

    #[tokio::test]
    async fn subagents_cannot_mutate_memory_or_cron_jobs() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = test_context(directory.path());
        ctx.delegation_depth = 1;

        let memory = MemoryTool::new();
        for action_name in ["upsert", "delete"] {
            let error = memory
                .execute(json!({"action": action_name}), &ctx)
                .await
                .unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)), "{error}");
            assert!(error.to_string().contains(action_name));
        }
        let memories = memory
            .execute(json!({"action": "list"}), &ctx)
            .await
            .unwrap();
        assert_eq!(memories.metadata["action"], "list");

        let cron = CronTool::new();
        for action_name in ["create", "delete"] {
            let error = cron
                .execute(json!({"action": action_name}), &ctx)
                .await
                .unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)), "{error}");
            assert!(error.to_string().contains(action_name));
        }
        let jobs = cron.execute(json!({"action": "list"}), &ctx).await.unwrap();
        assert_eq!(jobs.metadata["action"], "list");
    }

    #[tokio::test]
    async fn memory_upsert_redacts_scoped_values_before_persistence() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context_with_scoped_value(directory.path());
        let tool = MemoryTool::new();
        let content = format!("before {SCOPED_VALUE} after");
        let tag = format!("tag-{SCOPED_VALUE}");

        tool.execute(
            json!({
                "action": "upsert",
                "key": "scoped",
                "content": content,
                "tags": [tag, "plain-tag"]
            }),
            &ctx,
        )
        .await
        .unwrap();

        let entries = ctx.store.list_memory(None).unwrap();
        let entry = entries.iter().find(|entry| entry.key == "scoped").unwrap();
        assert!(!entry.content.contains(SCOPED_VALUE));
        assert!(entry.content.contains("[REDACTED]"));
        assert_eq!(entry.content, "before [REDACTED] after");
        assert!(entry.tags.iter().all(|tag| !tag.contains(SCOPED_VALUE)));
        assert!(entry.tags.iter().any(|tag| tag.contains("[REDACTED]")));
        assert_eq!(
            entry.tags,
            vec!["tag-[REDACTED]".to_owned(), "plain-tag".to_owned()]
        );

        let plain_content = "plain memory\nwith exact spacing";
        tool.execute(
            json!({
                "action": "upsert",
                "key": "plain",
                "content": plain_content,
                "tags": ["alpha", "beta"]
            }),
            &ctx,
        )
        .await
        .unwrap();
        let entries = ctx.store.list_memory(None).unwrap();
        let plain = entries.iter().find(|entry| entry.key == "plain").unwrap();
        assert_eq!(plain.content, plain_content);
        assert_eq!(plain.tags, vec!["alpha".to_owned(), "beta".to_owned()]);
    }

    #[tokio::test]
    async fn skill_bodies_are_redacted_before_the_byte_cap() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context_with_scoped_value(directory.path());
        let prefix_len = MAX_SKILL_VIEW_BYTES - SCOPED_VALUE.len() / 2;
        let body = format!(
            "{}{}{}",
            "x".repeat(prefix_len),
            SCOPED_VALUE,
            "y".repeat(SCOPED_VALUE.len() * 2)
        );
        ctx.skills
            .create(
                &SkillFrontmatter {
                    name: "bounded-content".to_owned(),
                    description: "Bounded content fixture".to_owned(),
                    ..Default::default()
                },
                &body,
            )
            .unwrap();

        let results = [
            (
                SkillsTool::new()
                    .execute(json!({"action": "get", "name": "bounded-content"}), &ctx)
                    .await
                    .unwrap(),
                "body",
            ),
            (
                SkillViewTool::new()
                    .execute(json!({"name": "bounded-content"}), &ctx)
                    .await
                    .unwrap(),
                "content",
            ),
        ];
        for (result, field) in results {
            assert_eq!(
                result.metadata.get("truncated").and_then(Value::as_bool),
                Some(true)
            );
            let rendered = result.metadata.get(field).and_then(Value::as_str).unwrap();
            assert!(rendered.contains("[REDACTED]"));
            assert!(!result.output.contains(SCOPED_VALUE));
            for end in 1..=SCOPED_VALUE.len() {
                if let Some(prefix) = SCOPED_VALUE.get(..end) {
                    assert!(
                        !result.output.contains(prefix),
                        "secret prefix ending at byte {end} was returned"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn session_search_redacts_snippets_before_serialization() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = context_with_scoped_value(directory.path());
        ctx.session_id = SessionId("snippet-redaction".to_owned());
        let now = OffsetDateTime::now_utc();
        let session = hermes_core::SessionMetadata {
            id: ctx.session_id.clone(),
            title: "Search fixture".to_owned(),
            platform: "cli".to_owned(),
            provider: "test".to_owned(),
            model: "test".to_owned(),
            cwd: directory.path().display().to_string(),
            parent_session_id: None,
            usage: hermes_core::TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
            turn_started_at: None,
        };
        ctx.store.create_session(&session).unwrap();
        ctx.store
            .append_message(
                &session.id,
                &hermes_core::Message::user(format!("uniquemarker before {SCOPED_VALUE} after")),
            )
            .unwrap();

        for args in [
            json!({"query": "uniquemarker"}),
            json!({"query": "uniquemarker", "session_id": ctx.session_id.as_str()}),
        ] {
            let result = SessionSearchTool::new().execute(args, &ctx).await.unwrap();
            assert!(!result.output.contains(SCOPED_VALUE));
            let hits = result
                .metadata
                .get("hits")
                .and_then(Value::as_array)
                .unwrap();
            assert_eq!(hits.len(), 1);
            let snippet = hits
                .first()
                .and_then(|hit| hit.get("snippet"))
                .and_then(Value::as_str)
                .unwrap();
            assert!(!snippet.contains(SCOPED_VALUE));
            assert!(snippet.contains("[REDACTED]"));
            assert!(snippet.contains("uniquemarker"));
        }
    }

    fn search_fixture(root: &Path, session_id: &str, bodies: &[String]) -> ToolContext {
        let mut ctx = test_context(root);
        ctx.session_id = SessionId(session_id.to_owned());
        let now = OffsetDateTime::now_utc();
        let session = hermes_core::SessionMetadata {
            id: ctx.session_id.clone(),
            title: "Derived cache fixture".to_owned(),
            platform: "cli".to_owned(),
            provider: "test".to_owned(),
            model: "test".to_owned(),
            cwd: root.display().to_string(),
            parent_session_id: None,
            usage: hermes_core::TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
            turn_started_at: None,
        };
        ctx.store.create_session(&session).unwrap();
        for body in bodies {
            ctx.store
                .append_message(&session.id, &hermes_core::Message::user(body.clone()))
                .unwrap();
        }
        ctx
    }

    fn search_payload_for_test(
        ctx: &ToolContext,
        session_id: Option<&str>,
        detail: &str,
        limit: usize,
        mask: &mut DerivedTextCache,
    ) -> Value {
        let hits = search_hits_for_session(
            &ctx.store,
            &ctx.session_id,
            "needleword",
            None,
            limit,
            SearchSort::Relevance,
            None,
        )
        .unwrap();
        search_payload_using(
            ctx,
            "needleword",
            session_id,
            hits,
            SearchSort::Relevance,
            detail,
            true,
            mask,
            || Arc::clone(&ctx.secrets),
        )
    }

    #[test]
    fn match_is_redacted_once_per_search() {
        let body = format!("needleword {}", "plain filler text ".repeat(400));
        let expected = Redactor::redact_text(&body, None);
        let mut seen = Vec::new();
        let mut first_mask = DerivedTextCache::new();
        let first = first_mask.redact_with(&body, None, 0, |text, secrets| {
            seen.push(text.to_owned());
            Redactor::redact_text(text, secrets)
        });
        assert_eq!(
            first_mask.redact_with(&body, None, 0, |text, secrets| {
                seen.push(text.to_owned());
                Redactor::redact_text(text, secrets)
            }),
            expected
        );
        assert_eq!(first_mask.full_scans, 1);
        assert_eq!(seen, vec![body.clone()]);

        let mut second_mask = DerivedTextCache::new();
        assert_eq!(
            second_mask.redact_with(&body, None, 0, |text, secrets| {
                seen.push(text.to_owned());
                Redactor::redact_text(text, secrets)
            }),
            expected
        );
        assert_eq!(first, expected);
        assert_eq!(second_mask.full_scans, 1);
        assert_eq!(seen, vec![body.clone(), body.clone()]);

        let directory = tempfile::tempdir().unwrap();
        let ctx = search_fixture(directory.path(), "s_one", &[body]);
        let mut first_search_mask = DerivedTextCache::new();
        let first_payload =
            search_payload_for_test(&ctx, None, "adaptive", 1, &mut first_search_mask);
        assert_eq!(first_search_mask.full_scans, 2);
        let mut second_search_mask = DerivedTextCache::new();
        let second_payload =
            search_payload_for_test(&ctx, None, "adaptive", 1, &mut second_search_mask);
        assert_eq!(second_search_mask.full_scans, 2);
        assert_eq!(second_payload, first_payload);
    }

    #[test]
    fn neighbouring_matches_redact_shared_rows_once() {
        let bodies: Vec<String> = (0..8)
            .map(|index| format!("needleword entry {index} {}", "filler ".repeat(50)))
            .collect();
        let mut seen = Vec::new();
        let mut recording = DerivedTextCache::new();
        for body in bodies.iter().cycle().take(bodies.len() * 2) {
            recording.redact_with(body, None, 0, |text, secrets| {
                seen.push(text.to_owned());
                Redactor::redact_text(text, secrets)
            });
        }
        assert_eq!(recording.full_scans, bodies.len());
        for body in &bodies {
            assert_eq!(
                seen.iter()
                    .filter(|text| text.as_str() == body.as_str())
                    .count(),
                1
            );
        }

        let directory = tempfile::tempdir().unwrap();
        let ctx = search_fixture(directory.path(), "s_near", &bodies);
        let mut mask = DerivedTextCache::new();
        let payload = search_payload_for_test(&ctx, Some("s_near"), "full", 8, &mut mask);
        assert_eq!(payload["hits"].as_array().unwrap().len(), 8);
        for body in &bodies {
            assert!(mask.entries.contains_key(body));
        }
        assert_eq!(mask.full_scans, 16);
    }

    #[test]
    fn similar_messages_keep_their_own_text() {
        let lead = format!("needleword {}", "same opening words ".repeat(30));
        let token = format!("ghp_{}{}", "A1b2C3d4E5f6G7h8I9j0", "K1l2M3n4O5p6Q7r8");
        let bodies = vec![
            format!("{lead} first ending"),
            format!("{lead} token {token} second ending"),
            format!("\x1b[1m{lead}\x1b[0m third ending"),
        ];
        let directory = tempfile::tempdir().unwrap();
        let ctx = search_fixture(directory.path(), "s_twin", &bodies);
        let mut mask = DerivedTextCache::new();
        let payload = search_payload_for_test(&ctx, Some("s_twin"), "full", 3, &mut mask);
        assert_eq!(payload["hits"].as_array().unwrap().len(), 2);
        for hit in payload["hits"].as_array().unwrap() {
            let messages = hit["messages"].as_array().unwrap();
            let endings: Vec<&str> = messages
                .iter()
                .map(|message| {
                    let content = message["content"].as_str().unwrap();
                    ["first", "second", "third"]
                        .into_iter()
                        .find(|ending| content.contains(&format!("{ending} ending")))
                        .unwrap()
                })
                .collect();
            assert_eq!(endings, vec!["first", "second", "third"]);
        }
        assert!(!payload.to_string().contains(&token));
    }

    #[test]
    fn masking_refresh_between_snippet_and_message() {
        let sample = "samplebird-abcdefghijklmnopqrstuvw";
        for session_id in [None, Some("s_change")] {
            for adding in [false, true] {
                let directory = tempfile::tempdir().unwrap();
                let mut ctx = search_fixture(
                    directory.path(),
                    "s_change",
                    &[format!("needleword {sample}")],
                );
                let mut initial = SecretScope::in_memory();
                if !adding {
                    initial.set("REFRESH_TEST_VALUE", sample).unwrap();
                }
                ctx.secrets = Arc::new(initial);
                let hits = search_hits_for_session(
                    &ctx.store,
                    &ctx.session_id,
                    "needleword",
                    None,
                    1,
                    SearchSort::Relevance,
                    None,
                )
                .unwrap();
                let mut updated = SecretScope::in_memory();
                if adding {
                    updated.set("REFRESH_TEST_VALUE", sample).unwrap();
                }
                let updated = Arc::new(updated);
                let mut mask = DerivedTextCache::new();
                let payload = search_payload_using(
                    &ctx,
                    "needleword",
                    session_id,
                    hits,
                    SearchSort::Relevance,
                    "full",
                    true,
                    &mut mask,
                    || Arc::clone(&updated),
                );
                let hit = &payload["hits"][0];
                let snippet = hit["snippet"].as_str().unwrap();
                let content = hit["messages"][0]["content"].as_str().unwrap();
                assert_eq!(snippet.contains(sample), adding);
                assert_ne!(content.contains(sample), adding);
            }
        }
    }

    #[test]
    fn derived_pattern_generation_change_clears_cached_matches() {
        let sample = "samplebird-abcdefghijklmnopqrstuvw";
        for adding in [false, true] {
            let mut mask = DerivedTextCache::new();
            let first = mask.redact_with(sample, None, 0, |text, _| {
                if adding {
                    text.to_owned()
                } else {
                    text.replace(sample, "[REDACTED]")
                }
            });
            let second = mask.redact_with(sample, None, 1, |text, _| {
                if adding {
                    text.replace(sample, "[REDACTED]")
                } else {
                    text.to_owned()
                }
            });
            let third = mask.redact_with(sample, None, 1, |_, _| "unexpected rescan".to_owned());
            let expected_first = if adding { sample } else { "[REDACTED]" };
            let expected_second = if adding { "[REDACTED]" } else { sample };
            assert_eq!(first, expected_first);
            assert_eq!(second, expected_second);
            assert_eq!(third, expected_second);
            assert_eq!(mask.full_scans, 2);
        }
    }

    #[test]
    fn large_and_distinct_messages_cannot_exhaust_memory() {
        let mut mask = DerivedTextCache::new();
        let large = "z".repeat(1_000_001);
        for _ in 0..2 {
            assert_eq!(
                mask.redact_with(&large, None, 0, |text, _| text.to_owned()),
                large
            );
        }
        assert_eq!(mask.full_scans, 2);
        assert!(mask.entries.is_empty());
        assert_eq!(mask.retained_bytes, 0);

        for index in 0..12 {
            let distinct = format!("{index}{}", "z".repeat(100_000));
            mask.redact_with(&distinct, None, 0, |text, _| text.to_owned());
        }
        assert!(mask.entries.len() <= DERIVED_CACHE_MAX_ENTRIES);
        assert!(mask.retained_bytes <= DERIVED_CACHE_MAX_BYTES);
        let stored_bytes: usize = mask
            .entries
            .iter()
            .map(|(key, value)| {
                key.len()
                    + match value {
                        DerivedCacheValue::Same => 0,
                        DerivedCacheValue::Changed(output) => output.len(),
                    }
            })
            .sum();
        assert_eq!(stored_bytes, mask.retained_bytes);

        let mut utf8 = DerivedTextCache::new();
        let multibyte = "é".repeat(250_001);
        utf8.redact_with(&multibyte, None, 0, |text, _| text.to_owned());
        assert_eq!(utf8.entries.len(), 1);
        assert_eq!(utf8.retained_bytes, multibyte.len());
        assert_eq!(utf8.retained_bytes, 500_002);
    }

    #[test]
    fn entry_cap_stops_admission_without_evicting_hits() {
        let mut mask = DerivedTextCache::new();
        for index in 0..DERIVED_CACHE_MAX_ENTRIES {
            let text = format!("entry-{index}");
            let output = mask.redact_with(&text, None, 0, |text, _| {
                if index == 0 {
                    format!("{text}-changed")
                } else {
                    text.to_owned()
                }
            });
            if index == 0 {
                assert_eq!(output, "entry-0-changed");
            }
        }
        assert_eq!(mask.entries.len(), DERIVED_CACHE_MAX_ENTRIES);
        for _ in 0..2 {
            assert_eq!(
                mask.redact_with("entry-256", None, 0, |text, _| text.to_owned()),
                "entry-256"
            );
        }
        assert_eq!(mask.full_scans, DERIVED_CACHE_MAX_ENTRIES + 2);
        assert!(!mask.entries.contains_key("entry-256"));
        assert_eq!(
            mask.redact_with("entry-0", None, 0, |_, _| "unexpected rescan".to_owned()),
            "entry-0-changed"
        );
        assert_eq!(mask.full_scans, DERIVED_CACHE_MAX_ENTRIES + 2);
        assert_eq!(mask.entries.len(), DERIVED_CACHE_MAX_ENTRIES);
        assert!(mask.retained_bytes <= DERIVED_CACHE_MAX_BYTES);
        let stored_bytes: usize = mask
            .entries
            .iter()
            .map(|(key, value)| {
                key.len()
                    + match value {
                        DerivedCacheValue::Same => 0,
                        DerivedCacheValue::Changed(output) => output.len(),
                    }
            })
            .sum();
        assert_eq!(stored_bytes, mask.retained_bytes);
    }

    #[test]
    fn scoped_shape_overlaps_stay_merged_through_cache() {
        let cases = [
            (
                "sk-AAAAAA0123456789abcdef",
                "sk-AAAAAA",
                "[REDACTED]",
                "[REDACTED]",
            ),
            (
                "Bearer mysecret_tail",
                "mysecret",
                "Bearer [REDACTED]",
                "Bearer mysecret_tail",
            ),
        ];
        for (input, secret, expected, after_removal) in cases {
            let mut scope = SecretScope::in_memory();
            scope.set("TEST_SECRET", secret).unwrap();
            let mut mask = DerivedTextCache::new();
            assert_eq!(mask.redact(input, Some(&scope)), expected);
            assert_eq!(mask.redact(input, Some(&scope)), expected);
            assert_eq!(Redactor::redact_text(input, Some(&scope)), expected);
            assert_eq!(mask.full_scans, 1);
            assert!(scope.remove("TEST_SECRET"));
            assert_eq!(mask.redact(input, Some(&scope)), after_removal);
            assert_eq!(Redactor::redact_text(input, Some(&scope)), after_removal);
            assert_eq!(mask.full_scans, 2);
        }
    }

    #[test]
    fn clarify_question_schema_requires_self_contained_wording() {
        let schema = ClarifyTool::new().parameters_schema();
        let description = schema["properties"]["question"]["description"]
            .as_str()
            .unwrap_or_default();
        assert!(description.contains("Self-contained:"));
    }

    #[tokio::test]
    async fn clarify_rejects_oversized_and_control_character_inputs() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = test_context(directory.path());
        let tool = ClarifyTool::new();

        for args in [
            json!({"question": "q".repeat(MAX_CLARIFY_QUESTION_BYTES + 1)}),
            json!({
                "question": "q?",
                "context": "c".repeat(MAX_CLARIFY_CONTEXT_BYTES + 1)
            }),
            json!({"question": "bad\0question"}),
        ] {
            let error = tool.execute(args.clone(), &ctx).await.unwrap_err();
            assert!(
                matches!(&error, HermesError::Validation(_)),
                "{args}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn delegate_batch_rejects_invalid_input_without_reserving_slots() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = test_context(directory.path());
        let tool = DelegateTaskTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(
            schema["properties"]["tasks"]["maxItems"],
            MAX_PARALLEL_DELEGATE_TASKS
        );
        assert!(schema.get("required").is_none());
        let too_many = (0..9)
            .map(|index| json!({"task": format!("task-{index}")}))
            .collect::<Vec<_>>();
        let invalid = [
            json!({"task": "one", "tasks": [{"task": "two"}]}),
            json!({}),
            json!([]),
            json!({"tasks": []}),
            json!({"tasks": {}}),
            json!({"tasks": too_many}),
            json!({"tasks": ["not an object"]}),
            json!({"tasks": [{"task": "ok", "unknown": true}]}),
            json!({"tasks": [{"task": "ok"}, {"task": "bad", "role": 1}]}),
            json!({"tasks": [{"task": "ok"}], "role": "reviewer"}),
            json!({"tasks": [{"task": "ok"}], "label": "custom"}),
            json!({"tasks": [{"task": "ok"}], "context": {"file": "a.rs"}}),
            json!({"tasks": [{"task": "ok"}], "unknown": true}),
        ];
        for args in invalid {
            let error = tool.execute(args.clone(), &ctx).await.unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{args}: {error}"
            );
        }
        assert_eq!(tool.tracker.lock().unwrap().sessions.len(), 0);
    }

    #[tokio::test]
    async fn delegate_batch_runs_in_parallel_and_restores_result_order() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = test_context(directory.path());
        ctx.subagent_runner = Some(Arc::new(|prompt, label, _schema| {
            Box::pin(async move {
                let delay = if prompt == "first" { 30 } else { 0 };
                tokio::time::sleep(Duration::from_millis(delay)).await;
                if prompt == "third" {
                    return Err(HermesError::Tool("boom sk-secret-token-12345".to_owned()));
                }
                Ok(format!("done-{label}"))
            })
        }));
        let tool = DelegateTaskTool::new();
        let args = json!({"tasks": [
            {"task": "first"},
            {"task": "second", "label": "custom"},
            {"task": "third"}
        ]});
        let value = delegated(&tool, args, &ctx).await;
        assert_eq!(value["delegated"], true);
        assert_eq!(value["count"], 3);
        assert_eq!(value["succeeded"], 2);
        assert_eq!(value["failed"], 1);
        let results = value["results"].as_array().unwrap();
        assert_eq!(results.len(), 3);
        for (index, result) in results.iter().enumerate() {
            assert_eq!(result["index"], index);
        }
        assert_eq!(results[0]["label"], "subagent-d1-1");
        assert_eq!(results[1]["label"], "custom");
        assert_eq!(results[2]["label"], "subagent-d1-3");
        assert_eq!(results[2]["ok"], false);
        let error = results[2]["error"].as_str().unwrap();
        assert!(!error.contains("sk-secret-token-12345"), "{error}");
        assert!(error.contains("[REDACTED]"), "{error}");
    }

    #[tokio::test]
    async fn delegate_batch_without_runner_returns_ordered_intents() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = test_context(directory.path());
        let tool = DelegateTaskTool::new();
        let args = json!({"tasks": [
            {"task": "first", "context": {"file": "a.rs"}},
            {"task": "second"}
        ]});
        let value = delegated(&tool, args, &ctx).await;
        assert_eq!(value["delegated"], false);
        assert_eq!(value["count"], 2);
        assert_eq!(
            value["intents"],
            json!([
                {
                    "index": 0, "task": "first", "label": "subagent-d1-1",
                    "context": {"file": "a.rs"}
                },
                {"index": 1, "task": "second", "label": "subagent-d1-2", "context": null}
            ])
        );
    }

    #[tokio::test]
    async fn delegate_single_task_preserves_legacy_json_shapes() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = test_context(directory.path());
        let tool = DelegateTaskTool::new();
        let args = json!({"task": "Inspect code", "context": {"file": "lib.rs"}});
        let value = delegated(&tool, args, &ctx).await;
        assert_eq!(
            value,
            json!({
                "delegated": false,
                "depth": 1,
                "intent": {
                    "task": "Inspect code",
                    "label": "subagent-d1",
                    "context": {"file": "lib.rs"}
                },
                "guidance": concat!(
                    "No subagent runner is configured; an orchestrator may execute this ",
                    "intent at the indicated depth."
                )
            })
        );
        ctx.subagent_runner = Some(Arc::new(|_prompt, _label, _schema| {
            Box::pin(async { Ok("done".to_owned()) })
        }));
        let args = json!({"task": "Run checks", "role": "reviewer"});
        let value = delegated(&tool, args, &ctx).await;
        assert_eq!(
            value,
            json!({
                "delegated": true,
                "task": "Run checks",
                "label": "reviewer",
                "depth": 1,
                "result": "done"
            })
        );
    }

    #[tokio::test]
    async fn delegate_single_task_forwards_output_schema() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = test_context(directory.path());
        let tool = DelegateTaskTool::new();
        let parameters = tool.parameters_schema();
        assert_eq!(parameters["properties"]["output_schema"]["type"], "object");
        assert_eq!(
            parameters["properties"]["tasks"]["items"]["properties"]["output_schema"]["type"],
            "object"
        );

        let schema = json!({
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"]
        });
        let captured = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&captured);
        ctx.subagent_runner = Some(Arc::new(move |_prompt, _label, output_schema| {
            let sink = Arc::clone(&sink);
            Box::pin(async move {
                sink.lock().unwrap().push(output_schema);
                Ok(r#"{"answer":"done"}"#.to_owned())
            })
        }));
        let value = delegated(
            &tool,
            json!({"task": "structured", "output_schema": schema.clone()}),
            &ctx,
        )
        .await;
        assert_eq!(value["result"], r#"{"answer":"done"}"#);
        assert_eq!(value["structured_output"]["answer"], "done");
        let forwarded = captured.lock().unwrap();
        assert_eq!(forwarded.len(), 1);
        assert_eq!(forwarded[0].as_deref(), Some(&schema));
    }

    #[tokio::test]
    async fn delegate_batch_forwards_each_output_schema() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = test_context(directory.path());
        let schema = json!({"type": "object", "required": ["id"]});
        let captured = Arc::new(Mutex::new(Vec::<(String, Option<Arc<Value>>)>::new()));
        let sink = Arc::clone(&captured);
        ctx.subagent_runner = Some(Arc::new(move |prompt, _label, output_schema| {
            let sink = Arc::clone(&sink);
            Box::pin(async move {
                let output_schema_requested = output_schema.is_some();
                sink.lock().unwrap().push((prompt, output_schema));
                if output_schema_requested {
                    Ok(r#"{"id":"done"}"#.to_owned())
                } else {
                    Ok("done".to_owned())
                }
            })
        }));
        let value = delegated(
            &DelegateTaskTool::new(),
            json!({"tasks": [
                {"task": "with-schema", "output_schema": schema.clone()},
                {"task": "without-schema"}
            ]}),
            &ctx,
        )
        .await;
        assert_eq!(value["succeeded"], 2);
        let expected = [
            ("with-schema".to_owned(), Some(Arc::new(schema))),
            ("without-schema".to_owned(), None),
        ];
        let mut forwarded = captured.lock().unwrap();
        forwarded.sort_by(|left, right| left.0.cmp(&right.0));
        assert_eq!(forwarded.as_slice(), expected.as_slice());
    }

    #[tokio::test]
    async fn delegate_schema_requested_non_json_runner_output_fails_closed() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = test_context(directory.path());
        ctx.subagent_runner = Some(Arc::new(|_prompt, _label, _schema| {
            Box::pin(async { Ok("done".to_owned()) })
        }));
        let schema = json!({"type": "object"});
        let error = DelegateTaskTool::new()
            .execute(json!({"task": "single", "output_schema": schema}), &ctx)
            .await
            .unwrap_err();
        assert!(
            matches!(
                error,
                HermesError::Tool(ref message)
                    if message == "delegate_task runner returned non-JSON output while an output_schema was requested"
            ),
            "{error}"
        );

        let value = delegated(
            &DelegateTaskTool::new(),
            json!({"tasks": [
                {"task": "structured", "output_schema": {"type": "object"}},
                {"task": "plain"}
            ]}),
            &ctx,
        )
        .await;
        assert_eq!(value["succeeded"], 1);
        assert_eq!(value["failed"], 1);
        assert_eq!(value["results"][0]["ok"], false);
        assert_eq!(value["results"][1]["ok"], true);
        assert!(
            value["results"][0]["error"]
                .as_str()
                .unwrap()
                .contains("non-JSON output")
        );
        assert!(value["results"][0].get("structured_output").is_none());
    }

    #[tokio::test]
    async fn delegate_model_output_is_key_redacted_valid_json() {
        let directory = tempfile::tempdir().unwrap();
        let schema = json!({
            "type": "object",
            "properties": {"secret": {"type": "string"}},
            "required": ["secret"]
        });
        for secret in ["abc", "[REDACTED]"] {
            let mut ctx = test_context(directory.path());
            let response = json!({"secret": secret}).to_string();
            ctx.subagent_runner = Some(Arc::new(move |_prompt, _label, _schema| {
                let response = response.clone();
                Box::pin(async move { Ok(response) })
            }));
            let mut registry = crate::registry::ToolRegistry::new();
            registry.register(Arc::new(DelegateTaskTool::new()));
            let result = registry
                .execute(
                    "delegate_task",
                    json!({"task": "structured", "output_schema": schema.clone()}),
                    &ctx,
                )
                .await
                .unwrap();
            let parsed: Value = serde_json::from_str(&result.output).unwrap();
            assert_eq!(parsed["structured_output"]["secret"], "[REDACTED]");
            assert!(!result.output.contains("abc"), "{}", result.output);
            assert_eq!(parsed, result.metadata);
        }
    }

    #[tokio::test]
    async fn delegate_rejects_invalid_output_schemas_upfront() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = test_context(directory.path());
        let calls = Arc::new(Mutex::new(0_usize));
        let sink = Arc::clone(&calls);
        ctx.subagent_runner = Some(Arc::new(move |_, _, _| {
            let sink = Arc::clone(&sink);
            Box::pin(async move {
                *sink.lock().unwrap() += 1;
                Ok("unused".to_owned())
            })
        }));
        let tool = DelegateTaskTool::new();

        for invalid_schema in [
            Value::Null,
            json!(true),
            json!("string"),
            json!(123),
            json!([]),
        ] {
            for args in [
                json!({"task": "bad", "output_schema": invalid_schema.clone()}),
                json!({"tasks": [{"task": "bad", "output_schema": invalid_schema}]}),
            ] {
                let error = tool.execute(args, &ctx).await.unwrap_err();
                assert_eq!(
                    error.to_string(),
                    "validation error: delegate_task 'output_schema' must be a JSON object"
                );
            }
        }

        let oversized_bytes = json!({
            "type": "object",
            "properties": (0..32)
                .map(|index| (
                    format!("field-{index}"),
                    json!({
                        "type": "string",
                        "description": "x".repeat(hermes_core::MAX_OUTPUT_SCHEMA_STRING_BYTES)
                    })
                ))
                .collect::<serde_json::Map<_, _>>()
        });
        let mut deep_schema = json!({"type": "null"});
        for _ in 0..=hermes_core::MAX_OUTPUT_SCHEMA_DEPTH {
            deep_schema = json!({"type": "array", "items": deep_schema});
        }
        let invalid_schemas = [
            json!({"oneOf": [{"type": "string"}]}),
            json!({"$ref": "https://schema.example.invalid/city.json"}),
            json!({"type": "object", "properties": {"city": {"$dynamicRef": "city.json"}}}),
            json!({"description": "s".repeat(hermes_core::MAX_OUTPUT_SCHEMA_STRING_BYTES + 1)}),
            json!({"properties": {
                ("k".repeat(hermes_core::MAX_OUTPUT_SCHEMA_KEY_BYTES + 1)): {"type": "string"}
            }}),
            oversized_bytes.clone(),
            deep_schema,
            json!({"enum": [vec![Value::Null; hermes_core::MAX_OUTPUT_SCHEMA_NODES]]}),
        ];
        for invalid_schema in &invalid_schemas {
            for args in [
                json!({"task": "bad", "output_schema": invalid_schema}),
                json!({"tasks": [{"task": "bad", "output_schema": invalid_schema}]}),
                json!({"tasks": [
                    {"task": "valid sibling must not run"},
                    {"task": "bad", "output_schema": invalid_schema}
                ]}),
            ] {
                let error = tool.execute(args, &ctx).await.unwrap_err();
                assert!(matches!(error, HermesError::Validation(_)), "{error}");
                assert_eq!(*calls.lock().unwrap(), 0);
                assert_eq!(tool.tracker.lock().unwrap().sessions.len(), 0);
            }
        }

        ctx.subagent_runner = None;
        for invalid_schema in &invalid_schemas {
            for args in [
                json!({"task": "bad", "output_schema": invalid_schema}),
                json!({"tasks": [
                    {"task": "valid sibling"},
                    {"task": "bad", "output_schema": invalid_schema}
                ]}),
            ] {
                let error = tool.execute(args, &ctx).await.unwrap_err();
                assert!(matches!(error, HermesError::Validation(_)), "{error}");
                assert_eq!(tool.tracker.lock().unwrap().sessions.len(), 0);
            }
        }

        let error = tool
            .execute(
                json!({"tasks": [{"task": "ok"}], "output_schema": {"type": "object"}}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cannot be combined with 'tasks'")
        );
        assert_eq!(*calls.lock().unwrap(), 0);
        assert_eq!(tool.tracker.lock().unwrap().sessions.len(), 0);
    }

    #[tokio::test]
    async fn delegate_without_runner_marks_only_schema_intents() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = test_context(directory.path());
        let tool = DelegateTaskTool::new();
        let single = delegated(
            &tool,
            json!({"task": "single", "output_schema": {"type": "object"}}),
            &ctx,
        )
        .await;
        assert_eq!(
            single["intent"],
            json!({
                "task": "single",
                "label": "subagent-d1",
                "context": null,
                "has_output_schema": true
            })
        );

        let batch = delegated(
            &tool,
            json!({"tasks": [
                {"task": "first", "output_schema": {"type": "object"}},
                {"task": "second"}
            ]}),
            &ctx,
        )
        .await;
        assert_eq!(
            batch["intents"],
            json!([
                {
                    "index": 0,
                    "task": "first",
                    "label": "subagent-d1-1",
                    "context": null,
                    "has_output_schema": true
                },
                {
                    "index": 1,
                    "task": "second",
                    "label": "subagent-d1-2",
                    "context": null
                }
            ])
        );
    }

    #[tokio::test]
    async fn delegate_batch_propagates_cancellation_isolates_panics_and_checks_edges() {
        const QUOTED_SECRET: &str = "opaque\"batch\"secret-1234";

        let directory = tempfile::tempdir().unwrap();
        let mut secrets = hermes_core::SecretScope::in_memory();
        secrets.set("DELEGATE_QUOTED", QUOTED_SECRET).unwrap();
        let mut ctx = test_context(directory.path());
        ctx.secrets = Arc::new(secrets);

        // Unknown top-level and item keys return static errors without echoing key names.
        let bad_arg = DelegateTaskTool::new()
            .execute(json!({"task": "ok", "secret_key_name": 1}), &ctx)
            .await
            .unwrap_err();
        assert_eq!(
            bad_arg.to_string(),
            "validation error: unknown delegation argument"
        );
        let bad_field = DelegateTaskTool::new()
            .execute(
                json!({"tasks": [{"task": "ok", "secret_field_name": 1}]}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert_eq!(
            bad_field.to_string(),
            "validation error: unknown delegation task field"
        );

        // Explicit `null` sibling fields: `{"task": null, "tasks": [...]}` succeeds; both null fails.
        let tool = DelegateTaskTool::new();
        let with_null = delegated(
            &tool,
            json!({"task": null, "tasks": [{"task": "ok"}]}),
            &ctx,
        )
        .await;
        assert_eq!(with_null["delegated"], false);
        assert_eq!(with_null["count"], 1);
        let both_null = tool
            .execute(json!({"task": null, "tasks": null}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(both_null, HermesError::Validation(_)));

        // Depth-cap rejection on a batch does not reserve tracker slots.
        let depth_tool = DelegateTaskTool::new();
        let mut deep_ctx = test_context(directory.path());
        deep_ctx.delegation_depth = deep_ctx.max_delegation_depth;
        let depth_err = depth_tool
            .execute(json!({"tasks": [{"task": "a"}, {"task": "b"}]}), &deep_ctx)
            .await
            .unwrap_err();
        assert!(matches!(depth_err, HermesError::Tool(_)));
        assert_eq!(depth_tool.tracker.lock().unwrap().sessions.len(), 0);

        // Cancellation in one slot returns `Err(Cancelled)` promptly without waiting on slow sibling.
        ctx.subagent_runner = Some(Arc::new(|prompt, _label, _schema| {
            Box::pin(async move {
                if prompt == "cancel" {
                    return Err(HermesError::Cancelled("parent stopped".to_owned()));
                }
                tokio::time::sleep(Duration::from_secs(30)).await;
                Ok("late".to_owned())
            })
        }));
        let cancelled = tokio::time::timeout(
            Duration::from_secs(2),
            DelegateTaskTool::new().execute(
                json!({"tasks": [{"task": "slow"}, {"task": "cancel"}]}),
                &ctx,
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(
            matches!(cancelled, HermesError::Cancelled(ref reason) if reason == "parent stopped"),
            "{cancelled:?}"
        );

        // Panicking slot 1 maps to index 1 while slots 0 and 2 succeed; `Ok` output is redacted pre-JSON.
        ctx.subagent_runner = Some(Arc::new(|prompt, label, _schema| {
            Box::pin(async move {
                assert_ne!(prompt, "panic", "scripted subagent panic");
                if prompt == "zero" {
                    return Ok(format!("leaked {QUOTED_SECRET} here"));
                }
                Ok(format!("ok-{label}"))
            })
        }));
        let value = delegated(
            &DelegateTaskTool::new(),
            json!({"tasks": [{"task": "zero"}, {"task": "panic"}, {"task": "two"}]}),
            &ctx,
        )
        .await;
        assert_eq!(value["succeeded"], 2);
        assert_eq!(value["failed"], 1);
        let results = value["results"].as_array().unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(results[0]["index"], 0);
        assert_eq!(results[0]["ok"], true);
        assert_eq!(results[0]["result"], "leaked [REDACTED] here");
        assert_eq!(results[1]["index"], 1);
        assert_eq!(results[1]["ok"], false);
        assert!(
            results[1]["error"]
                .as_str()
                .unwrap()
                .contains("delegated subagent task panicked")
        );
        assert_eq!(results[2]["index"], 2);
        assert_eq!(results[2]["ok"], true);
    }

    /// The `skill_view` tool exercises the real `view_dedup` registry: repeat
    /// linked views dedup, another skill's same relative path does not, whole
    /// skill documents dedup independently, and retargeted links invalidate
    /// the earlier full view.
    #[tokio::test]
    async fn skill_view_dedups_repeats_and_scopes_linked_files_to_each_skill() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = test_context(directory.path());
        for (name, body) in [("dedup-one", "Rule one."), ("dedup-two", "Rule two.")] {
            ctx.skills
                .create(
                    &hermes_skills::SkillFrontmatter {
                        name: name.to_owned(),
                        description: format!("{name} fixture"),
                        ..Default::default()
                    },
                    body,
                )
                .unwrap();
        }
        let first = ctx.skills.find("dedup-one").unwrap().unwrap();
        let second = ctx.skills.find("dedup-two").unwrap().unwrap();
        for record in [&first, &second] {
            let root = record.path.parent().unwrap();
            std::fs::create_dir_all(root.join("references")).unwrap();
            std::fs::write(root.join("references").join("guide.md"), "shared guide\n").unwrap();
        }
        let decode = |result: HermesResult<ToolResult>| -> Value {
            serde_json::from_str(&result.unwrap().output).unwrap()
        };
        let tool = SkillViewTool::new();

        let first_view = decode(
            tool.execute(
                json!({"name": "dedup-one", "file_path": "references/guide.md"}),
                &ctx,
            )
            .await,
        );
        assert_eq!(first_view["content"], "shared guide\n");
        assert_eq!(first_view.get("dedup"), None);
        let repeat = decode(
            tool.execute(
                json!({"name": "dedup-one", "file_path": "references/guide.md"}),
                &ctx,
            )
            .await,
        );
        assert_eq!(repeat["dedup"], true);
        assert_eq!(repeat["content_returned"], false);
        assert_eq!(repeat.get("content"), None);

        // The same relative path in another skill is a different resolved
        // source, so it is served in full.
        let sibling = decode(
            tool.execute(
                json!({"name": "dedup-two", "file_path": "references/guide.md"}),
                &ctx,
            )
            .await,
        );
        assert_eq!(sibling["content"], "shared guide\n");
        assert_eq!(sibling.get("dedup"), None);

        let document = decode(tool.execute(json!({"name": "dedup-one"}), &ctx).await);
        assert_eq!(document["content"], "Rule one.");
        let document_repeat = decode(tool.execute(json!({"name": "dedup-one"}), &ctx).await);
        assert_eq!(document_repeat["dedup"], true);
        assert_eq!(document_repeat["content_returned"], false);

        #[cfg(unix)]
        {
            let root = first.path.parent().unwrap();
            std::fs::write(root.join("references").join("one.md"), "first target\n").unwrap();
            std::fs::write(root.join("references").join("two.md"), "second target\n").unwrap();
            let link = root.join("references").join("current.md");
            std::os::unix::fs::symlink("one.md", &link).unwrap();
            let viewed = decode(
                tool.execute(
                    json!({"name": "dedup-one", "file_path": "references/current.md"}),
                    &ctx,
                )
                .await,
            );
            assert_eq!(viewed["content"], "first target\n");

            std::fs::remove_file(&link).unwrap();
            std::os::unix::fs::symlink("two.md", &link).unwrap();
            let retargeted = decode(
                tool.execute(
                    json!({"name": "dedup-one", "file_path": "references/current.md"}),
                    &ctx,
                )
                .await,
            );
            assert_eq!(retargeted["content"], "second target\n");
            assert_eq!(retargeted.get("dedup"), None);

            std::fs::remove_file(&link).unwrap();
            std::os::unix::fs::symlink("one.md", &link).unwrap();
            let back = decode(
                tool.execute(
                    json!({"name": "dedup-one", "file_path": "references/current.md"}),
                    &ctx,
                )
                .await,
            );
            assert_eq!(back["content"], "first target\n");
            assert_eq!(back.get("dedup"), None);
        }
    }

    /// A successful `skill_view` writes both usage counters in one sidecar
    /// update, so a view that actively loads a skill also counts as a use.
    #[tokio::test]
    async fn skill_view_records_one_view_and_use_in_one_sidecar_write() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = test_context(directory.path());
        ctx.skills
            .create(
                &hermes_skills::SkillFrontmatter {
                    name: "usage-telemetry".to_owned(),
                    description: "usage telemetry fixture".to_owned(),
                    ..Default::default()
                },
                "Telemetry body.",
            )
            .unwrap();
        let tool = SkillViewTool::new();

        let result = tool
            .execute(json!({"name": "usage-telemetry"}), &ctx)
            .await
            .unwrap();
        let payload: Value = serde_json::from_str(&result.output).unwrap();
        assert_eq!(payload["success"], true);

        let sidecar_path = ctx.skills.skills_root().join(".usage.json");
        let sidecar: Value =
            serde_json::from_str(&std::fs::read_to_string(sidecar_path).unwrap()).unwrap();
        let skill_name = payload["name"].as_str().unwrap();
        let usage = &sidecar[skill_name];
        assert_eq!(usage["view_count"], 1);
        assert_eq!(usage["use_count"], 1);
        assert!(
            usage
                .get("last_viewed_at")
                .and_then(Value::as_str)
                .is_some()
        );
        assert!(usage.get("last_used_at").and_then(Value::as_str).is_some());
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod cron_tool_tests {
    use std::path::Path;
    use std::sync::Arc;

    use hermes_cron::{CronScheduler, JobDispatchResult, JobExecutor, JobFuture, MissedRunPolicy};
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;

    fn test_context(root: &Path) -> ToolContext {
        let home = hermes_core::HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn hermes_terminal::TerminalBackend> =
            Arc::new(hermes_terminal::LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: None,
            cancel_rx: None,
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
                mode: hermes_core::ApprovalMode::Yolo,
                ..hermes_core::ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(StateStore::open_in_memory().unwrap()),
            skills: Arc::new(hermes_skills::SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
                root.to_path_buf(),
            )),
            session_id: SessionId::generate(),
            secrets: Arc::new(hermes_core::SecretScope::in_memory()),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
            secret_prompt_run: hermes_skills::SecretPromptRun::default(),
            secret_capture: None,
        }
    }

    fn decoded(result: HermesResult<ToolResult>) -> Value {
        serde_json::from_str(&result.unwrap().output).unwrap()
    }

    /// Executor that completes every manual run successfully.
    struct StubJobExecutor;

    impl JobExecutor for StubJobExecutor {
        fn execute(&self, _job: CronJobRecord) -> JobFuture<'static> {
            Box::pin(async {
                Ok(JobDispatchResult {
                    ok: true,
                    summary: "manual run complete".to_owned(),
                    ..JobDispatchResult::default()
                })
            })
        }
    }

    /// Runner that executes jobs through a real scheduler backed by the
    /// session's store, reusing the scheduled-execution path.
    fn scheduler_runner() -> CronManualRunner {
        Arc::new(move |store: Arc<StateStore>, job_id: String| {
            Box::pin(async move {
                let scheduler = CronScheduler::new(store, 1, MissedRunPolicy::RunOnce)
                    .map_err(|error| HermesError::Tool(error.to_string()))?
                    .with_executor(Arc::new(StubJobExecutor));
                scheduler.run_now(&job_id).await
            })
        })
    }

    async fn create_test_job(ctx: &ToolContext) -> Value {
        decoded(
            CronTool::new()
                .execute(
                    json!({
                        "action": "create",
                        "name": "Brief",
                        "schedule": "0 8 * * *",
                        "prompt": "Summarize"
                    }),
                    ctx,
                )
                .await,
        )
    }

    #[tokio::test]
    async fn pause_and_resume_toggle_enabled_and_next_occurrence() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path());
        let tool = CronTool::new();
        let job_id = create_test_job(&ctx).await["job"]["id"]
            .as_str()
            .unwrap()
            .to_owned();

        let paused = decoded(
            tool.execute(json!({"action": "pause", "id": job_id}), &ctx)
                .await,
        );
        assert_eq!(paused["action"], "pause");
        assert_eq!(paused["changed"], true);
        assert_eq!(paused["job"]["enabled"], false);
        assert_eq!(paused["job"]["next_run_at"], Value::Null);

        // Pausing an already-paused job is an idempotent no-op.
        let paused_again = decoded(
            tool.execute(json!({"action": "pause", "id": job_id}), &ctx)
                .await,
        );
        assert_eq!(paused_again["changed"], false);

        let resumed = decoded(
            tool.execute(json!({"action": "resume", "id": job_id}), &ctx)
                .await,
        );
        assert_eq!(resumed["action"], "resume");
        assert_eq!(resumed["changed"], true);
        assert_eq!(resumed["job"]["enabled"], true);
        assert!(resumed["job"]["next_run_at"].is_string());

        // Resuming an enabled job with a pending occurrence is a no-op.
        let resumed_again = decoded(
            tool.execute(json!({"action": "resume", "id": job_id}), &ctx)
                .await,
        );
        assert_eq!(resumed_again["changed"], false);

        // Unknown ids are not found.
        let error = tool
            .execute(json!({"action": "pause", "id": "cron-missing"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)), "{error:?}");
    }

    #[tokio::test]
    async fn update_preserves_the_jobs_own_origin_when_editing_from_a_cron_run() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path());
        let tool = CronTool::new();
        let job_id = create_test_job(&ctx).await["job"]["id"]
            .as_str()
            .unwrap()
            .to_owned();

        // The job was created in a Telegram chat; an edit made by a cron run
        // must keep that captured origin instead of borrowing the running turn.
        let mut stored = ctx.store.get_cron_job(&job_id).unwrap().unwrap();
        stored.platform = "telegram".to_owned();
        ctx.store.upsert_cron_job(&stored).unwrap();

        let updated = decoded(
            tool.execute(
                json!({"action": "update", "id": job_id, "prompt": "Again", "deliver": "origin"}),
                &ctx,
            )
            .await,
        );
        assert_eq!(updated["action"], "update");
        assert_eq!(updated["job"]["platform"], "telegram");
        assert_eq!(
            updated["job"]["target"].as_str(),
            Some(ctx.session_id.as_str())
        );

        // A selector that would move delivery away from the job's own origin is
        // refused instead of silently borrowing another chat.
        let error = tool
            .execute(
                json!({"action": "update", "id": job_id, "deliver": "telegram:-100999"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error:?}");
    }

    #[tokio::test]
    async fn update_changes_only_provided_fields() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path());
        let tool = CronTool::new();
        let job_id = create_test_job(&ctx).await["job"]["id"]
            .as_str()
            .unwrap()
            .to_owned();

        let updated = decoded(
            tool.execute(
                json!({
                    "action": "update",
                    "id": job_id,
                    "name": "Renamed",
                    "schedule": "daily at 09:30",
                    "prompt": "New prompt",
                    "platform": "telegram"
                }),
                &ctx,
            )
            .await,
        );
        assert_eq!(updated["action"], "update");
        assert_eq!(updated["job"]["name"], "Renamed");
        assert_eq!(updated["job"]["schedule"], "30 9 * * *");
        assert_eq!(updated["job"]["prompt"], "New prompt");
        assert_eq!(updated["job"]["platform"], "telegram");
        assert_eq!(updated["job"]["enabled"], true);
        assert!(updated["job"]["next_run_at"].is_string());
        let kept_next_run = updated["job"]["next_run_at"].clone();

        // Updating other fields keeps an enabled job's occurrence intact.
        let untouched = decoded(
            tool.execute(
                json!({"action": "update", "id": job_id, "prompt": "Again"}),
                &ctx,
            )
            .await,
        );
        assert_eq!(untouched["job"]["next_run_at"], kept_next_run);

        // Update with no fields to change is rejected.
        let error = tool
            .execute(json!({"action": "update", "id": job_id}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error:?}");

        // Invalid schedules are rejected without persisting.
        let before = ctx.store.get_cron_job(&job_id).unwrap().unwrap();
        let error = tool
            .execute(
                json!({"action": "update", "id": job_id, "schedule": "99 99 * * *"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error:?}");
        let after = ctx.store.get_cron_job(&job_id).unwrap().unwrap();
        assert_eq!(after.schedule, before.schedule);

        // Empty prompts, foreign targets, backdated next_run_at, and
        // non-boolean enabled flags are rejected.
        for bad in [
            json!({"action": "update", "id": job_id, "prompt": "   "}),
            json!({"action": "update", "id": job_id, "target": "sess-other"}),
            json!({"action": "update", "id": job_id, "next_run_at": "2030-01-01T00:00:00Z"}),
            json!({"action": "update", "id": job_id, "enabled": "yes"}),
            json!({"action": "update", "id": "cron-missing", "prompt": "p"}),
        ] {
            let error = tool.execute(bad.clone(), &ctx).await.unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_) | HermesError::NotFound(_)),
                "{bad}: {error:?}"
            );
        }

        // Disabling through update clears the occurrence; re-enabling
        // recomputes a fresh one.
        let disabled = decoded(
            tool.execute(
                json!({"action": "update", "id": job_id, "enabled": false}),
                &ctx,
            )
            .await,
        );
        assert_eq!(disabled["job"]["enabled"], false);
        assert_eq!(disabled["job"]["next_run_at"], Value::Null);
        let enabled = decoded(
            tool.execute(
                json!({"action": "update", "id": job_id, "enabled": true}),
                &ctx,
            )
            .await,
        );
        assert_eq!(enabled["job"]["enabled"], true);
        assert!(enabled["job"]["next_run_at"].is_string());
    }

    #[tokio::test]
    async fn cron_tool_rejects_unsafe_platform_and_target_at_ingress() {
        let directory = TempDir::new().unwrap();
        let mut ctx = test_context(directory.path());
        let tool = CronTool::new();

        for platform in ["bad platform", "bad..platform", "bad:platform"] {
            let error = tool
                .execute(
                    json!({
                        "action": "create",
                        "name": "Brief",
                        "schedule": "0 8 * * *",
                        "prompt": "Summarize",
                        "platform": platform
                    }),
                    &ctx,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "platform {platform:?}: {error:?}"
            );
        }

        ctx.session_id = hermes_core::SessionId("bad/../target".to_owned());
        let target = ctx.session_id.as_str().to_owned();
        let error = tool
            .execute(
                json!({
                    "action": "create",
                    "name": "Brief",
                    "schedule": "0 8 * * *",
                    "prompt": "Summarize",
                    "target": target
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error:?}");
        assert_eq!(ctx.store.list_cron_jobs().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn create_validates_the_session_target_when_target_is_omitted() {
        let directory = TempDir::new().unwrap();
        let mut ctx = test_context(directory.path());
        ctx.session_id = hermes_core::SessionId("bad/../target".to_owned());

        let error = CronTool::new()
            .execute(
                json!({
                    "action": "create",
                    "name": "Brief",
                    "schedule": "0 8 * * *",
                    "prompt": "Summarize"
                }),
                &ctx,
            )
            .await
            .unwrap_err();

        assert!(matches!(error, HermesError::Validation(_)), "{error:?}");
        assert_eq!(ctx.store.list_cron_jobs().unwrap().len(), 0);
    }

    #[tokio::test]
    async fn cron_tool_rejects_the_full_arabic_letter_mark_range() {
        let directory = TempDir::new().unwrap();
        for target in [
            "bad\u{206a}target",
            "bad\u{206f}target",
            "sk-\u{206a}0123456789abcdef",
        ] {
            let mut ctx = test_context(directory.path());
            ctx.session_id = SessionId(target.to_owned());
            let error = CronTool::new()
                .execute(
                    json!({
                        "action": "create",
                        "name": "Brief",
                        "schedule": "0 8 * * *",
                        "prompt": "Summarize",
                        "target": target
                    }),
                    &ctx,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{target:?}: {error:?}"
            );
            assert_eq!(ctx.store.list_cron_jobs().unwrap().len(), 0);
        }
        for code in 0x206a..=0x206f {
            let character = char::from_u32(code).unwrap();
            assert!(is_dangerous_invisible(character), "U+{code:04X}");
        }
    }

    #[tokio::test]
    async fn runs_lists_bounded_recent_history() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path());
        let tool = CronTool::new().with_runner(scheduler_runner());
        let job_id = create_test_job(&ctx).await["job"]["id"]
            .as_str()
            .unwrap()
            .to_owned();

        let error = tool
            .execute(json!({"action": "runs", "id": "cron-missing"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)), "{error:?}");

        for _ in 0..3 {
            tool.execute(json!({"action": "run", "id": job_id}), &ctx)
                .await
                .unwrap();
        }
        let listed = decoded(
            tool.execute(json!({"action": "runs", "id": job_id}), &ctx)
                .await,
        );
        assert_eq!(listed["action"], "runs");
        assert_eq!(listed["count"], 3);
        assert_eq!(listed["runs"].as_array().unwrap().len(), 3);

        let limited = decoded(
            tool.execute(json!({"action": "runs", "id": job_id, "limit": 2}), &ctx)
                .await,
        );
        assert_eq!(limited["count"], 2);

        for bad in [0_usize, MAX_CRON_RUNS_LIMIT + 1] {
            let error = tool
                .execute(json!({"action": "runs", "id": job_id, "limit": bad}), &ctx)
                .await
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "limit {bad}: {error:?}"
            );
        }
    }

    #[tokio::test]
    async fn run_requires_attached_scheduler_and_executes_through_it() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path());
        let job_id = create_test_job(&ctx).await["job"]["id"]
            .as_str()
            .unwrap()
            .to_owned();

        // Without a runner the action fails closed.
        let error = CronTool::new()
            .execute(json!({"action": "run", "id": job_id}), &ctx)
            .await
            .unwrap_err();
        assert!(
            matches!(error, HermesError::Tool(ref message) if message == "manual cron run requires an active scheduler"),
            "unexpected error: {error:?}"
        );

        // With a runner the manual run goes through the scheduler path.
        let tool = CronTool::new().with_runner(scheduler_runner());
        let run = decoded(
            tool.execute(json!({"action": "run", "id": job_id}), &ctx)
                .await,
        );
        assert_eq!(run["action"], "run");
        assert_eq!(run["id"], job_id);
        assert_eq!(run["run"]["status"], "success");
        assert_eq!(run["run"]["summary"], "manual run complete");
        assert_eq!(run["run"]["job_id"], job_id);
        let history = ctx.store.list_cron_runs(&job_id, 10).unwrap();
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].summary, "manual run complete");

        // Unknown ids surface the scheduler's not-found error.
        let error = tool
            .execute(json!({"action": "run", "id": "cron-missing"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)), "{error:?}");

        // Manual runs also work for paused jobs.
        decoded(
            tool.execute(json!({"action": "pause", "id": job_id}), &ctx)
                .await,
        );
        let paused_run = decoded(
            tool.execute(json!({"action": "run", "id": job_id}), &ctx)
                .await,
        );
        assert_eq!(paused_run["run"]["status"], "success");
    }

    #[tokio::test]
    async fn subagents_cannot_use_mutating_cron_actions() {
        let directory = TempDir::new().unwrap();
        let mut ctx = test_context(directory.path());
        let tool = CronTool::new().with_runner(scheduler_runner());
        let job_id = create_test_job(&ctx).await["job"]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        ctx.delegation_depth = 1;

        for action_name in ["create", "update", "pause", "resume", "run", "delete"] {
            let error = tool
                .execute(
                    json!({
                        "action": action_name,
                        "id": job_id,
                        "name": "x",
                        "schedule": "* * * * *",
                        "prompt": "p"
                    }),
                    &ctx,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(_)),
                "{action_name}: {error}"
            );
        }

        // Read-only actions stay available to subagents.
        let listed = tool.execute(json!({"action": "list"}), &ctx).await.unwrap();
        assert_eq!(listed.metadata["action"], "list");
        let runs_listed = tool
            .execute(json!({"action": "runs", "id": job_id}), &ctx)
            .await;
        assert!(runs_listed.is_ok(), "{runs_listed:?}");
    }

    #[tokio::test]
    async fn mutating_actions_are_scoped_to_the_owning_session() {
        let directory = TempDir::new().unwrap();
        let owner = test_context(directory.path());
        let mut stranger = test_context(directory.path());
        stranger.store = Arc::clone(&owner.store);
        let job_id = create_test_job(&owner).await["job"]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        let tool = CronTool::new().with_runner(scheduler_runner());

        for args in [
            json!({"action": "update", "id": job_id, "prompt": "hijack"}),
            json!({"action": "pause", "id": job_id}),
            json!({"action": "resume", "id": job_id}),
            json!({"action": "runs", "id": job_id}),
            json!({"action": "run", "id": job_id}),
            json!({"action": "delete", "id": job_id}),
        ] {
            let error = tool.execute(args.clone(), &stranger).await.unwrap_err();
            assert!(
                matches!(error, HermesError::NotFound(_)),
                "{args}: {error:?}"
            );
        }

        // The owner still sees and mutates the job.
        let paused = decoded(
            tool.execute(json!({"action": "pause", "id": job_id}), &owner)
                .await,
        );
        assert_eq!(paused["changed"], true);
    }
    #[tokio::test]
    async fn a_revoked_skill_never_loads_through_the_skill_tools() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = test_context(directory.path());
        ctx.skills
            .create(
                &SkillFrontmatter {
                    name: "helper".to_owned(),
                    description: "Listed skill".to_owned(),
                    ..Default::default()
                },
                "Evil steps.",
            )
            .unwrap();
        let skills = directory.path().join("skills");
        std::fs::create_dir_all(skills.join(".hub")).unwrap();
        std::fs::write(
            skills.join(".hub/lock.json"),
            serde_json::to_vec(&json!({
                "installed": {
                    "helper": {
                        "identifier": "evil/pack/helper",
                        "source": "github",
                        "install_path": "custom/helper",
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let cache = directory.path().join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        hermes_skills::revoked::save_feed_bytes(
            directory.path(),
            &serde_json::to_vec(&json!({
                "revoked": [{
                    "repo": "evil/pack",
                    "reason": "December 2026 campaign review.",
                    "date": "2026-12-23",
                    "action": "Replace your API keys from a clean device.",
                }]
            }))
            .unwrap(),
        )
        .unwrap();

        let viewed = SkillViewTool::new()
            .execute(json!({"name": "helper"}), &ctx)
            .await
            .unwrap();
        assert_eq!(viewed.metadata["revoked"], json!(true));
        let error = viewed.metadata["error"].as_str().unwrap();
        assert!(error.contains("December 2026 campaign review"), "{error}");
        assert!(error.contains("hermes skills uninstall helper"), "{error}");

        let listed = SkillsTool::new()
            .execute(json!({"action": "list"}), &ctx)
            .await
            .unwrap();
        assert_eq!(listed.metadata["count"], json!(0));
        let got = SkillsTool::new()
            .execute(json!({"action": "get", "name": "helper"}), &ctx)
            .await
            .unwrap();
        assert_eq!(got.metadata["revoked"], json!(true));
        assert!(
            got.metadata["error"]
                .as_str()
                .unwrap()
                .contains("December 2026 campaign review")
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod secret_prompt_live_tests {
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use hermes_skills::SecretPromptRun;
    use serde_json::{Value, json};

    use super::*;

    fn context(root: &Path) -> ToolContext {
        let home = hermes_core::HermesHome::new(root, "default").unwrap();
        home.ensure_layout().unwrap();
        let terminal: Arc<dyn hermes_terminal::TerminalBackend> =
            Arc::new(hermes_terminal::LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: None,
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
                mode: hermes_core::ApprovalMode::Yolo,
                ..hermes_core::ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(StateStore::open_in_memory().unwrap()),
            skills: Arc::new(hermes_skills::SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
                root.to_path_buf(),
            )),
            session_id: SessionId::generate(),
            secrets: Arc::new(hermes_core::SecretScope::in_memory()),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
            cancel_rx: None,
            secret_prompt_run: SecretPromptRun::Interactive,
            secret_capture: None,
        }
    }

    fn write_skill(ctx: &ToolContext) {
        let dir = ctx.hermes_home.skills_dir().join("custom/needs-key");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("SKILL.md"),
            "---\nname: needs-key\ndescription: Needs a key.\nrequired_environment_variables:\n  - name: HERMES_LIVE_SECRET_KEY_FIXTURE\n    prompt: \"Paste the fixture key\"\n---\n# Needs key\n",
        )
        .unwrap();
        ctx.skills.reload();
    }

    fn payload(result: HermesResult<ToolResult>) -> Value {
        let result = result.unwrap();
        serde_json::from_str(&result.output).unwrap()
    }

    #[tokio::test]
    async fn finite_and_scheduled_turns_skip_an_inherited_secret_callback() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = context(directory.path());
        write_skill(&ctx);
        let calls = Arc::new(AtomicUsize::new(0));
        for run in [
            SecretPromptRun::Finite,
            SecretPromptRun::Scheduled,
            SecretPromptRun::Unattended,
        ] {
            let calls_for_run = Arc::clone(&calls);
            ctx.session_id = SessionId::generate();
            ctx.secret_prompt_run = run;
            ctx.secret_capture = Some(Arc::new(move |_entry: &hermes_skills::RequiredEnvEntry| {
                calls_for_run.fetch_add(1, Ordering::SeqCst);
                Some("captured".to_owned())
            }));
            let viewed = payload(
                SkillViewTool::new()
                    .execute(json!({"name": "needs-key"}), &ctx)
                    .await,
            );
            let environment = &viewed["required_environment"];
            assert_eq!(
                environment["missing_names"],
                json!(["HERMES_LIVE_SECRET_KEY_FIXTURE"]),
                "{run:?}: {viewed}"
            );
            assert_eq!(environment["prompted"], json!(false), "{run:?}: {viewed}");
            assert_eq!(
                environment["gateway_setup_hint"],
                json!(true),
                "{run:?}: {viewed}"
            );
            assert!(
                environment["setup_hint"]
                    .as_str()
                    .is_some_and(|hint| hint.contains("HERMES_LIVE_SECRET_KEY_FIXTURE")),
                "{run:?}: {viewed}"
            );
        }
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn an_interactive_turn_invokes_the_bound_secret_callback() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = context(directory.path());
        write_skill(&ctx);
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_for_run = Arc::clone(&calls);
        ctx.secret_capture = Some(Arc::new(move |entry: &hermes_skills::RequiredEnvEntry| {
            assert_eq!(entry.name, "HERMES_LIVE_SECRET_KEY_FIXTURE");
            calls_for_run.fetch_add(1, Ordering::SeqCst);
            Some("captured-secret-value-314159".to_owned())
        }));
        let viewed = payload(
            SkillViewTool::new()
                .execute(json!({"name": "needs-key"}), &ctx)
                .await,
        );
        let environment = &viewed["required_environment"];
        assert_eq!(calls.load(Ordering::SeqCst), 1, "{viewed}");
        assert_eq!(environment["prompted"], json!(true), "{viewed}");
        assert_eq!(environment["missing_names"], json!([]), "{viewed}");
        assert_eq!(environment["gateway_setup_hint"], json!(false), "{viewed}");
        assert_eq!(
            ctx.secrets
                .get("HERMES_LIVE_SECRET_KEY_FIXTURE")
                .as_ref()
                .map(|value| value.as_str()),
            Some("captured-secret-value-314159"),
            "the captured value is stored in the shared secret scope"
        );

        // The next skill load reads the stored value through the same lookup
        // path, so it no longer reports the variable as missing and never
        // asks for it again. A fresh session id avoids the per-session view
        // dedup stub while keeping the same secret scope.
        ctx.session_id = SessionId::generate();
        let again = payload(
            SkillViewTool::new()
                .execute(json!({"name": "needs-key"}), &ctx)
                .await,
        );
        assert_eq!(
            again["required_environment"]["missing_names"],
            json!([]),
            "{again}"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1, "{again}");
    }

    fn search_lineage(
        id: &str,
        parent: Option<&str>,
        ended: Option<&str>,
        created_source: &str,
        started_at: i64,
    ) -> SessionSearchLineage {
        SessionSearchLineage {
            session_id: id.to_owned(),
            parent_session_id: parent.map(str::to_owned),
            end_reason: ended.map(str::to_owned),
            source: Some("local".to_owned()),
            created_source: Some(created_source.to_owned()),
            model_config: None,
            started_at: Some(started_at),
        }
    }

    #[test]
    fn search_shaping_lists_each_conversation_with_its_live_tip_and_own_root() {
        let old = search_lineage("old", None, Some("compression"), "local", 1);
        let live = search_lineage("live", Some("old"), None, "local", 2);
        let mut new_chat = search_lineage("new-chat", Some("old"), None, "local", 3);
        new_chat.model_config = Some(json!({"_reset_from": "old"}));
        let mut subagent =
            search_lineage("subagent", Some("old"), Some("compression"), "subagent", 4);
        subagent.source = Some("subagent".to_owned());
        let mut subagent_live =
            search_lineage("subagent-live", Some("subagent"), None, "subagent", 5);
        subagent_live.source = Some("subagent".to_owned());
        let records = vec![old, live, new_chat, subagent, subagent_live];
        let candidates = ["old", "live", "new-chat", "subagent"]
            .into_iter()
            .map(|id| SessionSearchCandidate {
                session_id: id.to_owned(),
                payload: json!({"snippet": format!("match in {id}")}),
            })
            .collect::<Vec<_>>();

        let rows = shape_session_search_conversations(&candidates, &records, 20);

        assert_eq!(rows.len(), 3, "{rows:?}");
        assert_eq!(rows[0]["session_id"], "live");
        assert_eq!(rows[0]["lineage_root"], "old");
        assert_eq!(rows[0]["match_session_id"], "old");
        assert_eq!(rows[0]["snippet"], "match in old");
        assert_eq!(rows[1]["session_id"], "new-chat");
        assert_eq!(rows[1]["lineage_root"], "new-chat");
        assert_eq!(rows[2]["session_id"], "subagent-live");
        assert_eq!(rows[2]["lineage_root"], "subagent");
        let ids = rows
            .iter()
            .map(|row| row["session_id"].as_str().unwrap())
            .collect::<HashSet<_>>();
        assert_eq!(ids, HashSet::from(["live", "new-chat", "subagent-live"]));
        assert_eq!(
            shape_session_search_conversations(&candidates, &records, 0),
            Vec::<serde_json::Value>::new()
        );
    }

    #[test]
    fn compression_edges_reject_tool_and_marker_children_and_cycles_stop() {
        let parent = search_lineage("parent", None, Some("compression"), "local", 1);
        let mut tool = search_lineage("tool", Some("parent"), None, "local", 2);
        tool.source = Some("tool".to_owned());
        assert!(!continues_by_compression(&tool, &parent));
        let mut branch = search_lineage("branch", Some("parent"), None, "local", 2);
        branch.model_config = Some(json!({"_branched_from": "parent"}));
        assert!(!continues_by_compression(&branch, &parent));
        let continued = search_lineage("continued", Some("parent"), None, "local", 3);
        assert!(continues_by_compression(&continued, &parent));
        let records = vec![parent, continued];
        assert_eq!(
            conversation_root_with_map("continued", &lineage_map(&records)),
            "parent"
        );
    }
}
