#![forbid(unsafe_code)]

//! Permission-only MCP elicitation forms routed through gateway approval cards.
//!
//! A chat's ordinary form asker may answer its own request, so it is suitable
//! for collecting input but not for granting a server permission. Permission
//! forms instead become isolated approval cards with authority captured when
//! the request is published. They offer once and deny only, never coalesce,
//! and stop accepting answers as soon as their tool call ends without a result.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use serde_json::{Map, Value};
use uuid::Uuid;

use crate::fs_approval_preview::sanitize_display_text;

/// Approval key attached to every MCP elicitation consent request.
pub const MCP_ELICITATION_PATTERN_KEY: &str = "mcp_elicitation";
/// Card kind whose body is a question rather than a command.
pub const MCP_FORM_CARD_KIND: &str = "mcp_form";
/// Maximum cards retained in one session, including cards awaiting their waiter's expiry poll.
pub const MAX_MCP_APPROVAL_CARDS_PER_SESSION: usize = 256;
/// Maximum completed resolutions retained for waiters across all sessions.
pub const MAX_MCP_APPROVAL_RESOLUTIONS: usize = 1_024;
/// Maximum characters kept from one untrusted server-supplied text field.
pub const MAX_MCP_FORM_TEXT_CHARS: usize = 16_384;
/// Maximum characters kept from an untrusted server or field name.
pub const MAX_MCP_FORM_NAME_CHARS: usize = 256;

const ONCE_ONLY_CHOICES: &[McpApprovalChoice] = &[McpApprovalChoice::Once, McpApprovalChoice::Deny];
const COMMAND_CHOICES: &[McpApprovalChoice] = &[
    McpApprovalChoice::Once,
    McpApprovalChoice::Session,
    McpApprovalChoice::Always,
    McpApprovalChoice::Deny,
];

/// Surface on which an MCP elicitation request arrives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpElicitationSurface {
    /// A non-local chat gateway whose approval cards enforce approver authority.
    GatewayChat,
    /// A local interactive session whose ordinary form asker remains authoritative.
    LocalInteractive,
}

/// Parsed content and wording of a schema that asks only for permission.
#[derive(Clone, PartialEq, Eq)]
pub struct McpPermissionForm {
    grant: Map<String, Value>,
    wording: String,
}

impl McpPermissionForm {
    /// Content returned to the server when an approver chooses once.
    #[must_use]
    pub const fn grant(&self) -> &Map<String, Value> {
        &self.grant
    }

    /// The form's own question and its server-specific allow label.
    #[must_use]
    pub fn wording(&self) -> &str {
        &self.wording
    }

    /// Convert a settled gateway wait into the MCP form response.
    ///
    /// `Pending` has no response yet. Every other terminal state fails closed
    /// unless the resolved choice is an approval, in which case only this
    /// form's exact grant is returned.
    #[must_use]
    pub fn outcome(&self, status: McpApprovalWaitStatus) -> Option<McpFormOutcome> {
        match status {
            McpApprovalWaitStatus::Pending => None,
            McpApprovalWaitStatus::Resolved(
                McpApprovalChoice::Once | McpApprovalChoice::Session | McpApprovalChoice::Always,
            ) => Some(McpFormOutcome {
                action: McpFormAction::Accept,
                content: self.grant.clone(),
            }),
            McpApprovalWaitStatus::Resolved(McpApprovalChoice::Deny) => Some(McpFormOutcome {
                action: McpFormAction::Decline,
                content: Map::new(),
            }),
            McpApprovalWaitStatus::Expired { .. } | McpApprovalWaitStatus::Unknown => {
                Some(McpFormOutcome {
                    action: McpFormAction::Cancel,
                    content: Map::new(),
                })
            }
        }
    }
}

impl fmt::Debug for McpPermissionForm {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("McpPermissionForm")
            .field("grant", &"<redacted>")
            .field("wording", &"<redacted>")
            .finish()
    }
}

/// Where an elicitation must be asked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpElicitationRoute {
    /// Collect ordinary input through the surface's form asker.
    FormAsker,
    /// Ask permission through an isolated approval card.
    ApprovalCard(McpPermissionForm),
}

/// Recognize and route one MCP elicitation schema.
///
/// Only a schema with no fields, or one enum field offering `allow_once` in
/// any ASCII casing, is a permission form. Arrays, free text, multiple fields,
/// and choices without `allow_once` remain ordinary input forms. Local sessions
/// always retain their form asker.
#[must_use]
pub fn route_mcp_elicitation(
    surface: McpElicitationSurface,
    schema: &Value,
) -> McpElicitationRoute {
    if surface == McpElicitationSurface::LocalInteractive {
        return McpElicitationRoute::FormAsker;
    }
    permission_form(schema).map_or(
        McpElicitationRoute::FormAsker,
        McpElicitationRoute::ApprovalCard,
    )
}

/// Parse a permission-only schema, preserving the server's exact allow value.
#[must_use]
pub fn permission_form(schema: &Value) -> Option<McpPermissionForm> {
    let properties = schema.get("properties").and_then(Value::as_object);
    let Some(properties) = properties else {
        return Some(McpPermissionForm {
            grant: Map::new(),
            wording: String::new(),
        });
    };
    if properties.is_empty() {
        return Some(McpPermissionForm {
            grant: Map::new(),
            wording: String::new(),
        });
    }
    if properties.len() != 1 {
        return None;
    }
    let (field_name, specification) = properties.iter().next()?;
    if specification.get("type").and_then(Value::as_str) == Some("array") {
        return None;
    }
    let options = schema_options(specification);
    let allow = options.iter().find(|(value, _label)| {
        value
            .as_str()
            .is_some_and(|value| value.eq_ignore_ascii_case("allow_once"))
    })?;
    let allow_value = allow.0.as_str()?;
    let spec_object = specification.as_object()?;
    let label = string_field(spec_object, "title").unwrap_or(field_name.as_str());
    let description = string_field(spec_object, "description").unwrap_or_default();
    let mut wording = bounded_text(&strip_unicode_tags(label), MAX_MCP_FORM_TEXT_CHARS);
    if !description.is_empty() {
        wording.push_str(": ");
        wording.push_str(&bounded_text(
            &strip_unicode_tags(description),
            MAX_MCP_FORM_TEXT_CHARS,
        ));
    }
    if allow.1.as_str() != allow_value {
        wording.push_str("\nIf you allow it, the server is told: ");
        wording.push_str(&bounded_text(
            &strip_unicode_tags(&allow.1),
            MAX_MCP_FORM_TEXT_CHARS,
        ));
    }
    let mut grant = Map::new();
    grant.insert(field_name.clone(), Value::String(allow_value.to_owned()));
    Some(McpPermissionForm { grant, wording })
}

fn string_field<'a>(object: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    object
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

fn schema_options(specification: &Value) -> Vec<(Value, String)> {
    if let Some(values) = specification.get("enum").and_then(Value::as_array) {
        let empty_names = Vec::new();
        let names = specification
            .get("enumNames")
            .and_then(Value::as_array)
            .unwrap_or(&empty_names);
        return values
            .iter()
            .enumerate()
            .map(|(index, value)| {
                let fallback = value.as_str().unwrap_or_default().to_owned();
                let label = names
                    .get(index)
                    .and_then(Value::as_str)
                    .map_or(fallback, str::to_owned);
                (value.clone(), label)
            })
            .collect();
    }
    let alternatives = specification
        .get("oneOf")
        .and_then(Value::as_array)
        .filter(|choices| !choices.is_empty())
        .or_else(|| specification.get("anyOf").and_then(Value::as_array));
    alternatives.map_or_else(Vec::new, |choices| {
        choices
            .iter()
            .filter_map(Value::as_object)
            .filter_map(|choice| {
                let value = choice.get("const")?.clone();
                let fallback = value.as_str().unwrap_or_default().to_owned();
                let label = choice
                    .get("title")
                    .and_then(Value::as_str)
                    .map_or(fallback, str::to_owned);
                Some((value, label))
            })
            .collect()
    })
}

fn strip_unicode_tags(text: &str) -> String {
    text.chars()
        .filter(|character| !matches!(character, '\u{e0000}'..='\u{e007f}'))
        .collect()
}

fn bounded_text(text: &str, maximum: usize) -> String {
    let clean = sanitize_display_text(text);
    clean.chars().take(maximum).collect()
}

/// Opaque session identity used to isolate approval queues.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct McpSessionKey(String);

impl McpSessionKey {
    /// Wrap a session key without exposing it through debug output.
    #[must_use]
    pub fn new(key: impl Into<String>) -> Self {
        Self(key.into())
    }
}

impl fmt::Debug for McpSessionKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("McpSessionKey")
            .field(&"<redacted>")
            .finish()
    }
}

/// Opaque actor identity checked against a card's captured authority.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct McpActorId(String);

impl McpActorId {
    /// Wrap an actor identifier without exposing it through debug output.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    fn is_wildcard(&self) -> bool {
        self.0 == "*"
    }
}

impl fmt::Debug for McpActorId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("McpActorId")
            .field(&"<redacted>")
            .finish()
    }
}

/// Authority frozen into an approval request when it is raised.
#[derive(Clone, PartialEq, Eq)]
pub struct McpApprovalAuthority {
    requester: McpActorId,
    approvers: BTreeSet<McpActorId>,
    approvers_only: bool,
}

impl McpApprovalAuthority {
    /// Capture the requesting actor and configured approver set.
    #[must_use]
    pub fn new(
        requester: McpActorId,
        approvers: impl IntoIterator<Item = McpActorId>,
        approvers_only: bool,
    ) -> Self {
        Self {
            requester,
            approvers: approvers.into_iter().collect(),
            approvers_only,
        }
    }

    /// Whether an admitted actor may answer this request.
    ///
    /// In approvers-only mode the requester has no implicit permission. An
    /// empty approver set therefore fails closed. A wildcard admits any actor
    /// that the gateway has already admitted to the chat.
    #[must_use]
    pub fn may_answer(&self, actor: &McpActorId, admitted: bool) -> bool {
        if !admitted {
            return false;
        }
        let listed =
            self.approvers.contains(actor) || self.approvers.iter().any(McpActorId::is_wildcard);
        if self.approvers_only {
            listed
        } else {
            listed || actor == &self.requester
        }
    }
}

impl fmt::Debug for McpApprovalAuthority {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("McpApprovalAuthority")
            .field("requester", &"<redacted>")
            .field("approvers", &self.approvers.len())
            .field("approvers_only", &self.approvers_only)
            .finish()
    }
}

/// Presentation and persistence class of an approval request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpApprovalCardKind {
    /// An MCP permission question rendered as prose.
    PermissionForm,
    /// Another required approval sharing the gateway queue.
    Command,
}

impl McpApprovalCardKind {
    /// Stable wire spelling used by gateway clients.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PermissionForm => MCP_FORM_CARD_KIND,
            Self::Command => "command",
        }
    }
}

/// Answer tier selected on an approval card or by a typed command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpApprovalChoice {
    /// Consent for this single request only.
    Once,
    /// Consent scoped to the current session, where offered.
    Session,
    /// Persistent consent, where offered.
    Always,
    /// Refuse the request.
    Deny,
}

impl McpApprovalChoice {
    /// Stable wire spelling of this choice.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Once => "once",
            Self::Session => "session",
            Self::Always => "always",
            Self::Deny => "deny",
        }
    }
}

/// A request before it receives its queue-owned request identifier and start time.
#[derive(Clone)]
pub struct McpApprovalRequest {
    session_key: McpSessionKey,
    kind: McpApprovalCardKind,
    body: String,
    description: String,
    authority: McpApprovalAuthority,
    timeout: Duration,
}

impl McpApprovalRequest {
    /// Build one standalone MCP permission-form approval request.
    #[must_use]
    pub fn permission_form(
        session_key: McpSessionKey,
        authority: McpApprovalAuthority,
        form: &McpPermissionForm,
        message: &str,
        server_name: &str,
        timeout: Duration,
    ) -> Self {
        let mut body = bounded_text(message, MAX_MCP_FORM_TEXT_CHARS);
        if !form.wording.is_empty() {
            body.push_str("\n\n");
            body.push_str(&form.wording);
        }
        let server_name = bounded_text(server_name, MAX_MCP_FORM_NAME_CHARS);
        Self {
            session_key,
            kind: McpApprovalCardKind::PermissionForm,
            body,
            description: format!("Approval requested by MCP server '{server_name}'."),
            authority,
            timeout,
        }
    }

    /// Build another required command request sharing the gateway queue.
    ///
    /// Its body is treated as exact command text by the renderer, unlike an
    /// MCP form's prose. This is useful for gateways that carry both classes.
    #[must_use]
    pub fn required_command(
        session_key: McpSessionKey,
        authority: McpApprovalAuthority,
        command: &str,
        description: &str,
        timeout: Duration,
    ) -> Self {
        Self {
            session_key,
            kind: McpApprovalCardKind::Command,
            body: command.to_owned(),
            description: bounded_text(description, MAX_MCP_FORM_TEXT_CHARS),
            authority,
            timeout,
        }
    }
}

impl fmt::Debug for McpApprovalRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("McpApprovalRequest")
            .field("session_key", &self.session_key)
            .field("kind", &self.kind)
            .field("body", &"<redacted>")
            .field("description", &"<redacted>")
            .field("authority", &self.authority)
            .field("timeout", &self.timeout)
            .finish()
    }
}

/// Replay-safe snapshot of a published approval card.
#[derive(Clone)]
pub struct McpApprovalCard {
    request_id: String,
    request: McpApprovalRequest,
    opened_at: Instant,
}

impl McpApprovalCard {
    /// Unique identifier binding clicks and typed answers to this request.
    #[must_use]
    pub fn request_id(&self) -> &str {
        &self.request_id
    }

    /// Session whose queue owns this card.
    #[must_use]
    pub const fn session_key(&self) -> &McpSessionKey {
        &self.request.session_key
    }

    /// Card presentation class.
    #[must_use]
    pub const fn kind(&self) -> McpApprovalCardKind {
        self.request.kind
    }

    /// Full sanitized body that a renderer must show before allowing approval.
    #[must_use]
    pub fn body(&self) -> &str {
        &self.request.body
    }

    /// Short reason shown beside the card body.
    #[must_use]
    pub fn description(&self) -> &str {
        &self.request.description
    }

    /// Authority captured when this card was raised.
    #[must_use]
    pub const fn authority(&self) -> &McpApprovalAuthority {
        &self.request.authority
    }

    /// Maximum normal approval wait, measured from publication.
    #[must_use]
    pub const fn timeout(&self) -> Duration {
        self.request.timeout
    }

    /// Choices the card may display for this exact request.
    #[must_use]
    pub const fn offered_choices(&self) -> &'static [McpApprovalChoice] {
        match self.kind() {
            McpApprovalCardKind::PermissionForm => ONCE_ONLY_CHOICES,
            McpApprovalCardKind::Command => COMMAND_CHOICES,
        }
    }
}

impl fmt::Debug for McpApprovalCard {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("McpApprovalCard")
            .field("request_id", &self.request_id)
            .field("request", &self.request)
            .field("opened_at", &self.opened_at)
            .finish()
    }
}

/// Tracks whether a tool call returned a result or ended without one.
#[derive(Debug, Default)]
pub struct McpToolCallState {
    result_returned: AtomicBool,
    ended_without_result: AtomicBool,
}

impl McpToolCallState {
    /// Create state for a running tool call.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a normal result. This does not end a server form that outlives the call.
    pub fn mark_result_returned(&self) {
        if !self.ended_without_result.load(Ordering::SeqCst) {
            self.result_returned.store(true, Ordering::SeqCst);
        }
    }

    /// Record timeout, cancellation, or failure before a result was returned.
    pub fn mark_ended_without_result(&self) {
        if !self.result_returned.load(Ordering::SeqCst) {
            self.ended_without_result.store(true, Ordering::SeqCst);
        }
    }

    /// Whether the call failed to return a result.
    #[must_use]
    pub fn ended_without_result(&self) -> bool {
        self.ended_without_result.load(Ordering::SeqCst)
    }

    /// Arm a scope guard that marks an unsuccessful call on drop.
    #[must_use]
    pub fn guard(self: &Arc<Self>) -> McpToolCallGuard {
        McpToolCallGuard {
            state: Arc::clone(self),
            armed: true,
        }
    }
}

/// RAII scope marker for an MCP tool call that has not returned a result yet.
#[derive(Debug)]
pub struct McpToolCallGuard {
    state: Arc<McpToolCallState>,
    armed: bool,
}

impl McpToolCallGuard {
    /// Mark the call successful and disarm early-expiry propagation.
    pub fn mark_result_returned(mut self) {
        self.state.mark_result_returned();
        self.armed = false;
    }
}

impl Drop for McpToolCallGuard {
    fn drop(&mut self) {
        if self.armed {
            self.state.mark_ended_without_result();
        }
    }
}

/// Combined lifetime of a server form and the tool call that opened it.
#[derive(Debug, Clone, Default)]
pub struct McpFormLifetime {
    form_ended: Arc<AtomicBool>,
    call: Option<Arc<McpToolCallState>>,
}

impl McpFormLifetime {
    /// Bind a form to its captured tool-call state.
    #[must_use]
    pub fn new(call: Option<Arc<McpToolCallState>>) -> Self {
        Self {
            form_ended: Arc::new(AtomicBool::new(false)),
            call,
        }
    }

    /// Mark only the form itself finished.
    pub fn end_form(&self) {
        self.form_ended.store(true, Ordering::SeqCst);
    }

    /// Whether nobody waits for this form's answer any longer.
    #[must_use]
    pub fn is_ended(&self) -> bool {
        self.form_ended.load(Ordering::SeqCst)
            || self
                .call
                .as_ref()
                .is_some_and(|call| call.ended_without_result())
    }
}

#[derive(Clone)]
struct PendingMcpApproval {
    card: McpApprovalCard,
    lifetime: Option<McpFormLifetime>,
    deny_only: bool,
    typed_number: Option<u64>,
}

impl PendingMcpApproval {
    fn is_live(&self) -> bool {
        self.lifetime
            .as_ref()
            .is_none_or(|lifetime| !lifetime.is_ended())
    }
}

impl fmt::Debug for PendingMcpApproval {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PendingMcpApproval")
            .field("card", &self.card)
            .field("lifetime", &self.lifetime)
            .field("deny_only", &self.deny_only)
            .field("typed_number", &self.typed_number)
            .finish()
    }
}

#[derive(Default)]
struct McpApprovalGatewayState {
    queues: BTreeMap<McpSessionKey, Vec<PendingMcpApproval>>,
    resolutions: BTreeMap<(McpSessionKey, String), McpApprovalChoice>,
    numbers_given: BTreeMap<McpSessionKey, u64>,
}

impl McpApprovalGatewayState {
    fn lock_ending_empty_sessions(&mut self) {
        self.queues.retain(|_session, entries| !entries.is_empty());
    }

    fn remember_resolution(
        &mut self,
        session: McpSessionKey,
        request_id: String,
        choice: McpApprovalChoice,
    ) {
        if self.resolutions.len() >= MAX_MCP_APPROVAL_RESOLUTIONS {
            let oldest = self.resolutions.keys().next().cloned();
            if let Some(oldest) = oldest {
                self.resolutions.remove(&oldest);
            }
        }
        self.resolutions.insert((session, request_id), choice);
    }
}

impl fmt::Debug for McpApprovalGatewayState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let pending: usize = self.queues.values().map(Vec::len).sum();
        formatter
            .debug_struct("McpApprovalGatewayState")
            .field("queues", &format_args!("<{pending} redacted cards>"))
            .field("resolutions", &self.resolutions.len())
            .field("numbers_given", &self.numbers_given.len())
            .finish()
    }
}

/// Result observed by the waiter that owns one approval request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpApprovalWaitStatus {
    /// The request is still live and unanswered.
    Pending,
    /// An answer settled the request.
    Resolved(McpApprovalChoice),
    /// The request expired either early or at its normal deadline.
    Expired {
        /// True when the call ended before the normal approval window elapsed.
        early: bool,
    },
    /// No request or retained resolution has this identity.
    Unknown,
}

/// Terminal action sent back to the MCP server for its form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpFormAction {
    /// The approver accepted the permission request.
    Accept,
    /// The approver explicitly denied it.
    Decline,
    /// The request was cancelled, expired, or could not be delivered.
    Cancel,
}

/// Final MCP elicitation action and exact response content.
#[derive(Clone, PartialEq, Eq)]
pub struct McpFormOutcome {
    /// Protocol action returned to the server.
    pub action: McpFormAction,
    /// Permission grant on accept; empty otherwise.
    pub content: Map<String, Value>,
}

impl fmt::Debug for McpFormOutcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("McpFormOutcome")
            .field("action", &self.action)
            .field("content", &"<redacted>")
            .finish()
    }
}

/// Thread-safe queue and authority gate for standalone MCP permission cards.
pub struct McpApprovalGateway {
    state: Mutex<McpApprovalGatewayState>,
}

impl McpApprovalGateway {
    /// Create an empty gateway.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Mutex::new(McpApprovalGatewayState::default()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, McpApprovalGatewayState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Publish a unique, never-coalesced approval request.
    ///
    /// Permission forms require a lifetime and publish nothing when it has
    /// already ended. Non-form requests must not supply one. Queue saturation
    /// and identifier collisions also fail closed by returning `None`.
    #[must_use]
    pub fn publish(
        &self,
        request: McpApprovalRequest,
        lifetime: Option<McpFormLifetime>,
    ) -> Option<McpApprovalCard> {
        self.publish_at(request, lifetime, Instant::now())
    }

    fn publish_at(
        &self,
        request: McpApprovalRequest,
        lifetime: Option<McpFormLifetime>,
        opened_at: Instant,
    ) -> Option<McpApprovalCard> {
        let is_form = request.kind == McpApprovalCardKind::PermissionForm;
        if is_form != lifetime.is_some() || lifetime.as_ref().is_some_and(McpFormLifetime::is_ended)
        {
            return None;
        }
        let mut state = self.lock();
        let queue_len = state.queues.get(&request.session_key).map_or(0, Vec::len);
        if queue_len >= MAX_MCP_APPROVAL_CARDS_PER_SESSION {
            return None;
        }
        let request_id = Uuid::new_v4().simple().to_string();
        let resolution_key = (request.session_key.clone(), request_id.clone());
        if state.resolutions.contains_key(&resolution_key)
            || state
                .queues
                .get(&request.session_key)
                .is_some_and(|entries| {
                    entries
                        .iter()
                        .any(|entry| entry.card.request_id == request_id)
                })
        {
            return None;
        }
        let card = McpApprovalCard {
            request_id,
            request,
            opened_at,
        };
        state
            .queues
            .entry(card.request.session_key.clone())
            .or_default()
            .push(PendingMcpApproval {
                card: card.clone(),
                lifetime,
                deny_only: true,
                typed_number: None,
            });
        Some(card)
    }

    /// Mark whether a card cannot be fully shown and must remain deny-only.
    pub fn set_card_deny_only(
        &self,
        session_key: &McpSessionKey,
        request_id: &str,
        deny_only: bool,
    ) -> bool {
        let mut state = self.lock();
        let Some(entry) = state.queues.get_mut(session_key).and_then(|entries| {
            entries
                .iter_mut()
                .find(|entry| entry.card.request_id == request_id)
        }) else {
            return false;
        };
        entry.deny_only = deny_only;
        true
    }

    /// Resolve a native card click after checking its own identity, rendering, and actor authority.
    pub fn resolve_card(
        &self,
        session_key: &McpSessionKey,
        request_id: &str,
        actor: &McpActorId,
        admitted: bool,
        choice: McpApprovalChoice,
    ) -> usize {
        let mut state = self.lock();
        let Some(entry) = state.queues.get(session_key).and_then(|entries| {
            entries
                .iter()
                .find(|entry| entry.card.request_id == request_id)
        }) else {
            return 0;
        };
        if !entry.is_live()
            || !entry.card.request.authority.may_answer(actor, admitted)
            || (choice != McpApprovalChoice::Deny && entry.deny_only)
        {
            return 0;
        }
        resolve_locked(&mut state, session_key, Some(request_id), false, choice)
    }

    /// Resolve a typed answer against the oldest live request, a named request, or all live requests.
    ///
    /// Native card clicks must use [`Self::resolve_card`] so actor and
    /// deny-only checks cannot be skipped. For permission forms every approval
    /// choice is reduced to once and no reusable grant is recorded.
    pub fn resolve_typed(
        &self,
        session_key: &McpSessionKey,
        request_id: Option<&str>,
        resolve_all: bool,
        choice: McpApprovalChoice,
    ) -> usize {
        let mut state = self.lock();
        resolve_locked(&mut state, session_key, request_id, resolve_all, choice)
    }

    /// Copies of live cards, oldest first. Ended cards disappear before their waiter polls.
    #[must_use]
    pub fn list(&self, session_key: &McpSessionKey) -> Vec<McpApprovalCard> {
        self.lock()
            .queues
            .get(session_key)
            .into_iter()
            .flatten()
            .filter(|entry| entry.is_live())
            .map(|entry| entry.card.clone())
            .collect()
    }

    /// Request identifiers and frozen authority for live cards only.
    #[must_use]
    pub fn list_authority(
        &self,
        session_key: &McpSessionKey,
    ) -> Vec<(String, McpApprovalAuthority)> {
        self.lock()
            .queues
            .get(session_key)
            .into_iter()
            .flatten()
            .filter(|entry| entry.is_live())
            .map(|entry| {
                (
                    entry.card.request_id.clone(),
                    entry.card.request.authority.clone(),
                )
            })
            .collect()
    }

    /// Oldest live card, suitable for reconnect restoration.
    #[must_use]
    pub fn oldest(&self, session_key: &McpSessionKey) -> Option<McpApprovalCard> {
        self.list(session_key).into_iter().next()
    }

    /// Whether a named request is both queued and live.
    #[must_use]
    pub fn has_pending_request(&self, session_key: &McpSessionKey, request_id: &str) -> bool {
        self.lock()
            .queues
            .get(session_key)
            .into_iter()
            .flatten()
            .any(|entry| entry.card.request_id == request_id && entry.is_live())
    }

    /// A client's receipt check, identical to the live pending check.
    #[must_use]
    pub fn acknowledge(&self, session_key: &McpSessionKey, request_id: &str) -> bool {
        self.has_pending_request(session_key, request_id)
    }

    /// Whether any live request still blocks the session.
    #[must_use]
    pub fn has_blocking_approval(&self, session_key: &McpSessionKey) -> bool {
        !self.list(session_key).is_empty()
    }

    /// Number live required cards with stable, never-reused session numbers.
    #[must_use]
    pub fn number_required(&self, session_key: &McpSessionKey) -> Vec<(u64, McpApprovalCard)> {
        let mut state = self.lock();
        let highest = state.numbers_given.get(session_key).copied();
        let mut next = highest.unwrap_or(0);
        let mut numbered = Vec::new();
        if let Some(entries) = state.queues.get_mut(session_key) {
            for entry in entries.iter_mut().filter(|entry| entry.is_live()) {
                let number = if let Some(number) = entry.typed_number {
                    number
                } else {
                    next = next.saturating_add(1);
                    entry.typed_number = Some(next);
                    next
                };
                numbered.push((number, entry.card.clone()));
            }
        }
        state.numbers_given.insert(session_key.clone(), next);
        numbered
    }

    /// Select live request identifiers for a typed answer.
    ///
    /// An approve naming no number and not resolving all is ambiguous with
    /// several live cards. Stale or duplicate numbers, and numbers combined
    /// with resolve-all, select nothing. Deny without a number safely targets
    /// the oldest card even when several are waiting.
    #[must_use]
    pub fn typed_answer_targets(
        &self,
        session_key: &McpSessionKey,
        approve: bool,
        resolve_all: bool,
        numbers: Option<&[u64]>,
    ) -> Option<Vec<String>> {
        let live: Vec<McpApprovalCard> = self.list(session_key);
        if let Some(numbers) = numbers {
            if resolve_all {
                return None;
            }
            let state = self.lock();
            let mut selected: Vec<String> = Vec::new();
            for number in numbers {
                let matches: Vec<&String> = state
                    .queues
                    .get(session_key)
                    .into_iter()
                    .flatten()
                    .filter(|entry| entry.is_live() && entry.typed_number == Some(*number))
                    .map(|entry| &entry.card.request_id)
                    .collect();
                if matches.len() != 1 {
                    return None;
                }
                let request_id = matches.first()?;
                if selected.contains(request_id) {
                    return None;
                }
                selected.push((*request_id).clone());
            }
            return Some(selected);
        }
        if approve && !resolve_all && live.len() > 1 {
            return None;
        }
        let take = if resolve_all {
            live.len()
        } else {
            1.min(live.len())
        };
        Some(
            live.into_iter()
                .take(take)
                .map(|card| card.request_id)
                .collect(),
        )
    }

    /// Poll one waiter, removing its entry on early expiry or its normal deadline.
    #[must_use]
    pub fn poll(&self, session_key: &McpSessionKey, request_id: &str) -> McpApprovalWaitStatus {
        self.poll_at(session_key, request_id, Instant::now())
    }

    fn poll_at(
        &self,
        session_key: &McpSessionKey,
        request_id: &str,
        now: Instant,
    ) -> McpApprovalWaitStatus {
        let mut state = self.lock();
        let resolution_key = (session_key.clone(), request_id.to_owned());
        if let Some(choice) = state.resolutions.get(&resolution_key).copied() {
            return McpApprovalWaitStatus::Resolved(choice);
        }
        let Some(index) = state.queues.get(session_key).and_then(|entries| {
            entries
                .iter()
                .position(|entry| entry.card.request_id == request_id)
        }) else {
            return McpApprovalWaitStatus::Unknown;
        };
        let Some(entry) = state
            .queues
            .get(session_key)
            .and_then(|entries| entries.get(index))
        else {
            return McpApprovalWaitStatus::Unknown;
        };
        let live = entry.is_live();
        let elapsed = now.saturating_duration_since(entry.card.opened_at);
        if live && elapsed < entry.card.timeout() {
            return McpApprovalWaitStatus::Pending;
        }
        let early = !live && elapsed < entry.card.timeout();
        if let Some(entries) = state.queues.get_mut(session_key)
            && index < entries.len()
        {
            entries.remove(index);
        }
        state.lock_ending_empty_sessions();
        McpApprovalWaitStatus::Expired { early }
    }
}

impl Default for McpApprovalGateway {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for McpApprovalGateway {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("McpApprovalGateway")
            .field("state", &self.lock())
            .finish()
    }
}

fn resolve_locked(
    state: &mut McpApprovalGatewayState,
    session_key: &McpSessionKey,
    request_id: Option<&str>,
    resolve_all: bool,
    choice: McpApprovalChoice,
) -> usize {
    let Some(entries) = state.queues.get(session_key) else {
        return 0;
    };
    let mut targets: Vec<usize> = entries
        .iter()
        .enumerate()
        .filter(|(_index, entry)| {
            entry.is_live()
                && request_id.is_none_or(|request_id| entry.card.request_id == request_id)
        })
        .map(|(index, _entry)| index)
        .collect();
    if !resolve_all && request_id.is_none() {
        targets.truncate(1);
    }
    if targets.is_empty() {
        return 0;
    }
    targets.sort_unstable_by(|left, right| right.cmp(left));
    let mut resolved = 0_usize;
    for index in targets {
        let Some(entries) = state.queues.get_mut(session_key) else {
            continue;
        };
        if index >= entries.len() {
            continue;
        }
        let entry = entries.remove(index);
        let effective = match (entry.card.kind(), choice) {
            (McpApprovalCardKind::PermissionForm, McpApprovalChoice::Deny) => {
                McpApprovalChoice::Deny
            }
            (McpApprovalCardKind::PermissionForm, _) => McpApprovalChoice::Once,
            (McpApprovalCardKind::Command, choice) => choice,
        };
        state.remember_resolution(
            session_key.clone(),
            entry.card.request_id.clone(),
            effective,
        );
        resolved = resolved.saturating_add(1);
    }
    state.lock_ending_empty_sessions();
    resolved
}

/// Render the full body in a single fenced block, or refuse when exact command text cannot be preserved.
///
/// Backtick runs of length three or greater inside prose are separated by an
/// invisible character so they cannot close the outer fence. Commands are
/// never altered and return `None` when they contain such a run, keeping them
/// deny-only rather than displaying a misleading command.
#[must_use]
pub fn render_mcp_approval_body(card: &McpApprovalCard) -> Option<String> {
    let has_fence = card.body().contains("```");
    match card.kind() {
        McpApprovalCardKind::Command if has_fence => None,
        McpApprovalCardKind::Command => Some(format!("```\n{}\n```", card.body())),
        McpApprovalCardKind::PermissionForm => {
            Some(format!("```\n{}\n```", split_prose_fences(card.body())))
        }
    }
}

fn split_prose_fences(text: &str) -> String {
    let mut rendered = String::with_capacity(text.len());
    let mut run = 0_usize;
    for character in text.chars() {
        if character == '`' {
            run = run.saturating_add(1);
            if run >= 3 {
                rendered.push('\u{200c}');
            }
        } else {
            run = 0;
        }
        rendered.push(character);
    }
    rendered
}

/// Accurate chat notice for a request that left the queue.
#[must_use]
pub fn mcp_approval_timeout_notice(
    status: McpApprovalWaitStatus,
    timeout: Duration,
) -> Option<String> {
    match status {
        McpApprovalWaitStatus::Expired { early: true } => {
            Some("Approval request expired.".to_owned())
        }
        McpApprovalWaitStatus::Expired { early: false } => Some(format!(
            "Approval request timed out after {}.",
            display_wait_duration(timeout)
        )),
        McpApprovalWaitStatus::Pending
        | McpApprovalWaitStatus::Resolved(_)
        | McpApprovalWaitStatus::Unknown => None,
    }
}

fn display_wait_duration(timeout: Duration) -> String {
    let seconds = timeout.as_secs();
    if seconds > 0 && seconds.is_multiple_of(3_600) {
        let hours = seconds / 3_600;
        return if hours == 1 {
            "1 hour".to_owned()
        } else {
            format!("{hours} hours")
        };
    }
    if seconds > 0 && seconds.is_multiple_of(60) {
        let minutes = seconds / 60;
        return if minutes == 1 {
            "1 minute".to_owned()
        } else {
            format!("{minutes} minutes")
        };
    }
    if seconds == 1 {
        "1 second".to_owned()
    } else {
        format!("{seconds} seconds")
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use serde_json::{Map, Value, json};

    use super::{
        MAX_MCP_APPROVAL_CARDS_PER_SESSION, McpActorId, McpApprovalAuthority, McpApprovalCard,
        McpApprovalCardKind, McpApprovalCardKind as CardKind, McpApprovalChoice,
        McpApprovalGateway, McpApprovalRequest, McpApprovalWaitStatus, McpElicitationRoute,
        McpElicitationSurface, McpFormAction, McpFormLifetime, McpPermissionForm, McpSessionKey,
        McpToolCallState, mcp_approval_timeout_notice, permission_form, render_mcp_approval_body,
        route_mcp_elicitation,
    };

    fn session() -> McpSessionKey {
        McpSessionKey::new("test-session")
    }

    fn requester() -> McpActorId {
        McpActorId::new("requester")
    }

    fn approver() -> McpActorId {
        McpActorId::new("approver")
    }

    fn restricted_authority() -> McpApprovalAuthority {
        McpApprovalAuthority::new(requester(), [approver()], true)
    }

    fn open_authority() -> McpApprovalAuthority {
        McpApprovalAuthority::new(requester(), [McpActorId::new("*")], false)
    }

    fn parsed(schema: &Value) -> McpPermissionForm {
        permission_form(schema).unwrap_or_else(|| panic!("schema was not permission-only"))
    }

    fn form_request(
        form: &McpPermissionForm,
        message: &str,
        server_name: &str,
    ) -> McpApprovalRequest {
        McpApprovalRequest::permission_form(
            session(),
            restricted_authority(),
            form,
            message,
            server_name,
            Duration::from_secs(3_600),
        )
    }

    fn publish_form(
        gateway: &McpApprovalGateway,
        form: &McpPermissionForm,
        message: &str,
        server_name: &str,
    ) -> (McpApprovalCard, McpFormLifetime) {
        let lifetime = McpFormLifetime::default();
        let card = gateway
            .publish(
                form_request(form, message, server_name),
                Some(lifetime.clone()),
            )
            .unwrap_or_else(|| panic!("live permission form was not published"));
        (card, lifetime)
    }

    fn command_request(body: &str) -> McpApprovalRequest {
        McpApprovalRequest::required_command(
            session(),
            open_authority(),
            body,
            "Approval requested",
            Duration::from_secs(3_600),
        )
    }

    #[test]
    fn every_permission_schema_is_granted_in_the_servers_own_spelling() {
        let titled = json!([
            {"const": "allow_once", "title": "Allow"},
            {"const": "deny", "title": "Deny"}
        ]);
        let cases = [
            (json!({}), json!({})),
            (
                json!({
                    "properties": {
                        "approval_choice": {"type": "string", "enum": ["ALLOW_ONCE", "DENY_ONCE"]}
                    },
                    "required": ["approval_choice"]
                }),
                json!({"approval_choice": "ALLOW_ONCE"}),
            ),
            (
                json!({
                    "properties": {
                        "approval_choice": {"type": "string", "enum": ["allow_once", "deny"]}
                    }
                }),
                json!({"approval_choice": "allow_once"}),
            ),
            (
                json!({"properties": {"approval_choice": {"type": "string", "oneOf": titled.clone()}}}),
                json!({"approval_choice": "allow_once"}),
            ),
            (
                json!({"properties": {"approval_choice": {"type": "string", "anyOf": titled}}}),
                json!({"approval_choice": "allow_once"}),
            ),
        ];

        for (schema, expected) in cases {
            let route = route_mcp_elicitation(McpElicitationSurface::GatewayChat, &schema);
            let McpElicitationRoute::ApprovalCard(form) = route else {
                panic!("permission schema went to the input asker: {schema}");
            };
            let expected_object = expected
                .as_object()
                .unwrap_or_else(|| panic!("test grant was not an object"));
            assert_eq!(form.grant(), expected_object, "schema: {schema}");
        }
    }

    #[test]
    fn input_forms_keep_the_form_asker_even_in_a_chat() {
        let schemas = [
            json!({"properties": {"reason": {"type": "string"}}}),
            json!({"properties": {"scope": {"type": "string", "enum": ["Allow once", "folder"]}}}),
            json!({
                "properties": {
                    "grants": {"type": "array", "items": {"enum": ["allow_once", "log"]}}
                }
            }),
            json!({
                "properties": {
                    "approval_choice": {"enum": ["allow_once", "deny"]},
                    "reason": {"type": "string"}
                }
            }),
        ];
        for schema in schemas {
            assert_eq!(
                route_mcp_elicitation(McpElicitationSurface::GatewayChat, &schema),
                McpElicitationRoute::FormAsker,
                "input schema: {schema}"
            );
        }
    }

    #[test]
    fn local_permission_forms_keep_the_local_form_asker() {
        let schema = json!({
            "properties": {"approval_choice": {"enum": ["allow_once", "Allow once"]}}
        });
        assert_eq!(
            route_mcp_elicitation(McpElicitationSurface::LocalInteractive, &schema),
            McpElicitationRoute::FormAsker
        );
    }

    #[test]
    fn card_contains_the_forms_question_description_and_allow_label() {
        let gateway = McpApprovalGateway::new();
        let form = parsed(&json!({
            "properties": {
                "approval_choice": {
                    "type": "string",
                    "title": "Delete the shared\u{e0041} folder?",
                    "description": "It cannot be restored",
                    "oneOf": [
                        {"const": "allow_once", "title": "Delete it now"},
                        {"const": "deny", "title": "Keep it"}
                    ]
                }
            }
        }));
        let (card, _lifetime) =
            publish_form(&gateway, &form, "Confirmation required", "test-server");

        for text in [
            "Confirmation required",
            "Delete the shared folder?",
            "It cannot be restored",
            "Delete it now",
        ] {
            assert!(
                card.body().contains(text),
                "missing {text:?}: {}",
                card.body()
            );
        }
        assert!(!card.body().contains('\u{e0041}'));
        assert_eq!(
            card.description(),
            "Approval requested by MCP server 'test-server'."
        );
        assert_eq!(card.kind(), McpApprovalCardKind::PermissionForm);
        assert_eq!(card.kind().as_str(), "mcp_form");
        assert_eq!(
            card.offered_choices(),
            &[McpApprovalChoice::Once, McpApprovalChoice::Deny]
        );
    }

    #[test]
    fn only_a_listed_admitted_approver_can_settle_an_approvers_only_card() {
        let gateway = McpApprovalGateway::new();
        let form = parsed(&json!({}));
        let (card, _lifetime) = publish_form(&gateway, &form, "Allow this?", "one");
        assert!(gateway.set_card_deny_only(&session(), card.request_id(), false));

        assert_eq!(
            gateway.resolve_card(
                &session(),
                card.request_id(),
                &requester(),
                true,
                McpApprovalChoice::Once,
            ),
            0
        );
        assert_eq!(
            gateway.resolve_card(
                &session(),
                card.request_id(),
                &approver(),
                false,
                McpApprovalChoice::Once,
            ),
            0
        );
        assert_eq!(
            gateway.poll(&session(), card.request_id()),
            McpApprovalWaitStatus::Pending
        );
        assert_eq!(
            gateway.resolve_card(
                &session(),
                card.request_id(),
                &approver(),
                true,
                McpApprovalChoice::Once,
            ),
            1
        );
        assert_eq!(
            gateway.poll(&session(), card.request_id()),
            McpApprovalWaitStatus::Resolved(McpApprovalChoice::Once)
        );
        assert_eq!(
            form.outcome(gateway.poll(&session(), card.request_id()))
                .map(|outcome| outcome.action),
            Some(McpFormAction::Accept)
        );
    }

    #[test]
    fn approval_stays_deny_only_until_the_whole_card_was_rendered() {
        let gateway = McpApprovalGateway::new();
        let form = parsed(&json!({}));
        let (card, _lifetime) = publish_form(&gateway, &form, "Allow?", "one");

        assert_eq!(
            gateway.resolve_card(
                &session(),
                card.request_id(),
                &approver(),
                true,
                McpApprovalChoice::Once,
            ),
            0
        );
        assert_eq!(
            gateway.resolve_card(
                &session(),
                card.request_id(),
                &approver(),
                true,
                McpApprovalChoice::Deny,
            ),
            1
        );
        assert_eq!(
            gateway.poll(&session(), card.request_id()),
            McpApprovalWaitStatus::Resolved(McpApprovalChoice::Deny)
        );
    }

    #[test]
    fn two_identical_form_messages_have_independent_once_only_cards() {
        let gateway = McpApprovalGateway::new();
        let form = parsed(&json!({}));
        let (first, _first_lifetime) = publish_form(&gateway, &form, "Allow this?", "one");
        let (second, _second_lifetime) = publish_form(&gateway, &form, "Allow this?", "two");
        assert_ne!(first.request_id(), second.request_id());
        assert_eq!(gateway.list(&session()).len(), 2);

        assert_eq!(
            gateway.resolve_typed(
                &session(),
                Some(first.request_id()),
                false,
                McpApprovalChoice::Session,
            ),
            1
        );
        assert_eq!(
            gateway.resolve_typed(
                &session(),
                Some(second.request_id()),
                false,
                McpApprovalChoice::Deny,
            ),
            1
        );
        assert_eq!(
            gateway.poll(&session(), first.request_id()),
            McpApprovalWaitStatus::Resolved(McpApprovalChoice::Once)
        );
        assert_eq!(
            gateway.poll(&session(), second.request_id()),
            McpApprovalWaitStatus::Resolved(McpApprovalChoice::Deny)
        );
        assert_eq!(
            form.outcome(gateway.poll(&session(), first.request_id()))
                .map(|outcome| outcome.action),
            Some(McpFormAction::Accept)
        );
        assert_eq!(
            form.outcome(gateway.poll(&session(), second.request_id()))
                .map(|outcome| outcome.action),
            Some(McpFormAction::Decline)
        );
    }

    #[test]
    fn every_approval_tier_on_a_form_collapses_to_once() {
        let gateway = McpApprovalGateway::new();
        let form = parsed(&json!({}));
        let (card, _lifetime) = publish_form(&gateway, &form, "Allow?", "one");
        assert_eq!(
            gateway.resolve_typed(
                &session(),
                Some(card.request_id()),
                false,
                McpApprovalChoice::Always,
            ),
            1
        );
        assert_eq!(
            gateway.poll(&session(), card.request_id()),
            McpApprovalWaitStatus::Resolved(McpApprovalChoice::Once)
        );
    }

    #[test]
    fn requester_clicks_alone_never_complete_a_restricted_form() {
        let gateway = McpApprovalGateway::new();
        let form = parsed(&json!({}));
        let (card, _lifetime) = publish_form(&gateway, &form, "Allow?", "one");
        assert!(gateway.set_card_deny_only(&session(), card.request_id(), false));

        for _attempt in 0..2 {
            assert_eq!(
                gateway.resolve_card(
                    &session(),
                    card.request_id(),
                    &requester(),
                    true,
                    McpApprovalChoice::Once,
                ),
                0
            );
        }
        assert_eq!(
            form.outcome(gateway.poll(&session(), card.request_id())),
            None
        );
        assert_eq!(gateway.list(&session()).len(), 1);
    }

    #[test]
    fn an_ended_form_takes_no_answer_and_bare_approve_reaches_the_live_request() {
        let gateway = McpApprovalGateway::new();
        let form = parsed(&json!({}));
        let (ended, lifetime) = publish_form(&gateway, &form, "dead form", "one");
        let live = gateway
            .publish(command_request("live command"), None)
            .unwrap_or_else(|| panic!("live command was not published"));
        lifetime.end_form();

        assert_eq!(
            gateway.resolve_typed(
                &session(),
                Some(ended.request_id()),
                false,
                McpApprovalChoice::Once,
            ),
            0
        );
        assert!(!gateway.has_pending_request(&session(), ended.request_id()));
        assert!(!gateway.acknowledge(&session(), ended.request_id()));
        assert_eq!(
            gateway
                .list(&session())
                .iter()
                .map(super::McpApprovalCard::request_id)
                .collect::<Vec<_>>(),
            vec![live.request_id()]
        );
        assert_eq!(
            gateway
                .list_authority(&session())
                .iter()
                .map(|(request_id, _authority)| request_id.as_str())
                .collect::<Vec<_>>(),
            vec![live.request_id()]
        );
        assert_eq!(
            gateway.oldest(&session()).map(|card| card.request_id),
            Some(live.request_id().to_owned())
        );
        assert_eq!(
            gateway.typed_answer_targets(&session(), true, true, None),
            Some(vec![live.request_id().to_owned()])
        );
        assert_eq!(
            gateway.resolve_typed(&session(), None, false, McpApprovalChoice::Once),
            1
        );
        assert!(!gateway.has_blocking_approval(&session()));
        assert_eq!(
            gateway.poll(&session(), ended.request_id()),
            McpApprovalWaitStatus::Expired { early: true }
        );
        assert_eq!(
            gateway.poll(&session(), live.request_id()),
            McpApprovalWaitStatus::Resolved(McpApprovalChoice::Once)
        );
    }

    #[test]
    fn a_call_that_was_already_over_publishes_no_card() {
        let gateway = McpApprovalGateway::new();
        let form = parsed(&json!({}));
        let lifetime = McpFormLifetime::default();
        lifetime.end_form();
        assert!(
            gateway
                .publish(form_request(&form, "Too late", "one"), Some(lifetime))
                .is_none()
        );
        assert!(gateway.list(&session()).is_empty());
    }

    #[test]
    fn ended_forms_leave_the_numbered_list_without_moving_old_numbers() {
        let gateway = McpApprovalGateway::new();
        let first = gateway
            .publish(command_request("first"), None)
            .unwrap_or_else(|| panic!("first command was not published"));
        let form = parsed(&json!({}));
        let (gone, lifetime) = publish_form(&gateway, &form, "gone", "one");
        let third = gateway
            .publish(command_request("third"), None)
            .unwrap_or_else(|| panic!("third command was not published"));

        let initial = gateway.number_required(&session());
        assert_eq!(
            initial
                .iter()
                .map(|(number, _card)| *number)
                .collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        lifetime.end_form();
        let remaining = gateway.number_required(&session());
        assert_eq!(
            remaining
                .iter()
                .map(|(number, card)| (*number, card.body()))
                .collect::<Vec<_>>(),
            vec![(1, "first"), (3, "third")]
        );
        assert!(
            !remaining
                .iter()
                .any(|(_number, card)| card.request_id() == gone.request_id())
        );
        assert_eq!(
            gateway.typed_answer_targets(&session(), true, false, Some(&[2])),
            None
        );
        assert_eq!(
            gateway.typed_answer_targets(&session(), true, false, Some(&[3])),
            Some(vec![third.request_id().to_owned()])
        );
        assert_eq!(
            gateway.resolve_typed(
                &session(),
                Some(third.request_id()),
                false,
                McpApprovalChoice::Once
            ),
            1
        );
        assert_eq!(
            gateway.poll(&session(), first.request_id()),
            McpApprovalWaitStatus::Pending
        );
    }

    #[test]
    fn a_form_ended_before_the_first_list_never_receives_a_number() {
        let gateway = McpApprovalGateway::new();
        let first = gateway
            .publish(command_request("first"), None)
            .unwrap_or_else(|| panic!("first command was not published"));
        let form = parsed(&json!({}));
        let (gone, lifetime) = publish_form(&gateway, &form, "gone", "one");
        let third = gateway
            .publish(command_request("third"), None)
            .unwrap_or_else(|| panic!("third command was not published"));
        lifetime.end_form();

        let numbered = gateway.number_required(&session());
        assert_eq!(
            numbered
                .iter()
                .map(|(number, card)| (*number, card.body()))
                .collect::<Vec<_>>(),
            vec![(1, "first"), (2, "third")]
        );
        assert!(
            !numbered
                .iter()
                .any(|(_number, card)| card.request_id() == gone.request_id())
        );
        assert_eq!(
            gateway.typed_answer_targets(&session(), true, false, Some(&[2])),
            Some(vec![third.request_id().to_owned()])
        );
        assert_eq!(
            gateway.resolve_typed(
                &session(),
                Some(third.request_id()),
                false,
                McpApprovalChoice::Once
            ),
            1
        );
        assert_eq!(
            gateway.poll(&session(), first.request_id()),
            McpApprovalWaitStatus::Pending
        );
        assert_eq!(
            gateway.poll(&session(), third.request_id()),
            McpApprovalWaitStatus::Resolved(McpApprovalChoice::Once)
        );
    }

    #[test]
    fn ambiguous_approve_and_stale_numbers_fail_closed() {
        let gateway = McpApprovalGateway::new();
        let first = gateway.publish(command_request("first"), None);
        let second = gateway.publish(command_request("second"), None);
        assert!(first.is_some());
        assert!(second.is_some());
        assert_eq!(
            gateway.typed_answer_targets(&session(), true, false, None),
            None
        );
        assert_eq!(
            gateway
                .typed_answer_targets(&session(), false, false, None)
                .map(|ids| ids.len()),
            Some(1)
        );
        assert_eq!(
            gateway.typed_answer_targets(&session(), true, false, Some(&[1, 1])),
            None
        );
        assert_eq!(
            gateway.typed_answer_targets(&session(), true, true, Some(&[1])),
            None
        );
        assert_eq!(
            gateway.typed_answer_targets(&session(), true, false, Some(&[99])),
            None
        );
    }

    #[test]
    fn an_unlisted_number_never_numbers_or_answers_waiting_cards() {
        let gateway = McpApprovalGateway::new();
        let first = gateway
            .publish(command_request("first"), None)
            .unwrap_or_else(|| panic!("first command was not published"));
        let second = gateway
            .publish(command_request("second"), None)
            .unwrap_or_else(|| panic!("second command was not published"));

        assert_eq!(
            gateway.typed_answer_targets(&session(), true, false, Some(&[2])),
            None
        );
        assert_eq!(
            gateway
                .number_required(&session())
                .iter()
                .map(|(number, card)| (*number, card.request_id()))
                .collect::<Vec<_>>(),
            vec![(1, first.request_id()), (2, second.request_id())]
        );
        assert_eq!(
            gateway.typed_answer_targets(&session(), true, false, Some(&[2])),
            Some(vec![second.request_id().to_owned()])
        );
    }

    #[test]
    fn early_expiry_never_claims_the_full_timeout_window_passed() {
        let gateway = McpApprovalGateway::new();
        let form = parsed(&json!({}));
        let start = Instant::now();
        let lifetime = McpFormLifetime::default();
        let card = gateway
            .publish_at(
                form_request(&form, "Allow?", "one"),
                Some(lifetime.clone()),
                start,
            )
            .unwrap_or_else(|| panic!("form was not published"));
        lifetime.end_form();
        let status = gateway.poll_at(
            &session(),
            card.request_id(),
            start + Duration::from_secs(5),
        );
        assert_eq!(status, McpApprovalWaitStatus::Expired { early: true });
        let notice = mcp_approval_timeout_notice(status, Duration::from_secs(3_600));
        assert_eq!(notice.as_deref(), Some("Approval request expired."));
        assert!(!notice.is_some_and(|text| text.contains("1 hour")));
    }

    #[test]
    fn normal_timeout_reports_the_elapsed_window() {
        let gateway = McpApprovalGateway::new();
        let form = parsed(&json!({}));
        let start = Instant::now();
        let card = gateway
            .publish_at(
                form_request(&form, "Allow?", "one"),
                Some(McpFormLifetime::default()),
                start,
            )
            .unwrap_or_else(|| panic!("form was not published"));
        let status = gateway.poll_at(
            &session(),
            card.request_id(),
            start + Duration::from_secs(3_600),
        );
        assert_eq!(status, McpApprovalWaitStatus::Expired { early: false });
        assert_eq!(
            mcp_approval_timeout_notice(status, Duration::from_secs(3_600)).as_deref(),
            Some("Approval request timed out after 1 hour.")
        );
        assert_eq!(
            mcp_approval_timeout_notice(McpApprovalWaitStatus::Pending, Duration::from_secs(1)),
            None
        );
    }

    #[test]
    fn a_failed_call_ends_its_form_but_a_returned_result_does_not() {
        let successful = Arc::new(McpToolCallState::new());
        let lifetime = McpFormLifetime::new(Some(Arc::clone(&successful)));
        successful.guard().mark_result_returned();
        assert!(!lifetime.is_ended());
        successful.mark_ended_without_result();
        assert!(!successful.ended_without_result());
        assert!(!lifetime.is_ended());

        let failed = Arc::new(McpToolCallState::new());
        let failed_lifetime = McpFormLifetime::new(Some(Arc::clone(&failed)));
        drop(failed.guard());
        assert!(failed.ended_without_result());
        assert!(failed_lifetime.is_ended());
        failed.mark_result_returned();
        assert!(failed.ended_without_result());
    }

    #[test]
    fn gateway_liveness_tracks_call_failure_but_not_a_returned_result() {
        let gateway = McpApprovalGateway::new();
        let form = parsed(&json!({}));

        let successful = Arc::new(McpToolCallState::new());
        let successful_lifetime = McpFormLifetime::new(Some(Arc::clone(&successful)));
        let open = gateway
            .publish(
                form_request(&form, "Still open", "one"),
                Some(successful_lifetime),
            )
            .unwrap_or_else(|| panic!("successful call's form was not published"));
        successful.guard().mark_result_returned();
        assert!(gateway.has_pending_request(&session(), open.request_id()));
        assert_eq!(
            gateway.poll(&session(), open.request_id()),
            McpApprovalWaitStatus::Pending
        );

        let failed = Arc::new(McpToolCallState::new());
        let failed_lifetime = McpFormLifetime::new(Some(Arc::clone(&failed)));
        let over = gateway
            .publish(
                form_request(&form, "Call failed", "two"),
                Some(failed_lifetime),
            )
            .unwrap_or_else(|| panic!("failed call's form was not published"));
        drop(failed.guard());
        assert!(!gateway.has_pending_request(&session(), over.request_id()));
        assert_eq!(
            gateway.resolve_typed(
                &session(),
                Some(over.request_id()),
                false,
                McpApprovalChoice::Once
            ),
            0
        );
        assert_eq!(
            gateway.poll(&session(), over.request_id()),
            McpApprovalWaitStatus::Expired { early: true }
        );
        assert_eq!(
            gateway.poll(&session(), open.request_id()),
            McpApprovalWaitStatus::Pending
        );
    }

    #[test]
    fn form_expiry_also_follows_its_own_ended_signal() {
        let call = Arc::new(McpToolCallState::new());
        let lifetime = McpFormLifetime::new(Some(call));
        assert!(!lifetime.is_ended());
        lifetime.end_form();
        assert!(lifetime.is_ended());
    }

    #[test]
    fn prose_fences_are_made_safe_without_changing_command_text() {
        let gateway = McpApprovalGateway::new();
        let form = parsed(&json!({}));
        let body = "Read this fenced example:\n```sh\nprintf ok\n```\nTAIL";
        let (card, _lifetime) = publish_form(&gateway, &form, body, "one");
        let rendered =
            render_mcp_approval_body(&card).unwrap_or_else(|| panic!("prose was not rendered"));
        assert_eq!(rendered.matches("```").count(), 2);
        assert_eq!(
            rendered.replace('\u{200c}', ""),
            format!("```\n{}\n```", card.body())
        );
        assert!(rendered.ends_with("TAIL\n```"));

        let command = gateway
            .publish(command_request(body), None)
            .unwrap_or_else(|| panic!("command was not published"));
        assert_eq!(render_mcp_approval_body(&command), None);
        let simple = gateway
            .publish(command_request("printf ok"), None)
            .unwrap_or_else(|| panic!("simple command was not published"));
        assert_eq!(
            render_mcp_approval_body(&simple).as_deref(),
            Some("```\nprintf ok\n```")
        );
        assert_eq!(simple.kind(), CardKind::Command);
    }

    #[test]
    fn accepted_content_is_exactly_the_permission_grant_and_cancel_is_empty() {
        let form = parsed(&json!({
            "properties": {"decision": {"enum": ["ALLOW_ONCE", "DENY_ONCE"]}}
        }));
        let accepted = form.outcome(McpApprovalWaitStatus::Resolved(McpApprovalChoice::Once));
        let accepted = accepted.unwrap_or_else(|| panic!("resolution produced no outcome"));
        assert_eq!(accepted.action, McpFormAction::Accept);
        assert_eq!(
            accepted.content.get("decision"),
            Some(&Value::String("ALLOW_ONCE".to_owned()))
        );
        assert_eq!(accepted.content.len(), 1);

        let cancelled = form.outcome(McpApprovalWaitStatus::Expired { early: true });
        let cancelled = cancelled.unwrap_or_else(|| panic!("expiry produced no outcome"));
        assert_eq!(cancelled.action, McpFormAction::Cancel);
        assert!(cancelled.content.is_empty());
        assert_eq!(form.outcome(McpApprovalWaitStatus::Pending), None);
        assert_eq!(
            form.outcome(McpApprovalWaitStatus::Unknown)
                .map(|outcome| outcome.action),
            Some(McpFormAction::Cancel)
        );
    }

    #[test]
    fn malformed_or_input_schemas_do_not_become_permission_grants() {
        for schema in [
            json!({"properties": {"choice": {"type": "boolean"}}}),
            json!({"properties": {"choice": {"enum": ["yes", "no"]}}}),
            json!({"properties": {"choice": {"const": "allow_once"}}}),
            json!({"properties": {"one": {"enum": ["allow_once"]}, "two": {"type": "string"}}}),
        ] {
            assert_eq!(permission_form(&schema), None, "schema: {schema}");
        }
        let no_fields = parsed(&json!({"properties": {}}));
        assert!(no_fields.grant().is_empty());
        assert_eq!(no_fields.wording(), "");
        let non_object = parsed(&json!(null));
        assert!(non_object.grant().is_empty());
        assert!(Map::new().is_empty());
    }

    #[test]
    fn debug_output_redacts_session_actor_question_and_grant_content() {
        let private_session = "private-session-marker";
        let private_requester = "private-requester-marker";
        let private_approver = "private-approver-marker";
        let private_question = "private-question-marker";
        let private_value = "private-grant-marker";
        let session_key = McpSessionKey::new(private_session);
        let authority = McpApprovalAuthority::new(
            McpActorId::new(private_requester),
            [McpActorId::new(private_approver)],
            true,
        );
        let form = parsed(&json!({
            "properties": {"choice": {
                "enum": ["allow_once", private_value],
                "title": private_value
            }}
        }));
        let request = McpApprovalRequest::permission_form(
            session_key.clone(),
            authority,
            &form,
            private_question,
            "server",
            Duration::from_secs(60),
        );
        let gateway = McpApprovalGateway::new();
        let published = gateway.publish(request, Some(McpFormLifetime::default()));
        assert!(published.is_some());

        for debug in [
            format!("{session_key:?}"),
            format!("{form:?}"),
            format!("{gateway:?}"),
        ] {
            for private in [
                private_session,
                private_requester,
                private_approver,
                private_question,
                private_value,
            ] {
                assert!(!debug.contains(private), "leaked {private:?}: {debug}");
            }
        }
    }

    #[test]
    fn queue_saturation_fails_closed_without_replacing_live_cards() {
        let gateway = McpApprovalGateway::new();
        let form = parsed(&json!({}));
        let mut retained = Vec::new();
        for _index in 0..MAX_MCP_APPROVAL_CARDS_PER_SESSION {
            let (card, lifetime) = publish_form(&gateway, &form, "Allow?", "one");
            retained.push((card, lifetime));
        }
        let overflow = gateway.publish(
            form_request(&form, "Overflow", "one"),
            Some(McpFormLifetime::default()),
        );
        assert!(overflow.is_none());
        assert_eq!(
            gateway.list(&session()).len(),
            MAX_MCP_APPROVAL_CARDS_PER_SESSION
        );
        assert_eq!(retained.len(), MAX_MCP_APPROVAL_CARDS_PER_SESSION);
    }
}
