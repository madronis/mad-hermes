#![forbid(unsafe_code)]

//! Turn-author attribution, adapter-only attachment notes, and prefix-stable streams.
//!
//! Hook attribution follows the person who asked for a turn, not the routing
//! identity inherited from an earlier speaker. Delegated children pin that
//! attribution without acquiring a gateway identity, and a cross-profile child
//! reports nobody to its plugins. Adapter notes travel beside the user's words,
//! never as command arguments, prompt answers, or steer text. Native streams
//! whose frames may only grow use one transport rule for every write and close.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Identity known to the agent independently of the live turn.
#[derive(Clone, PartialEq, Eq, Default)]
pub struct TurnAuthorIdentity {
    /// Routing user, which may belong to an earlier speaker.
    pub route_user_id: Option<String>,
    /// Attribution pinned for a delegated child. `Some("")` means nobody.
    pub inherited_sender_id: Option<String>,
}

impl fmt::Debug for TurnAuthorIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TurnAuthorIdentity")
            .field(
                "route_user_id",
                &self.route_user_id.as_ref().map(|_| "[REDACTED]"),
            )
            .field(
                "inherited_sender_id",
                &self.inherited_sender_id.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
}

impl TurnAuthorIdentity {
    /// Construct an identity without delegated attribution.
    #[must_use]
    pub fn routed(route_user_id: Option<impl Into<String>>) -> Self {
        Self {
            route_user_id: route_user_id.map(Into::into),
            inherited_sender_id: None,
        }
    }
}

/// Live actor facts bound to one gateway turn.
#[derive(Clone, PartialEq, Eq, Default)]
pub struct GatewayTurnContext {
    /// Current actor after any steer or redirect, if one is known.
    pub actor_id: Option<String>,
    /// Actor whose message opened the turn.
    pub opener_actor_id: Option<String>,
    /// Whether routing borrowed a speaker who did not ask for this turn.
    pub borrowed_sender: bool,
}

impl fmt::Debug for GatewayTurnContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GatewayTurnContext")
            .field("actor_id", &self.actor_id.as_ref().map(|_| "[REDACTED]"))
            .field(
                "opener_actor_id",
                &self.opener_actor_id.as_ref().map(|_| "[REDACTED]"),
            )
            .field("borrowed_sender", &self.borrowed_sender)
            .finish()
    }
}

/// Return the live requester, `Some("")` for known-nobody, or `None` when no
/// gateway turn is bound.
#[must_use]
pub fn turn_requester(context: Option<&GatewayTurnContext>, opener: bool) -> Option<String> {
    let context = context?;
    if context.borrowed_sender {
        return Some(String::new());
    }
    let actor = if opener {
        &context.opener_actor_id
    } else {
        &context.actor_id
    };
    Some(actor.clone().unwrap_or_default())
}

/// Resolve the sender hooks report for this turn.
#[must_use]
pub fn hook_sender_id(
    identity: &TurnAuthorIdentity,
    context: Option<&GatewayTurnContext>,
    opener: bool,
) -> String {
    if let Some(pinned) = &identity.inherited_sender_id {
        return pinned.clone();
    }
    turn_requester(context, opener)
        .or_else(|| identity.route_user_id.clone())
        .unwrap_or_default()
}

/// Return the watcher-routing marker when the route user is not the requester.
#[must_use]
pub fn borrowed_sender(
    identity: &TurnAuthorIdentity,
    context: Option<&GatewayTurnContext>,
) -> &'static str {
    let Some(asked) = turn_requester(context, false) else {
        return "";
    };
    let route = identity.route_user_id.as_deref().unwrap_or_default();
    if asked == route { "" } else { "1" }
}

/// Sender values reported when a delegated child is launched.
#[derive(Clone, PartialEq, Eq)]
pub struct DelegatedSender {
    /// Sender on the launching profile's `subagent_start` hook.
    pub start_sender_id: String,
    /// Attribution inherited by the child and all of its descendants.
    pub inherited_sender_id: String,
}

impl fmt::Debug for DelegatedSender {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DelegatedSender")
            .field("start_sender_id", &"[REDACTED]")
            .field("inherited_sender_id", &"[REDACTED]")
            .finish()
    }
}

/// Pin the spawning turn's requester for attribution only.
///
/// `sender_override` distinguishes an explicit known-nobody (`Some("")`) from
/// inheritance (`None`). Cross-profile children always inherit nobody, while
/// the launch hook still names the actual requester in its own profile.
#[must_use]
pub fn inherit_delegated_sender(
    parent: &TurnAuthorIdentity,
    context: Option<&GatewayTurnContext>,
    sender_override: Option<&str>,
    leaves_profile: bool,
) -> DelegatedSender {
    let start_sender_id =
        sender_override.map_or_else(|| hook_sender_id(parent, context, false), str::to_owned);
    let inherited_sender_id = if leaves_profile {
        String::new()
    } else {
        start_sender_id.clone()
    };
    DelegatedSender {
        start_sender_id,
        inherited_sender_id,
    }
}

/// Recover a resumed child's sender, with route fallback for old records.
#[must_use]
pub fn resumed_sender(recorded: Option<&str>, route_user_id: Option<&str>) -> String {
    recorded.or(route_user_id).unwrap_or_default().to_owned()
}

/// Roles relevant to request-context row selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageRole {
    /// A user-authored row.
    User,
    /// An assistant response.
    Assistant,
    /// A system instruction.
    System,
    /// A tool result.
    Tool,
}

/// One projected request message with stable in-memory identity.
#[derive(Clone, PartialEq, Eq)]
pub struct MessageRow {
    /// Stable identity for this row across projection iterations.
    pub identity: u64,
    /// Message role.
    pub role: MessageRole,
    /// Message body.
    pub content: String,
}

impl MessageRow {
    /// Construct a projected message.
    #[must_use]
    pub fn new(identity: u64, role: MessageRole, content: impl Into<String>) -> Self {
        Self {
            identity,
            role,
            content: content.into(),
        }
    }
}

impl fmt::Debug for MessageRow {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MessageRow")
            .field("identity", &self.identity)
            .field("role", &self.role)
            .field("content", &"[REDACTED]")
            .finish()
    }
}

/// Selection state for request-only ephemeral context.
#[derive(Clone, PartialEq, Eq, Default)]
pub struct RequestContextProjection {
    selected_identity: Option<u64>,
    current_turn_message_uid: Option<String>,
}

impl fmt::Debug for RequestContextProjection {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RequestContextProjection")
            .field("selected_identity", &self.selected_identity)
            .field("current_turn_message_uid", &"[REDACTED]")
            .finish()
    }
}

impl RequestContextProjection {
    /// Start projection for a turn message identifier.
    #[must_use]
    pub fn new(current_turn_message_uid: Option<impl Into<String>>) -> Self {
        Self {
            selected_identity: None,
            current_turn_message_uid: current_turn_message_uid.map(Into::into),
        }
    }

    /// Select the final user row once, then retain that exact row while it is
    /// still in the projection. A replaced projection chooses again.
    pub fn request_context_row(
        &mut self,
        messages: &[MessageRow],
        has_context: bool,
    ) -> Option<usize> {
        if !has_context
            || self
                .current_turn_message_uid
                .as_deref()
                .is_none_or(str::is_empty)
        {
            return None;
        }
        if let Some(identity) = self.selected_identity
            && let Some(index) = messages.iter().position(|row| row.identity == identity)
        {
            return Some(index);
        }
        let index = messages
            .iter()
            .rposition(|row| row.role == MessageRole::User)?;
        self.selected_identity = messages.get(index).map(|row| row.identity);
        Some(index)
    }
}

/// Conversation shape needed to decide whether a route is several people's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteShape {
    /// Whether this is a private chat.
    pub is_dm: bool,
    /// Whether the conversation is thread-keyed.
    pub has_thread: bool,
    /// Whether the adapter explicitly requests a shared conversation.
    pub shared_session: bool,
}

/// Per-user settings used by route-sharing projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteKeySettings {
    /// Whether flat groups are participant-keyed.
    pub group_sessions_per_user: bool,
    /// Whether threads are participant-keyed.
    pub thread_sessions_per_user: bool,
}

impl Default for RouteKeySettings {
    fn default() -> Self {
        Self {
            group_sessions_per_user: true,
            thread_sessions_per_user: false,
        }
    }
}

/// Whether several people share a route's conversation key.
#[must_use]
pub const fn is_shared_multi_user_route(shape: RouteShape, settings: RouteKeySettings) -> bool {
    if shape.is_dm {
        return false;
    }
    if shape.shared_session {
        return true;
    }
    !(if shape.has_thread {
        settings.thread_sessions_per_user
    } else {
        settings.group_sessions_per_user
    })
}

/// Automation-attribution result persisted into a native envelope.
#[derive(Clone, PartialEq, Eq)]
pub struct AutomationAttribution {
    /// Whether hooks must name nobody even though routing still runs as the
    /// existing route user.
    pub borrowed_sender: bool,
    /// Routing identity, deliberately unchanged by attribution.
    pub route_user_id: Option<String>,
}

impl fmt::Debug for AutomationAttribution {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AutomationAttribution")
            .field("borrowed_sender", &self.borrowed_sender)
            .field(
                "route_user_id",
                &self.route_user_id.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
}

/// Mark an automatic shared-chat wake as having no attributable requester.
#[must_use]
pub fn snapshot_automation(
    shape: RouteShape,
    settings: RouteKeySettings,
    requester_user_id: Option<&str>,
    inherited_borrowed_sender: bool,
    route_user_id: Option<&str>,
) -> AutomationAttribution {
    let has_requester = requester_user_id.is_some_and(|value| !value.is_empty());
    AutomationAttribution {
        borrowed_sender: inherited_borrowed_sender
            || (!has_requester && is_shared_multi_user_route(shape, settings)),
        route_user_id: route_user_id.map(str::to_owned),
    }
}

/// A folded completion names nobody when it combines two people's results.
#[must_use]
pub fn folded_completion_borrows_sender(
    waiting_borrowed_sender: bool,
    requester_user_id: Option<&str>,
    waiting_source_user_id: Option<&str>,
) -> bool {
    if waiting_borrowed_sender {
        return true;
    }
    let Some(requester) = requester_user_id.filter(|value| !value.is_empty()) else {
        return false;
    };
    waiting_source_user_id.unwrap_or(requester) != requester
}

/// An adapter-authored, agent-visible note kept separate from user speech.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterNote(String);

impl AdapterNote {
    /// Construct an adapter note.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self(text.into())
    }

    /// Note body to append when constructing the agent turn.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for AdapterNote {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("AdapterNote")
            .field(&"[REDACTED]")
            .finish()
    }
}

/// Broad message type needed by busy-turn and media handling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageType {
    /// User text without a native document.
    Text,
    /// A message carrying at least one downloaded document.
    Document,
}

/// An inbound message and its strictly separated adapter provenance.
#[derive(Clone, PartialEq, Eq)]
pub struct InboundEvent {
    /// Exact words typed by the user.
    pub text: String,
    /// Message type chosen without adapter-note influence.
    pub message_type: MessageType,
    /// Adapter-authored information appended only at agent-turn construction.
    pub attachment_note: Option<AdapterNote>,
    /// Local cached media locations.
    pub media_urls: Vec<String>,
    /// MIME types parallel to `media_urls`.
    pub media_types: Vec<String>,
    /// Platform message identifier.
    pub message_id: Option<String>,
}

impl InboundEvent {
    /// Construct a plain inbound text message.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            message_type: MessageType::Text,
            attachment_note: None,
            media_urls: Vec::new(),
            media_types: Vec::new(),
            message_id: None,
        }
    }

    /// Add adapter-authored attachment information.
    #[must_use]
    pub fn with_attachment_note(mut self, note: AdapterNote) -> Self {
        self.attachment_note = Some(note);
        self
    }

    /// Whether candidate text is adapter provenance rather than user speech.
    #[must_use]
    pub fn is_adapter_note(&self, candidate: &str) -> bool {
        self.attachment_note
            .as_ref()
            .is_some_and(|note| note.as_str() == candidate)
    }

    /// Build the model's turn without mutating the event's user text.
    #[must_use]
    pub fn agent_turn_text(&self) -> String {
        let Some(note) = &self.attachment_note else {
            return self.text.clone();
        };
        format!("{}\n\n{}", self.text, note.as_str())
            .trim()
            .to_owned()
    }

    /// Whether this event can answer a pending plain-text prompt.
    #[must_use]
    pub fn answers_pending_text_prompt(&self) -> bool {
        !self.text.trim().is_empty()
    }

    /// Whether this is plain user text with no note or attachment to lose.
    #[must_use]
    pub fn is_text_only(&self) -> bool {
        self.message_type == MessageType::Text
            && self.attachment_note.is_none()
            && self.media_urls.is_empty()
            && self.media_types.is_empty()
    }

    /// Whether this message may steer or redirect a running turn.
    #[must_use]
    pub fn can_join_running_turn(&self) -> bool {
        self.is_text_only() && !self.text.trim().is_empty()
    }

    /// Return only the command arguments the user typed.
    #[must_use]
    pub fn command_args(&self) -> &str {
        self.text
            .split_once(char::is_whitespace)
            .map_or("", |(_, arguments)| arguments.trim())
    }

    /// Preserve all notes and downloaded files when messages are joined.
    pub fn absorb(&mut self, other: &InboundEvent) {
        match (self.text.is_empty(), other.text.is_empty()) {
            (false, false) => {
                self.text.push('\n');
                self.text.push_str(&other.text);
            }
            (true, false) => self.text.clone_from(&other.text),
            _ => {}
        }
        let joined_note = match (&self.attachment_note, &other.attachment_note) {
            (Some(first), Some(second)) => Some(AdapterNote::new(format!(
                "{}\n\n{}",
                first.as_str(),
                second.as_str()
            ))),
            (Some(first), None) => Some(first.clone()),
            (None, Some(second)) => Some(second.clone()),
            (None, None) => None,
        };
        self.attachment_note = joined_note;
        self.media_urls.extend(other.media_urls.iter().cloned());
        self.media_types.extend(other.media_types.iter().cloned());
        if other.message_id.is_some() {
            self.message_id.clone_from(&other.message_id);
        }
        if !other.media_urls.is_empty() {
            self.message_type = MessageType::Document;
        }
    }

    /// Construct the durable native snapshot. No note key appears for ordinary
    /// messages, preserving their persisted bytes and retry fingerprints.
    #[must_use]
    pub fn native_snapshot(&self) -> NativeEventSnapshot {
        NativeEventSnapshot {
            text: self.text.clone(),
            attachment_note: self
                .attachment_note
                .as_ref()
                .map(|note| note.as_str().to_owned()),
        }
    }
}

impl Default for InboundEvent {
    fn default() -> Self {
        Self::text("")
    }
}

impl fmt::Debug for InboundEvent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("InboundEvent")
            .field("text", &"[REDACTED]")
            .field("message_type", &self.message_type)
            .field(
                "attachment_note",
                &self.attachment_note.as_ref().map(|_| "[REDACTED]"),
            )
            .field("media_count", &self.media_urls.len())
            .field("media_types", &self.media_types)
            .field(
                "message_id",
                &self.message_id.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
}

/// The durable subset of a native event used by queue round trips.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeEventSnapshot {
    /// User-authored text.
    pub text: String,
    /// Adapter note serialized only when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attachment_note: Option<String>,
}

impl NativeEventSnapshot {
    /// Restore an event with note provenance intact.
    #[must_use]
    pub fn restore(self) -> InboundEvent {
        InboundEvent {
            text: self.text,
            attachment_note: self.attachment_note.map(AdapterNote::new),
            ..InboundEvent::default()
        }
    }
}

impl fmt::Debug for NativeEventSnapshot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NativeEventSnapshot")
            .field("text", &"[REDACTED]")
            .field(
                "attachment_note",
                &self.attachment_note.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
}

/// Copy an event into a queued command turn without losing its adapter note.
#[must_use]
pub fn queued_turn_event(event: &InboundEvent, queued_text: &str) -> InboundEvent {
    InboundEvent {
        text: queued_text.to_owned(),
        attachment_note: event.attachment_note.clone(),
        ..event.clone()
    }
}

/// Google Chat attachment source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoogleAttachmentSource {
    /// Bytes uploaded directly into chat.
    UploadedContent,
    /// A Drive-picker reference rather than downloadable chat bytes.
    DriveFile,
    /// Another attachment source.
    Other,
}

/// Metadata for an inbound Google Chat attachment.
#[derive(Clone, PartialEq, Eq)]
pub struct GoogleAttachment {
    /// Attachment source.
    pub source: GoogleAttachmentSource,
    /// Declared MIME type.
    pub content_type: String,
    /// Sender-visible file name.
    pub content_name: Option<String>,
    /// Downloadable Chat attachment resource, if one exists.
    pub resource_name: Option<String>,
}

impl GoogleAttachment {
    /// Construct attachment metadata without a downloadable resource.
    #[must_use]
    pub fn new(source: GoogleAttachmentSource, content_type: impl Into<String>) -> Self {
        Self {
            source,
            content_type: content_type.into(),
            content_name: None,
            resource_name: None,
        }
    }

    /// Add the sender-visible name.
    #[must_use]
    pub fn with_content_name(mut self, name: impl Into<String>) -> Self {
        self.content_name = Some(name.into());
        self
    }

    /// Add a downloadable resource.
    #[must_use]
    pub fn with_resource_name(mut self, resource_name: impl Into<String>) -> Self {
        self.resource_name = Some(resource_name.into());
        self
    }
}

impl fmt::Debug for GoogleAttachment {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GoogleAttachment")
            .field("source", &self.source)
            .field("content_type", &self.content_type)
            .field(
                "content_name",
                &self.content_name.as_ref().map(|_| "[REDACTED]"),
            )
            .field(
                "resource_name",
                &self.resource_name.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
}

/// Result of attempting to cache one attachment.
#[derive(Clone, PartialEq, Eq)]
pub enum AttachmentDownload {
    /// The bytes and MIME type reached the local cache.
    Downloaded {
        /// Confined local cache location.
        local_path: String,
        /// Downloaded or inferred MIME type.
        mime_type: String,
    },
    /// No local bytes were obtained.
    Undelivered,
}

impl fmt::Debug for AttachmentDownload {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Downloaded { mime_type, .. } => formatter
                .debug_struct("Downloaded")
                .field("local_path", &"[REDACTED]")
                .field("mime_type", mime_type)
                .finish(),
            Self::Undelivered => formatter.write_str("Undelivered"),
        }
    }
}

fn json_quoted(value: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "\"file\"".to_owned())
}

fn is_google_editor_mime(content_type: &str) -> bool {
    matches!(
        content_type,
        "application/vnd.google-apps.document"
            | "application/vnd.google-apps.spreadsheet"
            | "application/vnd.google-apps.presentation"
            | "application/vnd.google-apps.drawing"
    )
}

/// Tell the agent precisely why an attachment did not arrive.
#[must_use]
pub fn undelivered_attachment_note(attachment: &GoogleAttachment) -> AdapterNote {
    let name = json_quoted(attachment.content_name.as_deref().unwrap_or("file"));
    let has_resource = attachment
        .resource_name
        .as_deref()
        .is_some_and(|value| !value.is_empty());
    if attachment.source != GoogleAttachmentSource::DriveFile || has_resource {
        return AdapterNote::new(format!(
            "[The user attempted to send {name} but it could not be downloaded.]"
        ));
    }
    let ask = if is_google_editor_mime(&attachment.content_type) {
        "Ask them to export it (for example as PDF) and upload that file into the chat instead."
    } else {
        "Ask them to upload the file into the chat instead (paste or drag it in)."
    };
    AdapterNote::new(format!(
        "[The user shared Google Drive file {name}, but it was not downloaded: this app can't open files shared from Google Drive. {ask}]"
    ))
}

/// Build a Google Chat event, preserving successful downloads and reporting
/// every undelivered attachment without changing the user's words.
#[must_use]
pub fn google_chat_event(
    text: &str,
    attachments: &[(GoogleAttachment, AttachmentDownload)],
) -> InboundEvent {
    let mut event = InboundEvent::text(text);
    let mut notes = Vec::new();
    for (attachment, download) in attachments {
        match download {
            AttachmentDownload::Downloaded {
                local_path,
                mime_type,
            } => {
                event.media_urls.push(local_path.clone());
                event.media_types.push(mime_type.clone());
            }
            AttachmentDownload::Undelivered => {
                notes.push(undelivered_attachment_note(attachment));
            }
        }
    }
    if !event.media_urls.is_empty() {
        event.message_type = MessageType::Document;
    }
    if !notes.is_empty() {
        let body = notes
            .iter()
            .map(AdapterNote::as_str)
            .collect::<Vec<_>>()
            .join("\n\n");
        event.attachment_note = Some(AdapterNote::new(body));
    }
    event
}

/// One frame accepted by the simulated native transport.
#[derive(Clone, PartialEq, Eq)]
pub struct StreamFrame {
    /// Exact displayed frame body.
    pub text: String,
    /// Whether this frame closes its native bubble.
    pub finalize: bool,
}

impl fmt::Debug for StreamFrame {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StreamFrame")
            .field("text", &"[REDACTED]")
            .field("finalize", &self.finalize)
            .finish()
    }
}

/// How the gateway must reconcile the final response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinalDisposition {
    /// The native bubble already shows the final response.
    Shown,
    /// The gateway must send the response as its own message.
    GatewayRequired,
    /// Silence or an empty response requires no text send.
    Suppressed,
}

/// Prefix-stable native stream state, including raw text around tool segments.
#[allow(clippy::struct_excessive_bools)]
pub struct GrowOnlyStream {
    accumulated: String,
    native_segments: Vec<usize>,
    last_sent_text: String,
    native_final: Option<String>,
    delivered_final: Option<String>,
    native_stream_opened: bool,
    native_active: bool,
    final_content_delivered: bool,
    final_response_sent: bool,
    frames: Vec<StreamFrame>,
    closed_bubbles: Vec<String>,
    gateway_final: Option<String>,
    transport_accepts: bool,
}

impl fmt::Debug for GrowOnlyStream {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GrowOnlyStream")
            .field("accumulated", &"[REDACTED]")
            .field("native_segments", &self.native_segments)
            .field("last_sent_text", &"[REDACTED]")
            .field(
                "native_final",
                &self.native_final.as_ref().map(|_| "[REDACTED]"),
            )
            .field(
                "delivered_final",
                &self.delivered_final.as_ref().map(|_| "[REDACTED]"),
            )
            .field("native_stream_opened", &self.native_stream_opened)
            .field("native_active", &self.native_active)
            .field("final_content_delivered", &self.final_content_delivered)
            .field("final_response_sent", &self.final_response_sent)
            .field("frame_count", &self.frames.len())
            .field("closed_bubble_count", &self.closed_bubbles.len())
            .field(
                "gateway_final",
                &self.gateway_final.as_ref().map(|_| "[REDACTED]"),
            )
            .field("transport_accepts", &self.transport_accepts)
            .finish_non_exhaustive()
    }
}

impl GrowOnlyStream {
    /// Construct an active grow-only native stream.
    #[must_use]
    pub fn new() -> Self {
        Self {
            accumulated: String::new(),
            native_segments: vec![0],
            last_sent_text: String::new(),
            native_final: None,
            delivered_final: None,
            native_stream_opened: false,
            native_active: true,
            final_content_delivered: false,
            final_response_sent: false,
            frames: Vec::new(),
            closed_bubbles: Vec::new(),
            gateway_final: None,
            transport_accepts: true,
        }
    }

    /// Tool-progress overlays disappear later and are therefore forbidden.
    #[must_use]
    pub const fn accepts_tool_progress(&self) -> bool {
        false
    }

    /// Frames accepted by the transport, including closes.
    #[must_use]
    pub fn frames(&self) -> &[StreamFrame] {
        &self.frames
    }

    /// Non-empty bubbles closed by the transport.
    #[must_use]
    pub fn closed_bubbles(&self) -> &[String] {
        &self.closed_bubbles
    }

    /// Final text left for the gateway to send itself, if any.
    #[must_use]
    pub fn gateway_final_text(&self) -> Option<&str> {
        self.gateway_final.as_deref()
    }

    /// Whether the final response was confirmed as delivered.
    #[must_use]
    pub const fn final_response_sent(&self) -> bool {
        self.final_response_sent
    }

    /// Whether a final payload was marked delivered, including an exact native
    /// final that a plugin may have transformed after streaming.
    #[must_use]
    pub const fn final_content_delivered(&self) -> bool {
        self.final_content_delivered
    }

    /// Whether the native bubble already shows this exact final.
    #[must_use]
    pub fn grow_only_final_shown(&self, final_text: &str) -> bool {
        self.final_content_delivered && self.delivered_final.as_deref() == Some(final_text)
    }

    /// Append raw model output and emit only a cleaned extension of the shown
    /// prefix. No cursor, tool line, or temporary closing fence is inserted.
    pub fn on_delta(&mut self, delta: &str) {
        self.accumulated.push_str(delta);
        if !self.native_active {
            return;
        }
        let display = clean_for_display(&self.accumulated, true);
        let _accepted = self.native_push(&display, false, false);
    }

    /// Mark a tool boundary while retaining the text before it in the bubble.
    pub fn on_segment_break(&mut self) {
        let start = self.native_segments.last().copied().unwrap_or(0);
        if self
            .accumulated
            .get(start..)
            .is_some_and(|segment| !segment.trim().is_empty())
        {
            self.native_segments.push(self.accumulated.len());
        }
    }

    /// Close for an approval or clarification prompt without counting the
    /// closure as delivery of a subsequent final response.
    pub fn close_for_approval_prompt(&mut self, reopen: bool) {
        if self.native_active {
            let text = clean_for_display(&self.accumulated, true);
            let _closed = self.send_frame(&text, true);
        }
        self.native_stream_opened = false;
        if reopen {
            self.accumulated.clear();
            self.native_segments = vec![0];
            self.last_sent_text.clear();
            self.native_final = None;
            self.delivered_final = None;
            self.final_content_delivered = false;
            self.final_response_sent = false;
            self.gateway_final = None;
            self.native_active = true;
        } else {
            self.native_active = false;
        }
    }

    /// Finish the turn, extending the shown text only when the final can be
    /// reconciled with the last response segment.
    pub fn finish(&mut self, final_raw: &str) -> FinalDisposition {
        if is_intentional_silence(final_raw) {
            self.close_shown_without_delivery();
            return FinalDisposition::Suppressed;
        }
        if !self.native_active {
            return self.leave_final_to_gateway(final_raw);
        }
        if final_raw.trim().is_empty() && self.accumulated.trim().is_empty() {
            self.close_shown_without_delivery();
            return FinalDisposition::Suppressed;
        }

        let final_payload = clean_for_display(final_raw, true).trim().to_owned();
        let shown = clean_for_display(&self.accumulated, true).trim().to_owned();
        if !final_payload.is_empty() && final_payload != shown {
            self.accumulated = self.extend_shown_text(final_raw);
        } else if !final_payload.is_empty() {
            self.native_final = Some(final_raw.to_owned());
        }

        let text = clean_for_display(&self.accumulated, true);
        if text.trim().is_empty() {
            self.close_shown_without_delivery();
            return FinalDisposition::Suppressed;
        }
        if self.native_push(&text, true, true) && self.final_content_delivered {
            FinalDisposition::Shown
        } else {
            self.leave_final_to_gateway(final_raw)
        }
    }

    fn leave_final_to_gateway(&mut self, final_raw: &str) -> FinalDisposition {
        if final_raw.trim().is_empty() || is_intentional_silence(final_raw) {
            FinalDisposition::Suppressed
        } else {
            self.gateway_final = Some(redact_stream_text(final_raw, false));
            FinalDisposition::GatewayRequired
        }
    }

    fn close_shown_without_delivery(&mut self) {
        if self.native_active && self.native_stream_opened {
            let _closed = self.send_frame("", true);
        }
        self.native_active = false;
        self.native_stream_opened = false;
    }

    fn extend_shown_text(&mut self, final_raw: &str) -> String {
        let final_text = clean_for_display(final_raw, true).trim().to_owned();
        let text = self.accumulated.clone();
        let shown = clean_for_display(&text, true).trim().to_owned();
        let last_start = self.native_segments.last().copied().unwrap_or(0);
        let silent = text
            .get(last_start..)
            .is_none_or(|segment| segment.trim().is_empty());
        let segment_start = if silent && self.native_segments.len() > 1 {
            self.native_segments
                .get(self.native_segments.len().saturating_sub(2))
                .copied()
                .unwrap_or(0)
        } else {
            last_start
        };
        let segment = text.get(segment_start..).unwrap_or_default();
        let clean_segment = clean_for_display(segment, true).trim().to_owned();

        let grown = if shown == final_text || shown.ends_with(&format!("\n\n{final_text}")) {
            Some(text.clone())
        } else if final_text.starts_with(&clean_segment) {
            let segment_without_leading = segment.trim_start();
            let prefix_len = text.len().saturating_sub(segment_without_leading.len());
            let mut grown = text.get(..prefix_len).unwrap_or_default().to_owned();
            grown.push_str(final_raw.trim());
            Some(grown)
        } else if silent {
            let mut grown = text.trim_end().to_owned();
            grown.push_str("\n\n");
            grown.push_str(final_raw.trim());
            Some(grown)
        } else {
            None
        };
        if let Some(grown) = grown {
            self.native_final = Some(final_raw.to_owned());
            return grown;
        }
        final_raw.to_owned()
    }

    fn native_push(&mut self, text: &str, finalize: bool, is_turn_final: bool) -> bool {
        let finalize = finalize && is_turn_final;
        if !finalize && text == self.last_sent_text {
            return true;
        }
        if finalize && !text.trim_start().starts_with(&self.last_sent_text) {
            self.native_active = false;
            let _closed = self.send_frame("", true);
            self.native_stream_opened = false;
            return false;
        }

        let record = self.native_final.clone().unwrap_or_else(|| text.to_owned());
        if self.send_frame(text, finalize) {
            if finalize {
                self.delivered_final = Some(record);
                self.final_content_delivered = true;
                self.final_response_sent = true;
            }
            return true;
        }
        if finalize {
            self.native_active = false;
            self.native_stream_opened = false;
        }
        false
    }

    /// The single frame gate: every non-empty accepted frame extends the last
    /// acknowledged text, and an empty close repeats that exact text. A final
    /// that would rewrite history closes the old bubble and reports failure.
    fn send_frame(&mut self, text: &str, finalize: bool) -> bool {
        let trimmed = text.trim();
        let frame = if trimmed.is_empty() {
            self.last_sent_text.clone()
        } else {
            trimmed.to_owned()
        };
        let grows = frame.starts_with(&self.last_sent_text);
        if !finalize && (!grows || frame == self.last_sent_text) {
            return true;
        }
        let transport_text = if grows {
            frame.clone()
        } else {
            self.last_sent_text.clone()
        };
        if !self.transport_accepts {
            return false;
        }
        if !transport_text.is_empty() || finalize {
            self.frames.push(StreamFrame {
                text: transport_text.clone(),
                finalize,
            });
        }
        if finalize && !transport_text.is_empty() {
            self.closed_bubbles.push(transport_text.clone());
        }
        if grows {
            self.last_sent_text = frame;
        }
        if !finalize && !transport_text.is_empty() {
            self.native_stream_opened = true;
        }
        if finalize {
            self.native_stream_opened = false;
        }
        grows
    }
}

impl Default for GrowOnlyStream {
    fn default() -> Self {
        Self::new()
    }
}

fn is_intentional_silence(text: &str) -> bool {
    text.trim() == "NO_REPLY"
}

fn credential_prefix() -> String {
    ["s", "k", "-"].concat()
}

fn is_credential_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')
}

/// Redact complete credentials and hold back an interim trailing token until
/// its shape is known. This prevents an already-shown partial secret from
/// making a later redacted frame shrink.
fn redact_stream_text(text: &str, interim: bool) -> String {
    let prefix = credential_prefix();
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    for (start, _) in text.match_indices(&prefix) {
        if start < cursor {
            continue;
        }
        output.push_str(text.get(cursor..start).unwrap_or_default());
        let token_start = start.saturating_add(prefix.len());
        let mut token_end = token_start;
        while text
            .as_bytes()
            .get(token_end)
            .is_some_and(|byte| is_credential_byte(*byte))
        {
            token_end = token_end.saturating_add(1);
        }
        let token = text.get(token_start..token_end).unwrap_or_default();
        if interim && token_end == text.len() {
            return text.get(..start).unwrap_or_default().to_owned();
        }
        if token.len() >= 20 {
            let first = token.get(..3).unwrap_or_default();
            let last = token
                .get(token.len().saturating_sub(4)..)
                .unwrap_or_default();
            output.push_str(&prefix);
            output.push_str(first);
            output.push_str("...");
            output.push_str(last);
        } else {
            output.push_str("[REDACTED]");
        }
        cursor = token_end;
    }
    output.push_str(text.get(cursor..).unwrap_or_default());
    output
}

fn directive_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    for marker in ["[[audio_as_voice]]", "[[as_document]]"] {
        spans.extend(
            text.match_indices(marker)
                .map(|(start, mark)| (start, start.saturating_add(mark.len()))),
        );
    }
    for (start, mark) in text.match_indices("MEDIA:") {
        let after = start.saturating_add(mark.len());
        let end = text
            .get(after..)
            .and_then(|tail| tail.find('\n'))
            .map_or(text.len(), |offset| after.saturating_add(offset));
        spans.push((start, end));
    }
    let mut image_cursor = 0_usize;
    while let Some(relative) = text.get(image_cursor..).and_then(|tail| tail.find("![")) {
        let start = image_cursor.saturating_add(relative);
        let Some(after_open) = text.get(start..) else {
            break;
        };
        let Some(close) = after_open.find("](") else {
            break;
        };
        let destination = start.saturating_add(close).saturating_add(2);
        let Some(end_relative) = text.get(destination..).and_then(|tail| tail.find(')')) else {
            break;
        };
        let end = destination.saturating_add(end_relative).saturating_add(1);
        spans.push((start, end));
        image_cursor = end;
    }
    let mut html_cursor = 0_usize;
    while let Some(relative) = text.get(html_cursor..).and_then(|tail| tail.find("<img")) {
        let start = html_cursor.saturating_add(relative);
        let Some(end_relative) = text.get(start..).and_then(|tail| tail.find('>')) else {
            break;
        };
        let end = start.saturating_add(end_relative).saturating_add(1);
        spans.push((start, end));
        html_cursor = end;
    }
    spans.sort_unstable_by_key(|(start, end)| (*start, *end));
    spans.dedup();
    spans
}

/// Remove directives in place, collapsing only newlines adjacent to a removed
/// directive. Already-shown whitespace elsewhere remains byte-stable.
fn strip_media_in_place(text: &str) -> String {
    if !text.contains("MEDIA:")
        && !text.contains("[[")
        && !text.contains("![")
        && !text.contains("<img")
    {
        return text.to_owned();
    }
    let mut marked = text.to_owned();
    for (start, end) in directive_spans(text).into_iter().rev() {
        if start <= end && end <= marked.len() {
            marked.replace_range(start..end, "\0");
        }
    }
    while let Some(position) = marked.find('\0') {
        let mut start = position;
        while start > 0 && marked.as_bytes().get(start.saturating_sub(1)) == Some(&b'\n') {
            start = start.saturating_sub(1);
        }
        let mut end = position.saturating_add(1);
        while marked.as_bytes().get(end) == Some(&b'\n') {
            end = end.saturating_add(1);
        }
        let newline_count = marked
            .get(start..end)
            .unwrap_or_default()
            .bytes()
            .filter(|byte| *byte == b'\n')
            .count()
            .min(2);
        marked.replace_range(start..end, &"\n".repeat(newline_count));
    }
    marked
}

fn pending_directive_start(text: &str) -> Option<usize> {
    let mut pending = None;
    for (opener, closer) in [("![", ")"), ("<img", ">"), ("[[", "]]")] {
        if let Some(start) = text.rfind(opener)
            && !text
                .get(start.saturating_add(opener.len())..)
                .is_some_and(|tail| tail.contains(closer))
        {
            pending = Some(pending.map_or(start, |current: usize| current.min(start)));
        }
    }
    for marker in [
        "MEDIA:",
        "[[audio_as_voice]]",
        "[[as_document]]",
        "![",
        "<img",
    ] {
        for prefix_len in 1..marker.len() {
            let prefix = marker.get(..prefix_len).unwrap_or_default();
            if text.ends_with(prefix) {
                let start = text.len().saturating_sub(prefix_len);
                pending = Some(pending.map_or(start, |current: usize| current.min(start)));
            }
        }
    }
    pending
}

fn clean_for_display(text: &str, interim: bool) -> String {
    let safe_end = if interim {
        pending_directive_start(text).unwrap_or(text.len())
    } else {
        text.len()
    };
    let without_media = strip_media_in_place(text.get(..safe_end).unwrap_or(text));
    let without_silence = without_media
        .strip_suffix("NO_REPLY")
        .map_or(without_media.as_str(), str::trim_end);
    redact_stream_text(without_silence, interim)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::assert_is_empty,
    clippy::too_many_lines
)]
mod tests {
    use super::*;

    fn identity(route: Option<&str>) -> TurnAuthorIdentity {
        TurnAuthorIdentity::routed(route.map(str::to_owned))
    }

    fn note_event(text: &str, note: Option<&str>) -> InboundEvent {
        let event = InboundEvent::text(text);
        match note {
            Some(note) => event.with_attachment_note(AdapterNote::new(note)),
            None => event,
        }
    }

    fn drive_share(content_type: &str) -> GoogleAttachment {
        GoogleAttachment::new(GoogleAttachmentSource::DriveFile, content_type)
            .with_content_name("Q3 plan")
    }

    #[test]
    fn hooks_name_the_live_actor_not_the_route_user() {
        for route in [None, Some("111")] {
            let parent = identity(route);
            let turn = GatewayTurnContext {
                actor_id: Some("333".to_owned()),
                opener_actor_id: Some("111".to_owned()),
                borrowed_sender: false,
            };
            assert_eq!(hook_sender_id(&parent, Some(&turn), false), "333");
            assert_eq!(hook_sender_id(&parent, Some(&turn), true), "111");
            assert_eq!(borrowed_sender(&parent, Some(&turn)), "1");
        }
        for pinned in ["333", ""] {
            let child = TurnAuthorIdentity {
                route_user_id: None,
                inherited_sender_id: Some(pinned.to_owned()),
            };
            assert_eq!(hook_sender_id(&child, None, false), pinned);
        }
    }

    #[test]
    fn an_unbound_agent_uses_its_route_identity() {
        assert_eq!(hook_sender_id(&identity(Some("111")), None, false), "111");
        assert_eq!(hook_sender_id(&identity(None), None, false), "");
        assert_eq!(turn_requester(None, false), None);
    }

    #[test]
    fn a_borrowed_sender_is_known_nobody_even_for_an_opener() {
        let parent = identity(Some("111"));
        let turn = GatewayTurnContext {
            actor_id: Some("333".to_owned()),
            opener_actor_id: Some("111".to_owned()),
            borrowed_sender: true,
        };
        assert_eq!(hook_sender_id(&parent, Some(&turn), false), "");
        assert_eq!(hook_sender_id(&parent, Some(&turn), true), "");
        assert_eq!(borrowed_sender(&parent, Some(&turn)), "1");
    }

    #[test]
    fn delegated_children_report_the_spawning_turn_sender() {
        for (parent, expected) in [
            (identity(Some("person-1")), "person-1"),
            (
                TurnAuthorIdentity {
                    route_user_id: None,
                    inherited_sender_id: Some("person-1".to_owned()),
                },
                "person-1",
            ),
            (identity(None), ""),
        ] {
            let delegated = inherit_delegated_sender(&parent, None, None, false);
            assert_eq!(delegated.start_sender_id, expected);
            assert_eq!(delegated.inherited_sender_id, expected);
            let child = TurnAuthorIdentity {
                route_user_id: None,
                inherited_sender_id: Some(delegated.inherited_sender_id),
            };
            assert_eq!(hook_sender_id(&child, None, false), expected);
            assert_eq!(child.route_user_id, None);
        }
    }

    #[test]
    fn an_explicit_requester_beats_a_cached_parent_and_stays_in_its_profile() {
        let parent = identity(Some("person-1"));
        for (asked_by, crosses, start_sender, child_sender) in [
            ("person-2", false, "person-2", "person-2"),
            ("", false, "", ""),
            ("person-1", true, "person-1", ""),
        ] {
            let delegated = inherit_delegated_sender(&parent, None, Some(asked_by), crosses);
            assert_eq!(delegated.start_sender_id, start_sender);
            assert_eq!(delegated.inherited_sender_id, child_sender);
            let grandchild = inherit_delegated_sender(
                &TurnAuthorIdentity {
                    route_user_id: None,
                    inherited_sender_id: Some(delegated.inherited_sender_id),
                },
                None,
                None,
                false,
            );
            assert_eq!(grandchild.inherited_sender_id, child_sender);
        }
    }

    #[test]
    fn old_resume_records_fall_back_to_route_but_new_empty_sender_is_pinned() {
        assert_eq!(resumed_sender(None, Some("111")), "111");
        assert_eq!(resumed_sender(Some(""), Some("111")), "");
        assert_eq!(resumed_sender(None, None), "");
    }

    #[test]
    fn request_context_row_is_stable_until_the_projection_replaces_it() {
        let first = MessageRow::new(1, MessageRole::User, "first");
        let assistant = MessageRow::new(2, MessageRole::Assistant, "answer");
        let last = MessageRow::new(3, MessageRole::User, "last");
        let mut projection = RequestContextProjection::new(Some("turn-1"));
        let rows = vec![first.clone(), assistant.clone(), last.clone()];
        assert_eq!(projection.request_context_row(&rows, true), Some(2));
        let reordered = vec![last.clone(), assistant.clone(), first.clone()];
        assert_eq!(projection.request_context_row(&reordered, true), Some(0));
        assert_eq!(projection.request_context_row(&reordered, false), None);
        let replacement = vec![assistant.clone(), first.clone()];
        assert_eq!(projection.request_context_row(&replacement, true), Some(1));
        assert_eq!(projection.request_context_row(&[assistant], true), None);
    }

    #[test]
    fn request_context_requires_a_real_turn_uid_and_user_row() {
        let user = MessageRow::new(1, MessageRole::User, "question");
        let mut no_uid = RequestContextProjection::new(None::<String>);
        assert_eq!(
            no_uid.request_context_row(std::slice::from_ref(&user), true),
            None
        );
        let mut projection = RequestContextProjection::new(Some("turn"));
        let assistant = MessageRow::new(2, MessageRole::Assistant, "answer");
        assert_eq!(projection.request_context_row(&[assistant], true), None);
        assert_eq!(projection.request_context_row(&[], true), None);
    }

    #[test]
    fn automatic_shared_wakes_hide_a_borrowed_speaker_but_keep_routing() {
        let shared = RouteShape {
            is_dm: false,
            has_thread: true,
            shared_session: false,
        };
        let private = RouteShape {
            is_dm: true,
            has_thread: false,
            shared_session: false,
        };
        for (shape, requester, inherited, expected) in [
            (shared, None, false, true),
            (shared, Some("111"), false, false),
            (shared, Some("111"), true, true),
            (private, None, false, false),
        ] {
            let result = snapshot_automation(
                shape,
                RouteKeySettings::default(),
                requester,
                inherited,
                Some("111"),
            );
            assert_eq!(result.borrowed_sender, expected);
            assert_eq!(result.route_user_id.as_deref(), Some("111"));
        }
    }

    #[test]
    fn route_sharing_honors_flat_and_thread_per_user_settings() {
        let group = RouteShape {
            is_dm: false,
            has_thread: false,
            shared_session: false,
        };
        let thread = RouteShape {
            has_thread: true,
            ..group
        };
        assert!(!is_shared_multi_user_route(
            group,
            RouteKeySettings::default()
        ));
        assert!(is_shared_multi_user_route(
            thread,
            RouteKeySettings::default()
        ));
        let per_user = RouteKeySettings {
            group_sessions_per_user: true,
            thread_sessions_per_user: true,
        };
        assert!(!is_shared_multi_user_route(thread, per_user));
        let forced = RouteShape {
            shared_session: true,
            ..thread
        };
        assert!(is_shared_multi_user_route(forced, per_user));
    }

    #[test]
    fn folded_results_name_nobody_when_two_people_contributed() {
        assert!(!folded_completion_borrows_sender(
            false,
            Some("111"),
            Some("111")
        ));
        assert!(!folded_completion_borrows_sender(false, Some("111"), None));
        assert!(folded_completion_borrows_sender(
            false,
            Some("111"),
            Some("333")
        ));
        assert!(folded_completion_borrows_sender(
            true,
            Some("111"),
            Some("111")
        ));
        assert!(!folded_completion_borrows_sender(false, None, Some("333")));
    }

    #[test]
    fn attachment_note_is_appended_after_user_words_without_mutating_them() {
        for text in ["", "summarise this"] {
            let event = note_event(text, Some("adapter-only"));
            let expected = if text.is_empty() {
                "adapter-only".to_owned()
            } else {
                format!("{text}\n\nadapter-only")
            };
            assert_eq!(event.agent_turn_text(), expected);
            assert_eq!(event.text, text);
            assert!(event.is_adapter_note("adapter-only"));
            assert!(!event.is_adapter_note(text));
        }
    }

    #[test]
    fn a_note_alone_never_answers_a_pending_prompt_or_joins_a_turn() {
        let note = note_event("", Some("adapter-only"));
        assert!(!note.answers_pending_text_prompt());
        assert!(!note.is_text_only());
        assert!(!note.can_join_running_turn());
        let typed = note_event("also this", Some("adapter-only"));
        assert!(typed.answers_pending_text_prompt());
        assert!(!typed.can_join_running_turn());
        let plain = note_event("also this", None);
        assert!(plain.can_join_running_turn());
    }

    #[test]
    fn joined_messages_keep_every_note_and_downloaded_file() {
        for (first_note, second_note, expected) in [
            (Some("first note"), None, "first note"),
            (None, Some("second note"), "second note"),
            (
                Some("first note"),
                Some("second note"),
                "first note\n\nsecond note",
            ),
        ] {
            let first = note_event("one", first_note);
            let second = note_event("two", second_note);
            let mut joined = first.clone();
            joined.absorb(&second);
            assert_eq!(
                joined.text.split_whitespace().collect::<Vec<_>>(),
                ["one", "two"]
            );
            assert_eq!(
                joined.attachment_note.as_ref().map(AdapterNote::as_str),
                Some(expected)
            );

            let mut merged = InboundEvent::text("one");
            let mut media = InboundEvent::text("two");
            media.message_type = MessageType::Document;
            media.media_urls = vec!["cache/report.pdf".to_owned()];
            media.media_types = vec!["application/pdf".to_owned()];
            media.attachment_note = Some(AdapterNote::new("second note"));
            merged.attachment_note = Some(AdapterNote::new("first note"));
            merged.absorb(&media);
            assert_eq!(merged.media_urls, ["cache/report.pdf"]);
            assert_eq!(
                merged.attachment_note.as_ref().map(AdapterNote::as_str),
                Some("first note\n\nsecond note")
            );
        }
    }

    #[test]
    fn queued_note_survives_durable_snapshot_and_queue_commands() {
        let event = note_event("look", Some("adapter-only"));
        let snapshot = event.native_snapshot();
        let encoded = serde_json::to_value(&snapshot).unwrap();
        assert_eq!(encoded["attachment_note"], "adapter-only");
        let restored = snapshot.restore();
        assert_eq!(restored.text, "look");
        assert_eq!(
            restored.attachment_note.as_ref().map(AdapterNote::as_str),
            Some("adapter-only")
        );

        let ordinary = note_event("look", None).native_snapshot();
        let ordinary_json = serde_json::to_value(ordinary).unwrap();
        assert!(ordinary_json.get("attachment_note").is_none());
        let queued = queued_turn_event(&note_event("/queue later", Some("adapter-only")), "later");
        assert_eq!(queued.text, "later");
        assert_eq!(
            queued.attachment_note.as_ref().map(AdapterNote::as_str),
            Some("adapter-only")
        );
    }

    #[test]
    fn commands_read_only_the_users_typed_arguments() {
        for (text, expected) in [
            ("/title Q3", "Q3"),
            ("Q3", "Q3"),
            ("/setup-files start", "start"),
        ] {
            let event = note_event(text, Some("adapter-only"));
            if text.starts_with('/') {
                assert_eq!(event.command_args(), expected);
            } else {
                assert_eq!(event.text, expected);
            }
            assert!(!event.command_args().contains("adapter-only"));
        }
    }

    #[test]
    fn drive_picker_notes_distinguish_upload_and_export() {
        for (content_type, ask) in [
            ("image/png", "upload the file into the chat"),
            ("application/vnd.google-apps.document", "export it"),
        ] {
            let event = google_chat_event(
                "",
                &[(drive_share(content_type), AttachmentDownload::Undelivered)],
            );
            assert!(event.media_urls.is_empty());
            assert_eq!(event.text, "");
            let note = event
                .attachment_note
                .as_ref()
                .map_or("", AdapterNote::as_str);
            assert!(note.contains("Google Drive file \"Q3 plan\""));
            assert!(note.contains(ask));
        }
    }

    #[test]
    fn uploaded_failure_and_drive_share_use_the_right_note_shape() {
        let uploaded =
            GoogleAttachment::new(GoogleAttachmentSource::UploadedContent, "application/pdf")
                .with_content_name("report.pdf")
                .with_resource_name("resource-1");
        assert_eq!(
            undelivered_attachment_note(&uploaded).as_str(),
            "[The user attempted to send \"report.pdf\" but it could not be downloaded.]"
        );
        let drive_with_resource =
            GoogleAttachment::new(GoogleAttachmentSource::DriveFile, "image/png")
                .with_resource_name("resource-1");
        assert!(
            undelivered_attachment_note(&drive_with_resource)
                .as_str()
                .contains("attempted to send")
        );
    }

    #[test]
    fn attachment_names_are_json_quoted_inside_notes() {
        let attachment = GoogleAttachment::new(GoogleAttachmentSource::DriveFile, "image/png")
            .with_content_name("line one\n\"quoted\"");
        assert_eq!(
            undelivered_attachment_note(&attachment).as_str(),
            "[The user shared Google Drive file \"line one\\n\\\"quoted\\\"\", but it was not downloaded: this app can't open files shared from Google Drive. Ask them to upload the file into the chat instead (paste or drag it in).]"
        );
    }

    #[test]
    fn one_failed_file_does_not_change_the_file_that_arrived() {
        let pdf = GoogleAttachment::new(GoogleAttachmentSource::UploadedContent, "application/pdf")
            .with_content_name("report.pdf")
            .with_resource_name("resource-1");
        let arrived = AttachmentDownload::Downloaded {
            local_path: "cache/report.pdf".to_owned(),
            mime_type: "application/pdf".to_owned(),
        };
        let failed = AttachmentDownload::Undelivered;
        for attachments in [
            vec![
                (drive_share("image/png"), failed.clone()),
                (pdf.clone(), arrived.clone()),
            ],
            vec![
                (pdf.clone(), arrived.clone()),
                (drive_share("image/png"), failed.clone()),
            ],
        ] {
            let event = google_chat_event("", &attachments);
            assert_eq!(event.message_type, MessageType::Document);
            assert_eq!(event.text, "");
            assert_eq!(event.media_urls, ["cache/report.pdf"]);
            assert_eq!(event.media_types, ["application/pdf"]);
            assert!(
                event
                    .attachment_note
                    .as_ref()
                    .map_or("", AdapterNote::as_str)
                    .contains("Q3 plan")
            );
        }
    }

    #[test]
    fn editor_mime_matching_is_exact() {
        for mime in [
            "application/vnd.google-apps.document",
            "application/vnd.google-apps.spreadsheet",
            "application/vnd.google-apps.presentation",
            "application/vnd.google-apps.drawing",
        ] {
            assert!(
                undelivered_attachment_note(&drive_share(mime))
                    .as_str()
                    .contains("export it")
            );
        }
        assert!(
            !undelivered_attachment_note(&drive_share("application/vnd.google-apps.documentx"))
                .as_str()
                .contains("export it")
        );
        assert!(
            !undelivered_attachment_note(&drive_share("application/vnd.google-apps.folder"))
                .as_str()
                .contains("export it")
        );
    }

    const CODE: &str = "Run `pip install foo`, then:\n\n```python\nif one:\n    print('two')\n    done()\n\n\nprint('three')\n```\n\nThat is all.";

    fn run_turn(segments: &[&str], final_text: &str) -> GrowOnlyStream {
        let mut stream = GrowOnlyStream::new();
        for (index, segment) in segments.iter().enumerate() {
            if index > 0 {
                stream.on_segment_break();
            }
            for chunk in segment.as_bytes().chunks(7) {
                stream.on_delta(std::str::from_utf8(chunk).unwrap());
            }
        }
        let _disposition = stream.finish(final_text);
        stream
    }

    fn secret_key() -> String {
        format!("{}-{}", "sk", "Ab9".repeat(12))
    }

    fn redacted_key() -> String {
        format!("{}-Ab9...9Ab9", "sk")
    }

    #[test]
    fn every_grow_only_case_shows_the_reply_exactly_once() {
        let secret = secret_key();
        let secret_segment = format!("\n\nIt is {secret} here.");
        let secret_final = format!("It is {secret} here.");
        let secret_shown = format!("On it.\n\nIt is {} here.", redacted_key());
        let fixed = CODE.replace("    done()", "done()");
        let cases = vec![
            (
                vec![format!("{CODE}\n")],
                CODE.to_owned(),
                CODE.to_owned(),
                true,
            ),
            (
                vec![format!("{CODE}\n\nMEDIA:/tmp/a.pdf")],
                format!("{CODE}\n\nMEDIA:/tmp/a.pdf"),
                CODE.to_owned(),
                true,
            ),
            (
                vec!["I will check.".to_owned(), "\n\nIt is 42.".to_owned()],
                "It is 42.\n\n(checked)".to_owned(),
                "I will check.\n\nIt is 42.\n\n(checked)".to_owned(),
                true,
            ),
            (
                vec![
                    "On it.".to_owned(),
                    "\n\nHere:\n\nMEDIA:/tmp/a.pdf\n\nSee it.".to_owned(),
                ],
                "Here:\n\nMEDIA:/tmp/a.pdf\n\nSee it.".to_owned(),
                "On it.\n\nHere:\n\nSee it.".to_owned(),
                true,
            ),
            (
                vec![
                    "On it.".to_owned(),
                    "\n\n[[audio_as_voice]]\nIt is ready.".to_owned(),
                ],
                "[[audio_as_voice]]\nIt is ready.".to_owned(),
                "On it.\n\nIt is ready.".to_owned(),
                true,
            ),
            (
                vec!["On it.".to_owned(), secret_segment],
                secret_final.clone(),
                secret_shown,
                true,
            ),
            (
                vec!["Please wait for\n\nThis is new.".to_owned()],
                "This is new.".to_owned(),
                "Please wait for\n\nThis is new.".to_owned(),
                true,
            ),
            (
                vec![
                    "On it.".to_owned(),
                    "\n\nIt is 42.".to_owned(),
                    String::new(),
                ],
                "It is 42.".to_owned(),
                "On it.\n\nIt is 42.".to_owned(),
                true,
            ),
            (
                vec!["It is 42.\n".to_owned(), String::new()],
                "It is 42.".to_owned(),
                "It is 42.".to_owned(),
                true,
            ),
            (
                vec!["On it.".to_owned(), String::new()],
                "It is 42.".to_owned(),
                "On it.\n\nIt is 42.".to_owned(),
                true,
            ),
            (
                vec!["It is cancelled.\n\nOK".to_owned()],
                "OK, it is on.".to_owned(),
                "It is cancelled.\n\nOK".to_owned(),
                false,
            ),
            (vec![CODE.to_owned()], fixed.clone(), CODE.to_owned(), false),
        ];

        for (segments, final_text, shown, in_bubble) in cases {
            let references = segments.iter().map(String::as_str).collect::<Vec<_>>();
            let stream = run_turn(&references, &final_text);
            assert_eq!(
                stream.closed_bubbles(),
                &[shown],
                "segments={segments:?}, final={final_text}"
            );
            if in_bubble {
                assert!(
                    stream.gateway_final_text().is_none(),
                    "segments={segments:?}"
                );
            } else {
                assert_eq!(
                    stream.gateway_final_text(),
                    Some(final_text.as_str()),
                    "segments={segments:?}"
                );
            }
            assert_eq!(
                stream.grow_only_final_shown(&final_text),
                in_bubble,
                "segments={segments:?}"
            );
            assert_eq!(
                stream.final_response_sent(),
                in_bubble,
                "segments={segments:?}"
            );
            let mut bubble_prefix = String::new();
            for frame in stream.frames() {
                if frame.finalize {
                    assert!(frame.text.starts_with(&bubble_prefix));
                    bubble_prefix.clear();
                } else {
                    assert!(
                        frame.text.starts_with(&bubble_prefix),
                        "non-growing frame: {frame:?}"
                    );
                    bubble_prefix.clone_from(&frame.text);
                }
            }
            if !in_bubble {
                assert!(!stream.final_content_delivered());
            }
        }
        assert!(!fixed.is_empty());
        assert!(!secret_final.contains(&redacted_key()));
    }

    #[test]
    fn a_turn_without_text_has_no_placeholder_and_no_final_delivery() {
        let stream = run_turn(&[], "");
        assert!(stream.frames().is_empty());
        assert!(stream.closed_bubbles().is_empty());
        assert!(stream.gateway_final_text().is_none());
        assert!(!stream.final_content_delivered());
        assert!(!stream.final_response_sent());
    }

    #[test]
    fn prompt_and_silence_closes_do_not_become_a_new_final() {
        for prompt in ["approval", "clarify", "silence"] {
            let mut stream = GrowOnlyStream::new();
            stream.on_delta("\n\nI will check.");
            if prompt == "silence" {
                stream.on_segment_break();
                stream.on_delta("NO_REPLY");
            } else {
                stream.close_for_approval_prompt(prompt == "clarify");
                stream.on_delta("\n\nAll done.");
            }
            let final_text = if prompt == "silence" {
                "NO_REPLY"
            } else {
                "All done."
            };
            let _disposition = stream.finish(final_text);
            let expected_bubbles = if prompt == "clarify" {
                vec!["I will check.".to_owned(), "All done.".to_owned()]
            } else {
                vec!["I will check.".to_owned()]
            };
            assert_eq!(stream.closed_bubbles(), expected_bubbles, "{prompt}");
            if prompt == "approval" {
                assert_eq!(stream.gateway_final_text(), Some("All done."));
            } else {
                assert!(stream.gateway_final_text().is_none(), "{prompt}");
            }
            assert_eq!(
                stream.final_response_sent(),
                prompt == "clarify",
                "{prompt}"
            );
            for frame in stream.frames() {
                assert!(!frame.text.starts_with('\n'), "{prompt}");
            }
        }
    }

    #[test]
    fn one_transport_gate_ignores_rewrites_and_repeats_last_text_on_close() {
        let mut stream = GrowOnlyStream::new();
        stream.on_delta("first");
        stream.on_delta(" replacement");
        assert_eq!(
            stream.frames().last().map(|frame| frame.text.as_str()),
            Some("first replacement")
        );
        let _result = stream.finish("another answer");
        assert_eq!(stream.closed_bubbles(), &["first replacement"]);
        assert_eq!(stream.gateway_final_text(), Some("another answer"));
        assert!(!stream.final_content_delivered());
        assert!(!stream.grow_only_final_shown("another answer"));
    }

    #[test]
    fn grow_only_media_cleanup_preserves_code_blank_lines() {
        let input = format!("{CODE}\n\nMEDIA:/tmp/a.pdf");
        assert_eq!(clean_for_display(&input, false), format!("{CODE}\n\n"));
        assert_eq!(
            strip_media_in_place("before\n\n\ninside\n\n[[as_document]]\n\nafter"),
            "before\n\n\ninside\n\nafter"
        );
    }

    #[test]
    fn interim_secret_holding_never_shows_a_partial_credential() {
        let key = secret_key();
        let mut stream = GrowOnlyStream::new();
        for chunk in key.as_bytes().chunks(5) {
            let text = std::str::from_utf8(chunk).unwrap();
            stream.on_delta(text);
            assert!(
                stream
                    .frames()
                    .iter()
                    .all(|frame| !frame.text.contains(&key))
            );
        }
        stream.on_delta(" done");
        let _result = stream.finish(&format!("{key} done"));
        assert!(
            stream
                .closed_bubbles()
                .iter()
                .all(|bubble| !bubble.contains(&key))
        );
        assert_eq!(
            stream.closed_bubbles(),
            &[format!("{} done", redacted_key())]
        );
    }

    #[test]
    fn identity_attachment_and_stream_debug_output_is_redacted() {
        let turn = TurnAuthorIdentity {
            route_user_id: Some("private-route".to_owned()),
            inherited_sender_id: Some("private-sender".to_owned()),
        };
        let delegated = DelegatedSender {
            start_sender_id: "private-sender".to_owned(),
            inherited_sender_id: "private-sender".to_owned(),
        };
        let event = note_event("private words", Some("private note"));
        let mut stream = GrowOnlyStream::new();
        stream.on_delta("private stream");
        for debug in [
            format!("{turn:?}"),
            format!("{delegated:?}"),
            format!("{event:?}"),
            format!("{stream:?}"),
        ] {
            assert!(!debug.contains("private-route"), "{debug}");
            assert!(!debug.contains("private-sender"), "{debug}");
            assert!(!debug.contains("private words"), "{debug}");
            assert!(!debug.contains("private note"), "{debug}");
            assert!(!debug.contains("private stream"), "{debug}");
        }
    }
}
