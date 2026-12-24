//! Plugin platform declarations, owner-scoped access checks, and delivery contracts.
//!
//! All environment names are declarations, never values. `required_env` starts
//! empty and is validated against the manifest explicitly; a manifest-wide tool
//! credential is never inherited by a chat platform. Platform callbacks retain
//! their connection owner's profile. A permanent refusal settles as abandoned,
//! and a resumed receipt accumulates every known visible part and message ID.

#![allow(clippy::struct_excessive_bools)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hermes_core::{HermesError, HermesResult};

use crate::plugin_sdk_owner::{OwnerProfilePolicy, ProfileCaller};

fn validate_env_name(name: &str) -> bool {
    let mut characters = name.chars();
    characters.next().is_some_and(|first| {
        first.is_ascii_uppercase()
            && characters.all(|character| {
                character.is_ascii_uppercase() || character.is_ascii_digit() || character == '_'
            })
    })
}

/// Maximum UTF-8 byte length of one shared environment prefix, matching the
/// manifest's environment-name bound.
const MAX_SHARED_ENV_PREFIX_BYTES: usize = 128;

/// Dashboard presentation for a platform declaration.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlatformDashboard {
    /// Optional title replacement.
    pub label: String,
    /// Explanation shown beside the platform.
    pub description: String,
    /// Setup documentation URL.
    pub docs_url: String,
    /// Environment names shown first, in declaration order.
    pub env_vars: Vec<String>,
}

/// A validated rule for one environment value, without storing that value.
#[derive(Clone)]
pub struct PlatformEnvRule {
    /// User-facing explanation of a refused value.
    pub message: String,
    check: Arc<dyn Fn(&str) -> bool + Send + Sync>,
}

impl PlatformEnvRule {
    /// Bind a validation predicate and its user-facing message.
    pub fn new(
        message: impl Into<String>,
        check: impl Fn(&str) -> bool + Send + Sync + 'static,
    ) -> Self {
        Self {
            message: message.into(),
            check: Arc::new(check),
        }
    }

    /// Whether `value` passes. The value is neither retained nor logged.
    pub fn accepts(&self, value: &str) -> bool {
        (self.check)(value)
    }
}

impl fmt::Debug for PlatformEnvRule {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PlatformEnvRule")
            .field("message", &self.message)
            .finish_non_exhaustive()
    }
}

/// Conditions under which standalone sends are permitted.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SendPolicy {
    /// Whether media sends use this sender.
    pub media: bool,
    /// Whether all sends use this sender.
    pub all_sends: bool,
    /// Whether files can carry captions.
    pub captionable: bool,
    /// Whether sends are allowed while the platform is disabled; needs `all_sends`.
    pub while_disabled: bool,
    /// Maximum text size; zero uses the platform traits.
    pub max_length: usize,
    /// Whether text-only sends pass directly to the standalone sender.
    pub text_direct: bool,
}

impl SendPolicy {
    /// Validate cross-field dependencies.
    pub fn validate(&self) -> HermesResult<()> {
        if self.captionable && !(self.media || self.all_sends) {
            return Err(HermesError::Validation(
                "captionable needs media or all_sends".to_owned(),
            ));
        }
        if self.while_disabled && !self.all_sends {
            return Err(HermesError::Validation(
                "while_disabled needs all_sends".to_owned(),
            ));
        }
        if self.text_direct && !(self.media || self.all_sends) {
            return Err(HermesError::Validation(
                "text_direct needs media or all_sends".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Transport traits declared by a plugin platform.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlatformTraits {
    /// Maximum text size, zero for core's default.
    pub max_message_length: usize,
    /// Whether the transport splits long messages itself.
    pub splits_long_messages: bool,
    /// Whether sent messages can be edited.
    pub supports_message_editing: bool,
    /// Typed slash-command prefix.
    pub command_prefix: String,
    /// Whether message replies must anchor their thread parent.
    pub thread_reply_anchor: bool,
    /// Whether voice notes require conversion to Ogg/Opus.
    pub opus_voice: bool,
    /// Optional `(setting, default)` port listener.
    pub listen_port: Option<(String, u16)>,
    /// Whether chats render fenced code blocks.
    pub supports_code_blocks: bool,
    /// Whether the next inbound read waits for dispatch to finish.
    pub serial_receive_loop: bool,
    /// Whether the default listener serves other profiles under `/p/<profile>/`.
    pub serves_profile_prefix: bool,
}

/// Complete declarative portion of a plugin platform.
#[derive(Debug, Clone)]
pub struct PlatformDeclaration {
    /// Lowercase platform identifier.
    pub name: String,
    /// Human-readable display label.
    pub label: String,
    /// Whether access-policy callbacks are declared.
    pub access_policy: bool,
    /// Whether allowlist comparisons ignore case.
    pub access_policy_case_insensitive: bool,
    /// Whether `*` in an allowlist matches every ID.
    pub access_policy_wildcard: bool,
    /// Environment variables the platform setup needs. Empty by default.
    pub required_env: Vec<String>,
    /// Environment variables that enable the platform when non-empty.
    pub env_enable_credentials: Vec<String>,
    /// Value checks and refusal messages by variable name.
    pub env_value_rules: BTreeMap<String, PlatformEnvRule>,
    /// Shared prefixes retained by profile cloning while the platform is off.
    pub shared_env_prefixes: Vec<String>,
    /// Instructions for installing a missing transport dependency.
    pub install_hint: String,
    /// Dashboard card declaration.
    pub dashboard: Option<PlatformDashboard>,
    /// Standalone-send policy.
    pub send_policy: Option<SendPolicy>,
    /// Transport traits.
    pub traits: PlatformTraits,
    /// Names of environment fields declared by this platform.
    pub named_env_fields: Vec<String>,
}

impl PlatformDeclaration {
    /// Construct a declaration with no required credentials.
    pub fn new(name: &str, label: &str) -> HermesResult<Self> {
        if name.is_empty()
            || !name.chars().all(|character| {
                character.is_ascii_lowercase()
                    || character.is_ascii_digit()
                    || matches!(character, '_' | '-')
            })
            || !name.starts_with(|character: char| character.is_ascii_lowercase())
            || label.trim().is_empty()
        {
            return Err(HermesError::Validation(
                "expected a lowercase platform name and a display label".to_owned(),
            ));
        }
        Ok(Self {
            name: name.to_owned(),
            label: label.to_owned(),
            access_policy: false,
            access_policy_case_insensitive: false,
            access_policy_wildcard: false,
            required_env: Vec::new(),
            env_enable_credentials: Vec::new(),
            env_value_rules: BTreeMap::new(),
            shared_env_prefixes: Vec::new(),
            install_hint: String::new(),
            dashboard: None,
            send_policy: None,
            traits: PlatformTraits::default(),
            named_env_fields: Vec::new(),
        })
    }

    /// Every environment name this declaration can probe, across all fields.
    fn env_names(&self) -> impl Iterator<Item = &str> {
        self.required_env
            .iter()
            .chain(&self.env_enable_credentials)
            .chain(self.env_value_rules.keys())
            .chain(self.named_env_fields.iter())
            .chain(self.dashboard.iter().flat_map(|card| card.env_vars.iter()))
            .map(String::as_str)
    }

    /// Validate all declarations and require every platform credential in the manifest.
    pub fn validate(&self, manifest_requires_env: &BTreeSet<String>) -> HermesResult<()> {
        if (self.access_policy_case_insensitive || self.access_policy_wildcard)
            && !self.access_policy
        {
            return Err(HermesError::Validation(
                "access policy matching options need access_policy".to_owned(),
            ));
        }
        for name in self.env_names() {
            if !validate_env_name(name) {
                return Err(HermesError::Validation(format!(
                    "'{name}' is not an environment variable name"
                )));
            }
        }
        for name in self.env_names() {
            if !manifest_requires_env.contains(name) {
                return Err(HermesError::Security(format!(
                    "platform credential '{name}' is not declared by the plugin manifest"
                )));
            }
        }
        for prefix in &self.shared_env_prefixes {
            if prefix.len() < 3
                || prefix.len() > MAX_SHARED_ENV_PREFIX_BYTES
                || !prefix.ends_with('_')
                || !validate_env_name(prefix.trim_end_matches('_'))
            {
                return Err(HermesError::Validation(
                    "shared environment prefixes must end with '_' after a variable name"
                        .to_owned(),
                ));
            }
            if crate::plugin_sdk::RESERVED_HOST_ENV_PREFIXES
                .iter()
                .any(|reserved| prefix.starts_with(reserved))
            {
                return Err(HermesError::Security(format!(
                    "shared environment prefix '{prefix}' belongs to a reserved host family"
                )));
            }
        }
        if let Some(policy) = &self.send_policy {
            policy.validate()?;
        }
        Ok(())
    }

    /// Return only this platform's declared required names, never manifest-wide fallback.
    pub fn required_env_names(
        &self,
        manifest_requires_env: &BTreeSet<String>,
    ) -> HermesResult<Vec<String>> {
        self.validate(manifest_requires_env)?;
        Ok(self.required_env.clone())
    }

    /// Whether at least one enablement credential has a non-empty value.
    pub fn enabled_by_env(&self, values: &BTreeMap<String, String>) -> bool {
        self.env_enable_credentials
            .iter()
            .any(|name| values.get(name).is_some_and(|value| !value.is_empty()))
    }

    /// Evaluate `config_connected`; callback failure is not connected, never an outage for every platform.
    pub fn config_connected<E>(&self, check: impl FnOnce() -> Result<bool, E>) -> bool {
        check().unwrap_or(false)
    }

    /// Whether these settings open a listener when `listen_port` is declared.
    pub fn binds_port(&self, setting_opens_port: Option<&str>, configured: bool) -> bool {
        self.traits
            .listen_port
            .as_ref()
            .is_some_and(|(setting, _)| setting_opens_port == Some(setting.as_str()) && configured)
    }
}

/// A chat kind, including forum channels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ChatKind {
    /// Direct message.
    #[default]
    Direct,
    /// Ordinary group.
    Group,
    /// Broadcast channel.
    Channel,
    /// Forum with threaded discussions.
    Forum,
}

/// Minimum inbound identity needed before attachments are downloaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inbound {
    /// Chat receiving the message.
    pub chat_id: String,
    /// Sender identity.
    pub user_id: String,
    /// Chat kind.
    pub chat_type: ChatKind,
    /// Optional alternate ID used by the platform's own access policy.
    pub acl_chat_id: Option<String>,
}

/// Access-list matching policy.
#[derive(Debug, Clone, Default)]
pub struct AccessPolicy {
    /// Whether a plugin declared its own policy.
    pub declared: bool,
    /// Whether every sender and chat is admitted.
    pub allow_all: bool,
    /// Sender allowlist for direct messages.
    pub dm_allow_from: BTreeSet<String>,
    /// Chat allowlist for groups and forums.
    pub group_allow_from: BTreeSet<String>,
    /// Case-insensitive entry comparison.
    pub case_insensitive: bool,
    /// Whether `*` admits everything.
    pub wildcard: bool,
}

impl AccessPolicy {
    fn matches(&self, entries: &BTreeSet<String>, target: &str) -> bool {
        if self.wildcard && entries.contains("*") {
            return true;
        }
        if self.case_insensitive {
            return entries
                .iter()
                .any(|entry| entry.to_lowercase() == target.to_lowercase());
        }
        entries.contains(target)
    }

    /// Whether a message may be dispatched into the gateway.
    ///
    /// An undeclared policy admits nothing, failing closed exactly like
    /// [`AccessPolicy::authorized`]; `allow_all` remains the explicit open form.
    pub fn admits(&self, message: &Inbound) -> bool {
        if !self.declared {
            return false;
        }
        if self.allow_all {
            return true;
        }
        match message.chat_type {
            ChatKind::Direct => self.matches(&self.dm_allow_from, &message.user_id),
            ChatKind::Group | ChatKind::Channel | ChatKind::Forum => self.matches(
                &self.group_allow_from,
                message.acl_chat_id.as_deref().unwrap_or(&message.chat_id),
            ),
        }
    }

    /// Core `authorized` check: an unknown pairing candidate is not authorized yet.
    pub fn authorized(&self, message: &Inbound) -> bool {
        self.declared && self.admits(message)
    }
}

/// One live connection whose callbacks must stay in the owner's profile.
#[derive(Debug)]
pub struct PlatformConnection {
    owner: OwnerProfilePolicy,
    access: AccessPolicy,
    connected: bool,
}

impl PlatformConnection {
    /// Capture the owning profile at connection creation.
    pub fn new(owner: OwnerProfilePolicy, access: AccessPolicy) -> Self {
        Self {
            owner,
            access,
            connected: true,
        }
    }

    /// Close this generation; every later dispatch or check fails closed.
    pub fn close(&mut self) {
        self.connected = false;
    }

    fn run<T>(
        &self,
        caller: &ProfileCaller,
        callback: impl FnOnce(&Path) -> HermesResult<T>,
    ) -> HermesResult<T> {
        if !self.connected {
            return Err(HermesError::Conflict(
                "this platform connection has closed".to_owned(),
            ));
        }
        let _ = self.owner.terminal(caller)?;
        callback(self.owner.owner())
    }

    /// Apply the access check before an attachment download, then run `dispatch` as the owner.
    pub fn dispatch<T>(
        &self,
        caller: &ProfileCaller,
        inbound: &Inbound,
        dispatch: impl FnOnce(&Path) -> HermesResult<T>,
    ) -> HermesResult<Option<T>> {
        self.run(caller, |home| {
            if !self.access.admits(inbound) {
                return Ok(None);
            }
            dispatch(home).map(Some)
        })
    }

    /// Early intake check, a Boolean form of the same policy used by dispatch.
    pub fn intake_allowed(&self, caller: &ProfileCaller, inbound: &Inbound) -> bool {
        self.run(caller, |_| Ok(self.access.admits(inbound)))
            .unwrap_or(false)
    }

    /// Authorization check, always evaluated in the connection owner's profile.
    pub fn authorized(&self, caller: &ProfileCaller, inbound: &Inbound) -> bool {
        self.run(caller, |_| Ok(self.access.authorized(inbound)))
            .unwrap_or(false)
    }
}

/// Explicit facts about the session sending an outbound message.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SenderFacts {
    /// Source platform, when any.
    pub origin: Option<String>,
    /// Session doing the send.
    pub origin_session_id: Option<String>,
    /// Whether a delegated child or its process is sending.
    pub delegated: bool,
}

/// Outbound message facts independent of ambient session variables.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Outbound {
    /// Destination chat.
    pub chat_id: String,
    /// Text to send.
    pub text: String,
    /// Optional reply target.
    pub reply_to: Option<String>,
    /// Whether markup must be omitted for this retry.
    pub plain_text: bool,
    /// Explicit sender facts.
    pub sender: SenderFacts,
}

/// Result returned by a plugin transport for one send attempt.
#[derive(Debug, Clone, PartialEq)]
pub struct Receipt {
    /// Whether this attempt succeeded.
    pub success: bool,
    /// Primary or newest message identifier.
    pub message_id: Option<String>,
    /// Message IDs this attempt delivered, including split parts.
    pub delivered_ids: Vec<String>,
    /// Error shown on a failed permanent or partial send.
    pub error: Option<String>,
    /// Requested retry delay in seconds.
    pub retry_after: Option<f64>,
    /// Text certainly visible, exactly as supplied to the transport.
    pub delivered_text: Option<String>,
    /// Whether delivery is uncertain even if the error sounds transient.
    pub uncertain: bool,
    /// Whether Hermes can know that no bytes left the process.
    pub never_sent: bool,
    /// Whether the transport waits for Hermes to settle the result.
    pub final_receipt: bool,
    /// Whether a file fell back to a link.
    pub link_fallback: bool,
    /// Whether the platform refused for good.
    pub permanent: bool,
    /// Token accepted by the resume transport for a partial send.
    pub resume_token: Option<String>,
}

impl Default for Receipt {
    fn default() -> Self {
        Self {
            success: false,
            message_id: None,
            delivered_ids: Vec::new(),
            error: None,
            retry_after: None,
            delivered_text: None,
            uncertain: false,
            never_sent: false,
            final_receipt: true,
            link_fallback: false,
            permanent: false,
            resume_token: None,
        }
    }
}

impl Receipt {
    /// A final failed receipt with an error.
    pub fn failure(error: &str) -> Self {
        Self {
            success: false,
            error: Some(error.to_owned()),
            final_receipt: true,
            ..Self::default()
        }
    }
}

/// Upper bound accepted for a transport's requested retry delay, in seconds.
///
/// One day, matching the repo's other retry caps, and far below the point where
/// `Duration::from_secs_f64` would overflow and panic.
const MAX_RETRY_AFTER_SECS: f64 = 86_400.0;

/// Whether `seconds` is a delay `Duration::from_secs_f64` accepts safely.
///
/// The value must be finite, signed positive (rejecting `-0.0`, whose comparison
/// with `0.0` is otherwise true), and at most `MAX_RETRY_AFTER_SECS`; every
/// negative, NaN, infinite, or oversized value maps to `None`.
fn sanitize_retry_after(seconds: f64) -> Option<f64> {
    (seconds.is_finite() && seconds.is_sign_positive() && seconds <= MAX_RETRY_AFTER_SECS)
        .then_some(seconds)
}

/// Normalized send outcome consumed by retry and settlement paths.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SendResult {
    /// Whether the send is complete or was taken over by the transport.
    pub success: bool,
    /// Newest message identifier.
    pub message_id: Option<String>,
    /// Failure text, absent after success.
    pub error: Option<String>,
    /// Whether a fresh whole-message send is allowed.
    pub retryable: bool,
    /// Delay before a resume or retry, in seconds; never negative, infinite,
    /// NaN, or above one day.
    pub retry_after: Option<f64>,
    /// Known visible prefix, absent when any earlier part's text is unknown.
    pub delivered_prefix: Option<String>,
    /// All known message IDs, in first-seen order.
    pub delivered_message_ids: Vec<String>,
    /// Other split message IDs besides the primary one.
    pub continuation_message_ids: Vec<String>,
    /// Whether a possibly visible part prevents whole-message replay.
    pub partial_overflow: bool,
    /// Whether delivery certainty is explicitly unavailable.
    pub delivery_uncertain: bool,
    /// Whether the platform outcome is ambiguous.
    pub ambiguous: bool,
    /// Whether no future attempt is allowed.
    pub permanent: bool,
    /// Opaque resume token.
    pub resume_token: Option<String>,
    /// Whether a file fell back to a link.
    pub link_fallback: bool,
}

impl SendResult {
    /// Whether core should stop all whole-message retries now.
    pub fn retry_is_final(&self) -> bool {
        self.permanent || (self.partial_overflow && !self.can_resume())
    }

    /// Whether a resume token and a visible partial send are available.
    pub fn can_resume(&self) -> bool {
        self.partial_overflow && self.resume_token.is_some()
    }

    /// Delay used by a resume transport, defaulting to one second.
    ///
    /// A stored delay that is negative, infinite, NaN, or above one day is
    /// discarded so it can never reach `Duration::from_secs_f64` and panic.
    pub fn resume_delay(&self) -> Option<f64> {
        if !self.can_resume() {
            return None;
        }
        Some(
            self.retry_after
                .and_then(sanitize_retry_after)
                .unwrap_or(1.0),
        )
    }
}

/// Convert one transport receipt without inferring verdicts from error text.
pub fn send_result(receipt: &Receipt) -> SendResult {
    let message_id = receipt
        .message_id
        .clone()
        .or_else(|| receipt.delivered_ids.last().cloned());
    let success = receipt.success || !receipt.final_receipt;
    let prefix = receipt.delivered_text.clone().unwrap_or_default();
    let prefix_empty = prefix.is_empty();
    let visible = !receipt.delivered_ids.is_empty() || !prefix_empty || receipt.uncertain;
    let partial_overflow = !success && visible;
    let permanent = !success && receipt.permanent;
    let retry_after = receipt.retry_after.and_then(sanitize_retry_after);
    let resume_token = (!success && visible && !receipt.permanent)
        .then(|| receipt.resume_token.clone())
        .flatten();
    SendResult {
        success,
        message_id: message_id.clone(),
        error: (!success).then(|| {
            receipt
                .error
                .clone()
                .unwrap_or_else(|| "The message was not sent".to_owned())
        }),
        retryable: !success
            && !visible
            && !receipt.permanent
            && (retry_after.is_some() || receipt.never_sent),
        retry_after: (!receipt.permanent).then_some(retry_after).flatten(),
        delivered_prefix: (partial_overflow && !prefix_empty).then_some(prefix),
        delivered_message_ids: receipt.delivered_ids.clone(),
        continuation_message_ids: receipt
            .delivered_ids
            .iter()
            .filter(|id| message_id.as_ref() != Some(*id))
            .cloned()
            .collect(),
        partial_overflow,
        delivery_uncertain: receipt.uncertain || !receipt.final_receipt || partial_overflow,
        ambiguous: receipt.uncertain,
        permanent,
        resume_token,
        link_fallback: receipt.link_fallback,
    }
}

/// Typed response from a resume transport.
#[derive(Debug, Clone, PartialEq)]
pub enum ResumeResponse {
    /// The next attempt returned a receipt.
    Receipt(Receipt),
    /// The rest cannot safely be sent or the transport call failed.
    Unavailable,
    /// The transport returned a value that was not a receipt.
    Invalid,
}

/// Accumulate one resume receipt over every previous visible part.
///
/// Transport exceptions and malformed responses map to `None`, preserving the
/// original partial failure for the delivery ledger rather than losing it.
pub fn resume_send(previous: &SendResult, response: ResumeResponse) -> Option<SendResult> {
    if !previous.can_resume() {
        return None;
    }
    let ResumeResponse::Receipt(receipt) = response else {
        return None;
    };
    let mut receipt = receipt;
    let mut ids = previous.delivered_message_ids.clone();
    ids.extend(previous.message_id.iter().cloned());
    ids.extend(receipt.delivered_ids.iter().cloned());
    ids.extend(receipt.message_id.iter().cloned());
    let mut seen = BTreeSet::new();
    receipt.delivered_ids = ids
        .into_iter()
        .filter(|id| !id.is_empty() && seen.insert(id.clone()))
        .collect();
    match &previous.delivered_prefix {
        Some(prefix) => {
            let made_progress = receipt.delivered_text.is_some()
                || !receipt.delivered_ids.is_empty()
                || receipt.message_id.is_some();
            receipt.delivered_text = if made_progress {
                receipt
                    .delivered_text
                    .as_ref()
                    .map(|text| format!("{prefix}{text}"))
            } else {
                Some(prefix.clone())
            };
        }
        None => receipt.delivered_text = None,
    }
    receipt.uncertain |= !receipt.success && previous.ambiguous;
    Some(send_result(&receipt))
}

/// Durable settlement state for one outbound obligation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeliverySettlement {
    /// Not started, so a plain redelivery is safe.
    Pending,
    /// An attempt crashed and may have been delivered.
    Attempting,
    /// A transient refusal can be retried later.
    Failed,
    /// Delivered and eligible for pruning.
    Delivered,
    /// Final refusal or exhausted retry boundary; never redeliver.
    Abandoned,
}

/// Minimal deterministic ledger of settlement decisions.
#[derive(Debug, Default)]
pub struct DeliveryLedger {
    states: BTreeMap<String, DeliverySettlement>,
}

impl DeliveryLedger {
    /// Record a settled send, refusing every future retry when `permanent` is set.
    pub fn settle(&mut self, obligation_id: &str, result: &SendResult) -> DeliverySettlement {
        let state = if result.success {
            DeliverySettlement::Delivered
        } else if result.permanent {
            DeliverySettlement::Abandoned
        } else if result.partial_overflow {
            DeliverySettlement::Attempting
        } else {
            DeliverySettlement::Failed
        };
        self.states.insert(obligation_id.to_owned(), state);
        state
    }

    /// An ordinary retryable failure, or a permanent refusal.
    pub fn settle_error(&mut self, obligation_id: &str, permanent: bool) -> DeliverySettlement {
        let state = if permanent {
            DeliverySettlement::Abandoned
        } else {
            DeliverySettlement::Failed
        };
        self.states.insert(obligation_id.to_owned(), state);
        state
    }

    /// Current state, pending when the ledger has no row yet.
    pub fn state(&self, obligation_id: &str) -> DeliverySettlement {
        self.states
            .get(obligation_id)
            .copied()
            .unwrap_or(DeliverySettlement::Pending)
    }

    /// Whether a timer, reconnect, restart, or cron may queue a fresh send.
    pub fn queue_for_reconnect(&self, obligation_id: &str) -> bool {
        matches!(
            self.state(obligation_id),
            DeliverySettlement::Pending
                | DeliverySettlement::Failed
                | DeliverySettlement::Attempting
        )
    }
}

/// A media attachment sent through an Opus-requiring platform.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceNote {
    /// Source file.
    pub source: PathBuf,
    /// Whether this is explicitly a voice note rather than plain audio.
    pub is_voice: bool,
}

/// Whether bytes begin an Ogg page whose first packet declares Opus.
pub fn is_ogg_opus(bytes: &[u8]) -> bool {
    if bytes.len() <= 27 || !bytes.starts_with(b"OggS") {
        return false;
    }
    let segments = usize::from(bytes[26]);
    let Some(start) = 27_usize.checked_add(segments) else {
        return false;
    };
    bytes
        .get(start..)
        .is_some_and(|packet| packet.starts_with(b"OpusHead"))
}

#[derive(Debug)]
struct ConvertedVoiceFile {
    path: Option<PathBuf>,
}

impl ConvertedVoiceFile {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    fn keep(mut self) {
        self.path = None;
    }
}

impl Drop for ConvertedVoiceFile {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Whether a conversion output is a private regular file that cannot alias the source.
///
/// The converter runs inside the plugin process, so its output is untrusted:
/// the caller's original file, a symlink to it, or a hardlink of it must never
/// reach the deleting [`ConvertedVoiceFile`] guard.
fn converted_copy_is_safe(source: &Path, copy: &Path) -> bool {
    if copy == source {
        return false;
    }
    let Ok(copy_metadata) = std::fs::symlink_metadata(copy) else {
        return false;
    };
    if !copy_metadata.file_type().is_file() {
        return false;
    }
    if let (Ok(source_canonical), Ok(copy_canonical)) =
        (std::fs::canonicalize(source), std::fs::canonicalize(copy))
        && source_canonical == copy_canonical
    {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let Ok(source_metadata) = std::fs::metadata(source)
            && (source_metadata.dev(), source_metadata.ino())
                == (copy_metadata.dev(), copy_metadata.ino())
        {
            return false;
        }
    }
    true
}

/// Convert before sending and remove the copy unless the transport took delivery over.
///
/// Failure to convert falls back to the original, exactly like an unavailable
/// ffmpeg. Send errors also remove the copy, including early-return cleanup.
/// A converter output that is the source itself, a symlink, or a hardlink of it
/// is refused instead of deleted.
pub fn send_opus(
    note: &VoiceNote,
    source_bytes: &[u8],
    transcode: impl FnOnce(&Path) -> Option<PathBuf>,
    send: impl FnOnce(&Path) -> HermesResult<Receipt>,
) -> HermesResult<Receipt> {
    if !note.is_voice || is_ogg_opus(source_bytes) {
        return send(&note.source);
    }
    let Some(copy) = transcode(&note.source) else {
        return send(&note.source);
    };
    if !converted_copy_is_safe(&note.source, &copy) {
        return Err(HermesError::Security(
            "voice conversion must return a separate regular file".to_owned(),
        ));
    }
    let cleanup = ConvertedVoiceFile::new(copy);
    let path = cleanup.path().unwrap_or(&note.source);
    let result = send(path)?;
    if !result.final_receipt {
        cleanup.keep();
    }
    Ok(result)
}

/// A parsed target reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetRef {
    /// Destination chat.
    pub chat_id: String,
    /// Optional forum thread.
    pub thread_id: Option<String>,
}

/// Resolve `parse_target` first, its syntax hint second, and common parsing last.
pub fn resolve_target(
    raw: &str,
    parse: impl FnOnce(&str) -> Option<TargetRef>,
    syntax_hint: impl FnOnce(&str) -> Option<TargetRef>,
    common: impl FnOnce(&str) -> Option<TargetRef>,
) -> Option<TargetRef> {
    parse(raw)
        .or_else(|| syntax_hint(raw))
        .or_else(|| common(raw))
}

#[cfg(test)]
#[allow(clippy::float_cmp, clippy::unwrap_used)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tempfile::tempdir;

    use super::*;
    use crate::plugin_sdk_owner::ProfileProcessOverlay;

    #[test]
    fn declaration_is_explicit_and_validates_dependencies() {
        let platform = PlatformDeclaration::new("kit", "Kit").unwrap();
        assert_eq!(platform.required_env, Vec::<String>::new());
        assert_eq!(
            platform
                .required_env_names(&BTreeSet::from(["TOOL_ONLY".to_owned()]))
                .unwrap(),
            Vec::<String>::new()
        );
        let mut declared = platform;
        declared.required_env = vec!["KIT_TOKEN".to_owned(), "TOOL_ONLY".to_owned()];
        declared.env_enable_credentials = vec!["KIT_ENABLE".to_owned()];
        declared.env_value_rules.insert(
            "KIT_TOKEN".to_owned(),
            PlatformEnvRule::new("required", |value| !value.is_empty()),
        );
        declared.dashboard = Some(PlatformDashboard {
            env_vars: vec!["KIT_TOKEN".to_owned()],
            ..PlatformDashboard::default()
        });
        declared.shared_env_prefixes = vec!["KIT_".to_owned()];
        declared
            .validate(&BTreeSet::from(["KIT_TOKEN".to_owned()]))
            .unwrap_err();
        declared.required_env.pop();
        declared
            .validate(&BTreeSet::from([
                "KIT_TOKEN".to_owned(),
                "KIT_ENABLE".to_owned(),
            ]))
            .unwrap();
        assert!(declared.enabled_by_env(&BTreeMap::from([(
            "KIT_ENABLE".to_owned(),
            "yes".to_owned()
        )])));
        assert!(!declared.config_connected(|| Err::<bool, _>("offline")));
        assert!(
            SendPolicy {
                text_direct: true,
                media: true,
                ..SendPolicy::default()
            }
            .validate()
            .is_ok()
        );
        assert!(
            SendPolicy {
                text_direct: true,
                ..SendPolicy::default()
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn access_checks_run_as_owner_before_dispatch_and_honor_acl_chat() {
        let dirs = tempdir().unwrap();
        let launch = dirs.path().join("launch");
        let owner = dirs.path().join("owner");
        std::fs::create_dir(&launch).unwrap();
        std::fs::create_dir(&owner).unwrap();
        std::fs::write(owner.join(".env"), "").unwrap();
        let owner_policy =
            OwnerProfilePolicy::new(&owner, &launch, true, ProfileProcessOverlay::default())
                .unwrap();
        let access = AccessPolicy {
            declared: true,
            group_allow_from: BTreeSet::from(["SERVER".to_owned()]),
            case_insensitive: true,
            wildcard: true,
            ..AccessPolicy::default()
        };
        let mut connection = PlatformConnection::new(owner_policy, access);
        let inbound = Inbound {
            chat_id: "thread".to_owned(),
            user_id: "alice".to_owned(),
            chat_type: ChatKind::Forum,
            acl_chat_id: Some("server".to_owned()),
        };
        let borrowed = ProfileCaller::turn(&launch, None);
        assert!(connection.intake_allowed(&borrowed, &inbound));
        assert!(connection.authorized(&borrowed, &inbound));
        let calls = AtomicUsize::new(0);
        assert_eq!(
            connection
                .dispatch(&borrowed, &inbound, |home| {
                    assert_eq!(home, owner);
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(7)
                })
                .unwrap(),
            Some(7)
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let denied = Inbound {
            acl_chat_id: Some("other".to_owned()),
            ..inbound.clone()
        };
        assert!(!connection.intake_allowed(&borrowed, &denied));
        assert_eq!(
            connection.dispatch(&borrowed, &denied, |_| Ok(8)).unwrap(),
            None
        );
        connection.close();
        assert!(!connection.intake_allowed(&borrowed, &denied));
        assert!(!connection.authorized(&borrowed, &inbound));
    }

    #[test]
    fn permanent_receipts_never_retry_or_queue_for_reconnect() {
        let receipt = Receipt {
            permanent: true,
            retry_after: Some(5.0),
            never_sent: true,
            error: Some("flood and rate limit".to_owned()),
            ..Receipt::default()
        };
        let result = send_result(&receipt);
        assert!(result.permanent);
        assert!(result.retry_is_final());
        assert!(!result.retryable);
        assert_eq!(result.retry_after, None);
        let mut ledger = DeliveryLedger::default();
        assert_eq!(ledger.settle("one", &result), DeliverySettlement::Abandoned);
        assert!(!ledger.queue_for_reconnect("one"));
        assert_eq!(
            ledger.settle_error("two", false),
            DeliverySettlement::Failed
        );
        assert!(ledger.queue_for_reconnect("two"));
        ledger.settle_error("three", true);
        assert!(!ledger.queue_for_reconnect("three"));
    }

    #[test]
    fn guessed_transient_text_cannot_reverse_a_typed_permanent_verdict() {
        let visible = Receipt {
            permanent: true,
            delivered_ids: vec!["part".to_owned()],
            delivered_text: Some("half".to_owned()),
            error: Some("timeout retry after 5".to_owned()),
            ..Receipt::default()
        };
        let result = send_result(&visible);
        assert!(result.permanent);
        assert!(result.partial_overflow);
        assert!(result.retry_is_final());
        assert!(result.delivery_uncertain);
        assert!(result.resume_token.is_none());
    }

    #[test]
    fn resumes_accumulate_ids_and_visible_text_without_hiding_unknown_parts() {
        let initial = Receipt {
            delivered_ids: vec!["a".to_owned()],
            delivered_text: Some("one ".to_owned()),
            resume_token: Some("token".to_owned()),
            error: Some("cut".to_owned()),
            ..Receipt::default()
        };
        let first = send_result(&initial);
        assert!(first.can_resume());
        assert_eq!(first.resume_delay(), Some(1.0));
        let second_receipt = Receipt {
            delivered_ids: vec!["b".to_owned()],
            message_id: Some("b2".to_owned()),
            delivered_text: Some("two ".to_owned()),
            resume_token: Some("next".to_owned()),
            error: Some("cut again".to_owned()),
            ..Receipt::default()
        };
        let second = resume_send(&first, ResumeResponse::Receipt(second_receipt)).unwrap();
        assert_eq!(second.delivered_message_ids, vec!["a", "b", "b2"]);
        assert_eq!(second.delivered_prefix.as_deref(), Some("one two "));
        let third = resume_send(
            &second,
            ResumeResponse::Receipt(Receipt {
                delivered_ids: vec!["c".to_owned()],
                error: Some("unknown visible text".to_owned()),
                ..Receipt::default()
            }),
        )
        .unwrap();
        assert_eq!(third.delivered_prefix, None);
        assert_eq!(third.delivered_message_ids, vec!["a", "b", "b2", "c"]);
        assert!(resume_send(&second, ResumeResponse::Unavailable).is_none());
        assert!(resume_send(&second, ResumeResponse::Invalid).is_none());
        let duplicate = resume_send(
            &second,
            ResumeResponse::Receipt(Receipt {
                message_id: Some("a".to_owned()),
                success: true,
                final_receipt: true,
                delivered_text: Some("done".to_owned()),
                ..Receipt::default()
            }),
        )
        .unwrap();
        assert_eq!(duplicate.delivered_message_ids, vec!["a", "b", "b2"]);
    }

    #[test]
    fn opus_detection_checks_content_not_extension() {
        let mut page = vec![0_u8; 35];
        page[..4].copy_from_slice(b"OggS");
        page[26] = 0;
        page[27..].copy_from_slice(b"OpusHead");
        assert!(is_ogg_opus(&page));
        let mut vorbis = page;
        vorbis[27..34].copy_from_slice(b"\x01vorbis");
        assert!(!is_ogg_opus(&vorbis));
    }

    #[test]
    fn converted_voice_lifetime_matches_transport_takeover() {
        let dirs = tempdir().unwrap();
        let original = dirs.path().join("voice.wav");
        let copy = dirs.path().join("voice.ogg");
        std::fs::write(&copy, b"temporary").unwrap();
        let note = VoiceNote {
            source: original.clone(),
            is_voice: true,
        };
        let output = send_opus(
            &note,
            b"wave",
            |_| Some(copy.clone()),
            |path| {
                assert_eq!(path, copy.as_path());
                Ok(Receipt {
                    success: true,
                    final_receipt: true,
                    ..Receipt::default()
                })
            },
        )
        .unwrap();
        assert!(output.success);
        assert!(!copy.exists());
        std::fs::write(&copy, b"temporary").unwrap();
        let output = send_opus(
            &note,
            b"wave",
            |_| Some(copy.clone()),
            |_| {
                Ok(Receipt {
                    success: true,
                    final_receipt: false,
                    ..Receipt::default()
                })
            },
        )
        .unwrap();
        assert!(output.success);
        assert!(copy.exists());
        std::fs::write(&copy, b"temporary").unwrap();
        assert!(
            send_opus(
                &note,
                b"wave",
                |_| Some(copy.clone()),
                |_| { Err(HermesError::Provider("stopped".to_owned())) }
            )
            .is_err()
        );
        assert!(!copy.exists());
        assert_eq!(
            send_opus(
                &note,
                b"wave",
                |_| None,
                |path| {
                    assert_eq!(path, original.as_path());
                    Ok(Receipt::default())
                }
            )
            .unwrap(),
            Receipt::default()
        );
    }

    #[test]
    fn target_primary_parser_has_the_last_word_over_hints() {
        let expected = TargetRef {
            chat_id: "chat".to_owned(),
            thread_id: None,
        };
        assert_eq!(
            resolve_target("raw", |_| Some(expected.clone()), |_| None, |_| None),
            Some(expected.clone())
        );
        assert_eq!(
            resolve_target("raw", |_| None, |_| Some(expected.clone()), |_| None),
            Some(expected)
        );
    }

    #[test]
    fn undeclared_access_policy_fails_closed_on_every_check() {
        let inbound = Inbound {
            chat_id: "chat".to_owned(),
            user_id: "alice".to_owned(),
            chat_type: ChatKind::Direct,
            acl_chat_id: None,
        };
        let undeclared = AccessPolicy::default();
        assert!(!undeclared.admits(&inbound));
        assert!(!undeclared.authorized(&inbound));
        let open = AccessPolicy {
            declared: true,
            allow_all: true,
            ..AccessPolicy::default()
        };
        assert!(open.admits(&inbound));
        assert!(open.authorized(&inbound));

        let dirs = tempdir().unwrap();
        let launch = dirs.path().join("launch");
        let owner = dirs.path().join("owner");
        std::fs::create_dir(&launch).unwrap();
        std::fs::create_dir(&owner).unwrap();
        std::fs::write(owner.join(".env"), "").unwrap();
        let owner_policy =
            OwnerProfilePolicy::new(&owner, &launch, true, ProfileProcessOverlay::default())
                .unwrap();
        let connection = PlatformConnection::new(owner_policy, AccessPolicy::default());
        let borrowed = ProfileCaller::turn(&launch, None);
        assert!(!connection.intake_allowed(&borrowed, &inbound));
        assert!(!connection.authorized(&borrowed, &inbound));
        let calls = AtomicUsize::new(0);
        assert_eq!(
            connection
                .dispatch(&borrowed, &inbound, |_home| {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(7)
                })
                .unwrap(),
            None
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn undeclared_env_probing_fields_and_broad_prefixes_are_refused() {
        let manifest = BTreeSet::from(["KIT_TOKEN".to_owned()]);
        let base = PlatformDeclaration::new("kit", "Kit").unwrap();
        let mut enable = base.clone();
        enable.env_enable_credentials = vec!["KIT_ENABLE".to_owned()];
        assert!(matches!(
            enable.validate(&manifest),
            Err(HermesError::Security(_))
        ));
        let mut rules = base.clone();
        rules.env_value_rules.insert(
            "KIT_RULE".to_owned(),
            PlatformEnvRule::new("required", |value| !value.is_empty()),
        );
        assert!(matches!(
            rules.validate(&manifest),
            Err(HermesError::Security(_))
        ));
        let mut named = base.clone();
        named.named_env_fields = vec!["KIT_FIELD".to_owned()];
        assert!(matches!(
            named.validate(&manifest),
            Err(HermesError::Security(_))
        ));
        let mut dashboard = base.clone();
        dashboard.dashboard = Some(PlatformDashboard {
            env_vars: vec!["KIT_SHOW".to_owned()],
            ..PlatformDashboard::default()
        });
        assert!(matches!(
            dashboard.validate(&manifest),
            Err(HermesError::Security(_))
        ));
        let mut broad = base.clone();
        broad.shared_env_prefixes = vec!["A".to_owned()];
        assert!(matches!(
            broad.validate(&manifest),
            Err(HermesError::Validation(_))
        ));
        broad.shared_env_prefixes = vec!["A_".to_owned()];
        assert!(matches!(
            broad.validate(&manifest),
            Err(HermesError::Validation(_))
        ));
        for reserved in ["HERMES_", "LD_", "DYLD_", "XDG_", "PYTHON_", "LD_LIBRARY_"] {
            broad.shared_env_prefixes = vec![reserved.to_owned()];
            assert!(matches!(
                broad.validate(&manifest),
                Err(HermesError::Security(_))
            ));
        }
        broad.shared_env_prefixes = vec![format!("{}_", "K".repeat(MAX_SHARED_ENV_PREFIX_BYTES))];
        assert!(matches!(
            broad.validate(&manifest),
            Err(HermesError::Validation(_))
        ));
        broad.shared_env_prefixes =
            vec![format!("{}_", "K".repeat(MAX_SHARED_ENV_PREFIX_BYTES - 1))];
        assert!(broad.validate(&manifest).is_ok());
        let mut narrow = base.clone();
        narrow.shared_env_prefixes = vec!["KIT_".to_owned()];
        assert!(narrow.validate(&manifest).is_ok());
        let mut probing = base.clone();
        probing.env_enable_credentials = vec!["KIT_TOKEN".to_owned()];
        assert!(probing.validate(&manifest).is_ok());
    }

    #[test]
    fn invalid_retry_after_values_never_reach_a_duration() {
        for invalid in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -1.0,
            -0.0,
            86_401.0,
            2e19,
            1e308,
            f64::MAX,
        ] {
            let receipt = Receipt {
                retry_after: Some(invalid),
                never_sent: true,
                ..Receipt::default()
            };
            let result = send_result(&receipt);
            assert_eq!(result.retry_after, None);
            assert_eq!(sanitize_retry_after(invalid), None);
            let stored = SendResult {
                partial_overflow: true,
                resume_token: Some("token".to_owned()),
                retry_after: Some(invalid),
                ..SendResult::default()
            };
            assert_eq!(stored.resume_delay(), Some(1.0));
        }
        for valid in [0.0, 2.5, 86_400.0] {
            let receipt = Receipt {
                retry_after: Some(valid),
                never_sent: true,
                ..Receipt::default()
            };
            let result = send_result(&receipt);
            assert_eq!(result.retry_after, Some(valid));
            assert!(result.retryable);
            let stored = SendResult {
                partial_overflow: true,
                resume_token: Some("token".to_owned()),
                retry_after: Some(valid),
                ..SendResult::default()
            };
            assert_eq!(stored.resume_delay(), Some(valid));
        }
        let unsanitized = Receipt {
            retry_after: Some(f64::NAN),
            ..Receipt::default()
        };
        assert!(!send_result(&unsanitized).retryable);
    }

    #[test]
    fn send_opus_refuses_conversion_outputs_that_alias_the_source() {
        let dirs = tempdir().unwrap();
        let original = dirs.path().join("voice.wav");
        std::fs::write(&original, b"wave").unwrap();
        let note = VoiceNote {
            source: original.clone(),
            is_voice: true,
        };
        let refused = send_opus(
            &note,
            b"wave",
            |_| Some(original.clone()),
            |_| Ok(Receipt::default()),
        );
        assert!(matches!(refused, Err(HermesError::Security(_))));
        assert!(original.exists());
        let dotted = dirs.path().join("./voice.wav");
        let aliased = send_opus(
            &note,
            b"wave",
            |_| Some(dotted.clone()),
            |_| Ok(Receipt::default()),
        );
        assert!(matches!(aliased, Err(HermesError::Security(_))));
        assert!(original.exists());
    }

    #[test]
    #[cfg(unix)]
    fn send_opus_refuses_symlink_conversion_outputs() {
        let dirs = tempdir().unwrap();
        let original = dirs.path().join("voice.wav");
        std::fs::write(&original, b"wave").unwrap();
        let target = dirs.path().join("opus.ogg");
        std::fs::write(&target, b"opus").unwrap();
        let link = dirs.path().join("link.ogg");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let note = VoiceNote {
            source: original.clone(),
            is_voice: true,
        };
        let refused = send_opus(
            &note,
            b"wave",
            |_| Some(link.clone()),
            |_| Ok(Receipt::default()),
        );
        assert!(matches!(refused, Err(HermesError::Security(_))));
        let link_metadata = std::fs::symlink_metadata(&link).unwrap();
        assert!(link_metadata.file_type().is_symlink());
        assert!(target.exists());
        assert!(original.exists());
    }

    #[test]
    #[cfg(unix)]
    fn send_opus_refuses_hardlinked_conversion_outputs() {
        let dirs = tempdir().unwrap();
        let original = dirs.path().join("voice.wav");
        std::fs::write(&original, b"wave").unwrap();
        let alias = dirs.path().join("alias.ogg");
        std::fs::hard_link(&original, &alias).unwrap();
        let note = VoiceNote {
            source: original.clone(),
            is_voice: true,
        };
        let refused = send_opus(
            &note,
            b"wave",
            |_| Some(alias.clone()),
            |_| Ok(Receipt::default()),
        );
        assert!(matches!(refused, Err(HermesError::Security(_))));
        assert!(original.exists());
        assert!(alias.exists());
    }
}
