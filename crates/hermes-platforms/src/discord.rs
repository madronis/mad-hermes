//! Which mentions a Discord message may ping: one policy for the live client
//! and the REST sender.
//!
//! The live client and the out-of-process REST sender share one policy: a
//! message never pings `@everyone`, `@here`, or a role unless the operator
//! opts in, while user and replied-user pings stay on. Without the
//! `allowed_mentions` key a REST send parses every mention in the text, so a
//! cron or `hermes send` message carrying `@everyone` would ping the whole
//! server even though the live path blocks it.
//!
//! `allow_all_mentions_in_direct_sends` is its own key because
//! `allow_mentions.*` also governs the bot's replies, and a script that pages
//! a role should not have to let the model do the same in chat.
//!
//! The message-text helpers give every reader of another message's text the
//! same view of the two shapes Discord leaves `content` empty in: a forward
//! keeps its text and files in `message_snapshots`, and bot alerts and error
//! relays carry their whole payload in embeds. The trigger message, the
//! replied-to message, and backfilled history therefore read alike.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

/// Where one Discord attachment came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscordMediaOrigin {
    /// The sender attached it directly.
    Sender,
    /// It arrived in a forwarded snapshot.
    Forwarded,
    /// It came from the message being replied to.
    Quoted,
}

/// One attachment after transport-specific download and document processing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscordMedia {
    /// Cached path or remote URL.
    pub url: String,
    /// MIME or platform media type.
    pub media_type: String,
    /// Whether `text_injection` was merged into the message text.
    pub text_inlined: bool,
    /// Text recovered from a small document, when available.
    pub text_injection: Option<String>,
}

/// Media fields collected in sender, forwarded, then quoted order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiscordMediaEvent {
    /// Cached paths in message order.
    pub media_urls: Vec<String>,
    /// Media types aligned with `media_urls`.
    pub media_types: Vec<String>,
    /// Inline flags aligned with `media_urls`.
    pub media_text_inlined: Vec<bool>,
    /// Document text waiting to be merged into the event.
    pub pending_text_injection: Option<String>,
    /// Origin for forwarded and quoted URLs; sender-owned URLs stay implicit.
    pub media_origin: BTreeMap<String, DiscordMediaOrigin>,
    /// The sender's typed message before document or reply injection.
    pub typed_text: String,
}

/// Collect downloaded attachment metadata without losing origin or typed text.
#[must_use]
pub fn collect_media_by_origin(
    typed_text: impl Into<String>,
    sender: Vec<DiscordMedia>,
    forwarded: Vec<DiscordMedia>,
    quoted: Vec<DiscordMedia>,
) -> DiscordMediaEvent {
    let mut event = DiscordMediaEvent {
        typed_text: typed_text.into(),
        ..DiscordMediaEvent::default()
    };
    let mut injections = Vec::new();
    for (items, origin) in [
        (sender, DiscordMediaOrigin::Sender),
        (forwarded, DiscordMediaOrigin::Forwarded),
        (quoted, DiscordMediaOrigin::Quoted),
    ] {
        for item in items {
            event.media_urls.push(item.url.clone());
            event.media_types.push(item.media_type);
            event.media_text_inlined.push(item.text_inlined);
            if let Some(injection) = item.text_injection.filter(|text| !text.is_empty()) {
                injections.push(injection);
            }
            if origin != DiscordMediaOrigin::Sender {
                event.media_origin.insert(item.url, origin);
            }
        }
    }
    event.pending_text_injection = (!injections.is_empty()).then(|| injections.join("\n\n"));
    event
}

/// Prefix marking text that arrived inside a forwarded snapshot.
pub const FORWARD_PREFIX: &str = "[Forwarded] ";

/// Flatten a message's (or snapshot's) embeds: title, description, fields, footer.
#[must_use]
pub fn embed_text(obj: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    for embed in obj
        .get("embeds")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        for field in ["title", "description"] {
            if let Some(text) = embed.get(field).and_then(Value::as_str)
                && !text.trim().is_empty()
            {
                parts.push(text.to_owned());
            }
        }
        for field in embed
            .get("fields")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let name = field
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let value = field
                .get("value")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let line = format!("{name}: {value}");
            let trimmed = line.trim_matches(':').trim();
            if !trimmed.is_empty() {
                parts.push(trimmed.to_owned());
            }
        }
        if let Some(footer) = embed
            .get("footer")
            .and_then(|footer| footer.get("text"))
            .and_then(Value::as_str)
            && !footer.trim().is_empty()
        {
            parts.push(footer.to_owned());
        }
    }
    let joined = parts.join("\n");
    joined.trim().to_owned()
}

/// Files a forward carries inside its snapshots (the wrapper's own `attachments` is empty).
#[must_use]
pub fn snapshot_attachments(message: &Value) -> Vec<Value> {
    message
        .get("message_snapshots")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|snapshot| snapshot.get("attachments").and_then(Value::as_array))
        .flatten()
        .cloned()
        .collect()
}

/// The files of a forward the user replied to, minus audio: it would be
/// transcribed as the user's words.
///
/// Forwarded audio is never the sender's spoken or clarify answer, so it is
/// dropped from the quoted set the way the sender's own audio never is.
#[must_use]
pub fn quoted_forward_files(replied_to: &Value) -> Vec<Value> {
    snapshot_attachments(replied_to)
        .into_iter()
        .filter(|attachment| {
            !attachment
                .get("content_type")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_ascii_lowercase()
                .starts_with("audio/")
        })
        .collect()
}

/// The message's own text, else its forwarded text (marked), else its embed text.
///
/// `clean` reads the markdown-stripped `clean_content` when the payload carries
/// one; `embeds` lets a caller skip embed text where only the bot's own pickers
/// would be read.
#[must_use]
pub fn message_text(message: &Value, clean: bool, embeds: bool) -> String {
    let own = (clean
        .then(|| message.get("clean_content").and_then(Value::as_str))
        .flatten()
        .or_else(|| message.get("content").and_then(Value::as_str)))
    .unwrap_or_default();
    if !own.trim().is_empty() {
        return own.to_owned();
    }
    let forwarded = message
        .get("message_snapshots")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|snapshot| {
            let content = snapshot
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim();
            (!content.is_empty())
                .then(|| content.to_owned())
                .or_else(|| {
                    let text = embed_text(snapshot);
                    (!text.is_empty()).then_some(text)
                })
        })
        .collect::<Vec<_>>()
        .join("\n");
    if !forwarded.is_empty() {
        return format!("{FORWARD_PREFIX}{forwarded}");
    }
    if embeds {
        embed_text(message)
    } else {
        String::new()
    }
}

/// The forward or alert text that stands in for the sender's empty message.
///
/// Someone else wrote it: its `@` references stay literal, and the caller keeps
/// it from controlling the gateway. Empty when the sender typed something.
#[must_use]
pub fn borrowed_text(message: &Value) -> String {
    let own = message
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim();
    if !own.is_empty() {
        return String::new();
    }
    let text = message_text(message, false, true);
    let forwarded = text.strip_prefix(FORWARD_PREFIX).unwrap_or(&text);
    forwarded.trim().to_owned()
}

/// Whether the message replies to another message.
///
/// A forward also fills `message_reference` (type forward) with the ORIGINAL
/// message, usually in another channel; it is not a reply and must not anchor
/// reply context. Discord writes the reference type as `1` for a forward.
#[must_use]
pub fn is_reply(message: &Value) -> bool {
    let Some(reference) = message.get("message_reference") else {
        return false;
    };
    reference.get("type").and_then(Value::as_i64) != Some(1)
}

/// Backfill rows for the channel message a thread was opened from.
///
/// The starter lives in the PARENT channel under the thread's id; the thread's
/// own history holds only a system pointer, so without it a thread opened from
/// an alert backfills empty. `keep` formats `[name] content` or `None` to skip;
/// `starter` tells it a bot's alert counts even where other bots' chatter is
/// left out, because it is what the user opened the thread about. Nothing once
/// the bot already spoke in the thread (`warm`: a cached window already starts
/// after the bot's last turn), for a forum post, whose opening message is in
/// the thread itself (`known`), or outside a thread.
#[must_use]
pub fn thread_starter_rows(
    thread: &Value,
    starter: Option<&Value>,
    is_thread: bool,
    warm: bool,
    known: &BTreeSet<String>,
    keep: impl Fn(&Value, bool) -> Option<String>,
) -> Vec<(String, String)> {
    let thread_id = thread.get("id").map_or_else(String::new, |id| {
        id.as_str().map_or_else(
            || {
                id.as_i64()
                    .map_or_else(String::new, |value| value.to_string())
            },
            str::to_owned,
        )
    });
    if !is_thread || warm || known.contains(&thread_id) {
        return Vec::new();
    }
    let Some(starter) = starter else {
        return Vec::new();
    };
    keep(starter, true).map_or_else(Vec::new, |line| {
        vec![(String::new(), format!("(thread starter) {line}"))]
    })
}

/// The agent-side view of one inbound Discord message event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InboundMessageInput {
    /// What the sender typed; strictly the sender's own words, so a forward
    /// or alert leaves this empty and its borrowed text stays model view.
    pub typed_text: String,
    /// The full model view of the message: own text, else the forwarded text
    /// (marked), else the embed text.
    pub model_text: String,
    /// Whether gateway commands may run: only sender-typed text commands the
    /// gateway, so borrowed-only content is always false.
    pub allows_gateway_commands: bool,
    /// Media fields in sender, forwarded, then quoted order, with each
    /// non-sender URL's origin retained for transcription and clarify
    /// handling.
    pub media: DiscordMediaEvent,
    /// Whether the event replies to another message; a forward reference
    /// (type 1) is not a reply and anchors no reply context.
    pub reply: bool,
}

/// The attachments a reply quotes, ready for the caller to download.
///
/// `None` when the event does not reply: a forward also fills
/// `message_reference` (type 1) with the ORIGINAL message, and it must not
/// hydrate reply context. Forwarded audio is dropped where it would be
/// transcribed as the sender's spoken or clarify answer; forwarded audio is
/// never the sender's words.
#[must_use]
pub fn quoted_attachments(message: &Value, replied_to: Option<&Value>) -> Vec<Value> {
    if !is_reply(message) {
        return Vec::new();
    }
    replied_to.map_or_default(quoted_forward_files)
}

/// Project one inbound Discord message into the agent's input.
///
/// Every inbound reader of a message event goes through this one projection,
/// so forwards, bot alerts, replies, and thread starters read alike nowhere
/// else. `sender_media`, `forwarded_media`, and `quoted_media` are the
/// downloaded attachments in transport order; the quoted set comes from
/// [`quoted_attachments`], which never carries forwarded audio. The typed text
/// is strictly the sender's own words: a forward's or alert's borrowed text is
/// model view only, and a forwarded `/command` can never execute as
/// sender-typed gateway control.
#[must_use]
pub fn inbound_message_input(
    message: &Value,
    sender_media: Vec<DiscordMedia>,
    forwarded_media: Vec<DiscordMedia>,
    quoted_media: Vec<DiscordMedia>,
) -> InboundMessageInput {
    let raw_sender_typed = message
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default();
    // The media event carries the strictly sender-typed text too, so every
    // downstream reader of `DiscordMediaEvent::typed_text` sees the same
    // sender-owned words and never a borrowed forward or alert stand-in.
    let media = collect_media_by_origin(
        raw_sender_typed,
        sender_media,
        forwarded_media,
        quoted_media,
    );
    InboundMessageInput {
        typed_text: media.typed_text.clone(),
        model_text: message_text(message, true, true),
        allows_gateway_commands: !raw_sender_typed.is_empty(),
        media,
        reply: is_reply(message),
    }
}

/// Backfill rows for one channel's history window.
///
/// Every history row reads through [`message_text`] (clean, embeds on), so a
/// forward and a bot alert backfill their real words instead of an empty
/// content field; other bots' chatter is left out unless it is the thread
/// starter. `thread`/`starter` hydrate the parent-channel thread starter
/// through [`thread_starter_rows`]; `warm`, `is_thread`, and `known` carry the
/// same meanings they do there.
#[must_use]
pub fn history_backfill_rows(
    messages: &[Value],
    thread: Option<&Value>,
    starter: Option<&Value>,
    is_thread: bool,
    warm: bool,
    known: &BTreeSet<String>,
) -> Vec<(String, String)> {
    let keep = |message: &Value, starter: bool| {
        let author_bot = message
            .get("author")
            .and_then(|author| author.get("bot"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if author_bot && !starter {
            return None;
        }
        let text = message_text(message, true, true);
        (!text.trim().is_empty()).then_some(text)
    };
    let mut rows: Vec<(String, String)> = messages
        .iter()
        .filter_map(|message| {
            keep(message, false).map(|text| {
                (
                    message
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    text,
                )
            })
        })
        .collect();
    if let Some(thread) = thread {
        rows.extend(thread_starter_rows(
            thread, starter, is_thread, warm, known, keep,
        ));
    }
    rows
}

/// The history hydration context one inbound turn backfills from.
///
/// The fields carry the same meanings they do in [`history_backfill_rows`].
#[derive(Debug, Clone, Copy)]
pub struct DiscordHistoryWindow<'a> {
    /// The channel history window to backfill.
    pub messages: &'a [Value],
    /// The thread payload whose starter may need parent-channel hydration.
    pub thread: Option<&'a Value>,
    /// The parent-channel starter message for `thread`.
    pub starter: Option<&'a Value>,
    /// Whether `thread` is a thread channel.
    pub is_thread: bool,
    /// Whether the cached history window is already warm.
    pub warm: bool,
    /// Message ids already present in the cached history window.
    pub known: &'a BTreeSet<String>,
}

/// One executable slash command the sender typed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscordGatewayCommand {
    /// The command name as the sender typed it, without the leading slash.
    pub name: String,
    /// Everything the sender typed after the command word.
    pub arguments: String,
}

/// The sender's own answer to a pending clarify.
///
/// Only the sender's own words or the sender's own audio qualify: a forward's
/// borrowed text is someone else's writing, and forwarded audio is never the
/// sender's spoken answer, so neither can stand in for one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiscordClarifyAnswer {
    /// The sender typed the answer.
    Typed(String),
    /// The sender spoke the answer into their own audio, to transcribe.
    Spoken(Vec<String>),
}

/// What one inbound Discord turn evaluates to, end to end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscordInboundTurn {
    /// The agent-side projection: strictly sender-typed text, the full model
    /// view, the gateway-command permission, media origins, and reply
    /// anchoring.
    pub input: InboundMessageInput,
    /// The sender-typed slash command to execute, when the message may
    /// command the gateway and the command is registered. A borrowed forward
    /// or alert never carries one.
    pub gateway_command: Option<DiscordGatewayCommand>,
    /// The sender's own clarify answer, when the turn may answer a pending
    /// clarify: the sender's typed words, else their own spoken audio.
    pub clarify_answer: Option<DiscordClarifyAnswer>,
    /// The raw quoted attachments hydrating reply context, in transport
    /// order, with forwarded audio and forward references already dropped.
    pub reply_hydration: Vec<Value>,
    /// The history rows to backfill before the turn runs, including the
    /// thread starter when one is due.
    pub history_rows: Vec<(String, String)>,
}

/// The one inbound pipeline every Discord reader shares.
///
/// Discord's network transport lives in the external `hermes-discord`
/// plugin; this pipeline is the workspace-side boundary it calls for every
/// message event. The projection comes from [`inbound_message_input`], the
/// history rows from [`history_backfill_rows`], and the reply hydration from
/// [`quoted_attachments`], so live command gating, clarify-answer
/// eligibility, reply anchoring, media origins, and thread-starter backfill
/// all read the one projection and forwards, bot alerts, replies, and thread
/// starters behave the same on every path.
#[derive(Debug, Clone, Default)]
pub struct DiscordInboundPipeline {
    /// The slash commands the gateway may execute, matched without case.
    gateway_commands: BTreeSet<String>,
}

impl DiscordInboundPipeline {
    /// A pipeline that executes exactly the named gateway commands.
    ///
    /// A leading slash is accepted but never required, and matching ignores
    /// case, so `/deploy`, `deploy`, and `/DEPLOY` name the same command.
    #[must_use]
    pub fn new(commands: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            gateway_commands: commands
                .into_iter()
                .map(|command| {
                    command
                        .into()
                        .trim()
                        .trim_start_matches('/')
                        .to_ascii_lowercase()
                })
                .filter(|command| !command.is_empty())
                .collect(),
        }
    }

    /// The raw quoted attachments to download for this event's reply context.
    ///
    /// A forward reference (type 1) hydrates nothing, and forwarded audio is
    /// dropped: it would be transcribed as the sender's spoken or clarify
    /// answer, and it is never that.
    #[must_use]
    pub fn reply_hydration(&self, message: &Value, replied_to: Option<&Value>) -> Vec<Value> {
        quoted_attachments(message, replied_to)
    }

    /// Project one inbound message event into the turn the agent runs.
    ///
    /// `sender_media`, `forwarded_media`, and `quoted_media` are the
    /// downloaded attachments in transport order; the quoted set is whatever
    /// [`DiscordInboundPipeline::reply_hydration`] named. Every gate reads
    /// the one [`inbound_message_input`] projection: only sender-typed text
    /// may command the gateway, only the sender's own words or own audio may
    /// answer a clarify, and a borrowed forward or alert stays model view.
    #[must_use]
    pub fn evaluate_inbound_turn(
        &self,
        message: &Value,
        sender_media: Vec<DiscordMedia>,
        forwarded_media: Vec<DiscordMedia>,
        quoted_media: Vec<DiscordMedia>,
        replied_to: Option<&Value>,
        history: DiscordHistoryWindow<'_>,
    ) -> DiscordInboundTurn {
        // The sender's own audio is the only audio that can be a spoken
        // answer; forwarded and quoted audio are someone else's words.
        let sender_audio = sender_media
            .iter()
            .filter(|item| item.media_type.to_ascii_lowercase().starts_with("audio/"))
            .map(|item| item.url.clone())
            .collect::<Vec<_>>();
        let input = inbound_message_input(message, sender_media, forwarded_media, quoted_media);
        let gateway_command = input
            .allows_gateway_commands
            .then(|| parse_gateway_command(&input.typed_text, &self.gateway_commands))
            .flatten();
        let clarify_answer = if input.typed_text.trim().is_empty() {
            (!sender_audio.is_empty()).then_some(DiscordClarifyAnswer::Spoken(sender_audio))
        } else {
            Some(DiscordClarifyAnswer::Typed(input.typed_text.clone()))
        };
        DiscordInboundTurn {
            reply_hydration: quoted_attachments(message, replied_to),
            history_rows: history_backfill_rows(
                history.messages,
                history.thread,
                history.starter,
                history.is_thread,
                history.warm,
                history.known,
            ),
            gateway_command,
            clarify_answer,
            input,
        }
    }
}

/// The registered gateway command the sender typed, if any.
///
/// Only sender-typed text reaches here
/// ([`InboundMessageInput::allows_gateway_commands`]), so a forwarded
/// `/command` can never execute: its typed text is empty and the projection
/// has already refused it.
fn parse_gateway_command(
    typed_text: &str,
    commands: &BTreeSet<String>,
) -> Option<DiscordGatewayCommand> {
    let rest = typed_text.trim().strip_prefix('/')?;
    let (name, arguments) = match rest.split_once(char::is_whitespace) {
        Some((name, arguments)) => (name, arguments.trim()),
        None => (rest, ""),
    };
    if name.is_empty() {
        return None;
    }
    commands
        .contains(name.to_ascii_lowercase().as_str())
        .then(|| DiscordGatewayCommand {
            name: name.to_owned(),
            arguments: arguments.to_owned(),
        })
}

/// The words a boolean environment variable or YAML value accepts as true.
const TRUE_WORDS: [&str; 4] = ["true", "1", "yes", "on"];

/// The four mention permissions a Discord send may grant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct MentionFlags {
    /// Whether `@everyone` and `@here` ping.
    pub everyone: bool,
    /// Whether `@role` pings.
    pub roles: bool,
    /// Whether `@user` pings.
    pub users: bool,
    /// Whether the reply-ping author pings.
    pub replied_user: bool,
}

impl Default for MentionFlags {
    fn default() -> Self {
        Self {
            everyone: false,
            roles: false,
            users: true,
            replied_user: true,
        }
    }
}

/// Resolve the four mention permissions from the profile's `extra` config and
/// the process environment.
///
/// Override via `discord.allow_mentions.*` in config.yaml
/// (`extra["allow_mentions"]`, per profile) or env - a secondary multiplex
/// profile never sees the default profile's env:
///
/// - `DISCORD_ALLOW_MENTION_EVERYONE` default false - `@everyone` + `@here`
/// - `DISCORD_ALLOW_MENTION_ROLES` default false - `@role` pings
/// - `DISCORD_ALLOW_MENTION_USERS` default true - `@user` pings
/// - `DISCORD_ALLOW_MENTION_REPLIED_USER` default true - reply-ping author
///
/// An explicit (scoped) env value wins over this profile's YAML, which wins
/// over the safe default; a scoped miss never reads another profile's bridged
/// env, and an explicit `=false` beats `everyone: true`.
#[must_use]
pub fn allow_mentions_flags(extra: Option<&Map<String, Value>>) -> MentionFlags {
    resolve_mentions_flags(extra, |name| {
        std::env::var_os(name).map(|value| value.to_string_lossy().into_owned())
    })
}

fn resolve_mentions_flags(
    extra: Option<&Map<String, Value>>,
    env: impl Fn(&str) -> Option<String>,
) -> MentionFlags {
    let configured = extra
        .and_then(|extra| extra.get("allow_mentions"))
        .and_then(Value::as_object);
    MentionFlags {
        everyone: mention_flag(
            configured,
            "everyone",
            "DISCORD_ALLOW_MENTION_EVERYONE",
            false,
            &env,
        ),
        roles: mention_flag(
            configured,
            "roles",
            "DISCORD_ALLOW_MENTION_ROLES",
            false,
            &env,
        ),
        users: mention_flag(
            configured,
            "users",
            "DISCORD_ALLOW_MENTION_USERS",
            true,
            &env,
        ),
        replied_user: mention_flag(
            configured,
            "replied_user",
            "DISCORD_ALLOW_MENTION_REPLIED_USER",
            true,
            &env,
        ),
    }
}

fn mention_flag(
    configured: Option<&Map<String, Value>>,
    key: &str,
    env_name: &str,
    default: bool,
    env: &dyn Fn(&str) -> Option<String>,
) -> bool {
    if let Some(raw) = env(env_name)
        && !raw.trim().is_empty()
    {
        return parse_true_word(&raw);
    }
    let Some(value) = configured.and_then(|configured| configured.get(key)) else {
        return default;
    };
    if let Value::Bool(flag) = value {
        return *flag;
    }
    if let Value::Null = value {
        return default;
    }
    let text = match value {
        Value::String(raw) => raw.clone(),
        other => other.to_string(),
    };
    if text.trim().is_empty() {
        return default;
    }
    parse_true_word(&text)
}

fn parse_true_word(raw: &str) -> bool {
    TRUE_WORDS.contains(&raw.trim().to_ascii_lowercase().as_str())
}

/// REST `allowed_mentions` body for the out-of-process sender.
///
/// Same policy as the live client. `discord.allow_all_mentions_in_direct_sends:
/// true` exempts these sends (`hermes send`, the `send_message` tool, cron's
/// REST fallback): every mention in the text pings, as it did before this
/// sender had a policy.
#[must_use]
pub fn allowed_mentions_payload(extra: Option<&Map<String, Value>>) -> Map<String, Value> {
    let exempt = extra
        .and_then(|extra| extra.get("allow_all_mentions_in_direct_sends"))
        .is_some_and(|value| match value {
            Value::Bool(flag) => *flag,
            Value::String(raw) => parse_true_word(raw),
            _ => false,
        });
    let flags = allow_mentions_flags(extra);
    let parse: Vec<Value> = if exempt {
        vec!["everyone", "users", "roles"]
    } else {
        let mut names = Vec::new();
        if flags.everyone {
            names.push("everyone");
        }
        if flags.users {
            names.push("users");
        }
        if flags.roles {
            names.push("roles");
        }
        names
    }
    .into_iter()
    .map(Value::from)
    .collect();
    let mut payload = Map::new();
    payload.insert("parse".to_owned(), Value::Array(parse));
    // The direct-send exemption restores every ping, including the reply ping
    // to the author, exactly as the pre-policy REST sender behaved.
    payload.insert(
        "replied_user".to_owned(),
        Value::Bool(exempt || flags.replied_user),
    );
    payload
}

/// The JSON body of a Discord webhook send: the content plus the shared
/// mention policy, so a webhook never pings more than the live client would.
#[must_use]
pub fn discord_webhook_payload(
    content: &str,
    extra: Option<&Map<String, Value>>,
) -> Map<String, Value> {
    let mut payload = Map::new();
    payload.insert("content".to_owned(), Value::String(content.to_owned()));
    payload.insert(
        "allowed_mentions".to_owned(),
        Value::Object(allowed_mentions_payload(extra)),
    );
    payload
}

/// The text-channel conversation one Discord voice batch was collected for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiscordVoiceBinding {
    /// Snowflake of the linked text channel.
    pub text_channel_id: u64,
}

/// One transcription request for a collected Discord voice utterance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscordVoiceTranscriptionRequest {
    /// Temporary WAV path holding the utterance's PCM converted to mono 16-bit.
    pub wav_path: String,
    /// Whether the utterance is a hands-free voice-channel take.
    ///
    /// Discord voice channels are hands-free, so this is always `true`: room
    /// noise must never become a user turn.
    pub hands_free: bool,
}

impl DiscordVoiceTranscriptionRequest {
    /// Build the request for one converted Discord voice utterance.
    #[must_use]
    pub fn for_voice_channel(wav_path: impl Into<String>) -> Self {
        Self {
            wav_path: wav_path.into(),
            hands_free: true,
        }
    }
}

/// One successful speech-to-text result for a Discord voice utterance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscordVoiceTranscription {
    /// Transcript returned by the provider, before trimming.
    pub transcript: String,
    /// Provider model name, when reported.
    pub model: Option<String>,
}

/// One accepted Discord voice utterance, ready for the gateway callback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscordVoiceDispatch {
    /// Guild the utterance came from.
    pub guild_id: u64,
    /// Speaking user's Discord id.
    pub user_id: u64,
    /// Conversation binding captured for the listen batch.
    pub binding: Option<DiscordVoiceBinding>,
    /// Trimmed, non-empty transcript that is not a known hallucination.
    pub transcript: String,
}

/// One collected voice utterance in a listen batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiscordVoiceUtterance<'a> {
    /// Guild the utterance came from.
    pub guild_id: u64,
    /// Speaking user's Discord id.
    pub user_id: u64,
    /// Mono 16-bit PCM captured for the utterance.
    pub pcm_data: &'a [u8],
}

/// Convert PCM to WAV, transcribe it, filter empty or hallucinated text, and
/// dispatch only while the batch's captured text-channel binding still holds.
///
/// The binding is passed in from the batch rather than read again for this
/// utterance, so a move during transcription drops the utterance instead of
/// stamping it with the new conversation. Every voice-channel take is
/// transcribed with `hands_free = true`.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_discord_voice_utterance<C, T, H, B>(
    utterance: DiscordVoiceUtterance<'_>,
    wav_path: &str,
    captured: Option<DiscordVoiceBinding>,
    current_binding: B,
    convert_pcm: C,
    transcribe: T,
    is_hallucination: H,
) -> Option<DiscordVoiceDispatch>
where
    C: FnOnce(&[u8], &str) -> bool,
    T: FnOnce(&DiscordVoiceTranscriptionRequest) -> Option<DiscordVoiceTranscription>,
    H: FnOnce(&str, Option<&str>) -> bool,
    B: FnOnce() -> Option<DiscordVoiceBinding>,
{
    if !convert_pcm(utterance.pcm_data, wav_path) {
        return None;
    }
    let request = DiscordVoiceTranscriptionRequest::for_voice_channel(wav_path);
    let result = transcribe(&request)?;
    let transcript = result.transcript.trim();
    if transcript.is_empty() || is_hallucination(transcript, result.model.as_deref()) {
        return None;
    }
    if current_binding() != captured {
        return None;
    }
    Some(DiscordVoiceDispatch {
        guild_id: utterance.guild_id,
        user_id: utterance.user_id,
        binding: captured,
        transcript: transcript.to_owned(),
    })
}

/// Dispatch a whole listen batch under the binding captured when the batch was
/// collected.
///
/// The binding is read once before the first utterance, then each utterance is
/// converted and transcribed serially. A text-channel move during any
/// transcription rejects every later utterance of that batch without reading
/// the new binding as its own.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_discord_voice_batch<C, T, H, B>(
    utterances: &[DiscordVoiceUtterance<'_>],
    mut current_binding: B,
    mut convert_pcm: C,
    mut transcribe: T,
    mut is_hallucination: H,
) -> Vec<DiscordVoiceDispatch>
where
    C: FnMut(&[u8], &str) -> bool,
    T: FnMut(&DiscordVoiceTranscriptionRequest) -> Option<DiscordVoiceTranscription>,
    H: FnMut(&str, Option<&str>) -> bool,
    B: FnMut() -> Option<DiscordVoiceBinding>,
{
    let captured = current_binding();
    let mut dispatched = Vec::new();
    for (index, utterance) in utterances.iter().enumerate() {
        let wav_path = format!("vc_listen_{index}.wav");
        if let Some(result) = dispatch_discord_voice_utterance(
            *utterance,
            &wav_path,
            captured,
            &mut current_binding,
            &mut convert_pcm,
            &mut transcribe,
            &mut is_hallucination,
        ) {
            dispatched.push(result);
        }
    }
    dispatched
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;

    fn discord_extra(allow_mentions: Value) -> Map<String, Value> {
        let mut extra = Map::new();
        extra.insert("allow_mentions".to_owned(), allow_mentions);
        extra
    }

    fn env_map<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            pairs
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        }
    }

    fn media(url: &str, injection: Option<&str>) -> DiscordMedia {
        DiscordMedia {
            url: url.to_owned(),
            media_type: "text/plain".to_owned(),
            text_inlined: injection.is_some(),
            text_injection: injection.map(str::to_owned),
        }
    }

    #[test]
    fn media_collection_preserves_order_origin_and_typed_text() {
        let event = collect_media_by_origin(
            "typed question",
            vec![media("sender", None)],
            vec![media("forwarded", Some("forwarded text"))],
            vec![media("quoted", Some("quoted text"))],
        );
        assert_eq!(event.media_urls, ["sender", "forwarded", "quoted"]);
        assert_eq!(event.media_types.len(), 3);
        assert_eq!(event.media_text_inlined, [false, true, true]);
        assert_eq!(
            event.pending_text_injection.as_deref(),
            Some("forwarded text\n\nquoted text")
        );
        assert_eq!(event.typed_text, "typed question");
        assert_eq!(
            event.media_origin.get("forwarded"),
            Some(&DiscordMediaOrigin::Forwarded)
        );
        assert_eq!(
            event.media_origin.get("quoted"),
            Some(&DiscordMediaOrigin::Quoted)
        );
        assert_eq!(event.media_origin.get("sender"), None);
    }

    #[test]
    fn defaults_allow_only_user_and_replied_user_pings() {
        let flags = resolve_mentions_flags(None, |_| None);
        assert_eq!(
            flags,
            MentionFlags {
                everyone: false,
                roles: false,
                users: true,
                replied_user: true,
            }
        );
    }

    #[test]
    fn yaml_values_beat_the_safe_default_and_env_beats_yaml() {
        let extra = discord_extra(serde_json::json!({
            "everyone": true,
            "roles": "yes",
            "users": false,
            "replied_user": 0,
        }));
        let flags = resolve_mentions_flags(Some(&extra), |_| None);
        assert_eq!(
            flags,
            MentionFlags {
                everyone: true,
                roles: true,
                users: false,
                replied_user: false,
            }
        );
        let env = env_map(&[
            ("DISCORD_ALLOW_MENTION_EVERYONE", "false"),
            ("DISCORD_ALLOW_MENTION_ROLES", "1"),
        ]);
        let flags = resolve_mentions_flags(Some(&extra), env);
        assert!(!flags.everyone);
        assert!(flags.roles);
        assert!(!flags.users);
        assert!(!flags.replied_user);
    }

    #[test]
    fn blank_env_and_blank_yaml_fall_through_to_the_next_rung() {
        let extra = discord_extra(serde_json::json!({"everyone": true, "users": "  "}));
        let env = env_map(&[("DISCORD_ALLOW_MENTION_EVERYONE", "   ")]);
        let flags = resolve_mentions_flags(Some(&extra), env);
        assert!(flags.everyone);
        assert!(flags.users);
        let null_extra = discord_extra(serde_json::json!({"everyone": null}));
        assert!(!resolve_mentions_flags(Some(&null_extra), |_| None).everyone);
    }

    #[test]
    fn rest_payload_lists_only_the_enabled_parse_classes_in_order() {
        let extra = discord_extra(serde_json::json!({"everyone": true, "users": false}));
        let payload = allowed_mentions_payload(Some(&extra));
        assert_eq!(
            payload.get("parse").cloned().unwrap_or(Value::Null),
            serde_json::json!(["everyone"])
        );
        assert_eq!(payload.get("replied_user"), Some(&Value::Bool(true)));
        let default = allowed_mentions_payload(None);
        assert_eq!(
            default.get("parse").cloned().unwrap_or(Value::Null),
            serde_json::json!(["users"])
        );
    }

    #[test]
    fn direct_send_exemption_keeps_every_parse_class() {
        let mut extra = discord_extra(serde_json::json!({"everyone": false, "users": false}));
        extra.insert(
            "allow_all_mentions_in_direct_sends".to_owned(),
            Value::Bool(true),
        );
        let payload = allowed_mentions_payload(Some(&extra));
        assert_eq!(
            payload.get("parse").cloned().unwrap_or(Value::Null),
            serde_json::json!(["everyone", "users", "roles"])
        );
        assert_eq!(payload.get("replied_user"), Some(&Value::Bool(true)));
        let mut as_string = discord_extra(serde_json::json!({"everyone": false}));
        as_string.insert(
            "allow_all_mentions_in_direct_sends".to_owned(),
            Value::String("YES".to_owned()),
        );
        assert_eq!(
            allowed_mentions_payload(Some(&as_string))
                .get("parse")
                .cloned()
                .unwrap_or(Value::Null),
            serde_json::json!(["everyone", "users", "roles"])
        );
    }

    #[test]
    fn webhook_payload_carries_content_and_the_shared_policy() {
        let payload = discord_webhook_payload("hello @everyone", None);
        assert_eq!(
            payload.get("content"),
            Some(&Value::String("hello @everyone".to_owned()))
        );
        assert_eq!(
            payload
                .get("allowed_mentions")
                .and_then(Value::as_object)
                .and_then(|mentions| mentions.get("parse"))
                .cloned()
                .unwrap_or(Value::Null),
            serde_json::json!(["users"])
        );
    }

    #[allow(clippy::needless_pass_by_value)]
    fn forwarded_message(content: &str, attachments: Value) -> Value {
        serde_json::json!({
            "content": "",
            "message_snapshots": [{"content": content, "attachments": attachments}],
        })
    }

    #[test]
    fn forwards_embeds_and_own_text_read_as_one_message_text() {
        // A forward keeps its text and files in message_snapshots.
        let forward = forwarded_message("the original words", serde_json::json!([]));
        assert_eq!(
            message_text(&forward, true, true),
            "[Forwarded] the original words"
        );
        // Bot alerts and error relays carry their payload in embeds.
        let alert = serde_json::json!({
            "content": "",
            "embeds": [{
                "title": "Deploy failed",
                "description": "step 3 exited 1",
                "fields": [{"name": "job", "value": "build"}],
                "footer": {"text": "runner-7"},
            }],
        });
        assert_eq!(
            message_text(&alert, true, true),
            "Deploy failed\nstep 3 exited 1\njob: build\nrunner-7"
        );
        // The bot's own embeds are pickers and prompts, not something it said.
        assert_eq!(message_text(&alert, true, false), "");
        // Typed text wins, and a snapshot's embed text stands in for an empty one.
        let typed = serde_json::json!({"content": "my question"});
        assert_eq!(message_text(&typed, true, true), "my question");
        let snapshot_embed = serde_json::json!({
            "content": "",
            "message_snapshots": [{"embeds": [{"title": "quoted alert"}]}],
        });
        assert_eq!(
            message_text(&snapshot_embed, true, true),
            "[Forwarded] quoted alert"
        );
    }

    #[test]
    fn borrowed_text_stands_in_only_for_an_empty_message() {
        let forward = forwarded_message("the original words", serde_json::json!([]));
        assert_eq!(borrowed_text(&forward), "the original words");
        let alert = serde_json::json!({
            "content": "",
            "embeds": [{"title": "Deploy failed"}],
        });
        assert_eq!(borrowed_text(&alert), "Deploy failed");
        let typed = serde_json::json!({"content": "/deploy now"});
        assert_eq!(borrowed_text(&typed), "");
        // A forward's text is someone else's: it never acts as a command, and the
        // wrapper's own content stays empty for the caller's typed-text field.
        let command_forward = forwarded_message("run /deploy immediately", serde_json::json!([]));
        assert_eq!(borrowed_text(&command_forward), "run /deploy immediately");
        assert!(
            command_forward["content"]
                .as_str()
                .unwrap_or_default()
                .is_empty()
        );
    }

    #[test]
    fn a_forward_reference_is_not_a_reply() {
        let reply = serde_json::json!({
            "content": "answering",
            "message_reference": {"type": 0, "message_id": "42"},
        });
        assert!(is_reply(&reply));
        let forward = serde_json::json!({
            "content": "",
            "message_reference": {"type": 1, "message_id": "42"},
        });
        assert!(!is_reply(&forward));
        let plain = serde_json::json!({"content": "no reference"});
        assert!(!is_reply(&plain));
        let untyped = serde_json::json!({
            "content": "x",
            "message_reference": {"message_id": "42"},
        });
        assert!(is_reply(&untyped));
    }

    #[test]
    fn quoted_forward_files_never_carry_audio() {
        let forward = serde_json::json!({
            "content": "",
            "message_reference": {"type": 1, "message_id": "7"},
            "message_snapshots": [{"attachments": [
                {"url": "https://cdn.example.invalid/a.ogg", "content_type": "audio/ogg"},
                {"url": "https://cdn.example.invalid/notes.pdf", "content_type": "application/pdf"},
                {"url": "https://cdn.example.invalid/img.png", "content_type": "image/png"},
            ]}],
        });
        let files = quoted_forward_files(&forward);
        let urls: Vec<&str> = files
            .iter()
            .filter_map(|file| file.get("url").and_then(Value::as_str))
            .collect();
        // Forwarded audio would be transcribed as the user's words; it never is.
        assert_eq!(
            urls,
            [
                "https://cdn.example.invalid/notes.pdf",
                "https://cdn.example.invalid/img.png"
            ]
        );
        assert_eq!(snapshot_attachments(&forward).len(), 3);
        assert!(snapshot_attachments(&serde_json::json!({"content": "hi"})).is_empty());
    }

    #[test]
    fn thread_starters_backfill_once_and_bot_alerts_count() {
        let keep = |message: &Value, starter: bool| {
            let author_bot = message
                .get("author")
                .and_then(|author| author.get("bot"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            // Other bots' chatter is left out; a starter's alert counts.
            if author_bot && !starter {
                return None;
            }
            message
                .get("content")
                .and_then(Value::as_str)
                .map(str::to_owned)
        };
        let thread = serde_json::json!({"id": "900"});
        let alert = serde_json::json!({
            "content": "Disk usage at 95%",
            "author": {"bot": true},
        });
        let known = BTreeSet::new();
        assert_eq!(
            thread_starter_rows(&thread, Some(&alert), true, false, &known, keep),
            vec![(
                String::new(),
                "(thread starter) Disk usage at 95%".to_owned()
            )]
        );
        // The bot already spoke in the thread: the cached window is warm.
        assert!(thread_starter_rows(&thread, Some(&alert), true, true, &known, keep).is_empty());
        // A forum post's opening message lives in the thread itself.
        let known_starter = BTreeSet::from(["900".to_owned()]);
        assert!(
            thread_starter_rows(&thread, Some(&alert), true, false, &known_starter, keep)
                .is_empty()
        );
        // Outside a thread there is no starter to fetch.
        assert!(thread_starter_rows(&thread, Some(&alert), false, false, &known, keep).is_empty());
        assert!(thread_starter_rows(&thread, None, true, false, &known, keep).is_empty());
        // The same alert as ordinary history is left out with the other bots' chatter.
        assert!(keep(&alert, false).is_none());
    }

    fn audio_media(url: &str) -> DiscordMedia {
        DiscordMedia {
            url: url.to_owned(),
            media_type: "audio/ogg".to_owned(),
            text_inlined: false,
            text_injection: None,
        }
    }

    #[test]
    fn inbound_projection_gates_typed_text_and_keeps_media_origins() {
        // A forward: the typed text stays strictly sender-typed (empty here),
        // the borrowed words are model view only and never command the
        // gateway, and the forwarded media keeps its non-sender origin.
        let forward = forwarded_message("run /deploy immediately", serde_json::json!([]));
        let input = inbound_message_input(
            &forward,
            vec![],
            vec![media("https://cdn.example.invalid/f.ogg", None)],
            vec![],
        );
        assert_eq!(input.typed_text, "");
        assert_eq!(input.model_text, "[Forwarded] run /deploy immediately");
        assert!(!input.allows_gateway_commands);
        assert!(!input.reply);
        assert_eq!(
            input
                .media
                .media_origin
                .get("https://cdn.example.invalid/f.ogg"),
            Some(&DiscordMediaOrigin::Forwarded)
        );
        assert_eq!(input.media.typed_text, "");

        // A reply to a forwarded message: reply context anchors, the typed
        // words command the gateway, and the quoted media keeps its quoted
        // origin.
        let reply = serde_json::json!({
            "content": "what about this one?",
            "message_reference": {"type": 0, "message_id": "7"},
        });
        let original = serde_json::json!({
            "content": "",
            "message_snapshots": [{"attachments": [
                {"url": "https://cdn.example.invalid/notes.pdf", "content_type": "application/pdf"},
            ]}],
        });
        let quoted = quoted_attachments(&reply, Some(&original));
        assert_eq!(quoted.len(), 1);
        let input = inbound_message_input(
            &reply,
            vec![],
            vec![],
            vec![media("https://cdn.example.invalid/notes.pdf", None)],
        );
        assert!(input.reply);
        assert_eq!(input.typed_text, "what about this one?");
        assert!(input.allows_gateway_commands);
        assert_eq!(
            input
                .media
                .media_origin
                .get("https://cdn.example.invalid/notes.pdf"),
            Some(&DiscordMediaOrigin::Quoted)
        );

        // Typed words are never replaced by a borrowed stand-in.
        let typed = serde_json::json!({"content": "my question"});
        let input = inbound_message_input(&typed, vec![], vec![], vec![]);
        assert_eq!(input.typed_text, "my question");
        assert_eq!(input.model_text, "my question");
        assert!(input.allows_gateway_commands);
        // A sender's own audio stays the sender's spoken input.
        let with_audio = serde_json::json!({"content": "", "attachments": []});
        let input = inbound_message_input(
            &with_audio,
            vec![audio_media("https://cdn.example.invalid/mine.ogg")],
            vec![],
            vec![],
        );
        assert_eq!(
            input.media.media_urls,
            ["https://cdn.example.invalid/mine.ogg"]
        );
        assert!(input.media.media_origin.is_empty());
        assert_eq!(input.typed_text, "");
        assert!(!input.allows_gateway_commands);
    }

    #[test]
    fn quoted_attachments_drop_forwarded_audio_and_forward_references() {
        // A forward reference (type 1) is not a reply: it hydrates nothing.
        let forward = serde_json::json!({
            "content": "",
            "message_reference": {"type": 1, "message_id": "7"},
            "message_snapshots": [{"attachments": [
                {"url": "https://cdn.example.invalid/a.ogg", "content_type": "audio/ogg"},
            ]}],
        });
        assert!(quoted_attachments(&forward, Some(&forward)).is_empty());
        // A real reply's quoted audio is dropped: it would be transcribed as
        // the sender's spoken or clarify answer, and it is never that.
        let reply = serde_json::json!({
            "content": "listen to this",
            "message_reference": {"type": 0, "message_id": "7"},
        });
        let original = serde_json::json!({
            "content": "",
            "message_snapshots": [{"attachments": [
                {"url": "https://cdn.example.invalid/a.ogg", "content_type": "audio/ogg"},
                {"url": "https://cdn.example.invalid/notes.pdf", "content_type": "application/pdf"},
            ]}],
        });
        let quoted = quoted_attachments(&reply, Some(&original));
        let urls: Vec<&str> = quoted
            .iter()
            .filter_map(|file| file.get("url").and_then(Value::as_str))
            .collect();
        assert_eq!(urls, ["https://cdn.example.invalid/notes.pdf"]);
    }

    #[test]
    fn history_backfill_reads_forwards_alerts_and_thread_starters() {
        let forward = forwarded_message("the original words", serde_json::json!([]));
        let alert = serde_json::json!({
            "content": "",
            "id": "501",
            "embeds": [{"title": "Deploy failed"}],
            "author": {"bot": true},
        });
        let plain = serde_json::json!({"id": "502", "content": "hello"});
        // Other bots' chatter (the alert) is left out of ordinary history, and
        // the forward and the typed row read their real words.
        let rows = history_backfill_rows(
            &[forward, alert, plain],
            None,
            None,
            false,
            false,
            &BTreeSet::new(),
        );
        assert_eq!(
            rows,
            vec![
                (String::new(), "[Forwarded] the original words".to_owned()),
                ("502".to_owned(), "hello".to_owned()),
            ]
        );
        // The thread starter's alert counts even though it is a bot's row.
        let thread = serde_json::json!({"id": "900"});
        let starter = serde_json::json!({
            "content": "",
            "embeds": [{"title": "Disk usage at 95%"}],
            "author": {"bot": true},
        });
        let rows = history_backfill_rows(
            &[],
            Some(&thread),
            Some(&starter),
            true,
            false,
            &BTreeSet::new(),
        );
        assert_eq!(
            rows,
            vec![(
                String::new(),
                "(thread starter) Disk usage at 95%".to_owned()
            )]
        );
        // A warm window and a known starter backfill nothing.
        assert!(
            history_backfill_rows(
                &[],
                Some(&thread),
                Some(&starter),
                true,
                true,
                &BTreeSet::new()
            )
            .is_empty()
        );
    }

    fn inbound_pipeline() -> DiscordInboundPipeline {
        DiscordInboundPipeline::new(["deploy", "ask"])
    }

    #[test]
    fn the_pipeline_refuses_borrowed_commands_forwarded_audio_and_borrowed_answers() {
        let pipeline = inbound_pipeline();
        let known = BTreeSet::new();
        let window = DiscordHistoryWindow {
            messages: &[],
            thread: None,
            starter: None,
            is_thread: false,
            warm: false,
            known: &known,
        };

        // A forwarded slash command never executes: the typed text stays
        // strictly empty, the borrowed words are model view only, and the
        // forwarded audio is never the sender's spoken answer.
        let forward = forwarded_message("run /deploy immediately", serde_json::json!([]));
        let turn = pipeline.evaluate_inbound_turn(
            &forward,
            vec![],
            vec![audio_media("https://cdn.example.invalid/f.ogg")],
            vec![],
            None,
            window,
        );
        assert_eq!(turn.input.typed_text, "");
        assert_eq!(turn.input.model_text, "[Forwarded] run /deploy immediately");
        assert_eq!(turn.gateway_command, None);
        assert_eq!(turn.clarify_answer, None);
        assert_eq!(turn.reply_hydration.len(), 0);
        assert_eq!(turn.history_rows.len(), 0);
        assert_eq!(
            turn.input
                .media
                .media_origin
                .get("https://cdn.example.invalid/f.ogg"),
            Some(&DiscordMediaOrigin::Forwarded)
        );

        // A bot alert is borrowed the same way: no command, no answer.
        let alert = serde_json::json!({
            "content": "",
            "embeds": [{"title": "Deploy failed"}],
        });
        let turn = pipeline.evaluate_inbound_turn(&alert, vec![], vec![], vec![], None, window);
        assert_eq!(turn.gateway_command, None);
        assert_eq!(turn.clarify_answer, None);
    }

    #[test]
    fn the_pipeline_runs_sender_typed_commands_and_own_answers() {
        let pipeline = inbound_pipeline();
        let known = BTreeSet::new();
        let window = DiscordHistoryWindow {
            messages: &[],
            thread: None,
            starter: None,
            is_thread: false,
            warm: false,
            known: &known,
        };

        // A sender-typed registered command executes with its arguments and
        // is also the sender's typed answer.
        let typed = serde_json::json!({"content": "/deploy now please"});
        let turn = pipeline.evaluate_inbound_turn(&typed, vec![], vec![], vec![], None, window);
        assert_eq!(
            turn.gateway_command,
            Some(DiscordGatewayCommand {
                name: "deploy".to_owned(),
                arguments: "now please".to_owned(),
            })
        );
        assert_eq!(
            turn.clarify_answer,
            Some(DiscordClarifyAnswer::Typed("/deploy now please".to_owned()))
        );
        assert!(turn.input.allows_gateway_commands);

        // An unregistered command runs nothing, and case does not matter for
        // a registered one.
        let unknown = serde_json::json!({"content": "/unknown x"});
        let turn = pipeline.evaluate_inbound_turn(&unknown, vec![], vec![], vec![], None, window);
        assert_eq!(turn.gateway_command, None);
        let shouted = serde_json::json!({"content": "/DEPLOY"});
        let turn = pipeline.evaluate_inbound_turn(&shouted, vec![], vec![], vec![], None, window);
        assert_eq!(
            turn.gateway_command,
            Some(DiscordGatewayCommand {
                name: "DEPLOY".to_owned(),
                arguments: String::new(),
            })
        );

        // The sender's own audio is their spoken answer; forwarded audio in
        // the same event never becomes one.
        let voice = serde_json::json!({"content": "", "attachments": []});
        let turn = pipeline.evaluate_inbound_turn(
            &voice,
            vec![audio_media("https://cdn.example.invalid/mine.ogg")],
            vec![audio_media("https://cdn.example.invalid/theirs.ogg")],
            vec![],
            None,
            window,
        );
        assert_eq!(
            turn.clarify_answer,
            Some(DiscordClarifyAnswer::Spoken(vec![
                "https://cdn.example.invalid/mine.ogg".to_owned()
            ]))
        );
        assert_eq!(turn.gateway_command, None);

        // Quoted audio keeps its quoted origin and is never a spoken answer.
        let reply = serde_json::json!({
            "content": "listen to this",
            "message_reference": {"type": 0, "message_id": "7"},
        });
        let turn = pipeline.evaluate_inbound_turn(
            &reply,
            vec![],
            vec![],
            vec![audio_media("https://cdn.example.invalid/quoted.ogg")],
            None,
            window,
        );
        assert_eq!(
            turn.clarify_answer,
            Some(DiscordClarifyAnswer::Typed("listen to this".to_owned()))
        );
        assert_eq!(
            turn.input
                .media
                .media_origin
                .get("https://cdn.example.invalid/quoted.ogg"),
            Some(&DiscordMediaOrigin::Quoted)
        );
    }

    #[test]
    fn the_pipeline_hydrates_replies_and_backfills_thread_starters() {
        let pipeline = inbound_pipeline();
        let known = BTreeSet::new();

        // A real reply hydrates the quoted files, with forwarded audio
        // dropped; a forward reference hydrates nothing.
        let reply = serde_json::json!({
            "content": "what about this one?",
            "message_reference": {"type": 0, "message_id": "7"},
        });
        let original = serde_json::json!({
            "content": "",
            "message_snapshots": [{"attachments": [
                {"url": "https://cdn.example.invalid/a.ogg", "content_type": "audio/ogg"},
                {"url": "https://cdn.example.invalid/notes.pdf", "content_type": "application/pdf"},
            ]}],
        });
        let window = DiscordHistoryWindow {
            messages: &[],
            thread: None,
            starter: None,
            is_thread: false,
            warm: false,
            known: &known,
        };
        let turn =
            pipeline.evaluate_inbound_turn(&reply, vec![], vec![], vec![], Some(&original), window);
        assert!(turn.input.reply);
        assert_eq!(turn.reply_hydration.len(), 1);
        assert_eq!(
            turn.reply_hydration[0]["url"],
            "https://cdn.example.invalid/notes.pdf"
        );
        let forward = serde_json::json!({
            "content": "",
            "message_reference": {"type": 1, "message_id": "7"},
        });
        let turn = pipeline.evaluate_inbound_turn(
            &forward,
            vec![],
            vec![],
            vec![],
            Some(&original),
            window,
        );
        assert_eq!(turn.reply_hydration.len(), 0);
        assert!(!turn.input.reply);

        // The thread starter's alert backfills even though a bot wrote it,
        // and a warm window already holds it.
        let thread = serde_json::json!({"id": "900"});
        let starter = serde_json::json!({
            "content": "",
            "embeds": [{"title": "Disk usage at 95%"}],
            "author": {"bot": true},
        });
        let plain = serde_json::json!({"id": "502", "content": "hello"});
        let typed = serde_json::json!({"content": "status?"});
        let window = DiscordHistoryWindow {
            messages: std::slice::from_ref(&plain),
            thread: Some(&thread),
            starter: Some(&starter),
            is_thread: true,
            warm: false,
            known: &known,
        };
        let turn = pipeline.evaluate_inbound_turn(&typed, vec![], vec![], vec![], None, window);
        assert_eq!(
            turn.history_rows,
            vec![
                ("502".to_owned(), "hello".to_owned()),
                (
                    String::new(),
                    "(thread starter) Disk usage at 95%".to_owned()
                ),
            ]
        );
        let warm = DiscordHistoryWindow {
            messages: &[],
            thread: Some(&thread),
            starter: Some(&starter),
            is_thread: true,
            warm: true,
            known: &known,
        };
        let turn = pipeline.evaluate_inbound_turn(&typed, vec![], vec![], vec![], None, warm);
        assert_eq!(turn.history_rows.len(), 0);
    }

    fn voice_batch() -> Vec<DiscordVoiceUtterance<'static>> {
        static PCM: [u8; 9600] = [0; 9600];
        vec![
            DiscordVoiceUtterance {
                guild_id: 1,
                user_id: 42,
                pcm_data: &PCM,
            },
            DiscordVoiceUtterance {
                guild_id: 1,
                user_id: 43,
                pcm_data: &PCM,
            },
        ]
    }

    #[test]
    fn discord_voice_requests_are_always_hands_free() {
        let batch = voice_batch();
        let requests = std::cell::RefCell::new(Vec::new());
        let binding = std::cell::Cell::new(Some(DiscordVoiceBinding {
            text_channel_id: 700,
        }));
        let dispatched = dispatch_discord_voice_batch(
            &batch[..1],
            || binding.get(),
            |_pcm, _path| true,
            |request| {
                requests.borrow_mut().push(request.clone());
                Some(DiscordVoiceTranscription {
                    transcript: " what broke ".to_owned(),
                    model: Some("whisper-1".to_owned()),
                })
            },
            |_transcript, _model| false,
        );

        assert_eq!(dispatched.len(), 1);
        assert_eq!(dispatched[0].transcript, "what broke");
        assert_eq!(
            dispatched[0].binding,
            Some(DiscordVoiceBinding {
                text_channel_id: 700
            })
        );
        assert_eq!(requests.borrow().len(), 1);
        assert!(requests.borrow()[0].hands_free);
        assert_eq!(requests.borrow()[0].wav_path, "vc_listen_0.wav");
    }

    #[test]
    fn transcribed_utterances_keep_the_binding_captured_for_the_batch() {
        for (bound_after, expected_dispatches) in [(700, 2), (800, 0)] {
            let batch = voice_batch();
            let binding = std::cell::Cell::new(Some(DiscordVoiceBinding {
                text_channel_id: 700,
            }));
            let mut transcribed = 0_u32;
            let dispatched = dispatch_discord_voice_batch(
                &batch,
                || binding.get(),
                |_pcm, _path| true,
                |_request| {
                    transcribed += 1;
                    binding.set(Some(DiscordVoiceBinding {
                        text_channel_id: bound_after,
                    }));
                    Some(DiscordVoiceTranscription {
                        transcript: "what broke on the ingest box".to_owned(),
                        model: None,
                    })
                },
                |_transcript, _model| false,
            );
            assert_eq!(dispatched.len(), expected_dispatches);
            assert_eq!(transcribed, 2);
            assert!(dispatched.iter().all(|item| item.binding
                == Some(DiscordVoiceBinding {
                    text_channel_id: 700
                })));
        }
    }

    #[test]
    fn empty_hallucinated_and_unconverted_voice_utterances_never_dispatch() {
        let binding = DiscordVoiceBinding {
            text_channel_id: 700,
        };
        let utterance = voice_batch()[0];
        let mut transcription_calls = 0_u32;

        let unconverted = dispatch_discord_voice_utterance(
            utterance,
            "vc_listen_failed.wav",
            Some(binding),
            || Some(binding),
            |_pcm, _path| false,
            |_request| {
                transcription_calls += 1;
                Some(DiscordVoiceTranscription {
                    transcript: "should not run".to_owned(),
                    model: None,
                })
            },
            |_transcript, _model| false,
        );
        assert_eq!(unconverted, None);
        assert_eq!(transcription_calls, 0);

        let mut seen_hands_free = false;
        let empty = dispatch_discord_voice_utterance(
            utterance,
            "vc_listen_empty.wav",
            Some(binding),
            || Some(binding),
            |_pcm, _path| true,
            |request| {
                seen_hands_free = request.hands_free;
                Some(DiscordVoiceTranscription {
                    transcript: "   ".to_owned(),
                    model: None,
                })
            },
            |_transcript, _model| false,
        );
        assert_eq!(empty, None);
        assert!(seen_hands_free);

        let hallucinated = dispatch_discord_voice_utterance(
            utterance,
            "vc_listen_hallucinated.wav",
            Some(binding),
            || Some(binding),
            |_pcm, _path| true,
            |_request| {
                Some(DiscordVoiceTranscription {
                    transcript: "Subtitles by the example community".to_owned(),
                    model: Some("whisper-1".to_owned()),
                })
            },
            |_transcript, _model| true,
        );
        assert_eq!(hallucinated, None);
    }
}
