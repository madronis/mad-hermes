//! Rich-link normalization, email entity decoding, Google Chat reply context,
//! delivery-ledger uncertainty, and shared messaging refusal copy.
//!
//! The upstream fixes represented here share one rule: a transport must never
//! turn a wrong-but-plausible rendering into a second message or a broken link.
//! In particular:
//!
//! - email HTML entities decode in one pass, so `&amp;lt;` becomes `&lt;` and
//!   never a live `<`;
//! - Google Chat quote metadata populates the generic reply pointer;
//! - timed-out or rewritten overflow continuations are counted as shown and
//!   left to the delivery ledger's one marked redelivery;
//! - markdown labels may contain one balanced bracket level or escaped
//!   brackets on every plain-text formatter;
//! - Slack rich blocks emit shortcode emoji elements in linear time while URLs
//!   and code spans remain literal;
//! - refused commands on a messaging-owned session say where they can run.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde_json::Value;

/// Decode HTML entities exactly once from left to right.
///
/// One pass is the security property: `&amp;lt;` becomes `&lt;`, not a live
/// `<`, because the newly produced ampersand is never rescanned.
pub fn decode_html_entities_once(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut index = 0;
    while let Some(rest) = input.get(index..) {
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if ch != '&' {
            output.push(ch);
            index += ch.len_utf8();
            continue;
        }
        if let Some((decoded, consumed)) = decode_entity_at(rest) {
            output.push(decoded);
            index += consumed;
        } else {
            output.push('&');
            index += 1;
        }
    }
    output
}

/// Decode one entity at the start of a string.
fn decode_entity_at(rest: &str) -> Option<(char, usize)> {
    let mut semicolon = None;
    for (offset, ch) in rest.char_indices().skip(1) {
        if offset > 32 || ch.is_whitespace() || ch == '&' {
            return None;
        }
        if ch == ';' {
            semicolon = Some(offset);
            break;
        }
    }
    let semicolon = semicolon?;
    let entity = rest.get(1..semicolon)?;
    let decoded = decode_entity_name(entity)?;
    Some((decoded, semicolon + 1))
}

/// Decode a named or numeric entity body.
fn decode_entity_name(entity: &str) -> Option<char> {
    if let Some(hex) = entity
        .strip_prefix("#x")
        .or_else(|| entity.strip_prefix("#X"))
    {
        let value = u32::from_str_radix(hex, 16).ok()?;
        return char::from_u32(value);
    }
    if let Some(decimal) = entity.strip_prefix('#') {
        let value = decimal.parse::<u32>().ok()?;
        return char::from_u32(value);
    }
    match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        "nbsp" => Some('\u{a0}'),
        "rsquo" => Some('\u{2019}'),
        "lsquo" => Some('\u{2018}'),
        "ldquo" => Some('\u{201c}'),
        "rdquo" => Some('\u{201d}'),
        "mdash" => Some('\u{2014}'),
        "ndash" => Some('\u{2013}'),
        "hellip" => Some('\u{2026}'),
        "copy" => Some('\u{a9}'),
        "reg" => Some('\u{ae}'),
        "trade" => Some('\u{2122}'),
        _ => None,
    }
}

/// Convert the email adapter's HTML fallback body to plain text.
///
/// Tag removal happens before the single entity-decoding pass, matching the
/// upstream fallback. A `<br>` or paragraph boundary becomes a newline, other
/// tags disappear, non-breaking spaces become ordinary spaces, and blank-line
/// runs collapse to one paragraph break.
pub fn email_html_to_text(html: &str) -> String {
    let mut text = String::with_capacity(html.len());
    let mut index = 0;
    while let Some(rest) = html.get(index..) {
        let Some(open_offset) = rest.find('<') else {
            text.push_str(rest);
            break;
        };
        if let Some(before) = rest.get(..open_offset) {
            text.push_str(before);
        }
        let tag_start = index + open_offset;
        let Some(after_open) = html.get(tag_start + 1..) else {
            break;
        };
        let Some(close_offset) = after_open.find('>') else {
            text.push('<');
            index = tag_start + 1;
            continue;
        };
        let tag_end = tag_start + 1 + close_offset;
        if let Some(tag) = html.get(tag_start + 1..tag_end) {
            if is_email_break_tag(tag) {
                text.push('\n');
            }
        }
        index = tag_end + 1;
    }
    let decoded = decode_html_entities_once(&text).replace('\u{a0}', " ");
    collapse_blank_lines(&decoded)
}

/// Compatibility spelling for the email HTML fallback stripper.
pub fn strip_email_html(html: &str) -> String {
    email_html_to_text(html)
}

/// Whether an HTML tag starts or ends a paragraph-like break.
fn is_email_break_tag(tag: &str) -> bool {
    let lower = tag.trim().to_ascii_lowercase();
    lower == "br"
        || lower == "br/"
        || lower.starts_with("br ")
        || lower.starts_with("br/")
        || lower == "p"
        || lower.starts_with("p ")
        || lower == "/p"
}

/// Collapse three or more newlines to two and trim the result.
fn collapse_blank_lines(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut newlines = 0usize;
    for ch in text.chars() {
        if ch == '\n' {
            newlines += 1;
            if newlines <= 2 {
                output.push(ch);
            }
        } else {
            newlines = 0;
            output.push(ch);
        }
    }
    output.trim().to_owned()
}

/// The generic reply pointer fields carried by an inbound event.
#[derive(Debug, Clone, Default, Eq, PartialEq)]
pub struct ReplyContext {
    /// Quoted message resource name.
    pub reply_to_message_id: Option<String>,
    /// Quoted message text.
    pub reply_to_text: Option<String>,
    /// Display name of the quoted author.
    pub reply_to_author_name: Option<String>,
}

/// Populate reply context from Google Chat `quotedMessageMetadata`.
///
/// The snapshot sender is a display name, not a resource name, so no
/// `reply_to_is_own_message` value is inferred. Blank and malformed fields are
/// dropped.
pub fn google_chat_quoted_reply_context(message: &Value) -> ReplyContext {
    let metadata = message
        .get("quotedMessageMetadata")
        .and_then(Value::as_object);
    let snapshot = metadata
        .and_then(|object| object.get("quotedMessageSnapshot"))
        .and_then(Value::as_object);
    ReplyContext {
        reply_to_message_id: metadata
            .and_then(|object| object.get("name"))
            .and_then(clean_optional_text),
        reply_to_text: snapshot
            .and_then(|object| object.get("text"))
            .and_then(clean_optional_text),
        reply_to_author_name: snapshot
            .and_then(|object| object.get("sender"))
            .and_then(clean_optional_text),
    }
}

/// Compatibility spelling for Google Chat quote reply context.
pub fn google_chat_reply_context(message: &Value) -> ReplyContext {
    google_chat_quoted_reply_context(message)
}

/// Trim a JSON string and drop an empty result.
fn clean_optional_text(value: &Value) -> Option<String> {
    value
        .as_str()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(ToOwned::to_owned)
}

/// Lifecycle state stored by the delivery ledger.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum DeliveryState {
    /// A send is in flight.
    Pending,
    /// The transport delivered the content.
    Delivered,
    /// The transport explicitly did not deliver the content.
    Failed,
    /// A timed-out send may or may not have reached the chat.
    Uncertain,
}

/// One durable delivery-ledger row.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct DeliveryRecord {
    /// Stable ledger event id.
    pub id: String,
    /// Current lifecycle state.
    pub state: DeliveryState,
    /// Final content owned by the row.
    pub content: String,
    /// Last transport error, if any.
    pub last_error: Option<String>,
}

/// The shared event used for a final whose delivery may be visible.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct UncertainFinalEvent {
    /// Inbound message that anchors the reply.
    pub inbound_message_id: String,
    /// Session key the final belongs to.
    pub session_key: String,
    /// Full final text the row owns for one marked redelivery.
    pub content: String,
    /// Transport error explaining why delivery is uncertain.
    pub error: String,
    /// Whether the reply must stay private.
    pub private_reply: bool,
}

/// A bounded delivery ledger keyed by event id.
#[derive(Debug, Default)]
pub struct DeliveryLedger {
    records: BTreeMap<String, DeliveryRecord>,
}

impl DeliveryLedger {
    /// Create an empty ledger.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record an uncertain final as a failed row that owns one marked
    /// redelivery. This deliberately does not enqueue a second ordinary send.
    pub fn record_uncertain_final(&mut self, event: &UncertainFinalEvent) -> &DeliveryRecord {
        let inbound_message_id = &event.inbound_message_id;
        let id = format!("{inbound_message_id}:final");
        self.records
            .entry(id.clone())
            .or_insert_with(|| DeliveryRecord {
                id,
                state: DeliveryState::Failed,
                content: event.content.clone(),
                last_error: Some(event.error.clone()),
            })
    }

    /// Mark one event delivered.
    pub fn record_delivered(&mut self, id: &str, content: &str) {
        self.records.insert(
            id.to_owned(),
            DeliveryRecord {
                id: id.to_owned(),
                state: DeliveryState::Delivered,
                content: content.to_owned(),
                last_error: None,
            },
        );
    }

    /// Look up one ledger row.
    pub fn get(&self, id: &str) -> Option<&DeliveryRecord> {
        self.records.get(id)
    }

    /// Iterate rows in stable id order.
    pub fn records(&self) -> impl Iterator<Item = &DeliveryRecord> {
        self.records.values()
    }
}

/// The result of sending one overflow continuation.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum ContinuationOutcome {
    /// The transport returned a message id.
    Delivered(String),
    /// The request timed out after the server may have accepted it.
    Lost,
    /// Telegram refused with a flood wait.
    FloodWait(u64),
    /// No content was posted and no retry shape can help.
    Failed,
}

/// Final state of an overflow split edit.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum OverflowDelivery {
    /// Every chunk was acknowledged.
    Complete {
        /// Last message id in the split.
        last_message_id: String,
        /// Introduction message id.
        first_message_id: String,
        /// Continuation message ids after the first.
        continuation_message_ids: Vec<String>,
    },
    /// At least one visible part is unconfirmed or a continuation stopped.
    Partial {
        /// Number of chunks with a delivery receipt, including the preview.
        delivered_chunks: usize,
        /// Total chunks in the reply.
        total_chunks: usize,
        /// Last confirmed or possibly visible message id.
        last_message_id: String,
        /// Full text prefix counted as visible.
        delivered_prefix: String,
        /// Continuation ids known to be delivered.
        continuation_message_ids: Vec<String>,
        /// Whether a timed-out part may be visible.
        uncertain: bool,
        /// Error that stopped the split, if any.
        error: Option<String>,
    },
}

/// Apply continuation outcomes to an already visible first chunk.
///
/// A timed-out part is counted as shown and the remaining parts continue. It is
/// never sent again as plain text; the resulting partial carries
/// `uncertain: true`, letting the ledger own one marked redelivery. A flood
/// wait or explicit failure stops the split without replaying earlier chunks.
pub fn apply_overflow_continuations(
    chunks: &[String],
    first_message_id: &str,
    outcomes: &[ContinuationOutcome],
) -> OverflowDelivery {
    let mut continuation_ids = Vec::new();
    let mut last_id = first_message_id.to_owned();
    let mut uncertain = false;
    let mut shown = if chunks.is_empty() { 0 } else { 1 };
    for (position, outcome) in outcomes.iter().enumerate() {
        let chunk_index = position.saturating_add(1);
        if chunk_index >= chunks.len() {
            break;
        }
        match outcome {
            ContinuationOutcome::Delivered(message_id) => {
                continuation_ids.push(message_id.clone());
                last_id = message_id.clone();
                shown += 1;
            }
            ContinuationOutcome::Lost => {
                uncertain = true;
                shown += 1;
            }
            ContinuationOutcome::FloodWait(seconds) => {
                return partial_overflow(
                    chunks,
                    shown,
                    &last_id,
                    continuation_ids,
                    uncertain,
                    Some(format!("flood_control:{seconds}")),
                );
            }
            ContinuationOutcome::Failed => {
                return partial_overflow(
                    chunks,
                    shown,
                    &last_id,
                    continuation_ids,
                    uncertain,
                    Some("continuation_failed".to_owned()),
                );
            }
        }
    }
    if shown < chunks.len() || uncertain {
        let error = uncertain.then(|| "timed out".to_owned());
        return partial_overflow(chunks, shown, &last_id, continuation_ids, uncertain, error);
    }
    OverflowDelivery::Complete {
        last_message_id: last_id,
        first_message_id: first_message_id.to_owned(),
        continuation_message_ids: continuation_ids,
    }
}

/// Build a partial overflow result with the visible prefix.
fn partial_overflow(
    chunks: &[String],
    shown: usize,
    last_message_id: &str,
    continuation_ids: Vec<String>,
    uncertain: bool,
    error: Option<String>,
) -> OverflowDelivery {
    let confirmed = if chunks.is_empty() {
        0
    } else {
        1usize.saturating_add(continuation_ids.len())
    };
    let visible = chunks
        .iter()
        .take(shown)
        .cloned()
        .collect::<Vec<_>>()
        .join("");
    OverflowDelivery::Partial {
        delivered_chunks: confirmed,
        total_chunks: chunks.len(),
        last_message_id: last_message_id.to_owned(),
        delivered_prefix: visible,
        continuation_message_ids: continuation_ids,
        uncertain,
        error,
    }
}

/// Whether an edit result may already show the whole final.
///
/// A split edit that sent every character but had one timed-out part must not
/// be followed by a normal resend. Its marked ledger redelivery owns any
/// duplicate risk.
pub fn may_show_whole(result: &OverflowDelivery, content: &str) -> bool {
    matches!(
        result,
        OverflowDelivery::Partial {
            uncertain: true,
            delivered_prefix,
            ..
        } if delivered_prefix.as_str() == content
    )
}

/// State recorded by a stream consumer after it delivered a final.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct StreamedReplyState {
    /// Whether this reply was split over more than one message.
    pub split_delivery: bool,
    /// Whether one part may be visible without a receipt.
    pub delivery_uncertain: bool,
    /// Text the consumer recorded as shown.
    pub delivered_text: String,
}

impl StreamedReplyState {
    /// Whether the stream already showed exactly this final.
    ///
    /// This suppresses a transformed-final edit that would post every chunk a
    /// second time. A split stream that showed only the pre-transform text
    /// returns false, so it still receives the in-place edit.
    pub fn showed_final(&self, final_text: &str) -> bool {
        (self.split_delivery || self.delivery_uncertain)
            && self.delivered_text.trim() == final_text.trim()
    }
}

/// One continuation transport failure.
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuationError {
    /// Provider error text.
    pub message: String,
    /// Structured retry-after value, in seconds.
    pub retry_after_seconds: Option<f64>,
    /// Whether the request class is lost, meaning it may have been accepted.
    pub lost: bool,
}

/// Fail-closed continuation disposition.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum ContinuationFailure {
    /// Do not retry into a Telegram flood penalty.
    FloodWait {
        /// Seconds the provider asked the caller to wait.
        seconds: u64,
    },
    /// The request may have landed and must be treated as uncertain.
    Uncertain {
        /// Redacted explanation for the ledger.
        detail: String,
    },
}

/// Read a Telegram flood wait once, from the structured field or message.
pub fn flood_wait_seconds(error: &ContinuationError) -> Option<u64> {
    if let Some(seconds) = error.retry_after_seconds {
        return Some(whole_seconds(seconds));
    }
    let lower = error.message.to_ascii_lowercase();
    let marker = "retry after";
    let Some(index) = lower.find(marker) else {
        return None;
    };
    let tail = lower
        .get(index.saturating_add(marker.len())..)
        .unwrap_or_default();
    let number: String = tail
        .trim_start()
        .chars()
        .take_while(|ch| ch.is_ascii_digit() || *ch == '.')
        .collect();
    number
        .parse::<f64>()
        .ok()
        .map_or(Some(30), |seconds| Some(whole_seconds(seconds)))
}

/// Convert a provider delay to positive whole seconds without lossy casts.
fn whole_seconds(seconds: f64) -> u64 {
    if !seconds.is_finite() || seconds <= 0.0 {
        return 30;
    }
    seconds
        .clamp(1.0, 86_400.0)
        .ceil()
        .to_string()
        .parse::<u64>()
        .unwrap_or(30)
}

/// The one continuation-failure reader shared by every overflow attempt.
pub fn continuation_failure(error: &ContinuationError) -> Option<ContinuationFailure> {
    if let Some(seconds) = flood_wait_seconds(error) {
        return Some(ContinuationFailure::FloodWait { seconds });
    }
    error.lost.then(|| ContinuationFailure::Uncertain {
        detail: error.message.clone(),
    })
}

/// One parsed markdown link in a larger text.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct MarkdownLink {
    /// Byte offset of the opening `[` (or `![` for an image).
    pub start: usize,
    /// Byte offset one past the closing `)`.
    pub end: usize,
    /// Raw label, still carrying bracket escapes.
    pub label: String,
    /// Raw target.
    pub target: String,
    /// Whether the opening marker was `![`.
    pub image: bool,
}

/// Remove backslash escapes that protect brackets in a link label.
pub fn unescape_md_link_label(label: &str) -> String {
    let mut output = String::with_capacity(label.len());
    let mut chars = label.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            if let Some(next) = chars.next() {
                if matches!(next, '[' | ']') {
                    output.push(next);
                } else {
                    output.push('\\');
                    output.push(next);
                }
            } else {
                output.push('\\');
            }
        } else {
            output.push(ch);
        }
    }
    output
}

/// Find markdown links outside code spans.
///
/// A label accepts one level of balanced brackets and backslash escapes. Plain
/// label text is unlimited; only bracket and escape units are capped, which
/// keeps a long `[\` run linear. The final closing parenthesis is found once,
/// so a malformed target cannot make every later `[` rescan the suffix.
pub fn find_markdown_links(text: &str) -> Vec<MarkdownLink> {
    let mut links = Vec::new();
    let last_close_paren = text.rfind(')');
    let mut index = 0;
    while let Some(rest) = text.get(index..) {
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if ch == '`' {
            if let Some(end) = code_span_end(text, index) {
                index = end;
                continue;
            }
        }
        if ch == '[' {
            if let Some((link, end)) = parse_markdown_link_at(text, index, last_close_paren) {
                links.push(link);
                index = end;
                continue;
            }
        }
        index += ch.len_utf8();
    }
    links
}

/// Decode one markdown link beginning at the opening bracket.
fn parse_markdown_link_at(
    text: &str,
    open: usize,
    last_close_paren: Option<usize>,
) -> Option<(MarkdownLink, usize)> {
    let image = text
        .get(open.saturating_sub(1)..open)
        .is_some_and(|prefix| prefix == "!");
    let start = if image { open.saturating_sub(1) } else { open };
    let mut index = open.checked_add(1)?;
    let mut nested = false;
    let mut units = 0usize;
    let close_label;
    loop {
        let ch = text.get(index..)?.chars().next()?;
        match ch {
            '\\' => {
                units += 1;
                if units > 1_000 {
                    return None;
                }
                index += ch.len_utf8();
                let escaped = text.get(index..)?.chars().next()?;
                index += escaped.len_utf8();
            }
            '[' => {
                if nested {
                    return None;
                }
                nested = true;
                units += 1;
                if units > 1_000 {
                    return None;
                }
                index += ch.len_utf8();
            }
            ']' => {
                if nested {
                    nested = false;
                    index += ch.len_utf8();
                } else {
                    close_label = index;
                    break;
                }
            }
            _ => index += ch.len_utf8(),
        }
        if units > 1_000 {
            return None;
        }
    }
    if close_label == open + 1 {
        return None;
    }
    let label = text.get(open + 1..close_label)?.to_owned();
    if text.get(close_label + 1..close_label + 2) != Some("(") {
        return None;
    }
    let target_start = close_label + 2;
    if last_close_paren.is_none_or(|close| close < target_start) {
        return None;
    }
    let mut target_end = target_start;
    let mut depth = 0usize;
    loop {
        let ch = text.get(target_end..)?.chars().next()?;
        match ch {
            '\\' => {
                target_end += ch.len_utf8();
                let escaped = text.get(target_end..)?.chars().next()?;
                target_end += escaped.len_utf8();
            }
            '(' => {
                depth += 1;
                target_end += ch.len_utf8();
            }
            ')' if depth == 0 => break,
            ')' => {
                depth -= 1;
                target_end += ch.len_utf8();
            }
            _ => target_end += ch.len_utf8(),
        }
    }
    if target_end == target_start {
        return None;
    }
    let target = text.get(target_start..target_end)?.to_owned();
    Some((
        MarkdownLink {
            start,
            end: target_end + 1,
            label,
            target,
            image,
        },
        target_end + 1,
    ))
}

/// Return the end of one code span beginning at `start`.
fn code_span_end(text: &str, start: usize) -> Option<usize> {
    let ticks = text
        .get(start..)?
        .chars()
        .take_while(|ch| *ch == '`')
        .count();
    if ticks == 0 {
        return None;
    }
    let opener_end = start.checked_add(ticks)?;
    let mut index = opener_end;
    while let Some(rest) = text.get(index..) {
        let Some(relative) = rest.find('`') else {
            return None;
        };
        let candidate = index + relative;
        let run = text
            .get(candidate..)?
            .chars()
            .take_while(|ch| *ch == '`')
            .count();
        if run == ticks {
            return Some(candidate + run);
        }
        index = candidate + run;
    }
    None
}

/// Rewrite non-image links outside code spans.
fn rewrite_links<F>(text: &str, mut rewrite: F) -> String
where
    F: FnMut(&MarkdownLink) -> String,
{
    let links = find_markdown_links(text);
    let mut output = String::with_capacity(text.len());
    let mut last = 0;
    for link in links {
        if link.start < last {
            continue;
        }
        if let Some(before) = text.get(last..link.start) {
            output.push_str(before);
        }
        if link.image {
            if let Some(raw) = text.get(link.start..link.end) {
                output.push_str(raw);
            }
        } else {
            output.push_str(&rewrite(&link));
        }
        last = link.end;
    }
    if let Some(rest) = text.get(last..) {
        output.push_str(rest);
    }
    output
}

/// Rewrite `[label](target)` as `label (target)`.
pub fn format_links_label_and_url(text: &str) -> String {
    rewrite_links(text, |link| {
        let label = unescape_md_link_label(&link.label);
        let target = link.target.trim();
        format!("{label} ({target})")
    })
}

/// Rewrite links for LINE, keeping only HTTP targets.
fn format_links_label_and_http_url(text: &str) -> String {
    rewrite_links(text, |link| {
        let target = link.target.trim();
        if starts_http(target) {
            let label = unescape_md_link_label(&link.label);
            format!("{label} ({target})")
        } else {
            link.label.clone()
        }
    })
}

/// Rewrite links for SMS and other surfaces that cannot preserve a target.
pub fn format_links_label_only(text: &str) -> String {
    rewrite_links(text, |link| unescape_md_link_label(&link.label))
}

/// Whether a target is an HTTP or HTTPS URL.
fn starts_http(target: &str) -> bool {
    target
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("http://"))
        || target
            .get(..8)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
}

/// Strip link targets for a plain-text platform.
///
/// With `keep_link_targets`, HTTP targets follow the visible label on a new
/// line so a platform with data detection can turn the address back into a tap
/// target. Non-HTTP targets keep only their labels.
pub fn strip_markdown_links(text: &str, keep_link_targets: bool) -> String {
    rewrite_links(text, |link| {
        let label = unescape_md_link_label(&link.label);
        if !keep_link_targets {
            return label;
        }
        let target = link.target.trim();
        if !starts_http(target) {
            return label;
        }
        let label = label.trim();
        if label == target {
            target.to_owned()
        } else {
            format!("{label}\n{target}")
        }
    })
}

/// Format WhatsApp links as `label (url)`.
pub fn format_whatsapp_links(text: &str) -> String {
    format_links_label_and_url(text)
}

/// Format a Google Chat link label, keeping code spans and converting bold.
fn google_chat_inline(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut index = 0;
    while let Some(rest) = text.get(index..) {
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if ch == '`' {
            if let Some(end) = code_span_end(text, index) {
                if let Some(span) = text.get(index..end) {
                    output.push_str(span);
                }
                index = end;
                continue;
            }
        }
        if rest.starts_with("**") {
            if let Some(relative) = text.get(index + 2..).and_then(|tail| tail.find("**")) {
                let close = index + 2 + relative;
                if let Some(inner) = text.get(index + 2..close) {
                    output.push('*');
                    output.push_str(&google_chat_inline(inner));
                    output.push('*');
                }
                index = close + 2;
                continue;
            }
        }
        output.push(ch);
        index += ch.len_utf8();
    }
    output
}

/// Format Google Chat links as `<url|label>`, preserving code and bold inside
/// a bracketed label.
pub fn format_google_chat_links(text: &str) -> String {
    rewrite_links(text, |link| {
        let url = link.target.trim();
        let label = google_chat_inline(&unescape_md_link_label(&link.label));
        format!("<{url}|{label}>")
    })
}

/// Format LINE links as `label (url)`, matching only HTTP targets.
pub fn format_line_links(text: &str) -> String {
    format_links_label_and_http_url(text)
}

/// Format IRC links as `label (url)`.
pub fn format_irc_links(text: &str) -> String {
    format_links_label_and_url(text)
}

/// Format SMS links as the visible label.
pub fn format_sms_links(text: &str) -> String {
    format_links_label_only(text)
}

/// Escape text for Matrix HTML.
fn html_escape(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => output.push_str("&amp;"),
            '<' => output.push_str("&lt;"),
            '>' => output.push_str("&gt;"),
            '"' => output.push_str("&quot;"),
            '\'' => output.push_str("&#39;"),
            _ => output.push(ch),
        }
    }
    output
}

/// Format Matrix inline text, preserving code spans and converting bold.
fn matrix_inline_html(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut index = 0;
    while let Some(rest) = text.get(index..) {
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if ch == '`' {
            if let Some(end) = code_span_end(text, index) {
                if let Some(inner) = text.get(index + 1..end.saturating_sub(1)) {
                    output.push_str("<code>");
                    output.push_str(&html_escape(inner));
                    output.push_str("</code>");
                }
                index = end;
                continue;
            }
        }
        if rest.starts_with("**") {
            if let Some(relative) = text.get(index + 2..).and_then(|tail| tail.find("**")) {
                let close = index + 2 + relative;
                if let Some(inner) = text.get(index + 2..close) {
                    output.push_str("<strong>");
                    output.push_str(&matrix_inline_html(inner));
                    output.push_str("</strong>");
                }
                index = close + 2;
                continue;
            }
        }
        output.push_str(&html_escape(&ch.to_string()));
        index += ch.len_utf8();
    }
    output
}

/// Format Matrix links as HTML anchors while preserving code and bold in the
/// label.
pub fn format_matrix_links(text: &str) -> String {
    rewrite_links(text, |link| {
        let url = html_escape(link.target.trim());
        let label = matrix_inline_html(&unescape_md_link_label(&link.label));
        format!("<a href=\"{url}\">{label}</a>")
    })
}

/// Style bits carried by a Slack text element.
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
pub struct SlackTextStyle {
    /// Bold style.
    pub bold: bool,
    /// Italic style.
    pub italic: bool,
    /// Strike style.
    pub strike: bool,
    /// Inline-code style.
    pub code: bool,
}

/// One Slack rich-text inline element.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum SlackInlineElement {
    /// Literal text with optional styles.
    Text {
        /// Visible text.
        text: String,
        /// Style bits.
        style: SlackTextStyle,
    },
    /// A link whose rich-text label is literal.
    Link {
        /// Destination URL.
        url: String,
        /// Literal visible label.
        text: String,
    },
    /// A shortcode rendered by Slack's dedicated emoji element.
    Emoji {
        /// Slack shortcode name.
        name: String,
    },
}

/// Merge adjacent text elements with identical styles.
fn push_slack_text(elements: &mut Vec<SlackInlineElement>, text: &str, style: SlackTextStyle) {
    if text.is_empty() {
        return;
    }
    if let Some(SlackInlineElement::Text {
        text: previous,
        style: previous_style,
    }) = elements.last_mut()
    {
        if *previous_style == style {
            previous.push_str(text);
            return;
        }
    }
    elements.push(SlackInlineElement::Text {
        text: text.to_owned(),
        style,
    });
}

/// Render one markdown run into Slack rich-text inline elements.
///
/// URLs and code spans are recognized before emoji shortcodes, so a `:id:`
/// inside either stays literal. Link labels are literal by Slack's rich-text
/// contract. The shortcode matcher is one linear scan, including a long
/// unfinished name.
pub fn slack_inline_elements(text: &str) -> Vec<SlackInlineElement> {
    let mut elements = Vec::new();
    slack_inline_into(text, SlackTextStyle::default(), 0, &mut elements);
    if elements.is_empty() {
        elements.push(SlackInlineElement::Text {
            text: String::new(),
            style: SlackTextStyle::default(),
        });
    }
    elements
}

/// Recursive core of [`slack_inline_elements`].
fn slack_inline_into(
    text: &str,
    style: SlackTextStyle,
    depth: usize,
    elements: &mut Vec<SlackInlineElement>,
) {
    if depth > 8 {
        push_slack_text(elements, text, style);
        return;
    }
    let last_close_paren = text.rfind(')');
    let mut index = 0;
    while let Some(rest) = text.get(index..) {
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if ch == '`' {
            if let Some(end) = code_span_end(text, index) {
                if let Some(inner) = text.get(index + 1..end.saturating_sub(1)) {
                    let mut code_style = style;
                    code_style.code = true;
                    push_slack_text(elements, inner, code_style);
                }
                index = end;
                continue;
            }
        }
        if ch == '[' {
            if let Some((link, end)) = parse_markdown_link_at(text, index, last_close_paren) {
                if !link.image {
                    elements.push(SlackInlineElement::Link {
                        url: link.target.trim().to_owned(),
                        text: unescape_md_link_label(&link.label),
                    });
                    index = end;
                    continue;
                }
            }
        }
        if ch == '<' {
            if let Some((element, end)) = slack_angle_link(text, index) {
                match element {
                    Some(element) => elements.push(element),
                    None => {
                        if let Some(raw) = text.get(index..end) {
                            push_slack_text(elements, raw, style);
                        }
                    }
                }
                index = end;
                continue;
            }
        }
        if ch == ':' {
            if let Some((name, end)) = shortcode_at(text, index) {
                elements.push(SlackInlineElement::Emoji { name });
                index = end;
                continue;
            }
        }
        if let Some((marker, key, length)) = emphasis_marker_at(rest) {
            if let Some(relative) = text
                .get(index + length..)
                .and_then(|tail| tail.find(marker))
            {
                let close = index + length + relative;
                if close > index + length {
                    if let Some(inner) = text.get(index + length..close) {
                        let mut inner_style = style;
                        match key {
                            EmphasisKind::Bold => inner_style.bold = true,
                            EmphasisKind::Italic => inner_style.italic = true,
                            EmphasisKind::Strike => inner_style.strike = true,
                        }
                        slack_inline_into(inner, inner_style, depth + 1, elements);
                    }
                    index = close + length;
                    continue;
                }
            }
        }
        if rest.starts_with("http://") || rest.starts_with("https://") {
            let run_length = rest
                .find(|ch: char| ch.is_whitespace())
                .unwrap_or(rest.len());
            if let Some(run) = rest.get(..run_length) {
                push_slack_text(elements, run, style);
            }
            index += run_length;
            continue;
        }
        push_slack_text(elements, &ch.to_string(), style);
        index += ch.len_utf8();
    }
}

/// Emphasis classes recognized by the Slack inline pass.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum EmphasisKind {
    Bold,
    Italic,
    Strike,
}

/// Detect one emphasis marker at the start of a run.
fn emphasis_marker_at(text: &str) -> Option<(&'static str, EmphasisKind, usize)> {
    if text.starts_with("**") {
        Some(("**", EmphasisKind::Bold, 2))
    } else if text.starts_with("__") {
        Some(("__", EmphasisKind::Bold, 2))
    } else if text.starts_with("~~") {
        Some(("~~", EmphasisKind::Strike, 2))
    } else if text.starts_with('*') {
        Some(("*", EmphasisKind::Italic, 1))
    } else if text.starts_with('_') {
        Some(("_", EmphasisKind::Italic, 1))
    } else {
        None
    }
}

/// Parse a Slack angle link. Returns `Some(None)` for a mention token, which
/// should remain literal because rich text does not interpret mrkdwn.
fn slack_angle_link(text: &str, start: usize) -> Option<(Option<SlackInlineElement>, usize)> {
    let tail = text.get(start + 1..)?;
    let close = tail.find('>')?;
    let body = tail.get(..close)?;
    if body.contains('\n') {
        return None;
    }
    let end = start + 1 + close + 1;
    if let Some(pipe) = body.find('|') {
        let url = body.get(..pipe)?;
        let label = body.get(pipe + 1..)?;
        if has_url_scheme(url) {
            return Some((
                Some(SlackInlineElement::Link {
                    url: url.to_owned(),
                    text: label.to_owned(),
                }),
                end,
            ));
        }
        return Some((None, end));
    }
    if has_url_scheme(body) {
        Some((
            Some(SlackInlineElement::Link {
                url: body.to_owned(),
                text: body.to_owned(),
            }),
            end,
        ))
    } else {
        Some((None, end))
    }
}

/// Whether text begins with a plausible URL scheme.
fn has_url_scheme(text: &str) -> bool {
    let Some(colon) = text.find(':') else {
        return false;
    };
    let scheme = text.get(..colon).unwrap_or_default();
    !scheme.is_empty()
        && scheme
            .chars()
            .next()
            .is_some_and(|ch| ch.is_ascii_alphabetic())
        && scheme
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '+' | '-' | '.'))
}

/// Parse one Slack emoji shortcode at `start`.
fn shortcode_at(text: &str, start: usize) -> Option<(String, usize)> {
    if text.as_bytes().get(start) != Some(&b':') {
        return None;
    }
    if start > 0 {
        let previous = text.get(..start)?.chars().next_back()?;
        if previous.is_alphanumeric() || matches!(previous, '_' | ':') {
            return None;
        }
    }
    let tail = text.get(start + 1..)?;
    let mut base_len = 0;
    for (offset, ch) in tail.char_indices() {
        if ch.is_ascii_lowercase() || ch.is_ascii_digit() || matches!(ch, '_' | '+' | '-') {
            base_len = offset + ch.len_utf8();
        } else {
            break;
        }
    }
    if base_len == 0 {
        return None;
    }
    let base = tail.get(..base_len)?;
    let mut after = start + 1 + base_len;
    let mut full_name = base.to_owned();
    if text
        .get(after..)
        .is_some_and(|rest| rest.starts_with("::skin-tone-"))
    {
        let tone_start = after + "::skin-tone-".len();
        let tone = text.get(tone_start..tone_start + 1)?;
        if !matches!(tone, "2" | "3" | "4" | "5" | "6") {
            return None;
        }
        let close = tone_start + 1;
        if text.as_bytes().get(close) != Some(&b':') {
            return None;
        }
        full_name.push_str("::skin-tone-");
        full_name.push_str(tone);
        after = close;
    }
    if text.as_bytes().get(after) != Some(&b':') {
        return None;
    }
    let after_index = after + 1;
    if let Some(next) = text.get(after_index..)?.chars().next() {
        if next.is_alphanumeric() || matches!(next, '_' | ':') {
            return None;
        }
    }
    if !valid_shortcode_name(base) {
        return None;
    }
    Some((full_name, after_index))
}

/// Whether a base shortcode name contains a letter or is `+1`/`-1`.
fn valid_shortcode_name(name: &str) -> bool {
    matches!(name, "+1" | "-1")
        || (name.chars().any(|ch| ch.is_ascii_lowercase())
            && name.chars().all(|ch| {
                ch.is_ascii_lowercase() || ch.is_ascii_digit() || matches!(ch, '_' | '+' | '-')
            }))
}

/// Commands whose only valid runtime is the session-owning chat.
pub const OWNING_CHAT_COMMANDS: &[&str] = &[
    "new", "stop", "compress", "retry", "undo", "model", "branch", "queue", "steer", "resume",
    "voice", "rollback", "bg", "btw", "discard", "save", "agents",
];

/// Platforms with no messaging ingress, where a session refusal names a
/// session rather than a chat.
const PLATFORMS_WITHOUT_MESSAGING_INGRESS: &[&str] =
    &["local", "api_server", "web", "dashboard", "cli"];

/// Normalize a slash command to its registry name.
fn command_name(command: &str) -> &str {
    command
        .trim()
        .trim_start_matches('/')
        .split_whitespace()
        .next()
        .unwrap_or_default()
}

/// Render a command with exactly one leading slash.
fn shown_command(command: &str) -> String {
    let name = command_name(command);
    if name.is_empty() {
        "This command".to_owned()
    } else {
        format!("/{name}")
    }
}

/// Detail for a refused command on a messaging-owned session.
///
/// The sentence is shared by Desktop, the interactive CLI, and protocol-side
/// methods such as `/btw` and `/bg`, so every client names the chat that can
/// run the command instead of printing only a reason code.
pub fn refused_command_detail(
    command: &str,
    platform: Option<&str>,
    label: Option<&str>,
) -> Option<String> {
    let name = command_name(command);
    if name.is_empty() || !OWNING_CHAT_COMMANDS.contains(&name) {
        return None;
    }
    let shown = label
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map_or_else(|| shown_command(command), ToOwned::to_owned);
    let platform = platform.map(|value| value.trim().to_ascii_lowercase());
    let platform = platform.as_deref().filter(|value| !value.is_empty());
    let label = match platform {
        Some("api_server") | Some("api") => "api",
        Some(value) => value,
        None => "",
    };
    let where_clause = if let Some(platform) = platform {
        if PLATFORMS_WITHOUT_MESSAGING_INGRESS.contains(&platform) {
            format!("the {label} session")
        } else {
            format!("the {label} chat that owns this session")
        }
    } else {
        "the session that owns this conversation".to_owned()
    };
    Some(format!(
        "{shown} runs in {where_clause}, not from this viewer"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn email_entities_decode_once_not_twice() {
        assert_eq!(
            decode_html_entities_once("The token is &amp;lt;APIKEY&amp;gt;"),
            "The token is &lt;APIKEY&gt;"
        );
        assert_eq!(
            email_html_to_text("<p>Don&#39;t &rsquo;&nbsp;&quot;x&quot;</p>"),
            "Don't \u{2019} \"x\""
        );
        assert_eq!(
            email_html_to_text("one<br>two<br/>three"),
            "one\ntwo\nthree"
        );
    }

    #[test]
    fn numeric_and_named_entities_are_text_not_markup() {
        assert_eq!(
            decode_html_entities_once("&#60;b&#62; and &copy;"),
            "<b> and \u{a9}"
        );
        assert_eq!(decode_html_entities_once("&unknown;"), "&unknown;");
    }

    #[test]
    fn google_chat_quote_populates_generic_reply_fields() {
        let message = json!({
            "quotedMessageMetadata": {
                "name": "spaces/S/messages/QUOTED.1",
                "quotedMessageSnapshot": {
                    "sender": "Hermes Bot",
                    "text": "the previous message"
                }
            }
        });
        assert_eq!(
            google_chat_quoted_reply_context(&message),
            ReplyContext {
                reply_to_message_id: Some("spaces/S/messages/QUOTED.1".to_owned()),
                reply_to_text: Some("the previous message".to_owned()),
                reply_to_author_name: Some("Hermes Bot".to_owned()),
            }
        );
        assert_eq!(
            google_chat_quoted_reply_context(&json!({"text": "hi"})),
            ReplyContext::default()
        );
    }

    #[test]
    fn timed_out_continuations_are_counted_once_and_never_resent() {
        let chunks = vec![
            "preview".to_owned(),
            "row 1\n".to_owned(),
            "row 2\n".to_owned(),
            "row 3\n".to_owned(),
        ];
        for lost_index in 0..3 {
            let mut outcomes = vec![ContinuationOutcome::Delivered("201".to_owned()); 3];
            outcomes[lost_index] = ContinuationOutcome::Lost;
            let result = apply_overflow_continuations(&chunks, "100", &outcomes);
            assert!(matches!(
                result,
                OverflowDelivery::Partial {
                    uncertain: true,
                    delivered_chunks: 3,
                    total_chunks: 4,
                    ..
                }
            ));
            assert!(may_show_whole(&result, &chunks.concat()));
        }
    }

    #[test]
    fn a_rewritten_reply_with_a_timed_out_part_is_not_posted_again() {
        let final_text = "answer\n\nplugin footer";
        let state = StreamedReplyState {
            split_delivery: false,
            delivery_uncertain: true,
            delivered_text: final_text.to_owned(),
        };
        assert!(state.showed_final(final_text));
        let pre_transform = StreamedReplyState {
            split_delivery: true,
            delivery_uncertain: false,
            delivered_text: "answer".to_owned(),
        };
        assert!(!pre_transform.showed_final(final_text));
    }

    #[test]
    fn flood_reader_and_lost_reader_share_one_disposition() {
        let flood = ContinuationError {
            message: "retry after 12.5 seconds".to_owned(),
            retry_after_seconds: None,
            lost: false,
        };
        assert_eq!(
            continuation_failure(&flood),
            Some(ContinuationFailure::FloodWait { seconds: 13 })
        );
        let lost = ContinuationError {
            message: "request timed out".to_owned(),
            retry_after_seconds: None,
            lost: true,
        };
        assert!(matches!(
            continuation_failure(&lost),
            Some(ContinuationFailure::Uncertain { .. })
        ));
    }

    #[test]
    fn ledger_owns_an_uncertain_final_without_a_second_send() {
        let mut ledger = DeliveryLedger::new();
        let event = UncertainFinalEvent {
            inbound_message_id: "in-1".to_owned(),
            session_key: "session".to_owned(),
            content: "the complete answer".to_owned(),
            error: "timed out".to_owned(),
            private_reply: true,
        };
        let record = ledger.record_uncertain_final(&event);
        assert_eq!(record.state, DeliveryState::Failed);
        assert_eq!(record.content, event.content);
        assert_eq!(ledger.records().count(), 1);
    }

    #[test]
    fn bracketed_and_escaped_labels_are_links_everywhere() {
        let text = "PR [[Fix] Harden tokens](https://e.com/1) cites [\\[16\\]](https://e.com/2)";
        assert_eq!(
            strip_markdown_links(text, false),
            "PR [Fix] Harden tokens cites [16]"
        );
        assert_eq!(
            strip_markdown_links(text, true),
            "PR [Fix] Harden tokens\nhttps://e.com/1 cites [16]\nhttps://e.com/2"
        );
        assert_eq!(
            format_whatsapp_links("[[Fix] Harden tokens](https://e.com/1)"),
            "[Fix] Harden tokens (https://e.com/1)"
        );
        assert_eq!(
            format_line_links("[\\[16\\]](https://e.com/2)"),
            "[16] (https://e.com/2)"
        );
        assert_eq!(
            format_sms_links("[[Fix] Harden tokens](https://e.com/1)"),
            "[Fix] Harden tokens"
        );
    }

    #[test]
    fn labels_may_be_long_and_links_inside_code_are_ignored() {
        let label = "a".repeat(1_500);
        let formatted = format_irc_links(&format!("[{label}](https://e.com/1)"));
        assert_eq!(formatted, format!("{label} (https://e.com/1)"));
        assert_eq!(
            format_whatsapp_links("`[x](https://e.com/1)` [y](https://e.com/2)"),
            "`[x](https://e.com/1)` y (https://e.com/2)"
        );
    }

    #[test]
    fn malformed_link_scan_does_not_rescan_unclosed_targets() {
        let text = "[a](x ".repeat(50_000);
        let links = find_markdown_links(&text);
        assert!(links.is_empty());
        assert_eq!(format_sms_links(&text), text);
        let elements = slack_inline_elements(&text);
        assert!(
            elements
                .iter()
                .all(|element| matches!(element, SlackInlineElement::Text { .. }))
        );
    }

    #[test]
    fn google_chat_and_matrix_keep_code_and_bold_in_a_link_label() {
        assert_eq!(
            format_google_chat_links("[[Fix] `foo` is **slow**](https://e.com/1)"),
            "<https://e.com/1|[Fix] `foo` is *slow*>"
        );
        assert_eq!(
            format_matrix_links("[[Fix] `foo` **fails**](https://e.com/1)"),
            "<a href=\"https://e.com/1\">[Fix] <code>foo</code> <strong>fails</strong></a>"
        );
    }

    #[test]
    fn slack_turns_shortcodes_into_emoji_but_not_in_urls_or_code() {
        let elements = slack_inline_elements(
            "- Done :white_check_mark: **bold :tada:** `:tada:` at 10:30:45 via pkg:mod:fn [:x: y](https://e.com/:x:/z)",
        );
        let names: Vec<&str> = elements
            .iter()
            .filter_map(|element| match element {
                SlackInlineElement::Emoji { name } => Some(name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(names, vec!["white_check_mark", "tada"]);
        assert!(elements.iter().any(|element| matches!(
            element,
            SlackInlineElement::Link { url, text }
                if url == "https://e.com/:x:/z" && text == ":x: y"
        )));
        assert!(elements.iter().any(|element| matches!(
            element,
            SlackInlineElement::Text { text, .. } if text.contains("10:30:45 via pkg:mod:fn")
        )));
    }

    #[test]
    fn slack_keeps_shortcode_shapes_in_urls_and_code_literal() {
        for text in [
            "see https://e.com/a/:id:/edit",
            "![chart](https://e.com/plot?q=:id:)",
            "[Chart](https://e.com/plot?q=:id: \"Plot\")",
            "[Use `foo`](https://e.com?q=:id:)",
            "``a `b` :id: c``",
        ] {
            let elements = slack_inline_elements(&format!("{text} :tada:"));
            let names: Vec<&str> = elements
                .iter()
                .filter_map(|element| match element {
                    SlackInlineElement::Emoji { name } => Some(name.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(names, vec!["tada"], "{text}");
        }
    }

    #[test]
    fn a_long_unfinished_shortcode_stays_linear_text() {
        let text = format!(":{}", "a".repeat(200_000));
        assert_eq!(
            slack_inline_elements(&text),
            vec![SlackInlineElement::Text {
                text: text.clone(),
                style: SlackTextStyle::default(),
            }]
        );
    }

    #[test]
    fn messaging_session_refusal_names_the_owning_chat() {
        assert_eq!(
            refused_command_detail("/btw tell me", Some("telegram"), None),
            Some(
                "/btw runs in the telegram chat that owns this session, not from this viewer"
                    .to_owned()
            )
        );
        assert_eq!(
            refused_command_detail("rollback 1", Some("matrix"), None),
            Some(
                "/rollback runs in the matrix chat that owns this session, not from this viewer"
                    .to_owned()
            )
        );
        assert_eq!(refused_command_detail("help", Some("telegram"), None), None);
    }
}
