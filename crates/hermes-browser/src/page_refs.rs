//! Reading-order page listings and identity-checked actions on opaque refs.
//!
//! Refs live in a named isolated world in each document. The browser associates
//! a ref with one element for that element's entire life, while this module
//! performs checked CDP input, exact-value reporting, and display redaction.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::time::Duration;

use hermes_core::{HermesError, HermesResult};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::time::{Instant, sleep};

use crate::cdp::{CdpTransport, MAX_DOM_SNAPSHOT_CHARS, PendingDialog};

/// Default maximum number of controls emitted by one page listing.
pub const DEFAULT_PAGE_LIST_ITEMS: usize = 60;
/// Largest caller-selectable control limit for one page listing.
pub const MAX_PAGE_LIST_ITEMS: usize = 500;
/// Maximum number of non-control text characters emitted by one page listing.
pub const MAX_PAGE_LIST_TEXT_CHARS: usize = 4_000;
/// Maximum number of changed controls reported in each change category.
pub const MAX_PAGE_ACTION_CHANGES: usize = 12;
/// Maximum UTF-8 byte length of an opaque element ref.
pub const MAX_PAGE_REF_BYTES: usize = 64;
/// Maximum Unicode character length of a page-list filter.
pub const MAX_PAGE_FIND_CHARS: usize = 4_096;

const QUIET: Duration = Duration::from_millis(150);
const NO_ANSWER: Duration = Duration::from_millis(500);
const STILL: Duration = Duration::from_millis(80);
const SETTLE: Duration = Duration::from_secs(2);
const LOAD: Duration = Duration::from_secs(10);
const POLL: Duration = Duration::from_millis(50);
const FILL_FOCUS_TIMEOUT: Duration = Duration::from_secs(5);
const WORLD_NAME: &str = "hermes_page_list";
const CONTEXT_ERRORS: &[&str] = &[
    "Cannot find context",
    "uniqueContextId not found",
    "Execution context was destroyed",
    "Promise was collected",
    "Inspected target navigated",
];

/// Return the five-letter, document-specific prefix used for opaque refs.
///
/// The numeric suffix is allocated separately and is never reused within the
/// document, including when an application replaces a control with an identical
/// one at the same coordinates.
#[must_use]
pub fn document_ref_tag(loader_id: &str) -> String {
    let digest = Sha256::digest(loader_id.as_bytes());
    let number = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]);
    (0..5)
        .map(|power| {
            let divisor = 26_u32.pow(power);
            char::from_u32(u32::from(b'a') + (number / divisor) % 26).unwrap_or('a')
        })
        .collect()
}

/// Metadata consulted when deciding whether a field's value must stay hidden.
///
/// All available metadata should be supplied, not just the accessible name.
/// Card and one-time-code hints often occur in a title, label, or placeholder
/// while the visible name is only "Digits" or "Valid until".
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FieldMetadata<'a> {
    /// HTML tag name, case-insensitive.
    pub tag: &'a str,
    /// HTML input type, case-insensitive.
    pub input_type: &'a str,
    /// HTML `name` attribute.
    pub name: &'a str,
    /// HTML `id` attribute.
    pub id: &'a str,
    /// ARIA label.
    pub aria_label: &'a str,
    /// Placeholder text.
    pub placeholder: &'a str,
    /// Title text.
    pub title: &'a str,
    /// HTML `autocomplete` attribute.
    pub autocomplete: &'a str,
    /// Text of associated labels and ARIA-labelled-by elements, including slots.
    pub labels: &'a [&'a str],
    /// Explicit ARIA role, case-insensitive.
    pub role: &'a str,
    /// Whether this is a contenteditable text-bearing control.
    pub content_editable: bool,
}

/// Whether a password, card, expiry, or one-time-code field must be masked.
///
/// Checkbox-like and button-like inputs are not treated as text secrets just
/// because their metadata contains a sensitive word. Select fields are checked
/// as well, since expiry month and year are frequently implemented as selects.
#[must_use]
pub fn is_sensitive_field(metadata: &FieldMetadata<'_>) -> bool {
    const PER_ATTRIBUTE_CHARS: usize = 1_024;
    const TOTAL_METADATA_CHARS: usize = 8_192;

    let input_type = metadata.input_type.to_ascii_lowercase();
    if input_type == "password" {
        return true;
    }
    let autocomplete = metadata.autocomplete.to_ascii_lowercase();
    if autocomplete.split_whitespace().any(|word| {
        matches!(
            word,
            "cc-number"
                | "cc-csc"
                | "cc-exp"
                | "cc-exp-month"
                | "cc-exp-year"
                | "one-time-code"
                | "current-password"
                | "new-password"
        )
    }) {
        return true;
    }
    let tag = metadata.tag.to_ascii_lowercase();
    let text_control = matches!(tag.as_str(), "input" | "select" | "textarea")
        || metadata.role.eq_ignore_ascii_case("textbox")
        || metadata.content_editable;
    if !text_control
        || (tag == "input"
            && matches!(
                input_type.as_str(),
                "checkbox" | "radio" | "submit" | "reset" | "button" | "image" | "file"
            ))
    {
        return false;
    }
    let mut metadata_text = String::new();
    for part in [
        metadata.name,
        metadata.id,
        metadata.aria_label,
        metadata.placeholder,
        metadata.title,
    ]
    .into_iter()
    .chain(metadata.labels.iter().copied())
    {
        let remaining = TOTAL_METADATA_CHARS.saturating_sub(metadata_text.chars().count());
        if remaining == 0 {
            break;
        }
        let part = part.chars().take(PER_ATTRIBUTE_CHARS).collect::<String>();
        let used = remaining.min(part.chars().count().saturating_add(1));
        metadata_text.extend(part.chars().chain(std::iter::once(' ')).take(used));
    }
    let expanded = split_camel_case(&metadata_text);
    let plain = normalize_metadata_words(&metadata_text);
    let plain_expanded = normalize_metadata_words(&expanded);
    let words = format!("{plain} {plain_expanded}");
    has_sensitive_words(&words)
}

fn split_camel_case(input: &str) -> String {
    let mut output = String::with_capacity(input.len().saturating_mul(2));
    let mut previous_lower = false;
    for character in input.chars() {
        if previous_lower && character.is_ascii_uppercase() {
            output.push(' ');
        }
        previous_lower = character.is_ascii_lowercase();
        output.push(character);
    }
    output
}

fn normalize_metadata_words(input: &str) -> String {
    input
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect()
}

fn has_phrase(words: &str, phrase: &str) -> bool {
    let words = words.split_whitespace().collect::<Vec<_>>();
    let phrase = phrase.split_whitespace().collect::<Vec<_>>();
    !phrase.is_empty()
        && words
            .windows(phrase.len())
            .any(|candidate| candidate == phrase.as_slice())
}

fn has_any_phrase(words: &str, phrases: &[&str]) -> bool {
    phrases.iter().any(|phrase| has_phrase(words, phrase))
}

fn has_sensitive_words(words: &str) -> bool {
    if has_any_phrase(
        words,
        &[
            "card number",
            "card no",
            "cardnumber",
            "ccnumber",
            "ccnum",
            "cc num",
            "cc number",
            "pan",
            "cvc",
            "cvc2",
            "cvv",
            "cvv2",
            "csc",
            "security code",
            "securitycode",
            "card code",
            "cardcode",
            "verificationcode",
            "exp month",
            "expmonth",
            "expiry month",
            "expirymonth",
            "expiration month",
            "expirationmonth",
            "exp mm",
            "expmm",
            "ccmonth",
            "exp year",
            "expyear",
            "expiry year",
            "expiryyear",
            "expiration year",
            "expirationyear",
            "exp yy",
            "expyy",
            "exp yyyy",
            "expyyyy",
            "ccyear",
            "exp",
            "expiry",
            "expiration",
            "expiry date",
            "expirydate",
            "expiration date",
            "expirationdate",
            "mm yy",
            "mmyy",
            "mm yyyy",
            "mmyyyy",
            "valid thru",
            "validthru",
            "onetime",
            "twofactor",
            "onetimecode",
            "twofactorcode",
            "password",
            "passcode",
            "passphrase",
            "pin",
            "pw",
            "pwd",
            "secret",
            "token",
            "auth code",
            "6 digit code",
            "otp",
            "totp",
            "2fa",
            "mfa",
            "verification code",
        ],
    ) {
        return true;
    }
    let tokens = words.split_whitespace().collect::<Vec<_>>();
    let phrase_qualifier = has_any_phrase(words, &["one time", "two factor"]);
    let token_qualifier = tokens.iter().any(|word| {
        matches!(
            *word,
            "onetime"
                | "twofactor"
                | "otp"
                | "totp"
                | "2fa"
                | "mfa"
                | "verification"
                | "security"
                | "passcode"
                | "auth"
                | "authentication"
                | "authenticator"
                | "sms"
        )
    });
    let secret_suffix = tokens
        .iter()
        .any(|word| matches!(*word, "code" | "pin" | "token"));
    (phrase_qualifier || token_qualifier) && secret_suffix
}

/// List visible text and interactive controls through `transport`.
///
/// The filter matches complete control metadata and full text blocks, including
/// text beyond the portion displayed without a filter. Cross-origin frames are
/// named in the result but their contents are never read.
pub async fn page_list(transport: &dyn CdpTransport, find: &str) -> HermesResult<String> {
    page_list_with_limit(transport, find, DEFAULT_PAGE_LIST_ITEMS).await
}

/// List visible text and at most `max_items` interactive controls.
pub async fn page_list_with_limit(
    transport: &dyn CdpTransport,
    find: &str,
    max_items: usize,
) -> HermesResult<String> {
    validate_find(find)?;
    if max_items == 0 || max_items > MAX_PAGE_LIST_ITEMS {
        return Err(HermesError::Validation(format!(
            "max_items must be between 1 and {MAX_PAGE_LIST_ITEMS}"
        )));
    }
    if let Some(dialog) = peek_dialog(transport) {
        return Ok(dialog_line(&dialog));
    }
    let result = match call(
        transport,
        "list",
        &[
            json!(find),
            json!(max_items),
            json!(MAX_PAGE_LIST_TEXT_CHARS),
        ],
    )
    .await
    {
        Ok(result) => result,
        Err(error) => {
            if matches!(&error, HermesError::Timeout(_))
                && let Some(dialog) = peek_dialog(transport)
            {
                return Ok(dialog_line(&dialog));
            }
            return Err(error);
        }
    };
    Ok(render_page_list(find, &result))
}

/// Click exactly the element named by `reference` and report observable changes.
///
/// Identity, visibility, disabled state, occlusion through slots and nested
/// frames, and a stable post-scroll position are checked immediately before the
/// real mouse events are sent. A nested listed control is treated as an
/// occluder, never as a convenient alternative target.
pub async fn click_ref(transport: &dyn CdpTransport, reference: &str) -> HermesResult<String> {
    validate_ref(reference)?;
    let before = start_action(transport).await?;
    checked(
        reference,
        &call(transport, "aim", &[json!(reference)]).await?,
    )?;
    let started = Instant::now();
    let aim = loop {
        let aim = call(
            transport,
            "still",
            &[json!(reference), json!(STILL.as_millis())],
        )
        .await?;
        if aim.get("moved").and_then(Value::as_bool) == Some(true) {
            if started.elapsed() > SETTLE {
                return Err(HermesError::Conflict(format!(
                    "{reference} keeps moving. Nothing was clicked; stop what moves it, or try again later"
                )));
            }
            sleep(POLL).await;
            continue;
        }
        if aim.get("error").is_some() {
            return Err(HermesError::Conflict(format!(
                "{reference} was there, but the page changed when it was scrolled into view. Nothing was clicked; call page_list() to see the page now"
            )));
        }
        break aim;
    };
    let x = finite_number(&aim, "x")?;
    let y = finite_number(&aim, "y")?;
    if let Err(error) = transport.click(x, y).await {
        if transport.is_closed() || is_tab_closed_error(&error) {
            return Ok(closed_tab_report(&format!("clicked {reference}")));
        }
        if matches!(&error, HermesError::Timeout(_))
            && let Some(dialog) = peek_dialog(transport)
        {
            return Ok(format!("clicked {reference}\n{}", dialog_line(&dialog)));
        }
        return Err(error);
    }
    changes(transport, format!("clicked {reference}"), before).await
}

/// Replace a field's complete value or add a select option by displayed label.
///
/// Existing selections in a multi-select are preserved. Text is inserted in one
/// CDP operation over the current selection, only after focus and target checks
/// pass again. Browser normalization is verified afterwards and any mismatch is
/// reported without exposing a sensitive field's value.
pub async fn fill_ref(
    transport: &dyn CdpTransport,
    reference: &str,
    text: &str,
) -> HermesResult<String> {
    validate_ref(reference)?;
    if text.len() > MAX_DOM_SNAPSHOT_CHARS {
        return Err(HermesError::Validation(format!(
            "browser text input exceeds {MAX_DOM_SNAPSHOT_CHARS} bytes"
        )));
    }
    let mut before = start_action(transport).await?;
    before.fill = Some((reference.to_owned(), text.to_owned()));
    let result = match tokio::time::timeout(
        FILL_FOCUS_TIMEOUT,
        call(transport, "fill", &[json!(reference), json!(text)]),
    )
    .await
    {
        Ok(Ok(target)) => target,
        Ok(Err(error)) => {
            if matches!(&error, HermesError::Timeout(_))
                && let Some(dialog) = peek_dialog(transport)
            {
                return Ok(format!(
                    "{reference} was not filled\n{}",
                    dialog_line(&dialog)
                ));
            }
            return Err(error);
        }
        Err(_elapsed) => {
            if let Some(dialog) = peek_dialog(transport) {
                return Ok(format!(
                    "{reference} was not filled\n{}",
                    dialog_line(&dialog)
                ));
            }
            return Err(HermesError::Timeout("browser fill focus".to_owned()));
        }
    };
    let target = checked(reference, &result)?;
    if target.get("type").and_then(Value::as_bool) == Some(true) {
        checked(
            reference,
            &call(transport, "ready", &[json!(reference)]).await?,
        )?;
        let input = if text.is_empty() {
            if target.get("empty").and_then(Value::as_bool) == Some(true) {
                None
            } else {
                Some(press_backspace(transport).await)
            }
        } else {
            Some(transport.type_text(text).await)
        };
        if let Some(Err(error)) = input {
            if transport.is_closed() || is_tab_closed_error(&error) {
                return Ok(closed_tab_report(&format!("filled {reference}")));
            }
            if matches!(&error, HermesError::Timeout(_))
                && let Some(dialog) = peek_dialog(transport)
            {
                return Ok(format!("filled {reference}\n{}", dialog_line(&dialog)));
            }
            return Err(error);
        }
    }
    changes(transport, format!("filled {reference}"), before).await
}

fn validate_find(find: &str) -> HermesResult<()> {
    if find.chars().count() > MAX_PAGE_FIND_CHARS {
        return Err(HermesError::Validation(format!(
            "find must not exceed {MAX_PAGE_FIND_CHARS} characters"
        )));
    }
    Ok(())
}

fn validate_ref(reference: &str) -> HermesResult<()> {
    let valid = reference.len() <= MAX_PAGE_REF_BYTES
        && reference.len() > 5
        && reference.as_bytes()[..5].iter().all(u8::is_ascii_lowercase)
        && reference.as_bytes()[5..].iter().all(u8::is_ascii_digit)
        && reference.as_bytes()[5] != b'0';
    if valid {
        return Ok(());
    }
    Err(HermesError::Validation(
        "ref must be an unmodified opaque ref returned by page_list".to_owned(),
    ))
}

#[derive(Debug)]
struct ActionBaseline {
    location: PageLocation,
    fill: Option<(String, String)>,
}

#[derive(Debug)]
struct PageLocation {
    document: String,
    url: String,
    tabs: BTreeMap<String, String>,
}

async fn start_action(transport: &dyn CdpTransport) -> HermesResult<ActionBaseline> {
    if let Some(dialog) = peek_dialog(transport) {
        return Err(HermesError::Conflict(dialog_line(&dialog)));
    }
    call(transport, "before", &[]).await?;
    Ok(ActionBaseline {
        location: page_location(transport).await?,
        fill: None,
    })
}

async fn page_location(transport: &dyn CdpTransport) -> HermesResult<PageLocation> {
    let (document, url) = page_frame_location(transport).await?;
    let tabs = page_target_locations(transport).await;
    Ok(PageLocation {
        document,
        url,
        tabs,
    })
}

async fn page_frame_location(transport: &dyn CdpTransport) -> HermesResult<(String, String)> {
    let frame = transport.command("Page.getFrameTree", json!({})).await?;
    let frame = frame
        .get("frameTree")
        .and_then(|tree| tree.get("frame"))
        .ok_or_else(|| {
            HermesError::Protocol("Page.getFrameTree returned no root frame".to_owned())
        })?;
    let document = required_frame_string(frame, "loaderId")?.to_owned();
    let mut url = required_frame_string(frame, "url")?.to_owned();
    if let Some(fragment) = frame.get("urlFragment").and_then(Value::as_str) {
        url.push_str(fragment);
    }
    Ok((document, url))
}

async fn page_target_locations(transport: &dyn CdpTransport) -> BTreeMap<String, String> {
    transport
        .page_targets()
        .await
        .unwrap_or_default()
        .into_iter()
        .filter(|target| target.kind == "page")
        .map(|target| (target.id, target.url))
        .collect()
}

fn required_frame_string<'a>(frame: &'a Value, field: &str) -> HermesResult<&'a str> {
    frame.get(field).and_then(Value::as_str).ok_or_else(|| {
        HermesError::Protocol(format!(
            "Page.getFrameTree root frame has no string {field}"
        ))
    })
}

enum PageSettlement {
    Ready(PageLocation, bool),
    Report(String),
}

async fn settle_page(
    transport: &dyn CdpTransport,
    did: &str,
    before_document: &str,
) -> HermesResult<PageSettlement> {
    sleep(POLL).await;
    let started = Instant::now();
    let (mut now, new_document) = loop {
        if transport.is_closed() {
            return Ok(PageSettlement::Report(closed_tab_report(did)));
        }
        if let Some(dialog) = peek_dialog(transport) {
            return Ok(PageSettlement::Report(format!(
                "{did}\n{}",
                dialog_line(&dialog)
            )));
        }
        let observed = async {
            let (document, url) = page_frame_location(transport).await?;
            let now = PageLocation {
                document,
                url,
                tabs: BTreeMap::new(),
            };
            let quiet = call(transport, "quiet", &[]).await?;
            Ok::<_, HermesError>((now, quiet))
        }
        .await;
        let (now, quiet) = match observed {
            Ok(observed) => observed,
            Err(error) => {
                if transport.is_closed() || is_tab_closed_error(&error) {
                    return Ok(PageSettlement::Report(closed_tab_report(did)));
                }
                if matches!(&error, HermesError::Timeout(_))
                    && let Some(dialog) = peek_dialog(transport)
                {
                    return Ok(PageSettlement::Report(format!(
                        "{did}\n{}",
                        dialog_line(&dialog)
                    )));
                }
                return Err(error);
            }
        };
        let new_document = now.document.as_str() != before_document;
        let moved = quiet.get("moved").and_then(Value::as_bool) == Some(true);
        let idle = quiet.get("idle").and_then(Value::as_f64).unwrap_or(0.0);
        let threshold = if moved { QUIET } else { NO_ANSWER };
        let ready = quiet.get("ready").and_then(Value::as_str) == Some("complete");
        let done = if new_document {
            ready
        } else {
            idle >= threshold.as_secs_f64() * 1_000.0
        };
        let budget = if new_document { LOAD } else { SETTLE };
        if done || started.elapsed() > budget {
            break (now, new_document);
        }
        sleep(POLL).await;
    };
    now.tabs = page_target_locations(transport).await;
    Ok(PageSettlement::Ready(now, new_document))
}

async fn changes(
    transport: &dyn CdpTransport,
    did: String,
    before: ActionBaseline,
) -> HermesResult<String> {
    if let Some(dialog) = peek_dialog(transport) {
        return Ok(format!("{did}\n{}", dialog_line(&dialog)));
    }
    let (now, new_document) = match settle_page(transport, &did, &before.location.document).await? {
        PageSettlement::Ready(now, new_document) => (now, new_document),
        PageSettlement::Report(report) => return Ok(report),
    };
    let mut output = vec![did.clone()];
    if now.url != before.location.url {
        output.push(format!("url: {}", crate::tools::scrub_url_value(&now.url)));
    }
    for (target, url) in &now.tabs {
        if !before.location.tabs.contains_key(target) {
            output.push(format!(
                "new tab {target} (open that tab to use it): {}",
                crate::tools::scrub_url_value(url)
            ));
        }
    }
    if new_document {
        output.push("new page:".to_owned());
        let listing = match page_list(transport, "").await {
            Ok(listing) => listing,
            Err(error) => {
                if transport.is_closed() || is_tab_closed_error(&error) {
                    return Ok(closed_tab_report(&did));
                }
                if matches!(&error, HermesError::Timeout(_))
                    && let Some(dialog) = peek_dialog(transport)
                {
                    return Ok(format!("{did}\n{}", dialog_line(&dialog)));
                }
                return Err(error);
            }
        };
        output.push(listing);
        return Ok(output.join("\n"));
    }

    let mut arguments = vec![json!(MAX_PAGE_ACTION_CHANGES)];
    if let Some((reference, text)) = &before.fill {
        arguments.push(json!(reference));
        arguments.push(json!(text));
    }
    let answer = match call(transport, "after", &arguments).await {
        Ok(answer) => answer,
        Err(error) => {
            if transport.is_closed() || is_tab_closed_error(&error) {
                return Ok(closed_tab_report(&did));
            }
            if matches!(&error, HermesError::Timeout(_))
                && let Some(dialog) = peek_dialog(transport)
            {
                return Ok(format!("{did}\n{}", dialog_line(&dialog)));
            }
            return Err(error);
        }
    };
    if let Some(held) = answer.get("held").filter(|held| !held.is_null()) {
        if let Some(value) = held.get("value").and_then(Value::as_str) {
            output.push(format!(
                "but the page changed the value: it holds {value:?}"
            ));
        } else {
            output.push("but the page changed the value: it is not what was given".to_owned());
        }
    }
    append_strings(&mut output, "notice: ", answer.get("notices"));
    for (field, label) in [
        ("changed", "changed"),
        ("added", "added"),
        ("gone", "gone"),
        ("redrawn", "new ref"),
    ] {
        if let Some(part) = answer.get(field) {
            append_strings(&mut output, &format!("{label}: "), part.get("lines"));
            let count = part.get("n").and_then(Value::as_u64).unwrap_or(0);
            let shown = part
                .get("lines")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            let shown = u64::try_from(shown).unwrap_or(u64::MAX);
            let more = count.saturating_sub(shown);
            if more > 0 {
                output.push(format!(
                    "({more} more {field}: page_list() shows the page now)"
                ));
            }
        }
    }
    if output.len() == 1 {
        output.push("no control, notice or url changed".to_owned());
    }
    Ok(output.join("\n"))
}

fn append_strings(output: &mut Vec<String>, prefix: &str, values: Option<&Value>) {
    if let Some(values) = values.and_then(Value::as_array) {
        output.extend(
            values
                .iter()
                .filter_map(Value::as_str)
                .map(|value| format!("{prefix}{value}")),
        );
    }
}

fn closed_tab_report(did: &str) -> String {
    format!("{did}\nthis tab closed: open or select another tab to continue")
}

fn is_tab_closed_error(error: &HermesError) -> bool {
    let message = error.to_string().to_ascii_lowercase();
    message.starts_with("tab-closed:")
        || message.contains("tab closed")
        || message.contains("target closed")
        || message.contains("target session is already closed")
        || message.contains("websocket is already closed")
        || message.contains("session with given id not found")
        || message.contains("detached while handling command")
        || message.contains("session closed")
        || message.contains("no target with given id")
        || (message.contains("target") && message.contains("not found"))
}

fn peek_dialog(transport: &dyn CdpTransport) -> Option<PendingDialog> {
    transport.peek_pending_dialogs().into_iter().next()
}

pub(crate) fn dialog_line(dialog: &PendingDialog) -> String {
    let kind = if dialog.dialog_type.is_empty() {
        "native"
    } else {
        dialog.dialog_type.as_str()
    };
    format!(
        "a {kind} dialog is open: {:?}. Answer it with the browser dialog action",
        dialog.message
    )
}

async fn press_backspace(transport: &dyn CdpTransport) -> HermesResult<()> {
    for event_type in ["rawKeyDown", "keyUp"] {
        transport
            .command(
                "Input.dispatchKeyEvent",
                json!({
                    "type": event_type,
                    "key": "Backspace",
                    "code": "Backspace",
                    "windowsVirtualKeyCode": 8,
                    "nativeVirtualKeyCode": 8,
                }),
            )
            .await?;
    }
    Ok(())
}

fn finite_number(value: &Value, field: &str) -> HermesResult<f64> {
    value
        .get(field)
        .and_then(Value::as_f64)
        .filter(|number| number.is_finite() && *number >= 0.0)
        .ok_or_else(|| {
            HermesError::Protocol(format!(
                "ref action returned no finite non-negative {field} coordinate"
            ))
        })
}

fn render_page_list(find: &str, page: &Value) -> String {
    let mut lines = Vec::new();
    if let Some(url) = page.get("url").and_then(Value::as_str)
        && !url.is_empty()
    {
        lines.push(crate::tools::scrub_url_value(url));
    }
    if let Some(title) = page.get("title").and_then(Value::as_str)
        && !title.is_empty()
    {
        lines.push(title.to_owned());
    }
    append_strings(&mut lines, "notice: ", page.get("notices"));
    append_strings(&mut lines, "", page.get("lines"));
    let more = page.get("more").and_then(Value::as_u64).unwrap_or(0);
    if more > 0 {
        lines.push(format!(
            "({more} more controls: page_list(find='text') or max_items=)"
        ));
    }
    let cut_text = page.get("cutText").and_then(Value::as_u64).unwrap_or(0);
    if cut_text > 0 {
        lines.push(format!(
            "({cut_text} more characters of text: use a narrower page_list filter)"
        ));
    }
    let listed = page
        .get("lines")
        .and_then(Value::as_array)
        .is_some_and(|lines| !lines.is_empty());
    if !listed {
        if find.is_empty() {
            lines.push("(empty; the page may still be loading)".to_owned());
        } else {
            lines.push(format!("(nothing matches {find:?})"));
        }
    }
    if let Some(skipped) = page.get("skipped").and_then(Value::as_array) {
        for raw in skipped.iter().filter_map(Value::as_str) {
            let scrubbed = crate::tools::scrub_url_value(raw);
            lines.push(format!("(frame from another site, not listed: {scrubbed})"));
        }
    }
    lines.join("\n")
}

fn field_text(answer: &Value, field: &str) -> String {
    match answer.get(field) {
        Some(Value::String(value)) => value.clone(),
        Some(Value::Number(number)) => number.to_string(),
        _ => String::new(),
    }
}

fn checked(reference: &str, answer: &Value) -> HermesResult<Value> {
    let Some(kind) = answer.get("error").and_then(Value::as_str) else {
        return Ok(answer.clone());
    };
    let string = |field: &str| answer.get(field).and_then(Value::as_str).unwrap_or("");
    let message = match kind {
        "stale" => {
            return Err(HermesError::Conflict(format!(
                "{reference} is gone: the page changed. Call page_list() for current refs"
            )));
        }
        "hidden" => {
            return Err(HermesError::Conflict(format!(
                "{reference} is not visible. Open whatever contains it first, then call page_list()"
            )));
        }
        "disabled" => {
            return Err(HermesError::Conflict(format!(
                "{reference} is disabled or read-only"
            )));
        }
        "focus" => {
            return Err(HermesError::Conflict(format!(
                "{reference} did not keep the focus: the page moved it elsewhere. Nothing was typed; call page_list() to see the page now"
            )));
        }
        "covered" => {
            return Err(HermesError::Conflict(format!(
                "{reference} is covered by {:?}. Nothing was done; close or finish that first",
                string("by")
            )));
        }
        "trim" => format!(
            "{reference} was not changed: the field would drop the extra spaces in it. Leave them out"
        ),
        "line" => format!(
            "{reference} was not changed: it holds one line, and the text has a line break. To submit, press Enter"
        ),
        "range" => format!(
            "{reference} was not changed: it takes a number from {} to {}{}",
            field_text(answer, "min"),
            field_text(answer, "max"),
            if field_text(answer, "step") == "any" {
                ", any step".to_owned()
            } else {
                format!(" in steps of {}", field_text(answer, "step"))
            }
        ),
        "length" => format!(
            "{reference} was not changed: it takes at most {} characters, not {}",
            field_text(answer, "max"),
            field_text(answer, "given")
        ),
        "option" => {
            let options = answer
                .get("options")
                .and_then(Value::as_array)
                .map_or_default(|options| {
                    options
                        .iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(" | ")
                });
            format!("{reference} has no such option. Options: {options}")
        }
        "kind" => format!(
            "{reference} is a {}, not a text field{}",
            string("kind"),
            if string("kind") == "file" {
                ": use a file upload action"
            } else {
                ": use click_ref()"
            }
        ),
        "format" => {
            let example = match string("kind") {
                "date" => "2026-12-31",
                "time" => "14:30",
                "datetime-local" => "2026-12-31T14:30",
                "month" => "2026-12",
                "week" => "2026-W52",
                "color" => "#3366ff",
                _ => "12.5",
            };
            format!(
                "{reference} was not changed: a {} field takes a value such as {example}",
                string("kind")
            )
        }
        other => {
            return Err(HermesError::Protocol(format!(
                "unknown ref action error '{other}'"
            )));
        }
    };
    Err(HermesError::Validation(message))
}

async fn call(
    transport: &dyn CdpTransport,
    function: &str,
    arguments: &[Value],
) -> HermesResult<Value> {
    let encoded = arguments
        .iter()
        .map(serde_json::to_string)
        .collect::<Result<Vec<_>, _>>()?;
    let expression = format!("H.{function}({})", encoded.join(","));
    let mut last_error = None;
    for attempt in 0..2 {
        match call_in_current_document(transport, &expression).await {
            Ok(value) => return Ok(value),
            Err(error) if is_context_error(&error) => {
                if attempt == 0 {
                    sleep(Duration::from_millis(100)).await;
                }
                last_error = Some(error);
            }
            Err(error) => return Err(error),
        }
    }
    Err(last_error.unwrap_or_else(|| {
        HermesError::Protocol("ref action execution context disappeared".to_owned())
    }))
}

fn is_context_error(error: &HermesError) -> bool {
    let message = error.to_string();
    CONTEXT_ERRORS.iter().any(|part| message.contains(part))
}

async fn call_in_current_document(
    transport: &dyn CdpTransport,
    expression: &str,
) -> HermesResult<Value> {
    let frame = transport.command("Page.getFrameTree", json!({})).await?;
    let root = frame
        .get("frameTree")
        .and_then(|tree| tree.get("frame"))
        .ok_or_else(|| {
            HermesError::Protocol("Page.getFrameTree returned no root frame".to_owned())
        })?;
    let frame_id = required_frame_string(root, "id")?;
    let loader_id = required_frame_string(root, "loaderId")?;
    let context = transport
        .create_page_ref_world(frame_id, WORLD_NAME)
        .await?;
    let _ = transport.enable_page_ref_focus().await;
    let tag = document_ref_tag(loader_id);
    let setup = PAGE_SETUP.replacen("tag: 'e'", &format!("tag: '{tag}'"), 1);
    evaluate(transport, context, &setup, false).await?;
    evaluate(transport, context, expression, true).await
}

async fn evaluate(
    transport: &dyn CdpTransport,
    context: u64,
    expression: &str,
    require_value: bool,
) -> HermesResult<Value> {
    let context = i64::try_from(context).map_err(|_| {
        HermesError::Protocol("page-ref execution context exceeds the CDP integer range".to_owned())
    })?;
    let response = transport
        .evaluate_page_ref(expression, Some(context), true)
        .await?;
    if let Some(details) = response.get("exceptionDetails") {
        let rendered = crate::url_policy::redact_display_text(&details.to_string());
        let bounded = rendered.chars().take(512).collect::<String>();
        return Err(HermesError::Protocol(format!(
            "ref action JavaScript evaluation failed: {bounded}"
        )));
    }
    let value = response
        .get("result")
        .and_then(|result| result.get("value"))
        .cloned()
        .unwrap_or(Value::Null);
    if require_value && value.is_null() {
        return Err(HermesError::Protocol(
            "ref action returned no value".to_owned(),
        ));
    }
    Ok(value)
}

const PAGE_SETUP: &str = r#"
(() => {
  if (Object.hasOwn(globalThis, 'H')) return true;
  const SEL = 'a[href],button,input:not([type=hidden]),select,textarea,summary,[contenteditable=""],[contenteditable=true i],' +
    '[contenteditable=plaintext-only i],[onclick],[tabindex]:not([tabindex="-1"]),' +
    ['button','link','checkbox','radio','switch','tab','menuitem','menuitemcheckbox','menuitemradio','option',
     'combobox','textbox','searchbox','slider','spinbutton','treeitem','gridcell'].map(r => `[role=${r}]`).join(',');
  const NOTICE = '[role=alert],[role=status],[aria-live=polite],[aria-live=assertive]';
  const INPUT = {checkbox:'checkbox', radio:'radio', range:'slider', number:'spinbutton', search:'searchbox',
    submit:'button', reset:'button', button:'button', image:'button', file:'file', color:'color'};
  const H = globalThis.H = {tag: 'e', refs: new Map(), ids: new WeakMap(), n: 0, last: new Map(), notices: new Set(), at: 0, moved: false};
  const flat = s => String(s ?? '').replace(/\s+/g, ' ').trim();
  const cut = (s, n) => { s = flat(s); return s.length > n ? s.slice(0, n - 1) + '\u2026' : s; };
  const climb = (el, test) => { let n = el; while (n && !(n.nodeType === 1 && test(n))) n = n.assignedSlot || n.parentNode || n.host; return n || null; };
  const slotted = el => [...el.querySelectorAll('slot')].flatMap(s => s.assignedNodes({flatten: true}));
  const watched = new WeakSet();
  const watch = root => { if (!watched.has(root)) { watched.add(root);
    new MutationObserver(() => { H.at = performance.now(); H.moved = true; })
      .observe(root, {subtree: true, childList: true, attributes: true, characterData: true}); } };
  const roots = () => {
    const out = [], skipped = [];
    const add = (root, x, y, depth) => {
      if (depth > 16 || out.length >= 64) return;
      watch(root); out.push({root, x, y});
      for (const el of root.querySelectorAll('*')) {
        if (el.shadowRoot) add(el.shadowRoot, x, y, depth + 1);
        if (el.tagName === 'IFRAME' || el.tagName === 'FRAME') {
          let doc = null; try { doc = el.contentDocument; } catch {}
          const r = el.getBoundingClientRect(), hidden = r.width <= 0 || r.height <= 0;
          if (!hidden && doc && doc.documentElement)
            add(doc, x + r.left + el.clientLeft, y + r.top + el.clientTop, depth + 1);
          else if (!hidden && el.isConnected && skipped.length < 20) skipped.push(cut(el.title || el.name || el.src, 60));
        }
      }
    };
    add(document, 0, 0, 0);
    return {out, skipped};
  };
  const shown = el => { const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0 && el.checkVisibility({visibilityProperty: true}) && !climb(el, n => n.inert); };
  const face = el => shown(el) ? el : [...(el.labels || [])].find(shown) || null;
  const role = el => { const t = el.tagName, given = el.getAttribute('role');
    if (given) return cut(given.trim().split(/\s+/)[0], 32);
    if (t === 'A') return 'link'; if (t === 'SELECT') return 'select'; if (t === 'INPUT') return INPUT[el.type] || 'textbox';
    if (t === 'TEXTAREA' || el.isContentEditable) return 'textbox'; return 'button'; };
  const text = el => [el, ...slotted(el)].map(n => n.innerText ?? n.textContent).join(' ');
  const field = el => /^(INPUT|SELECT|TEXTAREA)$/.test(el.tagName);
  const fullName = el => {
    const by = (el.getAttribute('aria-labelledby') || '').split(/\s+/).filter(Boolean)
      .map(id => el.getRootNode().getElementById?.(id)).filter(Boolean).map(text).join(' ');
    const label = [...(el.labels || [])].map(l => { const c = l.cloneNode(true);
      c.querySelectorAll('select,textarea,option').forEach(x => x.remove()); return [c, ...slotted(l)].map(n => n.textContent).join(' '); }).join(' ');
    const img = field(el) ? null : el.querySelector('[aria-label],img[alt],svg title');
    for (const s of [by, el.getAttribute('aria-label'), label, field(el) || secret(el) ? '' : text(el),
        /^(submit|reset|button)$/.test(el.type) ? el.value : '', el.placeholder,
        img && (img.getAttribute('aria-label') || img.alt || img.textContent), el.title, el.alt, el.name])
      if (flat(s)) return flat(s);
    return ''; };
  const name = el => cut(fullName(el), 80);
  const words = el => {
    const ids = (el.getAttribute('aria-labelledby') || '').split(/\s+/).filter(Boolean);
    const sources = [el.name, el.id, el.getAttribute('aria-label'), el.placeholder, el.title,
      ...[...(el.labels || [])].flatMap(l => [l, ...slotted(l)]).map(n => n.textContent), ...ids.map(id => el.getRootNode().getElementById?.(id)?.textContent)];
    const all = []; let left = 8192;
    for (const source of sources) {
      if (left <= 0) break;
      const part = cut(source, Math.min(1024, left));
      all.push(part); left -= part.length + 1;
    }
    const joined = all.join(' '), plain = s => s.toLowerCase().replace(/[^a-z0-9]+/g, ' ');
    return plain(joined) + ' ' + plain(joined.replace(/([a-z])([A-Z])/g, '$1 $2')); };
  const SECRET = [
    'card number', 'card no', 'cardnumber', 'ccnumber', 'ccnum', 'cc num', 'cc number', 'pan',
    'cvc', 'cvc2', 'cvv', 'cvv2', 'csc', 'security code', 'securitycode', 'card code', 'cardcode', 'verificationcode',
    'exp month', 'expmonth', 'expiry month', 'expirymonth', 'expiration month', 'expirationmonth', 'exp mm', 'expmm', 'ccmonth',
    'exp year', 'expyear', 'expiry year', 'expiryyear', 'expiration year', 'expirationyear',
    'exp yy', 'expyy', 'exp yyyy', 'expyyyy', 'ccyear',
    'exp', 'expiry', 'expiration', 'expiry date', 'expirydate', 'expiration date', 'expirationdate',
    'mm yy', 'mmyy', 'mm yyyy', 'mmyyyy', 'valid thru', 'validthru',
    'onetime', 'twofactor', 'onetimecode', 'twofactorcode',
    'password', 'passcode', 'passphrase', 'pin', 'pw', 'pwd', 'secret', 'token', 'auth code',
    '6 digit code', 'otp', 'totp', '2fa', 'mfa', 'verification code'
  ];
  const hasPhrase = (tokens, phrase) => {
    const wanted = phrase.split(' ');
    return tokens.some((_, start) => wanted.every((word, offset) => tokens[start + offset] === word)); };
  const secretWords = el => {
    const tokens = words(el).split(/\s+/).filter(Boolean);
    const phraseQualifier = hasPhrase(tokens, 'one time') || hasPhrase(tokens, 'two factor');
    const tokenQualifier = tokens.some(word => ['onetime', 'twofactor', 'otp', 'totp', '2fa', 'mfa',
      'verification', 'security', 'passcode', 'auth', 'authentication', 'authenticator', 'sms'].includes(word));
    const suffix = tokens.some(word => ['code', 'pin', 'token'].includes(word));
    return SECRET.some(phrase => hasPhrase(tokens, phrase)) || (phraseQualifier || tokenQualifier) && suffix; };
  const secret = el => el.type === 'password' ||
    /\b(cc-(number|csc|exp|exp-month|exp-year)|one-time-code|(current|new)-password)\b/i.test(el.getAttribute('autocomplete') || '') ||
    ((/^(INPUT|SELECT|TEXTAREA)$/.test(el.tagName) || el.getAttribute('role') === 'textbox' || el.isContentEditable) &&
      !/^(checkbox|radio|submit|reset|button|image|file)$/.test(el.type) && secretWords(el));
  const chosen = el => { const all = [...el.selectedOptions].map(o => JSON.stringify(cut(o.label, 40)));
    return (all.slice(0, 6).join(', ') || '""') + (all.length > 6 ? ` and ${all.length - 6} more` : ''); };
  const state = el => { const s = [];
    const hide = secret(el);
    if (hide && el.value) s.push('filled');
    if (el.tagName === 'SELECT') { if (!hide) s.push((el.multiple ? 'several allowed = ' : '= ') + chosen(el));
      if (el.options.length < 13) s.push('of ' + [...el.options].map(o => cut(o.label, 24)).join(' | '));
      else s.push(el.options.length + ' options'); }
    else if (el.type === 'checkbox' || el.type === 'radio') s.push(el.checked ? 'checked' : 'unchecked');
    else if (!hide && (el.tagName === 'TEXTAREA' || el.tagName === 'INPUT' && !/^(submit|reset|button|image|file)$/.test(el.type))) {
      if (el.value) s.push('= ' + JSON.stringify(cut(el.value, 60)));
      if (/^(date|time|datetime-local|month|week)$/.test(el.type)) s.push(el.type); }
    for (const a of ['checked', 'selected', 'expanded', 'pressed']) {
      const v = el.getAttribute('aria-' + a); if (v === 'true' || (v === 'false' && a !== 'selected')) s.push(v === 'true' ? a : 'not ' + a); }
    if (el.getAttribute('aria-current') && el.getAttribute('aria-current') !== 'false') s.push('current');
    if (el.getAttribute('aria-invalid') === 'true') s.push('invalid');
    if (el.matches(':disabled') || el.getAttribute('aria-disabled') === 'true') s.push('disabled');
    return s.join(' '); };
  const REF_LIMIT = 4096;
  const ref = el => { let id = H.ids.get(el);
    if (id && H.refs.has(id)) return id;
    if (H.refs.size >= REF_LIMIT) {
      // The map is full: drop the oldest entry, and its element's id with it,
      // so one page can never grow the map past the limit.
      const oldest = H.refs.keys().next().value;
      const live = H.refs.get(oldest).deref();
      H.refs.delete(oldest);
      if (live) H.ids.delete(live);
    }
    id = H.tag + (++H.n); H.ids.set(el, id); H.refs.set(id, new WeakRef(el)); return id; };
  const scan = () => {
    const {out, skipped} = roots(), items = [], notices = new Set();
    for (const {root, x, y} of out) {
      for (const el of root.querySelectorAll(SEL)) {
        const f = face(el); if (!f) continue;
        const n = name(el);
        if (!n && !field(el) && el.querySelector(SEL)) continue;
        if (!el.matches('a,button,input,select,textarea,summary,[role],[contenteditable]') && el.querySelector(SEL)) continue;
        const r = f.getBoundingClientRect();
        items.push({el, off: el.matches(':disabled') || el.getAttribute('aria-disabled') === 'true', line: [role(el), JSON.stringify(n), state(el)].filter(Boolean).join(' '),
          near: y + r.bottom > 0 && y + r.top < innerHeight && x + r.right > 0 && x + r.left < innerWidth});
      }
      for (const el of root.querySelectorAll(NOTICE)) {
        const t = shown(el) && cut(text(el), 200); if (t && notices.size < 20) notices.add(t); }
    }
    // Dead references are swept once per scan, not once per element, and at
    // most one page of new references is handed out per scan.
    for (const [key, weak] of H.refs) if (!weak.deref()) H.refs.delete(key);
    const before = H.n;
    for (const i of items) { if (H.n - before >= REF_LIMIT) break; i.ref = ref(i.el); }
    return {items, notices, skipped, out};
  };
  const keep = s => { H.last = new Map(s.items.map(i => [i.ref, i.line])); H.notices = s.notices; };
  const find = id => { const el = H.refs.get(id)?.deref(); return el && el.isConnected ? el : null; };
  const inside = (n, test) => !!n && ((n.nodeType === 1 && test(n)) || inside(n.assignedSlot, test) || inside(n.parentElement, test));
  const read = s => {
    const lines = [], at = new Map(s.items.map(i => [i.el, i]));
    for (const {root} of s.out) {
      const walk = document.createTreeWalker(root === document ? document.body || root : root.body || root,
        NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, n => n.nodeType === 1 && /^(SCRIPT|STYLE|NOSCRIPT|TEMPLATE|SVG|OPTION)$/i.test(n.tagName)
          ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT);
      for (let n = walk.nextNode(), last = null; n; n = walk.nextNode()) {
        if (n.nodeType === 1) { if (at.has(n)) { lines.push(at.get(n)); last = null; } continue; }
        const p = n.parentElement, words = flat(n.data);
        if (!p || !words || !p.checkVisibility({visibilityProperty: true})) continue;
        if (inside(n, e => at.has(e) || (e.tagName === 'LABEL' && e.control))) continue;
        let block = p; while (block.parentElement && getComputedStyle(block).display.startsWith('inline')) block = block.parentElement;
        if (last && last.block === block) last.full += ' ' + words;
        else lines.push(last = {block, full: (/^H[1-6]$/.test(block.tagName) ? '# ' : '') + words});
      }
    }
    for (const i of lines) if (i.ref) i.full = i.line + ' ' + fullName(i.el); else i.line = cut(i.full, 400);
    return lines;
  };
  H.list = (want, max, budget) => {
    const s = scan(); keep(s);
    const w = flat(want).toLowerCase();
    const all = read(s).filter(i => !w || i.full.toLowerCase().includes(w));
    if (w) for (const i of all) if (!i.ref && !i.line.toLowerCase().includes(w))
      i.line = '\u2026' + cut(i.full.slice(Math.max(0, i.full.toLowerCase().indexOf(w) - 100)), 400);
    const hits = all.filter(i => i.ref).sort((a, b) => a.off - b.off || b.near - a.near);
    const show = new Set(hits.slice(0, max));
    let left = budget, cutText = 0;
    const lines = [];
    for (const i of all) {
      if (i.ref) { if (show.has(i)) lines.push(i.ref + ' ' + i.line); }
      else if (i.line.length <= left) { left -= i.line.length; lines.push(i.line); }
      else cutText += i.line.length;
    }
    return {url: location.href, title: cut(document.title, 100), more: hits.length - show.size, cutText,
      skipped: s.skipped, notices: [...s.notices], lines};
  };
  H.before = () => { keep(scan()); H.at = performance.now(); H.moved = false; return true; };
  H.quiet = () => ({idle: performance.now() - H.at, moved: H.moved, ready: document.readyState});
  const off = el => el.matches(':disabled') || el.getAttribute('aria-disabled') === 'true';
  const hit = (doc, x, y) => {
    let el = doc.elementFromPoint(x, y);
    while (el && el.shadowRoot) { const inner = el.shadowRoot.elementFromPoint(x, y); if (!inner || inner === el) break; el = inner; }
    return el; };
  const slotAt = (host, f, x, y) => host.shadowRoot && climb(f, n => n === host) && [...f.querySelectorAll('slot')].find(s =>
    s.assignedNodes({flatten: true}).some(n => { if (n.nodeType !== 3) return false;
      const range = n.ownerDocument.createRange(); range.selectNodeContents(n);
      return [...range.getClientRects()].some(r => x >= r.left && x <= r.right && y >= r.top && y <= r.bottom); }));
  const reach = (id, own, scroll = true) => {
    const el = find(id); if (!el) return {error: 'stale'};
    const f = face(el); if (!f) return {error: 'hidden'};
    if (off(el)) return {error: 'disabled'};
    if (scroll) f.scrollIntoView({block: 'center', inline: 'center', behavior: 'instant'});
    const box = [...f.getClientRects()].find(r => r.width > 0 && r.height > 0);
    if (!box) return {error: 'hidden'};
    let first;
    for (const [u, v] of [[.5, .5], [.15, .5], [.85, .5], [.5, .15], [.5, .85]]) {
      const at = land(el, f, box.left + box.width * u, box.top + box.height * v, own);
      if (!at.error) return at;
      first ||= at;
    }
    return first;
  };
  const land = (el, f, x, y, own) => {
    let doc = f.ownerDocument, top = hit(doc, x, y);
    const by = e => ({error: 'covered', by: cut((e.id ? '#' + e.id + ' ' : '') + (name(e) || e.tagName.toLowerCase()), 80)});
    if (!top) return {error: 'hidden'};
    const labels = [...(el.labels || [])], mine = n => n === f || n === el || labels.includes(n);
    const got = climb(slotAt(top, f, x, y) || top, n => mine(n) || (own && (n.matches(SEL) || (n.tagName === 'LABEL' && n.control))));
    if (!got || !mine(got)) return by(got || top);
    for (let frame = doc.defaultView.frameElement; frame; frame = doc.defaultView.frameElement) {
      const r = frame.getBoundingClientRect(), css = getComputedStyle(frame);
      x = r.left + (frame.clientLeft + parseFloat(css.paddingLeft) + x) * (r.width / frame.offsetWidth);
      y = r.top + (frame.clientTop + parseFloat(css.paddingTop) + y) * (r.height / frame.offsetHeight);
      doc = frame.ownerDocument; top = hit(doc, x, y);
      if (!top) return {error: 'hidden'};
      if (top !== frame) return by(top);
    }
    return {x, y};
  };
  H.aim = id => reach(id, true);
  H.still = (id, ms) => new Promise(done => {
    const first = reach(id, true), end = performance.now() + ms;
    if (first.error) return done(first);
    const look = () => {
      const at = reach(id, true, false);
      if (at.error || Math.abs(at.x - first.x) >= 1 || Math.abs(at.y - first.y) >= 1) done({moved: true});
      else if (performance.now() >= end) { H.at = performance.now(); H.moved = false; done(at); }
      else setTimeout(look, 8); };
    look(); });
  const focused = el => { let a = document.activeElement;
    for (;;) { let inner = a?.shadowRoot?.activeElement;
      if (!inner && a?.tagName === 'IFRAME') try { inner = a.contentDocument?.activeElement; } catch {}
      if (!inner) return !!a && !/^I?FRAME$/.test(a.tagName) && climb(a, n => n === el || n.matches(SEL)) === el;
      a = inner; } };
  const locked = el => off(el) || el.readOnly || el.getAttribute('aria-readonly') === 'true';
  const fire = el => setTimeout(() => { for (const t of ['input', 'change']) el.dispatchEvent(new Event(t, {bubbles: true})); }, 0);
  const taken = (el, value) => {
    const kind = el.tagName === 'TEXTAREA' ? 'textarea' : el.type, copy = el.cloneNode(false);
    copy.value = value;
    const kept = copy.value;
    if (kind === 'range') return value.trim() !== '' && Number(kept) === Number(value) ? {kept}
      : {error: 'range', min: cut(el.min || '0', 32), max: cut(el.max || '100', 32), step: cut(el.step || '1', 32)};
    if (kind === 'color') return kept === value.toLowerCase() ? {kept} : {error: 'format', kind};
    if (/^(date|time|datetime-local|month|week|number)$/.test(kind)) return kept || !value ? {kept} : {error: 'format', kind};
    if (kind !== 'textarea' && /[\r\n]/.test(value)) return {error: 'line'};
    if (/^(email|url)$/.test(kind) && kept !== value) return {error: 'trim'};
    return el.maxLength >= 0 && kept.length > el.maxLength ? {error: 'length', max: el.maxLength, given: kept.length} : {kept}; };
  const option = (el, value) => {
    const all = [...el.options], v = flat(value), low = v.toLowerCase();
    const o = all.find(o => flat(o.label) === v) || all.find(o => flat(o.label).toLowerCase() === low) ||
      all.find(o => flat(o.value).toLowerCase() === low);
    if (o) return {o};
    const long = v.length > 1 && v.endsWith('\u2026') ? all.filter(o => flat(o.label).startsWith(v.slice(0, -1))) : [];
    return long.length === 1 ? {o: long[0]}
      : {error: 'option', options: (long.length ? long : all).slice(0, 40).map(o => cut(o.label, 200))}; };
  const held = (id, value) => {
    const el = find(id); if (!el) return null;
    if (el.tagName === 'SELECT') { if (option(el, value).o?.selected) return null; }
    else if (field(el) ? el.value === taken(el, value).kept : flat(text(el)) === flat(value)) return null;
    return secret(el) ? {} : {value: el.tagName === 'SELECT' ? chosen(el) : cut(field(el) ? el.value : text(el), 60)}; };
  H.fill = (id, value) => {
    const at = reach(id, false); if (at.error) return at;
    const el = find(id), select = el.tagName === 'SELECT', input = el.tagName === 'INPUT';
    if (locked(el)) return {error: 'disabled'};
    if (input && /^(checkbox|radio|submit|reset|button|image|file)$/.test(el.type)) return {error: 'kind', kind: el.type};
    if (!field(el) && !el.isContentEditable) return {error: 'kind', kind: role(el)};
    const start = performance.now();
    el.focus();
    if (performance.now() - start > 2000) return {error: 'focus'};
    if (!el.isConnected) return {error: 'stale'};
    if (locked(el)) return {error: 'disabled'};
    if (select) {
      const {o, ...no} = option(el, value);
      if (!o) return no;
      if (o.disabled || o.parentElement.disabled) return {error: 'disabled'};
      o.selected = true; fire(el); return {done: true};
    }
    if (field(el)) { const t = taken(el, value); if (t.error) return t; }
    if (input && /^(date|time|datetime-local|month|week|color|range)$/.test(el.type)) {
      const proto = el.ownerDocument.defaultView.HTMLInputElement.prototype;
      Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, value); fire(el); return {done: true};
    }
    if (el.select) el.select(); else el.ownerDocument.getSelection().selectAllChildren(el);
    return {type: true, empty: !(el.value ?? el.textContent)};
  };
  H.ready = id => { const at = reach(id, false); const el = find(id);
    if (at.error) return at;
    return locked(el) ? {error: 'disabled'} : focused(el) ? {} : {error: 'focus'}; };
  H.after = (max, id, value) => {
    const old = H.last, seen = H.notices, s = scan(); keep(s);
    const now = new Map(s.items.map(i => [i.ref, i.line]));
    const added = [...now].filter(([k]) => !old.has(k)), gone = [...old].filter(([k]) => !now.has(k)), redrawn = [];
    for (const g of [...gone]) {
      const n = added.findIndex(a => a[1] === g[1]);
      if (n >= 0) { redrawn.push(added.splice(n, 1)[0]); gone.splice(gone.indexOf(g), 1); }
    }
    const row = ([k, v]) => k + ' ' + v;
    const part = a => ({n: a.length, lines: a.slice(0, max)});
    return {held: id ? held(id, value) : null, notices: [...s.notices].filter(t => !seen.has(t)),
      changed: part([...now].filter(([k, v]) => old.has(k) && old.get(k) !== v).map(([k, v]) => k + ' ' + v)),
      added: part(added.map(row)), gone: part(gone.map(row)), redrawn: part(redrawn.map(row))};
  };
  return true;
})()
"#;

pub use crate::page_refs_redaction::redact_browser_input;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeSet;
    use std::fmt::Write as _;

    use super::{FieldMetadata, document_ref_tag, is_sensitive_field, redact_browser_input};

    #[test]
    fn document_tags_are_lowercase_and_do_not_collide_for_sample_loaders() {
        let tags = (0..50)
            .map(|index| document_ref_tag(&format!("LOADER{index}")))
            .collect::<BTreeSet<_>>();
        assert_eq!(tags.len(), 50);
        assert!(
            tags.iter()
                .all(|tag| { tag.len() == 5 && tag.bytes().all(|byte| byte.is_ascii_lowercase()) })
        );
        assert_ne!(document_ref_tag("loader-a"), document_ref_tag("loader-b"));
    }

    #[test]
    fn every_field_metadata_surface_recognizes_sensitive_values() {
        let cases = [
            FieldMetadata {
                input_type: "password",
                ..FieldMetadata::default()
            },
            FieldMetadata {
                tag: "input",
                aria_label: "Pay with",
                title: "Card number",
                ..FieldMetadata::default()
            },
            FieldMetadata {
                tag: "input",
                name: "cc_number",
                ..FieldMetadata::default()
            },
            FieldMetadata {
                tag: "input",
                name: "cardNumber",
                ..FieldMetadata::default()
            },
            FieldMetadata {
                tag: "input",
                name: "pan",
                ..FieldMetadata::default()
            },
            FieldMetadata {
                tag: "select",
                name: "exp_month",
                ..FieldMetadata::default()
            },
            FieldMetadata {
                tag: "input",
                labels: &["Valid until"],
                placeholder: "MM/YY",
                ..FieldMetadata::default()
            },
            FieldMetadata {
                tag: "input",
                placeholder: "Verification code",
                aria_label: "Digits",
                ..FieldMetadata::default()
            },
            FieldMetadata {
                tag: "input",
                name: "totp",
                ..FieldMetadata::default()
            },
            FieldMetadata {
                tag: "input",
                autocomplete: "section-checkout one-time-code",
                ..FieldMetadata::default()
            },
            FieldMetadata {
                tag: "input",
                title: "Card    Number",
                ..FieldMetadata::default()
            },
        ];
        for metadata in cases {
            assert!(is_sensitive_field(&metadata), "{metadata:?}");
        }
        assert!(!is_sensitive_field(&FieldMetadata {
            tag: "input",
            aria_label: "City",
            ..FieldMetadata::default()
        }));
        assert!(!is_sensitive_field(&FieldMetadata {
            tag: "input",
            input_type: "checkbox",
            aria_label: "Save card number for later",
            ..FieldMetadata::default()
        }));
    }

    #[test]
    fn fill_ref_text_is_masked_exactly_like_fill_input_text() {
        let input = "fill_input('#password', 'hunter2')\nfill_ref('abcde2', 'hunter2')\ntype_text('hunter2')";
        let output = redact_browser_input(input);
        assert_eq!(
            output,
            "fill_input('#password', '***')\nfill_ref('abcde2', '***')\ntype_text('***')"
        );
        assert!(!output.contains("hunter2"));
        assert_eq!(
            redact_browser_input("fill_input('#p', text='secret')"),
            "fill_input('#p', text='***')"
        );
        assert_eq!(
            redact_browser_input("fill_ref('abcde2', text='secret')"),
            "fill_ref('abcde2', text='***')"
        );
    }

    #[test]
    fn redaction_covers_bindings_expressions_splats_and_javascript_values() {
        let source = concat!(
            "pw = 'bound-secret'\n",
            "params = {'text': f\"dict-secret\"}\n",
            "fill_input('#p', 'prefix' + pw)\n",
            "fill_ref('abcde2', **params)\n",
            "type_text(*[pw])\n",
            "document.querySelector('#p').value = 'js-secret'\n",
        );
        let output = redact_browser_input(source);
        for secret in ["bound-secret", "dict-secret", "prefix", "js-secret"] {
            assert!(!output.contains(secret), "{secret} leaked in {output}");
        }
        assert!(output.contains("fill_input('#p', '***' + pw)"));
        assert!(output.contains("fill_ref('abcde2', **params)"));
        assert!(output.contains("type_text(*[pw])"));
        assert!(output.contains("document.querySelector('#p').value = '***'"));
    }

    #[test]
    fn redaction_preserves_multiline_shape_and_leaves_comparisons_alone() {
        let source =
            "fill_ref('abcde2', '''secret\nvalue''')\nif field.value == 'comparison':\n    pass\n";
        let output = redact_browser_input(source);
        assert!(output.contains("'''***'''"));
        assert!(output.contains("field.value == 'comparison'"));
        assert!(!output.contains("secret\nvalue"));
    }

    #[test]
    fn expanded_sensitive_vocabulary_covers_every_text_bearing_control() {
        for label in [
            "cvv2",
            "cvc2",
            "PIN",
            "pw",
            "pwd",
            "Card no",
            "MM/YYYY",
            "MM/YY",
            "6-digit code",
            "passcode",
            "otp",
            "totp",
            "client secret",
            "token",
            "auth code",
            "verification code",
        ] {
            assert!(
                is_sensitive_field(&FieldMetadata {
                    tag: "input",
                    aria_label: label,
                    ..FieldMetadata::default()
                }),
                "missing {label}"
            );
        }
        for metadata in [
            FieldMetadata {
                tag: "textarea",
                aria_label: "PIN",
                ..FieldMetadata::default()
            },
            FieldMetadata {
                tag: "div",
                role: "textbox",
                aria_label: "CVV2",
                ..FieldMetadata::default()
            },
            FieldMetadata {
                tag: "div",
                content_editable: true,
                aria_label: "Authentication token",
                ..FieldMetadata::default()
            },
        ] {
            assert!(is_sensitive_field(&metadata), "{metadata:?}");
        }
    }

    #[test]
    fn utf8_literals_and_unicode_binding_names_are_masked_without_truncation() {
        assert_eq!(
            redact_browser_input("fill_ref('abcde1', 'päss')"),
            "fill_ref('abcde1', '***')"
        );
        let output = redact_browser_input(
            "pässwort = 'hunter2'\nfill_ref('abcde1', pässwort)\ntype_text('密码')",
        );
        assert!(output.contains("fill_ref('abcde1', pässwort)"));
        assert!(!output.contains("hunter2"));
        assert!(!output.contains("密码"));
        assert!(output.ends_with("type_text('***')"));
    }

    #[test]
    fn assignment_and_scope_binding_forms_cover_upstream_ast_cases() {
        let sources = [
            "sel, pw = '#p', 'hunter2'\nfill_ref(sel, pw)",
            "first, *rest = ['#p', 'hunter2']\nfill_ref('abcde1', rest)",
            "first, second, third = ['#p', 'hunter2']\nfill_ref('abcde1', third)",
            "pw = other = 'hunter2'\nfill_ref('abcde1', other)",
            "pw: str = 'hunter2'\nfill_ref('abcde1', pw)",
            "pw = 'prefix'\npw += 'hunter2'\nfill_ref('abcde1', pw)",
            "(pw := 'hunter2')\nfill_ref('abcde1', pw)",
            "for pw in ['hunter2']:\n    fill_ref('abcde1', pw)",
            "with secret_value('hunter2') as pw:\n    fill_ref('abcde1', pw)",
            "[fill_ref('abcde1', pw) for pw in ['hunter2']]",
            "def go(pw):\n    fill_ref('abcde1', pw)\ngo('hunter2')",
        ];
        for source in sources {
            let output = redact_browser_input(source);
            assert!(output.contains("fill_ref"), "unexpected fallback: {output}");
            assert!(!output.contains("hunter2"), "leaked in {output}");
        }
    }

    #[test]
    fn fstring_interpolation_nested_braces_and_pep701_quotes_are_scanned() {
        let sources = [
            "print(f\"{fill_ref('abcde1', 'hunter2')}\")",
            r#"print(f"{fill_ref('abcde1', "hunter2")}")"#,
            "print(rf\"{{not_a_call()}} {fill_ref('abcde1', 'hunter2')}\")",
            "print(f\"{ {'answer': fill_ref('abcde1', 'hunter2')} }\")",
        ];
        for source in sources {
            let output = redact_browser_input(source);
            assert!(output.contains("fill_ref"), "unexpected fallback: {output}");
            assert!(!output.contains("hunter2"), "leaked in {output}");
        }
    }

    #[test]
    fn malformed_oversized_and_excessively_nested_snippets_fail_closed() {
        let deeply_nested = format!(
            "{}fill_ref('abcde1', 'hunter2'){}",
            "(".repeat(40),
            ")".repeat(40)
        );
        let oversized = format!(
            "{}fill_ref('abcde1', 'hunter2')",
            "x".repeat(256 * 1024 + 1)
        );
        for source in [
            "fill_ref('abcde1', 'hunter2)".to_owned(),
            "fill_ref('abcde1', 'hunter2'".to_owned(),
            deeply_nested,
            oversized,
        ] {
            let output = redact_browser_input(&source);
            assert_eq!(output, "[REDACTED_BROWSER_INPUT]");
            assert!(!output.contains("hunter2"));
        }
    }

    #[test]
    fn multiline_value_assignments_mask_the_complete_rhs_expression() {
        let source = concat!(
            "el.value = '''first\nhunter2'''\n",
            "other.value = (\n    'second' +\n    'hunter3'\n)\n",
            "if field.value == 'comparison':\n    pass\n",
        );
        let output = redact_browser_input(source);
        for secret in ["first\nhunter2", "second", "hunter3"] {
            assert!(!output.contains(secret), "{secret} leaked in {output}");
        }
        assert!(output.contains("field.value == 'comparison'"));
    }

    #[test]
    fn deep_binding_recursion_and_value_lookahead_remain_fail_closed() {
        let mut source = "p0 = 'hunter2'\n".to_owned();
        for index in 1..60 {
            let _ = writeln!(source, "p{index} = p{}", index - 1);
        }
        source.push_str("object.value\nfill_ref('abcde1', p59)");
        let output = redact_browser_input(&source);
        assert!(!output.contains("hunter2"), "leaked in {output}");
        assert!(output.contains("object.value"));
    }

    #[test]
    fn keyword_only_arguments_do_not_count_as_typed_positional_values() {
        assert_eq!(
            redact_browser_input("fill_ref(text='secret', ref='abcde1')"),
            "fill_ref(text='***', ref='abcde1')"
        );
    }

    #[test]
    fn secret_editable_names_never_fall_back_to_typed_content() {
        let full_name = super::PAGE_SETUP
            .split("const fullName =")
            .nth(1)
            .and_then(|source| source.split("const name =").next())
            .unwrap();
        assert!(full_name.contains("field(el) || secret(el) ? '' : text(el)"));
        assert!(super::PAGE_SETUP.contains("el.getAttribute('role') === 'textbox'"));
        assert!(super::PAGE_SETUP.contains("el.isContentEditable"));
    }

    #[test]
    fn insert_text_dictionary_offsets_include_leading_whitespace() {
        for (source, expected) in [
            (
                "send('Input.insertText', {text: 'hunter2'})\nremember('visible')",
                "send('Input.insertText', {text: '***'})\nremember('visible')",
            ),
            (
                "send(\n  'Input.insertText',\n  {\n    text: 'hunter2'\n  }\n)\nremember('visible')",
                "send(\n  'Input.insertText',\n  {\n    text: '***'\n  }\n)\nremember('visible')",
            ),
        ] {
            assert_eq!(redact_browser_input(source), expected);
        }
    }

    #[test]
    fn dense_walrus_inputs_fail_closed_before_quadratic_binding_scans() {
        let dense = format!("{}'hunter2'", "a:=".repeat(87_378));
        assert_eq!(dense.len(), 256 * 1024 - 1);
        assert_eq!(redact_browser_input(&dense), "[REDACTED_BROWSER_INPUT]");
    }

    #[test]
    fn sensitive_metadata_uses_independent_attribute_caps() {
        let padding = "x".repeat(600);
        assert!(is_sensitive_field(&FieldMetadata {
            tag: "input",
            name: &padding,
            aria_label: "password",
            ..FieldMetadata::default()
        }));
        assert!(is_sensitive_field(&FieldMetadata {
            tag: "input",
            id: &padding,
            title: "Card number",
            ..FieldMetadata::default()
        }));
        let visible = format!("{} password", "x".repeat(500));
        assert!(is_sensitive_field(&FieldMetadata {
            tag: "input",
            id: &visible,
            ..FieldMetadata::default()
        }));
        assert!(super::PAGE_SETUP.contains("Math.min(1024, left)"));
        assert!(super::PAGE_SETUP.contains("let left = 8192"));
        assert!(!super::PAGE_SETUP.contains(".join(' ').slice(0, 512)"));
    }

    #[test]
    fn zero_space_sensitive_keywords_and_code_qualifiers_match() {
        for name in [
            "ccnum",
            "securitycode",
            "cardcode",
            "verificationcode",
            "expmm",
            "expyy",
            "expyyyy",
            "expmonth",
            "expyear",
            "expirymonth",
            "expiryyear",
            "expirationmonth",
            "expirationyear",
            "expirydate",
            "expirationdate",
            "mmyy",
            "mmyyyy",
            "validthru",
            "onetime",
            "twofactor",
            "onetimecode",
            "twofactorcode",
            "onetime_code",
        ] {
            assert!(
                is_sensitive_field(&FieldMetadata {
                    tag: "input",
                    name,
                    ..FieldMetadata::default()
                }),
                "missing {name}"
            );
        }
        assert!(!is_sensitive_field(&FieldMetadata {
            tag: "input",
            aria_label: "Zip code",
            placeholder: "One per line",
            ..FieldMetadata::default()
        }));
        assert!(is_sensitive_field(&FieldMetadata {
            tag: "input",
            aria_label: "One time code",
            ..FieldMetadata::default()
        }));
        assert!(is_sensitive_field(&FieldMetadata {
            tag: "input",
            aria_label: "Two factor code",
            ..FieldMetadata::default()
        }));
    }

    #[test]
    fn redaction_closes_fstring_comment_dict_and_function_binding_bypasses() {
        let sources = [
            "pw = 'hunter2'\nfill_ref('abcde1', f'{pw}')".to_owned(),
            "def go(pw):\n    fill_ref('abcde1', pw)\nprint(f\"{go('hunter2')}\")".to_owned(),
            "fill_ref('abcde1', # a = 1\n 'hunter2')".to_owned(),
            "args = ['hunter2']\nfill_ref('abcde1', # comment\n *args)".to_owned(),
            "send('Input.insertText', {} | {'text': 'hunter2'})".to_owned(),
            "send('Input.insertText', \"{}\" + 'hunter2')".to_owned(),
            "send('Input.insertText', {'''text''': 'hunter2'})".to_owned(),
            r#"send('Input.insertText', {"""text""": 'hunter2'})"#.to_owned(),
            "def go(first, second):\n    fill_ref('abcde1', first)\n    fill_ref('abcde1', second)\ngo(*['hunter2'])".to_owned(),
            "def go(**kw):\n    fill_ref('abcde1', kw['text'])\ngo(**{'text': 'hunter2'})".to_owned(),
            "def go(pw='hunter2'):\n    fill_ref('abcde1', pw)\ngo()".to_owned(),
            "def go(pw):\n    fill_ref('abcde1', pw)\ngo(value='hunter2', other='also-secret')".to_owned(),
        ];
        for source in sources {
            let output = redact_browser_input(&source);
            assert!(!output.contains("hunter2"), "leaked in {output}");
            assert!(!output.contains("also-secret"), "leaked in {output}");
        }
    }

    #[test]
    fn declaration_and_compound_statement_bindings_are_masked() {
        for keyword in ["const", "let", "var"] {
            let output =
                redact_browser_input(&format!("{keyword} pw = 'hunter2'\nfill_ref('abcde1', pw)"));
            assert!(!output.contains("hunter2"), "leaked in {output}");
        }
        for prefix in [
            "if ready:",
            "try:",
            "for item in [1]:",
            "else:",
            "elif ready:",
            "with resource():",
        ] {
            let output =
                redact_browser_input(&format!("{prefix} pw = 'hunter2'\nfill_ref('abcde1', pw)"));
            assert!(!output.contains("hunter2"), "{prefix} leaked in {output}");
        }
    }

    #[test]
    fn binding_and_for_scan_bombs_are_bounded_and_fail_closed() {
        let started = std::time::Instant::now();
        let tuple_bomb = format!(
            "{}={}\nfill_ref('abcde1', 'hunter2')",
            "a,".repeat(20_000),
            "1,".repeat(20_001)
        );
        let output = redact_browser_input(&tuple_bomb);
        assert!(!output.contains("hunter2"));
        assert!(output.ends_with("fill_ref('abcde1', '***')"));

        let for_bomb = "for ".repeat(65_536);
        assert_eq!(redact_browser_input(&for_bomb), "[REDACTED_BROWSER_INPUT]");

        let duplicate = format!("{}'hunter2'\nfill_ref('abcde1', a)", "a=".repeat(10_000));
        let output = redact_browser_input(&duplicate);
        assert!(!output.contains("hunter2"));
        assert_ne!(output, "[REDACTED_BROWSER_INPUT]");

        let mut over_budget = String::new();
        for index in 0..4_097 {
            let _ = writeln!(over_budget, "p{index} = 'secret{index}'");
        }
        over_budget.push_str("fill_ref('abcde1', p4096)");
        assert_eq!(
            redact_browser_input(&over_budget),
            "[REDACTED_BROWSER_INPUT]"
        );
        assert!(started.elapsed() < std::time::Duration::from_secs(10));
    }
}
