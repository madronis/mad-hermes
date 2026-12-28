//! Strict vault card-field matching and post-migration `.env` backup hygiene.
//!
//! A saved payment card may be written only into a field that is the payment
//! card's own. Gift-card, coupon, loyalty, rewards, voucher, and promo boxes use
//! the same words ("card number", "security code") and sit on the same checkout
//! page as the hidden payment form, so the classifier refuses a box that names
//! another kind of card unless the same wording explicitly offers a payment
//! card as the alternative. The vault and page origins must match before any
//! value is released.
//!
//! A config migration that rewrites `config.yaml` but leaves `.env` untouched
//! must not leave a second, plaintext copy of the credentials behind. Backups
//! are created owner-only, a symlink is never followed, an unchanged backup can
//! be dropped after a successful migration, and retention is bounded.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use thiserror::Error;
use url::{Host, Url};

#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

/// Prefix of the `.env` backups written before a config migration.
pub const ENV_BACKUP_PREFIX: &str = ".env.bak-";

/// Default number of `.env` backups retained by [`prune_env_backups`].
pub const DEFAULT_ENV_BACKUP_RETENTION: usize = 5;

/// Owner-only permission bits for a `.env` backup.
pub const OWNER_ONLY_BACKUP_MODE: u32 = 0o600;

/// A checkout field the vault may fill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CheckoutField {
    /// The payment card number.
    CardNumber,
    /// The name printed on the card.
    CardholderName,
    /// The expiry month.
    ExpiryMonth,
    /// The expiry year.
    ExpiryYear,
    /// A combined expiry month and year.
    Expiry,
    /// The card security code (CVC, CVV, or CSC).
    SecurityCode,
    /// The billing postal code.
    PostalCode,
}

impl CheckoutField {
    /// Return whether this field carries a payment-card credential.
    ///
    /// A postal code is an address value: a gift-card form may still receive
    /// it, while the card number, name, expiry, and security code may not.
    #[must_use]
    pub fn is_card_credential(self) -> bool {
        !matches!(self, Self::PostalCode)
    }
}

/// One inspected checkout control.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VaultFieldCandidate {
    /// The control's `autocomplete` attribute, as the page declared it.
    pub autocomplete: String,
    /// The control's input type, such as `text`, `password`, or `email`.
    pub input_type: String,
    /// Each attribute's own text: name, id, label, aria-label, placeholder,
    /// and title. Keeping them separate stops the last word of one attribute
    /// from qualifying the first word of the next.
    pub attributes: Vec<String>,
}

impl VaultFieldCandidate {
    /// Create a candidate with no attributes.
    #[must_use]
    pub fn new(autocomplete: &str, input_type: &str) -> Self {
        Self {
            autocomplete: autocomplete.to_owned(),
            input_type: input_type.to_owned(),
            attributes: Vec::new(),
        }
    }

    /// Add one attribute's own text.
    #[must_use]
    pub fn with_attribute(mut self, text: &str) -> Self {
        if !text.is_empty() {
            self.attributes.push(text.to_owned());
        }
        self
    }

    /// Create a candidate from a list of attribute texts.
    #[must_use]
    pub fn from_attributes(autocomplete: &str, input_type: &str, attributes: &[&str]) -> Self {
        let mut candidate = Self::new(autocomplete, input_type);
        for text in attributes {
            if !text.is_empty() {
                candidate.attributes.push((*text).to_owned());
            }
        }
        candidate
    }
}

/// Why a card fill was refused.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum VaultFillDenial {
    /// The vault item and the page do not share one origin.
    #[error("vault origin and page origin do not match")]
    OriginMismatch,
    /// One of the origins was not a readable `scheme://host[:port]` value.
    #[error("origin is not a readable scheme://host[:port] origin")]
    UnreadableOrigin,
    /// The control is not a checkout field the vault may fill.
    #[error("field is not a checkout field the vault may fill")]
    UnsupportedField,
    /// The control belongs to another kind of card.
    #[error("field belongs to another kind of card")]
    AnotherCardField,
    /// The input type is never a checkout target.
    #[error("input type {0:?} is never a checkout target")]
    ExcludedInputType(String),
}

/// Normalize a URL or origin to `scheme://host[:port]`.
///
/// The default port for the scheme is dropped so `https://shop.example` and
/// `https://shop.example:443` compare equal. Userinfo is refused: a page origin
/// never carries it. The path, query, and fragment do not belong to an origin.
pub fn normalize_origin(raw: &str) -> Result<String, VaultFillDenial> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.contains("://") {
        return Err(VaultFillDenial::UnreadableOrigin);
    }
    let url = Url::parse(trimmed).map_err(|_| VaultFillDenial::UnreadableOrigin)?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err(VaultFillDenial::UnreadableOrigin);
    }
    let scheme = url.scheme();
    if scheme != "http" && scheme != "https" {
        return Err(VaultFillDenial::UnreadableOrigin);
    }
    let host = match url.host() {
        Some(Host::Domain(domain)) => domain.to_ascii_lowercase(),
        Some(Host::Ipv4(address)) => address.to_string(),
        Some(Host::Ipv6(address)) => format!("[{address}]"),
        None => return Err(VaultFillDenial::UnreadableOrigin),
    };
    let port = match (scheme, url.port()) {
        ("http", Some(80)) | ("https", Some(443)) => None,
        (_, port) => port,
    };
    Ok(match port {
        Some(port) => format!("{scheme}://{host}:{port}"),
        None => format!("{scheme}://{host}"),
    })
}

/// Classify one control as the payment field it is, or `None` when the vault
/// must not fill it.
#[must_use]
pub fn classify_checkout_field(candidate: &VaultFieldCandidate) -> Option<CheckoutField> {
    match classify_internal(candidate) {
        Classification::Field(field) => Some(field),
        Classification::AnotherCard | Classification::Excluded | Classification::Unknown => None,
    }
}

/// Return whether the control names another kind of card.
///
/// A combined payment-or-gift-card field is a payment field, not another card
/// field. A box that names a gift card but carries no card-value wording still
/// reports true: the caller should not treat it as a payment target.
#[must_use]
pub fn is_another_card_field(candidate: &VaultFieldCandidate) -> bool {
    match classify_internal(candidate) {
        Classification::Field(_) | Classification::Excluded => false,
        Classification::AnotherCard => true,
        Classification::Unknown => candidate
            .attributes
            .iter()
            .any(|attribute| other_card_names(&alternative_split_words(attribute)).is_some()),
    }
}

/// Authorize a card fill after checking the origins and the field.
pub fn authorize_card_fill(
    candidate: &VaultFieldCandidate,
    vault_origin: &str,
    page_origin: &str,
) -> Result<CheckoutField, VaultFillDenial> {
    let vault = normalize_origin(vault_origin)?;
    let page = normalize_origin(page_origin)?;
    if vault != page {
        return Err(VaultFillDenial::OriginMismatch);
    }
    match classify_internal(candidate) {
        Classification::Field(field) => Ok(field),
        Classification::AnotherCard => Err(VaultFillDenial::AnotherCardField),
        Classification::Excluded => Err(VaultFillDenial::ExcludedInputType(
            candidate.input_type.clone(),
        )),
        Classification::Unknown => Err(VaultFillDenial::UnsupportedField),
    }
}

/// Internal classification, retaining the reason a field was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Classification {
    Field(CheckoutField),
    AnotherCard,
    Excluded,
    Unknown,
}

/// The order in which field wordings are tried.
const FIELD_ORDER: &[CheckoutField] = &[
    CheckoutField::CardNumber,
    CheckoutField::CardholderName,
    CheckoutField::SecurityCode,
    CheckoutField::ExpiryMonth,
    CheckoutField::ExpiryYear,
    CheckoutField::Expiry,
    CheckoutField::PostalCode,
];

/// How many words beside a field wording can qualify it.
///
/// The page chooses the label text. Rescanning an arbitrarily long prefix for
/// every field match would let a page make classification quadratic, so a
/// qualifier is read only from this window. The two-word margin keeps an
/// `e`/`my` prefix and the `store credit` exclusion visible at the edge.
const WORDING_REACH_WORDS: usize = 32;
const WORDING_WINDOW_MARGIN: usize = 2;

/// Classify a control, keeping the refusal reason.
fn classify_internal(candidate: &VaultFieldCandidate) -> Classification {
    let autocomplete = candidate.autocomplete.to_ascii_lowercase();
    let tokens: Vec<&str> = autocomplete.split_whitespace().collect();
    if tokens
        .iter()
        .any(|token| *token == "new-password" || *token == "one-time-code")
    {
        return Classification::Excluded;
    }
    let input_type = candidate.input_type.to_ascii_lowercase();
    if input_type == "password" || input_type == "email" {
        return Classification::Excluded;
    }
    if let Some(field) = tokens.iter().find_map(|token| exact_field(token)) {
        if is_for_another_card(candidate, field) {
            return Classification::AnotherCard;
        }
        return Classification::Field(field);
    }
    for field in FIELD_ORDER {
        for attribute in &candidate.attributes {
            let whole = alternative_whole_words(attribute);
            let split = alternative_split_words(attribute);
            for words in [&whole, &split] {
                if field_match_start(words, *field).is_some() {
                    if is_for_another_card(candidate, *field) {
                        return Classification::AnotherCard;
                    }
                    return Classification::Field(*field);
                }
            }
        }
    }
    let joined = candidate.attributes.join(" ");
    let whole = alternative_whole_words(&joined);
    let split = alternative_split_words(&joined);
    for field in FIELD_ORDER {
        for words in [&whole, &split] {
            if field_match_start(words, *field).is_some() {
                if is_for_another_card(candidate, *field) {
                    return Classification::AnotherCard;
                }
                return Classification::Field(*field);
            }
        }
    }
    Classification::Unknown
}

/// Map an exact payment/address autocomplete token.
fn exact_field(token: &str) -> Option<CheckoutField> {
    match token {
        "cc-number" => Some(CheckoutField::CardNumber),
        "cc-name" => Some(CheckoutField::CardholderName),
        "cc-exp" => Some(CheckoutField::Expiry),
        "cc-exp-month" => Some(CheckoutField::ExpiryMonth),
        "cc-exp-year" => Some(CheckoutField::ExpiryYear),
        "cc-csc" => Some(CheckoutField::SecurityCode),
        "postal-code" => Some(CheckoutField::PostalCode),
        _ => None,
    }
}

/// Return whether the control is a box for another kind of card.
fn is_for_another_card(candidate: &VaultFieldCandidate, field: CheckoutField) -> bool {
    if !field.is_card_credential() {
        return false;
    }
    let offered = field == CheckoutField::CardNumber
        && candidate.attributes.iter().any(|attribute| {
            let words = alternative_split_words(attribute);
            payment_card_offered(&words)
        });
    for attribute in &candidate.attributes {
        let raw_word_count = attribute.split_whitespace().count();
        if offered && raw_word_count <= 1 {
            continue;
        }
        let words = alternative_split_words(attribute);
        let Some(start) = other_card_names(&words) else {
            continue;
        };
        if !(payment_alternative_ends_at(&words, start)
            || field == CheckoutField::CardNumber && payment_card_next_after(&words, start))
        {
            return true;
        }
    }
    for attribute in &candidate.attributes {
        let raw_word_count = attribute.split_whitespace().count();
        if offered && raw_word_count <= 1 {
            continue;
        }
        let whole = alternative_whole_words(attribute);
        let split = alternative_split_words(attribute);
        for words in [&whole, &split] {
            for start in field_match_starts(words, field) {
                let prefix = &words[..start];
                let Some(other_start) = other_card_qualifier_before(prefix) else {
                    continue;
                };
                if payment_alternative_ends_at(prefix, other_start) {
                    continue;
                }
                if field == CheckoutField::CardNumber && payment_card_next_after(words, other_start)
                {
                    continue;
                }
                return true;
            }
        }
    }
    false
}

/// Return whether `words` contains a field wording for `field`.
fn field_match_start(words: &[String], field: CheckoutField) -> Option<usize> {
    field_match_starts(words, field).next()
}

/// Iterate over every field-wording start in `words`.
fn field_match_starts(words: &[String], field: CheckoutField) -> impl Iterator<Item = usize> + '_ {
    (0..words.len()).filter(move |&index| field_matches_at(words, index, field))
}

/// Return whether `field` is worded at `index`.
fn field_matches_at(words: &[String], index: usize, field: CheckoutField) -> bool {
    match field {
        CheckoutField::CardNumber => {
            any_word(words, index, &["pan", "cardnumber", "ccnumber", "ccnum"])
                || any_sequence(words, index, &[&["card", "number"][..], &["cc", "num"][..]])
        }
        CheckoutField::CardholderName => {
            any_word(words, index, &["cardholder", "ccname"])
                || any_sequence(
                    words,
                    index,
                    &[&["name", "on", "card"][..], &["cc", "name"][..]],
                )
        }
        CheckoutField::SecurityCode => {
            any_word(words, index, &["cvc", "cvv", "csc"])
                || any_sequence(
                    words,
                    index,
                    &[&["security", "code"][..], &["card", "code"][..]],
                )
        }
        CheckoutField::ExpiryMonth => {
            any_word(words, index, &["ccmonth"])
                || any_sequence(
                    words,
                    index,
                    &[
                        &["exp", "month"][..],
                        &["expiry", "month"][..],
                        &["expiration", "month"][..],
                        &["exp", "mm"][..],
                    ],
                )
        }
        CheckoutField::ExpiryYear => {
            any_word(words, index, &["ccyear"])
                || any_sequence(
                    words,
                    index,
                    &[
                        &["exp", "year"][..],
                        &["expiry", "year"][..],
                        &["expiration", "year"][..],
                        &["exp", "yy"][..],
                        &["exp", "yyyy"][..],
                    ],
                )
        }
        CheckoutField::Expiry => {
            any_word(words, index, &["expiry", "expiration", "exp"])
                || any_sequence(
                    words,
                    index,
                    &[
                        &["expiry", "date"][..],
                        &["expiration", "date"][..],
                        &["mm", "yy"][..],
                        &["mm", "yyyy"][..],
                        &["valid", "thru"][..],
                    ],
                )
        }
        CheckoutField::PostalCode => any_word(words, index, &["zip", "postal", "postcode"]),
    }
}

/// Return whether the word at `index` is one of `candidates`.
fn any_word(words: &[String], index: usize, candidates: &[&str]) -> bool {
    word_at(words, index).is_some_and(|word| candidates.contains(&word))
}

/// Return whether any of `sequences` begins at `index`.
fn any_sequence(words: &[String], index: usize, sequences: &[&[&str]]) -> bool {
    sequences
        .iter()
        .any(|sequence| sequence_at(words, index, sequence))
}

/// Return whether `sequence` begins at `index`.
fn sequence_at(words: &[String], index: usize, sequence: &[&str]) -> bool {
    sequence
        .iter()
        .enumerate()
        .all(|(offset, expected)| word_at(words, index + offset) == Some(*expected))
}

/// Return the word at `index`.
fn word_at(words: &[String], index: usize) -> Option<&str> {
    words.get(index).map(String::as_str)
}

/// Alternative-word spelling: separators that stand for "or" become the word
/// `or`, while the slash of `MM/YY` stays a separator.
fn alternative_whole_words(text: &str) -> Vec<String> {
    normalize_words(&replace_or_signs(text))
}

/// Alternative-word spelling after camelCase splitting.
fn alternative_split_words(text: &str) -> Vec<String> {
    normalize_words(&replace_or_signs(&split_camel_case(text)))
}

/// Normalize text to lowercase ASCII alphanumeric words.
fn normalize_words(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    for character in text.chars() {
        if character.is_ascii_alphanumeric() {
            current.push(character.to_ascii_lowercase());
        } else if !current.is_empty() {
            words.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

/// Replace separators that mean "or" with the word `or`.
fn replace_or_signs(text: &str) -> String {
    let characters: Vec<char> = text.chars().collect();
    let mut output = String::with_capacity(text.len() + 8);
    for (index, character) in characters.iter().enumerate() {
        if matches!(*character, '&' | ',' | '|')
            || (*character == '/' && !slash_before_expiry(&characters, index))
        {
            output.push_str(" or ");
        } else {
            output.push(*character);
        }
    }
    output
}

/// Return whether the slash at `index` is the `MM/YY` separator.
fn slash_before_expiry(characters: &[char], index: usize) -> bool {
    let mut cursor = index + 1;
    while cursor < characters.len() && characters[cursor].is_whitespace() {
        cursor += 1;
    }
    cursor + 1 < characters.len()
        && characters[cursor].eq_ignore_ascii_case(&'y')
        && characters[cursor + 1].eq_ignore_ascii_case(&'y')
}

/// Insert spaces at camelCase and letter/digit boundaries.
fn split_camel_case(value: &str) -> String {
    let characters: Vec<char> = value.chars().collect();
    let mut output = String::with_capacity(value.len() + 8);
    for (index, character) in characters.iter().enumerate() {
        if index > 0 {
            let previous = characters[index - 1];
            let next = characters.get(index + 1).copied();
            let boundary = ((previous.is_ascii_lowercase() || previous.is_ascii_digit())
                && character.is_ascii_uppercase())
                || (previous.is_ascii_uppercase()
                    && character.is_ascii_uppercase()
                    && next.is_some_and(|value| value.is_ascii_lowercase()))
                || (previous.is_ascii_alphabetic() && character.is_ascii_digit());
            if boundary {
                output.push(' ');
            }
        }
        output.push(*character);
    }
    output
}

/// Return whether `word` is a gift/loyalty/coupon style card name.
fn other_card_base_token(word: &str) -> bool {
    const BASES: &[&str] = &[
        "gift",
        "egift",
        "mygift",
        "loyalty",
        "reward",
        "rewards",
        "myreward",
        "myrewards",
        "coupon",
        "promo",
        "voucher",
        "discount",
    ];
    BASES.iter().any(|base| {
        if word == *base {
            return true;
        }
        word.strip_prefix(*base)
            .is_some_and(|rest| matches!(rest, "card" | "cards" | "s"))
    })
}

/// Return whether an other-card phrase, including an `e` or `my` prefix, starts
/// at `start`.
fn other_card_start_at(words: &[String], start: usize) -> bool {
    if word_at(words, start).is_some_and(|word| word == "e" || word == "my") {
        return word_at(words, start + 1).is_some_and(other_card_base_token);
    }
    word_at(words, start).is_some_and(other_card_base_token)
}

/// Consume an other-card phrase starting at `start`, including its card word.
fn consume_other_card_phrase(words: &[String], start: usize) -> usize {
    let mut index = start;
    if word_at(words, index).is_some_and(|word| word == "e" || word == "my")
        && word_at(words, index + 1).is_some_and(other_card_base_token)
    {
        index += 1;
    }
    index += 1;
    let word = word_at(words, index - 1).unwrap_or_default();
    let embedded_card = word.ends_with("card") || word.ends_with("cards");
    if embedded_card {
        return index;
    }
    if word_at(words, index).is_some_and(|next| next == "card" || next == "cards") {
        let consumed_card = word_at(words, index) == Some("card");
        index += 1;
        if consumed_card && word_at(words, index) == Some("s") {
            index += 1;
        }
    }
    index
}

/// Return whether the other-card phrase at `start` includes a card word.
fn other_card_phrase_has_card(words: &[String], start: usize) -> bool {
    let mut base_index = start;
    if word_at(words, base_index).is_some_and(|word| word == "e" || word == "my")
        && word_at(words, base_index + 1).is_some_and(other_card_base_token)
    {
        base_index += 1;
    }
    let base = word_at(words, base_index).unwrap_or_default();
    if base.ends_with("card") || base.ends_with("cards") {
        return true;
    }
    word_at(words, base_index + 1).is_some_and(|next| next == "card" || next == "cards")
}

/// Return whether `word` names a value a card box would hold.
fn is_card_value_word(word: &str) -> bool {
    matches!(
        word,
        "num"
            | "number"
            | "no"
            | "code"
            | "pin"
            | "security"
            | "cvv"
            | "cvc"
            | "csc"
            | "expiry"
            | "expiration"
            | "exp"
            | "mm"
            | "yy"
            | "yyyy"
            | "date"
            | "name"
            | "cardholder"
    )
}

/// Find the start of an other-card name that describes the box itself.
fn other_card_names(words: &[String]) -> Option<usize> {
    (0..words.len()).find(|&start| other_card_name_at(words, start))
}

/// Return whether an other-card box name begins at `start`.
fn other_card_name_at(words: &[String], start: usize) -> bool {
    if !other_card_start_at(words, start) || !other_card_phrase_has_card(words, start) {
        return false;
    }
    let mut index = consume_other_card_phrase(words, start);
    let mut steps = 0;
    while steps < 8 {
        steps += 1;
        let Some(word) = word_at(words, index) else {
            return true;
        };
        if word == "optional" {
            return true;
        }
        if word == "details" {
            let next = word_at(words, index + 1);
            if next.is_none() || next == Some("optional") {
                return true;
            }
            break;
        }
        if is_card_value_word(word) {
            return true;
        }
        if other_card_start_at(words, index) {
            index = consume_other_card_phrase(words, index);
            continue;
        }
        if word == "store" && word_at(words, index + 1) == Some("credit") {
            index += 2;
            continue;
        }
        if matches!(
            word,
            "or" | "and" | "input" | "field" | "box" | "entry" | "id" | "s"
        ) || word.chars().all(|character| character.is_ascii_digit())
        {
            index += 1;
            continue;
        }
        break;
    }
    false
}

/// Find an other-card qualifier ending the prefix before a card-value match.
fn other_card_qualifier_before(prefix: &[String]) -> Option<usize> {
    let first = prefix
        .len()
        .saturating_sub(WORDING_REACH_WORDS + WORDING_WINDOW_MARGIN);
    for start in (first..prefix.len()).rev() {
        if start > 0
            && word_at(prefix, start - 1).is_some_and(|word| word == "e" || word == "my")
            && word_at(prefix, start).is_some_and(other_card_base_token)
        {
            continue;
        }
        if !other_card_start_at(prefix, start) {
            continue;
        }
        let mut index = consume_other_card_phrase(prefix, start);
        let mut valid = true;
        while let Some(word) = word_at(prefix, index) {
            if matches!(word, "optional" | "pin" | "or" | "and")
                || word.chars().all(|character| character.is_ascii_digit())
            {
                index += 1;
                continue;
            }
            if word == "store" && word_at(prefix, index + 1) == Some("credit") {
                index += 2;
                continue;
            }
            valid = false;
            break;
        }
        if valid {
            return Some(start);
        }
    }
    None
}

/// Return whether a payment-card phrase ends at `end` and is followed by an
/// "or"/"and" separator.
fn payment_alternative_ends_at(words: &[String], end: usize) -> bool {
    let first = end.saturating_sub(WORDING_REACH_WORDS + WORDING_WINDOW_MARGIN);
    for start in first..end {
        let word = word_at(words, start).unwrap_or_default();
        if word == "credit" && start > 0 && word_at(words, start - 1) == Some("store") {
            continue;
        }
        let mut index = if word == "credit" {
            let mut cursor = start + 1;
            if word_at(words, cursor).is_some_and(|next| next == "card" || next == "cards") {
                cursor += 1;
            }
            if word_at(words, cursor).is_some_and(|word| word == "or" || word == "and")
                && word_at(words, cursor + 1) == Some("debit")
            {
                cursor += 2;
                if word_at(words, cursor).is_some_and(|next| next == "card" || next == "cards") {
                    cursor += 1;
                }
            }
            cursor
        } else if word == "payment" || word == "bank" {
            if !word_at(words, start + 1).is_some_and(|next| next == "card" || next == "cards") {
                continue;
            }
            start + 2
        } else if let Some(after) = payment_card_phrase_end(words, start) {
            after
        } else {
            continue;
        };
        if word_at(words, index).is_some_and(|next| next == "number" || next == "no") {
            index += 1;
        }
        let mut separator = false;
        while index < end {
            let Some(token) = word_at(words, index) else {
                break;
            };
            if token != "or" && token != "and" {
                break;
            }
            separator = true;
            index += 1;
        }
        if separator && index == end {
            return true;
        }
    }
    false
}

/// Return whether an attribute explicitly offers a payment card or another
/// card in the same wording.
fn payment_card_offered(words: &[String]) -> bool {
    for start in 0..words.len() {
        if let Some(mut index) = payment_card_phrase_end(words, start) {
            if word_at(words, index).is_some_and(|next| next == "number" || next == "no") {
                index += 1;
            }
            let mut separator = false;
            while word_at(words, index).is_some_and(|next| next == "or" || next == "and") {
                separator = true;
                index += 1;
            }
            if separator && other_card_start_at(words, index) {
                return true;
            }
        }
        if other_card_start_at(words, start) {
            let mut index = consume_other_card_phrase(words, start);
            if word_at(words, index).is_some_and(|next| next == "number" || next == "no") {
                index += 1;
            }
            let mut separator = false;
            while word_at(words, index).is_some_and(|next| next == "or" || next == "and") {
                separator = true;
                index += 1;
            }
            if separator && payment_card_phrase_end(words, index).is_some() {
                return true;
            }
        }
    }
    false
}

/// Return whether a payment card follows an other-card phrase at `start`.
fn payment_card_next_after(words: &[String], start: usize) -> bool {
    let mut index = consume_other_card_phrase(words, start);
    if word_at(words, index).is_some_and(|next| next == "number" || next == "no") {
        index += 1;
    }
    let mut separator = false;
    while word_at(words, index).is_some_and(|next| next == "or" || next == "and") {
        separator = true;
        index += 1;
    }
    separator && payment_card_phrase_end(words, index).is_some()
}

/// End of a full payment-card phrase beginning at `start`.
fn payment_card_phrase_end(words: &[String], start: usize) -> Option<usize> {
    let word = word_at(words, start)?;
    match word {
        "credit" => {
            let mut index = start + 1;
            if word_at(words, index).is_some_and(|word| word == "or" || word == "and")
                && word_at(words, index + 1) == Some("debit")
            {
                index += 2;
            }
            word_at(words, index)
                .is_some_and(|next| next == "card" || next == "cards")
                .then_some(index + 1)
        }
        "payment" | "bank" => word_at(words, start + 1)
            .is_some_and(|next| next == "card" || next == "cards")
            .then_some(start + 2),
        "debit" | "visa" | "amex" | "mastercard" => {
            let index = start + 1;
            let card_follows =
                word_at(words, index).is_some_and(|next| next == "card" || next == "cards");
            Some(index + usize::from(card_follows))
        }
        "master" => (word_at(words, start + 1) == Some("card")).then_some(start + 2),
        "am" => {
            if word_at(words, start + 1) != Some("ex") {
                return None;
            }
            let index = start + 2;
            let card_follows =
                word_at(words, index).is_some_and(|next| next == "card" || next == "cards");
            Some(index + usize::from(card_follows))
        }
        _ => None,
    }
}

/// Error from a `.env` backup operation.
#[derive(Debug, Error)]
pub enum EnvBackupError {
    /// The path is a symlink and was refused rather than followed.
    #[error("backup path {0:?} is a symlink; refusing to touch it")]
    SymlinkRefused(PathBuf),
    /// The path is not a regular file.
    #[error("backup path {0:?} is not a regular file")]
    NotRegularFile(PathBuf),
    /// An I/O operation failed.
    #[error("backup I/O failed: {0}")]
    Io(#[from] io::Error),
}

/// Copy `source` to a new owner-only `destination`.
///
/// The destination is created with `create_new`, so an existing file or symlink
/// is refused. The source itself must be a regular file, not a symlink.
pub fn copy_env_backup(source: &Path, destination: &Path) -> Result<(), EnvBackupError> {
    let source_metadata = fs::symlink_metadata(source)?;
    if source_metadata.file_type().is_symlink() {
        return Err(EnvBackupError::SymlinkRefused(source.to_owned()));
    }
    if !source_metadata.is_file() {
        return Err(EnvBackupError::NotRegularFile(source.to_owned()));
    }
    ensure_backup_path_is_safe(destination)?;
    let contents = fs::read(source)?;
    write_private_file(destination, &contents)
}

/// Force an existing `.env` backup to owner-only permissions.
///
/// A symlink is refused: `set_permissions` follows symlinks, and a migration
/// cleanup must never chmod a file outside the home it is cleaning.
pub fn secure_env_backup(path: &Path) -> Result<(), EnvBackupError> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() {
        return Err(EnvBackupError::SymlinkRefused(path.to_owned()));
    }
    if !metadata.is_file() {
        return Err(EnvBackupError::NotRegularFile(path.to_owned()));
    }
    set_private_permissions(path)
}

/// Force every `.env` backup in `directory` to owner-only permissions.
///
/// Returns the number of backups secured. A symlink in the directory causes a
/// refusal before any later entry is touched.
pub fn secure_env_backups(directory: &Path) -> Result<usize, EnvBackupError> {
    let backups = env_backup_paths(directory)?;
    let count = backups.len();
    for backup in backups {
        secure_env_backup(&backup)?;
    }
    Ok(count)
}

/// Drop `backup` when it is byte-identical to `original`.
///
/// Returns whether the backup was removed. A missing original leaves the
/// backup in place: an unreadable comparison must not be read as "unchanged".
pub fn drop_unchanged_env_backup(original: &Path, backup: &Path) -> Result<bool, EnvBackupError> {
    let metadata = fs::symlink_metadata(backup)?;
    if metadata.file_type().is_symlink() {
        return Err(EnvBackupError::SymlinkRefused(backup.to_owned()));
    }
    if !metadata.is_file() {
        return Err(EnvBackupError::NotRegularFile(backup.to_owned()));
    }
    let original_metadata = match fs::symlink_metadata(original) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(EnvBackupError::Io(error)),
    };
    if original_metadata.file_type().is_symlink() {
        return Err(EnvBackupError::SymlinkRefused(original.to_owned()));
    }
    if !original_metadata.is_file() {
        return Err(EnvBackupError::NotRegularFile(original.to_owned()));
    }
    let original_contents = fs::read(original)?;
    let backup_contents = fs::read(backup)?;
    if original_contents == backup_contents {
        fs::remove_file(backup)?;
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Keep the newest `keep` `.env` backups and remove the rest.
///
/// Every retained backup is forced to owner-only permissions. A symlink causes
/// a refusal; the function never follows one and never chmods its target.
/// Returns the paths that were removed.
pub fn prune_env_backups(directory: &Path, keep: usize) -> Result<Vec<PathBuf>, EnvBackupError> {
    let mut backups = env_backup_paths(directory)?;
    for backup in &backups {
        secure_env_backup(backup)?;
    }
    backups.sort_by(|left, right| {
        backup_modified(right)
            .cmp(&backup_modified(left))
            .then_with(|| right.cmp(left))
    });
    let mut removed = Vec::new();
    for backup in backups.into_iter().skip(keep) {
        let metadata = fs::symlink_metadata(&backup)?;
        if metadata.file_type().is_symlink() {
            return Err(EnvBackupError::SymlinkRefused(backup));
        }
        if !metadata.is_file() {
            return Err(EnvBackupError::NotRegularFile(backup));
        }
        fs::remove_file(&backup)?;
        removed.push(backup);
    }
    Ok(removed)
}

/// Keep the default number of newest `.env` backups and remove the rest.
pub fn prune_env_backups_default(directory: &Path) -> Result<Vec<PathBuf>, EnvBackupError> {
    prune_env_backups(directory, DEFAULT_ENV_BACKUP_RETENTION)
}

/// List regular `.env` backups in `directory`.
fn env_backup_paths(directory: &Path) -> Result<Vec<PathBuf>, EnvBackupError> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let file_name = entry.file_name();
        let file_name = file_name.to_string_lossy();
        if !file_name.starts_with(ENV_BACKUP_PREFIX) {
            continue;
        }
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path)?;
        if metadata.file_type().is_symlink() {
            return Err(EnvBackupError::SymlinkRefused(path));
        }
        if metadata.is_file() {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

/// Modification time used for retention ordering.
fn backup_modified(path: &Path) -> SystemTime {
    fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

/// Refuse an existing symlink or non-regular destination.
fn ensure_backup_path_is_safe(path: &Path) -> Result<(), EnvBackupError> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                Err(EnvBackupError::SymlinkRefused(path.to_owned()))
            } else if metadata.is_file() {
                Err(EnvBackupError::Io(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!("backup destination already exists: {}", path.display()),
                )))
            } else {
                Err(EnvBackupError::NotRegularFile(path.to_owned()))
            }
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(EnvBackupError::Io(error)),
    }
}

/// Write `contents` to a new private file.
fn write_private_file(path: &Path, contents: &[u8]) -> Result<(), EnvBackupError> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        options.mode(OWNER_ONLY_BACKUP_MODE);
    }
    let mut file = options.open(path)?;
    let write_result = file.write_all(contents).and_then(|()| file.sync_all());
    drop(file);
    if let Err(error) = write_result {
        let _ = fs::remove_file(path);
        return Err(EnvBackupError::Io(error));
    }
    set_private_permissions(path)
}

/// Apply owner-only permissions where the platform supports POSIX modes.
fn set_private_permissions(path: &Path) -> Result<(), EnvBackupError> {
    #[cfg(unix)]
    {
        fs::set_permissions(path, fs::Permissions::from_mode(OWNER_ONLY_BACKUP_MODE))?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;

    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    fn candidate(autocomplete: &str, input_type: &str, attributes: &[&str]) -> VaultFieldCandidate {
        VaultFieldCandidate::from_attributes(autocomplete, input_type, attributes)
    }

    #[test]
    fn ordinary_card_fields_are_classified() {
        assert_eq!(
            classify_checkout_field(&candidate("", "text", &["Card number"])),
            Some(CheckoutField::CardNumber)
        );
        assert_eq!(
            classify_checkout_field(&candidate("", "text", &["Expiry (MM/YY)"])),
            Some(CheckoutField::Expiry)
        );
        assert_eq!(
            classify_checkout_field(&candidate("", "text", &["Security code"])),
            Some(CheckoutField::SecurityCode)
        );
        assert_eq!(
            classify_checkout_field(&candidate("cc-number", "text", &[])),
            Some(CheckoutField::CardNumber)
        );
        assert_eq!(
            classify_checkout_field(&candidate("", "text", &["ZIP code"])),
            Some(CheckoutField::PostalCode)
        );
    }

    #[test]
    fn page_controlled_long_wording_keeps_the_classifier_scan_bounded() {
        let repeated_card = "Card number ".repeat(4_000);
        assert_eq!(
            classify_checkout_field(&candidate("", "text", &[repeated_card.as_str()])),
            Some(CheckoutField::CardNumber)
        );
        let repeated_gift = "Gift card number ".repeat(4_000);
        assert_eq!(
            classify_checkout_field(&candidate("", "text", &[repeated_gift.as_str()])),
            None
        );
    }

    #[test]
    fn gift_loyalty_coupon_and_voucher_boxes_are_refused() {
        for label in [
            "Gift card number or promo code",
            "Gift card number",
            "Loyalty card number",
            "Rewards card number",
            "Voucher card number",
            "Giftcard security code",
            "Gift card expiry date",
            "Discount card code",
            "Gift card security code (CVV)",
            "Gift card CVC / security code",
            "Gift card PIN or security code",
            "Gift card PIN / security code",
            "Loyalty PIN or security code",
            "Loyalty security code (CVV)",
            "Gift card - MM / YYYY",
            "Gift card MM/YY",
            "Gift card(s) security code",
            "Gift card (optional), if you have one",
            "Gift card details",
            "Gift certificate or gift card #1",
            "Gift card & loyalty card",
            "Gift card #1 card number",
            "Gift card or store credit security code",
            "Gift or store credit security code",
            "Store credit / gift card number",
        ] {
            let field = candidate("", "text", &[label]);
            assert_eq!(classify_checkout_field(&field), None, "{label}");
        }
    }

    #[test]
    fn a_card_form_beside_gift_card_boxes_still_fills() {
        assert_eq!(
            classify_checkout_field(&candidate("", "text", &["Card number"])),
            Some(CheckoutField::CardNumber)
        );
        assert_eq!(
            classify_checkout_field(&candidate("", "text", &["Expiry (MM/YY)"])),
            Some(CheckoutField::Expiry)
        );
        assert_eq!(
            classify_checkout_field(&candidate("", "text", &["CVV"])),
            Some(CheckoutField::SecurityCode)
        );
        assert_eq!(
            classify_checkout_field(&candidate("", "text", &["Gift card number"])),
            None
        );
    }

    #[test]
    fn an_address_value_still_fills_on_a_gift_card_form() {
        assert_eq!(
            classify_checkout_field(&candidate("", "text", &["Gift card ZIP code"])),
            Some(CheckoutField::PostalCode)
        );
        assert_eq!(
            classify_checkout_field(&candidate("", "text", &["gift_card", "ZIP code"])),
            Some(CheckoutField::PostalCode)
        );
    }

    #[test]
    fn a_combined_payment_or_gift_card_field_takes_the_card_number() {
        for label in [
            "Credit or gift card number",
            "Credit card or gift card number",
            "Debit card or gift card number",
            "Credit / debit / gift card number",
            "Payment card or gift card number",
            "Gift card or credit card number",
            "Credit card and/or gift card number",
            "Visa or gift card number",
            "Credit, debit & gift card number",
            "Credit card or eGift card number",
            "Credit card or MyRewards card number",
        ] {
            assert_eq!(
                classify_checkout_field(&candidate("", "text", &[label])),
                Some(CheckoutField::CardNumber),
                "{label}"
            );
        }
    }

    #[test]
    fn an_other_card_name_is_overridden_only_for_the_card_number() {
        assert_eq!(
            classify_checkout_field(&candidate(
                "",
                "text",
                &["giftCardNumber", "Credit card or gift card number"]
            )),
            Some(CheckoutField::CardNumber)
        );
        assert_eq!(
            classify_checkout_field(&candidate(
                "",
                "text",
                &["gift_card", "Credit card or gift card", "CVV"]
            )),
            None
        );
        assert_eq!(
            classify_checkout_field(&candidate(
                "",
                "text",
                &["Pay by credit card or gift card", "Gift card number"]
            )),
            None
        );
        assert_eq!(
            classify_checkout_field(&candidate(
                "",
                "text",
                &["credit_card_or_gift_card", "gift_card", "Card number"]
            )),
            Some(CheckoutField::CardNumber)
        );
    }

    #[test]
    fn gift_card_order_and_details_ids_do_not_describe_the_box() {
        let cases: &[&[&str]] = &[
            &["gift-card-order-card-number", "Card number"],
            &["giftcard_purchase[card_number]", "Card number"],
            &["gift-card-details-number", "Card number"],
            &["giftCardOrderExpiry", "Expiry (MM/YY)"],
            &["gift-card-details-cvv", "CVV"],
            &["gift-card-order-cvv", "CVV"],
        ];
        for &attributes in cases {
            assert!(
                classify_checkout_field(&candidate("", "text", attributes)).is_some(),
                "{attributes:?}"
            );
        }
    }

    #[test]
    fn every_attribute_is_read_on_its_own() {
        assert_eq!(
            classify_checkout_field(&candidate("", "text", &["purchase-gift", "Card number"])),
            Some(CheckoutField::CardNumber)
        );
        assert_eq!(
            classify_checkout_field(&candidate("", "text", &["promo", "CVV"])),
            Some(CheckoutField::SecurityCode)
        );
        assert_eq!(
            classify_checkout_field(&candidate("", "text", &["Send as a gift", "MM/YY"])),
            Some(CheckoutField::Expiry)
        );
        assert_eq!(
            classify_checkout_field(&candidate("", "text", &["gift_card", "CVV"])),
            None
        );
    }

    #[test]
    fn password_and_email_inputs_are_never_checkout_targets() {
        for input_type in ["password", "email", "PASSWORD"] {
            assert_eq!(
                classify_checkout_field(&candidate("cc-number", input_type, &["Card number"])),
                None
            );
        }
    }

    #[test]
    fn origin_normalization_strips_default_ports_and_ignores_paths() {
        assert_eq!(
            normalize_origin("https://shop.example/checkout?step=2").unwrap(),
            "https://shop.example"
        );
        assert_eq!(
            normalize_origin("https://shop.example:443").unwrap(),
            "https://shop.example"
        );
        assert_eq!(
            normalize_origin("http://shop.example:80").unwrap(),
            "http://shop.example"
        );
        assert_eq!(
            normalize_origin("http://localhost:3000/cart").unwrap(),
            "http://localhost:3000"
        );
        assert_eq!(
            normalize_origin("https://[::1]:8443").unwrap(),
            "https://[::1]:8443"
        );
    }

    #[test]
    fn origin_mismatch_and_unreadable_origins_are_refused_before_autofill() {
        let field = candidate("", "text", &["Card number"]);
        assert_eq!(
            authorize_card_fill(&field, "https://shop.example", "https://evil.example"),
            Err(VaultFillDenial::OriginMismatch)
        );
        assert_eq!(
            authorize_card_fill(&field, "shop.example", "shop.example"),
            Err(VaultFillDenial::UnreadableOrigin)
        );
        assert_eq!(
            authorize_card_fill(
                &field,
                "https://shop.example",
                "https://user:pass@shop.example"
            ),
            Err(VaultFillDenial::UnreadableOrigin)
        );
        assert_eq!(
            authorize_card_fill(&field, "https://shop.example", "https://shop.example:443"),
            Ok(CheckoutField::CardNumber)
        );
    }

    #[test]
    fn another_card_reporting_does_not_require_card_value_wording() {
        assert!(is_another_card_field(&candidate(
            "",
            "text",
            &["Gift card (optional)"]
        )));
        assert!(!is_another_card_field(&candidate(
            "",
            "text",
            &["purchase-gift"]
        )));
        assert!(!is_another_card_field(&candidate(
            "",
            "text",
            &["Credit or gift card number"]
        )));
    }

    #[test]
    fn a_gift_card_box_is_refused_by_the_authorizer() {
        let field = candidate("", "text", &["Gift card number"]);
        assert_eq!(
            authorize_card_fill(&field, "https://shop.example", "https://shop.example"),
            Err(VaultFillDenial::AnotherCardField)
        );
    }

    #[test]
    fn copy_creates_owner_only_backups() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join(".env");
        let destination = directory.path().join(".env.bak-test");
        fs::write(&source, "PROVIDER_API_KEY=tok-TEST\n").unwrap();
        copy_env_backup(&source, &destination).unwrap();
        assert_eq!(
            fs::read_to_string(&destination).unwrap(),
            "PROVIDER_API_KEY=tok-TEST\n"
        );
        #[cfg(unix)]
        {
            let mode = fs::metadata(&destination).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, OWNER_ONLY_BACKUP_MODE);
        }
        assert!(copy_env_backup(&source, &destination).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn symlink_backups_are_refused_without_changing_the_target() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("target.env");
        let link = directory.path().join(".env.bak-link");
        fs::write(&target, "SECRET=tok\n").unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o644)).unwrap();
        symlink(&target, &link).unwrap();
        assert!(matches!(
            secure_env_backup(&link),
            Err(EnvBackupError::SymlinkRefused(_))
        ));
        assert_eq!(
            fs::metadata(&target).unwrap().permissions().mode() & 0o777,
            0o644
        );
        assert!(matches!(
            copy_env_backup(&target, &link),
            Err(EnvBackupError::SymlinkRefused(_))
        ));
        let original_link = directory.path().join(".env-link");
        let regular_backup = directory.path().join(".env.bak-regular");
        symlink(&target, &original_link).unwrap();
        fs::write(&regular_backup, "SECRET=tok\n").unwrap();
        assert!(matches!(
            copy_env_backup(&original_link, &regular_backup),
            Err(EnvBackupError::SymlinkRefused(_))
        ));
        assert!(matches!(
            drop_unchanged_env_backup(&original_link, &regular_backup),
            Err(EnvBackupError::SymlinkRefused(_))
        ));
        assert!(regular_backup.is_file());
        assert!(matches!(
            secure_env_backups(directory.path()),
            Err(EnvBackupError::SymlinkRefused(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn cleanup_secures_retained_backups_and_bounds_retention() {
        use std::os::unix::fs::PermissionsExt;
        use std::time::Duration;

        let directory = tempfile::tempdir().unwrap();
        let now = SystemTime::now();
        for (index, age) in [(1, 40), (2, 30), (3, 20), (4, 10)] {
            let path = directory.path().join(format!(".env.bak-{index}"));
            let file = fs::File::create(&path).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
            file.set_modified(now - Duration::from_secs(age)).unwrap();
        }
        let removed = prune_env_backups(directory.path(), 2).unwrap();
        assert_eq!(removed.len(), 2);
        assert!(directory.path().join(".env.bak-3").is_file());
        assert!(directory.path().join(".env.bak-4").is_file());
        for name in [".env.bak-3", ".env.bak-4"] {
            let mode = fs::metadata(directory.path().join(name))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, OWNER_ONLY_BACKUP_MODE);
        }
        assert_eq!(secure_env_backups(directory.path()).unwrap(), 2);
    }

    #[test]
    fn an_unchanged_backup_is_dropped_and_a_changed_one_is_kept() {
        let directory = tempfile::tempdir().unwrap();
        let original = directory.path().join(".env");
        let unchanged = directory.path().join(".env.bak-unchanged");
        let changed = directory.path().join(".env.bak-changed");
        fs::write(&original, "A=1\n").unwrap();
        fs::write(&unchanged, "A=1\n").unwrap();
        fs::write(&changed, "A=1\nMOVED=2\n").unwrap();
        assert!(drop_unchanged_env_backup(&original, &unchanged).unwrap());
        assert!(!unchanged.exists());
        assert!(!drop_unchanged_env_backup(&original, &changed).unwrap());
        assert!(changed.exists());
        assert!(
            !drop_unchanged_env_backup(&directory.path().join(".env.missing"), &changed).unwrap()
        );
        assert!(changed.exists());
    }
}
