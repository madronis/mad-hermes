//! ACP refusals, per-minute 429 windows, Codex app-server recovery, and canonical tool-call
//! arguments.
//!
//! Four upstream fixes share one module because each decides what leaves the
//! process and none of them extends an existing public type:
//!
//! * A typed `/model` the owner refuses is the command's reply, never a failed
//!   prompt the editor shows as "Internal error", and a failed turn's error
//!   carries its `error_surface`. Both quote provider text, so every free-text
//!   field passes a forced secret scrub and the types' `Debug` output is
//!   scrubbed as well.
//! * A 429 that names a spent TPM/RPM window is a rolling per-minute throttle:
//!   it retries on the same key and benches nothing. A spent plan that merely
//!   quotes its per-minute allowance stays a billing wall.
//! * A codex app-server that exited between turns is replaced whatever it
//!   logged, the same thread is resumed, and a thread that cannot be resumed
//!   restarts seeded from the transcript as it is now, not as it was when the
//!   session object was built.
//! * Canonical tool-call arguments keep non-ASCII literal, and an escaped lone
//!   UTF-16 surrogate half is repaired to U+FFFD both in replayed tool calls and
//!   in the compaction summary request.
//!
//! The module carries its own small JSON reader and writer: a strict reader
//! rejects a lone surrogate escape outright, while these surfaces need it read
//! as U+FFFD, and the canonical form needs keys sorted and non-ASCII kept as the
//! model wrote it. Nothing here performs I/O; the Codex session drives an
//! injected client trait.
//!
//! Secret scrubbing is the one part the module does not carry itself:
//! [`mask_secrets`] hands every free-text field to the shared [`Redactor`], so
//! what counts as a secret, and the `[REDACTED]` placeholder it becomes, is
//! decided in one place for the whole workspace.
//!
//! The module is the self-contained Rust parity contract for the upstream
//! commits `2b1d7db5d7e..41b84bf7117`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::sync::LazyLock;

use hermes_security::Redactor;
use regex::Regex;

/// Maximum nesting the JSON reader accepts; deeper text reads as [`JsonReadError::TooDeep`].
pub const MAX_JSON_DEPTH: usize = 128;

/// What a lone UTF-16 surrogate half reads as, the character a strict parser would reject the whole
/// body over.
pub const REPLACEMENT_CHARACTER: char = '\u{fffd}';

/// Why a JSON text could not be read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JsonReadError {
    /// The text is not strict JSON: a bad escape, an unquoted key, trailing data, or a raw control
    /// character inside a string.
    Malformed,
    /// Nesting is deeper than [`MAX_JSON_DEPTH`].
    TooDeep,
}

impl fmt::Display for JsonReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Malformed => "the text is not strict JSON",
            Self::TooDeep => "the JSON nests deeper than the reader accepts",
        })
    }
}

impl std::error::Error for JsonReadError {}

/// A JSON number: an integer keeps its exact digits, everything else is a float.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonNumber {
    /// An integer of any size, as the text wrote it. A reader with no width limit (Python's,
    /// which the canonical form mirrors) keeps every digit, so `18446744073709551617` never
    /// rounds to the nearest 64-bit value.
    Int(String),
    /// A number with a fraction or an exponent.
    Float(f64),
}

/// A JSON value as the wire carries it.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum JsonValue {
    /// `null`.
    #[default]
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// A number.
    Number(JsonNumber),
    /// A string; a lone surrogate half never occurs in it, it reads as U+FFFD instead.
    String(String),
    /// An array.
    Array(Vec<JsonValue>),
    /// An object with its keys sorted by code point, the order a canonical form needs.
    Object(BTreeMap<String, JsonValue>),
}

impl From<&str> for JsonValue {
    fn from(value: &str) -> Self {
        Self::String(value.to_owned())
    }
}

impl JsonValue {
    /// Read strict JSON `text`: a valid surrogate pair reads as its character, a lone half as
    /// U+FFFD, and anything after the value is an error.
    pub fn parse(text: &str) -> Result<Self, JsonReadError> {
        read_json(text, false)
    }

    /// The canonical text of this value: compact, keys sorted, non-ASCII kept literal.
    #[must_use]
    pub fn to_json_text(&self) -> String {
        let mut out = String::new();
        write_json(self, &mut out);
        out
    }

    /// The value stored under `key`, when this is an object that has it.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Self> {
        self.as_object().and_then(|fields| fields.get(key))
    }

    /// The string, when this is one.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(text) => Some(text),
            _ => None,
        }
    }

    /// The array's items, when this is an array.
    #[must_use]
    pub fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    /// The object's fields in key order, when this is an object.
    #[must_use]
    pub fn as_object(&self) -> Option<&BTreeMap<String, Self>> {
        match self {
            Self::Object(fields) => Some(fields),
            _ => None,
        }
    }

    /// The value stored under `key`, when this is an object that has it.
    fn get_mut(&mut self, key: &str) -> Option<&mut Self> {
        match self {
            Self::Object(fields) => fields.get_mut(key),
            _ => None,
        }
    }
}

fn read_json(text: &str, lenient_strings: bool) -> Result<JsonValue, JsonReadError> {
    let mut reader = JsonReader::new(text, lenient_strings);
    let value = reader.read_value(0)?;
    reader.skip_whitespace();
    if reader.at != text.len() {
        return Err(JsonReadError::Malformed);
    }
    Ok(value)
}

struct JsonReader<'a> {
    text: &'a str,
    at: usize,
    /// Whether a raw control character may sit inside a string; only the repair pass allows it.
    lenient_strings: bool,
}

impl<'a> JsonReader<'a> {
    fn new(text: &'a str, lenient_strings: bool) -> Self {
        Self {
            text,
            at: 0,
            lenient_strings,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.at).copied()
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn read_value(&mut self, depth: usize) -> Result<JsonValue, JsonReadError> {
        if depth > MAX_JSON_DEPTH {
            return Err(JsonReadError::TooDeep);
        }
        self.skip_whitespace();
        match self.peek() {
            Some(b'{') => self.read_object(depth),
            Some(b'[') => self.read_array(depth),
            Some(b'"') => Ok(JsonValue::String(self.read_string()?)),
            Some(b't') => self.read_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.read_literal(b"false", JsonValue::Bool(false)),
            Some(b'n') => self.read_literal(b"null", JsonValue::Null),
            Some(b'-' | b'0'..=b'9') => self.read_number(),
            _ => Err(JsonReadError::Malformed),
        }
    }

    fn read_literal(&mut self, word: &[u8], value: JsonValue) -> Result<JsonValue, JsonReadError> {
        if !self.text.as_bytes()[self.at..].starts_with(word) {
            return Err(JsonReadError::Malformed);
        }
        self.at += word.len();
        Ok(value)
    }

    fn read_object(&mut self, depth: usize) -> Result<JsonValue, JsonReadError> {
        self.at += 1;
        let mut fields: BTreeMap<String, JsonValue> = BTreeMap::new();
        self.skip_whitespace();
        if self.peek() == Some(b'}') {
            self.at += 1;
            return Ok(JsonValue::Object(fields));
        }
        loop {
            self.skip_whitespace();
            if self.peek() != Some(b'"') {
                return Err(JsonReadError::Malformed);
            }
            let key = self.read_string()?;
            self.skip_whitespace();
            if self.peek() != Some(b':') {
                return Err(JsonReadError::Malformed);
            }
            self.at += 1;
            let value = self.read_value(depth + 1)?;
            // A repeated key keeps its last value, as a parser building a map would.
            fields.insert(key, value);
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => self.at += 1,
                Some(b'}') => {
                    self.at += 1;
                    return Ok(JsonValue::Object(fields));
                }
                _ => return Err(JsonReadError::Malformed),
            }
        }
    }

    fn read_array(&mut self, depth: usize) -> Result<JsonValue, JsonReadError> {
        self.at += 1;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.at += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.read_value(depth + 1)?);
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => self.at += 1,
                Some(b']') => {
                    self.at += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(JsonReadError::Malformed),
            }
        }
    }

    fn read_string(&mut self) -> Result<String, JsonReadError> {
        // The caller checked the opening quote.
        self.at += 1;
        let mut out = String::new();
        loop {
            let Some(byte) = self.peek() else {
                return Err(JsonReadError::Malformed);
            };
            match byte {
                b'"' => {
                    self.at += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.at += 1;
                    self.read_escape(&mut out)?;
                }
                0x00..=0x1f if !self.lenient_strings => return Err(JsonReadError::Malformed),
                _ => {
                    // `at` is a character boundary here, so a character always follows.
                    let Some(ch) = self.text[self.at..].chars().next() else {
                        return Err(JsonReadError::Malformed);
                    };
                    out.push(ch);
                    self.at += ch.len_utf8();
                }
            }
        }
    }

    fn read_escape(&mut self, out: &mut String) -> Result<(), JsonReadError> {
        let Some(escaped) = self.peek() else {
            return Err(JsonReadError::Malformed);
        };
        self.at += 1;
        let literal = match escaped {
            b'"' => '"',
            b'\\' => '\\',
            b'/' => '/',
            b'b' => '\u{8}',
            b'f' => '\u{c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => return self.read_unicode_escape(out),
            _ => return Err(JsonReadError::Malformed),
        };
        out.push(literal);
        Ok(())
    }

    fn read_hex4(&mut self) -> Result<u16, JsonReadError> {
        let Some(hex) = self.text.as_bytes().get(self.at..self.at + 4) else {
            return Err(JsonReadError::Malformed);
        };
        if !hex.iter().all(u8::is_ascii_hexdigit) {
            return Err(JsonReadError::Malformed);
        }
        let digits = std::str::from_utf8(hex).map_err(|_| JsonReadError::Malformed)?;
        let code = u16::from_str_radix(digits, 16).map_err(|_| JsonReadError::Malformed)?;
        self.at += 4;
        Ok(code)
    }

    fn read_unicode_escape(&mut self, out: &mut String) -> Result<(), JsonReadError> {
        let mut code = self.read_hex4()?;
        loop {
            // A code point that is not a surrogate half is the character itself.
            if let Some(ch) = char::from_u32(u32::from(code)) {
                out.push(ch);
                return Ok(());
            }
            let bytes = self.text.as_bytes();
            let pair_follows = is_high_surrogate(code)
                && bytes.get(self.at) == Some(&b'\\')
                && bytes.get(self.at + 1) == Some(&b'u');
            if !pair_follows {
                // A lone half is repaired here: a Rust string cannot hold it, and the send path
                // would otherwise replay the escape a strict parser rejects the body over.
                out.push(REPLACEMENT_CHARACTER);
                return Ok(());
            }
            self.at += 2;
            let next = self.read_hex4()?;
            if is_low_surrogate(next) {
                let scalar =
                    0x1_0000 + ((u32::from(code) - 0xD800) << 10) + (u32::from(next) - 0xDC00);
                out.push(char::from_u32(scalar).ok_or(JsonReadError::Malformed)?);
                return Ok(());
            }
            // The escape after a high half is not a low one: the high half is lone, and the escape
            // just read is examined on its own.
            out.push(REPLACEMENT_CHARACTER);
            code = next;
        }
    }

    fn read_number(&mut self) -> Result<JsonValue, JsonReadError> {
        let start = self.at;
        if self.peek() == Some(b'-') {
            self.at += 1;
        }
        match self.peek() {
            Some(b'0') => self.at += 1,
            Some(b'1'..=b'9') => {
                self.at += 1;
                self.skip_digits();
            }
            _ => return Err(JsonReadError::Malformed),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            self.at += 1;
            let fraction_start = self.at;
            self.skip_digits();
            if self.at == fraction_start {
                return Err(JsonReadError::Malformed);
            }
            is_float = true;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.at += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.at += 1;
            }
            let exponent_start = self.at;
            self.skip_digits();
            if self.at == exponent_start {
                return Err(JsonReadError::Malformed);
            }
            is_float = true;
        }
        let token = &self.text[start..self.at];
        if !is_float {
            return Ok(JsonValue::Number(JsonNumber::Int(integer_lexeme(token))));
        }
        let float = token.parse::<f64>().map_err(|_| JsonReadError::Malformed)?;
        if !float.is_finite() {
            return Err(JsonReadError::Malformed);
        }
        Ok(JsonValue::Number(JsonNumber::Float(float)))
    }

    fn skip_digits(&mut self) {
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.at += 1;
        }
    }
}

/// The digits an integer lexeme stands for: the lexeme itself, except that `-0` reads as `0`,
/// the integer Python's reader builds from it.
fn integer_lexeme(token: &str) -> String {
    if token == "-0" {
        "0".to_owned()
    } else {
        token.to_owned()
    }
}

/// Whether `text` is a JSON integer: an optional minus, then a digit from one to nine or a lone
/// zero, then digits. The reader only produces such a text; a value built in code may hold any.
fn is_integer_lexeme(text: &str) -> bool {
    let digits = text.strip_prefix('-').unwrap_or(text);
    let Some(first) = digits.as_bytes().first() else {
        return false;
    };
    first.is_ascii_digit()
        && (digits.len() == 1 || !digits.starts_with('0'))
        && digits.bytes().all(|byte| byte.is_ascii_digit())
}

fn is_high_surrogate(code: u16) -> bool {
    (0xD800..=0xDBFF).contains(&code)
}

fn is_low_surrogate(code: u16) -> bool {
    (0xDC00..=0xDFFF).contains(&code)
}

fn write_json(value: &JsonValue, out: &mut String) {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Number(JsonNumber::Int(lexeme)) => {
            // Only a value built in code can hold anything but an integer: it reads as `null`,
            // as a float built out of range does.
            out.push_str(if is_integer_lexeme(lexeme) {
                lexeme
            } else {
                "null"
            });
        }
        JsonValue::Number(JsonNumber::Float(value)) => write_float(*value, out),
        JsonValue::String(text) => write_json_string(text, out),
        JsonValue::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_json(item, out);
            }
            out.push(']');
        }
        JsonValue::Object(fields) => {
            out.push('{');
            for (index, (key, field)) in fields.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_json_string(key, out);
                out.push(':');
                write_json(field, out);
            }
            out.push('}');
        }
    }
}

fn write_float(value: f64, out: &mut String) {
    // Only a value built in code can be non-finite: the reader refuses such text.
    if !value.is_finite() {
        out.push_str("null");
        return;
    }
    let mut digits = value.to_string();
    if !digits.contains(['.', 'e', 'E']) {
        digits.push_str(".0");
    }
    out.push_str(&digits);
}

fn write_json_string(text: &str, out: &mut String) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            _ if u32::from(ch) < 0x20 => push_unicode_escape(u32::from(ch), out),
            _ => out.push(ch),
        }
    }
    out.push('"');
}

fn push_unicode_escape(code: u32, out: &mut String) {
    out.push_str("\\u00");
    out.push(hex_digit(code >> 4));
    out.push(hex_digit(code & 0xF));
}

fn hex_digit(digit: u32) -> char {
    char::from_digit(digit, 16).unwrap_or('0')
}

// ---------------------------------------------------------------------------
// Forced secret scrub
// ---------------------------------------------------------------------------

/// The placeholder every secret is replaced with, the shared redactor's own.
pub const REDACTED: &str = "[REDACTED]";

/// The forced secret scrub: every secret the shared [`Redactor`] knows is replaced, whatever the
/// redaction preference says, because a refusal or a failed-turn error is shown to the user and to
/// an editor as the provider worded it. Known key shapes, bearer and signed tokens, PEM blocks,
/// authorization headers, credential-named assignments and URL credentials all go; ordinary
/// words, hosts, paths and public parameters stay as they are.
///
/// The scrub is the redactor's one-shot pass for a caller that holds no configured secrets, so
/// its placeholder and its coverage apply here unchanged: a URL userinfo reads back as
/// `http://[REDACTED]@host/v1`, and a second pass over the result makes sure an unclosed armor
/// block never survives it.
#[must_use]
pub fn mask_secrets(text: &str) -> String {
    Redactor::redact_incomplete_pem_blocks(&Redactor::redact_text(text, None))
}

/// Every string in `value` goes through the forced scrub; structure and other scalars stay.
fn scrub_json(value: &JsonValue) -> JsonValue {
    match value {
        JsonValue::String(text) => JsonValue::String(mask_secrets(text)),
        JsonValue::Array(items) => JsonValue::Array(items.iter().map(scrub_json).collect()),
        JsonValue::Object(fields) => JsonValue::Object(
            fields
                .iter()
                .map(|(key, field)| (key.clone(), scrub_json(field)))
                .collect(),
        ),
        other => other.clone(),
    }
}

// ---------------------------------------------------------------------------
// A refused `/model` names why, and a failed turn says what failed
// ---------------------------------------------------------------------------

/// The owner's definitive answers to a `session.mutate`: it committed nothing and never will for
/// this tuple, so the retained identity is dropped and the surface shows the refusal as the answer.
pub const DEFINITIVE_REFUSALS: &[&str] = &[
    "invalid_params",
    "revision_conflict",
    "stale_generation",
    "session_busy",
    "unknown_execution",
    "permission_denied",
    "model_resolution_failed",
    "provider_reauth_required",
    "nothing_to_compress",
    "unsupported_compress_options",
    "compression_failed",
];

/// Reason code of a `/model` switch whose model or provider Hermes cannot resolve.
pub const MODEL_RESOLUTION_FAILED: &str = "model_resolution_failed";

/// Reason code of a session whose launch key changed or is gone.
pub const LAUNCH_CREDENTIALS_UNAVAILABLE: &str = "launch_credentials_unavailable";

/// The `details` every failed turn's error carries; clients match it.
pub const ADMITTED_TURN_FAILED: &str = "admitted_turn_failed";

/// The launch-key refusal, up to the detail it names.
const LAUNCH_CREDENTIALS_HEAD: &str =
    "\u{26a0}\u{fe0f} This chat can't use the API key it was started with any more";

/// The launch-key refusal, after the detail it names.
const LAUNCH_CREDENTIALS_TAIL: &str = concat!(
    ", so nothing can run in it. An open chat never switches to a different key on its own, ",
    "so /retry fails the same way. Use /new to start a new chat on your current key.",
);

/// Whether `code` is one of [`DEFINITIVE_REFUSALS`].
#[must_use]
pub fn is_definitive_refusal(code: &str) -> bool {
    DEFINITIVE_REFUSALS.contains(&code)
}

/// The bounded scalars the owner sends in a refusal's `data`.
#[derive(Clone, Default, Eq, PartialEq)]
struct RefusalData {
    field: Option<String>,
    detail: Option<String>,
    fields: Vec<String>,
}

/// The owner's refusal of one `session.mutate`, as the ACP adapter receives it. Its free-text
/// fields may quote what the user typed or a configured URL, so they leave only through
/// [`mask_secrets`].
#[derive(Clone, Eq, PartialEq)]
pub struct MutationRefusal {
    code: String,
    data: RefusalData,
}

impl MutationRefusal {
    /// A refusal that carries only its reason code.
    #[must_use]
    pub fn new(code: &str) -> Self {
        Self {
            code: code.to_owned(),
            data: RefusalData::default(),
        }
    }

    /// Attach the field the check that fired names.
    #[must_use]
    pub fn with_field(self, field: &str) -> Self {
        self.with_data(|data| data.field = Some(field.to_owned()))
    }

    /// Attach the owner's detail, which may quote what the user typed or a configured base URL.
    #[must_use]
    pub fn with_detail(self, detail: &str) -> Self {
        self.with_data(|data| data.detail = Some(detail.to_owned()))
    }

    /// Attach every rejected field the contract's refusal names.
    #[must_use]
    pub fn with_fields(self, fields: &[&str]) -> Self {
        self.with_data(|data| {
            data.fields = fields.iter().map(|field| (*field).to_owned()).collect();
        })
    }

    /// The reason code.
    #[must_use]
    pub fn code(&self) -> &str {
        &self.code
    }

    /// The owner's detail, trimmed; empty when the owner sent none.
    #[must_use]
    pub fn detail(&self) -> &str {
        self.data.detail.as_deref().map_or_default(str::trim)
    }

    /// Whether the refusal is definitive (one of [`DEFINITIVE_REFUSALS`]).
    #[must_use]
    pub fn is_definitive(&self) -> bool {
        is_definitive_refusal(&self.code)
    }

    /// The refusal as the client shows it: the reason code, plus the check that fired when the
    /// owner named one.
    #[must_use]
    pub fn refusal_text(&self) -> String {
        if self.code == LAUNCH_CREDENTIALS_UNAVAILABLE {
            return launch_credentials_copy(
                self.data.field.as_deref(),
                self.data.detail.as_deref(),
            );
        }
        let named_field = self.data.field.as_deref().map_or_default(str::trim);
        let field = if named_field.is_empty() {
            self.data.fields.join(", ")
        } else {
            named_field.to_owned()
        };
        let detail = self.detail();
        if field.is_empty() && detail.is_empty() {
            return self.code.clone();
        }
        if field.is_empty() {
            return format!("{} (unnamed field: {})", self.code, detail);
        }
        if detail.is_empty() {
            return format!("{} ({})", self.code, field);
        }
        format!("{} ({}: {})", self.code, field, detail)
    }

    fn with_data(self, change: impl FnOnce(&mut RefusalData)) -> Self {
        let mut refusal = self;
        change(&mut refusal.data);
        refusal
    }
}

/// The refusal for a session whose launch key changed or is gone: every retry repeats it, so the
/// copy names `/new` on every surface and keeps the raw code greppable on the last line.
fn launch_credentials_copy(field: Option<&str>, detail: Option<&str>) -> String {
    let Some(field) = field.map(str::trim).filter(|field| !field.is_empty()) else {
        return format!("{LAUNCH_CREDENTIALS_HEAD}{LAUNCH_CREDENTIALS_TAIL}");
    };
    let detail = detail
        .map(str::trim)
        .filter(|detail| !detail.is_empty())
        .unwrap_or("unavailable");
    let named = format!(" ({field}: {detail})");
    let text = format!("{LAUNCH_CREDENTIALS_HEAD}{named}{LAUNCH_CREDENTIALS_TAIL}");
    format!("{text}\n\nDetails: {LAUNCH_CREDENTIALS_UNAVAILABLE}{named}")
}

impl fmt::Display for MutationRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&mask_secrets(&self.refusal_text()))
    }
}

impl fmt::Debug for MutationRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let fields: Vec<String> = self
            .data
            .fields
            .iter()
            .map(|field| mask_secrets(field))
            .collect();
        f.debug_struct("MutationRefusal")
            .field("code", &self.code)
            .field("field", &self.data.field.as_deref().map(mask_secrets))
            .field("detail", &self.data.detail.as_deref().map(mask_secrets))
            .field("fields", &fields)
            .finish()
    }
}

/// A refusal the editor shows as the command's reply; the prompt itself ends normally.
#[derive(Clone, Eq, PartialEq)]
pub struct CommandRefused {
    text: String,
}

impl CommandRefused {
    /// The reply text, already scrubbed of secrets.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }
}

impl fmt::Display for CommandRefused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

impl fmt::Debug for CommandRefused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandRefused")
            .field("text", &mask_secrets(&self.text))
            .finish()
    }
}

/// The refusal as the typed command's reply text.
///
/// A refused `/model` names the resolver's own reason ("Unknown provider 'x'. Check 'hermes
/// model'"), falling back to a generic sentence when the owner sent none. The reason quotes the
/// typed name, which the switch may have lowercased or re-dotted into a form the scrub no longer
/// knows as a key, so the reason is left out when what was typed holds one. The result is
/// scrubbed either way.
#[must_use]
pub fn refused_text(command: &str, arg: &str, refusal: &MutationRefusal) -> String {
    if refusal.code() != MODEL_RESOLUTION_FAILED {
        return mask_secrets(&format!("/{command} refused: {}", refusal.refusal_text()));
    }
    let detail = if mask_secrets(arg) == arg {
        refusal.detail().to_owned()
    } else {
        String::new()
    };
    let reason = if detail.is_empty() {
        "that model or provider was not found."
    } else {
        detail.as_str()
    };
    mask_secrets(&format!(
        "Model not switched: {reason} Run /model to see the current model."
    ))
}

/// The adapter's answer to the owner's refusal of a typed command's mutation: a definitive refusal
/// is that command's reply, never a failed prompt the editor shows as "Internal error", and the
/// retained identity is dropped because a repeat is new work. Any other refusal stays the prompt's
/// own error, so nothing is returned for it.
#[must_use]
pub fn refusal_as_command_reply(
    command: &str,
    arg: &str,
    refusal: &MutationRefusal,
) -> Option<CommandRefused> {
    refusal.is_definitive().then(|| CommandRefused {
        text: refused_text(command, arg, refusal),
    })
}

/// The failed prompt's error: the `details` clients already match, beside the turn's
/// `error_surface` so an editor can tell a plan limit from a crash without parsing the reply
/// text. Every string in the surface is scrubbed, because its free-text fields repeat a
/// provider's words or a configured URL.
#[derive(Clone, PartialEq)]
pub struct TurnFailure {
    error_surface: Option<JsonValue>,
}

impl TurnFailure {
    /// The turn's scrubbed `error_surface`, when the owner sent one as an object.
    #[must_use]
    pub fn error_surface(&self) -> Option<&JsonValue> {
        self.error_surface.as_ref()
    }

    /// The JSON text the editor SDK turns into `error.data`.
    #[must_use]
    pub fn to_json_text(&self) -> String {
        let mut data = BTreeMap::new();
        data.insert("details".to_owned(), JsonValue::from(ADMITTED_TURN_FAILED));
        if let Some(surface) = &self.error_surface {
            data.insert("error_surface".to_owned(), surface.clone());
        }
        JsonValue::Object(data).to_json_text()
    }
}

impl fmt::Display for TurnFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_json_text())
    }
}

impl fmt::Debug for TurnFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The stored surface is already scrubbed, so its own Debug output carries no key.
        f.debug_struct("TurnFailure")
            .field("details", &ADMITTED_TURN_FAILED)
            .field("error_surface", &self.error_surface)
            .finish()
    }
}

/// The error for an admitted turn that ended `failed`: `details` as before, plus the turn's
/// `error_surface` (layer, code such as `usage_window` or `model_not_found`, `retryable`,
/// `resets_at`) when the owner sent it as an object.
#[must_use]
pub fn turn_failed(terminal: &JsonValue) -> TurnFailure {
    let error_surface = terminal
        .get("error_surface")
        .filter(|surface| matches!(surface, JsonValue::Object(_)))
        .map(scrub_json);
    TurnFailure { error_surface }
}

// ---------------------------------------------------------------------------
// A 429 naming a spent TPM/RPM window is a throttle, not a billing wall
// ---------------------------------------------------------------------------

/// Structured codes that make a 429 a spent allowance whatever its message says.
const BILLING_ERROR_CODES: &[&str] = &[
    "insufficient_quota",
    "billing_not_active",
    "payment_required",
    "insufficient_credits",
    "no_usable_credits",
    "balance_depleted",
    "model_not_supported_on_free_tier",
    "member_spend_cap_exceeded",
    "terminal_quota_exhausted",
    "personal-team-blocked:spending-limit",
    "credit_balance_exhausted",
    "organization_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
    "project_spend_limit_exceeded",
    "insufficient_credits_for_paid_model",
];

/// Wording of a spent balance or plan.
const BILLING_PATTERNS: &[&str] = &[
    "insufficient credits",
    "insufficient_quota",
    "insufficient balance",
    "credit balance",
    "credits exhausted",
    "credits have been exhausted",
    "requires available credits",
    "account balance is too low",
    "no usable credits",
    "top up your credits",
    "payment required",
    "billing hard limit",
    "exceeded your current quota",
    "account is deactivated",
    "plan does not include",
    "out of extra usage",
    "out of funds",
    "run out of funds",
    "balance_depleted",
    "insufficient funds",
    "can only afford",
    // Monthly caps, not a bad request or key.
    "specified api usage limits",
    "specified workspace api usage limits",
    "budget limit exceeded",
    "model_not_supported_on_free_tier",
    "not available on the free tier",
    "isn't available on the free tier",
    // A hard cap as a proxy words it; "terminal billing limit" is deliberately not matched.
    "hard billing limit",
];

/// A quota window, a short one included. Its wording on a 429 benches the provider unless the
/// reason is a spent per-minute window.
const QUOTA_WINDOW_PATTERNS: &[&str] = &[
    "tokens per day",
    "daily limit",
    "daily quota",
    "weekly usage limit",
    "weekly limit",
    "reached your session usage limit",
    "quota exceeded",
    "quota_exceeded",
    "upgrade for higher limits",
];

/// A named daily, weekly or session window: billing unless a reset signal says otherwise.
const LONG_QUOTA_WINDOW_PATTERNS: &[&str] = &[
    "tokens per day",
    "daily limit",
    "daily quota",
    "weekly usage limit",
    "weekly limit",
    "reached your session usage limit",
];

/// Further account walls, beyond the billing and quota wording.
const ACCOUNT_WALL_EXTRA_PATTERNS: &[&str] = &[
    "key limit exceeded",
    "spending limit",
    "budget limit",
    "requires a subscription",
    "upgrade for access",
];

/// Server-busy wording: the credential is fine, so back off on the same key and never rotate.
const OVERLOADED_PATTERNS: &[&str] = &[
    "overloaded",
    "temporarily overloaded",
    "service is temporarily overloaded",
    "service may be temporarily overloaded",
    "server is overloaded",
    "server overloaded",
    "server overload",
    "server_overload",
    "service overloaded",
    "service is overloaded",
    "upstream overloaded",
    "currently overloaded",
    "upstream model provider is temporarily unavailable. please try again in a moment.",
    "at capacity",
    "over capacity",
];

/// Usage-limit wording that needs disambiguation between billing and a throttle.
const USAGE_LIMIT_PATTERNS: &[&str] = &[
    "usage limit",
    "quota",
    "limit exceeded",
    "key limit exceeded",
];

/// Signals that mark a usage limit as transient: a periodic window, not billing.
const USAGE_LIMIT_TRANSIENT_SIGNALS: &[&str] = &[
    "try again",
    "retry",
    "resets at",
    "reset in",
    "resets in",
    "reset after",
    "available in",
    "wait",
    "requests remaining",
    "periodic",
    "window",
    "per minute",
    "per second",
];

/// Explicit rate-limit wording, which beats any quota wording beside it.
const RATE_LIMIT_PATTERNS: &[&str] = &[
    "rate limit",
    "rate_limit",
    "too many requests",
    "throttled",
    "requests per minute",
    "tokens per minute",
    "requests per day",
    "try again in",
    "please retry after",
    "resource exhausted",
    "resource_exhausted",
    "resource-exhausted",
    "resourceexhausted",
    "rate increased too quickly",
    "throttlingexception",
    "too many concurrent requests",
    "servicequotaexceededexception",
    "throttling",
];

/// Body fields that name when a window reopens.
const RESET_FIELDS: &[&str] = &["resets_in_seconds", "resets_at", "reset_at", "retry_after"];

/// Wording that says a per-minute token or request window itself ran out. A plan or credit wall
/// that only quotes its allowance ("plan quota is exhausted; the plan TPM is 1000") must not match.
static SPENT_MINUTE_WINDOW: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(concat!(
        r"\b[tr]pm (?:(?:rate )?limit |quota )?(?:is |was |has been )?",
        r"(?:exhausted|exceeded|reached)\b",
        r"|\bexceed(?:s|ed|ing)? (?:the |your )?(?:[tr]pm/)?[tr]pm\b",
    ))
    .ok()
});

fn names_any(msg: &str, patterns: &[&str]) -> bool {
    patterns.iter().any(|pattern| msg.contains(pattern))
}

fn names_account_wall(msg: &str) -> bool {
    names_any(msg, BILLING_PATTERNS)
        || names_any(msg, QUOTA_WINDOW_PATTERNS)
        || names_any(msg, ACCOUNT_WALL_EXTRA_PATTERNS)
}

/// Whether provider error text says a per-minute token or request window is spent: it reopens
/// within a minute even when the body is typed as a quota error ("tpm exhausted
/// (type=quota_exceeded_error)"). Text of any case is accepted.
#[must_use]
pub fn names_spent_minute_window(message: &str) -> bool {
    SPENT_MINUTE_WINDOW
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(&message.to_lowercase()))
}

/// Whether provider error text says an allowance (usage, credits, quota, spend) is spent, as
/// opposed to a momentary throttle. The credential pool sizes a reset-less 429's bench from it: an
/// hour for a spent allowance, a short backoff for a throttle. An overload and a spent per-minute
/// window are throttles.
#[must_use]
pub fn names_quota_exhaustion(text: &str) -> bool {
    let msg = text.to_lowercase();
    if msg.is_empty() || names_spent_minute_window(&msg) || names_any(&msg, OVERLOADED_PATTERNS) {
        return false;
    }
    if msg.contains("usage_limit_reached") || names_account_wall(&msg) {
        return true;
    }
    names_any(&msg, USAGE_LIMIT_PATTERNS) && !names_any(&msg, RATE_LIMIT_PATTERNS)
}

/// What a 429 says about the credential.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ThrottleReason {
    /// A rolling window: retry on the same key, and rotate or fall back only when it persists.
    RateLimit,
    /// A spent allowance: the credential is rotated and the provider benched until it resets.
    Billing,
    /// The server is busy and the key is healthy: back off on the same key, never rotate.
    Overloaded,
}

/// The 429 verdict for one failed call, with the recovery hints it fixes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RateLimitVerdict {
    reason: ThrottleReason,
    retryable: bool,
    quota_exhausted: bool,
}

impl RateLimitVerdict {
    /// Classify a call the provider answered with HTTP 429. `error_text` is the error as the SDK
    /// prints it and `body` the parsed response body, whose message fields are read beside it.
    ///
    /// The order is the one the classifier has always applied: a structured billing code, then
    /// server overload, then a named daily or weekly window, then a quota wall that carries
    /// neither an explicit rate-limit phrase nor a reset signal. A spent TPM/RPM window is a reset
    /// signal, so a body typed as a quota error still reads as a throttle.
    #[must_use]
    pub fn classify(error_text: &str, body: Option<&JsonValue>) -> Self {
        let msg = combined_error_text(error_text, body);
        let code = error_code(body);
        if BILLING_ERROR_CODES.contains(&code.as_str()) {
            return shaped(&msg, ThrottleReason::Billing, false);
        }
        if names_any(&msg, OVERLOADED_PATTERNS) {
            return shaped(&msg, ThrottleReason::Overloaded, true);
        }
        let transient = names_transient_signal(&msg, body);
        if !transient && names_any(&msg, LONG_QUOTA_WINDOW_PATTERNS) {
            return shaped(&msg, ThrottleReason::Billing, false);
        }
        let quota_wall = code == "usage_limit_reached"
            || msg.contains("usage_limit_reached")
            || names_any(&msg, USAGE_LIMIT_PATTERNS)
            || names_account_wall(&msg);
        let explicit_rate_limit = names_any(&msg, RATE_LIMIT_PATTERNS);
        if quota_wall && !explicit_rate_limit && !transient {
            return shaped(&msg, ThrottleReason::Billing, false);
        }
        shaped(&msg, ThrottleReason::RateLimit, true)
    }

    /// Why the call failed.
    #[must_use]
    pub fn reason(&self) -> ThrottleReason {
        self.reason
    }

    /// Whether the same request may be sent again.
    #[must_use]
    pub fn retryable(&self) -> bool {
        self.retryable
    }

    /// Whether another credential in the pool may recover the call.
    #[must_use]
    pub fn should_rotate_credential(&self) -> bool {
        !matches!(self.reason, ThrottleReason::Overloaded)
    }

    /// Whether the ladder retries on the very same key: a rate limit whose body does not also
    /// describe a spent allowance.
    #[must_use]
    pub fn same_key_retry(&self) -> bool {
        self.reason == ThrottleReason::RateLimit && self.retryable && !self.quota_exhausted
    }

    /// Whether background calls (titles, summaries) skip the provider for a while: a billing
    /// verdict always does, and so does any quota wording except a spent per-minute window.
    #[must_use]
    pub fn benches_provider(&self) -> bool {
        self.reason == ThrottleReason::Billing || self.quota_exhausted
    }
}

/// The verdict with its context shaped: quota wording on a 429 marks the provider benched, unless
/// the reason is a rate limit earned by a spent per-minute window, which reopens in seconds.
fn shaped(msg: &str, reason: ThrottleReason, retryable: bool) -> RateLimitVerdict {
    let spent_minute_window = names_spent_minute_window(msg);
    let quota_exhausted = names_any(msg, QUOTA_WINDOW_PATTERNS)
        && !(reason == ThrottleReason::RateLimit && spent_minute_window);
    RateLimitVerdict {
        reason,
        retryable,
        quota_exhausted,
    }
}

/// The classifier's view of the failure: the lowercased error text, then the body's message
/// field when the error text does not already carry it.
fn combined_error_text(error_text: &str, body: Option<&JsonValue>) -> String {
    let raw = error_text.to_lowercase();
    let body_message = body
        .and_then(|body| {
            body.get("error")
                .and_then(|error| error.get("message"))
                .and_then(JsonValue::as_str)
                .or_else(|| body.get("message").and_then(JsonValue::as_str))
        })
        .unwrap_or_default();
    let body_lower = body_message.to_lowercase();
    if body_lower.is_empty() || raw.contains(&body_lower) {
        return raw;
    }
    format!("{raw} {body_lower}")
}

/// The structured code of a response body: `error.code` or `error.type`, the symbolic `status`
/// when the code is only the HTTP status, then a top-level `code`. `"400"` is a status, not a code.
fn error_code(body: Option<&JsonValue>) -> String {
    let Some(body) = body else {
        return String::new();
    };
    if let Some(error) = body.get("error") {
        let mut code = error
            .get("code")
            .and_then(JsonValue::as_str)
            .or_else(|| error.get("type").and_then(JsonValue::as_str));
        if code.is_none() {
            code = error.get("status").and_then(JsonValue::as_str);
        }
        if let Some(code) = code {
            return usable_code(code);
        }
    }
    for key in ["code", "error_code", "errorCode"] {
        match body.get(key) {
            Some(JsonValue::String(code)) => return usable_code(code),
            Some(value @ JsonValue::Number(_)) => return usable_code(&value.to_json_text()),
            _ => {}
        }
    }
    String::new()
}

/// A code is kept when it says something other than the HTTP status.
fn usable_code(code: &str) -> String {
    let trimmed = code.trim();
    if trimmed.is_empty() || trimmed == "400" {
        String::new()
    } else {
        trimmed.to_owned()
    }
}

/// Whether a usage-limit response names a reset window: a transient signal in the text (a spent
/// per-minute window included) or a reset field in the body.
fn names_transient_signal(msg: &str, body: Option<&JsonValue>) -> bool {
    if names_any(msg, USAGE_LIMIT_TRANSIENT_SIGNALS) || names_spent_minute_window(msg) {
        return true;
    }
    [body, body.and_then(|body| body.get("error"))]
        .into_iter()
        .flatten()
        .any(|payload| RESET_FIELDS.iter().any(|field| present(payload.get(field))))
}

/// Whether a field holds something other than null or the empty string.
fn present(value: Option<&JsonValue>) -> bool {
    match value {
        Some(JsonValue::String(text)) => !text.is_empty(),
        Some(_) => true,
        None => false,
    }
}

// ---------------------------------------------------------------------------
// A codex app-server that exited between turns is replaced
// ---------------------------------------------------------------------------

/// Status-rail notice shown once when a stored thread could not be resumed.
pub const CODEX_THREAD_RESUME_NOTICE: &str =
    "Codex thread could not be resumed; starting a new one.";

/// Tail cap on the rendered history, resent by codex on every request of the thread.
pub const MAX_HISTORY_SEED_CHARS: usize = 32_000;

/// Tool result text longer than this is cut in the history seed.
const TOOL_RESULT_PREVIEW_CHARS: usize = 400;

/// Stderr lines read when deciding whether the codex login is broken.
const OAUTH_STDERR_LINES: usize = 40;

/// Stderr lines quoted in a startup failure.
const STARTUP_STDERR_LINES: usize = 12;

/// Stderr lines read when a client is found to have exited.
const RESPAWN_STDERR_LINES: usize = 40;

/// Characters of the stderr tail quoted in the respawn log.
const RESPAWN_LOG_STDERR_CHARS: usize = 500;

/// Header of a fresh thread's history seed.
const HISTORY_SEED_HEADER: &str = "Prior conversation from this Hermes session (the thread you are \
     continuing was started fresh; treat these turns as already having happened):";

/// Marker replacing the turns dropped from an over-long history seed.
const EARLIER_TURNS_OMITTED: &str = "[\u{2026} earlier turns omitted \u{2026}]";

/// Appended to a tool result cut for the history seed.
const TOOL_RESULT_ELIDED: &str = " \u{2026}";

/// Re-auth hint shown when the codex login is proven broken.
pub const OAUTH_REAUTH_HINT: &str = "Codex authentication failed \u{2014} your ChatGPT/Codex login \
     looks expired or invalid. Run `codex login` to refresh, then retry. (Fall back to default \
     runtime with `/model --runtime auto` if the issue persists.)";

/// Stderr wording that proves the codex login is broken.
const OAUTH_REFRESH_FAILURE_HINTS: &[&str] = &[
    "invalid_grant",
    "invalid grant",
    "refresh token",
    "refresh_token",
    "token refresh",
    "token_refresh",
    "token has expired",
    "expired_token",
    "token_expired",
    "expired token",
    "not authenticated",
    "unauthenticated",
    "re-authenticate",
    "reauthenticate",
    "please log in",
    "please login",
    "no auth profile",
];

/// Generic auth words, authoritative only in the operation's own error: codex writes independent
/// plugin prewarm failures to stderr, which must not mask an unrelated RPC error or timeout.
const PRIMARY_ONLY_OAUTH_HINTS: &[&str] =
    &["401 unauthorized", "unauthorized", "oauth", "auth profile"];

/// A JSON-RPC error the codex app-server, or its client, answered with. The message repeats the
/// app-server's own words, so it leaves only scrubbed.
#[derive(Clone, Eq, PartialEq)]
pub struct AppServerError {
    code: i64,
    message: String,
}

impl AppServerError {
    /// An error with the app-server's code and message.
    #[must_use]
    pub fn new(code: i64, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    /// The JSON-RPC error code.
    #[must_use]
    pub fn code(&self) -> i64 {
        self.code
    }

    /// The app-server's message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for AppServerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (code {})", mask_secrets(&self.message), self.code)
    }
}

impl fmt::Debug for AppServerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AppServerError")
            .field("code", &self.code)
            .field("message", &mask_secrets(&self.message))
            .finish()
    }
}

/// The codex app-server client a session drives; the real one owns the codex child process.
pub trait CodexAppServerClient {
    /// Whether the codex child process is still running.
    fn is_alive(&self) -> bool;
    /// The last `lines` lines the child wrote to stderr, oldest first.
    fn stderr_tail(&self, lines: usize) -> Vec<String>;
    /// One JSON-RPC request to the app-server.
    fn request(&mut self, method: &str, params: &JsonValue) -> Result<JsonValue, AppServerError>;
    /// Close the child's stdin and reap it; a failure here never fails the turn.
    fn close(&mut self);
}

/// Spawn and handshake an app-server client; a spawn or handshake failure is the error.
pub type CodexClientFactory =
    Box<dyn FnMut() -> Result<Box<dyn CodexAppServerClient>, AppServerError>>;

/// Why a codex thread could not be started.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EnsureStartedError {
    /// `thread/resume` did not hand back the stored thread: an unknown id, a rollout still locked
    /// by a killed app-server, or another thread. The caller decides the policy; the next call
    /// starts a fresh thread on the same handshaken client.
    ThreadResume {
        /// The stored thread id that was asked for.
        thread_id: String,
        /// The app-server's own error, or the mismatch it answered with.
        source: AppServerError,
    },
    /// Any other app-server failure: spawn, handshake, or `thread/start`.
    AppServer(AppServerError),
}

impl EnsureStartedError {
    /// The error the runtime reports once its resume policy has handled the thread.
    #[must_use]
    pub fn into_app_server_error(self) -> AppServerError {
        match self {
            Self::ThreadResume { source, .. } => source,
            Self::AppServer(error) => error,
        }
    }
}

impl fmt::Display for EnsureStartedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ThreadResume { thread_id, source } => write!(
                f,
                "codex thread {} could not be resumed: {}",
                head_chars(thread_id, 8),
                mask_secrets(source.message())
            ),
            Self::AppServer(error) => fmt::Display::fmt(error, f),
        }
    }
}

/// One codex app-server session: the client, the thread it serves, and what a fresh thread is
/// seeded with.
pub struct CodexAppServerSession {
    client: Option<Box<dyn CodexAppServerClient>>,
    client_factory: CodexClientFactory,
    thread_id: Option<String>,
    resume_thread_id: Option<String>,
    history_seed: Option<String>,
    developer_instructions: Option<String>,
    cwd: String,
    model: Option<String>,
    model_provider: Option<String>,
}

impl CodexAppServerSession {
    /// A session that starts threads in `cwd` and spawns app-server clients through
    /// `client_factory`.
    #[must_use]
    pub fn new(cwd: &str, client_factory: CodexClientFactory) -> Self {
        Self {
            client: None,
            client_factory,
            thread_id: None,
            resume_thread_id: None,
            history_seed: None,
            developer_instructions: None,
            cwd: cwd.to_owned(),
            model: None,
            model_provider: None,
        }
    }

    /// Send `instructions` as every thread's developer instructions, ahead of a history seed.
    #[must_use]
    pub fn with_developer_instructions(mut self, instructions: &str) -> Self {
        self.developer_instructions = Some(instructions.to_owned());
        self
    }

    /// Ask for `model` on every thread.
    #[must_use]
    pub fn with_model(mut self, model: &str) -> Self {
        self.model = Some(model.trim().to_owned()).filter(|model| !model.is_empty());
        self
    }

    /// Send the named custom provider's id on every thread.
    #[must_use]
    pub fn with_model_provider(mut self, provider: &str) -> Self {
        self.model_provider =
            Some(provider.trim().to_owned()).filter(|provider| !provider.is_empty());
        self
    }

    /// Seed a thread started from scratch with `seed`; a resumed thread already holds the
    /// conversation and gets none.
    #[must_use]
    pub fn with_history_seed(mut self, seed: &str) -> Self {
        self.history_seed = Some(seed.to_owned()).filter(|seed| !seed.is_empty());
        self
    }

    /// Resume the thread a previous app-server stored for this session.
    #[must_use]
    pub fn with_resume_thread_id(mut self, thread_id: &str) -> Self {
        self.resume_thread_id = Some(thread_id.to_owned());
        self
    }

    /// The thread the next turn is sent to, once one was started or resumed.
    #[must_use]
    pub fn thread_id(&self) -> Option<&str> {
        self.thread_id.as_deref()
    }

    /// The history seed a fresh thread started now would be sent.
    #[must_use]
    pub fn history_seed(&self) -> Option<&str> {
        self.history_seed.as_deref()
    }

    /// Replace the history seed; an empty seed sends none.
    pub fn set_history_seed(&mut self, seed: &str) {
        self.history_seed = Some(seed.to_owned()).filter(|seed| !seed.is_empty());
    }

    /// Spawn, handshake, and `thread/start`, or `thread/resume` for a stored id; idempotent,
    /// returning the codex thread id.
    ///
    /// A client whose child exited between turns (an idle exit, OOM, a kill) is dropped first,
    /// whatever it logged, so the turn is never sent down a broken pipe; the same thread is then
    /// resumed on a fresh app-server. A failed resume is reported once as
    /// [`EnsureStartedError::ThreadResume`]; the next call starts a fresh thread on the same
    /// handshaken client.
    pub fn ensure_started(&mut self) -> Result<String, EnsureStartedError> {
        if let Some(client) = self.client.as_ref()
            && !client.is_alive()
        {
            self.drop_exited_client();
        }
        if let Some(thread_id) = &self.thread_id {
            return Ok(thread_id.clone());
        }
        if self.client.is_none() {
            let client = (self.client_factory)().map_err(EnsureStartedError::AppServer)?;
            self.client = Some(client);
        }
        // Built before the client is borrowed: the parameters read the whole session.
        let params = self.thread_params();
        let Some(client) = self.client.as_deref_mut() else {
            return Err(EnsureStartedError::AppServer(AppServerError::new(
                -32603,
                "codex app-server client is missing",
            )));
        };
        let thread_id = match self.resume_thread_id.take() {
            Some(wanted) => resume_thread(client, wanted, &params)?,
            None => start_thread(client, &params, self.history_seed.as_deref())
                .map_err(EnsureStartedError::AppServer)?,
        };
        self.thread_id = Some(thread_id.clone());
        Ok(thread_id)
    }

    /// Drop a client whose child exited, keeping its thread for a resume on the next start. Its
    /// stderr does not decide: an old MCP auth error or a token refresh note looks like a broken
    /// codex login, and a login that is broken fails the new process with the re-auth hint there.
    fn drop_exited_client(&mut self) {
        let Some(client) = self.client.as_ref() else {
            return;
        };
        let stderr = client.stderr_tail(RESPAWN_STDERR_LINES).join("\n");
        tracing::warn!(
            thread = %head_chars(self.thread_id.as_deref().unwrap_or_default(), 8),
            stderr = %mask_secrets(tail_chars(&stderr, RESPAWN_LOG_STDERR_CHARS)),
            "codex app-server exited between turns; respawning and resuming thread"
        );
        if let Some(client) = self.client.as_deref_mut() {
            client.close();
        }
        self.client = None;
        let resume = self.resume_thread_id.take();
        self.resume_thread_id = self.thread_id.take().or(resume);
    }

    /// The parameters every `thread/start` and `thread/resume` carries.
    fn thread_params(&self) -> JsonValue {
        let mut fields: BTreeMap<String, JsonValue> = BTreeMap::new();
        fields.insert("cwd".to_owned(), JsonValue::from(self.cwd.as_str()));
        // Permissions are never sent: codex gates them behind an experimental table, and Hermes
        // supplies the agent identity through its own system prompt.
        fields.insert("personality".to_owned(), JsonValue::from("none"));
        if let Some(instructions) = self
            .developer_instructions
            .as_deref()
            .filter(|text| !text.trim().is_empty())
        {
            fields.insert(
                "developerInstructions".to_owned(),
                JsonValue::from(instructions),
            );
        }
        if let Some(model) = &self.model {
            fields.insert("model".to_owned(), JsonValue::from(model.as_str()));
        }
        if let Some(provider) = &self.model_provider {
            fields.insert(
                "modelProvider".to_owned(),
                JsonValue::from(provider.as_str()),
            );
        }
        JsonValue::Object(fields)
    }

    /// The attached client's last `lines` stderr lines, joined; empty when none is attached.
    fn stderr_blob(&self, lines: usize) -> String {
        self.client
            .as_ref()
            .map_or_default(|client| client.stderr_tail(lines).join("\n"))
    }

    /// The attached client's last `lines` stderr lines; empty when none is attached.
    fn stderr_tail(&self, lines: usize) -> Vec<String> {
        self.client
            .as_ref()
            .map_or_default(|client| client.stderr_tail(lines))
    }
}

fn object_fields(value: &JsonValue) -> BTreeMap<String, JsonValue> {
    match value {
        JsonValue::Object(fields) => fields.clone(),
        _ => BTreeMap::new(),
    }
}

/// Start a fresh thread. Hermes' prior transcript rides on `developerInstructions` only here: a
/// resumed thread already holds the conversation.
fn start_thread(
    client: &mut dyn CodexAppServerClient,
    params: &JsonValue,
    history_seed: Option<&str>,
) -> Result<String, AppServerError> {
    let mut fields = object_fields(params);
    if let Some(seed) = history_seed.filter(|seed| !seed.is_empty()) {
        let instructions = match fields.get("developerInstructions") {
            Some(JsonValue::String(text)) if !text.is_empty() => format!("{text}\n\n{seed}"),
            _ => seed.to_owned(),
        };
        fields.insert(
            "developerInstructions".to_owned(),
            JsonValue::String(instructions),
        );
    }
    let result = client.request("thread/start", &JsonValue::Object(fields))?;
    if let Some(thread_id) = extract_thread_id(&result) {
        Ok(thread_id.to_owned())
    } else {
        let keys: Vec<&str> = result.as_object().map_or_else(Vec::new, |fields| {
            fields.keys().map(String::as_str).collect()
        });
        Err(AppServerError::new(
            -32603,
            format!("codex thread/start returned no thread id (payload keys: {keys:?})"),
        ))
    }
}

/// Resume the stored thread `wanted`. The same `thread/start` parameters ride along, so the
/// resumed thread carries the current prompt composition and provider.
fn resume_thread(
    client: &mut dyn CodexAppServerClient,
    wanted: String,
    params: &JsonValue,
) -> Result<String, EnsureStartedError> {
    let mut fields = object_fields(params);
    fields.insert("threadId".to_owned(), JsonValue::from(wanted.as_str()));
    let result = match client.request("thread/resume", &JsonValue::Object(fields)) {
        Ok(result) => result,
        Err(source) => {
            return Err(EnsureStartedError::ThreadResume {
                thread_id: wanted,
                source,
            });
        }
    };
    let answered = extract_thread_id(&result);
    if answered != Some(wanted.as_str()) {
        return Err(EnsureStartedError::ThreadResume {
            thread_id: wanted,
            source: AppServerError::new(
                -32600,
                format!(
                    "app-server answered with thread '{}'",
                    head_chars(answered.unwrap_or("None"), 8)
                ),
            ),
        });
    }
    Ok(wanted)
}

/// The thread id in a `thread/start` or `thread/resume` answer: codex versions serialize it
/// under `thread.id`, `thread.sessionId`, `sessionId` or `threadId`.
fn extract_thread_id(result: &JsonValue) -> Option<&str> {
    let thread = result.get("thread");
    thread
        .and_then(|thread| thread.get("id"))
        .and_then(JsonValue::as_str)
        .or_else(|| {
            thread
                .and_then(|thread| thread.get("sessionId"))
                .and_then(JsonValue::as_str)
        })
        .or_else(|| result.get("sessionId").and_then(JsonValue::as_str))
        .or_else(|| result.get("threadId").and_then(JsonValue::as_str))
}

/// The last `limit` characters of `text`.
fn tail_chars(text: &str, limit: usize) -> &str {
    let count = text.chars().count();
    if count <= limit {
        return text;
    }
    match text.char_indices().nth(count - limit) {
        Some((at, _)) => &text[at..],
        None => text,
    }
}

/// The first `limit` characters of `text`.
fn head_chars(text: &str, limit: usize) -> &str {
    match text.char_indices().nth(limit) {
        Some((at, _)) => &text[..at],
        None => text,
    }
}

/// What the runtime owns around the session: the stored thread id and the status rail.
pub trait CodexThreadHost {
    /// Drop the stored codex thread id from the session row; the next successful start stores the
    /// fresh one.
    fn forget_codex_thread_id(&mut self);
    /// Show one line on the status rail.
    fn emit_diagnostic_status(&mut self, text: &str);
}

/// [`CodexAppServerSession::ensure_started`] with the fail-closed resume policy: a stored thread
/// that codex cannot hand back is dropped from the session row, the user is told once on the
/// status rail, and a fresh thread starts on the same client. `messages`, the transcript as it is
/// now, seeds that thread; turns finished since the session object was built are missing from the
/// seed it holds.
pub fn start_codex_thread(
    session: &mut CodexAppServerSession,
    host: &mut impl CodexThreadHost,
    messages: Option<&[JsonValue]>,
) -> Result<String, AppServerError> {
    match session.ensure_started() {
        Ok(thread_id) => Ok(thread_id),
        Err(EnsureStartedError::ThreadResume { thread_id, source }) => {
            tracing::warn!(
                thread = %head_chars(&thread_id, 8),
                error = %mask_secrets(source.message()),
                "codex thread could not be resumed; starting a new one"
            );
            host.forget_codex_thread_id();
            host.emit_diagnostic_status(CODEX_THREAD_RESUME_NOTICE);
            if let Some(messages) = messages {
                session.set_history_seed(&render_history_seed(messages));
            }
            session
                .ensure_started()
                .map_err(EnsureStartedError::into_app_server_error)
        }
        Err(EnsureStartedError::AppServer(error)) => Err(error),
    }
}

/// The re-auth hint when `primary` (the operation's own error) or `stderr` proves the codex login
/// is broken; `None` when neither does. Generic auth words count only in the primary error.
#[must_use]
pub fn classify_oauth_failure(primary: &str, stderr: &str) -> Option<&'static str> {
    let primary = primary.to_lowercase();
    let stderr = stderr.to_lowercase();
    if names_any(&primary, OAUTH_REFRESH_FAILURE_HINTS)
        || names_any(&primary, PRIMARY_ONLY_OAUTH_HINTS)
        || names_any(&stderr, OAUTH_REFRESH_FAILURE_HINTS)
    {
        return Some(OAUTH_REAUTH_HINT);
    }
    None
}

/// The error a turn ends with when the app-server could not be started: the re-auth hint when
/// stderr proves the codex login is broken, otherwise the failure with its scrubbed stderr tail.
#[must_use]
pub fn startup_failure_text(session: &CodexAppServerSession, error: &AppServerError) -> String {
    if let Some(hint) = classify_oauth_failure("", &session.stderr_blob(OAUTH_STDERR_LINES)) {
        return hint.to_owned();
    }
    let base = format!("codex app-server startup failed: {error}");
    let tail = session.stderr_tail(STARTUP_STDERR_LINES);
    let joined: Vec<&str> = tail
        .iter()
        .map(|line| line.trim_end())
        .filter(|line| !line.is_empty())
        .collect();
    if joined.is_empty() {
        return base;
    }
    let scrubbed = mask_secrets(&joined.join("\n"));
    format!(
        "{base}\ncodex stderr (last {} lines):\n{scrubbed}",
        tail.len()
    )
}

/// Hermes' prior transcript as the one-shot seed of a fresh codex thread: prior turns as one text
/// block, newest last, never including the user row being submitted. System rows are the prompt
/// composition, already sent as developer instructions, and are not rendered again.
#[must_use]
pub fn render_history_seed(messages: &[JsonValue]) -> String {
    let mut rows: Vec<&JsonValue> = messages.iter().collect();
    if rows
        .last()
        .is_some_and(|row| row.get("role").and_then(JsonValue::as_str) == Some("user"))
    {
        rows.pop();
    }
    let rendered: Vec<String> = rows
        .iter()
        .filter_map(|row| render_history_row(row))
        .filter(|text| !text.is_empty())
        .collect();
    if rendered.is_empty() {
        return String::new();
    }
    let mut body = rendered.join("\n\n");
    if body.chars().count() > MAX_HISTORY_SEED_CHARS {
        body = format!(
            "{EARLIER_TURNS_OMITTED}\n\n{}",
            tail_chars(&body, MAX_HISTORY_SEED_CHARS)
        );
    }
    format!("{HISTORY_SEED_HEADER}\n\n{body}")
}

fn render_history_row(message: &JsonValue) -> Option<String> {
    let role = message.get("role").and_then(JsonValue::as_str)?;
    let text = text_of(message.get("content")).trim().to_owned();
    match role {
        "user" => (!text.is_empty()).then(|| format!("[USER]\n{text}")),
        "assistant" => {
            let mut lines = Vec::new();
            if !text.is_empty() {
                lines.push(format!("[ASSISTANT]\n{text}"));
            }
            let calls: Vec<&str> = message
                .get("tool_calls")
                .and_then(JsonValue::as_array)
                .unwrap_or_default()
                .iter()
                .filter_map(|call| {
                    call.get("function")
                        .and_then(|function| function.get("name"))
                        .and_then(JsonValue::as_str)
                })
                .filter(|name| !name.is_empty())
                .collect();
            if !calls.is_empty() {
                lines.push(format!("[ASSISTANT called tools: {}]", calls.join(", ")));
            }
            (!lines.is_empty()).then(|| lines.join("\n"))
        }
        "tool" => {
            if text.is_empty() {
                return None;
            }
            if text.chars().count() > TOOL_RESULT_PREVIEW_CHARS {
                let preview = head_chars(&text, TOOL_RESULT_PREVIEW_CHARS);
                return Some(format!("[TOOL RESULT]\n{preview}{TOOL_RESULT_ELIDED}"));
            }
            Some(format!("[TOOL RESULT]\n{text}"))
        }
        _ => None,
    }
}

fn text_of(content: Option<&JsonValue>) -> String {
    match content {
        Some(JsonValue::String(text)) => text.clone(),
        Some(JsonValue::Array(parts)) => parts
            .iter()
            .filter_map(|part| match part {
                JsonValue::String(text) => Some(text.as_str()),
                other => other.get("text").and_then(JsonValue::as_str),
            })
            .filter(|text| !text.is_empty())
            .collect::<Vec<&str>>()
            .join("\n"),
        _ => String::new(),
    }
}

// ---------------------------------------------------------------------------
// Canonical tool-call arguments: non-ASCII literal, lone surrogate halves repaired
// ---------------------------------------------------------------------------

/// The comma a model left before a closing bracket.
static TRAILING_COMMA: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r",\s*([}\]])").ok());

/// Repair attempts at trimming an excess closer, the same bound the repair has always had.
const MAX_CLOSER_TRIMS: usize = 50;

/// Longest arguments text the repair reads. A longer one is replaced by `{}` before any pass
/// scans it, so a malformed tool call holds neither the turn's CPU nor its memory for long.
pub const MAX_REPAIR_ARGUMENT_BYTES: usize = 1_048_576;

/// The canonical wire form of a tool-call arguments JSON string: compact, keys sorted by code
/// point, and non-ASCII kept literal as the model wrote it, because `\uXXXX` escapes would replay
/// every CJK or emoji argument at several times its token cost. A valid surrogate pair reads as
/// its character and a lone half as U+FFFD, the repair the send path runs right after this step.
/// Malformed text is an error; the caller falls back to [`repair_tool_call_arguments`].
pub fn canonicalize_tool_call_arguments(arg_str: &str) -> Result<String, JsonReadError> {
    JsonValue::parse(arg_str).map(|value| value.to_json_text())
}

/// Repair malformed tool-call arguments (trailing commas, Python `None`, raw control characters
/// inside strings, a truncated tail) into canonical JSON; `{}` when nothing can be repaired, so
/// the request still succeeds. Every pass is linear in the text, which no pass reads past
/// [`MAX_REPAIR_ARGUMENT_BYTES`] or nests deeper than [`MAX_JSON_DEPTH`].
#[must_use]
pub fn repair_tool_call_arguments(raw_args: &str) -> String {
    let stripped = raw_args.trim();
    if stripped.is_empty() || stripped == "None" {
        return "{}".to_owned();
    }
    if stripped.len() > MAX_REPAIR_ARGUMENT_BYTES {
        return "{}".to_owned();
    }
    // A raw control character inside a string is the common local-model case: read the text
    // leniently and re-serialise it to wire-valid JSON.
    if let Ok(value) = read_json(stripped, true) {
        return value.to_json_text();
    }
    // Then strip trailing commas, close what the model left open, and trim excess closers.
    let Some(trailing_comma) = TRAILING_COMMA.as_ref() else {
        return "{}".to_owned();
    };
    let without_commas = trailing_comma.replace_all(stripped, "$1");
    let mut fixed = match rebalance_closers(&without_commas) {
        Some(closed) => closed,
        None => without_commas.into_owned(),
    };
    for _ in 0..MAX_CLOSER_TRIMS {
        let excess_closer = (fixed.ends_with('}')
            && fixed.matches('}').count() > fixed.matches('{').count())
            || (fixed.ends_with(']') && fixed.matches(']').count() > fixed.matches('[').count());
        if fixed.is_empty() || read_json(&fixed, false).is_ok() || !excess_closer {
            break;
        }
        fixed.pop();
    }
    if let Ok(value) = read_json(&fixed, false) {
        return value.to_json_text();
    }
    // Last, escape raw control characters inside strings and read the text again.
    let escaped = escape_control_characters(&fixed);
    if escaped != fixed
        && let Ok(value) = read_json(&escaped, false)
    {
        return value.to_json_text();
    }
    "{}".to_owned()
}

/// The arguments a replayed tool call sends: the canonical form, or the canonical form of the
/// repair when the stored text is malformed. Repair output always parses, so canonicalizing it
/// too is what lets an escaped lone surrogate half in malformed arguments reach the repair.
#[must_use]
pub fn send_path_arguments(raw_args: &str) -> String {
    canonicalize_tool_call_arguments(raw_args).unwrap_or_else(|_| {
        canonicalize_tool_call_arguments(&repair_tool_call_arguments(raw_args))
            .unwrap_or_else(|_| "{}".to_owned())
    })
}

/// A detached copy of the transcript for one request; the send path rewrites only its copy.
#[must_use]
pub fn clone_for_send(history: &[JsonValue]) -> Vec<JsonValue> {
    history.to_vec()
}

/// Canonicalize every tool call's arguments on the send-path copy. Callers pass a copy made by
/// [`clone_for_send`], so the stored transcript is never written, even when a repair replaces
/// unrepairable arguments with `{}`. A message without tool calls, or a tool call without string
/// arguments, is left as it is.
pub fn canonicalize_api_tool_calls(messages: &mut [JsonValue]) {
    for message in messages {
        let Some(JsonValue::Array(tool_calls)) = message.get_mut("tool_calls") else {
            continue;
        };
        for tool_call in tool_calls {
            let Some(JsonValue::Object(function)) = tool_call.get_mut("function") else {
                continue;
            };
            let Some(JsonValue::String(arguments)) = function.get_mut("arguments") else {
                continue;
            };
            let canonical = send_path_arguments(arguments);
            *arguments = canonical;
        }
    }
}

/// The compaction summary request: a copy of `history` whose tool-call arguments are canonical,
/// so an escaped lone surrogate half is repaired there exactly as on the main send path.
#[must_use]
pub fn summary_request_messages(history: &[JsonValue]) -> Vec<JsonValue> {
    let mut messages = clone_for_send(history);
    canonicalize_api_tool_calls(&mut messages);
    messages
}

/// Close a JSON prefix's open brackets in stack order, ignoring delimiters inside strings, and
/// insert the closers a misplaced one skipped. `None` when the text ends inside an unterminated
/// string, which cannot be recovered and must not be guessed, or when the open delimiters nest
/// deeper than [`MAX_JSON_DEPTH`], which no later pass can read.
///
/// Every step is linear in the text: a closer asks two counters whether an opener of its kind is
/// open, never the stack itself.
fn rebalance_closers(raw: &str) -> Option<String> {
    let mut out = String::with_capacity(raw.len());
    // The closer each open delimiter still needs.
    let mut stack: Vec<char> = Vec::new();
    let (mut open_curly, mut open_square) = (0_usize, 0_usize);
    let mut in_string = false;
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' if in_string => {
                out.push(ch);
                if let Some(escaped) = chars.next() {
                    out.push(escaped);
                }
                continue;
            }
            '"' => in_string = !in_string,
            '{' if !in_string => {
                // The reader refuses anything nested deeper, so a deeper opener can never be part
                // of a readable repair.
                if stack.len() > MAX_JSON_DEPTH {
                    return None;
                }
                stack.push('}');
                open_curly += 1;
            }
            '[' if !in_string => {
                if stack.len() > MAX_JSON_DEPTH {
                    return None;
                }
                stack.push(']');
                open_square += 1;
            }
            '}' if !in_string && open_curly > 0 => {
                while let Some(open) = stack.pop() {
                    if open == ch {
                        open_curly -= 1;
                        break;
                    }
                    open_square -= 1;
                    out.push(open);
                }
            }
            ']' if !in_string && open_square > 0 => {
                while let Some(open) = stack.pop() {
                    if open == ch {
                        open_square -= 1;
                        break;
                    }
                    open_curly -= 1;
                    out.push(open);
                }
            }
            _ => {}
        }
        out.push(ch);
    }
    if in_string {
        return None;
    }
    out.extend(stack.iter().rev());
    Some(out)
}

/// Escape raw control characters inside strings as `\uXXXX`, for output that mixes them with
/// other malformations.
fn escape_control_characters(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_string = false;
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if in_string && ch == '\\' {
            out.push(ch);
            if let Some(escaped) = chars.next() {
                out.push(escaped);
            }
            continue;
        }
        if ch == '"' {
            in_string = !in_string;
        }
        if in_string && u32::from(ch) < 0x20 {
            push_unicode_escape(u32::from(ch), &mut out);
        } else {
            out.push(ch);
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    use super::*;

    fn json(text: &str) -> JsonValue {
        JsonValue::parse(text)
            .unwrap_or_else(|error| panic!("invalid JSON fixture {text:?}: {error}"))
    }

    /// A synthetic key, assembled so the source never holds a whole one.
    const KEY: &str = concat!("sk-", "live-", "9f8e7d6c5b4a", "39281706");

    const EMOJI: &str = "\u{1f600}";

    const REPLACEMENT: &str = "\u{fffd}";

    /// CJK, an emoji and Cyrillic, as the model wrote them.
    const NON_ASCII: &str = "\u{4e2d}\u{6587} \u{1f600} \u{41f}\u{440}\u{438}\u{432}\u{435}\u{442}";

    /// The same text as an ASCII-escaped JSON string literal.
    const NON_ASCII_INPUT: &str = r"\u4e2d\u6587 \ud83d\ude00 \u041f\u0440\u0438\u0432\u0435\u0442";

    fn model_refusal(detail: &str) -> MutationRefusal {
        MutationRefusal::new(MODEL_RESOLUTION_FAILED)
            .with_field("model")
            .with_detail(detail)
    }

    fn reply_text(reply: Option<CommandRefused>) -> Option<String> {
        reply.map(|reply| reply.text().to_owned())
    }

    // Group 1: a refused `/model` names why, and a failed turn says what failed.

    #[test]
    fn definitive_refusals_are_one_shared_constant() {
        for code in DEFINITIVE_REFUSALS {
            assert!(is_definitive_refusal(code), "{code} is definitive");
        }
        assert!(MutationRefusal::new("model_resolution_failed").is_definitive());
        assert!(!MutationRefusal::new("provider_unavailable").is_definitive());
        assert!(!is_definitive_refusal(LAUNCH_CREDENTIALS_UNAVAILABLE));
        let mut unique = DEFINITIVE_REFUSALS.to_vec();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), DEFINITIVE_REFUSALS.len());
        assert_eq!(DEFINITIVE_REFUSALS.len(), 11);
    }

    #[test]
    fn a_refused_model_pick_is_the_command_reply() {
        let refusal = model_refusal("Unknown provider 'nosuchprov'.");
        let reply =
            refusal_as_command_reply("model", "nosuch-model --provider nosuchprov", &refusal);
        let expected = "Model not switched: Unknown provider 'nosuchprov'. \
                        Run /model to see the current model.";
        assert_eq!(reply_text(reply), Some(expected.to_owned()));
        // A refusal the owner may answer differently next time stays the prompt's own error.
        let other = MutationRefusal::new("provider_unavailable");
        assert_eq!(refusal_as_command_reply("model", "x", &other), None);
    }

    #[test]
    fn a_refusal_without_a_reason_names_the_default_one() {
        let refusal = MutationRefusal::new(MODEL_RESOLUTION_FAILED);
        let reply = refusal_as_command_reply("model", "plain-model", &refusal);
        let expected = "Model not switched: that model or provider was not found. \
                        Run /model to see the current model.";
        assert_eq!(reply_text(reply), Some(expected.to_owned()));
    }

    #[test]
    fn any_other_refusal_reads_as_the_command_refused() {
        let refusal = MutationRefusal::new("invalid_params")
            .with_field("toolsets")
            .with_detail("unknown or invalid toolset name: 'mcp-codegraph'");
        assert_eq!(
            refusal.refusal_text(),
            "invalid_params (toolsets: unknown or invalid toolset name: 'mcp-codegraph')"
        );
        let reply = refusal_as_command_reply("toolsets", "", &refusal);
        let expected = "/toolsets refused: invalid_params (toolsets: unknown or invalid toolset \
                        name: 'mcp-codegraph')";
        assert_eq!(reply_text(reply), Some(expected.to_owned()));
        // Every rejected field the contract names, when no single one is named.
        let fields = MutationRefusal::new("invalid_params").with_fields(&["model", "provider"]);
        assert_eq!(fields.refusal_text(), "invalid_params (model, provider)");
        assert_eq!(
            MutationRefusal::new("session_busy").refusal_text(),
            "session_busy"
        );
        let busy = MutationRefusal::new("session_busy").with_detail("a turn is running");
        assert_eq!(
            busy.refusal_text(),
            "session_busy (unnamed field: a turn is running)"
        );
    }

    #[test]
    fn a_launch_key_refusal_names_the_way_out() {
        let refusal = MutationRefusal::new(LAUNCH_CREDENTIALS_UNAVAILABLE)
            .with_field("api_key")
            .with_detail("rotated");
        let text = refusal.refusal_text();
        assert!(text.starts_with(LAUNCH_CREDENTIALS_HEAD));
        assert!(text.contains("(api_key: rotated), so nothing can run in it"));
        assert!(text.ends_with("Details: launch_credentials_unavailable (api_key: rotated)"));
        let bare = MutationRefusal::new(LAUNCH_CREDENTIALS_UNAVAILABLE).refusal_text();
        assert_eq!(
            bare,
            format!("{LAUNCH_CREDENTIALS_HEAD}{LAUNCH_CREDENTIALS_TAIL}")
        );
    }

    #[test]
    fn a_refused_model_never_prints_a_key() {
        let detail = format!(
            "Unknown provider '{KEY}'. No model detected on x (http://bob:hunter2pass@host/v1)."
        );
        let text = refused_text("model", "x", &model_refusal(&detail));
        assert!(!text.contains(KEY));
        assert!(!text.contains("hunter2pass"));
        assert_eq!(
            text,
            "Model not switched: Unknown provider '[REDACTED]'. No model detected on x \
             (http://[REDACTED]@host/v1). Run /model to see the current model."
        );
    }

    #[test]
    fn a_rewritten_model_name_leaks_nothing() {
        // The switch lowercases the typed name into a form the scrub does not know as a key, so
        // the reason that would quote it is left out.
        let typed = concat!("AIzaSy", "DummyFakeKey1234567890abcdefGHIJ12345");
        let detail = format!("Model `{}` was not found.", typed.to_lowercase());
        let text = refused_text("model", typed, &model_refusal(&detail));
        let expected = "Model not switched: that model or provider was not found. \
                        Run /model to see the current model.";
        assert_eq!(text, expected);
        assert!(!text.contains(&typed.to_lowercase()));
    }

    #[test]
    fn a_key_held_only_by_the_detail_is_masked() {
        let detail = format!("Unknown provider '{KEY}'.");
        let text = refused_text("model", "plain-model", &model_refusal(&detail));
        assert_eq!(
            text,
            "Model not switched: Unknown provider '[REDACTED]'. Run /model to see the current model."
        );
    }

    #[test]
    fn a_failed_turn_error_names_the_turns_failure() {
        let terminal = json(
            r#"{"outcome": "failed", "text": "You've hit your daily limit", "error_surface": {"layer": "billing", "code": "usage_window", "retryable": true, "resets_at": 1765400000.0}}"#,
        );
        let failure = turn_failed(&terminal);
        let expected = r#"{"details":"admitted_turn_failed","error_surface":{"code":"usage_window","layer":"billing","resets_at":1765400000.0,"retryable":true}}"#;
        assert_eq!(failure.to_json_text(), expected);
        assert_eq!(failure.error_surface(), terminal.get("error_surface"));
    }

    #[test]
    fn a_failed_turn_without_a_surface_keeps_the_details_clients_match() {
        assert_eq!(
            turn_failed(&json(r#"{"outcome": "failed"}"#)).to_json_text(),
            r#"{"details":"admitted_turn_failed"}"#
        );
        // A surface that is not an object carries no layer or code to read.
        let terminal = json(r#"{"outcome": "failed", "error_surface": "billing"}"#);
        assert_eq!(turn_failed(&terminal).error_surface(), None);
        assert_eq!(
            turn_failed(&json("null")).to_json_text(),
            r#"{"details":"admitted_turn_failed"}"#
        );
    }

    #[test]
    fn failed_turn_details_never_print_a_key() {
        let surface = format!(
            r#"{{"layer": "auth", "code": "invalid_provider", "resets_at": 1.5, "provider": "{KEY}", "message": "{KEY} rejected at http://bob:hunter2pass@host/v1", "nested": ["{KEY}"]}}"#
        );
        let terminal = json(&format!(
            r#"{{"outcome": "failed", "error_surface": {surface}}}"#
        ));
        let text = turn_failed(&terminal).to_json_text();
        assert!(!text.contains(KEY));
        assert!(!text.contains("hunter2pass"));
        assert!(text.contains(r#""code":"invalid_provider""#));
        assert!(text.contains(r#""resets_at":1.5"#));
        assert!(text.contains(r#""provider":"[REDACTED]""#));
        assert!(text.contains(r#""nested":["[REDACTED]"]"#));
    }

    #[test]
    fn debug_and_display_output_never_print_a_key() {
        let refusal = model_refusal(&format!(
            "Unknown provider '{KEY}' at http://bob:hunter2pass@host/v1"
        ));
        let outputs = [
            format!("{refusal:?}"),
            format!("{refusal}"),
            format!("{:?}", refusal_as_command_reply("model", "x", &refusal)),
        ];
        for output in outputs {
            assert!(!output.contains(KEY));
            assert!(!output.contains("hunter2pass"));
        }
        let terminal = json(&format!(
            r#"{{"error_surface": {{"message": "rejected {KEY}"}}}}"#
        ));
        assert!(!format!("{:?}", turn_failed(&terminal)).contains(KEY));
    }

    // The forced secret scrub the two surfaces rely on: the shared redactor's own pass.

    #[test]
    fn the_compiled_patterns_exist() {
        assert!(SPENT_MINUTE_WINDOW.is_some());
        assert!(TRAILING_COMMA.is_some());
    }

    #[test]
    fn the_shared_redactor_masks_every_key_shape() {
        // Synthetic secrets, each assembled so this source never holds a whole one.
        let keys = [
            KEY,
            concat!("AIza", "SyA", "1234567890", "abcdefghijklmnopqrstu"),
            concat!("ghp_", "0123456789", "abcdefghij"),
            concat!("AKIA", "IOSFODNN7", "EXAMPLE"),
            concat!("xoxb-", "123456789012-", "1234567890123"),
            concat!("glpat-", "abcdefghij", "1234567890"),
            concat!("gsk_", "abcdefghij", "123456789012345"),
            concat!("123456789", ":AA", "BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB"),
            concat!("whsec_", "synthetic", "+Value/123=_-456789"),
            concat!("sbp_", "0123456789", "abcdefABCDEF"),
            concat!("sk-lf-", "synthetic", "_value_2"),
            concat!(
                "eyJhbGciOiJIUzI1NiJ9.",
                "eyJzdWIiOiJ0ZXN0In0.",
                "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
            ),
        ];
        for key in keys {
            assert_eq!(mask_secrets(key), REDACTED, "{key}");
            // Quoted the way a provider error quotes it, the whole key still goes.
            let quoted = format!("provider rejected key '{key}' for model x");
            assert_eq!(
                mask_secrets(&quoted),
                "provider rejected key '[REDACTED]' for model x",
                "{key}"
            );
        }
    }

    #[test]
    fn the_forced_scrub_leaves_ordinary_words_and_glued_identifiers() {
        let text = "Unknown provider 'nosuchprov'. Model `gpt-5.5` was not found; \
                    task-123456789012345 and scikit-learn stay whole.";
        assert_eq!(mask_secrets(text), text);
    }

    #[test]
    fn the_shared_redactor_masks_authorization_headers_and_armor_blocks() {
        let signed = concat!(
            "eyJhbGciOiJIUzI1NiJ9.",
            "eyJzdWIiOiJ0ZXN0In0.",
            "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        );
        assert_eq!(
            mask_secrets(&format!("Authorization: Bearer {signed}")),
            "Authorization: Bearer [REDACTED]"
        );
        let basic = concat!("Authorization: Basic dXNlcjp", "wYXNz");
        assert_eq!(mask_secrets(basic), "Authorization: Basic [REDACTED]");
        let block = concat!(
            "-----BEGIN ",
            "RSA PRIVATE KEY-----\nQUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo=\n-----END ",
            "RSA PRIVATE KEY-----"
        );
        assert_eq!(
            mask_secrets(&format!("key file:\n{block}")),
            "key file:\n[REDACTED]"
        );
        // A block cut off before its armor ends goes the same way.
        let unclosed = concat!("-----BEGIN ", "PRIVATE KEY-----\nAAAA");
        assert_eq!(
            mask_secrets(&format!("saw {unclosed} once")),
            "saw [REDACTED] once"
        );
    }

    #[test]
    fn the_shared_redactor_masks_url_credentials_and_query_secrets() {
        assert_eq!(
            mask_secrets("http://bob:hunter2pass@host/v1"),
            "http://[REDACTED]@host/v1"
        );
        let secret = "c".repeat(12);
        assert_eq!(
            mask_secrets(&format!(
                "https://host/v1?token={secret}&public=yes&api-key={secret}"
            )),
            "https://host/v1?token=[REDACTED]&public=yes&api-key=[REDACTED]"
        );
        // The same credential-named assignment outside a URL.
        assert_eq!(
            mask_secrets(&format!("api_key={secret}")),
            "api_key=[REDACTED]"
        );
        // An assignment that names nothing sensitive is left as it is.
        assert_eq!(
            mask_secrets(&format!("model={secret}")),
            format!("model={secret}")
        );
    }

    #[test]
    fn the_forced_scrub_is_idempotent() {
        let text = format!(
            "key {KEY} for http://bob:hunter2pass@host/v1?token=abcdefgh and bearer \
             abcdefghijklmnopqrstuvwx"
        );
        let once = mask_secrets(&text);
        assert_eq!(
            once,
            "key [REDACTED] for http://[REDACTED]@host/v1?token=[REDACTED] and bearer \
             [REDACTED]"
        );
        assert_eq!(mask_secrets(&once), once);
    }

    // Group 2: a 429 naming a spent TPM/RPM window is a throttle, not a billing wall.

    fn classify_body(body_text: &str) -> RateLimitVerdict {
        let body = json(body_text);
        let error = format!("Error code: 429 - {body_text}");
        RateLimitVerdict::classify(&error, Some(&body))
    }

    #[test]
    fn only_a_spent_minute_window_is_named() {
        let spent = [
            "tpm exhausted (type=quota_exceeded_error)",
            "429 tpm exhausted",
            "RPM quota exceeded for this key",
            "requests exceed the rpm",
            "tpm limit reached",
            "exceeding your tpm",
            "The TPM has been exceeded",
        ];
        for text in spent {
            assert!(names_spent_minute_window(text), "{text}");
        }
        // A spent plan that merely quotes its per-minute allowance is not a spent window.
        let quoted = [
            "the plan TPM is 1000",
            "Plan limits: 20 RPM",
            "tpm",
            "rpm window",
            "exceeded your current quota",
            "requests exceeded",
            "",
        ];
        for text in quoted {
            assert!(!names_spent_minute_window(text), "{text}");
        }
    }

    #[test]
    fn a_spent_minute_window_waits_and_a_spent_plan_stops() {
        let cases: [(&str, bool); 5] = [
            (
                r#"{"error": {"message": "429 tpm exhausted\ntpm exhausted (type=quota_exceeded_error param=8)", "type": "quota_exceeded_error", "param": 8}}"#,
                true,
            ),
            (
                r#"{"error": {"message": "rpm quota exceeded for this key", "type": "quota_exceeded"}}"#,
                true,
            ),
            (
                r#"{"error": {"message": "Your plan quota is exhausted; the plan TPM is 1000", "type": "quota_exceeded_error"}}"#,
                false,
            ),
            (
                r#"{"error": {"message": "Insufficient credits. Plan limits: 20 RPM", "type": "quota_exceeded"}}"#,
                false,
            ),
            (
                r#"{"error": {"message": "tpm exhausted", "code": "insufficient_quota"}}"#,
                false,
            ),
        ];
        for (body_text, waits) in cases {
            let verdict = classify_body(body_text);
            let expected = if waits {
                (ThrottleReason::RateLimit, true)
            } else {
                (ThrottleReason::Billing, false)
            };
            let classified = (verdict.reason(), verdict.retryable());
            assert_eq!(classified, expected, "{body_text}");
            // Background calls read a spent minute window as a rate limit, never as a spent account.
            let bench = (verdict.same_key_retry(), verdict.benches_provider());
            assert_eq!(bench, (waits, !waits), "{body_text}");
            if waits {
                // The key pool sizes its bench from the same wording: seconds, not the hour of a plan.
                let error = format!("Error code: 429 - {body_text}");
                assert!(!names_quota_exhaustion(&error));
            }
        }
    }

    #[test]
    fn a_structured_billing_code_decides_before_the_wording() {
        let verdict = classify_body(
            r#"{"error": {"message": "Rate limit exceeded", "type": "insufficient_quota"}}"#,
        );
        assert_eq!(verdict.reason(), ThrottleReason::Billing);
        let hints = (
            verdict.retryable(),
            verdict.should_rotate_credential(),
            verdict.benches_provider(),
        );
        assert_eq!(hints, (false, true, true));
    }

    #[test]
    fn the_verdict_follows_overload_then_wall_then_reset_signal() {
        // Z.AI/Zhipu reuse 429 for server-wide overload: the key is healthy, so nothing rotates.
        let busy =
            RateLimitVerdict::classify("429: The server is overloaded; quota exceeded", None);
        let hints = (
            busy.reason(),
            busy.retryable(),
            busy.should_rotate_credential(),
        );
        assert_eq!(hints, (ThrottleReason::Overloaded, true, false));
        // An explicit rate-limit phrase beats quota wording beside it.
        let explicit = RateLimitVerdict::classify("429: Rate limit exceeded for your quota", None);
        assert_eq!(explicit.reason(), ThrottleReason::RateLimit);
        // A named weekly window with no reset signal is a wall.
        let weekly = RateLimitVerdict::classify("429: weekly usage limit reached", None);
        assert_eq!(weekly.reason(), ThrottleReason::Billing);
        // A reset field in the body marks the window transient.
        let body = json(r#"{"error": {"message": "quota exceeded", "resets_in_seconds": 20}}"#);
        let transient = RateLimitVerdict::classify("429: quota exceeded", Some(&body));
        let classified = (transient.reason(), transient.retryable());
        assert_eq!(classified, (ThrottleReason::RateLimit, true));
        // So does a reset signal in the text.
        let prose =
            RateLimitVerdict::classify("429: usage limit reached, please try again in 12s", None);
        assert_eq!(prose.reason(), ThrottleReason::RateLimit);
    }

    #[test]
    fn a_throttle_never_benches_the_provider_but_a_wall_does() {
        let throttle =
            RateLimitVerdict::classify("429 tpm exhausted (type=quota_exceeded_error)", None);
        let hints = (
            throttle.same_key_retry(),
            throttle.benches_provider(),
            throttle.retryable(),
        );
        assert_eq!(hints, (true, false, true));
        // The same status from a spent plan benches the provider and ends the turn.
        let wall = RateLimitVerdict::classify("429 insufficient_quota", None);
        let hints = (
            wall.same_key_retry(),
            wall.benches_provider(),
            wall.retryable(),
        );
        assert_eq!(hints, (false, true, false));
        let busy = RateLimitVerdict::classify("429 overloaded", None);
        assert_eq!(
            (busy.benches_provider(), busy.same_key_retry()),
            (false, false)
        );
    }

    #[test]
    fn quota_exhaustion_names_a_spent_allowance_and_no_throttle() {
        assert!(names_quota_exhaustion("You've exceeded your current quota"));
        assert!(names_quota_exhaustion("usage_limit_reached"));
        assert!(names_quota_exhaustion("Your credit balance is too low"));
        assert!(!names_quota_exhaustion("429 tpm exhausted"));
        assert!(!names_quota_exhaustion("The server is overloaded"));
        assert!(!names_quota_exhaustion("Rate limit exceeded"));
        assert!(!names_quota_exhaustion(""));
    }

    #[test]
    fn the_structured_code_reads_code_type_status_and_top_level_keys() {
        assert_eq!(
            error_code(Some(&json(
                r#"{"error": {"type": "quota_exceeded_error"}}"#
            ))),
            "quota_exceeded_error"
        );
        assert_eq!(
            error_code(Some(&json(r#"{"error": {"code": "insufficient_quota"}}"#))),
            "insufficient_quota"
        );
        assert_eq!(
            error_code(Some(&json(r#"{"code": "insufficient_quota"}"#))),
            "insufficient_quota"
        );
        assert_eq!(
            error_code(Some(&json(
                r#"{"error": {"code": 429, "status": "UNAVAILABLE"}}"#
            ))),
            "UNAVAILABLE"
        );
        assert_eq!(error_code(Some(&json(r#"{"error": {"code": "400"}}"#))), "");
        assert_eq!(error_code(Some(&json(r#"{"error": {"code": 429}}"#))), "");
        assert_eq!(error_code(None), "");
    }

    #[test]
    fn the_body_message_is_read_beside_the_error_text_once() {
        let body = json(r#"{"error": {"message": "TPM exhausted"}}"#);
        let combined = combined_error_text("Error code: 429", Some(&body));
        assert_eq!(combined, "error code: 429 tpm exhausted");
        let carried = combined_error_text("Error code: 429 - tpm exhausted", Some(&body));
        assert_eq!(carried, "error code: 429 - tpm exhausted");
        assert_eq!(
            combined_error_text("Error code: 429", None),
            "error code: 429"
        );
    }

    // Group 3: a codex app-server that exited between turns is replaced.

    #[derive(Default)]
    struct ClientLog {
        spawned: Cell<usize>,
        closed: Cell<usize>,
        requests: RefCell<Vec<(String, JsonValue)>>,
        alive: RefCell<Vec<Rc<Cell<bool>>>>,
    }

    struct FakeClient {
        log: Rc<ClientLog>,
        alive: Rc<Cell<bool>>,
        stderr: Vec<String>,
        resume_fails: bool,
    }

    impl CodexAppServerClient for FakeClient {
        fn is_alive(&self) -> bool {
            self.alive.get()
        }

        fn stderr_tail(&self, lines: usize) -> Vec<String> {
            let keep = self.stderr.len().saturating_sub(lines);
            self.stderr[keep..].to_vec()
        }

        fn request(
            &mut self,
            method: &str,
            params: &JsonValue,
        ) -> Result<JsonValue, AppServerError> {
            self.log
                .requests
                .borrow_mut()
                .push((method.to_owned(), params.clone()));
            if method == "thread/resume" && self.resume_fails {
                return Err(AppServerError::new(-32602, "unknown thread"));
            }
            let id = params
                .get("threadId")
                .and_then(JsonValue::as_str)
                .unwrap_or("fresh");
            Ok(json(&format!(r#"{{"thread": {{"id": "{id}"}}}}"#)))
        }

        fn close(&mut self) {
            self.log.closed.set(self.log.closed.get() + 1);
            self.alive.set(false);
        }
    }

    fn factory(log: &Rc<ClientLog>, stderr: &[&str], resume_fails: bool) -> CodexClientFactory {
        let log = Rc::clone(log);
        let stderr: Vec<String> = stderr.iter().map(|line| (*line).to_owned()).collect();
        Box::new(move || {
            log.spawned.set(log.spawned.get() + 1);
            let alive = Rc::new(Cell::new(true));
            log.alive.borrow_mut().push(Rc::clone(&alive));
            let client: Box<dyn CodexAppServerClient> = Box::new(FakeClient {
                log: Rc::clone(&log),
                alive,
                stderr: stderr.clone(),
                resume_fails,
            });
            Ok(client)
        })
    }

    fn methods(log: &ClientLog) -> Vec<String> {
        log.requests
            .borrow()
            .iter()
            .map(|(method, _)| method.clone())
            .collect()
    }

    fn params(log: &ClientLog, method: &str) -> Vec<JsonValue> {
        log.requests
            .borrow()
            .iter()
            .filter(|(name, _)| name == method)
            .map(|(_, params)| params.clone())
            .collect()
    }

    #[derive(Default)]
    struct RecordingHost {
        forgotten: usize,
        notices: Vec<String>,
    }

    impl CodexThreadHost for RecordingHost {
        fn forget_codex_thread_id(&mut self) {
            self.forgotten += 1;
        }

        fn emit_diagnostic_status(&mut self, text: &str) {
            self.notices.push(text.to_owned());
        }
    }

    fn history() -> Vec<JsonValue> {
        vec![
            json(r#"{"role": "system", "content": "SOUL: you are Hermes"}"#),
            json(r#"{"role": "user", "content": "my dog is called Shadow"}"#),
            json(
                r#"{"role": "assistant", "content": "Noted: Shadow.", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "memory", "arguments": "{}"}}]}"#,
            ),
            json(r#"{"role": "tool", "tool_call_id": "t1", "content": "saved"}"#),
            json(r#"{"role": "user", "content": "what is my dog called?"}"#),
        ]
    }

    #[test]
    fn an_exited_app_server_is_replaced_and_the_same_thread_resumed() {
        let log = Rc::new(ClientLog::default());
        let mut session = CodexAppServerSession::new("/", factory(&log, &["idle exit"], false));
        assert_eq!(session.ensure_started(), Ok("fresh".to_owned()));
        assert_eq!(methods(&log), ["thread/start"]);
        log.alive.borrow()[0].set(false);
        assert_eq!(session.ensure_started(), Ok("fresh".to_owned()));
        assert_eq!(log.spawned.get(), 2);
        assert_eq!(log.closed.get(), 1);
        assert_eq!(methods(&log), ["thread/start", "thread/resume"]);
        let resumes = params(&log, "thread/resume");
        assert_eq!(resumes.len(), 1);
        let resume = &resumes[0];
        assert_eq!(
            resume.get("threadId").and_then(JsonValue::as_str),
            Some("fresh")
        );
        assert_eq!(session.thread_id(), Some("fresh"));
        // A live client is reused as before: no respawn, no extra request.
        assert_eq!(session.ensure_started(), Ok("fresh".to_owned()));
        assert_eq!(log.spawned.get(), 2);
        assert_eq!(methods(&log), ["thread/start", "thread/resume"]);
    }

    #[test]
    fn an_exited_app_server_is_replaced_whatever_it_logged() {
        let log = Rc::new(ClientLog::default());
        let noise = ["MCP server: unauthenticated", "refresh token updated"];
        let mut session = CodexAppServerSession::new("/", factory(&log, &noise, false));
        assert_eq!(session.ensure_started(), Ok("fresh".to_owned()));
        log.alive.borrow()[0].set(false);
        assert_eq!(session.ensure_started(), Ok("fresh".to_owned()));
        assert_eq!(log.spawned.get(), 2);
        assert_eq!(methods(&log), ["thread/start", "thread/resume"]);
    }

    #[test]
    fn a_thread_that_cannot_be_resumed_starts_fresh_on_the_same_client() {
        let log = Rc::new(ClientLog::default());
        let session = CodexAppServerSession::new("/", factory(&log, &[], true))
            .with_resume_thread_id("stored-12345678");
        let mut session = session;
        let error = session
            .ensure_started()
            .expect_err("the stored thread is refused");
        let expected = EnsureStartedError::ThreadResume {
            thread_id: "stored-12345678".to_owned(),
            source: AppServerError::new(-32602, "unknown thread"),
        };
        assert_eq!(error, expected);
        assert_eq!(
            error.to_string(),
            "codex thread stored-1 could not be resumed: unknown thread"
        );
        assert_eq!(session.ensure_started(), Ok("fresh".to_owned()));
        assert_eq!(log.spawned.get(), 1);
        assert_eq!(methods(&log), ["thread/resume", "thread/start"]);
    }

    #[test]
    fn a_thread_that_cannot_be_resumed_restarts_with_the_latest_turns() {
        let history = history();
        let log = Rc::new(ClientLog::default());
        let session = CodexAppServerSession::new("/tmp", factory(&log, &[], true))
            .with_developer_instructions("SOUL: you are Hermes")
            .with_history_seed(&render_history_seed(&history[..2]));
        let mut session = session;
        let mut host = RecordingHost::default();
        let first = start_codex_thread(&mut session, &mut host, Some(&history[..2]));
        assert_eq!(first, Ok("fresh".to_owned()));
        // The session outlives its turns; codex then exits while idle and cannot resume the
        // thread either.
        log.alive.borrow()[0].set(false);
        let second = start_codex_thread(&mut session, &mut host, Some(&history));
        assert_eq!(second, Ok("fresh".to_owned()));
        assert_eq!(host.forgotten, 1);
        assert_eq!(host.notices, [CODEX_THREAD_RESUME_NOTICE]);
        let starts = params(&log, "thread/start");
        let instructions = starts
            .last()
            .and_then(|params| params.get("developerInstructions"))
            .and_then(JsonValue::as_str)
            .unwrap_or_default();
        assert!(instructions.starts_with("SOUL: you are Hermes"));
        assert!(instructions.contains("my dog is called Shadow"));
        assert!(instructions.contains("Noted: Shadow."));
        assert!(!instructions.contains("what is my dog called?"));
    }

    #[test]
    fn a_fresh_thread_is_seeded_and_a_resumed_one_is_not() {
        let history = history();
        let log = Rc::new(ClientLog::default());
        let session = CodexAppServerSession::new("/tmp", factory(&log, &[], false))
            .with_developer_instructions("SOUL: you are Hermes")
            .with_model(" gpt-5.5 ")
            .with_history_seed(&render_history_seed(&history));
        let mut session = session;
        assert_eq!(session.ensure_started(), Ok("fresh".to_owned()));
        let starts = params(&log, "thread/start");
        let start = &starts[0];
        let instructions = start
            .get("developerInstructions")
            .and_then(JsonValue::as_str)
            .unwrap_or_default();
        let head = "SOUL: you are Hermes\n\nPrior conversation from this Hermes session";
        assert!(instructions.starts_with(head));
        assert_eq!(instructions.matches("SOUL: you are Hermes").count(), 1);
        assert!(instructions.contains("[USER]\nmy dog is called Shadow"));
        assert!(instructions.contains("[ASSISTANT]\nNoted: Shadow."));
        assert!(instructions.contains("[ASSISTANT called tools: memory]"));
        assert!(instructions.contains("[TOOL RESULT]\nsaved"));
        assert!(!instructions.contains("what is my dog called?"));
        assert_eq!(
            start.get("model").and_then(JsonValue::as_str),
            Some("gpt-5.5")
        );
        assert_eq!(
            start.get("personality").and_then(JsonValue::as_str),
            Some("none")
        );
        // A resumed thread already holds the conversation: it gets the prompt, never the seed.
        let resumed_log = Rc::new(ClientLog::default());
        let session = CodexAppServerSession::new("/tmp", factory(&resumed_log, &[], false))
            .with_developer_instructions("SOUL: you are Hermes")
            .with_history_seed(&render_history_seed(&history))
            .with_resume_thread_id("stored");
        let mut session = session;
        assert_eq!(session.ensure_started(), Ok("stored".to_owned()));
        let resumes = params(&resumed_log, "thread/resume");
        let resume = &resumes[0];
        let instructions = resume
            .get("developerInstructions")
            .and_then(JsonValue::as_str)
            .unwrap_or_default();
        assert_eq!(instructions, "SOUL: you are Hermes");
    }

    #[test]
    fn a_startup_failure_names_the_login_or_quotes_a_scrubbed_stderr_tail() {
        let error = AppServerError::new(-32000, "timed out waiting for codex");
        let log = Rc::new(ClientLog::default());
        let rejected = format!("key {KEY} rejected");
        let stderr = ["idle exit", rejected.as_str()];
        let mut session = CodexAppServerSession::new("/", factory(&log, &stderr, false));
        assert_eq!(session.ensure_started(), Ok("fresh".to_owned()));
        let text = startup_failure_text(&session, &error);
        let expected = format!(
            "codex app-server startup failed: {error}\ncodex stderr (last 2 lines):\n\
             idle exit\nkey [REDACTED] rejected"
        );
        assert_eq!(text, expected);
        assert!(!text.contains(KEY));
        // A proven broken login names the way out instead of the failure.
        let oauth_log = Rc::new(ClientLog::default());
        let mut session =
            CodexAppServerSession::new("/", factory(&oauth_log, &["refresh token expired"], false));
        assert_eq!(session.ensure_started(), Ok("fresh".to_owned()));
        assert_eq!(startup_failure_text(&session, &error), OAUTH_REAUTH_HINT);
    }

    #[test]
    fn only_a_proven_broken_login_names_the_reauth_hint() {
        let hint = Some(OAUTH_REAUTH_HINT);
        assert_eq!(
            classify_oauth_failure("401 Unauthorized", "idle exit"),
            hint
        );
        assert_eq!(
            classify_oauth_failure("", "invalid_grant while refreshing"),
            hint
        );
        assert_eq!(classify_oauth_failure("oauth state expired", ""), hint);
        assert_eq!(classify_oauth_failure("rpc timed out", "idle exit"), None);
        // Generic auth words in stderr are noise, not proof.
        assert_eq!(
            classify_oauth_failure("rpc timed out", "MCP server: 401 unauthorized"),
            None
        );
        assert!(OAUTH_REAUTH_HINT.contains("Run `codex login`"));
    }

    #[test]
    fn the_history_seed_keeps_the_latest_turns_within_the_cap() {
        let long = "x".repeat(100_000);
        let history = [
            json(r#"{"role": "user", "content": "first"}"#),
            json(&format!(r#"{{"role": "assistant", "content": "{long}"}}"#)),
            json(r#"{"role": "user", "content": "the turn being submitted"}"#),
        ];
        let seed = render_history_seed(&history);
        let body = seed.strip_prefix(HISTORY_SEED_HEADER).unwrap_or_default();
        assert_eq!(&body[..2], "\n\n");
        let body = &body[2..];
        assert!(body.starts_with(EARLIER_TURNS_OMITTED));
        let kept = MAX_HISTORY_SEED_CHARS + EARLIER_TURNS_OMITTED.chars().count() + 2;
        assert_eq!(body.chars().count(), kept);
        assert!(body.ends_with('x'));
        assert!(!body.contains("first"));
        assert!(!seed.contains("the turn being submitted"));
    }

    #[test]
    fn the_history_seed_cuts_a_long_tool_result_and_joins_text_parts() {
        let long = "y".repeat(TOOL_RESULT_PREVIEW_CHARS + 50);
        let history = [json(&format!(r#"{{"role": "tool", "content": "{long}"}}"#))];
        let seed = render_history_seed(&history);
        let preview = format!(
            "[TOOL RESULT]\n{}{TOOL_RESULT_ELIDED}",
            "y".repeat(TOOL_RESULT_PREVIEW_CHARS)
        );
        assert!(seed.ends_with(preview.as_str()));
        let parts = [
            json(
                r#"{"role": "user", "content": [{"type": "text", "text": "line one"}, {"type": "image_url"}, "line two"]}"#,
            ),
            json(r#"{"role": "user", "content": "current turn"}"#),
        ];
        let expected = format!("{HISTORY_SEED_HEADER}\n\n[USER]\nline one\nline two");
        assert_eq!(render_history_seed(&parts), expected);
        assert_eq!(render_history_seed(&parts[..1]), "");
        assert_eq!(render_history_seed(&[]), "");
        assert_eq!(
            render_history_seed(&[json(r#"{"role": "system", "content": "SOUL"}"#)]),
            ""
        );
    }

    // Group 4: canonical tool-call arguments and lone-surrogate repair.

    fn quote_json(text: &str) -> String {
        text.replace('\\', "\\\\").replace('"', "\\\"")
    }

    fn tool_call_message(arguments: &str) -> JsonValue {
        json(&format!(
            r#"{{"role": "assistant", "content": "", "tool_calls": [{{"id": "c1", "type": "function", "function": {{"name": "write_file", "arguments": "{arguments}"}}}}]}}"#
        ))
    }

    fn arguments_of(messages: &[JsonValue], index: usize) -> &str {
        messages
            .first()
            .and_then(|message| message.get("tool_calls"))
            .and_then(JsonValue::as_array)
            .and_then(|calls| calls.get(index))
            .and_then(|call| call.get("function"))
            .and_then(|function| function.get("arguments"))
            .and_then(JsonValue::as_str)
            .unwrap_or_default()
    }

    #[test]
    fn the_canonical_form_is_sorted_compact_and_keeps_non_ascii_literal() {
        let raw = format!(r#"{{"path": "notes.md", "content": "{NON_ASCII_INPUT}"}}"#);
        let canonical = canonicalize_tool_call_arguments(&raw).unwrap_or_default();
        assert_eq!(
            canonical,
            format!(r#"{{"content":"{NON_ASCII}","path":"notes.md"}}"#)
        );
        assert!(!canonical.contains("\\u"));
        assert_eq!(json(&canonical), json(&raw));
    }

    #[test]
    fn canonicalization_is_idempotent_and_numbers_keep_their_kind() {
        let raw = " {\"x\" : [1, 1.0, 1e2, -0, \"\\u00e9\"]} ";
        let once = canonicalize_tool_call_arguments(raw).unwrap_or_default();
        assert_eq!(once, format!(r#"{{"x":[1,1.0,100.0,0,"{}"]}}"#, "\u{e9}"));
        assert_eq!(canonicalize_tool_call_arguments(&once), Ok(once.clone()));
        let repeated = canonicalize_tool_call_arguments(r#"{"a":1,"b":2,"a":3}"#);
        assert_eq!(repeated, Ok(r#"{"a":3,"b":2}"#.to_owned()));
    }

    #[test]
    fn integers_keep_every_digit_whatever_their_size() {
        for (raw, expected) in [
            (
                r#"{"n":18446744073709551617}"#,
                r#"{"n":18446744073709551617}"#,
            ),
            (
                r#"{"n":-18446744073709551617}"#,
                r#"{"n":-18446744073709551617}"#,
            ),
            (
                r#"{"n":9223372036854775807}"#,
                r#"{"n":9223372036854775807}"#,
            ),
            (
                r#"{"n":-9223372036854775808}"#,
                r#"{"n":-9223372036854775808}"#,
            ),
            (
                r#"{"n":18446744073709551615}"#,
                r#"{"n":18446744073709551615}"#,
            ),
        ] {
            assert_eq!(
                canonicalize_tool_call_arguments(raw),
                Ok(expected.to_owned()),
                "{raw}"
            );
            assert_eq!(json(raw).to_json_text(), expected, "{raw}");
            assert_eq!(send_path_arguments(raw), expected, "{raw}");
        }
        // Neighbours beyond 64 bits stay two values; a float could not tell them apart.
        assert_ne!(json("18446744073709551616"), json("18446744073709551617"));
        // The one integer the reader writes otherwise than it read it, as Python's reader does.
        assert_eq!(
            canonicalize_tool_call_arguments(r#"{"n":-0}"#),
            Ok(r#"{"n":0}"#.to_owned())
        );
        // An integer built in code that is not one never reaches the wire as itself.
        let built = JsonValue::Number(JsonNumber::Int("not a number".to_owned()));
        assert_eq!(built.to_json_text(), "null");
    }

    #[test]
    fn the_repair_bounds_its_input_and_its_nesting_before_any_pass() {
        // Past the input bound nothing is scanned: the text is replaced outright.
        let oversized = "{".repeat(MAX_REPAIR_ARGUMENT_BYTES + 1);
        assert_eq!(repair_tool_call_arguments(&oversized), "{}");
        // A valid text the length of the bound itself is still read whole.
        let padding = "x".repeat(MAX_REPAIR_ARGUMENT_BYTES - 8);
        let at_bound = format!(r#"{{"a":"{padding}"}}"#);
        assert_eq!(at_bound.len(), MAX_REPAIR_ARGUMENT_BYTES);
        assert_eq!(repair_tool_call_arguments(&at_bound), at_bound);
        // Open delimiters nested past the depth the reader accepts can never become readable,
        // closed or truncated.
        let depth = MAX_JSON_DEPTH + 2;
        let closed = format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
        assert_eq!(repair_tool_call_arguments(&closed), "{}");
        let truncated = format!("{}0{}", "[".repeat(depth), "]".repeat(3));
        assert_eq!(repair_tool_call_arguments(&truncated), "{}");
    }

    #[test]
    fn a_closer_without_an_opener_costs_constant_time() {
        // Two thousand closers, none with an opener to close. Asking the opener stack about each
        // one made this input quadratic, so the repair has to stay a linear pass.
        let started = std::time::Instant::now();
        let raw = format!("{}{}", "{".repeat(2_000), "]".repeat(2_000));
        assert_eq!(send_path_arguments(&raw), "{}");
        // The same shape fifty times wider: linear work grows by that factor, quadratic work by
        // its square, which no machine finishes inside the budget.
        let wide = format!("{}{}", "{".repeat(100_000), "]".repeat(100_000));
        assert_eq!(send_path_arguments(&wide), "{}");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "the repair grew with the square of its input"
        );
    }

    #[test]
    fn malformed_text_is_an_error_not_a_guess() {
        let malformed = [
            "",
            "{",
            "{\"text\": \"hi\",}",
            "{} {}",
            "NaN",
            "01",
            "\"unterminated",
            "\"\\x41\"",
            "[1,]",
            "tru",
        ];
        for raw in malformed {
            let read = canonicalize_tool_call_arguments(raw);
            assert_eq!(read, Err(JsonReadError::Malformed), "{raw}");
        }
        assert_eq!(
            JsonReadError::Malformed.to_string(),
            "the text is not strict JSON"
        );
        assert_eq!(
            JsonReadError::TooDeep.to_string(),
            "the JSON nests deeper than the reader accepts"
        );
    }

    #[test]
    fn nesting_beyond_the_cap_is_an_error_not_a_crash() {
        let depth = MAX_JSON_DEPTH + 2;
        let too_deep = format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
        assert_eq!(
            canonicalize_tool_call_arguments(&too_deep),
            Err(JsonReadError::TooDeep)
        );
        let within = format!(
            "{}0{}",
            "[".repeat(MAX_JSON_DEPTH),
            "]".repeat(MAX_JSON_DEPTH)
        );
        assert_eq!(
            canonicalize_tool_call_arguments(&within),
            Ok(within.clone())
        );
    }

    #[test]
    fn an_escaped_lone_surrogate_never_reaches_the_wire() {
        let canonical = r#"{"text": "hi \ud83d there", "k\udc00": 1}"#;
        let repaired = r#"{"text": "hi \ud83d there", "k\udc00": 1,}"#;
        let expected = format!(r#"{{"k{REPLACEMENT}":1,"text":"hi {REPLACEMENT} there"}}"#);
        for raw in [canonical, repaired] {
            let sent = send_path_arguments(raw);
            assert_eq!(sent, expected, "{raw}");
            assert!(!sent.contains("\\ud"));
            let text = format!("hi {REPLACEMENT} there");
            assert_eq!(
                json(&sent).get("text").and_then(JsonValue::as_str),
                Some(text.as_str())
            );
        }
        // A low half on its own is repaired the same way.
        let low = send_path_arguments(r#"{"text": "x\ude00y"}"#);
        assert_eq!(low, format!(r#"{{"text":"x{REPLACEMENT}y"}}"#));
    }

    #[test]
    fn a_valid_surrogate_pair_stays_the_character_it_writes() {
        let pair = canonicalize_tool_call_arguments(r#""\ud83d\ude00""#);
        assert_eq!(pair, Ok(format!("\"{EMOJI}\"")));
        // A high half followed by a high half and its low half: one repair, one character.
        let doubled = canonicalize_tool_call_arguments(r#""\ud83d\ud83d\ude00""#);
        assert_eq!(doubled, Ok(format!("\"{REPLACEMENT}{EMOJI}\"")));
        // A high half followed by an ordinary escape: repaired, then that escape is read on its own.
        let plain = canonicalize_tool_call_arguments(r#""\ud83d\u0041""#);
        assert_eq!(plain, Ok(format!("\"{REPLACEMENT}A\"")));
    }

    #[test]
    fn malformed_arguments_are_repaired_then_canonicalized() {
        let cases: [(&str, &str); 7] = [
            (r#"{"b": 1, "a": 2,}"#, r#"{"a":2,"b":1}"#),
            (
                r#"{"items": [{"n": 1}, {"n": 2}"#,
                r#"{"items":[{"n":1},{"n":2}]}"#,
            ),
            (
                r#"{"a": [{"b": 1}, {"c": 2}}"#,
                r#"{"a":[{"b":1},{"c":2}]}"#,
            ),
            ("None", "{}"),
            ("   ", "{}"),
            ("not json at all", "{}"),
            (r#"{"a": 1}}}"#, r#"{"a":1}"#),
        ];
        for (raw, repaired) in cases {
            assert_eq!(send_path_arguments(raw), repaired, "{raw}");
        }
        // A raw control character inside a string reaches the wire escaped.
        assert_eq!(
            send_path_arguments("{\"code\": \"a\tb\"}"),
            "{\"code\":\"a\\tb\"}"
        );
    }

    #[test]
    fn the_send_path_keeps_non_ascii_literal_and_never_rewrites_the_turn() {
        let raw = format!(r#"{{"path": "notes.md", "content": "{NON_ASCII_INPUT}"}}"#);
        let history = [tool_call_message(&quote_json(&raw))];
        let snapshot = history.clone();
        let sent = summary_request_messages(&history);
        let expected = format!(r#"{{"content":"{NON_ASCII}","path":"notes.md"}}"#);
        assert_eq!(arguments_of(&sent, 0), expected);
        assert!(!arguments_of(&sent, 0).contains("\\u"));
        assert_eq!(history, snapshot);
    }

    #[test]
    fn the_summary_request_repairs_an_escaped_lone_surrogate_too() {
        let raw = r#"{"k": "v\ud800"}"#;
        let history = [tool_call_message(&quote_json(raw))];
        let snapshot = history.clone();
        let sent = summary_request_messages(&history);
        assert_eq!(
            arguments_of(&sent, 0),
            format!(r#"{{"k":"v{REPLACEMENT}"}}"#)
        );
        assert_eq!(history, snapshot);
    }

    #[test]
    fn unrepairable_arguments_become_an_empty_object_on_the_wire_only() {
        let raw = r#"{"path": "a.txt", "content": "truncat"#;
        let history = [tool_call_message(&quote_json(raw))];
        let snapshot = history.clone();
        assert_eq!(arguments_of(&summary_request_messages(&history), 0), "{}");
        assert_eq!(history, snapshot);
    }

    #[test]
    fn messages_without_string_arguments_are_left_as_they_are() {
        let history = [
            json(r#"{"role": "user", "content": "hello"}"#),
            json(
                r#"{"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "noop", "arguments": null}}]}"#,
            ),
            json(r#"{"role": "assistant", "tool_calls": "not a list"}"#),
        ];
        let mut messages = clone_for_send(&history);
        canonicalize_api_tool_calls(&mut messages);
        assert_eq!(messages, history);
    }
}
