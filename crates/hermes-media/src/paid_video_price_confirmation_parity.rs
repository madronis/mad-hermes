#![forbid(unsafe_code)]
#![allow(clippy::similar_names)]

//! Paid-video price confirmation contracts.
//!
//! This module covers the complete flow from an exact price quote to an
//! approved or declined paid render:
//!
//! - [`UsdAmount`] parses non-negative decimal prices without floating-point
//!   arithmetic and rounds them the way the billing contract does.
//! - [`Quote`] formats exact, approximate, ceiling, and unknown prices, and
//!   decides whether consent is required.
//! - [`EstimateRequest`] and [`quote`] cover both pricing routes, including
//!   the gateway version that has no estimate route.
//! - [`card_text`] names the offer, length, resolution, remaining balance,
//!   and a separately priced upscale.
//! - [`SpendGate`] decides whether a person can answer now, while
//!   [`authorize`] enforces the answer and any Stop that landed during the
//!   lookup or the question.
//! - [`PricedJob`] carries only submitted prices into a successful result,
//!   removes a declined upscale price, and preserves its reason.
//! - [`ApprovalKind::Spend`] is a turn approval whose body is prose, so the
//!   synthetic command is never shown, the neutral expiry line is used, and
//!   the answered terminal line names the paid video once.
//! - An unwatched local card is withdrawn at receipt and starts the render
//!   exactly as an old gateway or a disabled approval would.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

use serde_json::{Map, Value, json};

/// Whole-dollar threshold at or above which a price needs consent.
pub const ASK_AT_USD: u64 = 1;

/// The same threshold in cents.
pub const ASK_AT_USD_CENTS: u64 = 100;

/// Time limit for one pricing request.
pub const ESTIMATE_TIMEOUT_SECONDS: f64 = 20.0;

/// Direct pricing endpoint for a user-owned provider key.
pub const FAL_ESTIMATE_URL: &str =
    "https://api.fal.ai/v1/models/pricing/estimate?expand=account_pricing";

/// Statuses that mean a managed gateway has no estimate route.
pub const NO_ROUTE_STATUSES: [u16; 4] = [400, 404, 405, 501];

/// Frames per second used by a talking-avatar request.
pub const INFINITALK_FPS: f64 = 25.0;

/// Pattern key used for one paid job.
pub const SPEND_PATTERN_KEY: &str = "paid_job";

/// Synthetic target shown when a paid job asks for consent.
pub const SPEND_DISPLAY_TARGET: &str = "<video_generate> (start a paid video)";

/// Outcome marker carried by a card withdrawn because no person is watching.
pub const UNWATCHED_CAUSE: &str = "unwatched_local_turn";

/// Control value that withdraws an unwatched card.
pub const UNWATCHED_WITHDRAW: &str = "unwatched_withdraw";

/// English terminal label for an answered paid-job card.
pub const SPEND_TERMINAL_LABEL: &str = "Paid video";

/// English title of a paid-job card.
pub const SPEND_CARD_TITLE: &str = "Start this paid video?";

/// English system line shown when a paid-job card times out.
pub const SPEND_TIMED_OUT_SYSTEM_LINE: &str = "Approval timed out \u{2014} the video was not started and nothing was charged. Ask Hermes to try again if you still want it.";

/// English title of the native notification for a paid-job card.
pub const SPEND_NOTIFICATION_TITLE: &str = "Hermes wants to start a paid video";

/// Catalog key for the plain-input paid-job header.
pub const SPEND_HEADER_KEY: &str = "approval.spend_header";

/// Catalog key for the paid-job card title.
pub const SPEND_TITLE_KEY: &str = "cli.tui.approval_title_spend";

/// Catalog key for the paid-job terminal label.
pub const SPEND_TERMINAL_LABEL_KEY: &str = "cli.approval.spend_label";

/// Catalog key for the paid-job timeout line.
pub const SPEND_TIMEOUT_KEY: &str = "cli.approval.spend_timeout";

/// Catalog key for the paid-job denial outcome.
pub const SPEND_DENY_OUTCOME_KEY: &str = "cli.approval.spend_outcome_deny";

/// Catalog key for the paid-job card timeout system line.
pub const SPEND_TIMED_OUT_SYSTEM_LINE_KEY: &str = "assistant.approval.spend.timedOutSystemLine";

/// Catalog key for the paid-job notification title.
pub const SPEND_NOTIFICATION_TITLE_KEY: &str = "notifications.native.spendTitle";

/// Catalog key for the named paid-job notification title.
pub const SPEND_NOTIFICATION_TITLE_NAMED_KEY: &str = "notifications.native.spendTitleNamed";

/// Catalog key for the paid-job card title in the desktop surface.
pub const SPEND_CARD_TITLE_KEY: &str = "assistant.approval.spend.title";

/// Catalog key for the paid-job title in the prompt overlay.
pub const SPEND_PROMPT_TITLE_KEY: &str = "prompt.approval.spendTitle";

/// Catalog key for the gateway's paid-job header.
pub const SPEND_GATEWAY_HEADER_KEY: &str = "gateway.spend_header";

/// Catalog key for the gateway's paid-job deadline line.
pub const SPEND_GATEWAY_DEADLINE_KEY: &str = "gateway.spend_deadline";

/// Catalog key for the gateway's paid-job timeout notice.
pub const SPEND_GATEWAY_TIMED_OUT_KEY: &str = "gateway.spend_timed_out_notice";

/// Catalog key for the gateway's plain-text approval instruction.
pub const SPEND_TEXT_CHOICE_ONCE_KEY: &str = "gateway.spend_text_choice_once";

/// English copy for the paid-job card surfaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpendCardCopy {
    /// Card title.
    pub title: &'static str,
    /// System line shown after a timeout.
    pub timed_out_system_line: &'static str,
    /// Label used by an answered terminal card.
    pub terminal_label: &'static str,
    /// Native notification title.
    pub notification_title: &'static str,
}

/// Shipped English copy for a paid-job card.
pub const SPEND_CARD_COPY: SpendCardCopy = SpendCardCopy {
    title: SPEND_CARD_TITLE,
    timed_out_system_line: SPEND_TIMED_OUT_SYSTEM_LINE,
    terminal_label: SPEND_TERMINAL_LABEL,
    notification_title: SPEND_NOTIFICATION_TITLE,
};

/// Failure returned when a string is not a non-negative decimal amount.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseUsdError;

impl fmt::Display for ParseUsdError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("invalid non-negative USD amount")
    }
}

impl std::error::Error for ParseUsdError {}

/// A non-negative decimal amount of US dollars.
///
/// The value is stored as an ASCII decimal coefficient and a scale. It is
/// normalized so `1`, `1.0`, and `1.00` compare and hash identically.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UsdAmount {
    digits: String,
    scale: usize,
}

impl Default for UsdAmount {
    fn default() -> Self {
        Self::zero()
    }
}

impl UsdAmount {
    /// Zero dollars.
    #[must_use]
    pub fn zero() -> Self {
        Self {
            digits: "0".to_owned(),
            scale: 0,
        }
    }

    /// Build an amount from whole cents.
    #[must_use]
    pub fn from_cents(cents: u64) -> Self {
        let whole = cents / 100;
        let fraction = cents % 100;
        let decimal = format!("{whole}.{fraction:02}");
        Self::parse(&decimal).unwrap_or_default()
    }

    /// Parse a non-negative decimal amount.
    ///
    /// Plain and exponent forms are accepted, along with a leading plus and
    /// negative zero. Negative values, non-finite words, and malformed text
    /// are refused.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        const MAX_AMOUNT_CHARS: usize = 4096;

        let trimmed = text.trim();
        if trimmed.is_empty() || trimmed.len() > MAX_AMOUNT_CHARS {
            return None;
        }
        let (negative, unsigned) = match trimmed.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, trimmed.strip_prefix('+').unwrap_or(trimmed)),
        };
        let lower_e = unsigned.find('e');
        let upper_e = unsigned.find('E');
        if lower_e.is_some() && upper_e.is_some() {
            return None;
        }
        let (mantissa, exponent) = match lower_e.or(upper_e) {
            Some(index) => {
                let exponent = unsigned.get(index + 1..)?.parse::<i64>().ok()?;
                (unsigned.get(..index)?, exponent)
            }
            None => (unsigned, 0),
        };
        let mut parts = mantissa.split('.');
        let whole = parts.next()?;
        let fraction = parts.next().unwrap_or_default();
        if parts.next().is_some() || (whole.is_empty() && fraction.is_empty()) {
            return None;
        }
        if !whole.bytes().all(|byte| byte.is_ascii_digit())
            || !fraction.bytes().all(|byte| byte.is_ascii_digit())
        {
            return None;
        }

        let mut digits = format!("{whole}{fraction}");
        if digits.is_empty() {
            return None;
        }
        if digits.bytes().all(|byte| byte == b'0') {
            return Some(Self::zero());
        }
        let decimal_places = i64::try_from(fraction.len()).ok()?;
        let mut scale = decimal_places.checked_sub(exponent)?;
        if scale < 0 {
            let zeros = usize::try_from(scale.unsigned_abs()).ok()?;
            if zeros > MAX_AMOUNT_CHARS || zeros.saturating_add(digits.len()) > MAX_AMOUNT_CHARS {
                return None;
            }
            digits.push_str(&"0".repeat(zeros));
            scale = 0;
        }
        if scale > i64::try_from(MAX_AMOUNT_CHARS).ok()? {
            return None;
        }
        let mut scale = usize::try_from(scale).ok()?;
        if negative {
            return None;
        }
        digits = digits.trim_start_matches('0').to_owned();
        while scale > 0 && digits.ends_with('0') {
            digits.pop();
            scale -= 1;
        }
        Some(Self { digits, scale })
    }

    /// Read an amount from a JSON string or number.
    #[must_use]
    pub fn from_json(value: &Value) -> Option<Self> {
        match value {
            Value::String(text) => Self::parse(text),
            Value::Number(number) => Self::parse(&number.to_string()),
            Value::Null | Value::Bool(_) | Value::Array(_) | Value::Object(_) => None,
        }
    }

    /// Format with two decimals, rounding halves upward.
    #[must_use]
    pub fn format_usd(&self) -> String {
        self.format_at(2, Rounding::HalfUp)
    }

    /// Format with two decimals, rounding any remainder upward.
    #[must_use]
    pub fn format_usd_up(&self) -> String {
        self.format_at(2, Rounding::Up)
    }

    /// Format as whole dollars, rounding halves upward.
    #[must_use]
    pub fn format_whole_half_up(&self) -> String {
        self.format_at(0, Rounding::HalfUp)
    }

    /// Whether this amount is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.digits == "0"
    }

    fn integer_part(&self) -> &str {
        if self.scale < self.digits.len() {
            &self.digits[..self.digits.len().saturating_sub(self.scale)]
        } else {
            "0"
        }
    }

    fn fractional_digit(&self, index: usize) -> u8 {
        if index >= self.scale {
            return b'0';
        }
        let leading_zeros = self.scale.saturating_sub(self.digits.len());
        if index < leading_zeros {
            return b'0';
        }
        let start = self.digits.len().saturating_sub(self.scale);
        self.digits
            .as_bytes()
            .get(start.saturating_add(index.saturating_sub(leading_zeros)))
            .copied()
            .unwrap_or(b'0')
    }

    fn compare_numeric(&self, other: &Self) -> Ordering {
        let self_integer = self.integer_part();
        let other_integer = other.integer_part();
        let ordering = self_integer.len().cmp(&other_integer.len());
        if ordering != Ordering::Equal {
            return ordering;
        }
        let ordering = self_integer.cmp(other_integer);
        if ordering != Ordering::Equal {
            return ordering;
        }
        let scale = self.scale.max(other.scale);
        for index in 0..scale {
            let ordering = self
                .fractional_digit(index)
                .cmp(&other.fractional_digit(index));
            if ordering != Ordering::Equal {
                return ordering;
            }
        }
        Ordering::Equal
    }

    fn rounded_digits(&self, target_scale: usize, rounding: Rounding) -> String {
        let (mut kept, discarded) = if self.scale <= target_scale {
            let mut kept = self.digits.clone();
            kept.push_str(&"0".repeat(target_scale.saturating_sub(self.scale)));
            (kept, String::new())
        } else {
            let drop = self.scale.saturating_sub(target_scale);
            if drop >= self.digits.len() {
                let mut discarded = "0".repeat(drop.saturating_sub(self.digits.len()));
                discarded.push_str(&self.digits);
                ("0".to_owned(), discarded)
            } else {
                let split = self.digits.len().saturating_sub(drop);
                (
                    self.digits[..split].to_owned(),
                    self.digits[split..].to_owned(),
                )
            }
        };
        let round_up = match rounding {
            Rounding::HalfUp => discarded
                .as_bytes()
                .first()
                .is_some_and(|digit| *digit >= b'5'),
            Rounding::Up => discarded.bytes().any(|byte| byte != b'0'),
        };
        if round_up {
            kept = increment_decimal(&kept);
        }
        if kept.is_empty() {
            kept.push('0');
        }
        kept
    }

    fn format_at(&self, target_scale: usize, rounding: Rounding) -> String {
        let rounded = self.rounded_digits(target_scale, rounding);
        let minimum = target_scale.saturating_add(1);
        let padded = if rounded.len() < minimum {
            let zeros = "0".repeat(minimum.saturating_sub(rounded.len()));
            format!("{zeros}{rounded}")
        } else {
            rounded
        };
        let split = padded.len().saturating_sub(target_scale);
        let integer = &padded[..split];
        let fraction = &padded[split..];
        let grouped = group_digits(integer);
        if target_scale == 0 {
            format!("${grouped}")
        } else {
            format!("${grouped}.{fraction}")
        }
    }
}

impl fmt::Display for UsdAmount {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.format_usd())
    }
}

impl From<u64> for UsdAmount {
    fn from(value: u64) -> Self {
        if value == 0 {
            return Self::zero();
        }
        Self {
            digits: value.to_string(),
            scale: 0,
        }
    }
}

impl FromStr for UsdAmount {
    type Err = ParseUsdError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        Self::parse(text).ok_or(ParseUsdError)
    }
}

impl TryFrom<&str> for UsdAmount {
    type Error = ParseUsdError;

    fn try_from(text: &str) -> Result<Self, Self::Error> {
        Self::from_str(text)
    }
}

impl PartialOrd for UsdAmount {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for UsdAmount {
    fn cmp(&self, other: &Self) -> Ordering {
        self.compare_numeric(other)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rounding {
    HalfUp,
    Up,
}

fn increment_decimal(digits: &str) -> String {
    let mut bytes = digits.as_bytes().to_vec();
    let mut carry = true;
    for byte in bytes.iter_mut().rev() {
        match *byte {
            b'0'..=b'8' => {
                *byte = (*byte).saturating_add(1);
                carry = false;
                break;
            }
            b'9' => *byte = b'0',
            _ => {
                carry = false;
                break;
            }
        }
    }
    let mut rounded = String::with_capacity(bytes.len().saturating_add(1));
    if carry {
        rounded.push('1');
    }
    for byte in bytes {
        rounded.push(char::from(byte));
    }
    rounded
}

fn group_digits(digits: &str) -> String {
    if digits.is_empty() {
        return "0".to_owned();
    }
    let remainder = digits.len() % 3;
    let first = if remainder == 0 { 3 } else { remainder };
    let mut grouped = String::with_capacity(digits.len().saturating_add(digits.len() / 3));
    let (prefix, rest) = digits.split_at(first);
    grouped.push_str(prefix);
    for chunk in rest.as_bytes().chunks(3) {
        grouped.push(',');
        grouped.push_str(str::from_utf8(chunk).unwrap_or_default());
    }
    grouped
}

/// Kind of price the billing service returned.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum QuoteStatus {
    /// The exact charge for this request.
    Exact,
    /// An estimate that may move.
    Approximate,
    /// A ceiling that the bill cannot exceed.
    UpTo,
    /// No usable price.
    #[default]
    Unavailable,
}

impl QuoteStatus {
    /// Wire name used by the pricing service.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Approximate => "approximate",
            Self::UpTo => "up_to",
            Self::Unavailable => "unavailable",
        }
    }

    /// Parse a wire status.
    #[must_use]
    pub fn from_wire(value: &str) -> Option<Self> {
        match value {
            "exact" => Some(Self::Exact),
            "approximate" => Some(Self::Approximate),
            "up_to" => Some(Self::UpTo),
            "unavailable" => Some(Self::Unavailable),
            _ => None,
        }
    }

    fn priced(value: &str) -> Option<Self> {
        match value {
            "exact" => Some(Self::Exact),
            "approximate" => Some(Self::Approximate),
            "up_to" => Some(Self::UpTo),
            _ => None,
        }
    }

    const fn prefix(self) -> &'static str {
        match self {
            Self::Approximate => "about ",
            Self::UpTo => "up to ",
            Self::Exact | Self::Unavailable => "",
        }
    }
}

/// One job's price and, when reported, the balance left before it starts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Quote {
    /// How firm the price is.
    pub status: QuoteStatus,
    /// The charge, or `None` when it could not be priced.
    pub cost: Option<UsdAmount>,
    /// Remaining balance reported with the price.
    pub remaining: Option<UsdAmount>,
}

impl Quote {
    /// Build a quote.
    #[must_use]
    pub fn new(status: QuoteStatus, cost: Option<UsdAmount>, remaining: Option<UsdAmount>) -> Self {
        Self {
            status,
            cost,
            remaining,
        }
    }

    /// A quote with no usable price.
    #[must_use]
    pub fn unknown() -> Self {
        Self::default()
    }

    /// Whether the price is unknown or at least one dollar.
    #[must_use]
    pub fn needs_yes(&self) -> bool {
        self.cost
            .as_ref()
            .is_none_or(|cost| *cost >= UsdAmount::from(ASK_AT_USD))
    }

    /// Human price text: `$2.58`, `about $13`, `up to $15.92`, or
    /// `price unknown`.
    #[must_use]
    pub fn text(&self) -> String {
        let Some(cost) = self.cost.as_ref() else {
            return "price unknown".to_owned();
        };
        if self.status == QuoteStatus::Unavailable {
            return "price unknown".to_owned();
        }
        if self.status == QuoteStatus::Approximate && *cost >= UsdAmount::from(10_u64) {
            let whole = cost.format_whole_half_up();
            return format!("about {whole}");
        }
        let formatted = if self.status == QuoteStatus::UpTo {
            cost.format_usd_up()
        } else {
            cost.format_usd()
        };
        let prefix = self.status.prefix();
        format!("{prefix}{formatted}")
    }

    /// Parse the managed gateway's answer.
    #[must_use]
    pub fn from_managed_json(body: &Value) -> Self {
        let cost = body.get("cost_usd").and_then(UsdAmount::from_json);
        let remaining = body.get("remaining_usd").and_then(UsdAmount::from_json);
        let status = body
            .get("status")
            .and_then(Value::as_str)
            .and_then(QuoteStatus::priced);
        let (status, cost) = cost
            .zip(status)
            .map_or((QuoteStatus::Unavailable, None), |(cost, status)| {
                (status, Some(cost))
            });
        Self {
            status,
            cost,
            remaining,
        }
    }

    /// Parse the direct provider's answer.
    #[must_use]
    pub fn from_direct_json(body: &Value) -> Self {
        let Some(item) = body
            .get("items")
            .and_then(Value::as_array)
            .and_then(|entries| entries.first())
        else {
            return Self::unknown();
        };
        let Some(cost) = item.get("cost_total").and_then(UsdAmount::from_json) else {
            return Self::unknown();
        };
        if item.get("status").and_then(Value::as_str) != Some("complete") {
            return Self::unknown();
        }
        let Some(exact) = direct_confidence_is_exact(item.get("per_request")) else {
            return Self::unknown();
        };
        let status = if exact {
            QuoteStatus::Exact
        } else {
            QuoteStatus::Approximate
        };
        Self {
            status,
            cost: Some(cost),
            remaining: None,
        }
    }
}

/// Parse one managed-gateway price answer.
#[must_use]
pub fn managed_quote(body: &Value) -> Quote {
    Quote::from_managed_json(body)
}

/// Parse one direct-provider price answer.
#[must_use]
pub fn direct_quote(body: &Value) -> Quote {
    Quote::from_direct_json(body)
}

fn direct_confidence_is_exact(per_request: Option<&Value>) -> Option<bool> {
    let Some(per_request) = per_request else {
        return Some(false);
    };
    if !json_truthy(per_request) {
        return Some(false);
    }
    let object = per_request.as_object()?;
    let Some(components) = object.get("components") else {
        return Some(false);
    };
    if !json_truthy(components) {
        return Some(false);
    }
    let components = components.as_array()?;
    if components.is_empty() {
        return Some(false);
    }
    let mut exact = true;
    for part in components {
        let part = part.as_object()?;
        if part.get("confidence").and_then(Value::as_str) != Some("exact") {
            exact = false;
        }
    }
    Some(exact)
}

/// Managed pricing route details.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PriceGateway {
    /// Origin used for the estimate route.
    pub origin: String,
}

impl PriceGateway {
    /// Build a managed pricing route.
    #[must_use]
    pub fn new(origin: impl Into<String>) -> Self {
        Self {
            origin: origin.into(),
        }
    }
}

/// One pricing request.
#[derive(Debug, Clone, PartialEq)]
pub struct EstimateRequest {
    /// Endpoint to post to.
    pub url: String,
    /// Exact submit body used for direct pricing, or the job body used by the
    /// managed route.
    pub body: Value,
    /// Whether the managed route is in use.
    pub managed: bool,
}

/// One pricing response.
#[derive(Debug, Clone, PartialEq)]
pub struct EstimateResponse {
    /// HTTP status.
    pub status: u16,
    /// Parsed JSON body, or `None` for an unreadable response.
    pub body: Option<Value>,
}

impl EstimateResponse {
    /// Build a response from a status and parsed body.
    #[must_use]
    pub fn new(status: u16, body: Option<Value>) -> Self {
        Self { status, body }
    }

    /// Build a response with a JSON body.
    #[must_use]
    pub fn json(status: u16, body: Value) -> Self {
        Self {
            status,
            body: Some(body),
        }
    }

    /// A response that could not be read at all.
    #[must_use]
    pub const fn unreadable() -> Self {
        Self {
            status: 0,
            body: None,
        }
    }
}

/// Result of interpreting one pricing response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EstimateOutcome {
    /// The route produced a quote, even if its price is unknown.
    Quoted(Quote),
    /// The managed gateway does not have the estimate route.
    NoRoute,
}

impl EstimateOutcome {
    /// Return the quote, unless the route is absent.
    #[must_use]
    pub fn into_quote(self) -> Option<Quote> {
        match self {
            Self::Quoted(quote) => Some(quote),
            Self::NoRoute => None,
        }
    }
}

/// Build the exact pricing request for a direct account or managed gateway.
#[must_use]
pub fn estimate_request(
    endpoint: &str,
    arguments: &Value,
    gateway: Option<&PriceGateway>,
) -> EstimateRequest {
    let job = json!({
        "endpoint_id": endpoint,
        "input": arguments,
    });
    let managed = gateway.is_some();
    let (url, body) = match gateway {
        Some(gateway) => {
            let origin = gateway.origin.trim_end_matches('/');
            (format!("{origin}/estimate"), job)
        }
        None => (FAL_ESTIMATE_URL.to_owned(), json!({"items": [job]})),
    };
    EstimateRequest { url, body, managed }
}

/// Interpret a pricing response without performing I/O.
#[must_use]
pub fn interpret_estimate(managed: bool, status: u16, body: Option<&Value>) -> EstimateOutcome {
    if managed && NO_ROUTE_STATUSES.contains(&status) {
        return EstimateOutcome::NoRoute;
    }
    if status >= 400 {
        return EstimateOutcome::Quoted(Quote::unknown());
    }
    let Some(body) = body else {
        return EstimateOutcome::Quoted(Quote::unknown());
    };
    let quote = if managed {
        Quote::from_managed_json(body)
    } else {
        Quote::from_direct_json(body)
    };
    EstimateOutcome::Quoted(quote)
}

/// Price one submit body through a supplied transport.
///
/// `None` means the managed gateway has no estimate route, so pricing changes
/// nothing. Any unreadable or failed response becomes an unknown quote.
pub fn quote<F>(
    endpoint: &str,
    arguments: &Value,
    gateway: Option<&PriceGateway>,
    send: F,
) -> Option<Quote>
where
    F: FnOnce(&EstimateRequest) -> EstimateResponse,
{
    let request = estimate_request(endpoint, arguments, gateway);
    let response = send(&request);
    interpret_estimate(request.managed, response.status, response.body.as_ref()).into_quote()
}

/// Whether this price must be confirmed before submission.
#[must_use]
pub fn price_prompt_required(quote: &Quote) -> bool {
    quote.needs_yes()
}

/// Whether a price and gate together require a card.
#[must_use]
pub fn should_prompt_for_price(quote: Option<&Quote>, gate: &SpendGate) -> bool {
    quote.is_some_and(Quote::needs_yes) && gate.should_ask()
}

fn json_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|number| number.abs() > 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

fn json_text(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        Value::Array(_) | Value::Object(_) => value.to_string(),
    }
}

/// Length shown on a paid-job card.
#[must_use]
pub fn card_seconds(arguments: &Value) -> String {
    if let Some(frames) = arguments.get("num_frames")
        && json_truthy(frames)
        && let Some(frames) = frames.as_f64()
    {
        let seconds = (frames / INFINITALK_FPS).round_ties_even();
        if seconds.is_finite() {
            return format!("{seconds:.0}s");
        }
    }
    let duration = match arguments.get("duration") {
        Some(value) if json_truthy(value) => json_text(value),
        Some(_) | None => String::new(),
    };
    let duration = match duration.strip_suffix('s') {
        Some(stripped) => stripped,
        None => &duration,
    };
    if !duration.is_empty() && duration.bytes().all(|byte| byte.is_ascii_digit()) {
        format!("{duration}s")
    } else {
        "default length".to_owned()
    }
}

/// Length label used by a paid-job card.
#[must_use]
pub fn seconds(arguments: &Value) -> String {
    card_seconds(arguments)
}

fn uppercase_first(text: &str) -> String {
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut result = first.to_uppercase().collect::<String>();
    result.push_str(&text[first.len_utf8()..]);
    result
}

/// Build the description shown on a paid-job card.
#[must_use]
pub fn card_text(price: &Quote, name: &str, arguments: &Value, is_upscale: bool) -> String {
    card_text_with_job(price, name, arguments, is_upscale, false)
}

/// Build a paid-job card description, including the separate-upscale note
/// when the current job will also upscale its finished clip.
#[must_use]
pub fn card_text_with_job(
    price: &Quote,
    name: &str,
    arguments: &Value,
    is_upscale: bool,
    job_upscale: bool,
) -> String {
    let what = if is_upscale {
        let factor = arguments
            .get("upscale_factor")
            .map_or_else(|| "None".to_owned(), json_text);
        format!("{factor}x upscale of the finished clip ({name})")
    } else {
        let resolution = arguments
            .get("resolution")
            .filter(|value| json_truthy(value))
            .map_or_else(|| "default resolution".to_owned(), json_text);
        let seconds = card_seconds(arguments);
        format!("{name}, {seconds}, {resolution}")
    };
    let mut lines = Vec::new();
    if price.cost.is_some() {
        let formatted = uppercase_first(&price.text());
        lines.push(format!("{formatted} for {what}."));
    } else {
        lines.push(format!("Price unknown: {what}."));
    }
    if let Some(remaining) = price.remaining.as_ref() {
        let remaining = remaining.format_usd();
        lines.push(format!("You have {remaining} left."));
    }
    if !is_upscale && job_upscale {
        lines.push("The upscale is priced separately when the clip is ready.".to_owned());
    }
    lines.join("\n")
}

/// Endpoints owned by one display family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoFamilyEndpoints {
    /// Stable family id.
    pub id: String,
    /// Display name.
    pub display: String,
    /// Every endpoint the family can run.
    pub endpoints: BTreeSet<String>,
}

impl VideoFamilyEndpoints {
    /// Build a family from its id, display name, and endpoints.
    #[must_use]
    pub fn new(id: &str, display: &str, endpoints: &[&str]) -> Self {
        Self {
            id: id.to_owned(),
            display: display.to_owned(),
            endpoints: endpoints
                .iter()
                .map(|endpoint| (*endpoint).to_owned())
                .collect(),
        }
    }
}

/// Every family that owns an endpoint.
#[must_use]
pub fn endpoint_owners<'a>(
    endpoint: &str,
    families: &'a [VideoFamilyEndpoints],
) -> BTreeSet<&'a str> {
    families
        .iter()
        .filter(|family| family.endpoints.contains(endpoint))
        .map(|family| family.id.as_str())
        .collect()
}

/// A family display name when exactly one family runs this endpoint, else the
/// endpoint itself.
#[must_use]
pub fn endpoint_label(endpoint: &str, families: &[VideoFamilyEndpoints]) -> String {
    let owners = endpoint_owners(endpoint, families);
    if owners.len() == 1
        && let Some(unique_owner) = owners.iter().next()
        && let Some(candidate) = families
            .iter()
            .find(|candidate| candidate.id.as_str() == *unique_owner)
    {
        return candidate.display.clone();
    }
    endpoint.to_owned()
}

/// Approval card kinds shared with the terminal and gateway surfaces.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ApprovalKind {
    /// A command approval, including the absent-kind default.
    #[default]
    Command,
    /// A folder access approval.
    Access,
    /// A network destination approval.
    Network,
    /// A new scheduled job.
    Schedule,
    /// A change to a scheduled job.
    ScheduleEdit,
    /// A rendered batch of scheduled jobs.
    ScheduleBatch,
    /// One paid job.
    Spend,
}

impl ApprovalKind {
    /// Wire name of this kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Command => "command",
            Self::Access => "access",
            Self::Network => "network",
            Self::Schedule => "schedule",
            Self::ScheduleEdit => "schedule_edit",
            Self::ScheduleBatch => "schedule_batch",
            Self::Spend => "spend",
        }
    }

    /// Parse a wire kind; unknown or absent kinds are commands.
    #[must_use]
    pub fn from_wire(value: Option<&str>) -> Self {
        match value {
            Some("access") => Self::Access,
            Some("network") => Self::Network,
            Some("schedule") => Self::Schedule,
            Some("schedule_edit") => Self::ScheduleEdit,
            Some("schedule_batch") => Self::ScheduleBatch,
            Some("spend") => Self::Spend,
            _ => Self::Command,
        }
    }

    /// Read the kind from a raw approval object.
    ///
    /// A paid job is recognized before any other field, so its card never
    /// falls back to the command shape.
    #[must_use]
    pub fn from_fields(raw: Option<&Value>) -> Self {
        let Some(kind) = raw
            .and_then(|value| value.get("kind"))
            .and_then(Value::as_str)
        else {
            return Self::Command;
        };
        Self::from_wire(Some(kind))
    }

    /// Whether this is a scheduled-job kind.
    #[must_use]
    pub const fn is_schedule(self) -> bool {
        matches!(
            self,
            Self::Schedule | Self::ScheduleEdit | Self::ScheduleBatch
        )
    }

    /// Whether this is a paid-job kind.
    #[must_use]
    pub const fn is_spend(self) -> bool {
        matches!(self, Self::Spend)
    }

    /// Whether the turn's own call waits on this card.
    #[must_use]
    pub const fn is_turn(self) -> bool {
        matches!(
            self,
            Self::Command | Self::Schedule | Self::ScheduleEdit | Self::Spend
        )
    }

    /// Whether the body is prose rather than a synthetic command.
    #[must_use]
    pub const fn is_prose(self) -> bool {
        matches!(
            self,
            Self::Schedule | Self::ScheduleEdit | Self::ScheduleBatch | Self::Spend
        )
    }

    /// Whether plain input uses a dedicated header for this kind.
    #[must_use]
    pub const fn header_key(self) -> Option<&'static str> {
        match self {
            Self::Schedule => Some("schedule"),
            Self::ScheduleEdit => Some("schedule_edit"),
            Self::Spend => Some("spend"),
            Self::Command | Self::Access | Self::Network | Self::ScheduleBatch => None,
        }
    }
}

/// Scheduled-job kinds whose bodies are prose.
pub const SCHEDULE_KINDS: [ApprovalKind; 3] = [
    ApprovalKind::Schedule,
    ApprovalKind::ScheduleEdit,
    ApprovalKind::ScheduleBatch,
];

/// Every kind whose body is its description.
pub const PROSE_KINDS: [ApprovalKind; 4] = [
    ApprovalKind::Schedule,
    ApprovalKind::ScheduleEdit,
    ApprovalKind::ScheduleBatch,
    ApprovalKind::Spend,
];

/// Whether this is a paid-job approval.
#[must_use]
pub const fn is_spend_approval(kind: ApprovalKind) -> bool {
    kind.is_spend()
}

/// Whether the turn's own call waits on this approval.
#[must_use]
pub const fn is_turn_approval(kind: ApprovalKind) -> bool {
    kind.is_turn()
}

/// Whether this card's body is prose.
#[must_use]
pub const fn is_prose_kind(kind: ApprovalKind) -> bool {
    kind.is_prose()
}

/// Whether a wire kind is prose; absent and unknown kinds are commands.
#[must_use]
pub fn is_prose_wire_kind(kind: Option<&str>) -> bool {
    ApprovalKind::from_wire(kind).is_prose()
}

/// Read the approval kind from a raw object.
#[must_use]
pub fn approval_kind_fields(raw: Option<&Value>) -> ApprovalKind {
    ApprovalKind::from_fields(raw)
}

/// Return the body a card should show.
#[must_use]
pub fn kind_and_body(
    kind: ApprovalKind,
    command: &str,
    description: &str,
) -> (ApprovalKind, String) {
    let body = if kind.is_prose() {
        description.to_owned()
    } else {
        command.to_owned()
    };
    (kind, body)
}

/// Return the synthetic command only for a command-shaped card.
#[must_use]
pub fn approval_card_command(kind: ApprovalKind, command: &str) -> Option<&str> {
    if kind.is_prose() { None } else { Some(command) }
}

/// Choose the expiry line: prose cards use the neutral line, all others use
/// the command line.
#[must_use]
pub fn approval_expired_text<'a>(
    kind: ApprovalKind,
    command_line: &'a str,
    prose_line: &'a str,
) -> &'a str {
    if kind.is_prose() {
        prose_line
    } else {
        command_line
    }
}

/// Return the reason shown under a timed-out card.
#[must_use]
pub fn timeout_reason<'a>(
    kind: ApprovalKind,
    description: Option<&'a str>,
    default_reason: &'a str,
) -> &'a str {
    if kind.is_prose() {
        ""
    } else {
        description
            .filter(|description| !description.is_empty())
            .unwrap_or(default_reason)
    }
}

/// One answered card's terminal line.
#[must_use]
pub fn answered_card_line(kind: ApprovalKind, label: &str, description: &str) -> String {
    if kind.is_prose() {
        format!("{label}: {description}")
    } else {
        description.to_owned()
    }
}

/// The answered paid-job line: `Paid video: <description>`.
#[must_use]
pub fn spend_answered_line(description: &str) -> String {
    answered_card_line(
        ApprovalKind::Spend,
        SPEND_CARD_COPY.terminal_label,
        description,
    )
}

/// Approval behavior that skips the paid-job card.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ApprovalMode {
    /// Ask when a person can answer.
    #[default]
    Ask,
    /// Consent bypass is active.
    Yolo,
    /// Approvals are switched off.
    Off,
}

impl ApprovalMode {
    /// Whether this mode honours a bypass.
    #[must_use]
    pub const fn bypass_honoured(self) -> bool {
        !matches!(self, Self::Ask)
    }
}

/// Kind of approval callback present in this turn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ApprovalCallback {
    /// A person-facing callback.
    Human,
    /// An automatic denial callback.
    AutomaticDeny,
    /// No callback.
    #[default]
    Missing,
}

/// Facts that decide whether a person can answer a paid-job card now.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct SpendGate {
    /// Active approval mode.
    pub mode: ApprovalMode,
    /// Whether the comparable scheduled-job card would be skipped.
    pub schedule_cards_skipped: bool,
    /// Whether this is a local turn nobody is watching.
    pub unwatched_local_turn: bool,
    /// Callback present in this turn.
    pub callback: ApprovalCallback,
    /// Whether this is a command-line surface.
    pub is_cli: bool,
    /// Whether this is a gateway surface.
    pub is_gateway: bool,
    /// Whether this is an ask surface.
    pub is_ask: bool,
    /// Session key attached to the card.
    pub session_key: String,
}

impl SpendGate {
    /// Why nobody would see a card raised here, if that is the case.
    #[must_use]
    pub fn nobody_to_ask(&self) -> bool {
        self.schedule_cards_skipped
            || self.unwatched_local_turn
            || (self.callback == ApprovalCallback::AutomaticDeny
                && !(self.is_gateway || self.is_ask))
    }

    /// Whether this gate would ask a person.
    #[must_use]
    pub fn should_ask(&self) -> bool {
        !self.mode.bypass_honoured() && !self.nobody_to_ask()
    }
}

/// What happened to one paid-job question.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SpendOutcome {
    /// The person allowed this one job.
    Once,
    /// The person denied it.
    Denied,
    /// The question timed out.
    Timeout,
    /// The card was withdrawn or cancelled.
    Cancelled,
    /// Any other outcome.
    #[default]
    Other,
}

/// The answer to one paid-job question.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpendResult {
    /// Whether the job may start.
    pub approved: bool,
    /// Outcome reported by the approval gate.
    pub outcome: SpendOutcome,
    /// Optional reason supplied when denying.
    pub deny_reason: Option<String>,
    /// Optional withdrawal or cancellation message.
    pub message: Option<String>,
    /// Optional short summary suitable for the user.
    pub user_summary: Option<String>,
}

impl SpendResult {
    /// A once-only yes.
    #[must_use]
    pub const fn once() -> Self {
        Self {
            approved: true,
            outcome: SpendOutcome::Once,
            deny_reason: None,
            message: None,
            user_summary: None,
        }
    }

    /// A denial with an optional reason.
    #[must_use]
    pub fn denied(reason: Option<String>) -> Self {
        Self {
            approved: false,
            outcome: SpendOutcome::Denied,
            deny_reason: reason,
            message: None,
            user_summary: None,
        }
    }

    /// A timeout.
    #[must_use]
    pub const fn timeout() -> Self {
        Self {
            approved: false,
            outcome: SpendOutcome::Timeout,
            deny_reason: None,
            message: None,
            user_summary: None,
        }
    }

    /// A cancelled or withdrawn card.
    #[must_use]
    pub fn cancelled(message: impl Into<String>) -> Self {
        Self {
            approved: false,
            outcome: SpendOutcome::Cancelled,
            deny_reason: None,
            message: Some(message.into()),
            user_summary: None,
        }
    }

    /// Whether this cancellation was the owner withdrawing an unwatched card.
    #[must_use]
    pub fn is_unwatched_withdrawal(&self) -> bool {
        self.outcome == SpendOutcome::Cancelled
            && self
                .message
                .as_deref()
                .is_some_and(|message| message.contains(UNWATCHED_CAUSE))
    }
}

/// The card request passed to a gate callback.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct SpendPrompt {
    /// Synthetic command target.
    pub command: String,
    /// Card body, including the price and what it buys.
    pub description: String,
    /// Pattern key for this paid job.
    pub pattern_key: &'static str,
    /// Pattern keys attached to the decision.
    pub pattern_keys: Vec<&'static str>,
    /// Session key.
    pub session_key: String,
    /// Card kind.
    pub kind: ApprovalKind,
    /// Whether only a once-only yes or a denial are offered.
    pub once_only: bool,
    /// Whether a permanent rule may be stored.
    pub allow_permanent: bool,
    /// Whether a session rule may be stored.
    pub allow_session: bool,
    /// Whether the asking surface is a command line.
    pub is_cli: bool,
    /// Whether the asking surface is a gateway.
    pub is_gateway: bool,
    /// Whether the asking surface is an ask surface.
    pub is_ask: bool,
}

impl SpendPrompt {
    /// Whether the answer could be stored for later jobs.
    #[must_use]
    pub const fn is_storable(&self) -> bool {
        self.allow_permanent || self.allow_session
    }
}

/// Ask for consent to one paid job, or return `None` when nobody is asked.
///
/// A cancellation carrying [`UNWATCHED_CAUSE`] is the owner withdrawing an
/// unwatched card, so the caller proceeds exactly as if no card was raised.
pub fn ask_spend<F>(
    gate: &SpendGate,
    display_target: &str,
    description: &str,
    ask: F,
) -> Option<SpendResult>
where
    F: FnOnce(&SpendPrompt) -> SpendResult,
{
    if !gate.should_ask() {
        return None;
    }
    let prompt = SpendPrompt {
        command: display_target.to_owned(),
        description: description.to_owned(),
        pattern_key: SPEND_PATTERN_KEY,
        pattern_keys: vec![SPEND_PATTERN_KEY],
        session_key: gate.session_key.clone(),
        kind: ApprovalKind::Spend,
        once_only: true,
        allow_permanent: false,
        allow_session: false,
        is_cli: gate.is_cli,
        is_gateway: gate.is_gateway,
        is_ask: gate.is_ask,
    };
    let result = ask(&prompt);
    (!result.is_unwatched_withdrawal()).then_some(result)
}

/// A paid job that was refused before submission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Declined {
    /// Complete explanation returned to the caller.
    pub message: String,
    /// Structured decision that caused the refusal.
    pub result: SpendResult,
}

impl Declined {
    /// Build a refusal from a message and its decision.
    #[must_use]
    pub fn new(message: impl Into<String>, result: SpendResult) -> Self {
        Self {
            message: message.into(),
            result,
        }
    }

    /// The refusal used when a Stop arrived before submission.
    #[must_use]
    pub fn stopped() -> Self {
        Self {
            message: "Stopped before the video started, so nothing was charged. Do not retry it unless the user asks."
                .to_owned(),
            result: SpendResult::default(),
        }
    }

    /// Build the exact refusal for a price question that was not approved.
    #[must_use]
    pub fn for_price(price: &Quote, result: SpendResult) -> Self {
        let why = match result.outcome {
            SpendOutcome::Denied => "The user said no to this price",
            SpendOutcome::Timeout => "The user did not answer the price question in time",
            SpendOutcome::Once | SpendOutcome::Cancelled | SpendOutcome::Other => {
                "The price question was not approved"
            }
        };
        let reason = result
            .deny_reason
            .as_deref()
            .filter(|reason| !reason.is_empty())
            .map_or_else(String::new, |reason| {
                format!(" Their reason: \"{reason}\".")
            });
        let rendered_price = price.text();
        Self {
            message: format!(
                "{why} ({rendered_price}), so it was not started and nothing was charged.{reason} Do not retry it or start another version unless the user asks."
            ),
            result,
        }
    }
}

impl fmt::Display for Declined {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for Declined {}

/// Stop facts observed after pricing and before submission.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StopState {
    /// The turn was interrupted.
    pub interrupted: bool,
    /// The call's abandonment latch was set.
    pub call_abandoned: bool,
}

impl StopState {
    /// Whether either stop signal is set.
    #[must_use]
    pub const fn stopped(self) -> bool {
        self.interrupted || self.call_abandoned
    }
}

/// Inputs used to build the paid-job card.
#[derive(Debug, Clone, Copy)]
pub struct CardDetails<'a> {
    /// Display name for the family.
    pub name: &'a str,
    /// Exact submit body.
    pub arguments: &'a Value,
    /// Whether this job is the separately priced upscale.
    pub is_upscale: bool,
}

/// Price key carried into a successful result.
#[allow(clippy::enum_variant_names)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PriceKey {
    /// The video's own price.
    Price,
    /// The separately priced upscale.
    UpscalePrice,
}

impl PriceKey {
    /// Result field name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Price => "price",
            Self::UpscalePrice => "upscale_price",
        }
    }
}

/// One generation call's submitted prices and declined upscale.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PricedJob {
    /// Whether this call plans an upscale.
    pub upscale: bool,
    /// Prices for submissions that may actually run.
    pub prices: BTreeMap<PriceKey, Quote>,
    /// Reason an upscale was declined.
    pub upscale_declined: Option<String>,
}

impl PricedJob {
    /// Start a fresh per-call price record.
    #[must_use]
    pub fn new(upscale: bool) -> Self {
        Self {
            upscale,
            prices: BTreeMap::new(),
            upscale_declined: None,
        }
    }

    /// Record a price by key.
    pub fn record(&mut self, key: PriceKey, quote: Quote) {
        self.prices.insert(key, quote);
    }

    /// Read a recorded price.
    #[must_use]
    pub fn price(&self, key: PriceKey) -> Option<&Quote> {
        self.prices.get(&key)
    }

    fn first_remaining(&self) -> Option<&UsdAmount> {
        self.prices
            .values()
            .find_map(|quote| quote.remaining.as_ref())
    }

    /// Keep the finished clip and remember that its upscale was turned down.
    pub fn decline_upscale(&mut self, declined: &Declined) {
        self.upscale_declined = Some(declined.to_string());
        self.prices.remove(&PriceKey::UpscalePrice);
    }

    /// Name what a successful job cost.
    ///
    /// A failed result is returned unchanged. Prices overwrite same-named
    /// fields in a successful result, and the balance is the first price that
    /// reported one.
    #[must_use]
    pub fn enrich_success(&self, mut result: Value) -> Value {
        if !result.get("success").is_some_and(json_truthy) {
            return result;
        }
        let Some(object) = result.as_object_mut() else {
            return result;
        };
        for (key, quote) in &self.prices {
            object.insert(key.as_str().to_owned(), Value::String(quote.text()));
        }
        if let Some(remaining) = self.first_remaining() {
            object.insert(
                "balance_before".to_owned(),
                Value::String(remaining.format_usd()),
            );
        }
        if let Some(reason) = self
            .upscale_declined
            .as_deref()
            .filter(|reason| !reason.is_empty())
        {
            object.insert(
                "upscale_declined".to_owned(),
                Value::String(reason.to_owned()),
            );
        }
        result
    }
}

/// Keep the finished clip and remember that its upscale was declined.
pub fn decline_upscale(job: &mut PricedJob, declined: &Declined) {
    job.decline_upscale(declined);
}

/// Build the structured result for a job refused before submission.
#[must_use]
pub fn declined_result(declined: &Declined, prompt: &str, model: Option<&str>) -> Value {
    let mut object = Map::new();
    object.insert("success".to_owned(), Value::Bool(false));
    object.insert("error".to_owned(), Value::String(declined.to_string()));
    object.insert(
        "error_type".to_owned(),
        Value::String("user_declined".to_owned()),
    );
    object.insert("provider".to_owned(), Value::String("fal".to_owned()));
    object.insert(
        "model".to_owned(),
        Value::String(model.unwrap_or_default().to_owned()),
    );
    object.insert("prompt".to_owned(), Value::String(prompt.to_owned()));
    object.insert("declined".to_owned(), Value::Bool(true));
    if let Some(summary) = declined
        .result
        .user_summary
        .as_deref()
        .filter(|summary| !summary.is_empty())
    {
        object.insert("user_summary".to_owned(), Value::String(summary.to_owned()));
    }
    Value::Object(object)
}

/// Starter for one decorated generation call.
#[derive(Debug, Clone, PartialEq)]
pub enum PricedAttempt {
    /// The generation finished with a result.
    Result(Value),
    /// The generation was refused before submission.
    Declined(Declined),
}

/// Run one generation attempt with a fresh price record.
///
/// A refusal becomes the structured declined result. A successful result
/// names every recorded price, the remaining balance, and any declined
/// upscale. A failed result is unchanged.
pub fn priced<F>(upscale: bool, prompt: &str, model: Option<&str>, generate: F) -> PricedAttempt
where
    F: FnOnce(&mut PricedJob) -> PricedAttempt,
{
    let mut job = PricedJob::new(upscale);
    let result = match generate(&mut job) {
        PricedAttempt::Result(result) => job.enrich_success(result),
        PricedAttempt::Declined(declined) => declined_result(&declined, prompt, model),
    };
    PricedAttempt::Result(result)
}

/// Keep the already-resolved gateway when the refreshed lookup is empty.
///
/// Only re-resolves when a managed gateway was already in use so a job priced
/// via direct credentials never switches onto a managed gateway afterward.
#[must_use]
pub fn gateway_after_decision<'a>(
    original: Option<&'a PriceGateway>,
    refreshed: Option<&'a PriceGateway>,
) -> Option<&'a PriceGateway> {
    original.map(|orig| refreshed.unwrap_or(orig))
}

/// Price and authorize one submit.
///
/// The quote is recorded before the question, but only successful submissions
/// carry it into a result. A missing route skips pricing entirely. A Stop
/// observed after the lookup, and after any approved answer, refuses the
/// submission.
#[allow(clippy::needless_pass_by_value)]
pub fn authorize<F>(
    price: Option<Quote>,
    card: CardDetails<'_>,
    job: Option<&mut PricedJob>,
    stop: StopState,
    ask: F,
) -> Result<(), Declined>
where
    F: FnOnce(&str) -> Option<SpendResult>,
{
    let job_upscale = job.as_deref().is_some_and(|job| job.upscale);
    let description = price.as_ref().map_or_else(String::new, |price| {
        card_text_with_job(
            price,
            card.name,
            card.arguments,
            card.is_upscale,
            job_upscale,
        )
    });
    if let Some(price) = price.as_ref() {
        if let Some(job) = job {
            let key = if card.is_upscale {
                PriceKey::UpscalePrice
            } else {
                PriceKey::Price
            };
            job.record(key, price.clone());
        }
        if price.needs_yes()
            && let Some(result) = ask(&description)
            && !result.approved
        {
            return Err(Declined::for_price(price, result));
        }
    }
    if stop.stopped() {
        return Err(Declined::stopped());
    }
    Ok(())
}

/// Whether an unwatched job card is withdrawn at receipt.
///
/// Only a prose card on a local turn, not submitted by the viewer, with no
/// attached approval subscriber is withdrawn.
#[must_use]
pub fn should_withdraw_unwatched_job_card(
    kind: ApprovalKind,
    local_platform: bool,
    viewer_input: bool,
    approval_subscriber: bool,
) -> bool {
    kind.is_prose() && local_platform && !viewer_input && !approval_subscriber
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::too_many_lines,
        clippy::too_many_arguments,
        clippy::needless_pass_by_value,
        clippy::redundant_clone,
        clippy::float_cmp,
        clippy::similar_names,
        clippy::bool_assert_comparison
    )]

    use std::cell::Cell;

    use serde_json::json;

    use super::*;

    fn amount(text: &str) -> UsdAmount {
        match UsdAmount::parse(text) {
            Some(value) => value,
            None => panic!("test amount must parse: {text}"),
        }
    }

    fn quote(status: QuoteStatus, cost: &str, remaining: Option<&str>) -> Quote {
        Quote {
            status,
            cost: Some(amount(cost)),
            remaining: remaining.map(amount),
        }
    }

    fn human_gate() -> SpendGate {
        SpendGate {
            callback: ApprovalCallback::Human,
            session_key: "session-1".to_owned(),
            ..SpendGate::default()
        }
    }

    fn arguments() -> Value {
        json!({"duration": 8, "resolution": "1080p"})
    }

    // ------------------------------------------------------- amount parsing

    #[test]
    fn amount_parses_normalizes_and_refuses_invalid_decimal_text() {
        assert_eq!(amount("2.58"), UsdAmount::from_cents(258));
        assert_eq!(amount("2.5800"), UsdAmount::from_cents(258));
        assert_eq!(amount("2.58e0"), UsdAmount::from_cents(258));
        assert_eq!(amount("258e-2"), UsdAmount::from_cents(258));
        assert_eq!(amount("+1.0"), UsdAmount::from(1_u64));
        assert_eq!(amount("-0.0"), UsdAmount::zero());
        assert_eq!(amount(".5"), amount("0.50"));
        assert_eq!(amount("5."), UsdAmount::from(5_u64));
        for invalid in [
            "", "nan", "NaN", "inf", "Infinity", "-1", "-0.0001", "1.2.3", "1e", "e1", "--1",
            "1_000",
        ] {
            assert_eq!(UsdAmount::parse(invalid), None, "{invalid}");
        }
    }

    #[test]
    fn amount_rounds_half_up_and_ceilings_at_cents_and_whole_dollars() {
        assert_eq!(amount("2.58").format_usd(), "$2.58");
        assert_eq!(amount("15.911").format_usd_up(), "$15.92");
        assert_eq!(amount("15.911").format_usd(), "$15.91");
        assert_eq!(amount("13.02").format_whole_half_up(), "$13");
        assert_eq!(amount("1234.565").format_usd(), "$1,234.57");
        assert_eq!(amount("18.2").format_usd(), "$18.20");
        assert_eq!(amount("0.005").format_usd(), "$0.01");
        assert_eq!(amount("0.004").format_usd(), "$0.00");
        assert_eq!(amount("0.0001").format_usd_up(), "$0.01");
    }

    #[test]
    fn amount_ordering_is_numeric_not_lexicographic() {
        assert_eq!(amount("1"), amount("1.0"));
        assert!(amount("0.99") < amount("1"));
        assert!(amount("0.99") > amount("0.5"));
        assert!(amount("12.3") > amount("9.99"));
        assert!(amount("1.2") < amount("1.3"));
        assert!(amount("10.01") > amount("10"));
        assert_eq!(UsdAmount::parse("1,000"), None);
    }

    #[test]
    fn amount_reads_json_strings_and_numbers() {
        assert_eq!(UsdAmount::from_json(&json!("2.58")), Some(amount("2.58")));
        assert_eq!(UsdAmount::from_json(&json!(2.58)), Some(amount("2.58")));
        assert_eq!(UsdAmount::from_json(&json!(null)), None);
        assert_eq!(UsdAmount::from_json(&json!(true)), None);
        assert_eq!(UsdAmount::from_json(&json!(["2.58"])), None);
    }

    // --------------------------------------------------------- quote contract

    #[test]
    fn quote_needs_yes_at_one_dollar_or_when_unknown() {
        assert!(!quote(QuoteStatus::Exact, "0.99", None).needs_yes());
        assert!(quote(QuoteStatus::Exact, "1", None).needs_yes());
        assert!(quote(QuoteStatus::Approximate, "1.01", None).needs_yes());
        assert!(Quote::unknown().needs_yes());
        assert!(price_prompt_required(&Quote::unknown()));
    }

    #[test]
    fn price_prompt_rules_need_a_visible_person_and_a_dollar_or_unknown() {
        assert_eq!(ASK_AT_USD, 1);
        assert_eq!(ASK_AT_USD_CENTS, 100);
        let gate = human_gate();
        assert!(!should_prompt_for_price(None, &gate));
        let below = quote(QuoteStatus::Exact, "0.99", None);
        assert!(!should_prompt_for_price(Some(&below), &gate));
        let threshold = quote(QuoteStatus::Exact, "1.00", None);
        assert!(should_prompt_for_price(Some(&threshold), &gate));
        assert!(should_prompt_for_price(Some(&Quote::unknown()), &gate));
        assert!(!should_prompt_for_price(
            Some(&threshold),
            &SpendGate {
                mode: ApprovalMode::Off,
                ..human_gate()
            }
        ));
        assert!(!should_prompt_for_price(
            Some(&threshold),
            &SpendGate {
                unwatched_local_turn: true,
                ..human_gate()
            }
        ));
    }

    #[test]
    fn quote_text_matches_exact_approximate_ceiling_and_unknown_shapes() {
        assert_eq!(
            quote(QuoteStatus::Exact, "2.58", Some("18.2")).text(),
            "$2.58"
        );
        assert_eq!(
            quote(QuoteStatus::Approximate, "13.02", None).text(),
            "about $13"
        );
        assert_eq!(
            quote(QuoteStatus::Approximate, "2.999", None).text(),
            "about $3.00"
        );
        assert_eq!(
            quote(QuoteStatus::UpTo, "15.911", None).text(),
            "up to $15.92"
        );
        assert_eq!(Quote::unknown().text(), "price unknown");
        assert_eq!(
            Quote {
                status: QuoteStatus::Exact,
                cost: None,
                remaining: Some(amount("4")),
            }
            .text(),
            "price unknown"
        );
    }

    #[test]
    fn managed_quote_reads_cost_status_and_remaining_balance() {
        let body = json!({
            "status": "exact",
            "cost_usd": "2.58",
            "remaining_usd": "18.2"
        });
        assert_eq!(
            managed_quote(&body),
            quote(QuoteStatus::Exact, "2.58", Some("18.2"))
        );
        let unavailable = json!({
            "status": "unavailable",
            "cost_usd": null,
            "remaining_usd": "5"
        });
        assert_eq!(
            Quote::from_managed_json(&unavailable),
            Quote {
                status: QuoteStatus::Unavailable,
                cost: None,
                remaining: Some(amount("5")),
            }
        );
        let unknown_status = json!({
            "status": "eventually",
            "cost_usd": "2",
            "remaining_usd": null
        });
        assert_eq!(Quote::from_managed_json(&unknown_status), Quote::unknown());
    }

    #[test]
    fn direct_quote_requires_complete_item_and_exact_components() {
        let exact = json!({
            "items": [{
                "status": "complete",
                "cost_total": "2.58",
                "per_request": {"components": [{"confidence": "exact"}]}
            }]
        });
        assert_eq!(
            direct_quote(&exact),
            quote(QuoteStatus::Exact, "2.58", None)
        );
        let approximate = json!({
            "items": [{
                "status": "complete",
                "cost_total": "2.58",
                "per_request": {"components": [{"confidence": "approximate"}]}
            }]
        });
        assert_eq!(
            Quote::from_direct_json(&approximate),
            quote(QuoteStatus::Approximate, "2.58", None)
        );
        let partial = json!({
            "items": [{
                "status": "partial",
                "cost_total": "2.58",
                "per_request": {"components": [{"confidence": "exact"}]}
            }]
        });
        assert_eq!(Quote::from_direct_json(&partial), Quote::unknown());
        assert_eq!(
            Quote::from_direct_json(&json!({"items": []})),
            Quote::unknown()
        );
        assert_eq!(Quote::from_direct_json(&json!({})), Quote::unknown());
        let malformed = json!({
            "items": [{
                "status": "complete",
                "cost_total": "2.58",
                "per_request": "not an object"
            }]
        });
        assert_eq!(Quote::from_direct_json(&malformed), Quote::unknown());
    }

    #[test]
    fn managed_no_route_is_distinct_from_an_unreadable_quote() {
        for status in NO_ROUTE_STATUSES {
            assert_eq!(
                interpret_estimate(true, status, Some(&json!({}))),
                EstimateOutcome::NoRoute
            );
        }
        assert_eq!(
            interpret_estimate(true, 503, Some(&json!({}))),
            EstimateOutcome::Quoted(Quote::unknown())
        );
        assert_eq!(
            interpret_estimate(false, 404, Some(&json!({}))),
            EstimateOutcome::Quoted(Quote::unknown())
        );
        let exact = json!({"status": "exact", "cost_usd": "2.58"});
        assert_eq!(
            interpret_estimate(true, 200, Some(&exact)),
            EstimateOutcome::Quoted(quote(QuoteStatus::Exact, "2.58", None))
        );
        assert_eq!(
            interpret_estimate(true, 200, None),
            EstimateOutcome::Quoted(Quote::unknown())
        );
    }

    #[test]
    fn estimate_request_posts_the_exact_submit_body_on_both_routes() {
        let args = arguments();
        let direct = estimate_request("fal-ai/veo3", &args, None);
        assert_eq!(direct.url, FAL_ESTIMATE_URL);
        assert!(!direct.managed);
        assert_eq!(
            direct.body,
            json!({"items": [{"endpoint_id": "fal-ai/veo3", "input": args}]})
        );

        let gateway = PriceGateway::new("http://127.0.0.1:9000/");
        let managed = estimate_request("fal-ai/veo3", &args, Some(&gateway));
        assert_eq!(managed.url, "http://127.0.0.1:9000/estimate");
        assert!(managed.managed);
        assert_eq!(
            managed.body,
            json!({"endpoint_id": "fal-ai/veo3", "input": args})
        );
    }

    #[test]
    fn quote_transport_distinguishes_no_route_from_failures() {
        let args = arguments();
        let gateway = PriceGateway::new("http://127.0.0.1:9000");
        let missing = super::quote("fal-ai/veo3", &args, Some(&gateway), |request| {
            assert_eq!(request.url, "http://127.0.0.1:9000/estimate");
            EstimateResponse::json(404, json!({}))
        });
        assert_eq!(missing, None);

        let failed = super::quote("fal-ai/veo3", &args, Some(&gateway), |_| {
            EstimateResponse::json(503, json!({}))
        });
        assert_eq!(failed, Some(Quote::unknown()));

        let unreadable = super::quote("fal-ai/veo3", &args, None, |_| {
            EstimateResponse::unreadable()
        });
        assert_eq!(unreadable, Some(Quote::unknown()));

        let priced = super::quote("fal-ai/veo3", &args, None, |request| {
            assert_eq!(
                request.body,
                json!({"items": [{"endpoint_id": "fal-ai/veo3", "input": args}]})
            );
            EstimateResponse::json(
                200,
                json!({"items": [{
                    "status": "complete",
                    "cost_total": "2.58",
                    "per_request": {"components": [{"confidence": "exact"}]}
                }]}),
            )
        });
        assert_eq!(priced, Some(quote(QuoteStatus::Exact, "2.58", None)));
    }

    // ------------------------------------------------------------- card text

    #[test]
    fn card_text_names_exact_price_length_resolution_and_balance() {
        let price = quote(QuoteStatus::Exact, "2.58", Some("18.2"));
        let text = card_text(&price, "Veo 3.1", &arguments(), false);
        assert_eq!(text, "$2.58 for Veo 3.1, 8s, 1080p.\nYou have $18.20 left.");
    }

    #[test]
    fn card_text_covers_approximate_ceiling_and_unknown_prices() {
        let args = arguments();
        let cases = [
            (
                quote(QuoteStatus::Approximate, "13.02", None),
                "About $13 for Veo 3.1, 8s, 1080p.",
            ),
            (
                quote(QuoteStatus::UpTo, "15.911", None),
                "Up to $15.92 for Veo 3.1, 8s, 1080p.",
            ),
            (Quote::unknown(), "Price unknown: Veo 3.1, 8s, 1080p."),
        ];
        for (price, first_line) in cases {
            let text = card_text(&price, "Veo 3.1", &args, false);
            let price_text = price.text();
            assert_eq!(text.lines().next(), Some(first_line), "{price_text}");
        }
    }

    #[test]
    fn card_text_uses_default_length_and_resolution() {
        let price = quote(QuoteStatus::Exact, "1.00", None);
        assert_eq!(
            card_text(&price, "Lumen", &json!({}), false),
            "$1.00 for Lumen, default length, default resolution."
        );
        assert_eq!(
            card_text(
                &price,
                "Lumen",
                &json!({"duration": "8s", "resolution": ""}),
                false
            ),
            "$1.00 for Lumen, 8s, default resolution."
        );
    }

    #[test]
    fn card_text_reads_avatar_frames_as_seconds() {
        let price = quote(QuoteStatus::Exact, "1.00", None);
        assert_eq!(
            card_text(
                &price,
                "Avatar",
                &json!({"num_frames": 200, "duration": 9}),
                false
            ),
            "$1.00 for Avatar, 8s, default resolution."
        );
        assert_eq!(card_seconds(&json!({"num_frames": 25})), "1s");
        assert_eq!(seconds(&json!({"num_frames": 312})), "12s");
        assert_eq!(card_seconds(&json!({"num_frames": 0, "duration": 3})), "3s");
        assert_eq!(card_seconds(&json!({"duration": 8.5})), "default length");
        assert_eq!(card_seconds(&json!({"duration": 0})), "default length");
    }

    #[test]
    fn card_text_names_an_upscale_and_notes_a_separate_one() {
        let price = quote(QuoteStatus::UpTo, "1.004", Some("5"));
        assert_eq!(
            card_text(&price, "SeedVR2", &json!({"upscale_factor": 2}), true),
            "Up to $1.01 for 2x upscale of the finished clip (SeedVR2).\nYou have $5.00 left."
        );
        assert_eq!(
            card_text_with_job(
                &quote(QuoteStatus::Exact, "2.00", None),
                "Veo 3.1",
                &arguments(),
                false,
                true
            ),
            "$2.00 for Veo 3.1, 8s, 1080p.\nThe upscale is priced separately when the clip is ready."
        );
    }

    #[test]
    fn endpoint_label_prefers_a_unique_family_display_name() {
        let families = [
            VideoFamilyEndpoints::new("veo", "Veo 3.1", &["fal-ai/veo3", "shared"]),
            VideoFamilyEndpoints::new("other", "Other family", &["shared"]),
        ];
        assert_eq!(endpoint_label("fal-ai/veo3", &families), "Veo 3.1");
        assert_eq!(endpoint_label("shared", &families), "shared");
        assert_eq!(endpoint_label("unknown", &families), "unknown");
        assert_eq!(
            endpoint_owners("shared", &families),
            BTreeSet::from(["other", "veo"])
        );
    }

    // ------------------------------------------------------------ card kinds

    #[test]
    fn approval_kind_recognizes_spend_and_defaults_unknown_to_command() {
        assert_eq!(ApprovalKind::from_wire(Some("spend")), ApprovalKind::Spend);
        assert_eq!(
            ApprovalKind::from_wire(Some("schedule")),
            ApprovalKind::Schedule
        );
        assert_eq!(ApprovalKind::from_wire(None), ApprovalKind::Command);
        assert_eq!(
            approval_kind_fields(Some(&json!({"kind": "spend", "effect": {"x": 1}}))),
            ApprovalKind::Spend
        );
        assert_eq!(
            approval_kind_fields(Some(&json!({"kind": "mystery"}))),
            ApprovalKind::Command
        );
    }

    #[test]
    fn spend_is_a_turn_approval_and_a_prose_approval() {
        assert!(is_spend_approval(ApprovalKind::Spend));
        for kind in [
            ApprovalKind::Command,
            ApprovalKind::Schedule,
            ApprovalKind::ScheduleEdit,
            ApprovalKind::Spend,
        ] {
            assert!(is_turn_approval(kind), "{kind:?}");
        }
        for kind in [ApprovalKind::Access, ApprovalKind::Network] {
            assert!(!is_turn_approval(kind), "{kind:?}");
        }
        for kind in PROSE_KINDS {
            assert!(is_prose_kind(kind), "{kind:?}");
        }
        assert!(is_prose_kind(ApprovalKind::Spend));
        assert!(!is_prose_kind(ApprovalKind::Command));
        assert!(is_prose_wire_kind(Some("spend")));
        assert!(!is_prose_wire_kind(None));
        assert_eq!(ApprovalKind::Spend.header_key(), Some("spend"));
        assert_eq!(ApprovalKind::Command.header_key(), None);
    }

    #[test]
    fn spend_card_omits_the_synthetic_command_and_uses_prose() {
        let (kind, body) = kind_and_body(
            ApprovalKind::Spend,
            "<video_generate> ...",
            "$2.58 for Veo 3.1.",
        );
        assert_eq!(kind, ApprovalKind::Spend);
        assert_eq!(body, "$2.58 for Veo 3.1.");
        assert_eq!(
            approval_card_command(ApprovalKind::Spend, "<video_generate> (start a paid video)"),
            None
        );
        assert_eq!(
            approval_card_command(ApprovalKind::Command, "echo hello"),
            Some("echo hello")
        );
    }

    #[test]
    fn prose_cards_use_the_neutral_expiry_and_skip_flagged_copy() {
        assert_eq!(
            approval_expired_text(ApprovalKind::Spend, "command expired", "neutral expired"),
            "neutral expired"
        );
        assert_eq!(
            approval_expired_text(ApprovalKind::Command, "command expired", "neutral expired"),
            "command expired"
        );
        assert_eq!(
            timeout_reason(ApprovalKind::Spend, Some("$2.58"), "flagged"),
            ""
        );
        assert_eq!(
            timeout_reason(ApprovalKind::Command, Some(""), "flagged"),
            "flagged"
        );
        assert_eq!(
            timeout_reason(ApprovalKind::Command, Some("why"), "flagged"),
            "why"
        );
    }

    #[test]
    fn answered_spend_card_names_the_paid_video_once() {
        let description = "$2.58 for Veo 3.1, 8s, 1080p.";
        let line = spend_answered_line(description);
        assert_eq!(line, "Paid video: $2.58 for Veo 3.1, 8s, 1080p.");
        assert_eq!(line.matches("Paid video").count(), 1);
        assert!(!line.contains(SPEND_CARD_TITLE));
        assert_eq!(
            answered_card_line(ApprovalKind::Command, "Paid video", description),
            description
        );
    }

    #[test]
    fn spend_copy_keeps_the_expected_terminal_and_timeout_words() {
        assert_eq!(SPEND_CARD_COPY.title, "Start this paid video?");
        assert_eq!(SPEND_CARD_COPY.terminal_label, "Paid video");
        assert_eq!(
            SPEND_CARD_COPY.notification_title,
            "Hermes wants to start a paid video"
        );
        assert!(SPEND_CARD_COPY.timed_out_system_line.contains('\u{2014}'));
        assert!(
            SPEND_CARD_COPY
                .timed_out_system_line
                .contains("nothing was charged")
        );
        assert_eq!(SPEND_HEADER_KEY, "approval.spend_header");
        assert_eq!(SPEND_TERMINAL_LABEL_KEY, "cli.approval.spend_label");
    }

    #[test]
    fn unwatched_local_job_cards_are_withdrawn_for_schedule_and_spend() {
        for kind in [ApprovalKind::Schedule, ApprovalKind::Spend] {
            assert!(should_withdraw_unwatched_job_card(kind, true, false, false));
        }
        assert!(!should_withdraw_unwatched_job_card(
            ApprovalKind::Command,
            true,
            false,
            false
        ));
        assert!(!should_withdraw_unwatched_job_card(
            ApprovalKind::Spend,
            false,
            false,
            false
        ));
        assert!(!should_withdraw_unwatched_job_card(
            ApprovalKind::Spend,
            true,
            true,
            false
        ));
        assert!(!should_withdraw_unwatched_job_card(
            ApprovalKind::Spend,
            true,
            false,
            true
        ));
    }

    // -------------------------------------------------------------- the gate

    #[test]
    fn nobody_to_ask_covers_skip_unwatched_and_auto_deny_presence() {
        assert!(
            SpendGate {
                schedule_cards_skipped: true,
                ..human_gate()
            }
            .nobody_to_ask()
        );
        assert!(
            SpendGate {
                unwatched_local_turn: true,
                ..human_gate()
            }
            .nobody_to_ask()
        );
        assert!(
            SpendGate {
                callback: ApprovalCallback::AutomaticDeny,
                ..SpendGate::default()
            }
            .nobody_to_ask()
        );
        assert!(
            !SpendGate {
                callback: ApprovalCallback::AutomaticDeny,
                is_gateway: true,
                ..SpendGate::default()
            }
            .nobody_to_ask()
        );
        assert!(
            !SpendGate {
                callback: ApprovalCallback::AutomaticDeny,
                is_ask: true,
                ..SpendGate::default()
            }
            .nobody_to_ask()
        );
        assert!(!human_gate().nobody_to_ask());
    }

    #[test]
    fn bypass_modes_and_unwatched_turns_skip_the_card() {
        assert!(ApprovalMode::Ask.should_ask_for_test());
        assert!(!ApprovalMode::Yolo.should_ask_for_test());
        assert!(!ApprovalMode::Off.should_ask_for_test());
        assert!(
            !SpendGate {
                mode: ApprovalMode::Yolo,
                ..human_gate()
            }
            .should_ask()
        );
        assert!(
            !SpendGate {
                mode: ApprovalMode::Off,
                ..human_gate()
            }
            .should_ask()
        );
        assert!(
            !SpendGate {
                schedule_cards_skipped: true,
                ..human_gate()
            }
            .should_ask()
        );
        assert!(
            !SpendGate {
                unwatched_local_turn: true,
                ..human_gate()
            }
            .should_ask()
        );
        assert!(human_gate().should_ask());
    }

    trait AskForTest {
        fn should_ask_for_test(self) -> bool;
    }

    impl AskForTest for ApprovalMode {
        fn should_ask_for_test(self) -> bool {
            !self.bypass_honoured()
        }
    }

    #[test]
    fn ask_spend_builds_a_once_only_paid_job_card() {
        let gate = human_gate();
        let result = ask_spend(
            &gate,
            SPEND_DISPLAY_TARGET,
            "$2.58 for Veo 3.1.",
            |prompt| {
                assert_eq!(prompt.command, SPEND_DISPLAY_TARGET);
                assert_eq!(prompt.description, "$2.58 for Veo 3.1.");
                assert_eq!(prompt.pattern_key, SPEND_PATTERN_KEY);
                assert_eq!(prompt.pattern_keys, vec![SPEND_PATTERN_KEY]);
                assert_eq!(prompt.session_key, "session-1");
                assert_eq!(prompt.kind, ApprovalKind::Spend);
                assert_eq!(prompt.kind.as_str(), "spend");
                assert!(prompt.once_only);
                assert!(!prompt.allow_permanent);
                assert!(!prompt.allow_session);
                assert!(!prompt.is_storable());
                SpendResult::once()
            },
        );
        assert_eq!(result, Some(SpendResult::once()));
    }

    #[test]
    fn ask_spend_skips_the_callback_when_no_person_can_answer() {
        for gate in [
            SpendGate {
                mode: ApprovalMode::Yolo,
                ..human_gate()
            },
            SpendGate {
                mode: ApprovalMode::Off,
                ..human_gate()
            },
            SpendGate {
                schedule_cards_skipped: true,
                ..human_gate()
            },
            SpendGate {
                unwatched_local_turn: true,
                ..human_gate()
            },
        ] {
            let called = Cell::new(false);
            let result = ask_spend(&gate, SPEND_DISPLAY_TARGET, "$9.00 for Lumen.", |_| {
                called.set(true);
                SpendResult::once()
            });
            assert_eq!(result, None);
            assert!(!called.get());
        }
    }

    #[test]
    fn ask_spend_turns_an_unwatched_withdrawal_into_no_card() {
        let gate = human_gate();
        let withdrawn = ask_spend(&gate, SPEND_DISPLAY_TARGET, "$9.00", |_| {
            SpendResult::cancelled(format!("the owner withdrew this card ({UNWATCHED_CAUSE})"))
        });
        assert_eq!(withdrawn, None);

        let ordinary = ask_spend(&gate, SPEND_DISPLAY_TARGET, "$9.00", |_| {
            SpendResult::cancelled("the user pressed Stop")
        });
        assert!(ordinary.is_some());
        assert_eq!(
            ordinary.map(|result| result.outcome),
            Some(SpendOutcome::Cancelled)
        );
    }

    #[test]
    fn ask_spend_propagates_denial_and_timeout() {
        let gate = human_gate();
        let denied = ask_spend(&gate, SPEND_DISPLAY_TARGET, "$9.00", |_| {
            SpendResult::denied(Some("too much".to_owned()))
        });
        assert_eq!(
            denied,
            Some(SpendResult::denied(Some("too much".to_owned())))
        );
        let timed_out = ask_spend(&gate, SPEND_DISPLAY_TARGET, "$9.00", |_| {
            SpendResult::timeout()
        });
        assert_eq!(timed_out, Some(SpendResult::timeout()));
    }

    // ---------------------------------------------------------- authorization

    #[test]
    fn authorize_asks_only_at_the_threshold_or_when_the_price_is_unknown() {
        let args = arguments();
        let card = CardDetails {
            name: "Veo 3.1",
            arguments: &args,
            is_upscale: false,
        };

        let below = quote(QuoteStatus::Exact, "0.99", None);
        let called = Cell::new(false);
        let mut job = PricedJob::new(false);
        let result = authorize(
            Some(below),
            card,
            Some(&mut job),
            StopState::default(),
            |_| {
                called.set(true);
                Some(SpendResult::once())
            },
        );
        assert_eq!(result, Ok(()));
        assert!(!called.get());
        assert_eq!(
            job.price(PriceKey::Price).map(Quote::text),
            Some("$0.99".to_owned())
        );

        for price in [quote(QuoteStatus::Exact, "1.00", None), Quote::unknown()] {
            let called = Cell::new(false);
            let mut job = PricedJob::new(false);
            let result = authorize(
                Some(price),
                card,
                Some(&mut job),
                StopState::default(),
                |_| {
                    called.set(true);
                    Some(SpendResult::once())
                },
            );
            assert_eq!(result, Ok(()));
            assert!(called.get());
        }
    }

    #[test]
    fn authorize_builds_exact_denial_timeout_and_reason_messages() {
        let args = arguments();
        let card = CardDetails {
            name: "Veo 3.1",
            arguments: &args,
            is_upscale: false,
        };
        let price = quote(QuoteStatus::Exact, "2.58", None);
        let denied = authorize(
            Some(price.clone()),
            card,
            None,
            StopState::default(),
            |_| Some(SpendResult::denied(None)),
        )
        .unwrap_err();
        assert_eq!(
            denied.message,
            "The user said no to this price ($2.58), so it was not started and nothing was charged. Do not retry it or start another version unless the user asks."
        );

        let timed_out = authorize(
            Some(price.clone()),
            card,
            None,
            StopState::default(),
            |_| Some(SpendResult::timeout()),
        )
        .unwrap_err();
        assert!(
            timed_out
                .message
                .starts_with("The user did not answer the price question in time ($2.58)")
        );

        let reasoned = authorize(Some(price), card, None, StopState::default(), |_| {
            Some(SpendResult::denied(Some("use the cheaper one".to_owned())))
        })
        .unwrap_err();
        assert!(
            reasoned
                .message
                .contains("Their reason: \"use the cheaper one\".")
        );

        let unknown = authorize(
            Some(Quote::unknown()),
            card,
            None,
            StopState::default(),
            |_| Some(SpendResult::denied(None)),
        )
        .unwrap_err();
        assert!(
            unknown
                .message
                .starts_with("The user said no to this price (price unknown)")
        );
    }

    #[test]
    fn authorize_allows_once_and_never_stores_it_for_a_later_job() {
        let gate = human_gate();
        let args = arguments();
        let card = CardDetails {
            name: "Veo 3.1",
            arguments: &args,
            is_upscale: false,
        };
        let price = quote(QuoteStatus::Exact, "2.58", None);
        for _ in 0..2 {
            let mut asked = 0;
            let result = authorize(
                Some(price.clone()),
                card,
                None,
                StopState::default(),
                |description| {
                    asked += 1;
                    ask_spend(&gate, SPEND_DISPLAY_TARGET, description, |_| {
                        SpendResult::once()
                    })
                },
            );
            assert_eq!(result, Ok(()));
            assert_eq!(asked, 1);
        }
    }

    #[test]
    fn authorize_records_normal_and_upscale_prices_separately() {
        let mut job = PricedJob::new(true);
        let base_args = arguments();
        let base_card = CardDetails {
            name: "Veo 3.1",
            arguments: &base_args,
            is_upscale: false,
        };
        authorize(
            Some(quote(QuoteStatus::Exact, "2.58", Some("18"))),
            base_card,
            Some(&mut job),
            StopState::default(),
            |_| None,
        )
        .unwrap();
        let upscale_args = json!({"upscale_factor": 2});
        let upscale_card = CardDetails {
            name: "SeedVR2",
            arguments: &upscale_args,
            is_upscale: true,
        };
        authorize(
            Some(quote(QuoteStatus::Exact, "1.00", None)),
            upscale_card,
            Some(&mut job),
            StopState::default(),
            |_| None,
        )
        .unwrap();
        assert_eq!(
            job.price(PriceKey::Price).map(Quote::text),
            Some("$2.58".to_owned())
        );
        assert_eq!(
            job.price(PriceKey::UpscalePrice).map(Quote::text),
            Some("$1.00".to_owned())
        );
    }

    #[test]
    fn authorize_skips_pricing_when_the_gateway_has_no_route() {
        let called = Cell::new(false);
        let result = authorize(
            None,
            CardDetails {
                name: "Veo 3.1",
                arguments: &arguments(),
                is_upscale: false,
            },
            None,
            StopState::default(),
            |_| {
                called.set(true);
                Some(SpendResult::denied(None))
            },
        );
        assert_eq!(result, Ok(()));
        assert!(!called.get());
    }

    #[test]
    fn a_stop_after_the_lookup_starts_nothing_even_below_the_threshold() {
        let called = Cell::new(false);
        let mut job = PricedJob::new(false);
        let result = authorize(
            Some(quote(QuoteStatus::Exact, "0.42", None)),
            CardDetails {
                name: "Veo 3.1",
                arguments: &arguments(),
                is_upscale: false,
            },
            Some(&mut job),
            StopState {
                interrupted: false,
                call_abandoned: true,
            },
            |_| {
                called.set(true);
                None
            },
        );
        let declined = result.unwrap_err();
        assert_eq!(declined, Declined::stopped());
        assert!(!called.get());
        assert_eq!(
            job.price(PriceKey::Price).map(Quote::text),
            Some("$0.42".to_owned())
        );
    }

    #[test]
    fn a_stop_after_an_approved_answer_still_starts_nothing() {
        let result = authorize(
            Some(quote(QuoteStatus::Exact, "2.58", None)),
            CardDetails {
                name: "Veo 3.1",
                arguments: &arguments(),
                is_upscale: false,
            },
            None,
            StopState {
                interrupted: true,
                call_abandoned: false,
            },
            |_| Some(SpendResult::once()),
        );
        assert_eq!(result.unwrap_err(), Declined::stopped());
    }

    #[test]
    fn a_stop_without_a_price_route_still_starts_nothing() {
        let result = authorize(
            None,
            CardDetails {
                name: "Veo 3.1",
                arguments: &arguments(),
                is_upscale: false,
            },
            None,
            StopState {
                interrupted: true,
                call_abandoned: true,
            },
            |_| None,
        );
        assert_eq!(result.unwrap_err(), Declined::stopped());
    }

    #[test]
    fn gateway_lookup_after_the_answer_keeps_the_original_as_fallback() {
        let original = PriceGateway::new("https://old.invalid");
        let refreshed = PriceGateway::new("https://new.invalid");
        assert_eq!(
            gateway_after_decision(Some(&original), Some(&refreshed)),
            Some(&refreshed)
        );
        assert_eq!(
            gateway_after_decision(Some(&original), None),
            Some(&original)
        );
        assert_eq!(gateway_after_decision(None, Some(&refreshed)), None);
        assert_eq!(gateway_after_decision(None, None), None);
    }

    // --------------------------------------------------------- priced results

    #[test]
    fn a_declined_upscale_keeps_the_clip_and_removes_its_price() {
        let mut job = PricedJob::new(true);
        job.record(
            PriceKey::Price,
            quote(QuoteStatus::Exact, "2.58", Some("18")),
        );
        job.record(
            PriceKey::UpscalePrice,
            quote(QuoteStatus::Exact, "1.00", None),
        );
        let declined = Declined::new(
            "The user said no to the upscale.",
            SpendResult::denied(None),
        );
        decline_upscale(&mut job, &declined);
        assert_eq!(
            job.upscale_declined.as_deref(),
            Some("The user said no to the upscale.")
        );
        assert_eq!(job.price(PriceKey::UpscalePrice), None);
        assert!(job.price(PriceKey::Price).is_some());

        let result = job.enrich_success(json!({
            "success": true,
            "video": "https://example.invalid/clip.mp4"
        }));
        assert_eq!(result["price"], "$2.58");
        assert_eq!(result["balance_before"], "$18.00");
        assert_eq!(
            result["upscale_declined"],
            "The user said no to the upscale."
        );
        assert_eq!(result.get("upscale_price"), None);
    }

    #[test]
    fn a_successful_result_names_every_price_and_the_first_balance() {
        let mut job = PricedJob::new(true);
        job.record(PriceKey::Price, quote(QuoteStatus::Exact, "2.58", None));
        job.record(
            PriceKey::UpscalePrice,
            quote(QuoteStatus::UpTo, "1.004", Some("5")),
        );
        let result = job.enrich_success(json!({"success": true, "price": "stale"}));
        assert_eq!(result["success"], true);
        assert_eq!(result["price"], "$2.58");
        assert_eq!(result["upscale_price"], "up to $1.01");
        assert_eq!(result["balance_before"], "$5.00");
    }

    #[test]
    fn a_failed_result_is_returned_unchanged() {
        let mut job = PricedJob::new(false);
        job.record(
            PriceKey::Price,
            quote(QuoteStatus::Exact, "2.58", Some("18")),
        );
        let failed = json!({"success": false, "error": "provider failed"});
        assert_eq!(job.enrich_success(failed.clone()), failed);
        assert_eq!(
            job.enrich_success(json!({"no_success_field": true})),
            json!({"no_success_field": true})
        );
    }

    #[test]
    fn a_declined_result_is_structured_and_never_names_a_price() {
        let mut result = SpendResult::denied(None);
        result.user_summary = Some("The paid video was not started.".to_owned());
        let declined = Declined::for_price(&quote(QuoteStatus::Exact, "2.58", None), result);
        let value = declined_result(&declined, "a fox in snow", Some("veo3.1"));
        assert_eq!(value["success"], false);
        assert_eq!(value["declined"], true);
        assert_eq!(value["error_type"], "user_declined");
        assert_eq!(value["provider"], "fal");
        assert_eq!(value["model"], "veo3.1");
        assert_eq!(value["prompt"], "a fox in snow");
        assert_eq!(value["user_summary"], "The paid video was not started.");
        assert_eq!(value.get("price"), None);
        assert!(
            value["error"]
                .as_str()
                .is_some_and(|text| text.contains("$2.58"))
        );
    }

    #[test]
    fn priced_wrapper_enriches_success_and_converts_decline_to_a_result() {
        let success = priced(false, "a fox in snow", Some("veo3.1"), |job| {
            job.record(
                PriceKey::Price,
                quote(QuoteStatus::Exact, "0.99", Some("5")),
            );
            PricedAttempt::Result(json!({"success": true, "video": "clip"}))
        });
        let PricedAttempt::Result(success) = success else {
            panic!("expected a result");
        };
        assert_eq!(success["price"], "$0.99");
        assert_eq!(success["balance_before"], "$5.00");

        let declined = priced(false, "a fox in snow", Some("veo3.1"), |_| {
            PricedAttempt::Declined(Declined::new("declined", SpendResult::denied(None)))
        });
        let PricedAttempt::Result(declined) = declined else {
            panic!("expected a result");
        };
        assert_eq!(declined["success"], false);
        assert_eq!(declined["declined"], true);
        assert_eq!(declined["model"], "veo3.1");
    }

    // ------------------------------------------------ end-to-end scenarios

    fn price_args() -> Value {
        json!({"duration": 8, "resolution": "1080p"})
    }

    fn simulate_generate(
        estimate_status: u16,
        estimate_body: Value,
        gate: &SpendGate,
        answer: SpendResult,
        stop_after_lookup: StopState,
        cards: &mut Vec<SpendPrompt>,
        priced_bodies: &mut Vec<Value>,
        submitted_bodies: &mut Vec<Value>,
    ) -> Value {
        let gateway = PriceGateway::new("http://127.0.0.1:9000");
        let args = price_args();
        let quote_result = super::quote("fal-ai/veo3", &args, Some(&gateway), |request| {
            priced_bodies.push(request.body.clone());
            EstimateResponse::json(estimate_status, estimate_body.clone())
        });
        let mut job = PricedJob::new(false);
        let authorization = authorize(
            quote_result,
            CardDetails {
                name: "Veo 3.1",
                arguments: &args,
                is_upscale: false,
            },
            Some(&mut job),
            stop_after_lookup,
            |description| {
                ask_spend(gate, SPEND_DISPLAY_TARGET, description, |prompt| {
                    cards.push(prompt.clone());
                    answer.clone()
                })
            },
        );
        if let Err(declined) = authorization {
            return declined_result(&declined, "a fox in snow", Some("veo3.1"));
        }
        let body = priced_bodies.last().cloned().unwrap_or(Value::Null);
        submitted_bodies.push(body);
        job.enrich_success(json!({
            "success": true,
            "video": "https://example.invalid/clip.mp4"
        }))
    }

    #[test]
    fn an_expensive_or_unpriced_video_starts_only_after_a_yes() {
        let cases = [
            (
                200,
                json!({"status": "exact", "cost_usd": "2.58", "remaining_usd": "18.2"}),
                "$2.58 for Veo 3.1, 8s, 1080p.",
            ),
            (
                200,
                json!({"status": "approximate", "cost_usd": "13.02", "remaining_usd": null}),
                "About $13 for Veo 3.1, 8s, 1080p.",
            ),
            (
                200,
                json!({"status": "up_to", "cost_usd": "15.911", "remaining_usd": null}),
                "Up to $15.92 for Veo 3.1, 8s, 1080p.",
            ),
            (
                200,
                json!({"status": "unavailable", "cost_usd": null, "remaining_usd": null}),
                "Price unknown: Veo 3.1, 8s, 1080p.",
            ),
            (503, json!({}), "Price unknown: Veo 3.1, 8s, 1080p."),
        ];
        for (status, body, first_line) in cases {
            let gate = human_gate();
            let mut cards = Vec::new();
            let mut priced = Vec::new();
            let mut submitted = Vec::new();
            let declined = simulate_generate(
                status,
                body.clone(),
                &gate,
                SpendResult::denied(None),
                StopState::default(),
                &mut cards,
                &mut priced,
                &mut submitted,
            );
            assert_eq!(declined["declined"], true);
            assert_eq!(declined["success"], false);
            assert_eq!(submitted.len(), 0);
            assert_eq!(cards.len(), 1);

            let first_lines: Vec<_> = cards
                .iter()
                .filter_map(|card| card.description.lines().next())
                .collect();
            assert_eq!(first_lines, vec![first_line]);
            assert!(cards.iter().all(|card| card.kind == ApprovalKind::Spend
                && !card.is_storable()
                && card.once_only));

            let success = simulate_generate(
                status,
                body,
                &gate,
                SpendResult::once(),
                StopState::default(),
                &mut cards,
                &mut priced,
                &mut submitted,
            );
            assert_eq!(success["success"], true);
            assert_eq!(cards.len(), 2);
            assert_eq!(submitted.len(), 1);
            assert_eq!(Some(&submitted[0]), priced.get(1));

            let _third = simulate_generate(
                status,
                json!({"status": "exact", "cost_usd": "2.58"}),
                &gate,
                SpendResult::once(),
                StopState::default(),
                &mut cards,
                &mut priced,
                &mut submitted,
            );
            assert_eq!(cards.len(), 3);
        }
    }

    #[test]
    fn a_below_dollar_video_skips_the_card_and_names_its_price() {
        let gate = human_gate();
        let mut cards = Vec::new();
        let mut priced = Vec::new();
        let mut submitted = Vec::new();
        let result = simulate_generate(
            200,
            json!({"status": "exact", "cost_usd": "0.99", "remaining_usd": "5"}),
            &gate,
            SpendResult::once(),
            StopState::default(),
            &mut cards,
            &mut priced,
            &mut submitted,
        );
        assert_eq!(result["price"], "$0.99");
        assert_eq!(result["balance_before"], "$5.00");
        assert_eq!(cards.len(), 0);
        assert_eq!(submitted.len(), 1);
    }

    #[test]
    fn an_old_gateway_and_unwatched_turns_start_as_before() {
        let gate = human_gate();
        let mut cards = Vec::new();
        let mut priced = Vec::new();
        let mut submitted = Vec::new();
        let no_route = simulate_generate(
            404,
            json!({}),
            &gate,
            SpendResult::denied(None),
            StopState::default(),
            &mut cards,
            &mut priced,
            &mut submitted,
        );
        assert_eq!(no_route["success"], true);
        assert_eq!(no_route.get("price"), None);
        assert_eq!(cards.len(), 0);
        assert_eq!(submitted.len(), 1);

        let mut watched = Vec::new();
        let mut watched_priced = Vec::new();
        let mut watched_submitted = Vec::new();
        let unattended = simulate_generate(
            200,
            json!({"status": "exact", "cost_usd": "9", "remaining_usd": "5"}),
            &SpendGate {
                schedule_cards_skipped: true,
                ..human_gate()
            },
            SpendResult::denied(None),
            StopState::default(),
            &mut watched,
            &mut watched_priced,
            &mut watched_submitted,
        );
        assert_eq!(unattended["success"], true);
        assert_eq!(unattended["price"], "$9.00");
        assert_eq!(unattended["balance_before"], "$5.00");
        assert_eq!(watched.len(), 0);
        assert_eq!(watched_submitted.len(), 1);
    }

    #[test]
    fn a_call_stopped_while_the_price_is_looked_up_starts_nothing() {
        let gate = human_gate();
        let mut cards = Vec::new();
        let mut priced = Vec::new();
        let mut submitted = Vec::new();
        let result = simulate_generate(
            200,
            json!({"status": "exact", "cost_usd": "0.42", "remaining_usd": null}),
            &gate,
            SpendResult::once(),
            StopState {
                interrupted: false,
                call_abandoned: true,
            },
            &mut cards,
            &mut priced,
            &mut submitted,
        );
        assert_eq!(result["success"], false);
        assert_eq!(result["declined"], true);
        assert!(
            result["error"]
                .as_str()
                .is_some_and(|text| text.contains("Stopped before the video started"))
        );
        assert_eq!(priced.len(), 1);
        assert_eq!(submitted.len(), 0);
        assert_eq!(cards.len(), 0);
    }

    #[test]
    fn a_card_withdrawn_because_nobody_is_in_the_chat_starts_the_video() {
        let gate = human_gate();
        let mut cards = Vec::new();
        let mut priced = Vec::new();
        let mut submitted = Vec::new();
        let result = simulate_generate(
            200,
            json!({"status": "exact", "cost_usd": "9", "remaining_usd": null}),
            &gate,
            SpendResult::cancelled(format!("withdrawn: {UNWATCHED_CAUSE}")),
            StopState::default(),
            &mut cards,
            &mut priced,
            &mut submitted,
        );
        assert_eq!(result["success"], true);
        assert_eq!(result["price"], "$9.00");
        assert_eq!(cards.len(), 1);
        assert_eq!(cards[0].kind, ApprovalKind::Spend);
        assert_eq!(submitted.len(), 1);
    }

    #[test]
    fn one_yes_covers_a_submit_and_its_retry_but_not_a_later_job() {
        let gate = human_gate();
        let args = price_args();
        let gateway = PriceGateway::new("http://127.0.0.1:9000");
        let mut priced_bodies = Vec::new();
        let estimate = super::quote("fal-ai/veo3", &args, Some(&gateway), |request| {
            priced_bodies.push(request.body.clone());
            EstimateResponse::json(200, json!({"status": "exact", "cost_usd": "2.58"}))
        });
        let mut job = PricedJob::new(false);
        let mut cards = Vec::new();
        let authorization = authorize(
            estimate,
            CardDetails {
                name: "Veo 3.1",
                arguments: &args,
                is_upscale: false,
            },
            Some(&mut job),
            StopState::default(),
            |description| {
                ask_spend(&gate, SPEND_DISPLAY_TARGET, description, |prompt| {
                    cards.push(prompt.clone());
                    SpendResult::once()
                })
            },
        );
        assert_eq!(authorization, Ok(()));
        assert_eq!(priced_bodies.len(), 1);
        let first_submit = priced_bodies[0].clone();
        let retry_submit = first_submit.clone();
        assert_eq!(first_submit, retry_submit);
        assert_eq!(cards.len(), 1);

        let later = authorize(
            Some(quote(QuoteStatus::Exact, "2.58", None)),
            CardDetails {
                name: "Veo 3.1",
                arguments: &args,
                is_upscale: false,
            },
            None,
            StopState::default(),
            |description| {
                ask_spend(&gate, SPEND_DISPLAY_TARGET, description, |prompt| {
                    cards.push(prompt.clone());
                    SpendResult::once()
                })
            },
        );
        assert_eq!(later, Ok(()));
        assert_eq!(cards.len(), 2);
    }

    #[test]
    fn a_failed_submission_after_pricing_does_not_name_a_price() {
        let gate = human_gate();
        let mut cards = Vec::new();
        let mut priced = Vec::new();
        let mut submitted = Vec::new();
        let result = simulate_generate(
            200,
            json!({"status": "exact", "cost_usd": "0.50", "remaining_usd": null}),
            &gate,
            SpendResult::once(),
            StopState::default(),
            &mut cards,
            &mut priced,
            &mut submitted,
        );
        assert_eq!(result["price"], "$0.50");
        let failed = PricedJob::new(false).enrich_success(json!({
            "success": false,
            "error": "provider failed"
        }));
        assert_eq!(failed.get("price"), None);
    }
}
