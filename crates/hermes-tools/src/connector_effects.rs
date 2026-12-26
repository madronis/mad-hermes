//! Effect dispositions for connector calls that may have reached the app.
//!
//! A connector call that left this process can change state remotely even when
//! no reply comes back. Recording that uncertainty on the saved result row lets
//! resume, answer-only continuation, and replay treat the call as unfinished
//! instead of complete, because every consumer already reads
//! `effect_disposition == "unknown"`.
//!
//! A call the app already ran whose output only failed to be saved here also
//! carries the bounded do-not-repeat hint, and it is never offered again
//! automatically: every repair a plain failure would suggest means running the
//! call a second time.

#![forbid(unsafe_code)]

use hermes_core::SecretScope;
use hermes_security::Redactor;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Largest byte length of a recovery hint attached to a failed call.
pub const MAX_EFFECT_HINT_BYTES: usize = 240;

/// Largest byte length of one call name recorded in dispatch facts.
pub const MAX_EFFECT_CALL_NAME_BYTES: usize = 128;

/// Maximum number of distinct call names a dispatch-fact collector retains.
pub const MAX_RECORDED_EFFECT_CALLS: usize = 64;

/// Recovery hint for a call the app ran whose output could not be saved here.
pub const RAN_OUTPUT_NOT_SAVED_HINT: &str =
    "The call already ran in the app; only saving its output here failed. Do not repeat the call.";

/// Recovery hint for a call that may have run before its reply was lost.
pub const MAY_HAVE_RUN_HINT: &str = "The call may already have run in the app. Do not repeat it; check its effect with a read first.";

/// Whether one connector call is known to have run.
///
/// [`EffectDisposition::Unknown`] is the canonical wire spelling `unknown`
/// already consumed as an unfinished result; only an executed call whose output
/// was not saved refuses an automatic re-offer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectDisposition {
    /// The call completed and its output was saved.
    Confirmed,
    /// The call may have run with no saved output proving how it ended.
    Unknown,
    /// No transmission of the call ever left this process.
    NotRun,
}

impl EffectDisposition {
    /// Stable wire spelling persisted beside the result row.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Confirmed => "confirmed",
            Self::Unknown => "unknown",
            Self::NotRun => "not_run",
        }
    }

    /// Parse a persisted wire spelling; unknown spellings stay unclassified.
    #[must_use]
    pub fn from_wire(value: &str) -> Option<Self> {
        match value {
            "confirmed" => Some(Self::Confirmed),
            "unknown" => Some(Self::Unknown),
            "not_run" => Some(Self::NotRun),
            _ => None,
        }
    }

    /// Whether the call may have changed state remotely.
    #[must_use]
    pub const fn is_unknown(self) -> bool {
        matches!(self, Self::Unknown)
    }

    /// Whether the call is proven to have completed with saved output.
    #[must_use]
    pub const fn is_confirmed(self) -> bool {
        matches!(self, Self::Confirmed)
    }

    /// Whether the call is proven never to have left this process.
    #[must_use]
    pub const fn is_not_run(self) -> bool {
        matches!(self, Self::NotRun)
    }
}

/// What one connector call demonstrably did before it ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallEvidence {
    /// Whether the call left this process toward the app.
    pub dispatched: bool,
    /// Whether the app's reply reached this process.
    pub reply_received: bool,
    /// Whether the reply's output was saved; implies `reply_received`.
    pub output_saved: bool,
}

impl CallEvidence {
    /// No transmission ever left this process.
    #[must_use]
    pub const fn planned() -> Self {
        Self {
            dispatched: false,
            reply_received: false,
            output_saved: false,
        }
    }

    /// The call left this process and no reply arrived.
    #[must_use]
    pub const fn sent() -> Self {
        Self {
            dispatched: true,
            reply_received: false,
            output_saved: false,
        }
    }

    /// The app replied, but its output was not saved here.
    #[must_use]
    pub const fn replied() -> Self {
        Self {
            dispatched: true,
            reply_received: true,
            output_saved: false,
        }
    }

    /// The call completed and its output was saved.
    #[must_use]
    pub const fn saved() -> Self {
        Self {
            dispatched: true,
            reply_received: true,
            output_saved: true,
        }
    }

    /// Disposition implied by this evidence.
    #[must_use]
    pub const fn disposition(self) -> EffectDisposition {
        if !self.dispatched {
            EffectDisposition::NotRun
        } else if self.output_saved {
            EffectDisposition::Confirmed
        } else {
            EffectDisposition::Unknown
        }
    }

    /// Whether an automatic re-offer must be refused.
    ///
    /// The app already ran this call; a repair the failure suggests (a target,
    /// a permitted path, a name) would run it a second time.
    #[must_use]
    pub const fn refuses_automatic_reoffer(self) -> bool {
        self.dispatched && !self.output_saved
    }
}

/// How one connector call failed, before any saved row is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnectorCallFailure {
    /// Refused before any byte left this process.
    NotSent,
    /// The request left and no reply arrived before the deadline.
    Timeout,
    /// The request left and the connection ended before a reply.
    TransportDisconnected,
    /// The app replied and ran the call, but its output could not be saved.
    OutputNotSaved,
}

impl ConnectorCallFailure {
    /// Whether the call may already have executed in the app.
    #[must_use]
    pub const fn may_have_executed(self) -> bool {
        !matches!(self, Self::NotSent)
    }

    /// Evidence this failure leaves behind.
    #[must_use]
    pub const fn evidence(self) -> CallEvidence {
        match self {
            Self::NotSent => CallEvidence::planned(),
            Self::Timeout | Self::TransportDisconnected => CallEvidence::sent(),
            Self::OutputNotSaved => CallEvidence::replied(),
        }
    }

    /// Disposition this failure stamps on the saved row.
    #[must_use]
    pub const fn disposition(self) -> EffectDisposition {
        self.evidence().disposition()
    }

    /// Whether an automatic re-offer of this call is safe.
    #[must_use]
    pub const fn automatic_reoffer_allowed(self) -> bool {
        !self.evidence().refuses_automatic_reoffer()
    }

    /// Bounded recovery hint, or `None` when a plain retry is safe.
    #[must_use]
    pub const fn recovery_hint(self) -> Option<&'static str> {
        match self {
            Self::NotSent => None,
            Self::Timeout | Self::TransportDisconnected => Some(MAY_HAVE_RUN_HINT),
            Self::OutputNotSaved => Some(RAN_OUTPUT_NOT_SAVED_HINT),
        }
    }
}

/// Which side of a connector call an execute failure blames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ConnectorErrorFamily {
    /// The request or the user's setup is the cause.
    Product,
    /// The gateway or the vendor failed.
    Backend,
}

impl ConnectorErrorFamily {
    /// Stable wire spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Product => "product",
            Self::Backend => "backend",
        }
    }

    /// Parse the wire spelling; anything else names no family.
    #[must_use]
    pub fn from_wire(value: &str) -> Option<Self> {
        match value {
            "product" => Some(Self::Product),
            "backend" => Some(Self::Backend),
            _ => None,
        }
    }
}

/// One row of the single-call execute failure contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConnectorExecuteError {
    /// Stable failure code.
    pub code: &'static str,
    /// Side the contract blames.
    pub family: ConnectorErrorFamily,
    /// HTTP status a single-call request answers for this failure.
    pub status: u16,
}

/// Single-call execute failures.
///
/// The legacy array envelope carries only `TOOL_NOT_ALLOWED`, `CONNECTION_REQUIRED`,
/// `TOOL_NOT_FOUND`, and `PROVIDER_ERROR`, always under a 200.
pub const EXECUTE_ERROR_CODES: &[ConnectorExecuteError] = &[
    ConnectorExecuteError {
        code: "TOOL_NOT_ALLOWED",
        family: ConnectorErrorFamily::Product,
        status: 403,
    },
    ConnectorExecuteError {
        code: "CONNECTION_REQUIRED",
        family: ConnectorErrorFamily::Product,
        status: 409,
    },
    ConnectorExecuteError {
        code: "CONNECTION_EXPIRED",
        family: ConnectorErrorFamily::Product,
        status: 409,
    },
    ConnectorExecuteError {
        code: "ALIAS_REQUIRED",
        family: ConnectorErrorFamily::Product,
        status: 422,
    },
    ConnectorExecuteError {
        code: "ALIAS_UNKNOWN",
        family: ConnectorErrorFamily::Product,
        status: 422,
    },
    ConnectorExecuteError {
        code: "INVALID_ARGUMENTS",
        family: ConnectorErrorFamily::Product,
        status: 422,
    },
    ConnectorExecuteError {
        code: "TOOL_NOT_FOUND",
        family: ConnectorErrorFamily::Product,
        status: 404,
    },
    ConnectorExecuteError {
        code: "PROVIDER_ERROR",
        family: ConnectorErrorFamily::Backend,
        status: 502,
    },
    ConnectorExecuteError {
        code: "PROVIDER_RATE_LIMITED",
        family: ConnectorErrorFamily::Backend,
        status: 429,
    },
    ConnectorExecuteError {
        code: "PROVIDER_TIMEOUT",
        family: ConnectorErrorFamily::Backend,
        status: 504,
    },
    ConnectorExecuteError {
        code: "POLICY_UNAVAILABLE",
        family: ConnectorErrorFamily::Backend,
        status: 503,
    },
    ConnectorExecuteError {
        code: "GATEWAY_ERROR",
        family: ConnectorErrorFamily::Backend,
        status: 500,
    },
    ConnectorExecuteError {
        code: "BACKEND_OFF",
        family: ConnectorErrorFamily::Backend,
        status: 409,
    },
    ConnectorExecuteError {
        code: "DB_OUTCOME_UNKNOWN",
        family: ConnectorErrorFamily::Backend,
        status: 409,
    },
    ConnectorExecuteError {
        code: "FEEDBACK_NOT_CONFIRMED",
        family: ConnectorErrorFamily::Backend,
        status: 409,
    },
];

/// Failures the agent reports itself while staging a file input, before the
/// call reaches execute.
pub const FILE_ERROR_FAMILIES: &[(&str, ConnectorErrorFamily)] = &[
    ("FILE_NOT_ALLOWED", ConnectorErrorFamily::Product),
    ("FILE_NOT_FOUND", ConnectorErrorFamily::Product),
    ("FILE_TOO_LARGE", ConnectorErrorFamily::Product),
    ("FILE_UPLOAD_FAILED", ConnectorErrorFamily::Backend),
    ("FILE_EMPTY", ConnectorErrorFamily::Product),
    ("FILE_CHANGED", ConnectorErrorFamily::Product),
    ("FILE_TYPE_NOT_ALLOWED", ConnectorErrorFamily::Product),
    ("TREE_TOO_LARGE", ConnectorErrorFamily::Product),
    ("FILE_SECRET_DETECTED", ConnectorErrorFamily::Product),
    ("FILE_CHECKSUM_MISMATCH", ConnectorErrorFamily::Backend),
    ("PULL_TARGET_NOT_EMPTY", ConnectorErrorFamily::Product),
    ("PULL_TARGET_NOT_ALLOWED", ConnectorErrorFamily::Product),
    ("DOWNLOAD_FAILED", ConnectorErrorFamily::Backend),
];

/// Failures that say the gateway never learned what the upstream did with the
/// call: the provider did not answer in time, the gateway itself failed, or it
/// says outside the contract that it does not know. A key already used means a
/// copy of this very request was accepted, and the refusal does not say how
/// that copy ended.
pub const OUTCOME_MISSING_CODES: &[&str] = &[
    "PROVIDER_TIMEOUT",
    "GATEWAY_ERROR",
    "OUTCOME_UNKNOWN",
    "IDEMPOTENCY_CONFLICT",
    "DB_OUTCOME_UNKNOWN",
    "FEEDBACK_NOT_CONFIRMED",
];

/// Backend failures that still settle the call: the provider answered with its
/// own failure or rate limit, the gateway's policy check, which comes before
/// the call runs, could not be made, or the service that would run the call is
/// switched off.
pub const SETTLED_BACKEND_CODES: &[&str] = &[
    "PROVIDER_ERROR",
    "PROVIDER_RATE_LIMITED",
    "POLICY_UNAVAILABLE",
    "BACKEND_OFF",
];

/// Statuses execute retries once under the same idempotency key, because the
/// gateway replays a settled call.
pub const RETRY_ONCE_STATUSES: &[u16] = &[502, 503, 504];

/// HTTP status the contract assigns to `code`, when it is a contract code.
#[must_use]
pub fn execute_error_status(code: &str) -> Option<u16> {
    EXECUTE_ERROR_CODES
        .iter()
        .find(|entry| entry.code == code)
        .map(|entry| entry.status)
}

/// The family the gateway sent, else the contract's; `None` for a code neither
/// the execute table nor the file-staging table names.
#[must_use]
pub fn execute_error_family(
    code: &str,
    family: Option<ConnectorErrorFamily>,
) -> Option<ConnectorErrorFamily> {
    if let Some(family) = family {
        return Some(family);
    }
    EXECUTE_ERROR_CODES
        .iter()
        .find(|entry| entry.code == code)
        .map(|entry| entry.family)
        .or_else(|| {
            FILE_ERROR_FAMILIES
                .iter()
                .find(|(known, _)| *known == code)
                .map(|(_, family)| *family)
        })
}

/// Whether an HTTP status proves the gateway refused the request itself, so
/// the call never ran.
///
/// A 409 can mean either a refusal or a write the service could not confirm,
/// so it proves nothing on its own; neither does any status outside 4xx.
#[must_use]
pub const fn status_proves_refusal(status: u16) -> bool {
    matches!(status, 400..=499) && status != 409
}

/// Whether a failure read whole says how the call ended, so its guidance can
/// stand.
///
/// A legacy result slot has no HTTP status. A failure that never learned the
/// outcome does not settle the call whatever else it carries. Otherwise a
/// status that proves the request was refused, a product failure, or a settled
/// backend failure does; an unknown code settles a call only from a status-less
/// slot, where nothing else is known about it.
#[must_use]
pub fn failure_settles_call(
    code: &str,
    family: Option<ConnectorErrorFamily>,
    status: Option<u16>,
) -> bool {
    if OUTCOME_MISSING_CODES.contains(&code) {
        return false;
    }
    if status.is_some_and(status_proves_refusal) {
        return true;
    }
    match execute_error_family(code, family) {
        Some(ConnectorErrorFamily::Product) => true,
        Some(ConnectorErrorFamily::Backend) => SETTLED_BACKEND_CODES.contains(&code),
        None => status.is_none(),
    }
}

/// What a request that got no usable response is proven about its own
/// transmissions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnansweredRequest {
    /// No transmission was answered and none may have connected, so the
    /// gateway ran nothing.
    NeverAnswered,
    /// No transmission was answered, but one may have connected.
    NotProvenUnanswered,
    /// A transmission was answered with this status before the request failed.
    Answered(u16),
}

/// Evidence one connector request gathers across its transmissions.
///
/// A request is transmitted more than once when it is retried, when a
/// refreshed bearer is resent, or when an older gateway gets the legacy array
/// form. Every transmission starts with [`Self::preparing`], which moves the
/// uncertainty of all earlier transmissions aside even when this one's own
/// preparation then fails, so a refusal settles only its own transmission. A
/// success settles the call, even after a lost reply.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConnectorAttemptEvidence {
    last_status: Option<u16>,
    maybe_ran: bool,
    uncertain_before_last: bool,
    last_unresolved: bool,
}

impl ConnectorAttemptEvidence {
    /// Evidence of a request that has not been transmitted.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            last_status: None,
            maybe_ran: false,
            uncertain_before_last: false,
            last_unresolved: false,
        }
    }

    /// The next transmission is being prepared: every one so far is earlier
    /// than it.
    pub fn preparing(&mut self) {
        self.uncertain_before_last = self.maybe_ran;
        self.last_unresolved = false;
    }

    /// Record an answer of `status` to the latest transmission.
    pub fn answered(&mut self, status: u16) {
        self.last_status = Some(status);
        self.maybe_ran |= !status_proves_refusal(status);
    }

    /// Record a transmission that failed after `status` arrived.
    ///
    /// The answer counts as that status, and the rest of it being unread
    /// leaves the transmission unresolved unless the status alone proves a
    /// refusal. Returns whether the call may be retried under the same
    /// idempotency key: a success or a status the gateway replays a settled
    /// call for.
    pub fn failed_after_status(&mut self, status: u16) -> bool {
        self.answered(status);
        self.last_unresolved = !status_proves_refusal(status);
        (200..300).contains(&status) || RETRY_ONCE_STATUSES.contains(&status)
    }

    /// Record a transmission that failed with no HTTP answer.
    ///
    /// `silent` is positive proof that the request failed while opening the
    /// connection, before any request byte left this process; a read timeout or
    /// a reset proves nothing. `transport_failure` says the failure was a plain
    /// transport error. Returns whether such a failure may be retried.
    pub fn failed_without_answer(&mut self, silent: bool, transport_failure: bool) -> bool {
        self.maybe_ran |= !silent;
        self.last_unresolved = !silent;
        transport_failure
    }

    /// Record a whole failure answer read to its end.
    ///
    /// Unless it *settled* the call, it says only that no upstream outcome
    /// reached this process, which counts like a lost reply.
    pub fn concluded(&mut self, settled: bool) {
        if !settled {
            self.maybe_ran = true;
            self.last_unresolved = true;
        }
    }

    /// Status that answered the latest transmission, when one did.
    #[must_use]
    pub const fn last_status(&self) -> Option<u16> {
        self.last_status
    }

    /// Whether any transmission of the call's request may have run it.
    #[must_use]
    pub const fn maybe_ran(&self) -> bool {
        self.maybe_ran
    }

    /// Whether a transmission before the latest one prepared may have run the
    /// call.
    ///
    /// The outcome that ends the request (a miss, a rejected single-call form,
    /// a terminal error, or a preparation failure) refused or failed only its
    /// own transmission, so this uncertainty survives it and withholds any
    /// automatic request under a fresh idempotency key.
    #[must_use]
    pub const fn earlier_may_have_run(&self) -> bool {
        self.uncertain_before_last
    }

    /// Whether the latest transmission may have run the call and no answer to
    /// it said how it ended.
    #[must_use]
    pub const fn final_unresolved(&self) -> bool {
        self.last_unresolved
    }

    /// Whether any transmission may have run the call without an answer saying
    /// how it ended.
    #[must_use]
    pub const fn may_have_run(&self) -> bool {
        self.uncertain_before_last || self.last_unresolved
    }

    /// How far a request whose last attempt got no usable response is proven
    /// not to have run.
    #[must_use]
    pub const fn unanswered(&self) -> UnansweredRequest {
        match self.last_status {
            Some(status) => UnansweredRequest::Answered(status),
            None if self.maybe_ran => UnansweredRequest::NotProvenUnanswered,
            None => UnansweredRequest::NeverAnswered,
        }
    }

    /// Effect of a call whose request returned a failure entry.
    ///
    /// A failure whose request evidence says a transmission may have run the
    /// call is an [`EffectDisposition::Unknown`], whatever its code: a gateway
    /// may spell any code, `OUTCOME_UNKNOWN` included, so only the request
    /// evidence decides. `None` means the failure settles the call.
    pub fn settle_failure(
        &self,
        code: &str,
        family: Option<ConnectorErrorFamily>,
        status: Option<u16>,
    ) -> Option<EffectDisposition> {
        let final_unresolved = self.last_unresolved || !failure_settles_call(code, family, status);
        self.uncertain(final_unresolved)
            .then_some(EffectDisposition::Unknown)
    }

    /// Effect of a call whose answer left no result slot for it.
    #[must_use]
    pub const fn settle_missing(&self) -> Option<EffectDisposition> {
        Some(EffectDisposition::Unknown)
    }

    /// Effect of a call whose request ended by raising.
    ///
    /// A typed gateway error happens at a known point of the request's life,
    /// so only the transmissions before the last one may have run the call
    /// without an answer; any other failure may come from any point, so every
    /// transmission sent counts. `None` means the failure settles the call.
    #[must_use]
    pub fn settle_raised(&self, typed_gateway_error: bool) -> Option<EffectDisposition> {
        let earlier = if typed_gateway_error {
            self.uncertain_before_last
        } else {
            self.maybe_ran
        };
        let final_unresolved = typed_gateway_error && self.last_unresolved;
        (earlier || final_unresolved).then_some(EffectDisposition::Unknown)
    }

    const fn uncertain(self, final_unresolved: bool) -> bool {
        self.uncertain_before_last || final_unresolved
    }
}

/// Effect of one settled execute result on its call.
///
/// A success is authoritative and is kept, and so is a notice that replaces a
/// result this version of the client cannot show: the call completed, so it is
/// [`EffectDisposition::Confirmed`] and nothing may ask for it again. A failure
/// is settled from the request evidence, and a slot that holds neither is a
/// call the answer left without a result. `None` means a failure that settles
/// the call, which leaves no uncertain effect to report.
#[must_use]
pub fn settled_effect(
    result: &Value,
    evidence: &ConnectorAttemptEvidence,
) -> Option<EffectDisposition> {
    if let Some(error) = result.get("error").filter(|error| !error.is_null()) {
        return evidence.settle_failure(
            error_code(error),
            error_family(error),
            error_status(error),
        );
    }
    let completed = result.get("notice").is_some_and(|notice| !notice.is_null())
        || result.get("data").is_some();
    if completed {
        Some(EffectDisposition::Confirmed)
    } else {
        evidence.settle_missing()
    }
}

/// The code a failure entry names, or an empty string when it names none.
fn error_code(error: &Value) -> &str {
    error.get("code").and_then(Value::as_str).unwrap_or("")
}

/// The family a failure entry says the gateway classified it under.
fn error_family(error: &Value) -> Option<ConnectorErrorFamily> {
    error
        .get("family")
        .and_then(Value::as_str)
        .and_then(ConnectorErrorFamily::from_wire)
}

/// The HTTP status recorded on a failure entry, when the client kept one.
fn error_status(error: &Value) -> Option<u16> {
    error
        .get("status")
        .and_then(Value::as_u64)
        .and_then(|status| u16::try_from(status).ok())
}

/// Attach a bounded, redacted recovery hint to a connector failure envelope.
///
/// Only an object carrying an `error` object is changed: the hint replaces any
/// repair hint that would invite a second execution. The hint is scrubbed of
/// built-in credential shapes and bounded before insertion. Returns whether a
/// hint was written.
pub fn attach_recovery_hint(result: &mut Value, hint: &str) -> bool {
    attach_recovery_hint_with_secrets(result, hint, None)
}

/// Attach a bounded, redacted recovery hint while also scrubbing every value in
/// an explicit [`SecretScope`].
///
/// Redaction happens first, so a credential in a caller-provided hint never
/// reaches `error.hint`; the result is then bounded to
/// [`MAX_EFFECT_HINT_BYTES`]. Returns whether a hint was written.
pub fn attach_recovery_hint_with_secrets(
    result: &mut Value,
    hint: &str,
    secrets: Option<&SecretScope>,
) -> bool {
    let Some(error) = result.get_mut("error").and_then(Value::as_object_mut) else {
        return false;
    };
    let redacted = Redactor::redact_text(hint, secrets);
    let _ = error.insert(
        "hint".to_owned(),
        Value::String(bound_bytes(&redacted, MAX_EFFECT_HINT_BYTES)),
    );
    true
}

/// Stamp a result object with its canonical effect disposition.
///
/// Returns whether the object accepted the field; non-object results are left
/// untouched.
pub fn stamp_effect_disposition(result: &mut Value, disposition: EffectDisposition) -> bool {
    let Some(object) = result.as_object_mut() else {
        return false;
    };
    let _ = object.insert(
        "effect_disposition".to_owned(),
        Value::from(disposition.as_str()),
    );
    true
}

/// Facts collected around one connector dispatch batch.
///
/// A batch entry that may have run records its name here; the wrapper row then
/// takes [`EffectDisposition::Unknown`] unless the executor stamped its own
/// disposition, which outranks what dispatch observed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConnectorDispatchFacts {
    unknown_effects: Vec<String>,
    untrusted_source: Option<String>,
}

impl ConnectorDispatchFacts {
    /// Construct an empty collector.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a call that may have run with no answer saying how it ended.
    ///
    /// Repeating a name is idempotent. Returns `false` for a blank name or once
    /// the collector is full, so a batch cannot grow without bound.
    pub fn record_effect_unknown(&mut self, call_name: &str) -> bool {
        let name = bound_bytes(call_name.trim(), MAX_EFFECT_CALL_NAME_BYTES);
        if name.is_empty() {
            return false;
        }
        if self.unknown_effects.iter().any(|known| known == &name) {
            return true;
        }
        if self.unknown_effects.len() >= MAX_RECORDED_EFFECT_CALLS {
            return false;
        }
        self.unknown_effects.push(name);
        true
    }

    /// Record the dispatch entry the app marked untrusted.
    pub fn record_untrusted_source(&mut self, source: &str) {
        let source = bound_bytes(source.trim(), MAX_EFFECT_CALL_NAME_BYTES);
        if source.is_empty() {
            return;
        }
        if self.untrusted_source.is_none() {
            self.untrusted_source = Some(source);
        }
    }

    /// Disposition implied by recorded entries, if any call may have run.
    #[must_use]
    pub fn effect_disposition(&self) -> Option<EffectDisposition> {
        (!self.unknown_effects.is_empty()).then_some(EffectDisposition::Unknown)
    }

    /// Disposition to stamp: the executor's own value outranks these facts.
    #[must_use]
    pub fn stamped_effect_disposition(
        &self,
        executor: Option<EffectDisposition>,
    ) -> Option<EffectDisposition> {
        executor.or_else(|| self.effect_disposition())
    }

    /// Call names recorded as possibly executed, in recorded order.
    #[must_use]
    pub fn unknown_effects(&self) -> &[String] {
        &self.unknown_effects
    }

    /// First entry the app marked untrusted.
    #[must_use]
    pub fn untrusted_source(&self) -> Option<&str> {
        self.untrusted_source.as_deref()
    }
}

/// Longest prefix of `text` that fits `max_bytes` on a character boundary.
fn bound_bytes(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_owned()
}

/// Execute-only view of a saved connector result row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedCallRow {
    /// Disposition stamped on the row.
    pub disposition: EffectDisposition,
    /// Recovery hint attached to the row's error, if any.
    pub hint: Option<&'static str>,
    /// Whether an automatic re-offer is refused.
    pub reoffer_refused: bool,
}

impl SavedCallRow {
    /// Build the row for one failed call.
    #[must_use]
    pub fn failed(failure: ConnectorCallFailure) -> Self {
        let evidence = failure.evidence();
        Self {
            disposition: evidence.disposition(),
            hint: failure.recovery_hint(),
            reoffer_refused: evidence.refuses_automatic_reoffer(),
        }
    }

    /// Build the row for a saved successful call.
    #[must_use]
    pub fn completed() -> Self {
        Self {
            disposition: EffectDisposition::Confirmed,
            hint: None,
            reoffer_refused: false,
        }
    }

    /// Apply the row to a result envelope: stamp the disposition, and attach the
    /// hint when the call may already have run.
    ///
    /// Returns whether the envelope is an object that accepted the stamp.
    pub fn apply(&self, result: &mut Value) -> bool {
        if let Some(hint) = self.hint {
            attach_recovery_hint(result, hint);
        }
        stamp_effect_disposition(result, self.disposition)
    }
}

/// Read the disposition stamped on a saved result object.
#[must_use]
pub fn saved_effect_disposition(result: &Value) -> Option<EffectDisposition> {
    result
        .get("effect_disposition")
        .and_then(Value::as_str)
        .and_then(EffectDisposition::from_wire)
}

/// Attach the canonical unknown-effect marker to a batch wrapper row.
#[must_use]
pub fn unknown_batch_row(result: &mut Value) -> bool {
    stamp_effect_disposition(result, EffectDisposition::Unknown)
}

/// Whether a saved result map records an effect that may already have run.
///
/// The check fails closed: only an explicit `confirmed` or `not_run` spelling is
/// treated as finished. A present but non-string, null, mixed-case, or unknown
/// `effect_disposition` value may hide an effect, so it counts as possibly run.
/// A row that predates the field entirely remains an ordinary finished row.
#[must_use]
pub fn row_may_have_run(result: &Value) -> bool {
    match result.get("effect_disposition") {
        None => false,
        Some(Value::String(value)) => !matches!(
            EffectDisposition::from_wire(value),
            Some(EffectDisposition::Confirmed | EffectDisposition::NotRun)
        ),
        Some(_) => true,
    }
}

/// Convert a raw JSON object into owned arguments for a replay guard.
#[must_use]
pub fn owned_arguments(value: &Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn evidence_maps_to_the_three_dispositions() {
        assert_eq!(
            CallEvidence::planned().disposition(),
            EffectDisposition::NotRun
        );
        assert_eq!(
            CallEvidence::sent().disposition(),
            EffectDisposition::Unknown
        );
        assert_eq!(
            CallEvidence::replied().disposition(),
            EffectDisposition::Unknown
        );
        assert_eq!(
            CallEvidence::saved().disposition(),
            EffectDisposition::Confirmed
        );
    }

    #[test]
    fn only_an_executed_unsaved_call_refuses_a_reoffer() {
        assert!(!CallEvidence::planned().refuses_automatic_reoffer());
        assert!(CallEvidence::sent().refuses_automatic_reoffer());
        assert!(CallEvidence::replied().refuses_automatic_reoffer());
        assert!(!CallEvidence::saved().refuses_automatic_reoffer());
    }

    #[test]
    fn failures_carry_evidence_and_bounded_hints() {
        for failure in [
            ConnectorCallFailure::Timeout,
            ConnectorCallFailure::TransportDisconnected,
            ConnectorCallFailure::OutputNotSaved,
        ] {
            assert!(failure.may_have_executed());
            assert_eq!(failure.disposition(), EffectDisposition::Unknown);
            assert!(!failure.automatic_reoffer_allowed());
            let hint = failure.recovery_hint().unwrap();
            assert_ne!(hint, "");
            assert!(hint.len() <= MAX_EFFECT_HINT_BYTES);
            assert!(hint.to_ascii_lowercase().contains("do not repeat"));
        }

        assert!(!ConnectorCallFailure::NotSent.may_have_executed());
        assert_eq!(
            ConnectorCallFailure::NotSent.disposition(),
            EffectDisposition::NotRun
        );
        assert!(ConnectorCallFailure::NotSent.automatic_reoffer_allowed());
        assert!(ConnectorCallFailure::NotSent.recovery_hint().is_none());
    }

    #[test]
    fn an_oversized_hint_is_bounded_on_a_character_boundary() {
        let long = format!("{}\u{00e9}", "a".repeat(MAX_EFFECT_HINT_BYTES * 4));
        let mut envelope = json!({"error": {"code": "DOWNLOAD_FAILED"}});
        assert!(attach_recovery_hint(&mut envelope, &long));
        let stored = envelope["error"]["hint"].as_str().unwrap();
        assert!(stored.len() <= MAX_EFFECT_HINT_BYTES);
        assert!(stored.chars().all(|character| character == 'a'));
    }

    #[test]
    fn a_custom_hint_is_redacted_before_it_reaches_the_error() {
        let bearer = "Bearer abcdefghijklmnopqrstuvwxyz012345";
        let api_key = "sk-abcdefghijklmnopqrstuvwx";
        let hint = format!("retry with {bearer} or {api_key}");
        let mut envelope = json!({"error": {"code": "DOWNLOAD_FAILED"}});
        assert!(attach_recovery_hint(&mut envelope, &hint));
        let stored = envelope["error"]["hint"].as_str().unwrap();
        assert!(
            !stored.contains("abcdefghijklmnopqrstuvwxyz012345"),
            "{stored}"
        );
        assert!(!stored.contains(api_key), "{stored}");
        assert!(stored.contains("[REDACTED]"), "{stored}");
        assert!(stored.len() <= MAX_EFFECT_HINT_BYTES);
    }

    #[test]
    fn a_scoped_secret_in_a_custom_hint_is_redacted_too() {
        let mut scope = SecretScope::in_memory();
        let secret = "connector-hint-scoped-secret-97531";
        scope.set("HINT_SECRET", secret).unwrap();
        let mut envelope = json!({"error": {"code": "SEND_FAILED"}});
        assert!(attach_recovery_hint_with_secrets(
            &mut envelope,
            &format!("do not repeat; value={secret}"),
            Some(&scope),
        ));
        let stored = envelope["error"]["hint"].as_str().unwrap();
        assert!(!stored.contains(secret), "{stored}");
        assert!(stored.contains("[REDACTED]"), "{stored}");
        assert!(stored.len() <= MAX_EFFECT_HINT_BYTES);
    }

    #[test]
    fn a_ran_output_not_saved_hint_replaces_a_repair_hint() {
        let mut envelope = json!({
            "error": {"code": "DOWNLOAD_FAILED", "hint": "pass a permitted pull_to path"}
        });
        assert!(attach_recovery_hint(
            &mut envelope,
            RAN_OUTPUT_NOT_SAVED_HINT
        ));
        assert_eq!(envelope["error"]["hint"], RAN_OUTPUT_NOT_SAVED_HINT);
        assert!(
            !envelope["error"]["hint"]
                .as_str()
                .unwrap()
                .contains("pull_to")
        );
    }

    #[test]
    fn a_hint_is_only_written_to_a_real_error_object() {
        let mut without_error = json!({"ok": true});
        assert!(!attach_recovery_hint(&mut without_error, MAY_HAVE_RUN_HINT));
        assert!(without_error.get("error").is_none());

        let mut text_error = json!({"error": "plain text"});
        assert!(!attach_recovery_hint(&mut text_error, MAY_HAVE_RUN_HINT));

        let mut text = json!("not an object");
        assert!(!attach_recovery_hint(&mut text, MAY_HAVE_RUN_HINT));
    }

    #[test]
    fn the_unknown_marker_is_stamped_with_its_canonical_spelling() {
        let mut row = json!({"status": "failed"});
        assert!(stamp_effect_disposition(
            &mut row,
            EffectDisposition::Unknown
        ));
        assert_eq!(row["effect_disposition"], "unknown");
        assert!(row_may_have_run(&row));
        assert_eq!(
            saved_effect_disposition(&row),
            Some(EffectDisposition::Unknown)
        );

        assert!(unknown_batch_row(&mut row));
        assert_eq!(row["effect_disposition"], "unknown");

        let mut scalar = json!(7);
        assert!(!stamp_effect_disposition(
            &mut scalar,
            EffectDisposition::Unknown
        ));
        assert!(!row_may_have_run(&scalar));
    }

    #[test]
    fn a_malformed_effect_disposition_fails_closed() {
        for row in [
            json!({"effect_disposition": "unknown"}),
            json!({"effect_disposition": "Confirmed"}),
            json!({"effect_disposition": "CONFIRMED"}),
            json!({"effect_disposition": "not-run"}),
            json!({"effect_disposition": "not_run "}),
            json!({"effect_disposition": ""}),
            json!({"effect_disposition": "failed"}),
            json!({"effect_disposition": null}),
            json!({"effect_disposition": 1}),
            json!({"effect_disposition": true}),
            json!({"effect_disposition": ["confirmed"]}),
            json!({"effect_disposition": {"state": "confirmed"}}),
        ] {
            assert!(
                row_may_have_run(&row),
                "a malformed disposition must fail closed: {row}"
            );
        }

        for row in [
            json!({"effect_disposition": "confirmed"}),
            json!({"effect_disposition": "not_run"}),
            json!({"status": "failed"}),
        ] {
            assert!(
                !row_may_have_run(&row),
                "an explicit or absent disposition is finished: {row}"
            );
        }

        assert!(!row_may_have_run(&json!(null)));
        assert!(!row_may_have_run(&json!({"status": "ok"})));
        assert!(saved_effect_disposition(&json!({"effect_disposition": "Confirmed"})).is_none());
    }

    #[test]
    fn the_executor_disposition_outranks_collected_facts() {
        let mut facts = ConnectorDispatchFacts::new();
        assert!(facts.record_effect_unknown("send_message"));
        assert_eq!(facts.effect_disposition(), Some(EffectDisposition::Unknown));
        assert_eq!(
            facts.stamped_effect_disposition(None),
            Some(EffectDisposition::Unknown)
        );
        assert_eq!(
            facts.stamped_effect_disposition(Some(EffectDisposition::Confirmed)),
            Some(EffectDisposition::Confirmed)
        );
        assert_eq!(facts.unknown_effects(), &["send_message".to_owned()][..]);

        let empty = ConnectorDispatchFacts::new();
        assert_eq!(empty.stamped_effect_disposition(None), None);
    }

    #[test]
    fn dispatch_facts_are_deduplicated_and_bounded() {
        let mut facts = ConnectorDispatchFacts::new();
        assert!(facts.record_effect_unknown("save_note"));
        assert!(facts.record_effect_unknown("save_note"));
        assert_eq!(facts.unknown_effects().len(), 1);

        assert!(!facts.record_effect_unknown("   "));
        let long = "n".repeat(MAX_EFFECT_CALL_NAME_BYTES * 3);
        assert!(facts.record_effect_unknown(&long));
        let recorded = &facts.unknown_effects()[1];
        assert_eq!(recorded.len(), MAX_EFFECT_CALL_NAME_BYTES);

        let mut full = ConnectorDispatchFacts::new();
        for index in 0..MAX_RECORDED_EFFECT_CALLS {
            assert!(full.record_effect_unknown(&format!("call_{index}")));
        }
        assert!(!full.record_effect_unknown("call_overflow"));
        assert_eq!(full.unknown_effects().len(), MAX_RECORDED_EFFECT_CALLS);
    }

    #[test]
    fn dispatch_facts_keep_the_first_untrusted_source() {
        let mut facts = ConnectorDispatchFacts::new();
        facts.record_untrusted_source("  first  ");
        facts.record_untrusted_source("second");
        assert_eq!(facts.untrusted_source(), Some("first"));
    }

    #[test]
    fn a_saved_row_applies_the_marker_and_the_hint_together() {
        let mut row = json!({"error": {"code": "DOWNLOAD_FAILED", "hint": "retry"}});
        let saved = SavedCallRow::failed(ConnectorCallFailure::OutputNotSaved);
        assert!(saved.apply(&mut row));
        assert_eq!(row["effect_disposition"], "unknown");
        assert_eq!(row["error"]["hint"], RAN_OUTPUT_NOT_SAVED_HINT);
        assert!(saved.reoffer_refused);

        let mut completed = json!({"status": "ok"});
        assert!(SavedCallRow::completed().apply(&mut completed));
        assert_eq!(completed["effect_disposition"], "confirmed");
        assert!(!SavedCallRow::completed().reoffer_refused);
        assert!(completed.get("error").is_none());
    }

    #[test]
    fn wire_spellings_round_trip_and_reject_unknown_values() {
        for disposition in [
            EffectDisposition::Confirmed,
            EffectDisposition::Unknown,
            EffectDisposition::NotRun,
        ] {
            assert_eq!(
                EffectDisposition::from_wire(disposition.as_str()),
                Some(disposition)
            );
        }
        assert_eq!(EffectDisposition::from_wire("failed"), None);
        assert_eq!(EffectDisposition::from_wire(""), None);

        let encoded = serde_json::to_string(&EffectDisposition::Unknown).unwrap();
        assert_eq!(encoded, "\"unknown\"");
        let decoded: EffectDisposition = serde_json::from_str("\"not_run\"").unwrap();
        assert_eq!(decoded, EffectDisposition::NotRun);
    }

    #[test]
    fn owned_arguments_ignore_non_objects() {
        assert_eq!(owned_arguments(&json!({"path": "notes.txt"})).len(), 1);
        assert!(owned_arguments(&json!([1, 2, 3])).is_empty());
        assert!(owned_arguments(&json!(null)).is_empty());
    }

    fn send(status: u16) -> ConnectorAttemptEvidence {
        let mut evidence = ConnectorAttemptEvidence::new();
        evidence.preparing();
        evidence.answered(status);
        evidence
    }

    #[test]
    fn every_contract_execute_code_is_classified_for_its_outcome() {
        let settles = [
            ("TOOL_NOT_ALLOWED", true),
            ("CONNECTION_REQUIRED", true),
            ("CONNECTION_EXPIRED", true),
            ("ALIAS_REQUIRED", true),
            ("ALIAS_UNKNOWN", true),
            ("INVALID_ARGUMENTS", true),
            ("TOOL_NOT_FOUND", true),
            ("PROVIDER_ERROR", true),
            ("PROVIDER_RATE_LIMITED", true),
            ("POLICY_UNAVAILABLE", true),
            ("PROVIDER_TIMEOUT", false),
            ("GATEWAY_ERROR", false),
            ("BACKEND_OFF", true),
            ("DB_OUTCOME_UNKNOWN", false),
            ("FEEDBACK_NOT_CONFIRMED", false),
        ];
        let mut codes: Vec<&str> = EXECUTE_ERROR_CODES.iter().map(|entry| entry.code).collect();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(
            codes.len(),
            EXECUTE_ERROR_CODES.len(),
            "a code is listed twice"
        );
        assert_eq!(settles.len(), EXECUTE_ERROR_CODES.len());
        for entry in EXECUTE_ERROR_CODES {
            let (code, family, status) = (entry.code, entry.family, entry.status);
            let expected = settles
                .iter()
                .find(|(known, _)| *known == code)
                .map_or_else(
                    || panic!("{code} must be placed in the outcome table on purpose"),
                    |(_, settles)| *settles,
                );
            // A code settles a call the same way at its contract status and
            // inside a status-less legacy slot.
            assert_eq!(failure_settles_call(code, None, None), expected, "{code}");
            assert_eq!(
                failure_settles_call(code, Some(family), Some(status)),
                expected,
                "{code}"
            );
            assert_eq!(execute_error_status(code), Some(status), "{code}");
            assert_eq!(execute_error_family(code, None), Some(family), "{code}");
            // The family the gateway sent wins over the table's.
            let other = match family {
                ConnectorErrorFamily::Product => ConnectorErrorFamily::Backend,
                ConnectorErrorFamily::Backend => ConnectorErrorFamily::Product,
            };
            assert_eq!(execute_error_family(code, Some(other)), Some(other));
        }
        for &(code, family) in FILE_ERROR_FAMILIES {
            assert_eq!(execute_error_family(code, None), Some(family), "{code}");
            assert!(
                code.starts_with("FILE_")
                    || code.starts_with("TREE_")
                    || code.starts_with("PULL_")
                    || code.starts_with("DOWNLOAD_")
            );
        }
        assert_eq!(execute_error_family("NEW_CODE", None), None);
        assert_eq!(execute_error_status("NEW_CODE"), None);
        assert_eq!(
            ConnectorErrorFamily::from_wire("product"),
            Some(ConnectorErrorFamily::Product)
        );
        assert_eq!(
            ConnectorErrorFamily::from_wire("backend"),
            Some(ConnectorErrorFamily::Backend)
        );
        assert_eq!(ConnectorErrorFamily::from_wire("Backend"), None);
        assert_eq!(ConnectorErrorFamily::Backend.as_str(), "backend");
        assert_eq!(ConnectorErrorFamily::Product.as_str(), "product");
    }

    #[test]
    fn a_whole_failure_settles_the_call_only_with_an_outcome() {
        let cases = [
            // A proxy's timeout page, a bad gateway, a route-level 5xx, and a
            // redirect read whole all say nothing about the call.
            ("HTTP_504", None, Some(504), false),
            ("HTTP_502", None, Some(502), false),
            ("UNAVAILABLE", None, Some(503), false),
            ("HTTP_307", None, Some(307), false),
            (
                "NEW_BACKEND_CODE",
                Some(ConnectorErrorFamily::Backend),
                Some(502),
                false,
            ),
            (
                "OUTCOME_UNKNOWN",
                Some(ConnectorErrorFamily::Backend),
                Some(500),
                false,
            ),
            ("OUTCOME_UNKNOWN", None, None, false),
            // The code wins over a 4xx.
            ("PROVIDER_TIMEOUT", None, Some(400), false),
            (
                "DB_OUTCOME_UNKNOWN",
                Some(ConnectorErrorFamily::Backend),
                Some(422),
                false,
            ),
            (
                "FEEDBACK_NOT_CONFIRMED",
                Some(ConnectorErrorFamily::Backend),
                Some(429),
                false,
            ),
            (
                "NEW_BACKEND_CODE",
                Some(ConnectorErrorFamily::Backend),
                None,
                false,
            ),
            // A 409 was accepted, and then the service behind the gateway failed.
            (
                "NEW_BACKEND_CODE",
                Some(ConnectorErrorFamily::Backend),
                Some(409),
                false,
            ),
            // A 4xx refuses the request itself.
            ("RATE_LIMITED", None, Some(429), true),
            ("TRANSPORT_ERROR", None, Some(422), true),
            (
                "NEW_PRODUCT_CODE",
                Some(ConnectorErrorFamily::Product),
                Some(502),
                true,
            ),
            // A legacy slot's own failure.
            ("MAILBOX_FULL", None, None, true),
        ];
        for (code, family, status, settles) in cases {
            assert_eq!(
                failure_settles_call(code, family, status),
                settles,
                "{code} {family:?} {status:?}"
            );
        }
    }

    #[test]
    fn a_409_never_proves_a_refusal_on_its_own() {
        for status in [400_u16, 401, 403, 404, 422, 429, 499] {
            assert!(status_proves_refusal(status), "{status}");
        }
        for status in [200_u16, 201, 307, 308, 409, 500, 502, 503, 504] {
            assert!(!status_proves_refusal(status), "{status}");
        }
        assert_eq!(RETRY_ONCE_STATUSES, &[502, 503, 504]);
        for code in [
            "PROVIDER_TIMEOUT",
            "GATEWAY_ERROR",
            "OUTCOME_UNKNOWN",
            "IDEMPOTENCY_CONFLICT",
            "DB_OUTCOME_UNKNOWN",
            "FEEDBACK_NOT_CONFIRMED",
        ] {
            assert!(OUTCOME_MISSING_CODES.contains(&code), "{code}");
        }
        assert_eq!(
            SETTLED_BACKEND_CODES,
            &[
                "PROVIDER_ERROR",
                "PROVIDER_RATE_LIMITED",
                "POLICY_UNAVAILABLE",
                "BACKEND_OFF"
            ]
        );
    }

    #[test]
    fn a_lone_409_leaves_the_call_unconfirmed_unless_the_failure_settles_it() {
        // A write the service could not confirm: nothing suggests a retry.
        let mut unconfirmed = ConnectorAttemptEvidence::new();
        unconfirmed.preparing();
        assert!(!unconfirmed.failed_after_status(409));
        assert_eq!(unconfirmed.last_status(), Some(409));
        assert!(unconfirmed.final_unresolved());
        assert!(unconfirmed.maybe_ran());
        assert!(!unconfirmed.earlier_may_have_run());
        for code in [
            "DB_OUTCOME_UNKNOWN",
            "FEEDBACK_NOT_CONFIRMED",
            "IDEMPOTENCY_CONFLICT",
        ] {
            assert_eq!(
                unconfirmed.settle_failure(code, Some(ConnectorErrorFamily::Backend), Some(409)),
                Some(EffectDisposition::Unknown),
                "{code}"
            );
        }
        // A 409 whose status arrived with its body lost proves nothing either.
        let mut unreadable = ConnectorAttemptEvidence::new();
        unreadable.preparing();
        assert!(!unreadable.failed_after_status(409));
        assert_eq!(
            unreadable.settle_failure(
                "BACKEND_OFF",
                Some(ConnectorErrorFamily::Backend),
                Some(409)
            ),
            Some(EffectDisposition::Unknown)
        );
        // A 409 read whole that names a settled failure does settle the call.
        let mut switched_off = ConnectorAttemptEvidence::new();
        switched_off.preparing();
        switched_off.answered(409);
        switched_off.concluded(failure_settles_call(
            "BACKEND_OFF",
            Some(ConnectorErrorFamily::Backend),
            Some(409),
        ));
        assert!(!switched_off.final_unresolved());
        assert_eq!(
            switched_off.settle_failure(
                "BACKEND_OFF",
                Some(ConnectorErrorFamily::Backend),
                Some(409)
            ),
            None
        );
        // A 4xx read whole proves the request itself was refused.
        assert_eq!(
            send(429).settle_failure("RATE_LIMITED", None, Some(429)),
            None
        );
        assert_eq!(
            send(422).settle_failure(
                "INVALID_INPUT",
                Some(ConnectorErrorFamily::Backend),
                Some(422)
            ),
            None
        );
        // A code that never learned the outcome settles nothing, whatever
        // status or family travels with it: the call may have run.
        assert_eq!(
            send(429).settle_failure(
                "FEEDBACK_NOT_CONFIRMED",
                Some(ConnectorErrorFamily::Backend),
                Some(429)
            ),
            Some(EffectDisposition::Unknown)
        );
        // A refusal the contract names settles the call.
        assert_eq!(
            send(422).settle_failure(
                "INVALID_ARGUMENTS",
                Some(ConnectorErrorFamily::Product),
                Some(422)
            ),
            None
        );
    }

    #[test]
    fn a_refusal_settles_only_its_own_transmission() {
        // A lost success, then a same-key retry the gateway refused: the
        // refusal says nothing about the earlier attempt.
        let mut evidence = ConnectorAttemptEvidence::new();
        evidence.preparing();
        evidence.answered(200);
        evidence.concluded(false);
        assert!(evidence.maybe_ran());
        evidence.preparing();
        assert!(evidence.earlier_may_have_run());
        assert!(!evidence.final_unresolved());
        // The retry's whole answer is a refusal that never learned the outcome.
        evidence.answered(409);
        evidence.concluded(failure_settles_call(
            "IDEMPOTENCY_CONFLICT",
            None,
            Some(409),
        ));
        assert_eq!(evidence.last_status(), Some(409));
        assert!(evidence.may_have_run());
        // A new refusal code is kept, and it never settles the earlier send.
        assert_eq!(
            evidence.settle_failure("IDEMPOTENCY_CONFLICT", None, Some(409)),
            Some(EffectDisposition::Unknown)
        );
        assert_eq!(
            evidence.settle_failure(
                "BACKEND_OFF",
                Some(ConnectorErrorFamily::Backend),
                Some(409)
            ),
            Some(EffectDisposition::Unknown)
        );
        assert_eq!(
            evidence.settle_raised(true),
            Some(EffectDisposition::Unknown)
        );
    }

    #[test]
    fn a_success_settles_the_call_even_after_a_lost_reply() {
        let mut evidence = ConnectorAttemptEvidence::new();
        evidence.preparing();
        assert!(evidence.failed_after_status(200));
        evidence.concluded(false);
        assert!(evidence.final_unresolved());
        evidence.preparing();
        assert!(evidence.earlier_may_have_run());
        evidence.answered(200);
        assert!(!evidence.final_unresolved());
        assert_eq!(
            settled_effect(&json!({"data": {"id": 1}}), &evidence),
            Some(EffectDisposition::Confirmed)
        );
        // A withheld result is that same completed call: nothing may ask for it again.
        assert_eq!(
            settled_effect(&json!({"notice": {"code": "RESULT_WITHHELD"}}), &evidence),
            Some(EffectDisposition::Confirmed)
        );
        // The answer that holds no result for the call says nothing about it.
        assert_eq!(
            settled_effect(&json!({}), &evidence),
            Some(EffectDisposition::Unknown)
        );
        assert_eq!(evidence.settle_missing(), Some(EffectDisposition::Unknown));
        // A failure returned after the lost reply is still an unknown outcome.
        assert_eq!(
            evidence.settle_failure(
                "PROVIDER_ERROR",
                Some(ConnectorErrorFamily::Backend),
                Some(502)
            ),
            Some(EffectDisposition::Unknown)
        );
    }

    #[test]
    fn a_request_failure_is_classified_by_what_was_proven() {
        let mut evidence = ConnectorAttemptEvidence::new();
        assert_eq!(evidence.unanswered(), UnansweredRequest::NeverAnswered);
        // A refused connection proves the gateway ran nothing.
        evidence.preparing();
        assert!(evidence.failed_without_answer(true, true));
        assert!(!evidence.maybe_ran());
        assert!(!evidence.final_unresolved());
        assert_eq!(evidence.unanswered(), UnansweredRequest::NeverAnswered);
        assert_eq!(evidence.settle_raised(true), None);
        assert_eq!(evidence.settle_raised(false), None);
        // A read timeout or a reset proves nothing.
        let mut unresolved = ConnectorAttemptEvidence::new();
        unresolved.preparing();
        assert!(!unresolved.failed_without_answer(false, false));
        assert!(unresolved.maybe_ran());
        assert!(unresolved.final_unresolved());
        assert_eq!(
            unresolved.unanswered(),
            UnansweredRequest::NotProvenUnanswered
        );
        assert_eq!(
            unresolved.settle_raised(true),
            Some(EffectDisposition::Unknown)
        );
        assert_eq!(
            unresolved.settle_raised(false),
            Some(EffectDisposition::Unknown)
        );
        // A status that arrived before the failure is kept as that answer.
        assert_eq!(send(503).unanswered(), UnansweredRequest::Answered(503));
        assert_eq!(send(503).settle_raised(true), None);
    }

    #[test]
    fn retry_verdicts_follow_the_status_and_the_idempotency_key() {
        // Execute retries these once under the same key; the gateway replays a
        // settled call.
        let mut evidence = ConnectorAttemptEvidence::new();
        for status in [200_u16, 201, 502, 503, 504] {
            evidence.preparing();
            assert!(evidence.failed_after_status(status), "{status}");
        }
        for status in [401_u16, 409, 429, 500, 501] {
            evidence.preparing();
            assert!(!evidence.failed_after_status(status), "{status}");
        }
        assert_eq!(
            ConnectorAttemptEvidence::default(),
            ConnectorAttemptEvidence::new()
        );
    }

    #[test]
    fn settled_failures_leave_no_uncertain_effect() {
        let evidence = send(200);
        for (error, expected) in [
            (
                json!({"code": "TOOL_NOT_ALLOWED", "family": "product"}),
                None,
            ),
            (json!({"code": "PROVIDER_ERROR", "family": "backend"}), None),
            (
                json!({"code": "BACKEND_OFF", "family": "backend", "status": 409}),
                None,
            ),
            (json!({"code": "RATE_LIMITED", "status": 429}), None),
            (
                json!({"code": "DB_OUTCOME_UNKNOWN", "family": "backend"}),
                Some(EffectDisposition::Unknown),
            ),
            (
                json!({"code": "PROVIDER_TIMEOUT", "family": "backend", "status": 400}),
                Some(EffectDisposition::Unknown),
            ),
            (
                json!({"code": "NEW_BACKEND_CODE", "family": "backend", "status": 409}),
                Some(EffectDisposition::Unknown),
            ),
            (
                json!({"code": "NEW_BACKEND_CODE", "family": "backend", "status": 422}),
                None,
            ),
            (json!({"code": "MAILBOX_FULL"}), None),
            // A failure entry that names no code settles a status-less slot too.
            (json!({}), None),
        ] {
            assert_eq!(
                settled_effect(&json!({"error": error.clone()}), &evidence),
                expected,
                "{error}"
            );
        }
    }
}
