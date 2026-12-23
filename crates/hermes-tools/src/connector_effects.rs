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
}
