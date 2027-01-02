//! Final-reply silence verdicts, background answers, and approval titles.
//!
//! Ports the delivery rules from upstream `gateway/response_filters.py`,
//! `gateway/reply_delivery.py`, and `gateway/session_pending_controls.py`:
//!
//! - A finished background task's answer is silent only when it is a bare
//!   live marker or opens with `[SILENT]`, and only when the producer reported
//!   success for the work. A failed, partial, interrupted, unfinished, or
//!   unknown result is shown.
//! - A reply to a turn a person spoke into is never suppressed as silent.
//! - A `/bg` answer carries a `silent` flag so its own session keeps the text
//!   while the chat does not paint it.
//! - Approval prompts preserve an optional, redacted `title`.

#![forbid(unsafe_code)]

use hermes_core::{PRODUCER_NOTICE_DISPLAY_KINDS, is_producer_notice_display_kind};
use hermes_security::Redactor;
use serde_json::{Map, Value, json};

/// Bare live silence markers recognized by the gateway.
pub const LIVE_GATEWAY_SILENT_MARKERS: [&str; 2] = ["[SILENT]", "NO_REPLY"];

/// Longest approval prompt title retained after sanitization.
const MAX_APPROVAL_TITLE_CHARS: usize = 256;

/// The turn facts the delivery verdict inspects.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TaskResult {
    /// Whether the task reported a finished run (`completed is True`).
    pub completed: Option<bool>,
    /// Whether the run failed.
    pub failed: bool,
    /// Whether the run produced only a partial result.
    pub partial: bool,
    /// Whether the run was interrupted.
    pub interrupted: bool,
    /// Truthy error value when the run carried one.
    pub error: Option<String>,
    /// The final answer text.
    pub final_response: Option<String>,
    /// A settled silence verdict, immutable once written.
    pub silenced: Option<bool>,
    /// Producer success propagated onto a background turn.
    pub work_succeeded: Option<bool>,
    /// Producer card's completion verdict (`completion_succeeded`).
    pub completion_succeeded: Option<bool>,
    /// Display classification of the turn, when it has one.
    pub display_kind: Option<String>,
    /// Whether a person steered, redirected, or queued input into this turn.
    pub person_spoke_into_turn: bool,
}

impl TaskResult {
    /// Construct a newly finished successful task result with `answer`.
    #[must_use]
    pub fn finished(answer: impl Into<String>) -> Self {
        Self {
            completed: Some(true),
            final_response: Some(answer.into()),
            ..Self::default()
        }
    }

    /// Whether this result carries a truthy failure state.
    #[must_use]
    pub fn has_failure_flag(&self) -> bool {
        self.failed
            || self.partial
            || self.interrupted
            || self
                .error
                .as_deref()
                .is_some_and(|error| !error.trim().is_empty())
    }
}

/// The answer a `/bg` side task publishes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackgroundAnswer {
    /// Answer text retained in the task's own session.
    pub text: String,
    /// Whether the answer is tagged silent for the chat.
    pub silent: bool,
}

impl BackgroundAnswer {
    /// Serialize the publish payload, omitting `silent` when false.
    #[must_use]
    pub fn to_json(&self) -> Value {
        let mut payload = Map::new();
        payload.insert("text".to_owned(), Value::String(self.text.clone()));
        if self.silent {
            payload.insert("silent".to_owned(), Value::Bool(true));
        }
        Value::Object(payload)
    }
}

/// Canonical silence candidate: the text trimmed at its outer edges.
///
/// The tag must open the text as written: quoted, in a code span, or later in
/// a sentence it is content, not a marker.
#[must_use]
pub fn canonical_silence_candidate(response: &str) -> &str {
    response.trim()
}

/// Whether a finished background task's answer is only a silence marker or
/// opens with the bracketed `[SILENT]` tag (`[SILENT] nothing new`).
///
/// A non-finished, failed, partial, interrupted, or errored task is never
/// silent.
#[must_use]
pub fn is_silent_task_result(result: &TaskResult, response: Option<&str>) -> bool {
    let Some(response) = response else {
        return false;
    };
    if result.completed != Some(true) || result.has_failure_flag() {
        return false;
    }
    let text = canonical_silence_candidate(response);
    LIVE_GATEWAY_SILENT_MARKERS.contains(&text) || text.starts_with("[SILENT]")
}

/// Whether a legacy agent response is an exact intentional-silence marker.
#[must_use]
pub fn is_intentional_silence_agent_result(result: &TaskResult, response: &str) -> bool {
    if result.has_failure_flag() {
        return false;
    }
    let text = canonical_silence_candidate(response);
    LIVE_GATEWAY_SILENT_MARKERS.contains(&text)
}

/// Whether silence is eligible for this turn kind/expectation.
///
/// A turn whose reply is explicitly expected (`Some(true)`) may not become
/// silent; an ambient or producer-notice turn may.
#[must_use]
pub const fn silence_allowed(_kind: Option<&str>, expected: Option<bool>) -> bool {
    !matches!(expected, Some(true))
}

/// Propagate producer success onto a background turn's result.
///
/// A persisted user display metadata `work_succeeded: true` carries onto the
/// result only while the turn still belongs to its producer (`bound_turn_origin`
/// true). Once a person steers or queues input into the turn, `bound_turn_origin`
/// is false and the model's tagged answer is shown to them.
pub fn with_work_verdict(
    result: &mut TaskResult,
    persist_user_display_metadata: Option<&Value>,
    bound_turn_origin: bool,
) {
    let persisted_success = persist_user_display_metadata
        .and_then(|metadata| metadata.get("work_succeeded"))
        .and_then(Value::as_bool)
        == Some(true);
    if persisted_success && bound_turn_origin {
        result.work_succeeded = Some(true);
    }
}

/// A settled verdict is immutable; only successful eligible turns can become
/// silent.
///
/// A `[SILENT] note` tag counts only when the producer reported success
/// (`work_succeeded: true`) and the result is a finished task. A person who
/// spoke into the turn always sees the answer.
#[must_use]
pub fn local_silence_verdict(
    result: &TaskResult,
    kind: Option<&str>,
    expected: Option<bool>,
    candidate: Option<bool>,
) -> bool {
    if let Some(silenced) = result.silenced {
        return silenced;
    }
    if result.person_spoke_into_turn || result.completed == Some(false) {
        return false;
    }
    let producer_notice = kind.is_some_and(|kind| is_producer_notice_display_kind(Some(kind)));
    if producer_notice
        && result.work_succeeded == Some(true)
        && is_silent_task_result(result, result.final_response.as_deref())
    {
        return true;
    }
    let eligible = candidate.unwrap_or_else(|| silence_allowed(kind, expected));
    eligible
        && !result.has_failure_flag()
        && is_intentional_silence_agent_result(
            result,
            result.final_response.as_deref().unwrap_or_default(),
        )
}

/// The status a producer card carries for one internal notice.
///
/// Returns `{}` for a non-producer or empty display text; otherwise includes
/// `display_text` and `work_succeeded: true` when the producer reported every
/// result succeeded.
#[must_use]
pub fn producer_card(
    display_kind: Option<&str>,
    internal: bool,
    display_text: Option<&str>,
    completion_succeeded: Option<bool>,
) -> Value {
    let Some(display_text) = display_text.filter(|text| !text.trim().is_empty()) else {
        return json!({});
    };
    if !internal || !display_kind.is_some_and(|kind| is_producer_notice_display_kind(Some(kind))) {
        return json!({});
    }
    let mut card = Map::new();
    card.insert(
        "display_text".to_owned(),
        Value::String(display_text.to_owned()),
    );
    if completion_succeeded == Some(true) {
        card.insert("work_succeeded".to_owned(), Value::Bool(true));
    }
    Value::Object(card)
}

/// The `/bg` answer payload for one finished side-task result.
#[must_use]
pub fn background_answer(result: &TaskResult) -> BackgroundAnswer {
    let text = result.final_response.clone().unwrap_or_default();
    let silent = is_silent_task_result(result, Some(text.as_str()));
    BackgroundAnswer { text, silent }
}

/// Whether every queued descriptor in one batch reported success.
///
/// A batch keeps `work_succeeded` only when every descriptor carries it.
#[must_use]
pub fn batch_work_succeeded(descriptors: &[Option<bool>]) -> bool {
    !descriptors.is_empty() && descriptors.iter().all(|flag| *flag == Some(true))
}

/// Settle one managed reply's silence verdict and final text.
///
/// A managed sibling bypasses `TurnRunner` but uses the same final marker
/// policy. `work_succeeded` is propagated onto the result before evaluating
/// the verdict.
#[must_use]
pub fn settle_managed_reply(
    result: &TaskResult,
    automation_kind: Option<&str>,
    work_succeeded: bool,
) -> (bool, String) {
    let mut settled = result.clone();
    if work_succeeded {
        settled.work_succeeded = Some(true);
    }
    let silent = local_silence_verdict(&settled, automation_kind, None, None);
    let text = if silent {
        String::new()
    } else {
        result.final_response.clone().unwrap_or_default()
    };
    (silent, text)
}

/// Sanitize an approval prompt's optional title for display.
///
/// Secrets are redacted and control characters removed before the title is
/// accepted, bounded to `MAX_APPROVAL_TITLE_CHARS` characters.
#[must_use]
pub fn approval_prompt_title(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let redacted = Redactor::redact_text(trimmed, None);
    let cleaned: String = redacted
        .chars()
        .filter(|character| !character.is_control())
        .take(MAX_APPROVAL_TITLE_CHARS)
        .collect();
    let cleaned = cleaned.trim();
    (!cleaned.is_empty()).then(|| cleaned.to_owned())
}

/// Attach a sanitized title to one approval prompt JSON object.
pub fn attach_approval_title(prompt: &mut Map<String, Value>, raw_title: Option<&str>) {
    if let Some(title) = raw_title.and_then(approval_prompt_title) {
        prompt.insert("title".to_owned(), Value::String(title));
    }
}

/// Whether `kind` is one of the producer-notice display kinds.
#[must_use]
pub fn is_producer_notice_kind(kind: &str) -> bool {
    PRODUCER_NOTICE_DISPLAY_KINDS.contains(&kind)
}

/// Owner identity pinned beside a live DM intent file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedLiveDmOwner {
    /// Profile home the pinned live session belongs to.
    pub profile_home: String,
    /// Session that requested the delivery.
    pub session_id: String,
    /// Delivery lease held while the live send was in flight.
    pub lease_id: String,
    /// Live session the earlier attempt may have admitted the message to.
    pub live_session_id: String,
}

/// The pinned intent record read from a `<dm>.live.json` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedLiveDmIntent {
    /// Owner identity the pin belongs to.
    pub owner: PinnedLiveDmOwner,
    /// Message text the earlier attempt may have admitted.
    pub message: String,
    /// Delivery id the earlier attempt used.
    pub delivery_id: String,
}

/// Why a pinned live DM intent file could not be trusted.
///
/// `ambiguous_no_resend` is always `true`: the earlier attempt may already
/// have admitted the message, so the sender must NOT resend, and the evidence
/// file is never deleted by the reader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveTargetIntentInvalidError {
    /// File name of the intent path that failed validation.
    pub file_name: String,
    /// Always `true`; see the type documentation.
    pub ambiguous_no_resend: bool,
    /// Human-readable validation failure detail.
    pub detail: String,
}

/// The file name used to identify an intent path in errors.
fn pinned_intent_file_name(intent_path: &std::path::Path) -> String {
    intent_path.file_name().map_or_else(
        || intent_path.to_string_lossy().into_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// Build the always-ambiguous error for one unreadable intent file.
fn invalid_pinned_intent(
    intent_path: &std::path::Path,
    detail: impl Into<String>,
) -> LiveTargetIntentInvalidError {
    LiveTargetIntentInvalidError {
        file_name: pinned_intent_file_name(intent_path),
        ambiguous_no_resend: true,
        detail: detail.into(),
    }
}

/// Read and validate a pinned live DM intent file.
///
/// Accepts an optional leading UTF-8 BOM. Any I/O, UTF-8, syntax, or schema
/// mismatch maps to [`LiveTargetIntentInvalidError`] with
/// `ambiguous_no_resend: true`; `intent_path` is never deleted or modified
/// because the earlier attempt may already have admitted the message.
pub fn read_pinned_live_dm_intent(
    intent_path: &std::path::Path,
) -> Result<PinnedLiveDmIntent, LiveTargetIntentInvalidError> {
    let bytes = std::fs::read(intent_path).map_err(|error| {
        invalid_pinned_intent(
            intent_path,
            format!("intent file could not be read: {error}"),
        )
    })?;
    let text = String::from_utf8(bytes)
        .map_err(|_| invalid_pinned_intent(intent_path, "intent file is not valid UTF-8"))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let value: Value = serde_json::from_str(text).map_err(|error| {
        invalid_pinned_intent(
            intent_path,
            format!("intent file is not valid JSON: {error}"),
        )
    })?;
    let object = value.as_object().ok_or_else(|| {
        invalid_pinned_intent(intent_path, "intent file must contain a JSON object")
    })?;
    let owner_value = object.get("owner").ok_or_else(|| {
        invalid_pinned_intent(intent_path, "intent file is missing the owner object")
    })?;
    let owner_object = owner_value
        .as_object()
        .ok_or_else(|| invalid_pinned_intent(intent_path, "intent owner must be a JSON object"))?;
    let profile_home = owner_object
        .get("profile_home")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            invalid_pinned_intent(intent_path, "intent owner profile_home must be a string")
        })?;
    if profile_home.trim().is_empty() {
        return Err(invalid_pinned_intent(
            intent_path,
            "intent owner profile_home must be non-empty",
        ));
    }
    let owner_field = |name: &str| {
        owner_object
            .get(name)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| {
                invalid_pinned_intent(intent_path, format!("intent owner {name} must be a string"))
            })
    };
    let owner = PinnedLiveDmOwner {
        profile_home: profile_home.to_owned(),
        session_id: owner_field("session_id")?,
        lease_id: owner_field("lease_id")?,
        live_session_id: owner_field("live_session_id")?,
    };
    let message = object
        .get("message")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid_pinned_intent(intent_path, "intent message must be a string"))?
        .to_owned();
    let delivery_id = object
        .get("delivery_id")
        .and_then(Value::as_str)
        .ok_or_else(|| invalid_pinned_intent(intent_path, "intent delivery_id must be a string"))?
        .to_owned();
    Ok(PinnedLiveDmIntent {
        owner,
        message,
        delivery_id,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn only_a_finished_tasks_opening_tag_marks_a_background_answer_silent() {
        for (answer, failed, completed, silent) in [
            ("[SILENT] No changes detected.", false, true, true),
            ("[SILENT] The export stopped halfway.", true, true, false),
            ("[SILENT] The export stopped halfway.", false, false, false),
            (
                "\"[SILENT]\" is the tag a quiet job answers with.",
                false,
                true,
                false,
            ),
            ("\"[SILENT]\"", false, true, false),
            (
                "Silent mode is on; [SILENT] was not needed.",
                false,
                true,
                false,
            ),
        ] {
            let result = TaskResult {
                completed: Some(completed),
                failed,
                final_response: Some(answer.to_owned()),
                ..TaskResult::default()
            };
            let background = background_answer(&result);
            assert_eq!(
                background.to_json(),
                if silent {
                    json!({"text": answer, "silent": true})
                } else {
                    json!({"text": answer})
                }
            );
        }
        let partial = TaskResult {
            partial: true,
            ..TaskResult::finished("[SILENT] partial")
        };
        assert!(!is_silent_task_result(&partial, Some("[SILENT] partial")));
        let interrupted = TaskResult {
            interrupted: true,
            ..TaskResult::finished("[SILENT] stopped")
        };
        assert!(!is_silent_task_result(
            &interrupted,
            Some("[SILENT] stopped")
        ));
        let errored = TaskResult {
            error: Some("disk full".to_owned()),
            ..TaskResult::finished("[SILENT] errored")
        };
        assert!(!is_silent_task_result(&errored, Some("[SILENT] errored")));
    }

    #[test]
    fn bare_marker_is_silent_even_without_a_producer_success() {
        let kind = Some("process_complete");
        let bare = TaskResult::finished("[SILENT]");
        assert!(local_silence_verdict(&bare, kind, None, None));
        let no_reply = TaskResult::finished("NO_REPLY");
        assert!(local_silence_verdict(&no_reply, kind, None, None));

        let unknown_work = TaskResult::finished("[SILENT] note on unknown work");
        assert!(!local_silence_verdict(&unknown_work, kind, None, None));
        let mut succeeded = TaskResult::finished("[SILENT] no changes");
        succeeded.work_succeeded = Some(true);
        assert!(local_silence_verdict(&succeeded, kind, None, None));
        // A failure flag always wins over a producer success.
        succeeded.failed = true;
        assert!(!local_silence_verdict(&succeeded, kind, None, None));
        // A non-producer turn never takes the tagged-note short cut.
        let mut normal = TaskResult::finished("[SILENT] note");
        normal.work_succeeded = Some(true);
        assert!(!local_silence_verdict(&normal, Some("user"), None, None));
        // Expected replies and settled verdicts keep their contract.
        assert!(!local_silence_verdict(&bare, kind, Some(true), None));
        let mut settled = TaskResult::finished("[SILENT]");
        settled.silenced = Some(false);
        assert!(!local_silence_verdict(&settled, kind, None, Some(true)));
    }

    #[test]
    fn a_reply_to_a_turn_a_person_spoke_into_is_shown() {
        for answer in [
            "[SILENT] No changes since last check.",
            "[SILENT]",
            "NO_REPLY",
        ] {
            let mut result = TaskResult::finished(answer);
            result.work_succeeded = Some(true);
            result.person_spoke_into_turn = true;
            assert!(
                !local_silence_verdict(&result, Some("process_complete"), None, None),
                "{answer}"
            );
        }
        let mut result = TaskResult::finished("[SILENT] No changes since last check.");
        result.display_kind = Some("process_complete".to_owned());
        // The producer metadata would have marked success, but a person's
        // steer means the turn no longer owns its producer origin.
        with_work_verdict(&mut result, Some(&json!({"work_succeeded": true})), false);
        assert_eq!(result.work_succeeded, None);
        assert!(!local_silence_verdict(
            &result,
            Some("process_complete"),
            None,
            None
        ));
        let mut owner = TaskResult::finished("[SILENT] No changes since last check.");
        with_work_verdict(&mut owner, Some(&json!({"work_succeeded": true})), true);
        assert_eq!(owner.work_succeeded, Some(true));
        assert!(local_silence_verdict(
            &owner,
            Some("process_complete"),
            None,
            None
        ));
    }

    #[test]
    fn producer_card_carries_success_only_when_completion_succeeded() {
        assert_eq!(
            producer_card(
                Some("process_complete"),
                true,
                Some("Build finished"),
                Some(true)
            ),
            json!({"display_text": "Build finished", "work_succeeded": true})
        );
        assert_eq!(
            producer_card(
                Some("process_complete"),
                true,
                Some("Build failed"),
                Some(false)
            ),
            json!({"display_text": "Build failed"})
        );
        assert_eq!(
            producer_card(
                Some("process_complete"),
                false,
                Some("Build finished"),
                Some(true)
            ),
            json!({})
        );
        assert_eq!(
            producer_card(Some("user"), true, Some("hi"), Some(true)),
            json!({})
        );
        assert_eq!(
            producer_card(Some("process_complete"), true, Some("   "), Some(true)),
            json!({})
        );
    }

    #[test]
    fn batch_and_managed_settlement_follow_the_same_silence_policy() {
        assert!(batch_work_succeeded(&[Some(true), Some(true)]));
        assert!(!batch_work_succeeded(&[Some(true), Some(false)]));
        assert!(!batch_work_succeeded(&[Some(true), None]));
        assert!(!batch_work_succeeded(&[]));

        let result = TaskResult::finished("[SILENT] quiet");
        let (silent, text) = settle_managed_reply(&result, Some("process_complete"), true);
        assert!(silent);
        assert_eq!(text, "");
        let (silent, text) = settle_managed_reply(&result, Some("process_complete"), false);
        assert!(!silent);
        assert_eq!(text, "[SILENT] quiet");
        let (silent, text) = settle_managed_reply(
            &TaskResult::finished("done"),
            Some("process_complete"),
            true,
        );
        assert!(!silent);
        assert_eq!(text, "done");
    }

    #[test]
    fn approval_prompt_title_is_optional_and_sanitized() {
        assert_eq!(approval_prompt_title("   "), None);
        assert_eq!(
            approval_prompt_title("  Publish release?  "),
            Some("Publish release?".to_owned())
        );
        assert_eq!(
            approval_prompt_title("Publish\nrelease\u{0007} now?"),
            Some("Publishrelease now?".to_owned())
        );
        let mut prompt = Map::new();
        prompt.insert("command".to_owned(), json!("release"));
        attach_approval_title(&mut prompt, Some("Publish release?"));
        assert_eq!(prompt.get("title"), Some(&json!("Publish release?")));
        attach_approval_title(&mut prompt, None);
        assert_eq!(prompt.get("title"), Some(&json!("Publish release?")));
        assert!(is_producer_notice_kind("process_complete"));
        assert!(!is_producer_notice_kind("user"));
    }

    fn pinned_intent_json() -> Value {
        json!({
            "owner": {
                "profile_home": "/profiles/alpha",
                "session_id": "session-1",
                "lease_id": "lease-1",
                "live_session_id": "live-1",
            },
            "message": "hello there",
            "delivery_id": "delivery-1",
        })
    }

    fn expected_pinned_intent() -> PinnedLiveDmIntent {
        PinnedLiveDmIntent {
            owner: PinnedLiveDmOwner {
                profile_home: "/profiles/alpha".to_owned(),
                session_id: "session-1".to_owned(),
                lease_id: "lease-1".to_owned(),
                live_session_id: "live-1".to_owned(),
            },
            message: "hello there".to_owned(),
            delivery_id: "delivery-1".to_owned(),
        }
    }

    #[test]
    fn pinned_live_dm_intent_accepts_utf8_and_bom_pins() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("alpha.live.json");
        std::fs::write(&path, pinned_intent_json().to_string()).unwrap();
        assert_eq!(
            read_pinned_live_dm_intent(&path).unwrap(),
            expected_pinned_intent()
        );

        // An optional leading UTF-8 BOM is stripped before parsing.
        std::fs::write(&path, format!("\u{feff}{}", pinned_intent_json())).unwrap();
        assert_eq!(
            read_pinned_live_dm_intent(&path).unwrap(),
            expected_pinned_intent()
        );
    }

    #[test]
    fn corrupt_pinned_live_dm_intents_fail_without_touching_the_file() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("bravo.live.json");
        let corrupt: Vec<Vec<u8>> = vec![
            b"{\"owner\": {\"profile_home\"".to_vec(),
            b"\xff\xfe\x00bad".to_vec(),
            b"{\"owner\": {\"session_id\": \"s\"}}".to_vec(),
            b"{\"owner\": {\"profile_home\": \"   \", \"session_id\": \"s\", \"lease_id\": \"l\", \"live_session_id\": \"v\"}, \"message\": \"m\", \"delivery_id\": \"d\"}".to_vec(),
            b"{\"owner\": {\"profile_home\": \"/p\", \"session_id\": \"s\", \"lease_id\": \"l\", \"live_session_id\": \"v\"}, \"delivery_id\": \"d\"}".to_vec(),
            b"[]".to_vec(),
        ];
        for raw in &corrupt {
            std::fs::write(&path, raw).unwrap();
            let error = read_pinned_live_dm_intent(&path).unwrap_err();
            assert!(error.ambiguous_no_resend, "{error:?}");
            assert_eq!(error.file_name, "bravo.live.json");
            assert_ne!(error.detail, "");
            assert_eq!(
                std::fs::read(&path).unwrap(),
                *raw,
                "the corrupt evidence file must stay untouched"
            );
        }

        // A missing file is also an ambiguous failure, and never a deletion.
        let missing = temp.path().join("missing.live.json");
        let error = read_pinned_live_dm_intent(&missing).unwrap_err();
        assert!(error.ambiguous_no_resend);
        assert_eq!(error.file_name, "missing.live.json");
        assert!(!missing.exists());
    }
}
