//! Author-aware final-turn presentation for human and bot peers.
//!
//! Stream adoption, reconciliation, and queued delivery all call the same
//! presenter. Runtime notices and empty terminals never recursively trigger a
//! bot, while automatically appended media survives without a silence marker.

#![forbid(unsafe_code)]

use hermes_core::I18nCatalog;

/// The turn facts needed to distinguish model output from runtime copy.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BotTurnResult {
    /// Whether execution failed before producing a model answer.
    pub failed: bool,
    /// Stable terminal reason, such as `empty_response_exhausted`.
    pub turn_exit_reason: Option<String>,
    /// Served model name used by the canonical empty-turn explanation.
    pub model: Option<String>,
    /// Exact attachment suffix appended automatically by the gateway.
    pub auto_media_suffix: Option<String>,
    /// Whether the agent explicitly requested silence.
    pub intentional_silence: bool,
    /// Whether this turn's reply is published as a GitHub PR or issue comment.
    pub replies_on_github: bool,
    /// Model answer retained before a failed or cut-off run.
    pub answer_text: Option<String>,
    /// Whether the run failed in a proxied stream.
    pub proxy_error: bool,
    /// Whether the final text is runtime copy rather than a model answer.
    pub runtime_reply: bool,
    /// A producer's explicit statement that answer text survived the failure.
    pub answer_kept: Option<bool>,
    /// Localized public-failure line, falling back to [`PUBLIC_RUN_FAILED_NOTICE`].
    pub localized_failure_notice: Option<String>,
}

/// Separate display text and attachment suffix after presentation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PresentedReply {
    /// Words safe to display to this reply's actual author.
    pub words: String,
    /// Automatic attachments that should still be delivered.
    pub media: String,
}

/// Whether a turn may receive automatic runtime notices.
///
/// A known bot never receives them, and neither does a turn whose reply is
/// published on GitHub: a public PR comment cannot be edited afterwards.
#[must_use]
pub const fn automatic_notices_allowed(is_bot: Option<bool>, replies_on_github: bool) -> bool {
    !matches!(is_bot, Some(true)) && !replies_on_github
}

/// Canonical runtime explanation for an exhausted empty turn.
#[must_use]
pub fn empty_turn_explainer(model: Option<&str>) -> String {
    let model = model
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .unwrap_or("The model");
    format!(
        "{model} didn't produce a reply this time, even after retries. \
         Send `continue` to try again, or switch models with /model."
    )
}

fn without_no_reply_prefix(text: &str) -> &str {
    for prefix in ["NO_REPLY\n", "NO_REPLY: "] {
        if let Some(rest) = text.strip_prefix(prefix) {
            return rest;
        }
    }
    text
}

/// Recognize only the complete empty sentinel or canonical exhausted-turn
/// explanation, never a longer answer that merely contains that text.
#[must_use]
pub fn is_exhausted_empty_terminal(result: &BotTurnResult, text: &str) -> bool {
    if result.turn_exit_reason.as_deref() != Some("empty_response_exhausted") {
        return false;
    }
    let trimmed = text.trim();
    if trimmed == "(empty)" {
        return true;
    }
    let candidate = without_no_reply_prefix(trimmed);
    candidate == empty_turn_explainer(result.model.as_deref())
        || candidate == empty_turn_explainer(None)
        || candidate == empty_turn_explainer(Some(""))
}

/// Whether final text is runtime copy that a bot peer must not receive.
/// Failed turns are judged from the actual reply author, including queued chains.
#[must_use]
pub fn runtime_copy_withheld(is_bot: Option<bool>, result: &BotTurnResult, text: &str) -> bool {
    !automatic_notices_allowed(is_bot, result.replies_on_github)
        && (result.failed || text.trim() == "(empty)" || is_exhausted_empty_terminal(result, text))
}

fn split_automatic_media<'a>(result: &BotTurnResult, text: &'a str) -> (&'a str, String) {
    let Some(media) = result
        .auto_media_suffix
        .as_deref()
        .filter(|media| !media.is_empty())
    else {
        return (text, String::new());
    };
    text.strip_suffix(media)
        .map_or((text, String::new()), |words| (words, media.to_owned()))
}

/// Present one final response identically for streaming, reconcile, and queued
/// egress, using `is_bot` for the reply's actual destination author.
#[must_use]
pub fn present_reply(
    is_bot: Option<bool>,
    result: &BotTurnResult,
    final_text: &str,
) -> PresentedReply {
    let (text, media) = split_automatic_media(result, final_text);
    let silence_marker = matches!(text.trim(), "NO_REPLY" | "[SILENT]");
    if result.intentional_silence && silence_marker {
        return PresentedReply {
            words: String::new(),
            media,
        };
    }
    if result.replies_on_github
        && (!text.trim().is_empty()
            || result.failed
            || result.proxy_error
            || result.answer_text.is_some())
    {
        return present_public_reply(result, text, media);
    }
    if runtime_copy_withheld(is_bot, result, text) {
        return PresentedReply {
            words: String::new(),
            media: if result.failed { String::new() } else { media },
        };
    }
    if !media.is_empty() && (result.intentional_silence || text.trim() == "NO_REPLY") {
        return PresentedReply {
            words: String::new(),
            media,
        };
    }
    let words = if automatic_notices_allowed(is_bot, result.replies_on_github)
        && (is_exhausted_empty_terminal(result, text) || text.trim() == "(empty)")
    {
        empty_turn_explainer(result.model.as_deref())
    } else {
        text.to_owned()
    };
    PresentedReply { words, media }
}

/// Present a public GitHub turn without retry copy, provider diagnostics, or
/// any other runtime line. A retained model answer stays ahead of the one
/// neutral notice; a failed turn otherwise gets only that notice.
fn present_public_reply(result: &BotTurnResult, text: &str, media: String) -> PresentedReply {
    let notice = result
        .localized_failure_notice
        .as_deref()
        .map(str::trim)
        .filter(|notice| !notice.is_empty())
        .unwrap_or(PUBLIC_RUN_FAILED_NOTICE);
    if let Some(answer) = result
        .answer_text
        .as_deref()
        .map(str::trim)
        .filter(|answer| !answer.is_empty())
    {
        return PresentedReply {
            words: format!("{answer}\n\n{notice}"),
            media: String::new(),
        };
    }
    let runtime_copy = result.failed
        || result.proxy_error
        || result.runtime_reply
        || result.answer_kept == Some(false)
        || text.trim() == "(empty)"
        || is_exhausted_empty_terminal(result, text);
    if text.trim().is_empty() || runtime_copy {
        return PresentedReply {
            words: notice.to_owned(),
            media: String::new(),
        };
    }
    PresentedReply {
        words: text.to_owned(),
        media,
    }
}

/// Join presented words and automatic attachments for any final-text route.
/// Media-only replies discard leading whitespace without exposing `NO_REPLY`.
#[must_use]
pub fn reply_for_author(is_bot: Option<bool>, result: &BotTurnResult, final_text: &str) -> String {
    let presented = present_reply(is_bot, result, final_text);
    if presented.words.is_empty() {
        presented.media.trim_start_matches(['\r', '\n']).to_owned()
    } else {
        format!("{}{}", presented.words, presented.media)
    }
}

/// The neutral line a failed turn posts on a public GitHub PR/issue comment,
/// so its author is not left waiting for a review. The cause stays in the
/// gateway log.
pub const PUBLIC_RUN_FAILED_NOTICE: &str = "⚠️ This automated run failed before it could finish. Whoever runs this bot can find the cause in its gateway log.";

/// Locale key of the neutral public-failure notice.
pub const PUBLIC_RUN_FAILED_NOTICE_KEY: &str = "gateway.errors.public_run_failed";

/// Whether the turn this context runs posts its reply as a PR/issue comment
/// (`deliver: github_comment`): a public page, so only the model's answer may
/// reach it.
#[must_use]
pub fn turn_replies_on_github(delivery_platforms: Option<&[String]>) -> bool {
    delivery_platforms.is_some_and(|platforms| {
        platforms
            .iter()
            .any(|platform| platform == "github_comment")
    })
}

/// The one line a failed turn posts on GitHub; `None` for every other turn.
#[must_use]
pub fn public_failure_notice(replies_on_github: bool) -> Option<&'static str> {
    if replies_on_github {
        Some(PUBLIC_RUN_FAILED_NOTICE)
    } else {
        None
    }
}

/// The localized neutral line for a public GitHub failure, falling back to the
/// bundled English copy when the catalog has no entry or no locale is supplied.
#[must_use]
pub fn localized_public_failure_notice(
    replies_on_github: bool,
    locale: Option<&I18nCatalog>,
) -> Option<String> {
    public_failure_notice(replies_on_github).map(|fallback| {
        locale
            .and_then(|catalog| catalog.get(PUBLIC_RUN_FAILED_NOTICE_KEY))
            .map_or_else(|| fallback.to_owned(), str::to_owned)
    })
}

/// Whether, and why, a proxied chat stream says its turn failed.
///
/// A length stop also carries an `error`, but its text is the reply. A remote
/// Hermes that failed before it streamed anything sends its own failure copy
/// as one content frame: that is not an answer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProxyStreamEnding {
    /// The stream's failure cause, empty when the stream did not fail.
    pub cause: String,
    /// How many content frames carried text.
    pub pieces: usize,
    /// Whether the failing frame came from Hermes itself.
    pub from_hermes: bool,
    /// The model prefix already on the wire, when the finish frame named it.
    pub answer_prefix: Option<usize>,
}

/// What a settled proxy stream adds to the turn result.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProxyStreamSettlement {
    /// Whether the stream ended in an error (or carried no answer).
    pub proxy_error: bool,
    /// The model's answer text, when the stream failed or was cut off.
    pub answer_text: Option<String>,
}

impl ProxyStreamEnding {
    /// Read one stream frame. A length stop also carries an `error`, but its
    /// text is the reply.
    pub fn note(&mut self, frame: &serde_json::Value, content: &str) {
        if !content.is_empty() {
            self.pieces += 1;
        }
        let choices = frame.get("choices").and_then(serde_json::Value::as_array);
        let error = frame.get("error");
        let finish = match choices {
            Some(choices) if !choices.is_empty() => choices
                .first()
                .and_then(|choice| choice.get("finish_reason"))
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned),
            _ => error.is_some().then(|| "error".to_owned()),
        };
        let extra = frame.get("hermes").and_then(serde_json::Value::as_object);
        let prefix = extra
            .and_then(|extra| extra.get("answer_prefix_chars"))
            .and_then(serde_json::Value::as_u64);
        if let Some(prefix) = prefix {
            self.answer_prefix = Some(usize::try_from(prefix).unwrap_or(usize::MAX));
        }
        let content_streamed = extra
            .and_then(|extra| extra.get("content_streamed"))
            .and_then(serde_json::Value::as_bool);
        let failed = matches!(finish.as_deref(), Some("error" | "cancelled"))
            || (finish.as_deref() == Some("length") && self.answer_prefix == Some(0));
        if failed {
            let message = error.map(error_message_text);
            self.cause = message
                .filter(|message| !message.is_empty())
                .unwrap_or_else(|| {
                    format!(
                        "no details sent (finish_reason={})",
                        finish.unwrap_or_default()
                    )
                });
            self.from_hermes = frame.get("hermes").is_some() && content_streamed != Some(true);
        }
    }

    /// Settle the stream: log the cause for the operator and return the turn
    /// result's `proxy_error` and, when the stream failed or was cut off, the
    /// model's `answer_text`.
    pub fn settle(&self, text: &str, cut_off: &str, proxy: &str) -> ProxyStreamSettlement {
        if !self.cause.is_empty() {
            tracing::warn!(
                "Proxy stream from {proxy} ended in an error: {}",
                truncate_for_log(&self.cause, 500)
            );
            if let Some(prefix) = self.answer_prefix {
                return ProxyStreamSettlement {
                    proxy_error: true,
                    answer_text: Some(text.chars().take(prefix).collect()),
                };
            }
        }
        let runtime_text = !self.cause.is_empty()
            && (text.contains(&self.cause) || (self.from_hermes && self.pieces == 1));
        let answer_text = if (!self.cause.is_empty() || !cut_off.is_empty())
            && !runtime_text
            && crate::server::proxied_reply_needs_final_send(text, self.pieces > 0)
        {
            Some(text.to_owned())
        } else {
            None
        };
        ProxyStreamSettlement {
            proxy_error: !self.cause.is_empty() || text.is_empty(),
            answer_text,
        }
    }
}

fn error_message_text(error: &serde_json::Value) -> String {
    if let Some(message) = error.get("message") {
        return message
            .as_str()
            .map_or_else(|| message.to_string(), str::to_owned);
    }
    error
        .as_str()
        .map_or_else(|| error.to_string(), str::to_owned)
}

fn truncate_for_log(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    let mut truncated: String = text.chars().take(max_chars).collect();
    truncated.push_str("...");
    truncated
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;

    fn exhausted(media: &str) -> BotTurnResult {
        BotTurnResult {
            turn_exit_reason: Some("empty_response_exhausted".to_owned()),
            model: Some("model-a".to_owned()),
            auto_media_suffix: Some(media.to_owned()),
            ..BotTurnResult::default()
        }
    }

    #[test]
    fn bots_get_neither_empty_terminals_nor_failed_turn_copy() {
        let exhausted = exhausted("");
        for text in ["(empty)", &empty_turn_explainer(Some("model-a"))] {
            assert_eq!(reply_for_author(Some(true), &exhausted, text), "");
            assert!(!reply_for_author(None, &exhausted, text).is_empty());
        }
        let failed = BotTurnResult {
            failed: true,
            auto_media_suffix: Some("\nMEDIA:/tmp/no.png".to_owned()),
            ..BotTurnResult::default()
        };
        assert_eq!(reply_for_author(Some(true), &failed, "turn failed"), "");
        assert_eq!(
            reply_for_author(Some(false), &failed, "turn failed"),
            "turn failed"
        );
        assert!(!runtime_copy_withheld(None, &exhausted, "partial answer"));
    }

    #[test]
    fn every_route_can_share_one_author_aware_final_text() {
        let result = BotTurnResult::default();
        for _route in ["stream", "reconcile", "queued-first", "final-shaping"] {
            assert_eq!(
                reply_for_author(Some(true), &result, "ordinary answer"),
                "ordinary answer"
            );
            assert_eq!(
                reply_for_author(Some(false), &result, "ordinary answer"),
                "ordinary answer"
            );
        }
    }

    #[test]
    fn automatic_images_survive_empty_and_silent_replies_without_marker() {
        let media = "\nMEDIA:/tmp/chart.png";
        let exhausted = exhausted(media);
        let text = format!("{}{media}", empty_turn_explainer(Some("model-a")));
        assert_eq!(present_reply(Some(true), &exhausted, &text).media, media);
        assert_eq!(
            reply_for_author(Some(true), &exhausted, &text),
            "MEDIA:/tmp/chart.png"
        );
        let silent = BotTurnResult {
            intentional_silence: true,
            auto_media_suffix: Some(media.to_owned()),
            ..BotTurnResult::default()
        };
        let tagged = format!("NO_REPLY{media}");
        assert_eq!(
            reply_for_author(Some(false), &silent, &tagged),
            "MEDIA:/tmp/chart.png"
        );
        assert_eq!(silent.auto_media_suffix.as_deref(), Some(media));
    }

    #[test]
    fn text_only_intentional_silence_suppresses_markers_for_humans_and_bots() {
        let silent = BotTurnResult {
            intentional_silence: true,
            ..BotTurnResult::default()
        };
        for is_bot in [Some(true), Some(false)] {
            for marker in ["NO_REPLY", "[SILENT]"] {
                let text = format!(" \n{marker}\n");
                assert!(present_reply(is_bot, &silent, &text).words.is_empty());
                assert_eq!(reply_for_author(is_bot, &silent, &text), "");
            }
        }
    }

    #[test]
    fn github_turns_post_the_neutral_line_and_others_post_nothing() {
        assert!(!turn_replies_on_github(None));
        assert!(!turn_replies_on_github(Some(&[])));
        assert!(!turn_replies_on_github(Some(&["telegram".to_owned()])));
        assert!(turn_replies_on_github(Some(&[
            "telegram".to_owned(),
            "github_comment".to_owned(),
        ])));
        assert_eq!(public_failure_notice(false), None);
        assert_eq!(public_failure_notice(true), Some(PUBLIC_RUN_FAILED_NOTICE));
        assert_eq!(localized_public_failure_notice(false, None), None);
        assert_eq!(
            localized_public_failure_notice(true, None).as_deref(),
            Some(PUBLIC_RUN_FAILED_NOTICE)
        );
        assert!(automatic_notices_allowed(None, false));
        assert!(automatic_notices_allowed(Some(false), false));
        assert!(!automatic_notices_allowed(Some(true), false));
        assert!(!automatic_notices_allowed(None, true));
    }

    #[test]
    fn public_github_failures_keep_only_an_answer_and_the_neutral_notice() {
        let failed = BotTurnResult {
            failed: true,
            replies_on_github: true,
            ..BotTurnResult::default()
        };
        let presented = present_reply(
            None,
            &failed,
            "provider error: HTTP 401 for account alice at api.example.invalid",
        );
        assert_eq!(presented.words, PUBLIC_RUN_FAILED_NOTICE);
        assert!(!presented.words.contains("alice"));
        assert!(!presented.words.contains("HTTP 401"));

        let retained = BotTurnResult {
            failed: true,
            replies_on_github: true,
            answer_text: Some("The model answer survived.".to_owned()),
            ..BotTurnResult::default()
        };
        assert_eq!(
            present_reply(None, &retained, "upstream exploded").words,
            format!("The model answer survived.\n\n{PUBLIC_RUN_FAILED_NOTICE}")
        );

        let localized = BotTurnResult {
            failed: true,
            replies_on_github: true,
            localized_failure_notice: Some("localized failure".to_owned()),
            ..BotTurnResult::default()
        };
        assert_eq!(
            present_reply(None, &localized, "upstream exploded").words,
            "localized failure"
        );

        let ordinary = BotTurnResult {
            replies_on_github: true,
            ..BotTurnResult::default()
        };
        assert_eq!(
            present_reply(None, &ordinary, "ordinary model answer").words,
            "ordinary model answer"
        );

        let non_github = BotTurnResult {
            failed: true,
            ..BotTurnResult::default()
        };
        assert_eq!(
            present_reply(None, &non_github, "provider error text").words,
            "provider error text"
        );
    }

    #[test]
    fn proxy_stream_ending_reads_finish_reasons_and_the_hermes_prefix() {
        let mut ending = ProxyStreamEnding::default();
        ending.note(
            &serde_json::json!({"choices": [{"delta": {"content": "hel"}}]}),
            "hel",
        );
        assert_eq!(ending.pieces, 1);
        assert!(ending.cause.is_empty());
        ending.note(
            &serde_json::json!({
                "choices": [{"finish_reason": "length"}],
                "hermes": {"answer_prefix_chars": 3, "content_streamed": true}
            }),
            "",
        );
        assert_eq!(ending.answer_prefix, Some(3));
        assert!(ending.cause.is_empty());
        ending.note(
            &serde_json::json!({
                "choices": [{"finish_reason": "length"}],
                "hermes": {"answer_prefix_chars": 0}
            }),
            "",
        );
        assert_eq!(ending.cause, "no details sent (finish_reason=length)");
        assert!(ending.from_hermes);
    }

    #[test]
    fn proxy_stream_ending_records_an_error_behind_empty_choices() {
        let mut ending = ProxyStreamEnding::default();
        ending.note(
            &serde_json::json!({
                "choices": [],
                "error": {"message": "denied"}
            }),
            "",
        );
        assert_eq!(ending.cause, "denied");
        assert!(!ending.from_hermes);
    }

    #[test]
    fn proxy_stream_ending_settles_a_failed_stream_with_its_model_prefix() {
        let mut ending = ProxyStreamEnding::default();
        ending.note(
            &serde_json::json!({
                "choices": [{"finish_reason": "error"}],
                "error": {"message": "upstream exploded"},
                "hermes": {"answer_prefix_chars": 5}
            }),
            "",
        );
        let settled = ending.settle("hello world", "", "https://proxy.example.com");
        assert!(settled.proxy_error);
        assert_eq!(settled.answer_text.as_deref(), Some("hello"));
    }

    #[test]
    fn proxy_stream_ending_keeps_a_failed_answer_but_not_hermes_own_copy() {
        let mut ending = ProxyStreamEnding::default();
        ending.note(
            &serde_json::json!({
                "choices": [{"finish_reason": "error"}],
                "error": {"message": "upstream exploded"}
            }),
            "",
        );
        let kept = ending.settle("the model answer", "", "proxy");
        assert!(kept.proxy_error);
        assert_eq!(kept.answer_text.as_deref(), Some("the model answer"));
        let hermes_copy = ProxyStreamEnding {
            cause: "upstream exploded".to_owned(),
            pieces: 1,
            from_hermes: true,
            answer_prefix: None,
        };
        let runtime = hermes_copy.settle("upstream exploded", "", "proxy");
        assert!(runtime.proxy_error);
        assert_eq!(runtime.answer_text, None);
        let empty = ProxyStreamEnding::default();
        let no_text = empty.settle("", "", "proxy");
        assert!(no_text.proxy_error);
        assert_eq!(no_text.answer_text, None);
    }

    #[test]
    fn proxy_stream_ending_keeps_a_cut_off_turns_answer_text() {
        let ending = ProxyStreamEnding::default();
        let settled = ending.settle("partial answer", "stream closed early", "proxy");
        assert!(!settled.proxy_error);
        assert_eq!(settled.answer_text.as_deref(), Some("partial answer"));
    }
}
