//! Author-aware final-turn presentation for human and bot peers.
//!
//! Stream adoption, reconciliation, and queued delivery all call the same
//! presenter. Runtime notices and empty terminals never recursively trigger a
//! bot, while automatically appended media survives without a silence marker.

#![forbid(unsafe_code)]

/// The turn facts needed to distinguish model output from runtime copy.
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
}

/// Separate display text and attachment suffix after presentation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PresentedReply {
    /// Words safe to display to this reply's actual author.
    pub words: String,
    /// Automatic attachments that should still be delivered.
    pub media: String,
}

/// Only an explicit bot source suppresses automatic runtime notices.
#[must_use]
pub const fn automatic_notices_allowed(is_bot: Option<bool>) -> bool {
    !matches!(is_bot, Some(true))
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
    !automatic_notices_allowed(is_bot)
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
    if runtime_copy_withheld(is_bot, result, text) {
        return PresentedReply {
            words: String::new(),
            media: if result.failed { String::new() } else { media },
        };
    }
    let silence_marker = matches!(text.trim(), "NO_REPLY" | "[SILENT]");
    if result.intentional_silence && silence_marker {
        return PresentedReply {
            words: String::new(),
            media,
        };
    }
    if !media.is_empty() && (result.intentional_silence || text.trim() == "NO_REPLY") {
        return PresentedReply {
            words: String::new(),
            media,
        };
    }
    let words = if automatic_notices_allowed(is_bot)
        && (is_exhausted_empty_terminal(result, text) || text.trim() == "(empty)")
    {
        empty_turn_explainer(result.model.as_deref())
    } else {
        text.to_owned()
    };
    PresentedReply { words, media }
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
}
