//! Shared wording guards for replies that announce work or wait on the user.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::sync::LazyLock;

use regex::{Captures, Regex};
use serde_json::Value;

use crate::compaction::row_kinds::strip_think_blocks;

macro_rules! linear_regex {
    ($name:ident, $pattern:expr) => {
        static $name: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(&$pattern).ok());
    };
}

linear_regex!(
    FUTURE_RE,
    r"\b(i['’]ll|i will|let me|i can do that|i can help with that)\b"
);
linear_regex!(
    ACTION_RE,
    r"\b(?:re-?)?(?:look into|look at|inspect|scan|check|analyz|review|explore|read(?:s|ing)?\b|open|run|test|fix|debug|search|find|walkthrough|report back|summarize)"
);
linear_regex!(
    WORKSPACE_RE,
    r"(?:directory|current dir|cwd|repo(?:s|sitory|sitories)?|codebases?|projects?|folders?|filesystems?|file tree|files|path(?:s|names?)?)"
);
linear_regex!(
    GATED_DECISION_RE,
    r"\b(?:once|after|until|as soon as)\s+you\s+(?:decide|choose|pick|reply|respond|let me know)\b"
);
linear_regex!(
    GATED_APPROVAL_RE,
    r"\b(?:once|after|until|as soon as|when|whenever|if|unless)\s+you(?:\s+(?:explicitly\s+|separately\s+)?(?:approve|confirm|authori[sz]e|agree|say (?:so|go|yes|the word)|give (?:me|the go|your)|tell me)\b|(?:['’]ve| have)\s+(?:approved|confirmed|authori[sz]ed|agreed|decided|replied|responded|told me|given me)\b|(?:['’]d| would)\s+(?:like|prefer|rather)\b|\s+(?:want|prefer)\b)"
);
linear_regex!(
    GATED_SEND_RE,
    r"\b(?:once|as soon as)\s+you\s+(?:send|share|provide|upload)\b"
);
linear_regex!(
    GATED_REPLY_RE,
    format!(r"\b(?:once|after|when|as soon as) i (?:have|get) your {REPLY_PATTERN}")
);
linear_regex!(
    PENDING_REPLY_RE,
    format!(r"\b(?:pending|only with|with) your {REPLY_PATTERN}")
);
linear_regex!(
    GATED_OK_RE,
    r"\bif (?:that|this|it)(?:['’]s| is| works| sounds) (?:ok|okay|fine|good|all right|alright|for) (?:with |by |to )?you\b"
);
linear_regex!(
    EVENT_RE,
    r"\b(?:that|which|what|where|how|why|whether)\b.*\b(?:happens?|fails?|crash(?:es)?|breaks?|appears?|shows?|opens?|runs?|fires?|occurs?|changes?|loads?|renders?|is|are|gets?)\b"
);
linear_regex!(
    UI_OBJECT_RE,
    r"^ (?:the|a|an) (?:[\w-]+ ){0,2}(?:dialog|popup|modal|window|menu|button|form)\b"
);
linear_regex!(LIMIT_RE, r"\b(?:without|not|nothing|no|never)\b|n['’]t\b");
linear_regex!(LEAD_RE, r"\b(?:will|can|let me)\b|['’]ll\b");
linear_regex!(
    DIRECT_GO_RE,
    r"\b(?:give|send)\s+(?:me\s+)?(?:a\s+|the\s+|your\s+)?(?:clear\s+|explicit\s+)?(?:go|go-ahead|green light)\b"
);
linear_regex!(
    ASK_TELL_RE,
    r"(?:^|[,;:\x{2014}\x{2013}-]\s*|\b(?:please|just|and|or|then|so)\s+)(?:let me know|tell me)\s+(?:when|once|which|whether|what|how|if you)\b"
);
linear_regex!(
    ASK_SAY_RE,
    r#"(?:^|[,;:\x{2014}\x{2013}-]\s*|\b(?:please|just|and|or|then|so)\s+)(?:say|reply|respond)\s+(?:with\b|when\b|once\b|go\b|the word\b|["“'‘`*])"#
);
linear_regex!(
    ASK_EXPLICIT_RE,
    r"\b(?:please|explicitly)\s+(?:explicitly\s+)?(?:confirm|approve|authori[sz]e|initiate|choose|pick|select|decide|reply|respond)\b"
);
linear_regex!(
    ASK_READY_RE,
    r"\b(?:when|whenever|once|if)\s+you(?:['’]re| are)\s+(?:ready|happy|good to go)\b|\bready when you are\b"
);
linear_regex!(WHEN_READY_RE, r"\bwhen(?:ever)? ready\b");
linear_regex!(WAIT_PREFIX_RE, r"^(?:then |next,? |now )?(?:i\b|let me\b)");
linear_regex!(
    WH_QUESTION_RE,
    r"^(?:which|what|where|when|how)\b[^?]*\b(?:do|would|will|can|could|did|are) you\b[^?]*\?"
);
linear_regex!(
    OFFER_QUESTION_RE,
    r"\b(?:shall|should|may|can) i\b[^?]*\?|\b(?:do you want|would you like|want) me to\b[^?]*\?"
);
linear_regex!(
    USER_QUESTION_RE,
    r"^(?:can|could) you\b[^?]*\?|\bok(?:ay)? to (?:proceed|start|continue|go)\b[^?]*\?"
);
linear_regex!(
    ASK_WAIT_RE,
    format!(
        r"^(?:(?:for now|next|now|so|then),?\s+)?(?:i['’]ll |i will |i['’]m |i am |let me )?(?:now )?(?:(?:pause|stop|hold)(?: here)? and )?(?:(?:wait|hold|holding|pause|pausing|waiting)(?: here)? (?:for|on|until) (?:you\b|your {REPLY_PATTERN})|await(?:ing)? your {REPLY_PATTERN})"
    )
);
linear_regex!(
    ASK_NEED_RE,
    format!(
        r"^(?:(?:next|now|so),? )?i(?: will|['’]ll)?(?: now)? need (?:you to\b|your {REPLY_PATTERN})"
    )
);
linear_regex!(
    ASK_NOT_UNTIL_RE,
    r"\bi (?:won['’]t|will not) .*\b(?:until|unless|before) you\b"
);
linear_regex!(
    OPTIONAL_RE,
    r"\b(?:let me know|tell me) if you(?:['’]d| would)? (?:want|like|need|have|prefer|see|notice|find|spot)\b"
);
linear_regex!(
    REQUEST_RE,
    r"^(?:please|give|send|say|reply|respond|tell me|let me know)\b"
);
linear_regex!(
    CHANGE_RE,
    r"\b(?:chang|edit|modif|writ|delet|remov|deploy|push|commit|merg|install|touch|appl(?:y|i)|publish|releas|migrat|production)"
);
linear_regex!(QUOTED_RE, r#"“[^”\n]*”|\"[^\"\n]*\"|`[^`\n]*`|‘[^’\n]*’"#);
linear_regex!(
    MEANWHILE_RE,
    r"\b(?:meanwhile|in the meantime|while (?:you|i wait)|right now)\b"
);
linear_regex!(
    WORKS_RE,
    r"\bi (?:will|can)\b|\blet me\b|\bi['’]ll\b|\bi(?:['’]m| am) \w+ing\b"
);
linear_regex!(ONGOING_RE, r"^\w+ing\b.*\bnow$");
linear_regex!(
    TRAILING_CONTINUE_RE,
    r"(?i)(?:\blet me now\b|\bi(?:['’])?ll now\b|\bi will now\b|\bnow i(?:['’]ll| will)\b|\bnext[,:] i\b)[^.!?\n]{0,100}[.:\x{2026}]?\s*$"
);
linear_regex!(
    ACTION_CLAUSE_RE,
    r"(?:^|[.!\x{2026}\x{2014}\x{2013}]\s+|\n+\s*|,\s+then\s+)(?:(?P<transition>then)\s+)?(?P<action>(?:re)?launching|(?:re)?starting|creating|checking|running|writing|opening|reading|inspecting|reviewing|testing|debugging|searching|fixing)\b"
);
linear_regex!(LIST_ITEM_PREFIX_RE, r"(?:^|\n)\s*(?:[-*+]|\d+[.)])\s*$");
linear_regex!(NUMBERED_ITEM_RE, r"(?:^|\s)(\d+)[.)]\s");
linear_regex!(
    STATUS_NUMBER_RE,
    r"\b(?P<label>exit\s+code|attempt|step|retry)\s+(?P<number>\d+)[.)]\s"
);
linear_regex!(QUESTION_RE, r#"\?(?:\s|$|["'’”)\]\\])"#);
linear_regex!(
    ALLOWED_TRAILING_ACTION_RE,
    r"^\s*(?:will\s+report\s+back|then\s+(?:launching|relaunching|starting|restarting|creating)\s+(?:it|(?:the\s+)?(?:session|worker|agent|job|process))|(?:checking|reading|opening|inspecting)\s+(?:the\s+)?(?:log|output))\s*[.!\x{2026}]?\s*$"
);
linear_regex!(
    LAUNCH_NOW_RE,
    r"^\s+(?:(?:it|(?:the\s+)?(?:session|worker|agent|job|process)|(?:the\s+)?migration\s+file\s+in\s+the\s+repo)\s+)?now(?:\s*\([^)]*\))?\s*$"
);
linear_regex!(
    RUN_NOW_RE,
    r"^\s+(?:(?:it|(?:the\s+)?(?:(?:repo\s+)?suite|tests?|job|process|server|service))\s+)?now(?:\s*\([^)]*\))?\s*$"
);
linear_regex!(
    CHECK_NOW_RE,
    r"^\s+(?:the\s+)?(?:log|output|status|service|session|job)\s+now(?:\s*\([^)]*\))?\s*$"
);
linear_regex!(
    LAUNCH_URL_RE,
    r"^\s+now\s*[\x{2014}\x{2013}-]\s*see\s+https?://\S+(?:\s+for\s+progress)?\s*$"
);
linear_regex!(ACTUAL_LOG_RE, r"^\s+(?:the\s+)?actual\s+(?:log|output)\s*$");
linear_regex!(
    HEALTH_CHECK_RE,
    r"^\s+whether\b.*\b(?:healthy|ready|running|available|reachable|working)\s*$"
);
linear_regex!(
    LAUNCH_WITH_RE,
    r"^\s+with\s+(?:(?:corrected|updated|new)\s+(?:arguments?|args?|options?|flags?|parameters?)|globals?\s+before\s+(?:the\s+)?agent\s+name)\s*$"
);

const REPLY_PATTERN: &str = r"(?:explicit |clear |next |final )?(?:approval|permission|go-ahead|go|ok|okay|confirmation|consent|authori[sz]ation|decision|choice|selection|answer|reply|response|input|instructions?|signal|call|word)\b";
const TRAILING_CONTINUE_MAX_CHARS: usize = 400;
const TRAILING_CONTINUE_TAIL_CHARS: usize = 160;
const INTERMEDIATE_ACK_MAX_CHARS: usize = 1_200;
const WAITS_ON_USER_MAX_BYTES: usize = INTERMEDIATE_ACK_MAX_CHARS * 4;
const PROVIDER_TAIL_PREFIXES: [&str; 11] = [
    "it on ",
    "session on ",
    "the session on ",
    "worker on ",
    "the worker on ",
    "agent on ",
    "the agent on ",
    "job on ",
    "the job on ",
    "process on ",
    "the process on ",
];

/// Resolved enablement for intermediate-ack continuation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntentAckContinuationMode {
    /// Never re-prompt an acknowledged plan.
    Off,
    /// Only the native response route retains the historical behavior.
    CodexOnly,
    /// Every route may use the detector, without a workspace requirement.
    All,
}

impl IntentAckContinuationMode {
    /// Stable mode label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::CodexOnly => "codex_only",
            Self::All => "all",
        }
    }
}

/// Resolve the continuation setting against the active route without broadening an allowlist.
#[must_use]
pub fn intent_ack_continuation_mode(
    setting: Option<&Value>,
    api_mode: &str,
    active_model: &str,
) -> IntentAckContinuationMode {
    let active_model = active_model.to_lowercase();
    let enabled = match setting {
        Some(Value::Bool(enabled)) => *enabled,
        Some(Value::String(value)) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "true" | "always" | "yes" | "on"
        ),
        Some(Value::Array(values)) => values
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .any(|value| active_model.contains(&value.to_lowercase())),
        _ => false,
    };
    let automatic = match setting {
        Some(Value::String(value)) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "true" | "always" | "yes" | "on" | "false" | "never" | "no" | "off"
        ),
        Some(Value::Bool(_) | Value::Array(_)) => false,
        None | Some(_) => true,
    };
    if enabled {
        IntentAckContinuationMode::All
    } else if automatic && api_mode == "codex_responses" {
        IntentAckContinuationMode::CodexOnly
    } else {
        IntentAckContinuationMode::Off
    }
}

/// Whether a reply hands the next step to the user instead of its own announced work.
#[must_use]
pub fn waits_on_user(text: &str) -> bool {
    if text.len() > WAITS_ON_USER_MAX_BYTES {
        return true;
    }
    let plain = remove_quoted(&text.to_lowercase());
    let sentences = split_sentences(&plain);
    let mut announced = false;
    for (index, sentence) in sentences.iter().enumerate() {
        let rest = &sentences[index.saturating_add(1)..];
        if rest.is_empty() && sentence.ends_with('?') {
            return true;
        }
        if (is_ask(sentence) || is_gated(sentence))
            && !(announced && covers_later_step(sentence, &sentences[..index].join(" ")))
        {
            return !rest.iter().any(|later| {
                is_match(&MEANWHILE_RE, later) && is_match(&WORKS_RE, later) && !is_ask(later)
            });
        }
        announced |= announces(sentence);
    }
    false
}

/// Whether a short reply ends on an announced action and is not waiting on the user.
///
/// Only the final sentence is inspected, and it must fit inside the short tail.
/// A marker at the end of a long run with no sentence boundary is still
/// mid-sentence and must not trip the guard.
#[must_use]
pub fn trailing_continue_intent(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty()
        || trimmed.chars().count() > TRAILING_CONTINUE_MAX_CHARS
        || waits_on_user(trimmed)
    {
        return false;
    }
    let Some(tail) = split_sentences(trimmed).pop() else {
        return false;
    };
    tail.chars().count() <= TRAILING_CONTINUE_TAIL_CHARS && is_match(&TRAILING_CONTINUE_RE, &tail)
}

/// Detect an intermediate acknowledgment that should continue rather than end a turn.
#[must_use]
pub fn looks_like_codex_intermediate_ack(
    user_message: &Value,
    assistant_content: &str,
    messages: &[Value],
    require_workspace: bool,
    external_process_names: &[&str],
) -> bool {
    if tool_results_after_anchor(messages, user_message) {
        return false;
    }
    if assistant_content.len() > WAITS_ON_USER_MAX_BYTES {
        return false;
    }
    let assistant_text = strip_think_blocks(assistant_content).trim().to_lowercase();
    if assistant_text.is_empty()
        || assistant_text.chars().count() > INTERMEDIATE_ACK_MAX_CHARS
        || waits_on_user(&assistant_text)
    {
        return false;
    }
    let has_pronounless_action = has_pronounless_action(&assistant_text, external_process_names);
    if !has_future(&assistant_text) && !has_pronounless_action {
        return false;
    }
    if !has_pronounless_action && !has_action(&assistant_text) {
        return false;
    }
    if !require_workspace {
        return true;
    }
    let user_text = flatten_text(user_message).trim().to_lowercase();
    has_workspace(&user_text)
        || user_text.contains("~/")
        || user_text.contains('/')
        || has_workspace(&assistant_text)
}

fn announces(sentence: &str) -> bool {
    has_action(sentence)
        && (has_future(sentence)
            || is_match(
                &ONGOING_RE,
                sentence.trim_end_matches(['.', '!', '\u{2026}']),
            ))
}

fn is_gated(sentence: &str) -> bool {
    let Some(gate) = find_gate(sentence) else {
        return false;
    };
    if !is_match(&LEAD_RE, sentence) {
        return false;
    }
    let before = sentence.get(..gate.0).unwrap_or_default();
    let after = sentence.get(gate.1..).unwrap_or_default();
    if is_match(&EVENT_RE, before) || is_match(&UI_OBJECT_RE, after) {
        return false;
    }
    let another_step = is_match(&LEAD_RE, after) && {
        let before_actions: BTreeSet<String> = find_matches(&ACTION_RE, before);
        let after_actions: BTreeSet<String> = find_matches(&ACTION_RE, after);
        before_actions.is_disjoint(&after_actions)
    };
    !(announces(before) && (is_match(&LIMIT_RE, before) || another_step))
}

fn find_gate(sentence: &str) -> Option<(usize, usize)> {
    [
        &GATED_DECISION_RE,
        &GATED_APPROVAL_RE,
        &GATED_SEND_RE,
        &GATED_REPLY_RE,
        &PENDING_REPLY_RE,
        &GATED_OK_RE,
    ]
    .into_iter()
    .filter_map(|pattern| find(pattern, sentence))
    .min_by_key(|(start, _)| *start)
}

fn covers_later_step(sentence: &str, earlier: &str) -> bool {
    if is_optional_extra(sentence) {
        return true;
    }
    if is_match(&REQUEST_RE, sentence) && !sentence.contains(" before ") {
        return false;
    }
    let steps: BTreeSet<String> = find_matches(&CHANGE_RE, sentence);
    let previous: BTreeSet<String> = find_matches(&CHANGE_RE, earlier);
    !steps.is_empty() && steps.is_disjoint(&previous)
}

fn is_ask(sentence: &str) -> bool {
    if find(&DIRECT_GO_RE, sentence).is_some_and(|(start, _)| {
        !sentence
            .get(..start)
            .is_some_and(|prefix| prefix.ends_with("you "))
    }) {
        return true;
    }
    if is_match(&ASK_TELL_RE, sentence)
        || is_match(&ASK_SAY_RE, sentence)
        || is_match(&ASK_EXPLICIT_RE, sentence)
        || is_match(&ASK_READY_RE, sentence)
        || is_match(&WH_QUESTION_RE, sentence)
        || is_match(&OFFER_QUESTION_RE, sentence)
        || is_match(&USER_QUESTION_RE, sentence)
        || is_match(&ASK_WAIT_RE, sentence)
        || is_match(&ASK_NEED_RE, sentence)
        || is_match(&ASK_NOT_UNTIL_RE, sentence)
    {
        return true;
    }
    is_match(&WHEN_READY_RE, sentence) && !is_match(&WAIT_PREFIX_RE, sentence)
}

fn is_optional_extra(sentence: &str) -> bool {
    find(&OPTIONAL_RE, sentence).is_some_and(|(_, end)| {
        let following = sentence.get(end..).unwrap_or_default().trim_start();
        !(following.starts_with("me to")
            || following.starts_with("that")
            || following.starts_with("it")
            || following.starts_with("this"))
    })
}

fn remove_quoted(text: &str) -> String {
    QUOTED_RE.as_ref().as_ref().map_or_else(
        || text.to_owned(),
        |pattern| {
            pattern
                .replace_all(text, |captures: &Captures<'_>| {
                    let Some(whole) = captures.get(0).map(|value| value.as_str()) else {
                        return String::new();
                    };
                    let mut chars = whole.chars();
                    let first = chars.next().map_or_default(|value| value.to_string());
                    let last = chars.next_back().map_or_default(|value| value.to_string());
                    format!("{first}{last}")
                })
                .into_owned()
        },
    )
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut start = 0_usize;
    let mut chars = text.char_indices().peekable();
    while let Some((index, character)) = chars.next() {
        let is_newline = character == '\n';
        let is_semicolon =
            character == ';' && chars.peek().is_some_and(|(_, next)| next.is_whitespace());
        let is_terminal = matches!(character, '.' | '!' | '?' | '\u{2026}');
        if is_newline || is_semicolon || is_terminal {
            let mut end = index.saturating_add(character.len_utf8());
            if is_terminal {
                for (next_index, next) in chars.clone() {
                    if matches!(next, '"' | '\'' | '”' | '’' | ')' | '*' | '_' | '`') {
                        end = next_index.saturating_add(next.len_utf8());
                        chars.next();
                    } else {
                        break;
                    }
                }
                if chars.peek().is_some_and(|(_, next)| !next.is_whitespace()) {
                    continue;
                }
            }
            let sentence_end = if is_terminal { end } else { index };
            push_sentence(
                &mut sentences,
                text.get(start..sentence_end).unwrap_or_default(),
            );
            while chars.peek().is_some_and(|(_, next)| next.is_whitespace()) {
                chars.next();
            }
            start = chars.peek().map_or(end, |(next, _)| *next);
        }
    }
    push_sentence(&mut sentences, text.get(start..).unwrap_or_default());
    split_contrasts(sentences)
}

fn split_contrasts(sentences: Vec<String>) -> Vec<String> {
    let mut result = Vec::new();
    for sentence in sentences {
        let mut start = 0_usize;
        for (index, _) in sentence.match_indices(" but ") {
            let marker_start = sentence
                .get(..index)
                .filter(|prefix| prefix.ends_with(','))
                .map_or(index, |_| index.saturating_sub(1));
            let next = index.saturating_add(5);
            if sentence
                .get(next..)
                .is_some_and(|rest| rest.starts_with('i'))
            {
                push_sentence(
                    &mut result,
                    sentence.get(start..marker_start).unwrap_or_default(),
                );
                start = next;
            }
        }
        push_sentence(&mut result, sentence.get(start..).unwrap_or_default());
    }
    result
}

fn push_sentence(sentences: &mut Vec<String>, sentence: &str) {
    let sentence = sentence.trim_matches(|character| {
        matches!(character, ' ' | '\t' | '-' | '*' | '_' | '>' | '#' | '`')
    });
    if !sentence.is_empty() {
        sentences.push(sentence.to_owned());
    }
}

fn has_future(text: &str) -> bool {
    FUTURE_RE.as_ref().as_ref().is_some_and(|pattern| {
        pattern.find_iter(text).any(|found| {
            let matched = found.as_str();
            if !matched.eq_ignore_ascii_case("let me") {
                return true;
            }
            !text
                .get(found.end()..)
                .unwrap_or_default()
                .trim_start()
                .starts_with("know")
        })
    })
}

fn has_action(text: &str) -> bool {
    is_match(&ACTION_RE, text)
}

fn has_workspace(text: &str) -> bool {
    WORKSPACE_RE.as_ref().as_ref().is_some_and(|pattern| {
        pattern.find_iter(text).any(|found| {
            if found.as_str() == "files"
                && text
                    .get(..found.start())
                    .is_some_and(|prefix| prefix.ends_with("pro"))
            {
                return false;
            }
            text.get(found.end()..)
                .unwrap_or_default()
                .chars()
                .next()
                .is_none_or(|next| !next.is_ascii_lowercase())
        })
    })
}

fn tool_results_after_anchor(messages: &[Value], user_message: &Value) -> bool {
    let target = flatten_text(user_message);
    let anchor = messages
        .iter()
        .rposition(|message| {
            message.get("role").and_then(Value::as_str) == Some("user")
                && flatten_text(message.get("content").unwrap_or(&Value::Null)) == target
        })
        .or_else(|| {
            messages
                .iter()
                .rposition(|message| message.get("role").and_then(Value::as_str) == Some("user"))
        })
        .map_or(0, |index| index.saturating_add(1));
    messages
        .iter()
        .skip(anchor)
        .any(|message| message.get("role").and_then(Value::as_str) == Some("tool"))
}

fn flatten_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .map(flatten_text)
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Object(object) => {
            if object.contains_key("role") {
                return flatten_text(object.get("content").unwrap_or(&Value::Null));
            }
            [
                "text",
                "content",
                "input_text",
                "output_text",
                "summary_text",
            ]
            .iter()
            .find_map(|key| object.get(*key).and_then(Value::as_str))
            .unwrap_or_default()
            .to_owned()
        }
        _ => String::new(),
    }
}

fn has_pronounless_action(text: &str, external_process_names: &[&str]) -> bool {
    if is_match(&QUESTION_RE, text) {
        return false;
    }
    let Some(pattern) = ACTION_CLAUSE_RE.as_ref() else {
        return false;
    };
    let step_numbers: BTreeSet<String> = STATUS_NUMBER_RE
        .as_ref()
        .as_ref()
        .into_iter()
        .flat_map(|pattern| pattern.captures_iter(text))
        .filter(|captures| {
            captures
                .name("label")
                .is_some_and(|label| label.as_str() == "step")
        })
        .filter_map(|captures| {
            captures
                .name("number")
                .map(|number| number.as_str().to_owned())
        })
        .collect();
    let numbering_text = STATUS_NUMBER_RE.as_ref().as_ref().map_or_else(
        || text.to_owned(),
        |pattern| pattern.replace_all(text, "").into_owned(),
    );
    let has_numbered_list = step_numbers.len() >= 2 || is_match(&NUMBERED_ITEM_RE, &numbering_text);
    for captures in pattern.captures_iter(text) {
        let Some(action) = captures.name("action") else {
            continue;
        };
        let action_prefix = text.get(..action.start()).unwrap_or_default();
        if has_numbered_list || is_match(&LIST_ITEM_PREFIX_RE, action_prefix) {
            continue;
        }
        let raw_tail = text.get(action.end()..).unwrap_or_default();
        let (clause_tail, remaining_text) = split_clause_tail(raw_tail);
        if !remaining_text.trim().is_empty()
            && !is_full_match(&ALLOWED_TRAILING_ACTION_RE, remaining_text)
        {
            continue;
        }
        let action_word = action.as_str();
        let launch = matches!(
            action_word,
            "launching" | "relaunching" | "starting" | "restarting" | "creating"
        );
        let has_cue = (launch && is_full_match(&LAUNCH_NOW_RE, clause_tail))
            || (action_word == "running" && is_full_match(&RUN_NOW_RE, clause_tail))
            || (action_word == "checking" && is_full_match(&CHECK_NOW_RE, clause_tail))
            || (launch && is_full_match(&LAUNCH_URL_RE, clause_tail))
            || (launch && configured_provider_tail(clause_tail, external_process_names))
            || (matches!(
                action_word,
                "checking" | "reading" | "opening" | "inspecting"
            ) && is_full_match(&ACTUAL_LOG_RE, clause_tail))
            || (action_word == "checking" && is_full_match(&HEALTH_CHECK_RE, clause_tail))
            || (launch && is_full_match(&LAUNCH_WITH_RE, clause_tail));
        if has_cue {
            return true;
        }
    }
    false
}

fn configured_provider_tail(text: &str, external_process_names: &[&str]) -> bool {
    let text = text.trim();
    let Some(route) = PROVIDER_TAIL_PREFIXES
        .iter()
        .find_map(|prefix| text.strip_prefix(prefix))
    else {
        return false;
    };
    let (provider, connector) = route
        .split_once(" via ")
        .map_or((route, None), |(provider, via)| (provider, Some(via)));
    let is_configured = |candidate: &str| {
        external_process_names.iter().any(|name| {
            let name = name.trim();
            !name.is_empty() && name.eq_ignore_ascii_case(candidate)
        })
    };
    is_configured(provider) && connector.is_none_or(is_configured)
}

fn split_clause_tail(text: &str) -> (&str, &str) {
    for (index, character) in text.char_indices() {
        if !matches!(character, '.' | '!' | '?' | '\u{2026}' | '\n') {
            continue;
        }
        let mut end = index.saturating_add(character.len_utf8());
        if character != '\n' {
            let remainder = text.get(end..).unwrap_or_default();
            if !remainder.is_empty() && !remainder.chars().next().is_some_and(char::is_whitespace) {
                continue;
            }
        }
        while text
            .get(end..)
            .and_then(|rest| rest.chars().next())
            .is_some_and(char::is_whitespace)
        {
            end = end.saturating_add(
                text.get(end..)
                    .and_then(|rest| rest.chars().next())
                    .map_or(0, char::len_utf8),
            );
        }
        return (
            text.get(..index).unwrap_or_default(),
            text.get(end..).unwrap_or_default(),
        );
    }
    (text, "")
}

fn is_match(pattern: &LazyLock<Option<Regex>>, text: &str) -> bool {
    pattern
        .as_ref()
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(text))
}

fn is_full_match(pattern: &LazyLock<Option<Regex>>, text: &str) -> bool {
    find(pattern, text).is_some_and(|(start, end)| start == 0 && end == text.len())
}

fn find(pattern: &LazyLock<Option<Regex>>, text: &str) -> Option<(usize, usize)> {
    pattern
        .as_ref()
        .as_ref()?
        .find(text)
        .map(|found| (found.start(), found.end()))
}

fn find_matches(pattern: &LazyLock<Option<Regex>>, text: &str) -> BTreeSet<String> {
    pattern
        .as_ref()
        .as_ref()
        .into_iter()
        .flat_map(|pattern| pattern.find_iter(text))
        .map(|found| found.as_str().to_owned())
        .collect()
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::{
        IntentAckContinuationMode, intent_ack_continuation_mode, looks_like_codex_intermediate_ack,
        trailing_continue_intent, waits_on_user,
    };

    const CODE_USER: &str = "review the codebase in /app";
    const CODE_ACK: &str = "Let me inspect the repository files first.";
    const REPRO_USER: &str = "check the current status of the server, grab the latest error logs, and let me know if there's anything critical";
    const REPRO_ACK: &str =
        "I will start by running a health check command on the server to see its current status.";
    const EXTERNAL_PROCESS_NAMES: [&str; 2] = ["alpha", "beta"];

    fn ack(user: &Value, text: &str, messages: &[Value], require_workspace: bool) -> bool {
        looks_like_codex_intermediate_ack(
            user,
            text,
            messages,
            require_workspace,
            &EXTERNAL_PROCESS_NAMES,
        )
    }

    fn reprompted(text: &str, require_workspace: bool) -> bool {
        trailing_continue_intent(text)
            || ack(
                &json!("status noted"),
                text,
                &[json!({"role": "user", "content": "status noted"})],
                require_workspace,
            )
    }

    #[test]
    fn true_and_true_like_strings_opt_into_all_routes() {
        for api_mode in ["chat_completions", "anthropic", "codex_responses"] {
            assert_eq!(
                intent_ack_continuation_mode(Some(&Value::Bool(true)), api_mode, "alpha"),
                IntentAckContinuationMode::All
            );
        }
        for setting in ["true", "always", "yes", "on", "ON"] {
            assert_eq!(
                intent_ack_continuation_mode(Some(&json!(setting)), "chat_completions", "alpha"),
                IntentAckContinuationMode::All
            );
        }
        assert_eq!(
            intent_ack_continuation_mode(None, "chat_completions", "alpha"),
            IntentAckContinuationMode::Off
        );
        assert_eq!(
            intent_ack_continuation_mode(None, "codex_responses", "alpha"),
            IntentAckContinuationMode::CodexOnly
        );
    }

    #[test]
    fn unrecognized_settings_keep_the_automatic_fallback() {
        for setting in [json!("sometimes"), json!(42), Value::Null] {
            assert_eq!(
                intent_ack_continuation_mode(Some(&setting), "codex_responses", "alpha"),
                IntentAckContinuationMode::CodexOnly
            );
            assert_eq!(
                intent_ack_continuation_mode(Some(&setting), "chat_completions", "alpha"),
                IntentAckContinuationMode::Off
            );
        }
        for setting in [json!(false), json!("off"), json!("never")] {
            assert_eq!(
                intent_ack_continuation_mode(Some(&setting), "codex_responses", "alpha"),
                IntentAckContinuationMode::Off
            );
        }
    }

    #[test]
    fn array_opt_in_matches_only_the_active_route() {
        let setting = json!(["Alpha", 42, " "]);
        assert_eq!(
            intent_ack_continuation_mode(Some(&setting), "chat_completions", "prefix-alpha-suffix"),
            IntentAckContinuationMode::All
        );
        for active in ["beta", "", "gamma"] {
            assert_eq!(
                intent_ack_continuation_mode(Some(&setting), "chat_completions", active),
                IntentAckContinuationMode::Off
            );
        }
        assert_eq!(
            intent_ack_continuation_mode(Some(&json!([])), "codex_responses", "alpha"),
            IntentAckContinuationMode::Off
        );
    }

    #[test]
    fn workspace_and_opt_in_paths_cover_original_repros() {
        let messages = vec![json!({"role": "user", "content": "add a migration"})];
        assert!(ack(
            &json!("add a migration"),
            "Creating the migration file in the repo now.",
            &messages,
            true
        ));
        assert!(!ack(
            &json!("add a migration"),
            "Testing complete. The repo is clean.",
            &messages,
            true
        ));
        assert!(reprompted(REPRO_ACK, false));
        assert!(ack(
            &json!(REPRO_USER),
            REPRO_ACK,
            &[json!({"role": "user", "content": REPRO_USER})],
            false
        ));
        assert!(ack(
            &json!(CODE_USER),
            CODE_ACK,
            &[json!({"role": "user", "content": CODE_USER})],
            true
        ));
    }

    #[test]
    fn multipart_user_content_drives_workspace_detection() {
        let multipart = json!([
            {"type": "text", "text": CODE_USER},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ]);
        assert!(ack(
            &multipart,
            CODE_ACK,
            &[json!({"role": "user", "content": multipart.clone()})],
            true
        ));
    }

    #[test]
    fn terse_action_narration_requires_a_real_transition_cue() {
        let positives = [
            "Launching it now.",
            "Launching it on alpha via beta.",
            "Writing the task brief, then launching it on alpha via beta.",
            "Brief written. Creating the session now.",
            "Brief written. Creating the session on alpha.",
            "EXIT=1 \u{2014} checking the actual log.",
            "Exited \u{2014} checking the actual log.",
            "Relaunching with corrected arguments.",
            "Relaunching with globals before the agent name.",
            "Running now (pid 19441, no early exit). Checking the log\u{2026}",
            "Brief written\nCreating the session now",
            "Checking whether the service is healthy.",
            "Launching now \u{2014} see https://ci.example.invalid/run?id=5 for progress.",
            "Creating the session now. Then launching the worker.",
            "Checking the log now. Will report back.",
            "Exit code 1. Checking the actual log.",
            "Step 2. Creating the session now.",
            "Attempt 2. Relaunching with corrected arguments.",
            "Exit code 1. Attempt 2. Relaunching with corrected arguments.",
            "Exit code 1. Step 2. Checking the actual log.",
            "Attempt 1. Attempt 2. Relaunching with corrected arguments.",
        ];
        for text in positives {
            assert!(
                ack(
                    &json!("write the brief and launch the session"),
                    text,
                    &[],
                    false
                ),
                "{text}"
            );
        }
    }

    #[test]
    fn questions_final_reports_and_option_lists_stay_final() {
        let finals = [
            "Should I launch it now?",
            "Nothing to do here.",
            "Interesting result; no action is needed.",
            "Done. The deployment succeeded.",
            "Testing completed successfully.",
            "Checking finished with no issues.",
            "Testing has completed successfully.",
            "Checking is complete.",
            "Running was successful.",
            "Testing complete.",
            "Checking done.",
            "Running successful.",
            "Testing the parser completed successfully.",
            "Checking the logs finished with no errors.",
            "Testing completed in 3.2 seconds.",
            "Checking finished at 10:42.",
            "Running the suite passed 42 of 42 assertions.",
            "Testing completed and everything looks good.",
            "Running the suite passed. 42 tests, 0 failures.",
            "Running the suite in parallel with pytest-xdist is the fastest win.",
            "Checking the CI logs would be the first step.",
            "Reading the traceback tells you which parser rule failed.",
            "Reading the traceback gives you the failing rule.",
            "Running the suite locally reproduces the failure.",
            "Checking the CI logs seems like the first step.",
            "Running the suite locally reproduced the failure.",
            "Checking the CI logs revealed a stale cache.",
            "Testing the parser found three bugs.",
            "Reviewing the diff surfaced two issues.",
            "Running the tests fails intermittently.",
            "Running the suite that ships with the repo reproduces the failure.",
            "Reading the traceback that pytest prints gives the failing rule.",
            "Testing the branch that CI builds found three bugs.",
            "Reading the traceback explains the failure.",
            "Checking the logs confirms the theory.",
            "Running the migration breaks the schema.",
            "Testing the parser produces a stack trace.",
            "Creating the migration that adds the users table.",
            "Checking the job that failed in CI.",
            "Running the migration via script improves speed.",
            "Running now \u{2014} this improves reliability.",
            "Checking the actual log reveals the cause.",
            "Relaunching with corrected arguments improves reliability.",
            "Checking whether the service is healthy improves reliability.",
            "Then launching the worker improves reliability.",
            "Running the suite now. 42 passed, 0 failed.",
            "Checking the log now. Testing completed successfully.",
            "Checking the actual log. The job failed because the token expired.",
            "Running the suite locally works now.",
            "Creating the index speeds queries now.",
            "Running the suite works on alpha.",
            "Testing happens via beta.",
            "Checking the actual log. The error was a missing token.",
            "Checking the log now. The build is green.",
            "Launching it now. The deployment is live.",
            "Reviewing the diff. Everything looks fine.",
            "Testing the parser.\n\nAll 42 tests pass.",
            "Running the numbers. The total is 42.",
            "A few options:\n- Running the suite with a fixed seed\n- Pinning the dependency.",
            "Two ideas:\n* Checking the CI cache\n* Bumping the timeout.",
            "Options:\n1. Running the suite locally.",
            "Two options. 1. Running the suite locally. 2. Pinning the dependency.",
            "Two options. 1. Pinning the dependency. 2. Running the suite locally.",
            "Two options. 1. Checking the actual log. 2. Bumping the timeout.",
            "Two options. 1. Relaunching with corrected arguments. 2. Pinning the dep.",
            "Two approaches. 1. Checking the actual log. 2. Bumping the timeout.",
            "Two approaches. 1. Pinning the dependency. 2. Checking the actual log.",
            "Two ways. 1. Creating the session now. 2. Pinning the dep.",
            "Two options. Step 1. Pinning the dependency. Step 2. Relaunching with corrected arguments.",
            "Step 1. Pinning the dependency. Step 2. Relaunching with corrected arguments.",
            "Step 1. Pinning the dependency. Step 3. Relaunching with corrected arguments.",
            "Two options. 2. Pinning the dependency. 3. Checking the actual log.",
            "Possible fixes. 1. Checking the actual log. 2. Bumping the timeout.",
            "Two options: pinning the dep, checking the actual log.",
            "Two fixes: bumping the timeout, relaunching with corrected arguments.",
            "Option: 1. Launching it now.",
            "Options: 1. Creating the session now.",
        ];
        for text in finals {
            assert!(
                !ack(&json!("launch the session"), text, &[], false),
                "{text}"
            );
        }
    }

    #[test]
    fn current_turn_tool_results_end_the_guard_but_earlier_turns_do_not() {
        let earlier = vec![
            json!({"role": "user", "content": "earlier request"}),
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]}),
            json!({"role": "tool", "tool_call_id": "1", "content": "old result"}),
            json!({"role": "assistant", "content": "earlier answer"}),
        ];
        let mut new_turn = earlier.clone();
        new_turn.push(json!({"role": "user", "content": CODE_USER}));
        for required in [true, false] {
            assert!(ack(&json!(CODE_USER), CODE_ACK, &new_turn, required));
        }
        new_turn.extend([
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "2"}]}),
            json!({"role": "tool", "tool_call_id": "2", "content": "listed files"}),
        ]);
        assert!(!ack(&json!(CODE_USER), CODE_ACK, &new_turn, false));
        new_turn.extend([
            json!({"role": "assistant", "content": "(empty)"}),
            json!({"role": "user", "content": "[System: process the tool results above and continue.]"}),
        ]);
        assert!(!ack(&json!(CODE_USER), CODE_ACK, &new_turn, false));
    }

    #[test]
    fn every_wait_on_user_case_suppresses_both_guards() {
        let cases = [
            "The report covers two of three records. I'll run the next retrieval and check it against the summary; an approval prompt appears first.\n\nWhen you're ready, explicitly initiate the retrieval in chat.",
            "Say \"fetch record 3\" and I'll run it from the repo. I'll then check it and report back.",
            "In Finder, open iCloud Drive \u{2192} Test files. Let me know when that folder is open.",
            "I can scan the repository for that. Shall I proceed? I'll then review the files.",
            "Once you approve, I'll inspect the repository files. Then I'll report back.",
            "I'll fix the path in the repo. Which branch should I use?",
            "Completed: options A and B are ready in the repo. Next, I will wait for your decision.",
            "I'll run one read-only retrieval for the project. I'll wait for your approval before running the retrieval.",
            "I'll check the repo once you send me the branch name.",
            "I'll fix the path in the repo. Which branch do you prefer?\n- main\n- dev",
            "I'll fix the repo files. Let me know if you want me to proceed.",
            "I'll inspect the project files. I'll wait for your approval before inspecting the files.",
            "I'll fix the repo files. I won't fix them until you approve.",
            "Give me a go and I'll inspect the repo. I'll wait for your reply in the meantime.",
            "Once you approve, I will now inspect the repo.",
            "Next, I will fix the repo files after you confirm.",
            "Next, I will need your approval before I inspect the repo.",
            "I will wait for your decision. Next, I will run the project tests.",
            "I will inspect it first. Give me a clear go for that check, or steer the scope.",
            "I'll need your approval before I inspect the repo.",
        ];
        for text in cases {
            assert!(waits_on_user(text), "shared classifier: {text}");
            assert!(!reprompted(text, true), "combined guard: {text}");
        }
    }

    #[test]
    fn every_announced_work_case_keeps_continuation_available() {
        let cases = [
            "I'll inspect the files first. Once you approve the plan, I'll make the edits.",
            "I'll review the repo without changing anything until you approve.",
            "I'll look at the project now; that will tell me whether the config loads.",
            "The bug appears when you reply to a message. I'll check the repo files now.",
            "Give me a go when the name is settled. In the meantime, I'll scan the repo files.",
            "I'll inspect the repo now. I'll deploy when you're ready.",
            "I'll inspect the repo now, but I won't run the migration until you approve.",
            "I will now check the project logs and wait for your decision.",
            "I'll inspect the project now. I'll wait for your approval before making changes.",
            "I'll check the repo first. I won't proceed with the deployment until you approve it.",
            "I'll inspect the repo now. Let me know if you want a full write-up as well.",
            "I'll check the repo for the string \u{201c}Please confirm your choice\u{201d}.",
            "I'll run the tests in the repo that fail when you confirm the dialog.",
        ];
        for text in cases {
            assert!(!waits_on_user(text), "shared classifier: {text}");
            assert!(reprompted(text, true), "combined guard: {text}");
        }
    }

    #[test]
    fn markers_match_words_not_fragments() {
        assert!(!reprompted(
            "I'll check the report and the profiles page.",
            true
        ));
        assert!(!reprompted(
            "Options: bread maker, kettle. I'll provide a comparison table.",
            false
        ));
        for text in [
            "I'll check the repos.",
            "I'll be reading repo_root.",
            "Let me re-read the monorepo path.",
        ] {
            assert!(reprompted(text, true), "{text}");
        }
    }

    #[test]
    fn trailing_guard_is_short_tail_only_and_bounded() {
        assert!(trailing_continue_intent(
            "I will now check the project logs."
        ));
        assert!(!trailing_continue_intent(""));
        assert!(!trailing_continue_intent(&"x".repeat(401)));
        assert!(!trailing_continue_intent(
            "I will now check the log.\nNext, I will wait for your approval"
        ));
        assert!(!trailing_continue_intent(&format!(
            "{} Next, I will inspect",
            "x".repeat(200)
        )));
    }

    #[test]
    fn read_actions_exclude_the_ready_word_family() {
        for text in ["ready", "readily", "readiness", "already", "bread"] {
            assert!(!super::has_action(text), "{text}");
        }
        for text in ["read", "reads", "reading", "re-read", "re-reading"] {
            assert!(super::has_action(text), "{text}");
        }
        assert!(!reprompted("I will be ready shortly.", false));
    }

    #[test]
    fn provider_tails_require_configured_external_process_names() {
        assert!(!ack(
            &json!("launch the session"),
            "Launching it on Monday.",
            &[],
            false
        ));
        assert!(ack(
            &json!("launch the session"),
            "Launching it on alpha via beta.",
            &[],
            false
        ));
        for names in [Vec::new(), vec!["alpha"]] {
            assert!(!looks_like_codex_intermediate_ack(
                &json!("launch the session"),
                "Launching it on alpha via beta.",
                &[],
                false,
                &names,
            ));
        }
    }

    #[test]
    fn oversized_wait_input_fails_closed_before_sentence_processing() {
        let text = "Let me know if you want another option. ".repeat(200);
        assert!(text.len() > super::WAITS_ON_USER_MAX_BYTES);
        assert!(waits_on_user(&text));
    }

    #[test]
    fn oversized_ack_input_fails_closed_before_stripping() {
        let text = format!(
            "<think>{}</think>I will now check the project logs.",
            "x".repeat(super::WAITS_ON_USER_MAX_BYTES)
        );
        assert!(text.len() > super::WAITS_ON_USER_MAX_BYTES);
        assert!(!ack(&json!("check the project"), &text, &[], false));
    }

    #[test]
    fn every_lazy_regex_compiles() {
        let patterns = [
            &super::FUTURE_RE,
            &super::ACTION_RE,
            &super::WORKSPACE_RE,
            &super::GATED_DECISION_RE,
            &super::GATED_APPROVAL_RE,
            &super::GATED_SEND_RE,
            &super::GATED_REPLY_RE,
            &super::PENDING_REPLY_RE,
            &super::GATED_OK_RE,
            &super::EVENT_RE,
            &super::UI_OBJECT_RE,
            &super::LIMIT_RE,
            &super::LEAD_RE,
            &super::DIRECT_GO_RE,
            &super::ASK_TELL_RE,
            &super::ASK_SAY_RE,
            &super::ASK_EXPLICIT_RE,
            &super::ASK_READY_RE,
            &super::WHEN_READY_RE,
            &super::WAIT_PREFIX_RE,
            &super::WH_QUESTION_RE,
            &super::OFFER_QUESTION_RE,
            &super::USER_QUESTION_RE,
            &super::ASK_WAIT_RE,
            &super::ASK_NEED_RE,
            &super::ASK_NOT_UNTIL_RE,
            &super::OPTIONAL_RE,
            &super::REQUEST_RE,
            &super::CHANGE_RE,
            &super::QUOTED_RE,
            &super::MEANWHILE_RE,
            &super::WORKS_RE,
            &super::ONGOING_RE,
            &super::TRAILING_CONTINUE_RE,
            &super::ACTION_CLAUSE_RE,
            &super::LIST_ITEM_PREFIX_RE,
            &super::NUMBERED_ITEM_RE,
            &super::STATUS_NUMBER_RE,
            &super::QUESTION_RE,
            &super::ALLOWED_TRAILING_ACTION_RE,
            &super::LAUNCH_NOW_RE,
            &super::RUN_NOW_RE,
            &super::CHECK_NOW_RE,
            &super::LAUNCH_URL_RE,
            &super::ACTUAL_LOG_RE,
            &super::HEALTH_CHECK_RE,
            &super::LAUNCH_WITH_RE,
        ];
        for pattern in patterns {
            assert!(pattern.as_ref().is_some());
        }
    }
}
