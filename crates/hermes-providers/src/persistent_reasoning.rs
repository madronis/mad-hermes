//! Safeguards for the `persistent` reasoning level.
//!
//! A chat can select the `persistent` level. Only the chat's own turns on its own
//! route may run it: side requests (delegated children, `/bg` background tasks,
//! skill curator runs, side questions, iteration summaries, fallback providers) go
//! out at the chat's ordinary effort, and a route that does not offer the level is
//! sent the ordinary effort too, never the route's strongest level. The provider
//! fallback chain enforces the side-request rule on the wire: a request served by
//! a fallback route never carries the level, and a refusal of the level by the
//! endpoint fails over to the next route at the ordinary effort. When the
//! endpoint refuses the level, the chat runs its ordinary effort until the level is
//! selected again, and mode guidance adapts to the tools the request actually
//! carries so a model is never pointed at a clock or app tool it does not have.

use crate::types::normalized_reasoning_effort;

/// The wire name of the persistent reasoning level.
pub const PERSISTENT_EFFORT: &str = "persistent";

/// The failure reason a turn carries when the endpoint refused the persistent level.
pub const PERSISTENT_REFUSAL_REASON: &str = "persistent_rejected";

/// Maximum number of characters of one endpoint error read for refusal wording.
const MAX_REFUSAL_SCAN_CHARS: usize = 4_096;

/// Maximum number of characters of the endpoint's own words kept for the log.
const MAX_REFUSAL_DETAIL_CHARS: usize = 300;

/// The notice a chat sees when the endpoint refused the persistent level.
const REFUSAL_NOTICE: &str = "The endpoint rejected persistent reasoning, so it was turned off for this chat. \
Send the message again to run it at the chat's normal reasoning effort.";

/// Literal refusal wordings that name the reasoning setting itself.
const REFUSAL_LITERALS: [&str; 6] = [
    "reasoning is mandatory",
    "reasoning_effort_not_allowed",
    "invalid_reasoning_effort",
    "reasoning.experimental",
    "valid reasoning levels",
    "reasoning level isn't available for the selected model in your workspace",
];

/// Word pairs whose proximity on one line marks a refusal of the reasoning setting.
/// Each pair is checked in both directions. A tool schema that merely quotes a
/// `reasoning_effort` parameter does not pair with level wording and is not a
/// refusal.
const REFUSAL_PAIRS: [(&[&str], &[&str], usize); 5] = [
    (&["reasoning"], &["valid levels", "cannot be disabled"], 60),
    (&["effort"], &["valid levels", "disabled"], 40),
    (
        &["reasoning.effort", "reasoning effort"],
        &["not supported", "unsupported", "not allowed", "invalid"],
        60,
    ),
    (
        &["reasoning.effort", "reasoning_effort", "reasoning effort"],
        &["level", "levels", "disabled"],
        60,
    ),
    (
        &["param"],
        &["reasoning", "thinking", "enable_thinking"],
        40,
    ),
];

/// Trailing phrases a clock hint may carry; a hint matched with one keeps the rest of
/// its sentence, including an inline deadline.
const CLOCK_HINT_TRAILERS: [&str; 3] = [
    " to check current time after long periods of thinking",
    " to see what is left",
    " before you stop",
];

/// What one outbound request is for. Only [`RequestScope::ChatTurn`] on the chat's
/// own route may run the persistent level; every other scope is a side request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestScope {
    /// The chat's own turn on its own route, including turns a notification or a
    /// wake-up starts in the chat itself.
    ChatTurn,
    /// A delegated subagent child.
    DelegatedChild,
    /// A background task started with `/bg` or another background runner.
    BackgroundTask,
    /// A skill curator or background maintenance run.
    SkillCurator,
    /// A side question forked from the chat.
    SideQuestion,
    /// The iteration-limit summary the chat's own runner builds.
    IterationSummary,
    /// A request served by a fallback provider instead of the chat's primary route.
    FallbackProvider,
}

impl RequestScope {
    /// Whether the request is not the chat's own turn: it never runs the persistent
    /// level and never touches the chat's stored persistent items.
    #[must_use]
    pub const fn is_side_request(self) -> bool {
        !matches!(self, Self::ChatTurn)
    }
}

/// The reasoning levels one route offers for one model.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RouteOffer {
    /// Whether the route's model offers the persistent level.
    pub offers_persistent: bool,
    /// The route's own default effort, used when a request carries none.
    pub default_effort: Option<String>,
}

/// The effort one outbound request carries and whether the chat's persistent
/// selection was set aside for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffortDecision {
    /// The effort the request goes out with; `None` lets the route apply its own
    /// default.
    pub effort: Option<String>,
    /// True when the chat's persistent selection did not run for this request. The
    /// caller adds no persistent guidance items and leaves the chat's stored ledger
    /// untouched, so the chat's next own turn continues on the same cached prefix.
    pub set_aside: bool,
}

/// Whether an effort names the persistent level, ignoring ASCII case and
/// surrounding whitespace.
#[must_use]
pub fn is_persistent_effort(effort: &str) -> bool {
    effort.trim().eq_ignore_ascii_case(PERSISTENT_EFFORT)
}

/// The ordinary effort of a chat whose selection is persistent: the profile's
/// configured effort when that is not itself persistent, otherwise the route's own
/// default when that is not itself persistent. Never the persistent level, never
/// the route's strongest level, and never a clamped level.
#[must_use]
pub fn ordinary_effort(profile_effort: Option<&str>, route: &RouteOffer) -> Option<String> {
    normalized_reasoning_effort(profile_effort)
        .filter(|effort| !is_persistent_effort(effort))
        .or_else(|| {
            normalized_reasoning_effort(route.default_effort.as_deref())
                .filter(|effort| !is_persistent_effort(effort))
        })
}

/// Resolve the effort one outbound request carries. With the persistent level
/// selected, a side request and a request to a route that does not offer the level
/// go out at the chat's ordinary effort, never at the route's strongest level; the
/// selection itself stays with the chat. An ordinary candidate that is itself the
/// persistent level never reaches the wire. Every other request sends its own level.
#[must_use]
pub fn resolve_request_effort(
    selected: Option<&str>,
    scope: RequestScope,
    route: &RouteOffer,
    ordinary: Option<&str>,
) -> EffortDecision {
    let selected = normalized_reasoning_effort(selected);
    if selected.as_deref() != Some(PERSISTENT_EFFORT) {
        return EffortDecision {
            effort: selected,
            set_aside: false,
        };
    }
    if scope.is_side_request() || !route.offers_persistent {
        EffortDecision {
            effort: ordinary
                .filter(|effort| !is_persistent_effort(effort))
                .map(str::to_owned),
            set_aside: true,
        }
    } else {
        EffortDecision {
            effort: Some(PERSISTENT_EFFORT.to_owned()),
            set_aside: false,
        }
    }
}

/// The effort a request forwarded to a fallback route carries.
///
/// A fallback route is a side request by definition, so the persistent level is
/// set aside for it: the chat's own request stays untouched and the fallback route
/// is served the chat's ordinary effort, never the persistent level. The chain
/// knows neither the fallback route's offerings nor its default, so the ordinary
/// effort stays unset and the route applies its own default on the wire.
#[must_use]
pub fn fallback_wire_effort(selected: Option<&str>) -> Option<String> {
    let route = RouteOffer::default();
    let ordinary = ordinary_effort(None, &route);
    resolve_request_effort(
        selected,
        RequestScope::FallbackProvider,
        &route,
        ordinary.as_deref(),
    )
    .effort
}

/// The bounded outcome of one recorded persistent refusal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistentRefusal {
    /// The notice the chat shows. The endpoint's own words never reach the reply.
    pub notice: String,
    /// The endpoint's own words, capped for the log.
    pub detail: String,
}

/// The persistent selection and refusal state of one chat session.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PersistentChatState {
    /// The level the chat selected.
    selected: Option<String>,
    /// The endpoint refused the level: off for this chat until it is selected again.
    refused: bool,
}

impl PersistentChatState {
    /// A chat that selected `selected` (or nothing). The level is normalized.
    #[must_use]
    pub fn new(selected: Option<&str>) -> Self {
        let selected = normalized_reasoning_effort(selected);
        Self {
            selected,
            refused: false,
        }
    }

    /// The level the chat selected.
    #[must_use]
    pub fn selected(&self) -> Option<&str> {
        self.selected.as_deref()
    }

    /// Whether the chat runs the persistent level: selected and not refused.
    #[must_use]
    pub fn persistent_active(&self) -> bool {
        self.selected.as_deref() == Some(PERSISTENT_EFFORT) && !self.refused
    }

    /// Select a level explicitly. This is the only way a refused chat runs
    /// persistent again; nothing re-enables the level on its own.
    pub fn select(&mut self, selected: Option<&str>) {
        self.selected = normalized_reasoning_effort(selected);
        self.refused = false;
    }

    /// The endpoint refused a persistent request: the chat runs its ordinary effort
    /// from here on. Call this only for a request that went out as persistent.
    /// Bounded: the endpoint's detail is capped. Fail-closed: the turn ends here and
    /// the level stays off until [`Self::select`] names it again. A refusal that
    /// only one turn's own option asked for leaves the chat's stored selection
    /// untouched.
    pub fn record_refusal(&mut self, detail: &str) -> PersistentRefusal {
        self.refused = true;
        PersistentRefusal {
            notice: REFUSAL_NOTICE.to_owned(),
            detail: detail.chars().take(MAX_REFUSAL_DETAIL_CHARS).collect(),
        }
    }
}

/// Whether an endpoint error explicitly refuses the reasoning setting, and
/// therefore a persistent request. Only explicit refusal wordings count: a bare
/// "disabled" about another feature, or a tool schema that merely quotes a
/// `reasoning_effort` parameter, is not a refusal. The scan is bounded to
/// [`MAX_REFUSAL_SCAN_CHARS`] characters, and a status outside the refusal set
/// (400, 403, 422, or no status) never counts.
#[must_use]
pub fn endpoint_refuses_reasoning(status: Option<u16>, detail: &str) -> bool {
    if !matches!(status, None | Some(400 | 403 | 422)) {
        return false;
    }
    let text: String = detail.chars().take(MAX_REFUSAL_SCAN_CHARS).collect();
    let text = text.to_ascii_lowercase();
    if REFUSAL_LITERALS
        .iter()
        .any(|literal| text.contains(*literal))
    {
        return true;
    }
    REFUSAL_PAIRS.iter().any(|(firsts, seconds, window)| {
        firsts.iter().any(|first| {
            seconds.iter().any(|second| {
                words_near(&text, first, second, *window)
                    || words_near(&text, second, first, *window)
            })
        })
    }) || separated_near(&text, "level", "disabled", 4)
}

/// The tools one request carries and the wording knobs of one guidance adaptation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Guidance<'a> {
    /// Tool names the request carries. The clock tool counts only when the caller
    /// lists the hosted clock tool itself under this name.
    pub present: &'a [&'a str],
    /// The clock tool the guidance names; empty when the guidance names none.
    pub clock_tool: &'a str,
    /// The shell tool the request can run commands with; empty when the guidance has
    /// no shell replacement.
    pub shell_tool: &'a str,
    /// The command a clock hint turns into when a shell tool is present.
    pub clock_command: &'a str,
    /// App tools the guidance names; each one the request lacks is called out.
    pub app_tools: &'a [&'a str],
    /// Marker the guidance text ends with; the app-tool note is inserted before it.
    pub close_marker: &'a str,
}

/// Adapt mode guidance to the tools one request actually carries: clock hints follow
/// the request's tools, and app tools the request lacks are named with what to do
/// instead. The adaptation is decided once when the update enters the ledger; a
/// replay sends the stored text unchanged.
#[must_use]
pub fn adapt_guidance(text: &str, guidance: Guidance) -> String {
    adapt_app_tool_wording(&adapt_clock_wording(text, guidance), guidance)
}

/// Point a clock hint at the request's own tools. With a shell tool the hint becomes
/// the shell command; without one the hint is removed and the rest of every
/// sentence, including an inline deadline, stays. A request that carries the hosted
/// clock tool, or guidance that names none, is sent as written.
#[must_use]
pub fn adapt_clock_wording(text: &str, guidance: Guidance) -> String {
    let clock = guidance.clock_tool;
    if clock.is_empty() || !text.contains(clock) || guidance.present.contains(&clock) {
        return text.to_owned();
    }
    if !guidance.shell_tool.is_empty() && guidance.present.contains(&guidance.shell_tool) {
        let command = format!("`{}`", guidance.clock_command);
        return text
            .replace(&format!("use {clock}"), &format!("run {command}"))
            .replace(clock, &command);
    }
    strip_clock_hints(text, clock)
}

/// Whether `second` follows `first` separated only by at most `max_sep`
/// non-word characters, as in a wire level quoted in an error message.
///
/// The separator window counts characters and only ever lands on character
/// boundaries: a multi-byte character inside the window (an emoji, a CJK
/// glyph) is skipped whole, so an arbitrarily encoded body can never slice
/// the text mid-character.
fn separated_near(text: &str, first: &str, second: &str, max_sep: usize) -> bool {
    let bytes = text.as_bytes();
    let mut from = 0;
    while let Some(at) = find_word(text, first, from, text.len()) {
        let mut cursor = at + first.len();
        let mut skipped = 0;
        while skipped < max_sep && cursor < text.len() && !is_word_byte(bytes[cursor]) {
            cursor = text.ceil_char_boundary(cursor + 1);
            skipped += 1;
        }
        let before_ok = cursor == 0 || !is_word_byte(bytes[cursor - 1]);
        if before_ok && text[cursor..].starts_with(second) {
            let after = cursor + second.len();
            if after >= text.len() || !is_word_byte(bytes[after]) {
                return true;
            }
        }
        from = at + 1;
    }
    false
}

/// Whether `second` appears within `window` characters of `first` on the same line,
/// at word boundaries.
fn words_near(text: &str, first: &str, second: &str, window: usize) -> bool {
    let mut from = 0;
    while let Some(at) = find_word(text, first, from, text.len()) {
        let end = at + first.len();
        let limit = end
            .saturating_add(window)
            .saturating_add(second.len())
            .min(text.len());
        let mut cursor = end;
        while let Some(hit) = find_word(text, second, cursor, limit) {
            if !text[end..hit].contains('\n') {
                return true;
            }
            cursor = hit + second.len();
        }
        from = end;
    }
    false
}

/// The next word-boundary occurrence of `word` in `text[from..to]`.
///
/// Both window ends snap to character boundaries, so a window that ends
/// inside a multi-byte character narrows to the last whole character instead
/// of slicing the text mid-character.
fn find_word(text: &str, word: &str, from: usize, to: usize) -> Option<usize> {
    if from >= to {
        return None;
    }
    let bytes = text.as_bytes();
    let to = text.floor_char_boundary(to.min(text.len()));
    let mut cursor = text.ceil_char_boundary(from.min(text.len()));
    while cursor < to {
        let offset = text[cursor..to].find(word)?;
        let at = cursor + offset;
        let before_ok = at == 0 || !is_word_byte(bytes[at - 1]);
        let after = at + word.len();
        let after_ok = after >= to || !is_word_byte(bytes[after]);
        if before_ok && after_ok {
            return Some(at);
        }
        cursor = text.ceil_char_boundary((at + 1).min(text.len()));
    }
    None
}

/// Whether `byte` is part of a word for a proximity scan. The underscore is not
/// a word byte, so a snake_case wire name such as `reasoning_effort` still
/// pairs with the `param` and `reasoning` wording of an endpoint refusal, while
/// `parameter` stays one whole word and never pairs on its own.
fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
}

/// The start of the hint at `tool_at`: the "use" or "check" verb before the tool
/// name, with an optional "you can " prefix.
fn hint_start(lower: &str, tool_at: usize) -> Option<usize> {
    for verb in ["use", "check"] {
        let mut cursor = 0;
        while let Some(at) = find_word(lower, verb, cursor, tool_at) {
            if at + verb.len() < tool_at
                && lower[at + verb.len()..tool_at]
                    .bytes()
                    .all(|byte| byte == b' ')
            {
                let head = &lower[..at];
                if head.ends_with("you can ") {
                    return Some(at - "you can ".len());
                }
                return Some(at);
            }
            cursor = at + 1;
        }
    }
    None
}

/// The removal span of one hint: the hint plus its leading separator (or one leading
/// space) and, when no leading separator was taken, its trailing separator or one
/// sentence punctuation mark. The rest of the sentence, including an inline
/// deadline, stays.
fn hint_span(text: &str, start: usize, end: usize) -> (usize, usize) {
    let head = &text[..start];
    if head.ends_with(" and ") {
        return (start - " and ".len(), end);
    }
    let trimmed = head.trim_end_matches(' ');
    if trimmed.ends_with([',', ';']) {
        return (trimmed.len() - 1, end);
    }
    let mut from = start;
    if head.len() > trimmed.len() {
        from = start - 1;
    }
    let tail = &text[end..];
    let bytes = tail.as_bytes();
    let mut to = end;
    if bytes
        .first()
        .is_some_and(|byte| *byte == b',' || *byte == b';')
    {
        let mut taken = 1;
        while tail[taken..].starts_with(' ') {
            taken += 1;
        }
        to = end + taken;
    } else if bytes
        .first()
        .is_some_and(|byte| matches!(byte, b'.' | b'!' | b'?'))
    {
        to = end + 1;
    }
    (from, to)
}

/// Remove every clock hint with its separators; remaining bare mentions of the tool
/// are removed last.
fn strip_clock_hints(text: &str, clock: &str) -> String {
    let lower = text.to_ascii_lowercase();
    let mut spans = Vec::new();
    let mut from = 0;
    while let Some(rel) = lower[from..].find(clock) {
        let tool_at = from + rel;
        let Some(start) = hint_start(&lower, tool_at) else {
            from = tool_at + clock.len();
            continue;
        };
        let mut end = tool_at + clock.len();
        for trailer in CLOCK_HINT_TRAILERS {
            if lower[end..].starts_with(trailer) {
                end += trailer.len();
                break;
            }
        }
        spans.push((start, end));
        from = end;
    }
    if spans.is_empty() {
        return text.replace(clock, "");
    }
    let mut stripped = String::with_capacity(text.len());
    let mut cursor = 0;
    for (start, end) in spans {
        let (span_from, span_to) = hint_span(text, start, end);
        let span_from = span_from.max(cursor);
        stripped.push_str(&text[cursor..span_from]);
        cursor = span_to.max(span_from);
    }
    stripped.push_str(&text[cursor..]);
    stripped.replace(clock, "")
}

/// Name the app tools one request lacks in the guidance and say what to do instead,
/// so a model never searches for a tool it does not have. The note goes before the
/// closing marker, one line after the guidance text; guidance that names no missing
/// tool, or does not end with the marker, is sent as written.
fn adapt_app_tool_wording(text: &str, guidance: Guidance) -> String {
    let missing: Vec<&str> = guidance
        .app_tools
        .iter()
        .copied()
        .filter(|tool| text.contains(*tool) && !guidance.present.contains(tool))
        .collect();
    // The section break folds the whitespace that ends the guidance into the
    // break, so the note always starts one fresh line after the guidance text.
    let Some(body) = text.strip_suffix(guidance.close_marker).map(str::trim_end) else {
        return text.to_owned();
    };
    if missing.is_empty() {
        return text.to_owned();
    }
    let mut joined = String::new();
    for tool in &missing {
        if !joined.is_empty() {
            joined.push_str(" or ");
        }
        joined.push('`');
        joined.push_str(tool);
        joined.push('`');
    }
    let sleep_note = if !guidance.shell_tool.is_empty()
        && guidance.present.contains(&guidance.shell_tool)
    {
        format!(
            " To sleep between checks, run `sleep` in a foreground `{}` call with a timeout that covers it.",
            guidance.shell_tool
        )
    } else {
        String::new()
    };
    let note = format!(
        "This app has no {joined} tool: skip those steps, do not look for them, \
and share progress as commentary.{sleep_note}"
    );
    format!("{body}\n## This app\n\n{note}\n{}", guidance.close_marker)
}

/// Fallback and delegated effort bookkeeping for one chat. The marker a fallback
/// route leaves stays until an explicit route switch clears it: a one-turn fallback
/// notice outliving the notice, or a restored route snapshot, does not clear it. A
/// report reads the effort captured when the request was built, never a config that
/// changed since.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EffortTracker {
    /// A fallback provider is serving the chat.
    fallback_active: bool,
    /// The effort the chat's own request last carried.
    chat_wire: Option<String>,
    /// The effort the latest delegated child request carried when it was built.
    child_wire: Option<String>,
}

impl EffortTracker {
    /// Record the effort one request went out with. Only the chat's own turn and its
    /// delegated children are recorded; a fallback request arms the fallback marker.
    pub fn record(&mut self, scope: RequestScope, decision: &EffortDecision) {
        match scope {
            RequestScope::ChatTurn => self.chat_wire.clone_from(&decision.effort),
            RequestScope::DelegatedChild => self.child_wire.clone_from(&decision.effort),
            RequestScope::FallbackProvider => self.fallback_active = true,
            _ => {}
        }
    }

    /// An explicit route switch: the only thing that clears the fallback marker.
    pub fn note_explicit_route_switch(&mut self) {
        self.fallback_active = false;
    }

    /// Whether a fallback provider is serving the chat.
    #[must_use]
    pub fn fallback_active(&self) -> bool {
        self.fallback_active
    }

    /// The effort the chat's own request last carried.
    #[must_use]
    pub fn chat_wire(&self) -> Option<&str> {
        self.chat_wire.as_deref()
    }

    /// The effort captured when a delegated child built its request.
    #[must_use]
    pub fn child_wire(&self) -> Option<&str> {
        self.child_wire.as_deref()
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_chat_s_own_turn_is_not_a_side_request() {
        assert!(!RequestScope::ChatTurn.is_side_request());
        for scope in [
            RequestScope::DelegatedChild,
            RequestScope::BackgroundTask,
            RequestScope::SkillCurator,
            RequestScope::SideQuestion,
            RequestScope::IterationSummary,
            RequestScope::FallbackProvider,
        ] {
            assert!(scope.is_side_request(), "{scope:?}");
        }
    }

    #[test]
    fn persistent_runs_only_on_the_chat_s_own_route_and_side_requests_fall_back() {
        let route = RouteOffer {
            offers_persistent: true,
            default_effort: Some("medium".to_owned()),
        };
        let decision = resolve_request_effort(
            Some("persistent"),
            RequestScope::ChatTurn,
            &route,
            Some("high"),
        );
        assert_eq!(decision.effort.as_deref(), Some("persistent"));
        assert!(!decision.set_aside);
        for scope in [
            RequestScope::DelegatedChild,
            RequestScope::BackgroundTask,
            RequestScope::SkillCurator,
            RequestScope::SideQuestion,
            RequestScope::IterationSummary,
            RequestScope::FallbackProvider,
        ] {
            let decision = resolve_request_effort(Some("persistent"), scope, &route, Some("high"));
            assert_eq!(decision.effort.as_deref(), Some("high"), "{scope:?}");
            assert!(decision.set_aside, "{scope:?}");
        }
        let unoffered = RouteOffer {
            offers_persistent: false,
            default_effort: Some("medium".to_owned()),
        };
        let decision = resolve_request_effort(
            Some("persistent"),
            RequestScope::ChatTurn,
            &unoffered,
            Some("high"),
        );
        assert_eq!(decision.effort.as_deref(), Some("high"));
        assert!(decision.set_aside);
        let no_default = RouteOffer::default();
        let decision = resolve_request_effort(
            Some("persistent"),
            RequestScope::ChatTurn,
            &no_default,
            None,
        );
        assert_eq!(decision.effort, None, "never the route's strongest level");
        assert!(decision.set_aside);
        let decision =
            resolve_request_effort(Some("high"), RequestScope::ChatTurn, &unoffered, None);
        assert_eq!(decision.effort.as_deref(), Some("high"));
        assert!(!decision.set_aside);
    }

    #[test]
    fn ordinary_effort_is_the_profile_s_or_the_route_s_default() {
        let route = RouteOffer {
            offers_persistent: true,
            default_effort: Some("medium".to_owned()),
        };
        assert_eq!(
            ordinary_effort(Some("high"), &route).as_deref(),
            Some("high")
        );
        assert_eq!(
            ordinary_effort(Some("persistent"), &route).as_deref(),
            Some("medium")
        );
        assert_eq!(
            ordinary_effort(Some("PERSISTENT"), &route).as_deref(),
            Some("medium")
        );
        assert_eq!(ordinary_effort(None, &route).as_deref(), Some("medium"));
        let bare = RouteOffer::default();
        assert_eq!(ordinary_effort(Some("persistent"), &bare), None);
        assert_eq!(ordinary_effort(None, &bare), None);
    }

    #[test]
    fn persistent_never_leaks_into_a_side_or_fallback_request() {
        let persistent_default = RouteOffer {
            offers_persistent: true,
            default_effort: Some("persistent".to_owned()),
        };
        // A persistent profile effort or route default is never an ordinary
        // effort, whatever the other side carries.
        assert_eq!(
            ordinary_effort(Some("persistent"), &persistent_default),
            None
        );
        assert_eq!(
            ordinary_effort(Some("PERSISTENT"), &persistent_default),
            None
        );
        assert_eq!(ordinary_effort(None, &persistent_default), None);
        let mixed_case_default = RouteOffer {
            offers_persistent: false,
            default_effort: Some("Persistent".to_owned()),
        };
        assert_eq!(
            ordinary_effort(Some("persistent"), &mixed_case_default),
            None
        );
        assert_eq!(
            ordinary_effort(Some("high"), &mixed_case_default).as_deref(),
            Some("high")
        );
        // Every side scope is set aside, and no ordinary candidate - not even
        // a persistent one the caller passed in - ever reaches the wire.
        for scope in [
            RequestScope::DelegatedChild,
            RequestScope::BackgroundTask,
            RequestScope::SkillCurator,
            RequestScope::SideQuestion,
            RequestScope::IterationSummary,
            RequestScope::FallbackProvider,
        ] {
            for ordinary in [
                None,
                Some("persistent"),
                Some("PERSISTENT"),
                Some(" persistent "),
            ] {
                let decision = resolve_request_effort(
                    Some("persistent"),
                    scope,
                    &persistent_default,
                    ordinary,
                );
                assert!(decision.set_aside, "{scope:?} {ordinary:?}");
                assert!(
                    !decision.effort.as_deref().is_some_and(is_persistent_effort),
                    "{scope:?} {ordinary:?}"
                );
            }
        }
        // The fallback wire effort drops the level; ordinary efforts survive
        // normalization.
        assert_eq!(fallback_wire_effort(Some("persistent")), None);
        assert_eq!(fallback_wire_effort(Some(" PERSISTENT ")), None);
        assert_eq!(
            fallback_wire_effort(Some(" high ")).as_deref(),
            Some("high")
        );
        assert_eq!(fallback_wire_effort(None), None);
        // The chat's own turn on a route that offers the level still runs it.
        let own_turn = resolve_request_effort(
            Some("persistent"),
            RequestScope::ChatTurn,
            &persistent_default,
            None,
        );
        assert_eq!(own_turn.effort.as_deref(), Some("persistent"));
        assert!(!own_turn.set_aside);
    }

    #[test]
    fn refusal_scans_survive_multi_byte_windows() {
        // Every one of these ends a scan window inside a multi-byte character;
        // the scan must narrow at character boundaries instead of panicking.
        for detail in [
            "level 😀 disabled",
            "level 😀 disabled and then some",
            "reasoning effort 😀 not supported 😀 on this route",
            "😀 level 😀 disabled 😀",
            "level 中文字符 disabled",
            "level \"😀\" disabled",
            "😀 😀 😀 level",
        ] {
            let _ = endpoint_refuses_reasoning(Some(400), detail);
        }
        // Detection still fires when multi-byte text rides along, and the
        // word-boundary negatives stay negative.
        assert!(endpoint_refuses_reasoning(Some(400), "level 😀 disabled"));
        assert!(endpoint_refuses_reasoning(
            Some(400),
            "reasoning effort 😀 not supported on this route"
        ));
        assert!(!endpoint_refuses_reasoning(
            Some(400),
            "level 5 😀 disabled the report"
        ));
    }

    #[test]
    fn endpoint_refusal_wordings_are_recognized_and_bounded() {
        for (status, detail) in [
            (
                Some(400),
                "level \"disabled\" not supported, valid levels: low, medium, high, xhigh, max",
            ),
            (None, "the reasoning effort cannot be disabled for model_a"),
            (Some(422), "reasoning.effort is not supported on this route"),
            (
                Some(400),
                "reasoning.experimental.persistent is not allowed",
            ),
            (Some(400), "reasoning is mandatory for this route"),
            (
                Some(400),
                "Invalid parameter: reasoning_effort level is not supported",
            ),
            (Some(400), "'param': 'reasoning_effort' is invalid"),
            (Some(403), "reasoning_effort_not_allowed for this workspace"),
        ] {
            assert!(endpoint_refuses_reasoning(status, detail), "{detail}");
        }
        for (status, detail) in [
            (
                Some(500),
                "level \"disabled\" not supported, valid levels: low, medium",
            ),
            (Some(429), "reasoning.effort is not supported on this route"),
            (Some(400), "image input is disabled"),
            (
                Some(400),
                "invalid parameter reasoning_effort in tools[0].parameters",
            ),
            (Some(400), "the reasoning history item is malformed"),
            (Some(400), "level 5 disabled the report"),
        ] {
            assert!(!endpoint_refuses_reasoning(status, detail), "{detail}");
        }
        let huge = format!("{}reasoning is mandatory", "x".repeat(5_000));
        assert!(!endpoint_refuses_reasoning(Some(400), &huge));
        assert!(endpoint_refuses_reasoning(
            Some(400),
            "reasoning is mandatory"
        ));
    }

    #[test]
    fn a_refusal_turns_persistent_off_for_the_chat_until_it_is_selected_again() {
        let mut state = PersistentChatState::new(Some("PERSISTENT"));
        assert!(state.persistent_active());
        let refusal = state.record_refusal(&"level \"disabled\" not supported".repeat(40));
        assert!(!state.persistent_active());
        assert_eq!(state.selected(), Some("persistent"), "the selection stays");
        assert_eq!(refusal.detail.chars().count(), MAX_REFUSAL_DETAIL_CHARS);
        assert!(refusal.notice.contains("turned off for this chat"));
        let again = state.record_refusal("again");
        assert_eq!(again.detail, "again");
        state.select(Some("persistent"));
        assert!(state.persistent_active());
        state.select(Some("high"));
        assert!(!state.persistent_active());
        assert_eq!(state.selected(), Some("high"));
    }

    fn clock_guidance<'a>(present: &'a [&'a str]) -> Guidance<'a> {
        Guidance {
            present,
            clock_tool: "clock_tool_a",
            shell_tool: "shell_tool",
            clock_command: "clock_now",
            app_tools: &[],
            close_marker: "",
        }
    }

    #[test]
    fn clock_wording_follows_the_tools_the_request_carries() {
        let text = "You can use clock_tool_a to check current time after long periods of thinking.";
        let with_shell = clock_guidance(&["shell_tool"]);
        assert_eq!(
            adapt_clock_wording(text, with_shell),
            "You can run `clock_now` to check current time after long periods of thinking."
        );
        assert_eq!(
            adapt_clock_wording("Check clock_tool_a before you stop!", with_shell),
            "Check `clock_now` before you stop!"
        );
        let hosted = clock_guidance(&["clock_tool_a"]);
        assert_eq!(adapt_clock_wording(text, hosted), text);
        let plain = clock_guidance(&["read_file"]);
        assert_eq!(
            adapt_clock_wording("Check the clock now and then.", plain),
            "Check the clock now and then."
        );
    }

    #[test]
    fn removing_a_clock_hint_keeps_inline_deadlines_and_other_clauses() {
        let guidance = clock_guidance(&["read_file"]);
        assert_eq!(
            adapt_clock_wording(
                "Be thorough within that time budget. You can use clock_tool_a to check current time after long periods of thinking.",
                guidance
            ),
            "Be thorough within that time budget."
        );
        assert_eq!(
            adapt_clock_wording("Keep going; check clock_tool_a; then report.", guidance),
            "Keep going; then report."
        );
        assert_eq!(
            adapt_clock_wording("Keep going and check clock_tool_a.", guidance),
            "Keep going."
        );
        assert_eq!(
            adapt_clock_wording(
                "Deadline: 2026-01-01 00:00:00 UTC; check clock_tool_a.",
                guidance
            ),
            "Deadline: 2026-01-01 00:00:00 UTC."
        );
        assert_eq!(
            adapt_clock_wording("the clock_tool_a value is stale", guidance),
            "the  value is stale"
        );
    }

    #[test]
    fn the_app_tool_note_names_what_the_request_lacks() {
        let text = "Call app_tool_x before sleeping and reply via app_tool_y.\n</persistent_mode>";
        let guidance = |present: &'static [&'static str]| Guidance {
            present,
            clock_tool: "",
            shell_tool: "shell_tool",
            clock_command: "clock_now",
            app_tools: &["app_tool_x", "app_tool_y"],
            close_marker: "</persistent_mode>",
        };
        assert_eq!(
            adapt_guidance(text, guidance(&["read_file"])),
            "Call app_tool_x before sleeping and reply via app_tool_y.\n## This app\n\n\
This app has no `app_tool_x` or `app_tool_y` tool: skip those steps, do not look for them, \
and share progress as commentary.\n</persistent_mode>"
        );
        let with_shell = adapt_guidance(text, guidance(&["shell_tool"]));
        assert!(
            with_shell
                .contains("To sleep between checks, run `sleep` in a foreground `shell_tool` call"),
            "{with_shell}"
        );
        let partial = adapt_guidance(text, guidance(&["app_tool_x"]));
        assert!(
            partial.contains("This app has no `app_tool_y` tool"),
            "{partial}"
        );
        assert!(!partial.contains("`app_tool_x` tool"), "{partial}");
        assert_eq!(
            adapt_guidance(text, guidance(&["app_tool_x", "app_tool_y"])),
            text
        );
        assert_eq!(
            adapt_guidance("Call app_tool_x now.", guidance(&[])),
            "Call app_tool_x now."
        );
    }

    #[test]
    fn the_fallback_marker_survives_until_an_explicit_route_switch() {
        let mut tracker = EffortTracker::default();
        let persistent = EffortDecision {
            effort: Some("persistent".to_owned()),
            set_aside: false,
        };
        let ordinary = EffortDecision {
            effort: Some("high".to_owned()),
            set_aside: true,
        };
        tracker.record(RequestScope::ChatTurn, &persistent);
        assert_eq!(tracker.chat_wire(), Some("persistent"));
        assert!(!tracker.fallback_active());
        tracker.record(RequestScope::FallbackProvider, &ordinary);
        assert!(tracker.fallback_active());
        assert_eq!(tracker.chat_wire(), Some("persistent"));
        tracker.record(RequestScope::DelegatedChild, &ordinary);
        assert_eq!(tracker.child_wire(), Some("high"));
        tracker.record(RequestScope::ChatTurn, &persistent);
        assert_eq!(
            tracker.child_wire(),
            Some("high"),
            "the report keeps the captured effort"
        );
        tracker.note_explicit_route_switch();
        assert!(!tracker.fallback_active());
    }
}
