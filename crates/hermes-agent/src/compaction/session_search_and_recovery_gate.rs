//! Gate compaction recovery prose on the tools the active session can call.
//!
//! Compaction writes three kinds of deterministic recovery prose: the footer
//! that points at the compacted region, the anchor-index trailer, and one-line
//! stubs left where stale tail tool results were demoted. Naming
//! `session_search` to a session that cannot call it sends the model to a dead
//! branch. Worse, a prepared summary, a repeated previous summary, or an
//! earlier compaction's stub can keep text written for a different toolset.
//!
//! This module owns the live gate and the re-gating pass. An unknown toolset
//! deliberately keeps the pointers: only a known set that lacks the tool is
//! allowed to remove them. Readers are held by the caller and re-read at each
//! compaction, so a toolset change after construction is visible without
//! rebuilding the compressor state.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, LazyLock};

use regex::Regex;

/// The recovery tool whose availability controls generated prose.
pub const SESSION_SEARCH_TOOL: &str = "session_search";
/// The deferred-tool bridge that can expose `session_search` indirectly.
pub const TOOL_CALL_BRIDGE: &str = "tool_call";
/// Heading of the deterministic recovery footer.
pub const LEAN_RECOVERY_HEADING: &str = "## Context Recovery";
/// Heading of the mechanically extracted anchor index.
pub const LEAN_ANCHOR_HEADING: &str = "## Anchor Index (mechanically extracted, exact)";
/// Marker carried by a demoted tool-result stub.
pub const DEMOTED_STUB_MARKER: &str = "output demoted at compaction";
/// Maximum bytes of a demotion stub that may still be re-gated.
pub const MAX_REGATED_STUB_BYTES: usize = 1_000;
/// Character budget shared by all anchor-index sections.
pub const LEAN_ANCHOR_BUDGET_CHARS: usize = 7_000;

const ANCHOR_TRAILER_LEAD: &str =
    "\n(Exact identifiers from the compacted region \u{2014} use these verbatim";
const ANCHOR_TRAILER_SEARCH: &str =
    ", and as session_search query anchors to recover their full context.)";
const ANCHOR_TRAILER_PLAIN: &str = ".)";
const DEMOTED_STUB_PATTERN: &str = r"^\[[^\s\]]* output demoted at compaction \x{2014} [\d,]+ chars preserved in session history\.";
const RECOVERY_HINT_PATTERN: &str = r" Recover with session_search\(query=\.\.\., session_id='[^']*', role_filter='tool', detail='full'\)";
const RECOVERY_COUNT_PATTERN: &str = r"The (\d+) compacted message\(s\) remain fully preserved";

static DEMOTED_STUB_REGEX: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(DEMOTED_STUB_PATTERN).ok());
static RECOVERY_HINT_REGEX: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(RECOVERY_HINT_PATTERN).ok());
static RECOVERY_COUNT_REGEX: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(RECOVERY_COUNT_PATTERN).ok());
static ANCHOR_PATTERNS: LazyLock<Vec<AnchorPattern>> = LazyLock::new(|| {
    let specs = [
        (r"PRs/issues", r"#\d{3,6}\b", 120_usize),
        (r"commits", r"\b[0-9a-f]{9,40}\b", 40),
        (
            r"branches",
            r"\b(?:fix|feat|docs|refactor|chore|salvage|ent)/[A-Za-z0-9._/-]{3,60}",
            40,
        ),
        (
            r"files",
            r"(?:/[\w./-]+|\b[\w./-]+)/[\w.-]+\.(?:py|ts|tsx|js|rs|md|yaml|yml|json|toml|sh)\b",
            80,
        ),
        (
            r"errors",
            r"\b(?:[A-Z][a-zA-Z]*Error|Exception|ENOSPC|EACCES|SIGKILL|Traceback)\b[^\n]{0,90}",
            40,
        ),
        (r"handles", r"@[A-Za-z0-9-]{3,30}\b", 40),
        (r"urls", r#"https?://[^\s)\"']{10,110}"#, 30),
    ];
    specs
        .into_iter()
        .filter_map(|(label, pattern, cap)| {
            Regex::new(pattern)
                .ok()
                .map(|regex| AnchorPattern { label, regex, cap })
        })
        .collect()
});

#[derive(Debug)]
struct AnchorPattern {
    label: &'static str,
    regex: Regex,
    cap: usize,
}

#[derive(Debug, Clone, Copy, Default)]
struct AnchorCount {
    count: usize,
    last_seen: usize,
}

/// A failure while reading a live tool registry.
///
/// The message is for local diagnostics only and must not contain secrets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolNameReadError {
    message: String,
}

impl ToolNameReadError {
    /// Construct a diagnostic error.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Human-readable diagnostic.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for ToolNameReadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for ToolNameReadError {}

/// A live reader of the session's callable tool names.
///
/// `Ok(None)` means the host cannot determine the toolset. A failed read is
/// treated exactly like an unknown toolset, so generated pointers stay.
pub trait ToolNameReader: Send + Sync {
    /// Read the currently callable tool names, or `None` when unknown.
    fn read(&self) -> Result<Option<BTreeSet<String>>, ToolNameReadError>;
}

struct InfallibleReader<F>(F);

impl<F> ToolNameReader for InfallibleReader<F>
where
    F: Fn() -> Option<BTreeSet<String>> + Send + Sync,
{
    fn read(&self) -> Result<Option<BTreeSet<String>>, ToolNameReadError> {
        Ok((self.0)())
    }
}

struct FallibleReader<F>(F);

impl<F> ToolNameReader for FallibleReader<F>
where
    F: Fn() -> Result<Option<BTreeSet<String>>, ToolNameReadError> + Send + Sync,
{
    fn read(&self) -> Result<Option<BTreeSet<String>>, ToolNameReadError> {
        (self.0)()
    }
}

/// State a compressor keeps for one live session's recovery-text gate.
///
/// `session_id` starts empty, matching a compressor built without a bound
/// session. It is only used when the session can call `session_search`.
#[derive(Default)]
pub struct ContextCompressorState {
    session_id: String,
    available_tool_names: Option<BTreeSet<String>>,
    tool_names_reader: Option<Arc<dyn ToolNameReader>>,
}

impl fmt::Debug for ContextCompressorState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ContextCompressorState")
            .field("session_id", &self.session_id)
            .field(
                "toolset",
                &if self.tool_names_reader.is_some() {
                    "live-reader"
                } else {
                    "fixed"
                },
            )
            .field("available_tool_names", &self.available_tool_names)
            .finish()
    }
}

impl ContextCompressorState {
    /// Construct state for `session_id`.
    #[must_use]
    pub fn new(session_id: impl Into<String>) -> Self {
        Self {
            session_id: session_id.into(),
            ..Self::default()
        }
    }

    /// The bound session id, or the empty string when none is bound.
    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Bind or replace the session id.
    pub fn set_session_id(&mut self, session_id: impl Into<String>) {
        self.session_id = session_id.into();
    }

    /// Bind an infallible live reader of the callable tool names.
    pub fn bind_tool_names<F>(&mut self, reader: F)
    where
        F: Fn() -> Option<BTreeSet<String>> + Send + Sync + 'static,
    {
        self.available_tool_names = None;
        self.tool_names_reader = Some(Arc::new(InfallibleReader(reader)));
    }

    /// Bind a fallible live reader. A failed read means "unknown", not "empty".
    pub fn bind_fallible_tool_names<F>(&mut self, reader: F)
    where
        F: Fn() -> Result<Option<BTreeSet<String>>, ToolNameReadError> + Send + Sync + 'static,
    {
        self.available_tool_names = None;
        self.tool_names_reader = Some(Arc::new(FallibleReader(reader)));
    }

    /// Set a fixed tool list, or `None` for an unknown toolset.
    pub fn set_available_tool_names(&mut self, names: Option<BTreeSet<String>>) {
        self.tool_names_reader = None;
        self.available_tool_names = names;
    }

    /// Unbind the reader and make the toolset unknown.
    pub fn clear_tool_names(&mut self) {
        self.tool_names_reader = None;
        self.available_tool_names = None;
    }

    /// Read the tool names now. `None` means unknown or unreadable.
    #[must_use]
    pub fn available_tool_names(&self) -> Option<BTreeSet<String>> {
        let Some(reader) = self.tool_names_reader.as_ref() else {
            return self.available_tool_names.clone();
        };
        match reader.read() {
            Ok(names) => names,
            Err(error) => {
                tracing::debug!(
                    error = error.message(),
                    "could not read the session's tool names; keeping recovery pointers"
                );
                None
            }
        }
    }

    /// Whether recovery text may name `session_search`.
    ///
    /// An unknown toolset keeps the pointer. Only a known list without the
    /// tool suppresses it.
    #[must_use]
    pub fn session_search_available(&self) -> bool {
        self.available_tool_names()
            .is_none_or(|names| names.contains(SESSION_SEARCH_TOOL))
    }

    /// The session id a recovery pointer may name, or the empty string.
    #[must_use]
    pub fn recovery_session_id(&self) -> &str {
        if self.session_search_available() {
            &self.session_id
        } else {
            ""
        }
    }

    /// Re-gate a reused summary for the current toolset.
    #[must_use]
    pub fn regate_recovery_text(&self, text: &str) -> String {
        regate_recovery_text(text, &self.session_id, self.session_search_available())
    }
}

/// Alias used by callers that name the state after the compressor it belongs to.
pub type ContextCompressorSessionState = ContextCompressorState;

/// Build the deterministic recovery footer.
///
/// Without a session id there is no pointer and the footer is empty. Without
/// `searchable` the first sentence remains because clients read the compacted
/// message count from it, but no tool is named.
#[must_use]
pub fn build_recovery_footer(session_id: &str, region_len: usize, searchable: bool) -> String {
    if session_id.is_empty() {
        return String::new();
    }
    let preserved = format!(
        "\n\n{LEAN_RECOVERY_HEADING}\nThe {region_len} compacted message(s) remain fully preserved in session history."
    );
    if !searchable {
        return preserved;
    }
    format!(
        "{preserved} If you need any detail this summary does not carry \
         (exact command output, file contents, error text, earlier visible messages), recover it with: \
         {SESSION_SEARCH_TOOL}(query='<keywords>', session_id='{session_id}', \
         role_filter='user,assistant,tool', detail='full') \u{2014} \
         do not guess at lost specifics when you can look them up."
    )
}

/// Build the generated anchor-index trailer.
#[must_use]
fn anchor_trailer(searchable: bool) -> String {
    let suffix = if searchable {
        ANCHOR_TRAILER_SEARCH
    } else {
        ANCHOR_TRAILER_PLAIN
    };
    format!("{ANCHOR_TRAILER_LEAD}{suffix}")
}

/// Rewrite every generated anchor trailer for the current toolset.
///
/// A prior compaction, a summarizer echoing the prior summary, or a prepared
/// summary can carry the opposite trailer. Only the generated strings are
/// touched; prose that merely mentions the anchor heading is left alone.
#[must_use]
pub fn gate_anchor_trailer(text: &str, searchable: bool) -> String {
    let current = anchor_trailer(searchable);
    let opposite = anchor_trailer(!searchable);
    text.replace(&opposite, &current)
}

/// Build a mechanically extracted anchor index.
///
/// Identifiers are ranked by frequency and then recency, matching the upstream
/// contract. The trailer names `session_search` only when `searchable`.
#[must_use]
pub fn build_anchor_index(text: &str, searchable: bool) -> String {
    if text.is_empty() {
        return String::new();
    }
    let mut sections = Vec::new();
    let mut used = 0_usize;
    for pattern in ANCHOR_PATTERNS.iter() {
        let mut counts = BTreeMap::<String, AnchorCount>::new();
        for (position, matched) in pattern.regex.find_iter(text).enumerate() {
            let value = matched
                .as_str()
                .trim()
                .trim_end_matches(['.', ',', ';', ':'])
                .trim();
            if value.is_empty() {
                continue;
            }
            let entry = counts.entry(value.to_owned()).or_default();
            entry.count = entry.count.saturating_add(1);
            entry.last_seen = position;
        }
        if counts.is_empty() {
            continue;
        }
        let mut ranked: Vec<(String, AnchorCount)> = counts.into_iter().collect();
        ranked.sort_by(|left, right| {
            right
                .1
                .count
                .cmp(&left.1.count)
                .then_with(|| right.1.last_seen.cmp(&left.1.last_seen))
        });
        ranked.truncate(pattern.cap);
        let rendered = ranked
            .into_iter()
            .map(|(value, count)| {
                if count.count > 1 {
                    format!("{value}(x{})", count.count)
                } else {
                    value
                }
            })
            .collect::<Vec<_>>()
            .join(", ");
        let line = format!("{}: {rendered}", pattern.label);
        if used.saturating_add(line.len()) > LEAN_ANCHOR_BUDGET_CHARS {
            break;
        }
        used = used.saturating_add(line.len());
        sections.push(line);
    }
    if sections.is_empty() {
        return String::new();
    }
    format!(
        "\n\n{LEAN_ANCHOR_HEADING}\n{}\n{}",
        sections.join("\n"),
        anchor_trailer(searchable)
    )
}

/// Remove every `## Context Recovery` section and report the last count found.
///
/// The section runs from the heading to the next top-level `## ` heading or the
/// end of the text, which is the span summary consumers read.
#[must_use]
pub fn strip_recovery_footer(text: &str) -> (String, Option<usize>) {
    let mut stripped = text.to_owned();
    let mut count = None;
    while let Some(start) = stripped.find(LEAN_RECOVERY_HEADING) {
        let after_heading = start.saturating_add(LEAN_RECOVERY_HEADING.len());
        let end = stripped
            .get(after_heading..)
            .and_then(|rest| rest.find("\n## "))
            .map(|relative| after_heading.saturating_add(relative));
        let section_end = end.unwrap_or(stripped.len());
        let section = stripped.get(start..section_end).unwrap_or_default();
        if let Some(regex) = RECOVERY_COUNT_REGEX.as_ref()
            && let Some(captures) = regex.captures(section)
            && let Some(raw) = captures.get(1)
            && let Ok(parsed) = raw.as_str().parse::<usize>()
        {
            count = Some(parsed);
        }
        let before = stripped
            .get(..start)
            .unwrap_or_default()
            .trim_end_matches('\n')
            .to_owned();
        stripped = if let Some(end) = end {
            let rest = stripped.get(end..).unwrap_or_default();
            format!("{before}\n{rest}")
        } else {
            before
        };
    }
    (stripped, count)
}

/// Re-gate all reused recovery text for the current toolset.
///
/// The footer is rebuilt with the count it already stated, so a prepared
/// region's count survives adoption. The anchor trailer is rewritten in place.
#[must_use]
pub fn regate_recovery_text(text: &str, session_id: &str, searchable: bool) -> String {
    let (stripped, count) = strip_recovery_footer(text);
    let mut regated = stripped;
    if let Some(count) = count {
        regated.push_str(&build_recovery_footer(session_id, count, searchable));
    }
    gate_anchor_trailer(&regated, searchable)
}

/// The previous summary as a new compaction carries it.
///
/// Its old footer names the earlier region's count and is removed; this
/// region's footer is built later. Its anchor trailer is gated now.
#[must_use]
pub fn carried_previous_summary(text: &str, searchable: bool) -> String {
    let (stripped, _) = strip_recovery_footer(text);
    gate_anchor_trailer(&stripped, searchable)
}

/// Re-gate a prepared summary on adoption.
///
/// `previous_summary` receives the same treatment, and the adopted summary is
/// returned with its generated recovery text rewritten. Both directions are
/// supported: narrowing removes the tool, widening restores it.
pub fn adopt_prepared_summary(
    prepared: &str,
    previous_summary: &mut String,
    session_id: &str,
    searchable: bool,
) -> String {
    if !previous_summary.is_empty() {
        *previous_summary = carried_previous_summary(previous_summary, searchable);
    }
    regate_recovery_text(prepared, session_id, searchable)
}

/// Render the recovery hint appended to a demoted tail tool result.
#[must_use]
pub fn lean_recovery_hint(session_id: &str) -> String {
    if session_id.is_empty() {
        return String::new();
    }
    format!(
        " Recover with {SESSION_SEARCH_TOOL}(query=..., session_id='{session_id}', \
         role_filter='tool', detail='full')"
    )
}

fn format_usize_with_commas(value: usize) -> String {
    let digits = value.to_string();
    let len = digits.len();
    let mut out = String::with_capacity(len + len / 3);
    for (idx, ch) in digits.chars().enumerate() {
        if idx > 0 && (len - idx).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Render one demoted tail tool-result stub.
#[must_use]
pub fn lean_recovery_stub(tool_name: &str, content_len: usize, session_id: &str) -> String {
    let tool = if tool_name.is_empty() {
        "tool"
    } else {
        tool_name
    };
    let formatted_len = format_usize_with_commas(content_len);
    format!(
        "[{tool} output demoted at compaction \u{2014} {formatted_len} \
         chars preserved in session history.{}]",
        lean_recovery_hint(session_id)
    )
}

/// Render a demoted stub whose hint follows the current toolset.
#[must_use]
pub fn lean_recovery_stub_gated(
    tool_name: &str,
    content_len: usize,
    session_id: &str,
    searchable: bool,
) -> String {
    lean_recovery_stub(
        tool_name,
        content_len,
        if searchable { session_id } else { "" },
    )
}

/// Re-gate a demoted stub written by an earlier compaction.
///
/// Only the `session_search` hint changes. The recorded size, archive pointer,
/// skill reload marker, and surrounding text remain byte-for-byte intact.
#[must_use]
pub fn regate_demoted_stub(content: &str, session_id: &str, searchable: bool) -> String {
    if content.len() >= MAX_REGATED_STUB_BYTES {
        return content.to_owned();
    }
    let Some(stub_regex) = DEMOTED_STUB_REGEX.as_ref() else {
        return content.to_owned();
    };
    let Some(stub) = stub_regex.find(content) else {
        return content.to_owned();
    };
    let Some(hint_regex) = RECOVERY_HINT_REGEX.as_ref() else {
        return content.to_owned();
    };
    let has_hint = hint_regex.is_match(content);
    if !searchable && has_hint {
        return hint_regex.replace_all(content, "").into_owned();
    }
    if searchable && !session_id.is_empty() && !has_hint {
        let mut refreshed = String::with_capacity(
            content
                .len()
                .saturating_add(lean_recovery_hint(session_id).len()),
        );
        refreshed.push_str(content.get(..stub.end()).unwrap_or_default());
        refreshed.push_str(&lean_recovery_hint(session_id));
        refreshed.push_str(content.get(stub.end()..).unwrap_or_default());
        return refreshed;
    }
    content.to_owned()
}

/// The callable tools an agent exposes to its model.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CallableToolset {
    /// Directly declared tools.
    pub direct: BTreeSet<String>,
    /// Deferred tools reachable through the `tool_call` bridge.
    pub deferred: BTreeSet<String>,
}

impl CallableToolset {
    /// Construct a callable set.
    #[must_use]
    pub fn new(direct: BTreeSet<String>, deferred: BTreeSet<String>) -> Self {
        Self { direct, deferred }
    }

    /// Build the set an agent actually exposes.
    ///
    /// Deferred names count only when the bridge is present in the direct
    /// toolset, because that is exactly when the bridge can reach them.
    #[must_use]
    pub fn for_agent(direct: BTreeSet<String>, deferred: BTreeSet<String>) -> Self {
        let mut callable = Self { direct, deferred };
        callable.normalize();
        callable
    }

    /// Every name the model can invoke, including reachable deferred tools.
    #[must_use]
    pub fn all_names(&self) -> BTreeSet<String> {
        let mut names = self.direct.clone();
        if self.direct.contains(TOOL_CALL_BRIDGE) {
            names.extend(self.deferred.iter().cloned());
        }
        names
    }

    /// Whether the model can invoke `name` directly or through the bridge.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.direct.contains(name)
            || (self.direct.contains(TOOL_CALL_BRIDGE) && self.deferred.contains(name))
    }

    /// Whether the model can call `session_search`.
    #[must_use]
    pub fn session_search_available(&self) -> bool {
        self.contains(SESSION_SEARCH_TOOL)
    }

    fn normalize(&mut self) {
        if !self.direct.contains(TOOL_CALL_BRIDGE) {
            self.deferred.clear();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn names(values: &[&str]) -> BTreeSet<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn state_with(names_value: Option<BTreeSet<String>>) -> ContextCompressorState {
        let mut state = ContextCompressorState::new("sess-gate");
        state.set_available_tool_names(names_value);
        state
    }

    fn footer_counts(text: &str) -> Vec<usize> {
        let regex = RECOVERY_COUNT_REGEX.as_ref().expect("count regex");
        regex
            .captures_iter(text)
            .filter_map(|captures| captures.get(1))
            .filter_map(|value| value.as_str().parse::<usize>().ok())
            .collect()
    }

    fn assert_recovery_text(text: &str, allowed: bool) {
        assert_eq!(text.contains(SESSION_SEARCH_TOOL), allowed, "{text}");
        if text.contains(LEAN_ANCHOR_HEADING) {
            assert_eq!(
                text.contains("session_search query anchors"),
                allowed,
                "{text}"
            );
        }
        assert_eq!(text.matches(LEAN_RECOVERY_HEADING).count(), 1, "{text}");
        assert_eq!(footer_counts(text).len(), 1, "{text}");
    }

    fn sample_names() -> Vec<Option<BTreeSet<String>>> {
        vec![
            None,
            Some(BTreeSet::new()),
            Some(names(&["read_file"])),
            Some(names(&["read_file", SESSION_SEARCH_TOOL])),
            Some(names(&[TOOL_CALL_BRIDGE])),
        ]
    }

    #[test]
    fn default_state_has_no_session_and_unknown_tools() {
        let state = ContextCompressorState::default();
        assert_eq!(state.session_id(), "");
        assert!(state.available_tool_names().is_none());
        assert!(state.session_search_available());
        assert_eq!(state.recovery_session_id(), "");
        assert_eq!(state.regate_recovery_text("plain"), "plain");
    }

    #[test]
    fn session_search_is_named_iff_the_session_can_call_it() {
        for names_value in sample_names() {
            let state = state_with(names_value.clone());
            let allowed = names_value
                .as_ref()
                .is_none_or(|set| set.contains(SESSION_SEARCH_TOOL));
            let footer =
                build_recovery_footer(state.session_id(), 7, state.session_search_available());
            assert_eq!(footer.contains(SESSION_SEARCH_TOOL), allowed);
            assert!(footer.contains("7 compacted message(s) remain fully preserved"));
            let anchors = build_anchor_index(
                "Fix PR #1234 in /tmp/proj/main.py at 2026-12-28.",
                state.session_search_available(),
            );
            assert_eq!(anchors.contains(SESSION_SEARCH_TOOL), allowed);
            assert!(anchors.contains("#1234"));
            assert!(anchors.contains("/tmp/proj/main.py"));
            let stub = lean_recovery_stub_gated(
                "terminal",
                2_000,
                state.recovery_session_id(),
                state.session_search_available(),
            );
            assert_eq!(stub.contains(SESSION_SEARCH_TOOL), allowed);
            assert!(stub.contains(DEMOTED_STUB_MARKER));
        }
    }

    #[test]
    fn fixed_names_and_a_bound_reader_agree() {
        for names_value in sample_names() {
            let fixed = state_with(names_value.clone());
            let mut bound = ContextCompressorState::new("sess-gate");
            let reader_names = names_value.clone();
            bound.bind_tool_names(move || reader_names.clone());
            assert_eq!(fixed.available_tool_names(), bound.available_tool_names());
            assert_eq!(
                fixed.session_search_available(),
                bound.session_search_available()
            );
        }
    }

    #[test]
    fn a_failing_reader_is_unknown_and_keeps_the_pointers() {
        let mut state = ContextCompressorState::new("sess-gate");
        state.bind_fallible_tool_names(|| Err(ToolNameReadError::new("registry unavailable")));
        assert!(state.available_tool_names().is_none());
        assert!(state.session_search_available());
        let footer = state.regate_recovery_text(&build_recovery_footer("sess-gate", 3, false));
        assert!(footer.contains(SESSION_SEARCH_TOOL));
        assert_eq!(footer_counts(&footer), vec![3]);
    }

    #[test]
    fn a_toolset_change_after_binding_is_read_live() {
        let current = Arc::new(std::sync::Mutex::new(names(&[
            "terminal",
            SESSION_SEARCH_TOOL,
        ])));
        let mut state = ContextCompressorState::new("sess-gate");
        let observed = Arc::clone(&current);
        state.bind_tool_names(move || Some(observed.lock().ok()?.clone()));
        assert!(state.session_search_available());
        *current.lock().expect("toolset lock") = names(&["terminal"]);
        assert!(!state.session_search_available());
        *current.lock().expect("toolset lock") = names(&["terminal", SESSION_SEARCH_TOOL]);
        assert!(state.session_search_available());
    }

    #[test]
    fn bridge_reaches_deferred_tools_only_when_the_bridge_is_direct() {
        let direct = names(&["file", "terminal", TOOL_CALL_BRIDGE]);
        let deferred = names(&[SESSION_SEARCH_TOOL]);
        let bridged = CallableToolset::for_agent(direct.clone(), deferred.clone());
        assert!(bridged.session_search_available());
        assert!(bridged.contains(SESSION_SEARCH_TOOL));

        let no_bridge =
            CallableToolset::for_agent(names(&["file", "terminal"]), names(&[SESSION_SEARCH_TOOL]));
        assert!(!no_bridge.session_search_available());
        assert!(!no_bridge.contains(SESSION_SEARCH_TOOL));

        let direct_tool = CallableToolset::for_agent(
            names(&["file", "terminal", SESSION_SEARCH_TOOL]),
            BTreeSet::new(),
        );
        assert!(direct_tool.session_search_available());
    }

    #[test]
    fn recovery_footer_without_a_session_is_empty_and_keeps_the_count_without_the_tool() {
        assert_eq!(build_recovery_footer("", 4, true), "");
        let plain = build_recovery_footer("sess-a", 4, false);
        assert!(plain.contains("4 compacted message(s) remain fully preserved"));
        assert!(!plain.contains(SESSION_SEARCH_TOOL));
        let searchable = build_recovery_footer("sess-a", 4, true);
        assert!(searchable.contains("session_id='sess-a'"));
        assert_eq!(searchable, build_recovery_footer("sess-a", 4, true));
    }

    #[test]
    fn anchor_index_ranks_by_frequency_then_recency_and_gates_every_trailer() {
        let text = "Fix PR #1234 in /tmp/proj/main.py. PR #1234. PR #777. \
                    commit 0123456789abcdef. /tmp/proj/main.py.";
        let searchable = build_anchor_index(text, true);
        assert!(searchable.contains("#1234(x2)"));
        assert!(searchable.contains("session_search query anchors"));
        let first = searchable.find("#1234(x2)").expect("first rank");
        let second = searchable.find("#777").expect("second rank");
        assert!(first < second);

        let plain = gate_anchor_trailer(&searchable, false);
        assert!(!plain.contains(SESSION_SEARCH_TOOL));
        assert!(plain.contains("use these verbatim.)"));
        let widened = gate_anchor_trailer(&plain, true);
        assert!(widened.contains(SESSION_SEARCH_TOOL));
        assert!(!widened.contains("use these verbatim.)"));
        let mixed = format!("{} {}", anchor_trailer(false), anchor_trailer(true));
        let narrowed = gate_anchor_trailer(&mixed, false);
        assert_eq!(narrowed.matches(SESSION_SEARCH_TOOL).count(), 0);
        assert_eq!(narrowed.matches("use these verbatim.)").count(), 2);
    }

    #[test]
    fn stripping_multiple_footers_keeps_the_last_count_and_surrounding_sections() {
        let text = format!(
            "Summary\n{}\n## First Gap\nBody one\n{}\n## Second Gap\nBody two\n{}",
            build_recovery_footer("sess-a", 2, true),
            build_recovery_footer("sess-a", 5, false),
            build_recovery_footer("sess-a", 9, true),
        );
        let (stripped, count) = strip_recovery_footer(&text);
        assert_eq!(count, Some(9));
        assert!(!stripped.contains(LEAN_RECOVERY_HEADING));
        assert!(stripped.contains("## First Gap"));
        assert!(stripped.contains("## Second Gap"));
        assert!(!stripped.contains(SESSION_SEARCH_TOOL));
    }

    #[test]
    fn prepared_summary_adoption_follows_the_tools_now_and_keeps_the_region_count() {
        for (prepared_with, consumed_with) in [(true, false), (false, true)] {
            let prepared = format!(
                "## Goal\nShip it.\n{}",
                build_recovery_footer("sess-gate", 11, prepared_with)
            );
            let mut previous = format!(
                "Earlier summary\n{}{}",
                build_anchor_index("Fix PR #4321 in /tmp/proj/main.rs", prepared_with),
                build_recovery_footer("sess-gate", 4, prepared_with)
            );
            let adopted =
                adopt_prepared_summary(&prepared, &mut previous, "sess-gate", consumed_with);
            assert_recovery_text(&adopted, consumed_with);
            assert_eq!(footer_counts(&adopted), vec![11]);
            assert_eq!(footer_counts(&previous), Vec::<usize>::new());
            assert_eq!(previous.contains(SESSION_SEARCH_TOOL), consumed_with);
        }
    }

    #[test]
    fn repeated_summary_text_gets_this_regions_footer_and_gated_anchor_trailer() {
        for (first_with, then_with) in [(true, false), (false, true)] {
            let earlier = format!(
                "Earlier body\n{}{}",
                build_anchor_index("Fix PR #4321 in /tmp/proj/main.rs", first_with),
                build_recovery_footer("sess-gate", 6, first_with)
            );
            let repeated = format!("{earlier}\nNew work happened.");
            let carried = carried_previous_summary(&repeated, then_with);
            assert_eq!(carried.contains(SESSION_SEARCH_TOOL), then_with);
            assert_eq!(footer_counts(&carried), Vec::<usize>::new());

            let regated = regate_recovery_text(&repeated, "sess-gate", then_with);
            assert_recovery_text(&regated, then_with);
            assert_eq!(footer_counts(&regated), vec![6]);
        }
    }

    #[test]
    fn regated_stub_changes_only_the_hint_in_both_directions() {
        for (first_with, then_with) in [(true, false), (false, true)] {
            let stub = lean_recovery_stub_gated(
                "terminal",
                2_000,
                if first_with { "sess-gate" } else { "" },
                first_with,
            );
            let content = format!("{stub} [archive: /tmp/proj/output.txt]");
            let refreshed = regate_demoted_stub(&content, "sess-gate", then_with);
            assert_eq!(refreshed.contains(SESSION_SEARCH_TOOL), then_with);
            assert!(refreshed.contains("2,000 chars preserved in session history."));
            assert!(refreshed.contains("[archive: /tmp/proj/output.txt]"));
            let without_hint = |text: &str| {
                RECOVERY_HINT_REGEX
                    .as_ref()
                    .expect("hint regex")
                    .replace_all(text, "")
                    .into_owned()
            };
            assert_eq!(without_hint(&refreshed), without_hint(&content));
        }
    }

    #[test]
    fn regating_ignores_non_stubs_long_stubs_and_malformed_text() {
        let ordinary = "Recover with session_search(query=...) later.";
        assert_eq!(regate_demoted_stub(ordinary, "sess", false), ordinary);
        let long = format!(
            "[terminal output demoted at compaction \u{2014} 1,000 chars preserved in session history.{}]",
            "x".repeat(MAX_REGATED_STUB_BYTES)
        );
        assert_eq!(regate_demoted_stub(&long, "sess", false), long);
        assert_eq!(regate_demoted_stub("", "sess", true), "");
    }

    #[test]
    fn full_regated_summary_never_mentions_the_tool_without_it() {
        for names_value in sample_names() {
            let state = state_with(names_value.clone());
            let allowed = names_value
                .as_ref()
                .is_none_or(|set| set.contains(SESSION_SEARCH_TOOL));
            let body = format!(
                "## Goal\nDo work.\n{}{}",
                build_anchor_index("Fix /tmp/proj/main.py #1234", true),
                build_recovery_footer("sess-gate", 12, true)
            );
            let regated = state.regate_recovery_text(&body);
            assert_recovery_text(&regated, allowed);
            assert_eq!(footer_counts(&regated), vec![12]);
        }
    }
}
