//! Skill state across compaction: which `skill_view` loads a compacted slice loses,
//! restoring the `[SKILL_PRUNED: ...]` markers a summarizer dropped, and which skill
//! bodies the Phase-1 prune must protect. The module also owns the deterministic
//! lean-tail summary vocabulary (verbatim-user and recovery headings, tail token
//! bounds) and the session-history recovery footer.
//!
//! Ported from upstream `agent/compaction/skills.py` (and the `context_compressor_*`
//! helpers it composes) into pure, fail-closed Rust. Every routine here is a total
//! function over in-memory transcripts: nothing is persisted, no clock is read, and no
//! input can panic the scanner. The canonical prune marker is emitted and matched by
//! the one [`skill_pruned_marker`] helper so emit sites and presence checks cannot
//! drift apart.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::LazyLock;

use hermes_core::{Message, Role, SecretScope, is_outcome_stub, unfinished_outcome};
use hermes_security::Redactor;
use regex::Regex;
use serde_json::Value;

/// Canonical prefix of a pruned-skill marker, matching the upstream
/// `SKILL_PRUNED_MARKER_PREFIX`. [`skill_pruned_marker`] and the extraction scanner
/// share this prefix verbatim so emit sites and presence checks cannot drift.
pub const SKILL_PRUNED_MARKER_PREFIX: &str = "[SKILL_PRUNED:";
/// Heading of the section [`reinject_pruned_skill_markers`] appends when it restores
/// markers a summarizer dropped.
pub const PRUNED_SKILLS_SECTION_HEADING: &str = "## Pruned Skills";
/// Heading of the task snapshot section a summary carries.
pub const HISTORICAL_TASK_HEADING: &str = "## Historical Task Snapshot";
/// Lean tail never claims fewer tokens than this floor, so small models stay workable.
pub const LEAN_TAIL_FLOOR_TOKENS: usize = 10_000;
/// Lean tail never claims more tokens than this cap, however large the window is.
pub const LEAN_TAIL_CAP_TOKENS: usize = 25_000;
/// Hard share of the context window the verbatim tail may occupy, applied after the
/// floor and cap formulas.
pub const TAIL_MAX_CONTEXT_FRACTION: f64 = 0.20;
/// Newest-first budget (chars) for the verbatim user-message section of a lean tail.
pub const LEAN_USER_MESSAGES_BUDGET_CHARS: usize = 24_000;
/// Per-message cap (chars) for a single verbatim user quote in the lean tail.
pub const LEAN_USER_MESSAGE_MAX_CHARS: usize = 4_000;
/// Heading of the verbatim user-message section of a lean tail.
pub const LEAN_USER_MESSAGES_HEADING: &str = "## User Messages (verbatim, newest first)";
/// Heading of the session-history recovery footer.
pub const LEAN_RECOVERY_HEADING: &str = "## Context Recovery";
/// Heading of the detailed session-log section produced alongside the summary.
pub const LEAN_SESSION_LOG_HEADING: &str = "## Detailed Session Log (oldest first)";
/// Message-count recency window (distinct from the token tail boundary) in which a
/// just-loaded `skill_view` body must survive the Phase-1 prune.
pub const SKILL_PRUNE_RECENT_WINDOW: usize = 10;

/// One `skill_view` tool call that names a skill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillViewCall {
    /// Index of the assistant message that carries the call.
    pub message_index: usize,
    /// Provider-assigned tool-call id. May be empty for a malformed historical call.
    pub tool_call_id: String,
    /// The skill the call loads.
    pub skill_name: String,
}

/// Most bytes scanned for a single pruned-marker name before the marker is treated as
/// over-long and skipped. Bounds the extraction scan against pathological input.
const MAX_PRUNED_MARKER_NAME_BYTES: usize = 256;
/// Most bytes scanned after `[SKILL_PRUNED:` for its closing `]` before the marker is
/// treated as unterminated. Covers the standard marker prose plus a maximal skill name.
const MAX_PRUNED_MARKER_SCAN_BYTES: usize = MAX_PRUNED_MARKER_NAME_BYTES + 512;
/// Clause inside an upstream prune marker that introduces the quoted skill name.
const PRUNED_RELOAD_PREFIX: &str = "reload with skill_view(name='";
/// Maximum prune markers one summary may carry, matching the upstream
/// `_MAX_PRUNED_SKILL_MARKERS` cap the fallback summary path applies to its
/// ghosted-name list before restoring markers.
pub const MAX_PRUNED_SKILL_MARKERS: usize = 20;
/// Name of the tool that loads a skill body.
const SKILL_VIEW_TOOL: &str = "skill_view";
/// Opening text of a `/skill` invocation scaffold (single skill or bundle).
const SKILL_INVOCATION_PREFIX: &str = "[IMPORTANT: The user has invoked the ";
/// Opening text of the auto-load scaffold.
const AUTO_LOAD_PREFIX: &str = "[IMPORTANT: The \"";
/// Text that follows the quoted skill name in an auto-load scaffold.
const AUTO_LOAD_TRAILER: &str = " skill is auto-loaded. Follow its instructions for this session.]";
/// Text that closes a single-skill invocation scaffold's header line. Only a complete
/// activation header counts, so typed text that merely starts like one is not a load.
const SINGLE_SKILL_MARKER: &str = "The full skill content is loaded below.]";
/// Marker in a bundle scaffold's first line that identifies a bundled invocation.
const BUNDLE_MARKER: &str = " skill bundle,";
/// Line prefix that lists the skills loaded by a bundle scaffold.
const BUNDLE_SKILLS_PREFIX: &str = "Skills loaded: ";
/// Opening tag of an inline skill block: `<skill name="...">`.
const SKILL_TAG_OPEN: &str = "<skill name=\"";
/// Opening tag of the workspace's inline skill block: `<skill_context name="...">`.
const SKILL_CONTEXT_TAG_OPEN: &str = "<skill_context name=\"";
/// Prefix of an explicit loaded-skill marker: `[Loaded skill: ...]`.
const LOADED_SKILL_PREFIX: &str = "[Loaded skill: ";
/// Maximum distinct non-recent skill names checked against tail user text.
const MAX_PROTECTED_SKILL_CANDIDATES: usize = 256;
/// Maximum total bytes of tail user text lowered and scanned for skill mentions.
const MAX_TAIL_USER_SCAN_BYTES: usize = 512 * 1024;
/// Upstream demotion-stub signature, anchored at the start of the content. The
/// `\u{2014}` escape is deliberate so this source contains no literal U+2014 byte.
const DEMOTED_STUB_PATTERN: &str = r"^\[[^\s\]]* output demoted at compaction \u{2014} [\d,]+ chars preserved in session history\.";
/// Compiled demotion-stub signature; `None` only if the constant pattern is invalid.
static DEMOTED_STUB_REGEX: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(DEMOTED_STUB_PATTERN).ok());

/// Every `skill_view` call that names a skill, in transcript order.
///
/// Only assistant messages carry tool calls, and only a call whose arguments name a
/// non-empty skill is reported. The tool-call id is preserved as-is (including an
/// empty id) so callers can pair results back to their call.
#[must_use]
pub fn skill_view_calls(messages: &[Message]) -> Vec<SkillViewCall> {
    let mut calls = Vec::new();
    for (message_index, message) in messages.iter().enumerate() {
        if message.role != Role::Assistant {
            continue;
        }
        for call in &message.tool_calls {
            if call.name != SKILL_VIEW_TOOL {
                continue;
            }
            let Some(skill_name) = skill_name_from_arguments(&call.arguments) else {
                continue;
            };
            calls.push(SkillViewCall {
                message_index,
                tool_call_id: call.id.clone(),
                skill_name,
            });
        }
    }
    calls
}

/// Map each `skill_view` tool-call id to the skill name it loaded.
///
/// A later call reusing an id overwrites the earlier mapping, matching the dict
/// comprehension the upstream implementation builds.
#[must_use]
pub fn skill_view_names_by_call_id(messages: &[Message]) -> BTreeMap<String, String> {
    let mut by_call_id = BTreeMap::new();
    for call in skill_view_calls(messages) {
        by_call_id.insert(call.tool_call_id, call.skill_name);
    }
    by_call_id
}

/// `(message_index, skill_name)` for every `skill_view` tool call, in transcript order.
#[must_use]
pub fn skill_view_call_sites(messages: &[Message]) -> Vec<(usize, String)> {
    skill_view_calls(messages)
        .into_iter()
        .map(|call| (call.message_index, call.skill_name))
        .collect()
}

/// The canonical prune marker for `skill_name`, matching the upstream
/// `SKILL_PRUNED_MARKER_PREFIX` grammar, shared by every emit and check site.
#[must_use]
pub fn skill_pruned_marker(skill_name: &str) -> String {
    format!(
        "{SKILL_PRUNED_MARKER_PREFIX} content lost in compression; reload with skill_view(name='{skill_name}')]"
    )
}

/// Skill names referenced by upstream prune markers in `text`, deduplicated first-seen.
///
/// A marker is `[SKILL_PRUNED:` up to the next `]` and must contain the upstream
/// `reload with skill_view(name='<name>')` clause. The scan is a single bounded
/// UTF-8-safe pass: markers without a closing bracket within
/// `MAX_PRUNED_MARKER_SCAN_BYTES`, without the reload clause, or with a name outside
/// `1..=MAX_PRUNED_MARKER_NAME_BYTES` are skipped rather than scanning unboundedly.
#[must_use]
pub fn extract_pruned_skill_names(text: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut seen = HashSet::new();
    let mut search_from = 0_usize;
    while let Some(relative) = text[search_from..].find(SKILL_PRUNED_MARKER_PREFIX) {
        let marker_start = search_from + relative;
        let content_start = marker_start + SKILL_PRUNED_MARKER_PREFIX.len();
        let Some(closing) = find_bounded_marker_end(text, content_start) else {
            search_from = content_start;
            continue;
        };
        let Some(name) = extract_marker_skill_name(&text[content_start..closing]) else {
            search_from = content_start;
            continue;
        };
        if seen.insert(name.to_owned()) {
            names.push(name.to_owned());
        }
        search_from = closing + 1;
    }
    names
}

/// Find the closing `]` of a prune marker starting at `start`, bounded so an
/// unterminated marker cannot force an unbounded scan. Returns its byte offset.
fn find_bounded_marker_end(text: &str, start: usize) -> Option<usize> {
    let tail = text.get(start..)?;
    let mut scanned = 0_usize;
    for (offset, ch) in tail.char_indices() {
        if ch == ']' {
            return Some(start + offset);
        }
        scanned = scanned.saturating_add(ch.len_utf8());
        if scanned > MAX_PRUNED_MARKER_SCAN_BYTES {
            return None;
        }
    }
    None
}

/// Extract the bounded skill name from the upstream `reload with skill_view(name='...')`
/// clause inside one prune marker's body.
fn extract_marker_skill_name(inner: &str) -> Option<&str> {
    locate_marker_skill_name(inner).map(|(name, _)| name)
}

/// Locate the bounded skill name inside one prune marker's body, with the byte
/// offset just past the `')` that closes the reload clause.
fn locate_marker_skill_name(inner: &str) -> Option<(&str, usize)> {
    let mut search_from = 0_usize;
    while let Some(relative) = inner[search_from..].find(PRUNED_RELOAD_PREFIX) {
        let name_start = search_from + relative + PRUNED_RELOAD_PREFIX.len();
        let after = &inner[name_start..];
        let quote_end = after.find('\'')?;
        let name = &after[..quote_end];
        let closed = after.as_bytes().get(quote_end + 1) == Some(&b')');
        if closed && !name.is_empty() && name.len() <= MAX_PRUNED_MARKER_NAME_BYTES {
            return Some((name, name_start + quote_end + 2));
        }
        search_from = name_start;
    }
    None
}

/// Whether a `skill_view` result loaded nothing: an unfinished/failed tool outcome, a
/// raw failure payload, a leading `Error:` / `[error]` notice, an outcome stub, or a
/// `[skill_view] ... FAILED` style header.
///
/// A JSON object counts as failed when it carries `success: false` or an `error` field
/// that is present and is not null, not `false`, and not an empty or whitespace-only
/// string. Anything that is not shaped like a failure is not failed, so a successful
/// body is never mistaken for one.
#[must_use]
pub fn is_skill_view_failed(content: &str) -> bool {
    if unfinished_outcome(SKILL_VIEW_TOOL, content, None).is_some() || is_outcome_stub(content) {
        return true;
    }
    let trimmed = content.trim_start();
    for prefix in ["error executing tool:", "error:", "[error]"] {
        if starts_with_ascii_case_insensitive(trimmed, prefix) {
            return true;
        }
    }
    if content.starts_with("[skill_view] ") {
        let header = skill_view_header(content);
        for label in [" INTERRUPTED", " CANCELLED", " TIMED OUT", " FAILED"] {
            if header.contains(label) {
                return true;
            }
        }
    }
    if !trimmed.starts_with('{') {
        return false;
    }
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed) else {
        return false;
    };
    if map.get("success").and_then(Value::as_bool) == Some(false) {
        return true;
    }
    if let Some(error) = map.get("error")
        && json_error_is_failure(error)
    {
        return true;
    }
    false
}

/// Whether `text` starts with `prefix`, ignoring ASCII case. Returns `false` when the
/// prefix would split a multi-byte character.
fn starts_with_ascii_case_insensitive(text: &str, prefix: &str) -> bool {
    text.get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

/// First line of a `[skill_view] ` result, truncated before the ` (stats)` suffix so
/// outcome verdicts in the body cannot be mistaken for header failures.
fn skill_view_header(content: &str) -> &str {
    let first_line = content.lines().next().unwrap_or(content);
    first_line
        .split_once(" (")
        .map_or(first_line, |(header, _)| header)
}

/// Whether a present JSON `error` field represents a failure.
fn json_error_is_failure(error: &Value) -> bool {
    match error {
        Value::Null | Value::Bool(false) => false,
        Value::String(text) => !text.trim().is_empty(),
        _ => true,
    }
}

/// Whether `text` is a lean-tail demotion stub or an archive pointer rather than a real
/// tool body. Matched by signature so a demoted row is never recounted as loaded skill
/// content on a later pass.
#[must_use]
pub fn is_demoted_stub(text: &str) -> bool {
    if crate::compressor::has_archive_pointer(text) {
        return true;
    }
    if text.len() >= 1_000 {
        return false;
    }
    DEMOTED_STUB_REGEX
        .as_ref()
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(text))
}

/// Skill names a `/skill` invocation, an auto-load scaffold, an inline skill tag, or an
/// explicit loaded marker carries in `text`, deduplicated first-seen in document order.
///
/// Recognized shapes:
/// - an auto-load scaffold anchored at the head of the message, extracting every
///   `[IMPORTANT: The "..." skill is auto-loaded. Follow its instructions for this
///   session.]` occurrence;
/// - a bundle/stacked invocation scaffold whose first line contains ` skill bundle,`
///   and whose `Skills loaded: a, b` line lists comma-separated skill names;
/// - a single-skill invocation scaffold at the head of the message (only a complete
///   activation header counts, so typed text that merely starts like one is ignored);
/// - `<skill_context name="...">` and `<skill name="...">` tags;
/// - `[Loaded skill: ...]` markers.
#[must_use]
pub fn extract_scaffold_skill_names(text: &str) -> Vec<String> {
    let mut found: Vec<(usize, String)> = Vec::new();

    if text.starts_with(AUTO_LOAD_PREFIX) {
        let mut from = 0_usize;
        while let Some(relative) = text[from..].find(AUTO_LOAD_PREFIX) {
            let start = from + relative;
            let after = &text[start + AUTO_LOAD_PREFIX.len()..];
            let Some(quote_end) = after.find('"') else {
                break;
            };
            let name = &after[..quote_end];
            let trailer_start = quote_end + 1;
            if after[trailer_start..].starts_with(AUTO_LOAD_TRAILER) {
                found.push((start, name.to_owned()));
                from = start + AUTO_LOAD_PREFIX.len() + trailer_start + AUTO_LOAD_TRAILER.len();
            } else {
                from = start + AUTO_LOAD_PREFIX.len();
            }
        }
    }

    if let Some(rest) = text.strip_prefix(SKILL_INVOCATION_PREFIX) {
        let first_line = text.lines().next().unwrap_or(text);
        if first_line.ends_with(SINGLE_SKILL_MARKER)
            && let Some(quoted) = rest.strip_prefix('"')
            && let Some(quote_end) = quoted.find('"')
        {
            found.push((0, quoted[..quote_end].to_owned()));
        }
        if first_line.contains(BUNDLE_MARKER) {
            collect_bundle_skill_names(text, &mut found);
        }
    }

    for open in [SKILL_CONTEXT_TAG_OPEN, SKILL_TAG_OPEN] {
        let mut from = 0_usize;
        while let Some(relative) = text[from..].find(open) {
            let start = from + relative;
            let after = &text[start + open.len()..];
            let Some(quote_end) = after.find('"') else {
                break;
            };
            found.push((start, after[..quote_end].to_owned()));
            from = start + open.len() + quote_end + 1;
        }
    }

    let mut from = 0_usize;
    while let Some(relative) = text[from..].find(LOADED_SKILL_PREFIX) {
        let start = from + relative;
        let after = &text[start + LOADED_SKILL_PREFIX.len()..];
        let Some(bracket_end) = after.find(']') else {
            break;
        };
        found.push((start, after[..bracket_end].to_owned()));
        from = start + LOADED_SKILL_PREFIX.len() + bracket_end + 1;
    }

    found.sort_by_key(|(position, _)| *position);
    let mut names = Vec::new();
    let mut seen = HashSet::new();
    for (_, name) in found {
        let name = name.trim();
        if !name.is_empty() && seen.insert(name.to_owned()) {
            names.push(name.to_owned());
        }
    }
    names
}

/// Collect skill names from every `Skills loaded: a, b` line of a bundle scaffold.
fn collect_bundle_skill_names(text: &str, found: &mut Vec<(usize, String)>) {
    let mut from = 0_usize;
    while let Some(relative) = text[from..].find(BUNDLE_SKILLS_PREFIX) {
        let start = from + relative;
        let at_line_start = start == 0 || text.as_bytes().get(start - 1) == Some(&b'\n');
        let after = &text[start + BUNDLE_SKILLS_PREFIX.len()..];
        let line = after.split('\n').next().unwrap_or(after);
        let line = line.strip_suffix('\r').unwrap_or(line);
        if at_line_start && !line.is_empty() {
            for name in line.split(',') {
                let name = name.trim();
                if !name.is_empty() {
                    found.push((start, name.to_owned()));
                }
            }
        }
        from = start + BUNDLE_SKILLS_PREFIX.len();
    }
}

/// Skills about to be lost in compaction, whatever their size: skills marked or plain
/// `skill_view` stubs reference, raw `skill_view` bodies, and skills a `/skill`, tag or
/// loaded-marker turn carried inline.
///
/// Failed and demoted `skill_view` results contribute nothing, and the result is
/// deduplicated first-seen with empty names dropped.
#[must_use]
pub fn collect_ghosted_skill_names(messages: &[Message]) -> Vec<String> {
    let skill_by_call_id = skill_view_names_by_call_id(messages);
    let mut collected: Vec<String> = Vec::new();
    for message in messages {
        let text = message.content.as_str();
        collected.extend(extract_pruned_skill_names(text));
        match message.role {
            Role::User => collected.extend(extract_scaffold_skill_names(text)),
            Role::Tool => {
                if !is_skill_view_failed(text) && !is_demoted_stub(text) {
                    let call_id = message.tool_call_id.as_deref().unwrap_or("");
                    if let Some(skill) = skill_by_call_id.get(call_id) {
                        collected.push(skill.clone());
                    }
                }
            }
            Role::System | Role::Assistant => {}
        }
    }
    let mut names = Vec::new();
    let mut seen = HashSet::new();
    for name in collected {
        if name.is_empty() {
            continue;
        }
        if seen.insert(name.clone()) {
            names.push(name);
        }
    }
    names
}

/// One recognized prune marker found in a summary.
struct MarkerSpan<'a> {
    /// Skill the marker names.
    name: &'a str,
    /// Byte offset just past the marker: past the closing `]` when one
    /// follows the reload clause, else past the trailing text on the
    /// marker's opening line.
    end: usize,
}

/// Locate the recognized marker whose prefix ends at `content_start`, bounded
/// like the extraction scan.
///
/// A closed marker is recognized exactly as the extraction scanner reads it.
/// A paraphrase that lost its closing `]` is recognized too when its reload
/// clause stands on the marker's opening line, so it canonicalizes and
/// dedupes like a closed marker.
fn marker_span_after(text: &str, content_start: usize) -> Option<MarkerSpan<'_>> {
    closed_marker_span(text, content_start).or_else(|| unclosed_marker_span(text, content_start))
}

/// The span of a marker closed by the first `]` within the scan budget.
fn closed_marker_span(text: &str, content_start: usize) -> Option<MarkerSpan<'_>> {
    let closing = find_bounded_marker_end(text, content_start)?;
    let inner = &text[content_start..closing];
    let (name, clause_end) = locate_marker_skill_name(inner)?;
    let clause_end = content_start + clause_end;
    let tail = text.get(clause_end..)?;
    let stop = tail.find([']', '\n']).unwrap_or(tail.len());
    let close_bracket = tail[stop..].starts_with(']').then_some(clause_end + stop);
    let end = close_bracket.map_or(clause_end, |at| at + 1);
    Some(MarkerSpan { name, end })
}

/// The span of an unclosed paraphrase whose reload clause stands on the
/// marker's opening line: the clause scan is bounded by
/// `MAX_PRUNED_MARKER_SCAN_BYTES`, stops at the newline and at the next
/// marker's prefix, and the span consumes the trailing text up to an
/// optional `]`.
fn unclosed_marker_span(text: &str, content_start: usize) -> Option<MarkerSpan<'_>> {
    let tail = text.get(content_start..)?;
    let bound = unclosed_clause_bound(tail);
    let inner = tail.get(..bound)?;
    let (name, clause_end) = locate_marker_skill_name(inner)?;
    let clause_end = content_start + clause_end;
    let after = text.get(clause_end..)?;
    let stop = after.find([']', '\n']).unwrap_or(after.len()).min(
        after
            .find(SKILL_PRUNED_MARKER_PREFIX)
            .unwrap_or(after.len()),
    );
    let end = if after[stop..].starts_with(']') {
        clause_end + stop + 1
    } else {
        clause_end + stop
    };
    Some(MarkerSpan { name, end })
}

/// How far the unclosed clause scan may reach into `tail`: the marker's
/// opening line, the next marker's prefix, and the shared scan budget,
/// whichever comes first, then back to a char boundary.
fn unclosed_clause_bound(tail: &str) -> usize {
    let line_end = tail.find('\n').unwrap_or(tail.len());
    let next_prefix = tail.find(SKILL_PRUNED_MARKER_PREFIX).unwrap_or(tail.len());
    let mut bound = line_end.min(next_prefix).min(MAX_PRUNED_MARKER_SCAN_BYTES);
    while !tail.is_char_boundary(bound) {
        bound -= 1;
    }
    bound
}

/// Leave one canonical prune marker per skill in `text`.
///
/// The first recognized marker of each skill (a paraphrase included) becomes
/// the canonical one; every later one is dropped together with the single
/// space joining it to a stub line, so the line itself stays intact. A summary
/// that folds several loads of one skill (one stub per load, or a previous
/// summary's marker beside a fresh stub) names that skill once. Unrecognized
/// marker shapes are left untouched.
#[must_use]
pub fn dedupe_pruned_skill_markers(text: &str) -> String {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut out = String::with_capacity(text.len());
    let mut copied_up_to = 0_usize;
    let mut search_from = 0_usize;
    while let Some(relative) = text[search_from..].find(SKILL_PRUNED_MARKER_PREFIX) {
        let marker_start = search_from + relative;
        let content_start = marker_start + SKILL_PRUNED_MARKER_PREFIX.len();
        let Some(span) = marker_span_after(text, content_start) else {
            search_from = content_start;
            continue;
        };
        let span_end = span.end;
        search_from = span_end;
        // A recognized span always ends past its own marker start, and
        // `search_from` never runs behind `copied_up_to`, so `span_end >=
        // marker_start` and `marker_start >= copied_up_to` hold here. The
        // space join may only reach back into text that has not been copied
        // yet: two unclosed paraphrases sharing one line otherwise leave the
        // second marker's opening inside the first span, and joining on the
        // space the first span consumed would slice behind `copied_up_to`.
        let joined = marker_start > copied_up_to && text.as_bytes()[marker_start - 1] == b' ';
        let span_start = if joined {
            marker_start - 1
        } else {
            marker_start
        };
        out.push_str(&text[copied_up_to..span_start]);
        if seen.insert(span.name) {
            if joined {
                out.push(' ');
            }
            out.push_str(&skill_pruned_marker(span.name));
        }
        copied_up_to = span_end;
    }
    out.push_str(&text[copied_up_to..]);
    out
}

/// Ground the historical task snapshot of a summary body before its prune
/// markers are settled.
///
/// `snapshot` is the transcript-derived task snapshot. The first
/// `## Historical Task Snapshot` (or the legacy `## Active Task`) section is
/// replaced whole and every later one is dropped, because a summarizer that
/// emits both headings would otherwise leave a second, undisclaimed task
/// section. A body without a task section gets one ahead of everything else.
///
/// `None` means no request of the compacted turns and no carried task grounds
/// the snapshot, so every task section already in `body` is stale: it is a
/// summarizer paraphrase, a quoted heading, or the echo of an earlier task,
/// and [`strip_historical_task_snapshots`] removes each one whole.
#[must_use]
pub fn ground_historical_task_snapshot(body: &str, snapshot: Option<&str>) -> String {
    let Some(snapshot) = snapshot else {
        return strip_historical_task_snapshots(body);
    };
    let replacement = format!("{HISTORICAL_TASK_HEADING}\n{snapshot}\n\n");
    let mut out = String::with_capacity(body.len() + replacement.len());
    let mut copied_up_to = 0_usize;
    let mut grounded = false;
    while let Some(section) = task_snapshot_section(&body[copied_up_to..]) {
        let start = copied_up_to + section.start;
        out.push_str(&body[copied_up_to..start]);
        if !grounded {
            out.push_str(&replacement);
            grounded = true;
        }
        copied_up_to += section.end;
    }
    out.push_str(&body[copied_up_to..]);
    if grounded {
        return out.trim().to_owned();
    }
    format!("{replacement}{out}").trim().to_owned()
}

/// Remove every task snapshot section from `body`.
///
/// A section no transcript-derived snapshot replaces is stale, so the whole
/// section (its heading and the body up to the next `## ` heading) is dropped
/// and the text around it is kept. The result never opens or closes on
/// whitespace a removed section left behind.
#[must_use]
pub fn strip_historical_task_snapshots(body: &str) -> String {
    let mut out = String::with_capacity(body.len());
    let mut copied_up_to = 0_usize;
    while let Some(section) = task_snapshot_section(&body[copied_up_to..]) {
        out.push_str(&body[copied_up_to..copied_up_to + section.start]);
        copied_up_to += section.end;
    }
    out.push_str(&body[copied_up_to..]);
    out.trim().to_owned()
}

/// Byte range, relative to `text`, of the first task snapshot section in it.
///
/// A section opens with a heading line (`## Historical Task Snapshot` or the
/// legacy `## Active Task`, then whitespace up to and including a newline) and
/// runs lazily to the next line that opens a `## ` heading or to the end of
/// the text.
fn task_snapshot_section(text: &str) -> Option<std::ops::Range<usize>> {
    let mut line_start = 0_usize;
    let mut body_start = None;
    for line in text.split_inclusive('\n') {
        let Some(heading_len) = TASK_SNAPSHOT_HEADINGS
            .iter()
            .find(|heading| line.trim_end().starts_with(*heading))
            .map(|heading| heading.len())
        else {
            line_start += line.len();
            continue;
        };
        if line[heading_len..].trim().is_empty() && line.ends_with('\n') {
            let heading_end = line_start + heading_len;
            let whitespace_end = text[heading_end..]
                .find(|ch: char| !ch.is_whitespace())
                .map_or(text.len(), |offset| heading_end + offset);
            let last_newline = text[..whitespace_end].rfind('\n')?;
            body_start = Some(last_newline + 1);
            break;
        }
        // A heading-like line with trailing text opens no section: keep
        // scanning, the way the upstream section regex does.
        line_start += line.len();
    }
    let body_start = body_start?;
    let tail = &text[body_start..];
    let end = if tail.starts_with("## ") {
        body_start
    } else {
        tail.match_indices("\n## ")
            .next()
            .map_or(text.len(), |(offset, _)| body_start + offset + 1)
    };
    Some(line_start..end)
}

/// Whether `body` carries a task snapshot section.
///
/// Grounding writes the snapshot into a section the body already holds
/// ([`task_snapshot_section`]). A summary that never carried one is given
/// none, so a fresh body never grows a task heading nobody asked for, while
/// a stale section is still replaced or stripped wherever it stands.
pub(crate) fn has_task_snapshot_section(body: &str) -> bool {
    task_snapshot_section(body).is_some()
}

/// Headings that open a task snapshot section, canonical first.
const TASK_SNAPSHOT_HEADINGS: [&str; 2] = [HISTORICAL_TASK_HEADING, "## Active Task"];

/// Leave one canonical prune marker per skill after the task snapshot of a
/// summary body was grounded.
///
/// Grounding replaces the whole snapshot section, so a marker the dedup kept
/// only because it stood inside it would be lost. Ground first, then dedup and
/// restore, so the marker that survives is one the grounded body still holds.
///
/// `secrets` is the scope every text here is redacted against: the snapshot
/// before it is written into the section, and (through
/// [`reinject_pruned_skill_markers`]) each skill name before its marker is
/// built and the restored block before it is appended.
#[must_use]
pub fn ground_and_reinject_pruned_skill_markers(
    body: &str,
    snapshot: Option<&str>,
    skill_names: &[String],
    secrets: Option<&SecretScope>,
) -> String {
    let snapshot = snapshot.map(|snapshot| Redactor::redact_text(snapshot, secrets));
    reinject_pruned_skill_markers(
        &ground_historical_task_snapshot(body, snapshot.as_deref()),
        skill_names,
        secrets,
    )
}

/// Deterministically restore prune markers the summarizer dropped.
///
/// Exactly one canonical marker is left per skill: repeats (one stub per load
/// of the same skill, or an echoed previous summary) and paraphrases are
/// normalized by [`dedupe_pruned_skill_markers`] before the missing ones are
/// restored. Non-empty, first-seen-deduplicated names contribute a marker only
/// when neither the marker built from the name as collected nor the one built
/// from its redacted form is already present in `summary`, so the transform is
/// an exact fixpoint. Each name is redacted against `secrets` before its
/// marker is built: a skill name is attacker-influenced text (a tool-call
/// argument, a scaffold quote, or a marker read out of a transcript row), so a
/// scoped secret riding in a name is replaced before it can be written into a
/// marker. Effective markers are deduplicated again so two names that redact to
/// the same text are emitted once. The appended block is plain body text under
/// [`PRUNED_SKILLS_SECTION_HEADING`]; both the markers and the appended block
/// are passed through [`Redactor::redact_text`] with `secrets` itself (the
/// built-in credential shapes always apply, the scoped secrets whenever a
/// scope is supplied), and the existing `summary` prefix is never mutated.
#[must_use]
pub fn reinject_pruned_skill_markers(
    summary: &str,
    skill_names: &[String],
    secrets: Option<&SecretScope>,
) -> String {
    let deduped = dedupe_pruned_skill_markers(summary);
    let summary = deduped.as_str();
    let mut missing: Vec<String> = Vec::new();
    let mut seen_names = HashSet::new();
    let mut seen_markers = HashSet::new();
    for name in skill_names {
        if name.is_empty() || !seen_names.insert(name.as_str()) {
            continue;
        }
        let collected_marker = skill_pruned_marker(name);
        let redacted_name = redact_if_requested(secrets, name);
        let effective_marker = redact_if_requested(secrets, &skill_pruned_marker(&redacted_name));
        if summary.contains(collected_marker.as_str())
            || summary.contains(effective_marker.as_str())
        {
            continue;
        }
        if seen_markers.insert(effective_marker.clone()) {
            missing.push(effective_marker);
        }
    }
    if missing.is_empty() {
        return summary.to_owned();
    }
    let mut block = format!("\n\n{PRUNED_SKILLS_SECTION_HEADING}\n");
    block.push_str(&missing.join("\n"));
    let block = redact_if_requested(secrets, &block);
    format!("{summary}{block}")
}

/// Redact `text` against `secrets`.
///
/// The call always hands [`Redactor::redact_text`] the scope it was given,
/// never a bare `None` in its place: the built-in credential shapes apply
/// whether or not a scope is configured, and a configured scope replaces its
/// own values as well.
fn redact_if_requested(secrets: Option<&SecretScope>, text: &str) -> String {
    Redactor::redact_text(text, secrets)
}

/// Skill names (lower-cased) whose `skill_view` bodies must survive Phase-1 demotion:
/// recently loaded, loaded inside the protected tail, or named by a tail user message.
///
/// `prune_boundary` is the message index the tail starts at; it is clamped to the
/// transcript length so an out-of-range boundary protects nothing rather than panicking.
/// Non-recent candidates are deduplicated and capped before any tail scan, and tail
/// user text is scanned only up to `MAX_TAIL_USER_SCAN_BYTES`, keeping matching cost
/// bounded. Applies to Phase-1/2 only; the Pass-4 pressure demotion ignores it.
#[must_use]
pub fn collect_protected_skill_names(
    messages: &[Message],
    prune_boundary: usize,
) -> BTreeSet<String> {
    if messages.is_empty() {
        return BTreeSet::new();
    }
    let total = messages.len();
    let recent_start = total.saturating_sub(SKILL_PRUNE_RECENT_WINDOW);
    let tail_start = prune_boundary.min(total);
    let protection_start = recent_start.min(tail_start);

    let mut protected = BTreeSet::new();
    let mut candidates = BTreeSet::new();
    for (index, skill) in skill_view_call_sites(messages) {
        let skill_lower = skill.to_ascii_lowercase();
        if index >= protection_start {
            protected.insert(skill_lower);
            continue;
        }
        if candidates.len() < MAX_PROTECTED_SKILL_CANDIDATES {
            candidates.insert(skill_lower);
        }
    }
    if candidates.is_empty() {
        return protected;
    }

    let mut tail_user_texts = Vec::new();
    let mut remaining = MAX_TAIL_USER_SCAN_BYTES;
    for message in &messages[tail_start..] {
        if remaining == 0 {
            break;
        }
        if message.role != Role::User || message.content.is_empty() {
            continue;
        }
        let lowered = bounded_lowercase_prefix(message.content.as_str(), remaining);
        if lowered.is_empty() {
            continue;
        }
        remaining = remaining.saturating_sub(lowered.len());
        tail_user_texts.push(lowered);
    }
    for skill_lower in candidates {
        let mentioned = tail_user_texts
            .iter()
            .any(|text| text.contains(skill_lower.as_str()));
        if mentioned {
            protected.insert(skill_lower);
        }
    }
    protected
}

/// Lowercase at most `max_bytes` of `text`, cutting on a char boundary and capping the
/// expanded lowercase output to the same byte budget.
fn bounded_lowercase_prefix(text: &str, max_bytes: usize) -> String {
    let mut end = text.len().min(max_bytes);
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    let lowered = text[..end].to_lowercase();
    if lowered.len() <= max_bytes {
        return lowered;
    }
    let mut cut = max_bytes;
    while cut > 0 && !lowered.is_char_boundary(cut) {
        cut -= 1;
    }
    lowered[..cut].to_owned()
}

/// Deterministic pointer from a lean-tail summary back to the compacted region in
/// session history, so the model treats compaction as deferred retrieval, not loss.
///
/// Empty when `session_id` is empty (there is nothing to point back to); otherwise pure
/// ASCII and a fixed function of its arguments.
#[must_use]
pub fn build_recovery_footer(session_id: &str, region_len: usize) -> String {
    if session_id.is_empty() {
        return String::new();
    }
    format!(
        "\n\n{LEAN_RECOVERY_HEADING}\nThe {region_len} compacted message(s) remain fully preserved \
         in session history. If you need any detail this summary does not carry (exact command \
         output, file contents, error text, earlier visible messages), recover it with: \
         session_search(query='<keywords>', session_id='{session_id}', role_filter='user,assistant,tool', \
         detail='full') -- do not guess at lost specifics when you can look them up."
    )
}

/// Pull a non-empty `name` string out of a parsed `skill_view` argument object.
fn skill_name_from_object(map: &serde_json::Map<String, Value>) -> Option<String> {
    let name = map.get("name")?.as_str()?;
    if name.is_empty() {
        None
    } else {
        Some(name.to_owned())
    }
}

/// Pull the skill name out of a `skill_view` call's arguments, which may arrive as a
/// structured object or as a JSON-encoded string. Anything else yields no skill.
fn skill_name_from_arguments(arguments: &Value) -> Option<String> {
    match arguments {
        Value::Object(map) => skill_name_from_object(map),
        Value::String(raw) => {
            let parsed = serde_json::from_str::<Value>(raw).ok()?;
            skill_name_from_object(parsed.as_object()?)
        }
        _ => None,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{
        HISTORICAL_TASK_HEADING, PRUNED_SKILLS_SECTION_HEADING, SKILL_PRUNED_MARKER_PREFIX,
        SKILL_VIEW_TOOL, SkillViewCall, build_recovery_footer, collect_ghosted_skill_names,
        collect_protected_skill_names, dedupe_pruned_skill_markers, extract_pruned_skill_names,
        extract_scaffold_skill_names, ground_and_reinject_pruned_skill_markers,
        ground_historical_task_snapshot, has_task_snapshot_section, is_demoted_stub,
        is_skill_view_failed, reinject_pruned_skill_markers, skill_pruned_marker,
        skill_view_call_sites, skill_view_calls, skill_view_names_by_call_id,
        strip_historical_task_snapshots,
    };
    use hermes_core::{Message, SecretScope, ToolCall};
    use serde_json::{Value, json};
    use std::collections::BTreeSet;

    /// An isolated scope holding one opaque secret under `key`.
    fn scope_with_secret(key: &str, secret: &str) -> SecretScope {
        let mut secrets = SecretScope::in_memory();
        secrets.set(key, secret).unwrap();
        secrets
    }

    fn skill_view_call(id: &str, skill: &str) -> ToolCall {
        ToolCall {
            id: id.to_owned(),
            name: SKILL_VIEW_TOOL.to_owned(),
            arguments: json!({ "name": skill }),
        }
    }

    fn assistant_load(id: &str, skill: &str) -> Message {
        Message::assistant("", None, vec![skill_view_call(id, skill)])
    }

    fn invocation_scaffold(skill: &str) -> String {
        format!(
            "[IMPORTANT: The user has invoked the \"{skill}\" skill, indicating they want you to \
             follow its instructions. The full skill content is loaded below.]\n\n# {skill}\nDo \
             the thing."
        )
    }

    #[test]
    fn marker_prefix_and_helper_share_one_grammar() {
        assert_eq!(SKILL_PRUNED_MARKER_PREFIX, "[SKILL_PRUNED:");
        assert_eq!(
            skill_pruned_marker("alpha"),
            "[SKILL_PRUNED: content lost in compression; reload with skill_view(name='alpha')]"
        );
        // The helper is built from the prefix, so emit and presence checks cannot drift.
        assert!(skill_pruned_marker("alpha").starts_with(SKILL_PRUNED_MARKER_PREFIX));
    }

    #[test]
    fn skill_view_calls_reads_object_and_string_arguments() {
        let messages = vec![
            Message::assistant(
                "",
                None,
                vec![
                    ToolCall {
                        id: "obj".to_owned(),
                        name: SKILL_VIEW_TOOL.to_owned(),
                        arguments: json!({ "name": "alpha" }),
                    },
                    ToolCall {
                        id: "str".to_owned(),
                        name: SKILL_VIEW_TOOL.to_owned(),
                        arguments: Value::String(r#"{"name": "beta"}"#.to_owned()),
                    },
                    ToolCall {
                        id: "other".to_owned(),
                        name: "read_file".to_owned(),
                        arguments: json!({ "path": "/x" }),
                    },
                    ToolCall {
                        id: "empty".to_owned(),
                        name: SKILL_VIEW_TOOL.to_owned(),
                        arguments: json!({ "name": "" }),
                    },
                ],
            ),
            Message::user("not an assistant row"),
        ];
        let calls = skill_view_calls(&messages);
        assert_eq!(
            calls,
            vec![
                SkillViewCall {
                    message_index: 0,
                    tool_call_id: "obj".to_owned(),
                    skill_name: "alpha".to_owned(),
                },
                SkillViewCall {
                    message_index: 0,
                    tool_call_id: "str".to_owned(),
                    skill_name: "beta".to_owned(),
                },
            ]
        );
    }

    #[test]
    fn names_by_call_id_keeps_the_latest_call_for_a_reused_id() {
        let messages = vec![
            assistant_load("dup", "first"),
            Message::tool_result("dup", SKILL_VIEW_TOOL, "body"),
            assistant_load("dup", "second"),
        ];
        let map = skill_view_names_by_call_id(&messages);
        assert_eq!(map.get("dup").map(String::as_str), Some("second"));
    }

    #[test]
    fn call_sites_pair_index_with_name_in_order() {
        let messages = vec![
            Message::user("hi"),
            assistant_load("a", "alpha"),
            assistant_load("b", "beta"),
        ];
        assert_eq!(
            skill_view_call_sites(&messages),
            vec![(1, "alpha".to_owned()), (2, "beta".to_owned()),]
        );
    }

    #[test]
    fn extract_pruned_names_dedups_first_seen_and_skips_unterminated() {
        let text = concat!(
            "lead [SKILL_PRUNED: content lost in compression; ",
            "reload with skill_view(name='alpha')] mid ",
            "[SKILL_PRUNED: content lost in compression; reload with skill_view(name='beta')] tail ",
            "[SKILL_PRUNED: content lost in compression; reload with skill_view(name='alpha')] ",
            "unterminated [SKILL_PRUNED: content lost in compression; ",
            "reload with skill_view(name='gamma')"
        );
        assert_eq!(
            extract_pruned_skill_names(text),
            vec!["alpha".to_owned(), "beta".to_owned()]
        );
        assert_eq!(
            extract_pruned_skill_names("no markers here"),
            Vec::<String>::new()
        );
    }

    #[test]
    fn extract_pruned_names_matches_upstream_marker_grammar() {
        assert_eq!(
            extract_pruned_skill_names(
                "[SKILL_PRUNED: content lost in compression; reload with skill_view(name='alpha')]"
            ),
            vec!["alpha".to_owned()]
        );
        // Bare legacy markers without the upstream reload clause are not extracted.
        assert_eq!(
            extract_pruned_skill_names("[SKILL_PRUNED: alpha]"),
            Vec::<String>::new()
        );
        let long_name = "a".repeat(257);
        let oversized = format!(
            "[SKILL_PRUNED: content lost in compression; reload with skill_view(name='{long_name}')]"
        );
        assert_eq!(extract_pruned_skill_names(&oversized), Vec::<String>::new());
    }

    #[test]
    fn extract_pruned_names_is_utf8_safe() {
        // Multi-byte name and surroundings must not split a char boundary. The e-acute
        // (U+00E9) and check mark (U+2713) are spelled as escapes so this source stays
        // ASCII while the runtime string is genuine multi-byte UTF-8.
        let text = concat!(
            "[SKILL_PRUNED: content lost in compression; reload with skill_view(name='caf\u{e9}a')] ",
            "\u{2713} ",
            "[SKILL_PRUNED: content lost in compression; reload with skill_view(name='beta')]"
        );
        assert_eq!(
            extract_pruned_skill_names(text),
            vec!["caf\u{e9}a".to_owned(), "beta".to_owned()]
        );
    }

    #[test]
    fn skill_view_failed_detects_unfinished_outcomes() {
        assert!(is_skill_view_failed(
            "[Tool execution cancelled before completion]"
        ));
        assert!(is_skill_view_failed(
            "Error executing tool 'skill_view': permission denied"
        ));
        assert!(is_skill_view_failed(
            "[Tool execution interrupted while reading]"
        ));
    }

    #[test]
    fn skill_view_failed_detects_leading_error_notices() {
        assert!(is_skill_view_failed("Error executing tool: boom"));
        assert!(is_skill_view_failed("  error executing tool: boom"));
        assert!(is_skill_view_failed("Error: skill not found"));
        assert!(is_skill_view_failed("  eRRoR: skill not found"));
        assert!(is_skill_view_failed("[error] skill not found"));
        assert!(is_skill_view_failed("  [ERROR] skill not found"));
    }

    #[test]
    fn skill_view_failed_detects_skill_view_outcome_headers() {
        assert!(is_skill_view_failed(
            "[skill_view] name=alpha FAILED (20 chars)"
        ));
        assert!(is_skill_view_failed(
            "[skill_view] name=alpha INTERRUPTED (20 chars)"
        ));
        assert!(is_skill_view_failed(
            "[skill_view] name=alpha CANCELLED (20 chars)"
        ));
        assert!(is_skill_view_failed(
            "[skill_view] name=alpha TIMED OUT (20 chars)"
        ));
        assert!(!is_skill_view_failed(
            "[skill_view] name=alpha (20 chars) real body"
        ));
        assert!(!is_skill_view_failed(
            "[skill_view] name=alpha (20 chars) FAILED in body"
        ));
    }

    #[test]
    fn skill_view_failed_detects_structured_json_errors() {
        assert!(is_skill_view_failed(r#"{"success": false}"#));
        assert!(is_skill_view_failed(r#"{"success": false, "error": null}"#));
        assert!(is_skill_view_failed(r#"{"error": "boom"}"#));
        assert!(is_skill_view_failed(r#"{"error": {"code": 7}}"#));
        assert!(is_skill_view_failed(r#"{"error": ["bad"]}"#));
        assert!(is_skill_view_failed(r#"{"error": 500}"#));
        assert!(is_skill_view_failed(r#"{"error": true}"#));
        assert!(!is_skill_view_failed(
            r#"{"success": true, "content": "body"}"#
        ));
        assert!(!is_skill_view_failed(r#"{"error": null}"#));
        assert!(!is_skill_view_failed(r#"{"error": false}"#));
        assert!(!is_skill_view_failed(r#"{"error": ""}"#));
        assert!(!is_skill_view_failed(r#"{"error": "   "}"#));
        assert!(!is_skill_view_failed("plain skill body"));
        assert!(!is_skill_view_failed(""));
    }

    #[test]
    fn demoted_stub_matches_archive_and_demotion_signatures() {
        assert!(is_demoted_stub(
            "[skill_view output demoted at compaction \u{2014} 4,200 chars preserved in session history. Recover with session_search(session_id='x')]"
        ));
        assert!(!is_demoted_stub(
            "[executor output demoted at compaction -- 1,234 chars preserved in session history."
        ));
        assert!(!is_demoted_stub(
            "[executor output demoted at compaction - 12 chars preserved in session history."
        ));
        assert!(is_demoted_stub(
            "[executor] result \u{2014} full result: ~/cache/pruned/sess/a.txt"
        ));
        assert!(!is_demoted_stub(
            "[skill_view] name=alpha (10 chars) real body"
        ));
        assert!(!is_demoted_stub(
            "Valid skill documentation: recover with session_search(query='x') when needed."
        ));
        assert!(!is_demoted_stub(
            "# skill_view body\nrecover with session_search(...)\n[Tool output notes]"
        ));
        let padding = "x".repeat(1_000);
        let oversized = format!(
            "[skill_view output demoted at compaction \u{2014} 1 chars preserved in session history. {padding}"
        );
        assert!(!is_demoted_stub(&oversized));
    }

    #[test]
    fn scaffold_extracts_invocation_tags_and_loaded_markers() {
        assert_eq!(
            extract_scaffold_skill_names(&invocation_scaffold("delta")),
            vec!["delta".to_owned()]
        );
        assert_eq!(
            extract_scaffold_skill_names("<skill name=\"work\">body</skill>"),
            vec!["work".to_owned()]
        );
        assert_eq!(
            extract_scaffold_skill_names("<skill_context name=\"github\">body</skill_context>"),
            vec!["github".to_owned()]
        );
        assert_eq!(
            extract_scaffold_skill_names("[Loaded skill: helper]"),
            vec!["helper".to_owned()]
        );
    }

    #[test]
    fn scaffold_extracts_bundle_skills_loaded_line() {
        let bundle = concat!(
            "[IMPORTANT: The user has invoked the \"bundle-x\" skill bundle, indicating they ",
            "want you to follow its instructions.]\n",
            "Skills loaded: alpha, beta\n\n",
            "# alpha\nbody"
        );
        assert_eq!(
            extract_scaffold_skill_names(bundle),
            vec!["alpha".to_owned(), "beta".to_owned()]
        );
        // Without the bundle marker on the first line the Skills loaded line is ignored.
        let not_bundle = concat!(
            "[IMPORTANT: The user has invoked the \"x\" skill.\n",
            "Skills loaded: gamma\n"
        );
        assert_eq!(
            extract_scaffold_skill_names(not_bundle),
            Vec::<String>::new()
        );
    }

    #[test]
    fn scaffold_extracts_multiple_auto_loaded_skills_when_anchored() {
        let text = concat!(
            "[IMPORTANT: The \"alpha\" skill is auto-loaded. Follow its instructions for this ",
            "session.]\n",
            "[IMPORTANT: The \"beta\" skill is auto-loaded. Follow its instructions for this ",
            "session.]\nBody text."
        );
        assert_eq!(
            extract_scaffold_skill_names(text),
            vec!["alpha".to_owned(), "beta".to_owned()]
        );
        // Auto-load markers embedded in prose are ignored when not anchored at the start.
        let embedded = concat!(
            "prose before\n[IMPORTANT: The \"gamma\" skill is auto-loaded. Follow its ",
            "instructions for this session.]"
        );
        assert_eq!(extract_scaffold_skill_names(embedded), Vec::<String>::new());
    }

    #[test]
    fn scaffold_ignores_typed_text_that_only_looks_like_a_load() {
        // Not a complete activation header: no skill name is extracted.
        assert_eq!(
            extract_scaffold_skill_names("[IMPORTANT: The \"config\" file is broken]"),
            Vec::<String>::new()
        );
        // Invocation prefix present but the closing marker is missing.
        assert_eq!(
            extract_scaffold_skill_names("[IMPORTANT: The user has invoked the \"x\" skill"),
            Vec::<String>::new()
        );
        // Auto-load prefix present but the required period-terminated trailer is missing.
        assert_eq!(
            extract_scaffold_skill_names(
                "[IMPORTANT: The \"x\" skill is auto-loaded but lacks the sentence.]"
            ),
            Vec::<String>::new()
        );
        // Plain prose that merely mentions the invocation wording.
        assert_eq!(
            extract_scaffold_skill_names(
                "The user has invoked the \"y\" skill, but this is plain prose."
            ),
            Vec::<String>::new()
        );
    }

    #[test]
    fn collect_ghosted_is_one_first_seen_marker_per_lost_skill() {
        let epsilon_marker = skill_pruned_marker("epsilon");
        let messages = vec![
            assistant_load("call_a", "alpha"),
            Message::tool_result(
                "call_a",
                SKILL_VIEW_TOOL,
                r#"{"success": true, "content": "ok"}"#,
            ),
            assistant_load("call_b", "beta"),
            Message::tool_result(
                "call_b",
                SKILL_VIEW_TOOL,
                r#"{"success": false, "error": "nope"}"#,
            ),
            assistant_load("call_c", "gamma"),
            Message::tool_result(
                "call_c",
                SKILL_VIEW_TOOL,
                concat!(
                    "[skill_view output demoted at compaction \u{2014} 900 chars preserved in ",
                    "session history. Recover with session_search(session_id='x')]"
                ),
            ),
            Message::user(invocation_scaffold("delta")),
            Message::user(format!("remember {epsilon_marker} from earlier")),
        ];
        // alpha loaded ok; beta failed and gamma was demoted (neither counts); delta came
        // from a /skill scaffold; epsilon from an inline prune marker.
        assert_eq!(
            collect_ghosted_skill_names(&messages),
            vec!["alpha".to_owned(), "delta".to_owned(), "epsilon".to_owned()]
        );
    }

    #[test]
    fn collect_ghosted_includes_a_pruned_stub_skill_once() {
        let marker = skill_pruned_marker("theta");
        let stub = format!("[skill_view] name=theta (1,234 chars) {marker}");
        let messages = vec![
            assistant_load("call_t", "theta"),
            Message::tool_result("call_t", SKILL_VIEW_TOOL, stub),
        ];
        // The marker in the stub and the call-id mapping agree; the skill is counted once.
        assert_eq!(
            collect_ghosted_skill_names(&messages),
            vec!["theta".to_owned()]
        );
    }

    #[test]
    fn collect_ghosted_excludes_skills_kept_in_the_tail() {
        let messages = [
            assistant_load("call_e", "early"),
            Message::tool_result("call_e", SKILL_VIEW_TOOL, "body"),
            // Beyond the cut: this load is in the kept tail, not the compacted slice.
            assistant_load("call_l", "late"),
            Message::tool_result("call_l", SKILL_VIEW_TOOL, "body"),
        ];
        let compacted = &messages[..2];
        assert_eq!(
            collect_ghosted_skill_names(compacted),
            vec!["early".to_owned()]
        );
    }

    #[test]
    fn protected_enforces_recent_window_and_case_insensitive_tail_mention() {
        let mut messages = Vec::new();
        // idx 0, 1: old loads. idx 2..: inside the recent window (total 12 -> recent_start 2).
        messages.push(assistant_load("call_cold", "coldskill"));
        messages.push(assistant_load("call_mentioned", "mentionskill"));
        messages.push(assistant_load("call_recent", "recentskill"));
        for _ in 3..12 {
            messages.push(Message::assistant("filler", None, Vec::new()));
        }
        // idx 5 is inside the tail (prune_boundary 4) and mentions the old skill in another case.
        messages[5] = Message::user("Please run MentionsKill again");

        let protected = collect_protected_skill_names(&messages, 4);
        // recentskill is recent (idx 2 >= protection_start 2); mentionskill is named in the
        // tail case-insensitively; coldskill is neither.
        let expected: BTreeSet<String> = ["mentionskill".to_owned(), "recentskill".to_owned()]
            .into_iter()
            .collect();
        assert_eq!(protected, expected);
    }

    #[test]
    fn protected_is_empty_for_an_empty_transcript() {
        assert!(collect_protected_skill_names(&[], 0).is_empty());
    }

    #[test]
    fn reinject_is_an_exact_fixpoint() {
        let names = vec!["alpha".to_owned(), "beta".to_owned()];
        let base = "## Summary\nbase text";
        let once = reinject_pruned_skill_markers(base, &names, None);
        let twice = reinject_pruned_skill_markers(&once, &names, None);
        assert_eq!(once, twice);
        assert!(once.starts_with(base));
        assert!(once.contains(PRUNED_SKILLS_SECTION_HEADING));
        let alpha = skill_pruned_marker("alpha");
        let beta = skill_pruned_marker("beta");
        assert_eq!(once.matches(alpha.as_str()).count(), 1);
        assert_eq!(once.matches(beta.as_str()).count(), 1);
    }

    #[test]
    fn reinject_is_an_exact_fixpoint_under_redaction() {
        let secret = concat!("AKIA", "IOSFODNN7EXAMPLE");
        let secrets = scope_with_secret("SKILL_NAME_SECRET", secret);
        let names = vec![secret.to_owned(), "beta".to_owned()];
        let once = reinject_pruned_skill_markers("## Summary\nbase", &names, Some(&secrets));
        assert_eq!(
            reinject_pruned_skill_markers(&once, &names, Some(&secrets)),
            once
        );
        assert!(!once.contains(secret));
        assert!(once.contains("name='[REDACTED]'"));
        assert!(once.contains("name='beta'"));
    }

    #[test]
    fn reinject_redacts_builtin_shapes_and_scoped_secrets() {
        let shaped = concat!("AKIA", "IOSFODNN7EXAMPLE");
        // The built-in credential shapes are redacted whether or not a scope
        // is configured: no marker ever carries a live key.
        let plain = reinject_pruned_skill_markers("base", &[shaped.to_owned()], None);
        assert!(!plain.contains(shaped));
        assert!(plain.contains(
            "[SKILL_PRUNED: content lost in compression; reload with skill_view(name='[REDACTED]')]"
        ));

        // An opaque secret is known only to its scope, which the call must
        // hand to the redactor in place of a bare `None`.
        let opaque = "violet-kestrel-4921-qm7";
        let names = vec![opaque.to_owned()];
        let unscoped = reinject_pruned_skill_markers("base", &names, None);
        assert!(unscoped.contains(opaque));
        let secrets = scope_with_secret("SKILL_NAME_SECRET", opaque);
        let scoped = reinject_pruned_skill_markers("base", &names, Some(&secrets));
        assert!(!scoped.contains(opaque), "{scoped}");
        assert!(scoped.contains(
            "[SKILL_PRUNED: content lost in compression; reload with skill_view(name='[REDACTED]')]"
        ));
    }

    #[test]
    fn reinject_dedups_markers_that_redact_identically() {
        let first = concat!("AKIA", "IOSFODNN7EXAMPLE");
        let second = concat!("AKIA", "IOSFODNN7EXAMPLF");
        let names = vec![first.to_owned(), second.to_owned()];
        let redacted = reinject_pruned_skill_markers("base", &names, None);
        let expected = "[SKILL_PRUNED: content lost in compression; reload with skill_view(name='[REDACTED]')]";
        assert_eq!(redacted.matches(expected).count(), 1);
        assert!(!redacted.contains(first));
        assert!(!redacted.contains(second));
    }

    #[test]
    fn reinject_recognizes_a_scoped_secret_marker_already_in_the_summary() {
        // A marker written by an earlier pass under the same scope already
        // names the skill by its redacted form: the skill is present, not
        // missing, so nothing is restored twice.
        let opaque = "harbor-lantern-7c3x";
        let secrets = scope_with_secret("SKILL_NAME_SECRET", opaque);
        let names = vec![opaque.to_owned()];
        let once = reinject_pruned_skill_markers("base", &names, Some(&secrets));
        assert!(once.contains("name='[REDACTED]'"), "{once}");
        // A summary that already carries that marker, wherever it came from,
        // names the skill: nothing is restored a second time.
        let summary = "## Goal\n[SKILL_PRUNED: content lost in compression; reload with skill_view(name='[REDACTED]')]\n"
            .to_owned();
        let settled = reinject_pruned_skill_markers(&summary, &names, Some(&secrets));
        assert_eq!(settled, summary);
    }

    fn stub_line(index: usize, skill: &str, marker: &str) -> String {
        format!("{index}. [skill_view] name={skill} (5,000 chars) {marker}")
    }

    #[test]
    fn dedupe_leaves_one_marker_per_load_of_a_skill_and_keeps_every_stub() {
        let skill = "git-workflow";
        let marker = skill_pruned_marker(skill);
        let other = skill_pruned_marker("alpha");
        let text = format!(
            "## Completed Actions\n{}\n{}\n{}\n",
            stub_line(1, skill, &marker),
            stub_line(2, "alpha", &other),
            stub_line(3, skill, &marker),
        );
        let deduped = dedupe_pruned_skill_markers(&text);
        assert_eq!(deduped.matches(marker.as_str()).count(), 1);
        assert_eq!(deduped.matches(other.as_str()).count(), 1);
        assert_eq!(
            deduped,
            format!(
                "## Completed Actions\n{}\n{}\n{}\n",
                stub_line(1, skill, &marker),
                stub_line(2, "alpha", &other),
                "3. [skill_view] name=git-workflow (5,000 chars)",
            ),
            "a dropped repeat must leave its stub line intact"
        );
        assert_eq!(dedupe_pruned_skill_markers(&deduped), deduped);
    }

    #[test]
    fn dedupe_normalizes_the_first_paraphrase_and_drops_the_later_canonical_marker() {
        let skill = "git-workflow";
        let paraphrase = format!(
            "[SKILL_PRUNED: body dropped, reload with skill_view(name='{skill}') before continuing]"
        );
        let canonical = skill_pruned_marker(skill);
        let text = format!("## Goal\nx\n- {paraphrase}\n- {canonical}\n");
        let deduped = dedupe_pruned_skill_markers(&text);
        assert_eq!(deduped.matches(canonical.as_str()).count(), 1);
        assert_eq!(deduped.matches("[SKILL_PRUNED:").count(), 1);
        assert_eq!(extract_pruned_skill_names(&deduped), vec![skill.to_owned()]);
        assert_eq!(deduped, format!("## Goal\nx\n- {canonical}\n-\n"));
        assert_eq!(dedupe_pruned_skill_markers(&deduped), deduped);
    }

    #[test]
    fn dedupe_drops_a_previous_summary_marker_echoed_beside_a_fresh_stub() {
        let skill = "git-workflow";
        let marker = skill_pruned_marker(skill);
        let text = format!(
            "Earlier summary: {marker}\n## Completed Actions\n{}",
            stub_line(1, skill, &marker)
        );
        assert_eq!(
            dedupe_pruned_skill_markers(&text),
            format!(
                "Earlier summary: {marker}\n## Completed Actions\n1. [skill_view] \
                 name=git-workflow (5,000 chars)"
            )
        );
    }

    #[test]
    fn dedupe_leaves_unrecognized_marker_shapes_alone() {
        let text = "[SKILL_PRUNED: alpha] and [SKILL_PRUNED: unterminated reload with skill_view(name='beta'";
        assert_eq!(dedupe_pruned_skill_markers(text), text);
        assert_eq!(dedupe_pruned_skill_markers(""), "");
    }

    #[test]
    fn reinject_dedupes_before_restoring_so_each_skill_is_named_once() {
        let skill = "git-workflow";
        let marker = skill_pruned_marker(skill);
        let names = vec![skill.to_owned(), "alpha".to_owned()];
        let summary = format!(
            "## Completed Actions\n{}\n{}",
            stub_line(1, skill, &marker),
            stub_line(2, skill, &marker)
        );
        let once = reinject_pruned_skill_markers(&summary, &names, None);
        assert_eq!(once.matches(marker.as_str()).count(), 1);
        assert_eq!(
            once.matches(skill_pruned_marker("alpha").as_str()).count(),
            1
        );
        assert!(once.contains(PRUNED_SKILLS_SECTION_HEADING));
        assert_eq!(reinject_pruned_skill_markers(&once, &names, None), once);
    }

    #[test]
    fn reinject_counts_a_paraphrased_marker_as_present() {
        let skill = "git-workflow";
        let paraphrase = format!(
            "[SKILL_PRUNED: body dropped, reload with skill_view(name='{skill}') before continuing]"
        );
        let summary = format!(
            "## Goal\nx\n- {paraphrase}\n- {}",
            skill_pruned_marker(skill)
        );
        let once = reinject_pruned_skill_markers(&summary, &[skill.to_owned()], None);
        assert_eq!(once.matches(skill_pruned_marker(skill).as_str()).count(), 1);
        assert!(!once.contains(PRUNED_SKILLS_SECTION_HEADING));
    }

    #[test]
    fn an_unclosed_paraphrased_marker_canonicalizes_and_dedupes() {
        let skill = "git-workflow";
        let canonical = skill_pruned_marker(skill);
        let unclosed = format!(
            "[SKILL_PRUNED: body dropped, reload with skill_view(name='{skill}') see the stub"
        );
        let text = format!("## Goal\nx\n- {unclosed}\n- {unclosed}\n");
        let deduped = dedupe_pruned_skill_markers(&text);
        assert_eq!(deduped.matches("[SKILL_PRUNED:").count(), 1);
        assert_eq!(deduped.matches(canonical.as_str()).count(), 1);
        assert!(deduped.contains("- [SKILL_PRUNED:"));
        assert!(!deduped.contains("see the stub"));
        assert!(deduped.contains("## Goal"));
        assert_eq!(dedupe_pruned_skill_markers(&deduped), deduped);
        // The strict extraction scanner still skips the unterminated paraphrase.
        assert_eq!(extract_pruned_skill_names(&text), [] as [String; 0]);
    }

    #[test]
    fn two_unclosed_paraphrases_on_one_line_canonicalize_without_panicking() {
        let unclosed_alpha = "[SKILL_PRUNED: body dropped, reload with skill_view(name='alpha')";
        let unclosed_beta = "[SKILL_PRUNED: body dropped, reload with skill_view(name='beta')";
        let canonical_alpha = skill_pruned_marker("alpha");
        let canonical_beta = skill_pruned_marker("beta");

        // The first span consumes the whitespace before the second marker,
        // so the second marker must not join on a space that is already
        // behind `copied_up_to`.
        let text = format!("{unclosed_alpha} {unclosed_beta}");
        let deduped = dedupe_pruned_skill_markers(&text);
        assert_eq!(deduped, format!("{canonical_alpha}{canonical_beta}"));
        assert_eq!(
            extract_pruned_skill_names(&deduped),
            vec!["alpha".to_owned(), "beta".to_owned()]
        );
        assert_eq!(dedupe_pruned_skill_markers(&deduped), deduped);

        // A wider whitespace gap behaves identically.
        let widened = format!("{unclosed_alpha}   {unclosed_beta}");
        assert_eq!(
            dedupe_pruned_skill_markers(&widened),
            format!("{canonical_alpha}{canonical_beta}")
        );

        // The same unclosed pair repeated on one line still leaves one
        // canonical marker per skill, and the result is a fixpoint.
        let repeated = format!("{unclosed_alpha} {unclosed_beta} {unclosed_alpha} {unclosed_beta}");
        let deduped = dedupe_pruned_skill_markers(&repeated);
        assert_eq!(deduped, format!("{canonical_alpha}{canonical_beta}"));
        assert_eq!(dedupe_pruned_skill_markers(&deduped), deduped);
    }

    #[test]
    fn grounding_replaces_the_first_snapshot_section_and_drops_later_ones() {
        let body = "## Historical Task Snapshot\nold task\n\n## Completed Actions\n1. a\n\n## Active Task\nstale\n\n## Goal\nx";
        let grounded = ground_historical_task_snapshot(body, Some("User asked: fix it"));
        assert_eq!(
            grounded,
            format!(
                "{HISTORICAL_TASK_HEADING}\nUser asked: fix it\n\n## Completed Actions\n1. a\n\n## Goal\nx"
            )
        );
        assert_eq!(
            ground_historical_task_snapshot("## Goal\nx", Some("task")),
            format!("{HISTORICAL_TASK_HEADING}\ntask\n\n## Goal\nx")
        );
    }

    #[test]
    fn grounding_without_a_snapshot_strips_every_stale_task_section() {
        // No request of the compacted turns and no carried task: a task
        // section already in the body is a paraphrase or an echo, so each one
        // is dropped whole and the sections around it survive.
        let body = "## Historical Task Snapshot\nold task\n\n## Completed Actions\n1. a\n\n## Active Task\nstale\n\n## Goal\nx";
        assert_eq!(
            ground_historical_task_snapshot(body, None),
            "## Completed Actions\n1. a\n\n## Goal\nx"
        );
        assert_eq!(
            strip_historical_task_snapshots(body),
            "## Completed Actions\n1. a\n\n## Goal\nx"
        );
        assert_eq!(
            strip_historical_task_snapshots("## Historical Task Snapshot\nonly stale text\n"),
            ""
        );
        assert_eq!(strip_historical_task_snapshots("## Goal\nx"), "## Goal\nx");
        assert_eq!(strip_historical_task_snapshots(""), "");
        // A heading with trailing text opens no section and stays put; like
        // every stripped body, the result carries no trailing whitespace.
        let heading_like = "## Historical Task Snapshot explained\nkeep this line\n";
        assert_eq!(
            strip_historical_task_snapshots(heading_like),
            heading_like.trim()
        );
        // A task section at the very end of the body runs to the end.
        assert_eq!(
            strip_historical_task_snapshots("## Goal\nx\n\n## Historical Task Snapshot\ntail\n"),
            "## Goal\nx"
        );
    }

    #[test]
    fn a_task_section_is_found_wherever_its_heading_opens_one() {
        assert!(has_task_snapshot_section(&format!(
            "{HISTORICAL_TASK_HEADING}\ntask\n"
        )));
        assert!(has_task_snapshot_section(
            "## Goal\nx\n\n## Active Task\ntask"
        ));
        // No section, a lookalike heading, or an empty body: nothing to
        // ground, so no snapshot is ever written in.
        assert!(!has_task_snapshot_section("## Goal\nx"));
        assert!(!has_task_snapshot_section(""));
        assert!(!has_task_snapshot_section(
            "## Historical Task Snapshot explained\nkeep this line\n"
        ));
    }

    #[test]
    fn grounding_with_a_scope_redacts_the_snapshot_and_the_restored_markers() {
        let opaque = "copper-heron-5t9w";
        let secrets = scope_with_secret("GROUNDING_SECRET", opaque);
        let names = vec![opaque.to_owned()];
        let reply = "## Goal\nsummary of the work\n";
        let grounded = ground_and_reinject_pruned_skill_markers(
            reply,
            Some(&format!("User asked to run with {opaque} now")),
            &names,
            Some(&secrets),
        );
        assert!(!grounded.contains(opaque), "{grounded}");
        assert!(grounded.contains(&format!(
            "{HISTORICAL_TASK_HEADING}\nUser asked to run with [REDACTED] now"
        )));
        assert!(grounded.contains("name='[REDACTED]'"));
        // Without the scope the opaque value is unknown to the redactor.
        let unscoped = ground_and_reinject_pruned_skill_markers(
            reply,
            Some(&format!("User asked to run with {opaque} now")),
            &names,
            None,
        );
        assert!(unscoped.contains(opaque));
    }

    #[test]
    fn grounding_keeps_the_sections_around_a_snapshot() {
        let body = "## Goal\npreserve this\n\n## Historical Task Snapshot\nold task\n\n## Completed Actions\n1. a\n";
        let grounded = ground_historical_task_snapshot(body, Some("new task"));
        assert!(grounded.contains("## Goal\npreserve this"));
        assert!(grounded.contains("## Completed Actions\n1. a"));
        assert!(grounded.contains("new task"));
        assert!(!grounded.contains("old task"));
    }

    #[test]
    fn a_marker_repeated_in_the_task_snapshot_survives_snapshot_grounding() {
        let skill = "git-workflow";
        let marker = skill_pruned_marker(skill);
        let names = vec![skill.to_owned()];
        let reply = format!(
            "{HISTORICAL_TASK_HEADING}\nUser asked to fix it. {marker}\n\n## Completed Actions\n1. loaded the skill {marker}\n"
        );
        let grounded = ground_and_reinject_pruned_skill_markers(
            &reply,
            Some("User asked: fix the test"),
            &names,
            None,
        );
        assert_eq!(grounded.matches(marker.as_str()).count(), 1);
        assert!(grounded.contains("## Completed Actions"));
        assert!(grounded.contains("User asked: fix the test"));
        // Settling the markers before grounding loses the one the dedup kept:
        // it stood inside the section grounding then replaced.
        let settled_first = ground_historical_task_snapshot(
            &reinject_pruned_skill_markers(&reply, &names, None),
            Some("User asked: fix the test"),
        );
        assert!(!settled_first.contains(marker.as_str()));
    }

    #[test]
    fn recovery_footer_is_empty_without_a_session_and_ascii_otherwise() {
        assert_eq!(build_recovery_footer("", 5), "");

        let footer = build_recovery_footer("sess-123", 7);
        assert!(footer.is_ascii());
        assert!(footer.starts_with("\n\n## Context Recovery\n"));
        assert!(footer.contains("The 7 compacted message(s)"));
        assert!(footer.contains("session_id='sess-123'"));
        assert!(footer.contains("session_search(query='<keywords>'"));
        assert!(footer.contains("-- do not guess at lost specifics"));
        // Deterministic: the same arguments always produce the same footer.
        assert_eq!(footer, build_recovery_footer("sess-123", 7));
    }
}
