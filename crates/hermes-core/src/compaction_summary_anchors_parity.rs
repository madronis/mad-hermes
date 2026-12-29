//! Ownership, carrying, and exact-anchor rules for iterative compaction summaries.
//!
//! A changed transcript is summarized into a narrative body, then code appends three owned sections:
//! an anchor index, quoted user messages, and a recovery footer. The previous summary is stripped of
//! those sections before it reaches the summarizer, and every rebuild creates a fresh copy. Carried
//! material is limited to the oldest opening brief and exact anchor entries. The opening brief is
//! rendered as older than the previous summary so a newer correction always wins.
//!
//! The module is deliberately self-contained: scanning, ranking, rendering, parsing, quote budgeting,
//! bounded elision, and output-size telemetry all use only the standard library.

use std::collections::{HashMap, HashSet};

/// Heading of the code-built exact-anchor index.
pub const ANCHOR_HEADING: &str = "## Anchor Index (mechanically extracted, exact)";
/// Heading of the code-built quoted-user-message section.
pub const USER_MESSAGES_HEADING: &str = "## User Messages (verbatim, newest first)";
/// Heading of the code-built recovery footer.
pub const RECOVERY_HEADING: &str = "## Context Recovery";
/// Label placed before a quote that predates the previous summary.
pub const OLD_QUOTE_LABEL: &str = "[SENT BEFORE AN EARLIER SUMMARY]";
/// Character budget for the anchor index body.
pub const ANCHOR_BUDGET_CHARS: usize = 7_000;
/// Character budget for the full quoted-user-message section body.
pub const USER_MESSAGE_BUDGET_CHARS: usize = 24_000;
/// Per-message cap for ordinary quoted user messages.
pub const USER_MESSAGE_MAX_CHARS: usize = 4_000;
/// Per-message cap for the oldest quoted opening brief.
pub const OPENING_BRIEF_MAX_CHARS: usize = 12_000;
/// Character budget for opening-only quotes in the legacy tail mode.
pub const ACTIVE_TASK_BUDGET_CHARS: usize = 1_400;
/// Visible prefix of the non-imitable elision marker.
pub const ELISION_MARKER_PREFIX: &str = "⟪CONTEXT-COMPRESSION:";
/// Maximum distinct pruned-skill reload markers preserved across compactions.
pub const MAX_PRUNED_SKILL_MARKERS: usize = 20;

const ANCHOR_TRAILER_LEAD: &str =
    "\n(Exact identifiers from the compacted region; use these verbatim";
const ANCHOR_TRAILER_SEARCH: &str =
    ", and as session_search query anchors to recover their full context.)";
const ANCHOR_TRAILER_PLAIN: &str = ".)";
const ERROR_LINE_LABEL: &str = "error";
const ERROR_JOINER: &str = ", ";
const ANCHOR_NOISE: [&str; 2] = ["@teknium", "@teknium1"];
const VOICE_HEAD: &str =
    "[Spoken in the live voice call before this message (transcript, newest last):\n";
const FILE_EXTENSIONS: [&str; 11] = [
    "py", "ts", "tsx", "js", "rs", "md", "yaml", "yml", "json", "toml", "sh",
];
const BRANCH_KINDS: [&str; 7] = ["fix", "feat", "docs", "refactor", "chore", "salvage", "ent"];

/// A category in the mechanically extracted anchor ledger.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum AnchorCategory {
    /// Pull-request, issue, and discussion references.
    Issues,
    /// Short or full hexadecimal commit identifiers.
    Commits,
    /// Branch names with a recognized conventional prefix.
    Branches,
    /// File paths with a recognized source or document extension.
    Files,
    /// Error names with their exact trailing text.
    Errors,
    /// At-prefixed handles.
    Handles,
    /// Absolute HTTP or HTTPS URLs.
    Urls,
}

impl AnchorCategory {
    /// The rendered label used in the anchor index.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Issues => "PRs/issues",
            Self::Commits => "commits",
            Self::Branches => "branches",
            Self::Files => "files",
            Self::Errors => "errors",
            Self::Handles => "handles",
            Self::Urls => "urls",
        }
    }

    /// The maximum number of entries retained for this category.
    #[must_use]
    pub fn cap(self) -> usize {
        match self {
            Self::Issues => 120,
            Self::Commits | Self::Branches | Self::Errors | Self::Handles => 40,
            Self::Files => 80,
            Self::Urls => 30,
        }
    }

    fn from_rendered_label(label: &str) -> Option<Self> {
        match label {
            "PRs/issues" => Some(Self::Issues),
            "commits" => Some(Self::Commits),
            "branches" => Some(Self::Branches),
            "files" => Some(Self::Files),
            "errors" => Some(Self::Errors),
            "handles" => Some(Self::Handles),
            "urls" => Some(Self::Urls),
            _ => None,
        }
    }
}

const ANCHOR_CATEGORIES: [AnchorCategory; 7] = [
    AnchorCategory::Issues,
    AnchorCategory::Commits,
    AnchorCategory::Branches,
    AnchorCategory::Files,
    AnchorCategory::Errors,
    AnchorCategory::Handles,
    AnchorCategory::Urls,
];

/// One exact identifier retained by the anchor ledger.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AnchorEntry {
    /// The category that owns the value.
    pub category: AnchorCategory,
    /// The exact identifier, without a rendered count suffix.
    pub value: String,
    /// Number of times the identifier was observed.
    pub count: usize,
}

impl AnchorEntry {
    /// Build an entry from a category, exact value, and occurrence count.
    #[must_use]
    pub fn new(category: AnchorCategory, value: impl Into<String>, count: usize) -> Self {
        Self {
            category,
            value: value.into(),
            count,
        }
    }
}

/// A quote recovered from a previously rendered user-message section.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CarriedQuote {
    /// The exact quoted text.
    pub text: String,
    /// Whether the quote was already marked as predating an earlier summary.
    pub old: bool,
}

/// The exact material recovered from a summary's code-built sections.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CarriedSections {
    /// Quotes in rendered order, newest first, with duplicates removed.
    pub quotes: Vec<CarriedQuote>,
    /// Anchor entries in ranked order, with duplicates removed.
    pub anchors: Vec<AnchorEntry>,
}

/// Role of one transcript row considered for quoting.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowRole {
    /// A system or developer row.
    System,
    /// A user-authored row.
    User,
    /// An assistant row.
    Assistant,
    /// A tool-result row.
    Tool,
}

/// One compacted transcript row needed by quote and anchor rendering.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompactionRow {
    /// The row role.
    pub role: RowRole,
    /// The textual content. Empty content is ignored unless a voice transcript has user speech.
    pub content: String,
    /// Whether the row is scaffolding rather than words typed by the user.
    pub synthetic: bool,
    /// Whether the row predates the previous summary.
    pub before_previous_summary: bool,
    /// The live voice transcript attached to a user row, when present.
    pub voice_transcript: Option<String>,
}

impl CompactionRow {
    /// Build a real user row.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: RowRole::User,
            content: content.into(),
            synthetic: false,
            before_previous_summary: false,
            voice_transcript: None,
        }
    }

    /// Build an assistant row.
    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: RowRole::Assistant,
            content: content.into(),
            synthetic: false,
            before_previous_summary: false,
            voice_transcript: None,
        }
    }

    /// Mark this row as predating the previous summary.
    #[must_use]
    pub fn older(mut self) -> Self {
        self.before_previous_summary = true;
        self
    }

    /// Mark this row as scaffolding rather than user-authored content.
    #[must_use]
    pub fn synthetic(mut self) -> Self {
        self.synthetic = true;
        self
    }

    /// Attach a live voice transcript to this row.
    #[must_use]
    pub fn with_voice_transcript(mut self, transcript: impl Into<String>) -> Self {
        self.voice_transcript = Some(transcript.into());
        self
    }
}

/// Limits and feature gates for one compaction rebuild.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SummaryPolicy<'a> {
    /// Session identifier named by the recovery footer. An empty value suppresses the footer.
    pub session_id: &'a str,
    /// Whether the session can call `session_search`.
    pub searchable: bool,
    /// Character cap applied to the summary narrative before code sections are added.
    pub narrative_cap_chars: usize,
}

impl<'a> SummaryPolicy<'a> {
    /// Build a policy for one compaction rebuild.
    #[must_use]
    pub fn new(session_id: &'a str, searchable: bool, narrative_cap_chars: usize) -> Self {
        Self {
            session_id,
            searchable,
            narrative_cap_chars,
        }
    }
}

/// Whether a telemetry record retained, nulled, or omitted its output-size field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SummaryOutputSize {
    /// The field was excluded because the candidate never reached the transcript.
    Omitted,
    /// The field was present but no measured body existed.
    Null,
    /// The measured body size in characters.
    Measured(usize),
}

/// Commit outcome attached to a telemetry record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttemptStatus {
    /// The candidate crossed the commit boundary.
    Committed,
    /// The candidate was refused, rolled back, or split after a failure.
    Aborted,
}

/// One published attempt record with content-free output-size telemetry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AttemptTelemetry {
    /// Identity of the attempt that owns these measurements.
    pub attempt_id: String,
    /// Whether the attempt committed.
    pub status: AttemptStatus,
    /// Publication state of the augmented summary body size.
    pub summary_output_chars: SummaryOutputSize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ActiveAttempt {
    attempt_id: String,
    summary_output_chars: Option<usize>,
}

/// Per-attempt collector for augmented summary output size.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CompressionTelemetry {
    active: Option<ActiveAttempt>,
}

impl CompressionTelemetry {
    /// Create an empty collector.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Start a new attempt, discarding all measurements from the previous attempt.
    pub fn begin_attempt(&mut self, attempt_id: impl Into<String>) {
        self.active = Some(ActiveAttempt {
            attempt_id: attempt_id.into(),
            summary_output_chars: None,
        });
    }

    /// Measure an augmented summary body for the currently active attempt.
    pub fn record_summary_output(&mut self, summary: &str) {
        if let Some(active) = self.active.as_mut() {
            active.summary_output_chars = Some(char_count(summary));
        }
    }

    /// Publish a record for `attempt_id`, applying history-rewrite publication rules.
    #[must_use]
    pub fn finalize(
        &self,
        attempt_id: &str,
        status: AttemptStatus,
        history_rewritten: bool,
    ) -> AttemptTelemetry {
        let owns_record = self
            .active
            .as_ref()
            .is_some_and(|active| active.attempt_id == attempt_id);
        let output_chars = if status == AttemptStatus::Aborted && !history_rewritten {
            SummaryOutputSize::Omitted
        } else if owns_record {
            self.active
                .as_ref()
                .and_then(|active| active.summary_output_chars)
                .map_or(SummaryOutputSize::Null, SummaryOutputSize::Measured)
        } else {
            SummaryOutputSize::Omitted
        };
        AttemptTelemetry {
            attempt_id: attempt_id.to_owned(),
            status,
            summary_output_chars: output_chars,
        }
    }
}

/// Render the non-imitable elision marker with accurate counts.
#[must_use]
pub fn elision_marker(omitted: usize, total: usize) -> String {
    format!(
        "{ELISION_MARKER_PREFIX} {omitted} of {total} chars elided here by context compaction. \
         This is not original content; never reproduce it.⟫"
    )
}

/// Whether text contains the visible prefix and a numeric count of an elision marker.
#[must_use]
pub fn has_compression_marker(text: &str) -> bool {
    text.find(ELISION_MARKER_PREFIX).is_some_and(|start| {
        let after = start + ELISION_MARKER_PREFIX.len();
        text.get(after..)
            .is_some_and(|tail| tail.chars().any(|character| character.is_ascii_digit()))
    })
}

/// Cap `text` at `limit` characters, using the non-imitable marker on truncation.
#[must_use]
pub fn elide(text: &str, limit: usize) -> String {
    let total = char_count(text);
    if total <= limit {
        return text.to_owned();
    }
    let widest_marker = elision_marker(total, total);
    let marker_len = char_count(&widest_marker);
    if limit <= marker_len {
        return widest_marker;
    }
    let head = take_chars(text, limit.saturating_sub(marker_len));
    let kept = head.trim_end();
    let omitted = total.saturating_sub(char_count(kept));
    format!("{kept}{}", elision_marker(omitted, total))
}

/// The widest elision marker length for ordinary transcript sizes.
#[must_use]
pub fn elision_marker_max_chars() -> usize {
    char_count(&elision_marker(999_999_999_999, 999_999_999_999))
}

/// Render a mechanically extracted anchor index for `text`.
#[must_use]
pub fn build_anchor_index(text: &str, searchable: bool, carried: &[AnchorEntry]) -> String {
    let characters: Vec<char> = text.chars().collect();
    let ranked: Vec<Vec<AnchorEntry>> = ANCHOR_CATEGORIES
        .iter()
        .map(|category| rank_category(*category, &characters, carried))
        .collect();
    render_anchor_index(&ranked, searchable)
}

/// Render an anchor index from transcript rows, reusing carried exact entries.
#[must_use]
pub fn build_region_anchor_index(
    transcript: &[CompactionRow],
    searchable: bool,
    carried: &[AnchorEntry],
) -> String {
    let text = transcript
        .iter()
        .map(|entry| entry.content.as_str())
        .collect::<Vec<&str>>()
        .join("\n");
    build_anchor_index(&text, searchable, carried)
}

/// Parse the exact entries listed by a rendered anchor index.
///
/// Error values occupy one line each, so commas inside an error are preserved. Legacy `errors:`
/// lines are split only where another recognized error begins.
#[must_use]
pub fn anchor_index_entries(section: &str) -> Vec<AnchorEntry> {
    let mut parsed = Vec::new();
    for raw_line in section.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let Some((label, body)) = line.split_once(": ") else {
            continue;
        };
        if label.is_empty()
            || char_count(label) > 40
            || !label.chars().all(|character| {
                character.is_ascii_alphabetic() || character == '/' || character == ' '
            })
        {
            continue;
        }
        if label == ERROR_LINE_LABEL {
            parsed.extend(parse_anchor_entry(AnchorCategory::Errors, body));
            continue;
        }
        let Some(category) = AnchorCategory::from_rendered_label(label) else {
            continue;
        };
        let pieces = if category == AnchorCategory::Errors {
            legacy_error_pieces(body)
        } else {
            body.split(ERROR_JOINER).collect::<Vec<&str>>()
        };
        for piece in pieces {
            parsed.extend(parse_anchor_entry(category, piece));
        }
    }
    parsed
}

/// Remove every code-built section from `text`, preserving surrounding narrative.
#[must_use]
pub fn without_code_built_sections(text: &str) -> String {
    let sections = code_built_spans(text);
    if sections.is_empty() {
        return text.to_owned();
    }
    let mut kept = String::new();
    let mut cursor = 0;
    for section_range in sections {
        if let Some(prefix) = text.get(cursor..section_range.start) {
            kept.push_str(prefix);
        }
        cursor = section_range.end;
    }
    if let Some(suffix) = text.get(cursor..) {
        kept.push_str(suffix);
    }
    kept.trim_end().to_owned()
}

/// Recover exact quotes and anchor entries from every code-built section in `summary`.
#[must_use]
pub fn carried_sections(summary: &str) -> CarriedSections {
    let mut recovered_quotes = Vec::new();
    let mut seen_quotes = HashSet::new();
    let mut recovered_anchors = Vec::new();
    let mut seen_anchors = HashSet::new();
    for section_range in code_built_spans(summary) {
        let Some(section) = summary.get(section_range.start..section_range.end) else {
            continue;
        };
        match section_range.heading {
            CodeHeading::Anchor => {
                for entry in anchor_index_entries(section) {
                    let key = (entry.category, entry.value.clone());
                    if seen_anchors.insert(key) {
                        recovered_anchors.push(entry);
                    }
                }
            }
            CodeHeading::UserMessages => {
                for quote_entry in parse_quote_section(section) {
                    if seen_quotes.insert(quote_entry.text.clone()) {
                        recovered_quotes.push(quote_entry);
                    }
                }
            }
            CodeHeading::Recovery => {}
        }
    }
    CarriedSections {
        quotes: recovered_quotes,
        anchors: recovered_anchors,
    }
}

/// Build the deterministic recovery footer for one compacted region.
#[must_use]
pub fn build_recovery_footer(session_id: &str, region_len: usize, searchable: bool) -> String {
    if session_id.is_empty() {
        return String::new();
    }
    let preserved = format!(
        "\n\n{RECOVERY_HEADING}\nThe {region_len} compacted message(s) remain fully preserved in session history."
    );
    if !searchable {
        return preserved;
    }
    format!(
        "{preserved} If you need any detail this summary does not carry (exact command output, file contents, error text, earlier visible messages), recover it with: session_search(query='<keywords>', session_id='{session_id}', role_filter='user,assistant,tool', detail='full'); do not guess at lost specifics when you can look them up."
    )
}

/// Rewrite generated recovery and anchor-trailer text for the tools available now.
#[must_use]
pub fn regate_recovery_text(text: &str, session_id: &str, searchable: bool) -> String {
    let (mut stripped, count) = strip_recovery_footer(text);
    if let Some(count) = count {
        stripped.push_str(&build_recovery_footer(session_id, count, searchable));
    }
    gate_anchor_trailer(&stripped, searchable)
}

/// Prepare a previous summary for an iterative summarization request.
///
/// Lean mode removes every code-built section. Other modes still strip the old recovery footer and
/// rewrite a stale anchor trailer before the previous summary is reused.
#[must_use]
pub fn prepare_previous_summary(
    previous_summary: &str,
    lean: bool,
    searchable: bool,
    session_id: &str,
) -> String {
    if lean {
        return without_code_built_sections(previous_summary);
    }
    regate_recovery_text(previous_summary, session_id, searchable)
}

/// Render the canonical prune marker for one skill name.
#[must_use]
pub fn skill_pruned_marker(name: &str) -> String {
    format!("[SKILL_PRUNED: content lost in compression; reload with skill_view(name='{name}')]")
}

/// Extract unique skill names named by canonical prune markers, in appearance order.
#[must_use]
pub fn extract_pruned_skill_names(text: &str) -> Vec<String> {
    let mut skill_names = Vec::new();
    let mut seen = HashSet::new();
    let mut cursor = 0;
    while let Some(relative) = text
        .get(cursor..)
        .and_then(|tail| tail.find("[SKILL_PRUNED:"))
    {
        let start = cursor + relative;
        let Some(close_relative) = text.get(start..).and_then(|tail| tail.find(']')) else {
            break;
        };
        let end = start + close_relative;
        let Some(fragment) = text.get(start..end) else {
            break;
        };
        if let Some(marker_name) = canonical_marker_name(fragment)
            .filter(|candidate| seen.insert(String::from(*candidate)))
        {
            skill_names.push(marker_name.to_owned());
        }
        cursor = end.saturating_add(1);
    }
    skill_names
}

/// Render the code-built quoted-user-message section.
///
/// `carried` is newest first and must contain only material selected for carrying. In normal mode
/// the oldest item is reserved as the opening brief and receives the larger cap. Every other item
/// is quoted newest first under the shared budget.
#[must_use]
pub fn build_verbatim_user_section(
    rows: &[CompactionRow],
    opening_only: bool,
    carried: &[CarriedQuote],
) -> String {
    let (budget, cap, mut selected) = if opening_only {
        (
            ACTIVE_TASK_BUDGET_CHARS,
            ACTIVE_TASK_BUDGET_CHARS / 2,
            quote_items_from_rows(rows, true),
        )
    } else {
        let region = quote_items_from_rows(rows, false);
        let (historical_rows, mut current_rows): (Vec<QuoteItem>, Vec<QuoteItem>) =
            region.into_iter().partition(|entry| entry.old);
        current_rows.extend(carried.iter().map(|source| QuoteItem {
            content: source.text.clone(),
            old: true,
            voice_transcript: None,
        }));
        current_rows.extend(historical_rows);
        (
            USER_MESSAGE_BUDGET_CHARS,
            USER_MESSAGE_MAX_CHARS,
            current_rows,
        )
    };
    let opening = if opening_only { None } else { selected.pop() };
    let opening_reserve = opening.as_ref().map_or(0, |item| {
        OPENING_BRIEF_MAX_CHARS.min(char_count(&item.content))
    });
    let selection_budget = budget.saturating_sub(opening_reserve);
    let mut collected = Vec::new();
    let mut quoted_lines = HashSet::new();
    let mut used = 0usize;
    for candidate in selected {
        let room = selection_budget.saturating_sub(used);
        if room == 0 {
            break;
        }
        let Some(rendered) = quote_item(&candidate, cap, room, &mut quoted_lines) else {
            break;
        };
        used = used.saturating_add(rendered.used);
        collected.push(rendered.block);
    }
    if let Some(last_item) = opening {
        let room = budget.saturating_sub(used);
        if room > 0
            && let Some(rendered) =
                quote_item(&last_item, OPENING_BRIEF_MAX_CHARS, room, &mut quoted_lines)
        {
            collected.push(rendered.block);
        }
    }
    format_user_quotes(opening_only, &collected)
}

/// Build a complete committed summary from a narrative and the prior summary.
///
/// Copies of code-built sections in the narrative are discarded before the output cap. Prune markers
/// observed anywhere before that removal are restored once. The previous summary supplies exact
/// anchors and only its oldest quote, rendered as older than every later correction.
#[must_use]
pub fn build_compaction_summary(
    narrative: &str,
    previous_summary: Option<&str>,
    rows: &[CompactionRow],
    policy: SummaryPolicy<'_>,
) -> String {
    let previous = previous_summary.unwrap_or("");
    let mut skill_names = Vec::new();
    let mut unique_names = HashSet::new();
    for candidate in extract_pruned_skill_names(narrative)
        .into_iter()
        .chain(extract_pruned_skill_names(previous))
    {
        if skill_names.len() >= MAX_PRUNED_SKILL_MARKERS {
            break;
        }
        if unique_names.insert(candidate.clone()) {
            skill_names.push(candidate);
        }
    }
    let cleaned = dedupe_canonical_pruned_markers(&without_code_built_sections(narrative));
    let mut body = elide(&cleaned, policy.narrative_cap_chars);
    body = reattach_pruned_markers(&body, &skill_names);
    augment_summary(&body, previous, rows, policy)
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct QuoteItem {
    content: String,
    old: bool,
    voice_transcript: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct RenderedQuote {
    block: String,
    used: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CodeHeading {
    Anchor,
    UserMessages,
    Recovery,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SectionSpan {
    start: usize,
    end: usize,
    heading: CodeHeading,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct RankState {
    count: usize,
    last_seen: Option<usize>,
    carried_rank: Option<usize>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Span {
    start: usize,
    end: usize,
}

fn augment_summary(
    narrative: &str,
    previous: &str,
    rows: &[CompactionRow],
    policy: SummaryPolicy<'_>,
) -> String {
    let carried = carried_sections(previous);
    let anchor_section = build_region_anchor_index(rows, policy.searchable, &carried.anchors);
    let mut brief_quotes = Vec::new();
    if let Some(carried_brief) = carried.quotes.last() {
        brief_quotes.push(carried_brief.clone());
    }
    let quote_section = build_verbatim_user_section(rows, false, &brief_quotes);
    let footer = build_recovery_footer(policy.session_id, rows.len(), policy.searchable);
    let mut summary = narrative.trim_end().to_owned();
    summary.push_str(&anchor_section);
    summary.push_str(&quote_section);
    summary.push_str(&footer);
    summary
}

fn dedupe_canonical_pruned_markers(text: &str) -> String {
    let mut output = String::new();
    let mut seen = HashSet::new();
    let mut cursor = 0;
    while let Some(relative) = text
        .get(cursor..)
        .and_then(|tail| tail.find("[SKILL_PRUNED:"))
    {
        let start = cursor + relative;
        let Some(close_relative) = text.get(start..).and_then(|tail| tail.find(']')) else {
            break;
        };
        let end = start + close_relative;
        let Some(fragment) = text.get(start..end) else {
            break;
        };
        output.push_str(text.get(cursor..start).unwrap_or_default());
        if let Some(name) = canonical_marker_name(fragment) {
            if seen.insert(name.to_owned()) {
                output.push_str(&skill_pruned_marker(name));
            }
        } else {
            output.push_str(text.get(start..=end).unwrap_or_default());
        }
        cursor = end.saturating_add(1);
    }
    output.push_str(text.get(cursor..).unwrap_or_default());
    output
}

fn reattach_pruned_markers(text: &str, skill_names: &[String]) -> String {
    let missing: Vec<String> = skill_names
        .iter()
        .take(MAX_PRUNED_SKILL_MARKERS)
        .map(|name| skill_pruned_marker(name.as_str()))
        .filter(|marker| !text.contains(marker.as_str()))
        .collect();
    if missing.is_empty() {
        return text.to_owned();
    }
    format!("{text}\n\n## Pruned Skills\n{}", missing.join("\n"))
}

fn canonical_marker_name(fragment: &str) -> Option<&str> {
    let needle = "reload with skill_view(name='";
    let start = fragment.find(needle)? + needle.len();
    let tail = fragment.get(start..)?;
    let end = tail.find('\'')?;
    tail.get(..end).filter(|name| !name.is_empty())
}

fn quote_items_from_rows(transcript: &[CompactionRow], opening_only: bool) -> Vec<QuoteItem> {
    transcript
        .iter()
        .rev()
        .filter_map(|entry| {
            if entry.role != RowRole::User || entry.synthetic {
                return None;
            }
            if opening_only && !entry.before_previous_summary {
                return None;
            }
            let spoken = entry.voice_transcript.as_deref().is_some_and(|voice| {
                split_python_lines(voice)
                    .into_iter()
                    .any(|line| line.starts_with("User:"))
            });
            if entry.content.trim().is_empty() && !spoken {
                return None;
            }
            Some(QuoteItem {
                content: entry.content.clone(),
                old: entry.before_previous_summary,
                voice_transcript: entry.voice_transcript.clone(),
            })
        })
        .collect()
}

fn quote_item(
    source: &QuoteItem,
    limit: usize,
    room: usize,
    quoted_lines: &mut HashSet<String>,
) -> Option<RenderedQuote> {
    let text = source.voice_transcript.as_deref().map_or_else(
        || source.content.clone(),
        |transcript| {
            render_voice_content(
                &source.content,
                transcript,
                Some(limit.min(room)),
                Some(quoted_lines),
            )
        },
    );
    let text = text.trim();
    let text_len = char_count(text);
    if text_len > room && room <= elision_marker_max_chars() {
        return None;
    }
    let target = limit.min(room);
    let capped = if text_len > target {
        elide(text, target)
    } else {
        text.to_owned()
    };
    let used = char_count(&capped);
    let quoted_body = capped.replace('\n', "\n> ");
    let block = if source.old {
        format!("{OLD_QUOTE_LABEL}\n> {quoted_body}")
    } else {
        format!("> {quoted_body}")
    };
    for line in split_python_lines(&capped) {
        quoted_lines.insert(line.to_owned());
    }
    Some(RenderedQuote { block, used })
}

fn format_user_quotes(opening_only: bool, collected: &[String]) -> String {
    if collected.is_empty() {
        return String::new();
    }
    let mut note = if opening_only {
        "Only the opening user messages, shortened. Each still applies unless a later change is recorded above."
            .to_owned()
    } else {
        "Selected user messages, newest first. Prefer the user's words to paraphrases of the same request, but later changes recorded above take precedence even when not quoted here"
            .to_owned()
    };
    if !opening_only
        && collected
            .iter()
            .any(|block| block.starts_with(OLD_QUOTE_LABEL))
    {
        note.push_str(". A quote under ");
        note.push_str(OLD_QUOTE_LABEL);
        note.push_str(" loses to any later change recorded above");
    }
    note.push('.');
    format!(
        "\n\n{USER_MESSAGES_HEADING}\n{}\n({note})",
        collected.join("\n\n")
    )
}

fn split_python_lines(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut start = 0usize;
    let mut chars = text.char_indices().peekable();
    while let Some((index, ch)) = chars.next() {
        let is_sep = matches!(
            ch,
            '\n' | '\r'
                | '\u{000b}'
                | '\u{000c}'
                | '\u{001c}'
                | '\u{001d}'
                | '\u{001e}'
                | '\u{0085}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if is_sep {
            lines.push(text.get(start..index).unwrap_or_default());
            let mut next_start = index.saturating_add(ch.len_utf8());
            if ch == '\r'
                && let Some(&(lf_index, '\n')) = chars.peek()
            {
                chars.next();
                next_start = lf_index.saturating_add(1);
            }
            start = next_start;
        }
    }
    if start < text.len() {
        lines.push(text.get(start..).unwrap_or_default());
    }
    lines
}

fn render_voice_content(
    content: &str,
    transcript: &str,
    budget: Option<usize>,
    quoted_lines: Option<&HashSet<String>>,
) -> String {
    let mut spoken: Vec<&str> = split_python_lines(transcript)
        .into_iter()
        .filter(|line| line.starts_with("User:"))
        .filter(|line| quoted_lines.is_none_or(|already_quoted| !already_quoted.contains(*line)))
        .collect();
    if let Some(limit) = budget {
        let fixed = char_count(content)
            .saturating_add(char_count(VOICE_HEAD))
            .saturating_add(2);
        let mut room = limit.saturating_sub(fixed);
        let mut kept = Vec::new();
        for line in spoken.iter().rev().copied() {
            let cost = char_count(line).saturating_add(1);
            if cost <= room {
                room = room.saturating_sub(cost);
                kept.push(line);
            }
        }
        kept.reverse();
        spoken = kept;
    }
    if spoken.is_empty() {
        return content.to_owned();
    }
    format!("{content}\n{VOICE_HEAD}{}\n]", spoken.join("\n"))
}

fn gate_anchor_trailer(text: &str, searchable: bool) -> String {
    let stale = anchor_trailer(!searchable);
    let current = anchor_trailer(searchable);
    text.replace(&stale, &current)
}

fn anchor_trailer(searchable: bool) -> String {
    format!(
        "{ANCHOR_TRAILER_LEAD}{}",
        if searchable {
            ANCHOR_TRAILER_SEARCH
        } else {
            ANCHOR_TRAILER_PLAIN
        }
    )
}

fn find_recovery_heading(text: &str) -> Option<usize> {
    text.match_indices(RECOVERY_HEADING)
        .find_map(|(position, _)| {
            let starts_line = position == 0
                || text
                    .get(..position)
                    .is_some_and(|prefix| prefix.ends_with('\n'));
            let ends_line = text
                .get(position.saturating_add(RECOVERY_HEADING.len())..)
                .is_none_or(|suffix| suffix.starts_with('\n') || suffix.starts_with('\r'));
            (starts_line && ends_line).then_some(position)
        })
}

fn strip_recovery_footer(text: &str) -> (String, Option<usize>) {
    let mut stripped = text.to_owned();
    let mut count = None;
    while let Some(start) = find_recovery_heading(&stripped) {
        let search_start = start.saturating_add(RECOVERY_HEADING.len());
        let end = stripped
            .get(search_start..)
            .and_then(|tail| tail.find("\n## "))
            .map(|relative| search_start + relative);
        let section_end = end.unwrap_or(stripped.len());
        if let Some(found) = stripped.get(start..section_end).and_then(preserved_count) {
            count = Some(found);
        }
        let mut replacement = stripped
            .get(..start)
            .unwrap_or_default()
            .trim_end_matches('\n')
            .to_owned();
        if let Some(offset) = end {
            let after = stripped.get(offset..).unwrap_or_default();
            replacement = format!("{replacement}\n{after}");
        }
        stripped = replacement;
    }
    (stripped, count)
}

fn preserved_count(section: &str) -> Option<usize> {
    let marker = "The ";
    let start = section.find(marker)? + marker.len();
    let tail = section.get(start..)?;
    let digits = tail
        .char_indices()
        .take_while(|(_, character)| character.is_ascii_digit())
        .map(|(index, _)| index)
        .last()?;
    let number = tail.get(..=digits)?;
    let rest = tail.get(digits.saturating_add(1)..)?;
    rest.starts_with(" compacted message(s) remain fully preserved")
        .then_some(parse_decimal(number))
}

fn code_built_spans(text: &str) -> Vec<SectionSpan> {
    let mut ranges = Vec::new();
    let mut offset = 0;
    let mut open: Option<(usize, CodeHeading)> = None;
    for line in text.split('\n') {
        if line.starts_with("## ") {
            if let Some((start, heading)) = open.take() {
                ranges.push(SectionSpan {
                    start,
                    end: offset,
                    heading,
                });
            }
            if let Some(heading) = code_heading(line) {
                open = Some((offset, heading));
            }
        }
        offset = offset.saturating_add(line.len()).saturating_add(1);
    }
    if let Some((start, heading)) = open {
        ranges.push(SectionSpan {
            start,
            end: text.len(),
            heading,
        });
    }
    ranges
}

fn code_heading(line: &str) -> Option<CodeHeading> {
    match line.trim_end() {
        ANCHOR_HEADING => Some(CodeHeading::Anchor),
        USER_MESSAGES_HEADING => Some(CodeHeading::UserMessages),
        RECOVERY_HEADING => Some(CodeHeading::Recovery),
        _ => None,
    }
}

fn parse_quote_section(section: &str) -> Vec<CarriedQuote> {
    let mut recovered = Vec::new();
    let mut buffered = Vec::new();
    let mut is_old = false;
    let mut labeled_before = false;
    for raw in section.split('\n').skip(1).chain(std::iter::once("")) {
        let without_cr = raw.strip_suffix('\r').unwrap_or(raw);
        if raw.starts_with("> ") || without_cr == ">" {
            if buffered.is_empty() {
                is_old = labeled_before;
                labeled_before = false;
            }
            buffered.push(raw.strip_prefix("> ").unwrap_or_default().to_owned());
            continue;
        }
        let text = buffered.join("\n");
        let text = text.trim();
        if !text.is_empty() {
            recovered.push(CarriedQuote {
                text: text.to_owned(),
                old: is_old,
            });
        }
        buffered.clear();
        labeled_before = raw.trim() == OLD_QUOTE_LABEL;
    }
    recovered
}

fn render_anchor_index(ranked: &[Vec<AnchorEntry>], searchable: bool) -> String {
    let mut admitted = vec![Vec::new(); ranked.len()];
    let mut used = 0usize;
    for (category_index, category_entries) in ranked.iter().enumerate() {
        if let Some(top_entry) = category_entries.first() {
            let rendered = render_anchor(top_entry);
            let cost = anchor_cost(top_entry.category, &rendered, false);
            if used.saturating_add(cost) <= ANCHOR_BUDGET_CHARS {
                admitted[category_index].push(0);
                used = used.saturating_add(cost);
            }
        }
    }
    for (category_index, category_entries) in ranked.iter().enumerate() {
        for (entry_index, candidate) in category_entries.iter().enumerate().skip(1) {
            let rendered = render_anchor(candidate);
            let cost = anchor_cost(
                candidate.category,
                &rendered,
                !admitted[category_index].is_empty(),
            );
            if used.saturating_add(cost) <= ANCHOR_BUDGET_CHARS {
                admitted[category_index].push(entry_index);
                used = used.saturating_add(cost);
            }
        }
    }
    let mut lines = Vec::new();
    for (category_index, category_entries) in ranked.iter().enumerate() {
        for entry_index in &admitted[category_index] {
            let Some(candidate) = category_entries.get(*entry_index) else {
                continue;
            };
            let rendered = render_anchor(candidate);
            if candidate.category == AnchorCategory::Errors {
                lines.push(format!("{ERROR_LINE_LABEL}: {rendered}"));
            }
        }
        if category_entries
            .first()
            .is_some_and(|candidate| candidate.category != AnchorCategory::Errors)
            && !admitted[category_index].is_empty()
        {
            let values = admitted[category_index]
                .iter()
                .filter_map(|entry_index| category_entries.get(*entry_index))
                .map(render_anchor)
                .collect::<Vec<String>>();
            if !values.is_empty() {
                let label = category_entries
                    .first()
                    .map_or("", |candidate| candidate.category.label());
                lines.push(format!("{label}: {}", values.join(ERROR_JOINER)));
            }
        }
    }
    if lines.is_empty() {
        return String::new();
    }
    format!(
        "\n\n{ANCHOR_HEADING}\n{}{}",
        lines.join("\n"),
        anchor_trailer(searchable)
    )
}

fn anchor_cost(category: AnchorCategory, rendered: &str, has_admitted: bool) -> usize {
    let prefix = if category == AnchorCategory::Errors {
        char_count(ERROR_LINE_LABEL).saturating_add(2)
    } else if has_admitted {
        char_count(ERROR_JOINER)
    } else {
        char_count(category.label()).saturating_add(2)
    };
    prefix.saturating_add(char_count(rendered))
}

fn rank_category(
    category: AnchorCategory,
    characters: &[char],
    carried: &[AnchorEntry],
) -> Vec<AnchorEntry> {
    let mut counts: HashMap<String, RankState> = HashMap::new();
    for (seen_index, span) in scan_category(category, characters).iter().enumerate() {
        let raw = span_text(characters, *span);
        let value = raw.trim().trim_end_matches(['.', ',', ';', ':']).to_owned();
        if value.is_empty() || is_anchor_noise(&value) {
            continue;
        }
        let tally = counts.entry(value).or_default();
        tally.count = tally.count.saturating_add(1);
        tally.last_seen = Some(seen_index);
    }
    for (source_position, carried_entry) in carried.iter().enumerate() {
        if carried_entry.category != category || is_anchor_noise(&carried_entry.value) {
            continue;
        }
        let tally = counts.entry(carried_entry.value.clone()).or_default();
        tally.count = tally.count.saturating_add(carried_entry.count);
        if tally.carried_rank.is_none() {
            tally.carried_rank = Some(source_position);
        }
    }
    let mut ordered: Vec<(String, RankState)> = counts.into_iter().collect();
    ordered.sort_by(|left, right| {
        right
            .1
            .count
            .cmp(&left.1.count)
            .then_with(|| compare_rank_state(&left.1, &right.1))
    });
    ordered
        .into_iter()
        .take(category.cap())
        .map(|(value, tally)| AnchorEntry::new(category, value, tally.count))
        .collect()
}

fn compare_rank_state(left: &RankState, right: &RankState) -> std::cmp::Ordering {
    use std::cmp::Ordering;

    match (left.last_seen, right.last_seen) {
        (Some(left_seen), Some(right_seen)) => right_seen.cmp(&left_seen),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => left
            .carried_rank
            .zip(right.carried_rank)
            .map_or(Ordering::Equal, |(first_rank, second_rank)| {
                first_rank.cmp(&second_rank)
            }),
    }
}

fn is_anchor_noise(value: &str) -> bool {
    ANCHOR_NOISE
        .iter()
        .any(|noise| value.eq_ignore_ascii_case(noise))
}

fn render_anchor(entry: &AnchorEntry) -> String {
    if entry.count > 1 || ends_with_count_suffix(&entry.value) {
        format!("{}(x{})", entry.value, entry.count)
    } else {
        entry.value.clone()
    }
}

fn ends_with_count_suffix(value: &str) -> bool {
    let Some(open) = value.rfind("(x") else {
        return false;
    };
    if !value.ends_with(')') || open.saturating_add(2) >= value.len().saturating_sub(1) {
        return false;
    }
    value
        .get(open.saturating_add(2)..value.len().saturating_sub(1))
        .is_some_and(|digits| digits.chars().all(|character| character.is_ascii_digit()))
}

fn parse_anchor_entry(category: AnchorCategory, rendered: &str) -> Option<AnchorEntry> {
    let rendered = rendered.trim();
    if rendered.is_empty() {
        return None;
    }
    if let Some((value, count)) = split_rendered_count(rendered) {
        let value = value.trim();
        if value.is_empty() {
            return None;
        }
        return Some(AnchorEntry::new(category, value, count));
    }
    Some(AnchorEntry::new(category, rendered, 1))
}

fn split_rendered_count(rendered: &str) -> Option<(&str, usize)> {
    let open = rendered.rfind("(x")?;
    if !rendered.ends_with(')') {
        return None;
    }
    let digits = rendered.get(open.saturating_add(2)..rendered.len().saturating_sub(1))?;
    if digits.is_empty() || !digits.chars().all(|character| character.is_ascii_digit()) {
        return None;
    }
    let value = rendered.get(..open)?;
    Some((value, parse_decimal(digits)))
}

fn legacy_error_pieces(body: &str) -> Vec<&str> {
    let mut boundaries = vec![0];
    let mut search_at = 0;
    while let Some(relative) = body
        .get(search_at..)
        .and_then(|tail| tail.find(ERROR_JOINER))
    {
        let joiner_at = search_at + relative;
        let next = joiner_at.saturating_add(ERROR_JOINER.len());
        if body.get(next..).is_some_and(starts_with_error_at_boundary) {
            boundaries.push(next);
        }
        search_at = next;
    }
    let mut parts = Vec::new();
    for (position, from_at) in boundaries.iter().enumerate() {
        let until_at = boundaries.get(position + 1).copied().unwrap_or(body.len());
        let stop_at = until_at.saturating_sub(if position + 1 < boundaries.len() {
            ERROR_JOINER.len()
        } else {
            0
        });
        if let Some(part) = body.get(*from_at..stop_at) {
            parts.push(part);
        }
    }
    parts
}

fn starts_with_error_at_boundary(text: &str) -> bool {
    let characters: Vec<char> = text.chars().collect();
    !characters.is_empty() && error_keyword_end(&characters, 0).is_some()
}

fn parse_decimal(value: &str) -> usize {
    value
        .chars()
        .filter(char::is_ascii_digit)
        .fold(0, |total, character| {
            total
                .saturating_mul(10)
                .saturating_add(decimal_digit(character))
        })
}

fn decimal_digit(character: char) -> usize {
    match character {
        '1' => 1,
        '2' => 2,
        '3' => 3,
        '4' => 4,
        '5' => 5,
        '6' => 6,
        '7' => 7,
        '8' => 8,
        '9' => 9,
        _ => 0,
    }
}

fn scan_category(category: AnchorCategory, characters: &[char]) -> Vec<Span> {
    match category {
        AnchorCategory::Issues => scan_issues(characters),
        AnchorCategory::Commits => scan_commits(characters),
        AnchorCategory::Branches => scan_branches(characters),
        AnchorCategory::Files => scan_files(characters),
        AnchorCategory::Errors => scan_errors(characters),
        AnchorCategory::Handles => scan_handles(characters),
        AnchorCategory::Urls => scan_urls(characters),
    }
}

fn scan_issues(characters: &[char]) -> Vec<Span> {
    let mut found = Vec::new();
    let mut index = 0;
    while let Some(symbol) = characters.get(index) {
        if *symbol == '#' {
            let digits_start = index.saturating_add(1);
            let mut end = digits_start;
            while characters.get(end).is_some_and(char::is_ascii_digit) {
                end = end.saturating_add(1);
            }
            let digits = end.saturating_sub(digits_start);
            if (3..=6).contains(&digits) && is_word_boundary_after(characters, end) {
                found.push(Span { start: index, end });
                index = end;
                continue;
            }
        }
        index = index.saturating_add(1);
    }
    found
}

fn scan_commits(characters: &[char]) -> Vec<Span> {
    let mut found = Vec::new();
    let mut index = 0;
    while let Some(symbol) = characters.get(index) {
        if is_lower_hex(*symbol) && is_word_boundary_before(characters, index) {
            let mut end = index.saturating_add(1);
            while characters
                .get(end)
                .is_some_and(|value| is_lower_hex(*value))
            {
                end = end.saturating_add(1);
            }
            let length = end.saturating_sub(index);
            if (9..=40).contains(&length) && is_word_boundary_after(characters, end) {
                found.push(Span { start: index, end });
            }
            index = end;
            continue;
        }
        index = index.saturating_add(1);
    }
    found
}

fn scan_branches(characters: &[char]) -> Vec<Span> {
    let mut found = Vec::new();
    let mut index = 0;
    while index < characters.len() {
        if !is_word_boundary_before(characters, index) {
            index = index.saturating_add(1);
            continue;
        }
        let mut matched = None;
        for kind in BRANCH_KINDS {
            if starts_with_text(characters, index, kind) {
                let slash = index.saturating_add(kind.chars().count());
                if characters.get(slash) == Some(&'/') {
                    matched = Some(slash.saturating_add(1));
                    break;
                }
            }
        }
        let Some(body_start) = matched else {
            index = index.saturating_add(1);
            continue;
        };
        let mut end = body_start;
        while characters
            .get(end)
            .is_some_and(|value| is_branch_char(*value))
        {
            end = end.saturating_add(1);
        }
        let length = end.saturating_sub(body_start);
        if length >= 3 {
            let range_end = body_start.saturating_add(length.min(60));
            found.push(Span {
                start: index,
                end: range_end,
            });
            index = range_end;
            continue;
        }
        index = index.saturating_add(1);
    }
    found
}

fn scan_files(characters: &[char]) -> Vec<Span> {
    let mut found = Vec::new();
    let mut index = 0;
    while index < characters.len() {
        if is_word_boundary_before(characters, index)
            && characters
                .get(index)
                .is_some_and(|value| is_word_char(*value))
        {
            let mut run_end = index;
            while characters
                .get(run_end)
                .is_some_and(|value| is_path_char(*value))
            {
                run_end = run_end.saturating_add(1);
            }
            if let Some(file_range) = file_span_in_run(characters, index, run_end) {
                found.push(file_range);
                index = file_range.end;
                continue;
            }
            index = run_end.max(index.saturating_add(1));
            continue;
        }
        index = index.saturating_add(1);
    }
    found
}

fn file_span_in_run(characters: &[char], start: usize, run_end: usize) -> Option<Span> {
    for dot in (start.saturating_add(1)..run_end).rev() {
        if characters.get(dot) != Some(&'.') {
            continue;
        }
        let extension_start = dot.saturating_add(1);
        let Some(extension_length) = file_extension_len(characters, extension_start, run_end)
        else {
            continue;
        };
        let end = extension_start.saturating_add(extension_length);
        if !is_word_boundary_after(characters, end) {
            continue;
        }
        let Some(slash) = (start..dot)
            .rev()
            .find(|position| characters.get(*position) == Some(&'/'))
        else {
            continue;
        };
        if dot <= slash.saturating_add(1) {
            continue;
        }
        return Some(Span { start, end });
    }
    None
}

fn file_extension_len(characters: &[char], start: usize, run_end: usize) -> Option<usize> {
    for extension in FILE_EXTENSIONS {
        let length = extension.chars().count();
        let end = start.saturating_add(length);
        if end > run_end {
            continue;
        }
        if starts_with_text(characters, start, extension) && is_word_boundary_after(characters, end)
        {
            return Some(length);
        }
    }
    None
}

fn scan_errors(characters: &[char]) -> Vec<Span> {
    let mut found = Vec::new();
    let mut index = 0;
    while index < characters.len() {
        if let Some(keyword_stop) = error_keyword_end(characters, index) {
            let mut body_stop = keyword_stop;
            let mut extra = 0usize;
            while characters
                .get(body_stop)
                .is_some_and(|value| *value != '\n')
                && extra < 90
            {
                body_stop = body_stop.saturating_add(1);
                extra = extra.saturating_add(1);
            }
            found.push(Span {
                start: index,
                end: body_stop,
            });
            index = body_stop;
            continue;
        }
        index = index.saturating_add(1);
    }
    found
}

fn error_keyword_end(characters: &[char], start: usize) -> Option<usize> {
    if !is_word_boundary_before(characters, start) {
        return None;
    }
    let first = *characters.get(start)?;
    if !first.is_ascii_uppercase() {
        return None;
    }
    let mut run_stop = start;
    while characters
        .get(run_stop)
        .is_some_and(char::is_ascii_alphabetic)
    {
        run_stop = run_stop.saturating_add(1);
    }
    if !is_word_boundary_after(characters, run_stop) {
        return None;
    }
    let word = characters
        .get(start..run_stop)?
        .iter()
        .copied()
        .collect::<String>();
    (word.ends_with("Error") || ERROR_KEYWORDS.iter().any(|keyword| word == *keyword))
        .then_some(run_stop)
}

const ERROR_KEYWORDS: [&str; 5] = ["Exception", "ENOSPC", "EACCES", "SIGKILL", "Traceback"];

fn scan_handles(characters: &[char]) -> Vec<Span> {
    let mut found = Vec::new();
    let mut index = 0;
    while let Some(symbol) = characters.get(index) {
        if *symbol == '@' && is_word_boundary_before(characters, index) {
            let mut end = index.saturating_add(1);
            while characters
                .get(end)
                .is_some_and(|value| value.is_ascii_alphanumeric() || *value == '-')
            {
                end = end.saturating_add(1);
            }
            let length = end.saturating_sub(index).saturating_sub(1);
            if (3..=30).contains(&length) && is_word_boundary_after(characters, end) {
                found.push(Span { start: index, end });
                index = end;
                continue;
            }
            index = end;
            continue;
        }
        index = index.saturating_add(1);
    }
    found
}

fn scan_urls(characters: &[char]) -> Vec<Span> {
    let mut found = Vec::new();
    let mut index = 0;
    while index < characters.len() {
        let scheme_len = if starts_with_text(characters, index, "https://") {
            8
        } else if starts_with_text(characters, index, "http://") {
            7
        } else {
            index = index.saturating_add(1);
            continue;
        };
        let mut end = index.saturating_add(scheme_len);
        let mut length = 0usize;
        while characters
            .get(end)
            .is_some_and(|value| !value.is_whitespace() && !matches!(*value, ')' | '"' | '\''))
            && length < 110
        {
            end = end.saturating_add(1);
            length = length.saturating_add(1);
        }
        if length >= 10 {
            found.push(Span { start: index, end });
            index = end;
        } else {
            index = index.saturating_add(1);
        }
    }
    found
}

fn starts_with_text(characters: &[char], start: usize, text: &str) -> bool {
    let mut position = start;
    for expected in text.chars() {
        if characters.get(position) != Some(&expected) {
            return false;
        }
        position = position.saturating_add(1);
    }
    true
}

fn is_word_boundary_before(characters: &[char], index: usize) -> bool {
    index == 0
        || characters
            .get(index.saturating_sub(1))
            .is_some_and(|value| !is_word_char(*value))
}

fn is_word_boundary_after(characters: &[char], end: usize) -> bool {
    characters
        .get(end)
        .is_none_or(|value| !is_word_char(*value))
}

fn is_word_char(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

fn is_path_char(character: char) -> bool {
    is_word_char(character) || matches!(character, '.' | '/' | '-')
}

fn is_branch_char(character: char) -> bool {
    character.is_ascii_alphanumeric() || matches!(character, '.' | '/' | '-' | '_')
}

fn is_lower_hex(character: char) -> bool {
    character.is_ascii_digit() || matches!(character, 'a'..='f')
}

fn span_text(characters: &[char], span: Span) -> String {
    characters
        .get(span.start..span.end)
        .map_or_default(|slice| slice.iter().copied().collect())
}

fn char_count(text: &str) -> usize {
    text.chars().count()
}

fn take_chars(text: &str, limit: usize) -> String {
    text.chars().take(limit).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestRng {
        state: usize,
    }

    impl TestRng {
        fn new(seed: usize) -> Self {
            Self { state: seed }
        }

        fn advance(&mut self) -> usize {
            self.state = self
                .state
                .wrapping_mul(1_664_525)
                .wrapping_add(1_013_904_223);
            self.state
        }

        fn below(&mut self, upper: usize) -> usize {
            self.advance() % upper.max(1)
        }

        fn word(&mut self, minimum: usize, maximum: usize) -> String {
            const LETTERS: [char; 26] = [
                'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p',
                'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z',
            ];
            let length = minimum + self.below(maximum.saturating_sub(minimum).saturating_add(1));
            (0..length)
                .map(|_| LETTERS[self.below(LETTERS.len())])
                .collect()
        }

        fn sentence(&mut self) -> String {
            let words = 1 + self.below(5);
            (0..words)
                .map(|_| self.word(2, 9))
                .collect::<Vec<String>>()
                .join(" ")
        }
    }

    fn header_count(text: &str, heading: &str) -> usize {
        text.split('\n')
            .filter(|line| line.trim_end() == heading)
            .count()
    }

    fn section_body<'a>(text: &'a str, heading: &str) -> &'a str {
        let Some(start) = text.find(heading) else {
            return "";
        };
        let after = start.saturating_add(heading.len());
        let tail = text.get(after..).unwrap_or_default();
        tail.find("\n## ")
            .map_or(tail, |end| tail.get(..end).unwrap_or_default())
    }

    fn anchor_body(text: &str) -> &str {
        let body = section_body(text, ANCHOR_HEADING);
        body.find("\n(Exact identifiers")
            .map_or(body, |end| body.get(..end).unwrap_or_default())
    }

    #[test]
    fn coarse_index_rejects_plain_text_and_keeps_present_identifiers() {
        assert_eq!(build_anchor_index("", true, &[]), "");
        assert_eq!(build_anchor_index("plain words only", true, &[]), "");
        let samples = [
            "fix/router branch and #12345 touch src/core/mod.py",
            "ValueError: expected 3, got 4; see @alice and https://example.org/run/1",
            "commit abcdef1234567890 changed docs/readme.md",
        ];
        for text in samples {
            let index = build_anchor_index(text, true, &[]);
            assert!(index.contains(ANCHOR_HEADING));
            let entries = anchor_index_entries(&index);
            assert_ne!(entries, Vec::new());
            assert!(
                entries
                    .iter()
                    .all(|candidate| text.contains(candidate.value.as_str()))
            );
            assert!(anchor_body(&index).replace('\n', "").chars().count() <= ANCHOR_BUDGET_CHARS);
        }
    }

    #[test]
    fn generated_anchor_index_round_trips_through_its_own_carry() {
        let mut rng = TestRng::new(7);
        for _ in 0..40 {
            let mut fragments = Vec::new();
            for _ in 0..=rng.below(15) {
                fragments.push(match rng.below(6) {
                    0 => format!("ValueError: {}, got 4", rng.word(2, 6)),
                    1 => format!("#{}", 100 + rng.below(99_000)),
                    2 => format!("src/{}/{}.py", rng.word(2, 6), rng.word(2, 6)),
                    3 => format!(
                        "https://{}.org/src/{}.py#{}",
                        rng.word(2, 6),
                        rng.word(2, 6),
                        1_000 + rng.below(9_000)
                    ),
                    4 => format!("fix/{}-branch", rng.word(3, 8)),
                    _ => format!("KeyError: '{}', got 4", rng.word(2, 6)),
                });
            }
            let text = fragments.join(" ");
            let index = build_anchor_index(&text, true, &[]);
            let entries = anchor_index_entries(&index);
            assert_ne!(entries, Vec::new());
            assert_eq!(build_anchor_index("", true, &entries), index);
            let recovered = carried_sections(&format!("## Goal\nnarrative{index}"));
            assert_eq!(recovered.anchors, entries);
        }
    }

    #[test]
    fn legacy_error_lines_split_only_at_a_new_error() {
        let mut legacy = String::from(ANCHOR_HEADING);
        legacy.push_str("\nerrors: ValueError: expected 3, got 4, KeyError: 'a'(x2)");
        let entries = anchor_index_entries(&legacy);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].value, "ValueError: expected 3, got 4");
        assert_eq!(entries[0].count, 1);
        assert_eq!(entries[1].value, "KeyError: 'a'");
        assert_eq!(entries[1].count, 2);
    }

    #[test]
    fn carried_counts_keep_a_hot_anchor_when_the_category_is_full() {
        let one_offs = 79;
        let mut prior_parts = vec!["src/hot.py".to_owned(); 30];
        for index in 0..one_offs {
            prior_parts.push(format!("src/f{index:03}.py"));
        }
        let prior = build_anchor_index(&prior_parts.join("\n"), true, &[]);
        let carried = anchor_index_entries(&prior);
        let current = build_anchor_index("src/new.py src/new.py", true, &carried);
        let files = anchor_index_entries(&current)
            .into_iter()
            .filter(|entry| entry.category == AnchorCategory::Files)
            .map(|entry| entry.value)
            .collect::<Vec<String>>();
        assert_eq!(files.first().map(String::as_str), Some("src/hot.py"));
        assert!(files.iter().any(|value| value == "src/new.py"));
        assert_eq!(files.len(), AnchorCategory::Files.cap());
        let kept_one_offs = files
            .iter()
            .filter(|value| value.starts_with("src/f"))
            .cloned()
            .collect::<Vec<String>>();
        let expected = carried
            .iter()
            .filter(|entry| entry.value.starts_with("src/f"))
            .take(kept_one_offs.len())
            .map(|entry| entry.value.clone())
            .collect::<Vec<String>>();
        assert_eq!(kept_one_offs, expected);
    }

    #[test]
    fn a_large_category_never_removes_later_categories() {
        let mut parts = (0..78)
            .map(|index| format!("src/{}/m{index:03}.py", "d".repeat(70)))
            .collect::<Vec<String>>();
        parts.push("ValueError: fresh failure".to_owned());
        parts.push("https://example.org/run/1".to_owned());
        let index = build_anchor_index(&parts.join("\n"), true, &[]);
        let categories = anchor_index_entries(&index)
            .into_iter()
            .map(|entry| entry.category)
            .collect::<HashSet<AnchorCategory>>();
        assert!(categories.contains(&AnchorCategory::Files));
        assert!(categories.contains(&AnchorCategory::Errors));
        assert!(categories.contains(&AnchorCategory::Urls));
        let body = anchor_body(&index).replace('\n', "");
        assert!(body.chars().count() <= ANCHOR_BUDGET_CHARS);
    }

    #[test]
    fn oversized_entry_does_not_block_later_small_entries() {
        let small = (0..60)
            .map(|index| format!("src/pkg/mod{index:03}.py"))
            .collect::<Vec<String>>();
        let mut parts = vec![format!("src/{}.py", "h".repeat(6_500))];
        parts.extend(small.iter().cloned());
        parts.extend([
            "ValueError: one".to_owned(),
            "KeyError: two".to_owned(),
            "https://example.org/a/1".to_owned(),
            "https://example.org/b/2".to_owned(),
        ]);
        let recovered = anchor_index_entries(&build_anchor_index(&parts.join("\n"), true, &[]))
            .into_iter()
            .map(|entry| entry.value)
            .collect::<HashSet<String>>();
        for expected in [
            "ValueError: one",
            "KeyError: two",
            "https://example.org/a/1",
            "https://example.org/b/2",
        ] {
            assert!(recovered.contains(expected));
        }
        assert!(small.iter().all(|value| recovered.contains(value)));
    }

    #[test]
    fn scanners_keep_exact_values_for_each_category() {
        let text = "fix/router touched src/core/mod.tsx. ValueError: expected 3, got 4\n\
                    Traceback follows abcdef1234567890 and @alice, see https://example.org/run/1.";
        let index = build_anchor_index(text, true, &[]);
        let values = anchor_index_entries(&index)
            .into_iter()
            .map(|entry| (entry.category, entry.value))
            .collect::<HashSet<(AnchorCategory, String)>>();
        for expected in [
            (AnchorCategory::Branches, "fix/router".to_owned()),
            (AnchorCategory::Files, "src/core/mod.tsx".to_owned()),
            (
                AnchorCategory::Errors,
                "ValueError: expected 3, got 4".to_owned(),
            ),
            (AnchorCategory::Commits, "abcdef1234567890".to_owned()),
            (AnchorCategory::Handles, "@alice".to_owned()),
            (AnchorCategory::Urls, "https://example.org/run/1".to_owned()),
        ] {
            assert!(values.contains(&expected), "missing {expected:?}");
        }
        assert!(anchor_index_entries(&index)
            .iter()
            .all(|entry| entry.category != AnchorCategory::Handles
                || entry.value != "@teknium"));
    }

    fn test_policy() -> SummaryPolicy<'static> {
        SummaryPolicy::new("session-parity", true, 1_600)
    }

    fn headings_once(summary: &str) -> bool {
        [ANCHOR_HEADING, USER_MESSAGES_HEADING, RECOVERY_HEADING]
            .iter()
            .all(|heading| header_count(summary, heading) == 1)
    }

    #[test]
    fn quote_section_round_trips_with_old_labels() {
        let mut rng = TestRng::new(11);
        for _ in 0..30 {
            let count = 1 + rng.below(5);
            let old = rng.below(count.saturating_add(1));
            let asks = (0..count).map(|_| rng.sentence()).collect::<Vec<String>>();
            let rows = asks
                .iter()
                .enumerate()
                .map(|(index, spoken)| {
                    let record = CompactionRow::user(spoken.clone());
                    if index < old { record.older() } else { record }
                })
                .collect::<Vec<CompactionRow>>();
            let section = build_verbatim_user_section(&rows, false, &[]);
            let carried = carried_sections(&format!("## Goal\nnarrative{section}"));
            let expected = asks
                .iter()
                .enumerate()
                .rev()
                .map(|(index, spoken)| (spoken.clone(), index < old))
                .collect::<Vec<(String, bool)>>();
            let actual = carried
                .quotes
                .iter()
                .map(|entry| (entry.text.clone(), entry.old))
                .collect::<Vec<(String, bool)>>();
            assert_eq!(actual, expected);
            let everything_old = build_verbatim_user_section(
                &rows
                    .iter()
                    .map(|record| CompactionRow::user(record.content.clone()).older())
                    .collect::<Vec<CompactionRow>>(),
                false,
                &[],
            );
            assert_eq!(
                build_verbatim_user_section(&[], false, &carried.quotes),
                everything_old
            );
        }
    }

    #[test]
    fn carried_quotes_sit_between_older_and_newer_rows() {
        let baseline = ["o one".to_owned(), "o two".to_owned()];
        let middle_texts = ["c one".to_owned(), "c two".to_owned()];
        let followups = ["n one".to_owned(), "n two".to_owned()];
        let middle_records = middle_texts
            .iter()
            .map(|spoken| CompactionRow::user(spoken.clone()))
            .collect::<Vec<CompactionRow>>();
        let previous = carried_sections(&build_verbatim_user_section(&middle_records, false, &[]));
        let mut pending_records = baseline
            .iter()
            .map(|spoken| CompactionRow::user(spoken.clone()).older())
            .collect::<Vec<CompactionRow>>();
        pending_records.extend(
            followups
                .iter()
                .map(|spoken| CompactionRow::user(spoken.clone())),
        );
        let rebuilt = carried_sections(&build_verbatim_user_section(
            &pending_records,
            false,
            &previous.quotes,
        ));
        let expected = followups
            .iter()
            .rev()
            .chain(middle_texts.iter().rev())
            .chain(baseline.iter().rev())
            .cloned()
            .collect::<Vec<String>>();
        assert_eq!(
            rebuilt
                .quotes
                .into_iter()
                .map(|entry| entry.text)
                .collect::<Vec<String>>(),
            expected
        );
    }

    #[test]
    fn quotes_with_any_separator_round_trip_and_stay_in_their_section() {
        let parts = ["alpha beta", "gamma delta", "epsilon zeta", "eta theta"];
        let separators = ["\r", "\u{2028}", "\r\n"];
        let text = [
            parts[0],
            separators[0],
            parts[1],
            separators[1],
            parts[2],
            separators[2],
            parts[3],
        ]
        .concat();
        let summary = format!(
            "## Goal\nnarrative{}",
            build_verbatim_user_section(&[CompactionRow::user(text.clone())], false, &[])
        );
        let carried = carried_sections(&summary);
        assert_eq!(carried.quotes.len(), 1);
        assert_eq!(carried.quotes[0].text, text);
        assert_eq!(without_code_built_sections(&summary), "## Goal\nnarrative");
    }

    fn build_round(previous: Option<&str>, rows: &[CompactionRow], narrative: &str) -> String {
        build_compaction_summary(narrative, previous, rows, test_policy())
    }

    #[test]
    fn iterative_compactions_keep_sections_code_owned_and_bounded() {
        let stale = format!(
            "\n\n{ANCHOR_HEADING}\nfiles: stale/never_seen.py\n\
             \n{USER_MESSAGES_HEADING}\n> STALE FABRICATED QUOTE\n> ## quoted heading\n\
             \n{RECOVERY_HEADING}\nThe 999 compacted message(s) remain fully preserved in session history."
        );
        let mut previous: Option<String> = None;
        let mut rng = TestRng::new(23);
        for round in 0..12 {
            let ask = rng.sentence();
            let rows = [
                CompactionRow::user(format!("ask {round}: {ask} {}", "y".repeat(3_000))),
                CompactionRow::assistant(format!(
                    "answer {round} touched src/round{round}/mod{round}.py and #9{round:03}1"
                )),
            ];
            let request_text = format!(
                "{}{}\n\n## Goal\nround {round} work continues.",
                previous.as_deref().unwrap_or("Goal start"),
                stale
            );
            let summary = build_round(previous.as_deref(), &rows, &request_text);
            assert!(headings_once(&summary));
            assert_eq!(header_count(&summary, USER_MESSAGES_HEADING), 1);
            assert!(!summary.contains("STALE FABRICATED QUOTE"));
            assert!(!summary.contains("stale/never_seen.py"));
            assert!(!summary.contains("The 999 compacted message(s)"));
            let ask_prefix = format!("ask {round}:");
            assert!(section_body(&summary, USER_MESSAGES_HEADING).contains(ask_prefix.as_str()));
            let ceiling = test_policy().narrative_cap_chars
                + ANCHOR_BUDGET_CHARS
                + 2 * USER_MESSAGE_BUDGET_CHARS
                + 6_000;
            assert!(summary.chars().count() <= ceiling);
            previous = Some(summary);
        }
    }

    #[test]
    fn previous_summary_reaches_the_next_prompt_without_owned_sections() {
        let rows = [CompactionRow::user("keep the exact path src/core/mod.py")];
        let first = build_round(None, &rows, "## Goal\nfirst");
        assert!(headings_once(&first));
        let prepared = prepare_previous_summary(&first, true, true, "session-parity");
        assert!(!prepared.contains(ANCHOR_HEADING));
        assert!(!prepared.contains(USER_MESSAGES_HEADING));
        assert!(!prepared.contains(RECOVERY_HEADING));
        assert!(prepared.contains("## Goal\nfirst"));
    }

    #[test]
    fn opening_brief_and_previous_anchors_survive_every_compaction() {
        for brief_size in [4_001, 7_500, 11_900] {
            let brief = format!(
                "{}{}",
                "BRIEF keep constraint alpha ",
                "b".repeat(brief_size)
            );
            let seed_rows = [
                CompactionRow::user(brief.clone()),
                CompactionRow::assistant("on it; see #77701"),
            ];
            let mut previous = build_round(None, &seed_rows, "## Goal\nstart");
            for round in 0..4 {
                let mut rows = Vec::new();
                for step in 0..7 {
                    rows.push(CompactionRow::user(format!(
                        "round {round} step {step} {}",
                        "x".repeat(USER_MESSAGE_MAX_CHARS)
                    )));
                    rows.push(CompactionRow::assistant(format!(
                        "step touched src/round{round}/step{step}.py and #9{round:03}1"
                    )));
                }
                previous = build_round(Some(previous.as_str()), &rows, "## Goal\ncontinue");
                let quotes = section_body(&previous, USER_MESSAGES_HEADING);
                assert!(quotes.contains(brief.as_str()));
                let anchors = section_body(&previous, ANCHOR_HEADING);
                assert!(anchors.contains("#77701"));
                let issue = format!("#9{round:03}1");
                assert!(anchors.contains(issue.as_str()));
            }
        }
    }

    #[test]
    fn carried_opening_quote_yields_to_later_corrections() {
        let first = build_round(
            None,
            &[CompactionRow::user("Use Go for the service")],
            "## Goal\nuse Go",
        );
        let second = build_round(
            Some(first.as_str()),
            &[CompactionRow::user("Use Rust instead")],
            "## Goal\nuse Rust",
        );
        let third = build_round(
            Some(second.as_str()),
            &[CompactionRow::user("ship it")],
            "## Goal\nship",
        );
        let quotes = section_body(&third, USER_MESSAGES_HEADING);
        let carried_line = [OLD_QUOTE_LABEL, "\n> Use Go for the service"].concat();
        assert!(quotes.contains(carried_line.as_str()));
        assert!(!quotes.contains("Use Rust instead"));
        assert!(quotes.contains("later changes recorded above take precedence"));
        let attribution_note = [
            "A quote under ",
            OLD_QUOTE_LABEL,
            " loses to any later change recorded above",
        ]
        .concat();
        assert!(quotes.contains(attribution_note.as_str()));
    }

    #[test]
    fn dropped_region_correction_is_not_promoted_by_the_quote_note() {
        let mut rows = vec![
            CompactionRow::user("Use red"),
            CompactionRow::user("Switch to blue"),
        ];
        for index in 0..6 {
            rows.push(CompactionRow::user(format!("{index}{}", "x".repeat(3_999))));
        }
        let summary = build_round(None, &rows, "## Goal\ncolor");
        let quotes = section_body(&summary, USER_MESSAGES_HEADING);
        assert!(quotes.contains("> Use red"));
        assert!(!quotes.contains("Switch to blue"));
        assert!(quotes.contains("later changes recorded above take precedence"));
        assert!(!quotes.contains("override any paraphrase"));
    }

    #[test]
    fn image_only_opening_does_not_take_the_brief_slot() {
        let brief = format!("{}{}", "BRIEF keep constraint ", "g".repeat(7_000));
        let image = CompactionRow::user("");
        let first = build_round(
            None,
            &[image, CompactionRow::user(brief.clone())],
            "## Goal\nbrief",
        );
        assert!(section_body(&first, USER_MESSAGES_HEADING).contains(brief.as_str()));
        let mut previous = first;
        for round in 0..3 {
            let rows = (0..7)
                .map(|step| {
                    CompactionRow::user(format!(
                        "next {round}/{step} {}",
                        "n".repeat(USER_MESSAGE_MAX_CHARS)
                    ))
                })
                .collect::<Vec<CompactionRow>>();
            previous = build_round(Some(previous.as_str()), &rows, "## Goal\nnext");
            assert!(section_body(&previous, USER_MESSAGES_HEADING).contains(brief.as_str()));
        }
    }

    #[test]
    fn whole_error_anchors_carry_across_compactions() {
        let seed_rows = [CompactionRow::user(
            "failed with ValueError: expected 3, got 4, then KeyError: 'a'",
        )];
        let initial_summary = build_round(None, &seed_rows, "## Goal\nerrors");
        let anchors = section_body(&initial_summary, ANCHOR_HEADING);
        assert!(anchors.contains("ValueError: expected 3, got 4"));
        let next = build_round(
            Some(initial_summary.as_str()),
            &[CompactionRow::user("retry")],
            "## Goal\nretry",
        );
        let carried = section_body(&next, ANCHOR_HEADING);
        assert!(carried.contains("ValueError: expected 3, got 4"));
        assert!(carried.contains("KeyError: 'a'"));
        let rebuilt = build_anchor_index("", true, &carried_sections(&initial_summary).anchors);
        assert_eq!(
            anchor_index_entries(&rebuilt),
            anchor_index_entries(&initial_summary)
        );
    }

    #[test]
    fn pruned_marker_inside_a_dropped_section_is_restored_once() {
        let marker = skill_pruned_marker("deploy-checklist");
        for heading in [ANCHOR_HEADING, USER_MESSAGES_HEADING, RECOVERY_HEADING] {
            let request_text =
                format!("## Goal\nwork continues.\n{marker}\n{marker}\n\n{heading}\n{marker}");
            let first = build_round(None, &[CompactionRow::user("go on")], &request_text);
            assert_eq!(first.matches(marker.as_str()).count(), 1);
            let second = build_round(
                Some(first.as_str()),
                &[CompactionRow::user("next")],
                "## Goal\ncontinued",
            );
            assert_eq!(second.matches(marker.as_str()).count(), 1);
        }
    }

    #[test]
    fn fallback_body_keeps_a_marker_held_by_the_previous_summary() {
        let marker = skill_pruned_marker("deploy-checklist");
        let previous = format!(
            "## Goal\nold work {}\n\n{ANCHOR_HEADING}\n{marker}",
            "p".repeat(3_000)
        );
        let fallback = build_compaction_summary(
            "## Goal\nrecovered locally",
            Some(previous.as_str()),
            &[CompactionRow::user("carry on")],
            test_policy(),
        );
        assert_eq!(fallback.matches(marker.as_str()).count(), 1);
    }

    #[test]
    fn stripping_keeps_narrative_and_quoted_headings() {
        let stale = format!(
            "\n\n{ANCHOR_HEADING}\nfiles: stale.py\n\
             \n{USER_MESSAGES_HEADING}\n> STALE\n\
             \n{RECOVERY_HEADING}\nThe 999 compacted message(s) remain fully preserved."
        );
        let body = ["## Goal\nnarrative\n> ", ANCHOR_HEADING].concat();
        let text = format!("{body}{stale}\n## Critical Context\nafter");
        let stripped = without_code_built_sections(&text);
        assert_eq!(stripped, format!("{body}\n\n## Critical Context\nafter"));
        assert_eq!(without_code_built_sections(&stripped), stripped);
        let quoted_heading = ["> ", ANCHOR_HEADING].concat();
        let quoted = stripped.replace(&quoted_heading, "quoted");
        for heading in [ANCHOR_HEADING, USER_MESSAGES_HEADING, RECOVERY_HEADING] {
            assert_eq!(header_count(&quoted, heading), 0);
        }
    }

    #[test]
    fn output_size_is_measured_per_attempt_and_reset_for_a_fresh_one() {
        let rows = [CompactionRow::user("inspect src/core/mod.py")];
        let initial_body = build_round(None, &rows, "## Goal\nprepared");
        let mut telemetry = CompressionTelemetry::new();
        telemetry.begin_attempt("prepare");
        telemetry.record_summary_output(&initial_body);
        let initial_record = telemetry.finalize("prepare", AttemptStatus::Committed, true);
        assert_eq!(
            initial_record.summary_output_chars,
            SummaryOutputSize::Measured(char_count(&initial_body))
        );
        telemetry.begin_attempt("fresh");
        let next_body = build_round(Some(initial_body.as_str()), &rows, "## Goal\nfresh");
        telemetry.record_summary_output(&next_body);
        let next_record = telemetry.finalize("fresh", AttemptStatus::Committed, true);
        assert_eq!(
            next_record.summary_output_chars,
            SummaryOutputSize::Measured(char_count(&next_body))
        );
        assert_ne!(
            initial_record.summary_output_chars,
            SummaryOutputSize::Measured(char_count(&next_body))
        );
    }

    #[test]
    fn output_size_follows_attempt_publication_rules() {
        let mut telemetry = CompressionTelemetry::new();
        telemetry.begin_attempt("one");
        telemetry.record_summary_output("prepared");
        assert_eq!(
            telemetry
                .finalize("one", AttemptStatus::Aborted, false)
                .summary_output_chars,
            SummaryOutputSize::Omitted
        );
        assert_eq!(
            telemetry
                .finalize("one", AttemptStatus::Aborted, true)
                .summary_output_chars,
            SummaryOutputSize::Measured(8)
        );
        telemetry.begin_attempt("empty");
        telemetry.record_summary_output("");
        assert_eq!(
            telemetry
                .finalize("empty", AttemptStatus::Committed, true)
                .summary_output_chars,
            SummaryOutputSize::Measured(0)
        );
        telemetry.begin_attempt("none");
        assert_eq!(
            telemetry
                .finalize("none", AttemptStatus::Committed, true)
                .summary_output_chars,
            SummaryOutputSize::Null
        );
        telemetry.begin_attempt("old");
        telemetry.record_summary_output("prepared");
        telemetry.begin_attempt("new");
        telemetry.record_summary_output("newer body");
        assert_eq!(
            telemetry
                .finalize("old", AttemptStatus::Committed, true)
                .summary_output_chars,
            SummaryOutputSize::Omitted
        );
    }

    #[test]
    fn fallback_leaves_output_size_null_and_unicode_is_counted_as_characters() {
        let mut telemetry = CompressionTelemetry::new();
        telemetry.begin_attempt("unicode");
        let body = "First 摘要e\u{301}";
        telemetry.record_summary_output(body);
        assert_eq!(
            telemetry
                .finalize("unicode", AttemptStatus::Committed, true)
                .summary_output_chars,
            SummaryOutputSize::Measured(10)
        );
        telemetry.begin_attempt("fallback");
        assert_eq!(
            telemetry
                .finalize("fallback", AttemptStatus::Committed, true)
                .summary_output_chars,
            SummaryOutputSize::Null
        );
    }

    #[test]
    fn elision_is_visible_and_never_uses_the_imitable_truncation_idiom() {
        let capped = elide(&"y".repeat(4_000), 199);
        assert!(has_compression_marker(&capped));
        assert!(!capped.contains("...[truncated]"));
        assert!(!capped.contains("chars omitted"));
        let section =
            build_verbatim_user_section(&[CompactionRow::user("q".repeat(30_000))], false, &[]);
        assert!(has_compression_marker(&section));
        assert!(!section.contains("...[truncated]"));
    }

    #[test]
    fn a_marker_only_quote_is_skipped_when_the_room_cannot_hold_it() {
        let mut rows = vec![CompactionRow::user("o")];
        rows.push(CompactionRow::user("v".repeat(500)));
        for _ in 0..6 {
            rows.push(CompactionRow::user("u".repeat(3_998)));
        }
        let section = build_verbatim_user_section(&rows, false, &[]);
        assert!(!section.contains(ELISION_MARKER_PREFIX));
        assert!(section.contains("> o"));
    }

    #[test]
    fn voice_lines_are_quoted_once_and_oversized_lines_are_skipped() {
        let call = "User: leave on the fourteenth\nVoice assistant: noted\n\
                    User: under two thousand dollars";
        let rows = [
            CompactionRow::user("ok").with_voice_transcript(format!(
                "{call}\nUser: budget\nUser: ok\nUser: {}",
                "z".repeat(4_500)
            )),
            CompactionRow::user("budget").with_voice_transcript(format!("{call}\nUser: budget")),
        ];
        let block = build_verbatim_user_section(&rows, false, &[]);
        assert_eq!(block.matches("User: under two thousand dollars").count(), 1);
        assert_eq!(block.matches("User: budget").count(), 1);
        assert!(!block.contains("Voice assistant:"));
    }

    #[test]
    fn an_oversized_spoken_line_does_not_stop_older_constraints() {
        let spoken = format!(
            "User: under 2000 dollars\nUser: {}\nUser: go",
            "z".repeat(4_500)
        );
        let rows = [
            CompactionRow::user("start"),
            CompactionRow::user("ok").with_voice_transcript(spoken),
        ];
        let block = build_verbatim_user_section(&rows, false, &[]);
        assert!(block.contains("User: under 2000 dollars\n> User: go"));
    }

    #[test]
    fn recovery_text_is_regated_for_the_current_tools() {
        let with_search = build_recovery_footer("session-1", 12, true);
        assert!(with_search.contains("session_search("));
        assert_eq!(
            regate_recovery_text(&with_search, "session-1", false)
                .matches("session_search(")
                .count(),
            0
        );
        let plain = build_recovery_footer("session-1", 12, false);
        assert!(!plain.contains("session_search("));
        assert!(regate_recovery_text(&plain, "session-1", true).contains("session_search("));
        let anchor = build_anchor_index("#12345", true, &[]);
        assert!(anchor.contains("session_search query anchors"));
        assert!(!regate_recovery_text(&anchor, "session-1", false).contains("session_search"));
    }

    #[test]
    fn generated_quote_budgets_stay_within_the_rendered_body() {
        let mut rng = TestRng::new(31);
        for _ in 0..25 {
            let count = 2 + rng.below(8);
            let rows = (0..count)
                .map(|_| CompactionRow::user(rng.sentence()))
                .collect::<Vec<CompactionRow>>();
            let section = build_verbatim_user_section(&rows, false, &[]);
            let body = section_body(&section, USER_MESSAGES_HEADING);
            let visible = body
                .split('\n')
                .filter(|line| !line.starts_with('('))
                .collect::<String>();
            assert!(visible.chars().count() <= 2 * USER_MESSAGE_BUDGET_CHARS);
        }
    }

    #[test]
    fn issue_scanner_accepts_word_and_slash_prefixed_references() {
        for sample in ["foo#123", "src/#12345", "https://example.org/#54321"] {
            let index = build_anchor_index(sample, true, &[]);
            assert!(
                index.contains(ANCHOR_HEADING),
                "missing heading for {sample}"
            );
            let issues: Vec<String> = anchor_index_entries(&index)
                .into_iter()
                .filter(|entry| entry.category == AnchorCategory::Issues)
                .map(|entry| entry.value)
                .collect();
            assert_ne!(issues, Vec::<String>::new(), "missing issue for {sample}");
        }
    }

    #[test]
    fn pruned_skill_restoration_is_capped_at_twenty_markers() {
        let many_markers: Vec<String> = (0..25)
            .map(|index| skill_pruned_marker(&format!("skill-{index:02}")))
            .collect();
        let previous = format!("## Goal\nprev\n{}", many_markers.join("\n"));
        let summary = build_compaction_summary(
            "## Goal\nnext",
            Some(&previous),
            &[CompactionRow::user("keep going")],
            test_policy(),
        );
        let restored = extract_pruned_skill_names(&summary);
        assert_eq!(restored.len(), MAX_PRUNED_SKILL_MARKERS);
        assert_eq!(restored[0], "skill-00");
        assert_eq!(restored[MAX_PRUNED_SKILL_MARKERS - 1], "skill-19");
        assert!(!summary.contains("skill-20"));
    }

    #[test]
    fn paraphrased_prune_marker_is_canonicalized_without_duplication() {
        let narrative = "## Goal\n[SKILL_PRUNED: paraphrase reload with skill_view(name='foo')]";
        let summary = build_compaction_summary(
            narrative,
            None,
            &[CompactionRow::user("continue")],
            test_policy(),
        );
        assert_eq!(summary.matches("[SKILL_PRUNED:").count(), 1, "{summary}");
        assert!(summary.contains(&skill_pruned_marker("foo")), "{summary}");
        assert!(!summary.contains("paraphrase reload"), "{summary}");
    }

    #[test]
    fn voice_transcripts_split_on_lone_cr_and_unicode_line_separators() {
        let rows = [CompactionRow::user("ok")
            .with_voice_transcript("User: one\rUser: two\u{2028}User: one\u{2029}User: three")];
        let block = build_verbatim_user_section(&rows, false, &[]);
        assert!(block.contains("> User: one"), "{block}");
        assert!(block.contains("> User: two"), "{block}");
        assert!(block.contains("> User: three"), "{block}");
        assert!(!block.contains("User: one\rUser: two"), "{block}");
    }
}
