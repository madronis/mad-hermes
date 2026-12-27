//! Inline reasoning-tag parsing and incremental leading-block tracking.
//!
//! Providers that do not emit structured reasoning deltas can still stream
//! chain-of-thought inline as `<think>...</think>`, `<reasoning>...</reasoning>`,
//! or one of the other accepted tags.  The TUI keeps the raw text for the final
//! transcript while painting only the visible reply text.
//!
//! [`LeadingReasoningTracker`] makes the streaming path linear for a long
//! unclosed leading reasoning block.  Once the exact opening tag is known, it
//! records the matching closing tag and scans only the overlap between the
//! previous cursor and each new delta, so a `>` in every delta cannot trigger a
//! full-buffer rescan.

#![forbid(unsafe_code)]

/// Inline reasoning tags recognized by the TUI, in display-priority order.
pub const REASONING_TAGS: &[&str] = &[
    "think",
    "reasoning",
    "thinking",
    "thought",
    "REASONING_SCRATCHPAD",
];

/// Reasoning and visible text extracted from one accumulated message.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SplitReasoning {
    /// Trimmed reasoning text, with multiple blocks separated by blank lines.
    pub reasoning: String,
    /// Visible reply text after paired and leading unclosed blocks are removed.
    pub text: String,
}

/// Visible streaming projection with the reasoning block still open at its end.
///
/// The visible text and the open block are produced by the same splice-removal
/// pass, so [`LeadingReasoningTracker`] never has to re-inspect an un-spliced
/// buffer and diverge from the painted projection.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct VisibleStreamProjection {
    /// Visible reply text after paired, leading, and spliced blocks are removed.
    pub text: String,
    /// Canonical closing tag and nesting depth of the block still open at the
    /// end of the final splice pass.
    pub active_block: Option<(&'static str, usize)>,
    /// Whether splice passes were exhausted before every tag could be removed.
    pub quarantined: bool,
}

/// Incremental state for the TUI's leading-reasoning fast path.
///
/// The tracker records the exact closing tag for the open leading block and a
/// cursor into the accumulated raw buffer.  Callers still append each delta to
/// their raw buffer; [`Self::should_rescan`] then inspects only the bytes that
/// can contain a newly completed closing tag.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LeadingReasoningTracker {
    close_tag: Option<&'static str>,
    scan_cursor: usize,
    nesting_depth: usize,
    partial_opening: bool,
    observed: bool,
    quarantined: bool,
    #[cfg(test)]
    scans: usize,
}

impl LeadingReasoningTracker {
    /// Clears the tracker for a new turn or reply segment.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Whether the accumulated buffer is inside an unclosed leading reasoning block.
    ///
    /// A quarantined stream is always treated as reasoning so raw deltas stay
    /// fail-closed until the turn commits or [`Self::reset`] runs.
    pub fn is_in_reasoning(&self) -> bool {
        self.quarantined || self.close_tag.is_some()
    }

    /// Whether the trimmed buffer currently ends at an incomplete opening tag.
    pub fn is_partial_opening(&self) -> bool {
        self.partial_opening
    }

    /// Whether a new delta requires rescanning the accumulated buffer.
    ///
    /// While a leading reasoning block is open, only the overlap between the
    /// previous scan cursor and the new buffer tail is inspected.  Matching
    /// open and close tags update the nesting depth, and a rescan is requested
    /// only when that depth returns to zero.  The window is bounded by
    /// `delta.len() + closing_tag.len()`, so the total work stays linear even
    /// when every delta contains `>` or closes a nested same-tag block.
    ///
    /// After a block closes, ordinary visible text is advanced one delta at a
    /// time.  A rescan is requested only when the overlap window contains a
    /// complete recognized opening tag whose `>` falls at or after the previous
    /// cursor; bare `<` characters never trigger a full-buffer rescan.
    ///
    /// A quarantined stream never rescans or advances visible text, keeping the
    /// per-delta cost constant and every later delta hidden.
    pub fn should_rescan(&mut self, buffer: &str) -> bool {
        if self.quarantined {
            self.scan_cursor = buffer.len();
            return false;
        }

        if buffer.len() < self.scan_cursor {
            self.scan_cursor = buffer.len();
            return true;
        }

        if let Some(close_tag) = self.close_tag {
            let overlap = close_tag.len().saturating_sub(1);
            let old_cursor = self.scan_cursor;
            let start =
                floor_char_boundary(buffer, old_cursor.saturating_sub(overlap).min(buffer.len()));
            self.scan_cursor = buffer.len();
            let Some(window) = buffer.get(start..) else {
                return true;
            };

            let tag = reasoning_tag_name(close_tag);
            let tag_len = tag.len();
            let close_len = close_tag.len();
            let bytes = window.as_bytes();
            let mut index = 0;
            while index < bytes.len() {
                if bytes[index] != b'<' {
                    index += 1;
                    continue;
                }
                if tag_matches_at(bytes, index, tag, true) {
                    if start + index + close_len > old_cursor {
                        self.nesting_depth = self.nesting_depth.saturating_sub(1);
                        if self.nesting_depth == 0 {
                            return true;
                        }
                    }
                    index += close_len;
                    continue;
                }
                if tag_matches_at(bytes, index, tag, false) {
                    if start + index + tag_len + 2 > old_cursor {
                        self.nesting_depth = self.nesting_depth.saturating_add(1);
                    }
                    index += tag_len + 2;
                    continue;
                }
                index += 1;
            }
            return false;
        }

        if !self.observed {
            self.scan_cursor = buffer.len();
            return true;
        }

        let old_cursor = self.scan_cursor;
        let overlap = max_opening_marker_len().saturating_sub(1);
        let start =
            floor_char_boundary(buffer, old_cursor.saturating_sub(overlap).min(buffer.len()));
        self.scan_cursor = buffer.len();
        let Some(window) = buffer.get(start..) else {
            return true;
        };
        let bytes = window.as_bytes();
        let mut index = 0;
        while index < bytes.len() {
            if bytes[index] == b'<'
                && opening_tag_at(window, index)
                    .is_some_and(|tag| start + index + tag.len() + 1 >= old_cursor)
            {
                return true;
            }
            index += 1;
        }
        false
    }

    /// Records the result of one full-buffer visibility split.
    ///
    /// `buffer` must be the same accumulated string passed to
    /// [`Self::should_rescan`]; `visible_text` is the text returned by
    /// [`split_reasoning`] (or the raw buffer when it has no reasoning tag).
    ///
    /// Any reasoning block still open in `buffer` keeps its closing tag active,
    /// whether the block started at the beginning of the stream or after a
    /// visible prefix.  This keeps later deltas routed through the linear
    /// overlap scan until the matching close tag arrives.
    pub fn observe(&mut self, buffer: &str, visible_text: &str) {
        let projection = visible_stream_projection(buffer);
        self.apply_observation(buffer, &projection, visible_text);
    }

    /// Records one already-computed visible projection.
    ///
    /// The projection must be the one produced for `buffer`, so the tracker and
    /// the painted text share the same post-splice state.
    pub(crate) fn observe_projection(
        &mut self,
        buffer: &str,
        projection: &VisibleStreamProjection,
    ) {
        self.apply_observation(buffer, projection, &projection.text);
    }

    fn apply_observation(
        &mut self,
        buffer: &str,
        projection: &VisibleStreamProjection,
        visible_text: &str,
    ) {
        #[cfg(test)]
        {
            self.scans = self.scans.saturating_add(1);
        }
        self.observed = true;
        self.close_tag = None;
        self.nesting_depth = 0;
        self.scan_cursor = buffer.len();
        self.partial_opening = false;
        self.quarantined = projection.quarantined;

        if projection.quarantined {
            return;
        }

        if let Some((close_tag, depth)) = projection.active_block {
            self.close_tag = Some(close_tag);
            self.nesting_depth = depth;
        } else if visible_text.is_empty() {
            self.partial_opening = starts_with_partial_opening_tag(buffer);
        }
    }

    /// Records an incomplete opening tag without treating it as visible text.
    pub fn observe_partial(&mut self, buffer: &str) {
        self.observed = true;
        self.close_tag = None;
        self.nesting_depth = 0;
        self.scan_cursor = buffer.len();
        self.partial_opening = true;
        self.quarantined = false;
    }

    /// Whether splice passes were exhausted and the stream is fail-closed.
    #[cfg(test)]
    pub(crate) fn is_quarantined(&self) -> bool {
        self.quarantined
    }

    /// Number of full-buffer observations made by this tracker.
    #[cfg(test)]
    pub(crate) fn scan_count(&self) -> usize {
        self.scans
    }
}

/// Whether `input` contains any recognized opening reasoning tag, ignoring case.
pub fn has_reasoning_tag(input: &str) -> bool {
    if !input.contains('<') {
        return false;
    }
    REASONING_TAGS
        .iter()
        .any(|tag| find_wrapped_tag(input, tag, false).is_some())
}

/// Whether `text` opens with a reasoning tag that has not closed yet.
///
/// The test is case-insensitive.  Leading whitespace is ignored, matching the
/// streaming controller's use of a trimmed buffer.
pub fn open_reasoning_block(text: &str) -> bool {
    let text = text.trim_start();
    REASONING_TAGS
        .iter()
        .any(|tag| starts_with_wrapped_tag(text, tag, false))
        && !REASONING_TAGS
            .iter()
            .any(|tag| find_wrapped_tag(text, tag, true).is_some())
}

/// Whether `text` starts with a proper prefix of a recognized opening tag.
///
/// Such a prefix cannot be painted yet because the next delta may complete a
/// reasoning tag over it.
pub fn starts_with_partial_opening_tag(text: &str) -> bool {
    let text = text.trim_start();
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return false;
    }

    REASONING_TAGS.iter().any(|tag| {
        let tag_bytes = tag.as_bytes();
        let marker_len = tag_bytes.len() + 2;
        if bytes.len() >= marker_len {
            return false;
        }
        bytes.iter().enumerate().all(|(index, byte)| {
            let expected = if index == 0 {
                b'<'
            } else {
                tag_bytes[index - 1]
            };
            byte.eq_ignore_ascii_case(&expected)
        })
    })
}

/// Returns the canonical closing tag paired with one recognized opening tag.
fn expected_close_tag(tag: &str) -> Option<&'static str> {
    match tag {
        "think" => Some("</think>"),
        "reasoning" => Some("</reasoning>"),
        "thinking" => Some("</thinking>"),
        "thought" => Some("</thought>"),
        "REASONING_SCRATCHPAD" => Some("</REASONING_SCRATCHPAD>"),
        _ => None,
    }
}

/// Extracts the bare tag name from a canonical closing tag.
fn reasoning_tag_name(close_tag: &str) -> &str {
    close_tag
        .strip_prefix("</")
        .and_then(|tag| tag.strip_suffix('>'))
        .unwrap_or(close_tag)
}

/// Splits paired and leading unclosed reasoning blocks out of `input`.
///
/// Each pass walks the input once from left to right, collecting reasoning
/// blocks in document order.  Nested occurrences of the active tag increase its
/// depth, and an opening tag that never closes is kept inside reasoning so it
/// cannot leak into the visible text.  Removing an inner block can splice the
/// surrounding bytes into a new reasoning tag, so the scan repeats until no
/// block is stripped or `MAX_SPLICE_PASSES` is reached.  Both ends of the
/// visible text are trimmed for a final transcript entry.
pub fn split_reasoning(input: &str) -> SplitReasoning {
    split_reasoning_with(input, true)
}

/// Splits reasoning from an incrementally accumulated streaming buffer.
///
/// The visible text only has leading whitespace removed so that a later delta
/// can append after an existing word boundary.  Final transcript commits use
/// [`split_reasoning`] to trim the trailing whitespace.
pub fn split_reasoning_streaming(input: &str) -> SplitReasoning {
    split_reasoning_with(input, false)
}

/// Maximum number of splice-removal passes over one accumulated buffer.
const MAX_SPLICE_PASSES: usize = 8;

/// Whether appending `delta` can complete an opening tag that starts in the
/// visible tail.
///
/// Splice removal can hide bytes between the visible tail and a later delta, so
/// the raw buffer may not contain the resulting tag contiguously.  Checking the
/// visible junction keeps the streaming path from painting hidden text after a
/// forged tag completes.
pub(crate) fn visible_junction_opens_reasoning(visible_text: &str, delta: &str) -> bool {
    let overlap = max_opening_marker_len().saturating_sub(1);
    let start = floor_char_boundary(visible_text, visible_text.len().saturating_sub(overlap));
    let tail = &visible_text[start..];
    let junction = tail.len();
    let mut joined = String::with_capacity(junction + delta.len());
    joined.push_str(tail);
    joined.push_str(delta);

    let bytes = joined.as_bytes();
    let mut index = 0;
    while index < junction {
        if bytes[index] == b'<'
            && let Some(tag) = opening_tag_at(&joined, index)
            && index + tag.len() + 2 > junction
        {
            return true;
        }
        index += 1;
    }
    false
}

/// Outcome of one iterative splice-removal split.
struct ReasoningSplitDetail {
    split: SplitReasoning,
    active_block: Option<(&'static str, usize)>,
    quarantined: bool,
}

fn split_reasoning_with(input: &str, trim_trailing: bool) -> SplitReasoning {
    split_reasoning_detail(input, trim_trailing).split
}

/// Projects `raw` onto its visible streaming text and final open block.
///
/// The text and the active block come from the same splice-removal passes, so a
/// tracker fed this projection cannot disagree with the painted text.
pub(crate) fn visible_stream_projection(raw: &str) -> VisibleStreamProjection {
    if !has_reasoning_tag(raw) {
        return VisibleStreamProjection {
            text: raw.to_owned(),
            active_block: None,
            quarantined: false,
        };
    }

    let detail = split_reasoning_detail(raw, false);
    VisibleStreamProjection {
        text: detail.split.text,
        active_block: detail.active_block,
        quarantined: detail.quarantined,
    }
}

fn split_reasoning_detail(input: &str, trim_trailing: bool) -> ReasoningSplitDetail {
    let mut current = input.to_owned();
    let mut reasoning_parts = Vec::new();
    let mut active_block = None;
    let mut quarantined = false;

    for _ in 0..MAX_SPLICE_PASSES {
        let (text, parts, pass_active) = split_reasoning_once(&current, trim_trailing);
        if let Some(block) = resolve_active_block(pass_active) {
            active_block = Some(block);
        }
        if parts.is_empty() {
            return ReasoningSplitDetail {
                split: SplitReasoning {
                    reasoning: reasoning_parts.join("\n\n").trim().to_owned(),
                    text,
                },
                active_block,
                quarantined,
            };
        }
        reasoning_parts.extend(parts);
        current = text;
    }

    let (mut text, parts, pass_active) = split_reasoning_once(&current, trim_trailing);
    if let Some(block) = resolve_active_block(pass_active) {
        active_block = Some(block);
    }
    reasoning_parts.extend(parts);

    if let Some(index) = earliest_reasoning_tag(&text) {
        quarantined = true;
        let keep_prefix = index > 0 && !text[..index].contains('<');
        let residual = if keep_prefix {
            text[index..].trim()
        } else {
            text.trim()
        };
        let residual = residual.to_owned();
        if !residual.is_empty() {
            reasoning_parts.push(residual);
        }
        text = if keep_prefix {
            text[..index].trim_end().to_owned()
        } else {
            String::new()
        };
    }

    ReasoningSplitDetail {
        split: SplitReasoning {
            reasoning: reasoning_parts.join("\n\n").trim().to_owned(),
            text,
        },
        active_block,
        quarantined,
    }
}

/// Maps a pass's open opening tag to its canonical closing tag.
fn resolve_active_block(block: Option<(&'static str, usize)>) -> Option<(&'static str, usize)> {
    let (tag, depth) = block?;
    expected_close_tag(tag).map(|close_tag| (close_tag, depth))
}

/// Returns the byte index of the earliest recognized reasoning tag, if any.
///
/// Both opening and closing tags count so exhaustion cannot leave a raw tag in
/// the visible projection.  The scan is bounded to one pass over `input`.
fn earliest_reasoning_tag(input: &str) -> Option<usize> {
    let bytes = input.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'<'
            && REASONING_TAGS.iter().any(|tag| {
                tag_matches_at(bytes, index, tag, false) || tag_matches_at(bytes, index, tag, true)
            })
        {
            return Some(index);
        }
        index += 1;
    }
    None
}

/// Performs one nesting-aware reasoning scan over `input`.
///
/// Returns the visible text, the stripped reasoning parts, and the opening tag
/// and depth of any block still open at the end of the pass.
fn split_reasoning_once(
    input: &str,
    trim_trailing: bool,
) -> (String, Vec<String>, Option<(&'static str, usize)>) {
    let bytes = input.as_bytes();
    let mut text = String::new();
    let mut reasoning_parts = Vec::new();
    let mut index = 0;
    let mut visible_start = 0;
    let mut reasoning_start = 0;
    let mut active: Option<(&'static str, usize)> = None;

    while index < bytes.len() {
        if bytes[index] != b'<' {
            index += 1;
            continue;
        }

        match active {
            Some((tag, depth)) => {
                if tag_matches_at(bytes, index, tag, true) {
                    if depth <= 1 {
                        let inner = input[reasoning_start..index].trim();
                        if !inner.is_empty() {
                            reasoning_parts.push(inner.to_owned());
                        }
                        index += tag.len() + 3;
                        visible_start = index;
                        active = None;
                    } else {
                        active = Some((tag, depth - 1));
                        index += tag.len() + 3;
                    }
                } else if tag_matches_at(bytes, index, tag, false) {
                    active = Some((tag, depth + 1));
                    index += tag.len() + 2;
                } else {
                    index += 1;
                }
            }
            None => {
                if let Some(tag) = opening_tag_at(input, index) {
                    text.push_str(&input[visible_start..index]);
                    reasoning_start = index + tag.len() + 2;
                    index = reasoning_start;
                    active = Some((tag, 1));
                } else {
                    index += 1;
                }
            }
        }
    }

    if active.is_some() {
        let inner = input[reasoning_start..].trim();
        if !inner.is_empty() {
            reasoning_parts.push(inner.to_owned());
        }
    } else {
        text.push_str(&input[visible_start..]);
    }

    let text = if trim_trailing {
        text.trim().to_owned()
    } else {
        text.trim_start().to_owned()
    };
    (text, reasoning_parts, active)
}

/// Returns the recognized opening tag starting at `index`, if any.
fn opening_tag_at(input: &str, index: usize) -> Option<&'static str> {
    let bytes = input.as_bytes();
    REASONING_TAGS
        .iter()
        .copied()
        .find(|tag| tag_matches_at(bytes, index, tag, false))
}

/// Whether a case-insensitive wrapped tag starts at `index`.
fn tag_matches_at(bytes: &[u8], index: usize, tag: &str, closing: bool) -> bool {
    let tag_bytes = tag.as_bytes();
    let prefix: &[u8] = if closing { b"</" } else { b"<" };
    let marker_len = prefix.len() + tag_bytes.len() + 1;
    let Some(end) = index.checked_add(marker_len) else {
        return false;
    };
    if end > bytes.len() || &bytes[index..index + prefix.len()] != prefix {
        return false;
    }

    let tag_start = index + prefix.len();
    let tag_end = tag_start + tag_bytes.len();
    bytes[tag_start..tag_end].eq_ignore_ascii_case(tag_bytes) && bytes[tag_end] == b'>'
}

/// Largest opening marker length across all recognized reasoning tags.
fn max_opening_marker_len() -> usize {
    REASONING_TAGS
        .iter()
        .map(|tag| tag.len() + 2)
        .max()
        .unwrap_or(0)
}

/// Clamp `index` down to the nearest UTF-8 character boundary in `text`.
fn floor_char_boundary(text: &str, index: usize) -> usize {
    let mut index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

/// Returns the byte index at the start of a case-insensitive wrapped tag.
fn find_wrapped_tag(text: &str, tag: &str, closing: bool) -> Option<usize> {
    let bytes = text.as_bytes();
    let tag_bytes = tag.as_bytes();
    let prefix_len = if closing { 2 } else { 1 };
    let marker_len = prefix_len + tag_bytes.len() + 1;
    if marker_len > bytes.len() {
        return None;
    }

    for index in 0..=bytes.len() - marker_len {
        if closing {
            if bytes[index] != b'<' || bytes[index + 1] != b'/' {
                continue;
            }
        } else if bytes[index] != b'<' {
            continue;
        }

        let tag_start = index + prefix_len;
        let tag_end = tag_start + tag_bytes.len();
        if bytes[tag_start..tag_end].eq_ignore_ascii_case(tag_bytes) && bytes[tag_end] == b'>' {
            return Some(index);
        }
    }

    None
}

/// Whether `text` begins with a case-insensitive wrapped tag.
fn starts_with_wrapped_tag(text: &str, tag: &str, closing: bool) -> bool {
    let bytes = text.as_bytes();
    let tag_bytes = tag.as_bytes();
    let prefix: &[u8] = if closing { b"</" } else { b"<" };
    let marker_len = prefix.len() + tag_bytes.len() + 1;
    if bytes.len() < marker_len || &bytes[..prefix.len()] != prefix {
        return false;
    }

    let tag_start = prefix.len();
    let tag_end = tag_start + tag_bytes.len();
    bytes[tag_start..tag_end].eq_ignore_ascii_case(tag_bytes) && bytes[tag_end] == b'>'
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn tag_detection_is_case_insensitive_and_handles_close_tags() {
        for tag in REASONING_TAGS {
            let open = format!("before <{tag}> after");
            assert!(has_reasoning_tag(&open), "{tag}");
            assert!(has_reasoning_tag(&open.to_ascii_uppercase()), "{tag}");

            let unclosed = format!("<{}>still planning", tag.to_ascii_uppercase());
            assert!(open_reasoning_block(&unclosed), "{tag}");

            let closed = format!("<{}>done</{}>answer", tag, tag.to_ascii_uppercase());
            assert!(!open_reasoning_block(&closed), "{tag}");
        }

        assert!(open_reasoning_block("  <THINK>still going"));
        assert!(!open_reasoning_block("answer  thinkingnot leading"));
        assert!(!open_reasoning_block("<think>closed</ThInK>"));
        assert!(!open_reasoning_block("<think>outer</reasoning>"));
    }

    #[test]
    fn paired_and_leading_unclosed_blocks_split_without_eating_prose() {
        let split =
            split_reasoning("  <THINK>first</tHiNk>\n\nAnswer <reasoning>second</REASONING>");
        assert_eq!(split.reasoning, "first\n\nsecond");
        assert_eq!(split.text, "Answer");

        let split = split_reasoning("  <Thought>still thinking</ThOuGhT>  ");
        assert_eq!(split.reasoning, "still thinking");
        assert_eq!(split.text, "");

        let split = split_reasoning("Kind of  thinking mention, not a block.");
        assert_eq!(split.reasoning, "");
        assert_eq!(split.text, "Kind of  thinking mention, not a block.");
    }

    #[test]
    fn leading_reasoning_tracker_skips_per_delta_rescans_until_close() {
        let mut tracker = LeadingReasoningTracker::default();
        let mut raw = "<THINK>".to_owned();
        assert!(tracker.should_rescan(&raw));

        tracker.observe(&raw, "");
        assert!(tracker.is_in_reasoning());
        for _ in 0..16_000 {
            raw.push_str("still planning, word by word. ");
            assert!(!tracker.should_rescan(&raw));
        }
        assert_eq!(tracker.scan_count(), 1);

        raw.push_str("</tHiNk>Done");
        assert!(tracker.should_rescan(&raw));
        tracker.observe(&raw, "Done");
        assert!(!tracker.is_in_reasoning());
        assert!(tracker.should_rescan("plain visible delta"));
        assert_eq!(tracker.scan_count(), 2);

        tracker.reset();
        assert!(!tracker.is_in_reasoning());
        assert_eq!(tracker.scan_count(), 0);
    }

    #[test]
    fn tracker_checks_only_the_new_window_when_every_delta_contains_gt() {
        let mut tracker = LeadingReasoningTracker::default();
        let mut raw = concat!("<", "think>").to_owned();
        assert!(tracker.should_rescan(&raw));
        tracker.observe(&raw, "");
        assert!(tracker.is_in_reasoning());

        for _ in 0..16_000 {
            raw.push_str("> reasoning ");
            assert!(!tracker.should_rescan(&raw));
        }
        assert_eq!(tracker.scan_count(), 1);

        raw.push_str("</think>Hello");
        assert!(tracker.should_rescan(&raw));
        let split = split_reasoning_streaming(&raw);
        assert_eq!(split.text, "Hello");
        assert!(split.reasoning.ends_with("> reasoning"));
    }

    #[test]
    fn tracker_handles_a_partial_opening_and_a_split_closing_tag() {
        let mut tracker = LeadingReasoningTracker::default();
        let mut raw = "<thi".to_owned();
        assert!(starts_with_partial_opening_tag(&raw));
        tracker.observe_partial(&raw);
        assert!(tracker.is_partial_opening());
        assert!(!tracker.is_in_reasoning());

        raw.push_str("nk>secret");
        tracker.observe(&raw, "");
        assert!(!tracker.is_partial_opening());
        assert!(tracker.is_in_reasoning());

        raw.push_str("</thi");
        assert!(!tracker.should_rescan(&raw));

        raw.push_str("nk>Hello");
        assert!(tracker.should_rescan(&raw));
        let split = split_reasoning_streaming(&raw);
        assert_eq!(split.reasoning, "secret");
        assert_eq!(split.text, "Hello");
    }

    #[test]
    fn nested_same_tags_stay_inside_reasoning() {
        let open = concat!("<", "think>");
        let close = concat!("</", "think>");
        let input = format!("{open}A{open}B{close}C{close}");
        let split = split_reasoning(&input);
        assert_eq!(split.reasoning, format!("A{open}B{close}C"));
        assert_eq!(split.text, "");
    }

    #[test]
    fn unclosed_block_after_paired_block_stays_in_reasoning() {
        let reason_open = concat!("<", "reasoning>");
        let reason_close = concat!("</", "reasoning>");
        let think_open = concat!("<", "think>");
        let input = format!("{reason_open}first{reason_close}  {think_open}secret");
        let split = split_reasoning(&input);
        assert_eq!(split.reasoning, "first\n\nsecret");
        assert_eq!(split.text, "");
        assert!(!split.text.contains("secret"));
    }

    #[test]
    fn cross_tag_splices_do_not_claim_hidden_text() {
        let reason_open = concat!("<", "reasoning>");
        let reason_close = concat!("</", "reasoning>");
        let think_open = concat!("<", "think>");
        let think_close = concat!("</", "think>");

        let hidden = format!("<th{reason_open}x{reason_close}ink>secret{think_close}");
        let split = split_reasoning(&hidden);
        assert_eq!(split.reasoning, "x\n\nsecret");
        assert_eq!(split.text, "");
        assert!(!split.text.contains("secret"));
        assert!(!split.text.contains(think_open));

        let forged = format!("<rea{think_open}x{think_close}soning>hidden{reason_close}");
        let split = split_reasoning(&forged);
        assert_eq!(split.reasoning, "x\n\nhidden");
        assert_eq!(split.text, "");
        assert!(!split.text.contains("hidden"));
        assert!(!split.text.contains(reason_open));
    }

    #[test]
    fn exhausted_splice_passes_fail_closed_instead_of_leaking_secret() {
        let reason_open = concat!("<", "reasoning>");
        let reason_close = concat!("</", "reasoning>");
        let think_open = concat!("<", "think>");
        let think_close = concat!("</", "think>");
        let base = format!("<th{reason_open}x{reason_close}ink>secret{think_close}");

        for layers in [8, 10] {
            let mut payload = base.clone();
            for _ in 1..layers {
                payload =
                    format!("<re{think_open}x{think_close}{payload}asoning>secret{reason_close}");
            }

            let split = split_reasoning(&payload);
            assert!(!split.text.contains("secret"), "layers={layers}");
            assert!(!split.text.contains(reason_open), "layers={layers}");
            assert!(!split.text.contains(reason_close), "layers={layers}");
            assert!(!split.text.contains(think_open), "layers={layers}");
        }
    }

    #[test]
    fn projection_reports_the_spliced_block_left_open_by_a_closed_block() {
        let reason_open = concat!("<", "reasoning>");
        let reason_close = concat!("</", "reasoning>");
        let think_close = concat!("</", "think>");
        let raw = format!("Answer<th{reason_open}x{reason_close}ink>secret");

        let projection = visible_stream_projection(&raw);
        assert_eq!(projection.text, "Answer");
        assert_eq!(projection.active_block, Some((think_close, 1)));
        assert!(!projection.quarantined);

        let mut tracker = LeadingReasoningTracker::default();
        assert!(tracker.should_rescan(&raw));
        tracker.observe_projection(&raw, &projection);
        assert!(tracker.is_in_reasoning());
        assert!(!tracker.is_quarantined());
    }

    #[test]
    fn visible_junction_detects_tags_split_across_deltas() {
        let think_open = concat!("<", "think>");
        let (head, tail) = think_open.split_at(3);
        assert!(visible_junction_opens_reasoning(
            &format!("Answer{head}"),
            tail
        ));
        assert!(!visible_junction_opens_reasoning("Answer", "plain text"));
        assert!(!visible_junction_opens_reasoning("Answer<", "<"));
    }

    #[test]
    fn benign_nested_same_tags_still_return_the_visible_answer() {
        let think_open = concat!("<", "think>");
        let think_close = concat!("</", "think>");
        let input = format!("{think_open}{think_open}x{think_close}{think_close}Answer");

        let split = split_reasoning(&input);
        assert_eq!(split.text, "Answer");
    }

    #[test]
    fn tracker_tracks_a_mid_stream_open_block_after_a_visible_prefix() {
        let think_open = concat!("<", "think>");
        let think_close = concat!("</", "think>");
        let mut tracker = LeadingReasoningTracker::default();
        let mut raw = "Answer".to_owned();

        assert!(tracker.should_rescan(&raw));
        let split = split_reasoning_streaming(&raw);
        tracker.observe(&raw, &split.text);
        assert!(!tracker.is_in_reasoning());

        raw.push_str(think_open);
        raw.push_str("secret");
        assert!(tracker.should_rescan(&raw));
        let split = split_reasoning_streaming(&raw);
        assert_eq!(split.text, "Answer");
        tracker.observe(&raw, &split.text);
        assert!(tracker.is_in_reasoning());

        raw.push_str(" hidden");
        assert!(!tracker.should_rescan(&raw));

        raw.push_str(think_close);
        raw.push_str(" done");
        assert!(tracker.should_rescan(&raw));
        let split = split_reasoning_streaming(&raw);
        assert_eq!(split.text, "Answer done");
    }

    #[test]
    fn tracker_streams_visible_text_linearly_after_leading_whitespace() {
        let open = concat!("<", "think>");
        let close = concat!("</", "think>");
        let mut tracker = LeadingReasoningTracker::default();
        let mut raw = format!("  {open}secret{close}  ");

        assert!(tracker.should_rescan(&raw));
        let split = split_reasoning_streaming(&raw);
        assert_eq!(split.text, "");
        tracker.observe(&raw, &split.text);
        assert!(!tracker.is_in_reasoning());

        raw.push_str("Hello");
        let split = split_reasoning_streaming(&raw);
        assert_eq!(split.text, "Hello");
        tracker.observe(&raw, &split.text);
        let scans = tracker.scan_count();

        for _ in 0..16_000 {
            raw.push_str(" world");
            assert!(!tracker.should_rescan(&raw));
        }
        assert_eq!(tracker.scan_count(), scans);
    }

    #[test]
    fn tracker_rescans_when_a_split_opening_tag_completes_mid_stream() {
        let mut tracker = LeadingReasoningTracker::default();
        let mut raw = "Hello ".to_owned();
        assert!(tracker.should_rescan(&raw));
        let split = split_reasoning_streaming(&raw);
        tracker.observe(&raw, &split.text);
        assert!(!tracker.is_in_reasoning());

        raw.push_str("<th");
        assert!(!tracker.should_rescan(&raw));
        let split = split_reasoning_streaming(&raw);
        tracker.observe(&raw, &split.text);

        raw.push_str("ink>secret");
        assert!(tracker.should_rescan(&raw));
        let split = split_reasoning_streaming(&raw);
        assert_eq!(split.reasoning, "secret");
        assert_eq!(split.text, "Hello ");
    }

    #[test]
    fn tracker_stays_linear_for_a_second_leading_unclosed_block() {
        let open = concat!("<", "think>");
        let close = concat!("</", "think>");
        let mut tracker = LeadingReasoningTracker::default();
        let mut raw = format!("{open}done{close}{open}still");

        assert!(tracker.should_rescan(&raw));
        let split = split_reasoning_streaming(&raw);
        assert_eq!(split.text, "");
        tracker.observe(&raw, &split.text);
        assert!(tracker.is_in_reasoning());

        for _ in 0..16_000 {
            raw.push_str("> more");
            assert!(!tracker.should_rescan(&raw));
        }
        assert_eq!(tracker.scan_count(), 1);

        raw.push_str(close);
        raw.push_str("visible");
        assert!(tracker.should_rescan(&raw));
    }

    #[test]
    fn tracker_stays_linear_for_repeated_visible_lt_deltas() {
        let mut tracker = LeadingReasoningTracker::default();
        let mut raw = "Answer".to_owned();
        assert!(tracker.should_rescan(&raw));
        let split = split_reasoning_streaming(&raw);
        tracker.observe(&raw, &split.text);
        assert!(!tracker.is_in_reasoning());

        for _ in 0..16_000 {
            raw.push('<');
            assert!(!tracker.should_rescan(&raw));
        }
        assert!(tracker.scan_count() <= 2);
    }

    #[test]
    fn tracker_stays_linear_for_nested_same_tag_closings() {
        let open = concat!("<", "think>");
        let close = concat!("</", "think>");
        let mut tracker = LeadingReasoningTracker::default();
        let mut raw = String::new();
        for _ in 0..16_000 {
            raw.push_str(open);
        }

        assert!(tracker.should_rescan(&raw));
        let split = split_reasoning_streaming(&raw);
        assert_eq!(split.text, "");
        tracker.observe(&raw, &split.text);
        assert!(tracker.is_in_reasoning());
        assert_eq!(tracker.scan_count(), 1);

        for _ in 0..(16_000 - 1) {
            raw.push_str(close);
            assert!(!tracker.should_rescan(&raw));
        }
        assert_eq!(tracker.scan_count(), 1);

        raw.push_str(close);
        assert!(tracker.should_rescan(&raw));
        tracker.observe(&raw, "");
        assert_eq!(tracker.scan_count(), 2);
    }
}
