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
    partial_opening: bool,
    #[cfg(test)]
    scans: usize,
}

impl LeadingReasoningTracker {
    /// Clears the tracker for a new turn or reply segment.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Whether the accumulated buffer is inside an unclosed leading reasoning block.
    pub fn is_in_reasoning(&self) -> bool {
        self.close_tag.is_some()
    }

    /// Whether the trimmed buffer currently ends at an incomplete opening tag.
    pub fn is_partial_opening(&self) -> bool {
        self.partial_opening
    }

    /// Whether a new delta requires rescanning the accumulated buffer.
    ///
    /// While a leading reasoning block is open, only the overlap between the
    /// previous scan cursor and the new buffer tail is inspected.  The window is
    /// bounded by `delta.len() + closing_tag.len()`, so the total work stays
    /// linear even when every delta contains `>`.
    pub fn should_rescan(&mut self, raw: &str) -> bool {
        let Some(close_tag) = self.close_tag else {
            return true;
        };

        let overlap = close_tag.len().saturating_sub(1);
        let mut start = self.scan_cursor.saturating_sub(overlap).min(raw.len());
        while start > 0 && !raw.is_char_boundary(start) {
            start -= 1;
        }
        let Some(window) = raw.get(start..) else {
            return true;
        };
        let found = window
            .as_bytes()
            .windows(close_tag.len())
            .any(|candidate| candidate.eq_ignore_ascii_case(close_tag.as_bytes()));

        self.scan_cursor = raw.len();
        found
    }

    /// Records the result of one full-buffer visibility split.
    ///
    /// `trimmed_buffer` must already have leading whitespace removed and
    /// `visible_text` is the text returned by [`split_reasoning`] (or the raw
    /// trimmed buffer when it has no reasoning tag).
    pub fn observe(&mut self, trimmed_buffer: &str, visible_text: &str) {
        #[cfg(test)]
        {
            self.scans = self.scans.saturating_add(1);
        }
        self.close_tag = None;
        self.scan_cursor = trimmed_buffer.len();
        self.partial_opening = false;

        if visible_text.is_empty() {
            if let Some(close_tag) = leading_open_close_tag(trimmed_buffer) {
                self.close_tag = Some(close_tag);
            } else {
                self.partial_opening = starts_with_partial_opening_tag(trimmed_buffer);
            }
        }
    }

    /// Records an incomplete opening tag without treating it as visible text.
    pub fn observe_partial(&mut self, trimmed_buffer: &str) {
        self.close_tag = None;
        self.scan_cursor = trimmed_buffer.len();
        self.partial_opening = true;
    }

    /// Number of full-buffer observations made by this tracker.
    #[cfg(test)]
    pub(crate) fn scan_count(&self) -> usize {
        self.scans
    }
}

/// Whether `input` contains any recognized opening reasoning tag, ignoring case.
pub fn has_reasoning_tag(input: &str) -> bool {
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

/// Returns the exact closing tag for an open leading reasoning block.
fn leading_open_close_tag(text: &str) -> Option<&'static str> {
    let text = text.trim_start();
    REASONING_TAGS.iter().find_map(|tag| {
        if starts_with_wrapped_tag(text, tag, false) && find_wrapped_tag(text, tag, true).is_none()
        {
            expected_close_tag(tag)
        } else {
            None
        }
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

/// Splits paired and leading unclosed reasoning blocks out of `input`.
///
/// Paired blocks are removed wherever they appear.  An unclosed block is only
/// treated as reasoning when it starts the message; a literal `thinking` tag in
/// prose must not consume the rest of the reply.  Both ends of the visible text
/// are trimmed for a final transcript entry.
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

fn split_reasoning_with(input: &str, trim_trailing: bool) -> SplitReasoning {
    let mut text = input.to_owned();
    let mut reasoning_parts = Vec::new();

    for tag in REASONING_TAGS {
        text = strip_paired_tag(&text, tag, &mut reasoning_parts);
        text = strip_leading_unclosed_tag(&text, tag, &mut reasoning_parts);
    }

    SplitReasoning {
        reasoning: reasoning_parts.join("\n\n").trim().to_owned(),
        text: if trim_trailing {
            text.trim().to_owned()
        } else {
            text.trim_start().to_owned()
        },
    }
}

/// Removes every paired `<tag>...</tag>` block, collecting non-empty contents.
fn strip_paired_tag(input: &str, tag: &str, reasoning_parts: &mut Vec<String>) -> String {
    let mut output = String::with_capacity(input.len());
    let mut cursor = 0;

    while let Some(open_offset) = find_wrapped_tag(&input[cursor..], tag, false) {
        let open_start = cursor + open_offset;
        let inner_start = open_start + tag.len() + 2;
        let Some(close_offset) = find_wrapped_tag(&input[inner_start..], tag, true) else {
            output.push_str(&input[cursor..]);
            return output;
        };
        let close_start = inner_start + close_offset;

        output.push_str(&input[cursor..open_start]);
        let inner = input[inner_start..close_start].trim();
        if !inner.is_empty() {
            reasoning_parts.push(inner.to_owned());
        }

        cursor = close_start + tag.len() + 3;
        cursor = skip_whitespace(input, cursor);
    }

    output.push_str(&input[cursor..]);
    output
}

/// Removes one leading unclosed `<tag>...</tag>` block through the end.
fn strip_leading_unclosed_tag(input: &str, tag: &str, reasoning_parts: &mut Vec<String>) -> String {
    let leading_whitespace = input.len() - input.trim_start().len();
    if !starts_with_wrapped_tag(&input[leading_whitespace..], tag, false) {
        return input.to_owned();
    }

    let inner_start = leading_whitespace + tag.len() + 2;
    let inner = input[inner_start..].trim();
    if !inner.is_empty() {
        reasoning_parts.push(inner.to_owned());
    }

    input[..leading_whitespace].to_owned()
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

/// Advances `from` past Unicode whitespace, returning a UTF-8 boundary.
fn skip_whitespace(text: &str, from: usize) -> usize {
    from + text[from..]
        .chars()
        .take_while(|character| character.is_whitespace())
        .map(char::len_utf8)
        .sum::<usize>()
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
}
