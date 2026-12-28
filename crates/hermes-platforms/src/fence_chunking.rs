//! Code-fence-aware reply splitting and reconnect delivery tracking.
//!
//! A long reply is split into several messages on more than one platform. The
//! helpers here decide where a code fence opens and closes while it is split,
//! so a split message never turns the rest of a reply into code:
//!
//! - a line such as ```` ```pip install foo``` ```` is an inline code span, not
//!   a fence opener: CommonMark forbids a backtick in a backtick fence's info
//!   string ([`is_fence_delimiter`]);
//! - a fence closes only on a backtick run at least as long as its opener, so a
//!   ```` ```bash ```` line inside a ```` ````markdown ```` block is content
//!   ([`fence_step`]);
//! - text after the closing run (a model's "``` done", a chunk marker) does
//!   not keep the block open.
//!
//! [`split_text_fence_aware`] splits on these atoms and, on request, closes
//! and reopens a fence at each chunk boundary with the opener's own run, so
//! every message renders on its own.
//!
//! [`ReconnectDeliveryTracker`] holds the other half of a reconnecting stream:
//! the last handled event id a daemon replays the gap after, and the record of
//! sent messages that keeps a replayed echo of the agent's own send out of the
//! inbound path.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, VecDeque};
use std::time::{Duration, Instant};

/// True when `line` opens or closes a ``` fence.
///
/// CommonMark forbids a backtick after the fence run, so ```` ```code``` ````
/// alone on a line is inline code, never an opener.
#[must_use]
pub fn is_fence_delimiter(line: &str) -> bool {
    line.starts_with("```") && !line.trim_start_matches('`').contains('`')
}

/// The backtick run of at least three that opens `line`, if any.
fn leading_fence_run(line: &str) -> Option<&str> {
    let rest = line.trim_start_matches('`');
    let run = line.len() - rest.len();
    (run >= 3).then(|| &line[..run])
}

/// The backtick run of an open fence from [`fence_step`]: what closes it.
#[must_use]
pub fn fence_run(opener: &str) -> &str {
    &opener[..opener.len() - opener.trim_start_matches('`').len()]
}

/// Fence state after `line`: the open fence (backtick run plus language tag)
/// or `None` outside one.
///
/// Outside a fence, a delimiter line opens one. Inside, only a backtick run at
/// least as long as the opener's closes it, so a ```` ```bash ```` line inside a
/// ```` ````markdown ```` block is content; text after the closing run is
/// allowed.
#[must_use]
pub fn fence_step(line: &str, opener: Option<&str>) -> Option<String> {
    let Some(run) = leading_fence_run(line) else {
        return opener.map(ToOwned::to_owned);
    };
    match opener {
        None => is_fence_delimiter(line).then(|| {
            let tag = line[run.len()..]
                .split_whitespace()
                .next()
                .unwrap_or_default();
            format!("{run}{tag}")
        }),
        Some(open) => (run.len() < fence_run(open).len() || !is_fence_delimiter(line))
            .then(|| open.to_owned()),
    }
}

/// Open fence (see [`fence_step`]) after walking `text` from state `opener`.
#[must_use]
pub fn fence_opener_after(text: &str, opener: Option<&str>) -> Option<String> {
    let mut current = opener.map(ToOwned::to_owned);
    for line in text.split('\n') {
        current = fence_step(line.trim(), current.as_deref());
    }
    current
}

/// Length of the longest line-leading backtick run in `text` (at least 3): the
/// most a chunk of it needs to close a fence, so split budgets reserve this much.
#[must_use]
pub fn longest_fence_run(text: &str) -> usize {
    text.split('\n')
        .filter_map(|line| leading_fence_run(line.trim_start_matches([' ', '\t'])))
        .map(str::len)
        .max()
        .unwrap_or(3)
}

/// Most characters a balancing pass can add around one chunk: a carried
/// opener, a closing run and their newlines.
fn fence_balance_headroom(text: &str) -> usize {
    text.split('\n')
        .filter_map(|line| fence_step(line.trim(), None))
        .map(|opener| {
            opener
                .chars()
                .count()
                .saturating_add(fence_run(&opener).len())
                .saturating_add(2)
        })
        .max()
        .unwrap_or(0)
}

/// True when `text` ends inside an unclosed code fence.
#[must_use]
pub fn text_has_unclosed_fence(text: &str) -> bool {
    let mut opener: Option<String> = None;
    for line in text.split('\n') {
        opener = fence_step(line, opener.as_deref());
    }
    opener.is_some()
}

/// Final `(in_code, lang)` after walking `text` ([`fence_step`] rules; a
/// carried-in fence is a plain ```).
#[must_use]
pub fn fence_state_after(text: &str, in_code: bool, lang: &str) -> (bool, String) {
    let carried = in_code.then(|| format!("```{lang}"));
    fence_opener_after(text, carried.as_deref()).map_or((false, String::new()), |opener| {
        (true, opener[fence_run(&opener).len()..].to_owned())
    })
}

/// True when a line could be a pipe-table row: `|...|` after trimming.
#[must_use]
pub fn is_pipe_row(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.starts_with('|') && trimmed.ends_with('|')
}

/// True when an atomic block is a code block (its first line opens a fence).
#[must_use]
pub fn is_fence_atom(text: &str) -> bool {
    let first = text.split_once('\n').map_or(text, |(first, _)| first);
    is_fence_delimiter(first.trim_start())
}

/// True when an atomic block is a table (its first line is `|...|`).
#[must_use]
pub fn is_table_atom(text: &str) -> bool {
    is_pipe_row(text.split_once('\n').map_or(text, |(first, _)| first))
}

fn flush_lines(lines: &mut Vec<&str>, atoms: &mut Vec<String>) {
    if lines.is_empty() {
        return;
    }
    let atom = lines.join("\n");
    if !atom.trim().is_empty() {
        atoms.push(atom);
    }
    lines.clear();
}

/// Split markdown into indivisible atoms: fenced code blocks, tables
/// (consecutive `|...|` lines) and paragraphs. Blank lines belong to no atom.
#[must_use]
pub fn split_markdown_atoms(text: &str) -> Vec<String> {
    let mut atoms: Vec<String> = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    let mut opener: Option<String> = None;
    for line in text.split('\n') {
        let next_fence = fence_step(line, None);
        if opener.is_some() {
            current.push(line);
            opener = fence_step(line, opener.as_deref());
            if opener.is_none() {
                flush_lines(&mut current, &mut atoms);
            }
        } else if next_fence.is_some() {
            flush_lines(&mut current, &mut atoms);
            opener = next_fence;
            current.push(line);
        } else if line.trim().is_empty() {
            flush_lines(&mut current, &mut atoms);
        } else {
            // A table line and a non-table line never share an atom.
            let switches = current
                .last()
                .is_some_and(|previous| is_pipe_row(previous) != is_pipe_row(line));
            if switches {
                flush_lines(&mut current, &mut atoms);
            }
            current.push(line);
        }
    }
    flush_lines(&mut current, &mut atoms);
    atoms
}

/// Greedily pack `blocks` (joined by a blank line) into chunks of at most
/// `max_length` characters; a block larger than `max_length` goes out as-is.
#[must_use]
pub fn greedy_pack_blocks(blocks: &[String], max_length: usize) -> Vec<String> {
    let mut packed: Vec<String> = Vec::new();
    let mut current = String::new();
    for block in blocks {
        let block_len = block.chars().count();
        let joined = if current.is_empty() {
            block_len
        } else {
            current.chars().count() + 2 + block_len
        };
        if joined <= max_length {
            if !current.is_empty() {
                current.push_str("\n\n");
            }
            current.push_str(block);
            continue;
        }
        if !current.is_empty() {
            packed.push(std::mem::take(&mut current));
        }
        if block_len <= max_length {
            current.push_str(block);
        } else {
            packed.push(block.clone());
        }
    }
    if !current.is_empty() {
        packed.push(current);
    }
    packed
}

/// Close and reopen a fence across chunk boundaries so each chunk renders
/// alone, with the opener's own backtick run.
#[must_use]
pub fn balance_fences_across_chunks(chunks: &[String]) -> Vec<String> {
    if chunks.len() <= 1 {
        return chunks.to_vec();
    }
    let mut out: Vec<String> = Vec::with_capacity(chunks.len());
    let mut carry: Option<String> = None;
    for chunk in chunks {
        let mut body = String::new();
        if let Some(open) = &carry {
            body.push_str(open);
            body.push('\n');
        }
        body.push_str(chunk);
        carry = fence_opener_after(chunk, carry.as_deref());
        if let Some(open) = &carry {
            body.push('\n');
            body.push_str(fence_run(open));
        }
        out.push(body);
    }
    out
}

/// Byte offset of the first character of `text` at or after `budget`
/// characters: the end of the longest prefix within the budget.
fn char_budget(text: &str, budget: usize) -> usize {
    text.char_indices()
        .nth(budget)
        .map_or(text.len(), |(offset, _)| offset)
}

/// Split at the nearest paragraph boundary within `max_chars`; return
/// `(head, tail)` whose concatenation is `text`.
///
/// Priority: blank line, then a newline after sentence-ending punctuation, then
/// the last newline, then the window boundary.
#[must_use]
fn split_at_paragraph_boundary(text: &str, max_chars: usize) -> (&str, &str) {
    let window = &text[..char_budget(text, max_chars)];
    let Some(blank) = window.rfind("\n\n") else {
        return hard_split(text, window);
    };
    if blank == 0 {
        return hard_split(text, window);
    }
    (&text[..blank + 2], &text[blank + 2..])
}

fn hard_split<'a>(text: &'a str, window: &'a str) -> (&'a str, &'a str) {
    let sentence_end = window
        .char_indices()
        .rfind(|(offset, ch)| {
            matches!(ch, '.' | '!' | '?' | '\u{3002}' | '\u{FF01}' | '\u{FF1F}')
                && window[*offset + ch.len_utf8()..].starts_with('\n')
        })
        .map_or(0, |(offset, ch)| offset + ch.len_utf8() + 1);
    if sentence_end > 0 {
        return (&text[..sentence_end], &text[sentence_end..]);
    }
    let Some(newline) = window.rfind('\n') else {
        return (window, &text[window.len()..]);
    };
    if newline == 0 {
        return (window, &text[window.len()..]);
    }
    (&text[..=newline], &text[newline + 1..])
}

/// Newline-preferred splitting to an exact content budget.
fn chunk_newline_at_limit(text: &str, split_limit: usize) -> Vec<String> {
    let split_limit = split_limit.max(1);
    if text.chars().count() <= split_limit {
        return vec![text.to_owned()];
    }
    let mut chunks: Vec<String> = Vec::new();
    let mut remaining = text;
    while remaining.chars().count() > split_limit {
        let budget = char_budget(remaining, split_limit);
        let split_at = match remaining[..budget].rfind('\n') {
            Some(newline) if newline > 0 && newline >= budget / 2 => newline,
            _ => budget,
        };
        chunks.push(remaining[..split_at].to_owned());
        remaining = remaining[split_at..].trim_start_matches('\n');
    }
    if !remaining.is_empty() {
        chunks.push(remaining.to_owned());
    }
    chunks
}

/// Newline-preferred splitting without balancing: headroom is reserved for the
/// opener, closing run and newlines a balancing pass adds.
#[must_use]
pub fn chunk_newline_preferred(text: &str, limit: usize) -> Vec<String> {
    let split_limit = if text.contains("```") {
        limit.saturating_sub(fence_balance_headroom(text))
    } else {
        limit
    };
    chunk_newline_at_limit(text, split_limit)
}

/// Phase 2 of the paragraph chunker: greedy merge of the atoms; an oversized
/// fence or table atom stays indivisible. Returns the chunks and the indexes of
/// the indivisible ones.
fn merge_atoms(atoms: &[String], max_chars: usize) -> (Vec<String>, BTreeSet<usize>) {
    let mut chunks: Vec<String> = Vec::new();
    let mut indivisible: BTreeSet<usize> = BTreeSet::new();
    let mut parts: Vec<&str> = Vec::new();
    let mut length = 0_usize;
    for atom in atoms {
        let atom_len = atom.chars().count();
        let separator = if parts.is_empty() { 0 } else { 2 };
        if !parts.is_empty() && length + separator + atom_len > max_chars {
            chunks.push(parts.join("\n\n"));
            parts.clear();
            length = 0;
        }
        let atomic = is_fence_atom(atom) || is_table_atom(atom);
        if parts.is_empty() && atom_len > max_chars && atomic {
            indivisible.insert(chunks.len());
            chunks.push(atom.clone());
            continue;
        }
        parts.push(atom);
        length += if parts.len() == 1 { 0 } else { 2 };
        length += atom_len;
    }
    if !parts.is_empty() {
        chunks.push(parts.join("\n\n"));
    }
    (chunks, indivisible)
}

/// Phase 3 of the paragraph chunker: split still-oversized divisible chunks at
/// paragraph boundaries.
fn split_oversized_chunks(
    chunks: &[String],
    indivisible: &BTreeSet<usize>,
    max_chars: usize,
) -> Vec<String> {
    let mut result: Vec<String> = Vec::new();
    for (index, chunk) in chunks.iter().enumerate() {
        if chunk.chars().count() <= max_chars
            || indivisible.contains(&index)
            || text_has_unclosed_fence(chunk)
        {
            result.push(chunk.clone());
            continue;
        }
        let mut remaining = chunk.as_str();
        while remaining.chars().count() > max_chars {
            let (mut head, mut tail) = split_at_paragraph_boundary(remaining, max_chars);
            if head.is_empty() {
                let budget = char_budget(remaining, max_chars);
                head = &remaining[..budget];
                tail = &remaining[budget..];
            }
            if !head.is_empty() {
                result.push(head.to_owned());
            }
            remaining = tail;
        }
        if !remaining.is_empty() {
            result.push(remaining.to_owned());
        }
    }
    result
}

/// Phase 4 of the paragraph chunker: merge small chunks with their neighbours.
fn merge_small_chunks(chunks: Vec<String>, max_chars: usize) -> Vec<String> {
    let mut merged: Vec<String> = Vec::new();
    for chunk in chunks {
        let chunk_len = chunk.chars().count();
        let combinable = merged
            .last()
            .is_some_and(|previous| previous.chars().count() + 2 + chunk_len <= max_chars);
        if combinable {
            // `combinable` is only true once a previous chunk exists.
            let last = merged.len() - 1;
            merged[last].push_str("\n\n");
            merged[last].push_str(&chunk);
        } else {
            merged.push(chunk);
        }
    }
    merged
}

/// Split markdown into chunks of at most `limit` characters, respecting fences.
///
/// `prefer_paragraphs` greedily merges atoms (fences, tables, paragraphs) and
/// splits oversized prose at paragraph boundaries; without balancing, a single
/// atom larger than `limit` is emitted oversize, not broken. Otherwise
/// newline-preferred hard splitting runs with headroom reserved for fence
/// markers. With `balance_fences`, each chunk closes and reopens a fence so it
/// renders alone, and content is split again if the markers would exceed
/// `limit`. A limit too small for one content character and both markers skips
/// synthetic balancing rather than enlarging a chunk.
#[must_use]
pub fn split_text_fence_aware(
    text: &str,
    limit: usize,
    prefer_paragraphs: bool,
    balance_fences: bool,
) -> Vec<String> {
    if text.is_empty() || limit == 0 {
        return Vec::new();
    }
    let headroom = fence_balance_headroom(text);
    let balance = balance_fences && limit > headroom;
    let chunks = if prefer_paragraphs {
        let (merged, indivisible) = merge_atoms(&split_markdown_atoms(text), limit);
        let split = split_oversized_chunks(&merged, &indivisible, limit);
        merge_small_chunks(split, limit)
    } else if balance {
        chunk_newline_preferred(text, limit)
    } else {
        chunk_newline_at_limit(text, limit)
    };
    if !balance {
        return chunks;
    }
    let balanced = balance_fences_across_chunks(&chunks);
    if balanced.iter().all(|chunk| chunk.chars().count() <= limit) {
        return balanced;
    }
    let content_limit = limit - headroom;
    let resized: Vec<String> = chunks
        .iter()
        .flat_map(|chunk| chunk_newline_at_limit(chunk, content_limit))
        .collect();
    balance_fences_across_chunks(&resized)
}

/// Age of the short-lived echo record of the agent's own sends.
pub const RECENT_SENT_TTL: Duration = Duration::from_secs(300);

/// Most recent sends kept in the short-lived echo record.
pub const MAX_RECENT_SENT: usize = 256;

/// What a reconnecting event stream must remember between connections.
///
/// A daemon that tags each event with an `id` replays the events after a
/// reconnect's `Last-Event-ID` from its buffer, so messages that arrived while
/// the stream was down are delivered instead of lost. A daemon that sends no
/// ids behaves as before: nothing is sent and nothing is remembered.
#[derive(Debug, Default)]
pub struct ReconnectDeliveryTracker {
    last_event_id: Option<String>,
    pending_event_id: Option<String>,
    recent_sent: VecDeque<(i64, Instant)>,
    sent_timestamps: BTreeSet<i64>,
    sent_timestamp_order: VecDeque<i64>,
}

impl ReconnectDeliveryTracker {
    /// Construct an empty tracker.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record an `id:` line. The id precedes its data line and becomes the
    /// resume point only once that event ran; an empty id is not one.
    pub fn note_id_line(&mut self, id: &str) {
        self.pending_event_id = (!id.trim().is_empty()).then(|| id.trim().to_owned());
    }

    /// Record that a `data:` line was handled; return the resume point.
    pub fn note_data_handled(&mut self) -> Option<&str> {
        if let Some(pending) = self.pending_event_id.take() {
            self.last_event_id = Some(pending);
        }
        self.last_event_id.as_deref()
    }

    /// The `Last-Event-ID` header value for a reconnect.
    ///
    /// An id whose data line never arrived is not consumed: it is dropped here
    /// so the daemon replays that event again.
    pub fn reconnect_header(&mut self) -> Option<String> {
        self.pending_event_id = None;
        self.last_event_id.clone()
    }

    /// Record a sent message's timestamp so its echo-back is recognised.
    pub fn track_sent(&mut self, timestamp: i64, now: Instant) {
        if let Some(index) = self
            .sent_timestamp_order
            .iter()
            .position(|sent_at| *sent_at == timestamp)
        {
            self.sent_timestamp_order.remove(index);
        }
        self.sent_timestamp_order.push_back(timestamp);
        self.sent_timestamps.insert(timestamp);
        while self.sent_timestamp_order.len() > MAX_RECENT_SENT {
            let Some(oldest) = self.sent_timestamp_order.pop_front() else {
                break;
            };
            self.sent_timestamps.remove(&oldest);
        }
        self.recent_sent.push_back((timestamp, now));
        while self.recent_sent.len() > MAX_RECENT_SENT {
            self.recent_sent.pop_front();
        }
    }

    /// True for the echo of a message the agent sent.
    ///
    /// The short-lived record is consumed on a match. A replay can return the
    /// agent's own message after that record expired, so the longer-lived
    /// record of sent timestamps counts too.
    pub fn consume_sent_timestamp(&mut self, timestamp: i64, now: Instant) -> bool {
        while self
            .recent_sent
            .front()
            .is_some_and(|(_, seen)| now.saturating_duration_since(*seen) > RECENT_SENT_TTL)
        {
            self.recent_sent.pop_front();
        }
        match self
            .recent_sent
            .iter()
            .position(|(sent_at, _)| *sent_at == timestamp)
        {
            Some(index) => {
                self.recent_sent.remove(index);
                true
            }
            None => self.sent_timestamps.contains(&timestamp),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::{
        RECENT_SENT_TTL, ReconnectDeliveryTracker, balance_fences_across_chunks,
        fence_opener_after, fence_run, fence_state_after, fence_step, greedy_pack_blocks,
        is_fence_atom, is_fence_delimiter, is_table_atom, longest_fence_run, split_markdown_atoms,
        split_text_fence_aware, text_has_unclosed_fence,
    };
    use std::time::{Duration, Instant};

    #[test]
    fn inline_triple_backticks_do_not_open_a_block() {
        assert!(!is_fence_delimiter("```pip install foo```"));
        assert!(is_fence_delimiter("```python"));
        assert!(is_fence_delimiter("```"));
        assert_eq!(fence_step("```pip install foo```", None), None);
        assert_eq!(fence_step("```python", None).as_deref(), Some("```python"));
        assert_eq!(
            fence_step("``` tag with spaces", None).as_deref(),
            Some("```tag")
        );
        // An inline code span never ends a real block either.
        assert_eq!(
            fence_step("```literal```", Some("```text")).as_deref(),
            Some("```text")
        );
    }

    #[test]
    fn longer_outer_fence_is_closed_only_by_a_run_as_long() {
        let outer = "````markdown";
        for inner in ["```bash", "```", "``` done"] {
            assert_eq!(
                fence_step(inner, Some(outer)).as_deref(),
                Some(outer),
                "{inner}"
            );
        }
        assert_eq!(fence_step("````", Some(outer)), None);
        assert_eq!(fence_step("```` done", Some(outer)), None);
        assert_eq!(fence_step("`````", Some(outer)), None);
        // Text after the closing run is allowed; a longer opener needs a longer closer.
        assert_eq!(fence_step("``` (1/2)", Some("```py")), None);
        assert_eq!(fence_step("```` \u{2589}", Some("````md")), None);
        assert_eq!(fence_run("````md"), "````");
    }

    #[test]
    fn nested_fence_text_stays_open_until_the_outer_run() {
        let text = "````md\n```py\nx\n```\nstill code\n```` \u{2589}\nprose";
        assert_eq!(fence_opener_after(text, None), None);
        assert!(!text_has_unclosed_fence(text));
        let cut = "````md\n```py\nx\n```\n```` \u{2589}";
        assert_eq!(fence_opener_after(cut, None), None);
        assert_eq!(
            fence_opener_after("````md\n```py\nx\n```\n", None).as_deref(),
            Some("````md")
        );
        assert_eq!(
            fence_state_after("```python\nx", false, ""),
            (true, "python".to_owned())
        );
        assert_eq!(
            fence_state_after("x\n```", true, "py"),
            (false, String::new())
        );
        assert_eq!(longest_fence_run("````\n```\n  ``````"), 6);
        assert_eq!(longest_fence_run("no fences"), 3);
    }

    #[test]
    fn atoms_keep_fences_and_tables_whole() {
        let text = "intro\n```py\nx\n```\n| a | b |\n|---|---|\n| 1 | 2 |\nafter";
        let atoms = split_markdown_atoms(text);
        assert_eq!(
            atoms,
            [
                "intro",
                "```py\nx\n```",
                "| a | b |\n|---|---|\n| 1 | 2 |",
                "after"
            ]
        );
        assert!(is_fence_atom(&atoms[1]));
        assert!(is_table_atom(&atoms[2]));
        assert!(!is_fence_atom("```literal```\nrest"));
        assert_eq!(
            split_markdown_atoms("```literal```\nParagraph words."),
            ["```literal```\nParagraph words."]
        );
        assert_eq!(
            greedy_pack_blocks(&["a".to_owned(), "bbb".to_owned(), "cc".to_owned()], 6),
            ["a\n\nbbb", "cc"]
        );
        let balanced = balance_fences_across_chunks(&["```py\nx".to_owned(), "y\n```".to_owned()]);
        assert_eq!(balanced, ["```py\nx\n```", "```py\ny\n```"]);
        assert_eq!(
            balance_fences_across_chunks(&["````md\nx".to_owned(), "y\n````".to_owned()]),
            ["````md\nx\n````", "````md\ny\n````"]
        );
        assert_eq!(
            balance_fences_across_chunks(&["closed".to_owned()]),
            ["closed"]
        );
    }

    #[test]
    fn paragraph_splitter_moves_prose_out_of_an_inline_span() {
        let text = "```literal```\nParagraph outside code with ordinary words.";
        let chunks = split_text_fence_aware(text, 32, true, false);
        assert!(
            chunks.iter().all(|chunk| chunk.chars().count() <= 32),
            "{chunks:?}"
        );
        let fenced = format!("```python\n{}```", "x = 1\n".repeat(20));
        assert_eq!(
            split_text_fence_aware(&fenced, 32, true, false),
            vec![fenced]
        );
        assert!(split_text_fence_aware("", 32, true, false).is_empty());
    }

    #[test]
    fn text_after_a_closing_fence_does_not_turn_later_prose_into_code() {
        let paragraph = format!("{}\n\n", "Ordinary words follow the block here. ".repeat(5));
        let text = format!("```python\nx = 1\n``` done\n\n{}", paragraph.repeat(8));
        let chunks = split_text_fence_aware(&text, 300, true, true);
        assert!(chunks.len() > 2);
        assert!(
            chunks[1..].iter().all(|chunk| !chunk.starts_with("```")),
            "{chunks:?}"
        );
        assert!(!text_has_unclosed_fence("```py\nx\n``` (1/2)"));
    }

    #[test]
    fn split_reply_reopens_and_closes_an_outer_fence_with_its_own_run() {
        let inner: Vec<String> = (0..60).map(|index| format!("print({index})")).collect();
        let text = format!(
            "Save as README.md:\n\n````markdown\n# Tool\n\n```python\n{}\n```\n\nDone.\n````\n\nAfter **prose**.",
            inner.join("\n")
        );
        let chunks = split_text_fence_aware(&text, 300, false, true);
        assert!(chunks.len() > 2);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 300));
        assert!(chunks.iter().all(|chunk| !text_has_unclosed_fence(chunk)));
        assert!(
            chunks[1..]
                .iter()
                .any(|chunk| chunk.starts_with("````markdown\n"))
        );
        assert!(chunks.iter().any(|chunk| chunk.ends_with("\n````")));
        assert!(chunks.last().unwrap().contains("After **prose**."));
    }

    #[test]
    fn long_fence_chunks_stay_within_the_limit() {
        let runs = ["```".to_owned(), "`".repeat(12)];
        for run in &runs {
            for tail in [format!("\n{run}"), String::new()] {
                for size in (560..860).step_by(7) {
                    let text = format!("{run}\n{}{tail}", "x".repeat(size));
                    let chunks = split_text_fence_aware(&text, 300, false, true);
                    let widest = chunks
                        .iter()
                        .map(|chunk| chunk.chars().count())
                        .max()
                        .unwrap_or(0);
                    assert!(widest <= 300, "run {} size {size}: {chunks:?}", run.len());
                }
            }
        }
    }

    #[test]
    fn long_fence_wrappers_respect_a_small_hard_limit() {
        let run = "`".repeat(40);
        let text = format!("{run}text\n{}\n{run}", "x".repeat(500));
        for prefer_paragraphs in [false, true] {
            let chunks = split_text_fence_aware(&text, 128, prefer_paragraphs, true);
            assert!(chunks.len() > 2, "{chunks:?}");
            assert!(
                chunks.iter().all(|chunk| chunk.chars().count() <= 128),
                "{chunks:?}"
            );
            assert!(
                chunks.iter().all(|chunk| !text_has_unclosed_fence(chunk)),
                "{chunks:?}"
            );
        }

        let short_run = "`".repeat(12);
        let tiny = split_text_fence_aware(
            &format!("{short_run}\ncontent\n{short_run}"),
            20,
            false,
            true,
        );
        assert!(tiny.iter().all(|chunk| chunk.chars().count() <= 20));
    }

    #[test]
    fn reconnect_resumes_from_the_last_handled_event_id() {
        let mut tracker = ReconnectDeliveryTracker::new();
        assert_eq!(tracker.reconnect_header(), None);
        tracker.note_id_line("1");
        assert_eq!(tracker.note_data_handled(), Some("1"));
        tracker.note_id_line("2");
        assert_eq!(tracker.reconnect_header().as_deref(), Some("1"));
        assert_eq!(tracker.reconnect_header().as_deref(), Some("1"));
        tracker.note_id_line("2");
        assert_eq!(tracker.note_data_handled(), Some("2"));
        assert_eq!(tracker.reconnect_header().as_deref(), Some("2"));
        tracker.note_id_line("");
        tracker.note_data_handled();
        assert_eq!(tracker.reconnect_header().as_deref(), Some("2"));
    }

    #[test]
    fn sent_timestamp_history_evicts_the_oldest_entry_at_capacity() {
        let now = Instant::now();
        let mut tracker = ReconnectDeliveryTracker::new();
        let cap = i64::try_from(super::MAX_RECENT_SENT).unwrap();
        for timestamp in 0..=cap {
            tracker.track_sent(timestamp, now);
        }
        assert_eq!(tracker.recent_sent.len(), super::MAX_RECENT_SENT);
        assert_eq!(tracker.sent_timestamps.len(), super::MAX_RECENT_SENT);
        assert_eq!(tracker.sent_timestamp_order.len(), super::MAX_RECENT_SENT);
        assert!(!tracker.sent_timestamps.contains(&0));
        assert!(!tracker.consume_sent_timestamp(0, now));
        assert!(tracker.consume_sent_timestamp(cap, now));
    }

    #[test]
    fn late_replayed_echo_of_our_own_send_is_dropped() {
        let now = Instant::now();
        let mut tracker = ReconnectDeliveryTracker::new();
        assert!(!tracker.consume_sent_timestamp(777, now));
        tracker.track_sent(777, now);
        assert!(!tracker.consume_sent_timestamp(778, now));
        // The short-lived record answers first and is consumed by the match.
        assert!(tracker.consume_sent_timestamp(777, now));
        assert!(tracker.recent_sent.is_empty());
        // A replay after the 300-second echo record expired still counts as our echo.
        let later = now + RECENT_SENT_TTL + Duration::from_secs(1);
        assert!(tracker.consume_sent_timestamp(777, later));
        assert!(tracker.consume_sent_timestamp(777, later));
        for timestamp in 1..=300 {
            tracker.track_sent(timestamp, now);
        }
        assert_eq!(tracker.recent_sent.len(), super::MAX_RECENT_SENT);
    }
}
