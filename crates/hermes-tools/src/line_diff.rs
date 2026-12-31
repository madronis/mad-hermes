//! Unified diffs that stay quick on huge edits.
//!
//! Pairing lines again and again when a change touches many of them is
//! quadratic: replacing every other line of a 20k-line file cost seconds, all
//! after the file was written. The pairing gets a work budget. An edit that
//! exceeds it is paired in O(n log n) instead (patience pairing over the
//! lines unique to both sides, then k-th copy to k-th copy); that diff is as
//! valid, only sometimes longer.

use std::collections::HashMap;
use std::collections::HashSet;

/// Line comparisons one exact pairing may spend before the quick pairing
/// takes over; about a second of work.
const MAX_WORK: i64 = 10_000_000;

/// One matched run: `old[start..start + len]` equals `new[new_start..]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MatchBlock {
    /// First matching line of `old`.
    old_start: usize,
    /// First matching line of `new`.
    new_start: usize,
    /// Number of matching lines.
    len: usize,
}

/// What one run of a hunk does with the lines it covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OpcodeTag {
    /// Both sides hold the same lines.
    Equal,
    /// The old lines are gone and the new ones stand in their place.
    Replace,
    /// The old lines are gone.
    Delete,
    /// The new lines are added.
    Insert,
}

/// One row of a grouped hunk: a tag with the ranges it covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Opcode {
    /// What the run does.
    pub tag: OpcodeTag,
    /// Half-open `old` range.
    pub old_start: usize,
    /// Half-open `old` range end.
    pub old_end: usize,
    /// Half-open `new` range.
    pub new_start: usize,
    /// Half-open `new` range end.
    pub new_end: usize,
}

/// The exact matcher, with a cumulative work budget.
///
/// Work is charged as `1 + occurrences in new` per `old` line of every
/// `find_longest_match` call, so the whole recursion costs no more than the
/// budget however the changes are arranged.
struct Budgeted<'a> {
    old: &'a [String],
    new: &'a [String],
    /// Lines of `new` and where each occurs.
    positions: HashMap<&'a str, Vec<usize>>,
    /// Lines so frequent in `new` that matching them would pair noise.
    popular: HashSet<&'a str>,
    remaining: i64,
}

impl<'a> Budgeted<'a> {
    fn new(old: &'a [String], new: &'a [String], budget: i64) -> Self {
        let mut counts: HashMap<&str, Vec<usize>> = HashMap::new();
        for (index, line) in new.iter().enumerate() {
            counts.entry(line.as_str()).or_default().push(index);
        }
        // A line occurring again and again (a closing brace in a huge file)
        // pairs noise: leave it out of the match once it occurs more than
        // `len / 200 + 1` times in a file of at least 200 lines, and never
        // charge its occurrences against the budget.
        let popular = if new.len() >= 200 {
            let threshold = new.len() / 200 + 1;
            counts
                .iter()
                .filter(|(_, indices)| indices.len() > threshold)
                .map(|(line, _)| *line)
                .collect::<HashSet<_>>()
        } else {
            HashSet::new()
        };
        Self {
            old,
            new,
            positions: counts,
            popular,
            remaining: budget,
        }
    }

    /// Longest matching block of the two ranges, or `None` past the budget.
    fn find_longest_match(
        &mut self,
        old_start: usize,
        old_stop: usize,
        new_start: usize,
        new_stop: usize,
    ) -> Option<MatchBlock> {
        for line in &self.old[old_start..old_stop] {
            let occurrences = if self.popular.contains(line.as_str()) {
                0
            } else {
                self.positions.get(line.as_str()).map_or(0, Vec::len)
            };
            let charge = i64::try_from(occurrences.saturating_add(1)).unwrap_or(i64::MAX);
            self.remaining -= charge;
        }
        if self.remaining < 0 {
            return None;
        }
        let mut best = (old_start, new_start, 0_usize);
        let mut previous_run: HashMap<usize, usize> = HashMap::new();
        for index in old_start..old_stop {
            let mut run: HashMap<usize, usize> = HashMap::new();
            let line = self.old[index].as_str();
            if !self.popular.contains(line)
                && let Some(spots) = self.positions.get(line)
            {
                for &spot in spots {
                    if spot < new_start {
                        continue;
                    }
                    if spot >= new_stop {
                        break;
                    }
                    let length = match spot.checked_sub(1) {
                        Some(before) => previous_run.get(&before).copied().unwrap_or(0) + 1,
                        None => 1,
                    };
                    run.insert(spot, length);
                    if length > best.2 {
                        best = (index + 1 - length, spot + 1 - length, length);
                    }
                }
            }
            previous_run = run;
        }
        let (mut old_at, mut new_at, mut length) = best;
        // Extend the match over the equal lines at each end. A popular line
        // never anchors a match, but an equal one still extends it.
        while old_at > old_start
            && new_at > new_start
            && self.old[old_at - 1] == self.new[new_at - 1]
        {
            old_at -= 1;
            new_at -= 1;
            length += 1;
        }
        while old_at + length < old_stop
            && new_at + length < new_stop
            && self.old[old_at + length] == self.new[new_at + length]
        {
            length += 1;
        }
        Some(MatchBlock {
            old_start: old_at,
            new_start: new_at,
            len: length,
        })
    }

    /// Every matching block, or `None` past the budget.
    fn matching_blocks(&mut self) -> Option<Vec<MatchBlock>> {
        let mut queue = vec![(0, self.old.len(), 0, self.new.len())];
        let mut found = Vec::new();
        while let Some((old_start, old_stop, new_start, new_stop)) = queue.pop() {
            let block = self.find_longest_match(old_start, old_stop, new_start, new_stop)?;
            if block.len == 0 {
                continue;
            }
            if old_start < block.old_start && new_start < block.new_start {
                queue.push((old_start, block.old_start, new_start, block.new_start));
            }
            if block.old_start + block.len < old_stop && block.new_start + block.len < new_stop {
                queue.push((
                    block.old_start + block.len,
                    old_stop,
                    block.new_start + block.len,
                    new_stop,
                ));
            }
            found.push(block);
        }
        found.sort_unstable();
        let mut collapsed: Vec<MatchBlock> = Vec::with_capacity(found.len() + 1);
        for block in found {
            match collapsed.last_mut() {
                Some(last)
                    if last.old_start + last.len == block.old_start
                        && last.new_start + last.len == block.new_start =>
                {
                    last.len += block.len;
                }
                _ => collapsed.push(block),
            }
        }
        collapsed.push(MatchBlock {
            old_start: self.old.len(),
            new_start: self.new.len(),
            len: 0,
        });
        Some(collapsed)
    }
}

/// Longest chain of `(old line, new line)` pairs, given in `old` order, whose
/// new indices rise too.
fn longest_rising(pairs: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut tails: Vec<usize> = Vec::with_capacity(pairs.len());
    let mut tail_at: Vec<usize> = Vec::with_capacity(pairs.len());
    let mut previous = vec![usize::MAX; pairs.len()];
    for (n, (_, new_index)) in pairs.iter().enumerate() {
        let spot = tails.partition_point(|tail| *tail < *new_index);
        if spot == tails.len() {
            tails.push(*new_index);
            tail_at.push(n);
        } else {
            tails[spot] = *new_index;
            tail_at[spot] = n;
        }
        previous[n] = if spot > 0 {
            tail_at[spot - 1]
        } else {
            usize::MAX
        };
    }
    let mut chain = Vec::new();
    if let Some(mut n) = tail_at.last().copied() {
        while n != usize::MAX {
            chain.push(pairs[n]);
            n = previous[n];
        }
    }
    chain.reverse();
    chain
}

/// Matching line numbers of two regions starting at `at`: the lines that
/// occur once on both sides, or, without `unique`, the k-th copy of each line
/// with its k-th copy.
fn same_lines(
    old: &[String],
    new: &[String],
    at: (usize, usize),
    unique: bool,
) -> Vec<(usize, usize)> {
    let mut places: HashMap<&str, Vec<usize>> = HashMap::with_capacity(new.len());
    for (index, line) in new.iter().enumerate() {
        places.entry(line.as_str()).or_default().push(index);
    }
    let mut copies: HashMap<&str, usize> = HashMap::with_capacity(old.len());
    for line in old {
        *copies.entry(line.as_str()).or_default() += 1;
    }
    let mut seen: HashMap<&str, usize> = HashMap::new();
    let mut pairs = Vec::new();
    for (offset, line) in old.iter().enumerate() {
        let key = line.as_str();
        let slot = seen.entry(key).or_insert(0);
        let occurrence = *slot;
        *slot += 1;
        let Some(there) = places.get(key) else {
            continue;
        };
        let count = copies.get(key).copied().unwrap_or(0);
        if occurrence < there.len() && (!unique || (count == 1 && there.len() == 1)) {
            pairs.push((at.0 + offset, at.1 + there[occurrence]));
        }
    }
    longest_rising(&pairs)
}

/// Pairs of matching line numbers: the shared head, unique-line anchors
/// between the changed middle, the shared tail, and k-th-copy pairings inside
/// every gap.
fn pair_lines(old: &[String], new: &[String]) -> Vec<(usize, usize)> {
    let limit = old.len().min(new.len());
    let head = (0..limit).find(|&n| old[n] != new[n]).unwrap_or(limit);
    let tail = (0..limit - head)
        .find(|&n| old[old.len() - 1 - n] != new[new.len() - 1 - n])
        .unwrap_or(limit - head);
    let (old_end, new_end) = (old.len() - tail, new.len() - tail);
    let mut pairs: Vec<(usize, usize)> = (0..head).map(|index| (index, index)).collect();
    let mut edges = same_lines(&old[head..old_end], &new[head..new_end], (head, head), true);
    edges.extend((0..tail).map(|n| (old_end + n, new_end + n)));
    edges.push((old.len(), new.len()));
    let (mut old_at, mut new_at) = (head, head);
    for (old_stop, new_stop) in edges {
        pairs.extend(same_lines(
            &old[old_at..old_stop],
            &new[new_at..new_stop],
            (old_at, new_at),
            false,
        ));
        pairs.push((old_stop, new_stop));
        old_at = old_stop + 1;
        new_at = new_stop + 1;
    }
    pairs.pop();
    pairs
}

/// Matching blocks of the quick pairing, ending with the empty sentinel.
fn paired_blocks(old: &[String], new: &[String]) -> Vec<MatchBlock> {
    let mut blocks: Vec<MatchBlock> = Vec::new();
    for (old_index, new_index) in pair_lines(old, new) {
        match blocks.last_mut() {
            Some(last)
                if last.old_start + last.len == old_index
                    && last.new_start + last.len == new_index =>
            {
                last.len += 1;
            }
            _ => blocks.push(MatchBlock {
                old_start: old_index,
                new_start: new_index,
                len: 1,
            }),
        }
    }
    blocks.push(MatchBlock {
        old_start: old.len(),
        new_start: new.len(),
        len: 0,
    });
    blocks
}

/// Opcode rows over `blocks`, which must end with the empty sentinel.
fn opcodes(blocks: &[MatchBlock]) -> Vec<Opcode> {
    let mut rows = Vec::new();
    let (mut old_at, mut new_at) = (0_usize, 0_usize);
    for block in blocks {
        let (old_stop, new_stop) = (block.old_start, block.new_start);
        if old_at < old_stop && new_at < new_stop {
            rows.push(Opcode {
                tag: OpcodeTag::Replace,
                old_start: old_at,
                old_end: old_stop,
                new_start: new_at,
                new_end: new_stop,
            });
        } else if old_at < old_stop {
            rows.push(Opcode {
                tag: OpcodeTag::Delete,
                old_start: old_at,
                old_end: old_stop,
                new_start: new_at,
                new_end: new_stop,
            });
        } else if new_at < new_stop {
            rows.push(Opcode {
                tag: OpcodeTag::Insert,
                old_start: old_at,
                old_end: old_stop,
                new_start: new_at,
                new_end: new_stop,
            });
        }
        (old_at, new_at) = (block.old_start + block.len, block.new_start + block.len);
        if block.len > 0 {
            rows.push(Opcode {
                tag: OpcodeTag::Equal,
                old_start: block.old_start,
                old_end: old_at,
                new_start: block.new_start,
                new_end: new_at,
            });
        }
    }
    rows
}

/// Hunk groups of at most `2 * context` unchanged lines between changes,
/// with the unchanged head and tail trimmed to `context`.
fn grouped(mut codes: Vec<Opcode>, context: usize) -> Vec<Vec<Opcode>> {
    if codes.is_empty() {
        codes.push(Opcode {
            tag: OpcodeTag::Equal,
            old_start: 0,
            old_end: 1,
            new_start: 0,
            new_end: 1,
        });
    }
    let span = 2 * context;
    if codes[0].tag == OpcodeTag::Equal {
        codes[0].old_start = codes[0]
            .old_start
            .max(codes[0].old_end.saturating_sub(context));
        codes[0].new_start = codes[0]
            .new_start
            .max(codes[0].new_end.saturating_sub(context));
    }
    let last = codes.len() - 1;
    if codes[last].tag == OpcodeTag::Equal {
        codes[last].old_end = codes[last].old_end.min(codes[last].old_start + context);
        codes[last].new_end = codes[last].new_end.min(codes[last].new_start + context);
    }
    let mut groups: Vec<Vec<Opcode>> = Vec::new();
    let mut group: Vec<Opcode> = Vec::new();
    for code in codes {
        if code.tag == OpcodeTag::Equal && code.old_end - code.old_start > span {
            group.push(Opcode {
                old_end: code.old_start + context,
                new_end: code.new_start + context,
                ..code
            });
            groups.push(std::mem::take(&mut group));
            group.push(Opcode {
                old_start: code.old_end.saturating_sub(context),
                new_start: code.new_end.saturating_sub(context),
                ..code
            });
            continue;
        }
        group.push(code);
    }
    if !(group.is_empty() || (group.len() == 1 && group[0].tag == OpcodeTag::Equal)) {
        groups.push(group);
    }
    groups
}

/// Hunk groups of the two line lists, pairing within the work budget and
/// falling back to the quick pairing past it.
pub(crate) fn grouped_hunks(old: &[String], new: &[String]) -> Vec<Vec<Opcode>> {
    grouped_hunks_within(MAX_WORK, old, new)
}

/// [`grouped_hunks`] with an explicit budget, for tests.
fn grouped_hunks_within(budget: i64, old: &[String], new: &[String]) -> Vec<Vec<Opcode>> {
    let blocks = match Budgeted::new(old, new, budget).matching_blocks() {
        Some(blocks) => blocks,
        None => paired_blocks(old, new),
    };
    grouped(opcodes(&blocks), 3)
}

/// One range of a hunk header: `start,count`, the count alone left out for a
/// single line and the start kept as it is for none.
pub(crate) fn format_range(begin: usize, end: usize) -> String {
    let length = end - begin;
    if length == 1 {
        (begin + 1).to_string()
    } else if length == 0 {
        begin.to_string()
    } else {
        format!("{},{length}", begin + 1)
    }
}

/// Unified diff rows of two line lists: `--- fromfile`, `+++ tofile`, then
/// one `@@` hunk per group with ` `, `-`, and `+` rows. Every row keeps the
/// line's own end. Empty when the line lists are equal.
#[cfg(test)]
pub(crate) fn unified_diff(
    old: &[String],
    new: &[String],
    fromfile: &str,
    tofile: &str,
) -> Vec<String> {
    unified_diff_within(MAX_WORK, old, new, fromfile, tofile)
}

/// [`unified_diff`] with an explicit pairing budget, for tests.
#[cfg(test)]
fn unified_diff_within(
    budget: i64,
    old: &[String],
    new: &[String],
    fromfile: &str,
    tofile: &str,
) -> Vec<String> {
    let mut rows = Vec::new();
    for group in grouped_hunks_within(budget, old, new) {
        let Some(first) = group.first() else {
            continue;
        };
        let Some(last) = group.last() else {
            continue;
        };
        rows.push(format!(
            "@@ -{} +{} @@\n",
            format_range(first.old_start, last.old_end),
            format_range(first.new_start, last.new_end)
        ));
        for code in group {
            match code.tag {
                OpcodeTag::Equal => {
                    for line in &old[code.old_start..code.old_end] {
                        rows.push(format!(" {line}"));
                    }
                }
                OpcodeTag::Replace | OpcodeTag::Delete | OpcodeTag::Insert => {
                    for line in &old[code.old_start..code.old_end] {
                        rows.push(format!("-{line}"));
                    }
                    for line in &new[code.new_start..code.new_end] {
                        rows.push(format!("+{line}"));
                    }
                }
            }
        }
    }
    if rows.is_empty() {
        return rows;
    }
    let mut all = Vec::with_capacity(rows.len() + 2);
    all.push(format!("--- {fromfile}\n"));
    all.push(format!("+++ {tofile}\n"));
    all.extend(rows);
    all
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{Budgeted, MAX_WORK, grouped_hunks_within, unified_diff, unified_diff_within};

    /// Apply unified diff `rows` (with their `---`/`+++` header) to `old`.
    fn apply(old: &[String], rows: &[String]) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut at = 0_usize;
        for row in &rows[2..] {
            if let Some(header) = row.strip_prefix("@@ -") {
                let head = header.split(" +").next().unwrap_or("");
                let (number, zero) = match head.split_once(',') {
                    Some((number, count)) => (number.parse::<usize>().unwrap(), count == "0"),
                    None => (head.parse::<usize>().unwrap(), false),
                };
                let start = if zero { number } else { number - 1 };
                out.extend_from_slice(&old[at..start]);
                at = start;
            } else if let Some(line) = row.strip_prefix('+') {
                out.push(line.to_owned());
            } else {
                assert_eq!(
                    old.get(at),
                    Some(&row[1..].to_owned()),
                    "context or removal must match the old lines"
                );
                if let Some(stripped) = row.strip_prefix(' ') {
                    out.push(stripped.to_owned());
                }
                at += 1;
            }
        }
        out.extend_from_slice(&old[at..]);
        out
    }

    /// A tiny deterministic generator, so the randomized validity test always
    /// covers the same cases.
    struct Random(u64);

    impl Random {
        fn below(&mut self, bound: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % bound
        }
    }

    #[test]
    fn autojunk_marks_lines_above_the_len_over_200_cutoff() {
        // At 200 lines the cutoff is 200 / 200 + 1 = 2 occurrences: three
        // copies are popular and two are not. Below 200 lines nothing is
        // popular.
        let mut new = vec!["borderline\n".to_owned(); 2];
        new.extend(vec!["frequent\n".to_owned(); 3]);
        new.extend((0..195).map(|index| format!("filler {index}\n")));
        assert_eq!(new.len(), 200);
        let old: Vec<String> = Vec::new();
        let budgeted = Budgeted::new(&old, &new, MAX_WORK);
        assert!(budgeted.popular.contains("frequent\n"));
        assert!(!budgeted.popular.contains("borderline\n"));
        let short = vec!["same\n".to_owned(); 199];
        assert!(Budgeted::new(&old, &short, MAX_WORK).popular.is_empty());
    }

    #[test]
    fn popular_lines_never_anchor_a_match() {
        // `common` occurs three times among 200 lines of `new`, so it is
        // popular: it cannot anchor a match, while the unique line still can.
        let old = vec!["common\n".to_owned(), "unique\n".to_owned()];
        let mut new = vec!["lead\n".to_owned(), "common\n".to_owned()];
        new.extend((0..194).map(|index| format!("filler {index}\n")));
        new.push("common\n".to_owned());
        new.push("common\n".to_owned());
        new.push("different\n".to_owned());
        new.push("unique\n".to_owned());
        assert_eq!(new.len(), 200);
        let blocks = Budgeted::new(&old, &new, MAX_WORK)
            .matching_blocks()
            .expect("the budget is ample");
        assert!(
            blocks.iter().all(|block| block.old_start > 0),
            "the popular line anchored a match: {blocks:?}"
        );
        assert!(
            blocks
                .iter()
                .any(|block| { block.old_start == 1 && block.new_start == 199 && block.len == 1 }),
            "the unique line must still anchor: {blocks:?}"
        );
    }

    #[test]
    fn cheap_pairing_still_gives_a_valid_diff() {
        // With the budget spent, every edit takes the quick pairing; the diff
        // it produces must still turn `old` into `new`.
        let mut random = Random(1);
        for _ in 0..200 {
            let old: Vec<String> = (0..random.below(30))
                .map(|_| format!("{}\n", random.below(8)))
                .collect();
            let mut new: Vec<String> = old
                .iter()
                .filter(|_| random.below(10) > 0)
                .cloned()
                .collect();
            for line in &mut new {
                if random.below(5) == 0 {
                    *line = format!("{}\n", 8 + random.below(4));
                }
            }
            if old == new {
                continue;
            }
            let rows = unified_diff_within(-1, &old, &new, "a/f", "b/f");
            assert_eq!(apply(&old, &rows), new, "old: {old:?}; new: {new:?}");
        }
    }

    #[test]
    fn edits_within_the_budget_read_as_before() {
        // Two small edits far apart, among repeated lines: the exact pairing
        // stays within its budget and reads as one minimal diff with one hunk
        // per edit.
        let old: Vec<String> = (0..2_500)
            .flat_map(|index| {
                [
                    "{\n".to_owned(),
                    format!("\"id\": {},\n", index % 250),
                    "\"kind\": \"x\"\n".to_owned(),
                    "},\n".to_owned(),
                ]
            })
            .collect();
        let mut new: Vec<String> = old[..5].to_vec();
        new.extend_from_slice(&old[6..old.len() - 2]);
        new.push("\"kind\": \"y\"\n".to_owned());
        new.push(old[old.len() - 1].clone());
        let rows = unified_diff(&old, &new, "a/f", "b/f");
        assert_eq!(apply(&old, &rows), new);
        let hunks = rows.iter().filter(|row| row.starts_with("@@")).count();
        assert_eq!(hunks, 2, "{rows:?}");
        // The pairing the budget pays for is the one an unlimited budget
        // finds.
        assert_eq!(
            grouped_hunks_within(i64::MAX / 2, &old, &new),
            grouped_hunks_within(MAX_WORK, &old, &new)
        );
    }

    #[test]
    fn huge_replace_all_and_delete_keep_an_inspectable_diff() {
        // Pairing every line of this replacement the exact way costs tens of
        // millions of comparisons: the budget refuses it and the quick
        // pairing takes over.
        let old: Vec<String> = (0..10_000)
            .flat_map(|index| [format!("keep {index}\n"), "OLD\n".to_owned()])
            .collect();
        let new: Vec<String> = old.iter().map(|line| line.replace("OLD", "NEW")).collect();
        assert!(
            super::Budgeted::new(&old, &new, MAX_WORK)
                .matching_blocks()
                .is_none()
        );
        let rows = unified_diff(&old, &new, "a/f", "b/f");
        assert_eq!(apply(&old, &rows), new);
        assert_eq!(
            rows.iter().filter(|row| row.starts_with("+NEW")).count(),
            10_000
        );

        let gone: Vec<String> = Vec::new();
        let deleted = unified_diff(&old, &gone, "a/f", "b/f");
        assert_eq!(apply(&old, &deleted), gone);
        assert_eq!(
            deleted[2..]
                .iter()
                .filter(|row| row.starts_with('-'))
                .count(),
            20_000
        );
    }
}
