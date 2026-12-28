//! Read dedup continuation hints and ignore-aware search globs.
//!
//! A repeat of an unchanged `read_file` answers with a stub ("the earlier
//! result is still current") and, from the next repeat, a hard block. When
//! the earlier read was truncated by a line limit or the character budget,
//! neither said so or named the line to continue from, so the model was told
//! it already had a file it had seen one page of.
//!
//! * The dedup tracker records where each truncated read stopped next to its
//!   dedup entry, and the stub and both blocks carry `next_offset` and a note
//!   naming the offset to read the rest from.
//! * Continuations are trimmed to the keys the dedup map still holds, never
//!   evicted on their own: a write leaves a stale entry behind and a re-read
//!   keeps its old position, so independent eviction could drop the hint of
//!   a read that still stubs.
//! * A search glob narrows results and never un-ignores files. A plain
//!   basename glob filters names only after the ignore rules apply, while a
//!   path-scoped, negated, or colon-bearing glob keeps its override form; a
//!   negated one (`!pattern`) leaves out what `pattern` names and every
//!   file below a directory it names.
//! * A file search that found nothing says that a file excluded by
//!   `.gitignore` may still exist, because a bare zero reads as "no such
//!   file".

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

/// Status message of a stub for an unchanged file.
pub const READ_DEDUP_STATUS_MESSAGE: &str = "File unchanged since last read. The content from the earlier read_file result in this conversation is still current - refer to that instead of re-reading.";

/// Warning a file search adds to an empty result.
pub const IGNORED_FILES_WARNING: &str = "No match among the files searched. A file excluded by .gitignore or another ignore rule may still exist.";

/// One read region: the resolved path and the window asked for.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReadKey {
    /// Resolved path of the file.
    pub path: String,
    /// First line requested.
    pub offset: usize,
    /// Line limit requested.
    pub limit: usize,
}

/// Where a truncated read stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Continuation {
    /// Offset that reads the rest of the file.
    pub next_offset: usize,
    /// Lines of the whole file, when known.
    pub total_lines: Option<usize>,
    /// First line the truncated read showed.
    pub first_line: usize,
    /// Last line the truncated read showed.
    pub last_line: usize,
}

impl Continuation {
    /// Where a read of `offset..=end_line` stopped, or `None` when it was
    /// not truncated.
    #[must_use]
    pub const fn for_page(
        offset: usize,
        end_line: usize,
        total_lines: Option<usize>,
        truncated: bool,
    ) -> Option<Self> {
        if truncated {
            Some(Self {
                next_offset: end_line.saturating_add(1),
                total_lines,
                first_line: offset,
                last_line: end_line,
            })
        } else {
            None
        }
    }

    /// Note naming the offset that reads the rest.
    #[must_use]
    pub fn note(&self) -> String {
        let total = self
            .total_lines
            .map_or_else(|| "?".to_owned(), |total| total.to_string());
        format!(
            " That read was truncated after lines {}-{} of {total}: call read_file with offset={} to read the rest.",
            self.first_line, self.last_line, self.next_offset
        )
    }
}

/// The answer to a repeated read of an unchanged region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Repeat {
    /// The earlier result is still current; no content is returned.
    Stub(Option<Continuation>),
    /// The same region was asked for a third time: a hard block.
    Block {
        /// Times this exact region was read, including the first.
        times_read: usize,
        /// Where the truncated earlier read stopped.
        continuation: Option<Continuation>,
    },
}

/// Per-task bookkeeping of reads served, for stubbing repeats.
#[derive(Debug, Clone)]
pub struct ReadDedupTracker {
    cap: usize,
    clock: u64,
    dedup: BTreeMap<ReadKey, u64>,
    continuations: BTreeMap<ReadKey, Continuation>,
    hits: BTreeMap<ReadKey, u64>,
}

impl Default for ReadDedupTracker {
    fn default() -> Self {
        Self::with_capacity(1_000)
    }
}

impl ReadDedupTracker {
    /// Build a tracker that keeps at most `cap` entries per map.
    #[must_use]
    pub const fn with_capacity(cap: usize) -> Self {
        Self {
            cap,
            clock: 0,
            dedup: BTreeMap::new(),
            continuations: BTreeMap::new(),
            hits: BTreeMap::new(),
        }
    }

    /// Record that the content of `key` was served; `continuation` says
    /// where it stopped when it was truncated.
    pub fn record_served(&mut self, key: ReadKey, continuation: Option<Continuation>) {
        self.clock = self.clock.saturating_add(1);
        self.hits.remove(&key);
        if let Some(continuation) = continuation {
            self.continuations.insert(key.clone(), continuation);
        } else {
            self.continuations.remove(&key);
        }
        self.dedup.insert(key, self.clock);
        self.cap();
    }

    /// Answer a repeat of `key`: a stub first, a block from the next one.
    pub fn repeat(&mut self, key: &ReadKey) -> Repeat {
        let hits = {
            let count = self.hits.entry(key.clone()).or_insert(0);
            *count = count.saturating_add(1);
            *count
        };
        self.cap();
        let continuation = self.continuations.get(key).copied();
        if hits >= 2 {
            Repeat::Block {
                times_read: usize::try_from(hits)
                    .unwrap_or(usize::MAX)
                    .saturating_add(1),
                continuation,
            }
        } else {
            Repeat::Stub(continuation)
        }
    }

    /// Evict every dedup entry of `path`, so the next read of it is fresh.
    pub fn invalidate_path(&mut self, path: &str) {
        self.dedup.retain(|key, _| key.path != path);
    }

    /// Advance the dedup generation after context compression: reads may
    /// need to recover results that compaction removed, so the repeat
    /// counts restart while the dedup metadata is preserved.
    pub fn reset_generation(&mut self) {
        self.hits.clear();
    }

    /// The continuation recorded for `key`, if any.
    #[must_use]
    pub fn continuation(&self, key: &ReadKey) -> Option<Continuation> {
        self.continuations.get(key).copied()
    }

    fn evict_oldest(map: &mut BTreeMap<ReadKey, u64>, cap: usize) {
        while map.len() > cap {
            let Some(oldest) = map
                .iter()
                .min_by_key(|(_, stamp)| **stamp)
                .map(|(key, _)| key.clone())
            else {
                return;
            };
            map.remove(&oldest);
        }
    }

    fn cap(&mut self) {
        Self::evict_oldest(&mut self.dedup, self.cap);
        Self::evict_oldest(&mut self.hits, self.cap);
        if self.continuations.len() > self.cap {
            self.continuations
                .retain(|key, _| self.dedup.contains_key(key));
        }
    }
}

/// How a search glob is applied to the walked files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SearchGlob {
    /// A plain basename glob: names are filtered only after the ignore
    /// rules apply, so the walk stays the same as an unfiltered one.
    Basename(String),
    /// A path-scoped, colon-bearing, or negated glob keeps its override
    /// form and is matched against the relative path; a leading `!` makes it
    /// an exclusion instead.
    Override(String),
}

/// Classify a search glob.
///
/// A leading `**/` is dropped from the basename form, since a name filter
/// matches basenames only.
#[must_use]
pub fn search_glob(glob: &str) -> SearchGlob {
    let mut name = glob;
    while let Some(rest) = name.strip_prefix("**/") {
        name = rest;
    }
    if name.is_empty() || name.contains(['/', ':']) || name.starts_with('!') {
        SearchGlob::Override(glob.to_owned())
    } else {
        SearchGlob::Basename(name.to_owned())
    }
}

/// The warning an empty file search adds, given how its glob was applied.
#[must_use]
pub fn empty_file_search_warning(glob: &SearchGlob) -> Option<&'static str> {
    matches!(glob, SearchGlob::Basename(_)).then_some(IGNORED_FILES_WARNING)
}

/// One rule of a `.gitignore` file.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Rule {
    pattern: String,
    negated: bool,
    dir_only: bool,
    anchored: bool,
}

impl Rule {
    fn parse(line: &str) -> Option<Self> {
        let mut rest = line.trim_end();
        if rest.is_empty() || rest.starts_with('#') {
            return None;
        }
        let negated = match rest.strip_prefix('!') {
            Some(after) => {
                rest = after;
                true
            }
            None => match rest.strip_prefix("\\!") {
                Some(after) => {
                    rest = after;
                    false
                }
                None => false,
            },
        };
        if let Some(after) = rest.strip_prefix("\\#") {
            rest = after;
        }
        let dir_only = rest.ends_with('/');
        let rest = rest.trim_end_matches('/');
        let anchored = rest.contains('/');
        let rest = rest.strip_prefix('/').unwrap_or(rest);
        if rest.is_empty() {
            return None;
        }
        Some(Self {
            pattern: rest.to_owned(),
            negated,
            dir_only,
            anchored,
        })
    }

    fn applies(&self, is_dir: bool) -> bool {
        !self.dir_only || is_dir
    }

    fn matches(&self, path: &str) -> bool {
        let pattern = split_segments(&self.pattern);
        let text = split_segments(path);
        if self.anchored {
            return segments_match(&pattern, &text);
        }
        (0..=text.len()).any(|start| segments_match(&pattern, &text[start..]))
    }
}

/// A parsed `.gitignore`: blank lines and comments dropped, the last matching
/// rule deciding.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Gitignore {
    rules: Vec<Rule>,
}

impl Gitignore {
    /// Parse the rules of one `.gitignore` file.
    #[must_use]
    pub fn parse(text: &str) -> Self {
        Self {
            rules: text.lines().filter_map(Rule::parse).collect(),
        }
    }

    /// What the rules decide for `path` (relative to the ignore file's
    /// directory): ignored, re-included, or not mentioned.
    fn verdict(&self, path: &str, is_dir: bool) -> Option<bool> {
        self.rules
            .iter()
            .rev()
            .find_map(|rule| (rule.applies(is_dir) && rule.matches(path)).then_some(!rule.negated))
    }

    /// Whether `path` is excluded. Anything below an ignored directory is
    /// excluded too.
    #[must_use]
    pub fn is_ignored(&self, path: &str, is_dir: bool) -> bool {
        let path = path.trim_start_matches('/');
        if self.verdict(path, is_dir) == Some(true) {
            return true;
        }
        let mut prefix = path;
        while let Some((head, _)) = prefix.rsplit_once('/') {
            prefix = head;
            if self.verdict(prefix, true) == Some(true) {
                return true;
            }
        }
        false
    }
}

fn split_segments(pattern: &str) -> Vec<&str> {
    pattern
        .split('/')
        .filter(|segment| !segment.is_empty())
        .collect()
}

/// Match one pattern segment against one path segment (`*`, `?`, literals).
fn segment_match(pattern: &str, text: &str) -> bool {
    let (pattern, text) = (pattern.as_bytes(), text.as_bytes());
    let (mut next, mut at) = (0, 0);
    let mut backtrack = None;
    while at < text.len() {
        if next < pattern.len() && pattern[next] == b'*' {
            backtrack = Some((next, at));
            next += 1;
        } else if next < pattern.len() && (pattern[next] == b'?' || pattern[next] == text[at]) {
            next += 1;
            at += 1;
        } else if let Some((star, mark)) = backtrack {
            next = star + 1;
            at = mark + 1;
            backtrack = Some((star, mark + 1));
        } else {
            return false;
        }
    }
    pattern[next..].iter().all(|byte| *byte == b'*')
}

/// Match pattern segments against path segments; `**` spans any number of
/// segments.
fn segments_match(pattern: &[&str], text: &[&str]) -> bool {
    let (rows, columns) = (pattern.len(), text.len());
    let mut table = vec![vec![false; columns + 1]; rows + 1];
    table[rows][columns] = true;
    for row in (0..rows).rev() {
        for column in (0..=columns).rev() {
            table[row][column] = if pattern[row] == "**" {
                table[row + 1][column] || (column < columns && table[row][column + 1])
            } else {
                column < columns
                    && segment_match(pattern[row], text[column])
                    && table[row + 1][column + 1]
            };
        }
    }
    table[0][0]
}

/// Whether the pattern after the `!` of a negated glob leaves `path` out:
/// it names the path, or a directory above it.
///
/// Like an ignore rule, a pattern that holds a `/` is anchored at the search
/// root and one without it matches at any level.
fn negated_glob_excludes(pattern: &str, path: &str) -> bool {
    let anchored = pattern.contains('/');
    let pattern = split_segments(pattern);
    if pattern.is_empty() {
        return false;
    }
    let segments = split_segments(path);
    let names = |rest: &[&str]| {
        if anchored {
            segments_match(&pattern, rest)
        } else {
            (0..=rest.len()).any(|start| segments_match(&pattern, &rest[start..]))
        }
    };
    names(&segments) || (1..segments.len()).any(|end| names(&segments[..end]))
}

/// Whether a walked entry is searched: the ignore rules apply first, then
/// the name filter.
#[must_use]
pub fn entry_is_searched(ignores: &Gitignore, path: &str, is_dir: bool, glob: &SearchGlob) -> bool {
    if ignores.is_ignored(path, is_dir) {
        return false;
    }
    let name = path.rsplit('/').next().unwrap_or(path);
    match glob {
        SearchGlob::Basename(name_glob) => is_dir || segment_match(name_glob, name),
        SearchGlob::Override(raw) => match raw.strip_prefix('!') {
            Some(excluded) => !negated_glob_excludes(excluded, path),
            None => {
                split_segments(raw).is_empty()
                    || segments_match(&split_segments(raw), &split_segments(path))
            }
        },
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;

    fn key(path: &str) -> ReadKey {
        ReadKey {
            path: path.to_owned(),
            offset: 1,
            limit: 100,
        }
    }

    #[test]
    fn a_repeat_of_a_truncated_read_names_where_the_rest_starts() {
        let mut tracker = ReadDedupTracker::default();
        let long = key("long.txt");
        let continuation = Continuation::for_page(1, 100, Some(300), true).expect("truncated page");
        assert_eq!(continuation.next_offset, 101);
        tracker.record_served(long.clone(), Some(continuation));
        assert_eq!(tracker.repeat(&long), Repeat::Stub(Some(continuation)));
        assert_eq!(
            tracker.repeat(&long),
            Repeat::Block {
                times_read: 3,
                continuation: Some(continuation),
            }
        );
        assert!(continuation.note().contains("lines 1-100 of 300"));
        assert!(continuation.note().contains("offset=101"));
    }

    #[test]
    fn a_repeat_of_a_complete_read_stays_a_plain_stub() {
        let mut tracker = ReadDedupTracker::default();
        let short = key("short.txt");
        assert_eq!(Continuation::for_page(1, 20, Some(20), false), None);
        tracker.record_served(short.clone(), None);
        assert_eq!(tracker.repeat(&short), Repeat::Stub(None));
        assert!(!READ_DEDUP_STATUS_MESSAGE.contains("offset="));
        assert_eq!(
            tracker.repeat(&short),
            Repeat::Block {
                times_read: 3,
                continuation: None,
            }
        );
        assert!(
            Continuation::for_page(1, 20, None, true)
                .expect("truncated page")
                .note()
                .contains("of ?:")
        );
    }

    #[test]
    fn a_character_budget_read_names_its_own_next_offset() {
        let mut tracker = ReadDedupTracker::default();
        let wide = key("wide.txt");
        tracker.record_served(wide.clone(), Continuation::for_page(1, 17, Some(200), true));
        assert_eq!(
            tracker.continuation(&wide).map(|cont| cont.next_offset),
            Some(18)
        );
    }

    #[test]
    fn a_continuation_survives_cap_eviction_while_its_read_is_still_deduped() {
        let mut tracker = ReadDedupTracker::with_capacity(2);
        let (a, b, c) = (key("a"), key("b"), key("c"));
        let continuation = Continuation::for_page(1, 100, Some(300), true);
        tracker.record_served(a.clone(), continuation);
        tracker.record_served(b.clone(), continuation);
        tracker.invalidate_path("b");
        tracker.reset_generation();
        tracker.record_served(a.clone(), continuation);
        tracker.record_served(c.clone(), continuation);
        assert_eq!(tracker.continuation(&b), None, "b's read no longer stubs");
        assert_eq!(tracker.continuation(&a), continuation);
        assert_eq!(tracker.repeat(&a), Repeat::Stub(continuation));
    }

    #[test]
    fn a_plain_basename_glob_never_un_ignores_files() {
        assert_eq!(search_glob("*.py"), SearchGlob::Basename("*.py".to_owned()));
        assert_eq!(
            search_glob("**/*.py"),
            SearchGlob::Basename("*.py".to_owned())
        );
        assert_eq!(
            search_glob("src/*.py"),
            SearchGlob::Override("src/*.py".to_owned())
        );
        assert_eq!(
            search_glob("!keep.py"),
            SearchGlob::Override("!keep.py".to_owned())
        );
        assert_eq!(
            search_glob("a:b.py"),
            SearchGlob::Override("a:b.py".to_owned())
        );
        let ignores = Gitignore::parse("node_modules/\ngenerated.py\n");
        let glob = SearchGlob::Basename("*.py".to_owned());
        assert!(entry_is_searched(&ignores, "src/app.py", false, &glob));
        assert!(!entry_is_searched(&ignores, "generated.py", false, &glob));
        assert!(!entry_is_searched(
            &ignores,
            "node_modules/pkg/index.py",
            false,
            &glob
        ));
        assert!(entry_is_searched(&ignores, "src", true, &glob));
    }

    #[test]
    fn a_negated_glob_leaves_out_its_matches_and_never_un_ignores() {
        let ignores = Gitignore::parse("generated.py\n");
        let any_level = search_glob("!*.log");
        assert_eq!(any_level, SearchGlob::Override("!*.log".to_owned()));
        assert!(entry_is_searched(&ignores, "src/app.py", false, &any_level));
        assert!(!entry_is_searched(&ignores, "debug.log", false, &any_level));
        assert!(!entry_is_searched(
            &ignores,
            "src/debug.log",
            false,
            &any_level
        ));
        assert!(!entry_is_searched(
            &ignores,
            "generated.py",
            false,
            &any_level
        ));

        // A directory that is named takes its subtree with it.
        let tree = search_glob("!build");
        assert!(!entry_is_searched(&ignores, "build", true, &tree));
        assert!(!entry_is_searched(&ignores, "build/x.txt", false, &tree));
        assert!(!entry_is_searched(
            &ignores,
            "sub/build/x.txt",
            false,
            &tree
        ));
        assert!(entry_is_searched(
            &ignores,
            "src/build_tag/x.txt",
            false,
            &tree
        ));

        // A pattern with a slash is anchored at the search root.
        let anchored = search_glob("!build/*.log");
        assert!(!entry_is_searched(
            &ignores,
            "build/x.log",
            false,
            &anchored
        ));
        assert!(entry_is_searched(
            &ignores,
            "sub/build/x.log",
            false,
            &anchored
        ));
        assert!(entry_is_searched(
            &ignores,
            "build/sub/x.log",
            false,
            &anchored
        ));
    }

    #[test]
    fn an_empty_file_search_says_ignore_rules_apply() {
        assert_eq!(
            empty_file_search_warning(&SearchGlob::Basename("*.py".to_owned())),
            Some(IGNORED_FILES_WARNING)
        );
        assert_eq!(
            empty_file_search_warning(&SearchGlob::Override("src/*.py".to_owned())),
            None
        );
        assert!(IGNORED_FILES_WARNING.contains(".gitignore"));
    }

    #[test]
    fn gitignore_rules_match_at_any_level_unless_anchored() {
        let ignores = Gitignore::parse("# comment\n\n/logs\n*.log\n!keep.log\nbuild/\n");
        assert!(ignores.is_ignored("logs", false));
        assert!(!ignores.is_ignored("src/logs", false));
        assert!(ignores.is_ignored("src/deep/a.log", false));
        assert!(!ignores.is_ignored("keep.log", false));
        assert!(ignores.is_ignored("build", true));
        assert!(!ignores.is_ignored("build", false));
        assert!(ignores.is_ignored("build/out.txt", false));
        assert!(Gitignore::default().rules.is_empty());
    }
}
