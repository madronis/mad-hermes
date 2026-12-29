//! Wave 17B gateway ports: clipboard typing, grapheme-safe splits, MCP cursor
//! bounds, progress log lines, and the prebuilt-binary installer plan.
//!
//! Five upstream fixes travel together as pure functions over plain data:
//!
//! * a copied PEM certificate or key pastes as text on Wayland: without `--type`,
//!   `wl-copy` guesses the MIME type from the content and offers a PEM block only
//!   as `application/x-pem-file`, so other apps have nothing to paste; the probe
//!   and every copy therefore pass `text/plain` explicitly;
//! * hard message splits never cut a grapheme cluster in half: [`grapheme_safe_cut`]
//!   backs a raw code-point budget up over combining marks, ZWJ sequences, variation
//!   selectors, skin-tone modifiers, tag characters, flag pairs, and CRLF, so a ZWJ
//!   family emoji does not become three separate people and an accented `e` does not
//!   ship as a letter in one message with a floating accent in the next. Backing up
//!   only ever shrinks the head, so UTF-16 budgets stay honoured;
//! * an MCP server that repeats a pagination cursor stops the list walk immediately:
//!   a cursor already followed can only replay pages we hold, so the walk stops at
//!   the first repeat instead of costing the full page cap of list RPCs, with their
//!   duplicate items, on every connect and list-changed refresh;
//! * `tool_progress` log lines JSON-encode the preview, so an embedded `"` (a nested
//!   shell command, a Windows path) cannot break the log's column structure, and a
//!   tool with no preview gets no dangling `:`;
//! * the himalaya skill installs the prebuilt binary by downloading the installer to
//!   a file and running it only when the fail-fast download succeeded: nothing is
//!   piped into a shell, and a failed download never executes a stale script left by
//!   an earlier attempt.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fmt;

/// A clipboard payload held for copying.
///
/// PEM certificates and private keys are secrets; the `Debug` implementation never
/// prints the payload text.
#[derive(Clone, PartialEq, Eq)]
pub struct ClipboardPayload(String);

impl ClipboardPayload {
    /// Wraps `text` as a payload about to be copied.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self(text.into())
    }

    /// The payload text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// True when the payload opens like a PEM certificate or key block, the content
    /// `wl-copy` mislabels as `application/x-pem-file` when no `--type` is passed.
    #[must_use]
    pub fn is_pem(&self) -> bool {
        is_pem_text(&self.0)
    }
}

impl fmt::Debug for ClipboardPayload {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("ClipboardPayload(REDACTED)")
    }
}

/// Linux clipboard copy tools the TUI probes for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinuxCopyTool {
    /// Wayland's `wl-copy`.
    WlCopy,
    /// X11's `xclip`.
    Xclip,
    /// X11's `xsel`.
    Xsel,
}

/// Per-tool copy arguments: every tool reads the payload on stdin, and `xclip`/`xsel`
/// need their clipboard flags.
///
/// Without `--type`, `wl-copy` guesses a MIME type from the content and offers a copied
/// PEM certificate or key only as `application/x-pem-file`, which other apps cannot
/// paste as text; the arguments therefore always type the copy as plain text.
#[must_use]
pub fn linux_copy_args(tool: LinuxCopyTool) -> &'static [&'static str] {
    match tool {
        LinuxCopyTool::WlCopy => &["--type", "text/plain"],
        LinuxCopyTool::Xclip => &["-selection", "clipboard"],
        LinuxCopyTool::Xsel => &["--clipboard", "--input"],
    }
}

/// Arguments for the probe that precedes the first copy.
///
/// The probe is the same typed invocation as the copy itself: probing `wl-copy`
/// without `--type` would offer a PEM payload only as `application/x-pem-file` too.
#[must_use]
pub fn wl_copy_probe_args() -> &'static [&'static str] {
    linux_copy_args(LinuxCopyTool::WlCopy)
}

/// True when `text` opens like a PEM block: the first non-empty line is a
/// `-----BEGIN ...-----` banner.
#[must_use]
pub fn is_pem_text(text: &str) -> bool {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .is_some_and(|line| line.starts_with("-----BEGIN ") && line.ends_with("-----"))
}

/// How text length is measured against a platform limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LengthFn {
    /// Unicode scalar values, the default.
    Chars,
    /// UTF-16 code units, the budget Telegram and other UTF-16 platforms enforce.
    Utf16,
}

impl LengthFn {
    /// Width of one character in this unit.
    #[must_use]
    pub fn char_units(self, ch: char) -> usize {
        match self {
            Self::Chars => 1,
            Self::Utf16 => ch.len_utf16(),
        }
    }

    /// Length of `text` in this unit.
    #[must_use]
    pub fn measure(self, text: &str) -> usize {
        match self {
            Self::Chars => text.chars().count(),
            Self::Utf16 => text.chars().map(char::len_utf16).sum(),
        }
    }
}

/// Byte length of the longest `text` prefix whose [`LengthFn`] width fits in `budget`.
#[must_use]
pub fn cp_budget(text: &str, budget: usize, len_fn: LengthFn) -> usize {
    let mut used = 0;
    let mut cut = 0;
    for (index, ch) in text.char_indices() {
        let units = len_fn.char_units(ch);
        if used + units > budget {
            break;
        }
        used += units;
        cut = index + ch.len_utf8();
    }
    cut
}

/// Byte offset of the character boundary immediately before `index` (`index > 0`).
fn previous_char_boundary(text: &str, index: usize) -> usize {
    let mut candidate = index.saturating_sub(1);
    while candidate > 0 && !text.is_char_boundary(candidate) {
        candidate -= 1;
    }
    candidate
}

/// Zero-width joiner that fuses emoji sequences into one grapheme cluster.
const ZWJ: char = '\u{200D}';

/// Characters that never start a grapheme cluster: ZWJ, variation selectors, emoji
/// skin-tone modifiers, tag characters (flag sequences), and ideographic variation
/// selectors.
fn is_cluster_extender(ch: char) -> bool {
    matches!(
        ch,
        ZWJ
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{1F3FB}'..='\u{1F3FF}'
            | '\u{E0020}'..='\u{E007F}'
            | '\u{E0100}'..='\u{E01EF}'
    )
}

/// Regional indicators `A` through `Z`, the halves of flag emoji.
fn is_regional_indicator(ch: char) -> bool {
    matches!(ch, '\u{1F1E6}'..='\u{1F1FF}')
}

/// Combining marks (`Mn`, `Mc`, `Me`) covered by this pure-Rust helper.
///
/// Upstream uses Python `unicodedata` categories; the standard library ships no
/// Unicode database, so this helper instead covers the listed combining-mark ranges:
/// Latin, Greek, Cyrillic, Hebrew, Arabic, Indic and Southeast Asian scripts,
/// Tibetan, and the symbol and half-mark extensions.
fn is_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0300}'..='\u{036F}'
            | '\u{0483}'..='\u{0489}'
            | '\u{0591}'..='\u{05BD}'
            | '\u{05BF}'
            | '\u{05C1}'..='\u{05C2}'
            | '\u{05C4}'..='\u{05C5}'
            | '\u{05C7}'
            | '\u{0610}'..='\u{061A}'
            | '\u{064B}'..='\u{065F}'
            | '\u{0670}'
            | '\u{06D6}'..='\u{06DC}'
            | '\u{06DF}'..='\u{06E4}'
            | '\u{06E7}'..='\u{06E8}'
            | '\u{06EA}'..='\u{06ED}'
            | '\u{0711}'
            | '\u{0730}'..='\u{074A}'
            | '\u{07A6}'..='\u{07B0}'
            | '\u{07EB}'..='\u{07F3}'
            | '\u{0816}'..='\u{0819}'
            | '\u{081B}'..='\u{0823}'
            | '\u{0825}'..='\u{0827}'
            | '\u{0829}'..='\u{082D}'
            | '\u{0900}'..='\u{0902}'
            | '\u{093A}'
            | '\u{093C}'
            | '\u{093E}'..='\u{0948}'
            | '\u{094D}'
            | '\u{0949}'..='\u{094C}'
            | '\u{0951}'..='\u{0957}'
            | '\u{0962}'..='\u{0963}'
            | '\u{0E31}'
            | '\u{0E34}'..='\u{0E3A}'
            | '\u{0E47}'..='\u{0E4E}'
            | '\u{0EB1}'
            | '\u{0EB4}'..='\u{0EBC}'
            | '\u{0EC8}'..='\u{0ECD}'
            | '\u{0F18}'..='\u{0F19}'
            | '\u{0F35}'
            | '\u{0F37}'
            | '\u{0F39}'
            | '\u{0F71}'..='\u{0F84}'
            | '\u{0F86}'..='\u{0F87}'
            | '\u{0F8D}'..='\u{0F97}'
            | '\u{0F99}'..='\u{0FBC}'
            | '\u{0FC6}'
            | '\u{102D}'..='\u{103E}'
            | '\u{1058}'..='\u{1059}'
            | '\u{105E}'..='\u{1060}'
            | '\u{1071}'..='\u{1074}'
            | '\u{1082}'..='\u{1086}'
            | '\u{108D}'
            | '\u{109D}'
            | '\u{17B4}'..='\u{17D3}'
            | '\u{17DD}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20F0}'
            | '\u{FE20}'..='\u{FE2F}'
    )
}

/// True when the characters on both sides of the byte offset `cut` belong to one
/// user-perceived character.
///
/// Covers what actually shows up in chat text: combining marks (an accented `e` stored
/// as `e` plus U+0301), ZWJ emoji sequences (families, professions), skin-tone
/// modifiers, variation selectors, flag pairs (two regional indicators), and CRLF.
fn inside_grapheme(text: &str, cut: usize) -> bool {
    let Some(prev) = text[..cut].chars().next_back() else {
        return false;
    };
    let Some(cur) = text[cut..].chars().next() else {
        return false;
    };
    if is_cluster_extender(cur) || prev == ZWJ || is_combining_mark(cur) {
        return true;
    }
    if prev == '\r' && cur == '\n' {
        return true;
    }
    if is_regional_indicator(prev) && is_regional_indicator(cur) {
        let run = text[..cut]
            .chars()
            .rev()
            .take_while(|ch| is_regional_indicator(*ch))
            .count();
        // An odd run before the cut means `prev` is the first half of a flag.
        return run % 2 == 1;
    }
    false
}

/// Largest byte offset `<= cut` that does not land inside a grapheme cluster.
///
/// Hard splits at a plain code-point budget tore a ZWJ family emoji into three people
/// and an accented `e` into a letter plus a floating accent across two messages. The
/// cut is only ever backed up, so the head shrinks and a UTF-16 or byte budget stays
/// honoured. A window that is one whole cluster cannot be split at all; the budget cut
/// is returned so the caller still makes progress. Cuts that are zero, past the end,
/// or not on a character boundary are returned unchanged.
#[must_use]
pub fn grapheme_safe_cut(text: &str, cut: usize) -> usize {
    if cut == 0 || cut >= text.len() || !text.is_char_boundary(cut) {
        return cut;
    }
    let mut safe = cut;
    while safe > 0 && inside_grapheme(text, safe) {
        safe = previous_char_boundary(text, safe);
    }
    if safe == 0 { cut } else { safe }
}

/// Byte offset just after the last sentence terminator followed by a newline in
/// `window`.
fn last_sentence_end_newline(window: &str) -> Option<usize> {
    let mut cut = None;
    let mut previous: Option<(usize, char)> = None;
    for (index, ch) in window.char_indices() {
        if let Some((prev_index, prev_ch)) = previous
            && ch == '\n'
            && is_sentence_terminator(prev_ch)
        {
            cut = Some(prev_index + prev_ch.len_utf8() + 1);
        }
        previous = Some((index, ch));
    }
    cut
}

/// Sentence terminators that end a chunk when a newline follows.
fn is_sentence_terminator(ch: char) -> bool {
    matches!(ch, '。' | '！' | '？' | '.' | '!' | '?')
}

/// Split `text` at the last paragraph boundary inside the [`LengthFn`] budget,
/// returning `(head, tail)` whose concatenation is `text`.
///
/// Preference order: a blank line, then a sentence end with its newline, then any
/// newline, then a [`grapheme_safe_cut`] at the window end when the window holds no
/// separator at all.
#[must_use]
pub fn split_at_paragraph_boundary(text: &str, max_chars: usize, len_fn: LengthFn) -> (&str, &str) {
    let budget = cp_budget(text, max_chars, len_fn);
    let window = &text[..budget];
    if let Some(pos) = window.rfind("\n\n")
        && pos > 0
    {
        let cut = pos + 2;
        return (&text[..cut], &text[cut..]);
    }
    if let Some(cut) = last_sentence_end_newline(window) {
        return (&text[..cut], &text[cut..]);
    }
    if let Some(pos) = window.rfind('\n')
        && pos > 0
    {
        let cut = pos + 1;
        return (&text[..cut], &text[cut..]);
    }
    let cut = grapheme_safe_cut(text, budget);
    (&text[..cut], &text[cut..])
}

/// Split `text` into chunks each within `limit` [`LengthFn`] units, preferring a
/// newline in the back half of the window and otherwise cutting at the grapheme-safe
/// budget.
///
/// A newline chosen as the split point is consumed, so concatenating the chunks can be
/// shorter than the text by those separators. When a single character already exceeds
/// the whole limit no boundary exists inside the window; one character is emitted per
/// chunk so the loop always makes progress.
#[must_use]
pub fn chunk_newline_preferred(text: &str, limit: usize, len_fn: LengthFn) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut remaining = text;
    while !remaining.is_empty() {
        let budget = cp_budget(remaining, limit, len_fn);
        let newline_at = remaining[..budget].rfind('\n');
        let mut split_at = match newline_at {
            Some(pos)
                if remaining[..pos].chars().count() >= remaining[..budget].chars().count() / 2 =>
            {
                pos
            }
            _ => grapheme_safe_cut(remaining, budget),
        };
        if split_at == 0 && !remaining.starts_with('\n') {
            split_at = remaining.chars().next().map_or(0, char::len_utf8);
        }
        chunks.push(remaining[..split_at].to_owned());
        remaining = remaining[split_at..].trim_start_matches('\n');
    }
    if !remaining.is_empty() {
        chunks.push(remaining.to_owned());
    }
    chunks
}

/// Split a fence-free message into chunks each within `limit` [`LengthFn`] units.
///
/// With `prefer_paragraphs` set, [`split_at_paragraph_boundary`] drives the loop and
/// every byte is kept, so concatenating the chunks restores the text exactly;
/// otherwise [`chunk_newline_preferred`] runs, consuming the newlines it splits on.
/// Either way a hard cut never lands inside a grapheme cluster unless a single cluster
/// alone overflows the limit.
#[must_use]
pub fn split_text(
    text: &str,
    limit: usize,
    len_fn: LengthFn,
    prefer_paragraphs: bool,
) -> Vec<String> {
    if !prefer_paragraphs {
        return chunk_newline_preferred(text, limit, len_fn);
    }
    let mut chunks = Vec::new();
    let mut remaining = text;
    while len_fn.measure(remaining) > limit {
        let (head, tail) = split_at_paragraph_boundary(remaining, limit, len_fn);
        if head.is_empty() {
            // A single character already exceeds the limit; emit one to keep moving.
            let take = remaining.chars().next().map_or(0, char::len_utf8);
            chunks.push(remaining[..take].to_owned());
            remaining = &remaining[take..];
        } else {
            chunks.push(head.to_owned());
            remaining = tail;
        }
    }
    if !remaining.is_empty() {
        chunks.push(remaining.to_owned());
    }
    chunks
}

/// Page cap for one MCP list walk.
pub const MCP_LIST_MAX_PAGES: usize = 50;

/// Cursor characters kept in the repeated-cursor warning.
const LOG_CURSOR_CHARS: usize = 64;

/// One page of an MCP server list reply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpListPage {
    /// Items on this page (tools, resources, or prompts).
    pub items: Vec<String>,
    /// Cursor the server offers for the next page, if any.
    pub next_cursor: Option<String>,
}

/// Why a paginated MCP list walk stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ListStopReason {
    /// The server stopped offering a cursor.
    Exhausted,
    /// The server replayed a cursor it had already sent; replayed pages can add
    /// nothing new, so no further RPC was made.
    RepeatedCursor {
        /// The cursor the server sent again.
        cursor: String,
    },
    /// The page cap was reached while the server still offered a next cursor.
    PageCap,
}

/// Everything one MCP list walk collected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaginatedList {
    /// Items collected before the walk stopped, in page order.
    pub items: Vec<String>,
    /// How many list RPCs the walk made.
    pub pages_fetched: usize,
    /// Why the walk stopped.
    pub stop: ListStopReason,
}

/// Walk an MCP list endpoint page by page, never following a cursor twice.
///
/// A server that echoes (or cycles back to) a cursor it already sent can only replay
/// pages we hold, so the walk stops at the first repeat instead of costing the full
/// page cap of RPCs on every connect. The page cap still bounds servers that keep
/// offering fresh cursors, and an absent or empty cursor ends the walk normally.
pub fn paginate_full_list<F>(
    mut list_method: F,
    items_attr: &str,
    server_name: &str,
) -> PaginatedList
where
    F: FnMut(Option<&str>) -> McpListPage,
{
    let mut items = Vec::new();
    let mut cursor: Option<String> = None;
    let mut seen_cursors = BTreeSet::new();
    let mut pages_fetched = 0;
    for _ in 0..MCP_LIST_MAX_PAGES {
        let page = list_method(cursor.as_deref());
        pages_fetched += 1;
        items.extend(page.items);
        let Some(next) = page.next_cursor.filter(|value| !value.is_empty()) else {
            return PaginatedList {
                items,
                pages_fetched,
                stop: ListStopReason::Exhausted,
            };
        };
        if seen_cursors.contains(&next) {
            tracing::warn!(
                server = server_name,
                attribute = items_attr,
                cursor = %truncate_cursor_log_preview(&next),
                items = items.len(),
                "MCP list pagination repeated a cursor; stopping"
            );
            return PaginatedList {
                items,
                pages_fetched,
                stop: ListStopReason::RepeatedCursor { cursor: next },
            };
        }
        seen_cursors.insert(next.clone());
        cursor = Some(next);
    }
    tracing::warn!(
        server = server_name,
        attribute = items_attr,
        pages = MCP_LIST_MAX_PAGES,
        items = items.len(),
        "MCP list pagination exceeded the page cap; truncating"
    );
    PaginatedList {
        items,
        pages_fetched,
        stop: ListStopReason::PageCap,
    }
}

/// Cursor text as it appears in warnings, capped like the upstream log line.
fn truncate_cursor_log_preview(cursor: &str) -> String {
    cursor.chars().take(LOG_CURSOR_CHARS).collect()
}

/// One `tool_progress: log` line: `<ts>  <tool>: "<preview>"`.
///
/// The preview is JSON-encoded so an embedded `"` (a nested shell command, a Windows
/// path) cannot break the log's column structure, and a tool with no preview gets no
/// dangling `:`.
#[must_use]
pub fn tool_log_line(timestamp: &str, tool_name: &str, preview: Option<&str>) -> String {
    let line = format!("{timestamp}  {tool_name}");
    let Some(preview) = preview.filter(|value| !value.is_empty()) else {
        return line;
    };
    // Serializing a string cannot fail; the fallback keeps the non-panicking contract.
    let encoded = serde_json::to_string(preview).unwrap_or_else(|_| format!("{preview:?}"));
    format!("{line}: {encoded}")
}

/// Where the himalaya installer script is cached between download and run.
pub const HIMALAYA_INSTALLER_CACHE_PATH: &str = "~/.local/share/himalaya/install.sh";

/// The himalaya install script as the skill page ships it.
///
/// The prebuilt binary is the default: the installer is downloaded to a file under
/// `~/.local/share` and run only when the fail-fast download succeeded, never piped
/// into a shell. Homebrew and cargo follow as the alternatives.
pub const HIMALAYA_INSTALL_SCRIPT: &str = concat!(
    "# Pre-built binary into ~/.local/bin (Linux/macOS, recommended).\n",
    "# Download the installer to a file, then run it; don't pipe remote content into a shell.\n",
    "curl -fsSL --create-dirs -o ~/.local/share/himalaya/install.sh ",
    "https://raw.githubusercontent.com/pimalaya/himalaya/master/install.sh &&\n",
    "PREFIX=~/.local sh ~/.local/share/himalaya/install.sh\n",
    "\n",
    "# macOS via Homebrew\n",
    "brew install himalaya\n",
    "\n",
    "# Any platform with Rust (compiles from source, takes minutes)\n",
    "cargo install himalaya --locked\n",
);

/// True when the snippet pipes a downloader's remote output straight into a shell
/// interpreter, the `curl ... | sh` shape heuristic antivirus engines and the skills
/// approval gate flag.
///
/// A downloader stays pending across line continuations (`\`, `&&`, a trailing `|`),
/// so a pipe on a continuation line is caught too; environment assignments before the
/// interpreter (`| PREFIX=~/.local sh`) do not hide it.
#[must_use]
pub fn pipes_remote_content_into_shell(script: &str) -> bool {
    let mut downloader_pending = false;
    for line in script.lines() {
        let trimmed_end = line.trim_end();
        let continues = trimmed_end.ends_with('\\')
            || trimmed_end.ends_with("&&")
            || trimmed_end.ends_with('|');
        let lower = line.to_ascii_lowercase();
        let downloads_here = is_download_command(&lower);
        if (downloader_pending || downloads_here) && any_pipe_feeds_shell(&lower) {
            return true;
        }
        downloader_pending = if downloads_here {
            continues
        } else {
            continues && downloader_pending
        };
    }
    false
}

/// True when every download command fails on HTTP errors (`curl -f`) instead of
/// saving the error page as the installer script.
#[must_use]
pub fn download_fails_on_http_error(script: &str) -> bool {
    let mut saw_download = false;
    for line in script.lines() {
        let lower = line.to_ascii_lowercase();
        if is_download_command(&lower) {
            saw_download = true;
            if !curl_flags_fail_fast(&lower) {
                return false;
            }
        }
    }
    saw_download
}

/// True when the run step is chained to the download with `&&`, so a failed download
/// stops before running whatever installer script an earlier attempt left behind.
#[must_use]
pub fn run_is_chained_after_download(script: &str) -> bool {
    let mut pending_run = false;
    for line in script.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if pending_run {
            return run_uses_cached_script(trimmed);
        }
        if is_download_command(&trimmed.to_ascii_lowercase()) {
            if trimmed.ends_with("&&") {
                pending_run = true;
            } else {
                return false;
            }
        }
    }
    false
}

/// True when the script satisfies every installer-safety invariant of the wave: no
/// remote content piped into a shell, fail-fast downloads, and the run chained to the
/// download so a stale script never executes.
#[must_use]
pub fn installer_script_is_safe(script: &str) -> bool {
    !pipes_remote_content_into_shell(script)
        && download_fails_on_http_error(script)
        && run_is_chained_after_download(script)
}

/// What the installer flow does after the download attempt finishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallerRunDecision {
    /// The download succeeded; run the freshly downloaded script.
    RunDownloadedScript,
    /// The download failed; never run whatever script a previous attempt left behind.
    RefuseStaleScript,
}

/// Decide what follows the download attempt: `curl -f ... &&` short-circuits, so a
/// failed download refuses the stale script instead of executing it.
#[must_use]
pub fn decide_run_after_download(download_succeeded: bool) -> InstallerRunDecision {
    if download_succeeded {
        InstallerRunDecision::RunDownloadedScript
    } else {
        InstallerRunDecision::RefuseStaleScript
    }
}

/// True when the line starts with a downloader command.
fn is_download_command(lowercased_line: &str) -> bool {
    lowercased_line
        .split_whitespace()
        .next()
        .is_some_and(|word| {
            word == "curl" || word == "wget" || word.ends_with("/curl") || word.ends_with("/wget")
        })
}

/// True when any pipe in the line feeds a shell interpreter.
fn any_pipe_feeds_shell(line: &str) -> bool {
    line.split('|').skip(1).any(pipe_feeds_shell)
}

/// True when the text after a pipe runs a shell interpreter, skipping `sudo` and
/// leading environment assignments such as `PREFIX=~/.local`.
fn pipe_feeds_shell(after_pipe: &str) -> bool {
    for token in after_pipe.split_whitespace() {
        if token == "sudo" || is_env_assignment(token) {
            continue;
        }
        return is_shell_word(token);
    }
    false
}

/// True when the token is a `NAME=value` environment assignment.
fn is_env_assignment(token: &str) -> bool {
    token.split_once('=').is_some_and(|(name, _)| {
        name.chars()
            .next()
            .is_some_and(|ch| ch.is_ascii_alphabetic() || ch == '_')
            && name
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
    })
}

/// True when the token names a shell interpreter, with or without a path prefix.
fn is_shell_word(token: &str) -> bool {
    matches!(token, "sh" | "bash" | "zsh" | "dash")
        || token.ends_with("/sh")
        || token.ends_with("/bash")
        || token.ends_with("/zsh")
        || token.ends_with("/dash")
}

/// True when a short-flag cluster carries `-f` or a long flag requests HTTP failure.
fn curl_flags_fail_fast(lowercased_line: &str) -> bool {
    lowercased_line.split_whitespace().any(|token| {
        token == "--fail"
            || token == "--fail-with-body"
            || token
                .strip_prefix('-')
                .filter(|flags| !flags.starts_with('-'))
                .is_some_and(|flags| flags.contains('f'))
    })
}

/// True when the line runs the cached installer script with a shell interpreter.
fn run_uses_cached_script(line: &str) -> bool {
    line.contains(HIMALAYA_INSTALLER_CACHE_PATH) && line.split_whitespace().any(is_shell_word)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    /// 👨‍👩‍👧‍👦: four people joined by ZWJs into one grapheme cluster.
    const FAMILY_EMOJI: &str = "👨\u{200D}👩\u{200D}👧\u{200D}👦";
    /// 🇺🇸: two regional indicators forming one flag.
    const FLAG: &str = "🇺🇸";
    /// 👍🏽: an emoji followed by a skin-tone modifier.
    const THUMBS_UP_SKIN_TONE: &str = "👍🏽";
    const TS: &str = "2026-10-25 01:17:15";

    fn char_boundaries(text: &str) -> Vec<usize> {
        text.char_indices()
            .map(|(index, _)| index)
            .chain([text.len()])
            .collect()
    }

    #[test]
    fn pem_certificate_and_key_copy_as_plain_text() {
        let certificate =
            ClipboardPayload::new("-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\n");
        let key = ClipboardPayload::new(concat!(
            "-----BEGIN ",
            "PRIVATE KEY-----\nAA==\n-----END ",
            "PRIVATE KEY-----"
        ));
        assert!(certificate.is_pem());
        assert!(key.is_pem());
        // The copy and the probe that precedes it are both typed as plain text.
        assert_eq!(
            linux_copy_args(LinuxCopyTool::WlCopy),
            ["--type", "text/plain"]
        );
        assert_eq!(wl_copy_probe_args(), linux_copy_args(LinuxCopyTool::WlCopy));
    }

    #[test]
    fn clipboard_payload_debug_is_redacted() {
        let payload = ClipboardPayload::new("-----BEGIN CERTIFICATE-----\nMIIB");
        let rendered = format!("{payload:?}");
        assert!(rendered.contains("REDACTED"));
        assert!(!rendered.contains("CERTIFICATE"));
        assert_eq!(payload.as_str(), "-----BEGIN CERTIFICATE-----\nMIIB");
    }

    #[test]
    fn pem_detection_rejects_plain_text() {
        assert!(is_pem_text(concat!(
            "  -----BEGIN ",
            "OPENSSH PRIVATE KEY-----  "
        )));
        assert!(!is_pem_text("just a note"));
        assert!(!is_pem_text(""));
        assert!(!is_pem_text("-----BEGINNING of a note"));
    }

    #[test]
    fn other_linux_copy_tools_keep_their_clipboard_flags() {
        assert_eq!(
            linux_copy_args(LinuxCopyTool::Xclip),
            ["-selection", "clipboard"]
        );
        assert_eq!(
            linux_copy_args(LinuxCopyTool::Xsel),
            ["--clipboard", "--input"]
        );
    }

    #[test]
    fn hard_split_keeps_grapheme_clusters_whole() {
        let clusters = [FAMILY_EMOJI, "e\u{0301}", FLAG, THUMBS_UP_SKIN_TONE];
        for cluster in clusters {
            let padding = "a".repeat(10);
            for prefer_paragraphs in [true, false] {
                for len_fn in [LengthFn::Chars, LengthFn::Utf16] {
                    let text = format!("{padding}{cluster}{cluster}Z");
                    let low = 8.max(len_fn.measure(cluster));
                    for limit in low..(10 + len_fn.measure(cluster)) {
                        let chunks = split_text(&text, limit, len_fn, prefer_paragraphs);
                        assert_eq!(chunks.concat(), text, "round trip at limit {limit}");
                        for chunk in &chunks {
                            assert!(
                                len_fn.measure(chunk) <= limit,
                                "chunk over budget at limit {limit}: {chunk:?}"
                            );
                        }
                        let whole: usize = chunks
                            .iter()
                            .map(|chunk| chunk.matches(cluster).count())
                            .sum();
                        assert_eq!(whole, 2, "clusters intact at limit {limit}: {chunks:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn hard_split_still_progresses_when_window_is_one_cluster() {
        let text = FAMILY_EMOJI.repeat(3);
        for prefer_paragraphs in [true, false] {
            let chunks = split_text(&text, 3, LengthFn::Chars, prefer_paragraphs);
            assert_eq!(chunks.concat(), text);
            assert!(chunks.len() > 1, "expected progress: {chunks:?}");
        }
    }

    #[test]
    fn grapheme_safe_cut_backs_up_over_joiners_and_marks() {
        // A prefix that is one whole cluster cannot be split; the budget cut is kept
        // so the caller still makes progress.
        for cut in char_boundaries(FAMILY_EMOJI) {
            assert_eq!(grapheme_safe_cut(FAMILY_EMOJI, cut), cut, "cut {cut}");
        }
        // With text before the cluster, every interior cut backs up to its start.
        let padded = format!("aa{FAMILY_EMOJI}");
        for cut in char_boundaries(&padded) {
            let expected = if cut <= 2 || cut >= padded.len() {
                cut
            } else {
                2
            };
            assert_eq!(grapheme_safe_cut(&padded, cut), expected, "cut {cut}");
        }
        // Accent: the cut between the letter and its mark backs up onto the letter.
        assert_eq!(grapheme_safe_cut("cafe\u{0301}", 4), 3);
        // Skin tone: with text before, the cut backs up off the modifier.
        let toned = format!("a{THUMBS_UP_SKIN_TONE}");
        assert_eq!(grapheme_safe_cut(&toned, 5), 1);
        // Flag parity: between two flags the cut stands; inside one flag it cannot.
        let flags = FLAG.repeat(2);
        assert_eq!(grapheme_safe_cut(&flags, 8), 8);
        assert_eq!(grapheme_safe_cut(&flags, 12), 8);
        assert_eq!(grapheme_safe_cut(&flags, 4), 4);
        // CRLF: the pair stays whole.
        assert_eq!(grapheme_safe_cut("ab\r\ncd", 3), 2);
        assert_eq!(grapheme_safe_cut("ab\r\ncd", 4), 4);
    }

    #[test]
    fn grapheme_safe_cut_respects_bounds() {
        assert_eq!(grapheme_safe_cut("abc", 0), 0);
        assert_eq!(grapheme_safe_cut("abc", 3), 3);
        assert_eq!(grapheme_safe_cut("abc", 9), 9);
        // A cut that is not on a character boundary is returned unchanged.
        assert_eq!(grapheme_safe_cut("héllo", 2), 2);
    }

    #[test]
    fn code_point_budget_respects_the_unit() {
        assert_eq!(cp_budget("héllo", 3, LengthFn::Chars), "hél".len());
        assert_eq!(cp_budget("👍👍", 3, LengthFn::Utf16), "👍".len());
        assert_eq!(cp_budget("abc", 10, LengthFn::Chars), 3);
        assert_eq!(LengthFn::Utf16.measure("a👍"), 3);
        assert_eq!(LengthFn::Chars.measure("a👍"), 2);
    }

    #[test]
    fn paragraph_boundary_prefers_blank_line_then_sentence_then_newline() {
        assert_eq!(
            split_at_paragraph_boundary("ab\n\ncd", 10, LengthFn::Chars),
            ("ab\n\n", "cd")
        );
        assert_eq!(
            split_at_paragraph_boundary("ab.\ncd", 10, LengthFn::Chars),
            ("ab.\n", "cd")
        );
        assert_eq!(
            split_at_paragraph_boundary("ab\ncd", 10, LengthFn::Chars),
            ("ab\n", "cd")
        );
        // No separator inside the window: the hard cut backs up over the accent.
        assert_eq!(
            split_at_paragraph_boundary("aaaae\u{0301}", 5, LengthFn::Chars),
            ("aaaa", "e\u{0301}")
        );
    }

    #[test]
    fn newline_in_the_back_half_of_the_window_is_preferred() {
        assert_eq!(
            chunk_newline_preferred("abcdefg\nhij", 10, LengthFn::Chars),
            ["abcdefg", "hij"]
        );
        // A newline only in the front half loses to the budget cut.
        assert_eq!(
            chunk_newline_preferred("ab\ncdefghij", 10, LengthFn::Chars),
            ["ab\ncdefghi", "j"]
        );
    }

    #[test]
    fn split_at_a_newline_consumes_the_separator() {
        assert_eq!(
            chunk_newline_preferred("ab\n\ncd", 10, LengthFn::Chars),
            ["ab\n", "cd"]
        );
    }

    /// A stand-in MCP server that returns one tool per call and a scripted cursor.
    struct CursorServer<'a> {
        cursors: &'a [Option<&'static str>],
        calls: Vec<Option<String>>,
    }

    impl<'a> CursorServer<'a> {
        fn new(cursors: &'a [Option<&'static str>]) -> Self {
            Self {
                cursors,
                calls: Vec::new(),
            }
        }

        fn list(&mut self, cursor: Option<&str>) -> McpListPage {
            self.calls.push(cursor.map(str::to_owned));
            let page = self.calls.len();
            let next = if page <= self.cursors.len() {
                self.cursors[page - 1].map(str::to_owned)
            } else {
                Some("never-reached".to_owned())
            };
            McpListPage {
                items: vec![format!("t{page}")],
                next_cursor: next,
            }
        }
    }

    #[test]
    fn repeated_list_cursor_stops_after_one_replay() {
        let cases: [&[Option<&str>]; 2] = [
            &[Some("stuck"), Some("stuck")],
            &[Some("c1"), Some("c2"), Some("c1")],
        ];
        for cursors in cases {
            let mut server = CursorServer::new(cursors);
            let result = paginate_full_list(|cursor| server.list(cursor), "tools", "srv");
            let expected: Vec<Option<String>> = std::iter::once(None)
                .chain(
                    cursors[..cursors.len() - 1]
                        .iter()
                        .map(|cursor| cursor.map(str::to_owned)),
                )
                .collect();
            assert_eq!(server.calls, expected, "calls for {cursors:?}");
            assert_eq!(result.items.len(), cursors.len(), "items for {cursors:?}");
            assert_eq!(result.pages_fetched, cursors.len(), "pages for {cursors:?}");
            assert!(matches!(result.stop, ListStopReason::RepeatedCursor { .. }));
        }
    }

    #[test]
    fn well_behaved_server_walks_every_page_once() {
        let cursors = [Some("a"), Some("b"), None];
        let mut server = CursorServer::new(&cursors);
        let result = paginate_full_list(|cursor| server.list(cursor), "tools", "srv");
        assert_eq!(result.items, ["t1", "t2", "t3"]);
        assert_eq!(result.stop, ListStopReason::Exhausted);
        assert_eq!(result.pages_fetched, 3);
        assert_eq!(
            server.calls,
            [None, Some("a".to_owned()), Some("b".to_owned())]
        );
    }

    #[test]
    fn empty_cursor_ends_the_walk() {
        let cursors = [Some("")];
        let mut server = CursorServer::new(&cursors);
        let result = paginate_full_list(|cursor| server.list(cursor), "tools", "srv");
        assert_eq!(result.items, ["t1"]);
        assert_eq!(result.stop, ListStopReason::Exhausted);
        assert_eq!(result.pages_fetched, 1);
    }

    /// A stand-in MCP server that always offers a fresh cursor.
    struct EndlessServer {
        calls: usize,
    }

    impl EndlessServer {
        fn list(&mut self, _cursor: Option<&str>) -> McpListPage {
            self.calls += 1;
            McpListPage {
                items: vec![format!("t{}", self.calls)],
                next_cursor: Some(format!("c{}", self.calls)),
            }
        }
    }

    #[test]
    fn page_cap_stops_a_server_that_never_repeats_or_ends() {
        let mut server = EndlessServer { calls: 0 };
        let result = paginate_full_list(|cursor| server.list(cursor), "tools", "srv");
        assert_eq!(result.pages_fetched, MCP_LIST_MAX_PAGES);
        assert_eq!(result.items.len(), MCP_LIST_MAX_PAGES);
        assert_eq!(result.stop, ListStopReason::PageCap);
        assert_eq!(server.calls, MCP_LIST_MAX_PAGES);
    }

    #[test]
    fn cursor_log_preview_is_capped() {
        assert_eq!(
            truncate_cursor_log_preview(&"x".repeat(100)).len(),
            LOG_CURSOR_CHARS
        );
        assert_eq!(truncate_cursor_log_preview("short"), "short");
    }

    #[test]
    fn tool_without_preview_has_no_dangling_separator() {
        assert_eq!(
            tool_log_line(TS, "skill_manage", None),
            format!("{TS}  skill_manage")
        );
        assert_eq!(tool_log_line(TS, "todo", Some("")), format!("{TS}  todo"));
    }

    #[test]
    fn preview_is_one_json_string_with_inner_quotes_escaped() {
        // A terminal preview embeds shell quoting; raw quotes made the line
        // unparseable, and non-ASCII paths must not be escaped away.
        let line = tool_log_line(
            TS,
            "terminal",
            Some("grep -E \"hermes.*(gateway)\" /数据/a.csv"),
        );
        assert_eq!(
            line,
            format!("{TS}  terminal: \"grep -E \\\"hermes.*(gateway)\\\" /数据/a.csv\"")
        );
        assert_eq!(
            tool_log_line(TS, "read_file", Some("SOUL.md")),
            format!("{TS}  read_file: \"SOUL.md\"")
        );
    }

    #[test]
    fn preview_backslashes_are_json_escaped() {
        // A Windows path preview would otherwise read as escape sequences.
        assert_eq!(
            tool_log_line(TS, "terminal", Some(r"C:\Users\dev")),
            format!(r#"{TS}  terminal: "C:\\Users\\dev""#)
        );
    }

    #[test]
    fn shipped_himalaya_plan_is_safe() {
        assert!(installer_script_is_safe(HIMALAYA_INSTALL_SCRIPT));
        // The installer is cached under ~/.local/share, not the current directory.
        assert!(HIMALAYA_INSTALL_SCRIPT.contains(HIMALAYA_INSTALLER_CACHE_PATH));
        assert!(!HIMALAYA_INSTALL_SCRIPT.contains("-o himalaya-install.sh"));
    }

    #[test]
    fn prebuilt_binary_stays_the_default_install_method() {
        let script = HIMALAYA_INSTALL_SCRIPT;
        let download = script.find("curl -fsSL").unwrap();
        let brew = script.find("brew install himalaya").unwrap();
        let cargo = script.find("cargo install himalaya --locked").unwrap();
        assert!(download < brew && brew < cargo);
    }

    #[test]
    fn piped_remote_installers_are_detected() {
        assert!(pipes_remote_content_into_shell(
            "curl -sSL https://raw.githubusercontent.com/pimalaya/himalaya/master/install.sh | PREFIX=~/.local sh"
        ));
        assert!(pipes_remote_content_into_shell(
            "wget -qO- https://example.invalid/install.sh | bash"
        ));
        assert!(pipes_remote_content_into_shell(
            "curl -sSL https://example.invalid/i.sh|sh"
        ));
        assert!(pipes_remote_content_into_shell(
            "curl -sSL https://example.invalid/i.sh | sudo sh"
        ));
        assert!(pipes_remote_content_into_shell(
            "curl -sSL https://example.invalid/i.sh \\\n  | sh"
        ));
        // Download to a file, then run: never a pipe.
        assert!(!pipes_remote_content_into_shell(HIMALAYA_INSTALL_SCRIPT));
        assert!(!pipes_remote_content_into_shell(
            "curl -fsSL https://example.invalid/i.sh -o /tmp/i.sh && sh /tmp/i.sh"
        ));
    }

    #[test]
    fn download_fails_fast_and_the_run_is_chained() {
        assert!(download_fails_on_http_error(HIMALAYA_INSTALL_SCRIPT));
        assert!(run_is_chained_after_download(HIMALAYA_INSTALL_SCRIPT));
        // Before the fix: the error page was saved and any leftover script ran.
        let stale = concat!(
            "curl -sSL --create-dirs -o ~/.local/share/himalaya/install.sh ",
            "https://raw.githubusercontent.com/pimalaya/himalaya/master/install.sh\n",
            "PREFIX=~/.local sh ~/.local/share/himalaya/install.sh\n",
        );
        assert!(!download_fails_on_http_error(stale));
        assert!(!run_is_chained_after_download(stale));
        assert!(!installer_script_is_safe(stale));
    }

    #[test]
    fn failed_download_refuses_the_stale_script() {
        assert_eq!(
            decide_run_after_download(true),
            InstallerRunDecision::RunDownloadedScript
        );
        assert_eq!(
            decide_run_after_download(false),
            InstallerRunDecision::RefuseStaleScript
        );
    }
}
