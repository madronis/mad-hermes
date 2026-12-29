#![forbid(unsafe_code)]

//! Mid-session terminal theme following, clarify-question paging, grapheme-safe
//! text clipping, and the pure state machines behind desktop shell restoration.
//!
//! The helpers here deliberately avoid terminal I/O. They model the trusted
//! decisions so the UI layer can focus on drawing and process management.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use unicode_width::UnicodeWidthChar;

/// Exact black is the fingerprint of an unset/default terminal background.
pub const UNTRUSTED_DEFAULT_BACKGROUND: &str = "#000000";

/// Enable DEC mode 2031 color-scheme notices.
pub const ENABLE_COLOR_SCHEME_UPDATES: &str = "\x1b[?2031h";

/// Disable DEC mode 2031 color-scheme notices.
pub const DISABLE_COLOR_SCHEME_UPDATES: &str = "\x1b[?2031l";

/// Enable focus reporting and color-scheme notices together.
pub const ENABLE_FOCUS_AND_SCHEME_REPORTS: &str = concat!("\x1b[?1004h", "\x1b[?2031h");

/// Disable focus reporting and color-scheme notices together.
pub const DISABLE_FOCUS_AND_SCHEME_REPORTS: &str = concat!("\x1b[?1004l", "\x1b[?2031l");

/// What tmux does to a terminal background re-probe.
pub const TMUX_STALE_BACKGROUND_NOTE: &str = "Inside tmux the TUI can follow only the background tmux reports; tmux 3.4 keeps reporting the background from when it attached.";

/// Rows outside the clarify panel: prompt padding plus composer/status rows.
pub const CLARIFY_OUTER_ROWS: usize = 7;

/// Minimum number of wrapped question rows shown on one clarify page.
pub const CLARIFY_MIN_PAGE_ROWS: usize = 3;

/// Maximum source text retained for a large paste title preview, in UTF-16
/// code units to preserve the upstream contract.
pub const LARGE_PASTE_TITLE_PREVIEW_CHARS: usize = 1_000;

/// Terminal dark/light pole.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemePolarity {
    /// Dark terminal background.
    Dark,
    /// Light terminal background.
    Light,
}

/// A trusted color-scheme response parsed from DEC mode 2031.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminalResponse {
    /// The terminal reports its current color scheme.
    ColorScheme(ThemePolarity),
    /// A sequence this parser does not recognize.
    Unrecognized,
}

/// Parse `CSI ? 997 ; 1 n` (dark) or `CSI ? 997 ; 2 n` (light).
///
/// The response is never treated as typed composer input.
#[must_use]
pub fn parse_color_scheme_notice(sequence: &str) -> TerminalResponse {
    match sequence {
        "\x1b[?997;1n" => TerminalResponse::ColorScheme(ThemePolarity::Dark),
        "\x1b[?997;2n" => TerminalResponse::ColorScheme(ThemePolarity::Light),
        _ => TerminalResponse::Unrecognized,
    }
}

/// Whether a value is a six-digit `#rrggbb` color.
#[must_use]
pub fn is_hex_color(value: &str) -> bool {
    value.len() == 7
        && value.starts_with('#')
        && value
            .as_bytes()
            .get(1..)
            .is_some_and(|digits| digits.iter().all(u8::is_ascii_hexdigit))
}

/// A measured terminal background change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackgroundChange {
    /// Previous cached color.
    pub previous: String,
    /// New cached color.
    pub current: String,
}

/// Terminal background slot with first-writer-wins startup semantics.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TerminalBackgroundCache {
    value: Option<String>,
}

impl TerminalBackgroundCache {
    /// Construct an empty cache.
    #[must_use]
    pub const fn new() -> Self {
        Self { value: None }
    }

    /// Current color, if a measurement has been recorded.
    #[must_use]
    pub fn get(&self) -> Option<&str> {
        self.value.as_deref()
    }

    /// Record the first OSC 11 reply. Later startup replies lose.
    pub fn set_first_writer(&mut self, color: &str) -> bool {
        if self.value.is_some() || !is_hex_color(color) {
            return false;
        }
        self.value = Some(color.to_ascii_lowercase());
        true
    }

    /// Record a focus-regain or color-scheme re-probe.
    ///
    /// Only a different value is a change. The first value initializes the
    /// slot without emitting a mid-session change, matching startup behavior.
    pub fn record_reprobe(&mut self, color: &str) -> Option<BackgroundChange> {
        if !is_hex_color(color) {
            return None;
        }
        let normalized = color.to_ascii_lowercase();
        let previous = self.value.clone();
        match previous {
            None => {
                self.value = Some(normalized);
                None
            }
            Some(previous) if previous == normalized => None,
            Some(previous) => {
                self.value = Some(normalized.clone());
                Some(BackgroundChange {
                    previous,
                    current: normalized,
                })
            }
        }
    }
}

/// Derived color pole for a trusted background color.
#[must_use]
pub fn polarity_for_background(color: &str) -> Option<ThemePolarity> {
    if !is_hex_color(color) {
        return None;
    }
    let red = u32::from(u16::from_str_radix(color.get(1..3)?, 16).ok()?);
    let green = u32::from(u16::from_str_radix(color.get(3..5)?, 16).ok()?);
    let blue = u32::from(u16::from_str_radix(color.get(5..7)?, 16).ok()?);
    let luminance = (red * 299 + green * 587 + blue * 114) / 1_000;
    Some(if luminance >= 128 {
        ThemePolarity::Light
    } else {
        ThemePolarity::Dark
    })
}

/// A live theme notice the renderer may display.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThemeNotice {
    /// The newly active pole.
    pub polarity: ThemePolarity,
}

/// Theme-follow state above the measured terminal background cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThemeFollow {
    background: TerminalBackgroundCache,
    skin_paint: Option<String>,
    pin: Option<ThemePolarity>,
    resolved: bool,
    editor_owns_terminal: bool,
    notice: Option<ThemeNotice>,
}

impl ThemeFollow {
    /// Construct theme-follow state with an optional explicit pin.
    #[must_use]
    pub const fn new(pin: Option<ThemePolarity>) -> Self {
        Self {
            background: TerminalBackgroundCache::new(),
            skin_paint: None,
            pin,
            resolved: false,
            editor_owns_terminal: false,
            notice: None,
        }
    }

    /// Trusted host background retained across a painted skin.
    #[must_use]
    pub fn host_background(&self) -> Option<&str> {
        self.background.get()
    }

    /// Whether a trusted measurement or inference has been adopted.
    #[must_use]
    pub const fn is_resolved(&self) -> bool {
        self.resolved
    }

    /// Explicit pin, when configured.
    #[must_use]
    pub const fn pin(&self) -> Option<ThemePolarity> {
        self.pin
    }

    /// Active skin paint, when a skin owns the terminal background.
    #[must_use]
    pub fn skin_paint(&self) -> Option<&str> {
        self.skin_paint.as_deref()
    }

    /// Record a skin's own OSC 11 paint without treating it as the host color.
    pub fn set_skin_paint(&mut self, paint: Option<&str>) {
        self.skin_paint = paint
            .filter(|value| is_hex_color(value))
            .map(str::to_ascii_lowercase);
    }

    /// Release a skin's paint while retaining the last measured host color.
    pub fn clear_skin_paint(&mut self) {
        self.skin_paint = None;
    }

    /// Adopt one measured or inferred host background.
    ///
    /// Rejects the untrusted pure-black default and an answer equal to the
    /// active skin's paint. A different answer received while the skin paints
    /// is a real host switch and replaces the retained host background. The
    /// first valid measurement initializes the slot without a live notice;
    /// only a later change emits one.
    pub fn adopt_measured(&mut self, color: &str) -> bool {
        if !is_hex_color(color) {
            return false;
        }
        let normalized = color.to_ascii_lowercase();
        if normalized == UNTRUSTED_DEFAULT_BACKGROUND
            || self.skin_paint.as_deref() == Some(normalized.as_str())
        {
            return false;
        }
        let first_measurement = self.background.get().is_none();
        let changed = if first_measurement {
            self.background.set_first_writer(&normalized)
        } else {
            self.background.record_reprobe(&normalized).is_some()
        };
        self.resolved = true;
        self.notice =
            if !first_measurement && changed && !self.editor_owns_terminal && self.pin.is_none() {
                self.theme().map(|polarity| ThemeNotice { polarity })
            } else {
                None
            };
        changed
    }

    /// Retained host theme after applying an explicit pin.
    #[must_use]
    pub fn theme(&self) -> Option<ThemePolarity> {
        self.pin
            .or_else(|| self.background.get().and_then(polarity_for_background))
    }

    /// Take the latest live notice, if one was emitted.
    pub fn take_notice(&mut self) -> Option<ThemeNotice> {
        self.notice.take()
    }

    /// Hand the terminal to an external editor.
    ///
    /// The returned sequence turns focus reports and theme-change notices off,
    /// so a theme switch cannot be typed into the editor.
    pub fn enter_external_editor(&mut self) -> &'static str {
        self.editor_owns_terminal = true;
        DISABLE_FOCUS_AND_SCHEME_REPORTS
    }

    /// Reclaim the terminal after the external editor exits.
    pub fn leave_external_editor(&mut self) -> &'static str {
        self.editor_owns_terminal = false;
        ENABLE_FOCUS_AND_SCHEME_REPORTS
    }

    /// Whether theme notices may currently be emitted.
    #[must_use]
    pub const fn notices_enabled(&self) -> bool {
        !self.editor_owns_terminal
    }
}

/// Terminal multiplexer context for live theme following.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminalMultiplexer {
    /// No multiplexer.
    None,
    /// tmux with a reported version.
    Tmux {
        /// tmux major version.
        major: u16,
        /// tmux minor version.
        minor: u16,
    },
}

impl TerminalMultiplexer {
    /// Whether this context keeps reporting the background from attach time.
    #[must_use]
    pub const fn reports_stale_background(self) -> bool {
        match self {
            Self::Tmux { major, minor } => major < 3 || (major == 3 && minor <= 4),
            Self::None => false,
        }
    }

    /// Whether a live host switch can be followed by re-probing.
    #[must_use]
    pub const fn supports_live_host_follow(self) -> bool {
        !self.reports_stale_background()
    }
}

/// One page of a wrapped clarify question.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuestionPage {
    /// Zero-based current page.
    pub page: usize,
    /// Total number of pages, at least one.
    pub pages: usize,
    /// Zero-based first visible row.
    pub start: usize,
    /// Exclusive visible-row end.
    pub end: usize,
    /// Rows per page, at least one.
    pub page_size: usize,
}

impl QuestionPage {
    /// Calculate a clamped page for a row count.
    #[must_use]
    pub fn new(total_rows: usize, requested_page: usize, page_size: usize) -> Self {
        let page_size = page_size.max(1);
        let pages = total_rows.div_ceil(page_size).max(1);
        let page = requested_page.min(pages - 1);
        let start = page.saturating_mul(page_size).min(total_rows);
        let end = start.saturating_add(page_size).min(total_rows);
        Self {
            page,
            pages,
            start,
            end,
            page_size,
        }
    }
}

/// Clarify panel layout with a page sized around all its wrapped rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClarifyLayout {
    /// Wrapped active-question rows.
    pub question_lines: Vec<String>,
    /// Rows allocated to the active question.
    pub page_size: usize,
    /// Current zero-based page.
    pub page: usize,
    /// Total pages.
    pub pages: usize,
    /// First visible row.
    pub start: usize,
    /// Exclusive visible-row end.
    pub end: usize,
    /// Rows occupied by choices, saved answers, other questions, and footer.
    pub other_rows: usize,
}

impl ClarifyLayout {
    /// Build the layout for one active clarify question.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn build(
        question: &str,
        cols: usize,
        term_rows: usize,
        choices: &[String],
        typing: bool,
        other_questions: usize,
        saved_answers: &[String],
        requested_page: usize,
    ) -> Self {
        let question_width = cols.saturating_sub(6).max(20);
        let row_width = cols.saturating_sub(4).max(20);
        let question_lines = wrap_display_rows(question, question_width);

        let choice_labels = if typing || choices.is_empty() {
            vec![String::from("> answer")]
        } else {
            let mut labels = choices
                .iter()
                .enumerate()
                .map(|(index, choice)| format!("\u{25B8} {}. {choice}", index + 1))
                .collect::<Vec<_>>();
            labels.push(String::from("\u{25B8} Other (type your answer)"));
            labels
        };

        let choice_rows = choice_labels
            .iter()
            .map(|label| wrapped_row_count(label, row_width))
            .sum::<usize>();
        let saved_rows = saved_answers
            .iter()
            .map(|answer| wrapped_row_count(answer, row_width))
            .sum::<usize>();
        let footer = format!("0/{other_questions} answered");
        let footer_rows = wrapped_row_count(&footer, cols.saturating_sub(2).max(20));
        let other_rows = 2usize
            .saturating_add(other_questions)
            .saturating_add(saved_rows)
            .saturating_add(choice_rows)
            .saturating_add(footer_rows);

        let page_size = term_rows
            .saturating_sub(other_rows)
            .saturating_sub(CLARIFY_OUTER_ROWS)
            .max(CLARIFY_MIN_PAGE_ROWS);
        let page = QuestionPage::new(question_lines.len(), requested_page, page_size);
        Self {
            question_lines,
            page_size,
            page: page.page,
            pages: page.pages,
            start: page.start,
            end: page.end,
            other_rows,
        }
    }
}

/// Page-navigation part of a clarify keyboard input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClarifyPageKey {
    /// No page key was pressed.
    None,
    /// Page-up was pressed.
    Up,
    /// Page-down was pressed.
    Down,
}

/// A keyboard input relevant to clarify paging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClarifyKey {
    /// Page key that was pressed, if any.
    pub page: ClarifyPageKey,
    /// Alt modifier was held.
    pub alt: bool,
    /// Ctrl modifier was held.
    pub ctrl: bool,
    /// Printable character, when any.
    pub character: Option<char>,
}

impl ClarifyKey {
    /// Construct a key with no modifiers.
    #[must_use]
    pub const fn plain(character: Option<char>) -> Self {
        Self {
            page: ClarifyPageKey::None,
            alt: false,
            ctrl: false,
            character,
        }
    }

    /// Construct an Alt+PageUp or Alt+PageDown key.
    #[must_use]
    pub const fn alt_page(down: bool) -> Self {
        Self {
            page: if down {
                ClarifyPageKey::Down
            } else {
                ClarifyPageKey::Up
            },
            alt: true,
            ctrl: false,
            character: None,
        }
    }
}

/// Alt+PgDn is 1, Alt+PgUp is -1, and every other key is 0.
#[must_use]
pub const fn question_page_step(key: ClarifyKey) -> i8 {
    if !key.alt {
        return 0;
    }
    match key.page {
        ClarifyPageKey::Down => 1,
        ClarifyPageKey::Up => -1,
        ClarifyPageKey::None => 0,
    }
}

/// Mutable page index for the clarify prompt.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClarifyPagingState {
    page: usize,
}

impl ClarifyPagingState {
    /// Current zero-based page.
    #[must_use]
    pub const fn page(self) -> usize {
        self.page
    }

    /// Reset to the first page when the active question changes.
    pub const fn reset(&mut self) {
        self.page = 0;
    }

    /// Clamp the page index after a resize or a mode change.
    pub fn clamp(&mut self, pages: usize) {
        self.page = self.page.min(pages.saturating_sub(1));
    }

    /// Apply a paging key.
    ///
    /// Alt+PgUp/PgDn work in every mode. `v` pages only while choosing among
    /// concrete choices; with an open-ended question it is answer text.
    pub fn handle_key(
        &mut self,
        key: ClarifyKey,
        pages: usize,
        typing: bool,
        has_choices: bool,
    ) -> bool {
        let pages = pages.max(1);
        self.clamp(pages);
        let step = question_page_step(key);
        if step != 0 {
            if pages <= 1 {
                return false;
            }
            let previous = self.page;
            let next = if step < 0 {
                self.page.saturating_sub(step.unsigned_abs() as usize)
            } else {
                self.page
                    .saturating_add(usize::from(step.unsigned_abs()))
                    .min(pages - 1)
            };
            self.page = next;
            return self.page != previous;
        }
        if key.character == Some('v')
            && !key.alt
            && !key.ctrl
            && !typing
            && has_choices
            && pages > 1
        {
            self.page = (self.page.min(pages - 1) + 1) % pages;
            return true;
        }
        false
    }

    /// Whether an unconsumed key should open an answer editor.
    #[must_use]
    pub const fn may_start_typing(key: ClarifyKey) -> bool {
        question_page_step(key) == 0
    }

    /// Whether a scroll key falls through to the transcript behind the prompt.
    #[must_use]
    pub const fn should_fall_through_for_scroll(key: ClarifyKey, pages: usize) -> bool {
        if !matches!(key.page, ClarifyPageKey::None) {
            return !(key.alt && pages > 1);
        }
        true
    }
}

/// Human-readable page position and the keys that actually work in this mode.
#[must_use]
pub fn clarify_page_hint(
    start: usize,
    end: usize,
    total: usize,
    typing: bool,
    has_choices: bool,
) -> String {
    let letter_key = if !typing && has_choices { "v / " } else { "" };
    format!(
        "question lines {}-{} of {} \u{00B7} {letter_key}Alt+PgDn for the rest",
        start.saturating_add(1),
        end,
        total
    )
}

/// Wrap text to a display-column width, preserving explicit newlines.
#[must_use]
pub fn wrap_display_rows(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut rows = Vec::new();
    for logical_line in text.split('\n') {
        if logical_line.is_empty() {
            rows.push(String::new());
            continue;
        }
        let mut current = String::new();
        let mut current_width = 0usize;
        let mut emitted = false;
        for (start, end) in grapheme_ranges(logical_line) {
            let Some(grapheme) = logical_line.get(start..end) else {
                continue;
            };
            let grapheme_width = display_width(grapheme);
            if current_width > 0 && current_width.saturating_add(grapheme_width) > width {
                rows.push(std::mem::take(&mut current));
                current_width = 0;
                emitted = true;
            }
            current.push_str(grapheme);
            current_width = current_width.saturating_add(grapheme_width);
            if current_width >= width {
                rows.push(std::mem::take(&mut current));
                current_width = 0;
                emitted = true;
            }
        }
        if !current.is_empty() {
            rows.push(current);
        } else if !emitted {
            rows.push(String::new());
        }
    }
    if rows.is_empty() {
        rows.push(String::new());
    }
    rows
}

/// Number of terminal rows a string occupies after wrapping.
#[must_use]
pub fn wrapped_row_count(text: &str, width: usize) -> usize {
    wrap_display_rows(text, width).len()
}

/// Longest prefix of whole grapheme clusters fitting a UTF-16 unit budget.
#[must_use]
pub fn clip_units(text: &str, max_units: usize) -> String {
    if max_units == 0 || text.is_empty() {
        return String::new();
    }
    let mut units = 0usize;
    for (index, character) in text.char_indices() {
        let width = character.len_utf16();
        if units.saturating_add(width) > max_units {
            let start = cluster_start_for_cut(text, index);
            return text.get(..start).map_or_default(str::to_owned);
        }
        units = units.saturating_add(width);
        if units == max_units {
            let cut = index.saturating_add(character.len_utf8());
            let start = cluster_start_for_cut(text, cut);
            return text.get(..start).map_or_default(str::to_owned);
        }
    }
    text.to_owned()
}

/// Longest suffix of whole grapheme clusters fitting a UTF-16 unit budget.
#[must_use]
pub fn clip_end_units(text: &str, max_units: usize) -> String {
    if max_units == 0 || text.is_empty() {
        return String::new();
    }
    let total_units = utf16_units(text);
    if total_units <= max_units {
        return text.to_owned();
    }
    let (cut, starts_inside_character) = utf16_suffix_cut(text, max_units, total_units);
    let start = cluster_start_for_cut(text, cut);
    let end = next_grapheme_end(text, start);
    let suffix_start = if starts_inside_character || cut > start {
        end
    } else {
        cut
    };
    text.get(suffix_start..).map_or_default(str::to_owned)
}

/// Grapheme-safe large-paste title preview.
#[must_use]
pub fn paste_title_preview(text: &str) -> String {
    clip_units(text, LARGE_PASTE_TITLE_PREVIEW_CHARS)
}

fn utf16_units(text: &str) -> usize {
    text.chars().map(char::len_utf16).sum()
}

fn utf16_suffix_cut(text: &str, max_units: usize, total_units: usize) -> (usize, bool) {
    if max_units >= total_units {
        return (0, false);
    }
    let cut_units = total_units.saturating_sub(max_units);
    let mut units = 0usize;
    for (index, character) in text.char_indices() {
        let width = character.len_utf16();
        if units.saturating_add(width) > cut_units {
            return (index, true);
        }
        units = units.saturating_add(width);
        if units == cut_units {
            return (index.saturating_add(character.len_utf8()), false);
        }
    }
    (text.len(), false)
}

fn cluster_start_for_cut(text: &str, cut: usize) -> usize {
    if cut == 0 || cut >= text.len() {
        return cut;
    }
    let mut start = 0_usize;
    while start < cut {
        let end = next_grapheme_end(text, start);
        if end <= start {
            return cut;
        }
        if cut < end {
            return start;
        }
        if cut == end {
            return cut;
        }
        start = end;
    }
    cut
}

fn next_grapheme_end(text: &str, start: usize) -> usize {
    let Some((_, first)) = next_char(text, start) else {
        return start;
    };
    let mut end = start.saturating_add(first.len_utf8());
    if first == '\r' {
        if let Some((_, '\n')) = next_char(text, end) {
            return end.saturating_add(1);
        }
        return end;
    }
    if first.is_control() {
        return end;
    }
    if is_prepend(first) {
        if let Some((_, next)) = next_char(text, end)
            && !next.is_control()
        {
            return next_grapheme_end(text, end);
        }
        return end;
    }
    if is_regional_indicator(first)
        && let Some((_, second)) = next_char(text, end)
        && is_regional_indicator(second)
    {
        end = end.saturating_add(second.len_utf8());
    }
    while let Some((_, character)) = next_char(text, end) {
        if character.is_control() {
            break;
        }
        if is_extend(character) || character == '\u{200C}' {
            end = end.saturating_add(character.len_utf8());
            continue;
        }
        if character == '\u{200D}' {
            let joined_at = end.saturating_add(character.len_utf8());
            if let Some((_, joined)) = next_char(text, joined_at)
                && !joined.is_control()
            {
                end = joined_at.saturating_add(joined.len_utf8());
                continue;
            }
            end = joined_at;
            break;
        }
        if let Some((_, previous)) = previous_char(text, end) {
            if is_virama(previous) {
                end = end.saturating_add(character.len_utf8());
                continue;
            }
            if hangul_joins(previous, character) {
                end = end.saturating_add(character.len_utf8());
                continue;
            }
        }
        break;
    }
    end
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HangulClass {
    Leading,
    Vowel,
    Trailing,
    Lv,
    Lvt,
    Other,
}

fn hangul_class(character: char) -> HangulClass {
    let code = u32::from(character);
    match code {
        0x1100..=0x115F | 0xA960..=0xA97C => HangulClass::Leading,
        0x1160..=0x11A7 | 0xD7B0..=0xD7C6 => HangulClass::Vowel,
        0x11A8..=0x11FF | 0xD7CB..=0xD7FB => HangulClass::Trailing,
        0xAC00..=0xD7A3 => {
            if (code - 0xAC00) % 28 == 0 {
                HangulClass::Lv
            } else {
                HangulClass::Lvt
            }
        }
        _ => HangulClass::Other,
    }
}

fn hangul_joins(previous: char, next: char) -> bool {
    matches!(
        (hangul_class(previous), hangul_class(next)),
        (
            HangulClass::Leading,
            HangulClass::Leading | HangulClass::Vowel | HangulClass::Lv | HangulClass::Lvt
        ) | (
            HangulClass::Lv | HangulClass::Vowel,
            HangulClass::Vowel | HangulClass::Trailing
        ) | (
            HangulClass::Lvt | HangulClass::Trailing,
            HangulClass::Trailing
        )
    )
}

fn is_prepend(character: char) -> bool {
    matches!(
        character,
        '\u{0600}'..='\u{0605}'
            | '\u{06DD}'
            | '\u{070F}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08E2}'
            | '\u{0D4E}'
            | '\u{110BD}'
            | '\u{110CD}'
            | '\u{111C2}'..='\u{111C3}'
            | '\u{1193F}'
            | '\u{11941}'
            | '\u{11A3A}'
            | '\u{11A84}'..='\u{11A89}'
            | '\u{11D46}'
            | '\u{11F02}'
    )
}

fn grapheme_ranges(text: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < text.len() {
        let end = next_grapheme_end(text, start);
        if end <= start {
            break;
        }
        ranges.push((start, end));
        start = end;
    }
    ranges
}

fn next_char(text: &str, index: usize) -> Option<(usize, char)> {
    text.get(index..)?
        .char_indices()
        .next()
        .map(|(offset, character)| (index.saturating_add(offset), character))
}

fn previous_char(text: &str, index: usize) -> Option<(usize, char)> {
    let character = text.get(..index)?.chars().next_back()?;
    Some((index.saturating_sub(character.len_utf8()), character))
}

fn is_regional_indicator(character: char) -> bool {
    matches!(character, '\u{1F1E6}'..='\u{1F1FF}')
}

fn is_extend(character: char) -> bool {
    is_extend_combining_marks(character)
        || is_extend_indic_and_southeast_asian(character)
        || is_extend_selectors_and_tags(character)
}

/// Extend characters from U+0300 through U+0DF3: combining diacritical marks,
/// Hebrew and Arabic marks, and Indic sign vowels.
fn is_extend_combining_marks(character: char) -> bool {
    matches!(
        character,
        '\u{0300}'..='\u{036F}'
            | '\u{0483}'..='\u{0489}'
            | '\u{0591}'..='\u{05C7}'
            | '\u{0610}'..='\u{061A}'
            | '\u{064B}'..='\u{065F}'
            | '\u{0670}'
            | '\u{06D6}'..='\u{06ED}'
            | '\u{0711}'
            | '\u{0730}'..='\u{074A}'
            | '\u{07A6}'..='\u{07B0}'
            | '\u{07EB}'..='\u{07F3}'
            | '\u{0816}'..='\u{082D}'
            | '\u{0859}'..='\u{085B}'
            | '\u{08D3}'..='\u{0903}'
            | '\u{093A}'..='\u{093C}'
            | '\u{093E}'..='\u{094F}'
            | '\u{0951}'..='\u{0957}'
            | '\u{0962}'..='\u{0963}'
            | '\u{0981}'..='\u{0983}'
            | '\u{09BC}'
            | '\u{09BE}'..='\u{09CD}'
            | '\u{09D7}'
            | '\u{09E2}'..='\u{09E3}'
            | '\u{0A01}'..='\u{0A03}'
            | '\u{0A3C}'
            | '\u{0A3E}'..='\u{0A4D}'
            | '\u{0A51}'
            | '\u{0A70}'..='\u{0A71}'
            | '\u{0A75}'
            | '\u{0A81}'..='\u{0A83}'
            | '\u{0ABC}'
            | '\u{0ABE}'..='\u{0ACD}'
            | '\u{0AE2}'..='\u{0AE3}'
            | '\u{0B01}'..='\u{0B03}'
            | '\u{0B3C}'
            | '\u{0B3E}'..='\u{0B4D}'
            | '\u{0B56}'..='\u{0B57}'
            | '\u{0B62}'..='\u{0B63}'
            | '\u{0B82}'
            | '\u{0BBE}'..='\u{0BCD}'
            | '\u{0BD7}'
            | '\u{0C00}'..='\u{0C04}'
            | '\u{0C3E}'..='\u{0C4D}'
            | '\u{0C55}'..='\u{0C56}'
            | '\u{0C62}'..='\u{0C63}'
            | '\u{0C81}'..='\u{0C83}'
            | '\u{0CBC}'
            | '\u{0CBE}'..='\u{0CCD}'
            | '\u{0CD5}'..='\u{0CD6}'
            | '\u{0CE2}'..='\u{0CE3}'
            | '\u{0D00}'..='\u{0D03}'
            | '\u{0D3B}'..='\u{0D3C}'
            | '\u{0D3E}'..='\u{0D4D}'
            | '\u{0D57}'
            | '\u{0D62}'..='\u{0D63}'
            | '\u{0D81}'..='\u{0D83}'
            | '\u{0DCA}'
            | '\u{0DCF}'..='\u{0DDF}'
            | '\u{0DF2}'..='\u{0DF3}'
    )
}

/// Extend characters from U+0E31 through U+ABED: Southeast Asian, Tibetan,
/// Hangul, and other script combining marks.
fn is_extend_indic_and_southeast_asian(character: char) -> bool {
    matches!(
        character,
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
            | '\u{0F8D}'..='\u{0FBC}'
            | '\u{0FC6}'
            | '\u{102D}'..='\u{1030}'
            | '\u{1032}'..='\u{1037}'
            | '\u{1039}'..='\u{103A}'
            | '\u{103D}'..='\u{103E}'
            | '\u{1058}'..='\u{1059}'
            | '\u{105E}'..='\u{1060}'
            | '\u{1071}'..='\u{1074}'
            | '\u{1082}'..='\u{108D}'
            | '\u{108F}'
            | '\u{109A}'..='\u{109D}'
            | '\u{135D}'..='\u{135F}'
            | '\u{1712}'..='\u{1715}'
            | '\u{1732}'..='\u{1734}'
            | '\u{1752}'..='\u{1753}'
            | '\u{1772}'..='\u{1773}'
            | '\u{17B4}'..='\u{17D3}'
            | '\u{17DD}'
            | '\u{180B}'..='\u{180D}'
            | '\u{1885}'..='\u{1886}'
            | '\u{18A9}'
            | '\u{1920}'..='\u{1922}'
            | '\u{1927}'..='\u{1928}'
            | '\u{1932}'
            | '\u{1939}'..='\u{193B}'
            | '\u{1A17}'..='\u{1A1B}'
            | '\u{1A56}'
            | '\u{1A58}'..='\u{1A5E}'
            | '\u{1A60}'..='\u{1A7C}'
            | '\u{1A7F}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1B00}'..='\u{1B04}'
            | '\u{1B34}'..='\u{1B44}'
            | '\u{1B6B}'..='\u{1B73}'
            | '\u{1B80}'..='\u{1B82}'
            | '\u{1BA1}'..='\u{1BAD}'
            | '\u{1BE6}'..='\u{1BF3}'
            | '\u{1C24}'..='\u{1C37}'
            | '\u{1CD0}'..='\u{1CD2}'
            | '\u{1CD4}'..='\u{1CE8}'
            | '\u{1CED}'
            | '\u{1CF4}'
            | '\u{1CF7}'..='\u{1CF9}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20F0}'
            | '\u{2CEF}'..='\u{2CF1}'
            | '\u{2D7F}'
            | '\u{2DE0}'..='\u{2DFF}'
            | '\u{302A}'..='\u{302F}'
            | '\u{3099}'..='\u{309A}'
            | '\u{A66F}'
            | '\u{A674}'..='\u{A67D}'
            | '\u{A69E}'..='\u{A69F}'
            | '\u{A6F0}'..='\u{A6F1}'
            | '\u{A802}'
            | '\u{A806}'
            | '\u{A80B}'
            | '\u{A825}'..='\u{A827}'
            | '\u{A82C}'
            | '\u{A8E0}'..='\u{A8F1}'
            | '\u{A926}'..='\u{A92D}'
            | '\u{A947}'..='\u{A953}'
            | '\u{A980}'..='\u{A983}'
            | '\u{A9B3}'..='\u{A9C0}'
            | '\u{A9E5}'
            | '\u{AA29}'..='\u{AA36}'
            | '\u{AA43}'
            | '\u{AA4C}'..='\u{AA4D}'
            | '\u{AA7B}'..='\u{AA7D}'
            | '\u{AAB0}'
            | '\u{AAB2}'..='\u{AAB4}'
            | '\u{AAB7}'..='\u{AAB8}'
            | '\u{AABE}'..='\u{AABF}'
            | '\u{AAC1}'
            | '\u{AAEB}'..='\u{AAEF}'
            | '\u{AAF5}'..='\u{AAF6}'
            | '\u{ABE3}'..='\u{ABEA}'
            | '\u{ABEC}'..='\u{ABED}'
    )
}

/// Extend characters from U+FB1E through U+E01EF: variation selectors,
/// emoji modifiers, and tag characters.
fn is_extend_selectors_and_tags(character: char) -> bool {
    matches!(
        character,
            | '\u{FB1E}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{FE20}'..='\u{FE2F}'
            | '\u{101FD}'
            | '\u{102E0}'
            | '\u{10376}'..='\u{1037A}'
            | '\u{10A01}'..='\u{10A03}'
            | '\u{10A05}'..='\u{10A06}'
            | '\u{10A0C}'..='\u{10A0F}'
            | '\u{10A38}'..='\u{10A3A}'
            | '\u{10A3F}'
            | '\u{10AE5}'..='\u{10AE6}'
            | '\u{10D24}'..='\u{10D27}'
            | '\u{10EAB}'..='\u{10EAC}'
            | '\u{10F46}'..='\u{10F50}'
            | '\u{11000}'..='\u{11002}'
            | '\u{11038}'..='\u{11046}'
            | '\u{11070}'
            | '\u{11073}'..='\u{11074}'
            | '\u{1107F}'..='\u{11082}'
            | '\u{110B0}'..='\u{110BA}'
            | '\u{11100}'..='\u{11102}'
            | '\u{11127}'..='\u{11134}'
            | '\u{11145}'..='\u{11146}'
            | '\u{11173}'
            | '\u{11180}'..='\u{11182}'
            | '\u{111B3}'..='\u{111C0}'
            | '\u{111C9}'..='\u{111CC}'
            | '\u{1122C}'..='\u{11237}'
            | '\u{1123E}'
            | '\u{112DF}'..='\u{112EA}'
            | '\u{11300}'..='\u{11303}'
            | '\u{1133B}'..='\u{1134D}'
            | '\u{11357}'
            | '\u{11362}'..='\u{11363}'
            | '\u{11366}'..='\u{1136C}'
            | '\u{11370}'..='\u{11374}'
            | '\u{11435}'..='\u{11446}'
            | '\u{1145E}'
            | '\u{114B0}'..='\u{114C3}'
            | '\u{115AF}'..='\u{115B5}'
            | '\u{115B8}'..='\u{115C0}'
            | '\u{115DC}'..='\u{115DD}'
            | '\u{11630}'..='\u{11640}'
            | '\u{116AB}'..='\u{116B7}'
            | '\u{1171D}'..='\u{1172B}'
            | '\u{1182C}'..='\u{1183A}'
            | '\u{11930}'..='\u{11935}'
            | '\u{11937}'..='\u{11938}'
            | '\u{1193B}'..='\u{1193E}'
            | '\u{11940}'
            | '\u{11942}'..='\u{11943}'
            | '\u{119D1}'..='\u{119D7}'
            | '\u{119DA}'..='\u{119E0}'
            | '\u{119E4}'
            | '\u{11A01}'..='\u{11A0A}'
            | '\u{11A33}'..='\u{11A39}'
            | '\u{11A3B}'..='\u{11A3E}'
            | '\u{11A47}'
            | '\u{11A51}'..='\u{11A5B}'
            | '\u{11A8A}'..='\u{11A99}'
            | '\u{11C2F}'..='\u{11C36}'
            | '\u{11C38}'..='\u{11C3F}'
            | '\u{11C92}'..='\u{11CA7}'
            | '\u{11CA9}'..='\u{11CB6}'
            | '\u{11D31}'..='\u{11D36}'
            | '\u{11D3A}'
            | '\u{11D3C}'..='\u{11D3D}'
            | '\u{11D3F}'..='\u{11D45}'
            | '\u{11D47}'
            | '\u{11D90}'..='\u{11D91}'
            | '\u{11D95}'
            | '\u{11D97}'
            | '\u{11EF3}'..='\u{11EF4}'
            | '\u{16AF0}'..='\u{16AF4}'
            | '\u{16B30}'..='\u{16B36}'
            | '\u{16F4F}'
            | '\u{16F8F}'..='\u{16F92}'
            | '\u{16FE4}'
            | '\u{1BC9D}'..='\u{1BC9E}'
            | '\u{1D165}'..='\u{1D169}'
            | '\u{1D16D}'..='\u{1D172}'
            | '\u{1D17B}'..='\u{1D182}'
            | '\u{1D185}'..='\u{1D18B}'
            | '\u{1D1AA}'..='\u{1D1AD}'
            | '\u{1D242}'..='\u{1D244}'
            | '\u{1DA00}'..='\u{1DA36}'
            | '\u{1DA3B}'..='\u{1DA6C}'
            | '\u{1DA75}'
            | '\u{1DA84}'
            | '\u{1DA9B}'..='\u{1DA9F}'
            | '\u{1DAA1}'..='\u{1DAAF}'
            | '\u{1E000}'..='\u{1E006}'
            | '\u{1E008}'..='\u{1E018}'
            | '\u{1E01B}'..='\u{1E021}'
            | '\u{1E023}'..='\u{1E024}'
            | '\u{1E026}'..='\u{1E02A}'
            | '\u{1E130}'..='\u{1E136}'
            | '\u{1E2EC}'..='\u{1E2EF}'
            | '\u{1E8D0}'..='\u{1E8D6}'
            | '\u{1E944}'..='\u{1E94A}'
            | '\u{1F3FB}'..='\u{1F3FF}'
            | '\u{E0020}'..='\u{E007F}'
            | '\u{E0100}'..='\u{E01EF}'
    )
}

fn is_virama(character: char) -> bool {
    matches!(
        character,
        '\u{094D}'
            | '\u{09CD}'
            | '\u{0A4D}'
            | '\u{0ACD}'
            | '\u{0B4D}'
            | '\u{0BCD}'
            | '\u{0C4D}'
            | '\u{0CCD}'
            | '\u{0D3B}'
            | '\u{0D3C}'
            | '\u{0D4D}'
            | '\u{0DCA}'
            | '\u{0E3A}'
            | '\u{0EBA}'
            | '\u{0F84}'
            | '\u{1039}'
            | '\u{103A}'
            | '\u{1714}'
            | '\u{1734}'
            | '\u{17D2}'
            | '\u{1A60}'
            | '\u{1B44}'
            | '\u{1BAA}'
            | '\u{1BAB}'
            | '\u{A806}'
            | '\u{A82C}'
            | '\u{10A3F}'
            | '\u{11046}'
            | '\u{11070}'
            | '\u{11133}'
            | '\u{111C0}'
            | '\u{11235}'
            | '\u{1134D}'
            | '\u{11442}'
            | '\u{114C2}'
            | '\u{115BF}'
            | '\u{1163F}'
            | '\u{116B6}'
            | '\u{1172B}'
            | '\u{11839}'
            | '\u{119E0}'
            | '\u{11A34}'
            | '\u{11A47}'
            | '\u{11A99}'
            | '\u{11C3F}'
            | '\u{11D44}'
            | '\u{11D45}'
            | '\u{11D97}'
    )
}

fn display_width(text: &str) -> usize {
    text.chars()
        .map(|character| character.width().unwrap_or(0))
        .sum()
}

/// Desktop host platforms with distinct fullscreen/tray behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostPlatform {
    /// macOS.
    MacOs,
    /// Windows.
    Windows,
    /// Linux and other windowed desktops.
    Linux,
}

/// What a close-to-tray request should do next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloseAction {
    /// Hide the window immediately.
    HideNow,
    /// Leave fullscreen and wait for the asynchronous exit event.
    ExitFullscreenThenHide,
    /// A previous close already started the fullscreen exit.
    WaitForFullscreenExit,
}

/// Fullscreen phase of the window behind a tray state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FullscreenPhase {
    /// The window is not fullscreen.
    Outside,
    /// The window is fullscreen with no exit in flight.
    Inside,
    /// A native fullscreen exit is in flight.
    Leaving,
}

/// Pure fullscreen-exit serialization for close-to-tray.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FullscreenTrayState {
    platform: HostPlatform,
    phase: FullscreenPhase,
    hide_requested: bool,
    visible: bool,
}

impl FullscreenTrayState {
    /// Construct a visible window state.
    #[must_use]
    pub const fn new(platform: HostPlatform, fullscreen: bool) -> Self {
        Self {
            platform,
            phase: if fullscreen {
                FullscreenPhase::Inside
            } else {
                FullscreenPhase::Outside
            },
            hide_requested: false,
            visible: true,
        }
    }

    /// Whether the window is still visible.
    #[must_use]
    pub const fn is_visible(&self) -> bool {
        self.visible
    }

    /// Whether an asynchronous fullscreen exit is in flight.
    #[must_use]
    pub const fn is_leaving_fullscreen(&self) -> bool {
        matches!(self.phase, FullscreenPhase::Leaving)
    }

    /// Apply a close-to-tray request.
    pub fn close(&mut self) -> CloseAction {
        if self.platform == HostPlatform::MacOs && !matches!(self.phase, FullscreenPhase::Outside) {
            self.hide_requested = true;
            if self.phase == FullscreenPhase::Leaving {
                return CloseAction::WaitForFullscreenExit;
            }
            self.phase = FullscreenPhase::Leaving;
            return CloseAction::ExitFullscreenThenHide;
        }
        self.hide_requested = true;
        self.visible = false;
        CloseAction::HideNow
    }

    /// Notification that the native fullscreen exit finished.
    pub fn leave_fullscreen(&mut self) -> Option<CloseAction> {
        if self.phase != FullscreenPhase::Leaving {
            return None;
        }
        self.phase = FullscreenPhase::Outside;
        if self.hide_requested {
            self.visible = false;
            Some(CloseAction::HideNow)
        } else {
            None
        }
    }

    /// Restore the window and cancel any pending hide.
    pub const fn restore(&mut self) {
        self.visible = true;
        self.hide_requested = false;
        if matches!(self.phase, FullscreenPhase::Leaving) {
            self.phase = FullscreenPhase::Outside;
        }
    }
}

/// Serializer options for a terminal tab reopened after the old process exited.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReviveSerializeOptions {
    /// Leave an alternate-screen program out of the history.
    pub exclude_alt_buffer: bool,
    /// Leave the dead process's terminal modes out of the history.
    pub exclude_modes: bool,
    /// Scrollback lines retained.
    pub scrollback: usize,
}

/// Options that keep only main-screen text and no input modes.
pub const REVIVE_SERIALIZE_OPTIONS: ReviveSerializeOptions = ReviveSerializeOptions {
    exclude_alt_buffer: true,
    exclude_modes: true,
    scrollback: 200,
};

/// Alternate-screen switch written by the old serializer.
pub const ALT_SCREEN_SWITCH: &str = "\x1b[?1049h";

/// Keep only history before a legacy snapshot's alternate-screen switch.
#[must_use]
pub fn main_screen_history(saved: &str) -> &str {
    saved
        .split_once(ALT_SCREEN_SWITCH)
        .map_or(saved, |(main_screen, _)| main_screen)
}

/// Restored history to replay into a fresh shell.
#[derive(Clone, PartialEq, Eq)]
pub struct ReviveReplay {
    /// Main-screen history text.
    pub text: String,
    /// Whether a prompt separator should follow the replay.
    pub append_prompt_separator: bool,
}

impl fmt::Debug for ReviveReplay {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let redacted = format!(
            "<redacted: {} bytes, {} chars>",
            self.text.len(),
            self.text.chars().count()
        );
        formatter
            .debug_struct("ReviveReplay")
            .field("text", &redacted)
            .field("append_prompt_separator", &self.append_prompt_separator)
            .finish()
    }
}

/// Plan the replay of a saved terminal snapshot.
#[must_use]
pub fn plan_revive_history(saved: &str, persistent_session: bool) -> Option<ReviveReplay> {
    if saved.is_empty() || persistent_session {
        return None;
    }
    Some(ReviveReplay {
        text: main_screen_history(saved).to_owned(),
        append_prompt_separator: true,
    })
}

/// Pixel size overrides for one pane.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PaneSize {
    /// Dragged width in pixels.
    pub width: Option<u32>,
    /// Dragged height in pixels.
    pub height: Option<u32>,
}

/// A saved layout deck, including panes that rest when applied.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SavedLayout {
    /// Panes placed by the tree.
    pub pane_ids: BTreeSet<String>,
    /// Drag-size overrides by pane id.
    pub sizes: BTreeMap<String, PaneSize>,
    /// Panes whose owning toggle was closed.
    pub resting: BTreeSet<String>,
}

/// Result of applying a saved layout to a currently placed tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppliedLayout {
    /// Valid size overrides restored for panes still placed.
    pub sizes: BTreeMap<String, PaneSize>,
    /// Panes to rest because their owning toggle is closed.
    pub resting: BTreeSet<String>,
    /// Saved panes retained by the current arrangement.
    pub preserved_panes: BTreeSet<String>,
}

/// Keep only positive sizes for panes the geometry still places.
#[must_use]
pub fn sanitize_preset_sizes(
    sizes: &BTreeMap<String, PaneSize>,
    placed: &BTreeSet<String>,
) -> BTreeMap<String, PaneSize> {
    let mut sanitized = BTreeMap::new();
    for (pane_id, size) in sizes {
        if !placed.contains(pane_id) {
            continue;
        }
        let width = size.width.filter(|value| *value > 0);
        let height = size.height.filter(|value| *value != 0);
        if width.is_some() || height.is_some() {
            sanitized.insert(pane_id.clone(), PaneSize { width, height });
        }
    }
    sanitized
}

/// Determine panes that should rest in a saved deck.
///
/// A pane hidden only by an environmental gate whose owning toggle still reads
/// open is not closed by the user and must not be rested in the deck.
#[must_use]
pub fn resting_panes(
    tree_panes: &BTreeSet<String>,
    hidden: &BTreeSet<String>,
    dismissed: &BTreeSet<String>,
    minimized: &BTreeSet<String>,
    owning_toggle_open: &BTreeMap<String, bool>,
) -> BTreeSet<String> {
    tree_panes
        .iter()
        .filter(|pane_id| {
            let closed_by_toggle = hidden.contains(*pane_id)
                && !owning_toggle_open.get(*pane_id).copied().unwrap_or(false);
            closed_by_toggle || dismissed.contains(*pane_id) || minimized.contains(*pane_id)
        })
        .cloned()
        .collect()
}

/// Restore saved sizes and resting decisions without closing a pane the user
/// left open or dropping the right column.
#[must_use]
pub fn apply_saved_layout(
    saved: &SavedLayout,
    placed: &BTreeSet<String>,
    owning_toggle_open: &BTreeMap<String, bool>,
) -> AppliedLayout {
    let sizes = sanitize_preset_sizes(&saved.sizes, placed);
    let resting = saved
        .resting
        .iter()
        .filter(|pane_id| placed.contains(*pane_id))
        .filter(|pane_id| !owning_toggle_open.get(*pane_id).copied().unwrap_or(false))
        .cloned()
        .collect();
    let preserved_panes = saved.pane_ids.intersection(placed).cloned().collect();
    AppliedLayout {
        sizes,
        resting,
        preserved_panes,
    }
}

/// Desktop width class used by the pane tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WidthClass {
    /// Narrow window.
    Compact,
    /// Editor-sized window.
    Medium,
    /// Wide window.
    Wide,
}

/// Whether the redesign/classic shell should treat this width as narrow.
#[must_use]
pub const fn narrow_viewport_for(portal_shell: bool, width: WidthClass) -> bool {
    if portal_shell {
        !matches!(width, WidthClass::Wide)
    } else {
        matches!(width, WidthClass::Compact)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn graphemes(text: &str) -> Vec<&str> {
        grapheme_ranges(text)
            .into_iter()
            .filter_map(|(start, end)| text.get(start..end))
            .collect()
    }

    fn long_question() -> String {
        let mut lines = (1..=30)
            .map(|index| format!("q{index:02} detail"))
            .collect::<Vec<_>>();
        lines.push(String::from("Which colour?"));
        lines.join("\n")
    }

    #[test]
    fn terminal_background_slot_updates_only_on_a_change() {
        let mut cache = TerminalBackgroundCache::new();
        assert_eq!(cache.record_reprobe("#1e1e1e"), None);
        assert_eq!(cache.get(), Some("#1e1e1e"));
        assert_eq!(cache.record_reprobe("#1e1e1e"), None);
        assert_eq!(
            cache.record_reprobe("#FAFAFA"),
            Some(BackgroundChange {
                previous: "#1e1e1e".to_owned(),
                current: "#fafafa".to_owned(),
            })
        );
        assert_eq!(cache.get(), Some("#fafafa"));
        assert_eq!(cache.record_reprobe("not-a-color"), None);
    }

    #[test]
    fn measured_background_helper_ignores_untrusted_defaults() {
        let mut follow = ThemeFollow::new(None);
        assert!(!follow.adopt_measured(UNTRUSTED_DEFAULT_BACKGROUND));
        assert!(!follow.adopt_measured("bogus"));
        assert!(!follow.is_resolved());
        assert!(follow.adopt_measured("#FAFAFA"));
        assert_eq!(follow.host_background(), Some("#fafafa"));
        assert_eq!(follow.theme(), Some(ThemePolarity::Light));
    }

    #[test]
    fn first_measurement_initializes_without_a_live_notice() {
        let mut follow = ThemeFollow::new(None);
        assert!(follow.adopt_measured("#1e1e1e"));
        assert_eq!(follow.take_notice(), None);
        assert!(follow.adopt_measured("#fafafa"));
        assert_eq!(
            follow.take_notice(),
            Some(ThemeNotice {
                polarity: ThemePolarity::Light
            })
        );
    }

    #[test]
    fn skin_paint_is_not_cached_but_a_real_host_switch_is_kept() {
        let mut follow = ThemeFollow::new(None);
        assert!(follow.adopt_measured("#fafafa"));
        follow.set_skin_paint(Some("#1A1A2E"));
        assert!(!follow.adopt_measured("#1a1a2e"));
        assert_eq!(follow.host_background(), Some("#fafafa"));
        assert_eq!(follow.theme(), Some(ThemePolarity::Light));

        assert!(follow.adopt_measured("#1e1e1e"));
        assert_eq!(follow.host_background(), Some("#1e1e1e"));
        assert_eq!(follow.theme(), Some(ThemePolarity::Dark));
        follow.clear_skin_paint();
        assert_eq!(follow.host_background(), Some("#1e1e1e"));
    }

    #[test]
    fn explicit_theme_pin_outranks_a_measured_switch() {
        let mut follow = ThemeFollow::new(Some(ThemePolarity::Light));
        assert!(follow.adopt_measured("#1e1e1e"));
        assert_eq!(follow.theme(), Some(ThemePolarity::Light));
        assert_eq!(follow.take_notice(), None);
    }

    #[test]
    fn theme_notices_are_off_while_an_external_editor_owns_the_terminal() {
        let mut follow = ThemeFollow::new(None);
        assert!(follow.adopt_measured("#fafafa"));
        let _ = follow.take_notice();
        assert_eq!(
            follow.enter_external_editor(),
            DISABLE_FOCUS_AND_SCHEME_REPORTS
        );
        assert!(!follow.notices_enabled());
        assert!(follow.adopt_measured("#1e1e1e"));
        assert_eq!(follow.take_notice(), None);
        assert_eq!(
            follow.leave_external_editor(),
            ENABLE_FOCUS_AND_SCHEME_REPORTS
        );
        assert!(follow.notices_enabled());
    }

    #[test]
    fn color_scheme_notice_is_parsed_as_a_terminal_response() {
        assert_eq!(
            parse_color_scheme_notice("\x1b[?997;1n"),
            TerminalResponse::ColorScheme(ThemePolarity::Dark)
        );
        assert_eq!(
            parse_color_scheme_notice("\x1b[?997;2n"),
            TerminalResponse::ColorScheme(ThemePolarity::Light)
        );
        assert_eq!(
            parse_color_scheme_notice("997;1n"),
            TerminalResponse::Unrecognized
        );
        assert!(ENABLE_FOCUS_AND_SCHEME_REPORTS.contains("\x1b[?2031h"));
        assert!(DISABLE_FOCUS_AND_SCHEME_REPORTS.contains("\x1b[?2031l"));
    }

    #[test]
    fn tmux_version_models_the_documented_limitation() {
        assert!(TerminalMultiplexer::None.supports_live_host_follow());
        assert!(TerminalMultiplexer::Tmux { major: 3, minor: 4 }.reports_stale_background());
        assert!(!TerminalMultiplexer::Tmux { major: 3, minor: 4 }.supports_live_host_follow());
        assert!(TerminalMultiplexer::Tmux { major: 3, minor: 5 }.supports_live_host_follow());
        assert_ne!(TMUX_STALE_BACKGROUND_NOTE, "");
    }

    #[test]
    fn long_question_pages_without_pushing_choices_off_screen() {
        let question = long_question();
        let choices = strings(&["red", "blue"]);
        let first = ClarifyLayout::build(&question, 80, 24, &choices, false, 0, &[], 0);
        assert!(first.pages > 1);
        assert!(first.question_lines.len() > first.page_size);
        assert_eq!(first.start, 0);
        assert_eq!(first.end, first.page_size);
        assert!(first.question_lines[0].contains("q01 detail"));
        assert!(!first.question_lines[first.end - 1].contains("Which colour?"));
        assert!(
            first.end.saturating_sub(first.start) + first.other_rows + CLARIFY_OUTER_ROWS <= 24
        );

        let last = ClarifyLayout::build(
            &question,
            80,
            24,
            &choices,
            false,
            0,
            &[],
            first.pages.saturating_sub(1),
        );
        assert!(
            last.question_lines[last.start..last.end]
                .iter()
                .any(|line| line.contains("Which colour?"))
        );
    }

    #[test]
    fn wrapped_choices_and_saved_answers_shrink_the_question_page() {
        let question = long_question();
        let plain = ClarifyLayout::build(
            &question,
            80,
            24,
            &strings(&["red", "blue"]),
            false,
            0,
            &[],
            0,
        );
        let long_choice = format!("alpha {}", "with a long explanation ".repeat(4));
        let wrapped = ClarifyLayout::build(
            &question,
            80,
            24,
            &[long_choice, String::from("beta")],
            false,
            0,
            &["a saved answer that also wraps across several rows ".repeat(2)],
            0,
        );
        assert!(wrapped.page_size < plain.page_size);
        assert!(wrapped.other_rows > plain.other_rows);
    }

    #[test]
    fn clarify_page_index_is_clamped_after_resize_and_mode_changes() {
        let page = QuestionPage::new(31, 99, 5);
        assert_eq!(page.pages, 7);
        assert_eq!(page.page, 6);
        assert_eq!(page.start, 30);
        assert_eq!(page.end, 31);

        let mut state = ClarifyPagingState::default();
        assert!(state.handle_key(ClarifyKey::alt_page(true), 7, false, true));
        assert_eq!(state.page(), 1);
        state.clamp(1);
        assert_eq!(state.page(), 0);
        assert!(state.handle_key(ClarifyKey::alt_page(true), 7, false, true));
        assert_eq!(state.page(), 1);
    }

    #[test]
    fn alt_page_keys_and_v_match_the_clarify_mode() {
        let mut state = ClarifyPagingState::default();
        let down = ClarifyKey::alt_page(true);
        let up = ClarifyKey::alt_page(false);
        assert!(state.handle_key(down, 3, false, true));
        assert_eq!(state.page(), 1);
        assert!(state.handle_key(down, 3, false, true));
        assert_eq!(state.page(), 2);
        assert!(!state.handle_key(down, 3, false, true));
        assert!(state.handle_key(up, 3, false, true));
        assert_eq!(state.page(), 1);

        assert!(state.handle_key(ClarifyKey::plain(Some('v')), 3, false, true));
        assert_eq!(state.page(), 2);
        assert!(state.handle_key(ClarifyKey::plain(Some('v')), 3, false, true));
        assert_eq!(state.page(), 0);

        let mut ctrl_v = ClarifyKey::plain(Some('v'));
        ctrl_v.ctrl = true;
        assert!(!state.handle_key(ctrl_v, 3, false, true));
        let mut alt_v = ClarifyKey::plain(Some('v'));
        alt_v.alt = true;
        assert!(!state.handle_key(alt_v, 3, false, true));
        assert!(!state.handle_key(ClarifyKey::plain(Some('v')), 3, true, true));
    }

    #[test]
    fn open_ended_question_paging_does_not_start_the_answer() {
        let mut state = ClarifyPagingState::default();
        let down = ClarifyKey::alt_page(true);
        assert!(!ClarifyPagingState::may_start_typing(down));
        assert!(state.handle_key(down, 2, false, false));
        assert_eq!(state.page(), 1);
        assert!(!state.handle_key(ClarifyKey::plain(Some('v')), 2, false, false));
        assert!(ClarifyPagingState::may_start_typing(ClarifyKey::plain(
            Some('v')
        )));
    }

    #[test]
    fn page_hint_names_only_keys_that_work() {
        let choosing = clarify_page_hint(0, 5, 31, false, true);
        assert!(choosing.contains("v / Alt+PgDn"));
        let typing = clarify_page_hint(0, 5, 31, true, true);
        assert!(typing.contains(" Alt+PgDn"));
        assert!(!typing.contains("v / "));
        let open = clarify_page_hint(0, 5, 31, false, false);
        assert!(!open.contains("v / "));
    }

    #[test]
    fn page_keys_only_claim_scroll_when_pages_exist() {
        let alt = ClarifyKey::alt_page(true);
        assert!(!ClarifyPagingState::should_fall_through_for_scroll(alt, 2));
        assert!(ClarifyPagingState::should_fall_through_for_scroll(alt, 1));
        let plain = ClarifyKey::plain(None);
        let mut plain_page = plain;
        plain_page.page = ClarifyPageKey::Down;
        assert!(ClarifyPagingState::should_fall_through_for_scroll(
            plain_page, 5
        ));
        let mut wheel = plain;
        wheel.character = Some('j');
        assert!(ClarifyPagingState::should_fall_through_for_scroll(wheel, 1));
    }

    #[test]
    fn text_clip_keeps_whole_clusters_at_every_boundary() {
        let corpus = [
            "\u{1F1E8}\u{1F1F3} report",
            "hi \u{1F44B}\u{1F3FD} there",
            "a\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}b",
            "1\u{FE0F}\u{20E3} step",
            "e\u{301}te\u{301}",
            "\u{1F9E9}\u{1F9E9}\u{1F9E9} x",
            "plain ascii text",
            "trip-\u{1F1EF}\u{1F1F5}\u{1F1EF}\u{1F1F5}\u{1F1EF}\u{1F1F5}",
            "\r\nnext",
            "\u{1100}\u{1161}\u{11A8} hangul",
            "\u{0600}1 prepend",
        ];
        for text in corpus {
            let clusters = graphemes(text);
            let total_units = utf16_units(text);
            for max_units in 0..=total_units.saturating_add(1) {
                for from_end in [false, true] {
                    let clip = if from_end {
                        clip_end_units(text, max_units)
                    } else {
                        clip_units(text, max_units)
                    };
                    assert!(utf16_units(&clip) <= max_units);
                    let kept = graphemes(&clip);
                    let expected = if from_end {
                        clusters[clusters.len().saturating_sub(kept.len())..].to_vec()
                    } else {
                        clusters[..kept.len()].to_vec()
                    };
                    assert_eq!(kept, expected);
                    if kept.is_empty() {
                        continue;
                    }
                    let next = if from_end {
                        let index = clusters.len().saturating_sub(kept.len());
                        index.checked_sub(1).and_then(|i| clusters.get(i))
                    } else {
                        clusters.get(kept.len())
                    };
                    if let Some(next) = next {
                        assert!(utf16_units(&clip).saturating_add(utf16_units(next)) > max_units);
                    }
                }
            }
        }
    }

    #[test]
    fn clip_keeps_crlf_hangul_prepend_and_combining_clusters_whole() {
        assert_eq!(graphemes("\r\n"), vec!["\r\n"]);
        assert_eq!(clip_units("\r\n", 1), "");
        assert_eq!(clip_units("\r\n", 2), "\r\n");
        assert_eq!(clip_end_units("\r\n", 1), "");
        assert_eq!(clip_end_units("\r\n", 2), "\r\n");

        let hangul = "\u{1100}\u{1161}\u{11A8}";
        assert_eq!(graphemes(hangul), vec![hangul]);
        assert_eq!(clip_units(hangul, 2), "");
        assert_eq!(clip_units(hangul, 3), hangul);
        assert_eq!(clip_end_units(hangul, 2), "");
        assert_eq!(clip_end_units(hangul, 3), hangul);

        let prepend = "\u{0600}1";
        assert_eq!(graphemes(prepend), vec![prepend]);
        assert_eq!(clip_units(prepend, 1), "");
        assert_eq!(clip_units(prepend, 2), prepend);
        assert_eq!(clip_end_units(prepend, 1), "");
        assert_eq!(clip_end_units(prepend, 2), prepend);

        let combining = "e\u{301}";
        assert_eq!(graphemes(combining), vec![combining]);
        assert_eq!(clip_units(combining, 1), "");
        assert_eq!(clip_units(combining, 2), combining);
        assert_eq!(clip_end_units(combining, 1), "");
        assert_eq!(clip_end_units(combining, 2), combining);
    }

    #[test]
    fn paste_preview_drops_a_straddling_astral_cluster() {
        let text = format!(
            "{}\u{1F9E9} tail",
            "a".repeat(LARGE_PASTE_TITLE_PREVIEW_CHARS - 1)
        );
        let preview = paste_title_preview(&text);
        assert_eq!(preview, "a".repeat(LARGE_PASTE_TITLE_PREVIEW_CHARS - 1));
    }

    #[test]
    fn paste_preview_drops_a_straddling_zwj_family() {
        let family = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}\u{200D}\u{1F466}";
        let text = format!("{}{family}", "a".repeat(995));
        assert_eq!(paste_title_preview(&text), "a".repeat(995));
        assert!(!paste_title_preview(&text).contains('\u{200D}'));
    }

    #[test]
    fn paste_preview_keeps_a_trailing_astral_character_that_fits() {
        let text = format!(
            "{}\u{1F9E9}",
            "a".repeat(LARGE_PASTE_TITLE_PREVIEW_CHARS - 2)
        );
        let preview = paste_title_preview(&text);
        assert!(preview.ends_with('\u{1F9E9}'));
        assert_eq!(utf16_units(&preview), LARGE_PASTE_TITLE_PREVIEW_CHARS);
    }

    #[test]
    fn paste_preview_caps_a_multi_megabyte_paste() {
        let text = format!("{}\u{1F9E9}", "log line\n".repeat(200_000));
        let preview = paste_title_preview(&text);
        assert!(utf16_units(&preview) <= LARGE_PASTE_TITLE_PREVIEW_CHARS);
        assert_ne!(preview, "");
        assert!(std::str::from_utf8(preview.as_bytes()).is_ok());
    }

    #[test]
    fn paste_preview_honours_an_explicit_budget() {
        assert_eq!(clip_units("abcdef", 4), "abcd");
        assert_eq!(clip_units("a\u{1F9E9}b", 2), "a");
        assert_eq!(clip_units("abcdef", 0), "");
        assert_eq!(clip_end_units("abcdef", 4), "cdef");
        assert_eq!(clip_end_units("a\u{1F9E9}", 1), "");
        assert_eq!(clip_end_units("a\u{1F9E9}", 2), "\u{1F9E9}");
    }

    #[test]
    fn fullscreen_close_waits_for_the_exit_even_on_a_second_close() {
        let mut state = FullscreenTrayState::new(HostPlatform::MacOs, true);
        assert_eq!(state.close(), CloseAction::ExitFullscreenThenHide);
        assert!(state.is_visible());
        assert!(state.is_leaving_fullscreen());
        assert_eq!(state.close(), CloseAction::WaitForFullscreenExit);
        assert!(state.is_visible());
        assert_eq!(state.leave_fullscreen(), Some(CloseAction::HideNow));
        assert!(!state.is_visible());
    }

    #[test]
    fn restoring_during_the_fullscreen_exit_cancels_the_pending_hide() {
        let mut state = FullscreenTrayState::new(HostPlatform::MacOs, true);
        assert_eq!(state.close(), CloseAction::ExitFullscreenThenHide);
        state.restore();
        assert_eq!(state.leave_fullscreen(), None);
        assert!(state.is_visible());
    }

    #[test]
    fn non_macos_platforms_hide_immediately() {
        let mut windows = FullscreenTrayState::new(HostPlatform::Windows, true);
        assert_eq!(windows.close(), CloseAction::HideNow);
        assert!(!windows.is_visible());

        let mut linux = FullscreenTrayState::new(HostPlatform::Linux, true);
        assert_eq!(linux.close(), CloseAction::HideNow);
        assert!(!linux.is_visible());
    }

    #[test]
    fn legacy_alt_screen_snapshots_replay_only_the_main_screen() {
        let saved = "prompt\nnotes.md\n\u{1b}[?1049hdead vim screen";
        assert_eq!(main_screen_history(saved), "prompt\nnotes.md\n");
        assert_eq!(
            plan_revive_history(saved, false),
            Some(ReviveReplay {
                text: "prompt\nnotes.md\n".to_owned(),
                append_prompt_separator: true,
            })
        );
        assert_eq!(plan_revive_history(saved, true), None);
        assert_eq!(plan_revive_history("", false), None);
        const {
            assert!(REVIVE_SERIALIZE_OPTIONS.exclude_alt_buffer);
            assert!(REVIVE_SERIALIZE_OPTIONS.exclude_modes);
        }
        assert_eq!(REVIVE_SERIALIZE_OPTIONS.scrollback, 200);
    }

    #[test]
    fn revive_replay_debug_redacts_terminal_transcript() {
        let replay = ReviveReplay {
            text: "secret terminal transcript".to_owned(),
            append_prompt_separator: true,
        };
        let debug = format!("{replay:?}");
        assert!(debug.contains("redacted"));
        assert!(debug.contains("26 bytes"));
        assert!(debug.contains("26 chars"));
        assert!(!debug.contains("secret"));
        assert!(!debug.contains("terminal transcript"));
    }

    #[test]
    fn saved_layout_restores_drag_sizes_and_keeps_the_right_column() {
        let placed = strings(&["sessions", "workspace", "files", "terminal"])
            .into_iter()
            .collect::<BTreeSet<_>>();
        let saved = SavedLayout {
            pane_ids: placed.clone(),
            sizes: BTreeMap::from([
                (
                    "sessions".to_owned(),
                    PaneSize {
                        width: Some(380),
                        height: None,
                    },
                ),
                (
                    "terminal".to_owned(),
                    PaneSize {
                        width: None,
                        height: Some(280),
                    },
                ),
                (
                    "gone".to_owned(),
                    PaneSize {
                        width: Some(10),
                        height: None,
                    },
                ),
            ]),
            resting: BTreeSet::new(),
        };
        let applied = apply_saved_layout(&saved, &placed, &BTreeMap::new());
        assert_eq!(
            applied.sizes["sessions"],
            PaneSize {
                width: Some(380),
                height: None
            }
        );
        assert_eq!(
            applied.sizes["terminal"],
            PaneSize {
                width: None,
                height: Some(280)
            }
        );
        assert!(!applied.sizes.contains_key("gone"));
        assert!(applied.preserved_panes.contains("files"));
        assert!(applied.preserved_panes.contains("terminal"));
        assert!(applied.resting.is_empty());
    }

    #[test]
    fn a_gate_hidden_pane_rests_only_when_its_toggle_is_closed() {
        let tree = strings(&["files", "terminal"])
            .into_iter()
            .collect::<BTreeSet<_>>();
        let hidden = BTreeSet::from(["files".to_owned()]);
        let dismissed = BTreeSet::new();
        let minimized = BTreeSet::new();
        let open = BTreeMap::from([("files".to_owned(), true)]);
        assert!(resting_panes(&tree, &hidden, &dismissed, &minimized, &open).is_empty());

        let closed = BTreeMap::from([("files".to_owned(), false)]);
        assert_eq!(
            resting_panes(&tree, &hidden, &dismissed, &minimized, &closed),
            BTreeSet::from(["files".to_owned()])
        );
    }

    #[test]
    fn narrow_viewport_matches_each_shell() {
        assert!(narrow_viewport_for(true, WidthClass::Medium));
        assert!(!narrow_viewport_for(true, WidthClass::Wide));
        assert!(narrow_viewport_for(false, WidthClass::Compact));
        assert!(!narrow_viewport_for(false, WidthClass::Medium));
    }
}
