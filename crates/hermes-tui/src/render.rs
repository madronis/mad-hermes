//! Top-level frame composition for the Hermes terminal UI.
//!
//! [`render`] is the only entry point the event loop needs.  It is deliberately
//! side-effect free: all transient UI state lives in [`crate::state::AppState`]
//! and every widget is rendered into the supplied [`ratatui::Frame`].

use std::collections::VecDeque;

use ratatui::Frame;
use ratatui::buffer::CellWidth;
use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span, StyledGrapheme, Text};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph, Wrap};

use crate::state::{AppState, TuiState};
use crate::theme::Palette;
use crate::widgets::{
    ModalView, SIDEBAR_MIN_WIDTH, SIDEBAR_WIDTH, TuiLabels, UiView, approval_modal_lines,
    command_palette_lines, composer_line, header_line, help_modal_lines, hint_line, palette_for,
    session_picker_lines, sidebar_lines, slash_popup_lines, transcript_lines, welcome_lines,
};

/// Catalog key for the persistent keybinding hint bar.
const HINT_KEY: &str = "tui.hint.keybindings";
/// Default English keybinding hint text rendered when no translation is present.
const HINT_FALLBACK: &str =
    "Enter send · Ctrl+K palette · Ctrl+T theme · Ctrl+B sidebar · Esc cancel";

/// Prepare application state for the next real terminal frame.
///
/// On a terminal or transcript viewport resize, a manually scrolled reader keeps
/// the same logical history line and fractional row offset after wrapping is
/// recomputed. Bottom-follow and a currently streaming reply retain their
/// existing behavior. Tests and alternate renderers may call this directly
/// before [`render`]; the interactive runner calls it before every draw.
pub fn prepare_frame(state: &mut AppState, width: u16, height: u16) {
    let next_size = transcript_viewport_size(state, width, height);
    if state.terminal_transcript_size == Some(next_size) {
        return;
    }
    if !state.auto_follow
        && !state.is_busy
        && let Some((old_width, old_height)) = state.terminal_transcript_size
    {
        let view = UiView::from_state(state);
        let palette = palette_for(&view);
        let old_lines = transcript_lines(&view, &palette, usize::from(old_width));
        let new_lines = transcript_lines(&view, &palette, usize::from(next_size.0));
        let old_heights = old_lines
            .iter()
            .map(|line| wrapped_line_count(line, old_width))
            .collect::<Vec<_>>();
        let new_heights = new_lines
            .iter()
            .map(|line| wrapped_line_count(line, next_size.0))
            .collect::<Vec<_>>();
        if let Some(restored) = crate::reading_place::scroll_offset_after_resize(
            &old_heights,
            &new_heights,
            usize::from(old_height),
            usize::from(next_size.1),
            state.scroll_offset,
        ) {
            state.scroll_offset = restored;
        }
    }
    state.terminal_transcript_size = Some(next_size);
}

fn transcript_viewport_size(state: &AppState, width: u16, height: u16) -> (u16, u16) {
    let show_sidebar = state.show_sidebar
        && width >= SIDEBAR_MIN_WIDTH
        && width > SIDEBAR_WIDTH.saturating_add(40);
    let body_width = if show_sidebar {
        width.saturating_sub(SIDEBAR_WIDTH.saturating_add(1))
    } else {
        width
    };
    (
        body_width.saturating_sub(2).max(1),
        height.saturating_sub(7),
    )
}

/// Render one complete application frame.
///
/// The header is always exactly one line, the composer and keybinding hint are
/// pinned to the bottom, and the transcript owns the remaining vertical space.
/// A context sidebar appears only on wide terminals and only when the
/// application state requests it.  Panel and modal chrome is translated
/// through the attached catalog when one is present; without a catalog every
/// label renders its default English text.
pub fn render(frame: &mut Frame<'_>, state: &AppState) {
    let view = UiView::from_state(state);
    let labels = state.i18n.is_some().then(|| localized_labels(state));
    render_view_with_labels(
        frame,
        &view,
        labels.as_ref(),
        state.scroll_offset,
        state.auto_follow,
    );
}

/// Build the localized chrome label set from the catalog attached to `state`.
///
/// Every value flows through [`render_translated_label`], so translated panel
/// and modal chrome is stripped of terminal control and bidi formatting
/// characters before it reaches the compositor.
fn localized_labels(state: &AppState) -> TuiLabels {
    let label = |key: &str, fallback: &str| render_translated_label(state, key, fallback);
    TuiLabels {
        hint: label(HINT_KEY, HINT_FALLBACK),
        transcript_title: label("hubs.agentControls.transcriptTitle", "Transcript"),
        context_title: label("tui.panel.context", "Context"),
        compose_title: label("tui.panel.compose", "Compose"),
        commands_title: label("tui.panel.commands", "Commands"),
        approval_title: label("prompt.approval.title", "Approval Required"),
        palette_title: label("tui.modal.commandPalette", "Command Palette"),
        session_picker_title: label("pickers.session.title", "Session Picker"),
        help_title: label("help.quickHelp", "Help"),
        approval_once: label("prompt.approval.once", "Approve once"),
        approval_session: label("prompt.approval.session", "Approve session"),
        approval_always: label("prompt.approval.always", "Always allow"),
        approval_deny: label("prompt.approval.deny", "Deny"),
        help_hotkeys: label("help.hotkeys", "Hermes keyboard shortcuts"),
        help_common_commands: label("help.commonCommands", "Slash commands"),
    }
}

/// Translates a rendered label through `state`'s attached catalog, returning
/// the sanitized `fallback` when no catalog is attached or `key` is missing.
///
/// Panels are composed from `UiView`, which intentionally carries no catalog,
/// so this helper provides the state-aware lookup for translated labels and
/// strips terminal control and bidi formatting characters before rendering.
pub fn render_translated_label(state: &TuiState, key: &str, fallback: &str) -> String {
    crate::state::sanitize_terminal_inline(state.translate(key, fallback))
}

/// Render a projected view.  Kept crate-visible so snapshot tests can exercise
/// every visual state without reaching into the sibling-owned state module.
#[cfg(test)]
pub(crate) fn render_view(frame: &mut Frame<'_>, view: &UiView) {
    render_view_with_labels(frame, view, None, 0, true);
}

/// Render a projected view with optional localized chrome labels.
///
/// `None` renders every panel, modal, and hint label with its default English
/// text, byte-identical to an unlocalized frame. `scroll_offset` counts rendered
/// transcript lines above the auto-follow bottom; `auto_follow` pins the
/// transcript to its newest line.
fn render_view_with_labels(
    frame: &mut Frame<'_>,
    view: &UiView,
    labels: Option<&TuiLabels>,
    scroll_offset: usize,
    auto_follow: bool,
) {
    let palette = palette_for(view);
    let area = frame.area();
    if area.width == 0 || area.height == 0 {
        return;
    }

    frame.render_widget(
        Block::default().style(Style::default().bg(palette.canvas)),
        area,
    );

    let rows = Layout::vertical([
        Constraint::Length(1),
        Constraint::Fill(1),
        Constraint::Length(3),
        Constraint::Length(1),
    ])
    .split(area);

    render_header(frame, rows[0], view, &palette);
    render_body(
        frame,
        rows[1],
        view,
        &palette,
        labels,
        scroll_offset,
        auto_follow,
    );
    render_composer(frame, rows[2], view, &palette, labels);
    let hint = labels.map_or_else(
        || hint_line(&palette),
        |labels| {
            Line::styled(labels.hint.clone(), Style::default().fg(palette.text_muted))
                .alignment(Alignment::Center)
        },
    );
    frame.render_widget(
        Paragraph::new(hint)
            .style(Style::default().bg(palette.canvas))
            .alignment(Alignment::Center),
        rows[3],
    );

    if view.modal.is_none() {
        render_slash_popup(frame, rows[1], view, &palette, labels);
    }
    render_modal(frame, area, view, &palette, labels);
}

/// Wrap a panel or modal title in the single-space padding used by blocks.
fn padded_title(title: &str) -> String {
    format!(" {title} ")
}

fn render_header(frame: &mut Frame<'_>, area: Rect, view: &UiView, palette: &Palette) {
    frame.render_widget(
        Paragraph::new(header_line(view, palette)).style(palette.header()),
        area,
    );
}

fn render_body(
    frame: &mut Frame<'_>,
    area: Rect,
    view: &UiView,
    palette: &Palette,
    labels: Option<&TuiLabels>,
    scroll_offset: usize,
    auto_follow: bool,
) {
    if area.height == 0 || area.width == 0 {
        return;
    }
    let show_sidebar = view.show_sidebar
        && area.width >= SIDEBAR_MIN_WIDTH
        && area.width > SIDEBAR_WIDTH.saturating_add(40);

    if show_sidebar {
        let columns = Layout::horizontal([
            Constraint::Min(40),
            Constraint::Length(1),
            Constraint::Length(SIDEBAR_WIDTH),
        ])
        .split(area);
        render_transcript(
            frame,
            columns[0],
            view,
            palette,
            labels,
            scroll_offset,
            auto_follow,
        );
        render_sidebar(frame, columns[2], view, palette, labels);
    } else {
        render_transcript(
            frame,
            area,
            view,
            palette,
            labels,
            scroll_offset,
            auto_follow,
        );
    }
}

fn render_transcript(
    frame: &mut Frame<'_>,
    area: Rect,
    view: &UiView,
    palette: &Palette,
    labels: Option<&TuiLabels>,
    scroll_offset: usize,
    auto_follow: bool,
) {
    let count = view.transcript.len();
    let title_text = labels.map_or("Transcript", |l| l.transcript_title.as_str());
    let title = if count == 0 {
        padded_title(title_text)
    } else {
        format!(" {title_text}  {count} ")
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(palette.border_subtle))
        .style(Style::default().bg(palette.canvas))
        .title(Line::from(vec![
            Span::styled(
                title,
                Style::default()
                    .fg(palette.text_secondary)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                if view.is_streaming { " live " } else { "" },
                Style::default().fg(palette.info),
            ),
        ]));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    if view.is_empty() {
        render_welcome(frame, inner, view, palette);
        return;
    }

    let lines = transcript_lines(view, palette, usize::from(inner.width));
    let width = inner.width.max(1);
    let paragraph = Paragraph::new(Text::from(lines))
        .style(Style::default().fg(palette.text_primary).bg(palette.canvas))
        .wrap(Wrap { trim: false });
    let total = paragraph.line_count(width).max(1);
    let bottom = total.saturating_sub(usize::from(inner.height));
    let scroll = if auto_follow {
        bottom
    } else {
        bottom.saturating_sub(scroll_offset.min(bottom))
    };
    if let Ok(scroll) = u16::try_from(scroll) {
        frame.render_widget(paragraph.scroll((scroll, 0)), inner);
        return;
    }

    // A terminal scroll offset is a u16, but a full transcript can wrap past
    // 65,535 rows. Rebuild the lines and keep only the suffix that contains the
    // exact requested row, then scroll locally inside that window.
    let mut lines = transcript_lines(view, palette, usize::from(width));
    let (window, offset) = transcript_window(&mut lines, width, scroll, usize::from(inner.height));
    let window = Paragraph::new(Text::from(window))
        .style(Style::default().fg(palette.text_primary).bg(palette.canvas))
        .wrap(Wrap { trim: false });
    frame.render_widget(window.scroll((offset, 0)), inner);
}

/// Return logical lines covering the requested rendered viewport.
///
/// The returned offset is relative to that window and always fits the `u16`
/// paragraph scroll coordinate. If the target lies deep inside one oversized
/// logical line, exact word-wrapped rows replace that line and later logical
/// lines fill any remaining viewport rows.
fn transcript_window(
    lines: &mut Vec<Line<'static>>,
    width: u16,
    target_row: usize,
    viewport_height: usize,
) -> (Vec<Line<'static>>, u16) {
    let mut remaining = target_row;
    let mut start = 0;
    while start < lines.len() {
        let rows = wrapped_line_count(&lines[start], width);
        if rows > remaining {
            break;
        }
        remaining = remaining.saturating_sub(rows);
        start += 1;
    }
    if start >= lines.len() {
        start = lines.len().saturating_sub(1);
        remaining = 0;
    }
    let mut window = lines.split_off(start);
    if let Ok(offset) = u16::try_from(remaining) {
        return (window, offset);
    }
    if window.is_empty() {
        return (window, 0);
    }

    let first = window.remove(0);
    let chunks = word_wrap_line(&first, width);
    let mut visible: Vec<_> = chunks
        .into_iter()
        .skip(remaining)
        .take(viewport_height)
        .collect();
    let mut filled_rows = visible.len();
    for line in window {
        if filled_rows >= viewport_height {
            break;
        }
        filled_rows = filled_rows.saturating_add(wrapped_line_count(&line, width));
        visible.push(line);
    }
    (visible, 0)
}

/// Exact wrapped row count for one logical transcript line.
fn wrapped_line_count(line: &Line<'static>, width: u16) -> usize {
    Paragraph::new(Text::from(vec![line.clone()]))
        .wrap(Wrap { trim: false })
        .line_count(width)
        .max(1)
}

/// Split one logical line into exact non-trimming word-wrapped rows.
fn word_wrap_line(line: &Line<'static>, width: u16) -> Vec<Line<'static>> {
    let symbols = line
        .spans
        .iter()
        .flat_map(|span| span.styled_graphemes(Style::default()));
    let mut rows = Vec::new();
    let mut pending_line = Vec::new();
    let mut pending_word = Vec::new();
    let mut pending_whitespace: VecDeque<StyledGrapheme<'_>> = VecDeque::new();
    let mut line_width = 0_u16;
    let mut word_width = 0_u16;
    let mut whitespace_width = 0_u16;
    let mut non_whitespace_previous = false;

    for grapheme in symbols {
        let is_whitespace = grapheme.is_whitespace();
        let symbol_width = grapheme.symbol.cell_width();
        if symbol_width > width {
            continue;
        }

        let word_found = non_whitespace_previous && is_whitespace;
        let untrimmed_overflow =
            pending_line.is_empty() && word_width + whitespace_width + symbol_width > width;
        if word_found || untrimmed_overflow {
            pending_line.extend(pending_whitespace.drain(..));
            line_width += whitespace_width;
            pending_line.append(&mut pending_word);
            line_width += word_width;
            whitespace_width = 0;
            word_width = 0;
        }

        let line_full = line_width >= width;
        let pending_word_overflow =
            symbol_width > 0 && line_width + whitespace_width + word_width >= width;
        if line_full || pending_word_overflow {
            let mut remaining_width = width.saturating_sub(line_width);
            rows.push(std::mem::take(&mut pending_line));
            line_width = 0;

            while let Some(grapheme) = pending_whitespace.front() {
                let width = grapheme.symbol.cell_width();
                if width > remaining_width {
                    break;
                }
                whitespace_width -= width;
                remaining_width -= width;
                let _ = pending_whitespace.pop_front();
            }
            if is_whitespace && pending_whitespace.is_empty() {
                continue;
            }
        }

        if is_whitespace {
            whitespace_width += symbol_width;
            pending_whitespace.push_back(grapheme);
        } else {
            word_width += symbol_width;
            pending_word.push(grapheme);
        }
        non_whitespace_previous = !is_whitespace;
    }

    pending_line.extend(pending_whitespace.drain(..));
    pending_line.append(&mut pending_word);
    if !pending_line.is_empty() {
        rows.push(pending_line);
    }
    if rows.is_empty() {
        rows.push(Vec::new());
    }

    rows.into_iter()
        .map(|graphemes| Line {
            style: line.style,
            alignment: line.alignment,
            spans: owned_spans(graphemes),
        })
        .collect()
}

/// Own wrapped graphemes while coalescing adjacent spans with equal styles.
fn owned_spans(graphemes: Vec<StyledGrapheme<'_>>) -> Vec<Span<'static>> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    for grapheme in graphemes {
        if let Some(span) = spans.last_mut()
            && span.style == grapheme.style
        {
            span.content.to_mut().push_str(grapheme.symbol);
        } else {
            spans.push(Span::styled(grapheme.symbol.to_owned(), grapheme.style));
        }
    }
    spans
}

fn render_welcome(frame: &mut Frame<'_>, area: Rect, view: &UiView, palette: &Palette) {
    let lines = welcome_lines(view, palette);
    let desired_height = u16::try_from(lines.len().saturating_add(2)).unwrap_or(u16::MAX);
    let height = desired_height.min(area.height);
    let width = area.width.saturating_sub(4).clamp(12, 76).min(area.width);
    let card = Rect::new(
        area.x + area.width.saturating_sub(width) / 2,
        area.y + area.height.saturating_sub(height) / 2,
        width,
        height,
    );
    if card.width < 4 || card.height < 3 {
        return;
    }
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(palette.border_subtle))
        .style(Style::default().bg(palette.surface));
    let inner = block.inner(card);
    frame.render_widget(block, card);
    if inner.height == 0 {
        return;
    }
    frame.render_widget(
        Paragraph::new(Text::from(lines))
            .style(Style::default().bg(palette.surface))
            .alignment(Alignment::Center)
            .wrap(Wrap { trim: false }),
        inner,
    );
}

fn render_sidebar(
    frame: &mut Frame<'_>,
    area: Rect,
    view: &UiView,
    palette: &Palette,
    labels: Option<&TuiLabels>,
) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(palette.border_subtle))
        .style(Style::default().bg(palette.canvas))
        .title(Line::from(Span::styled(
            padded_title(labels.map_or("Context", |l| l.context_title.as_str())),
            Style::default()
                .fg(palette.text_secondary)
                .add_modifier(Modifier::BOLD),
        )));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    frame.render_widget(
        Paragraph::new(Text::from(sidebar_lines(view, palette)))
            .style(Style::default().bg(palette.canvas))
            .wrap(Wrap { trim: false }),
        inner,
    );
}

fn render_composer(
    frame: &mut Frame<'_>,
    area: Rect,
    view: &UiView,
    palette: &Palette,
    labels: Option<&TuiLabels>,
) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(palette.accent_primary))
        .style(Style::default().bg(palette.surface))
        .title(Line::from(Span::styled(
            padded_title(labels.map_or("Compose", |l| l.compose_title.as_str())),
            Style::default()
                .fg(palette.accent_primary)
                .add_modifier(Modifier::BOLD),
        )));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    frame.render_widget(
        Paragraph::new(composer_line(view, palette, inner.width))
            .style(Style::default().bg(palette.surface)),
        inner,
    );
}

fn render_slash_popup(
    frame: &mut Frame<'_>,
    body: Rect,
    view: &UiView,
    palette: &Palette,
    labels: Option<&TuiLabels>,
) {
    if view.slash_suggestions.is_empty() || body.width < 30 || body.height < 6 {
        return;
    }
    let rows = u16::try_from(view.slash_suggestions.len().min(6)).unwrap_or(6);
    let height = rows.saturating_add(2);
    if body.height <= height.saturating_add(1) {
        return;
    }
    let width = body.width.saturating_sub(4).clamp(28, 68);
    let area = Rect::new(
        body.x.saturating_add(1),
        body.y + body.height.saturating_sub(height),
        width.min(body.width),
        height,
    );
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(palette.accent_primary))
        .style(Style::default().bg(palette.elevated))
        .title(Line::from(Span::styled(
            padded_title(labels.map_or("Commands", |l| l.commands_title.as_str())),
            Style::default()
                .fg(palette.accent_primary)
                .add_modifier(Modifier::BOLD),
        )));
    let inner = block.inner(area);
    frame.render_widget(Clear, area);
    frame.render_widget(block, area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    frame.render_widget(
        Paragraph::new(Text::from(slash_popup_lines(view, palette, inner.width)))
            .style(Style::default().bg(palette.elevated)),
        inner,
    );
}

fn render_modal(
    frame: &mut Frame<'_>,
    area: Rect,
    view: &UiView,
    palette: &Palette,
    labels: Option<&TuiLabels>,
) {
    let Some(modal) = view.modal else {
        return;
    };
    let (title, width, height) = match modal {
        ModalView::Approval => (
            padded_title(labels.map_or("Approval Required", |l| l.approval_title.as_str())),
            72,
            12,
        ),
        ModalView::CommandPalette => (
            padded_title(labels.map_or("Command Palette", |l| l.palette_title.as_str())),
            74,
            20,
        ),
        ModalView::SessionPicker => (
            padded_title(labels.map_or("Session Picker", |l| l.session_picker_title.as_str())),
            68,
            18,
        ),
        ModalView::Help => (
            padded_title(labels.map_or("Help", |l| l.help_title.as_str())),
            66,
            21,
        ),
    };
    let modal_area = centered_rect(area, width, height);
    if modal_area.width < 4 || modal_area.height < 3 {
        return;
    }
    // The help modal scales its content to the real modal area, which
    // `centered_rect` shrinks on small terminals: borders plus side padding
    // consume four columns and the borders consume two rows.
    let lines = match modal {
        ModalView::Approval => approval_modal_lines(view, palette, labels),
        ModalView::CommandPalette => command_palette_lines(view, palette),
        ModalView::SessionPicker => session_picker_lines(view, palette),
        ModalView::Help => help_modal_lines(
            palette,
            labels,
            usize::from(modal_area.width.saturating_sub(4)),
            usize::from(modal_area.height.saturating_sub(2)),
        ),
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(palette.accent_primary))
        .style(Style::default().bg(palette.elevated))
        .title(Line::from(Span::styled(
            title,
            Style::default()
                .fg(palette.accent_primary)
                .add_modifier(Modifier::BOLD),
        )))
        .title_alignment(Alignment::Center);
    let inner = block.inner(modal_area);
    frame.render_widget(Clear, modal_area);
    frame.render_widget(block, modal_area);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let padded = Rect::new(
        inner.x.saturating_add(1),
        inner.y,
        inner.width.saturating_sub(2),
        inner.height,
    );
    frame.render_widget(
        Paragraph::new(Text::from(lines))
            .style(
                Style::default()
                    .fg(palette.text_primary)
                    .bg(palette.elevated),
            )
            .wrap(Wrap { trim: false }),
        padded,
    );
}

fn centered_rect(area: Rect, width: u16, height: u16) -> Rect {
    let width = width.min(area.width.saturating_sub(2)).max(1);
    let height = height.min(area.height.saturating_sub(2)).max(1);
    Rect::new(
        area.x + area.width.saturating_sub(width) / 2,
        area.y + area.height.saturating_sub(height) / 2,
        width,
        height,
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use hermes_core::{HermesHome, I18nCatalog, SessionId, ThemeName};
    use hermes_security::approval::RiskLevel;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use ratatui::buffer::Buffer;
    use time::OffsetDateTime;

    use super::*;
    use crate::state::{ModalKind, TranscriptEntry};

    fn test_state() -> AppState {
        AppState::new(
            "default",
            "openai",
            "test-model",
            ThemeName::Dark,
            false,
            SessionId("sess-1".to_owned()),
        )
    }

    fn load_catalog_with(yaml: &str) -> I18nCatalog {
        let dir = tempfile::tempdir().unwrap();
        let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        std::fs::write(home.locales_dir().join("fr.yaml"), yaml).unwrap();
        I18nCatalog::load(&home, None, "fr").unwrap()
    }

    fn load_tui_overlay_catalog(yaml: &str) -> I18nCatalog {
        let dir = tempfile::tempdir().unwrap();
        let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        std::fs::write(home.locales_dir().join("fr.tui.yaml"), yaml).unwrap();
        I18nCatalog::load_with_tui_overlay(&home, None, "fr").unwrap()
    }

    fn load_test_catalog() -> I18nCatalog {
        load_catalog_with("tui:\n  status:\n    ready: \"Prêt\"\n")
    }

    fn render_state_buffer(state: &AppState, width: u16, height: u16) -> Buffer {
        let backend = TestBackend::new(width, height);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|frame| render(frame, state)).unwrap();
        terminal.backend().buffer().clone()
    }

    fn buffer_text(buffer: &Buffer, width: u16, height: u16) -> String {
        let mut output = String::new();
        for y in 0..height {
            for x in 0..width {
                output.push_str(
                    buffer
                        .cell((x, y))
                        .map_or(" ", ratatui::buffer::Cell::symbol),
                );
            }
            output.push('\n');
        }
        output
    }

    #[test]
    fn render_translated_label_uses_catalog_override_and_falls_back_cleanly() {
        let state = test_state();
        assert!(state.i18n.is_none());
        assert_eq!(
            render_translated_label(&state, "tui.status.ready", "Ready"),
            "Ready"
        );

        let state = state.with_i18n_catalog(load_test_catalog());
        assert_eq!(
            render_translated_label(&state, "tui.status.ready", "Ready"),
            "Prêt"
        );
        assert_eq!(
            render_translated_label(&state, "tui.status.missing", "Fallback"),
            "Fallback"
        );
    }

    #[test]
    fn render_translates_panel_and_modal_chrome_when_catalog_attached() {
        let (width, height) = (100, 30);
        let mut state = test_state();
        state.transcript.push(TranscriptEntry::User {
            content: "fixture prompt".to_owned(),
            timestamp: OffsetDateTime::UNIX_EPOCH,
        });
        state.modal = ModalKind::Approval {
            call_id: "call-1".to_owned(),
            tool: "fixture-tool".to_owned(),
            command: "fixture --command".to_owned(),
            risk: RiskLevel::High,
            reason: "fixture reason".to_owned(),
            selected: 0,
            optional: false,
        };

        let default = render_state_buffer(&state, width, height);
        let default_text = buffer_text(&default, width, height);
        assert!(default_text.contains(" Transcript  1 "));
        assert!(default_text.contains(" Context "));
        assert!(default_text.contains(" Compose "));
        assert!(default_text.contains(" Approval Required "));
        assert!(default_text.contains("[1] Approve once"));

        let translated_state = state.clone().with_i18n_catalog(load_tui_overlay_catalog(
            "hubs.agentControls.transcriptTitle: \"Transcription\"\n\
                 tui.panel.context: \"Contexte\"\n\
                 tui.panel.compose: \"Rédiger\"\n\
                 prompt.approval.title: \"Approbation requise\"\n\
                 prompt.approval.once: \"Autoriser une fois\"\n",
        ));
        let translated = render_state_buffer(&translated_state, width, height);
        let translated_text = buffer_text(&translated, width, height);
        assert!(
            translated_text.contains(" Transcription  1 "),
            "{translated_text}"
        );
        assert!(translated_text.contains(" Contexte "));
        assert!(translated_text.contains(" Rédiger "));
        assert!(translated_text.contains(" Approbation requise "));
        assert!(translated_text.contains("[1] Autoriser une fois"));
        assert!(!translated_text.contains(" Transcript  1 "));
        assert!(!translated_text.contains(" Approval Required "));
        assert!(!translated_text.contains("[1] Approve once"));

        let rerendered = render_state_buffer(&translated_state, width, height);
        assert_eq!(
            translated.content, rerendered.content,
            "localized frames must render byte-identically"
        );
    }

    #[test]
    fn render_translated_label_strips_esc_osc_and_bidi_characters() {
        let state = test_state().with_i18n_catalog(load_catalog_with(
            "tui:\n  status:\n    unsafe: \"ok \\x1b[31m \\x1b]0;title\\x07 \\u202Ered\"\n",
        ));
        let translated = render_translated_label(&state, "tui.status.unsafe", "Fallback");
        assert_eq!(translated, "ok [31m ]0;title red");
        assert!(!translated.contains('\x1b'));
        assert!(!translated.contains('\x07'));
        assert!(!translated.contains('\u{202E}'));

        let state = test_state();
        let fallback = render_translated_label(&state, "tui.missing", "ok\x1b[0m\u{202E}");
        assert_eq!(fallback, "ok[0m");
    }

    #[test]
    fn render_translates_hint_when_catalog_attached_and_is_byte_identical_when_none() {
        let (width, height) = (100, 30);
        let state = test_state();
        let default = render_state_buffer(&state, width, height);

        let view = UiView::from_state(&state);
        let backend = TestBackend::new(width, height);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|frame| render_view(frame, &view)).unwrap();
        let direct = terminal.backend().buffer().clone();
        assert_eq!(
            default.content, direct.content,
            "state.i18n == None must render byte-identically to render_view"
        );

        let fallback_only = test_state().with_i18n_catalog(load_test_catalog());
        let fallback_only = render_state_buffer(&fallback_only, width, height);
        assert_eq!(
            fallback_only.content, default.content,
            "a catalog without the hint key must keep the default frame"
        );

        let translated_state = test_state().with_i18n_catalog(load_catalog_with(
            "tui:\n  hint:\n    keybindings: \"Entrée envoyer · Ctrl+K palette\"\n",
        ));
        let translated = render_state_buffer(&translated_state, width, height);
        assert_ne!(
            translated.content, default.content,
            "attaching a catalog must alter visible frame output"
        );
        let translated_text = buffer_text(&translated, width, height);
        assert!(
            translated_text.contains("Entrée envoyer"),
            "{translated_text}"
        );
        assert!(!translated_text.contains("Enter send"));
        assert!(buffer_text(&default, width, height).contains("Enter send"));
    }

    #[test]
    fn help_modal_keeps_every_command_and_footer_on_small_terminals() {
        let mut state = test_state();
        state.modal = ModalKind::Help;
        for (width, height) in [(80_u16, 22_u16), (60, 24)] {
            let buffer = render_state_buffer(&state, width, height);
            let text = buffer_text(&buffer, width, height);
            assert!(
                text.contains("Hermes keyboard shortcuts"),
                "{width}x{height}:\n{text}"
            );
            assert!(text.contains("Ctrl+K"), "{width}x{height}:\n{text}");
            for spec in crate::state::SLASH_COMMANDS {
                assert!(
                    text.contains(spec.name),
                    "{width}x{height} dropped {}:\n{}",
                    spec.name,
                    text
                );
            }
            let quit_row = text
                .lines()
                .position(|line| line.contains("/quit"))
                .unwrap_or(usize::MAX);
            let version_row = text
                .lines()
                .position(|line| line.contains(crate::CRATE_VERSION))
                .unwrap_or(usize::MAX);
            assert!(
                version_row > quit_row && version_row < height.into(),
                "{width}x{height} lost the pinned version footer:\n{text}"
            );
        }
    }

    #[test]
    fn help_modal_elides_gracefully_below_minimum_height() {
        let mut state = test_state();
        state.modal = ModalKind::Help;

        // Twelve modal text rows: the hotkey section yields first and the
        // final command row is elided behind the hint, footer still pinned.
        let (width, height) = (80_u16, 16_u16);
        let buffer = render_state_buffer(&state, width, height);
        let text = buffer_text(&buffer, width, height);
        assert!(text.contains("Slash commands"), "{text}");
        assert!(text.contains("/help"), "{text}");
        assert!(!text.contains("/quit"), "{text}");
        assert!(!text.contains("Hermes keyboard shortcuts"), "{text}");
        assert!(
            text.contains("… more keys and commands on a larger terminal"),
            "{text}"
        );
        assert!(text.contains(crate::CRATE_VERSION), "{text}");

        // Degenerate sizes must render without panicking and keep the frame
        // whole; the pinned footer survives wherever any column fits.
        for (width, height) in [(20_u16, 6_u16), (8, 5)] {
            let buffer = render_state_buffer(&state, width, height);
            let text = buffer_text(&buffer, width, height);
            assert_eq!(text.lines().count(), usize::from(height));
            assert!(!text.contains('\u{202E}'), "{width}x{height}:\n{text}");
        }
    }

    #[test]
    fn transcript_scroll_offset_moves_the_rendered_window() {
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

        let (width, height) = (80_u16, 20_u16);
        let mut state = test_state();
        state.show_sidebar = false;
        for index in 0..40 {
            state.transcript.push(TranscriptEntry::User {
                content: format!("row-{index:02}"),
                timestamp: OffsetDateTime::UNIX_EPOCH,
            });
        }

        let bottom = buffer_text(&render_state_buffer(&state, width, height), width, height);
        assert!(bottom.contains("row-39"), "{bottom}");
        assert!(!bottom.contains("row-00"), "{bottom}");

        for _ in 0..10 {
            let _ = state.handle_key(KeyEvent::new(KeyCode::PageUp, KeyModifiers::NONE));
        }
        assert_eq!(state.scroll_offset, 100);
        assert!(!state.auto_follow);
        let scrolled = buffer_text(&render_state_buffer(&state, width, height), width, height);

        assert_ne!(bottom, scrolled);
        assert!(scrolled.contains("row-00"), "{scrolled}");
        assert!(!scrolled.contains("row-39"), "{scrolled}");
    }

    #[test]
    fn transcript_auto_follow_counts_exact_word_wrapped_rows() {
        let (width, height) = (22_u16, 12_u16);
        let mut state = test_state();
        state.show_sidebar = false;
        let content = (0..20)
            .map(|index| format!("segment{index:03}"))
            .collect::<Vec<_>>()
            .join(" ");
        state.transcript.push(TranscriptEntry::User {
            content,
            timestamp: OffsetDateTime::UNIX_EPOCH,
        });

        let text = buffer_text(&render_state_buffer(&state, width, height), width, height);

        assert!(text.contains("segment019"), "{text}");
        assert!(
            !text.contains("segment000"),
            "auto-follow must start at the exact wrapped bottom, not an estimate:\n{text}"
        );
    }

    fn plain_line_text(lines: &[Line<'_>]) -> Vec<String> {
        lines
            .iter()
            .map(|line| {
                line.spans
                    .iter()
                    .map(|span| span.content.as_ref())
                    .collect::<String>()
            })
            .collect()
    }

    #[test]
    fn transcript_window_oversized_bottom_keeps_trailing_lines_and_clamps_exactly() {
        let width = 8_u16;
        let viewport_height = 5_usize;
        let oversized_rows = usize::from(u16::MAX) + 20;
        let mut lines = vec![Line::from("x".repeat(oversized_rows * usize::from(width)))];
        lines.extend((0..3).map(|index| Line::from(format!("tail-{index}"))));
        let total = Paragraph::new(Text::from(lines.clone()))
            .wrap(Wrap { trim: false })
            .line_count(width);
        let bottom = total.saturating_sub(viewport_height);
        assert_eq!(bottom, oversized_rows - 2);
        assert!(bottom > usize::from(u16::MAX));

        let (window, offset) = transcript_window(&mut lines, width, bottom, viewport_height);

        assert_eq!(offset, 0);
        assert_eq!(
            plain_line_text(&window),
            vec![
                "x".repeat(usize::from(width)),
                "x".repeat(usize::from(width)),
                "tail-0".to_owned(),
                "tail-1".to_owned(),
                "tail-2".to_owned(),
            ]
        );
        let rendered_rows = Paragraph::new(Text::from(window))
            .wrap(Wrap { trim: false })
            .line_count(width);
        assert_eq!(rendered_rows, viewport_height);
    }

    #[test]
    fn transcript_window_oversized_word_wrap_does_not_drop_or_shift_rows() {
        let width = 4_u16;
        let viewport_height = 4_usize;
        let oversized_rows = usize::from(u16::MAX) + 20;
        let content = (0..oversized_rows)
            .map(|index| format!("{:02}", index % 100))
            .collect::<Vec<_>>()
            .join(" ");
        let oversized = Line::from(content);
        let estimated_rows = oversized.width().div_ceil(usize::from(width));
        let actual_rows = wrapped_line_count(&oversized, width);
        assert!(
            actual_rows > estimated_rows,
            "word wrapping must exceed the display-width estimate"
        );
        let total = actual_rows + 1;
        let bottom = total.saturating_sub(viewport_height);
        assert_eq!(bottom, oversized_rows - 3);
        assert!(bottom > usize::from(u16::MAX));

        let mut lines = vec![oversized, Line::from("end")];
        let (window, offset) = transcript_window(&mut lines, width, bottom, viewport_height);

        assert_eq!(offset, 0);
        assert_eq!(
            plain_line_text(&window),
            vec![
                "52".to_owned(),
                "53".to_owned(),
                "54".to_owned(),
                "end".to_owned(),
            ]
        );
        let rendered_rows = Paragraph::new(Text::from(window))
            .wrap(Wrap { trim: false })
            .line_count(width);
        assert_eq!(rendered_rows, viewport_height);
    }

    #[test]
    fn word_wrap_line_matches_ratatui_wrapped_line_count_on_edge_cases() {
        let samples = [
            "",
            "    ",
            "abcd efgh",
            "ab   cd   ef",
            "alpha beta  gamma   delta",
            "hello \u{4e2d}\u{6587} world",
            "\u{4e2d}\u{6587}\u{65e5}\u{672c}\u{8a9e}",
            "abcdefghijklmno",
        ];
        for width in [4_u16, 5, 8, 12] {
            for sample in samples {
                let line = Line::from(sample);
                assert_eq!(
                    word_wrap_line(&line, width).len(),
                    wrapped_line_count(&line, width),
                    "width={width} sample={sample:?}"
                );
            }
        }
    }

    #[test]
    #[allow(clippy::cast_lossless)]
    fn resize_restores_an_earlier_virtual_history_message_and_its_row() {
        let mut state = test_state();
        state.show_sidebar = false;
        for index in 0..24 {
            state.transcript.push(TranscriptEntry::User {
                content: format!("earlier message {index:02} with enough words to wrap"),
                timestamp: OffsetDateTime::UNIX_EPOCH,
            });
        }
        prepare_frame(&mut state, 40, 20);
        state.auto_follow = false;
        state.scroll_offset = 19;
        let (old_width, old_height) = state.terminal_transcript_size.unwrap();
        let old_view = UiView::from_state(&state);
        let old_palette = palette_for(&old_view);
        let old_place = {
            let lines = transcript_lines(&old_view, &old_palette, usize::from(old_width));
            let heights = lines
                .iter()
                .map(|line| wrapped_line_count(line, old_width))
                .collect::<Vec<_>>();
            crate::reading_place::capture_reading_place(
                &heights,
                usize::from(old_height),
                state.scroll_offset,
            )
            .unwrap()
        };

        prepare_frame(&mut state, 24, 18);

        let (new_width, new_height) = state.terminal_transcript_size.unwrap();
        let new_view = UiView::from_state(&state);
        let new_palette = palette_for(&new_view);
        let new_lines = transcript_lines(&new_view, &new_palette, usize::from(new_width));
        let new_heights = new_lines
            .iter()
            .map(|line| wrapped_line_count(line, new_width))
            .collect::<Vec<_>>();
        let restored = crate::reading_place::capture_reading_place(
            &new_heights,
            usize::from(new_height),
            state.scroll_offset,
        )
        .unwrap();
        assert_eq!(restored.line_index, old_place.line_index);
        let expected_offset = (old_place.line_offset as u128)
            .saturating_mul(restored.old_line_height as u128)
            .saturating_add((old_place.old_line_height / 2) as u128)
            / old_place.old_line_height as u128;
        assert_eq!(restored.line_offset as u128, expected_offset);
    }

    #[test]
    fn bottom_follow_and_streaming_resize_behavior_stay_unchanged() {
        let mut state = test_state();
        state.auto_follow = true;
        prepare_frame(&mut state, 40, 20);
        prepare_frame(&mut state, 24, 18);
        assert_eq!(state.scroll_offset, 0);

        state.auto_follow = false;
        state.scroll_offset = 11;
        state.is_busy = true;
        prepare_frame(&mut state, 60, 22);
        assert_eq!(state.scroll_offset, 11);
    }
}
