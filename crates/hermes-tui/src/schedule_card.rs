//! Selection, copy, and layout for a schedule approval card.
//!
//! A model may propose several jobs in one turn. The card keeps every job
//! checked by default; digits toggle one job at a time, jobs beyond one screen
//! are paged, and an approve with nothing kept is answered as a deny. The
//! renderer mirrors the classic approval panel's row budget so choices never
//! scroll off a short terminal, and every checklist row is clipped to the
//! measured panel width instead of wrapping under the pager hint.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// Digits 1-9 address at most nine jobs on one page; `0` turns the page.
pub const JOBS_PAGE: usize = 9;

/// Ordinary number of proposed jobs in one turn.
pub const MAX_PROPOSED_JOBS: usize = 10;

/// Safety ceiling for a card assembled from a wire payload.
const MAX_BATCH_JOBS: usize = 100;

/// Singular schedule-card title.
pub const SINGLE_TITLE: &str = "Schedule this job?";
/// Plural schedule-card title prefix.
pub const BATCH_TITLE_PREFIX: &str = "Schedule these ";
/// Edit schedule-card title.
pub const EDIT_TITLE: &str = "Change this job?";
/// Neutral expiry copy for a job card, which never ran a command.
pub const SCHEDULE_EXPIRED_TEXT: &str =
    "⚠️ Approval expired (agent is no longer waiting). Ask the agent to try again.";
/// Command-card expiry copy.
pub const COMMAND_EXPIRED_TEXT: &str = "⌛ Approval expired - the command was not run (it already timed out or was resolved elsewhere).";
/// Single-job timeout copy.
pub const SCHEDULE_TIMEOUT_TEXT: &str = "⏱ Timeout - the job was not created.";
/// Batched timeout copy.
pub const SCHEDULE_BATCH_TIMEOUT_TEXT: &str = "⏱ Timeout - the jobs were not created.";
/// Edit timeout copy.
pub const SCHEDULE_EDIT_TIMEOUT_TEXT: &str = "⏱ Timeout - the job was not changed.";
/// Single-job deny outcome.
pub const SCHEDULE_DENY_TEXT: &str = "denied - the job was not created";
/// Batched deny outcome.
pub const SCHEDULE_BATCH_DENY_TEXT: &str = "denied - the jobs were not created";
/// Edit deny outcome.
pub const SCHEDULE_EDIT_DENY_TEXT: &str = "denied - the job was not changed";
/// Checklist hint when at least one job is kept.
pub const JOBS_TOGGLE_HINT: &str = "Press 1–{last} to keep or drop a job, then choose.";
/// Checklist hint when nothing is kept.
pub const JOBS_NONE_KEPT_HINT: &str = "No job kept: approving now denies them all.";
/// Cut notice when the full text was printed above the panel.
pub const SCHEDULE_TRUNCATED_FULL_ABOVE: &str = "… (full job printed above)";
/// Cut notice when the panel did not print the full text above.
pub const SCHEDULE_TRUNCATED_ENLARGE: &str = "… (make the terminal taller to see the full job)";
/// Characters from which a command always offers "Show full command" and
/// starts collapsed to a few rows.
pub const LONG_COMMAND: usize = 70;
/// The "Show full command" choice label.
pub const APPROVAL_VIEW_LABEL: &str = "Show full command";

/// Why a schedule card was opened.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CardKind {
    /// A command approval.
    Command,
    /// A new scheduled job.
    Schedule,
    /// A new-job card listing several jobs.
    ScheduleBatch,
    /// An edit of a scheduled job.
    ScheduleEdit,
}

impl CardKind {
    /// Whether the card's body is a description rather than a command.
    #[must_use]
    pub const fn body_is_description(self) -> bool {
        matches!(
            self,
            Self::Schedule | Self::ScheduleBatch | Self::ScheduleEdit
        )
    }
}

/// One approval choice on a schedule card.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScheduleChoice {
    /// Allow this one card.
    Once,
    /// Allow new jobs for the rest of the chat.
    Session,
    /// Always allow new jobs for this chat/profile.
    Always,
    /// Refuse the card.
    Deny,
    /// Show the full command and description in the scrollback.
    View,
}

impl ScheduleChoice {
    /// The protocol token carried by an approval answer.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Once => "once",
            Self::Session => "session",
            Self::Always => "always",
            Self::Deny => "deny",
            Self::View => "view",
        }
    }

    /// Parse one protocol token.
    pub fn from_token(token: &str) -> Option<Self> {
        match token.trim().to_ascii_lowercase().as_str() {
            "once" => Some(Self::Once),
            "session" => Some(Self::Session),
            "always" => Some(Self::Always),
            "deny" => Some(Self::Deny),
            "view" => Some(Self::View),
            _ => None,
        }
    }

    /// Whether this token allows the card.
    pub const fn is_approve(self) -> bool {
        matches!(self, Self::Once | Self::Session | Self::Always)
    }

    /// The classic panel's label for this choice.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Once => "Allow",
            Self::Session => "Allow for this chat",
            Self::Always => "Always allow new jobs",
            Self::Deny => "Deny",
            Self::View => APPROVAL_VIEW_LABEL,
        }
    }
}

/// A value that can be used as an approval choice token.
pub trait ScheduleChoiceToken {
    /// Return the protocol token for this choice.
    fn schedule_choice_token(self) -> String;
}

impl ScheduleChoiceToken for ScheduleChoice {
    fn schedule_choice_token(self) -> String {
        self.as_str().to_owned()
    }
}

impl ScheduleChoiceToken for &str {
    fn schedule_choice_token(self) -> String {
        self.to_owned()
    }
}

impl ScheduleChoiceToken for String {
    fn schedule_choice_token(self) -> String {
        self
    }
}

impl ScheduleChoiceToken for &String {
    fn schedule_choice_token(self) -> String {
        self.as_str().to_owned()
    }
}

impl ScheduleChoiceToken for &ScheduleChoice {
    fn schedule_choice_token(self) -> String {
        self.as_str().to_owned()
    }
}

/// One job row on a schedule card.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduleJob {
    /// One-based card position, stable across pages.
    pub index: usize,
    /// Human-readable job name.
    pub name: String,
    /// One-paragraph description shown in the full text.
    pub summary: String,
}

/// Compatibility name for one row of a batched approval card.
pub type BatchJob = ScheduleJob;

impl ScheduleJob {
    /// Construct a sanitized job row.
    pub fn new(
        index: usize,
        name: impl Into<String>,
        summary: impl Into<String>,
    ) -> Result<Self, ScheduleCardError> {
        if index == 0 {
            return Err(ScheduleCardError::InvalidJobIndex);
        }
        let name: String = name.into();
        let summary: String = summary.into();
        Ok(Self {
            index,
            name: sanitize_card_text(&name),
            summary: sanitize_card_text(&summary),
        })
    }

    /// Parse one `{index, name, summary}` wire row, dropping invalid entries.
    pub fn parse_wire(value: &Value) -> Option<Self> {
        let object = value.as_object()?;
        let index = usize::try_from(object.get("index")?.as_u64()?).ok()?;
        if index == 0 {
            return None;
        }
        let name = object
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let summary = object
            .get("summary")
            .and_then(Value::as_str)
            .filter(|summary| !summary.is_empty())
            .unwrap_or(name);
        Self::new(index, name, summary).ok()
    }

    /// The checklist row's one-line label: name first, then summary.
    pub fn label(&self) -> String {
        let preferred = if self.name.is_empty() {
            self.summary.as_str()
        } else {
            self.name.as_str()
        };
        sanitize_card_text(preferred)
            .split('\n')
            .next()
            .map_or_else(String::new, str::to_owned)
    }

    /// The full `N. summary` line used in the card's text.
    pub fn full_text(&self) -> String {
        format!("{}. {}", self.index, sanitize_card_text(&self.summary))
    }
}

/// Parse every valid job row from a wire array, rejecting duplicate indices.
pub fn parse_wire_jobs(raw: &Value) -> Vec<ScheduleJob> {
    let Some(rows) = raw.as_array() else {
        return Vec::new();
    };
    let mut seen = BTreeSet::new();
    rows.iter()
        .filter_map(ScheduleJob::parse_wire)
        .filter(|job| seen.insert(job.index))
        .collect()
}

/// The jobs of a batched card from a wire payload.
///
/// Fewer than two valid rows is a plain one-job card, matching the UI helper.
pub fn approval_jobs(raw: &Value) -> Option<Vec<ScheduleJob>> {
    let jobs = parse_wire_jobs(raw);
    (jobs.len() >= 2).then_some(jobs)
}

/// A validation failure while constructing a schedule card.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ScheduleCardError {
    /// A card must list at least one job.
    #[error("a schedule card needs at least one job")]
    Empty,
    /// A batched card must list at least two jobs.
    #[error("a batch schedule card needs at least two jobs")]
    InvalidBatchSize,
    /// An edit card must list exactly one job.
    #[error("an edit schedule card needs exactly one job")]
    InvalidEditSize,
    /// The card exceeds the hard wire-payload ceiling.
    #[error("a schedule card can list at most {0} jobs")]
    TooMany(usize),
    /// A job index was zero or appeared twice.
    #[error("schedule-card job indices must be positive and unique")]
    InvalidJobIndex,
}

/// The checkbox selection and paging state of a schedule card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduleCard {
    /// Whether this is a create or edit card.
    pub kind: CardKind,
    /// The full description, including the job list and the user's reason.
    pub description: String,
    /// Jobs in card order.
    pub jobs: Vec<ScheduleJob>,
    /// Choices offered by the card.
    pub choices: Vec<ScheduleChoice>,
    /// A job Hermes suggested: a message typed over the card is sent instead
    /// of answering it. Required cards (commands, jobs that act outward,
    /// edits) keep their keys.
    pub optional: bool,
    /// Highlighted choice.
    pub selected: usize,
    /// Current checklist page when the card pages.
    pub page: usize,
    /// Most recent page size chosen by the row-fitting layout.
    pub page_size: usize,
    /// Whether this card's full text was printed to scrollback first.
    pub body_printed: bool,
    /// Whether "Show full command" was chosen, so the full text renders in
    /// the panel and the choice is not offered again.
    pub show_full: bool,
    kept: BTreeSet<usize>,
}

impl ScheduleCard {
    /// Construct a new-job card with every job checked.
    pub fn new(
        description: impl Into<String>,
        jobs: Vec<ScheduleJob>,
    ) -> Result<Self, ScheduleCardError> {
        Self::build(CardKind::Schedule, &description.into(), jobs)
    }

    /// Construct a batched new-job card with every job checked.
    ///
    /// The card requires at least two jobs; use [`Self::new`] for one.
    pub fn new_batch(
        description: impl Into<String>,
        jobs: Vec<ScheduleJob>,
    ) -> Result<Self, ScheduleCardError> {
        if jobs.len() < 2 {
            return Err(ScheduleCardError::InvalidBatchSize);
        }
        Self::build(CardKind::ScheduleBatch, &description.into(), jobs)
    }

    /// Construct an edit card with every job checked.
    ///
    /// An edit always names exactly one existing job.
    pub fn new_edit(
        description: impl Into<String>,
        jobs: Vec<ScheduleJob>,
    ) -> Result<Self, ScheduleCardError> {
        if jobs.len() != 1 {
            return Err(ScheduleCardError::InvalidEditSize);
        }
        Self::build(CardKind::ScheduleEdit, &description.into(), jobs)
    }

    /// Construct a card from jobs alone, with a description derived from them.
    pub fn from_jobs(jobs: Vec<ScheduleJob>) -> Result<Self, ScheduleCardError> {
        let description = match jobs.as_slice() {
            [] => String::new(),
            [job] => format!("Schedule {}", job.summary),
            many => {
                let mut lines = vec![format!("Schedule these {} jobs:", many.len())];
                lines.extend(many.iter().map(ScheduleJob::full_text));
                lines.join("\n")
            }
        };
        Self::new(description, jobs)
    }

    /// Attach or replace the card description.
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.set_description(description);
        self
    }

    /// Attach or replace the card description in place.
    pub fn set_description(&mut self, description: impl Into<String>) {
        let description: String = description.into();
        self.description = sanitize_card_text(&description);
    }

    /// Mark (or unmark) the card as a job suggestion.
    ///
    /// A suggestion card lets the person's typing dismiss it (nothing saved)
    /// and send the message as usual, so no key press can allow a job the
    /// person never chose. Required cards keep their keys.
    pub fn with_optional(mut self, optional: bool) -> Self {
        self.optional = optional;
        self
    }

    /// Mark (or unmark) the card as a job suggestion in place.
    pub fn set_optional(&mut self, optional: bool) {
        self.optional = optional;
    }

    /// Whether typing a message over this card dismisses it instead of
    /// answering.
    #[must_use]
    pub fn is_optional(&self) -> bool {
        self.optional
    }

    /// Whether one typed key over this card opens a message instead of
    /// answering it: the key is the person's own words, so it is sent as the
    /// message and nothing is saved. Digits and `v` still answer and page the
    /// card.
    #[must_use]
    pub fn key_starts_message(&self, key: &str) -> bool {
        self.optional && starts_message(key)
    }

    /// The choice the card opens with its cursor on.
    ///
    /// The cursor starts on the first choice; on an optional card opened
    /// while the composer already held unsent text, it starts on Deny, so the
    /// Enter that sends the draft never allows a job the person did not
    /// choose.
    #[must_use]
    pub fn initial_selection(&self, drafting: bool) -> ScheduleChoice {
        if self.optional
            && drafting
            && self
                .choices
                .iter()
                .any(|choice| matches!(choice, ScheduleChoice::Deny))
        {
            return ScheduleChoice::Deny;
        }
        self.choices
            .first()
            .copied()
            .unwrap_or(ScheduleChoice::Deny)
    }

    /// Whether a typed message over this card is the person's own words, so
    /// answering is optional: the text goes to the message box, digits and all.
    ///
    /// Recognition is the card's own suggestion marking, or - for a gateway
    /// that predates it - a schedule card offering "allow for this chat",
    /// which only Hermes's own suggestions do. A required card (a job that
    /// acts outward, an edit, a command) is never typed past.
    #[must_use]
    pub fn typing_past_suggestion(&self, typed: &str) -> bool {
        typing_past_suggestion(
            self.optional,
            self.kind == CardKind::Schedule || self.kind == CardKind::ScheduleBatch,
            self.choices
                .iter()
                .any(|choice| matches!(choice, ScheduleChoice::Session)),
            typed,
        )
    }

    /// Build a card from a wire job array, or `None` when it names no valid jobs
    /// or violates the card kind's required job count.
    pub fn from_wire(description: impl Into<String>, raw: &Value, kind: CardKind) -> Option<Self> {
        let jobs = parse_wire_jobs(raw);
        if jobs.is_empty() {
            return None;
        }
        let description = description.into();
        match kind {
            CardKind::ScheduleEdit => Self::new_edit(description, jobs).ok(),
            CardKind::ScheduleBatch => Self::new_batch(description, jobs).ok(),
            CardKind::Command | CardKind::Schedule => Self::new(description, jobs).ok(),
        }
    }

    fn build(
        kind: CardKind,
        description: &str,
        jobs: Vec<ScheduleJob>,
    ) -> Result<Self, ScheduleCardError> {
        if jobs.is_empty() {
            return Err(ScheduleCardError::Empty);
        }
        if jobs.len() > MAX_BATCH_JOBS {
            return Err(ScheduleCardError::TooMany(MAX_BATCH_JOBS));
        }
        let mut seen = BTreeSet::new();
        for job in &jobs {
            if job.index == 0 || !seen.insert(job.index) {
                return Err(ScheduleCardError::InvalidJobIndex);
            }
        }
        let kept = jobs.iter().map(|job| job.index).collect();
        let choices = if kind == CardKind::ScheduleEdit {
            vec![ScheduleChoice::Once, ScheduleChoice::Deny]
        } else {
            vec![
                ScheduleChoice::Once,
                ScheduleChoice::Session,
                ScheduleChoice::Always,
                ScheduleChoice::Deny,
            ]
        };
        Ok(Self {
            kind,
            description: sanitize_card_text(description),
            jobs,
            choices,
            optional: false,
            selected: 0,
            page: 0,
            page_size: 0,
            body_printed: false,
            show_full: false,
            kept,
        })
    }

    /// Number of jobs on the card.
    pub fn job_count(&self) -> usize {
        self.jobs.len()
    }

    /// Number of jobs currently checked.
    pub fn kept_count(&self) -> usize {
        self.kept.len()
    }

    /// Whether one job is checked.
    pub fn is_kept(&self, index: usize) -> bool {
        self.kept.contains(&index)
    }

    /// Every checked job, in ascending card-index order.
    pub fn kept_job_ids(&self) -> Vec<usize> {
        self.kept.iter().copied().collect()
    }

    /// Toggle one presented job. Returns false for an index not on the card.
    pub fn toggle_job(&mut self, index: usize) -> bool {
        if !self.jobs.iter().any(|job| job.index == index) {
            return false;
        }
        if !self.kept.remove(&index) {
            self.kept.insert(index);
        }
        true
    }

    /// Apply a digit key to the checklist: 1-9 toggles that row of the page
    /// shown, and 0 turns the page when the card pages.
    pub fn toggle_page_digit(&mut self, key: usize) -> bool {
        if key == 0 {
            let size = if self.page_size == 0 {
                JOBS_PAGE
            } else {
                self.page_size
            };
            let pages = self.jobs.len().div_ceil(size.max(1));
            if pages <= 1 {
                return false;
            }
            self.next_page();
            return true;
        }
        if key > JOBS_PAGE {
            return false;
        }
        let size = if self.page_size == 0 {
            JOBS_PAGE
        } else {
            self.page_size
        };
        let index = match jobs_page(&self.jobs, self.page, size).get(key - 1) {
            Some(job) => job.index,
            None => return false,
        };
        self.toggle_job(index)
    }

    /// Apply a zero-based row position to the checklist page.
    pub fn toggle_page_index(&mut self, index: usize) -> bool {
        self.toggle_page_digit(index.saturating_add(1))
    }

    /// Apply a zero-based `0`-`9` digit event: `0`-`8` toggle a shown row,
    /// and `9` turns the page.
    pub fn handle_digit(&mut self, index: usize) -> bool {
        match index {
            0..=8 => self.toggle_page_index(index),
            9 => self.toggle_page_digit(0),
            _ => false,
        }
    }

    /// Check every presented job.
    pub fn select_all(&mut self) {
        self.kept = self.jobs.iter().map(|job| job.index).collect();
    }

    /// Uncheck every presented job. Approving afterwards declines the card.
    pub fn clear_selection(&mut self) {
        self.kept.clear();
    }

    /// Highlight a choice. Returns false when the position is not offered.
    pub fn select_choice(&mut self, position: usize) -> bool {
        if position >= self.choices.len() {
            return false;
        }
        self.selected = position;
        true
    }

    /// The currently highlighted choice.
    pub fn selected_choice(&self) -> Option<ScheduleChoice> {
        self.choices.get(self.selected).copied()
    }

    /// Set whether the full card text was printed above the panel.
    pub fn set_body_printed(&mut self, printed: bool) {
        self.body_printed = printed;
    }

    /// Set whether "Show full command" was chosen.
    ///
    /// Once chosen, the full text renders in the panel and the choice is not
    /// offered again.
    pub fn set_show_full(&mut self, show_full: bool) {
        self.show_full = show_full;
        if show_full {
            self.choices
                .retain(|choice| !matches!(choice, ScheduleChoice::View));
        }
    }

    /// Mark the current page as the next one.
    pub fn next_page(&mut self) {
        let size = if self.page_size == 0 {
            JOBS_PAGE
        } else {
            self.page_size
        };
        let pages = self.jobs.len().div_ceil(size.max(1));
        if pages > 1 {
            self.page = self.page.saturating_add(1) % pages;
        }
    }

    /// Singular or plural card title.
    pub fn title(&self) -> String {
        match self.kind {
            CardKind::ScheduleEdit => EDIT_TITLE.to_owned(),
            CardKind::Schedule | CardKind::ScheduleBatch | CardKind::Command
                if self.jobs.len() == 1 =>
            {
                SINGLE_TITLE.to_owned()
            }
            CardKind::Schedule | CardKind::ScheduleBatch | CardKind::Command => {
                format!("{BATCH_TITLE_PREFIX}{} jobs?", self.jobs.len())
            }
        }
    }

    /// The card title with the icon used by a rendered panel.
    pub fn display_title(&self) -> String {
        let icon = if self.kind == CardKind::Command {
            "⚠"
        } else {
            "⏰"
        };
        format!("{icon}  {}", self.title())
    }

    /// Compute the classic approval-panel layout for `available_rows`.
    pub fn layout(&mut self, available_rows: usize, terminal_cols: usize) -> ApprovalPanelLayout {
        if self.jobs.len() == 1 {
            return self.layout_single(available_rows, terminal_cols);
        }
        let title = self.display_title();
        let (header, full) = batch_full_text(&self.description, &self.jobs);
        let labels: Vec<String> = self
            .choices
            .iter()
            .enumerate()
            .map(|(position, choice)| {
                format!(
                    "{} {}",
                    if position == self.selected {
                        '❯'
                    } else {
                        ' '
                    },
                    choice.label()
                )
            })
            .collect();
        let mut width_probe = Vec::with_capacity(labels.len().saturating_add(self.jobs.len()));
        width_probe.extend(labels.iter().cloned());
        if !header.is_empty() {
            width_probe.push(header.clone());
        }
        width_probe.extend(
            self.jobs
                .iter()
                .map(|job| format!("[x] {}: {}. {}", JOBS_PAGE, job.index, job.label())),
        );
        let box_width = panel_box_width(
            &title,
            width_probe.iter().map(String::as_str),
            terminal_cols,
        );
        let width = box_width.saturating_sub(2).max(8);
        let choice_rows = wrap_rows(&labels, width, "    ");
        let head_rows = if header.is_empty() {
            Vec::new()
        } else {
            wrap_panel_text(&header, width, "")
        };

        let budget = FitBudget {
            available: available_rows,
            chrome: 5,
            head_rows: &head_rows,
            choice_rows: &choice_rows,
        };
        let (mut size, mut rows, mut hint) =
            fit_batch_page(&self.jobs, &self.kept, self.page, width, &budget);
        let mut compact = false;
        if size < JOBS_PAGE.min(self.jobs.len()) {
            compact = true;
            let compact_budget = FitBudget {
                chrome: 3,
                ..budget
            };
            (size, rows, hint) =
                fit_batch_page(&self.jobs, &self.kept, self.page, width, &compact_budget);
        }

        if self.page_size > 0 && self.page_size != size {
            let first = jobs_page(&self.jobs, self.page, self.page_size)
                .first()
                .map(|job| job.index);
            if let Some(first) = first
                && let Some(position) = self.jobs.iter().position(|job| job.index == first)
            {
                self.page = position / size.max(1);
            }
            let (new_rows, new_hint) =
                batch_checklist(&self.jobs, &self.kept, self.page, size, width);
            rows = new_rows;
            hint = new_hint;
        }
        self.page_size = size;

        let mut body = head_rows;
        body.extend(rows);
        body.extend(wrap_panel_text(&hint, width, ""));
        let chrome = if compact { 3 } else { 5 };
        let room = available_rows
            .saturating_sub(chrome)
            .saturating_sub(body.len())
            .saturating_sub(choice_rows.len());
        let full_rows = if full.is_empty() {
            Vec::new()
        } else {
            wrap_panel_text(&full, width, "")
        };
        let body_cut = full_rows.len() > room;
        if !body_cut {
            body.extend(full_rows);
        } else if room > 0 {
            let notice = if self.body_printed {
                SCHEDULE_TRUNCATED_FULL_ABOVE
            } else {
                SCHEDULE_TRUNCATED_ENLARGE
            };
            body.extend(wrap_panel_text(notice, width, "").into_iter().take(room));
        }

        ApprovalPanelLayout {
            title,
            box_width,
            body_rows: body,
            choice_rows,
            description_rows: Vec::new(),
            compact,
            body_cut,
            description_cut: body_cut,
            top_note: String::new(),
        }
    }

    fn layout_single(
        &mut self,
        available_rows: usize,
        terminal_cols: usize,
    ) -> ApprovalPanelLayout {
        let title = self.display_title();
        let description = sanitize_card_text(&self.description);
        let labels: Vec<String> = self
            .choices
            .iter()
            .enumerate()
            .map(|(position, choice)| {
                format!(
                    "{} {}",
                    if position == self.selected {
                        '❯'
                    } else {
                        ' '
                    },
                    choice.label()
                )
            })
            .collect();
        let mut preview = wrap_panel_text(&description, 60, "");
        preview.extend(
            wrap_rows(&labels, 60, "    ")
                .into_iter()
                .map(|(_, row)| row),
        );
        let box_width = panel_box_width(&title, preview.iter().map(String::as_str), terminal_cols);
        let width = box_width.saturating_sub(2).max(8);
        let choice_rows = wrap_rows(&labels, width, "    ");
        let body_rows = wrap_panel_text(&description, width, "");
        let compact = 5usize
            .saturating_add(body_rows.len())
            .saturating_add(choice_rows.len())
            > available_rows;
        let chrome = if compact { 3 } else { 5 };
        let max_body_rows = available_rows
            .saturating_sub(chrome)
            .saturating_sub(choice_rows.len())
            .max(1);
        let body_cut = body_rows.len() > max_body_rows;
        let notice = if self.body_printed {
            SCHEDULE_TRUNCATED_FULL_ABOVE
        } else {
            SCHEDULE_TRUNCATED_ENLARGE
        };
        // A cut description always says so: when the one body row the panel
        // leaves cannot hold the notice, the note goes into the top border,
        // which costs no row.
        let top_note = if body_cut && max_body_rows == 1 {
            let notice_rows = wrap_panel_text(notice, width, "");
            if notice_rows.len() > 1 {
                clip_display_width(notice, width.saturating_sub(1))
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        let body = if body_cut {
            let keep = if max_body_rows > 1 {
                max_body_rows - 1
            } else {
                1
            };
            let mut emitted = body_rows.into_iter().take(keep).collect::<Vec<_>>();
            emitted.extend(wrap_panel_text(notice, width, ""));
            emitted
        } else {
            body_rows
        };
        self.page_size = 1;
        ApprovalPanelLayout {
            title,
            box_width,
            body_rows: body,
            choice_rows,
            description_rows: Vec::new(),
            compact,
            body_cut,
            description_cut: body_cut,
            top_note,
        }
    }

    /// Render the title, body, and choices as plain panel lines.
    pub fn render_lines(&mut self, available_rows: usize, terminal_cols: usize) -> Vec<String> {
        let layout = self.layout(available_rows, terminal_cols);
        let title = if layout.top_note.is_empty() {
            layout.title
        } else {
            format!(
                "{title} {note}",
                title = layout.title,
                note = layout.top_note
            )
        };
        let mut lines = vec![title];
        if !layout.compact {
            lines.push(String::new());
        }
        lines.extend(layout.body_rows);
        if !layout.compact {
            lines.push(String::new());
        }
        lines.extend(layout.choice_rows.into_iter().map(|(_, row)| row));
        if !layout.description_rows.is_empty() {
            if !layout.compact {
                lines.push(String::new());
            }
            lines.extend(layout.description_rows);
        }
        lines
    }

    /// Build the canonical answer for `choice` from the current checkboxes.
    pub fn approval_answer<C: ScheduleChoiceToken>(&self, choice: C) -> ScheduleApprovalAnswer {
        let token = choice.schedule_choice_token();
        build_schedule_approval_answer(&token, self.kept_job_ids())
    }

    /// What the human-readable outcome says about this card's answer.
    pub fn outcome_label<C: ScheduleChoiceToken>(&self, choice: C) -> String {
        let token = choice.schedule_choice_token();
        let Some(choice) = ScheduleChoice::from_token(&token) else {
            return token;
        };
        outcome_wording(
            self.kind,
            choice,
            self.jobs.len() > 1,
            self.kept.len(),
            self.jobs.len(),
        )
    }

    /// Expiry copy for this card's kind.
    pub fn expiry_text(&self) -> &'static str {
        approval_expired_text(self.kind)
    }

    /// Timeout copy for this card's kind and batch size.
    pub fn timeout_text(&self) -> &'static str {
        timeout_wording(self.kind, self.jobs.len() > 1)
    }
}

/// Compute a schedule card's panel layout for the rows a terminal leaves it.
pub fn approval_panel_layout(
    card: &mut ScheduleCard,
    available_rows: usize,
    terminal_cols: usize,
) -> ApprovalPanelLayout {
    card.layout(available_rows, terminal_cols)
}

/// The panel's layout, on opening and on every redraw.
///
/// The first time a card's text does not fit (many lines, a long description,
/// a window made smaller) it gains "Show full command". That choice goes last
/// and stays when the window grows again, so no key ever changes its meaning;
/// once used it is not offered again.
pub fn fit_approval_panel(
    card: &mut ScheduleCard,
    available_rows: usize,
    terminal_cols: usize,
) -> ApprovalPanelLayout {
    let layout = card.layout(available_rows, terminal_cols);
    if (layout.body_cut || layout.description_cut)
        && !card
            .choices
            .iter()
            .any(|choice| matches!(choice, ScheduleChoice::View))
        && !card.show_full
        && !card.kind.body_is_description()
    {
        card.choices.push(ScheduleChoice::View);
        return card.layout(available_rows, terminal_cols);
    }
    layout
}

/// "Show full command": the whole command and description to the scrollback,
/// where the terminal can scroll them. The panel keeps its fixed row budget.
///
/// Escaped like every approval surface, so a raw escape or bidi character
/// cannot recolour, reorder, or hide part of it.
#[must_use]
pub fn format_full_approval_text(card: &ScheduleCard) -> String {
    let command = sanitize_card_text(&card.description);
    let mut parts = vec![format!("{title}\n{command}", title = card.display_title())];
    if card.jobs.len() > 1 {
        let (header, rest) = batch_full_text(&card.description, &card.jobs);
        let text = if rest.is_empty() {
            header
        } else if header.is_empty() {
            rest
        } else {
            format!("{header}\n{rest}")
        };
        parts.push(fenced_preview(&text));
    }
    parts.join("\n\n")
}

/// Render a schedule card as plain panel lines.
pub fn render_schedule_card(
    card: &mut ScheduleCard,
    available_rows: usize,
    terminal_cols: usize,
) -> Vec<String> {
    card.render_lines(available_rows, terminal_cols)
}

/// Plain rows produced for one approval panel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApprovalPanelLayout {
    /// Panel title.
    pub title: String,
    /// Outer width including borders.
    pub box_width: usize,
    /// Job checklist, hint, and full-text rows.
    pub body_rows: Vec<String>,
    /// `(choice index, wrapped label)` rows.
    pub choice_rows: Vec<(usize, String)>,
    /// Remaining description rows; schedule cards render full text in the body.
    pub description_rows: Vec<String>,
    /// Whether the chrome dropped its separator blanks.
    pub compact: bool,
    /// Whether the full text did not fit and was replaced by a cut notice.
    pub body_cut: bool,
    /// Whether the description needs more rows than normal spacing leaves it.
    pub description_cut: bool,
    /// Shown in the top border when the rows have no room to say the
    /// description was cut.
    pub top_note: String,
}

/// Build the canonical approval answer carrying only the kept 1-based jobs.
///
/// An approve with an empty selection is a deny: an empty `include` would save
/// nothing while claiming the card was allowed, while an absent include would
/// keep every job. A deny never carries an include.
pub fn build_schedule_approval_answer(
    choice: &str,
    kept_job_ids: impl AsRef<[usize]>,
) -> ScheduleApprovalAnswer {
    let normalized_choice = choice.trim().to_ascii_lowercase();
    let choice = if normalized_choice.is_empty() {
        "deny".to_owned()
    } else {
        normalized_choice
    };
    let approving = matches!(choice.as_str(), "once" | "session" | "always");
    let mut kept: Vec<usize> = kept_job_ids
        .as_ref()
        .iter()
        .copied()
        .filter(|index| *index > 0)
        .collect();
    kept.sort_unstable();
    kept.dedup();
    if approving && kept.is_empty() {
        return ScheduleApprovalAnswer {
            choice: "deny".to_owned(),
            include: None,
        };
    }
    ScheduleApprovalAnswer {
        choice,
        include: approving.then_some(kept),
    }
}

/// The canonical approval answer frame for a schedule card.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduleApprovalAnswer {
    /// Protocol choice (`once`, `session`, `always`, `deny`).
    pub choice: String,
    /// Kept one-based job indices; omitted for deny.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include: Option<Vec<usize>>,
}

impl ScheduleApprovalAnswer {
    /// The included job indices, or an empty slice for deny.
    pub fn kept_job_ids(&self) -> &[usize] {
        self.include.as_deref().unwrap_or_default()
    }

    /// Whether this answer declines the card.
    pub fn is_deny(&self) -> bool {
        self.choice == "deny"
    }
}

/// The paged subset of jobs a batched card's digits address.
pub fn jobs_page(jobs: &[ScheduleJob], page: usize, size: usize) -> &[ScheduleJob] {
    if jobs.is_empty() {
        return &[];
    }
    let size = size.clamp(1, JOBS_PAGE);
    let pages = jobs.len().div_ceil(size);
    let start = (page % pages).saturating_mul(size);
    let end = start.saturating_add(size).min(jobs.len());
    jobs.get(start..end).unwrap_or(&[])
}

/// `(rows, hint)` for one checklist page.
///
/// Each row is clipped to `width` terminal cells with its checkbox and number,
/// so it never wraps; when the card pages, the hint leads with the `0` page turn.
pub fn batch_checklist(
    jobs: &[ScheduleJob],
    kept: &BTreeSet<usize>,
    page: usize,
    size: usize,
    width: usize,
) -> (Vec<String>, String) {
    let shown = jobs_page(jobs, page, size);
    let paged = shown.len() < jobs.len();
    let rows = shown
        .iter()
        .enumerate()
        .map(|(offset, job)| {
            let digit = offset.saturating_add(1);
            let number_key = if paged {
                format!("{digit}: ")
            } else {
                String::new()
            };
            let checkbox = if kept.contains(&job.index) { 'x' } else { ' ' };
            clip_display_width(
                &format!("[{checkbox}] {number_key}{}. {}", job.index, job.label()),
                width,
            )
        })
        .collect::<Vec<_>>();
    let mut hint = if kept.is_empty() {
        JOBS_NONE_KEPT_HINT.to_owned()
    } else {
        JOBS_TOGGLE_HINT.replace("{last}", &shown.len().to_string())
    };
    if paged && let (Some(first), Some(last)) = (shown.first(), shown.last()) {
        let next = jobs_page(jobs, page.saturating_add(1), size);
        if let (Some(next_first), Some(next_last)) = (next.first(), next.last()) {
            hint = format!(
                "[{}–{} / {}]  0 ⇒ {}–{}  {hint}",
                first.index,
                last.index,
                jobs.len(),
                next_first.index,
                next_last.index
            );
        }
    }
    (rows, hint)
}

/// Split a card description into its header and full text, removing each job's
/// listed summary once so a multi-line task is not shown twice.
pub fn batch_full_text(description: &str, jobs: &[ScheduleJob]) -> (String, String) {
    let description = sanitize_card_text(description);
    let (header, body) = description
        .split_once('\n')
        .map_or((description.as_str(), ""), |(header, body)| (header, body));
    let listed = jobs.iter().map(ScheduleJob::full_text).collect::<Vec<_>>();
    let mut rest = format!("\n{body}\n");
    for text in &listed {
        rest = rest.replacen(&format!("\n{text}\n"), "\n", 1);
    }
    let rest = rest.trim_matches('\n');
    let mut parts = listed;
    if !rest.is_empty() {
        parts.push(rest.to_owned());
    }
    (header.to_owned(), parts.join("\n"))
}

/// The fence a block of prose needs so no backtick run inside can close it.
pub fn code_fence(text: &str) -> String {
    let mut longest: usize = 0;
    let mut current: usize = 0;
    for ch in text.chars() {
        if ch == '`' {
            current += 1;
            longest = longest.max(current);
        } else {
            current = 0;
        }
    }
    "`".repeat(3.max(longest.saturating_add(1)))
}

/// Sanitize text and wrap it in a fence sized to its content.
pub fn fenced_preview(text: &str) -> String {
    let text = sanitize_card_text(text);
    let fence = code_fence(&text);
    format!("{fence}\n{text}\n{fence}")
}

/// Fenced text for a complete batched card, with each job listed once.
pub fn fenced_full_text(description: &str, jobs: &[ScheduleJob]) -> String {
    let (header, rest) = batch_full_text(description, jobs);
    let text = if rest.is_empty() {
        header
    } else if header.is_empty() {
        rest
    } else {
        format!("{header}\n{rest}")
    };
    fenced_preview(&text)
}

/// Split a full job text into fixed-fence blocks without losing any content.
///
/// Most chat formatters and splitters know only the triple-backtick fence, so
/// each run of three or more backticks is split with U+200C. The character is
/// invisible, and removing it reconstructs the exact original text.
pub fn fenced_platform_blocks(text: &str, max_chars: usize) -> Vec<String> {
    let text = sanitize_card_text(text);
    let max_chars = max_chars.max(1);
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return vec!["```\n\n```".to_owned()];
    }
    chars
        .chunks(max_chars)
        .map(|chunk| {
            let body: String = chunk.iter().copied().collect();
            let protected = protect_backtick_runs(&body);
            format!("```\n{protected}\n```")
        })
        .collect()
}

/// Separate runs of three or more backticks with U+200C.
pub fn protect_backtick_runs(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut run = 0;
    for ch in text.chars() {
        if ch == '`' {
            run += 1;
            continue;
        }
        push_backtick_run(&mut output, run);
        run = 0;
        output.push(ch);
    }
    push_backtick_run(&mut output, run);
    output
}

fn push_backtick_run(output: &mut String, run: usize) {
    if run == 0 {
        return;
    }
    if run < 3 {
        output.push_str(&"`".repeat(run));
        return;
    }
    for position in 0..run {
        if position > 0 {
            output.push('\u{200C}');
        }
        output.push('`');
    }
}

/// Expiry copy for a card kind; a schedule card never claims a command ran.
pub fn approval_expired_text(kind: CardKind) -> &'static str {
    match kind {
        CardKind::Command => COMMAND_EXPIRED_TEXT,
        CardKind::Schedule | CardKind::ScheduleBatch | CardKind::ScheduleEdit => {
            SCHEDULE_EXPIRED_TEXT
        }
    }
}

/// Alias for [`approval_expired_text`] used by prompt renderers.
pub fn expiry_wording(kind: CardKind) -> &'static str {
    approval_expired_text(kind)
}

/// Timeout copy for a card kind and batch size.
pub fn timeout_wording(kind: CardKind, batch: bool) -> &'static str {
    match kind {
        CardKind::Command => "⏱ Timeout - denying command",
        CardKind::ScheduleBatch => SCHEDULE_BATCH_TIMEOUT_TEXT,
        CardKind::Schedule if batch => SCHEDULE_BATCH_TIMEOUT_TEXT,
        CardKind::Schedule => SCHEDULE_TIMEOUT_TEXT,
        CardKind::ScheduleEdit => SCHEDULE_EDIT_TIMEOUT_TEXT,
    }
}

/// The answer in words, including how many jobs were selected on a batch.
pub fn outcome_wording(
    kind: CardKind,
    choice: ScheduleChoice,
    batch: bool,
    selected: usize,
    total: usize,
) -> String {
    let batch = batch || kind == CardKind::ScheduleBatch;
    let effective = if choice.is_approve() && selected == 0 {
        ScheduleChoice::Deny
    } else {
        choice
    };
    let label = match (kind, effective) {
        (CardKind::ScheduleEdit, ScheduleChoice::Deny) => SCHEDULE_EDIT_DENY_TEXT,
        (
            CardKind::Schedule | CardKind::ScheduleBatch | CardKind::Command,
            ScheduleChoice::Deny,
        ) if batch => SCHEDULE_BATCH_DENY_TEXT,
        (
            CardKind::Schedule | CardKind::ScheduleBatch | CardKind::Command,
            ScheduleChoice::Deny,
        ) => SCHEDULE_DENY_TEXT,
        (_, ScheduleChoice::Once) => "allowed once",
        (_, ScheduleChoice::Session) => "allowed for session",
        (_, ScheduleChoice::Always) => "added to allowlist",
        (_, ScheduleChoice::View) => "full command shown",
    };
    if batch && effective.is_approve() {
        format!("{label} · Selected: {selected}/{total}")
    } else {
        label.to_owned()
    }
}

/// Terminal-cell width of text.
pub fn display_width(text: &str) -> usize {
    UnicodeWidthStr::width(text)
}

/// Clip text to `limit` cells, appending `…` only when something was cut.
pub fn clip_display_width(text: &str, limit: usize) -> String {
    if limit == 0 {
        return String::new();
    }
    if display_width(text) <= limit {
        return text.to_owned();
    }
    let budget = limit.saturating_sub(1);
    let mut output = String::new();
    let mut used: usize = 0;
    for ch in text.chars() {
        let width = UnicodeWidthChar::width(ch).unwrap_or(0);
        if used.saturating_add(width) > budget {
            break;
        }
        output.push(ch);
        used = used.saturating_add(width);
    }
    output.push('…');
    output
}

/// Width of the classic panel, including borders.
pub fn panel_box_width<'a, I>(title: &str, content: I, terminal_cols: usize) -> usize
where
    I: IntoIterator<Item = &'a str>,
{
    let longest = content
        .into_iter()
        .map(display_width)
        .fold(display_width(title), usize::max)
        .max(42);
    let terminal_room = terminal_cols.max(24).saturating_sub(6);
    let inner = longest
        .saturating_add(4)
        .clamp(44, 74)
        .min(terminal_room.max(24));
    inner.saturating_add(2)
}

/// Wrap panel text by terminal cells, preserving source lines and whitespace.
pub fn wrap_panel_text(text: &str, width: usize, subsequent_indent: &str) -> Vec<String> {
    let width = width.max(8);
    let clean = sanitize_card_text(text).replace('\t', "    ");
    let mut rows = Vec::new();
    for line in clean.split('\n') {
        if line.is_empty() {
            rows.push(String::new());
            continue;
        }
        wrap_one_line(line, width, subsequent_indent, &mut rows);
    }
    if rows.is_empty() {
        rows.push(String::new());
    }
    rows
}

fn wrap_one_line(line: &str, width: usize, indent: &str, rows: &mut Vec<String>) {
    let indent_width = display_width(indent);
    let mut row = String::new();
    let mut used: usize = 0;
    for token in line.split_inclusive(char::is_whitespace) {
        let token_width = display_width(token);
        if used.saturating_add(token_width) > width && !row.trim().is_empty() {
            rows.push(std::mem::take(&mut row));
            row.push_str(indent);
            used = indent_width;
        }
        if used.saturating_add(token_width) <= width {
            row.push_str(token);
            used = used.saturating_add(token_width);
            continue;
        }
        for ch in token.chars() {
            let width_for_char = UnicodeWidthChar::width(ch).unwrap_or(0);
            if !row.is_empty() && used.saturating_add(width_for_char) > width {
                rows.push(std::mem::take(&mut row));
                row.push_str(indent);
                used = indent_width;
            }
            row.push(ch);
            used = used.saturating_add(width_for_char);
        }
    }
    if !row.is_empty() {
        rows.push(row);
    } else if rows.is_empty() {
        rows.push(indent.to_owned());
    }
}

fn wrap_rows(items: &[String], width: usize, indent: &str) -> Vec<(usize, String)> {
    items
        .iter()
        .enumerate()
        .flat_map(|(index, item)| {
            wrap_panel_text(item, width, indent)
                .into_iter()
                .map(move |row| (index, row))
        })
        .collect()
}

#[derive(Clone, Copy)]
struct FitBudget<'a> {
    available: usize,
    chrome: usize,
    head_rows: &'a [String],
    choice_rows: &'a [(usize, String)],
}

fn fit_batch_page(
    jobs: &[ScheduleJob],
    kept: &BTreeSet<usize>,
    page: usize,
    width: usize,
    budget: &FitBudget<'_>,
) -> (usize, Vec<String>, String) {
    if jobs.is_empty() {
        return (0, Vec::new(), JOBS_NONE_KEPT_HINT.to_owned());
    }
    let maximum = JOBS_PAGE.min(jobs.len());
    let mut size = maximum;
    for _ in 0..3 {
        let (_, hint) = batch_checklist(jobs, kept, page, size, width);
        let reserved = budget
            .chrome
            .saturating_add(budget.head_rows.len())
            .saturating_add(wrap_panel_text(&hint, width, "").len())
            .saturating_add(budget.choice_rows.len());
        let room = budget.available.saturating_sub(reserved);
        size = room.clamp(1, maximum);
    }
    let (rows, hint) = batch_checklist(jobs, kept, page, size, width);
    (size, rows, hint)
}

/// Whether a message typed over a schedule card is the person's own words, so
/// answering the card is optional.
///
/// `optional` is the gateway's own suggestion marking (a gateway that
/// predates it is recognized by `schedule_kind` plus a standing "allow for
/// this chat" choice, which only Hermes's own suggestions offer). Nothing
/// typed, a required card, and non-schedule cards are never typed past.
#[must_use]
pub fn typing_past_suggestion(
    optional: bool,
    schedule_kind: bool,
    offers_session_choice: bool,
    typed: &str,
) -> bool {
    !typed.trim().is_empty() && schedule_kind && (optional || offers_session_choice)
}

/// Keys that start a message over a job suggestion: any text but a lone digit
/// or `v`, which answer and page it.
///
/// A multi-character chunk (a paste arriving in one read) always starts a
/// message, whatever it contains; a lone digit quick-picks a choice, and `v`
/// is the card's own key whether or not the card pages: it turns the page of
/// one that does and answers nothing on one that does not. Control-only and
/// whitespace-only keys never start one.
#[must_use]
pub fn starts_message(key: &str) -> bool {
    if !key
        .chars()
        .any(|ch| !ch.is_whitespace() && !ch.is_control())
    {
        return false;
    }
    if key.chars().count() > 1 {
        return true;
    }
    key.chars()
        .next()
        .is_none_or(|ch| !(ch.is_ascii_digit() || ch.eq_ignore_ascii_case(&'v')))
}

/// An Enter this many milliseconds after a message was sent past the card is
/// a second press of the one that sent it, never an answer.
pub const REPEAT_ENTER_MS: u64 = 1_000;

/// Whether the composer holds the keys over an open card: it has unsent text
/// and the card is an optional suggestion.
///
/// While this holds, every key goes to the message box - the card's own key
/// handling is inactive - so the message a person began before the card
/// opened keeps its keys and Enter sends the draft, never an answer.
#[must_use]
pub fn writing_past_card(optional: bool, composing: bool) -> bool {
    optional && composing
}

/// Whether an open overlay keeps the composer off the screen.
///
/// A blocking overlay takes the keys, except an optional approval card while
/// the person writes past it: the message box stays on screen and keeps the
/// typing.
#[must_use]
pub fn overlay_blocks_composer(overlay_open: bool, optional: bool, composing: bool) -> bool {
    overlay_open && !writing_past_card(optional, composing)
}

/// One key as an open suggestion card sees it.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuggestionKey<'a> {
    /// The text the key carries; a chunk paste may hold several characters.
    pub text: &'a str,
    /// Whether this is the Enter key.
    pub enter: bool,
    /// Whether a control modifier is held.
    pub ctrl: bool,
    /// Whether a meta (alt) modifier is held.
    pub meta: bool,
    /// Whether this is the escape key.
    pub escape: bool,
}

impl<'a> SuggestionKey<'a> {
    /// A plain text key carrying `text`.
    #[must_use]
    pub const fn text(text: &'a str) -> Self {
        Self {
            text,
            enter: false,
            ctrl: false,
            meta: false,
            escape: false,
        }
    }

    /// The Enter key.
    #[must_use]
    pub const fn enter() -> Self {
        Self {
            text: "",
            enter: true,
            ctrl: false,
            meta: false,
            escape: false,
        }
    }
}

/// Where one key pressed over an open card goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuggestionKeyRoute {
    /// The composer: the key belongs to the person's message.
    Composer,
    /// The card: the key answers, moves, or pages it.
    Card,
    /// Nobody: an Enter that already sent the message (or shares its read
    /// with a key that did) is not an answer.
    Ignore,
}

/// Routes keys pressed over an open job suggestion.
///
/// The first key that starts a message switches the card's keys to the
/// composer; every key sharing the rest of that read (text and the Enter
/// that sends it can arrive together) follows it there, and the Enter is
/// never read as the card's answer. After the message is sent, an Enter
/// inside [`REPEAT_ENTER_MS`] is a second press of the one that sent it and
/// answers nothing. A required card keeps every key.
#[derive(Debug, Clone, Default)]
pub struct SuggestionKeyGate {
    passing: bool,
    wrote_at_ms: Option<u64>,
}

impl SuggestionKeyGate {
    /// A gate for a card nobody has typed over yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Route one key arriving while the card is open and owns the keys.
    ///
    /// `now_ms` is a monotonic reading the caller supplies so the repeat
    /// window is deterministic.
    pub fn route(
        &mut self,
        optional: bool,
        key: SuggestionKey<'_>,
        now_ms: u64,
    ) -> SuggestionKeyRoute {
        if !optional {
            return SuggestionKeyRoute::Card;
        }
        if key.enter
            && (self.passing
                || self
                    .wrote_at_ms
                    .is_some_and(|sent| now_ms.saturating_sub(sent) < REPEAT_ENTER_MS))
        {
            return SuggestionKeyRoute::Ignore;
        }
        if !key.ctrl && !key.meta && !key.escape && (self.passing || starts_message(key.text)) {
            self.passing = true;
            return SuggestionKeyRoute::Composer;
        }
        SuggestionKeyRoute::Card
    }

    /// The person sent the message they were writing past the card.
    ///
    /// Keys that shared the read with the message stop passing to the
    /// composer, and an Enter pressed within [`REPEAT_ENTER_MS`] of `now_ms`
    /// is treated as a repeat of the one that sent it.
    pub fn writing_ended(&mut self, now_ms: u64) {
        self.passing = false;
        self.wrote_at_ms = Some(now_ms);
    }
}

/// Strip ANSI escapes, C0/C1 controls, bidi overrides, and invisible format
/// characters from card text while preserving line breaks.
pub fn sanitize_card_text(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\u{1B}' => skip_escape(&mut chars),
            '\u{009B}' => skip_csi(&mut chars),
            '\u{009D}' => skip_control_string(&mut chars),
            '\u{0090}' | '\u{0098}' | '\u{009E}' | '\u{009F}' => {
                skip_control_string(&mut chars);
            }
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                output.push('\n');
            }
            '\n' => output.push('\n'),
            '\t' => output.push_str("    "),
            _ if ch.is_control() || is_format_char(ch) => {}
            _ => output.push(ch),
        }
    }
    output
}

fn skip_escape<I>(chars: &mut std::iter::Peekable<I>)
where
    I: Iterator<Item = char>,
{
    let Some(next) = chars.next() else {
        return;
    };
    match next {
        '[' => skip_csi(chars),
        ']' | 'P' | 'X' | '^' | '_' => skip_control_string(chars),
        _ => {}
    }
}

fn skip_csi<I>(chars: &mut std::iter::Peekable<I>)
where
    I: Iterator<Item = char>,
{
    for next in chars.by_ref() {
        let code = u32::from(next);
        if (0x40..=0x7E).contains(&code) || next == '\u{1B}' || next == '\u{009B}' {
            break;
        }
    }
}

fn skip_control_string<I>(chars: &mut std::iter::Peekable<I>)
where
    I: Iterator<Item = char>,
{
    while let Some(next) = chars.next() {
        if next == '\u{0007}' || next == '\u{009C}' {
            break;
        }
        if next == '\u{1B}' {
            if chars.peek() == Some(&'\\') {
                chars.next();
            }
            break;
        }
    }
}

fn is_format_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{061C}'
            | '\u{00AD}'
            | '\u{034F}'
            | '\u{0600}'..='\u{0605}'
            | '\u{06DD}'
            | '\u{070F}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08E2}'
            | '\u{115F}'..='\u{1160}'
            | '\u{17B4}'..='\u{17B5}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{2028}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{3164}'
            | '\u{FEFF}'
            | '\u{FFA0}'
            | '\u{FFF9}'..='\u{FFFB}'
            | '\u{110BD}'
            | '\u{110CD}'
            | '\u{13430}'..='\u{1343F}'
            | '\u{1BCA0}'..='\u{1BCA3}'
            | '\u{1D173}'..='\u{1D17A}'
            | '\u{E0000}'..='\u{E007F}'
    )
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn must<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("test operation failed: {error:?}"),
        }
    }

    fn job(index: usize) -> ScheduleJob {
        must(ScheduleJob::new(
            index,
            format!("Job {index:02}"),
            format!("\"Job {index:02}\" (daily 09:00): remind the user. detail detail"),
        ))
    }

    fn jobs(count: usize) -> Vec<ScheduleJob> {
        (1..=count).map(job).collect()
    }

    fn card(count: usize) -> ScheduleCard {
        let description = if count == 1 {
            format!("Schedule {}", job(1).summary)
        } else {
            let mut lines = vec![format!("Schedule these {count} jobs:")];
            lines.extend((1..=count).map(|index| format!("{index}. {}", job(index).summary)));
            lines.push("Why: the user is travelling".to_owned());
            lines.join("\n")
        };
        must(ScheduleCard::new(description, jobs(count)))
    }

    fn layout_rows(
        card: &mut ScheduleCard,
        terminal_rows: usize,
        cols: usize,
    ) -> ApprovalPanelLayout {
        card.layout(terminal_rows.saturating_sub(6), cols)
    }

    fn visible_checklist(layout: &ApprovalPanelLayout) -> Vec<&str> {
        layout
            .body_rows
            .iter()
            .map(String::as_str)
            .filter(|row| row.starts_with("[x] ") || row.starts_with("[ ] "))
            .collect()
    }

    fn drawn_rows(layout: &ApprovalPanelLayout) -> usize {
        let chrome = if layout.compact { 3 } else { 5 };
        chrome + layout.body_rows.len() + layout.choice_rows.len()
    }

    #[test]
    fn every_job_is_checked_by_default_and_toggles_independently() {
        let mut card = card(3);
        assert_eq!(card.kept_job_ids(), vec![1, 2, 3]);
        assert_eq!(card.kept_count(), 3);

        assert!(card.toggle_job(2));
        assert_eq!(card.kept_job_ids(), vec![1, 3]);
        assert!(!card.is_kept(2));
        assert!(card.toggle_job(2));
        assert_eq!(card.kept_job_ids(), vec![1, 2, 3]);

        assert!(!card.toggle_job(0));
        assert!(!card.toggle_job(99));
        card.clear_selection();
        assert_eq!(card.kept_job_ids().len(), 0);
        card.select_all();
        assert_eq!(card.kept_job_ids(), vec![1, 2, 3]);
    }

    #[test]
    fn card_construction_rejects_empty_duplicate_and_zero_indices() {
        assert_eq!(
            ScheduleCard::new("none", Vec::new()).err(),
            Some(ScheduleCardError::Empty)
        );
        let duplicate = vec![job(1), job(1)];
        assert_eq!(
            ScheduleCard::new("duplicate", duplicate).err(),
            Some(ScheduleCardError::InvalidJobIndex)
        );
        let zero = must(ScheduleJob::new(1, "ok", "ok"));
        let mut invalid = zero;
        invalid.index = 0;
        assert_eq!(
            ScheduleCard::new("zero", vec![invalid]).err(),
            Some(ScheduleCardError::InvalidJobIndex)
        );
    }

    #[test]
    fn batch_and_edit_constructors_enforce_their_card_cardinality() {
        assert_eq!(
            ScheduleCard::new_batch("one", jobs(1)).err(),
            Some(ScheduleCardError::InvalidBatchSize)
        );
        assert!(ScheduleCard::new_batch("two", jobs(2)).is_ok());

        assert_eq!(
            ScheduleCard::new_edit("two", jobs(2)).err(),
            Some(ScheduleCardError::InvalidEditSize)
        );
        assert!(ScheduleCard::new_edit("one", jobs(1)).is_ok());

        let one_wire = json!([{"index": 1, "name": "one", "summary": "one"}]);
        assert!(ScheduleCard::from_wire("one", &one_wire, CardKind::ScheduleBatch).is_none());
        let two_wire = json!([
            {"index": 1, "name": "one", "summary": "one"},
            {"index": 2, "name": "two", "summary": "two"}
        ]);
        assert!(ScheduleCard::from_wire("two", &two_wire, CardKind::ScheduleEdit).is_none());
    }

    #[test]
    fn singular_and_plural_copy_match_the_card_size() {
        let single = card(1);
        assert_eq!(single.title(), "Schedule this job?");
        assert!(single.display_title().contains("Schedule this job?"));
        let triple = card(3);
        assert_eq!(triple.title(), "Schedule these 3 jobs?");
        let edit = must(ScheduleCard::new_edit("Change it", jobs(1)));
        assert_eq!(edit.title(), "Change this job?");
    }

    #[test]
    fn an_approve_carries_only_the_kept_jobs_and_an_empty_selection_denies() {
        let mut card = card(3);
        card.toggle_job(2);
        let answer = card.approval_answer(ScheduleChoice::Once);
        assert_eq!(answer.choice, "once");
        assert_eq!(answer.include, Some(vec![1, 3]));
        assert_eq!(answer.kept_job_ids(), &[1, 3]);

        card.clear_selection();
        let declined = card.approval_answer(ScheduleChoice::Once);
        assert_eq!(declined.choice, "deny");
        assert_eq!(declined.include, None);
        assert!(declined.is_deny());

        card.select_all();
        let denied = card.approval_answer(ScheduleChoice::Deny);
        assert_eq!(denied.choice, "deny");
        assert_eq!(denied.include, None);
    }

    #[test]
    fn approval_answer_is_canonical_sorted_deduplicated_and_serialized_cleanly() {
        let answer = build_schedule_approval_answer("once", [3, 1, 3, 0]);
        assert_eq!(answer.choice, "once");
        assert_eq!(answer.include, Some(vec![1, 3]));
        let value = must(serde_json::to_value(&answer));
        assert_eq!(value, json!({"choice": "once", "include": [1, 3]}));

        let denied = build_schedule_approval_answer("deny", [1]);
        assert_eq!(denied.include, None);
        let value = must(serde_json::to_value(&denied));
        assert_eq!(value, json!({"choice": "deny"}));

        let empty = build_schedule_approval_answer("always", []);
        assert_eq!(empty.choice, "deny");
        assert_eq!(empty.include, None);
    }

    #[test]
    fn wire_jobs_ignore_invalid_rows_and_batches_need_at_least_two() {
        let raw = json!([
            {"index": 1, "name": "one", "summary": "a"},
            {"index": "bad", "name": "ignored", "summary": "x"},
            {"index": 2, "name": "two", "summary": "b"},
            {"index": 2, "name": "duplicate", "summary": "c"},
            {"index": 0, "name": 7, "summary": "d"}
        ]);
        let parsed = parse_wire_jobs(&raw);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed.first().map(|job| job.index), Some(1));
        assert_eq!(parsed.last().map(|job| job.index), Some(2));
        assert!(approval_jobs(&raw).is_some());
        assert!(approval_jobs(&json!([{"index": 1, "name": "one"}])).is_none());
        assert!(approval_jobs(&json!("nope")).is_none());
    }

    #[test]
    fn expiry_wording_never_says_a_schedule_card_ran_a_command() {
        let schedule = expiry_wording(CardKind::Schedule);
        let batch = expiry_wording(CardKind::ScheduleBatch);
        let edit = expiry_wording(CardKind::ScheduleEdit);
        assert!(!schedule.to_ascii_lowercase().contains("command"));
        assert!(!batch.to_ascii_lowercase().contains("command"));
        assert!(!edit.to_ascii_lowercase().contains("command"));
        assert!(
            expiry_wording(CardKind::Command)
                .to_ascii_lowercase()
                .contains("command")
        );
    }

    #[test]
    fn outcome_wording_says_how_many_jobs_were_selected() {
        let mut card = card(3);
        card.toggle_job(2);
        assert_eq!(
            card.outcome_label(ScheduleChoice::Once),
            "allowed once · Selected: 2/3"
        );
        card.clear_selection();
        assert_eq!(
            card.outcome_label(ScheduleChoice::Once),
            SCHEDULE_BATCH_DENY_TEXT
        );
        card.select_all();
        assert_eq!(
            card.outcome_label(ScheduleChoice::Deny),
            SCHEDULE_BATCH_DENY_TEXT
        );
        assert_eq!(
            timeout_wording(CardKind::Schedule, true),
            SCHEDULE_BATCH_TIMEOUT_TEXT
        );
        assert_eq!(
            timeout_wording(CardKind::ScheduleEdit, false),
            SCHEDULE_EDIT_TIMEOUT_TEXT
        );
    }

    #[test]
    fn sanitizer_strips_ansi_controls_and_bidi_but_keeps_line_breaks() {
        let dirty = "safe \u{1B}[31mred\u{1B}[0m\u{202E}\r\nnext\tx\u{200B}\u{1B}]title\u{0007}";
        assert_eq!(sanitize_card_text(dirty), "safe red\nnext    x");
    }

    #[test]
    fn fence_grows_past_any_backtick_run_in_the_job() {
        let text = "example:\n```json\n{\"x\": 1}\n```\nand ````four````";
        let fence = code_fence(text);
        assert!(fence.len() >= 5);
        let block = fenced_preview(text);
        assert!(block.starts_with(&fence));
        assert!(block.ends_with(&fence));
        assert!(block.contains("```json"));

        let dirty = fenced_preview("visible\u{1B}[31m text\u{202E}");
        assert!(!dirty.contains('\u{1B}'));
        assert!(!dirty.contains('\u{202E}'));
        assert!(dirty.contains("visible text"));
    }

    #[test]
    fn fixed_fence_blocks_protect_inner_backticks_and_reconstruct_exactly() {
        let text = "one ``` two ```` four";
        let protected = protect_backtick_runs(text);
        assert!(!protected.contains("```"));
        assert_eq!(protected.replace('\u{200C}', ""), text);

        let blocks = fenced_platform_blocks(text, 5);
        assert_eq!(blocks.len(), text.chars().count().div_ceil(5));
        for block in &blocks {
            assert!(block.starts_with("```\n"));
            assert!(block.ends_with("\n```"));
            let body = block
                .strip_prefix("```\n")
                .and_then(|body| body.strip_suffix("\n```"))
                .unwrap_or_default();
            assert!(!body.contains("```"));
        }
        let rebuilt = blocks
            .iter()
            .filter_map(|block| {
                block
                    .strip_prefix("```\n")
                    .and_then(|body| body.strip_suffix("\n```"))
            })
            .collect::<Vec<_>>()
            .join("")
            .replace('\u{200C}', "");
        assert_eq!(rebuilt, text);
    }

    #[test]
    fn batch_full_text_removes_a_multiline_job_once_and_keeps_surrounding_lines() {
        let jobs = vec![
            must(ScheduleJob::new(
                1,
                "Pack",
                "\"Pack\" (once): pack\n- passport\n- charger",
            )),
            must(ScheduleJob::new(2, "Taxi", "\"Taxi\" (once): book it")),
        ];
        let description = [
            "Schedule these 2 jobs:",
            "1. \"Pack\" (once): pack\n- passport\n- charger",
            "2. \"Taxi\" (once): book it",
            "Why: a trip",
        ]
        .join("\n");
        let (header, rest) = batch_full_text(&description, &jobs);
        assert_eq!(header, "Schedule these 2 jobs:");
        assert_eq!(
            rest,
            description.split_once('\n').map_or("", |(_, body)| body)
        );
        assert_eq!(rest.matches("\"Pack\" (once)").count(), 1);
    }

    #[test]
    fn every_digit_maps_to_a_visible_checklist_row_and_the_page_turn_is_readable() {
        let cases: [(usize, usize, Vec<String>); 3] = [
            (
                100,
                24,
                (1..=12)
                    .map(|index| format!("Job {index:02} {}", "x".repeat(53)))
                    .collect(),
            ),
            (80, 24, (1..=12).map(|index| format!("J{index}")).collect()),
            (
                60,
                30,
                (1..=12)
                    .map(|index| format!("第{index}项任务：检查护照与登机牌并准备行李"))
                    .collect(),
            ),
        ];
        for (cols, rows, names) in cases {
            let jobs = names
                .into_iter()
                .enumerate()
                .map(|(offset, name)| {
                    must(ScheduleJob::new(
                        offset + 1,
                        name,
                        format!("\"job\" (daily 09:00): {}", "detail ".repeat(12)),
                    ))
                })
                .collect::<Vec<_>>();
            let description = format!(
                "Schedule these {} jobs:\n{}",
                jobs.len(),
                jobs.iter()
                    .map(ScheduleJob::full_text)
                    .collect::<Vec<_>>()
                    .join("\n")
            );
            let mut card = must(ScheduleCard::new(description, jobs));
            let layout = layout_rows(&mut card, rows, cols);
            let shown = jobs_page(&card.jobs, card.page, card.page_size);
            let visible = visible_checklist(&layout);
            assert!(!visible.is_empty() && visible.len() == shown.len());
            let width = layout.box_width.saturating_sub(2);
            assert!(display_width(&layout.title) <= layout.box_width);
            for (digit, (row, job)) in visible.iter().zip(shown.iter()).enumerate() {
                assert!(display_width(row) <= width, "row {row:?} exceeds {width}");
                assert!(row.contains(&format!("{}: {}.", digit + 1, job.index)));
            }
            assert!(layout.body_rows.iter().any(|row| row.contains("0 ⇒")));
            assert!(drawn_rows(&layout) <= rows.saturating_sub(6));
            assert!(
                layout
                    .body_rows
                    .iter()
                    .all(|row| display_width(row) <= width)
            );
        }
    }

    #[test]
    fn resize_keeps_the_first_visible_job_on_screen() {
        let names = (1..=12)
            .map(|index| format!("Job {index:02} {}", "x".repeat(53)))
            .collect::<Vec<_>>();
        let jobs = names
            .into_iter()
            .enumerate()
            .map(|(offset, name)| {
                must(ScheduleJob::new(
                    offset + 1,
                    name,
                    format!("summary {}", offset + 1),
                ))
            })
            .collect::<Vec<_>>();
        let description = format!(
            "Schedule these {} jobs:\n{}",
            jobs.len(),
            jobs.iter()
                .map(ScheduleJob::full_text)
                .collect::<Vec<_>>()
                .join("\n")
        );
        let mut card = must(ScheduleCard::new(description, jobs));

        let _tall = layout_rows(&mut card, 40, 100);
        let big = card.page_size;
        card.page = 1;
        let first = jobs_page(&card.jobs, card.page, big)
            .first()
            .map(|job| job.index);
        assert!(first.is_some());

        let short = layout_rows(&mut card, 18, 100);
        assert!(card.page_size < big);
        let shown = jobs_page(&card.jobs, card.page, card.page_size);
        assert!(first.is_some_and(|index| shown.iter().any(|job| job.index == index)));
        assert_eq!(visible_checklist(&short).len(), shown.len());
        assert!(drawn_rows(&short) <= 12);

        let _tall_again = layout_rows(&mut card, 40, 100);
        let shown = jobs_page(&card.jobs, card.page, card.page_size);
        assert!(first.is_some_and(|index| shown.iter().any(|job| job.index == index)));
    }

    #[test]
    fn job_pages_wrap_and_clamp_their_size() {
        let jobs = jobs(12);
        assert_eq!(jobs_page(&jobs, 0, 9).first().map(|job| job.index), Some(1));
        assert_eq!(
            jobs_page(&jobs, 1, 9).first().map(|job| job.index),
            Some(10)
        );
        assert_eq!(jobs_page(&jobs, 2, 9).first().map(|job| job.index), Some(1));
        assert_eq!(jobs_page(&jobs, 0, 0).len(), 1);
        assert_eq!(jobs_page(&jobs, 0, 99).len(), 9);
        assert_eq!(jobs_page(&[], 0, 9).len(), 0);
    }

    #[test]
    fn a_cut_card_names_the_right_truncation_notice() {
        let job = must(ScheduleJob::new(
            1,
            "trip",
            "\"trip\" (once at 09:00): pack the bags and check the train times ".repeat(30),
        ));
        let description = format!("Schedule {}", job.summary);
        let mut card = must(ScheduleCard::new(description, vec![job]));
        let layout = card.layout(4, 100);
        assert!(layout.body_cut);
        assert!(
            layout
                .body_rows
                .iter()
                .any(|row| row.contains("make the terminal taller"))
        );
        assert!(
            !layout
                .body_rows
                .iter()
                .any(|row| row.contains("printed above"))
        );

        card.set_body_printed(true);
        let layout = card.layout(4, 100);
        assert!(layout.body_cut);
        assert!(
            layout
                .body_rows
                .iter()
                .any(|row| row.contains("full job printed above"))
        );
    }

    #[test]
    fn choices_stay_on_screen_and_the_selected_choice_tracks_bounds() {
        let mut card = card(3);
        let layout = layout_rows(&mut card, 24, 80);
        assert_eq!(layout.choice_rows.len(), card.choices.len());
        assert!(
            layout
                .choice_rows
                .iter()
                .any(|(_, row)| row.contains("Allow"))
        );
        assert!(
            layout
                .choice_rows
                .iter()
                .any(|(_, row)| row.contains("Deny"))
        );
        assert!(card.select_choice(2));
        assert_eq!(card.selected_choice(), Some(ScheduleChoice::Always));
        assert!(!card.select_choice(99));
        assert_eq!(card.selected_choice(), Some(ScheduleChoice::Always));
    }

    #[test]
    fn edit_cards_offer_only_once_and_deny() {
        let card = must(ScheduleCard::new_edit("Change it", jobs(1)));
        assert_eq!(
            card.choices,
            vec![ScheduleChoice::Once, ScheduleChoice::Deny]
        );
        assert_eq!(
            card.outcome_label(ScheduleChoice::Deny),
            SCHEDULE_EDIT_DENY_TEXT
        );
    }

    #[test]
    fn next_page_wraps_only_when_the_card_pages() {
        let mut paged_card = card(12);
        paged_card.page_size = 9;
        paged_card.next_page();
        assert_eq!(paged_card.page, 1);
        paged_card.next_page();
        assert_eq!(paged_card.page, 0);

        let mut single = card(3);
        single.page_size = 3;
        single.next_page();
        assert_eq!(single.page, 0);

        let mut paged = card(12);
        paged.page_size = 3;
        assert!(paged.toggle_page_digit(2));
        assert!(!paged.is_kept(2));
        assert!(paged.toggle_page_digit(0));
        assert_eq!(paged.page, 1);
        assert!(paged.toggle_page_digit(1));
        assert!(!paged.is_kept(4));
        assert!(!paged.toggle_page_digit(9));
    }

    #[test]
    fn typing_a_message_dismisses_a_job_suggestion_and_sends_it() {
        // Port of the classic-panel table: a typed message over a suggestion
        // is the person's own words, whatever choices the card offered.
        let cases = [
            // A suggestion card offering the standing choice: optional.
            (true, true, "what about Friday?", true),
            // An offered job that can act beyond the chat: no standing choice,
            // still a suggestion and still typed past.
            (true, false, "what about Friday?", true),
            // An older gateway's suggestion, recognized by its standing
            // choice alone.
            (false, true, "what about Friday?", true),
            // Nothing typed: Enter answers the card as before.
            (true, true, "", false),
            (true, true, "   ", false),
            // A required card keeps its keys.
            (false, false, "what about Friday?", false),
        ];
        for (optional, offers_session, typed, dismissed) in cases {
            let mut suggestion = card(1);
            suggestion.set_optional(optional);
            if !offers_session {
                suggestion
                    .choices
                    .retain(|choice| !matches!(choice, ScheduleChoice::Session));
            }
            assert_eq!(
                suggestion.typing_past_suggestion(typed),
                dismissed,
                "optional={optional} offers_session={offers_session} typed={typed:?}"
            );
        }
    }

    #[test]
    fn a_command_card_is_never_typed_past() {
        let mut command = card(1);
        command.kind = CardKind::Command;
        command.set_optional(true);
        assert!(!command.typing_past_suggestion("what about Friday?"));
    }

    #[test]
    fn typing_over_a_job_suggestion_sends_the_message_instead_of_allowing_it() {
        let mut suggestion = card(1);
        suggestion.set_optional(true);
        let mut required = card(1);
        required
            .choices
            .retain(|choice| !matches!(choice, ScheduleChoice::Session));
        required.set_optional(false);

        // Word keys typed over the card start a message, so they are the
        // person's own words: the message is sent and the card is never
        // answered.
        for key in ["w", "h", "a", "t", "i", "s", "?"] {
            assert!(
                suggestion.key_starts_message(key),
                "the key {key:?} belongs to the message"
            );
        }
        // A chunk arriving in one read starts a message whole, even a digit.
        assert!(suggestion.key_starts_message("1 more thing"));
        // A lone digit quick-picks a choice instead, a space answers nothing,
        // and control keys never start one: they keep the card's keys until
        // a message has begun (the next change makes every key that follows
        // the first one the message's).
        assert!(!suggestion.key_starts_message("1"));
        assert!(!suggestion.key_starts_message(" "));
        assert!(!suggestion.key_starts_message("\u{7}"));
        // `v` is the card's own key on every card: it turns the page of one
        // that pages and answers nothing on one that does not, so it never
        // starts a message.
        assert!(!suggestion.key_starts_message("v"));
        let mut paged = card(12);
        paged.set_optional(true);
        paged.page_size = 9;
        assert!(!paged.key_starts_message("v"));

        // A required card still answers: its keys never open a message.
        assert!(!required.key_starts_message("w"));
        assert!(!required.key_starts_message("1 more thing"));
    }

    #[test]
    fn an_optional_card_opened_over_a_draft_opens_on_deny() {
        let mut suggestion = card(1);
        suggestion.set_optional(true);
        // The composer already held unsent text: the cursor starts on Deny,
        // so the Enter that sends the draft never allows the job.
        assert_eq!(suggestion.initial_selection(true), ScheduleChoice::Deny);
        // Nothing was drafted: the cursor starts on the first choice.
        assert_eq!(suggestion.initial_selection(false), ScheduleChoice::Once);

        // A required card always opens on its first choice.
        let mut required = card(1);
        required.set_optional(false);
        assert_eq!(required.initial_selection(true), ScheduleChoice::Once);
    }

    #[test]
    fn a_message_typed_over_a_job_suggestion_stays_in_the_message_box() {
        // The composer owns the keys exactly while it holds unsent text over
        // an optional card; every other overlay keeps them off the screen.
        assert!(writing_past_card(true, true));
        assert!(!writing_past_card(true, false));
        assert!(!writing_past_card(false, true));
        assert!(!overlay_blocks_composer(true, true, true));
        assert!(overlay_blocks_composer(true, false, true));
        assert!(overlay_blocks_composer(true, true, false));
        assert!(!overlay_blocks_composer(false, true, true));

        // Words typed over the card go to the composer and stay there; the
        // card is never answered. Once the first key has passed, every key
        // that follows is the message's: spaces, digits, and the question
        // mark all compose.
        let mut gate = SuggestionKeyGate::new();
        let mut composer = String::new();
        for key in ["w", "hat is 17?"] {
            assert_eq!(
                gate.route(true, SuggestionKey::text(key), 0),
                SuggestionKeyRoute::Composer
            );
            composer.push_str(key);
        }
        assert_eq!(composer, "what is 17?");

        let mut spelled = SuggestionKeyGate::new();
        let mut spelled_out = String::new();
        for key in ["w", "h", "a", "t", " ", "i", "s", " ", "1", "7", "?"] {
            assert_eq!(
                spelled.route(true, SuggestionKey::text(key), 0),
                SuggestionKeyRoute::Composer,
                "after the first key, {key:?} belongs to the message"
            );
            spelled_out.push_str(key);
        }
        assert_eq!(spelled_out, "what is 17?");

        // A chunk arriving in one read starts a message whole.
        let mut chunk_gate = SuggestionKeyGate::new();
        assert_eq!(
            chunk_gate.route(true, SuggestionKey::text("1 more thing"), 0),
            SuggestionKeyRoute::Composer
        );

        // Text and the Enter that sends it can arrive in one read: the Enter
        // follows the text to the composer and never answers the card.
        let mut together = SuggestionKeyGate::new();
        assert_eq!(
            together.route(true, SuggestionKey::text("hello"), 0),
            SuggestionKeyRoute::Composer
        );
        assert_eq!(
            together.route(true, SuggestionKey::enter(), 0),
            SuggestionKeyRoute::Ignore
        );

        // A lone digit answers the card, and so does a plain Enter.
        let mut answering = SuggestionKeyGate::new();
        assert_eq!(
            answering.route(true, SuggestionKey::text("1"), 0),
            SuggestionKeyRoute::Card
        );
        assert_eq!(
            answering.route(true, SuggestionKey::enter(), 0),
            SuggestionKeyRoute::Card
        );

        // A required card keeps every key, words and digits alike.
        let mut required = SuggestionKeyGate::new();
        assert_eq!(
            required.route(false, SuggestionKey::text("w"), 0),
            SuggestionKeyRoute::Card
        );
        assert_eq!(
            required.route(false, SuggestionKey::text("1 more thing"), 0),
            SuggestionKeyRoute::Card
        );
    }

    #[test]
    fn an_enter_right_after_a_message_sent_past_the_card_is_a_repeat_press() {
        // The message was sent at t=500; the card only sees keys again once
        // the composer gives them back.
        let mut gate = SuggestionKeyGate::new();
        assert_eq!(
            gate.route(true, SuggestionKey::text("run it"), 500),
            SuggestionKeyRoute::Composer
        );
        gate.writing_ended(600);

        // An Enter inside the repeat window is a second press of the one
        // that sent the message: it answers nothing.
        assert_eq!(
            gate.route(true, SuggestionKey::enter(), 1_200),
            SuggestionKeyRoute::Ignore
        );
        // Past the window an Enter answers again.
        assert_eq!(
            gate.route(true, SuggestionKey::enter(), 2_000),
            SuggestionKeyRoute::Card
        );
        // Keys stopped passing to the composer once the message was sent.
        let mut repeat = SuggestionKeyGate::new();
        assert_eq!(
            repeat.route(true, SuggestionKey::text("again"), 100),
            SuggestionKeyRoute::Composer
        );
        repeat.writing_ended(100);
        assert_eq!(
            repeat.route(true, SuggestionKey::text("1"), 150),
            SuggestionKeyRoute::Card
        );
    }

    #[test]
    fn long_command_constant_and_view_choice_are_stable() {
        assert_eq!(LONG_COMMAND, 70);
        assert_eq!(ScheduleChoice::View.as_str(), "view");
        assert_eq!(ScheduleChoice::View.label(), "Show full command");
        assert!(!ScheduleChoice::View.is_approve());
        assert_eq!(
            ScheduleChoice::from_token("view"),
            Some(ScheduleChoice::View)
        );
        assert_eq!(
            ScheduleChoice::from_token("VIEW"),
            Some(ScheduleChoice::View)
        );
    }

    #[test]
    fn fit_panel_offers_view_last_when_a_command_card_is_cut() {
        let command = "echo ".to_owned() + &"x".repeat(LONG_COMMAND);
        let mut card = must(ScheduleCard::new(command, jobs(1)));
        card.kind = CardKind::Command;
        let layout = fit_approval_panel(&mut card, 6, 80);
        assert!(layout.body_cut);
        assert_eq!(
            card.choices.last(),
            Some(&ScheduleChoice::View),
            "view goes last"
        );

        // Growing the window keeps the choice: no key ever changes its meaning.
        let _tall = fit_approval_panel(&mut card, 40, 80);
        assert!(
            card.choices
                .iter()
                .any(|choice| matches!(choice, ScheduleChoice::View))
        );

        // Once chosen, the choice is not offered again.
        card.set_show_full(true);
        let layout = fit_approval_panel(&mut card, 6, 80);
        assert!(
            !card
                .choices
                .iter()
                .any(|choice| matches!(choice, ScheduleChoice::View))
        );
        assert!(layout.body_rows.iter().any(|row| row.contains("echo")));
    }

    #[test]
    fn fit_panel_never_offers_view_on_a_description_card() {
        let mut card = card(1);
        let layout = fit_approval_panel(&mut card, 4, 80);
        assert!(layout.description_cut);
        assert!(
            !card
                .choices
                .iter()
                .any(|choice| matches!(choice, ScheduleChoice::View))
        );
    }

    #[test]
    fn full_approval_text_sanitizes_escapes_and_bidi() {
        let mut card = must(ScheduleCard::new(
            "echo visible\u{1B}[31m red\u{202E}tail",
            jobs(1),
        ));
        card.kind = CardKind::Command;
        let text = format_full_approval_text(&card);
        assert!(!text.contains('\u{1B}'), "{text:?}");
        assert!(!text.contains('\u{202E}'), "{text:?}");
        assert!(text.contains("visible redtail"), "{text:?}");
    }

    #[test]
    fn a_cut_description_signals_in_the_top_border_when_no_row_is_left() {
        let job = must(ScheduleJob::new(
            1,
            "trip",
            "\"trip\" (once at 09:00): pack the bags and check the train times ".repeat(30),
        ));
        let mut card = must(ScheduleCard::new(
            format!("Schedule {}", job.summary),
            vec![job],
        ));
        let layout = card.layout(3, 40);
        assert!(layout.description_cut);
        assert!(
            !layout.top_note.is_empty(),
            "the cut description is signalled in the top border"
        );
        let lines = card.render_lines(3, 40);
        assert!(
            lines[0].contains(&layout.top_note),
            "the top border carries the note: {lines:?}"
        );
    }
}
