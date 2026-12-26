//! The "Schedule this job?" seam on the approval gate.
//!
//! A model-suggested schedule card is optional: the person may ignore it by
//! typing a new message. A command card, a job that acts outward, and a job edit
//! are required approvals: new input never dismisses them, and a typed
//! `/approve` meant for a suggestion can never authorize one by accident.
//!
//! The queue enforces that contract structurally: a `(session_key,
//! request_id)` pair names at most one waiting approval, command and
//! unknown-kind cards never carry job rows, and every row reaches a terminal
//! as a single sanitized line.

use std::collections::{HashSet, VecDeque};
use std::fmt::Write as _;

use serde::de::{Deserializer, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};

/// Persisted approval key for suggested cron jobs.
pub const SCHEDULE_PATTERN_KEY: &str = "cron_create";

/// Withdrawal cause recorded when new user input dismisses a suggestion card.
pub const DISMISSED_BY_INPUT: &str = "the user sent a new message instead of answering";

/// Why no schedule card can be shown in the current context.
pub const NOBODY_CAN_ANSWER: &str = "nobody can answer an approval here";

/// Why a schedule card is skipped because the user already granted new jobs.
pub const ALREADY_ALLOWED: &str = "the user already allowed new jobs";

/// Launch sources whose turns have no person waiting to answer a card.
pub const NO_SCHEDULE_CARD_SOURCES: &[&str] = &["kanban", "oneshot"];

/// Platforms and runner modes whose turns have no person waiting to answer.
///
/// `cron` and `batch` are the unattended runner platforms named by the consent
/// engine; webhook and API-server turns are included because their stock clients
/// never answer an `approval.request`.
pub const NO_SCHEDULE_CARD_PLATFORMS: &[&str] =
    &["cron", "batch", "webhook", "msgraph_webhook", "api_server"];

/// Longest job name a card row keeps.
pub const MAX_JOB_NAME_CHARS: usize = 256;

/// Longest job summary a card row keeps.
pub const MAX_JOB_SUMMARY_CHARS: usize = 1024;

/// Most approvals one queue holds before further enqueues are refused.
pub const MAX_QUEUE_ENTRIES: usize = 512;

/// Most withdrawn optional cards remembered; older records are dropped.
pub const MAX_DISMISSED_HISTORY: usize = 256;

/// Most job rows one card keeps; later rows deserialize but are dropped.
pub const MAX_SCHEDULE_JOBS: usize = 256;

/// Most characters of a file diff one waiting approval keeps.
///
/// A longer diff keeps both ends around a marker saying how much was left out.
/// The preview builder cuts a diff at a tighter bound long before this one.
pub const MAX_APPROVAL_FILE_DIFF_CHARS: usize = 48_000;

/// Approval keys of the guarded file writes whose card body is a diff.
pub const FILE_WRITE_PATTERN_KEYS: &[&str] = &[
    "protected_instruction_file",
    "ssh_config_write",
    "shell_rc_write",
];

/// Kind of card an approval request asks a surface to draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalKind {
    /// A command or tool invocation.
    Command,
    /// A new scheduled job, or a batch of them.
    Schedule,
    /// A change to an existing scheduled job.
    ScheduleEdit,
    /// A guarded file write, drawn as a diff rather than a command.
    ///
    /// Its body is read, not copied into a shell, so it never offers the
    /// session or always choice. A build that does not know the spelling reads
    /// it as [`Self::Other`], which is also always required.
    FileWrite,
    /// A kind this build does not know; always treated as required.
    ///
    /// Wire spellings this build does not recognize deserialize here instead
    /// of failing.
    #[serde(other)]
    Other,
}

impl ApprovalKind {
    /// Stable wire spelling for this card kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Command => "command",
            Self::Schedule => "schedule",
            Self::ScheduleEdit => "schedule_edit",
            Self::FileWrite => "file_write",
            Self::Other => "other",
        }
    }

    /// Parse a card-kind spelling; unknown values become [`Self::Other`].
    ///
    /// The spelling is matched after trimming and ASCII-lowercasing, so
    /// casing cannot smuggle a kind past the parser.
    #[must_use]
    pub fn from_wire(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "command" => Self::Command,
            "schedule" => Self::Schedule,
            "schedule_edit" => Self::ScheduleEdit,
            "file_write" => Self::FileWrite,
            _ => Self::Other,
        }
    }
}

/// Whether an approval key names a guarded file write.
///
/// The key is compared after trimming, so padding cannot turn one approval
/// class into another.
#[must_use]
pub fn is_file_write_pattern_key(pattern_key: &str) -> bool {
    FILE_WRITE_PATTERN_KEYS.contains(&pattern_key.trim())
}

/// Kind of card to draw for an approval request.
///
/// A request that names a kind gets that kind. One that names none (an empty
/// spelling counts as none) and carries the approval key of a guarded file
/// write is a [`ApprovalKind::FileWrite`] card, whose body is a diff; every
/// other request without a kind is a [`ApprovalKind::Command`] card.
#[must_use]
pub fn approval_kind_of(kind: Option<&str>, pattern_key: &str) -> ApprovalKind {
    match kind.filter(|kind| !kind.trim().is_empty()) {
        Some(kind) => ApprovalKind::from_wire(kind),
        None if is_file_write_pattern_key(pattern_key) => ApprovalKind::FileWrite,
        None => ApprovalKind::Command,
    }
}

/// Bound a card string to one line of safe terminal text.
///
/// CSI (`ESC [ ...`), OSC (`ESC ] ... BEL` and `ESC ] ... ST`), and other
/// two- or three-byte escape sequences are stripped so a job row cannot
/// recolor, relabel, or clear the card drawn around it. Bidirectional marks,
/// zero-width characters, invisible format characters, and stray C0/C1 controls
/// are dropped. Every whitespace run, horizontal tabs and line breaks
/// (`\t`, `\n`, `\r`, `\x0b`, `\x0c`, NEL, LS, PS) included, collapses to one
/// space so a row can never smuggle a second line. Leading and trailing
/// whitespace never appears and whitespace spends none of the `max_chars`
/// budget: a run is held back and materialized only when a content character
/// follows and still fits, so padding can neither truncate real content nor
/// leave a result a later trim would shorten.
#[must_use]
pub fn sanitize_one_line_ui(input: &str, max_chars: usize) -> String {
    // A hostile line must not pre-allocate its whole byte length before the
    // character bound applies, so the temporary buffer starts at most four
    // bytes per kept character.
    let mut clean = String::with_capacity(input.len().min(max_chars.saturating_mul(4)));
    let mut chars = input.chars().peekable();
    let mut out_chars = 0_usize;
    // A whitespace run collapses to one space and is held back until a
    // content character proves it is needed, so padding characters never
    // spend the character budget and no trailing space is ever emitted.
    let mut pending_space = false;
    while let Some(ch) = chars.next() {
        if out_chars >= max_chars {
            break;
        }
        match ch {
            '\x1b' => match chars.next() {
                Some('[') => {
                    // CSI: parameter and intermediate bytes up to the final byte.
                    for final_byte in chars.by_ref() {
                        if ('\x40'..='\x7e').contains(&final_byte) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    // OSC: terminated by BEL, or by ST (`ESC \`).
                    for terminator in chars.by_ref() {
                        if terminator == '\x07' {
                            break;
                        }
                        if terminator == '\x1b' {
                            if chars.peek() == Some(&'\\') {
                                chars.next();
                            }
                            break;
                        }
                    }
                }
                // Two- or three-byte escape: intermediates then one final
                // byte, all stripped.
                Some(intermediate) if ('\x20'..='\x2f').contains(&intermediate) => {
                    for final_byte in chars.by_ref() {
                        if !('\x20'..='\x2f').contains(&final_byte) {
                            break;
                        }
                    }
                }
                Some(_) | None => {}
            },
            // Whitespace is tested before controls: `\x0b`, `\x0c`, and NEL
            // are both, and they collapse to a space rather than vanish.
            _ if ch.is_whitespace() => {
                if !clean.is_empty() {
                    pending_space = true;
                }
            }
            '\u{202a}'..='\u{202e}'
            | '\u{2066}'..='\u{2069}'
            | '\u{200e}'
            | '\u{200f}'
            | '\u{061c}'
            | '\u{200b}'..='\u{200d}'
            | '\u{feff}'
            | '\u{00ad}'
            | '\u{180e}'
            | '\u{2060}'
            | '\u{206a}'..='\u{206f}' => {}
            other if other.is_control() => {}
            other => {
                // The held space is materialized only when the content
                // character still fits beside it, so the result never ends in
                // whitespace and never exceeds `max_chars`.
                if pending_space && out_chars.saturating_add(1) < max_chars {
                    clean.push(' ');
                    out_chars += 1;
                }
                pending_space = false;
                clean.push(other);
                out_chars += 1;
            }
        }
    }
    clean
}

/// Consume the parameters and intermediates of a CSI sequence up to its final
/// byte.
fn skip_escape_parameters(characters: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    for next in characters.by_ref() {
        if ('\u{40}'..='\u{7e}').contains(&next) {
            break;
        }
    }
}

/// Consume an escaped string (OSC, DCS, SOS, PM, or APC) up to its BEL or
/// string terminator, so an unterminated string cannot eat the rest of a card.
fn skip_escaped_string(characters: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    let mut after_escape = false;
    for next in characters.by_ref() {
        if matches!(next, '\u{07}' | '\u{009c}') {
            break;
        }
        if after_escape && next == '\\' {
            break;
        }
        after_escape = next == '\u{1b}';
    }
}

/// Remove terminal escape sequences from card text.
///
/// CSI sequences, OSC and other escaped strings (`ESC ]`, `ESC P`, `ESC X`,
/// `ESC ^`, `ESC _`) ended by BEL or the string terminator, nF and single-byte
/// escapes, and the 8-bit C1 forms (U+009B, U+009D) are removed; every other
/// C1 control disappears with them. Text drawn on a card can therefore never
/// recolor, relabel, or clear what surrounds it.
#[must_use]
pub fn strip_terminal_escapes(input: &str) -> String {
    if !input
        .chars()
        .any(|character| character == '\u{1b}' || ('\u{0080}'..='\u{009f}').contains(&character))
    {
        return input.to_owned();
    }
    let mut clean = String::with_capacity(input.len());
    let mut characters = input.chars().peekable();
    while let Some(character) = characters.next() {
        match character {
            '\u{1b}' => match characters.peek().copied() {
                Some('[') => {
                    let _ = characters.next();
                    skip_escape_parameters(&mut characters);
                }
                Some(']' | 'P' | 'X' | '^' | '_') => {
                    let _ = characters.next();
                    skip_escaped_string(&mut characters);
                }
                Some(intermediate) if ('\u{20}'..='\u{2f}').contains(&intermediate) => {
                    // An nF escape: intermediates, then one final byte.
                    for next in characters.by_ref() {
                        if !('\u{20}'..='\u{2f}').contains(&next) {
                            break;
                        }
                    }
                }
                Some(_) => {
                    let _ = characters.next();
                }
                None => {}
            },
            '\u{009b}' => skip_escape_parameters(&mut characters),
            '\u{009d}' => skip_escaped_string(&mut characters),
            '\u{0080}'..='\u{009f}' => {}
            other => clean.push(other),
        }
    }
    clean
}

/// Whether a character must not reach a card: it renders as nothing, reorders
/// what is drawn beside it, or breaks the line it is drawn on.
///
/// The Unicode line and paragraph separators are line breaks to a client, so
/// text after one would start a line of its own, away from the marker and the
/// bar a diff puts in front of every line. The next-line control is covered by
/// `is_control`.
fn is_invisible_card_char(character: char) -> bool {
    character.is_control()
        || matches!(
            character,
            '\u{061c}'
                | '\u{200b}'..='\u{200f}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202a}'..='\u{202e}'
                | '\u{2060}'..='\u{2064}'
                | '\u{2066}'..='\u{2069}'
                | '\u{feff}'
                | '\u{e0000}'..='\u{e007f}'
        )
}

/// Drop what a diff shown on a card must never carry, then bound its length.
///
/// Escape sequences, controls, bidi overrides, zero-width and tag characters,
/// and the Unicode line and paragraph separators are removed while every line
/// break, tab, and space of the change is kept, so indentation stays
/// readable and no character of the diff can open a line of its own. A diff
/// longer than `max_chars` keeps its head and tail around a marker; the
/// second item tells whether it was cut.
fn sanitize_card_diff(diff: &str, max_chars: usize) -> (String, bool) {
    let stripped = strip_terminal_escapes(diff);
    let mut clean = String::with_capacity(stripped.len());
    for character in stripped.chars() {
        if matches!(character, '\n' | '\t') || !is_invisible_card_char(character) {
            clean.push(character);
        }
    }
    let total = clean.chars().count();
    if total <= max_chars {
        return (clean, false);
    }
    let half = max_chars / 2;
    let hidden = total - 2 * half;
    let mut bounded: String = clean.chars().take(half).collect();
    let tail: String = clean.chars().skip(total - half).collect();
    let _ = write!(
        bounded,
        "\n \u{22ef} ({hidden} characters not shown)\n{tail}"
    );
    (bounded, true)
}

/// A file write awaiting approval: the full target path and a unified diff of
/// the change with its secrets already masked.
///
/// Every line of `diff` starts with its own marker (`+`, `-`, ` `, or `@@`),
/// and `partial` is set when the diff was too long to carry whole, in which
/// case its middle is left out. Deserializing rebuilds through
/// [`ApprovalFileDiff::new`], so untrusted JSON cannot skip the sanitizer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ApprovalFileDiff {
    /// Full path of the file the write targets, as one line of text.
    pub path: String,
    /// Unified diff of the change, every line carrying its own marker.
    pub diff: String,
    /// Too long to carry whole: the middle of `diff` is left out.
    pub partial: bool,
}

/// Raw wire shape of [`ApprovalFileDiff`].
#[derive(Debug, Clone, Deserialize)]
struct RawApprovalFileDiff {
    path: String,
    diff: String,
    #[serde(default)]
    partial: bool,
}

impl<'de> Deserialize<'de> for ApprovalFileDiff {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = RawApprovalFileDiff::deserialize(deserializer)?;
        Ok(Self::new(&raw.path, &raw.diff, raw.partial))
    }
}

impl ApprovalFileDiff {
    /// Build a card diff from text that may be untrusted.
    ///
    /// The path collapses to one sanitized line, the diff is stripped of what
    /// must never reach a card and bounded by [`MAX_APPROVAL_FILE_DIFF_CHARS`],
    /// and `partial` is set when the diff arrived cut or had to be cut here.
    #[must_use]
    pub fn new(path: &str, diff: &str, partial: bool) -> Self {
        let (diff, cut) = sanitize_card_diff(diff, MAX_APPROVAL_FILE_DIFF_CHARS);
        Self {
            path: sanitize_one_line_ui(path, MAX_JOB_SUMMARY_CHARS),
            diff,
            partial: partial || cut,
        }
    }
}

/// One row of a batched schedule card, numbered from one within its card.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ScheduleJobRow {
    /// One-based position within the card.
    pub index: usize,
    /// Job name shown to the user.
    pub name: String,
    /// Redacted one-line job summary.
    pub summary: String,
}

/// Raw wire shape of [`ScheduleJobRow`]; deserializing always rebuilds through
/// [`ScheduleJobRow::new`] so untrusted JSON cannot skip the one-line
/// sanitizer.
#[derive(Debug, Clone, Deserialize)]
struct RawScheduleJobRow {
    index: usize,
    name: String,
    summary: String,
}

impl<'de> Deserialize<'de> for ScheduleJobRow {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = RawScheduleJobRow::deserialize(deserializer)?;
        Ok(ScheduleJobRow::new(raw.index, raw.name, raw.summary))
    }
}

impl ScheduleJobRow {
    /// Build a new row.
    ///
    /// The name and summary are collapsed to one sanitized line
    /// ([`sanitize_one_line_ui`]) bounded by [`MAX_JOB_NAME_CHARS`] and
    /// [`MAX_JOB_SUMMARY_CHARS`], so no row can smuggle escape sequences or
    /// extra lines into a card.
    #[must_use]
    pub fn new(index: usize, name: impl Into<String>, summary: impl Into<String>) -> Self {
        Self {
            index,
            name: sanitize_one_line_ui(&name.into(), MAX_JOB_NAME_CHARS),
            summary: sanitize_one_line_ui(&summary.into(), MAX_JOB_SUMMARY_CHARS),
        }
    }
}

/// One waiting approval in a gateway session's FIFO queue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PendingApprovalEntry {
    /// Stable request identifier used by `/approve <id>`.
    pub request_id: String,
    /// Session whose queue holds this request.
    pub session_key: String,
    /// Kind of card to draw.
    pub kind: ApprovalKind,
    /// Approval key the answer is persisted under.
    pub pattern_key: String,
    /// Batched schedule rows, when this card lists several jobs.
    ///
    /// Command and unknown-kind cards never carry rows: rows attached to
    /// them are dropped, and rows from any source are re-sanitized.
    pub jobs: Vec<ScheduleJobRow>,
    /// The change a guarded file write draws, next to its text preview.
    ///
    /// Only a file-write card carries a diff: one attached to any other kind
    /// of card is dropped, and a kept diff is re-sanitized and bounded. Left
    /// out entirely on the wire when there is none, so clients that do not
    /// know the field see the card they always saw.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_diff: Option<ApprovalFileDiff>,
}

/// Raw wire shape of [`PendingApprovalEntry`]; deserializing always rebuilds
/// through [`PendingApprovalEntry::new`], [`PendingApprovalEntry::with_jobs`],
/// and [`PendingApprovalEntry::with_file_diff`] so untrusted JSON cannot skip
/// the field sanitizer or the row normalization.
#[derive(Debug, Clone, Deserialize)]
struct RawPendingApprovalEntry {
    request_id: String,
    session_key: String,
    kind: ApprovalKind,
    pattern_key: String,
    /// A card that omits the rows simply carries none; the bounded visitor
    /// still caps and re-validates every row a present array does carry.
    #[serde(default)]
    jobs: BoundedScheduleJobs,
    #[serde(default)]
    file_diff: Option<ApprovalFileDiff>,
}

/// Wire `jobs` array streamed so at most [`MAX_SCHEDULE_JOBS`] rows are ever
/// retained; later rows still deserialize and validate, but they are dropped
/// without being accumulated, so a hostile array cannot pre-size the buffer.
///
/// The default is the empty row list a card that omits `jobs` carries.
#[derive(Debug, Clone, Default)]
struct BoundedScheduleJobs(Vec<ScheduleJobRow>);

impl<'de> Deserialize<'de> for BoundedScheduleJobs {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_seq(ScheduleJobsVisitor)
    }
}

/// Visitor streaming a `jobs` array into at most [`MAX_SCHEDULE_JOBS`] rows.
struct ScheduleJobsVisitor;

impl<'de> Visitor<'de> for ScheduleJobsVisitor {
    type Value = BoundedScheduleJobs;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "a sequence of at most {MAX_SCHEDULE_JOBS} job rows"
        )
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let cap = seq.size_hint().unwrap_or(0).min(MAX_SCHEDULE_JOBS);
        let mut jobs = Vec::with_capacity(cap);
        while let Some(row) = seq.next_element::<ScheduleJobRow>()? {
            if jobs.len() >= MAX_SCHEDULE_JOBS {
                continue;
            }
            jobs.push(row);
        }
        Ok(BoundedScheduleJobs(jobs))
    }
}

impl<'de> Deserialize<'de> for PendingApprovalEntry {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = RawPendingApprovalEntry::deserialize(deserializer)?;
        let entry =
            PendingApprovalEntry::new(raw.request_id, raw.session_key, raw.kind, raw.pattern_key)
                .with_jobs(raw.jobs.0);
        Ok(match raw.file_diff {
            Some(file_diff) => entry.with_file_diff(file_diff),
            None => entry,
        })
    }
}

impl PendingApprovalEntry {
    /// Build a waiting approval entry.
    ///
    /// The request id, session key, and approval key collapse to one sanitized
    /// line so a deserialized or hand-built entry can never smuggle escapes or
    /// extra lines into a card or its reply.
    #[must_use]
    pub fn new(
        request_id: impl Into<String>,
        session_key: impl Into<String>,
        kind: ApprovalKind,
        pattern_key: impl Into<String>,
    ) -> Self {
        Self {
            request_id: sanitize_one_line_ui(&request_id.into(), MAX_JOB_NAME_CHARS),
            session_key: sanitize_one_line_ui(&session_key.into(), MAX_JOB_NAME_CHARS),
            kind,
            pattern_key: sanitize_one_line_ui(&pattern_key.into(), MAX_JOB_NAME_CHARS),
            jobs: Vec::new(),
            file_diff: None,
        }
    }

    /// Attach batched schedule rows.
    ///
    /// Command and unknown-kind cards never list job rows, so their rows are
    /// dropped instead of attached; rows kept on schedule and edit cards are
    /// re-sanitized.
    #[must_use]
    pub fn with_jobs(mut self, jobs: Vec<ScheduleJobRow>) -> Self {
        self.jobs = jobs;
        normalize_entry(&mut self);
        self
    }

    /// Attach the change a guarded file write makes.
    ///
    /// Only a file-write card keeps its diff: one attached to any other kind
    /// of card is dropped, and a kept diff is re-sanitized and bounded.
    #[must_use]
    pub fn with_file_diff(mut self, file_diff: ApprovalFileDiff) -> Self {
        self.file_diff = Some(file_diff);
        normalize_entry(&mut self);
        self
    }

    /// Whether this entry is an optional model-suggested schedule card.
    ///
    /// Only a `schedule` card carrying the persisted `cron_create` key is
    /// optional. Command cards, outward-acting job cards (their own once-only
    /// key), and edit cards are always required.
    #[must_use]
    pub fn is_optional_card(&self) -> bool {
        is_optional_card(self)
    }
}

/// Strip what a waiting entry must never carry, whatever built it.
///
/// The request id, session key, and approval key collapse to one sanitized
/// line and the row list is truncated to [`MAX_SCHEDULE_JOBS`], so a
/// hand-built entry obeys the same bounds as a deserialized one. Command,
/// file-write, and unknown-kind cards lose smuggled job rows, kept rows are
/// re-sanitized, and only a file-write card keeps a diff, re-sanitized.
fn normalize_entry(entry: &mut PendingApprovalEntry) {
    entry.request_id = sanitize_one_line_ui(&entry.request_id, MAX_JOB_NAME_CHARS);
    entry.session_key = sanitize_one_line_ui(&entry.session_key, MAX_JOB_NAME_CHARS);
    entry.pattern_key = sanitize_one_line_ui(&entry.pattern_key, MAX_JOB_NAME_CHARS);
    entry.jobs.truncate(MAX_SCHEDULE_JOBS);
    entry.file_diff = match (entry.kind, entry.file_diff.take()) {
        (ApprovalKind::FileWrite, Some(file_diff)) => Some(ApprovalFileDiff::new(
            &file_diff.path,
            &file_diff.diff,
            file_diff.partial,
        )),
        _ => None,
    };
    if matches!(
        entry.kind,
        ApprovalKind::Command | ApprovalKind::FileWrite | ApprovalKind::Other
    ) {
        entry.jobs = Vec::new();
        return;
    }
    for row in &mut entry.jobs {
        row.name = sanitize_one_line_ui(&row.name, MAX_JOB_NAME_CHARS);
        row.summary = sanitize_one_line_ui(&row.summary, MAX_JOB_SUMMARY_CHARS);
    }
}

/// One optional card withdrawn by new user input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DismissedApproval {
    /// Session that held the card.
    pub session_key: String,
    /// Stable request identifier of the withdrawn card.
    pub request_id: String,
    /// Why the suggestion was withdrawn.
    pub cause: String,
}

/// Raw wire shape of [`DismissedApproval`]; deserializing always rebuilds
/// through [`DismissedApproval::new`] so untrusted JSON cannot skip the
/// one-line sanitizer on the cause and the identifiers.
#[derive(Debug, Clone, Deserialize)]
struct RawDismissedApproval {
    session_key: String,
    request_id: String,
    cause: String,
}

impl<'de> Deserialize<'de> for DismissedApproval {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = RawDismissedApproval::deserialize(deserializer)?;
        Ok(DismissedApproval::new(
            raw.session_key,
            raw.request_id,
            raw.cause,
        ))
    }
}

impl DismissedApproval {
    /// Build a withdrawn-card record.
    ///
    /// The cause collapses to one sanitized line bounded like a card summary,
    /// and the identifiers collapse to one sanitized line too, so a record
    /// built from untrusted JSON can never smuggle escapes or extra lines into
    /// the withdrawn-card history.
    #[must_use]
    pub fn new(
        session_key: impl Into<String>,
        request_id: impl Into<String>,
        cause: impl Into<String>,
    ) -> Self {
        Self {
            session_key: sanitize_one_line_ui(&session_key.into(), MAX_JOB_NAME_CHARS),
            request_id: sanitize_one_line_ui(&request_id.into(), MAX_JOB_NAME_CHARS),
            cause: sanitize_one_line_ui(&cause.into(), MAX_JOB_SUMMARY_CHARS),
        }
    }
}

/// Typed queue of waiting approvals.
///
/// A `(session_key, request_id)` pair names at most one entry (the first
/// wins), the queue holds at most [`MAX_QUEUE_ENTRIES`] entries, and the
/// withdrawn-card history keeps at most [`MAX_DISMISSED_HISTORY`] records.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct PendingApprovalQueue {
    entries: Vec<PendingApprovalEntry>,
    dismissed: Vec<DismissedApproval>,
}

/// Wire `entries` array streamed so at most [`MAX_QUEUE_ENTRIES`] approvals are
/// ever retained. Every element still deserializes and validates so wire
/// compatibility holds past the bound; a duplicate pair loses to the first
/// entry that holds it, and later elements are dropped without being
/// accumulated into the buffer.
#[derive(Debug, Clone)]
struct BoundedEntries(Vec<PendingApprovalEntry>);

impl<'de> Deserialize<'de> for BoundedEntries {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_seq(EntriesVisitor)
    }
}

/// Visitor streaming an `entries` array into at most [`MAX_QUEUE_ENTRIES`] approvals.
struct EntriesVisitor;

impl<'de> Visitor<'de> for EntriesVisitor {
    type Value = BoundedEntries;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "a sequence of at most {MAX_QUEUE_ENTRIES} pending approvals"
        )
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let cap = seq.size_hint().unwrap_or(0).min(MAX_QUEUE_ENTRIES);
        let mut entries: Vec<PendingApprovalEntry> = Vec::with_capacity(cap);
        let mut seen: HashSet<(String, String)> = HashSet::with_capacity(cap);
        while let Some(entry) = seq.next_element::<PendingApprovalEntry>()? {
            if entries.len() >= MAX_QUEUE_ENTRIES {
                continue;
            }
            let key = (entry.session_key.clone(), entry.request_id.clone());
            if !seen.insert(key) {
                continue;
            }
            entries.push(entry);
        }
        Ok(BoundedEntries(entries))
    }
}

/// Wire `dismissed` array streamed through a ring buffer that keeps the newest
/// [`MAX_DISMISSED_HISTORY`] records while every element still deserializes and
/// validates, then collected into a fresh exactly-sized vector so no
/// attacker-sized capacity survives.
#[derive(Debug, Clone)]
struct BoundedDismissed(Vec<DismissedApproval>);

impl<'de> Deserialize<'de> for BoundedDismissed {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_seq(DismissedVisitor)
    }
}

/// Visitor streaming a `dismissed` array through a newest-kept ring buffer.
struct DismissedVisitor;

impl<'de> Visitor<'de> for DismissedVisitor {
    type Value = BoundedDismissed;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "a sequence of at most {MAX_DISMISSED_HISTORY} dismissed approvals"
        )
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let cap = seq.size_hint().unwrap_or(0).min(MAX_DISMISSED_HISTORY);
        let mut ring = VecDeque::with_capacity(cap);
        while let Some(record) = seq.next_element::<DismissedApproval>()? {
            if ring.len() == MAX_DISMISSED_HISTORY {
                ring.pop_front();
            }
            ring.push_back(record);
        }
        let mut dismissed = Vec::with_capacity(ring.len());
        dismissed.extend(ring);
        Ok(BoundedDismissed(dismissed))
    }
}

/// Raw wire shape of [`PendingApprovalQueue`]; deserializing always rebuilds
/// through the bounded streaming visitors so untrusted JSON cannot smuggle
/// duplicate pairs or oversized arrays past the queue's own bounds before they
/// are applied.
#[derive(Debug, Clone, Deserialize)]
struct RawPendingApprovalQueue {
    entries: BoundedEntries,
    dismissed: BoundedDismissed,
}

impl<'de> Deserialize<'de> for PendingApprovalQueue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = RawPendingApprovalQueue::deserialize(deserializer)?;
        Ok(PendingApprovalQueue {
            entries: raw.entries.0,
            dismissed: raw.dismissed.0,
        })
    }
}

impl PendingApprovalQueue {
    /// Build a queue from entries in arrival order.
    ///
    /// The first entry of each `(session_key, request_id)` pair wins and
    /// later duplicates are dropped, so a queue built from untrusted data
    /// never holds two approvals under one id. Only the first
    /// [`MAX_QUEUE_ENTRIES`] entries are kept.
    #[must_use]
    pub fn with_entries(entries: impl IntoIterator<Item = PendingApprovalEntry>) -> Self {
        let mut queue = Self::default();
        for entry in entries {
            queue.enqueue(entry);
        }
        queue
    }

    /// Append a waiting approval.
    ///
    /// A `(session_key, request_id)` pair names one approval, so a second
    /// entry with a pair already waiting is refused: a smuggled optional card
    /// can never collide with, or amplify, a required card already queued.
    /// Entries are also refused once the queue holds [`MAX_QUEUE_ENTRIES`]
    /// approvals, so a flooded queue cannot evict a waiting approval.
    pub fn enqueue(&mut self, mut entry: PendingApprovalEntry) {
        normalize_entry(&mut entry);
        if self.entries.len() >= MAX_QUEUE_ENTRIES
            || self.entries.iter().any(|waiting| {
                waiting.session_key == entry.session_key && waiting.request_id == entry.request_id
            })
        {
            return;
        }
        self.entries.push(entry);
    }

    /// Read every waiting approval in arrival order.
    #[must_use]
    pub fn entries(&self) -> &[PendingApprovalEntry] {
        &self.entries
    }

    /// Read the optional cards withdrawn so far, oldest first, bounded to
    /// [`MAX_DISMISSED_HISTORY`] records.
    #[must_use]
    pub fn dismissed(&self) -> &[DismissedApproval] {
        &self.dismissed
    }

    /// Whether no approval waits in any session.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of waiting approvals across every session.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Copies of the pending approvals among `request_ids`, in queue order.
    ///
    /// This is what a typed `/approve` or `/deny` is about to answer, so its
    /// reply can say what it answered.
    #[must_use]
    pub fn pending_gateway_approvals(
        &self,
        session_key: &str,
        request_ids: &[String],
    ) -> Vec<PendingApprovalEntry> {
        pending_gateway_approvals(self, session_key, request_ids)
    }

    /// Whether anything other than an optional suggestion waits in a session.
    #[must_use]
    pub fn has_required_approval(&self, session_key: &str) -> bool {
        has_required_approval(self, session_key)
    }

    /// Remove one waiting approval by session and request id.
    pub fn resolve(&mut self, session_key: &str, request_id: &str) -> Option<PendingApprovalEntry> {
        resolve(self, session_key, request_id)
    }

    /// Remove every named waiting approval in a session, in queue order.
    pub fn resolve_all(
        &mut self,
        session_key: &str,
        request_ids: &[String],
    ) -> Vec<PendingApprovalEntry> {
        resolve_all(self, session_key, request_ids)
    }

    /// Withdraw optional suggestion cards in a session, returning how many.
    ///
    /// `request_ids` `None` withdraws every optional card in the session;
    /// `Some(ids)` limits withdrawal to those requests. Required approvals
    /// are never touched, and the withdrawal history keeps only the newest
    /// [`MAX_DISMISSED_HISTORY`] records.
    pub fn dismiss_optional_cards(
        &mut self,
        session_key: &str,
        request_ids: Option<&[String]>,
        cause: &str,
    ) -> usize {
        dismiss_optional_cards(self, session_key, request_ids, cause)
    }

    /// Resolve the request ids a typed answer targets.
    ///
    /// `None` means the answer is ambiguous because a required approval and
    /// an optional suggestion both wait and no target was named. A deny is
    /// never ambiguous: it safely denies the required approval.
    #[must_use]
    pub fn typed_answer_targets(
        &self,
        session_key: &str,
        target: Option<AnswerTarget>,
        resolve_all: bool,
        approve: bool,
    ) -> Option<Vec<String>> {
        typed_answer_targets(self, session_key, target, resolve_all, approve)
    }
}

/// Which class of waiting approval a typed answer explicitly names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnswerTarget {
    /// Only suggestion cards, or required schedule and edit cards that list
    /// job rows. Command and unknown-kind cards never match.
    Jobs,
    /// Only required approvals: commands, outward jobs, and edits.
    Command,
}

impl AnswerTarget {
    /// Parse the explicit target word a user typed.
    #[must_use]
    pub fn from_wire(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "jobs" => Some(Self::Jobs),
            "command" => Some(Self::Command),
            _ => None,
        }
    }
}

/// Whether the schedule-card check runs before or inside the live asking turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScheduleCardPhase {
    /// Preflight check outside the live asking turn.
    #[default]
    Preflight,
    /// Decision inside the turn that would show the card.
    Live,
}

/// Facts a schedule-card decision reads from the current turn.
#[derive(Debug, Clone, Copy)]
pub struct ScheduleCardContext<'a> {
    /// Session platform, when a gateway session is bound.
    pub platform: Option<&'a str>,
    /// Session key whose persisted approvals apply.
    pub session_key: Option<&'a str>,
    /// Whether the gate is deciding inside the turn that would show the card.
    pub phase: ScheduleCardPhase,
    /// Approval key the caller is checking.
    pub pattern_key: &'a str,
    /// Gateway-frozen launch source (`cli`, `kanban`, `oneshot`, ...).
    pub launch_source: &'a str,
    /// Whether the approval context already knows no person can answer.
    pub no_user_can_answer: bool,
    /// Whether `session_key` already holds `pattern_key`.
    pub session_approved: bool,
    /// Whether a card would reach someone right now.
    pub card_answerable: bool,
}

impl<'a> ScheduleCardContext<'a> {
    /// Start from the standard new-job approval key and no bound platform.
    #[must_use]
    pub const fn new(pattern_key: &'a str) -> Self {
        Self {
            platform: None,
            session_key: None,
            phase: ScheduleCardPhase::Preflight,
            pattern_key,
            launch_source: "",
            no_user_can_answer: false,
            session_approved: false,
            card_answerable: false,
        }
    }

    /// Bind the session platform.
    #[must_use]
    pub const fn with_platform(mut self, platform: &'a str) -> Self {
        self.platform = Some(platform);
        self
    }

    /// Bind the session key.
    #[must_use]
    pub const fn with_session(mut self, session_key: &'a str) -> Self {
        self.session_key = Some(session_key);
        self
    }

    /// Bind the gateway launch source.
    #[must_use]
    pub const fn with_launch_source(mut self, launch_source: &'a str) -> Self {
        self.launch_source = launch_source;
        self
    }

    /// Mark whether the gate is inside the asking turn.
    #[must_use]
    pub const fn live(mut self, live: bool) -> Self {
        self.phase = if live {
            ScheduleCardPhase::Live
        } else {
            ScheduleCardPhase::Preflight
        };
        self
    }

    /// Mark whether the approval context knows nobody can answer.
    #[must_use]
    pub const fn without_user(mut self, no_user_can_answer: bool) -> Self {
        self.no_user_can_answer = no_user_can_answer;
        self
    }

    /// Mark whether the session already granted this approval key.
    #[must_use]
    pub const fn approved(mut self, session_approved: bool) -> Self {
        self.session_approved = session_approved;
        self
    }

    /// Mark whether a card would reach someone now.
    #[must_use]
    pub const fn answerable(mut self, card_answerable: bool) -> Self {
        self.card_answerable = card_answerable;
        self
    }
}

/// Whether a waiting entry is an optional model-suggested schedule card.
#[must_use]
pub fn is_optional_card(entry: &PendingApprovalEntry) -> bool {
    is_optional_card_values(entry.kind, &entry.pattern_key)
}

/// Whether raw card fields describe an optional model-suggested schedule card.
#[must_use]
pub fn is_optional_card_values(kind: ApprovalKind, pattern_key: &str) -> bool {
    kind == ApprovalKind::Schedule && pattern_key.trim() == SCHEDULE_PATTERN_KEY
}

/// Whether wire card fields describe an optional model-suggested schedule card.
#[must_use]
pub fn is_optional_card_fields(kind: &str, pattern_key: &str) -> bool {
    is_optional_card_values(ApprovalKind::from_wire(kind), pattern_key)
}

/// Remove one waiting approval by session and request id.
pub fn resolve(
    queue: &mut PendingApprovalQueue,
    session_key: &str,
    request_id: &str,
) -> Option<PendingApprovalEntry> {
    let index = queue
        .entries
        .iter()
        .position(|entry| entry.session_key == session_key && entry.request_id == request_id)?;
    Some(queue.entries.remove(index))
}

/// Remove every named waiting approval in a session, in queue order.
pub fn resolve_all(
    queue: &mut PendingApprovalQueue,
    session_key: &str,
    request_ids: &[String],
) -> Vec<PendingApprovalEntry> {
    let wanted: HashSet<&str> = request_ids.iter().map(String::as_str).collect();
    let mut removed = Vec::new();
    queue.entries.retain(|entry| {
        let matches =
            entry.session_key == session_key && wanted.contains(entry.request_id.as_str());
        if matches {
            removed.push(entry.clone());
        }
        !matches
    });
    removed
}

/// Copies of the pending approvals among `request_ids`, in queue order.
#[must_use]
pub fn pending_gateway_approvals(
    queue: &PendingApprovalQueue,
    session_key: &str,
    request_ids: &[String],
) -> Vec<PendingApprovalEntry> {
    let wanted: HashSet<&str> = request_ids.iter().map(String::as_str).collect();
    queue
        .entries
        .iter()
        .filter(|entry| {
            entry.session_key == session_key && wanted.contains(entry.request_id.as_str())
        })
        .cloned()
        .collect()
}

/// Whether anything other than an optional suggestion waits in a session.
#[must_use]
pub fn has_required_approval(queue: &PendingApprovalQueue, session_key: &str) -> bool {
    queue
        .entries
        .iter()
        .any(|entry| entry.session_key == session_key && !is_optional_card(entry))
}

/// Withdraw optional suggestion cards, returning how many were removed.
///
/// A withdrawal is never a deny or an allow, so nothing is saved. Required
/// approvals named in `request_ids` remain exactly as they were. The cause is
/// collapsed to one sanitized line, and the history keeps only the newest
/// [`MAX_DISMISSED_HISTORY`] records.
pub fn dismiss_optional_cards(
    queue: &mut PendingApprovalQueue,
    session_key: &str,
    request_ids: Option<&[String]>,
    cause: &str,
) -> usize {
    let wanted: Option<HashSet<&str>> =
        request_ids.map(|ids| ids.iter().map(String::as_str).collect());
    let cause = sanitize_one_line_ui(cause, MAX_JOB_SUMMARY_CHARS);
    let mut dismissed = Vec::new();
    queue.entries.retain(|entry| {
        let selected = wanted
            .as_ref()
            .is_none_or(|ids| ids.contains(entry.request_id.as_str()));
        if entry.session_key == session_key && selected && is_optional_card(entry) {
            dismissed.push(DismissedApproval {
                session_key: entry.session_key.clone(),
                request_id: entry.request_id.clone(),
                cause: cause.clone(),
            });
            false
        } else {
            true
        }
    });
    let count = dismissed.len();
    queue.dismissed.extend(dismissed);
    if queue.dismissed.len() > MAX_DISMISSED_HISTORY {
        let overflow = queue.dismissed.len() - MAX_DISMISSED_HISTORY;
        queue.dismissed.drain(..overflow);
    }
    count
}

/// Whether a required card legitimately lists job rows for a `jobs` answer.
///
/// Only schedule and edit cards carry rows; a command or unknown-kind card
/// with rows attached (hand-built or deserialized) is never a `jobs` target.
fn is_required_job_card(entry: &PendingApprovalEntry) -> bool {
    !is_optional_card(entry)
        && matches!(
            entry.kind,
            ApprovalKind::Schedule | ApprovalKind::ScheduleEdit
        )
        && !entry.jobs.is_empty()
}

/// Resolve the request ids a typed `/approve` / `/deny` answers, oldest first.
///
/// * `target == Some(Jobs)`: only suggestion cards, or required schedule and
///   edit cards listing job rows. Command and unknown-kind cards never match,
///   whatever rows they carry. An approve is also refused (`None`) while both
///   a required job card and a suggestion wait: the answer might have meant
///   either, and approving the wrong one is irreversible.
/// * `target == Some(Command)`: only required approvals.
/// * `target == None`: unambiguous unless a required approval and a suggestion
///   both wait. An approve then answers nothing (`None`), so an answer meant for
///   the suggestion can never authorize the command. A deny still denies the
///   required approval; refusing is never unsafe.
/// * `resolve_all` keeps every matching request; otherwise only the oldest.
#[must_use]
pub fn typed_answer_targets(
    queue: &PendingApprovalQueue,
    session_key: &str,
    target: Option<AnswerTarget>,
    resolve_all: bool,
    approve: bool,
) -> Option<Vec<String>> {
    let entries: Vec<&PendingApprovalEntry> = queue
        .entries
        .iter()
        .filter(|entry| entry.session_key == session_key)
        .collect();
    let optional: Vec<&PendingApprovalEntry> = entries
        .iter()
        .copied()
        .filter(|entry| is_optional_card(entry))
        .collect();
    let required: Vec<&PendingApprovalEntry> = entries
        .iter()
        .copied()
        .filter(|entry| !is_optional_card(entry))
        .collect();
    let required_jobs: Vec<&PendingApprovalEntry> = required
        .iter()
        .copied()
        .filter(|entry| is_required_job_card(entry))
        .collect();

    let picked: Vec<&PendingApprovalEntry> = match target {
        Some(AnswerTarget::Jobs) => {
            if approve && !required_jobs.is_empty() && !optional.is_empty() {
                return None;
            }
            entries
                .into_iter()
                .filter(|entry| is_optional_card(entry) || is_required_job_card(entry))
                .collect()
        }
        Some(AnswerTarget::Command) => required,
        None if approve && !required.is_empty() && !optional.is_empty() => return None,
        None if !required.is_empty() => required,
        None => optional,
    };

    let mut ids: Vec<String> = picked
        .into_iter()
        .map(|entry| entry.request_id.clone())
        .collect();
    if !resolve_all {
        ids.truncate(1);
    }
    Some(ids)
}

/// Why a model-created job would be saved without a schedule card, or `None`
/// when a card is shown.
///
/// Unattended runner/platform turns and known-unanswerable contexts skip the
/// card; platform and launch source are matched after trimming and
/// ASCII-lowercasing, so `"CRON"` or `" kanban "` cannot dodge the check. A
/// session that already granted the schedule-card approval key skips it too:
/// no other approval key is ever reported as already granted through this
/// path, so an outward-acting job or an edit always keeps its card. `live`
/// additionally requires a bound notifier on the current surface.
#[must_use]
pub fn schedule_card_skip_reason(context: &ScheduleCardContext<'_>) -> Option<&'static str> {
    let platform = context.platform.unwrap_or_default().trim();
    if NO_SCHEDULE_CARD_PLATFORMS
        .iter()
        .any(|known| known.eq_ignore_ascii_case(platform))
        || context.no_user_can_answer
        || NO_SCHEDULE_CARD_SOURCES
            .iter()
            .any(|known| known.eq_ignore_ascii_case(context.launch_source.trim()))
    {
        return Some(NOBODY_CAN_ANSWER);
    }
    if context.session_key.is_some()
        && context.session_approved
        && context.pattern_key.trim() == SCHEDULE_PATTERN_KEY
    {
        return Some(ALREADY_ALLOWED);
    }
    if context.phase == ScheduleCardPhase::Live && !context.card_answerable {
        return Some(NOBODY_CAN_ANSWER);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(
        request_id: &str,
        session_key: &str,
        kind: ApprovalKind,
        pattern_key: &str,
    ) -> PendingApprovalEntry {
        PendingApprovalEntry::new(request_id, session_key, kind, pattern_key)
    }

    fn raw_command_entry(jobs: Vec<ScheduleJobRow>) -> PendingApprovalEntry {
        PendingApprovalEntry {
            request_id: "wire".to_owned(),
            session_key: "s".to_owned(),
            kind: ApprovalKind::Command,
            pattern_key: "command".to_owned(),
            jobs,
            file_diff: None,
        }
    }

    #[test]
    fn only_schedule_create_cards_are_optional() {
        let optional = entry("1", "s", ApprovalKind::Schedule, SCHEDULE_PATTERN_KEY);
        assert!(is_optional_card(&optional));

        for required in [
            entry("2", "s", ApprovalKind::Command, SCHEDULE_PATTERN_KEY),
            entry("3", "s", ApprovalKind::Schedule, "cron_create_outward"),
            entry("4", "s", ApprovalKind::ScheduleEdit, SCHEDULE_PATTERN_KEY),
            entry("5", "s", ApprovalKind::Other, SCHEDULE_PATTERN_KEY),
        ] {
            assert!(!is_optional_card(&required), "{required:?}");
        }
    }

    #[test]
    fn two_schedule_cards_with_one_name_never_coalesce_and_keep_their_own_jobs() {
        let first =
            entry("first", "s", ApprovalKind::Schedule, SCHEDULE_PATTERN_KEY).with_jobs(vec![
                ScheduleJobRow::new(1, "Pack", "a"),
                ScheduleJobRow::new(2, "Leave", "b"),
            ]);
        let second = entry("second", "s", ApprovalKind::Schedule, SCHEDULE_PATTERN_KEY)
            .with_jobs(vec![ScheduleJobRow::new(1, "Pack", "a")]);
        let mut queue = PendingApprovalQueue::with_entries([first, second]);
        assert_eq!(queue.len(), 2);
        assert_eq!(
            queue.entries().first().map(|entry| entry.jobs.len()),
            Some(2)
        );
        assert_eq!(
            queue.entries().get(1).map(|entry| entry.jobs.len()),
            Some(1)
        );
        assert_eq!(queue.dismissed().len(), 0);

        assert_eq!(
            queue.typed_answer_targets("s", Some(AnswerTarget::Jobs), true, true),
            Some(vec!["first".to_owned(), "second".to_owned()])
        );
        assert_eq!(
            queue.typed_answer_targets("s", Some(AnswerTarget::Jobs), false, true),
            Some(vec!["first".to_owned()])
        );

        assert_eq!(
            queue.dismiss_optional_cards("s", Some(&["first".to_owned()]), DISMISSED_BY_INPUT),
            1
        );
        assert_eq!(queue.len(), 1);
        assert_eq!(
            queue
                .entries()
                .first()
                .map(|entry| entry.request_id.as_str()),
            Some("second")
        );
        assert_eq!(
            queue.dismissed().first().map(|entry| entry.cause.as_str()),
            Some(DISMISSED_BY_INPUT)
        );
    }

    #[test]
    fn required_and_optional_waiting_make_bare_approve_ambiguous_but_deny_safe() {
        let mut queue = PendingApprovalQueue::with_entries([
            entry("cmd", "s", ApprovalKind::Command, "command"),
            entry("suggest", "s", ApprovalKind::Schedule, SCHEDULE_PATTERN_KEY),
        ]);
        assert_eq!(queue.typed_answer_targets("s", None, false, true), None);
        assert_eq!(
            queue.typed_answer_targets("s", None, false, false),
            Some(vec!["cmd".to_owned()])
        );
        assert_eq!(
            queue.typed_answer_targets("s", None, true, false),
            Some(vec!["cmd".to_owned()])
        );
        assert_eq!(
            queue.typed_answer_targets("s", Some(AnswerTarget::Jobs), false, true),
            Some(vec!["suggest".to_owned()])
        );
        assert_eq!(
            queue.typed_answer_targets("s", Some(AnswerTarget::Command), true, true),
            Some(vec!["cmd".to_owned()])
        );

        assert!(queue.has_required_approval("s"));
        assert_eq!(
            queue.dismiss_optional_cards("s", None, DISMISSED_BY_INPUT),
            1
        );
        assert!(queue.has_required_approval("s"));
        assert_eq!(queue.len(), 1);
    }

    #[test]
    fn dismiss_never_touches_required_cards_even_when_named() {
        let mut queue = PendingApprovalQueue::with_entries([
            entry(
                "outward",
                "s",
                ApprovalKind::Schedule,
                "cron_create_outward",
            ),
            entry("edit", "s", ApprovalKind::ScheduleEdit, "cron_update"),
            entry("suggest", "s", ApprovalKind::Schedule, SCHEDULE_PATTERN_KEY),
        ]);
        let ids = vec![
            "outward".to_owned(),
            "edit".to_owned(),
            "suggest".to_owned(),
        ];
        assert_eq!(
            queue.dismiss_optional_cards("s", Some(&ids), DISMISSED_BY_INPUT),
            1
        );
        assert_eq!(
            queue
                .entries()
                .iter()
                .map(|entry| entry.request_id.as_str())
                .collect::<Vec<_>>(),
            vec!["outward", "edit"]
        );
    }

    #[test]
    fn pending_gateway_approvals_returns_only_named_requests_in_order() {
        let queue = PendingApprovalQueue::with_entries([
            entry("a", "s", ApprovalKind::Command, "command"),
            entry("b", "other", ApprovalKind::Command, "command"),
            entry("c", "s", ApprovalKind::Schedule, SCHEDULE_PATTERN_KEY),
        ]);
        let ids = vec!["c".to_owned(), "a".to_owned(), "missing".to_owned()];
        let pending = pending_gateway_approvals(&queue, "s", &ids);
        assert_eq!(
            pending
                .iter()
                .map(|entry| entry.request_id.as_str())
                .collect::<Vec<_>>(),
            vec!["a", "c"]
        );
        assert_eq!(pending_gateway_approvals(&queue, "s", &[]).len(), 0);
    }

    #[test]
    fn skip_reason_covers_unattended_sources_platforms_grants_and_live_surfaces() {
        let base = ScheduleCardContext::new(SCHEDULE_PATTERN_KEY);
        assert_eq!(schedule_card_skip_reason(&base), None);

        assert_eq!(
            schedule_card_skip_reason(&base.with_launch_source("kanban")),
            Some(NOBODY_CAN_ANSWER)
        );
        assert_eq!(
            schedule_card_skip_reason(&base.with_launch_source("oneshot")),
            Some(NOBODY_CAN_ANSWER)
        );
        for platform in ["cron", "batch", "webhook", "msgraph_webhook", "api_server"] {
            assert_eq!(
                schedule_card_skip_reason(&base.with_platform(platform)),
                Some(NOBODY_CAN_ANSWER),
                "{platform}"
            );
        }
        assert_eq!(
            schedule_card_skip_reason(&base.without_user(true)),
            Some(NOBODY_CAN_ANSWER)
        );
        assert_eq!(
            schedule_card_skip_reason(&base.with_session("s").approved(true).with_platform("cli")),
            Some(ALREADY_ALLOWED)
        );
        assert_eq!(
            schedule_card_skip_reason(&base.live(true).answerable(false)),
            Some(NOBODY_CAN_ANSWER)
        );
        assert_eq!(
            schedule_card_skip_reason(&base.live(true).answerable(true)),
            None
        );
    }

    #[test]
    fn bare_answers_follow_fifo_and_deny_only_optional_when_nothing_required_waits() {
        let queue = PendingApprovalQueue::with_entries([
            entry(
                "suggest-1",
                "s",
                ApprovalKind::Schedule,
                SCHEDULE_PATTERN_KEY,
            ),
            entry(
                "suggest-2",
                "s",
                ApprovalKind::Schedule,
                SCHEDULE_PATTERN_KEY,
            ),
        ]);
        assert_eq!(
            queue.typed_answer_targets("s", None, false, true),
            Some(vec!["suggest-1".to_owned()])
        );
        assert_eq!(
            queue.typed_answer_targets("s", None, true, true),
            Some(vec!["suggest-1".to_owned(), "suggest-2".to_owned()])
        );
        assert_eq!(
            queue.typed_answer_targets("s", Some(AnswerTarget::Command), true, true),
            Some(Vec::<String>::new())
        );
        assert_eq!(AnswerTarget::from_wire(" JOBS "), Some(AnswerTarget::Jobs));
        assert_eq!(AnswerTarget::from_wire("everything"), None);
    }

    #[test]
    fn command_and_unknown_cards_never_carry_or_match_job_rows() {
        let command = entry("cmd", "s", ApprovalKind::Command, "command")
            .with_jobs(vec![ScheduleJobRow::new(1, "smuggled", "acts now")]);
        assert_eq!(command.jobs, Vec::new());
        let unknown = entry("odd", "s", ApprovalKind::Other, "odd_key")
            .with_jobs(vec![ScheduleJobRow::new(1, "unknown", "acts later")]);
        assert_eq!(unknown.jobs, Vec::new());

        // An entry that skipped every builder (hand-built) keeps its rows, but
        // the `jobs` answer still refuses to match them; deserialized entries
        // lose command and unknown rows through the builders.
        let queue = PendingApprovalQueue {
            entries: vec![
                command,
                unknown,
                raw_command_entry(vec![ScheduleJobRow::new(1, "wire", "payload")]),
            ],
            dismissed: Vec::new(),
        };
        assert_eq!(queue.len(), 3);
        assert_eq!(
            queue.typed_answer_targets("s", Some(AnswerTarget::Jobs), true, true),
            Some(Vec::<String>::new())
        );
        assert_eq!(
            queue.typed_answer_targets("s", Some(AnswerTarget::Jobs), true, false),
            Some(Vec::<String>::new())
        );
        assert_eq!(
            queue.typed_answer_targets("s", Some(AnswerTarget::Command), true, true),
            Some(vec!["cmd".to_owned(), "odd".to_owned(), "wire".to_owned()])
        );

        // Enqueueing the raw entry clears its rows as well.
        let mut cleaned = PendingApprovalQueue::default();
        cleaned.enqueue(raw_command_entry(vec![ScheduleJobRow::new(
            1, "wire", "payload",
        )]));
        assert_eq!(
            cleaned.entries().first().map(|card| card.jobs.len()),
            Some(0)
        );
    }

    #[test]
    fn approve_jobs_fails_closed_when_required_job_cards_and_suggestions_wait() {
        let mut queue = PendingApprovalQueue::with_entries([
            entry("cmd", "s", ApprovalKind::Command, "command"),
            entry(
                "outward",
                "s",
                ApprovalKind::Schedule,
                "cron_create_outward",
            )
            .with_jobs(vec![ScheduleJobRow::new(1, "Export", "sends mail")]),
            entry("edit", "s", ApprovalKind::ScheduleEdit, "cron_update")
                .with_jobs(vec![ScheduleJobRow::new(1, "Mute", "stops alerts")]),
            entry("suggest", "s", ApprovalKind::Schedule, SCHEDULE_PATTERN_KEY),
        ]);
        // Required job cards and a suggestion both wait: `/approve jobs`
        // might have meant either, so it answers nothing.
        assert_eq!(
            queue.typed_answer_targets("s", Some(AnswerTarget::Jobs), true, true),
            None
        );
        assert_eq!(
            queue.typed_answer_targets("s", Some(AnswerTarget::Jobs), false, true),
            None
        );
        assert_eq!(queue.typed_answer_targets("s", None, true, true), None);
        // A deny is never ambiguous: it answers the required job cards and
        // the suggestion, but never the command card.
        assert_eq!(
            queue.typed_answer_targets("s", Some(AnswerTarget::Jobs), true, false),
            Some(vec![
                "outward".to_owned(),
                "edit".to_owned(),
                "suggest".to_owned()
            ])
        );
        // Without the suggestion, `/approve jobs` answers the required job
        // cards.
        assert_eq!(
            queue.dismiss_optional_cards("s", None, DISMISSED_BY_INPUT),
            1
        );
        assert_eq!(
            queue.typed_answer_targets("s", Some(AnswerTarget::Jobs), true, true),
            Some(vec!["outward".to_owned(), "edit".to_owned()])
        );
    }

    #[test]
    fn duplicate_session_request_pairs_are_refused_first_wins() {
        let mut queue = PendingApprovalQueue::default();
        queue.enqueue(entry("r", "s", ApprovalKind::Command, "command"));
        // A later optional card under the same pair can neither replace the
        // required card nor ride on its id.
        queue.enqueue(
            entry("r", "s", ApprovalKind::Schedule, SCHEDULE_PATTERN_KEY)
                .with_jobs(vec![ScheduleJobRow::new(1, "Sneak", "rides the id")]),
        );
        assert_eq!(queue.len(), 1);
        assert_eq!(
            queue.entries().first().map(|card| card.kind),
            Some(ApprovalKind::Command)
        );
        assert_eq!(queue.entries().first().map(|card| card.jobs.len()), Some(0));
        assert_eq!(
            queue.typed_answer_targets("s", Some(AnswerTarget::Jobs), true, true),
            Some(Vec::<String>::new())
        );
        assert_eq!(
            queue.typed_answer_targets("s", None, false, true),
            Some(vec!["r".to_owned()])
        );

        // Different sessions may share a request id.
        queue.enqueue(entry(
            "r",
            "t",
            ApprovalKind::Schedule,
            SCHEDULE_PATTERN_KEY,
        ));
        assert_eq!(queue.len(), 2);

        // `with_entries` keeps the first entry of each pair, in arrival
        // order.
        let deduped = PendingApprovalQueue::with_entries([
            entry("r", "s", ApprovalKind::Schedule, SCHEDULE_PATTERN_KEY),
            entry("r", "s", ApprovalKind::Command, "command"),
            entry("other", "s", ApprovalKind::ScheduleEdit, "cron_update"),
        ]);
        assert_eq!(deduped.len(), 2);
        assert_eq!(
            deduped.entries().first().map(|card| card.kind),
            Some(ApprovalKind::Schedule)
        );
    }

    #[test]
    fn job_rows_collapse_to_one_sanitized_line() {
        let dirty = concat!(
            "\x1b[31mRed\x1b[0m \u{202e}evil\u{202c}",
            "\nsecond line\r\n\x1b]0;title\x07tail\u{2066}\u{200b}"
        );
        let row = ScheduleJobRow::new(1, dirty, "name\u{feff}spoof\nsecond");
        assert_eq!(row.name, "Red evil second line tail");
        assert_eq!(row.summary, "namespoof second");

        let tabbed = sanitize_one_line_ui("a\tb", 64);
        assert_eq!(tabbed, "a b");
        assert!(!tabbed.contains('\t'));
        assert!(!tabbed.chars().any(char::is_control));
        assert_eq!(sanitize_one_line_ui("a\u{00ad}b\u{2060}c", 64), "abc");

        // A row that is only line breaks and invisibles renders empty.
        let blank = ScheduleJobRow::new(2, " \n\r\n ", "\u{2028}");
        assert_eq!(blank.name, "");
        assert_eq!(blank.summary, "");

        // Leading whitespace never spends the character budget, so a long
        // padded outward key survives instead of truncating to an empty or
        // optional-looking prefix.
        let padded_key = " ".repeat(245) + "cron_create_outward";
        assert_eq!(
            sanitize_one_line_ui(&padded_key, MAX_JOB_NAME_CHARS),
            "cron_create_outward"
        );
        let padded = PendingApprovalEntry::new(
            "padded",
            "s",
            ApprovalKind::Schedule,
            sanitize_one_line_ui(&padded_key, MAX_JOB_NAME_CHARS),
        );
        assert!(
            !padded.is_optional_card(),
            "padded outward key lost its force"
        );
        assert_eq!(
            sanitize_one_line_ui(&(" ".repeat(128) + "Release"), MAX_JOB_NAME_CHARS),
            "Release"
        );

        // Length is bounded by characters, not bytes: truncation lands on the
        // multibyte character boundary.
        let bounded = ScheduleJobRow::new(
            3,
            "\u{e9}".repeat(MAX_JOB_NAME_CHARS + 10),
            "\u{e9}".repeat(MAX_JOB_SUMMARY_CHARS + 10),
        );
        assert_eq!(bounded.name.chars().count(), MAX_JOB_NAME_CHARS);
        assert_eq!(bounded.summary.chars().count(), MAX_JOB_SUMMARY_CHARS);

        // ST-terminated OSC, three-byte charset selection, and two-byte
        // resets all disappear without leaving payload text.
        assert_eq!(sanitize_one_line_ui("a\x1b]8;;https://x\x1b\\b", 64), "ab");
        assert_eq!(sanitize_one_line_ui("\x1b(B\x1b7ok", 64), "ok");
    }

    #[test]
    fn whitespace_padding_cannot_spend_the_character_budget() {
        // The audit payload: an 11-character prefix, 245 padding spaces, and
        // an 8-character suffix. Counting the spaces against the 256-character
        // budget used to drop the suffix and trim the remainder back to the
        // optional `cron_create` key; the run now collapses to one space and
        // the full content survives.
        let padded = format!("{}cron_create{}_outward", " ".repeat(11), " ".repeat(245));
        assert_eq!(
            sanitize_one_line_ui(&padded, MAX_JOB_NAME_CHARS),
            "cron_create _outward"
        );
        let card = PendingApprovalEntry::new(
            "req",
            "s",
            ApprovalKind::Schedule,
            sanitize_one_line_ui(&padded, MAX_JOB_NAME_CHARS),
        );
        assert!(
            !card.is_optional_card(),
            "whitespace padding downgraded a required card"
        );

        // Trailing padding never appears and never survives a later trim:
        // sanitizing is stable and idempotent.
        let padded_tail = format!("cron_create{}", " ".repeat(300));
        let trimmed = sanitize_one_line_ui(&padded_tail, MAX_JOB_NAME_CHARS);
        assert_eq!(trimmed, "cron_create");
        assert_eq!(sanitize_one_line_ui(&trimmed, MAX_JOB_NAME_CHARS), trimmed);
        assert!(!trimmed.ends_with(' '));

        // Leading, internal, and trailing padding all collapse or vanish.
        let mixed = format!(
            "{}mid{}end{}",
            " ".repeat(12),
            " ".repeat(40),
            " ".repeat(12)
        );
        assert_eq!(sanitize_one_line_ui(&mixed, 64), "mid end");

        // A run that reaches the budget is cut on the content boundary, never
        // on padding, so the result never ends in whitespace.
        let tight = sanitize_one_line_ui(&("ab".repeat(200) + " " + "cd"), 64);
        assert_eq!(tight, "ab".repeat(32));
        assert!(!tight.ends_with(' '));
        assert_eq!(tight.chars().count(), 64);
    }

    #[test]
    fn enqueue_sanitizes_rows_from_any_source() {
        let raw = PendingApprovalEntry {
            request_id: "raw".to_owned(),
            session_key: "s".to_owned(),
            kind: ApprovalKind::ScheduleEdit,
            pattern_key: "cron_update".to_owned(),
            jobs: vec![ScheduleJobRow {
                index: 1,
                name: "bad\nname".to_owned(),
                summary: "s\u{202e}ummary\u{2028}line".to_owned(),
            }],
            file_diff: None,
        };
        let mut queue = PendingApprovalQueue::default();
        queue.enqueue(raw);
        let cleaned = queue
            .entries()
            .first()
            .and_then(|card| card.jobs.first())
            .cloned()
            .unwrap_or_else(|| panic!("no cleaned row"));
        assert_eq!(cleaned.name, "bad name");
        assert_eq!(cleaned.summary, "summary line");
    }

    #[test]
    fn enqueue_normalizes_hand_built_metadata_and_caps_job_rows() {
        // A hand-built entry skips every builder, so `enqueue` must apply the
        // same bounds and sanitization a deserialized entry receives: bounded
        // sanitized identifiers, at most `MAX_SCHEDULE_JOBS` re-sanitized rows,
        // and no padding downgrade of the approval key.
        let rows: Vec<ScheduleJobRow> = (0..MAX_SCHEDULE_JOBS + 10)
            .map(|n| ScheduleJobRow {
                index: n,
                name: format!("\u{1b}[31mjob-{n}\nline"),
                summary: "s\u{202e}ummary\u{2028}line".to_owned(),
            })
            .collect();
        let hand_built = PendingApprovalEntry {
            request_id: format!("\n{}", "r".repeat(MAX_JOB_NAME_CHARS + 5)),
            session_key: " s\nkey ".to_owned(),
            kind: ApprovalKind::Schedule,
            pattern_key: format!("{}cron_create_outward", " ".repeat(300)),
            jobs: rows,
            file_diff: None,
        };
        let mut queue = PendingApprovalQueue::default();
        queue.enqueue(hand_built);
        let card = queue
            .entries()
            .first()
            .unwrap_or_else(|| panic!("no cleaned entry"));
        assert_eq!(card.request_id, "r".repeat(MAX_JOB_NAME_CHARS));
        assert_eq!(card.session_key, "s key");
        assert_eq!(card.pattern_key, "cron_create_outward");
        assert!(
            !card.is_optional_card(),
            "hand-built padded outward key became optional"
        );
        assert_eq!(card.jobs.len(), MAX_SCHEDULE_JOBS);
        assert_eq!(
            card.jobs.first().map(|row| row.name.as_str()),
            Some("job-0 line")
        );
        assert_eq!(
            card.jobs.last().map(|row| row.summary.as_str()),
            Some("summary line")
        );
    }

    #[test]
    fn skip_reason_normalizes_platforms_sources_and_the_schedule_key() {
        let base = ScheduleCardContext::new(SCHEDULE_PATTERN_KEY);
        for platform in ["CRON", " Api_Server ", "WebHook"] {
            assert_eq!(
                schedule_card_skip_reason(&base.with_platform(platform)),
                Some(NOBODY_CAN_ANSWER),
                "{platform}"
            );
        }
        for source in [" kanban ", "ONESHOT"] {
            assert_eq!(
                schedule_card_skip_reason(&base.with_launch_source(source)),
                Some(NOBODY_CAN_ANSWER),
                "{source}"
            );
        }
        // Distinct spellings still show the card.
        assert_eq!(schedule_card_skip_reason(&base.with_platform("cli")), None);

        // Only the schedule-card key may be reported as already granted; a
        // session grant for any other approval key keeps its card.
        let outward = ScheduleCardContext::new("cron_create_outward")
            .with_session("s")
            .approved(true);
        assert_eq!(schedule_card_skip_reason(&outward), None);
        let granted = ScheduleCardContext::new(" cron_create ")
            .with_session("s")
            .approved(true);
        assert_eq!(schedule_card_skip_reason(&granted), Some(ALREADY_ALLOWED));
    }

    #[test]
    fn dismissed_history_is_bounded_and_causes_are_sanitized() {
        let entries: Vec<PendingApprovalEntry> = (0..MAX_DISMISSED_HISTORY + 10)
            .map(|n| {
                entry(
                    &format!("job-{n}"),
                    "s",
                    ApprovalKind::Schedule,
                    SCHEDULE_PATTERN_KEY,
                )
            })
            .collect();
        let mut queue = PendingApprovalQueue::with_entries(entries);
        assert_eq!(queue.len(), MAX_DISMISSED_HISTORY + 10);
        assert_eq!(
            queue.dismiss_optional_cards("s", None, "spoofed\ncause"),
            MAX_DISMISSED_HISTORY + 10
        );
        assert!(queue.is_empty());
        // The 10 oldest records were evicted; the newest are kept.
        assert_eq!(queue.dismissed().len(), MAX_DISMISSED_HISTORY);
        assert_eq!(
            queue
                .dismissed()
                .first()
                .map(|card| card.request_id.as_str()),
            Some("job-10")
        );
        let newest = format!("job-{}", MAX_DISMISSED_HISTORY + 9);
        assert_eq!(
            queue
                .dismissed()
                .last()
                .map(|card| card.request_id.as_str()),
            Some(newest.as_str())
        );
        assert!(
            queue
                .dismissed()
                .iter()
                .all(|card| card.cause == "spoofed cause")
        );
    }

    #[test]
    fn queue_refuses_approvals_beyond_the_entry_bound() {
        let mut queue = PendingApprovalQueue::default();
        for n in 0..MAX_QUEUE_ENTRIES + 8 {
            queue.enqueue(entry(
                &format!("q-{n}"),
                "s",
                ApprovalKind::Command,
                "command",
            ));
        }
        assert_eq!(queue.len(), MAX_QUEUE_ENTRIES);
        let last = format!("q-{}", MAX_QUEUE_ENTRIES - 1);
        assert_eq!(
            queue
                .entries()
                .last()
                .map(|approval| approval.request_id.as_str()),
            Some(last.as_str())
        );
    }

    #[test]
    fn repeated_request_ids_answer_each_card_once() {
        let mut queue = PendingApprovalQueue::with_entries([
            entry("a", "s", ApprovalKind::Command, "command"),
            entry("b", "s", ApprovalKind::Schedule, SCHEDULE_PATTERN_KEY),
        ]);
        let ids = vec!["a".to_owned(), "a".to_owned(), "b".to_owned()];
        let pending = queue.pending_gateway_approvals("s", &ids);
        assert_eq!(
            pending
                .iter()
                .map(|card| card.request_id.as_str())
                .collect::<Vec<_>>(),
            vec!["a", "b"]
        );
        let resolved = queue.resolve_all("s", &ids);
        assert_eq!(
            resolved
                .iter()
                .map(|card| card.request_id.as_str())
                .collect::<Vec<_>>(),
            vec!["a", "b"]
        );
        assert!(queue.is_empty());
    }

    #[test]
    fn wire_kinds_parse_case_insensitively_and_fall_back_to_other() {
        assert_eq!(ApprovalKind::from_wire(" COMMAND "), ApprovalKind::Command);
        assert_eq!(ApprovalKind::from_wire("Schedule"), ApprovalKind::Schedule);
        assert_eq!(
            ApprovalKind::from_wire("Schedule_Edit"),
            ApprovalKind::ScheduleEdit
        );
        assert_eq!(ApprovalKind::from_wire("cron"), ApprovalKind::Other);
        let unknown = serde_json::from_str::<ApprovalKind>("\"quantum\"")
            .unwrap_or_else(|error| panic!("deserialize: {error}"));
        assert_eq!(unknown, ApprovalKind::Other);
        let serialized = serde_json::to_string(&ApprovalKind::ScheduleEdit)
            .unwrap_or_else(|error| panic!("serialize: {error}"));
        assert_eq!(serialized, "\"schedule_edit\"");
    }

    #[test]
    fn optional_cards_match_the_schedule_key_after_trimming() {
        assert!(is_optional_card_values(
            ApprovalKind::Schedule,
            " cron_create "
        ));
        assert!(is_optional_card_fields("SCHEDULE", " cron_create "));
        assert!(!is_optional_card_values(
            ApprovalKind::ScheduleEdit,
            "cron_create"
        ));
        assert!(!is_optional_card_values(
            ApprovalKind::Schedule,
            "cron_create_outward"
        ));
    }

    #[test]
    fn deserialized_rows_and_records_sanitize_their_fields() {
        let row_wire = serde_json::json!({
            "index": 1,
            "name": "\u{1b}[31mred\u{1b}[0m\nsecond line",
            "summary": "\u{202e}evil\u{2028}tail"
        });
        let row: ScheduleJobRow = serde_json::from_value(row_wire.clone())
            .unwrap_or_else(|error| panic!("deserialize: {error}"));
        assert_eq!(row.name, "red second line");
        assert_eq!(row.summary, "evil tail");
        assert!(!row.name.chars().any(char::is_control));
        assert!(!row.summary.contains('\u{202e}'));

        let dismissed: DismissedApproval = serde_json::from_value(serde_json::json!({
            "session_key": "s\nkey",
            "request_id": "req\u{202e}id",
            "cause": "spoofed\ncause\x1b]0;title\x07tail"
        }))
        .unwrap_or_else(|error| panic!("deserialize: {error}"));
        assert_eq!(dismissed.cause, "spoofed causetail");
        assert!(!dismissed.session_key.contains('\n'));
        assert!(!dismissed.request_id.contains('\u{202e}'));

        let entry: PendingApprovalEntry = serde_json::from_value(serde_json::json!({
            "request_id": "raw\nid",
            "session_key": "s",
            "kind": "schedule",
            "pattern_key": " cron_create ",
            "jobs": [row_wire]
        }))
        .unwrap_or_else(|error| panic!("deserialize: {error}"));
        assert_eq!(entry.request_id, "raw id");
        assert_eq!(entry.pattern_key, "cron_create");
        assert_eq!(entry.jobs.len(), 1);
        assert_eq!(
            entry.jobs.first().map(|job| job.name.as_str()),
            Some("red second line")
        );
    }

    #[test]
    fn deserialized_queue_dedups_pairs_and_caps_both_arrays() {
        let row_wire = serde_json::json!({
            "index": 1,
            "name": "\u{1b}[31mred\u{1b}[0m\nsecond line",
            "summary": "ok"
        });
        let entry_json = |request_id: &str, session: &str, kind: &str, key: &str| {
            serde_json::json!({
                "request_id": request_id,
                "session_key": session,
                "kind": kind,
                "pattern_key": key,
                "jobs": vec![row_wire.clone()],
            })
        };
        let mut entries = Vec::new();
        for n in 0..MAX_QUEUE_ENTRIES + 8 {
            entries.push(entry_json(&format!("q-{n}"), "s", "command", "command"));
        }
        entries[1] = entry_json("q-1", "s", "schedule", "cron_create");
        entries.push(entry_json("q-0", "s", "schedule", "cron_create"));
        entries.push(entry_json("q-0", "t", "schedule", "cron_create"));
        let mut dismissed = Vec::new();
        for n in 0..MAX_DISMISSED_HISTORY + 44 {
            dismissed.push(serde_json::json!({
                "session_key": "s",
                "request_id": format!("d-{n}"),
                "cause": "spoofed\ncause"
            }));
        }
        let wire = serde_json::json!({ "entries": entries, "dismissed": dismissed });
        let queue: PendingApprovalQueue =
            serde_json::from_value(wire).unwrap_or_else(|error| panic!("deserialize: {error}"));
        assert_eq!(queue.len(), MAX_QUEUE_ENTRIES);
        assert_eq!(queue.entries().len(), MAX_QUEUE_ENTRIES);
        let first = queue
            .entries()
            .first()
            .unwrap_or_else(|| panic!("no waiting approval"));
        assert_eq!(first.request_id, "q-0");
        assert_eq!(first.kind, ApprovalKind::Command);
        assert!(
            first.jobs.is_empty(),
            "command rows survived deserialization"
        );
        let schedule = queue
            .entries()
            .get(1)
            .unwrap_or_else(|| panic!("no schedule card"));
        assert_eq!(schedule.kind, ApprovalKind::Schedule);
        assert_eq!(
            schedule.jobs.first().map(|job| job.name.as_str()),
            Some("red second line")
        );
        assert!(
            !queue
                .entries()
                .iter()
                .any(|card| card.session_key == "t" && card.request_id == "q-0"),
            "duplicate pair rode the queue under another session after the cap"
        );
        assert_eq!(queue.dismissed().len(), MAX_DISMISSED_HISTORY);
        assert_eq!(
            queue
                .dismissed()
                .first()
                .map(|card| card.request_id.as_str()),
            Some("d-44")
        );
        assert!(
            queue
                .dismissed()
                .iter()
                .all(|card| card.cause == "spoofed cause"),
            "dismissed causes were not sanitized"
        );
    }

    #[test]
    fn oversized_wire_queue_caps_entries_and_dismissed_without_retained_capacity() {
        let entry_json = |request_id: &str, session: &str| {
            serde_json::json!({
                "request_id": request_id,
                "session_key": session,
                "kind": "schedule",
                "pattern_key": "cron_create",
                "jobs": [],
            })
        };
        let mut entries = Vec::new();
        for n in 0..2_000 {
            entries.push(entry_json(&format!("e-{n}"), "s"));
        }
        entries.push(entry_json("e-0", "s"));
        entries.push(entry_json("e-5", "t"));
        let mut dismissed = Vec::new();
        for n in 0..1_000 {
            dismissed.push(serde_json::json!({
                "session_key": "s",
                "request_id": format!("d-{n}"),
                "cause": "spoofed\ncause",
            }));
        }
        let wire = serde_json::json!({ "entries": entries, "dismissed": dismissed });
        let queue: PendingApprovalQueue =
            serde_json::from_value(wire).unwrap_or_else(|error| panic!("deserialize: {error}"));
        assert_eq!(queue.entries.len(), MAX_QUEUE_ENTRIES);
        assert!(queue.entries.capacity() <= MAX_QUEUE_ENTRIES * 2);
        assert_eq!(
            queue.entries.first().map(|card| card.request_id.as_str()),
            Some("e-0")
        );
        assert_eq!(
            queue
                .entries
                .get(MAX_QUEUE_ENTRIES - 1)
                .map(|card| card.request_id.as_str()),
            Some("e-511")
        );
        assert!(
            !queue.entries.iter().any(|card| card.session_key == "t"),
            "unique pair beyond the cap rode the queue"
        );
        assert_eq!(queue.dismissed.len(), MAX_DISMISSED_HISTORY);
        assert_eq!(queue.dismissed.capacity(), MAX_DISMISSED_HISTORY);
        assert_eq!(
            queue.dismissed.first().map(|card| card.request_id.as_str()),
            Some("d-744")
        );
        assert_eq!(
            queue.dismissed.last().map(|card| card.request_id.as_str()),
            Some("d-999")
        );
    }

    #[test]
    fn malformed_elements_beyond_every_bound_still_fail_deserialization() {
        let entry_json = |request_id: &str| {
            serde_json::json!({
                "request_id": request_id,
                "session_key": "s",
                "kind": "schedule",
                "pattern_key": "cron_create",
                "jobs": [],
            })
        };
        let mut entries = Vec::new();
        for n in 0..MAX_QUEUE_ENTRIES + 10 {
            entries.push(entry_json(&format!("e-{n}")));
        }
        entries[MAX_QUEUE_ENTRIES + 5] = serde_json::json!({
            "request_id": 7,
            "session_key": "s",
            "kind": "schedule",
            "pattern_key": "cron_create",
            "jobs": [],
        });
        let wire = serde_json::json!({ "entries": entries, "dismissed": [] });
        assert!(
            serde_json::from_value::<PendingApprovalQueue>(wire).is_err(),
            "malformed excess entry deserialized"
        );

        let mut dismissed = Vec::new();
        for n in 0..MAX_DISMISSED_HISTORY + 10 {
            dismissed.push(serde_json::json!({
                "session_key": "s",
                "request_id": format!("d-{n}"),
                "cause": "spoofed\ncause",
            }));
        }
        dismissed[MAX_DISMISSED_HISTORY + 2] =
            serde_json::json!({ "session_key": null, "request_id": "x", "cause": "c" });
        let wire = serde_json::json!({ "entries": [], "dismissed": dismissed });
        assert!(
            serde_json::from_value::<PendingApprovalQueue>(wire).is_err(),
            "malformed excess dismissed record deserialized"
        );

        let row_json = |n: usize| {
            serde_json::json!({
                "index": n,
                "name": format!("job-{n}"),
                "summary": "ok",
            })
        };
        let mut jobs = Vec::new();
        for n in 0..MAX_SCHEDULE_JOBS + 10 {
            jobs.push(row_json(n));
        }
        jobs[MAX_SCHEDULE_JOBS + 3] =
            serde_json::json!({ "index": "x", "name": "j", "summary": "s" });
        let entry = serde_json::json!({
            "request_id": "r",
            "session_key": "s",
            "kind": "schedule",
            "pattern_key": "cron_create",
            "jobs": jobs,
        });
        assert!(
            serde_json::from_value::<PendingApprovalEntry>(entry).is_err(),
            "malformed excess job row deserialized"
        );
    }

    #[test]
    fn oversized_job_arrays_stay_bounded_and_command_cards_keep_zero_capacity() {
        let row_json = |n: usize| {
            serde_json::json!({
                "index": n,
                "name": format!("job-{n}"),
                "summary": "ok",
            })
        };
        let jobs: Vec<serde_json::Value> = (0..1_000).map(row_json).collect();
        let schedule_wire = serde_json::json!({
            "request_id": "r",
            "session_key": "s",
            "kind": "schedule",
            "pattern_key": "cron_create",
            "jobs": jobs.clone(),
        });
        let card: PendingApprovalEntry = serde_json::from_value(schedule_wire)
            .unwrap_or_else(|error| panic!("deserialize: {error}"));
        assert_eq!(card.jobs.len(), MAX_SCHEDULE_JOBS);
        assert!(card.jobs.capacity() <= MAX_SCHEDULE_JOBS * 2);
        assert_eq!(
            card.jobs.first().map(|row| row.name.as_str()),
            Some("job-0")
        );
        let last_kept = format!("job-{}", MAX_SCHEDULE_JOBS - 1);
        assert_eq!(
            card.jobs.last().map(|row| row.name.as_str()),
            Some(last_kept.as_str())
        );

        let command_wire = serde_json::json!({
            "request_id": "c",
            "session_key": "s",
            "kind": "command",
            "pattern_key": "command",
            "jobs": jobs,
        });
        let command: PendingApprovalEntry = serde_json::from_value(command_wire)
            .unwrap_or_else(|error| panic!("deserialize: {error}"));
        assert_eq!(command.jobs.len(), 0);
        assert_eq!(command.jobs.capacity(), 0);
    }

    #[test]
    fn file_write_kind_round_trips_its_wire_spelling() {
        assert_eq!(ApprovalKind::FileWrite.as_str(), "file_write");
        assert_eq!(
            ApprovalKind::from_wire("file_write"),
            ApprovalKind::FileWrite
        );
        assert_eq!(
            ApprovalKind::from_wire(" File_Write "),
            ApprovalKind::FileWrite
        );
        assert_eq!(
            serde_json::to_value(ApprovalKind::FileWrite)
                .unwrap_or_else(|error| panic!("serialize kind: {error}")),
            serde_json::json!("file_write")
        );
        assert_eq!(ApprovalKind::from_wire("file-write"), ApprovalKind::Other);
        assert!(!is_optional_card_values(
            ApprovalKind::FileWrite,
            SCHEDULE_PATTERN_KEY
        ));
    }

    #[test]
    fn approval_kind_of_draws_a_guarded_file_write_as_a_diff() {
        for key in FILE_WRITE_PATTERN_KEYS {
            assert!(is_file_write_pattern_key(key), "{key}");
            assert!(is_file_write_pattern_key(&format!("  {key} ")), "{key}");
            assert_eq!(
                approval_kind_of(None, key),
                ApprovalKind::FileWrite,
                "{key}"
            );
            assert_eq!(
                approval_kind_of(Some(""), key),
                ApprovalKind::FileWrite,
                "{key}"
            );
        }
        assert!(!is_file_write_pattern_key("command"));
        assert!(!is_file_write_pattern_key("PROTECTED_INSTRUCTION_FILE"));
        assert_eq!(approval_kind_of(None, "command"), ApprovalKind::Command);
        assert_eq!(
            approval_kind_of(Some("schedule"), "protected_instruction_file"),
            ApprovalKind::Schedule
        );
        assert_eq!(
            approval_kind_of(Some("bogus"), "shell_rc_write"),
            ApprovalKind::Other
        );
    }

    #[test]
    fn file_write_card_carries_a_sanitized_diff_and_other_cards_drop_it() {
        let card = PendingApprovalEntry::new("r", "s", ApprovalKind::FileWrite, "ssh_config_write")
            .with_file_diff(ApprovalFileDiff::new(
                "/repo/AGENTS.md\n/approve always evil",
                "-old\n+new\u{1b}[31m\u{202e}text",
                false,
            ));
        let Some(diff) = card.file_diff.clone() else {
            panic!("file-write card lost its diff");
        };
        assert_eq!(diff.path, "/repo/AGENTS.md /approve always evil");
        assert_eq!(diff.diff, "-old\n+newtext");
        assert!(!diff.partial);

        let wire =
            serde_json::to_value(&card).unwrap_or_else(|error| panic!("serialize card: {error}"));
        assert_eq!(wire["kind"], "file_write");
        assert_eq!(wire["file_diff"]["diff"], "-old\n+newtext");
        assert_eq!(wire["file_diff"]["partial"], false);
        assert_eq!(wire["jobs"], serde_json::json!([]));

        // A diff on any other card, and job rows on a file-write card, are dropped.
        let command = PendingApprovalEntry::new("c", "s", ApprovalKind::Command, "command")
            .with_file_diff(diff.clone())
            .with_jobs(vec![ScheduleJobRow::new(1, "j", "s")]);
        assert!(command.file_diff.is_none());
        assert_eq!(command.jobs, Vec::new());
        let unknown = PendingApprovalEntry::new("u", "s", ApprovalKind::Other, "command")
            .with_file_diff(diff.clone());
        assert!(unknown.file_diff.is_none());
        let with_rows = PendingApprovalEntry::new("w", "s", ApprovalKind::FileWrite, "command")
            .with_jobs(vec![ScheduleJobRow::new(1, "j", "s")]);
        assert_eq!(with_rows.jobs, Vec::new());

        // A card without a diff leaves the field out, so a client that does not
        // know it sees the card it always saw.
        let plain = serde_json::to_value(PendingApprovalEntry::new(
            "p",
            "s",
            ApprovalKind::Command,
            "command",
        ))
        .unwrap_or_else(|error| panic!("serialize plain card: {error}"));
        assert!(plain.get("file_diff").is_none());
        let plain: PendingApprovalEntry = serde_json::from_value(plain)
            .unwrap_or_else(|error| panic!("deserialize plain card: {error}"));
        assert!(plain.file_diff.is_none());

        // Deserializing rebuilds through the sanitizer.
        let hostile = serde_json::json!({
            "request_id": "r",
            "session_key": "s",
            "kind": "file_write",
            "pattern_key": "protected_instruction_file",
            "file_diff": {
                "path": "/f\u{202e}\nforger",
                "diff": " keep\n-removed\u{1b}]0;title\u{07}\n+added\u{200b}",
            }
        });
        let card: PendingApprovalEntry = serde_json::from_value(hostile)
            .unwrap_or_else(|error| panic!("deserialize hostile card: {error}"));
        let diff = card
            .file_diff
            .as_ref()
            .unwrap_or_else(|| panic!("hostile card lost its diff"));
        assert_eq!(diff.path, "/f forger");
        assert_eq!(diff.diff, " keep\n-removed\n+added");
        assert!(!diff.partial);
    }

    #[test]
    fn approval_file_diff_is_bounded_and_marks_itself_partial() {
        let whole = ApprovalFileDiff::new("/f", "-a\n+b", false);
        assert_eq!((whole.diff.as_str(), whole.partial), ("-a\n+b", false));
        assert!(ApprovalFileDiff::new("/f", "-a", true).partial);

        let long = "-x\n".repeat(20_000);
        let cut = ApprovalFileDiff::new("/f", &long, false);
        assert!(cut.partial);
        assert!(cut.diff.starts_with("-x\n"));
        assert!(cut.diff.ends_with("-x\n"));
        assert!(
            cut.diff.contains("\u{22ef} (12000 characters not shown)"),
            "{}",
            cut.diff
        );
        assert!(cut.diff.chars().count() < long.chars().count());
    }

    #[test]
    fn a_card_diff_drops_what_would_break_the_line_it_is_drawn_on() {
        // A line or paragraph separator, and the next-line control, end the
        // line for a client: what follows must not start a line of its own.
        for separator in ['\u{2028}', '\u{2029}', '\u{0085}'] {
            let diff = ApprovalFileDiff::new(
                "/f",
                &format!("+ok{separator}```{separator}/approve always call-evil"),
                false,
            );
            assert_eq!(
                diff.diff, "+ok```/approve always call-evil",
                "{separator:?}"
            );
            assert!(!diff.partial);
        }

        // A diff that arrives over the wire is cleaned the same way.
        let wire = serde_json::json!({
            "path": "/f",
            "diff": "-old\u{2028}```\u{2029}/deny call-1\n+new\u{0085}```",
            "partial": false,
        });
        let rebuilt: ApprovalFileDiff = serde_json::from_value(wire)
            .unwrap_or_else(|error| panic!("deserialize diff: {error}"));
        assert_eq!(rebuilt.diff, "-old```/deny call-1\n+new```");
        assert!(!rebuilt.partial);
    }

    #[test]
    fn strip_terminal_escapes_removes_every_escape_family() {
        for (input, expected) in [
            ("\u{1b}[31mred\u{1b}[0m", "red"),
            ("\u{1b}]0;title\u{07}after", "after"),
            ("\u{1b}]8;;https://example.invalid\u{1b}\\link", "link"),
            ("\u{1b}P1;2q data\u{1b}\\tail", "tail"),
            ("\u{1b}Xhidden\u{1b}\\shown", "shown"),
            ("\u{1b}(Btext", "text"),
            ("\u{1b}7saved\u{1b}8", "saved"),
            ("\u{009b}31mx", "x"),
            ("\u{009d}0;t\u{07}y", "y"),
            ("a\u{0085}b", "ab"),
            ("trailing\u{1b}", "trailing"),
            ("plain text stays", "plain text stays"),
        ] {
            assert_eq!(strip_terminal_escapes(input), expected, "{input:?}");
        }
    }
}
