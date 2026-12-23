//! The "Schedule this job?" seam on the approval gate.
//!
//! A model-suggested schedule card is optional: the person may ignore it by
//! typing a new message. A command card, a job that acts outward, and a job edit
//! are required approvals: new input never dismisses them, and a typed
//! `/approve` meant for a suggestion can never authorize one by accident.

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
    /// A kind this build does not know; always treated as required.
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
            Self::Other => "other",
        }
    }

    /// Parse a card-kind spelling; unknown values become [`Self::Other`].
    #[must_use]
    pub fn from_wire(value: &str) -> Self {
        match value.trim() {
            "command" => Self::Command,
            "schedule" => Self::Schedule,
            "schedule_edit" => Self::ScheduleEdit,
            _ => Self::Other,
        }
    }
}

/// One row of a batched schedule card, numbered from one within its card.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduleJobRow {
    /// One-based position within the card.
    pub index: usize,
    /// Job name shown to the user.
    pub name: String,
    /// Redacted one-line job summary.
    pub summary: String,
}

impl ScheduleJobRow {
    /// Build a new row.
    #[must_use]
    pub fn new(index: usize, name: impl Into<String>, summary: impl Into<String>) -> Self {
        Self {
            index,
            name: name.into(),
            summary: summary.into(),
        }
    }
}

/// One waiting approval in a gateway session's FIFO queue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
    pub jobs: Vec<ScheduleJobRow>,
}

impl PendingApprovalEntry {
    /// Build a waiting approval entry.
    #[must_use]
    pub fn new(
        request_id: impl Into<String>,
        session_key: impl Into<String>,
        kind: ApprovalKind,
        pattern_key: impl Into<String>,
    ) -> Self {
        Self {
            request_id: request_id.into(),
            session_key: session_key.into(),
            kind,
            pattern_key: pattern_key.into(),
            jobs: Vec::new(),
        }
    }

    /// Attach batched schedule rows.
    #[must_use]
    pub fn with_jobs(mut self, jobs: Vec<ScheduleJobRow>) -> Self {
        self.jobs = jobs;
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

/// One optional card withdrawn by new user input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DismissedApproval {
    /// Session that held the card.
    pub session_key: String,
    /// Stable request identifier of the withdrawn card.
    pub request_id: String,
    /// Why the suggestion was withdrawn.
    pub cause: String,
}

/// Typed queue of waiting approvals.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingApprovalQueue {
    entries: Vec<PendingApprovalEntry>,
    dismissed: Vec<DismissedApproval>,
}

impl PendingApprovalQueue {
    /// Build a queue from entries in arrival order.
    #[must_use]
    pub fn with_entries(entries: impl IntoIterator<Item = PendingApprovalEntry>) -> Self {
        Self {
            entries: entries.into_iter().collect(),
            dismissed: Vec::new(),
        }
    }

    /// Append a waiting approval.
    pub fn enqueue(&mut self, entry: PendingApprovalEntry) {
        self.entries.push(entry);
    }

    /// Read every waiting approval in arrival order.
    #[must_use]
    pub fn entries(&self) -> &[PendingApprovalEntry] {
        &self.entries
    }

    /// Read the optional cards withdrawn so far.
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
    /// `Some(ids)` limits withdrawal to those requests. Required approvals are
    /// never touched.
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
    /// `None` means the answer is ambiguous because a required approval and an
    /// optional suggestion both wait and no target was named. A deny is never
    /// ambiguous: it safely denies the required approval.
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
    /// Only suggestion cards, or required cards that list job rows.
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
    kind == ApprovalKind::Schedule && pattern_key == SCHEDULE_PATTERN_KEY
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
    let mut removed = Vec::new();
    queue.entries.retain(|entry| {
        let matches = entry.session_key == session_key
            && request_ids.iter().any(|id| id == &entry.request_id);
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
    queue
        .entries
        .iter()
        .filter(|entry| {
            entry.session_key == session_key && request_ids.iter().any(|id| id == &entry.request_id)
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
/// approvals named in `request_ids` remain exactly as they were.
pub fn dismiss_optional_cards(
    queue: &mut PendingApprovalQueue,
    session_key: &str,
    request_ids: Option<&[String]>,
    cause: &str,
) -> usize {
    let mut dismissed = Vec::new();
    queue.entries.retain(|entry| {
        let selected = request_ids.is_none_or(|ids| ids.iter().any(|id| id == &entry.request_id));
        if entry.session_key == session_key && selected && is_optional_card(entry) {
            dismissed.push(DismissedApproval {
                session_key: entry.session_key.clone(),
                request_id: entry.request_id.clone(),
                cause: cause.to_owned(),
            });
            false
        } else {
            true
        }
    });
    let count = dismissed.len();
    queue.dismissed.extend(dismissed);
    count
}

/// Resolve the request ids a typed `/approve` / `/deny` answers, oldest first.
///
/// * `target == Some(Jobs)`: only suggestion cards, or required cards listing
///   jobs.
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

    let picked: Vec<&PendingApprovalEntry> = match target {
        Some(AnswerTarget::Jobs) => entries
            .into_iter()
            .filter(|entry| is_optional_card(entry) || !entry.jobs.is_empty())
            .collect(),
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
/// card. A session that already granted `pattern_key` skips it too. `live`
/// additionally requires a bound notifier on the current surface.
#[must_use]
pub fn schedule_card_skip_reason(context: &ScheduleCardContext<'_>) -> Option<&'static str> {
    let platform = context.platform.unwrap_or_default();
    if NO_SCHEDULE_CARD_PLATFORMS.contains(&platform)
        || context.no_user_can_answer
        || NO_SCHEDULE_CARD_SOURCES.contains(&context.launch_source)
    {
        return Some(NOBODY_CAN_ANSWER);
    }
    if context.session_key.is_some() && context.session_approved {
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
}
