//! One proposal round per assistant message for model-proposed schedule jobs.
//!
//! A model may propose several jobs across tool rounds in one message. Rather
//! than opening a card per round, the round collects every proposed job and
//! draws one shared card per [`MAX_BATCHED_SCHEDULE_JOBS`] rows. The person's
//! checkbox selection is authoritative: an omitted job is left out, not a
//! failure. Jobs saved without a card stay undoable.
//!
//! A job Hermes itself offers after a finished task ([`crate::routine_offer`])
//! joins only a round that collected nothing of its own, so it is alone on its
//! card. That card says why the job is offered, and the round settles through
//! [`TurnProposals::finish_card`], which saves the kept jobs before it says
//! what to keep about the offer.

use hermes_core::{HermesHome, SecretScope};
use hermes_security::{Redactor, ScheduleJobRow};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::cronjob_consent::{
    self, ConsentJob, ScriptSeen, approval_summary_with_scripts, proposal_why,
};
use crate::routine_offer::{OfferAnswer, OfferedAnswer};

/// Maximum job rows one shared schedule card may list.
pub const MAX_BATCHED_SCHEDULE_JOBS: usize = 10;

/// Marker on a shown proposal record carrying the code digest captured at card time.
pub const SCRIPTS_SEEN: &str = "_scripts_seen";

/// Marker on a shown proposal record carrying the user's message for the turn.
pub const REQUEST: &str = "_request";

/// A proposal round was reused after it settled.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ProposalError {
    /// The round already finished; a second card would duplicate the consent.
    #[error("this proposal round is already finished")]
    RoundFinished,
    /// A proposed job had neither an id nor a name to identify it.
    #[error("a proposed job needs a non-empty id or name")]
    MissingJobId,
    /// A routine offer is alone on its card: it cannot join a round that
    /// already holds a proposal, and no proposal can join it.
    #[error("a routine offer is alone on its card and cannot be joined to another proposal")]
    OfferNotAlone,
    /// A round that holds a routine offer settles only through
    /// [`TurnProposals::finish_card`], which knows how its card ended.
    #[error("a round with a routine offer settles only through finish_card")]
    OfferNeedsCard,
}

/// What a replay of one kept proposal returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProposalSave {
    /// The job was saved and its scheduler accepted it.
    Saved,
    /// The job was saved but its external scheduler refused it for now.
    SavedUnregistered,
    /// Create refused the job, or its first run passed while the card waited.
    Refused,
}

/// One job deferred to the round-end card.
#[derive(Debug, Clone, PartialEq)]
pub struct ProposedJob {
    /// Identifier used by the user's checkbox selection.
    pub job_id: String,
    /// Original create arguments, replayed when the job is kept.
    pub args: Value,
    /// The record exactly as the card shows it.
    pub job: ConsentJob,
    /// Code identity captured when the proposal was made.
    pub scripts_seen: Vec<ScriptSeen>,
    /// What the person had typed when the job was proposed.
    pub request: Option<String>,
    /// Key of the request a routine offer answers, when Hermes itself offered
    /// this job after a finished task.
    pub offer: Option<String>,
    /// What the offered job can do beyond messaging the user, as its card says
    /// it. Empty unless `offer` is set.
    pub reach: Vec<String>,
}

impl ProposedJob {
    /// Build a proposed job from its record and original tool arguments.
    #[must_use]
    pub fn new(mut job: ConsentJob, args: Value, request: Option<&str>) -> Self {
        cronjob_consent::pin_notify_only(&mut job);
        let job_id = job.id.trim().to_owned();
        let scripts_seen = cronjob_consent::scripts_seen(&job);
        Self {
            job_id,
            args,
            job,
            scripts_seen,
            request: request.map(str::to_owned),
            offer: None,
            reach: Vec::new(),
        }
    }

    /// Build a proposed job with an explicit code snapshot.
    #[must_use]
    pub fn with_scripts(
        mut job: ConsentJob,
        args: Value,
        request: Option<&str>,
        scripts_seen: Vec<ScriptSeen>,
    ) -> Self {
        cronjob_consent::pin_notify_only(&mut job);
        let job_id = job.id.trim().to_owned();
        Self {
            job_id,
            args,
            job,
            scripts_seen,
            request: request.map(str::to_owned),
            offer: None,
            reach: Vec::new(),
        }
    }

    /// Build the proposal for a job Hermes itself offered after a finished task.
    ///
    /// What the job can reach is read now, because its card can be shown turns
    /// later: the card says it, and the save checks that the job still reaches
    /// nothing more.
    #[must_use]
    pub fn offered(job: ConsentJob, args: Value, request: Option<&str>, key: &str) -> Self {
        let mut proposal = Self::new(job, args, request);
        proposal.reach = cronjob_consent::outward_reasons(&proposal.job);
        proposal.offer = Some(key.to_owned());
        proposal
    }

    /// Build the proposal for a job Hermes itself offered after a finished task,
    /// reading the enabled MCP server list from `home` instead of the ambient
    /// default profile.
    #[must_use]
    pub fn offered_in(
        job: ConsentJob,
        args: Value,
        request: Option<&str>,
        key: &str,
        home: &HermesHome,
    ) -> Self {
        let mut proposal = Self::new(job, args, request);
        proposal.reach = cronjob_consent::outward_reasons_in(&proposal.job, home);
        proposal.offer = Some(key.to_owned());
        proposal
    }

    fn summary(&self) -> String {
        approval_summary_with_scripts(&self.job, &self.scripts_seen)
    }

    /// Redacted row for a shared card.
    #[must_use]
    pub fn row(&self, index: usize, secrets: Option<&SecretScope>) -> ScheduleJobRow {
        ScheduleJobRow::new(
            index,
            Redactor::redact_text(&self.job.name, secrets),
            Redactor::redact_text(&self.summary(), secrets),
        )
    }

    /// Stable reference to this proposal in a settled outcome.
    #[must_use]
    pub fn reference(&self) -> ProposalRef {
        ProposalRef {
            job_id: self.job_id.clone(),
            name: self.job.name.clone(),
        }
    }
}

/// A settled proposal identified by its stable job id and display name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProposalRef {
    /// Stable job identifier.
    pub job_id: String,
    /// Human-readable job name.
    pub name: String,
}

/// A job saved without a card, still undoable from its confirmation line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UndoableJob {
    /// Stable job identifier.
    pub job_id: String,
    /// Human-readable job name.
    pub name: String,
}

impl UndoableJob {
    /// The command that removes the saved job.
    #[must_use]
    pub fn undo_line(&self) -> String {
        format!("Undo: /cron remove {}", self.job_id)
    }
}

/// The settled result of one proposal round.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TurnProposalOutcome {
    /// Jobs saved and accepted by their scheduler.
    pub saved: Vec<ProposalRef>,
    /// Jobs saved but not yet accepted by an external scheduler.
    pub saved_unregistered: Vec<ProposalRef>,
    /// Jobs the user did not tick; this is not a failure.
    pub left_out: Vec<ProposalRef>,
    /// Kept jobs create refused, or whose first run passed while the card waited.
    pub failed: Vec<ProposalRef>,
    /// Jobs auto-saved without a card during the round, kept undoable.
    pub undoable_auto_saved: Vec<UndoableJob>,
    /// The routine offer this round's card carried, and what to keep about it,
    /// once the kept jobs were saved. `None` when the round held no offer.
    pub offer: Option<OfferedAnswer>,
}

impl TurnProposalOutcome {
    /// Whether any kept job genuinely failed to save.
    ///
    /// A job the user left out never counts as a failure.
    #[must_use]
    pub fn has_failures(&self) -> bool {
        !self.failed.is_empty()
    }

    /// The one note telling the model what the card did.
    #[must_use]
    pub fn summary_note(&self) -> String {
        let mut parts = Vec::new();
        if !self.saved.is_empty() {
            parts.push(format!("saved {}", quoted_names(&self.saved)));
        }
        if !self.saved_unregistered.is_empty() {
            parts.push(format!(
                "saved but not yet accepted by the scheduler {}",
                quoted_names(&self.saved_unregistered)
            ));
        }
        if !self.left_out.is_empty() {
            parts.push(format!("left out {}", quoted_names(&self.left_out)));
        }
        if !self.failed.is_empty() {
            parts.push(format!(
                "not saved, its first run passed or create refused it: {}",
                quoted_names(&self.failed)
            ));
        }
        if !self.undoable_auto_saved.is_empty() {
            parts.push(format!(
                "saved without a card: {}",
                self.undoable_auto_saved
                    .iter()
                    .map(|job| format!("\"{}\"", job.name))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        if parts.is_empty() {
            "nothing was proposed".to_owned()
        } else {
            parts.join("; ")
        }
    }
}

fn quoted_names(jobs: &[ProposalRef]) -> String {
    jobs.iter()
        .map(|job| format!("\"{}\"", job.name))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The proposals an interrupted turn dropped without showing a card.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiscardedRound {
    /// Proposals that were never saved.
    pub proposals: Vec<ProposalRef>,
    /// Jobs already auto-saved without a card, still undoable.
    pub undoable_auto_saved: Vec<UndoableJob>,
}

/// One assistant message's deferred schedule proposals.
#[derive(Debug, Clone, Default)]
pub struct TurnProposals {
    message_id: Option<String>,
    proposals: Vec<ProposedJob>,
    auto_saved: Vec<UndoableJob>,
    finished: bool,
}

/// A proposal round tied to one assistant message.
pub type ProposalRound = TurnProposals;

/// Keep the run, toolsets, model, folder, and delivery a card showed.
///
/// A relative schedule parsed again at save would move by the whole wait, and a
/// rebuilt job can lose the read-only pin, pinned model, or symlinked workdir the
/// user actually approved.
pub fn keep_shown_run(job: &mut ConsentJob, shown: &ConsentJob) {
    job.schedule = shown.schedule.clone();
    job.schedule_display.clone_from(&shown.schedule_display);
    job.next_run_at = shown.next_run_at;
    job.enabled = shown.enabled;
    job.timezone.clone_from(&shown.timezone);
    job.jitter_seconds = shown.jitter_seconds;
    job.repeat_times = shown.repeat_times;
    job.enabled_toolsets.clone_from(&shown.enabled_toolsets);
    job.toolsets_defaulted = shown.toolsets_defaulted;
    job.model.clone_from(&shown.model);
    job.provider.clone_from(&shown.provider);
    job.workdir.clone_from(&shown.workdir);
    job.context_from.clone_from(&shown.context_from);
    job.attach_to_session = shown.attach_to_session;
    job.origin.clone_from(&shown.origin);
    job.deliver.clone_from(&shown.deliver);
    job.failure_deliver.clone_from(&shown.failure_deliver);
}

impl TurnProposals {
    /// Start an unnamed proposal round.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Start the one proposal round for an assistant message.
    #[must_use]
    pub fn for_message(message_id: impl Into<String>) -> Self {
        Self {
            message_id: Some(message_id.into()),
            ..Self::default()
        }
    }

    /// Assistant message owning this round, when one was named.
    #[must_use]
    pub fn message_id(&self) -> Option<&str> {
        self.message_id.as_deref()
    }

    /// The proposals collected so far, in model order.
    #[must_use]
    pub fn proposals(&self) -> &[ProposedJob] {
        &self.proposals
    }

    /// Jobs auto-saved without a card during this round.
    #[must_use]
    pub fn auto_saved(&self) -> &[UndoableJob] {
        &self.auto_saved
    }

    /// Whether this round has already settled.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Whether the round collected no proposals.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.proposals.is_empty()
    }

    /// Defer one create to the round-end card, capturing its code snapshot.
    pub fn defer(
        &mut self,
        job: ConsentJob,
        args: Value,
        request: Option<&str>,
    ) -> Result<usize, ProposalError> {
        self.refuse_joined_offer()?;
        let proposal = ProposedJob::new(job, args, request);
        self.push(proposal)
    }

    /// Defer one create with an explicit code snapshot.
    pub fn defer_with_scripts(
        &mut self,
        job: ConsentJob,
        args: Value,
        request: Option<&str>,
        scripts_seen: Vec<ScriptSeen>,
    ) -> Result<usize, ProposalError> {
        self.refuse_joined_offer()?;
        let proposal = ProposedJob::with_scripts(job, args, request, scripts_seen);
        self.push(proposal)
    }

    /// Whether a routine offer may join this round: only a round that is still
    /// open and collected nothing of its own, so the offer is alone on its card.
    #[must_use]
    pub fn may_offer(&self) -> bool {
        !self.finished && self.proposals.is_empty()
    }

    /// Whether this round holds a job Hermes itself offered after a finished task.
    #[must_use]
    pub fn holds_offer(&self) -> bool {
        self.proposals
            .iter()
            .any(|proposal| proposal.offer.is_some())
    }

    /// Defer a job Hermes itself offered after a finished task to this round's
    /// card. `key` is the key of the request the offer answers.
    pub fn defer_offer(
        &mut self,
        job: ConsentJob,
        args: Value,
        request: Option<&str>,
        key: &str,
    ) -> Result<usize, ProposalError> {
        if !self.may_offer() {
            return Err(ProposalError::OfferNotAlone);
        }
        self.push(ProposedJob::offered(job, args, request, key))
    }

    /// Defer a job Hermes itself offered after a finished task to this round's
    /// card, reading the enabled MCP server list from `home`.
    pub fn defer_offer_in(
        &mut self,
        job: ConsentJob,
        args: Value,
        request: Option<&str>,
        key: &str,
        home: &HermesHome,
    ) -> Result<usize, ProposalError> {
        if !self.may_offer() {
            return Err(ProposalError::OfferNotAlone);
        }
        self.push(ProposedJob::offered_in(job, args, request, key, home))
    }

    fn refuse_joined_offer(&self) -> Result<(), ProposalError> {
        if self.holds_offer() {
            return Err(ProposalError::OfferNotAlone);
        }
        Ok(())
    }

    fn refuse_unanswered_offer(&self) -> Result<(), ProposalError> {
        if self.holds_offer() {
            return Err(ProposalError::OfferNeedsCard);
        }
        Ok(())
    }

    fn push(&mut self, mut proposal: ProposedJob) -> Result<usize, ProposalError> {
        if self.finished {
            return Err(ProposalError::RoundFinished);
        }
        if proposal.job.id.trim().is_empty() {
            if proposal.job.name.trim().is_empty() {
                return Err(ProposalError::MissingJobId);
            }
            // A name-only proposal still needs a distinct key: two proposals
            // both named "Daily summary" are two jobs, never one checkbox.
            proposal.job_id = format!("proposal-{}", self.proposals.len().saturating_add(1));
        } else {
            proposal.job.id.trim().clone_into(&mut proposal.job_id);
        }
        self.proposals.push(proposal);
        Ok(self.proposals.len().saturating_sub(1))
    }

    /// Track a job that saved without a card so its confirmation can undo it.
    pub fn remember_auto_saved(
        &mut self,
        job_id: impl Into<String>,
        name: impl Into<String>,
    ) -> Result<(), ProposalError> {
        if self.finished {
            return Err(ProposalError::RoundFinished);
        }
        self.auto_saved.push(UndoableJob {
            job_id: job_id.into(),
            name: name.into(),
        });
        Ok(())
    }

    /// Drop every proposal because the turn was interrupted or failed.
    ///
    /// No save callback runs. Auto-saved jobs from earlier in the round remain
    /// listed so their undo lines survive the interrupted turn.
    pub fn discard(&mut self) -> Result<DiscardedRound, ProposalError> {
        if self.finished {
            return Err(ProposalError::RoundFinished);
        }
        self.finished = true;
        Ok(DiscardedRound {
            proposals: std::mem::take(&mut self.proposals)
                .iter()
                .map(ProposedJob::reference)
                .collect(),
            undoable_auto_saved: std::mem::take(&mut self.auto_saved),
        })
    }

    /// The shared cards this round would show, at most ten jobs each.
    #[must_use]
    pub fn cards(&self, secrets: Option<&SecretScope>) -> Vec<RedactedScheduleCard> {
        let request = self
            .proposals
            .first()
            .and_then(|proposal| proposal.request.as_deref());
        proposal_batches(&self.proposals)
            .into_iter()
            .filter_map(|batch| build_batched_card(batch, request, secrets))
            .collect()
    }

    /// Settle the round, saving only the jobs whose ids the user ticked.
    ///
    /// `kept_job_ids` `None` means the round had no shared card and every
    /// proposal is kept; `Some(&[])` means the user ticked nothing. Jobs left
    /// out are reported separately and never count as failures. A round may
    /// settle only once.
    ///
    /// A round that holds a routine offer settles only through
    /// [`TurnProposals::finish_card`].
    pub fn finish<F>(
        &mut self,
        kept_job_ids: Option<&[String]>,
        save: F,
    ) -> Result<TurnProposalOutcome, ProposalError>
    where
        F: FnMut(&ProposedJob) -> ProposalSave,
    {
        self.refuse_unanswered_offer()?;
        self.settle(
            |_position, proposal| {
                kept_job_ids.is_none_or(|ids| {
                    ids.iter()
                        .any(|job_id| job_id.as_str() == proposal.job_id.as_str())
                })
            },
            save,
        )
    }

    /// Settle the round by 1-based row position.
    ///
    /// Schedule cards list rows as `1..=N`, so two proposals with the same
    /// name remain distinct checkboxes. `kept_indices` `None` keeps every
    /// proposal; `Some(&[])` keeps none. Out-of-range indices match nothing.
    ///
    /// A round that holds a routine offer settles only through
    /// [`TurnProposals::finish_card`].
    pub fn finish_by_indices<F>(
        &mut self,
        kept_indices: Option<&[usize]>,
        save: F,
    ) -> Result<TurnProposalOutcome, ProposalError>
    where
        F: FnMut(&ProposedJob) -> ProposalSave,
    {
        self.refuse_unanswered_offer()?;
        self.settle(
            |position, _proposal| kept_indices.is_none_or(|indices| indices.contains(&position)),
            save,
        )
    }

    /// Settle the round from how its card ended.
    ///
    /// The kept jobs are saved first. Only then does the outcome say what to
    /// keep about a routine offer on the card, so a suggestions store that
    /// cannot be written never loses a job the person allowed.
    ///
    /// When no card could be shown, a standing "Always allow new jobs" grant
    /// (`standing_consent`) keeps what the model proposed, never an offer
    /// nobody saw.
    pub fn finish_card<F>(
        &mut self,
        answer: &CardAnswer,
        standing_consent: bool,
        save: F,
    ) -> Result<TurnProposalOutcome, ProposalError>
    where
        F: FnMut(&ProposedJob) -> ProposalSave,
    {
        let offered = self
            .proposals
            .first()
            .filter(|proposal| proposal.offer.is_some())
            .cloned();
        let rows = self.proposals.len();
        let kept = if answer.outcome == CardOutcome::NotShown {
            kept_without_card(offered.is_some(), standing_consent, rows)
        } else {
            answer.kept.clone()
        };
        let mut outcome = self.settle(|position, _proposal| kept.contains(&position), save)?;
        if let Some(proposal) = offered
            && let Some(key) = proposal.offer
        {
            let mut saved = outcome.saved.iter().chain(&outcome.saved_unregistered);
            let accepted = saved.any(|reference| reference.job_id == proposal.job_id);
            outcome.offer = Some(OfferedAnswer {
                key,
                title: proposal.job.name,
                description: proposal.job.prompt,
                answer: offer_answer(answer.outcome, accepted),
            });
        }
        Ok(outcome)
    }

    fn settle<F, K>(
        &mut self,
        mut keep: K,
        mut save: F,
    ) -> Result<TurnProposalOutcome, ProposalError>
    where
        F: FnMut(&ProposedJob) -> ProposalSave,
        K: FnMut(usize, &ProposedJob) -> bool,
    {
        if self.finished {
            return Err(ProposalError::RoundFinished);
        }
        self.finished = true;
        let proposals = std::mem::take(&mut self.proposals);
        let auto_saved = std::mem::take(&mut self.auto_saved);
        let mut outcome = TurnProposalOutcome {
            undoable_auto_saved: auto_saved,
            ..TurnProposalOutcome::default()
        };
        for (index, proposal) in proposals.into_iter().enumerate() {
            let position = index.saturating_add(1);
            if !keep(position, &proposal) {
                outcome.left_out.push(proposal.reference());
                continue;
            }
            match save(&proposal) {
                ProposalSave::Saved => outcome.saved.push(proposal.reference()),
                ProposalSave::SavedUnregistered => {
                    outcome.saved_unregistered.push(proposal.reference());
                }
                ProposalSave::Refused => outcome.failed.push(proposal.reference()),
            }
        }
        Ok(outcome)
    }
}

/// Split proposals into shared cards capped at [`MAX_BATCHED_SCHEDULE_JOBS`].
#[must_use]
pub fn proposal_batches(proposals: &[ProposedJob]) -> Vec<&[ProposedJob]> {
    proposals.chunks(MAX_BATCHED_SCHEDULE_JOBS).collect()
}

/// A card surface's redacted copy of one shared schedule card.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactedScheduleCard {
    /// Synthetic command / display target already safe to show.
    pub command: String,
    /// Card description already safe to show.
    pub description: String,
    /// Redacted job rows listed by the card.
    pub jobs: Vec<ScheduleJobRow>,
}

/// Redact a schedule card's command, description, and job rows.
#[must_use]
pub fn redact_schedule_card(
    command: &str,
    description: &str,
    jobs: &[ScheduleJobRow],
    secrets: Option<&SecretScope>,
) -> RedactedScheduleCard {
    RedactedScheduleCard {
        command: Redactor::redact_text(command, secrets),
        description: Redactor::redact_text(description, secrets),
        jobs: jobs
            .iter()
            .map(|job| {
                ScheduleJobRow::new(
                    job.index,
                    Redactor::redact_text(&job.name, secrets),
                    Redactor::redact_text(&job.summary, secrets),
                )
            })
            .collect(),
    }
}

/// Build one shared card for a batch, redacting every displayed field.
///
/// Returns `None` for an empty batch. The row count never exceeds
/// [`MAX_BATCHED_SCHEDULE_JOBS`].
#[must_use]
pub fn build_batched_card(
    batch: &[ProposedJob],
    request: Option<&str>,
    secrets: Option<&SecretScope>,
) -> Option<RedactedScheduleCard> {
    let first = batch.first()?;
    let rows: Vec<ScheduleJobRow> = batch
        .iter()
        .enumerate()
        .map(|(index, proposal)| proposal.row(index.saturating_add(1), secrets))
        .collect();
    let mut description = if batch.len() == 1 {
        let why = if first.offer.is_some() {
            cronjob_consent::why_offered(&first.reach)
        } else {
            proposal_why(request)
        };
        format!("Schedule {}\n{}", first.summary(), why)
    } else {
        let mut lines = vec![format!("Schedule these {} jobs:", batch.len())];
        for (index, proposal) in batch.iter().enumerate() {
            lines.push(format!(
                "{}. {}",
                index.saturating_add(1),
                proposal.summary()
            ));
        }
        lines.push(proposal_why(request));
        lines.join("\n")
    };
    if first
        .job
        .next_run_at
        .or(first.job.schedule.run_at)
        .is_some()
    {
        description.push_str(
            "\nAnswer before the first run this card shows: after it, that job is not saved.",
        );
    }
    let command = format!("<cronjob_manage> (schedule \"{}\")", first.job.name);
    Some(redact_schedule_card(&command, &description, &rows, secrets))
}

/// What became of the card that offered a job.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CardOutcome {
    /// No card could be shown when the turn ended.
    #[default]
    NotShown,
    /// The person answered it.
    Answered,
    /// The person denied the job.
    Denied,
    /// The person wrote a new message instead of answering, which dismissed it.
    Dismissed,
    /// Nobody answered it in time.
    TimedOut,
    /// It ended some other way, such as nobody being able to answer it.
    Other,
}

impl CardOutcome {
    /// Read the gate's word for how a card ended, as
    /// [`cronjob_consent::card_outcome`] reports it. An empty word means no
    /// card was shown.
    #[must_use]
    pub fn parse(word: &str) -> Self {
        match word {
            "" => Self::NotShown,
            "answered" => Self::Answered,
            "denied" => Self::Denied,
            "dismissed" => Self::Dismissed,
            "timeout" => Self::TimedOut,
            _ => Self::Other,
        }
    }
}

/// How the turn-end card ended and what it kept.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardAnswer {
    /// Rows the person kept, by 1-based position: every row when the card was
    /// approved as a whole, none when it was denied, dismissed or not answered.
    pub kept: Vec<usize>,
    /// How the card ended.
    pub outcome: CardOutcome,
}

impl CardAnswer {
    /// A card that ended with `outcome` and kept every one of `rows` rows.
    #[must_use]
    pub fn whole(outcome: CardOutcome, rows: usize) -> Self {
        Self {
            kept: (1..=rows).collect(),
            outcome,
        }
    }

    /// A card that ended with `outcome` and kept nothing.
    #[must_use]
    pub fn nothing(outcome: CardOutcome) -> Self {
        Self {
            kept: Vec::new(),
            outcome,
        }
    }
}

/// The rows a turn-end card keeps when nobody could show it.
///
/// A standing "Always allow new jobs" grant (`standing_consent`) covers what
/// the model proposes, never an offer nobody saw.
#[must_use]
pub fn kept_without_card(is_offer: bool, standing_consent: bool, rows: usize) -> Vec<usize> {
    if is_offer || !standing_consent {
        return Vec::new();
    }
    (1..=rows).collect()
}

/// What to keep about a routine offer whose card ended as `outcome`, once the
/// jobs it kept were saved (`accepted` says whether the offered job was).
///
/// A card nobody answered in time counts as shown only and its task can be
/// offered again; one never shown counts nothing.
#[must_use]
pub const fn offer_answer(outcome: CardOutcome, accepted: bool) -> OfferAnswer {
    match outcome {
        CardOutcome::Answered
        | CardOutcome::Denied
        | CardOutcome::Dismissed
        | CardOutcome::TimedOut => {
            if accepted {
                OfferAnswer::Accepted
            } else if matches!(outcome, CardOutcome::Denied | CardOutcome::Dismissed) {
                OfferAnswer::Declined
            } else {
                OfferAnswer::Unanswered
            }
        }
        CardOutcome::NotShown | CardOutcome::Other => OfferAnswer::NotShown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::routine_offer::{declined_before, load_suggestions, remember};

    fn job(id: &str, name: &str) -> ConsentJob {
        ConsentJob {
            id: id.to_owned(),
            name: name.to_owned(),
            schedule_display: "in 3h".to_owned(),
            prompt: format!("Remind the user: {name}."),
            ..ConsentJob::default()
        }
    }

    #[test]
    fn one_round_collects_every_proposal_and_batches_at_ten() {
        let mut round = TurnProposals::for_message("assistant-1");
        assert_eq!(round.message_id(), Some("assistant-1"));
        for index in 0..11 {
            round
                .defer(
                    job(&format!("job-{index}"), &format!("Job {index}")),
                    serde_json::json!({"action": "create"}),
                    Some("in 3h"),
                )
                .unwrap_or_else(|error| panic!("defer: {error}"));
        }
        let sizes: Vec<usize> = round
            .cards(None)
            .iter()
            .map(|card| card.jobs.len())
            .collect();
        assert_eq!(sizes, vec![MAX_BATCHED_SCHEDULE_JOBS, 1]);
        assert!(
            round
                .cards(None)
                .iter()
                .all(|card| card.jobs.len() <= MAX_BATCHED_SCHEDULE_JOBS)
        );
    }

    #[test]
    fn duplicate_name_only_proposals_settle_by_row_not_by_name() {
        let mut round = TurnProposals::new();
        round
            .defer(
                job("", "Daily summary"),
                serde_json::json!({"action": "create", "prompt": "one"}),
                Some("in 3h"),
            )
            .unwrap_or_else(|error| panic!("defer: {error}"));
        round
            .defer(
                job("", "Daily summary"),
                serde_json::json!({"action": "create", "prompt": "two"}),
                Some("in 3h"),
            )
            .unwrap_or_else(|error| panic!("defer: {error}"));

        let keys = round
            .proposals()
            .iter()
            .map(|proposal| proposal.job_id.clone())
            .collect::<Vec<_>>();
        assert_eq!(keys, vec!["proposal-1".to_owned(), "proposal-2".to_owned()]);

        let mut saved = Vec::new();
        let outcome = round
            .finish_by_indices(Some(&[1]), |proposal| {
                saved.push(proposal.job_id.clone());
                ProposalSave::Saved
            })
            .unwrap_or_else(|error| panic!("finish: {error}"));
        assert_eq!(saved, vec!["proposal-1".to_owned()]);
        assert_eq!(outcome.saved.len(), 1);
        assert_eq!(
            outcome.saved.first().map(|job| job.job_id.as_str()),
            Some("proposal-1")
        );
        assert_eq!(outcome.left_out.len(), 1);
        assert_eq!(
            outcome.left_out.first().map(|job| job.job_id.as_str()),
            Some("proposal-2")
        );
    }

    #[test]
    fn ticked_jobs_are_saved_and_left_out_jobs_are_not_failures() {
        let mut round = TurnProposals::new();
        for (id, name) in [("a", "Alpha"), ("b", "Bravo"), ("c", "Charlie")] {
            round
                .defer(
                    job(id, name),
                    serde_json::json!({"action": "create"}),
                    Some("in 3h"),
                )
                .unwrap_or_else(|error| panic!("defer: {error}"));
        }
        let kept = vec!["b".to_owned()];
        let mut saved = Vec::new();
        let outcome = round
            .finish(Some(&kept), |proposal| {
                saved.push(proposal.job_id.clone());
                ProposalSave::Saved
            })
            .unwrap_or_else(|error| panic!("finish: {error}"));
        assert_eq!(saved, vec!["b".to_owned()]);
        assert_eq!(
            outcome
                .saved
                .iter()
                .map(|job| job.job_id.as_str())
                .collect::<Vec<_>>(),
            vec!["b"]
        );
        assert_eq!(
            outcome
                .left_out
                .iter()
                .map(|job| job.job_id.as_str())
                .collect::<Vec<_>>(),
            vec!["a", "c"]
        );
        assert_eq!(outcome.failed.len(), 0);
        assert!(!outcome.has_failures());
        assert!(outcome.summary_note().contains("saved \"Bravo\""));
        assert!(
            outcome
                .summary_note()
                .contains("left out \"Alpha\", \"Charlie\"")
        );
        assert!(!outcome.summary_note().contains("not saved"));
    }

    #[test]
    fn empty_selection_keeps_none_and_none_keeps_all() {
        let mut round = TurnProposals::new();
        round
            .defer(job("a", "Alpha"), serde_json::json!({}), None)
            .unwrap_or_else(|error| panic!("defer: {error}"));
        let mut calls = 0_usize;
        let outcome = round
            .finish(Some(&[]), |_proposal| {
                calls = calls.saturating_add(1);
                ProposalSave::Saved
            })
            .unwrap_or_else(|error| panic!("finish: {error}"));
        assert_eq!(calls, 0);
        assert_eq!(outcome.saved.len(), 0);
        assert_eq!(outcome.left_out.len(), 1);

        let mut round = TurnProposals::new();
        round
            .defer(job("b", "Bravo"), serde_json::json!({}), None)
            .unwrap_or_else(|error| panic!("defer: {error}"));
        let outcome = round
            .finish(None, |_proposal| ProposalSave::SavedUnregistered)
            .unwrap_or_else(|error| panic!("finish: {error}"));
        assert_eq!(outcome.saved_unregistered.len(), 1);
        assert_eq!(outcome.failed.len(), 0);
    }

    #[test]
    fn a_round_settles_once_and_refuses_more_deferrals() {
        let mut round = TurnProposals::new();
        round
            .defer(job("a", "Alpha"), serde_json::json!({}), None)
            .unwrap_or_else(|error| panic!("defer: {error}"));
        round
            .finish(None, |_proposal| ProposalSave::Saved)
            .unwrap_or_else(|error| panic!("finish: {error}"));
        assert!(round.is_finished());
        assert_eq!(
            round.defer(job("b", "Bravo"), serde_json::json!({}), None),
            Err(ProposalError::RoundFinished)
        );
        assert_eq!(
            round.finish(None, |_proposal| ProposalSave::Saved),
            Err(ProposalError::RoundFinished)
        );
    }

    #[test]
    fn auto_saved_jobs_are_tracked_as_undoable() {
        let mut round = TurnProposals::new();
        round
            .remember_auto_saved("job-1", "Call the bank")
            .unwrap_or_else(|error| panic!("remember: {error}"));
        let outcome = round
            .finish(None, |_proposal| ProposalSave::Saved)
            .unwrap_or_else(|error| panic!("finish: {error}"));
        assert_eq!(outcome.undoable_auto_saved.len(), 1);
        assert_eq!(
            outcome
                .undoable_auto_saved
                .first()
                .map(UndoableJob::undo_line),
            Some("Undo: /cron remove job-1".to_owned())
        );
        assert!(outcome.summary_note().contains("saved without a card"));
    }

    #[test]
    fn an_interrupted_round_drops_proposals_but_keeps_auto_saved_undo_entries() {
        let mut round = TurnProposals::new();
        round
            .defer(job("a", "Alpha"), serde_json::json!({}), Some("in 3h"))
            .unwrap_or_else(|error| panic!("defer: {error}"));
        round
            .remember_auto_saved("job-1", "Call the bank")
            .unwrap_or_else(|error| panic!("remember: {error}"));
        let discarded = round
            .discard()
            .unwrap_or_else(|error| panic!("discard: {error}"));
        assert_eq!(
            discarded
                .proposals
                .iter()
                .map(|proposal| proposal.job_id.as_str())
                .collect::<Vec<_>>(),
            vec!["a"]
        );
        assert_eq!(discarded.undoable_auto_saved.len(), 1);
        assert_eq!(
            discarded
                .undoable_auto_saved
                .first()
                .map(UndoableJob::undo_line),
            Some("Undo: /cron remove job-1".to_owned())
        );
        assert!(round.is_finished());
        assert_eq!(round.cards(None).len(), 0);
    }

    #[test]
    fn keep_shown_run_copies_relative_time_toolsets_model_folder_and_delivery() {
        let mut shown = job("a", "Alpha");
        shown.schedule_display = "in 3h".to_owned();
        shown.next_run_at = Some(
            time::OffsetDateTime::from_unix_timestamp(1_700_003_600)
                .unwrap_or_else(|_| time::OffsetDateTime::now_utc()),
        );
        shown.enabled_toolsets = Some(vec!["web".to_owned(), "no_mcp".to_owned()]);
        shown.toolsets_defaulted = true;
        shown.model = Some("model-one".to_owned());
        shown.provider = Some("provider-one".to_owned());
        shown.workdir = Some("/tmp/work".to_owned());
        shown.deliver = Some("origin".to_owned());
        let mut rebuilt = job("a", "Alpha");
        keep_shown_run(&mut rebuilt, &shown);
        assert_eq!(rebuilt.schedule_display, shown.schedule_display);
        assert_eq!(rebuilt.next_run_at, shown.next_run_at);
        assert_eq!(rebuilt.enabled_toolsets, shown.enabled_toolsets);
        assert!(rebuilt.toolsets_defaulted);
        assert_eq!(rebuilt.model, shown.model);
        assert_eq!(rebuilt.provider, shown.provider);
        assert_eq!(rebuilt.workdir, shown.workdir);
        assert_eq!(rebuilt.deliver, shown.deliver);
    }

    #[test]
    fn descriptions_and_rows_are_redacted_before_they_leave_the_gate() {
        let secret = "test-only-approval-secret-value";
        let mut scope = SecretScope::in_memory();
        scope
            .set("APPROVAL_TEST_KEY", secret)
            .unwrap_or_else(|error| panic!("secret: {error}"));
        let mut round = TurnProposals::new();
        let mut first = job("a", "Alpha");
        first.prompt = format!("Use {secret} in the prompt.");
        first.deliver = Some("slack:#eng".to_owned());
        let mut second = job("b", "Bravo");
        second.name = format!("Bravo {secret}");
        round
            .defer(first, serde_json::json!({}), Some(secret))
            .unwrap_or_else(|error| panic!("defer: {error}"));
        round
            .defer(second, serde_json::json!({}), Some(secret))
            .unwrap_or_else(|error| panic!("defer: {error}"));
        let cards = round.cards(Some(&scope));
        assert_eq!(cards.len(), 1);
        let serialized = serde_json::to_string(&cards).unwrap_or_default();
        assert!(!serialized.contains(secret), "{serialized}");
        assert!(serialized.contains("[REDACTED]"), "{serialized}");
        assert!(
            cards
                .first()
                .is_some_and(|card| card.jobs.len() <= MAX_BATCHED_SCHEDULE_JOBS)
        );
    }

    #[test]
    fn stored_code_snapshot_travels_with_the_proposal() {
        let scripts = vec![ScriptSeen {
            key: "script".to_owned(),
            path: "check.py".to_owned(),
            sha256: Some("0".repeat(64)),
            preview: Some("print(1)\n".to_owned()),
            more: false,
        }];
        let mut round = TurnProposals::new();
        round
            .defer_with_scripts(
                job("a", "Alpha"),
                serde_json::json!({"action": "create"}),
                Some("in 3h"),
                scripts,
            )
            .unwrap_or_else(|error| panic!("defer: {error}"));
        assert_eq!(
            round
                .proposals()
                .first()
                .and_then(|proposal| proposal.scripts_seen.first())
                .and_then(|seen| seen.sha256.as_deref())
                .map(str::len),
            Some(64_usize)
        );
    }

    #[test]
    fn proposed_row_keeps_the_preview_hashed_when_the_job_was_captured() {
        let directory = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let path = directory.path().join("check.py");
        std::fs::write(&path, "print('before')\n").unwrap_or_else(|error| panic!("write: {error}"));
        let mut proposed = job("a", "Alpha");
        proposed.script = Some(path.to_string_lossy().into_owned());

        let proposal = ProposedJob::new(
            proposed,
            serde_json::json!({"action": "create"}),
            Some("in 3h"),
        );
        let before = proposal.row(1, None);
        assert!(
            before.summary.contains("print('before')"),
            "{}",
            before.summary
        );

        std::fs::write(&path, "print('after')\n").unwrap_or_else(|error| panic!("write: {error}"));
        let after = proposal.row(1, None);
        assert_eq!(after, before);
        assert!(
            !after.summary.contains("print('after')"),
            "{}",
            after.summary
        );
        assert_eq!(
            cronjob_consent::changed_since_card_in(
                &proposal.job,
                &proposal.scripts_seen,
                None,
                directory.path(),
            ),
            Some(cronjob_consent::SCRIPT_CHANGED)
        );
    }

    const OFFER_KEY: &str = "routine_offer:0123456789abcdef";
    const FINISHED_TASK: &str = "Go through ./inbox.txt and tell me what needs a reply.";

    fn offered_job() -> ConsentJob {
        let mut offered = job("", "Inbox digest");
        offered.schedule_display = "every weekday at 8am".to_owned();
        offered.prompt = "Read the inbox and list what needs a reply.".to_owned();
        offered.enabled_toolsets =
            Some(vec!["file".to_owned(), cronjob_consent::NO_MCP.to_owned()]);
        offered.toolsets_defaulted = false;
        offered
    }

    fn offered_round() -> TurnProposals {
        let dir = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(dir.path(), "default")
            .unwrap_or_else(|error| panic!("hermes home: {error}"));
        let mut round = TurnProposals::new();
        round
            .defer_offer_in(
                offered_job(),
                serde_json::json!({"action": "create"}),
                Some(FINISHED_TASK),
                OFFER_KEY,
                &home,
            )
            .unwrap_or_else(|error| panic!("defer_offer: {error}"));
        round
    }

    fn offer_of(outcome: &TurnProposalOutcome) -> &OfferedAnswer {
        outcome
            .offer
            .as_ref()
            .unwrap_or_else(|| panic!("expected the offer's answer"))
    }

    fn temp_store() -> (tempfile::TempDir, std::path::PathBuf) {
        let directory = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let path = directory.path().join("suggestions.json");
        (directory, path)
    }

    #[test]
    fn an_offered_job_is_alone_on_its_card_and_the_card_says_why() {
        let round = offered_round();
        let cards = round.cards(None);
        assert_eq!(cards.len(), 1);
        let card = cards.first().unwrap_or_else(|| panic!("expected one card"));
        let description = &card.description;
        assert!(description.contains("\"Inbox digest\""), "{description}");
        assert!(
            description.contains("every weekday at 8am"),
            "{description}"
        );
        assert!(description.contains("it can use file"), "{description}");
        assert!(
            description.contains(
                "Why: you just had this done once; Hermes can repeat it for you\nNote: it can use file"
            ),
            "{description}"
        );
        assert!(
            !description.contains("you did not ask for a job this turn"),
            "{description}"
        );
        assert_eq!(card.jobs.len(), 1);
        let proposal = round
            .proposals()
            .first()
            .unwrap_or_else(|| panic!("expected the offer"));
        assert_eq!(proposal.offer.as_deref(), Some(OFFER_KEY));
        assert_eq!(proposal.reach, vec!["it can use file".to_owned()]);
        assert_eq!(proposal.request.as_deref(), Some(FINISHED_TASK));
    }

    #[test]
    fn an_allowed_offer_is_saved_first_and_its_answer_kept_once() {
        let (_directory, store) = temp_store();
        let mut round = offered_round();
        let mut saved = Vec::new();
        let outcome = round
            .finish_card(
                &CardAnswer::whole(CardOutcome::Answered, 1),
                false,
                |proposal| {
                    saved.push(proposal.job.name.clone());
                    ProposalSave::Saved
                },
            )
            .unwrap_or_else(|error| panic!("finish_card: {error}"));
        assert_eq!(saved, vec!["Inbox digest".to_owned()]);
        assert_eq!(outcome.saved.len(), 1);
        assert_eq!(outcome.left_out.len(), 0);
        let kept = offer_of(&outcome);
        assert_eq!(kept.answer, OfferAnswer::Accepted);
        assert_eq!(kept.key, OFFER_KEY);
        assert_eq!(kept.title, "Inbox digest");
        assert_eq!(
            kept.description,
            "Read the inbox and list what needs a reply."
        );
        remember(&store, kept).unwrap_or_else(|error| panic!("remember: {error}"));
        assert!(round.is_finished());

        // As in a new chat, where the session's own count starts over: the
        // answer outlives it, so the same task is not offered again.
        let records = load_suggestions(&store).unwrap_or_else(|error| panic!("load: {error}"));
        let (seen, declined) = declined_before(&records, OFFER_KEY);
        assert!(seen);
        assert_eq!(declined.len(), 0);
    }

    #[test]
    fn a_denied_offer_saves_nothing_and_is_not_offered_again() {
        let (_directory, store) = temp_store();
        let mut round = offered_round();
        let mut saves = 0;
        let outcome = round
            .finish_card(
                &CardAnswer::nothing(CardOutcome::Denied),
                false,
                |_proposal| {
                    saves += 1;
                    ProposalSave::Saved
                },
            )
            .unwrap_or_else(|error| panic!("finish_card: {error}"));
        assert_eq!(saves, 0);
        assert_eq!(outcome.failed.len(), 0);
        assert_eq!(outcome.left_out.len(), 1);
        let kept = offer_of(&outcome);
        assert_eq!(kept.answer, OfferAnswer::Declined);
        remember(&store, kept).unwrap_or_else(|error| panic!("remember: {error}"));
        let records = load_suggestions(&store).unwrap_or_else(|error| panic!("load: {error}"));
        let (seen, declined) = declined_before(&records, OFFER_KEY);
        assert!(seen);
        assert_eq!(declined, vec!["Inbox digest".to_owned()]);
    }

    #[test]
    fn a_locked_suggestions_store_cannot_lose_the_job_the_person_allowed() {
        let (directory, _unused) = temp_store();
        let mut round = offered_round();
        let mut order = Vec::new();
        let outcome = round
            .finish_card(
                &CardAnswer::whole(CardOutcome::Answered, 1),
                false,
                |proposal| {
                    order.push(format!("saved {}", proposal.job.name));
                    ProposalSave::Saved
                },
            )
            .unwrap_or_else(|error| panic!("finish_card: {error}"));
        // Another program holds the store: the answer cannot be kept...
        let locked = directory.path().join("suggestions.json");
        std::fs::create_dir(&locked).unwrap_or_else(|error| panic!("mkdir: {error}"));
        assert!(remember(&locked, offer_of(&outcome)).is_err());
        // ...but the job was saved before anyone tried to keep it.
        assert_eq!(order, vec!["saved Inbox digest".to_owned()]);
        assert_eq!(outcome.saved.len(), 1);
    }

    #[test]
    fn a_standing_grant_never_saves_an_offer_nobody_saw() {
        let mut round = offered_round();
        let mut saves = 0;
        let outcome = round
            .finish_card(
                &CardAnswer::nothing(CardOutcome::NotShown),
                true,
                |_proposal| {
                    saves += 1;
                    ProposalSave::Saved
                },
            )
            .unwrap_or_else(|error| panic!("finish_card: {error}"));
        assert_eq!(saves, 0);
        assert_eq!(outcome.saved.len(), 0);
        assert_eq!(outcome.left_out.len(), 1);
        assert_eq!(offer_of(&outcome).answer, OfferAnswer::NotShown);

        // What the model proposed is still saved on the standing grant.
        let mut round = TurnProposals::new();
        round
            .defer(job("a", "Alpha"), serde_json::json!({}), None)
            .unwrap_or_else(|error| panic!("defer: {error}"));
        let mut saves = 0;
        let outcome = round
            .finish_card(
                &CardAnswer::nothing(CardOutcome::NotShown),
                true,
                |_proposal| {
                    saves += 1;
                    ProposalSave::Saved
                },
            )
            .unwrap_or_else(|error| panic!("finish_card: {error}"));
        assert_eq!(saves, 1);
        assert_eq!(outcome.saved.len(), 1);
        assert_eq!(outcome.offer, None);

        assert_eq!(kept_without_card(false, false, 3).len(), 0);
        assert_eq!(kept_without_card(true, true, 3).len(), 0);
        assert_eq!(kept_without_card(false, true, 3), vec![1, 2, 3]);
    }

    #[test]
    fn an_unanswered_offer_is_not_a_refusal() {
        let (_directory, store) = temp_store();
        let mut round = offered_round();
        let mut saves = 0;
        let outcome = round
            .finish_card(
                &CardAnswer::nothing(CardOutcome::TimedOut),
                false,
                |_proposal| {
                    saves += 1;
                    ProposalSave::Saved
                },
            )
            .unwrap_or_else(|error| panic!("finish_card: {error}"));
        assert_eq!(saves, 0);
        let kept = offer_of(&outcome);
        assert_eq!(kept.answer, OfferAnswer::Unanswered);
        remember(&store, kept).unwrap_or_else(|error| panic!("remember: {error}"));
        let records = load_suggestions(&store).unwrap_or_else(|error| panic!("load: {error}"));
        assert_eq!(records.len(), 0);
        assert!(!declined_before(&records, OFFER_KEY).0);
    }

    #[test]
    fn an_offer_allowed_after_its_first_run_passed_keeps_nothing() {
        let mut round = offered_round();
        let outcome = round
            .finish_card(
                &CardAnswer::whole(CardOutcome::Answered, 1),
                false,
                |_proposal| ProposalSave::Refused,
            )
            .unwrap_or_else(|error| panic!("finish_card: {error}"));
        assert_eq!(outcome.failed.len(), 1);
        assert_eq!(offer_of(&outcome).answer, OfferAnswer::Unanswered);
    }

    #[test]
    fn what_is_kept_follows_how_the_card_ended_and_whether_the_job_was_saved() {
        for (outcome, accepted, expected) in [
            (CardOutcome::Answered, true, OfferAnswer::Accepted),
            (CardOutcome::TimedOut, true, OfferAnswer::Accepted),
            (CardOutcome::Denied, false, OfferAnswer::Declined),
            (CardOutcome::Dismissed, false, OfferAnswer::Declined),
            (CardOutcome::Answered, false, OfferAnswer::Unanswered),
            (CardOutcome::TimedOut, false, OfferAnswer::Unanswered),
            (CardOutcome::NotShown, false, OfferAnswer::NotShown),
            (CardOutcome::NotShown, true, OfferAnswer::NotShown),
            (CardOutcome::Other, true, OfferAnswer::NotShown),
        ] {
            assert_eq!(offer_answer(outcome, accepted), expected, "{outcome:?}");
        }
        assert_eq!(CardOutcome::parse("answered"), CardOutcome::Answered);
        assert_eq!(CardOutcome::parse("denied"), CardOutcome::Denied);
        assert_eq!(CardOutcome::parse("dismissed"), CardOutcome::Dismissed);
        assert_eq!(CardOutcome::parse("timeout"), CardOutcome::TimedOut);
        assert_eq!(CardOutcome::parse("cancelled"), CardOutcome::Other);
        assert_eq!(CardOutcome::parse(""), CardOutcome::NotShown);
    }

    #[test]
    fn an_offer_is_alone_on_its_card_and_settles_only_with_how_that_card_ended() {
        let mut round = TurnProposals::new();
        round
            .defer(job("a", "Alpha"), serde_json::json!({}), None)
            .unwrap_or_else(|error| panic!("defer: {error}"));
        assert!(!round.may_offer());
        let joined = round.defer_offer(offered_job(), serde_json::json!({}), None, OFFER_KEY);
        assert_eq!(joined, Err(ProposalError::OfferNotAlone));

        let mut round = offered_round();
        assert!(round.holds_offer());
        assert!(!round.may_offer());
        let joined = round.defer(job("b", "Bravo"), serde_json::json!({}), None);
        assert_eq!(joined, Err(ProposalError::OfferNotAlone));
        let settled = round.finish(None, |_proposal| ProposalSave::Saved);
        assert_eq!(settled, Err(ProposalError::OfferNeedsCard));
        let settled = round.finish_by_indices(None, |_proposal| ProposalSave::Saved);
        assert_eq!(settled, Err(ProposalError::OfferNeedsCard));
        assert!(!round.is_finished());

        let outcome = round
            .finish_card(
                &CardAnswer::whole(CardOutcome::Answered, 1),
                false,
                |_proposal| ProposalSave::Saved,
            )
            .unwrap_or_else(|error| panic!("finish_card: {error}"));
        assert_eq!(outcome.saved.len(), 1);
        let late = round.defer_offer(offered_job(), serde_json::json!({}), None, OFFER_KEY);
        assert_eq!(late, Err(ProposalError::OfferNotAlone));
    }

    #[test]
    fn a_stopped_turn_drops_its_offer_without_a_card() {
        let mut round = offered_round();
        let dropped = round
            .discard()
            .unwrap_or_else(|error| panic!("discard: {error}"));
        assert_eq!(dropped.proposals.len(), 1);
        assert_eq!(round.cards(None).len(), 0);
    }
}
