//! One proposal round per assistant message for model-proposed schedule jobs.
//!
//! A model may propose several jobs across tool rounds in one message. Rather
//! than opening a card per round, the round collects every proposed job and
//! draws one shared card per [`MAX_BATCHED_SCHEDULE_JOBS`] rows. The person's
//! checkbox selection is authoritative: an omitted job is left out, not a
//! failure. Jobs saved without a card stay undoable.

use hermes_core::SecretScope;
use hermes_security::{Redactor, ScheduleJobRow};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::cronjob_consent::{
    self, ConsentJob, ScriptSeen, approval_summary_with_scripts, proposal_why,
};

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
        }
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
        let proposal = ProposedJob::with_scripts(job, args, request, scripts_seen);
        self.push(proposal)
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
    pub fn finish<F>(
        &mut self,
        kept_job_ids: Option<&[String]>,
        save: F,
    ) -> Result<TurnProposalOutcome, ProposalError>
    where
        F: FnMut(&ProposedJob) -> ProposalSave,
    {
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
    pub fn finish_by_indices<F>(
        &mut self,
        kept_indices: Option<&[usize]>,
        save: F,
    ) -> Result<TurnProposalOutcome, ProposalError>
    where
        F: FnMut(&ProposedJob) -> ProposalSave,
    {
        self.settle(
            |position, _proposal| kept_indices.is_none_or(|indices| indices.contains(&position)),
            save,
        )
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
        format!("Schedule {}\n{}", first.summary(), proposal_why(request))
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
