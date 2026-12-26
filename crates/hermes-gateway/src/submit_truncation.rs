//! A direct `prompt.submit` can drop a turn itself (an edit, a regenerate):
//! the truncated transcript no longer holds the result an "unchanged"
//! skill-view stub points at.
//!
//! The upstream wire contract names the cut with one of
//! `truncate_before_user_ordinal`, `truncate_before_row_id`, or
//! `truncate_before_message_id` plus `confirm_truncate`; the Rust gateway
//! validates those keys against the contract and this module carries the
//! cut's decision and its side effect: a confirmed cut removes the named row
//! and everything after it, and clears the session's read tracking under the
//! session's read key (the session key the transcript runs under, or the
//! session id), so a repeat view whose earlier result the cut removed serves
//! full content again instead of a stub pointing at a pruned row.
//!
//! An unconfirmed cut removes nothing: the person is asked to confirm first,
//! and the stub the conversation still holds stays right.

use hermes_skills::SkillViewDedup;

/// Where a submit's history cut starts: the named row and everything after
/// it is removed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TruncateBefore {
    /// Cut before the user turn with this one-based ordinal.
    UserOrdinal(usize),
    /// Cut before the transcript row carrying this row id.
    RowId(i64),
    /// Cut before (and including) the message carrying this id.
    MessageId(String),
}

/// One direct submit's requested history cut.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TruncationRequest {
    /// The anchor the transcript is cut before.
    pub before: TruncateBefore,
    /// Whether the person confirmed the cut.
    pub confirmed: bool,
}

/// What one submit did to the transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitTruncation {
    /// No cut was named: the submit runs on the transcript as it is.
    None,
    /// A cut was named but not confirmed: nothing is removed and the person
    /// is asked to confirm the truncation first.
    NeedsConfirmation,
    /// The confirmed cut removed this many rows, and the session's read
    /// tracking was cleared under the submit's read key.
    Cut {
        /// Rows removed from the transcript.
        removed_rows: usize,
    },
}

/// One row of the transcript a submit's cut can remove.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptRow {
    /// Durable row id of the stored message.
    pub row_id: i64,
    /// One-based ordinal of the user turn the row belongs to.
    pub user_ordinal: usize,
    /// Stored message id.
    pub message_id: String,
}

/// Decide and apply one submit's history cut.
///
/// `rows` is the session's transcript, oldest first; `read_key` is the id the
/// session's tool results were recorded under (the session key the
/// transcript runs under, or the session id). A confirmed cut keeps every row
/// before the named anchor and removes the rest, then clears the session's
/// read tracking so an "unchanged" stub never points at a removed row. An
/// unconfirmed or absent cut removes nothing and clears nothing.
///
/// # Errors
///
/// The decision never errors: every refusal is carried in
/// [`SubmitTruncation`].
pub fn truncate_history_for_submit(
    rows: &mut Vec<TranscriptRow>,
    request: Option<&TruncationRequest>,
    read_key: &str,
) -> SubmitTruncation {
    let Some(request) = request else {
        return SubmitTruncation::None;
    };
    if !request.confirmed {
        return SubmitTruncation::NeedsConfirmation;
    }
    let keep = match &request.before {
        TruncateBefore::UserOrdinal(ordinal) => {
            rows.partition_point(|row| row.user_ordinal < *ordinal)
        }
        TruncateBefore::RowId(row_id) => rows.partition_point(|row| row.row_id < *row_id),
        TruncateBefore::MessageId(message_id) => rows
            .iter()
            .position(|row| row.message_id == *message_id)
            .unwrap_or(rows.len()),
    };
    let removed_rows = rows.len().saturating_sub(keep);
    rows.truncate(keep);
    // The removed turn may hold the result an "unchanged" stub points at.
    SkillViewDedup::shared().reset(Some(read_key));
    SubmitTruncation::Cut { removed_rows }
}

#[cfg(test)]
mod tests {
    use hermes_skills::view_dedup::SkillViewOutcome;

    use super::*;

    /// Rows of a four-row transcript, oldest first; row three is the user
    /// message that read the guide.
    fn transcript() -> Vec<TranscriptRow> {
        [
            (1, 1, "m-hello"),
            (2, 1, "m-hi"),
            (3, 2, "m-read-guide"),
            (4, 2, "m-read"),
        ]
        .into_iter()
        .map(|(row_id, user_ordinal, message_id)| TranscriptRow {
            row_id,
            user_ordinal,
            message_id: message_id.to_owned(),
        })
        .collect()
    }

    /// Serve one skill view under `task`; the first call records the view and
    /// the second reports whether it served the "unchanged" stub.
    fn repeat_serves_stub(task: &str) -> bool {
        let payload = serde_json::json!({
            "success": true,
            "name": "guide-skill",
            "content": "# Guide\n\nThe full reference body lives here.\n",
        });
        let outcome =
            SkillViewOutcome::document(serde_json::to_string(&payload).unwrap_or_default());
        SkillViewDedup::shared()
            .dedup_skill_view(
                Some(task),
                "guide-skill",
                None,
                Some("call-1"),
                &payload,
                &outcome,
            )
            .is_some()
    }

    #[test]
    fn a_confirmed_submit_cut_removes_rows_and_clears_read_tracking() {
        let task = "submit-cut-confirmed";
        // The turn read the guide: the first view records, the repeat serves
        // the stub.
        assert!(!repeat_serves_stub(task));
        assert!(repeat_serves_stub(task));

        let mut rows = transcript();
        let cut = truncate_history_for_submit(
            &mut rows,
            Some(&TruncationRequest {
                before: TruncateBefore::RowId(3),
                confirmed: true,
            }),
            task,
        );
        // The named row and everything after it is removed: the edited turn
        // is re-sent on the truncated head.
        assert_eq!(cut, SubmitTruncation::Cut { removed_rows: 2 });
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].row_id, 2);
        // The cut removed the turn holding the earlier read, so the next
        // view serves full content again instead of the stub.
        assert!(!repeat_serves_stub(task));
    }

    #[test]
    fn an_unconfirmed_cut_removes_nothing_and_keeps_the_stub() {
        let task = "submit-cut-refused";
        assert!(!repeat_serves_stub(task));
        assert!(repeat_serves_stub(task));

        let mut rows = transcript();
        let refused = truncate_history_for_submit(
            &mut rows,
            Some(&TruncationRequest {
                before: TruncateBefore::RowId(3),
                confirmed: false,
            }),
            task,
        );
        assert_eq!(refused, SubmitTruncation::NeedsConfirmation);
        // Nothing was removed and nothing was cleared: the stub the
        // conversation still holds is still right.
        assert_eq!(rows.len(), 4);
        assert!(repeat_serves_stub(task));
    }

    #[test]
    fn a_submit_without_a_cut_touches_nothing() {
        let task = "submit-cut-absent";
        assert!(!repeat_serves_stub(task));
        assert!(repeat_serves_stub(task));

        let mut rows = transcript();
        assert_eq!(
            truncate_history_for_submit(&mut rows, None, task),
            SubmitTruncation::None
        );
        assert_eq!(rows.len(), 4);
        assert!(repeat_serves_stub(task));
    }

    #[test]
    fn a_cut_may_name_a_user_ordinal_or_a_message_id() {
        let mut by_ordinal = transcript();
        assert_eq!(
            truncate_history_for_submit(
                &mut by_ordinal,
                Some(&TruncationRequest {
                    before: TruncateBefore::UserOrdinal(2),
                    confirmed: true,
                }),
                "submit-cut-ordinal",
            ),
            SubmitTruncation::Cut { removed_rows: 2 }
        );
        assert_eq!(by_ordinal.len(), 2);

        let mut by_message = transcript();
        assert_eq!(
            truncate_history_for_submit(
                &mut by_message,
                Some(&TruncationRequest {
                    before: TruncateBefore::MessageId("m-read-guide".to_owned()),
                    confirmed: true,
                }),
                "submit-cut-message",
            ),
            SubmitTruncation::Cut { removed_rows: 2 }
        );
        assert_eq!(by_message.len(), 2);
        assert_eq!(by_message[1].message_id, "m-hi");

        // A message id the transcript does not carry cuts nothing, and a
        // cut that removes nothing still clears the named session's
        // tracking, exactly as a confirmed edit of an already-fresh head.
        let mut unknown = transcript();
        assert_eq!(
            truncate_history_for_submit(
                &mut unknown,
                Some(&TruncationRequest {
                    before: TruncateBefore::MessageId("m-missing".to_owned()),
                    confirmed: true,
                }),
                "submit-cut-unknown",
            ),
            SubmitTruncation::Cut { removed_rows: 0 }
        );
        assert_eq!(unknown.len(), 4);
    }
}
