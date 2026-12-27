//! Recovery for sessions retired by legacy child-rotating compression.

#![forbid(unsafe_code)]

use std::time::Duration;

use hermes_core::{HermesResult, Message, SessionId};
use hermes_skills::SkillViewDedup;

use crate::engine::AIAgent;

pub(crate) const LEASED_PARENT_POLLS: usize = 20;
pub(crate) const LEASED_PARENT_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// How a turn recovered a session that legacy compression may have retired.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RotatedSessionRecovery {
    /// Session is not closed by compression.
    NotRotated,
    /// Adopted a live, non-empty continuation tip from a legacy rotated parent.
    Adopted {
        /// Compression-closed parent supplied by the caller.
        parent_session_id: SessionId,
        /// Live continuation that owns subsequent reads and writes.
        session_id: SessionId,
        /// Transcript loaded from the continuation after validating its tip.
        messages: Vec<Message>,
    },
    /// Reopened an orphaned compression parent with no continuation or live lease.
    ReopenedOrphan,
    /// Parent remains closed because its continuation is unavailable or its lease is live.
    ClosedUnavailable,
}

/// Resolve and validate a live compression continuation, carrying per-session state onto it.
///
/// The continuation tip and its stop marker are checked again after loading the transcript so a
/// concurrent rotation cannot make this adoption operate on stale ownership.
///
/// # Errors
///
/// Returns storage failures encountered while resolving or revalidating the lineage.
pub fn try_adopt_live_compression_child(
    agent: &AIAgent,
    parent_id: &SessionId,
) -> HermesResult<Option<(SessionId, Vec<Message>)>> {
    let store = agent.state_store();
    let Some(tip) = store.compression_continuation_tip(parent_id)? else {
        return Ok(None);
    };
    if tip == *parent_id
        || store.get_session(&tip)?.is_none()
        || store.session_stop(&tip)?.is_some()
    {
        return Ok(None);
    }
    let recovered = store.load_messages(&tip)?;
    if recovered.is_empty() {
        return Ok(None);
    }
    if store.compression_continuation_tip(parent_id)?.as_ref() != Some(&tip)
        || store.session_stop(&tip)?.is_some()
    {
        return Ok(None);
    }
    agent.transfer_preapproved(parent_id, &tip);
    agent.transfer_approval_audience(parent_id, &tip);
    SkillViewDedup::shared().reset(Some(tip.as_str()));
    agent.discard_compression_caches(parent_id);
    Ok(Some((tip, recovered)))
}

impl AIAgent {
    /// Recover a compression-retired session before admitting new work.
    ///
    /// # Errors
    ///
    /// Returns storage failures while inspecting lineage, leases, or stop markers.
    pub async fn recover_rotated_compression_session(
        &self,
        session_id: &SessionId,
    ) -> HermesResult<RotatedSessionRecovery> {
        self.recover_rotated_compression_session_with_polls(
            session_id,
            LEASED_PARENT_POLLS,
            LEASED_PARENT_POLL_INTERVAL,
        )
        .await
    }

    /// Recover a compression-retired session with explicit lease polling bounds.
    ///
    /// This is public for deterministic integration tests; production callers should use
    /// [`AIAgent::recover_rotated_compression_session`].
    ///
    /// # Errors
    ///
    /// Returns storage failures while inspecting lineage, leases, or stop markers.
    #[doc(hidden)]
    pub async fn recover_rotated_compression_session_with_polls(
        &self,
        session_id: &SessionId,
        max_polls: usize,
        poll_interval: Duration,
    ) -> HermesResult<RotatedSessionRecovery> {
        let store = self.state_store();
        if !store.is_session_stopped_by_compression(session_id)? {
            return Ok(RotatedSessionRecovery::NotRotated);
        }
        for attempt in 0..=max_polls {
            if let Some((tip, messages)) = try_adopt_live_compression_child(self, session_id)? {
                return Ok(RotatedSessionRecovery::Adopted {
                    parent_session_id: session_id.clone(),
                    session_id: tip,
                    messages,
                });
            }
            match store.compression_lock_holder(session_id)? {
                None => {
                    let reopened = store.reopen_orphaned_compression_session(session_id)?;
                    return Ok(if reopened {
                        RotatedSessionRecovery::ReopenedOrphan
                    } else {
                        RotatedSessionRecovery::ClosedUnavailable
                    });
                }
                Some(_) if attempt < max_polls => tokio::time::sleep(poll_interval).await,
                Some(_) => return Ok(RotatedSessionRecovery::ClosedUnavailable),
            }
        }
        Ok(RotatedSessionRecovery::ClosedUnavailable)
    }
}
