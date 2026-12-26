//! Read tracking after a rewind, through the one shared helper.
//!
//! Compaction and every rewind path clear the same process-wide skill-view
//! registry, so an "unchanged" stub never points at a turn the rewind just
//! pruned. The engine's context compression resets the registry directly when
//! it replaces prior tool results; every gateway rewind - the dashboard undo
//! route, the `rollback.restore` RPC, a messaging chat's undo - goes through
//! [`reset_read_tracking`] instead, which resolves the conversation's stored
//! ids (the physical segments whose rows a rewind can prune) and clears each.
//!
//! Clearing read tracking keeps every file view: the registry this helper
//! clears records skill-body views only, so the stale-file warning a patch
//! tool raises after an external edit survives a rewind with no flag to
//! preserve it.

use hermes_skills::SkillViewDedup;
use hermes_storage::StateStore;

/// The stored ids one conversation ran under: the session plus every ancestor
/// segment recorded through its `parent_session_id` chain.
///
/// A rotating compression moves a conversation to a new id while the rows it
/// leaves behind keep the old one, and calls dispatched before the rotation
/// stay stamped with the old id. A rewind can prune rows in any of those
/// physical segments, so a read-tracking reset must cover them all. The walk
/// follows every stored parent link, not only verified compression links, and
/// keeps a recorded parent id even when the parent row itself was pruned. A
/// store that cannot answer the lineage walk falls back to the id itself: the
/// reset then covers exactly what the store could prove.
#[must_use]
pub fn physical_segment_targets(store: &StateStore, session_id: &str) -> Vec<String> {
    match store.session_physical_lineage(session_id) {
        Ok(lineage) if !lineage.is_empty() => lineage,
        _ => vec![session_id.to_owned()],
    }
}

/// Clear one conversation's skill-view read tracking after a rewind.
///
/// The registry is the process-wide one every skill-view tool host records
/// through, so the reset reaches the very views a follow-up turn serves: a
/// repeat view whose earlier result the rewind pruned serves full content
/// again instead of a stub. Other sessions' tracking, and every file view,
/// are left untouched.
pub fn reset_read_tracking(store: &StateStore, session_id: &str) {
    for segment in physical_segment_targets(store, session_id) {
        SkillViewDedup::shared().reset(Some(segment.as_str()));
    }
}
