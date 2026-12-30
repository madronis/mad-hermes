//! Whole-chat local deletion and root receipt-lineage validation.
//!
//! A damaged local chat can be impossible to open while still being visible in
//! a client. Delete therefore has a narrow fallback: when the creation receipt
//! cannot be used, the stored row's owner may remove the whole conversation.
//! The delete is planned to completion before any row is removed. A damaged
//! receipt, a broken or ambiguous lineage, a busy segment, a foreign route, or
//! a symlinked row refuses the entire operation rather than leaving a fragment.
//!
//! Authorization is tied to the owner named by a readable receipt. A receipt
//! that still names a different principal cannot be overridden by the stored
//! row's user. Only a receipt with no principal falls back to the row user, and
//! a stored non-receipt always fails closed as unavailable storage.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Capability required to mutate a session.
pub const SESSION_CONTROL: &str = "session:control";
/// Capability allowing an operator to delete another principal's chat.
pub const SESSION_OPERATOR: &str = "session:operator";
/// Maximum number of ids one receipt lineage or recovered walk may hold.
pub const MAX_LINEAGE_DEPTH: usize = 200;
/// Prefix of the raw local creation receipt in the policy namespace.
pub const POLICY_RECEIPT_PREFIX: &str = "gateway.local_policy.v1:";
/// Prefix of a legacy local binding marker.
pub const LEGACY_BINDING_PREFIX: &str = "gateway.local_legacy.v1:";
/// Tombstone prefix kept by a retired viewer, shown here only so deletion can
/// reason about the same local-chat namespace without inventing another one.
pub const VIEWER_CLOSE_PREFIX: &str = "gateway.viewer_close.v1:";

/// Why a local chat stopped producing turns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionEnd {
    /// A `/new` reset rotated the conversation.
    SessionReset,
    /// A compaction continuation rotated the conversation.
    Compression,
}

impl SessionEnd {
    /// Stored spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SessionReset => "session_reset",
            Self::Compression => "compression",
        }
    }
}

/// Child-side lineage marker.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LineageKind {
    /// No explicit marker; the parent's stop reason decides.
    #[default]
    Other,
    /// A `/new` reset child.
    Reset,
    /// A compression continuation.
    Compression,
    /// A fork or branch and never a continuation.
    Branch,
}

/// One stored session row participating in a local chat.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalChatRow {
    /// Session id.
    pub session_id: String,
    /// Local creation id, copied by every real segment and excluded from forks.
    pub chat_id: Option<String>,
    /// Stored parent link.
    pub parent_session_id: Option<String>,
    /// Local route (`agent:<profile>:local:...`).
    pub session_key: Option<String>,
    /// Stored owner.
    pub user_id: Option<String>,
    /// Why this segment ended, when it did.
    pub end_reason: Option<SessionEnd>,
    /// The `_reset_from` marker carried by a `/new` child.
    pub reset_from: Option<String>,
    /// Durable child-side lineage marker.
    pub lineage_kind: LineageKind,
    /// Whether this row was reached through a symlink and must not be deleted.
    pub symlink: bool,
}

impl LocalChatRow {
    /// Construct a root row that carries itself as its chat id.
    #[must_use]
    pub fn local_root(
        session_id: impl Into<String>,
        route: impl Into<String>,
        user_id: impl Into<String>,
    ) -> Self {
        let session_id = session_id.into();
        Self {
            chat_id: Some(session_id.clone()),
            session_id,
            parent_session_id: None,
            session_key: Some(route.into()),
            user_id: Some(user_id.into()),
            end_reason: None,
            reset_from: None,
            lineage_kind: LineageKind::Other,
            symlink: false,
        }
    }

    /// Construct a segment belonging to `root`.
    #[must_use]
    pub fn segment(
        session_id: impl Into<String>,
        root: impl Into<String>,
        route: impl Into<String>,
        user_id: impl Into<String>,
    ) -> Self {
        Self {
            session_id: session_id.into(),
            chat_id: Some(root.into()),
            parent_session_id: None,
            session_key: Some(route.into()),
            user_id: Some(user_id.into()),
            end_reason: None,
            reset_from: None,
            lineage_kind: LineageKind::Other,
            symlink: false,
        }
    }

    /// Set the parent link.
    #[must_use]
    pub fn with_parent(mut self, parent: impl Into<String>) -> Self {
        self.parent_session_id = Some(parent.into());
        self
    }

    /// Set the stop reason.
    #[must_use]
    pub fn with_end_reason(mut self, reason: SessionEnd) -> Self {
        self.end_reason = Some(reason);
        self
    }

    /// Set the `_reset_from` marker.
    #[must_use]
    pub fn with_reset_from(mut self, parent: impl Into<String>) -> Self {
        self.reset_from = Some(parent.into());
        self
    }

    /// Set the child-side lineage marker.
    #[must_use]
    pub fn with_lineage_kind(mut self, kind: LineageKind) -> Self {
        self.lineage_kind = kind;
        self
    }

    /// Mark the row as reached through a symlink.
    #[must_use]
    pub fn as_symlink(mut self) -> Self {
        self.symlink = true;
        self
    }
}

/// A creation receipt as stored by local session admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalReceipt {
    /// Principal the receipt names.
    pub principal_id: Option<String>,
    /// Local route the receipt names.
    pub route: Option<String>,
    /// Verified lineage, root first.
    pub lineage: Vec<String>,
    /// Frozen policy payload, ignored by deletion but preserved in storage.
    pub policy: Option<String>,
}

impl LocalReceipt {
    /// Construct a receipt.
    #[must_use]
    pub fn new(principal_id: Option<String>, route: Option<String>, lineage: Vec<String>) -> Self {
        Self {
            principal_id,
            route,
            lineage,
            policy: None,
        }
    }

    /// Store an opaque frozen policy payload.
    #[must_use]
    pub fn with_policy(mut self, policy: impl Into<String>) -> Self {
        self.policy = Some(policy.into());
        self
    }

    /// Render the receipt as the JSON object stored under the policy key.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut object = serde_json::Map::new();
        if let Some(principal_id) = &self.principal_id {
            object.insert(
                "principal_id".to_owned(),
                serde_json::Value::String(principal_id.clone()),
            );
        }
        if let Some(route) = &self.route {
            object.insert("route".to_owned(), serde_json::Value::String(route.clone()));
        }
        object.insert(
            "lineage".to_owned(),
            serde_json::Value::Array(
                self.lineage
                    .iter()
                    .cloned()
                    .map(serde_json::Value::String)
                    .collect(),
            ),
        );
        if let Some(policy) = &self.policy {
            object.insert(
                "policy".to_owned(),
                serde_json::Value::String(policy.clone()),
            );
        }
        serde_json::Value::Object(object).to_string()
    }
}

/// The principal and route a receipt still names, even when the rest of it no
/// longer opens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeleteOwner {
    /// Creation id the delete answers for.
    pub owner: String,
    /// Principal named by a readable receipt object, when present.
    pub principal_id: Option<String>,
    /// Route named by a readable receipt object, when present.
    pub route: Option<String>,
}

/// An actor requesting deletion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeleteActor {
    /// Authenticated subject.
    pub subject: String,
    /// Explicit capabilities.
    pub capabilities: BTreeSet<String>,
}

impl DeleteActor {
    /// Construct an actor with no capabilities.
    #[must_use]
    pub fn new(subject: impl Into<String>) -> Self {
        Self {
            subject: subject.into(),
            capabilities: BTreeSet::new(),
        }
    }

    /// Add one capability.
    #[must_use]
    pub fn with_capability(mut self, capability: impl Into<String>) -> Self {
        self.capabilities.insert(capability.into());
        self
    }

    /// Whether the actor may operate across owners.
    #[must_use]
    pub fn is_operator(&self) -> bool {
        self.capabilities.contains(SESSION_OPERATOR)
    }

    /// Whether the actor may mutate sessions.
    #[must_use]
    pub fn can_control(&self) -> bool {
        self.capabilities.contains(SESSION_CONTROL)
    }
}

/// A bounded, fail-closed deletion refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeleteRefusal {
    /// No row carries the requested session id.
    NotFound,
    /// The actor is not authorized for the receipt's owner.
    PermissionDenied(&'static str),
    /// The receipt, lineage, route, or storage evidence cannot be trusted.
    StorageUnavailable(&'static str),
    /// At least one target has a running worker.
    SessionBusy,
}

impl DeleteRefusal {
    /// Stable public reason.
    #[must_use]
    pub const fn reason(self) -> &'static str {
        match self {
            Self::NotFound => "not_found",
            Self::PermissionDenied(_) => "permission_denied",
            Self::StorageUnavailable(_) => "storage_unavailable",
            Self::SessionBusy => "session_busy",
        }
    }

    /// Static detail suitable for logs without ids or user content.
    #[must_use]
    pub const fn detail(self) -> &'static str {
        match self {
            Self::NotFound => "session not found",
            Self::PermissionDenied(detail) | Self::StorageUnavailable(detail) => detail,
            Self::SessionBusy => "a target session has a running worker",
        }
    }
}

impl fmt::Display for DeleteRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.reason())
    }
}

impl std::error::Error for DeleteRefusal {}

/// Replay refusal reasons that prove the canonical owner no longer has the
/// session: its runtime is gone (`not_found`), or the local receipt it restores
/// from is absent (`receipt_missing`, a purged session). A cursor retired for
/// one of these is never re-asked.
pub const REPLAY_GONE_REASONS: &[&str] = &["not_found", "receipt_missing"];

/// Whether a replay refusal reason proves the session is gone for good.
///
/// Terminal, unlike the retryable `storage_unavailable`: a transient storage
/// failure keeps the cursor, so the next reconnect re-asks.
#[must_use]
pub fn is_replay_session_gone(reason: &str) -> bool {
    REPLAY_GONE_REASONS.contains(&reason)
}

/// Result of one atomic local-chat delete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeleteOutcome {
    /// Deleted ids, requested id first, then the rest in stable order.
    pub deleted_ids: Vec<String>,
}

#[derive(Debug)]
struct ReceiptDocument {
    principal_id: Option<String>,
    route: Option<String>,
    lineage: Option<Vec<String>>,
}

/// In-memory local chat store used by the deletion planner and its tests.
#[derive(Debug, Clone)]
pub struct LocalChatStore {
    profile: String,
    allow_legacy_main_route: bool,
    sessions: BTreeMap<String, LocalChatRow>,
    receipts: BTreeMap<String, String>,
    legacy_bindings: BTreeSet<String>,
    routes: BTreeMap<String, String>,
    busy: BTreeSet<String>,
}

impl LocalChatStore {
    /// Construct an empty store for `profile`.
    ///
    /// A blank profile falls back to `main`, matching the default session-key
    /// namespace. Legacy `agent:main:local:` routes are accepted for a served
    /// secondary profile unless [`LocalChatStore::set_legacy_main_route`]
    /// disables them.
    #[must_use]
    pub fn new(profile: impl Into<String>) -> Self {
        let profile = profile.into();
        let profile = if profile.trim().is_empty() {
            "main".to_owned()
        } else {
            profile
        };
        Self {
            profile,
            allow_legacy_main_route: true,
            sessions: BTreeMap::new(),
            receipts: BTreeMap::new(),
            legacy_bindings: BTreeSet::new(),
            routes: BTreeMap::new(),
            busy: BTreeSet::new(),
        }
    }

    /// Enable or disable the unpromoted legacy main route for this profile.
    pub fn set_legacy_main_route(&mut self, allowed: bool) {
        self.allow_legacy_main_route = allowed;
    }

    /// Profile namespace this store enforces.
    #[must_use]
    pub fn profile(&self) -> &str {
        &self.profile
    }

    /// Insert or replace one session row.
    pub fn insert_session(&mut self, row: LocalChatRow) -> Option<LocalChatRow> {
        if let Some(route) = row.session_key.clone() {
            self.routes.insert(row.session_id.clone(), route);
        }
        self.sessions.insert(row.session_id.clone(), row)
    }

    /// Remove one session row without any lineage work.
    pub fn remove_session(&mut self, session_id: &str) -> Option<LocalChatRow> {
        self.routes.remove(session_id);
        self.receipts.remove(session_id);
        self.legacy_bindings.remove(session_id);
        self.busy.remove(session_id);
        self.sessions.remove(session_id)
    }

    /// Store a structured creation receipt.
    pub fn put_receipt(&mut self, owner: &str, receipt: &LocalReceipt) {
        self.receipts.insert(owner.to_owned(), receipt.to_json());
    }

    /// Store a raw receipt or any damaged payload for fail-closed tests.
    pub fn put_receipt_raw(&mut self, owner: &str, raw: impl Into<String>) {
        self.receipts.insert(owner.to_owned(), raw.into());
    }

    /// Remove a creation receipt.
    pub fn remove_receipt(&mut self, owner: &str) -> Option<String> {
        self.receipts.remove(owner)
    }

    /// Read a stored raw receipt.
    #[must_use]
    pub fn receipt_raw(&self, owner: &str) -> Option<&str> {
        self.receipts.get(owner).map(String::as_str)
    }

    /// Add the legacy binding marker a pre-receipt adoption wrote.
    pub fn put_legacy_binding(&mut self, owner: impl Into<String>) {
        self.legacy_bindings.insert(owner.into());
    }

    /// Whether a legacy binding remains for `owner`.
    #[must_use]
    pub fn has_legacy_binding(&self, owner: &str) -> bool {
        self.legacy_bindings.contains(owner)
    }

    /// Record a running worker on one segment.
    pub fn mark_busy(&mut self, session_id: impl Into<String>) {
        self.busy.insert(session_id.into());
    }

    /// Clear a running worker.
    pub fn clear_busy(&mut self, session_id: &str) {
        self.busy.remove(session_id);
    }

    /// Set the route associated with one live session id.
    pub fn set_route(&mut self, session_id: impl Into<String>, route: impl Into<String>) {
        self.routes.insert(session_id.into(), route.into());
    }

    /// Read the route associated with one session id.
    #[must_use]
    pub fn route_for(&self, session_id: &str) -> Option<&str> {
        self.routes.get(session_id).map(String::as_str)
    }

    /// Read one session row.
    #[must_use]
    pub fn session(&self, session_id: &str) -> Option<&LocalChatRow> {
        self.sessions.get(session_id)
    }

    /// Number of stored rows.
    #[must_use]
    pub fn session_count(&self) -> usize {
        self.sessions.len()
    }

    /// The creation id a metadata operation answers for.
    ///
    /// This is the same owner walk other local callers use: a readable receipt
    /// lineage that names the segment maps it to its root.
    #[must_use]
    pub fn local_lineage_owner(&self, session_id: &str) -> String {
        let Some(row) = self.sessions.get(session_id) else {
            return session_id.to_owned();
        };
        let Some(root) = row.chat_id.as_deref() else {
            return session_id.to_owned();
        };
        if root == session_id {
            return session_id.to_owned();
        }
        let Some(root_row) = self.sessions.get(root) else {
            return session_id.to_owned();
        };
        if root_row.chat_id.as_deref() != Some(root) {
            return session_id.to_owned();
        }
        let Some(raw) = self.receipts.get(root) else {
            return session_id.to_owned();
        };
        let Ok(document) = parse_receipt_document(raw) else {
            return session_id.to_owned();
        };
        if document
            .lineage
            .as_ref()
            .is_some_and(|lineage| lineage.iter().any(|id| id == session_id))
        {
            root.to_owned()
        } else {
            session_id.to_owned()
        }
    }

    /// The creation id a delete of `session_id` answers for.
    ///
    /// A segment whose local root receipt cannot vouch for it still resolves to
    /// that root, so delete can take the whole chat or refuse. If the root's
    /// receipt is missing, the rows' verified lineage must hold the segment. A
    /// readable but invalid receipt or a row lineage that cannot be recovered
    /// resolves to the root too, which makes the delete refuse instead of
    /// removing one segment.
    #[must_use]
    pub fn delete_lineage_owner(&self, session_id: &str) -> String {
        let owner = self.local_lineage_owner(session_id);
        let Some(row) = self.sessions.get(session_id) else {
            return owner;
        };
        let Some(root) = row.chat_id.as_deref() else {
            return owner;
        };
        if owner != session_id || root == session_id {
            return owner;
        }
        let Some(root_row) = self.sessions.get(root) else {
            return session_id.to_owned();
        };
        if root_row.chat_id.as_deref() != Some(root) {
            return session_id.to_owned();
        }
        let Some(raw) = self.receipts.get(root) else {
            return match self.recovered_local_lineage(root) {
                Ok(Some(lineage)) if lineage.iter().any(|id| id == session_id) => root.to_owned(),
                Ok(_) => session_id.to_owned(),
                Err(_) => root.to_owned(),
            };
        };
        match self.validate_root_receipt_lineage(root, raw) {
            Ok(_) => session_id.to_owned(),
            Err(_) => root.to_owned(),
        }
    }

    /// The principal and route a raw receipt still names.
    ///
    /// This is deliberately lenient about every other field: a readable object
    /// can still say who owns the delete even when its policy or lineage no
    /// longer validates.
    #[must_use]
    pub fn delete_owner(&self, session_id: &str) -> DeleteOwner {
        let owner = self.delete_lineage_owner(session_id);
        let (principal_id, route) = self
            .receipts
            .get(&owner)
            .map_or((None, None), |raw| receipt_named_identity(raw));
        DeleteOwner {
            owner,
            principal_id,
            route,
        }
    }

    /// Validate a root receipt's lineage and return the verified segment ids.
    ///
    /// The raw value must decode to a JSON object with a nonempty string-list
    /// `lineage`. The root must be first, no id may repeat, every segment must
    /// exist and carry the root's chat id, route, and user, and every parent
    /// link must follow the preceding entry. Every step after the root must
    /// also be a continuation: the earlier segment must have ended with a
    /// reset or a compression and the later one must carry the matching
    /// marker, so a branch child is never accepted. Any miss is
    /// [`DeleteRefusal::StorageUnavailable`].
    pub fn validate_root_receipt_lineage(
        &self,
        root: &str,
        raw: &str,
    ) -> Result<Vec<String>, DeleteRefusal> {
        let document = parse_receipt_document(raw)?;
        let lineage = document
            .lineage
            .ok_or(storage("local receipt has no lineage"))?;
        if let Some(route) = document.route.as_deref()
            && !self.route_is_permitted(route)
        {
            return Err(storage("local receipt route is outside this profile"));
        }
        let root_row = self
            .sessions
            .get(root)
            .ok_or(storage("local chat root is missing"))?;
        if let Some(principal_id) = document.principal_id.as_deref()
            && let Some(user_id) = root_row.user_id.as_deref()
            && principal_id != user_id
        {
            return Err(storage("local receipt principal does not own the root"));
        }
        self.validate_lineage_rows(root, &lineage)
    }

    /// Rebuild a local chat's segments from rows when its receipt is gone.
    ///
    /// The root must carry itself as `chat_id` and use a local route. Each
    /// `/new` child must name its parent in `_reset_from`; each compression
    /// step must be a non-fork continuation without a reset marker. Every
    /// step carries the root's chat id, route, and user. A branch child is a
    /// fork and is skipped, but any other child claiming the walk's tip that
    /// cannot continue it fails closed, as do ambiguity, cycles, symlinks,
    /// and over-depth chains.
    pub fn recovered_local_lineage(
        &self,
        root: &str,
    ) -> Result<Option<Vec<String>>, DeleteRefusal> {
        let Some(root_row) = self.sessions.get(root) else {
            return Ok(None);
        };
        if root_row.chat_id.as_deref() != Some(root) {
            return Ok(None);
        }
        let Some(route) = root_row.session_key.as_deref() else {
            return Ok(None);
        };
        if !self.route_is_permitted(route) {
            return Err(storage("local chat root route is outside this profile"));
        }
        if root_row.symlink {
            return Err(storage("local chat root is a symlink"));
        }
        let mut lineage = vec![root.to_owned()];
        let mut seen = BTreeSet::new();
        seen.insert(root.to_owned());
        for _ in 0..MAX_LINEAGE_DEPTH {
            let tip = lineage.last().ok_or(storage("local lineage is empty"))?;
            let Some(tip_row) = self.sessions.get(tip) else {
                return Err(storage("local lineage step is missing"));
            };
            if tip_row.symlink {
                return Err(storage("local lineage step is a symlink"));
            }
            let children: Vec<&LocalChatRow> = self
                .sessions
                .values()
                .filter(|row| {
                    row.parent_session_id.as_deref() == Some(tip.as_str())
                        && Self::same_owner_identity(root_row, row)
                })
                .collect();
            let mut candidates = Vec::new();
            for child in children {
                if child.lineage_kind == LineageKind::Branch {
                    // A fork is preserved by the delete and never a step.
                    continue;
                }
                if !is_continuation_step(tip_row, child) {
                    return Err(storage("local lineage child is not a continuation"));
                }
                candidates.push(child);
            }
            if candidates.iter().any(|row| row.symlink) {
                return Err(storage("local lineage child is a symlink"));
            }
            if candidates.len() > 1 {
                return Err(storage("local lineage step is ambiguous"));
            }
            let Some(step) = candidates.first() else {
                return Ok(Some(lineage));
            };
            if !seen.insert(step.session_id.clone()) {
                return Err(storage("local lineage contains a cycle"));
            }
            lineage.push(step.session_id.clone());
            if lineage.len() > MAX_LINEAGE_DEPTH {
                return Err(storage("local lineage exceeds its depth bound"));
            }
        }
        Err(storage("local lineage exceeds its depth bound"))
    }

    /// Delete one local chat as a unit.
    ///
    /// Planning validates every input and every target before the first
    /// mutation. On any refusal the store is unchanged. On success the target
    /// and every verified segment are removed together, the route and legacy
    /// binding are retired, surviving forks are detached, and the requested id
    /// is first in [`DeleteOutcome::deleted_ids`].
    pub fn delete(
        &mut self,
        actor: &DeleteActor,
        session_id: &str,
    ) -> Result<DeleteOutcome, DeleteRefusal> {
        if !actor.can_control() {
            return Err(permission("deleting a chat requires session control"));
        }
        let target = self
            .sessions
            .get(session_id)
            .cloned()
            .ok_or(DeleteRefusal::NotFound)?;
        if target.symlink {
            return Err(storage("target row is a symlink"));
        }
        let owner = self.delete_lineage_owner(session_id);
        let owner_row = self
            .sessions
            .get(&owner)
            .cloned()
            .ok_or(storage("local chat owner row is missing"))?;
        if owner_row.symlink {
            return Err(storage("local chat owner row is a symlink"));
        }
        if owner == session_id
            && target.lineage_kind != LineageKind::Branch
            && let Some(root) = target.chat_id.as_deref()
            && root != session_id
        {
            return Err(storage("local chat segment owner could not be verified"));
        }
        let raw = self.receipts.get(&owner).cloned();
        let (principal_id, route) = raw.as_deref().map_or((None, None), receipt_named_identity);
        if let Some(route) = route.as_deref()
            && !self.route_is_permitted(route)
        {
            return Err(storage("local receipt route is outside this profile"));
        }
        if !actor.is_operator() {
            let receipt_owner = principal_id
                .as_deref()
                .or(owner_row.user_id.as_deref())
                .ok_or(permission("local chat has no deletable owner"))?;
            if receipt_owner != actor.subject {
                return Err(permission("only the receipt owner may delete this chat"));
            }
        }

        let mut targets = BTreeSet::new();
        targets.insert(target.session_id.clone());
        targets.insert(owner.clone());
        if let Some(raw) = raw.as_deref() {
            let lineage = self.validate_root_receipt_lineage(&owner, raw)?;
            targets.extend(lineage);
        } else if let Some(recovered) = self.recovered_local_lineage(&owner)? {
            targets.extend(recovered);
        }

        let earlier = self.earlier_compression_segments(&owner)?;
        for ancestor in &earlier {
            let Some(row) = self.sessions.get(ancestor) else {
                return Err(storage("earlier local chat segment is missing"));
            };
            if Self::ancestor_is_owned(&owner_row, row) {
                targets.insert(ancestor.clone());
            }
        }
        if earlier.iter().any(|segment| !targets.contains(segment)) {
            return Err(permission(
                "an earlier segment of this chat is not provably yours",
            ));
        }

        self.collect_compression_continuations(&owner_row, &mut targets)?;
        for id in &targets {
            let Some(row) = self.sessions.get(id) else {
                return Err(storage("local delete target is missing"));
            };
            if row.symlink {
                return Err(storage("local delete target is a symlink"));
            }
        }
        if self.busy.iter().any(|id| targets.contains(id)) {
            return Err(DeleteRefusal::SessionBusy);
        }
        let deleted_ids = self.commit_delete(&targets, session_id);
        Ok(DeleteOutcome { deleted_ids })
    }

    fn validate_lineage_rows(
        &self,
        root: &str,
        lineage: &[String],
    ) -> Result<Vec<String>, DeleteRefusal> {
        if lineage.is_empty() {
            return Err(storage("local receipt lineage is empty"));
        }
        if lineage.len() > MAX_LINEAGE_DEPTH {
            return Err(storage("local receipt lineage exceeds its depth bound"));
        }
        if lineage.first().map(String::as_str) != Some(root) {
            return Err(storage("local receipt lineage does not start at its root"));
        }
        let root_row = self
            .sessions
            .get(root)
            .ok_or(storage("local chat root is missing"))?;
        if root_row.chat_id.as_deref() != Some(root) || root_row.symlink {
            return Err(storage("local chat root is not a physical local root"));
        }
        let Some(root_route) = root_row.session_key.as_deref() else {
            return Err(storage("local chat root has no route"));
        };
        if !self.route_is_permitted(root_route) {
            return Err(storage("local chat root route is outside this profile"));
        }
        let mut seen = BTreeSet::new();
        for (index, segment) in lineage.iter().enumerate() {
            if segment.is_empty() || !seen.insert(segment.clone()) {
                return Err(storage("local receipt lineage contains a cycle"));
            }
            let row = self
                .sessions
                .get(segment)
                .ok_or(storage("local receipt lineage names a missing segment"))?;
            if row.symlink {
                return Err(storage("local receipt lineage contains a symlink"));
            }
            if row.chat_id.as_deref() != Some(root) {
                return Err(storage("local receipt lineage crosses chat identities"));
            }
            if row.session_key.as_deref() != Some(root_route) {
                return Err(storage("local receipt lineage crosses routes"));
            }
            if row.user_id != root_row.user_id {
                return Err(storage("local receipt lineage crosses owners"));
            }
            if index > 0 {
                let parent = &lineage[index - 1];
                if row.parent_session_id.as_deref() != Some(parent.as_str()) {
                    return Err(storage("local receipt lineage is not a parent chain"));
                }
                let Some(parent_row) = self.sessions.get(parent) else {
                    return Err(storage("local receipt lineage names a missing segment"));
                };
                if !is_continuation_step(parent_row, row) {
                    return Err(storage("local receipt lineage is not a continuation chain"));
                }
            }
        }
        Ok(lineage.to_vec())
    }

    fn earlier_compression_segments(&self, owner: &str) -> Result<Vec<String>, DeleteRefusal> {
        let mut found = Vec::new();
        let mut seen = BTreeSet::new();
        seen.insert(owner.to_owned());
        let mut current = owner.to_owned();
        for _ in 0..MAX_LINEAGE_DEPTH {
            let row = self
                .sessions
                .get(&current)
                .ok_or(storage("local chat ancestor is missing"))?;
            let Some(parent) = row.parent_session_id.clone() else {
                return Ok(found);
            };
            if !seen.insert(parent.clone()) {
                return Err(storage("local chat ancestor chain contains a cycle"));
            }
            if !self.is_compression_edge(&parent, &current) {
                return Ok(found);
            }
            found.push(parent.clone());
            current = parent;
        }
        Err(storage("local chat ancestor chain exceeds its depth bound"))
    }

    fn ancestor_is_owned(owner: &LocalChatRow, ancestor: &LocalChatRow) -> bool {
        if ancestor.symlink || ancestor.user_id != owner.user_id {
            return false;
        }
        if let (Some(owner_route), Some(ancestor_route)) = (
            owner.session_key.as_deref(),
            ancestor.session_key.as_deref(),
        ) && owner_route != ancestor_route
        {
            return false;
        }
        if let (Some(owner_chat), Some(ancestor_chat)) =
            (owner.chat_id.as_deref(), ancestor.chat_id.as_deref())
            && owner_chat != ancestor_chat
        {
            return false;
        }
        true
    }

    fn collect_compression_continuations(
        &self,
        owner: &LocalChatRow,
        targets: &mut BTreeSet<String>,
    ) -> Result<(), DeleteRefusal> {
        let mut frontier: Vec<String> = targets.iter().cloned().collect();
        while let Some(parent) = frontier.pop() {
            let Some(parent_row) = self.sessions.get(&parent) else {
                continue;
            };
            let compression_parent = parent_row.end_reason == Some(SessionEnd::Compression);
            let mut children = Vec::new();
            for row in self.sessions.values() {
                if row.parent_session_id.as_deref() != Some(parent.as_str())
                    || !Self::same_owner_identity(owner, row)
                {
                    continue;
                }
                if compression_parent
                    && !matches!(row.lineage_kind, LineageKind::Branch)
                    && (row.lineage_kind == LineageKind::Reset || row.reset_from.is_some())
                {
                    return Err(storage(
                        "local compression child carries a contradictory reset marker",
                    ));
                }
                if self.is_compression_edge(&parent, &row.session_id) {
                    children.push(row.session_id.clone());
                }
            }
            for child in children {
                if targets.insert(child.clone()) {
                    frontier.push(child);
                    if targets.len() > MAX_LINEAGE_DEPTH {
                        return Err(storage("local delete footprint exceeds its depth bound"));
                    }
                }
            }
        }
        Ok(())
    }

    fn same_owner_identity(root: &LocalChatRow, row: &LocalChatRow) -> bool {
        row.chat_id == root.chat_id
            && row.session_key == root.session_key
            && row.user_id == root.user_id
    }

    fn is_compression_edge(&self, parent: &str, child: &str) -> bool {
        let Some(parent_row) = self.sessions.get(parent) else {
            return false;
        };
        if parent_row.end_reason != Some(SessionEnd::Compression) {
            return false;
        }
        let Some(child_row) = self.sessions.get(child) else {
            return false;
        };
        child_row.parent_session_id.as_deref() == Some(parent)
            && child_row.reset_from.is_none()
            && !matches!(
                child_row.lineage_kind,
                LineageKind::Branch | LineageKind::Reset
            )
    }

    fn route_is_permitted(&self, route: &str) -> bool {
        if !route.starts_with("agent:") || !route.contains(":local:") {
            return false;
        }
        let profile_prefix = format!("agent:{}:local:", self.profile);
        route.starts_with(&profile_prefix)
            || (self.profile != "main"
                && self.allow_legacy_main_route
                && route.starts_with("agent:main:local:"))
    }

    fn commit_delete(&mut self, targets: &BTreeSet<String>, requested: &str) -> Vec<String> {
        let mut ordered = Vec::with_capacity(targets.len());
        if targets.contains(requested) {
            ordered.push(requested.to_owned());
        }
        ordered.extend(
            targets
                .iter()
                .filter(|id| id.as_str() != requested)
                .cloned(),
        );
        for id in &ordered {
            self.sessions.remove(id);
            self.receipts.remove(id);
            self.routes.remove(id);
            self.legacy_bindings.remove(id);
        }
        for row in self.sessions.values_mut() {
            if row
                .parent_session_id
                .as_ref()
                .is_some_and(|parent| targets.contains(parent))
            {
                row.parent_session_id = None;
            }
        }
        self.busy.retain(|id| !targets.contains(id));
        ordered
    }
}

fn parse_receipt_document(raw: &str) -> Result<ReceiptDocument, DeleteRefusal> {
    let value: serde_json::Value =
        serde_json::from_str(raw).map_err(|_| storage("local receipt is not JSON"))?;
    let object = value
        .as_object()
        .ok_or(storage("local receipt is not an object"))?;
    let principal_id = match object.get("principal_id") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(value)) => Some(value.clone()),
        Some(_) => return Err(storage("local receipt principal is not a string")),
    };
    let route = match object.get("route") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(value)) => Some(value.clone()),
        Some(_) => return Err(storage("local receipt route is not a string")),
    };
    let lineage = match object.get("lineage") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Array(values)) => {
            let mut lineage = Vec::with_capacity(values.len());
            for value in values {
                let Some(value) = value.as_str() else {
                    return Err(storage("local receipt lineage entry is not a string"));
                };
                if value.is_empty() {
                    return Err(storage("local receipt lineage entry is empty"));
                }
                lineage.push(value.to_owned());
            }
            Some(lineage)
        }
        Some(_) => return Err(storage("local receipt lineage is not a list")),
    };
    Ok(ReceiptDocument {
        principal_id,
        route,
        lineage,
    })
}

fn receipt_named_identity(raw: &str) -> (Option<String>, Option<String>) {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(raw) else {
        return (None, None);
    };
    let Some(object) = value.as_object() else {
        return (None, None);
    };
    let principal_id = object
        .get("principal_id")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);
    let route = object
        .get("route")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);
    (principal_id, route)
}

fn permission(detail: &'static str) -> DeleteRefusal {
    DeleteRefusal::PermissionDenied(detail)
}

fn storage(detail: &'static str) -> DeleteRefusal {
    DeleteRefusal::StorageUnavailable(detail)
}

/// Whether `child` is a continuation of `parent` in one conversation.
///
/// A segment can only be continued once it ended, so a parent without a stop
/// reason continues nothing. After a `/new` reset the child must name its
/// parent in `reset_from`; after a compression it must neither be marked as a
/// reset nor carry a `reset_from` marker. A branch is never a continuation,
/// and a child's marker may not name a different kind of step than the one
/// its parent ended with.
fn is_continuation_step(parent: &LocalChatRow, child: &LocalChatRow) -> bool {
    if child.lineage_kind == LineageKind::Branch {
        return false;
    }
    match parent.end_reason {
        Some(SessionEnd::SessionReset) => {
            child.reset_from.as_deref() == Some(parent.session_id.as_str())
                && child.lineage_kind != LineageKind::Compression
        }
        Some(SessionEnd::Compression) => {
            child.lineage_kind != LineageKind::Reset && child.reset_from.is_none()
        }
        None => false,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    const ROUTE: &str = "agent:main:local:dm:one";
    const ROOT: &str = "root-1";
    const SEG2: &str = "seg-2";
    const SEG3: &str = "seg-3";
    const FORK: &str = "fork-1";

    fn owner_actor() -> DeleteActor {
        DeleteActor::new("owner").with_capability(SESSION_CONTROL)
    }

    fn operator() -> DeleteActor {
        DeleteActor::new("operator")
            .with_capability(SESSION_CONTROL)
            .with_capability(SESSION_OPERATOR)
    }

    fn valid_receipt() -> LocalReceipt {
        LocalReceipt::new(
            Some("owner".to_owned()),
            Some(ROUTE.to_owned()),
            vec![ROOT.to_owned(), SEG2.to_owned(), SEG3.to_owned()],
        )
        .with_policy("frozen-policy")
    }

    fn reset_chat(with_receipt: bool) -> LocalChatStore {
        let mut store = LocalChatStore::new("main");
        store.insert_session(
            LocalChatRow::local_root(ROOT, ROUTE, "owner")
                .with_end_reason(SessionEnd::SessionReset),
        );
        store.insert_session(
            LocalChatRow::segment(SEG2, ROOT, ROUTE, "owner")
                .with_parent(ROOT)
                .with_reset_from(ROOT)
                .with_lineage_kind(LineageKind::Reset)
                .with_end_reason(SessionEnd::Compression),
        );
        store.insert_session(
            LocalChatRow::segment(SEG3, ROOT, ROUTE, "owner")
                .with_parent(SEG2)
                .with_lineage_kind(LineageKind::Compression),
        );
        store.insert_session(
            LocalChatRow::segment(FORK, ROOT, ROUTE, "owner")
                .with_parent(ROOT)
                .with_lineage_kind(LineageKind::Branch),
        );
        if with_receipt {
            store.put_receipt(ROOT, &valid_receipt());
        }
        store
    }

    fn assert_all_present(store: &LocalChatStore, ids: &[&str]) {
        for id in ids {
            assert!(store.session(id).is_some(), "{id} should remain");
        }
    }

    fn compression_chat(child_kind: LineageKind) -> LocalChatStore {
        let mut store = LocalChatStore::new("main");
        store.insert_session(
            LocalChatRow::local_root(ROOT, ROUTE, "owner").with_end_reason(SessionEnd::Compression),
        );
        store.insert_session(
            LocalChatRow::segment(SEG2, ROOT, ROUTE, "owner")
                .with_parent(ROOT)
                .with_reset_from(ROOT)
                .with_lineage_kind(child_kind),
        );
        store
    }

    #[test]
    fn deleting_a_reset_chat_without_its_receipt_takes_every_segment() {
        for named in [ROOT, SEG3] {
            let mut store = reset_chat(false);
            store.put_legacy_binding(ROOT);
            let result = store.delete(&owner_actor(), named).expect("whole delete");
            assert_eq!(result.deleted_ids.first().map(String::as_str), Some(named));
            assert_eq!(
                result.deleted_ids.iter().cloned().collect::<BTreeSet<_>>(),
                [ROOT, SEG2, SEG3].into_iter().map(str::to_owned).collect()
            );
            assert_eq!(store.session_count(), 1, "the fork is not part of the chat");
            assert!(store.session(FORK).is_some());
            assert!(
                store
                    .session(FORK)
                    .expect("fork")
                    .parent_session_id
                    .is_none()
            );
            assert!(store.route_for(ROOT).is_none());
            assert!(!store.has_legacy_binding(ROOT));
        }
    }

    #[test]
    fn a_busy_segment_refuses_the_whole_delete_before_mutating() {
        let mut store = reset_chat(false);
        store.mark_busy(SEG2);
        assert_eq!(
            store.delete(&owner_actor(), ROOT),
            Err(DeleteRefusal::SessionBusy)
        );
        assert_all_present(&store, &[ROOT, SEG2, SEG3, FORK]);
        store.clear_busy(SEG2);
        assert!(store.delete(&owner_actor(), ROOT).is_ok());
        assert_all_present(&store, &[FORK]);
    }

    #[test]
    fn a_segment_of_a_chat_with_a_corrupted_receipt_refuses_whole() {
        for bad in [
            "{",
            "{}",
            "[]",
            r#"{"principal_id":"owner","route":"agent:main:local:dm:one"}"#,
        ] {
            let mut store = reset_chat(true);
            store.put_receipt_raw(ROOT, bad);
            assert_eq!(store.delete_lineage_owner(SEG2), ROOT);
            let refusal = store.delete(&owner_actor(), SEG2).expect_err("refuse");
            assert_eq!(refusal.reason(), "storage_unavailable");
            assert_all_present(&store, &[ROOT, SEG2, SEG3, FORK]);
        }
    }

    #[test]
    fn a_non_receipt_fails_closed_without_panicking() {
        for bad in ["{}", "[]"] {
            let mut store = reset_chat(true);
            store.put_receipt_raw(ROOT, bad);
            let refusal = store.delete(&owner_actor(), ROOT).expect_err("refuse");
            assert_eq!(refusal.reason(), "storage_unavailable");
            assert_all_present(&store, &[ROOT, SEG2, SEG3, FORK]);
        }
    }

    #[test]
    fn receipt_named_owner_decides_who_deletes_it() {
        let mut store = reset_chat(true);
        let mut receipt = valid_receipt();
        receipt.principal_id = Some("another-principal".to_owned());
        store.put_receipt(ROOT, &receipt);
        assert_eq!(
            store.delete(&owner_actor(), ROOT),
            Err(permission("only the receipt owner may delete this chat"))
        );
        assert_all_present(&store, &[ROOT, SEG2, SEG3]);

        let mut stranger = owner_actor();
        stranger.subject = "another-principal".to_owned();
        let refusal = store
            .delete(&stranger, ROOT)
            .expect_err("principal mismatch");
        assert_eq!(refusal.reason(), "storage_unavailable");
        assert_all_present(&store, &[ROOT, SEG2, SEG3]);
    }

    #[test]
    fn a_foreign_receipt_route_refuses_even_for_an_operator() {
        let mut store = reset_chat(true);
        let mut receipt = valid_receipt();
        receipt.route = Some("agent:other:local:dm:elsewhere".to_owned());
        store.put_receipt(ROOT, &receipt);
        assert_eq!(
            store.delete(&operator(), ROOT),
            Err(storage("local receipt route is outside this profile"))
        );
        assert_all_present(&store, &[ROOT, SEG2, SEG3]);
    }

    #[test]
    fn a_missing_policy_does_not_hide_a_valid_readable_receipt() {
        let mut store = reset_chat(true);
        let mut receipt = valid_receipt();
        receipt.policy = None;
        store.put_receipt(ROOT, &receipt);
        assert!(store.delete(&owner_actor(), ROOT).is_ok());
        assert_eq!(store.session_count(), 1);
    }

    #[test]
    fn a_legacy_binding_without_a_receipt_is_deletable_by_the_row_owner() {
        let mut store = reset_chat(false);
        store.put_legacy_binding(ROOT);
        assert!(store.delete(&owner_actor(), ROOT).is_ok());
        assert_eq!(store.session_count(), 1);
        assert!(!store.has_legacy_binding(ROOT));
    }

    #[test]
    fn an_earlier_verified_segment_goes_with_the_chat_or_refuses() {
        for (user, should_delete) in [("owner", true), ("another-login", false)] {
            let mut store = reset_chat(true);
            let pre_receipt = LocalChatRow {
                session_id: "pre-receipt".to_owned(),
                chat_id: None,
                parent_session_id: None,
                session_key: Some(ROUTE.to_owned()),
                user_id: Some(user.to_owned()),
                end_reason: Some(SessionEnd::Compression),
                reset_from: None,
                lineage_kind: LineageKind::Other,
                symlink: false,
            };
            store.insert_session(pre_receipt);
            let mut root = store.session(ROOT).cloned().expect("root");
            root.parent_session_id = Some("pre-receipt".to_owned());
            store.insert_session(root);
            if should_delete {
                assert!(store.delete(&owner_actor(), ROOT).is_ok());
                assert!(store.session("pre-receipt").is_none());
                assert!(store.session(ROOT).is_none());
            } else {
                assert_eq!(
                    store.delete(&owner_actor(), ROOT).unwrap_err().reason(),
                    "permission_denied"
                );
                assert!(store.session("pre-receipt").is_some());
                assert!(store.session(ROOT).is_some());
            }
        }
    }

    #[test]
    fn cyclic_receipt_lineage_fails_closed() {
        let mut store = reset_chat(true);
        let mut receipt = valid_receipt();
        receipt.lineage = vec![ROOT.to_owned(), SEG2.to_owned(), ROOT.to_owned()];
        store.put_receipt(ROOT, &receipt);
        assert_eq!(
            store.delete(&owner_actor(), ROOT).unwrap_err().reason(),
            "storage_unavailable"
        );
        assert_all_present(&store, &[ROOT, SEG2, SEG3]);
    }

    #[test]
    fn over_depth_receipt_lineage_fails_closed() {
        let mut store = reset_chat(true);
        let mut receipt = valid_receipt();
        receipt.lineage = (0..=MAX_LINEAGE_DEPTH)
            .map(|index| format!("segment-{index}"))
            .collect();
        store.put_receipt(ROOT, &receipt);
        assert_eq!(
            store.delete(&owner_actor(), ROOT).unwrap_err().reason(),
            "storage_unavailable"
        );
        assert_all_present(&store, &[ROOT, SEG2, SEG3]);
    }

    #[test]
    fn a_corrupt_receipt_naming_a_branch_child_fails_closed_and_keeps_the_branch() {
        // The fork is the root's direct child, so the receipt is a parent
        // chain and only the continuation rule can refuse it.
        let mut store = reset_chat(true);
        let mut receipt = valid_receipt();
        receipt.lineage = vec![ROOT.to_owned(), FORK.to_owned()];
        store.put_receipt(ROOT, &receipt);
        let raw = store.receipt_raw(ROOT).expect("receipt").to_owned();
        assert_eq!(
            store.validate_root_receipt_lineage(ROOT, &raw),
            Err(storage("local receipt lineage is not a continuation chain"))
        );
        for named in [ROOT, SEG2, SEG3, FORK] {
            assert_eq!(
                store.delete(&owner_actor(), named).unwrap_err().reason(),
                "storage_unavailable",
                "deleting {named}"
            );
            assert_eq!(store.session_count(), 4, "deleting {named}");
            assert_all_present(&store, &[ROOT, SEG2, SEG3, FORK]);
        }
        assert_eq!(
            store
                .session(FORK)
                .expect("fork")
                .parent_session_id
                .as_deref(),
            Some(ROOT)
        );
        assert_eq!(store.receipt_raw(ROOT), Some(raw.as_str()));
    }

    type MutationCase = (&'static str, fn(&mut LocalChatStore));

    #[test]
    fn a_receipt_step_that_is_not_a_continuation_fails_closed() {
        let mutations: &[MutationCase] = &[
            ("the parent never ended", |store| {
                let mut root = store.session(ROOT).cloned().expect("root");
                root.end_reason = None;
                store.insert_session(root);
            }),
            ("a middle segment never ended", |store| {
                let mut segment = store.session(SEG2).cloned().expect("segment");
                segment.end_reason = None;
                store.insert_session(segment);
            }),
            ("the reset child lacks its marker", |store| {
                let mut segment = store.session(SEG2).cloned().expect("segment");
                segment.reset_from = None;
                store.insert_session(segment);
            }),
            ("the reset marker names another segment", |store| {
                let mut segment = store.session(SEG2).cloned().expect("segment");
                segment.reset_from = Some(SEG3.to_owned());
                store.insert_session(segment);
            }),
            ("a compression marker follows a reset", |store| {
                let mut segment = store.session(SEG2).cloned().expect("segment");
                segment.lineage_kind = LineageKind::Compression;
                store.insert_session(segment);
            }),
            ("a reset child follows a compression", |store| {
                let mut root = store.session(ROOT).cloned().expect("root");
                root.end_reason = Some(SessionEnd::Compression);
                store.insert_session(root);
            }),
            ("a reset marker follows a compression", |store| {
                let mut segment = store.session(SEG3).cloned().expect("segment");
                segment.lineage_kind = LineageKind::Reset;
                store.insert_session(segment);
            }),
            ("a branch sits inside the lineage", |store| {
                let mut segment = store.session(SEG3).cloned().expect("segment");
                segment.lineage_kind = LineageKind::Branch;
                store.insert_session(segment);
            }),
        ];
        for (label, mutate) in mutations.iter().copied() {
            let mut store = reset_chat(true);
            mutate(&mut store);
            let raw = store.receipt_raw(ROOT).expect("receipt").to_owned();
            assert_eq!(
                store.validate_root_receipt_lineage(ROOT, &raw),
                Err(storage("local receipt lineage is not a continuation chain")),
                "{label}"
            );
            assert_eq!(
                store.delete(&owner_actor(), ROOT).unwrap_err().reason(),
                "storage_unavailable",
                "{label}"
            );
            assert_eq!(store.session_count(), 4, "{label}");
            assert_all_present(&store, &[ROOT, SEG2, SEG3, FORK]);
        }
    }

    #[test]
    fn a_valid_receipt_lineage_deletes_the_whole_chat_and_keeps_the_fork() {
        let mut store = reset_chat(true);
        let result = store.delete(&owner_actor(), SEG3).expect("whole delete");
        assert_eq!(result.deleted_ids.first().map(String::as_str), Some(SEG3));
        assert_eq!(
            result.deleted_ids.iter().cloned().collect::<BTreeSet<_>>(),
            [ROOT, SEG2, SEG3].into_iter().map(str::to_owned).collect()
        );
        assert_all_present(&store, &[FORK]);
        assert_eq!(store.session_count(), 1);
        assert!(
            store
                .session(FORK)
                .expect("fork")
                .parent_session_id
                .is_none()
        );
        assert!(store.receipt_raw(ROOT).is_none());
    }

    #[test]
    fn an_unmarked_child_follows_its_parents_stop_reason() {
        let mut reset_store = LocalChatStore::new("main");
        reset_store.insert_session(
            LocalChatRow::local_root(ROOT, ROUTE, "owner")
                .with_end_reason(SessionEnd::SessionReset),
        );
        reset_store.insert_session(
            LocalChatRow::segment(SEG2, ROOT, ROUTE, "owner")
                .with_parent(ROOT)
                .with_reset_from(ROOT),
        );
        let mut compression_store = LocalChatStore::new("main");
        compression_store.insert_session(
            LocalChatRow::local_root(ROOT, ROUTE, "owner").with_end_reason(SessionEnd::Compression),
        );
        compression_store
            .insert_session(LocalChatRow::segment(SEG2, ROOT, ROUTE, "owner").with_parent(ROOT));
        for store in [&mut reset_store, &mut compression_store] {
            store.put_receipt(
                ROOT,
                &LocalReceipt::new(
                    Some("owner".to_owned()),
                    Some(ROUTE.to_owned()),
                    vec![ROOT.to_owned(), SEG2.to_owned()],
                ),
            );
            assert_eq!(
                store
                    .validate_root_receipt_lineage(ROOT, store.receipt_raw(ROOT).expect("receipt")),
                Ok(vec![ROOT.to_owned(), SEG2.to_owned()])
            );
            assert!(store.delete(&owner_actor(), SEG2).is_ok());
            assert_eq!(store.session_count(), 0);
        }
    }

    #[test]
    fn a_symlinked_root_or_segment_fails_closed() {
        let mut store = reset_chat(true);
        let root = store.session(ROOT).cloned().expect("root").as_symlink();
        store.insert_session(root);
        assert_eq!(
            store.delete(&owner_actor(), ROOT).unwrap_err().reason(),
            "storage_unavailable"
        );
        assert_all_present(&store, &[ROOT, SEG2, SEG3]);

        let mut store = reset_chat(true);
        let segment = store.session(SEG2).cloned().expect("segment").as_symlink();
        store.insert_session(segment);
        assert_eq!(
            store.delete(&operator(), ROOT).unwrap_err().reason(),
            "storage_unavailable"
        );
        assert_all_present(&store, &[ROOT, SEG2, SEG3]);
    }

    #[test]
    fn recovered_lineage_detects_a_cycle() {
        let mut store = LocalChatStore::new("main");
        store.insert_session(
            LocalChatRow::local_root(ROOT, ROUTE, "owner")
                .with_parent(SEG2)
                .with_end_reason(SessionEnd::SessionReset)
                .with_reset_from(SEG2)
                .with_lineage_kind(LineageKind::Reset),
        );
        store.insert_session(
            LocalChatRow::segment(SEG2, ROOT, ROUTE, "owner")
                .with_parent(ROOT)
                .with_reset_from(ROOT)
                .with_lineage_kind(LineageKind::Reset)
                .with_end_reason(SessionEnd::SessionReset),
        );
        assert_eq!(
            store.delete(&owner_actor(), ROOT).unwrap_err().reason(),
            "storage_unavailable"
        );
        assert_all_present(&store, &[ROOT, SEG2]);
    }

    #[test]
    fn a_corrupt_non_branch_child_fails_receipt_free_recovery_and_keeps_every_row() {
        let mut store = reset_chat(false);
        let mut segment = store.session(SEG2).cloned().expect("segment");
        segment.reset_from = None;
        store.insert_session(segment);
        assert_eq!(store.delete_lineage_owner(SEG2), ROOT);
        for named in [ROOT, SEG2, SEG3] {
            assert_eq!(
                store.delete(&owner_actor(), named).unwrap_err().reason(),
                "storage_unavailable",
                "deleting {named}"
            );
            assert_eq!(store.session_count(), 4, "deleting {named}");
            assert_all_present(&store, &[ROOT, SEG2, SEG3, FORK]);
        }
        assert_eq!(
            store
                .session(FORK)
                .expect("fork")
                .parent_session_id
                .as_deref(),
            Some(ROOT)
        );
    }

    #[test]
    fn a_compression_child_carrying_a_reset_marker_refuses_every_delete_path() {
        for kind in [LineageKind::Compression, LineageKind::Other] {
            let mut store = compression_chat(kind);
            store.put_receipt(
                ROOT,
                &LocalReceipt::new(
                    Some("owner".to_owned()),
                    Some(ROUTE.to_owned()),
                    vec![ROOT.to_owned(), SEG2.to_owned()],
                ),
            );
            let raw = store.receipt_raw(ROOT).expect("receipt").to_owned();
            assert_eq!(
                store.validate_root_receipt_lineage(ROOT, &raw),
                Err(storage("local receipt lineage is not a continuation chain")),
                "{kind:?}"
            );
            assert_eq!(
                store.delete(&owner_actor(), ROOT).unwrap_err().reason(),
                "storage_unavailable",
                "{kind:?}"
            );
            assert_all_present(&store, &[ROOT, SEG2]);

            let mut store = compression_chat(kind);
            assert_eq!(
                store.recovered_local_lineage(ROOT),
                Err(storage("local lineage child is not a continuation")),
                "{kind:?}"
            );
            assert_eq!(
                store.delete(&owner_actor(), ROOT).unwrap_err().reason(),
                "storage_unavailable",
                "{kind:?}"
            );
            assert_all_present(&store, &[ROOT, SEG2]);
        }
    }

    #[test]
    fn a_compression_child_with_a_reset_marker_fails_closed_when_receipt_omits_it() {
        for kind in [LineageKind::Compression, LineageKind::Other] {
            let mut store = compression_chat(kind);
            store.put_receipt(
                ROOT,
                &LocalReceipt::new(
                    Some("owner".to_owned()),
                    Some(ROUTE.to_owned()),
                    vec![ROOT.to_owned()],
                ),
            );
            let raw = store.receipt_raw(ROOT).expect("receipt").to_owned();
            assert_eq!(
                store.validate_root_receipt_lineage(ROOT, &raw),
                Ok(vec![ROOT.to_owned()]),
                "{kind:?}"
            );
            assert_eq!(
                store.delete(&owner_actor(), ROOT).unwrap_err().reason(),
                "storage_unavailable",
                "{kind:?}"
            );
            assert_eq!(store.session_count(), 2, "{kind:?}");
            assert_all_present(&store, &[ROOT, SEG2]);
            assert_eq!(store.receipt_raw(ROOT), Some(raw.as_str()), "{kind:?}");
        }
    }

    #[test]
    fn delete_owner_names_the_valid_owner_and_leaves_a_fork_its_own() {
        let store = reset_chat(true);
        let owner = store.delete_owner(SEG3);
        assert_eq!(owner.owner, ROOT);
        assert_eq!(owner.principal_id.as_deref(), Some("owner"));
        assert_eq!(owner.route.as_deref(), Some(ROUTE));
        assert_eq!(store.delete_lineage_owner(FORK), FORK);
    }

    #[test]
    fn an_unverifiable_non_fork_segment_refuses_instead_of_deleting_one_piece() {
        let mut store = LocalChatStore::new("main");
        store.insert_session(LocalChatRow::local_root(ROOT, ROUTE, "owner"));
        store.insert_session(
            LocalChatRow::segment(SEG2, ROOT, ROUTE, "owner")
                .with_parent(ROOT)
                .with_lineage_kind(LineageKind::Other),
        );
        assert_eq!(store.delete_lineage_owner(SEG2), ROOT);
        assert_eq!(
            store.delete(&owner_actor(), SEG2),
            Err(storage("local lineage child is not a continuation"))
        );
        assert_eq!(
            store.delete(&owner_actor(), ROOT),
            Err(storage("local lineage child is not a continuation"))
        );
        assert_all_present(&store, &[ROOT, SEG2]);
    }

    #[test]
    fn a_missing_target_is_not_found_and_does_not_change_the_store() {
        let mut store = reset_chat(true);
        assert_eq!(
            store.delete(&owner_actor(), "missing"),
            Err(DeleteRefusal::NotFound)
        );
        assert_eq!(store.session_count(), 4);
    }

    #[test]
    fn an_actor_without_control_cannot_delete_an_unopenable_chat() {
        let mut store = reset_chat(false);
        let actor = DeleteActor::new("owner");
        assert_eq!(
            store.delete(&actor, ROOT),
            Err(permission("deleting a chat requires session control"))
        );
        assert_all_present(&store, &[ROOT, SEG2, SEG3]);
    }

    #[test]
    fn replay_gone_reasons_are_terminal_and_storage_unavailable_is_retryable() {
        assert_eq!(REPLAY_GONE_REASONS, &["not_found", "receipt_missing"]);
        for reason in REPLAY_GONE_REASONS {
            assert!(is_replay_session_gone(reason), "{reason}");
        }
        assert!(!is_replay_session_gone("storage_unavailable"));
        assert!(!is_replay_session_gone("session_busy"));
        assert!(!is_replay_session_gone("permission_denied"));
        assert!(!is_replay_session_gone(""));
    }
}
