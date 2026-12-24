//! Bounded owner-side miss ledgers for sessions served by fresh managed workers.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, MutexGuard, PoisonError};

use hermes_agent::prompt_cache_miss::{CarriedLedger, MissSummary};

/// Default maximum number of profile and session entries retained by an owner.
pub const DEFAULT_HELD_MISS_CAPACITY: usize = 512;

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct SessionKey {
    profile: String,
    session_id: String,
}

impl SessionKey {
    fn new(profile: &str, session_id: &str) -> Self {
        Self {
            profile: profile.to_owned(),
            session_id: session_id.to_owned(),
        }
    }
}

#[derive(Clone, Debug)]
struct HeldEntry {
    group: u64,
    last_used: u64,
    state: CarriedLedger,
}

#[derive(Debug)]
struct Store {
    entries: BTreeMap<SessionKey, HeldEntry>,
    capacity: usize,
    clock: u64,
    next_group: u64,
}

impl Store {
    fn new(capacity: usize) -> Self {
        Self {
            entries: BTreeMap::new(),
            capacity,
            clock: 0,
            next_group: 1,
        }
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn fresh_group(&mut self) -> u64 {
        let group = self.next_group;
        self.next_group = self.next_group.saturating_add(1);
        group
    }

    fn lookup(&mut self, profile: &str, session_id: &str) -> Option<CarriedLedger> {
        if session_id.is_empty() {
            return None;
        }
        let key = SessionKey::new(profile, session_id);
        let tick = self.tick();
        self.entries.get_mut(&key).map(|entry| {
            entry.last_used = tick;
            entry.state.clone()
        })
    }

    fn hold(&mut self, keys: Vec<SessionKey>, state: CarriedLedger) {
        let Some(first) = keys.first() else {
            return;
        };
        if self.capacity == 0 {
            return;
        }
        let profile = first.profile.clone();
        let groups: BTreeSet<u64> = keys
            .iter()
            .filter_map(|key| self.entries.get(key).map(|entry| entry.group))
            .collect();
        let group = groups
            .first()
            .copied()
            .unwrap_or_else(|| self.fresh_group());
        let mut aliases: BTreeSet<SessionKey> = keys.into_iter().collect();
        aliases.extend(
            self.entries
                .iter()
                .filter(|(key, entry)| key.profile == profile && groups.contains(&entry.group))
                .map(|(key, _)| key.clone()),
        );
        let last = aliases.pop_last();
        for key in aliases {
            let tick = self.tick();
            self.entries.insert(
                key,
                HeldEntry {
                    group,
                    last_used: tick,
                    state: state.clone(),
                },
            );
        }
        if let Some(key) = last {
            let tick = self.tick();
            self.entries.insert(
                key,
                HeldEntry {
                    group,
                    last_used: tick,
                    state,
                },
            );
        }
        self.evict();
    }

    fn carry(&mut self, source_keys: &[SessionKey], target: &SessionKey, compacted: bool) {
        let found = source_keys.iter().find_map(|key| {
            self.entries
                .get(key)
                .map(|entry| (entry.group, entry.state.clone()))
        });
        let Some((group, mut state)) = found else {
            return;
        };
        if compacted {
            state.follow_published_compaction();
        }
        for entry in self
            .entries
            .values_mut()
            .filter(|entry| entry.group == group)
        {
            entry.state.clone_from(&state);
        }
        if !self.entries.contains_key(target) && self.capacity > 0 {
            let tick = self.tick();
            self.entries.insert(
                target.clone(),
                HeldEntry {
                    group,
                    last_used: tick,
                    state,
                },
            );
        }
        self.evict();
    }

    fn evict(&mut self) {
        while self.entries.len() > self.capacity {
            let oldest = self
                .entries
                .iter()
                .min_by(|(left_key, left), (right_key, right)| {
                    (left.last_used, left_key).cmp(&(right.last_used, right_key))
                })
                .map(|(key, _)| key.clone());
            let Some(oldest) = oldest else {
                break;
            };
            self.entries.remove(&oldest);
        }
    }

    fn clear(&mut self, profile: &str, session_id: &str) {
        let key = SessionKey::new(profile, session_id);
        let group = self.entries.get(&key).map(|entry| entry.group);
        self.entries
            .retain(|candidate, entry| candidate.profile != profile || Some(entry.group) != group);
    }
}

/// Agentless context-breakdown additions derived from the owner's held state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ContextBreakdown {
    /// Miss summary refreshed independently of cached context-size categories.
    pub prompt_cache_miss: Option<MissSummary>,
}

/// Thread-safe bounded miss storage scoped by `(profile, session_id)`.
///
/// Returned states and summaries are owned snapshots. No owner-store borrow or lock is
/// captured, so agentless `/context` and context-breakdown reads are safe while that
/// store remains open. Rotation aliases share one generation and `/new` clears it.
#[derive(Debug)]
pub struct HeldMissLedger {
    store: Mutex<Store>,
}

impl Default for HeldMissLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl HeldMissLedger {
    /// Construct storage with the default entry cap.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_HELD_MISS_CAPACITY)
    }

    /// Construct storage with an explicit cap; zero disables all retention.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            store: Mutex::new(Store::new(capacity)),
        }
    }

    /// State to hand to the next fresh worker, or `None` before a reported worker turn.
    #[must_use]
    pub fn worker_state(&self, profile: &str, session_id: &str) -> Option<CarriedLedger> {
        self.lock().lookup(profile, session_id)
    }

    /// Hold a finished worker's state under its start session and compression tip.
    pub fn hold_state<I, S>(&self, profile: &str, session_ids: I, state: CarriedLedger)
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let keys = self.session_keys(profile, session_ids);
        self.lock().hold(keys, state);
    }

    /// Safe miss summary for a session whose context has no resident agent.
    #[must_use]
    pub fn held_miss(&self, profile: &str, session_id: &str) -> Option<MissSummary> {
        self.worker_state(profile, session_id)
            .and_then(|state| state.payload())
    }

    /// Refresh only the miss portion of an agentless context breakdown.
    #[must_use]
    pub fn context_breakdown(&self, profile: &str, session_id: &str) -> ContextBreakdown {
        ContextBreakdown {
            prompt_cache_miss: self.held_miss(profile, session_id),
        }
    }

    /// Follow in-place or rotating `/compress`, preserving a pending rewrite witness.
    pub fn follow_published_compaction<I, S>(
        &self,
        profile: &str,
        source_session_ids: I,
        target_session_id: &str,
    ) where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        if target_session_id.is_empty() {
            return;
        }
        let sources = self.session_keys(profile, source_session_ids);
        let target = SessionKey::new(profile, target_session_id);
        self.lock().carry(&sources, &target, true);
    }

    /// Alias a ledger to a compression continuation without resetting or replacing it.
    pub fn follow_session_rotation(
        &self,
        profile: &str,
        old_session_id: &str,
        continuation_session_id: &str,
    ) {
        if continuation_session_id.is_empty() {
            return;
        }
        let sources = self.session_keys(profile, [old_session_id]);
        let target = SessionKey::new(profile, continuation_session_id);
        self.lock().carry(&sources, &target, false);
    }

    /// Clear a conversation and all of its rotation aliases on `/new`.
    pub fn clear_session(&self, profile: &str, session_id: &str) {
        self.lock().clear(profile, session_id);
    }

    /// Number of retained profile and session entries, always at most the cap.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock().entries.len()
    }

    /// Whether no profile and session entries are retained.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lock().entries.is_empty()
    }

    fn lock(&self) -> MutexGuard<'_, Store> {
        self.store.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn session_keys<I, S>(&self, profile: &str, session_ids: I) -> Vec<SessionKey>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let cap = self.lock().capacity;
        let mut seen = BTreeSet::new();
        session_ids
            .into_iter()
            .map(|session_id| SessionKey::new(profile, session_id.as_ref()))
            .filter(|key| !key.session_id.is_empty() && seen.insert(key.clone()))
            .take(cap)
            .collect()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    use hermes_agent::prompt_cache_miss::{
        CacheScope, MissKind, MissLedger, ResponseUsage, WireBody, WireRequest,
    };

    use super::*;

    fn request(session_id: &str) -> WireRequest {
        WireRequest {
            body: WireBody {
                fields: BTreeMap::from([(
                    "model".to_owned(),
                    hermes_agent::prompt_cache_miss::WireValue::String("model".to_owned()),
                )]),
                extra_body: BTreeMap::new(),
            },
            session_id: session_id.to_owned(),
            sent_at_ms: 100,
            clock_reason: None,
            clock_expired: false,
            rewrites: 0,
            scope: CacheScope::Main,
            provider: "provider".to_owned(),
            base_url: "https://provider.invalid".to_owned(),
        }
    }

    fn carried(session_id: &str) -> CarriedLedger {
        let mut ledger = MissLedger::default();
        ledger.observe_request(&request(session_id));
        ledger.observe_response(
            ResponseUsage {
                input_tokens: 100,
                output_tokens: 20,
                cache_read_tokens: Some(0),
                cache_write_tokens: Some(100),
                prompt_tokens: 100,
                prompt_reported: true,
            },
            None,
        );
        ledger.export_state(0).unwrap()
    }

    #[test]
    fn profile_and_session_scope_is_exact() {
        let held = HeldMissLedger::new();
        held.hold_state("profile-a", ["same"], carried("same"));
        assert!(held.held_miss("profile-a", "same").is_some());
        assert_eq!(held.held_miss("profile-b", "same"), None);
        assert_eq!(held.held_miss("profile-a", "other"), None);
        assert_eq!(held.held_miss("profile-a", ""), None);
    }

    #[test]
    fn lru_bound_is_enforced_under_concurrent_holds() {
        let held = HeldMissLedger::with_capacity(8);
        std::thread::scope(|scope| {
            for index in 0..32 {
                let held = &held;
                scope.spawn(move || {
                    let session = format!("session-{index}");
                    held.hold_state("profile", [session.as_str()], carried(&session));
                });
            }
        });
        assert_eq!(held.len(), 8);
    }

    #[test]
    fn lru_read_refreshes_and_eviction_is_deterministic() {
        let held = HeldMissLedger::with_capacity(2);
        held.hold_state("profile", ["a"], carried("a"));
        held.hold_state("profile", ["b"], carried("b"));
        assert!(held.worker_state("profile", "a").is_some());
        held.hold_state("profile", ["c"], carried("c"));
        assert_eq!(held.worker_state("profile", "b"), None);
        assert!(held.worker_state("profile", "a").is_some());
        assert!(held.worker_state("profile", "c").is_some());

        let disabled = HeldMissLedger::with_capacity(0);
        disabled.hold_state("profile", ["hidden"], carried("hidden"));
        assert_eq!(disabled.len(), 0);
        assert_eq!(disabled.held_miss("profile", "hidden"), None);
    }

    #[test]
    fn worker_rebuild_uses_held_state_and_restored_engine_baseline() {
        let held = HeldMissLedger::new();
        held.hold_state("profile", ["chat"], carried("chat"));
        let first = held.worker_state("profile", "chat").unwrap();
        let mut worker = first.restore();
        worker.adopt_worker_baseline(4);
        let mut next = request("chat");
        next.rewrites = 4;
        worker.observe_request(&next);
        let report = worker
            .observe_response(
                ResponseUsage {
                    input_tokens: 100,
                    output_tokens: 20,
                    cache_read_tokens: Some(0),
                    cache_write_tokens: Some(100),
                    prompt_tokens: 100,
                    prompt_reported: true,
                },
                None,
            )
            .unwrap();
        assert_eq!(report.kind, MissKind::Surprise);
        held.hold_state("profile", ["chat"], worker.export_state(4).unwrap());
        assert_eq!(held.held_miss("profile", "chat").unwrap().surprises, 1);
    }

    #[test]
    fn rotation_and_manual_compaction_keep_aliases_and_rewrite_witness() {
        let held = HeldMissLedger::new();
        held.hold_state("profile", ["old"], carried("old"));
        held.follow_session_rotation("profile", "old", "tip");
        assert!(held.worker_state("profile", "tip").is_some());
        assert_eq!(held.len(), 2);

        held.follow_published_compaction("profile", ["old", "tip"], "tip");
        let state = held.worker_state("profile", "tip").unwrap();
        let mut worker = state.restore();
        worker.adopt_worker_baseline(0);
        worker.observe_request(&request("tip"));
        let report = worker
            .observe_response(
                ResponseUsage {
                    input_tokens: 100,
                    output_tokens: 20,
                    cache_read_tokens: Some(0),
                    cache_write_tokens: Some(100),
                    prompt_tokens: 100,
                    prompt_reported: true,
                },
                None,
            )
            .unwrap();
        assert_eq!(report.kind, MissKind::Expected);
    }

    #[test]
    fn existing_rotation_target_is_never_replaced() {
        let held = HeldMissLedger::new();
        held.hold_state("profile", ["old"], carried("old"));
        held.hold_state("profile", ["target"], carried("target"));
        let target = held.worker_state("profile", "target").unwrap();
        held.follow_session_rotation("profile", "old", "target");
        assert_eq!(held.worker_state("profile", "target").unwrap(), target);
    }

    #[test]
    fn agentless_context_reads_owned_snapshot_while_owner_store_is_open() {
        let held = HeldMissLedger::new();
        held.hold_state("profile", ["chat"], carried("chat"));
        let owner_store = Mutex::new(BTreeMap::from([("open", true)]));
        let owner = owner_store.lock().unwrap();
        let direct = held.held_miss("profile", "chat");
        let breakdown = held.context_breakdown("profile", "chat");
        assert_eq!(breakdown.prompt_cache_miss, direct);
        assert_eq!(direct.unwrap().requests, 1);
        assert_eq!(owner.get("open"), Some(&true));
    }

    #[test]
    fn new_clears_generation_aliases_but_not_another_profile() {
        let held = HeldMissLedger::new();
        held.hold_state("profile", ["chat"], carried("chat"));
        held.follow_session_rotation("profile", "chat", "tip");
        held.hold_state("other", ["chat"], carried("chat"));
        held.clear_session("profile", "tip");
        assert_eq!(held.held_miss("profile", "chat"), None);
        assert_eq!(held.held_miss("profile", "tip"), None);
        assert!(held.held_miss("other", "chat").is_some());
        held.clear_session("other", "chat");
        assert_eq!(held.len(), 0);
    }

    #[test]
    fn duplicate_and_empty_aliases_do_not_create_entries() {
        let held = HeldMissLedger::new();
        held.hold_state("profile", ["", "chat", "chat"], carried("chat"));
        assert_eq!(held.len(), 1);
        held.hold_state("profile", ["", ""], carried("empty"));
        assert_eq!(held.len(), 1);
        held.follow_published_compaction("profile", ["chat"], "");
        assert_eq!(held.len(), 1);
    }
}
