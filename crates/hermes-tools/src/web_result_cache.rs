//! Profile-scoped in-memory memoization for successful web searches.
//!
//! A multiplexed process must never answer one profile from another profile's
//! paid response or wait on that profile's in-flight request. The served home is
//! therefore part of every result and single-flight key. An unbound home bypasses
//! shared state entirely.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use hermes_core::HermesHome;

use crate::ToolResult;

/// Time a successful result remains eligible for reuse.
pub const WEB_SEARCH_MEMO_TTL: Duration = Duration::from_mins(20);

/// Maximum cached results retained across all served profiles.
pub const MAX_WEB_SEARCH_MEMO_ENTRIES: usize = 1_024;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SearchKey {
    profile_root: PathBuf,
    profile_name: String,
    provider: String,
    query: String,
    limit: usize,
}

#[derive(Debug, Clone)]
struct MemoEntry {
    expires_at: Instant,
    result: ToolResult,
}

#[derive(Debug, Default)]
struct MemoState {
    entries: HashMap<SearchKey, MemoEntry>,
    flights: HashMap<SearchKey, Arc<tokio::sync::Mutex<()>>>,
}

/// Bounded successful-result memo with per-query single-flight locks.
#[derive(Debug)]
pub struct WebSearchMemo {
    state: OnceLock<Mutex<MemoState>>,
}

impl WebSearchMemo {
    /// Construct an empty memo.
    ///
    /// The mutex is created on first use inside [`OnceLock`] so the type can be
    /// placed in a `const` static without calling `Mutex::new` during static
    /// initialization.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: OnceLock::new(),
        }
    }

    fn state(&self) -> &Mutex<MemoState> {
        self.state.get_or_init(|| Mutex::new(MemoState::default()))
    }

    /// Return a fresh successful result only for the same served profile.
    #[must_use]
    pub fn lookup(
        &self,
        home: Option<&HermesHome>,
        provider: &str,
        query: &str,
        limit: usize,
    ) -> Option<ToolResult> {
        self.lookup_at(home, provider, query, limit, Instant::now())
    }

    fn lookup_at(
        &self,
        home: Option<&HermesHome>,
        provider: &str,
        query: &str,
        limit: usize,
        now: Instant,
    ) -> Option<ToolResult> {
        let key = search_key(home, provider, query, limit)?;
        let mut state = self.state().lock().ok()?;
        if state
            .entries
            .get(&key)
            .is_some_and(|entry| now >= entry.expires_at)
        {
            state.entries.remove(&key);
            remove_unheld_flight(&mut state.flights, &key);
        }
        state.entries.get(&key).map(|entry| entry.result.clone())
    }

    /// Cache a successful result for this profile, evicting expired entries first.
    pub fn store(
        &self,
        home: Option<&HermesHome>,
        provider: &str,
        query: &str,
        limit: usize,
        result: ToolResult,
    ) {
        self.store_at(home, provider, query, limit, result, Instant::now());
    }

    fn store_at(
        &self,
        home: Option<&HermesHome>,
        provider: &str,
        query: &str,
        limit: usize,
        result: ToolResult,
        now: Instant,
    ) {
        let Some(key) = search_key(home, provider, query, limit) else {
            return;
        };
        let Ok(mut state) = self.state().lock() else {
            return;
        };
        state.entries.retain(|_, entry| now < entry.expires_at);
        if state.entries.len() >= MAX_WEB_SEARCH_MEMO_ENTRIES
            && !state.entries.contains_key(&key)
            && let Some(oldest) = state
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.expires_at)
                .map(|(key, _)| key.clone())
        {
            state.entries.remove(&oldest);
            remove_unheld_flight(&mut state.flights, &oldest);
        }
        state.entries.insert(
            key,
            MemoEntry {
                expires_at: now.checked_add(WEB_SEARCH_MEMO_TTL).unwrap_or(now),
                result,
            },
        );
    }

    /// Return the single-flight lock for this exact profile and paid query.
    ///
    /// Unbound profiles receive a fresh lock every time so they never wait on
    /// shared work. Callers look up again after acquiring the returned lock.
    #[must_use]
    pub fn flight_lock(
        &self,
        home: Option<&HermesHome>,
        provider: &str,
        query: &str,
        limit: usize,
    ) -> Arc<tokio::sync::Mutex<()>> {
        let Some(key) = search_key(home, provider, query, limit) else {
            return Arc::new(tokio::sync::Mutex::new(()));
        };
        self.state().lock().map_or_else(
            |_| Arc::new(tokio::sync::Mutex::new(())),
            |mut state| {
                let flights = &mut state.flights;
                if flights.len() >= MAX_WEB_SEARCH_MEMO_ENTRIES && !flights.contains_key(&key) {
                    evict_unheld_flight(flights);
                }
                flights.entry(key).or_default().clone()
            },
        )
    }

    #[cfg(test)]
    fn entry_count(&self) -> usize {
        self.state().lock().map_or(0, |state| state.entries.len())
    }

    #[cfg(test)]
    fn flight_count(&self) -> usize {
        self.state().lock().map_or(0, |state| state.flights.len())
    }
}

/// Remove one single-flight lock only while no caller still holds a clone.
///
/// A pruned or expired lock that is still held would let a second caller start
/// a duplicate paid request, so the entry is retained until its last clone is
/// dropped.
fn remove_unheld_flight(
    flights: &mut HashMap<SearchKey, Arc<tokio::sync::Mutex<()>>>,
    key: &SearchKey,
) {
    let held = flights
        .get(key)
        .is_some_and(|lock| Arc::strong_count(lock) > 1);
    if !held {
        flights.remove(key);
    }
}

/// Evict one single-flight lock that no caller currently holds.
fn evict_unheld_flight(flights: &mut HashMap<SearchKey, Arc<tokio::sync::Mutex<()>>>) {
    let victim = flights
        .iter()
        .find(|(_, lock)| Arc::strong_count(lock) == 1)
        .map(|(key, _)| key.clone());
    if let Some(victim) = victim {
        flights.remove(&victim);
    }
}

fn search_key(
    home: Option<&HermesHome>,
    provider: &str,
    query: &str,
    limit: usize,
) -> Option<SearchKey> {
    let home = home?;
    if home.root().as_os_str().is_empty() || home.profile().trim().is_empty() {
        return None;
    }
    let profile_root = home
        .root()
        .canonicalize()
        .unwrap_or_else(|_| home.root().to_path_buf());
    Some(SearchKey {
        profile_root,
        profile_name: home.profile().to_owned(),
        provider: provider.to_owned(),
        query: query
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase(),
        // The exact requested count is part of the key: a one-result search and
        // a five-result search are different paid requests and must never serve
        // each other's payload.
        limit,
    })
}

/// Process-wide search memo used by the web tool.
///
/// The memo's mutex lives behind a [`OnceLock`] initialized on first use, so
/// this static is a `const` expression on Rust 1.100.
pub static WEB_SEARCH_MEMO: WebSearchMemo = WebSearchMemo::new();

/// Return the process-wide search memo.
#[must_use]
pub fn web_search_memo() -> &'static WebSearchMemo {
    &WEB_SEARCH_MEMO
}

impl Default for WebSearchMemo {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use serde_json::json;
    use tempfile::tempdir;

    use super::*;

    fn result(profile: &str) -> ToolResult {
        ToolResult {
            output: profile.to_owned(),
            is_error: false,
            metadata: json!({"status": "ok", "profile": profile}),
        }
    }

    fn home(root: &std::path::Path, profile: &str) -> HermesHome {
        HermesHome::new(root.join(profile), profile).unwrap()
    }

    #[test]
    fn identical_queries_never_cross_served_profiles() {
        let directory = tempdir().unwrap();
        let first = home(directory.path(), "first");
        let second = home(directory.path(), "second");
        let memo = WebSearchMemo::new();
        memo.store(Some(&first), "search", "same query", 5, result("first"));

        assert_eq!(
            memo.lookup(Some(&first), "search", " Same   QUERY ", 5)
                .unwrap()
                .output,
            "first"
        );
        assert!(
            memo.lookup(Some(&second), "search", "same query", 5)
                .is_none()
        );
        assert!(memo.lookup(None, "search", "same query", 5).is_none());
    }

    #[test]
    fn unbound_profile_neither_shares_results_nor_flight_locks() {
        let memo = WebSearchMemo::new();
        memo.store(None, "search", "q", 5, result("unbound"));
        assert!(memo.lookup(None, "search", "q", 5).is_none());
        let first = memo.flight_lock(None, "search", "q", 5);
        let second = memo.flight_lock(None, "search", "q", 5);
        assert!(!Arc::ptr_eq(&first, &second));
    }

    #[test]
    fn flight_locks_are_scoped_and_results_expire() {
        let directory = tempdir().unwrap();
        let first = home(directory.path(), "first");
        let second = home(directory.path(), "second");
        let memo = WebSearchMemo::new();
        let first_lock = memo.flight_lock(Some(&first), "search", "q", 5);
        assert!(Arc::ptr_eq(
            &first_lock,
            &memo.flight_lock(Some(&first), "search", "q", 5)
        ));
        assert!(!Arc::ptr_eq(
            &first_lock,
            &memo.flight_lock(Some(&second), "search", "q", 5)
        ));

        let now = Instant::now();
        memo.store_at(Some(&first), "search", "q", 5, result("first"), now);
        assert_eq!(memo.entry_count(), 1);
        assert!(
            memo.lookup_at(Some(&first), "search", "q", 5, now + WEB_SEARCH_MEMO_TTL)
                .is_none()
        );
        assert_eq!(memo.entry_count(), 0);
    }

    #[test]
    fn exact_limits_keep_cached_results_and_flights_isolated() {
        let directory = tempdir().unwrap();
        let home = home(directory.path(), "first");
        let memo = WebSearchMemo::new();
        memo.store(Some(&home), "search", "q", 1, result("limited-one"));
        memo.store(Some(&home), "search", "q", 5, result("limited-five"));

        assert_eq!(
            memo.lookup(Some(&home), "search", "q", 1).unwrap().output,
            "limited-one"
        );
        assert_eq!(
            memo.lookup(Some(&home), "search", "q", 5).unwrap().output,
            "limited-five"
        );
        assert!(memo.lookup(Some(&home), "search", "q", 2).is_none());
        assert_eq!(memo.entry_count(), 2);
        assert!(!Arc::ptr_eq(
            &memo.flight_lock(Some(&home), "search", "q", 1),
            &memo.flight_lock(Some(&home), "search", "q", 5)
        ));
    }

    #[test]
    fn pruning_never_evicts_a_single_flight_lock_a_caller_still_holds() {
        let directory = tempdir().unwrap();
        let home = home(directory.path(), "first");
        let memo = WebSearchMemo::new();
        let held = memo.flight_lock(Some(&home), "search", "held query", 5);
        for index in 0..MAX_WEB_SEARCH_MEMO_ENTRIES {
            let query = format!("query-{index}");
            let _ = memo.flight_lock(Some(&home), "search", &query, 5);
        }

        let _overflow = memo.flight_lock(Some(&home), "search", "overflow", 5);

        assert!(Arc::ptr_eq(
            &held,
            &memo.flight_lock(Some(&home), "search", "held query", 5)
        ));
        assert_eq!(memo.flight_count(), MAX_WEB_SEARCH_MEMO_ENTRIES);
    }
}
