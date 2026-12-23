//! Fail-closed read-only planning policy for agent tool calls.

#![forbid(unsafe_code)]

use std::collections::{BTreeSet, HashMap};
use std::sync::{Mutex, MutexGuard};

use hermes_core::{HermesError, HermesResult, SessionId, ToolCall};

use crate::interceptor::ToolInterceptor;

/// System-prompt guidance for an agent operating in read-only plan mode.
///
/// This text is guidance, not enforcement: the effective tool boundary is
/// [`PlanMode::allowed_read_only_tools`], which admits exactly the configured
/// read-only tools. That default set includes the network read tools unless the
/// configuration comes from [`PlanMode::local_only`].
pub const PLAN_MODE_SYSTEM_NOTE: &str = "Read-only plan mode is active. Inspect the workspace and research the problem, then produce a concrete implementation plan. Do not create, modify, or delete files; do not execute commands or code; do not change session, memory, skill, or task state; and do not invoke unknown or external tools.";

/// Built-in read-only tools that also reach the network.
///
/// [`PlanMode::default`] admits them, so a caller that relied on the historical
/// allowlist keeps its research tools. [`PlanMode::local_only`] is the explicit
/// opt-out, and [`PlanMode::allow_network_tools`] narrows or widens one
/// configuration without rebuilding the set.
pub const NETWORK_READ_ONLY_TOOLS: [&str; 2] = ["web_search", "web_fetch"];

/// Maximum number of sessions whose admission budget one interceptor tracks.
///
/// A plan-mode interceptor is shared by every session an agent serves, so the
/// per-session budget table is bounded. Once it is full a session that has not
/// been charged yet cannot be tracked, and its call is refused instead of
/// admitting an untracked budget.
const MAX_TRACKED_SESSION_BUDGETS: usize = 1024;

/// Refusal for a tool outside the read-only allowlist.
const BLOCKED_MESSAGE: &str = "tool is blocked in read-only plan mode";

/// Refusal for a session-less compatibility hook, which cannot charge a budget.
const SESSION_REQUIRED_MESSAGE: &str = "before_tool_call with session_id is required";

/// Refusal when no new per-session budget can be tracked.
const BUDGET_TABLE_FULL_MESSAGE: &str = "read-only plan mode session budget table is full";

/// Configuration for read-only planning.
#[derive(Debug, Clone)]
pub struct PlanMode {
    /// Whether read-only tool restrictions are active.
    pub enabled: bool,
    /// Maximum allowed tool calls per session while active, clamped to
    /// `0..=256` by the interceptor.
    pub max_tool_calls: usize,
    /// Exact names of strictly read-only built-in tools permitted while active.
    ///
    /// The historical default includes the network read tools listed in
    /// [`NETWORK_READ_ONLY_TOOLS`]; use [`PlanMode::local_only`] for a
    /// configuration that never leaves this host.
    pub allowed_read_only_tools: BTreeSet<String>,
}

impl Default for PlanMode {
    fn default() -> Self {
        let allowed_read_only_tools = [
            "read_file",
            "search_files",
            "web_search",
            "web_fetch",
            "session_search",
            "skill_view",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        Self {
            enabled: false,
            max_tool_calls: 32,
            allowed_read_only_tools,
        }
    }
}

impl PlanMode {
    /// Read-only plan mode restricted to tools that never reach the network.
    ///
    /// Every tool in [`NETWORK_READ_ONLY_TOOLS`] is removed from the allowlist,
    /// so `web_search` and `web_fetch` are refused while everything else about
    /// [`PlanMode::default`] is unchanged. `enabled` still defaults to `false`,
    /// matching the default configuration.
    #[must_use]
    pub fn local_only() -> Self {
        Self::default().allow_network_tools(false)
    }

    /// Add or remove the network read tools from the allowlist.
    ///
    /// Returns the configuration unchanged for every other tool: only the
    /// [`NETWORK_READ_ONLY_TOOLS`] entries are touched, so a caller's custom
    /// read-only additions survive both directions.
    #[must_use]
    pub fn allow_network_tools(mut self, allow: bool) -> Self {
        for tool in NETWORK_READ_ONLY_TOOLS {
            if allow {
                self.allowed_read_only_tools.insert(tool.to_owned());
            } else {
                self.allowed_read_only_tools.remove(tool);
            }
        }
        self
    }
}

/// Tool interceptor that denies every call outside the read-only allowlist.
///
/// All three pre-execution hooks fail closed. The session-aware
/// [`ToolInterceptor::before_tool_call`] applies the allowlist and charges one
/// per-session admission; the session-less compatibility hooks
/// ([`ToolInterceptor::before_tool`] and [`ToolInterceptor::before_call`])
/// apply the same allowlist and then refuse, because no session identifier is
/// available to charge and no untracked call may be admitted.
///
/// Each invocation is admitted by exactly one hook: the shared enforcement
/// helpers are called once per invocation and never delegate to one another, so
/// `max_tool_calls` is charged once no matter which hook a caller uses.
///
/// [`ToolInterceptor`] exposes no turn- or session-start hook, so budgets are
/// isolated per session instead of being reset implicitly: one session can
/// neither exhaust nor inherit another's allowance. A caller that wants a fresh
/// allowance for a returning session calls [`Self::reset_session`].
#[derive(Debug)]
pub struct PlanModeInterceptor {
    mode: PlanMode,
    /// Allowlisted calls admitted per session while planning was enabled.
    ///
    /// Budgets are keyed by session so a session can neither exhaust nor
    /// inherit another session's allowance; [`Self::reset_session`] drops one
    /// budget without disturbing the others.
    session_budgets: Mutex<HashMap<SessionId, usize>>,
}

impl PlanModeInterceptor {
    /// Create an interceptor, clamping its call limit to `0..=256`.
    #[must_use]
    pub fn new(mut mode: PlanMode) -> Self {
        mode.max_tool_calls = mode.max_tool_calls.clamp(0, 256);
        Self {
            mode,
            session_budgets: Mutex::new(HashMap::new()),
        }
    }

    /// Borrow the effective planning configuration.
    #[must_use]
    pub const fn mode(&self) -> &PlanMode {
        &self.mode
    }

    /// Return the number of allowlisted calls admitted while planning was
    /// enabled, summed over every tracked session budget.
    #[must_use]
    pub fn tool_calls(&self) -> usize {
        self.lock_budgets()
            .values()
            .copied()
            .fold(0_usize, usize::saturating_add)
    }

    /// Return the allowlisted calls admitted for one session.
    #[must_use]
    pub fn tool_calls_for_session(&self, session_id: &SessionId) -> usize {
        self.lock_budgets().get(session_id).copied().unwrap_or(0)
    }

    /// Forget one session's admitted-call budget and return the count dropped.
    ///
    /// A new turn for the same session can therefore start from a full
    /// allowance, while every other session keeps its own count.
    pub fn reset_session(&self, session_id: &SessionId) -> usize {
        self.lock_budgets().remove(session_id).unwrap_or(0)
    }

    /// Forget every session's admitted-call budget and return the total dropped.
    pub fn reset_sessions(&self) -> usize {
        let mut budgets = self.lock_budgets();
        let dropped = budgets
            .values()
            .copied()
            .fold(0_usize, usize::saturating_add);
        budgets.clear();
        dropped
    }

    fn lock_budgets(&self) -> MutexGuard<'_, HashMap<SessionId, usize>> {
        match self.session_budgets.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Deny every call whose canonical name is outside the read-only allowlist.
    ///
    /// Upstream aliases are screened under their canonical builtin name so the
    /// allowlist is neither bypassed (`patch` -> `patch_file`) nor widened (the
    /// alias itself is never added to the allowlist).
    fn ensure_read_only(&self, call: &ToolCall) -> HermesResult<()> {
        let canonical = hermes_tools::canonical_tool_name(&call.name);
        if self.mode.allowed_read_only_tools.contains(canonical) {
            Ok(())
        } else {
            Err(HermesError::Security(BLOCKED_MESSAGE.to_owned()))
        }
    }

    /// Deny a call that cannot be charged to a session budget.
    ///
    /// The compatibility hooks carry no session identifier, so they never admit
    /// a call: a tool outside the allowlist is refused as blocked, and an
    /// allowlisted tool is refused because `max_tool_calls` cannot be enforced
    /// without a session to charge. Both outcomes leave the budget untouched.
    fn refuse_without_session(&self, call: &ToolCall) -> HermesResult<()> {
        if !self.mode.enabled {
            return Ok(());
        }
        self.ensure_read_only(call)?;
        Err(HermesError::Security(SESSION_REQUIRED_MESSAGE.to_owned()))
    }

    /// Apply the allowlist, then charge one admission to `session_id`.
    fn admit(&self, call: &ToolCall, session_id: &SessionId) -> HermesResult<()> {
        if !self.mode.enabled {
            return Ok(());
        }
        self.ensure_read_only(call)?;
        let limit = self.mode.max_tool_calls;
        let mut budgets = self.lock_budgets();
        let tracked = budgets.contains_key(session_id);
        let used = budgets.get(session_id).copied().unwrap_or(0);
        if used >= limit {
            return Err(HermesError::Security(BLOCKED_MESSAGE.to_owned()));
        }
        if !tracked && budgets.len() >= MAX_TRACKED_SESSION_BUDGETS {
            return Err(HermesError::Security(BUDGET_TABLE_FULL_MESSAGE.to_owned()));
        }
        budgets.insert(session_id.clone(), used.saturating_add(1));
        Ok(())
    }
}

#[async_trait::async_trait]
impl ToolInterceptor for PlanModeInterceptor {
    async fn before_tool_call(&self, call: &ToolCall, session_id: &SessionId) -> HermesResult<()> {
        self.admit(call, session_id)
    }

    async fn before_tool(&self, call: &ToolCall) -> HermesResult<()> {
        self.refuse_without_session(call)
    }

    async fn before_call(&self, call: &ToolCall) -> HermesResult<()> {
        self.refuse_without_session(call)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use serde_json::json;

    use super::*;

    fn call(name: &str) -> ToolCall {
        ToolCall {
            id: "plan-call".to_owned(),
            name: name.to_owned(),
            arguments: json!({}),
        }
    }

    fn enabled_interceptor() -> PlanModeInterceptor {
        PlanModeInterceptor::new(PlanMode {
            enabled: true,
            ..PlanMode::default()
        })
    }

    #[tokio::test]
    async fn disabled_mode_allows_every_tool_without_counting_calls() {
        let interceptor = PlanModeInterceptor::new(PlanMode::default());
        let session_id = SessionId::generate();
        interceptor
            .before_tool_call(&call("write_file"), &session_id)
            .await
            .unwrap();
        interceptor
            .before_tool_call(&call("mcp__unknown"), &session_id)
            .await
            .unwrap();
        assert_eq!(interceptor.tool_calls(), 0);
    }

    #[tokio::test]
    async fn disabled_mode_leaves_compatibility_hooks_open() {
        let interceptor = PlanModeInterceptor::new(PlanMode::default());
        interceptor.before_tool(&call("write_file")).await.unwrap();
        interceptor.before_call(&call("write_file")).await.unwrap();
        assert_eq!(interceptor.tool_calls(), 0);
    }

    #[tokio::test]
    async fn enabled_mode_allows_only_strictly_read_only_builtins() {
        let interceptor = enabled_interceptor();
        let session_id = SessionId::generate();
        for name in [
            "read_file",
            "search_files",
            "web_search",
            "web_fetch",
            "session_search",
            "skill_view",
        ] {
            interceptor
                .before_tool_call(&call(name), &session_id)
                .await
                .unwrap();
        }
        assert!(!interceptor.mode.allowed_read_only_tools.contains("memory"));
        assert!(!interceptor.mode.allowed_read_only_tools.contains("todo"));
        assert!(!interceptor.mode.allowed_read_only_tools.contains("skills"));
    }

    #[tokio::test]
    async fn enabled_mode_fails_closed_for_mutating_and_unknown_tools() {
        let interceptor = enabled_interceptor();
        let session_id = SessionId::generate();
        for name in [
            "write_file",
            "patch_file",
            "terminal",
            "code_execution",
            "delegate_task",
            "memory",
            "todo",
            "skills",
            "mcp__read_file",
        ] {
            let error = interceptor
                .before_tool_call(&call(name), &session_id)
                .await
                .unwrap_err();
            assert!(
                matches!(
                    error,
                    HermesError::Security(message)
                        if message == "tool is blocked in read-only plan mode"
                ),
                "tool={name}"
            );
        }
        assert_eq!(interceptor.tool_calls(), 0);
    }

    #[tokio::test]
    async fn enabled_mode_evaluates_upstream_aliases_by_canonical_name() {
        let interceptor = enabled_interceptor();
        let session_id = SessionId::generate();
        // `web_extract` is read-only through its canonical `web_fetch` target,
        // and the allowlist itself is never expanded with alias names.
        interceptor
            .before_tool_call(&call("web_extract"), &session_id)
            .await
            .unwrap();
        assert!(
            !interceptor
                .mode
                .allowed_read_only_tools
                .contains("web_extract")
        );
        assert!(
            interceptor
                .mode
                .allowed_read_only_tools
                .contains("web_fetch")
        );
        for name in [
            "patch",
            "execute_code",
            "skill_manage",
            "skills_list",
            "cronjob_manage",
            "todo_list",
            "image_generate",
            "video_generate",
            "text_to_speech",
        ] {
            let error = interceptor
                .before_tool_call(&call(name), &session_id)
                .await
                .unwrap_err();
            assert!(
                matches!(
                    error,
                    HermesError::Security(message)
                        if message == "tool is blocked in read-only plan mode"
                ),
                "tool={name}"
            );
        }
        assert_eq!(interceptor.tool_calls(), 1);
    }

    #[tokio::test]
    async fn allowed_call_limit_rejects_the_next_call() {
        let interceptor = PlanModeInterceptor::new(PlanMode {
            enabled: true,
            max_tool_calls: 2,
            ..PlanMode::default()
        });
        let session_id = SessionId::generate();
        for _ in 0..2 {
            interceptor
                .before_tool_call(&call("read_file"), &session_id)
                .await
                .unwrap();
        }
        let error = interceptor
            .before_tool_call(&call("read_file"), &session_id)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)));
        assert_eq!(interceptor.tool_calls(), 2);
    }

    #[test]
    fn call_limit_is_clamped_to_a_finite_range() {
        let minimum = PlanModeInterceptor::new(PlanMode {
            max_tool_calls: 0,
            ..PlanMode::default()
        });
        let maximum = PlanModeInterceptor::new(PlanMode {
            max_tool_calls: usize::MAX,
            ..PlanMode::default()
        });
        assert_eq!(minimum.mode.max_tool_calls, 0);
        assert_eq!(maximum.mode.max_tool_calls, 256);
    }

    #[tokio::test]
    async fn zero_call_limit_denies_every_allowlisted_tool() {
        let interceptor = PlanModeInterceptor::new(PlanMode {
            enabled: true,
            max_tool_calls: 0,
            ..PlanMode::default()
        });
        let session_id = SessionId::generate();
        let error = interceptor
            .before_tool_call(&call("read_file"), &session_id)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)));
        assert_eq!(interceptor.tool_calls(), 0);
    }

    #[tokio::test]
    async fn compatibility_hooks_fail_closed_without_a_session_id() {
        let interceptor = enabled_interceptor();
        for result in [
            interceptor.before_tool(&call("read_file")).await,
            interceptor.before_call(&call("read_file")).await,
        ] {
            let error = result.unwrap_err();
            assert!(matches!(
                error,
                HermesError::Security(message)
                    if message == "before_tool_call with session_id is required"
            ));
        }
        // The fail-closed compatibility hooks consume no admission budget.
        assert_eq!(interceptor.tool_calls(), 0);
    }

    #[tokio::test]
    async fn compatibility_hooks_enforce_the_read_only_allowlist() {
        let interceptor = enabled_interceptor();
        for result in [
            interceptor.before_tool(&call("write_file")).await,
            interceptor.before_call(&call("patch")).await,
            interceptor.before_call(&call("terminal")).await,
        ] {
            let error = result.unwrap_err();
            assert!(
                matches!(
                    error,
                    HermesError::Security(message)
                        if message == "tool is blocked in read-only plan mode"
                ),
                "compatibility hooks must screen the allowlist before refusing"
            );
        }
        assert_eq!(interceptor.tool_calls(), 0);
    }

    #[tokio::test]
    async fn compatibility_hooks_neither_admit_nor_charge_a_session_budget() {
        let interceptor = PlanModeInterceptor::new(PlanMode {
            enabled: true,
            max_tool_calls: 1,
            ..PlanMode::default()
        });
        let session_id = SessionId::generate();

        // The session-less path refuses an allowlisted tool, so it can never
        // admit an uncharged call: it neither consumes nor widens the budget.
        for _ in 0..3 {
            assert!(interceptor.before_tool(&call("read_file")).await.is_err());
            assert!(interceptor.before_call(&call("read_file")).await.is_err());
        }
        assert_eq!(interceptor.tool_calls(), 0);

        // The session-aware path still owns the single remaining admission,
        // which proves the compatibility path never charged it twice.
        interceptor
            .before_tool_call(&call("read_file"), &session_id)
            .await
            .unwrap();
        assert_eq!(interceptor.tool_calls(), 1);
        assert_eq!(interceptor.tool_calls_for_session(&session_id), 1);
        assert!(
            interceptor
                .before_tool_call(&call("read_file"), &session_id)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn session_budgets_are_isolated_per_session() {
        let interceptor = PlanModeInterceptor::new(PlanMode {
            enabled: true,
            max_tool_calls: 1,
            ..PlanMode::default()
        });
        let first = SessionId::generate();
        let second = SessionId::generate();

        interceptor
            .before_tool_call(&call("read_file"), &first)
            .await
            .unwrap();
        assert!(
            interceptor
                .before_tool_call(&call("read_file"), &first)
                .await
                .is_err(),
            "the first session exhausts its own budget"
        );

        // A shared interceptor must not carry one session's exhausted budget
        // into an unrelated session.
        interceptor
            .before_tool_call(&call("search_files"), &second)
            .await
            .unwrap();
        assert_eq!(interceptor.tool_calls_for_session(&first), 1);
        assert_eq!(interceptor.tool_calls_for_session(&second), 1);
        assert_eq!(interceptor.tool_calls(), 2);
    }

    #[tokio::test]
    async fn resetting_one_session_restores_only_its_budget() {
        let interceptor = PlanModeInterceptor::new(PlanMode {
            enabled: true,
            max_tool_calls: 1,
            ..PlanMode::default()
        });
        let first = SessionId::generate();
        let second = SessionId::generate();
        for session_id in [&first, &second] {
            interceptor
                .before_tool_call(&call("read_file"), session_id)
                .await
                .unwrap();
        }

        assert_eq!(interceptor.reset_session(&first), 1);
        assert_eq!(interceptor.tool_calls_for_session(&first), 0);
        assert_eq!(interceptor.tool_calls_for_session(&second), 1);
        assert_eq!(interceptor.reset_session(&first), 0);

        interceptor
            .before_tool_call(&call("read_file"), &first)
            .await
            .unwrap();
        assert!(
            interceptor
                .before_tool_call(&call("read_file"), &second)
                .await
                .is_err()
        );

        assert_eq!(interceptor.reset_sessions(), 2);
        assert_eq!(interceptor.tool_calls(), 0);
        for session_id in [&first, &second] {
            interceptor
                .before_tool_call(&call("read_file"), session_id)
                .await
                .unwrap();
        }
    }

    #[tokio::test]
    async fn session_budget_table_is_bounded_and_fails_closed() {
        let interceptor = PlanModeInterceptor::new(PlanMode {
            enabled: true,
            max_tool_calls: 1,
            ..PlanMode::default()
        });
        for _ in 0..MAX_TRACKED_SESSION_BUDGETS {
            interceptor
                .before_tool_call(&call("read_file"), &SessionId::generate())
                .await
                .unwrap();
        }
        let untracked = SessionId::generate();
        let error = interceptor
            .before_tool_call(&call("read_file"), &untracked)
            .await
            .unwrap_err();
        assert!(
            matches!(
                error,
                HermesError::Security(message) if message == BUDGET_TABLE_FULL_MESSAGE
            ),
            "a session that cannot be charged must be refused"
        );
        assert_eq!(interceptor.tool_calls_for_session(&untracked), 0);

        // Releasing one budget makes room for the untracked session again.
        assert_eq!(interceptor.reset_sessions(), MAX_TRACKED_SESSION_BUDGETS);
        interceptor
            .before_tool_call(&call("read_file"), &untracked)
            .await
            .unwrap();
        assert_eq!(interceptor.tool_calls_for_session(&untracked), 1);
    }

    #[test]
    fn default_mode_keeps_network_read_tools_for_compatibility() {
        let mode = PlanMode::default();
        for tool in NETWORK_READ_ONLY_TOOLS {
            assert!(
                mode.allowed_read_only_tools.contains(tool),
                "the historical default keeps {tool}"
            );
        }
        // The builder is a no-op when the tools are already admitted.
        let unchanged = PlanMode::default().allow_network_tools(true);
        assert_eq!(
            unchanged.allowed_read_only_tools,
            mode.allowed_read_only_tools
        );
    }

    #[tokio::test]
    async fn local_only_mode_refuses_network_read_tools() {
        let mode = PlanMode::local_only();
        for tool in NETWORK_READ_ONLY_TOOLS {
            assert!(!mode.allowed_read_only_tools.contains(tool), "{tool}");
        }
        assert!(mode.allowed_read_only_tools.contains("read_file"));
        assert!(mode.allowed_read_only_tools.contains("session_search"));
        assert!(!mode.enabled, "the default stays disabled");

        let interceptor = PlanModeInterceptor::new(PlanMode {
            enabled: true,
            ..PlanMode::local_only()
        });
        let session_id = SessionId::generate();
        for tool in NETWORK_READ_ONLY_TOOLS {
            let error = interceptor
                .before_tool_call(&call(tool), &session_id)
                .await
                .unwrap_err();
            assert!(
                matches!(
                    error,
                    HermesError::Security(message) if message == BLOCKED_MESSAGE
                ),
                "tool={tool}"
            );
        }
        // The alias resolves to the same removed canonical tool.
        assert!(
            interceptor
                .before_tool_call(&call("web_extract"), &session_id)
                .await
                .is_err()
        );
        interceptor
            .before_tool_call(&call("read_file"), &session_id)
            .await
            .unwrap();

        let restored = PlanMode {
            enabled: true,
            ..PlanMode::local_only().allow_network_tools(true)
        };
        let interceptor = PlanModeInterceptor::new(restored);
        for tool in NETWORK_READ_ONLY_TOOLS {
            interceptor
                .before_tool_call(&call(tool), &session_id)
                .await
                .unwrap();
        }
    }
}
