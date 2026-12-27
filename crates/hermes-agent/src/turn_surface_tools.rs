//! Request-only tool definitions added by the surface one turn was submitted from.
//!
//! A HUD turn advertises the already enabled, deferred `computer_use`
//! definition directly instead of leaving it behind Tool Search. The addition
//! never edits the session's own tools or saved pin, and it is appended last so
//! repeated HUD turns send identical bytes. Binding consumes the submitted
//! turn's mark; unmarked runs and app-window turns stay unchanged.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::collections::BTreeSet;

use hermes_providers::types::ToolDefinition;
use hermes_tools::deferred::TOOL_CALL_NAME;

/// Tool made directly visible to a HUD turn when enabled and deferred.
pub const HUD_TOOL_NAME: &str = "computer_use";

/// Per-turn surface-tool state; defaults mean no HUD turn.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TurnSurfaceTools {
    hud_turn_pending: bool,
    hud_turn: bool,
    added: Vec<ToolDefinition>,
}

impl TurnSurfaceTools {
    /// Whether the next submitted turn is marked as a HUD turn.
    #[must_use]
    pub const fn hud_turn_pending(&self) -> bool {
        self.hud_turn_pending
    }

    /// Whether the current bound turn is a HUD turn.
    #[must_use]
    pub const fn is_hud_turn(&self) -> bool {
        self.hud_turn
    }

    /// Definitions this bound turn adds to provider requests.
    #[must_use]
    pub fn added(&self) -> &[ToolDefinition] {
        &self.added
    }

    /// Mark whether the next submitted turn came from the HUD.
    pub fn mark_hud_turn(&mut self, hud: bool) {
        self.hud_turn_pending = hud;
    }

    /// Consume the pending mark in the turn prologue.
    pub fn bind_turn_tools(&mut self, definitions: Vec<ToolDefinition>) {
        let hud = self.hud_turn_pending;
        self.hud_turn = hud;
        self.hud_turn_pending = false;
        self.added = if hud { definitions } else { Vec::new() };
    }

    /// Follow a mid-turn compaction rebuild; app turns never inherit additions.
    pub fn rebind_turn_tools(&mut self, definitions: Vec<ToolDefinition>) {
        if self.hud_turn {
            self.added = definitions;
        }
    }

    /// The tools this bound turn's requests send: `own` unchanged unless a
    /// missing definition is appended last.
    #[must_use]
    pub fn request_tools<'a>(&self, own: &'a [ToolDefinition]) -> Cow<'a, [ToolDefinition]> {
        if self.added.is_empty() {
            return Cow::Borrowed(own);
        }
        let present: BTreeSet<&str> = own.iter().map(|tool| tool.name.as_str()).collect();
        let missing: Vec<ToolDefinition> = self
            .added
            .iter()
            .filter(|tool| !present.contains(tool.name.as_str()))
            .cloned()
            .collect();
        if missing.is_empty() {
            return Cow::Borrowed(own);
        }
        let mut requested = Vec::with_capacity(own.len().saturating_add(missing.len()));
        requested.extend(own.iter().cloned());
        requested.extend(missing);
        Cow::Owned(requested)
    }

    /// Names the model may call directly on this bound turn.
    #[must_use]
    pub fn request_tool_names<'a>(&self, own: &'a BTreeSet<String>) -> Cow<'a, BTreeSet<String>> {
        if self.added.is_empty() {
            return Cow::Borrowed(own);
        }
        let mut names = own.clone();
        names.extend(self.added.iter().map(|tool| tool.name.clone()));
        Cow::Owned(names)
    }
}

/// Names in a definition slice.
#[must_use]
pub fn definition_names(definitions: &[ToolDefinition]) -> BTreeSet<String> {
    definitions.iter().map(|tool| tool.name.clone()).collect()
}

/// Select the deferred HUD tool only when `tool_call` is direct, the tool is
/// not already direct, and the candidate set names it unambiguously.
#[must_use]
pub fn hud_definitions(
    own: &[ToolDefinition],
    deferred_candidates: &[ToolDefinition],
) -> Vec<ToolDefinition> {
    let direct: BTreeSet<&str> = own.iter().map(|tool| tool.name.as_str()).collect();
    if direct.contains(HUD_TOOL_NAME) || !direct.contains(TOOL_CALL_NAME) {
        return Vec::new();
    }
    let mut found = deferred_candidates
        .iter()
        .filter(|tool| tool.name == HUD_TOOL_NAME);
    let Some(definition) = found.next().cloned() else {
        return Vec::new();
    };
    if found.next().is_some() {
        return Vec::new();
    }
    vec![definition]
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::Arc;

    use hermes_core::{HermesConfig, HermesHome, SessionId, ToolsetsConfig};
    use hermes_security::ApprovalEngine;
    use hermes_storage::StateStore;
    use hermes_tools::deferred::{DeferredToolCatalog, ToolCallTool};
    use hermes_tools::registry::ToolRegistry;
    use hermes_tools::trait_def::{Tool, ToolContext, ToolResult};
    use serde_json::{Value, json};
    use tempfile::tempdir;

    use super::*;
    use crate::{AIAgent, AgentConfig, TurnExecutionContext};

    fn definition(name: &str) -> ToolDefinition {
        ToolDefinition {
            name: name.to_owned(),
            description: format!("{name} test definition"),
            parameters: json!({"type": "object"}),
        }
    }

    struct SurfaceTool(&'static str, &'static str, &'static str);

    #[async_trait::async_trait]
    impl Tool for SurfaceTool {
        fn name(&self) -> &str {
            self.0
        }

        fn description(&self) -> &str {
            self.2
        }

        fn toolset(&self) -> &str {
            self.1
        }

        fn parameters_schema(&self) -> Value {
            json!({"type": "object"})
        }

        async fn execute(
            &self,
            _args: Value,
            _ctx: &ToolContext,
        ) -> hermes_core::HermesResult<ToolResult> {
            Ok(ToolResult::ok("surface test"))
        }
    }

    fn registry_with_deferred_computer_use_description(
        description: &'static str,
    ) -> Arc<ToolRegistry> {
        let mut deferred = ToolRegistry::new();
        deferred.register(Arc::new(SurfaceTool(
            HUD_TOOL_NAME,
            HUD_TOOL_NAME,
            description,
        )));
        let catalog = Arc::new(DeferredToolCatalog::new(Arc::new(deferred)));
        let approval = ApprovalEngine::new(hermes_core::ApprovalConfig::default()).unwrap();
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(SurfaceTool(
            HUD_TOOL_NAME,
            HUD_TOOL_NAME,
            description,
        )));
        registry.register(Arc::new(SurfaceTool(
            "read_file",
            "filesystem",
            "read a file",
        )));
        registry.register(Arc::new(ToolCallTool::new(catalog, approval)));
        Arc::new(registry)
    }

    fn registry_with_deferred_computer_use() -> Arc<ToolRegistry> {
        registry_with_deferred_computer_use_description("surface test tool")
    }

    fn agent_with_registry(
        registry: Arc<ToolRegistry>,
        toolsets: ToolsetsConfig,
    ) -> (AIAgent, tempfile::TempDir) {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let agent = AIAgent::new_scripted(
            AgentConfig {
                config: HermesConfig {
                    toolsets,
                    ..HermesConfig::default()
                },
                context_window: 128_000,
                workspace_root: workspace,
                home,
            },
            Arc::new(StateStore::open_in_memory().unwrap()),
            Vec::new(),
        )
        .unwrap();
        agent.reload_tools(registry, false).unwrap();
        (agent, directory)
    }

    fn names(tools: &[ToolDefinition]) -> Vec<&str> {
        tools.iter().map(|tool| tool.name.as_str()).collect()
    }

    #[test]
    fn hud_definitions_bind_only_behind_the_bridge_and_survive_rebind() {
        let tool_call = definition(TOOL_CALL_NAME);
        let computer_use = definition(HUD_TOOL_NAME);
        let own = vec![definition("read_file"), tool_call.clone()];
        assert_eq!(
            hud_definitions(
                std::slice::from_ref(&tool_call),
                std::slice::from_ref(&computer_use)
            ),
            vec![computer_use.clone()]
        );
        for direct in [
            vec![tool_call.clone(), computer_use.clone()],
            vec![definition("read_file")],
        ] {
            assert_eq!(
                hud_definitions(&direct, std::slice::from_ref(&computer_use)),
                []
            );
        }
        assert_eq!(
            hud_definitions(
                std::slice::from_ref(&tool_call),
                &[computer_use.clone(), computer_use.clone()]
            ),
            []
        );

        let mut state = TurnSurfaceTools::default();
        assert!(matches!(state.request_tools(&own), Cow::Borrowed(_)));
        state.mark_hud_turn(true);
        state.bind_turn_tools(Vec::new());
        assert!(state.is_hud_turn() && matches!(state.request_tools(&own), Cow::Borrowed(_)));
        state.rebind_turn_tools(vec![computer_use.clone()]);
        assert_eq!(
            names(&state.request_tools(&own)),
            vec!["read_file", "tool_call", "computer_use"]
        );
        assert!(
            state
                .request_tool_names(&BTreeSet::from(["read_file".to_owned()]))
                .contains(HUD_TOOL_NAME)
        );

        let mut app = TurnSurfaceTools::default();
        app.bind_turn_tools(Vec::new());
        app.rebind_turn_tools(vec![computer_use]);
        assert!(matches!(app.request_tools(&own), Cow::Borrowed(_)));

        let voice_hud = TurnExecutionContext::default()
            .with_surface(Some("voice-live".to_owned()))
            .with_hud_origin(true);
        assert!(voice_hud.submitted_from_hud().unwrap());
        let stray = TurnExecutionContext::default()
            .with_surface(Some("desktop".to_owned()))
            .with_hud_origin(true);
        assert!(stray.submitted_from_hud().is_err());
    }

    #[test]
    fn agent_sends_computer_use_direct_only_for_a_marked_hud_turn() {
        let (agent, _directory) = agent_with_registry(
            registry_with_deferred_computer_use(),
            ToolsetsConfig::default(),
        );
        let session = SessionId("hud-turn".to_owned());
        agent.bind_turn_tools(&session);
        let window = agent.request_tools(&session);
        assert!(!names(&window).contains(&HUD_TOOL_NAME));
        assert!(names(&window).contains(&TOOL_CALL_NAME));

        agent.mark_hud_turn(&session, true);
        assert_eq!(
            agent.pending_turn_tool_names(&session),
            BTreeSet::from([HUD_TOOL_NAME.to_owned()])
        );
        agent.bind_turn_tools(&session);
        assert!(agent.pending_turn_tool_names(&session).is_empty());
        let hud = agent.request_tools(&session);
        assert_eq!(hud[..hud.len() - 1], window[..]);
        assert_eq!(
            hud.last().map(|tool| tool.name.as_str()),
            Some(HUD_TOOL_NAME)
        );
        agent.mark_hud_turn(&session, true);
        agent.bind_turn_tools(&session);
        assert_eq!(agent.request_tools(&session), hud);

        agent.mark_hud_turn(&session, false);
        agent.bind_turn_tools(&session);
        assert_eq!(agent.request_tools(&session), window);
    }

    #[test]
    fn reload_tools_refreshes_a_bound_hud_addition_schema_and_bridge() {
        let (agent, _directory) = agent_with_registry(
            registry_with_deferred_computer_use_description("first schema"),
            ToolsetsConfig::default(),
        );
        let session = SessionId("hud-reload".to_owned());
        agent.mark_hud_turn(&session, true);
        agent.bind_turn_tools(&session);
        let before = agent.request_tools(&session);
        assert_eq!(
            before
                .last()
                .map(|tool| (tool.name.as_str(), tool.description.as_str())),
            Some((HUD_TOOL_NAME, "first schema"))
        );

        agent
            .reload_tools(
                registry_with_deferred_computer_use_description("second schema"),
                false,
            )
            .unwrap();
        let refreshed = agent.request_tools(&session);
        assert_eq!(
            refreshed
                .last()
                .map(|tool| (tool.name.as_str(), tool.description.as_str())),
            Some((HUD_TOOL_NAME, "second schema"))
        );

        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(SurfaceTool(
            "read_file",
            "filesystem",
            "read a file",
        )));
        agent.reload_tools(Arc::new(registry), false).unwrap();
        let after = agent.request_tools(&session);
        assert_eq!(names(&after), vec!["read_file"]);
    }

    #[test]
    fn hud_turn_never_restores_an_explicitly_disabled_toolset() {
        let disabled = ToolsetsConfig {
            enabled: Vec::new(),
            disabled: vec![HUD_TOOL_NAME.to_owned()],
        };
        let (agent, _directory) =
            agent_with_registry(registry_with_deferred_computer_use(), disabled);
        let session = SessionId("hud-disabled".to_owned());
        agent.bind_turn_tools(&session);
        let window = agent.request_tools(&session);
        agent.mark_hud_turn(&session, true);
        assert!(agent.pending_turn_tool_names(&session).is_empty());
        agent.bind_turn_tools(&session);
        assert_eq!(agent.request_tools(&session), window);
        assert!(!names(&window).contains(&HUD_TOOL_NAME));
    }
}
