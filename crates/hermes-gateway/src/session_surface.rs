//! Per-turn reply surface carried through canonical admission.
//!
//! A surface is a fact about ONE turn, never about the session: the same
//! session alternates between the app window, the floating HUD, and a spoken
//! delegation. It is committed with the admission row and reaches the model
//! as a note on the user message, so the persisted user row stays the words
//! the user typed and the frozen system prompt stays untouched.
//!
//! The gateway and the TUI both build the note through [`agent_surface_note`],
//! so deferred tools are counted the same way on both paths: tool search
//! defers the desktop tools by default, and they stay callable through the
//! `tool_call` bridge, which the HUD note must count and name.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use hermes_agent::prompt::hud_surface_note;

/// Surface label of the desktop's floating HUD.
pub const HUD_SURFACE: &str = "hud";

/// Surface label of a live spoken delegation.
pub const VOICE_LIVE_SURFACE: &str = "voice-live";

/// Session sources on this machine whose local desktop UI may claim HUD surfaces.
pub const HUD_TRUSTED_SESSION_SOURCES: &[&str] = &["desktop", "gui", "local"];

/// Whether a session's stored source is a trusted local desktop surface.
///
/// The gateway accepts HUD and live-voice surface fields only on a trusted
/// local desktop transport and a session created on a local desktop source, so
/// webapp, messaging, and remote callers cannot spoof HUD visibility.
#[must_use]
pub fn session_allows_hud_surface(platform: &str) -> bool {
    let platform = platform.trim();
    HUD_TRUSTED_SESSION_SOURCES
        .iter()
        .any(|source| platform.eq_ignore_ascii_case(source))
}

/// Note prepended to the model-bound message when the user interrupted the
/// previous spoken reply before it finished (barge-in).
pub const SPEECH_INTERRUPTED_NOTE: &str =
    "[Note: the user interrupted your previous spoken reply before it finished.]";

/// Stable name of the deferred tool invocation meta-tool.
pub const TOOL_CALL_NAME: &str = "tool_call";

/// Per-turn note prepended to the model input when a turn arrives from a live
/// voice layer. Same seam as the HUD note: the model-bound message, never the
/// byte-stable system prompt.
pub const VOICE_LIVE_TURN_NOTE: &str = "[Note: this message is a delegation from a live spoken \
conversation. The text is a voice transcript (it may contain mis-hearings, hesitations and later \
corrections; use the latest intent). Your reply will be spoken aloud: answer in plain \
conversational sentences, start with the answer itself, keep it short (a few sentences unless the \
user asked for detail), no markdown, no lists, no code blocks, no URLs or file paths read out. \
Say each number once with one unit system (\"about 8 degrees\", not both Celsius and Fahrenheit). \
Do the work with your tools as usual (a question you can answer from what you know needs none); \
only the final facts need to be spoken. Do not claim an action succeeded before it actually did.]";

/// The per-turn surface facts committed with an admission.
///
/// A surface is a fact about one turn, never about the session: the same
/// session alternates between the app window, the floating HUD, and a spoken
/// delegation. A `None` surface is the plain app window, which carries no
/// note.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CommittedSurface {
    /// Committed surface label of this turn, or `None` for the plain app
    /// window.
    pub surface: Option<String>,
    /// Whether the user interrupted the previous spoken reply before it
    /// finished, which prepends the barge-in note.
    pub speech_interrupted: bool,
    /// Recent spoken transcript of a live-voice delegation, carried by the
    /// voice-live note.
    pub voice_context: Option<String>,
    /// Whether a `voice-live` delegation was spoken while the HUD was open.
    pub hud_origin: bool,
}

impl CommittedSurface {
    /// Committed surface for the desktop's floating HUD.
    #[must_use]
    pub fn hud() -> Self {
        Self {
            surface: Some(HUD_SURFACE.to_owned()),
            ..Self::default()
        }
    }
}

/// The tool names an agent can call, split the way the gateway and the TUI
/// count them.
///
/// Tool search defers the desktop tools by default: they are absent from the
/// direct surface but stay callable through the `tool_call` bridge, so the
/// HUD note counts them and names the bridge.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AgentSurfaceTools {
    /// Tool names the agent can call directly.
    pub direct: BTreeSet<String>,
    /// Tool names the session reaches only through the `tool_call` bridge.
    pub deferred: BTreeSet<String>,
}

impl AgentSurfaceTools {
    /// Build the tool surface from its direct and deferred tool names.
    #[must_use]
    pub fn new(direct: BTreeSet<String>, deferred: BTreeSet<String>) -> Self {
        Self { direct, deferred }
    }
}

/// The spoken-delegation contract for a live-voice turn, plus the recent
/// spoken exchange the delegation refers to when the client sent one (the
/// user's last words alone are often "yes" or "Thursday, not Friday").
#[must_use]
pub fn voice_live_turn_note(context: &str) -> String {
    let context = context.trim();
    if context.is_empty() {
        VOICE_LIVE_TURN_NOTE.to_owned()
    } else {
        format!("{VOICE_LIVE_TURN_NOTE}\n[Recent spoken conversation, newest last:\n{context}]")
    }
}

/// The model-bound note for a committed surface (`""` for the plain app
/// window): barge-in first, then the HUD read-the-window-below prior or the
/// spoken-delegation contract.
#[must_use]
pub fn surface_note(
    committed: &CommittedSurface,
    direct_tools: &BTreeSet<String>,
    deferred_tools: &BTreeSet<String>,
) -> String {
    let mut notes: Vec<String> = Vec::new();
    if committed.speech_interrupted {
        notes.push(SPEECH_INTERRUPTED_NOTE.to_owned());
    }
    match committed.surface.as_deref() {
        Some(surface) if surface == HUD_SURFACE => {
            notes.push(hud_surface_note(direct_tools, deferred_tools));
        }
        Some(surface) if surface == VOICE_LIVE_SURFACE => {
            notes.push(voice_live_turn_note(
                committed.voice_context.as_deref().unwrap_or(""),
            ));
        }
        _ => {}
    }
    notes
        .into_iter()
        .filter(|note| !note.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// The note for a surface, gated on the tools this agent can call. The
/// gateway and the TUI both build it here, so they count the same tools.
///
/// Tool search defers the desktop tools by default; they stay callable
/// through the `tool_call` bridge, so the HUD note counts them and names the
/// bridge only when the bridge itself is one of the direct tools.
#[must_use]
pub fn agent_surface_note(committed: &CommittedSurface, tools: &AgentSurfaceTools) -> String {
    let no_deferred_tools = BTreeSet::new();
    let deferred = if committed.surface.as_deref() == Some(HUD_SURFACE)
        && tools.direct.contains(TOOL_CALL_NAME)
    {
        &tools.deferred
    } else {
        &no_deferred_tools
    };
    surface_note(committed, &tools.direct, deferred)
}

/// The note for a surface, gated on the tools `agent` exposes directly and the
/// deferred tools reachable through its live `tool_call` bridge catalog.
///
/// The gateway reads the agent's live registry here, so a note sentence fires
/// only for a tool the agent can actually call, and deferred desktop tools
/// count the same way as on the TUI path. `extra_deferred` carries any
/// caller-supplied deferred names and is unioned with the live catalog.
#[must_use]
pub fn agent_surface_note_for_agent(
    committed: &CommittedSurface,
    agent: &hermes_agent::AIAgent,
    extra_deferred: &BTreeSet<String>,
) -> String {
    let mut deferred = agent.deferred_tool_names();
    deferred.extend(extra_deferred.iter().cloned());
    agent_surface_note(
        committed,
        &AgentSurfaceTools::new(agent.direct_tool_names(), deferred),
    )
}

/// Attach a committed surface and its note to `execution_context`.
///
/// The committed surface label, HUD origin, and HUD classification ride the
/// turn context so the agent prologue can bind request-only surface tools. A
/// non-empty note rides the turn's model-bound user message; the persisted
/// user row and the byte-stable system prompt stay untouched. Deferred tools
/// come from the agent's live `tool_call` bridge catalog, unioned with any
/// caller-supplied `extra_deferred` names.
#[must_use]
pub fn apply_committed_surface(
    execution_context: hermes_agent::TurnExecutionContext,
    committed: &CommittedSurface,
    agent: &hermes_agent::AIAgent,
    extra_deferred: &BTreeSet<String>,
) -> hermes_agent::TurnExecutionContext {
    if committed == &CommittedSurface::default() {
        return execution_context;
    }
    let surface = committed.surface.clone();
    let hud_origin = committed.hud_origin;
    let hud_turn = surface.as_deref() == Some(HUD_SURFACE)
        || (surface.as_deref() == Some(VOICE_LIVE_SURFACE) && hud_origin);
    let mut execution_context = execution_context
        .with_surface(surface)
        .with_hud_turn(hud_turn)
        .with_hud_origin(hud_origin);
    let note = agent_surface_note_for_agent(committed, agent, extra_deferred);
    if !note.is_empty() {
        execution_context = execution_context.with_surface_note(Some(note));
    }
    execution_context
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::Arc;

    use hermes_agent::{AIAgent, AgentConfig, TurnExecutionContext};
    use hermes_core::{HermesConfig, HermesHome, SessionId};
    use hermes_storage::StateStore;
    use hermes_tools::{DeferredToolCatalog, ToolCallTool, ToolRegistry};

    use super::*;
    use crate::server::GatewayAgent;

    fn names(items: &[&str]) -> BTreeSet<String> {
        items
            .iter()
            .map(|item| (*item).to_owned())
            .collect::<BTreeSet<String>>()
    }

    fn hud_committed() -> CommittedSurface {
        CommittedSurface {
            surface: Some(HUD_SURFACE.to_owned()),
            ..CommittedSurface::default()
        }
    }

    #[test]
    fn hud_note_counts_desktop_tools_deferred_behind_tool_call() {
        let committed = hud_committed();
        let tools = AgentSurfaceTools::new(names(&["tool_call"]), names(&["read_window_below"]));
        let note = agent_surface_note(&committed, &tools);
        assert!(note.contains("read_window_below"), "{note}");
        assert!(note.contains("through the tool_call bridge"), "{note}");
    }

    #[test]
    fn deferred_tools_stay_withheld_without_the_tool_call_bridge() {
        let committed = hud_committed();
        let tools = AgentSurfaceTools::new(names(&["tool_search"]), names(&["read_window_below"]));
        assert_eq!(agent_surface_note(&committed, &tools), "");
    }

    #[test]
    fn barge_in_note_precedes_the_hud_note() {
        let committed = CommittedSurface {
            surface: Some(HUD_SURFACE.to_owned()),
            speech_interrupted: true,
            ..CommittedSurface::default()
        };
        let note = surface_note(&committed, &names(&["read_window_below"]), &BTreeSet::new());
        assert!(note.starts_with(SPEECH_INTERRUPTED_NOTE), "{note}");
        let interrupted_at = note.find(SPEECH_INTERRUPTED_NOTE).unwrap();
        let hud_at = note.find("read_window_below identifies that app").unwrap();
        assert!(interrupted_at < hud_at, "{note}");
    }

    #[test]
    fn a_direct_anchor_tool_never_names_the_bridge() {
        let committed = hud_committed();
        let tools = AgentSurfaceTools::new(names(&["read_window_below"]), BTreeSet::new());
        let note = agent_surface_note(&committed, &tools);
        assert!(!note.contains("tool_call bridge"), "{note}");
        assert!(
            note.contains("read_window_below identifies that app"),
            "{note}"
        );
    }

    #[test]
    fn browser_preference_names_only_the_surface_this_agent_has() {
        for own in ["browser_exec", "browser_navigate", "desktop_preview"] {
            let note = hud_surface_note(["tool_call", "read_window_below", "computer_use"], [own]);
            assert!(
                note.contains(&format!("rather than opening yours with {own}.")),
                "{note}"
            );
        }
    }

    #[test]
    fn browser_preference_names_camofox_alongside_the_preview_pane() {
        let note = hud_surface_note(
            [
                "read_window_below",
                "computer_use",
                "browser_navigate",
                "desktop_preview",
            ],
            BTreeSet::<&str>::new(),
        );
        assert!(
            note.contains("rather than opening yours with browser_navigate or desktop_preview."),
            "{note}"
        );
    }

    #[test]
    fn browser_preference_fires_for_the_core_browser_with_the_preview_pane() {
        let note = hud_surface_note(
            [
                "read_window_below",
                "computer_use",
                "browser_exec",
                "desktop_preview",
            ],
            BTreeSet::<&str>::new(),
        );
        assert!(
            note.contains("driving the user's browser rather than opening yours with browser_exec or desktop_preview."),
            "{note}"
        );
    }

    #[test]
    fn voice_live_delegation_carries_its_spoken_contract() {
        let committed = CommittedSurface {
            surface: Some(VOICE_LIVE_SURFACE.to_owned()),
            voice_context: Some("the user asked which day, and corrected the day".to_owned()),
            ..CommittedSurface::default()
        };
        let note = surface_note(&committed, &BTreeSet::new(), &BTreeSet::new());
        assert!(
            note.starts_with(
                "[Note: this message is a delegation from a live spoken conversation."
            ),
            "{note}"
        );
        assert!(
            note.contains("[Recent spoken conversation, newest last:\nthe user asked which day, and corrected the day]"),
            "{note}"
        );
    }

    #[test]
    fn only_the_hud_surface_counts_deferred_tools() {
        let committed = CommittedSurface {
            surface: Some(VOICE_LIVE_SURFACE.to_owned()),
            voice_context: Some("hello".to_owned()),
            ..CommittedSurface::default()
        };
        let tools = AgentSurfaceTools::new(names(&[TOOL_CALL_NAME]), names(&["read_window_below"]));
        let note = agent_surface_note(&committed, &tools);
        assert!(!note.contains("tool_call bridge"), "{note}");
        assert!(
            note.contains("delegation from a live spoken conversation"),
            "{note}"
        );
    }

    #[test]
    fn a_plain_app_window_carries_no_note() {
        let committed = CommittedSurface::default();
        let tools = AgentSurfaceTools::new(names(&["read_window_below"]), BTreeSet::new());
        assert_eq!(surface_note(&committed, &tools.direct, &tools.deferred), "");
    }

    /// A registry-only tool: the surface-note tests register these to gate
    /// notes on an agent's real direct tool names; none ever executes.
    struct SurfaceTestTool(&'static str);

    #[async_trait::async_trait]
    impl hermes_tools::Tool for SurfaceTestTool {
        fn name(&self) -> &str {
            self.0
        }

        fn description(&self) -> &'static str {
            "surface-note test tool"
        }

        fn toolset(&self) -> &'static str {
            "core"
        }

        fn parameters_schema(&self) -> serde_json::Value {
            serde_json::json!({ "type": "object" })
        }

        async fn execute(
            &self,
            _args: serde_json::Value,
            _ctx: &hermes_tools::ToolContext,
        ) -> hermes_core::HermesResult<hermes_tools::ToolResult> {
            Err(hermes_core::HermesError::Validation(
                "the surface test tool never executes".to_owned(),
            ))
        }
    }

    fn surface_test_agent_with_registry(registry: ToolRegistry) -> (AIAgent, tempfile::TempDir) {
        let directory = tempfile::tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let agent = AIAgent::new_scripted(
            AgentConfig {
                config: HermesConfig::default(),
                context_window: 128_000,
                workspace_root: workspace,
                home,
            },
            Arc::new(StateStore::open_in_memory().unwrap()),
            Vec::new(),
        )
        .unwrap();
        agent.reload_tools(Arc::new(registry), false).unwrap();
        (agent, directory)
    }

    fn surface_test_agent(tool_names: &[&'static str]) -> (AIAgent, tempfile::TempDir) {
        let mut registry = ToolRegistry::new();
        for &name in tool_names {
            registry.register(Arc::new(SurfaceTestTool(name)));
        }
        surface_test_agent_with_registry(registry)
    }

    #[test]
    fn apply_committed_surface_populates_the_execution_context_note() {
        let (agent, _directory) = surface_test_agent(&[TOOL_CALL_NAME, "read_window_below"]);
        assert_eq!(agent.direct_tool_names().len(), 2);
        let committed = hud_committed();
        let deferred = names(&["computer_use"]);
        let context = apply_committed_surface(
            TurnExecutionContext::default(),
            &committed,
            &agent,
            &deferred,
        );
        assert_eq!(context.surface.as_deref(), Some(HUD_SURFACE));
        assert!(context.hud_turn);
        assert!(!context.hud_origin);
        assert!(context.submitted_from_hud().unwrap());
        let note = context.surface_note.clone().unwrap();
        assert!(
            note.contains("read_window_below identifies that app"),
            "{note}"
        );
        assert!(
            note.contains("Call computer_use through the tool_call bridge"),
            "{note}"
        );
    }

    fn deferred_hud_agent() -> (AIAgent, tempfile::TempDir) {
        let mut deferred_registry = ToolRegistry::new();
        deferred_registry.register(Arc::new(SurfaceTestTool(hermes_agent::HUD_TOOL_NAME)));
        deferred_registry.register(Arc::new(SurfaceTestTool("read_window_below")));
        let catalog = Arc::new(DeferredToolCatalog::new(Arc::new(deferred_registry)));
        let approval =
            hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig::default()).unwrap();
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(SurfaceTestTool(hermes_agent::HUD_TOOL_NAME)));
        registry.register(Arc::new(SurfaceTestTool(TOOL_CALL_NAME)));
        registry.register(Arc::new(ToolCallTool::new(catalog, approval)));
        surface_test_agent_with_registry(registry)
    }

    #[test]
    fn apply_committed_surface_activates_turn_surface_tools_for_hud_and_voice_live_hud_origin() {
        let (agent, _directory) = deferred_hud_agent();
        let hud = apply_committed_surface(
            TurnExecutionContext::default(),
            &CommittedSurface::hud(),
            &agent,
            &BTreeSet::new(),
        );
        assert_eq!(hud.surface.as_deref(), Some(HUD_SURFACE));
        assert!(hud.hud_turn && !hud.hud_origin && hud.submitted_from_hud().unwrap());
        let hud_session = SessionId("hud-surface-end-to-end".to_owned());
        if hud.submitted_from_hud().unwrap() {
            agent.mark_hud_turn(&hud_session, true);
        }
        agent.bind_turn_tools(&hud_session);
        assert!(
            agent
                .request_tool_names(&hud_session)
                .contains(hermes_agent::HUD_TOOL_NAME)
        );

        let voice_live_hud = CommittedSurface {
            surface: Some(VOICE_LIVE_SURFACE.to_owned()),
            hud_origin: true,
            ..CommittedSurface::default()
        };
        let live = apply_committed_surface(
            TurnExecutionContext::default(),
            &voice_live_hud,
            &agent,
            &BTreeSet::new(),
        );
        assert_eq!(live.surface.as_deref(), Some(VOICE_LIVE_SURFACE));
        assert!(live.hud_origin && live.hud_turn && live.submitted_from_hud().unwrap());
        assert!(
            live.surface_note
                .as_deref()
                .unwrap()
                .contains("delegation from a live spoken conversation")
        );
        let live_session = SessionId("voice-live-hud-end-to-end".to_owned());
        if live.submitted_from_hud().unwrap() {
            agent.mark_hud_turn(&live_session, true);
        }
        agent.bind_turn_tools(&live_session);
        assert!(
            agent
                .request_tool_names(&live_session)
                .contains(hermes_agent::HUD_TOOL_NAME)
        );

        let voice_live_app = CommittedSurface {
            surface: Some(VOICE_LIVE_SURFACE.to_owned()),
            ..CommittedSurface::default()
        };
        let app = apply_committed_surface(
            TurnExecutionContext::default(),
            &voice_live_app,
            &agent,
            &BTreeSet::new(),
        );
        assert_eq!(app.surface.as_deref(), Some(VOICE_LIVE_SURFACE));
        assert!(!app.hud_origin && !app.hud_turn);
        assert!(!app.submitted_from_hud().unwrap());
        let app_session = SessionId("voice-live-app-end-to-end".to_owned());
        if app.submitted_from_hud().unwrap() {
            agent.mark_hud_turn(&app_session, true);
        }
        agent.bind_turn_tools(&app_session);
        assert!(
            !agent
                .request_tool_names(&app_session)
                .contains(hermes_agent::HUD_TOOL_NAME)
        );
    }

    #[test]
    fn apply_committed_surface_leaves_a_plain_window_context_untouched() {
        let (agent, _directory) = surface_test_agent(&["read_window_below"]);
        let context = apply_committed_surface(
            TurnExecutionContext::default(),
            &CommittedSurface::default(),
            &agent,
            &BTreeSet::new(),
        );
        assert_eq!(context.surface_note, None);
    }

    #[test]
    fn gateway_surface_note_reads_deferred_tools_from_live_tool_call_catalog() {
        let mut deferred_registry = ToolRegistry::new();
        for name in ["read_window_below", "computer_use", "desktop_preview"] {
            deferred_registry.register(Arc::new(SurfaceTestTool(name)));
        }
        let catalog = Arc::new(DeferredToolCatalog::new(Arc::new(deferred_registry)));
        let approval =
            hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig::default()).unwrap();
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(ToolCallTool::new(catalog, approval)));
        let (agent, _directory) = surface_test_agent_with_registry(registry);
        assert!(agent.deferred_tool_names().contains("read_window_below"));

        let context = GatewayAgent::apply_committed_surface(
            &agent,
            TurnExecutionContext::default(),
            &CommittedSurface::hud(),
            &BTreeSet::new(),
        );
        let note = context.surface_note.unwrap();
        for expected in [
            "read_window_below",
            "computer_use",
            "desktop_preview",
            "through the tool_call bridge",
        ] {
            assert!(note.contains(expected), "{note}");
        }
    }
}
