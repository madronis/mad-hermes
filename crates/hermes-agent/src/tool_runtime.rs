//! Atomic registry and memory-provider tool-surface ownership.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use hermes_core::{HermesError, HermesResult, ToolsetsConfig};
use hermes_providers::types::ToolDefinition;
use hermes_storage::{ToolPin, ToolSnapshotPin};
use hermes_tools::registry::{ToolRegistry, resolve_toolset_members};
use hermes_tools::trait_def::{ToolContext, ToolResult};

/// External memory provider that can advertise and execute named tools.
#[async_trait::async_trait]
pub trait MemoryToolProvider: Send + Sync {
    /// Stable identity shared by tools this provider self-registers.
    fn provider_id(&self) -> &str;

    /// Return the provider's currently available tool definitions.
    fn tool_definitions(&self) -> HermesResult<Vec<ToolDefinition>>;

    /// Whether the provider can currently execute `name`.
    fn has_tool(&self, name: &str) -> bool;

    /// Execute one claimed tool call.
    async fn execute(
        &self,
        name: &str,
        arguments: serde_json::Value,
        context: &ToolContext,
    ) -> HermesResult<ToolResult>;
}

#[derive(Clone)]
struct MemoryBinding {
    provider: Arc<dyn MemoryToolProvider>,
    live_definitions: BTreeMap<String, ToolDefinition>,
    claimed: BTreeSet<String>,
    exposed: bool,
}

/// One immutable tool surface and its execution owners.
#[derive(Clone)]
pub(crate) struct ToolRuntime {
    registry: Arc<ToolRegistry>,
    toolsets: ToolsetsConfig,
    definitions: Vec<ToolDefinition>,
    /// Selected tools deferred behind the active `tool_call` bridge.
    deferred_definitions: BTreeMap<String, ToolDefinition>,
    memory: Option<MemoryBinding>,
    memory_names_recorded: bool,
    delegation_backend: Option<String>,
}

/// Result of folding a persisted pin onto a fresh runtime.
pub(crate) struct RestoreOutcome {
    pub(crate) runtime: ToolRuntime,
    pub(crate) changed: bool,
    pub(crate) repin: bool,
}

impl ToolRuntime {
    pub(crate) fn fresh(
        registry: Arc<ToolRegistry>,
        selection: &ToolsetsConfig,
        provider: Option<Arc<dyn MemoryToolProvider>>,
    ) -> HermesResult<Self> {
        let (mut definitions, deferred_definitions) = registry_definitions(&registry, selection);
        let mut memory = provider
            .map(|provider| {
                let live_definitions = normalized_definitions(provider.tool_definitions()?);
                Ok::<MemoryBinding, HermesError>(MemoryBinding {
                    provider,
                    live_definitions,
                    claimed: BTreeSet::new(),
                    exposed: memory_provider_tools_enabled(selection, &definitions),
                })
            })
            .transpose()?;

        let mut advertised: BTreeSet<String> = definitions
            .iter()
            .map(|definition| definition.name.clone())
            .collect();
        if let Some(binding) = memory.as_mut()
            && binding.exposed
        {
            let provider_id = binding.provider.provider_id();
            let provider_schemas: Vec<ToolDefinition> =
                binding.live_definitions.values().cloned().collect();
            for definition in provider_schemas {
                let name = definition.name.as_str();
                if registry.memory_tool_name_reserved(name, selection, provider_id) {
                    continue;
                }
                if advertised.contains(name) {
                    if registry.memory_provider_owner(name) == Some(provider_id) {
                        binding.claimed.insert(name.to_owned());
                    }
                    continue;
                }
                binding.claimed.insert(name.to_owned());
                advertised.insert(name.to_owned());
                definitions.push(definition);
            }
            definitions.sort_by(|left, right| left.name.cmp(&right.name));
        }

        let memory_names_recorded = memory.is_some();
        Ok(Self {
            registry,
            toolsets: selection.clone(),
            definitions,
            deferred_definitions,
            memory,
            memory_names_recorded,
            delegation_backend: None,
        })
    }

    pub(crate) fn registry(&self) -> Arc<ToolRegistry> {
        Arc::clone(&self.registry)
    }

    /// The deferred `computer_use` definition a HUD turn may advertise directly.
    ///
    /// Requires the direct `tool_call` bridge, an enabled toolset selection,
    /// and a tool absent from the session's own direct definitions.
    pub(crate) fn hud_turn_definitions(&self, own: &[ToolDefinition]) -> Vec<ToolDefinition> {
        let hud = crate::turn_surface_tools::HUD_TOOL_NAME;
        let direct: BTreeSet<&str> = own.iter().map(|tool| tool.name.as_str()).collect();
        if direct.contains(hud) || !direct.contains(hermes_tools::deferred::TOOL_CALL_NAME) {
            return Vec::new();
        }
        if self.registry.filtered(&self.toolsets).get(hud).is_none() {
            return Vec::new();
        }
        self.deferred_definitions
            .get(hud)
            .cloned()
            .into_iter()
            .collect()
    }

    /// Whether this pinned surface advertises at least one tool.
    pub(crate) fn has_tools(&self) -> bool {
        !self.definitions.is_empty()
    }

    pub(crate) fn definitions(&self) -> &[ToolDefinition] {
        &self.definitions
    }

    pub(crate) fn memory_provider(&self) -> Option<Arc<dyn MemoryToolProvider>> {
        self.memory
            .as_ref()
            .map(|binding| Arc::clone(&binding.provider))
    }

    pub(crate) fn memory_provider_tool_names(&self) -> BTreeSet<String> {
        self.memory
            .as_ref()
            .map_or_else(BTreeSet::new, |binding| binding.claimed.clone())
    }

    /// Route only an advertised claimed name that the provider still serves.
    pub(crate) fn memory_executor(&self, name: &str) -> Option<Arc<dyn MemoryToolProvider>> {
        let binding = self.memory.as_ref()?;
        (binding.exposed && binding.claimed.contains(name) && binding.provider.has_tool(name))
            .then(|| Arc::clone(&binding.provider))
    }

    /// Reconcile a freshly discovered registry and provider schema set.
    pub(crate) fn reloaded(&self, fresh: Self, preserve_prefix: bool) -> (Self, bool) {
        if !preserve_prefix {
            let mut candidate = fresh;
            candidate.memory_names_recorded |= self.memory_names_recorded;
            candidate
                .delegation_backend
                .clone_from(&self.delegation_backend);
            let repin = self.surface_changed(&candidate);
            return (candidate, repin);
        }

        let current_names: BTreeSet<String> = self
            .definitions
            .iter()
            .map(|definition| definition.name.clone())
            .collect();
        let fresh_names: BTreeSet<String> = fresh
            .definitions
            .iter()
            .map(|definition| definition.name.clone())
            .collect();
        let old_claims = self.memory_provider_tool_names();
        let new_claims = fresh.memory_provider_tool_names();
        let fresh_memory_exposed = fresh.memory.as_ref().is_some_and(|binding| binding.exposed);
        let mut claims = BTreeSet::new();
        for name in &old_claims {
            if new_claims.contains(name)
                && fresh_memory_exposed
                && current_names.contains(name)
                && fresh_names.contains(name)
            {
                claims.insert(name.clone());
            }
        }
        for name in &new_claims {
            if fresh_names.contains(name) && !current_names.contains(name) {
                claims.insert(name.clone());
            }
        }

        let fresh_by_name: BTreeMap<&str, &ToolDefinition> = fresh
            .definitions
            .iter()
            .map(|definition| (definition.name.as_str(), definition))
            .collect();
        let mut definitions = Vec::with_capacity(fresh.definitions.len());
        for definition in &self.definitions {
            if let Some(fresh_definition) = fresh_by_name.get(definition.name.as_str()) {
                if old_claims.contains(&definition.name) && !claims.contains(&definition.name) {
                    definitions.push((**fresh_definition).clone());
                } else {
                    definitions.push(definition.clone());
                }
            }
        }
        definitions.extend(
            fresh
                .definitions
                .iter()
                .filter(|definition| !current_names.contains(&definition.name))
                .cloned(),
        );

        let mut candidate = fresh;
        candidate.definitions = definitions;
        candidate.memory_names_recorded |= self.memory_names_recorded;
        candidate
            .delegation_backend
            .clone_from(&self.delegation_backend);
        if let Some(binding) = candidate.memory.as_mut() {
            binding.claimed = claims;
        }
        let repin = self.surface_changed(&candidate);
        (candidate, repin)
    }

    /// Freeze the full definitions and advertised memory-owner set.
    pub(crate) fn pin(&self, version: &str) -> HermesResult<ToolPin> {
        let tools = self
            .definitions
            .iter()
            .map(serde_json::to_value)
            .collect::<Result<Vec<_>, _>>()?;
        let memory_provider_tool_names = self
            .memory_names_recorded
            .then(|| self.memory_provider_tool_names().into_iter().collect());
        Ok(ToolPin::Snapshot(ToolSnapshotPin {
            version: version.to_owned(),
            tools,
            delegation_backend: self.delegation_backend.clone(),
            memory_provider_tool_names,
            owed_output_schema: None,
        }))
    }

    /// Restore pinned bytes and reconcile their live execution owners.
    pub(crate) fn restore(
        &self,
        pin: &ToolPin,
        current_version: &str,
    ) -> HermesResult<RestoreOutcome> {
        let ToolPin::Snapshot(saved) = pin else {
            return Ok(RestoreOutcome {
                runtime: self.clone(),
                changed: false,
                repin: true,
            });
        };
        if saved.tools.is_empty() {
            return Ok(RestoreOutcome {
                runtime: self.clone(),
                changed: false,
                repin: false,
            });
        }
        if saved.version != current_version {
            return Ok(RestoreOutcome {
                runtime: self.clone(),
                changed: false,
                repin: true,
            });
        }
        self.restore_snapshot(saved)
    }

    fn restore_snapshot(&self, saved: &ToolSnapshotPin) -> HermesResult<RestoreOutcome> {
        let pinned = decode_pinned_definitions(&saved.tools)?;
        let fresh_definitions: BTreeMap<String, ToolDefinition> = self
            .definitions
            .iter()
            .map(|definition| (definition.name.clone(), definition.clone()))
            .collect();
        let registered_names: BTreeSet<String> = self.registry.names().into_iter().collect();
        let config_permitted_names: BTreeSet<String> = self
            .registry
            .filtered(&self.toolsets)
            .names()
            .into_iter()
            .collect();
        let fresh_claims = self.memory_provider_tool_names();
        let mut merged = Vec::new();
        for definition in pinned {
            if self.deferred_definitions.contains_key(&definition.name) {
                // A pre-change pin must not restore a tool the current surface
                // defers behind `tool_call`; HUD turns add it request-only.
                continue;
            }
            let registered = registered_names.contains(&definition.name);
            if (fresh_definitions.contains_key(&definition.name) || registered)
                && (!registered || config_permitted_names.contains(&definition.name))
            {
                merged.push(definition);
            }
        }
        let pinned_names: BTreeSet<String> = merged
            .iter()
            .map(|definition| definition.name.clone())
            .collect();
        merged.extend(
            self.definitions
                .iter()
                .filter(|definition| {
                    !pinned_names.contains(&definition.name)
                        && (!registered_names.contains(&definition.name)
                            || config_permitted_names.contains(&definition.name)
                            || fresh_claims.contains(&definition.name))
                })
                .cloned(),
        );

        let saved_claims = saved
            .memory_provider_tool_names
            .as_ref()
            .map(|names| names.iter().cloned().collect::<BTreeSet<String>>());
        let mut definitions = Vec::with_capacity(merged.len());
        let mut reconciled_claims = BTreeSet::new();
        for definition in merged {
            let name = definition.name.as_str();
            if !pinned_names.contains(name) {
                if fresh_claims.contains(name) {
                    reconciled_claims.insert(name.to_owned());
                }
                definitions.push(definition);
                continue;
            }

            let pinned_is_memory = if let Some(saved) = saved_claims.as_ref() {
                saved.contains(name)
            } else {
                self.memory.as_ref().is_some_and(|binding| {
                    binding.exposed
                        && (binding.live_definitions.get(name) == Some(&definition)
                            || (!registered_names.contains(name) && fresh_claims.contains(name)))
                })
            };
            let memory_is_live = self
                .memory
                .as_ref()
                .is_some_and(|binding| binding.exposed && binding.provider.has_tool(name));
            if pinned_is_memory {
                if memory_is_live && self.memory_claim_allowed(name, &registered_names) {
                    reconciled_claims.insert(name.to_owned());
                    definitions.push(definition);
                } else if let Some(fresh) = fresh_definitions.get(name)
                    && !fresh_claims.contains(name)
                {
                    definitions.push(fresh.clone());
                }
            } else if registered_names.contains(name) || !fresh_claims.contains(name) {
                definitions.push(definition);
            } else if memory_is_live && let Some(fresh) = fresh_definitions.get(name) {
                reconciled_claims.insert(name.to_owned());
                definitions.push(fresh.clone());
            }
        }

        let mut runtime = self.clone();
        runtime.definitions = definitions;
        runtime.memory_names_recorded |= saved.memory_provider_tool_names.is_some();
        runtime
            .delegation_backend
            .clone_from(&saved.delegation_backend);
        if let Some(binding) = runtime.memory.as_mut() {
            binding.claimed.clone_from(&reconciled_claims);
        }
        let saved_definitions = decode_pinned_definitions(&saved.tools)?;
        let repin = runtime.definitions != saved_definitions
            || saved_claims
                .as_ref()
                .is_some_and(|saved| saved != &reconciled_claims);
        let changed = self.surface_changed(&runtime);
        Ok(RestoreOutcome {
            runtime,
            changed,
            repin,
        })
    }

    fn memory_claim_allowed(&self, name: &str, registered_names: &BTreeSet<String>) -> bool {
        let Some(binding) = self.memory.as_ref() else {
            return false;
        };
        let provider_id = binding.provider.provider_id();
        !self
            .registry
            .memory_tool_name_reserved(name, &self.toolsets, provider_id)
            && (!registered_names.contains(name)
                || self.registry.memory_provider_owner(name) == Some(provider_id))
    }

    fn surface_changed(&self, other: &Self) -> bool {
        self.definitions != other.definitions
            || self.memory_provider_tool_names() != other.memory_provider_tool_names()
    }
}

fn registry_definitions(
    registry: &ToolRegistry,
    selection: &ToolsetsConfig,
) -> (Vec<ToolDefinition>, BTreeMap<String, ToolDefinition>) {
    let filtered = registry.filtered(selection);
    let deferred_names = filtered.deferred_tool_names();
    let mut definitions = Vec::new();
    let mut deferred_definitions = BTreeMap::new();
    for (name, description, parameters) in filtered.definitions() {
        let definition = ToolDefinition {
            name,
            description,
            parameters,
        };
        if deferred_names.contains(&definition.name) {
            deferred_definitions
                .entry(definition.name.clone())
                .or_insert(definition);
        } else {
            definitions.push(definition);
        }
    }
    (definitions, deferred_definitions)
}

fn normalized_definitions(definitions: Vec<ToolDefinition>) -> BTreeMap<String, ToolDefinition> {
    let mut normalized = BTreeMap::new();
    for definition in definitions {
        if definition.name.is_empty()
            || definition.name.chars().count() > hermes_storage::models::MAX_TOOL_NAME_CHARS
            || definition.name.chars().any(char::is_control)
        {
            tracing::warn!("memory provider returned an invalid tool name; skipping its schema");
            continue;
        }
        normalized
            .entry(definition.name.clone())
            .or_insert(definition);
    }
    normalized
}

fn memory_provider_tools_enabled(
    selection: &ToolsetsConfig,
    definitions: &[ToolDefinition],
) -> bool {
    if selection.disabled.iter().any(|configured| {
        matches!(
            configured.trim().to_ascii_lowercase().as_str(),
            "memory" | "all" | "*"
        )
    }) {
        return false;
    }
    if definitions
        .iter()
        .any(|definition| definition.name == "memory")
        || selection.enabled.is_empty()
    {
        return true;
    }
    selection.enabled.iter().any(|configured| {
        configured.trim().eq_ignore_ascii_case("memory")
            || resolve_toolset_members(configured)
                .is_some_and(|members| members.iter().any(|member| member == "memory"))
    })
}

fn decode_pinned_definitions(values: &[serde_json::Value]) -> HermesResult<Vec<ToolDefinition>> {
    let mut definitions = Vec::with_capacity(values.len());
    let mut names = BTreeSet::new();
    for (index, value) in values.iter().enumerate() {
        let function = value
            .get("function")
            .filter(|_| value.get("type").and_then(serde_json::Value::as_str) == Some("function"))
            .unwrap_or(value);
        let definition: ToolDefinition =
            serde_json::from_value(function.clone()).map_err(|error| {
                HermesError::Validation(format!(
                    "invalid pinned tool definition at index {index}: {error}"
                ))
            })?;
        if definition.name.is_empty()
            || definition.name.chars().count() > hermes_storage::models::MAX_TOOL_NAME_CHARS
            || definition.name.chars().any(char::is_control)
        {
            return Err(HermesError::Validation(format!(
                "invalid pinned tool name at index {index}"
            )));
        }
        if !names.insert(definition.name.clone()) {
            return Err(HermesError::Conflict(format!(
                "tool pin contains duplicate name '{}'",
                definition.name
            )));
        }
        definitions.push(definition);
    }
    Ok(definitions)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::sync::Mutex;

    use hermes_tools::trait_def::Tool;
    use serde_json::{Value, json};

    use super::*;

    struct StubTool {
        name: &'static str,
        toolset: &'static str,
        memory_owner: Option<&'static str>,
    }

    #[async_trait::async_trait]
    impl Tool for StubTool {
        fn name(&self) -> &str {
            self.name
        }

        fn description(&self) -> &str {
            self.name
        }

        fn toolset(&self) -> &str {
            self.toolset
        }

        fn memory_provider_id(&self) -> Option<&str> {
            self.memory_owner
        }

        fn parameters_schema(&self) -> Value {
            json!({"type": "object"})
        }

        async fn execute(&self, _args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
            Ok(ToolResult::ok(format!("registry:{}", self.name)))
        }
    }

    struct IdenticalSchemaTool;

    #[allow(clippy::unnecessary_literal_bound)]
    #[async_trait::async_trait]
    impl Tool for IdenticalSchemaTool {
        fn name(&self) -> &str {
            "same_shape"
        }

        fn description(&self) -> &str {
            "IDENTICAL SCHEMA"
        }

        fn toolset(&self) -> &str {
            "web"
        }

        fn parameters_schema(&self) -> Value {
            json!({"type": "object"})
        }

        async fn execute(&self, _args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
            Ok(ToolResult::ok("registry"))
        }
    }

    struct StubMemoryProvider {
        id: &'static str,
        definitions: Mutex<Vec<ToolDefinition>>,
    }

    impl StubMemoryProvider {
        fn new(id: &'static str, definitions: Vec<ToolDefinition>) -> Arc<Self> {
            Arc::new(Self {
                id,
                definitions: Mutex::new(definitions),
            })
        }
    }

    #[async_trait::async_trait]
    impl MemoryToolProvider for StubMemoryProvider {
        fn provider_id(&self) -> &str {
            self.id
        }

        fn tool_definitions(&self) -> HermesResult<Vec<ToolDefinition>> {
            Ok(self.definitions.lock().unwrap().clone())
        }

        fn has_tool(&self, name: &str) -> bool {
            self.definitions
                .lock()
                .unwrap()
                .iter()
                .any(|definition| definition.name == name)
        }

        async fn execute(
            &self,
            name: &str,
            _arguments: Value,
            _context: &ToolContext,
        ) -> HermesResult<ToolResult> {
            Ok(ToolResult::ok(format!("memory:{name}")))
        }
    }

    fn definition(name: &str, description: &str) -> ToolDefinition {
        ToolDefinition {
            name: name.to_owned(),
            description: description.to_owned(),
            parameters: json!({"type": "object"}),
        }
    }

    fn selection(enabled: &[&str], disabled: &[&str]) -> ToolsetsConfig {
        ToolsetsConfig {
            enabled: enabled.iter().map(|name| (*name).to_owned()).collect(),
            disabled: disabled.iter().map(|name| (*name).to_owned()).collect(),
        }
    }

    fn registry(tools: Vec<StubTool>) -> Arc<ToolRegistry> {
        let mut registry = ToolRegistry::new();
        for tool in tools {
            registry.register(Arc::new(tool));
        }
        Arc::new(registry)
    }

    fn runtime(
        registry: Arc<ToolRegistry>,
        selection: &ToolsetsConfig,
        provider: &Arc<StubMemoryProvider>,
    ) -> ToolRuntime {
        ToolRuntime::fresh(registry, selection, Some(provider.clone())).unwrap()
    }

    fn pinned(definitions: &[ToolDefinition], memory_names: Option<&[&str]>) -> ToolPin {
        ToolPin::Snapshot(ToolSnapshotPin {
            version: "build-a".to_owned(),
            tools: definitions
                .iter()
                .map(|definition| serde_json::to_value(definition).unwrap())
                .collect(),
            delegation_backend: Some("local".to_owned()),
            memory_provider_tool_names: memory_names
                .map(|names| names.iter().map(|name| (*name).to_owned()).collect()),
            owed_output_schema: None,
        })
    }

    fn advertised<'a>(runtime: &'a ToolRuntime, name: &str) -> &'a ToolDefinition {
        runtime
            .definitions()
            .iter()
            .find(|definition| definition.name == name)
            .unwrap()
    }

    #[test]
    fn only_advertised_claimed_names_route_to_memory() {
        let registry = registry(vec![
            StubTool {
                name: "mcp__docs__search",
                toolset: "web",
                memory_owner: None,
            },
            StubTool {
                name: "docs_search",
                toolset: "web",
                memory_owner: None,
            },
        ]);
        let provider = StubMemoryProvider::new(
            "stubmem",
            vec![
                definition("mcp__docs__search", "MEMORY SHADOW"),
                definition("docs_search", "MEMORY SHADOW"),
                definition("stubmem_recall", "MEMORY UNIQUE"),
            ],
        );
        let runtime = runtime(registry, &selection(&["memory", "web"], &[]), &provider);

        assert!(runtime.memory_executor("mcp__docs__search").is_none());
        assert!(runtime.memory_executor("docs_search").is_none());
        assert!(runtime.memory_executor("stubmem_recall").is_some());
        assert!(runtime.memory_executor("unadvertised").is_none());
        assert!(advertised(&runtime, "mcp__docs__search").description != "MEMORY SHADOW");
        assert!(advertised(&runtime, "docs_search").description != "MEMORY SHADOW");
        assert_eq!(
            advertised(&runtime, "stubmem_recall").description,
            "MEMORY UNIQUE"
        );
    }

    #[test]
    fn provider_cannot_claim_a_canonical_registry_alias() {
        let registry = registry(vec![StubTool {
            name: "patch_file",
            toolset: "filesystem",
            memory_owner: None,
        }]);
        let provider =
            StubMemoryProvider::new("stubmem", vec![definition("patch", "MEMORY ALIAS")]);
        let runtime = runtime(
            registry,
            &selection(&["memory", "filesystem"], &[]),
            &provider,
        );

        assert!(runtime.memory_executor("patch").is_none());
        assert!(!runtime.definitions().iter().any(|definition| {
            definition.name == "patch" && definition.description == "MEMORY ALIAS"
        }));
        assert_eq!(advertised(&runtime, "patch_file").description, "patch_file");
    }

    #[test]
    fn inactive_selected_and_disabled_toolsets_reserve_names_correctly() {
        let registry = registry(vec![StubTool {
            name: "reserved_search",
            toolset: "custom_toolset",
            memory_owner: None,
        }]);
        let provider = StubMemoryProvider::new(
            "stubmem",
            vec![definition("reserved_search", "MEMORY VERSION")],
        );

        let inactive = runtime(registry.clone(), &selection(&["memory"], &[]), &provider);
        assert!(inactive.memory_executor("reserved_search").is_some());

        let selected = runtime(
            registry.clone(),
            &selection(&["memory", "custom_toolset"], &[]),
            &provider,
        );
        assert!(selected.memory_executor("reserved_search").is_none());
        assert!(selected.definitions().iter().any(|definition| {
            definition.name == "reserved_search" && definition.description == "reserved_search"
        }));

        let disabled = runtime(
            registry,
            &selection(&["memory"], &["custom_toolset"]),
            &provider,
        );
        assert!(disabled.memory_executor("reserved_search").is_none());
        assert!(
            !disabled
                .definitions()
                .iter()
                .any(|definition| { definition.name == "reserved_search" })
        );
    }

    #[test]
    fn fresh_without_memory_provider_still_applies_toolset_filter() {
        let registry = registry(vec![
            StubTool {
                name: "web_search",
                toolset: "web",
                memory_owner: None,
            },
            StubTool {
                name: "read_file",
                toolset: "filesystem",
                memory_owner: None,
            },
        ]);
        let fresh =
            ToolRuntime::fresh(registry, &selection(&["filesystem"], &["web"]), None).unwrap();

        assert_eq!(fresh.definitions().len(), 1);
        assert_eq!(fresh.definitions()[0].name, "read_file");
        assert!(
            !fresh
                .definitions()
                .iter()
                .any(|definition| definition.name == "web_search")
        );
    }

    #[test]
    fn self_registered_provider_tool_survives_initialization_and_reload() {
        let initial_registry = registry(vec![StubTool {
            name: "selfmem_recall",
            toolset: "web",
            memory_owner: Some("selfmem"),
        }]);
        let provider =
            StubMemoryProvider::new("selfmem", vec![definition("selfmem_recall", "SELF MEMORY")]);
        let selected = selection(&["memory", "web"], &[]);
        let initial = runtime(initial_registry, &selected, &provider);
        assert!(initial.memory_executor("selfmem_recall").is_some());
        assert_eq!(
            initial
                .definitions()
                .iter()
                .filter(|definition| definition.name == "selfmem_recall")
                .count(),
            1
        );

        let empty_registry = registry(Vec::new());
        let rebuilt = ToolRuntime::fresh(empty_registry, &selected, Some(provider)).unwrap();
        let (reloaded, _) = initial.reloaded(rebuilt, false);
        assert!(reloaded.memory_executor("selfmem_recall").is_some());
        assert!(reloaded.definitions().iter().any(|definition| {
            definition.name == "selfmem_recall" && definition.description == "SELF MEMORY"
        }));
    }

    #[test]
    fn preserve_prefix_drops_claims_taken_by_registry() {
        let selected = selection(&["memory", "web"], &[]);
        let provider = StubMemoryProvider::new(
            "stubmem",
            vec![
                definition("late_search", "MEMORY LATE"),
                definition("memory_only", "MEMORY ONLY"),
            ],
        );
        let initial = runtime(registry(Vec::new()), &selected, &provider);
        let late_registry = registry(vec![StubTool {
            name: "late_search",
            toolset: "web",
            memory_owner: None,
        }]);
        let rebuilt = ToolRuntime::fresh(late_registry, &selected, Some(provider)).unwrap();

        let (preserved, repin) = initial.reloaded(rebuilt.clone(), true);
        assert!(repin);
        assert!(preserved.memory_executor("late_search").is_none());
        assert!(preserved.memory_executor("memory_only").is_some());
        assert_eq!(
            advertised(&preserved, "late_search").description,
            "late_search"
        );
        assert_eq!(
            advertised(&preserved, "memory_only").description,
            "MEMORY ONLY"
        );

        let (reloaded, repin) = initial.reloaded(rebuilt, false);
        assert!(repin);
        assert!(reloaded.memory_executor("late_search").is_none());
        assert!(reloaded.memory_executor("memory_only").is_some());
        assert_eq!(
            advertised(&reloaded, "late_search").description,
            "late_search"
        );
    }

    #[test]
    fn preserve_prefix_drops_claims_when_memory_provider_is_not_exposed() {
        let initial = runtime(
            registry(Vec::new()),
            &selection(&["memory", "web"], &[]),
            &StubMemoryProvider::new(
                "stubmem",
                vec![definition("hidden_recall", "MEMORY HIDDEN")],
            ),
        );
        let provider = StubMemoryProvider::new(
            "stubmem",
            vec![definition("hidden_recall", "MEMORY HIDDEN")],
        );
        let hidden = ToolRuntime::fresh(
            registry(vec![StubTool {
                name: "hidden_recall",
                toolset: "web",
                memory_owner: None,
            }]),
            &selection(&["web"], &["memory"]),
            Some(provider),
        )
        .unwrap();
        assert!(
            hidden
                .memory
                .as_ref()
                .is_some_and(|binding| !binding.exposed)
        );

        let (preserved, repin) = initial.reloaded(hidden, true);
        assert!(repin);
        assert!(preserved.memory_executor("hidden_recall").is_none());
        assert_eq!(
            advertised(&preserved, "hidden_recall").description,
            "hidden_recall"
        );
    }

    #[test]
    fn equal_schema_reload_still_repins_the_owner_swap() {
        let selected = selection(&["memory", "web"], &[]);
        let shared = definition("same_shape", "IDENTICAL SCHEMA");
        let provider = StubMemoryProvider::new("stubmem", vec![shared.clone()]);
        let initial = runtime(registry(Vec::new()), &selected, &provider);
        let mut with_registry = ToolRegistry::new();
        with_registry.register(Arc::new(IdenticalSchemaTool));
        let rebuilt =
            ToolRuntime::fresh(Arc::new(with_registry), &selected, Some(provider)).unwrap();
        assert_eq!(initial.definitions(), &[shared]);

        let (reloaded, repin) = initial.reloaded(rebuilt, false);
        assert!(repin);
        assert!(reloaded.memory_executor("same_shape").is_none());
        assert_eq!(reloaded.definitions(), initial.definitions());
    }

    #[test]
    fn pin_restore_rejects_registry_owned_saved_claim() {
        let selected = selection(&["memory", "web"], &[]);
        let memory = definition("restored_search", "MEMORY PINNED");
        let provider = StubMemoryProvider::new("stubmem", vec![memory.clone()]);
        let fresh = runtime(
            registry(vec![StubTool {
                name: "restored_search",
                toolset: "web",
                memory_owner: None,
            }]),
            &selected,
            &provider,
        );
        let restored = fresh
            .restore(&pinned(&[memory], Some(&["restored_search"])), "build-a")
            .unwrap();

        assert!(
            restored
                .runtime
                .memory_executor("restored_search")
                .is_none()
        );
        assert!(restored.runtime.memory_provider_tool_names().is_empty());
        assert_eq!(
            advertised(&restored.runtime, "restored_search").description,
            "restored_search"
        );
        assert!(restored.repin);
        let ToolPin::Snapshot(repinned) = restored.runtime.pin("build-a").unwrap() else {
            unreachable!("runtime pins are snapshots");
        };
        assert_eq!(repinned.delegation_backend.as_deref(), Some("local"));
    }

    #[test]
    fn restore_rejects_reserved_and_registry_owned_saved_claims() {
        let selected = selection(&["memory", "web"], &[]);
        let provider = StubMemoryProvider::new(
            "stubmem",
            vec![
                definition("builtin_search", "MEMORY BUILTIN"),
                definition("reserved_search", "MEMORY RESERVED"),
            ],
        );
        let fresh = runtime(
            registry(vec![
                StubTool {
                    name: "builtin_search",
                    toolset: "web",
                    memory_owner: None,
                },
                StubTool {
                    name: "reserved_search",
                    toolset: "web",
                    memory_owner: Some("othermem"),
                },
            ]),
            &selected,
            &provider,
        );
        assert!(fresh.memory_provider_tool_names().is_empty());

        let restored = fresh
            .restore(
                &pinned(
                    &[
                        definition("builtin_search", "MEMORY BUILTIN"),
                        definition("reserved_search", "MEMORY RESERVED"),
                    ],
                    Some(&["builtin_search", "reserved_search"]),
                ),
                "build-a",
            )
            .unwrap();

        assert!(restored.runtime.memory_provider_tool_names().is_empty());
        assert!(restored.runtime.memory_executor("builtin_search").is_none());
        assert!(
            restored
                .runtime
                .memory_executor("reserved_search")
                .is_none()
        );
        assert_eq!(
            advertised(&restored.runtime, "builtin_search").description,
            "builtin_search"
        );
        assert_eq!(
            advertised(&restored.runtime, "reserved_search").description,
            "reserved_search"
        );
        assert!(restored.repin);
    }

    #[test]
    fn pin_restore_reconciles_dead_memory_registry_pins_and_version_bumps() {
        let selected = selection(&["memory", "web"], &[]);
        let memory = definition("reconciled", "MEMORY SCHEMA");
        let registry = registry(vec![StubTool {
            name: "reconciled",
            toolset: "web",
            memory_owner: None,
        }]);
        let dead_provider = StubMemoryProvider::new("stubmem", Vec::new());
        let fresh = runtime(registry.clone(), &selected, &dead_provider);
        let dead = fresh
            .restore(
                &pinned(std::slice::from_ref(&memory), Some(&["reconciled"])),
                "build-a",
            )
            .unwrap();
        assert!(dead.runtime.memory_executor("reconciled").is_none());
        assert_eq!(
            advertised(&dead.runtime, "reconciled").description,
            "reconciled"
        );

        let live_provider = StubMemoryProvider::new("stubmem", vec![memory.clone()]);
        let versioned = runtime(registry, &selected, &live_provider)
            .restore(&pinned(&[memory], Some(&["reconciled"])), "new-build")
            .unwrap();
        assert!(versioned.repin);
        assert!(versioned.runtime.memory_executor("reconciled").is_none());
        assert_eq!(
            advertised(&versioned.runtime, "reconciled").description,
            "reconciled"
        );
    }

    #[test]
    fn restore_drops_disabled_toolset_pin_and_keeps_permitted_pin() {
        let registry = registry(vec![
            StubTool {
                name: "disabled_search",
                toolset: "web",
                memory_owner: None,
            },
            StubTool {
                name: "permitted_read",
                toolset: "filesystem",
                memory_owner: None,
            },
        ]);
        let fresh = ToolRuntime::fresh(registry, &selection(&[], &["web"]), None).unwrap();
        let pin = pinned(
            &[
                definition("disabled_search", "DISABLED PIN"),
                definition("permitted_read", "PERMITTED PIN"),
            ],
            Some(&[]),
        );

        let restored = fresh.restore(&pin, "build-a").unwrap();

        assert!(
            !restored
                .runtime
                .definitions()
                .iter()
                .any(|definition| definition.name == "disabled_search")
        );
        assert_eq!(
            advertised(&restored.runtime, "permitted_read").description,
            "PERMITTED PIN"
        );
        assert!(restored.changed);
        assert!(restored.repin);
    }

    #[test]
    fn pin_restore_never_advertises_a_deferred_surface_tool_directly() {
        use hermes_security::ApprovalEngine;
        use hermes_tools::deferred::{DeferredToolCatalog, ToolCallTool};

        let mut deferred_registry = ToolRegistry::new();
        deferred_registry.register(Arc::new(StubTool {
            name: crate::turn_surface_tools::HUD_TOOL_NAME,
            toolset: crate::turn_surface_tools::HUD_TOOL_NAME,
            memory_owner: None,
        }));
        let catalog = Arc::new(DeferredToolCatalog::new(Arc::new(deferred_registry)));
        let approval = ApprovalEngine::new(hermes_core::ApprovalConfig::default()).unwrap();
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(StubTool {
            name: crate::turn_surface_tools::HUD_TOOL_NAME,
            toolset: crate::turn_surface_tools::HUD_TOOL_NAME,
            memory_owner: None,
        }));
        registry.register(Arc::new(ToolCallTool::new(catalog, approval)));
        let fresh = ToolRuntime::fresh(Arc::new(registry), &selection(&[], &[]), None).unwrap();
        assert!(
            fresh
                .hud_turn_definitions(fresh.definitions())
                .iter()
                .any(|definition| definition.name == crate::turn_surface_tools::HUD_TOOL_NAME)
        );

        let pin = pinned(
            &[definition(
                crate::turn_surface_tools::HUD_TOOL_NAME,
                "PRE-CHANGE DIRECT PIN",
            )],
            Some(&[]),
        );
        let restored = fresh.restore(&pin, "build-a").unwrap();

        assert!(
            !restored
                .runtime
                .definitions()
                .iter()
                .any(|definition| definition.name == crate::turn_surface_tools::HUD_TOOL_NAME)
        );
        assert!(restored.repin);
    }

    #[test]
    fn unselected_registry_pin_does_not_override_fresh_memory_claim() {
        let registry = registry(vec![StubTool {
            name: "claimed_search",
            toolset: "web",
            memory_owner: None,
        }]);
        let provider = StubMemoryProvider::new(
            "stubmem",
            vec![definition("claimed_search", "MEMORY VERSION")],
        );
        let fresh = runtime(registry, &selection(&["memory"], &[]), &provider);
        assert!(fresh.memory_executor("claimed_search").is_some());
        let registry_definition = definition("claimed_search", "REGISTRY PIN");

        let restored = fresh
            .restore(&pinned(&[registry_definition], Some(&[])), "build-a")
            .unwrap();
        assert!(restored.runtime.memory_executor("claimed_search").is_some());
        assert_eq!(
            advertised(&restored.runtime, "claimed_search").description,
            "MEMORY VERSION"
        );
    }

    #[test]
    fn equal_schema_pin_restore_rejects_registry_owned_claim() {
        let shared = definition("equal_pin", "IDENTICAL SCHEMA");
        let provider = StubMemoryProvider::new("stubmem", vec![shared.clone()]);
        let fresh = runtime(
            registry(vec![StubTool {
                name: "equal_pin",
                toolset: "web",
                memory_owner: None,
            }]),
            &selection(&["memory", "web"], &[]),
            &provider,
        );
        assert!(fresh.memory_executor("equal_pin").is_none());

        let restored = fresh
            .restore(&pinned(&[shared], Some(&["equal_pin"])), "build-a")
            .unwrap();
        assert!(restored.runtime.memory_executor("equal_pin").is_none());
        assert_eq!(
            advertised(&restored.runtime, "equal_pin").description,
            "equal_pin"
        );
    }

    #[test]
    fn absent_owner_metadata_does_not_infer_registry_owned_claim() {
        let memory = definition("legacy_search", "LEGACY SCHEMA");
        let provider = StubMemoryProvider::new("stubmem", vec![memory.clone()]);
        let fresh = runtime(
            registry(vec![StubTool {
                name: "legacy_search",
                toolset: "web",
                memory_owner: None,
            }]),
            &selection(&["memory", "web"], &[]),
            &provider,
        );

        let inferred = fresh
            .restore(&pinned(std::slice::from_ref(&memory), None), "build-a")
            .unwrap();
        assert!(inferred.runtime.memory_executor("legacy_search").is_none());
        let registry_owned = fresh
            .restore(&pinned(&[memory], Some(&[])), "build-a")
            .unwrap();
        assert!(
            registry_owned
                .runtime
                .memory_executor("legacy_search")
                .is_none()
        );
    }

    #[test]
    fn duplicate_pinned_names_are_rejected_before_restore() {
        let selected = selection(&["memory"], &[]);
        let provider = StubMemoryProvider::new("stubmem", Vec::new());
        let fresh = runtime(registry(Vec::new()), &selected, &provider);
        let shared = definition("duplicate", "DUPLICATE");
        let Err(error) = fresh.restore(&pinned(&[shared.clone(), shared], Some(&[])), "build-a")
        else {
            panic!("duplicate pinned names must fail");
        };
        assert!(matches!(&error, HermesError::Conflict(_)), "{error}");
    }
}
