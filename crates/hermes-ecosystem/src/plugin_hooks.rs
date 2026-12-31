//! Plugin lifecycle hooks, bounded event dispatch, and dependency load ordering.
//!
//! This module owns the self-contained runtime pieces that are independent of a
//! particular [`PluginManager`](crate::plugins::PluginManager) storage layout:
//! bounded hook and event registration, panic-isolated callback dispatch,
//! failure-report deduplication with redaction, a non-blocking bounded event
//! bus, lifecycle transition bookkeeping, and deterministic dependency-aware
//! load-order resolution.
//!
//! Poisoned locks are treated as a security failure, not silently ignored:
//! registration and event state are invariants that a caller must not continue
//! from once another thread has panicked while mutating them. `Debug` and
//! `Drop` are best-effort diagnostics/cleanup only and never substitute for an
//! operation's fail-closed error path.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::thread::{self, JoinHandle, ThreadId};
use std::time::{Duration, Instant};

use hermes_core::{HermesError, HermesResult};
use hermes_security::Redactor;
use serde::{Deserialize, Serialize};

use crate::plugins::plugin_hook_policy;
use crate::support::validate_slug;

/// Maximum number of plugin dependencies one manifest may declare (32).
pub const MAX_PLUGIN_DEPENDENCIES: usize = 32;

/// Maximum byte length of one declared dependency version range (128).
pub const MAX_PLUGIN_VERSION_RANGE_BYTES: usize = 128;

/// Maximum byte length of one plugin event name (128).
pub const MAX_PLUGIN_EVENT_NAME_BYTES: usize = 128;

/// Maximum hook registrations one plugin owner may hold across every hook (64).
pub const MAX_HOOK_REGISTRATIONS_PER_OWNER: usize = 64;

/// Maximum hook registrations retained by one registry across every owner (512).
pub const MAX_HOOK_REGISTRATIONS_TOTAL: usize = 512;

/// Maximum event subscriptions one plugin owner may hold across every event (64).
pub const MAX_EVENT_SUBSCRIPTIONS_PER_OWNER: usize = 64;

/// Maximum event subscriptions retained by one registry across every event (512).
pub const MAX_EVENT_SUBSCRIPTIONS_TOTAL: usize = 512;

/// Maximum number of distinct event names one registry may subscribe to (256).
pub const MAX_DISTINCT_PLUGIN_EVENTS: usize = 256;

/// Maximum prefix of an untrusted failure message scanned for redaction (4096).
///
/// Callback error text is plugin-controlled and may be arbitrarily large. Only
/// this prefix is scanned, which preserves credential-redaction context at the
/// start of the message while bounding allocation and regular-expression work.
const MAX_PLUGIN_FAILURE_SCAN_BYTES: usize = 4096;

/// Maximum characters of untrusted input reflected into a validation error (64).
const MAX_REFLECTED_INPUT_CHARS: usize = 64;

/// Maximum event-bus wait duration accepted from a caller (one year).
///
/// `Duration::MAX` overflows `Instant::checked_add`; clamping keeps a caller's
/// absurd timeout from collapsing into an immediate deadline.
const MAX_EVENT_BUS_WAIT: Duration = Duration::from_hours(8760);

/// Maximum event-bus emit recursion depth before a nested emit is dropped (8).
///
/// A subscriber that emits events from inside its own delivery must not be able
/// to recurse without bound.
pub const MAX_PLUGIN_EVENT_EMIT_DEPTH: usize = 8;

/// Maximum number of event emits queued for the event-bus worker.
///
/// An emit that arrives while this many emits are queued or in flight is
/// dropped instead of blocking or growing memory.
pub const MAX_EVENT_PENDING: usize = 64;

/// Maximum number of distinct failure reports retained for deduplication.
pub const MAX_REPORTED_FAILURES: usize = 1024;

/// Maximum number of distinct failure reports retained for one plugin.
///
/// This per-owner cap prevents one noisy plugin from consuming the global
/// budget.
pub const MAX_REPORTED_FAILURES_PER_OWNER: usize = 256;

/// Maximum subscriber-failure records retained between flushes.
const MAX_RECORDED_EVENT_FAILURES: usize = 256;

/// Maximum characters retained in [`PluginHookFailure::error`].
const MAX_PLUGIN_HOOK_ERROR_CHARS: usize = 200;

/// Lock a shared plugin-state mutex, converting poison into a security refusal.
///
/// Continuing after a panic while a lock was held could observe a half-applied
/// registration or queue transition. Every operation that relies on such an
/// invariant therefore fails closed instead of recovering the poisoned guard.
fn lock_or_fail<'a, T>(mutex: &'a Mutex<T>, surface: &str) -> HermesResult<MutexGuard<'a, T>> {
    mutex.lock().map_err(|_| {
        HermesError::Security(format!(
            "plugin {surface} lock is poisoned; refusing to use potentially inconsistent state"
        ))
    })
}

/// One declared plugin dependency from a manifest's `requires_plugins` list.
///
/// A dependency is either a bare plugin-id string shorthand or an
/// `{id, version_range}` mapping. Deserialization accepts both shapes; content
/// validation is fail-closed and happens in [`validate_plugin_dependencies`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PluginDependency {
    /// Required plugin slug.
    pub id: String,
    /// Optional semantic-version range constraint (`>=1.0.0`, `^1.2`, `1.x`, `*`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version_range: Option<String>,
}

/// Serde input shape for [`PluginDependency`]: a bare id string or a mapping.
#[derive(Deserialize)]
#[serde(untagged)]
enum PluginDependencyInput {
    Id(String),
    Detailed {
        id: String,
        #[serde(default)]
        version_range: Option<String>,
    },
}

impl From<PluginDependencyInput> for PluginDependency {
    fn from(input: PluginDependencyInput) -> Self {
        match input {
            PluginDependencyInput::Id(id) => Self {
                id,
                version_range: None,
            },
            PluginDependencyInput::Detailed { id, version_range } => Self { id, version_range },
        }
    }
}

impl<'de> Deserialize<'de> for PluginDependency {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Ok(PluginDependencyInput::deserialize(deserializer)?.into())
    }
}

/// Validate one declared dependency version range.
///
/// The range stays an opaque string, so this enforces only a bounded,
/// injection-safe shape: no surrounding whitespace, at most
/// [`MAX_PLUGIN_VERSION_RANGE_BYTES`] bytes, and comma-separated comparators
/// each starting with an optional comparator (`>=`, `<=`, `==`, `!=`, `>`,
/// `<`, `^`, `~`, `=`) followed by a version that begins with a digit or `*`
/// and continues with `[0-9A-Za-z.+*-]`.
fn validate_plugin_version_range(range: &str) -> HermesResult<()> {
    let invalid = || {
        let reflected = bounded_escaped_input(range);
        HermesError::Validation(format!(
            "invalid plugin dependency version range '{reflected}': expected comma-separated \
             comparators like '>=1.0.0', '<2.0.0', '^1.2', or '*'"
        ))
    };
    if range.is_empty() || range.len() > MAX_PLUGIN_VERSION_RANGE_BYTES || range.trim() != range {
        return Err(invalid());
    }
    for segment in range.split(',') {
        let segment = segment.trim();
        let rest = segment
            .strip_prefix(">=")
            .or_else(|| segment.strip_prefix("<="))
            .or_else(|| segment.strip_prefix("=="))
            .or_else(|| segment.strip_prefix("!="))
            .or_else(|| segment.strip_prefix('='))
            .or_else(|| segment.strip_prefix('>'))
            .or_else(|| segment.strip_prefix('<'))
            .or_else(|| segment.strip_prefix('^'))
            .or_else(|| segment.strip_prefix('~'))
            .unwrap_or(segment);
        let rest = rest.trim_start();
        if !matches!(rest.chars().next(), Some('*' | '0'..='9')) {
            return Err(invalid());
        }
        if !rest
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'+' | b'*'))
        {
            return Err(invalid());
        }
    }
    Ok(())
}

const SHELL_HOOK_EVENTS: &[&str] = &[
    "on_session_start",
    "on_session_stop",
    "on_user_prompt",
    "pre_tool_call",
    "post_tool_call",
    "pre_compaction",
    "post_compaction",
    "llm_http_response",
];

/// Name every malformed shell-hook entry that startup parsing would drop or
/// degrade. The same diagnostics are suitable for doctor output, avoiding a
/// mistyped guard hook looking installed while never running.
#[must_use]
pub fn hook_config_problems(hooks: Option<&serde_yaml_ng::Value>) -> Vec<String> {
    let Some(hooks) = hooks else {
        return Vec::new();
    };
    if !hooks.is_mapping() {
        let empty = matches!(hooks, serde_yaml_ng::Value::Null)
            || hooks.as_str().is_some_and(str::is_empty)
            || hooks.as_sequence().is_some_and(Vec::is_empty)
            || hooks.as_bool() == Some(false);
        return if empty {
            Vec::new()
        } else {
            vec!["hooks: must map event names to lists of hooks".to_owned()]
        };
    }
    let mut problems = Vec::new();
    for (event, entries) in hooks.as_mapping().into_iter().flatten() {
        let Some(event) = event.as_str() else {
            problems.push("hooks: event names must be strings".to_owned());
            continue;
        };
        if matches!(event, "output_spill" | "outbound") {
            continue;
        }
        if event == "fail_closed_default" {
            if !entries.is_bool() {
                problems.push(
                    "hooks.fail_closed_default must be a boolean; using false (fail open)"
                        .to_owned(),
                );
            }
            continue;
        }
        if event == crate::plugins::LLM_HTTP_RESPONSE_HOOK {
            problems.push(format!(
                "hook event '{event}' is Python-plugin-only: shell hooks cannot return its directive, so this registration is refused"
            ));
            continue;
        }
        if !SHELL_HOOK_EVENTS.contains(&event) {
            problems.push(format!("unknown hook event '{event}' in hooks: config"));
            continue;
        }
        if entries.is_null() {
            continue;
        }
        let Some(entries) = entries.as_sequence() else {
            problems.push(format!("hooks.{event} must be a list of hook definitions"));
            continue;
        };
        for (index, entry) in entries.iter().enumerate() {
            hook_entry_problems(event, index, entry, &mut problems);
        }
    }
    problems
}

fn hook_entry_problems(
    event: &str,
    index: usize,
    entry: &serde_yaml_ng::Value,
    problems: &mut Vec<String>,
) {
    let prefix = format!("hooks.{event}[{index}]");
    let Some(mapping) = entry.as_mapping() else {
        problems.push(format!("{prefix} must be a mapping with a 'command' key"));
        return;
    };
    if mapping
        .get(serde_yaml_ng::Value::String("command".to_owned()))
        .and_then(serde_yaml_ng::Value::as_str)
        .is_none_or(|command| command.trim().is_empty())
    {
        problems.push(format!("{prefix} needs a non-empty command string"));
    }
    if let Some(timeout) = mapping.get(serde_yaml_ng::Value::String("timeout".to_owned()))
        && timeout.as_i64().is_none_or(|timeout| timeout < 1)
    {
        problems.push(format!(
            "{prefix}.timeout must be a positive int; using the default"
        ));
    }
    if let Some(matcher) = mapping
        .get(serde_yaml_ng::Value::String("matcher".to_owned()))
        .and_then(serde_yaml_ng::Value::as_str)
        .filter(|matcher| !matcher.is_empty())
        && regex::Regex::new(matcher).is_err()
    {
        problems.push(format!(
            "{prefix}: matcher {matcher:?} is not a valid regex, so it only matches a tool with exactly that name"
        ));
    }
}

/// Validate the `requires_plugins` declarations of one plugin, fail-closed.
///
/// The declaration count is capped at [`MAX_PLUGIN_DEPENDENCIES`], every
/// dependency id must be a valid plugin slug, a plugin may not depend on
/// itself, dependency ids must be unique, and every version range must pass
/// `validate_plugin_version_range`. A malformed declaration is rejected as a
/// whole so a manifest can never load partially validated.
pub fn validate_plugin_dependencies(
    plugin: &str,
    dependencies: &[PluginDependency],
) -> HermesResult<()> {
    if dependencies.len() > MAX_PLUGIN_DEPENDENCIES {
        return Err(HermesError::Security(format!(
            "plugin '{plugin}' declares {} dependencies, above the maximum of {MAX_PLUGIN_DEPENDENCIES}",
            dependencies.len()
        )));
    }
    let mut seen = BTreeSet::new();
    for dependency in dependencies {
        validate_slug(&dependency.id, "plugin dependency").map_err(|err| {
            HermesError::Validation(format!(
                "plugin '{plugin}' declares an invalid dependency id: {err}"
            ))
        })?;
        if dependency.id == plugin {
            return Err(HermesError::Validation(format!(
                "plugin '{plugin}' declares a dependency on itself"
            )));
        }
        if let Some(range) = &dependency.version_range {
            validate_plugin_version_range(range).map_err(|err| {
                HermesError::Validation(format!(
                    "plugin '{plugin}' declares an invalid version range for dependency '{}': {err}",
                    dependency.id
                ))
            })?;
        }
        if !seen.insert(dependency.id.clone()) {
            return Err(HermesError::Validation(format!(
                "plugin '{plugin}' declares duplicate dependency '{}'",
                dependency.id
            )));
        }
    }
    Ok(())
}

/// One plugin's admission entry for dependency-ordered loading: its registry
/// key, manifest name, and declared dependencies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginLoadEntry {
    /// Registry key the plugin is admitted under (its directory or lockfile name).
    pub key: String,
    /// Manifest name (plugin slug).
    pub name: String,
    /// Declared `requires_plugins` dependencies.
    pub dependencies: Vec<PluginDependency>,
}

/// Deterministic dependency-aware load order for one admission pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginLoadOrder {
    /// Registry keys in load order: dependencies before dependents,
    /// alphabetical within a batch.
    pub order: Vec<String>,
    /// `(dependent key, missing dependency id)` pairs for declared dependencies
    /// absent from the admission pass, in deterministic order. Advisory: the
    /// dependent still loads and probes availability at runtime.
    pub missing_dependencies: Vec<(String, String)>,
}

/// First manifest name claimed by more than one registry key, with its claimant
/// keys in admission order.
fn first_duplicate_plugin_name(entries: &[PluginLoadEntry]) -> Option<(String, Vec<String>)> {
    let mut claimants: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for entry in entries {
        claimants
            .entry(entry.name.as_str())
            .or_default()
            .push(entry.key.as_str());
    }
    claimants
        .into_iter()
        .find(|(_, keys)| keys.len() > 1)
        .map(|(name, keys)| {
            (
                name.to_owned(),
                keys.into_iter().map(str::to_owned).collect(),
            )
        })
}

/// Resolve the deterministic, dependency-aware load order of one admission pass.
///
/// Dependencies load before their dependents, alphabetical within each ready
/// batch (Kahn's algorithm over keys sorted once), and a dependency id resolves
/// against registry keys first, then manifest names (first key in alphabetical
/// order wins). A declared dependency that resolves to nothing is recorded in
/// [`PluginLoadOrder::missing_dependencies`] and never removes the dependent.
///
/// Fail-closed conditions are never guessed: a plugin id claimed by two
/// different registry keys (a collision can only be a forged manifest), a
/// manifest name that shadows a different plugin's registry key (ambiguous
/// cross-namespace resolution), malformed dependency declarations supplied by a
/// direct caller, and a dependency cycle including a self-dependency (an
/// unresolvable graph must never silently load in an order that violates the
/// declared ordering).
pub fn resolve_plugin_load_order(entries: &[PluginLoadEntry]) -> HermesResult<PluginLoadOrder> {
    let mut keys: Vec<&str> = entries.iter().map(|entry| entry.key.as_str()).collect();
    keys.sort_unstable();
    if let Some(duplicate) = keys.windows(2).find_map(|pair| match pair {
        [a, b] if a == b => Some(*a),
        _ => None,
    }) {
        return Err(HermesError::Security(format!(
            "duplicate plugin registry key '{duplicate}' in admission pass"
        )));
    }
    let mut by_name: BTreeMap<&str, &str> = BTreeMap::new();
    let key_set: BTreeSet<&str> = keys.iter().copied().collect();
    for entry in entries {
        validate_slug(&entry.key, "plugin")?;
        validate_slug(&entry.name, "plugin")?;
        // Raw admission entries may bypass manifest validation, so validate the
        // dependency declarations here too: invalid ids, too many declarations,
        // or overlong ranges must fail closed even for direct callers.
        validate_plugin_dependencies(&entry.name, &entry.dependencies)?;
        // A manifest name that is also a different plugin's registry key makes
        // dependency resolution ambiguous (a dependency id could refer to either
        // namespace). Only a forged or confused manifest can produce this.
        if entry.name != entry.key && key_set.contains(entry.name.as_str()) {
            return Err(HermesError::Security(format!(
                "plugin '{}' manifest name '{}' shadows another plugin's registry key",
                entry.key, entry.name
            )));
        }
        // First key in alphabetical order claims the manifest name.
        by_name
            .entry(entry.name.as_str())
            .or_insert(entry.key.as_str());
    }
    if let Some((name, claimants)) = first_duplicate_plugin_name(entries) {
        return Err(HermesError::Security(format!(
            "plugin id '{name}' is claimed by multiple registry keys ({})",
            claimants.join(", ")
        )));
    }

    let mut edges: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let mut missing_dependencies: Vec<(String, String)> = Vec::new();
    for &key in &keys {
        edges.insert(key, BTreeSet::new());
    }
    for entry in entries {
        for dependency in &entry.dependencies {
            if dependency.id == entry.name || dependency.id == entry.key {
                return Err(HermesError::Validation(format!(
                    "plugin '{}' declares a dependency on itself",
                    entry.key
                )));
            }
            let resolved = if edges.contains_key(dependency.id.as_str()) {
                Some(dependency.id.as_str())
            } else {
                by_name.get(dependency.id.as_str()).copied()
            };
            match resolved {
                Some(resolved) => {
                    edges
                        .get_mut(entry.key.as_str())
                        .ok_or_else(|| {
                            HermesError::Security(format!(
                                "plugin '{}' is not part of the admission pass",
                                entry.key
                            ))
                        })?
                        .insert(resolved);
                }
                None => missing_dependencies.push((entry.key.clone(), dependency.id.clone())),
            }
        }
    }
    missing_dependencies.sort();

    let mut ordered: Vec<String> = Vec::with_capacity(keys.len());
    let mut done: BTreeSet<&str> = BTreeSet::new();
    loop {
        let ready: Vec<&str> = keys
            .iter()
            .copied()
            .filter(|key| {
                !done.contains(key)
                    && edges.get(key).is_some_and(|dependencies| {
                        dependencies
                            .iter()
                            .all(|dependency| done.contains(dependency))
                    })
            })
            .collect();
        if ready.is_empty() {
            break;
        }
        for key in ready {
            done.insert(key);
            ordered.push(key.to_owned());
        }
    }
    if ordered.len() != keys.len() {
        let cyclic: Vec<&str> = keys
            .iter()
            .copied()
            .filter(|key| !done.contains(key))
            .collect();
        return Err(HermesError::Security(format!(
            "plugin dependency cycle detected among ({})",
            cyclic.join(", ")
        )));
    }
    Ok(PluginLoadOrder {
        order: ordered,
        missing_dependencies,
    })
}

/// Strict dependency-aware activation order for one enabled set.
///
/// Missing or disabled dependencies fail closed, unlike the advisory planning
/// resolver. Duplicate ids, self-dependencies, and cycles propagate from
/// [`resolve_plugin_load_order`].
pub fn resolve_plugin_activation_order(
    entries: &[PluginLoadEntry],
) -> HermesResult<PluginLoadOrder> {
    let order = resolve_plugin_load_order(entries)?;
    if let Some((dependent, dependency)) = order.missing_dependencies.first() {
        return Err(HermesError::Validation(format!(
            "plugin '{dependent}' requires '{dependency}', which is not installed or enabled"
        )));
    }
    Ok(order)
}

/// Lifecycle state of one plugin inside a [`PluginLifecycleLedger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PluginLifecycleState {
    /// Verified and admitted by discovery, not yet active.
    Discovered,
    /// Active: hooks registered, receives events under its activation identity.
    Enabled,
    /// Verified but inactive: registrations removed, receives no events.
    Disabled,
    /// Removed from the manager; it must be re-admitted by discovery before it
    /// can be enabled again.
    Unloaded,
}

/// One tracked plugin in a [`PluginLifecycleLedger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PluginLifecycleRecord {
    state: PluginLifecycleState,
    /// Monotonic activation identity minted by every `enable`/`reload`; `0`
    /// while the plugin has never been activated (or after re-admission
    /// discarded a stale identity).
    activation: u64,
}

/// Lifecycle ledger for one plugin manager: tracks each plugin's lifecycle
/// state and activation identity, enforcing safe transitions.
///
/// `enable`/`reload` mint a fresh activation identity on every activation so a
/// reload listener can compare identities and rewire handlers only when the
/// identity changed. Transitions that have no upstream meaning fail closed
/// instead of being guessed. Unloading an enabled plugin means re-enabling it
/// requires a fresh discovery pass: the plugin's files may have been replaced
/// while it was gone, so activation without re-verification is refused.
///
/// This ledger is not the authoritative activation security fence. The
/// generation-fenced [`PluginActivationHost`](crate::plugin_sdk::PluginActivationHost)
/// is authoritative for SDK callback and route activation. The ledger tracks
/// manager-visible lifecycle transitions and hook attachment only.
#[derive(Debug, Clone, Default)]
pub struct PluginLifecycleLedger {
    plugins: BTreeMap<String, PluginLifecycleRecord>,
    next_activation: u64,
    /// Optional live hook registry that this ledger rewires. Attaching a
    /// registry turns lifecycle transitions into real unregister/re-register
    /// seams: `enable`, `reload`, `disable`, and `unload` all remove the
    /// owner's stale hooks and event subscriptions before activation code
    /// registers its new set.
    hook_registry: Option<Arc<Mutex<PluginHookRegistry>>>,
}

impl PluginLifecycleLedger {
    /// Construct an empty ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach the live hook registry whose registrations this ledger manages.
    ///
    /// The ledger never invokes plugin callbacks itself; it only calls
    /// [`PluginHookRegistry::unregister_plugin`] when an activation identity
    /// changes or a plugin is disabled/unloaded. The plugin's activation code
    /// is then responsible for registering the new callback set.
    pub fn attach_hook_registry(&mut self, registry: Arc<Mutex<PluginHookRegistry>>) {
        self.hook_registry = Some(registry);
    }

    /// The attached hook registry, if any.
    #[must_use]
    pub fn hook_registry(&self) -> Option<Arc<Mutex<PluginHookRegistry>>> {
        self.hook_registry.as_ref().map(Arc::clone)
    }

    fn rewire_owner(&self, name: &str) -> HermesResult<()> {
        let Some(registry) = self.hook_registry.as_ref() else {
            return Ok(());
        };
        let mut registry = lock_or_fail(registry.as_ref(), "hook registry")?;
        registry.unregister_plugin(name)?;
        Ok(())
    }

    /// Tracked plugin names, in deterministic sorted order.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.plugins.keys().cloned().collect()
    }

    /// Lifecycle state of `name`, or `None` when it was never admitted.
    #[must_use]
    pub fn state(&self, name: &str) -> Option<PluginLifecycleState> {
        self.plugins.get(name).map(|record| record.state)
    }

    /// Activation identity of `name`, or `None` when it was never admitted.
    ///
    /// The identity is minted by `enable`/`reload` and survives `disable` and
    /// `unload` so listeners can tell a stale activation from a live one.
    #[must_use]
    pub fn activation(&self, name: &str) -> Option<u64> {
        self.plugins.get(name).map(|record| record.activation)
    }

    /// Activation identity of `name` while it is enabled, else `None`.
    #[must_use]
    pub fn active_activation(&self, name: &str) -> Option<u64> {
        self.plugins
            .get(name)
            .filter(|record| record.state == PluginLifecycleState::Enabled)
            .map(|record| record.activation)
    }

    fn record_mut(&mut self, name: &str) -> HermesResult<&mut PluginLifecycleRecord> {
        self.plugins
            .get_mut(name)
            .ok_or_else(|| HermesError::NotFound(format!("plugin '{name}' was never admitted")))
    }

    fn mint_activation(&mut self) -> u64 {
        self.next_activation = self.next_activation.saturating_add(1);
        self.next_activation
    }

    /// Admit a plugin reported by a discovery sweep.
    ///
    /// Idempotent for a plugin already tracked in any non-unloaded state (a
    /// forced sweep reuses the live activation). Re-admits an unloaded plugin
    /// as [`PluginLifecycleState::Discovered`] and discards its stale
    /// activation identity because the code that identity pointed at is gone.
    pub fn admit(&mut self, name: &str) -> HermesResult<PluginLifecycleState> {
        validate_slug(name, "plugin")?;
        match self.plugins.get(name).map(|record| record.state) {
            Some(
                state @ (PluginLifecycleState::Discovered
                | PluginLifecycleState::Enabled
                | PluginLifecycleState::Disabled),
            ) => Ok(state),
            Some(PluginLifecycleState::Unloaded) | None => {
                // Re-admission starts a fresh lifetime; stale registrations from
                // the previous lifetime must not survive it. Rewire first so a
                // poisoned registry lock cannot leave a mutated ledger behind.
                self.rewire_owner(name)?;
                let state = PluginLifecycleState::Discovered;
                self.plugins.insert(
                    name.to_owned(),
                    PluginLifecycleRecord {
                        state,
                        activation: 0,
                    },
                );
                Ok(state)
            }
        }
    }

    /// Enable a discovered or disabled plugin, minting a fresh activation
    /// identity. Enabling an already-enabled plugin is a no-op that keeps its
    /// identity. Enabling an unloaded plugin fails closed: its files must be
    /// re-discovered and re-verified first.
    pub fn enable(&mut self, name: &str) -> HermesResult<PluginLifecycleState> {
        validate_slug(name, "plugin")?;
        let state = self.record_mut(name)?.state;
        match state {
            PluginLifecycleState::Discovered | PluginLifecycleState::Disabled => {
                self.rewire_owner(name)?;
                let activation = self.mint_activation();
                let next_state = {
                    let record = self.record_mut(name)?;
                    record.state = PluginLifecycleState::Enabled;
                    record.activation = activation;
                    record.state
                };
                Ok(next_state)
            }
            PluginLifecycleState::Enabled => Ok(state),
            PluginLifecycleState::Unloaded => Err(HermesError::Security(format!(
                "plugin '{name}' was unloaded and must be re-discovered before it can be enabled"
            ))),
        }
    }

    /// Disable a discovered or enabled plugin. Disabling an already-disabled
    /// plugin is a no-op. The last activation identity is retained so
    /// listeners can recognize registrations belonging to it.
    pub fn disable(&mut self, name: &str) -> HermesResult<PluginLifecycleState> {
        validate_slug(name, "plugin")?;
        let state = self.record_mut(name)?.state;
        match state {
            PluginLifecycleState::Discovered | PluginLifecycleState::Enabled => {
                self.rewire_owner(name)?;
                let next_state = {
                    let record = self.record_mut(name)?;
                    record.state = PluginLifecycleState::Disabled;
                    record.state
                };
                Ok(next_state)
            }
            PluginLifecycleState::Disabled => Ok(state),
            PluginLifecycleState::Unloaded => Err(HermesError::Security(format!(
                "plugin '{name}' was unloaded and must be re-discovered before it can be disabled"
            ))),
        }
    }

    /// Reload an enabled plugin, minting a fresh activation identity so reload
    /// listeners can rewire handlers. Reloading a plugin that is not active
    /// fails closed.
    pub fn reload(&mut self, name: &str) -> HermesResult<PluginLifecycleState> {
        validate_slug(name, "plugin")?;
        let state = self.record_mut(name)?.state;
        match state {
            PluginLifecycleState::Enabled => {
                // The fresh activation identity invalidates every handler
                // registered by the previous lifetime. Rewire first so a
                // poisoned registry lock cannot leave a mutated ledger behind.
                self.rewire_owner(name)?;
                let activation = self.mint_activation();
                let next_state = {
                    let record = self.record_mut(name)?;
                    record.state = PluginLifecycleState::Enabled;
                    record.activation = activation;
                    record.state
                };
                Ok(next_state)
            }
            PluginLifecycleState::Discovered => Err(HermesError::Validation(format!(
                "plugin '{name}' is discovered but not active; enable it instead of reloading"
            ))),
            PluginLifecycleState::Disabled => Err(HermesError::Validation(format!(
                "plugin '{name}' is disabled; enable it instead of reloading"
            ))),
            PluginLifecycleState::Unloaded => Err(HermesError::Security(format!(
                "plugin '{name}' was unloaded and must be re-discovered before it can be reloaded"
            ))),
        }
    }

    /// Unload a discovered, enabled, or disabled plugin. Unloading an absent or
    /// already-unloaded plugin fails closed. The last activation identity is
    /// retained on the record for audit; re-admission discards it.
    pub fn unload(&mut self, name: &str) -> HermesResult<PluginLifecycleState> {
        validate_slug(name, "plugin")?;
        let state = self.record_mut(name)?.state;
        match state {
            PluginLifecycleState::Unloaded => Err(HermesError::Validation(format!(
                "plugin '{name}' is already unloaded"
            ))),
            PluginLifecycleState::Discovered
            | PluginLifecycleState::Enabled
            | PluginLifecycleState::Disabled => {
                self.rewire_owner(name)?;
                let next_state = {
                    let record = self.record_mut(name)?;
                    record.state = PluginLifecycleState::Unloaded;
                    record.state
                };
                Ok(next_state)
            }
        }
    }
}

/// Callback signature for plugin hook and event registrations: receives the
/// event payload and may return one JSON result value.
pub type PluginCallbackFn =
    dyn Fn(&serde_json::Value) -> HermesResult<Option<serde_json::Value>> + Send + Sync;

/// One hook registration owned by a plugin.
#[derive(Clone)]
struct PluginHookRegistration {
    owner: String,
    callback_id: u64,
    callback: Arc<PluginCallbackFn>,
}

/// One event subscription owned by a plugin.
#[derive(Clone)]
struct PluginEventSubscription {
    owner: String,
    callback_id: u64,
    callback: Arc<PluginCallbackFn>,
}

/// One hook result delivered in registration order.
#[derive(Debug, Clone, PartialEq)]
pub struct PluginHookResult {
    /// Owning plugin slug.
    pub owner: String,
    /// JSON value the callback returned.
    pub value: serde_json::Value,
}

/// One isolated callback failure.
///
/// A failing or panicking callback never aborts the dispatch loop; its error is
/// reported here once per distinct failure (`first_report` is `false` for
/// identical repeats). `error` is always the output of the failure sanitizer:
/// credential shapes and configured path prefixes are redacted, terminal
/// control and bidi characters are escaped, and the result is truncated. A
/// panic payload never enters this field: `catch_unwind` discards it and records
/// a fixed message. `catch_unwind` cannot suppress the process's panic-hook
/// output; only the structured outcome records are guaranteed payload-free.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginHookFailure {
    /// Owning plugin slug.
    pub owner: String,
    /// Hook or event name the callback was dispatched for.
    pub surface: String,
    /// Monotonic registration identifier of the failing callback.
    pub callback_id: u64,
    /// Redacted, path-scrubbed, control-escaped, truncated error text.
    pub error: String,
    /// Whether this is the first report of this distinct failure.
    pub first_report: bool,
}

/// Outcome of one [`PluginHookRegistry::dispatch_hook`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PluginHookOutcome {
    /// Non-`None` callback results in registration order.
    pub results: Vec<PluginHookResult>,
    /// Isolated callback failures in registration order.
    pub failures: Vec<PluginHookFailure>,
}

/// Outcome of one non-blocking [`PluginHookRegistry::dispatch_event`].
///
/// Event delivery is asynchronous: this result reports whether the emit was
/// accepted by the bounded queue, not whether subscribers have run. Call
/// [`PluginHookRegistry::flush_events`] to wait for completion and collect
/// subscriber failures.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginEventOutcome {
    /// Subscriber invocations accepted into the queue. Zero when the emit was
    /// dropped (overflow, recursion cap) or nobody subscribed.
    pub attempted: usize,
    /// Whether the emit was accepted by the event-bus worker queue.
    pub queued: bool,
    /// Queue depth after this emit (or while the emit was dropped).
    pub queue_depth: usize,
    /// Whether the emit was dropped because [`MAX_EVENT_PENDING`] events were
    /// already queued.
    pub overflow_dropped: bool,
    /// Whether the emit was dropped because the event-bus recursion depth cap
    /// was already exhausted by enclosing emits.
    pub depth_cap_dropped: bool,
}

/// Result of [`PluginHookRegistry::flush_events`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PluginEventFlushOutcome {
    /// Subscriber invocations completed since the previous flush.
    pub delivered: usize,
    /// Isolated subscriber failures recorded since the previous flush, in
    /// delivery order. The internal buffer is bounded; the oldest records are
    /// evicted first if no flush drains it.
    pub failures: Vec<PluginHookFailure>,
    /// Cumulative emits dropped because the pending queue was full.
    pub overflow_dropped: u64,
    /// Cumulative emits dropped by the recursion-depth cap.
    pub depth_cap_dropped: u64,
}

/// Report of one [`PluginHookRegistry::unregister_plugin`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PluginUnregisterReport {
    /// Hook registrations removed.
    pub hooks: usize,
    /// Event subscriptions removed.
    pub events: usize,
}

thread_local! {
    static EVENT_EMIT_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Failure-report deduplication key. `callback_id` is part of the identity, so
/// two callbacks owned by the same plugin reporting the same text are distinct
/// failures.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ReportedFailureKey {
    kind: String,
    surface: String,
    owner: String,
    callback_id: u64,
    error: String,
}

/// Bounded FIFO/set bookkeeping for reported failures. The set provides O(log n)
/// deduplication and the queue tracks insertion order for oldest-first eviction.
#[derive(Debug, Default)]
struct ReportedFailureTracker {
    set: BTreeSet<ReportedFailureKey>,
    order: VecDeque<ReportedFailureKey>,
    per_owner: BTreeMap<String, usize>,
}

impl ReportedFailureTracker {
    fn len(&self) -> usize {
        self.set.len()
    }

    fn owner_len(&self, owner: &str) -> usize {
        self.per_owner.get(owner).copied().unwrap_or(0)
    }

    fn insert(&mut self, key: ReportedFailureKey) -> bool {
        if self.set.contains(&key) {
            return false;
        }
        while self.set.len() >= MAX_REPORTED_FAILURES && self.evict_oldest() {}
        while self.per_owner.get(&key.owner).copied().unwrap_or(0)
            >= MAX_REPORTED_FAILURES_PER_OWNER
            && self.evict_oldest_for_owner(&key.owner)
        {}
        let owner = key.owner.clone();
        if self.set.insert(key.clone()) {
            self.order.push_back(key);
            *self.per_owner.entry(owner).or_insert(0) += 1;
            true
        } else {
            false
        }
    }

    fn evict_oldest(&mut self) -> bool {
        self.order.pop_front().is_some_and(|old| {
            if self.set.remove(&old) {
                self.decrement_owner(&old.owner);
            }
            true
        })
    }

    fn evict_oldest_for_owner(&mut self, owner: &str) -> bool {
        let Some(position) = self.order.iter().position(|key| key.owner == owner) else {
            return false;
        };
        let Some(old) = self.order.remove(position) else {
            return false;
        };
        if self.set.remove(&old) {
            self.decrement_owner(owner);
        }
        true
    }

    fn decrement_owner(&mut self, owner: &str) {
        let remove_owner = self.per_owner.get_mut(owner).is_some_and(|count| {
            *count = count.saturating_sub(1);
            *count == 0
        });
        if remove_owner {
            self.per_owner.remove(owner);
        }
    }

    fn retain_owner_removed(&mut self, owner: &str) {
        self.set.retain(|key| key.owner != owner);
        self.order.retain(|key| key.owner != owner);
        self.per_owner.remove(owner);
    }
}

/// Shared failure recorder used by synchronous hook dispatch and the event-bus
/// worker. Clones share the same bounded deduplication state.
#[derive(Debug, Clone, Default)]
struct PluginFailureReporter {
    reported_failures: Arc<Mutex<ReportedFailureTracker>>,
}

impl PluginFailureReporter {
    fn record(
        &self,
        kind: &str,
        surface: &str,
        owner: &str,
        callback_id: u64,
        error: &str,
    ) -> HermesResult<PluginHookFailure> {
        let sanitized = sanitize_plugin_failure_error(error);
        let key = ReportedFailureKey {
            kind: kind.to_owned(),
            surface: surface.to_owned(),
            owner: owner.to_owned(),
            callback_id,
            error: sanitized.clone(),
        };
        let mut tracker = lock_or_fail(self.reported_failures.as_ref(), "failure reporter")?;
        let first_report = tracker.insert(key);
        Ok(PluginHookFailure {
            owner: owner.to_owned(),
            surface: surface.to_owned(),
            callback_id,
            error: sanitized,
            first_report,
        })
    }

    fn retain_owner_removed(&self, owner: &str) -> HermesResult<()> {
        let mut tracker = lock_or_fail(self.reported_failures.as_ref(), "failure reporter")?;
        tracker.retain_owner_removed(owner);
        Ok(())
    }

    fn len(&self) -> HermesResult<usize> {
        Ok(lock_or_fail(self.reported_failures.as_ref(), "failure reporter")?.len())
    }

    fn owner_len(&self, owner: &str) -> HermesResult<usize> {
        Ok(lock_or_fail(self.reported_failures.as_ref(), "failure reporter")?.owner_len(owner))
    }
}

/// One queued event emit. Subscriber callbacks are snapshotted at emit time so
/// a later unregister cannot mutate a delivery already accepted by the queue.
struct PluginEventJob {
    event: String,
    payload: serde_json::Value,
    subscribers: Vec<PluginEventSubscription>,
    depth: usize,
}

/// Mutable event-bus state guarded by one mutex and notified by one condvar.
#[derive(Default)]
struct EventBusState {
    queue: VecDeque<PluginEventJob>,
    in_flight: usize,
    worker_alive: bool,
    worker_thread: Option<ThreadId>,
    shutting_down: bool,
    overflow_dropped: u64,
    depth_cap_dropped: u64,
    delivered_since_flush: usize,
    failures: VecDeque<PluginHookFailure>,
    fatal_error: Option<String>,
}

/// Shared state behind one event-bus worker.
struct EventBusInner {
    state: Mutex<EventBusState>,
    idle: Condvar,
    worker: Mutex<Option<JoinHandle<()>>>,
    reporter: PluginFailureReporter,
    handles: AtomicU64,
}

impl EventBusInner {
    fn lock_state(&self) -> HermesResult<MutexGuard<'_, EventBusState>> {
        lock_or_fail(&self.state, "event bus")
    }

    fn lock_worker(&self) -> HermesResult<MutexGuard<'_, Option<JoinHandle<()>>>> {
        lock_or_fail(&self.worker, "event worker")
    }
}

/// Bounded non-blocking event bus. Each registry handle clones this value; the
/// worker thread is shared and stops after the last handle is dropped or
/// [`PluginHookRegistry::shutdown_events`] is called.
struct EventBus {
    inner: Arc<EventBusInner>,
}

impl EventBus {
    fn new(reporter: PluginFailureReporter) -> Self {
        Self {
            inner: Arc::new(EventBusInner {
                state: Mutex::new(EventBusState::default()),
                idle: Condvar::new(),
                worker: Mutex::new(None),
                reporter,
                handles: AtomicU64::new(1),
            }),
        }
    }

    fn ensure_worker(&self) -> HermesResult<()> {
        {
            let state = self.inner.lock_state()?;
            if let Some(error) = state.fatal_error.as_deref() {
                return Err(event_worker_failed(error));
            }
            if state.shutting_down {
                return Err(HermesError::Validation(
                    "plugin event bus is shut down".to_owned(),
                ));
            }
        }
        let mut worker = self.inner.lock_worker()?;
        if worker.as_ref().is_some_and(|handle| !handle.is_finished()) {
            return Ok(());
        }
        if let Some(finished) = worker.take() {
            // The worker is already finished; joining cannot block on a live
            // subscriber. A panic here is only possible from worker logic bugs,
            // and is surfaced as a clean error instead of propagating.
            finished.join().map_err(|_| {
                HermesError::Security("plugin event worker terminated unexpectedly".to_owned())
            })?;
        }
        {
            let state = self.inner.lock_state()?;
            if let Some(error) = state.fatal_error.as_deref() {
                return Err(event_worker_failed(error));
            }
            if state.shutting_down {
                return Err(HermesError::Validation(
                    "plugin event bus is shut down".to_owned(),
                ));
            }
        }
        let weak = Arc::downgrade(&self.inner);
        let handle = thread::Builder::new()
            .name("hermes-plugin-events".to_owned())
            .spawn(move || event_bus_worker(&weak))
            .map_err(HermesError::Io)?;
        *worker = Some(handle);
        // Publish liveness before returning so a concurrent `shutdown` cannot
        // observe `worker_alive == false` after the spawn and skip waiting for
        // the worker to drain. The worker re-affirms `worker_alive` once it owns
        // the state lock; the shape here matches the existing worker-then-state
        // lock order.
        {
            let mut state = self.inner.lock_state()?;
            // Do not resurrect liveness if a concurrent shutdown or fatal
            // transition already won the race and let the new worker exit.
            if !state.shutting_down && state.fatal_error.is_none() {
                state.worker_alive = true;
            }
        }
        Ok(())
    }

    fn dispatch(
        &self,
        event: &str,
        payload: &serde_json::Value,
        subscriptions: Vec<PluginEventSubscription>,
    ) -> HermesResult<PluginEventOutcome> {
        let depth = EVENT_EMIT_DEPTH.with(|current| current.get().saturating_add(1));
        let mut outcome = PluginEventOutcome::default();
        if depth > MAX_PLUGIN_EVENT_EMIT_DEPTH {
            let mut state = self.inner.lock_state()?;
            state.depth_cap_dropped = state.depth_cap_dropped.saturating_add(1);
            outcome.depth_cap_dropped = true;
            outcome.queue_depth = state.queue.len();
            return Ok(outcome);
        }
        if subscriptions.is_empty() {
            return Ok(outcome);
        }
        self.ensure_worker()?;
        let mut state = self.inner.lock_state()?;
        if let Some(error) = state.fatal_error.as_deref() {
            return Err(event_worker_failed(error));
        }
        if state.shutting_down {
            return Err(HermesError::Validation(
                "plugin event bus is shut down".to_owned(),
            ));
        }
        let pending = state.queue.len().saturating_add(state.in_flight);
        if pending >= MAX_EVENT_PENDING {
            state.overflow_dropped = state.overflow_dropped.saturating_add(1);
            outcome.overflow_dropped = true;
            outcome.queue_depth = state.queue.len();
            return Ok(outcome);
        }
        outcome.attempted = subscriptions.len();
        outcome.queued = true;
        state.queue.push_back(PluginEventJob {
            event: event.to_owned(),
            payload: payload.clone(),
            subscribers: subscriptions,
            depth,
        });
        outcome.queue_depth = state.queue.len();
        drop(state);
        self.inner.idle.notify_one();
        Ok(outcome)
    }

    fn flush(&self, timeout: Duration) -> HermesResult<PluginEventFlushOutcome> {
        let current_thread = thread::current().id();
        let mut state = self.inner.lock_state()?;
        if state.worker_thread == Some(current_thread) {
            return Err(HermesError::Validation(
                "cannot flush the plugin event bus from its own worker callback".to_owned(),
            ));
        }
        if let Some(error) = state.fatal_error.as_deref() {
            return Err(event_worker_failed(error));
        }
        let deadline = Instant::now()
            .checked_add(clamp_event_bus_timeout(timeout))
            .unwrap_or_else(Instant::now);
        loop {
            if state.queue.is_empty() && state.in_flight == 0 {
                break;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(HermesError::Timeout(format!(
                    "plugin event bus did not flush within {timeout:?}; {} emit(s) pending",
                    state.queue.len().saturating_add(state.in_flight)
                )));
            }
            let (next, _) = self
                .inner
                .idle
                .wait_timeout(state, remaining)
                .map_err(|_| event_bus_condvar_poisoned())?;
            state = next;
            // The worker may fail fatally while this thread is parked; waking
            // must never turn that failure into a successful empty flush.
            if let Some(error) = state.fatal_error.as_deref() {
                return Err(event_worker_failed(error));
            }
        }
        // Also check after breaking out of the loop: the worker can publish a
        // fatal error together with the transition to an empty queue.
        if let Some(error) = state.fatal_error.as_deref() {
            return Err(event_worker_failed(error));
        }
        let failures: Vec<PluginHookFailure> = state.failures.drain(..).collect();
        let delivered = std::mem::take(&mut state.delivered_since_flush);
        Ok(PluginEventFlushOutcome {
            delivered,
            failures,
            overflow_dropped: state.overflow_dropped,
            depth_cap_dropped: state.depth_cap_dropped,
        })
    }

    fn shutdown(&self, timeout: Duration) -> HermesResult<()> {
        let current_thread = thread::current().id();
        let fatal = {
            let mut state = self.inner.lock_state()?;
            if state.worker_thread == Some(current_thread) {
                return Err(HermesError::Validation(
                    "cannot shut down the plugin event bus from its own worker callback".to_owned(),
                ));
            }
            state.shutting_down = true;
            let fatal = state.fatal_error.take();
            if fatal.is_some() {
                state.queue.clear();
            }
            fatal
        };
        self.inner.idle.notify_all();
        let deadline = Instant::now()
            .checked_add(clamp_event_bus_timeout(timeout))
            .unwrap_or_else(Instant::now);
        {
            let mut state = self.inner.lock_state()?;
            while state.worker_alive || !state.queue.is_empty() || state.in_flight != 0 {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(HermesError::Timeout(format!(
                        "plugin event bus did not shut down within {timeout:?}"
                    )));
                }
                let (next, _) = self
                    .inner
                    .idle
                    .wait_timeout(state, remaining)
                    .map_err(|_| event_bus_condvar_poisoned())?;
                state = next;
            }
        }
        let handle = self.inner.lock_worker()?.take();
        if let Some(handle) = handle {
            handle.join().map_err(|_| {
                HermesError::Security("plugin event worker terminated unexpectedly".to_owned())
            })?;
        }
        if let Some(error) = fatal {
            return Err(event_worker_failed(&error));
        }
        Ok(())
    }

    /// Remove queued (not yet in-flight) deliveries owned by `owner`. A
    /// callback already executing cannot be cancelled safely, but no stale
    /// queued subscriber survives a disable/reload/unload.
    fn remove_queued_owner(&self, owner: &str) -> HermesResult<()> {
        let mut state = self.inner.lock_state()?;
        let mut retained = VecDeque::with_capacity(state.queue.len());
        for mut job in state.queue.drain(..) {
            job.subscribers
                .retain(|subscription| subscription.owner != owner);
            if !job.subscribers.is_empty() {
                retained.push_back(job);
            }
        }
        state.queue = retained;
        self.inner.idle.notify_all();
        Ok(())
    }

    fn pending(&self) -> HermesResult<usize> {
        Ok(self.inner.lock_state()?.queue.len())
    }

    fn in_flight(&self) -> HermesResult<usize> {
        Ok(self.inner.lock_state()?.in_flight)
    }

    fn overflow_dropped(&self) -> HermesResult<u64> {
        Ok(self.inner.lock_state()?.overflow_dropped)
    }

    fn depth_cap_dropped(&self) -> HermesResult<u64> {
        Ok(self.inner.lock_state()?.depth_cap_dropped)
    }
}

fn event_bus_condvar_poisoned() -> HermesError {
    HermesError::Security(
        "plugin event bus condition lock is poisoned; refusing to use potentially inconsistent state"
            .to_owned(),
    )
}

/// Clamp a caller-supplied event-bus wait so `Instant::checked_add` cannot
/// overflow and collapse an enormous timeout into an immediate deadline.
fn clamp_event_bus_timeout(timeout: Duration) -> Duration {
    timeout.min(MAX_EVENT_BUS_WAIT)
}

fn event_worker_failed(error: &str) -> HermesError {
    HermesError::Security(format!("plugin event worker failed: {error}"))
}

impl Clone for EventBus {
    fn clone(&self) -> Self {
        self.inner.handles.fetch_add(1, Ordering::Relaxed);
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl Drop for EventBus {
    fn drop(&mut self) {
        if self.inner.handles.fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        // Drop is cleanup only and cannot report poison. If the state lock is
        // poisoned the worker also fails its next lock and exits; the notify
        // still wakes it so no thread is left parked.
        if let Ok(mut state) = self.inner.state.lock() {
            state.shutting_down = true;
            // Never execute queued callbacks on a worker whose registry is
            // already gone: only deliveries already in flight may finish.
            state.queue.clear();
        }
        self.inner.idle.notify_all();
    }
}

impl std::fmt::Debug for EventBus {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.inner.state.lock() {
            Ok(state) => formatter
                .debug_struct("EventBus")
                .field("pending", &state.queue.len())
                .field("in_flight", &state.in_flight)
                .field("worker_alive", &state.worker_alive)
                .field("overflow_dropped", &state.overflow_dropped)
                .field("depth_cap_dropped", &state.depth_cap_dropped)
                .field("fatal", &state.fatal_error.is_some())
                .finish(),
            Err(_) => formatter
                .debug_struct("EventBus")
                .field("state", &"poisoned")
                .finish(),
        }
    }
}

/// Dedicated event-bus worker. It catches callback panics through
/// `invoke_isolated`, drains accepted jobs before exiting on shutdown, and never
/// blocks an emitting thread.
fn event_bus_worker(inner: &Weak<EventBusInner>) {
    let Some(inner) = inner.upgrade() else {
        return;
    };
    let Ok(mut state) = inner.lock_state() else {
        return;
    };
    state.worker_alive = true;
    state.worker_thread = Some(thread::current().id());
    drop(state);
    loop {
        let job = {
            let Ok(mut state) = inner.lock_state() else {
                return;
            };
            loop {
                if let Some(job) = state.queue.pop_front() {
                    state.in_flight = state.in_flight.saturating_add(1);
                    break Some(job);
                }
                if state.shutting_down {
                    state.worker_alive = false;
                    state.worker_thread = None;
                    inner.idle.notify_all();
                    return;
                }
                state = match inner.idle.wait(state) {
                    Ok(next) => next,
                    Err(_) => return,
                };
            }
        };
        let Some(job) = job else {
            return;
        };
        let mut failures = Vec::new();
        let mut completed = 0usize;
        let mut worker_error = None;
        for subscription in &job.subscribers {
            EVENT_EMIT_DEPTH.with(|depth| depth.set(job.depth));
            match invoke_isolated(
                &inner.reporter,
                "event",
                &job.event,
                &subscription.owner,
                subscription.callback_id,
                &subscription.callback,
                &job.payload,
            ) {
                Ok(CallbackInvocation::Returned(_)) => {
                    completed = completed.saturating_add(1);
                }
                Ok(CallbackInvocation::Failed(failure)) => {
                    completed = completed.saturating_add(1);
                    failures.push(failure);
                }
                Err(error) => {
                    worker_error = Some(error);
                    break;
                }
            }
        }
        EVENT_EMIT_DEPTH.with(|depth| depth.set(0));
        let Ok(mut state) = inner.lock_state() else {
            return;
        };
        state.in_flight = state.in_flight.saturating_sub(1);
        state.delivered_since_flush = state.delivered_since_flush.saturating_add(completed);
        for failure in failures {
            if state.failures.len() >= MAX_RECORDED_EVENT_FAILURES {
                state.failures.pop_front();
            }
            state.failures.push_back(failure);
        }
        if let Some(error) = worker_error {
            state.fatal_error = Some(error.to_string());
            state.queue.clear();
            state.worker_alive = false;
            state.worker_thread = None;
            inner.idle.notify_all();
            return;
        }
        inner.idle.notify_all();
    }
}

/// Result of invoking one isolated callback.
enum CallbackInvocation {
    Returned(Option<serde_json::Value>),
    Failed(PluginHookFailure),
}

/// Invoke one callback with error and panic isolation, recording the failure
/// through the shared bounded reporter.
fn invoke_isolated(
    reporter: &PluginFailureReporter,
    kind: &str,
    surface: &str,
    owner: &str,
    callback_id: u64,
    callback: &Arc<PluginCallbackFn>,
    payload: &serde_json::Value,
) -> HermesResult<CallbackInvocation> {
    // `catch_unwind` prevents a panic payload from entering PluginHookFailure or
    // any structured outcome record. It cannot stop the host's installed panic
    // hook from printing process-level output for the unwinding thread.
    let invoked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| callback(payload)));
    match invoked {
        Ok(Ok(value)) => Ok(CallbackInvocation::Returned(value)),
        Ok(Err(err)) => reporter
            .record(kind, surface, owner, callback_id, &err.to_string())
            .map(CallbackInvocation::Failed),
        Err(_) => reporter
            .record(
                kind,
                surface,
                owner,
                callback_id,
                "plugin callback panicked",
            )
            .map(CallbackInvocation::Failed),
    }
}

/// Registry of plugin-owned hook callbacks and event subscriptions with
/// per-plugin dispatch isolation.
///
/// Results are collected in registration order, every callback is isolated so
/// one failing or panicking plugin never aborts the dispatch loop or crashes
/// the manager or other plugins, identical failures are reported once
/// (`first_report`), and unloading a plugin removes every registration it owns.
///
/// Synchronous [`Self::dispatch_hook`] runs on the caller's thread.
/// [`Self::dispatch_event`] validates and snapshots subscribers, then returns
/// after queueing the emit on a bounded worker queue ([`MAX_EVENT_PENDING`]);
/// a slow subscriber cannot wedge the emitting thread or later subscribers. Use
/// [`Self::flush_events`] to wait for queued deliveries and collect failures,
/// and [`Self::shutdown_events`] for graceful shutdown. Registration and
/// synchronous dispatch share `&self`/`&mut self`, so the owner provides
/// synchronization. Nothing here is process-global except the recursion-depth
/// counter, which is per-thread.
#[derive(Clone)]
pub struct PluginHookRegistry {
    hooks: BTreeMap<String, Vec<PluginHookRegistration>>,
    events: BTreeMap<String, Vec<PluginEventSubscription>>,
    /// Monotonic callback registration ids, shared by registry clones so two
    /// cloned registries never fabricate the same callback identity.
    next_callback_id: Arc<AtomicU64>,
    /// Bounded distinct-failure deduplication state shared with the worker.
    reporter: PluginFailureReporter,
    event_bus: EventBus,
}

impl Default for PluginHookRegistry {
    fn default() -> Self {
        let reporter = PluginFailureReporter::default();
        Self {
            hooks: BTreeMap::new(),
            events: BTreeMap::new(),
            next_callback_id: Arc::new(AtomicU64::new(1)),
            event_bus: EventBus::new(reporter.clone()),
            reporter,
        }
    }
}

impl PluginHookRegistry {
    /// Construct an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register `callback` for `hook` on behalf of plugin `owner`.
    ///
    /// Fail-closed for an unknown hook name (only hooks with an enforced policy
    /// may be registered), for an invalid owner slug, and when the per-owner or
    /// registry-wide registration cap is already reached. The caller enforces
    /// the manifest capability gate before registering.
    pub fn register_hook(
        &mut self,
        owner: &str,
        hook: &str,
        callback: Arc<PluginCallbackFn>,
    ) -> HermesResult<()> {
        validate_slug(owner, "plugin")?;
        if plugin_hook_policy(hook).is_none() {
            return Err(HermesError::Validation(format!(
                "plugin hook '{hook}' is not supported"
            )));
        }
        let owner_registrations = self.hook_registrations_for_owner(owner);
        if owner_registrations >= MAX_HOOK_REGISTRATIONS_PER_OWNER {
            return Err(HermesError::Security(format!(
                "plugin '{owner}' already holds {owner_registrations} hook registrations, \
                 at the per-owner maximum of {MAX_HOOK_REGISTRATIONS_PER_OWNER}"
            )));
        }
        let total_registrations = self.hook_registration_count();
        if total_registrations >= MAX_HOOK_REGISTRATIONS_TOTAL {
            return Err(HermesError::Security(format!(
                "plugin hook registry already holds {total_registrations} registrations, \
                 at the total maximum of {MAX_HOOK_REGISTRATIONS_TOTAL}"
            )));
        }
        let callback_id = self.next_callback_id.fetch_add(1, Ordering::Relaxed);
        self.hooks
            .entry(hook.to_owned())
            .or_default()
            .push(PluginHookRegistration {
                owner: owner.to_owned(),
                callback_id,
                callback,
            });
        Ok(())
    }

    fn hook_registration_count(&self) -> usize {
        self.hooks.values().map(Vec::len).sum()
    }

    fn hook_registrations_for_owner(&self, owner: &str) -> usize {
        self.hooks
            .values()
            .flat_map(|registrations| registrations.iter())
            .filter(|registration| registration.owner == owner)
            .count()
    }

    /// Owners registered for `hook`, in registration order.
    #[must_use]
    pub fn hook_owners(&self, hook: &str) -> Vec<&str> {
        let Some(registrations) = self.hooks.get(hook) else {
            return Vec::new();
        };
        registrations
            .iter()
            .map(|registration| registration.owner.as_str())
            .collect()
    }

    /// Callback registration ids for `hook`, in registration order.
    #[must_use]
    pub fn hook_callback_ids(&self, hook: &str) -> Vec<u64> {
        self.hooks.get(hook).map_or_else(Vec::new, |registrations| {
            registrations
                .iter()
                .map(|registration| registration.callback_id)
                .collect()
        })
    }

    /// Whether at least one callback is registered for `hook`.
    #[must_use]
    pub fn has_hook(&self, hook: &str) -> bool {
        self.hooks
            .get(hook)
            .is_some_and(|registrations| !registrations.is_empty())
    }

    /// Dispatch `payload` to every callback registered for `hook`.
    ///
    /// Fail-closed for an unknown hook name. Every callback is invoked in
    /// registration order and isolated: a callback that returns an error or
    /// panics becomes one [`PluginHookFailure`] and the loop continues. Non-`None`
    /// results are collected in registration order.
    pub fn dispatch_hook(
        &self,
        hook: &str,
        payload: &serde_json::Value,
    ) -> HermesResult<PluginHookOutcome> {
        if plugin_hook_policy(hook).is_none() {
            return Err(HermesError::Validation(format!(
                "plugin hook '{hook}' is not supported"
            )));
        }
        let mut outcome = PluginHookOutcome::default();
        if let Some(registrations) = self.hooks.get(hook) {
            for registration in registrations {
                match invoke_isolated(
                    &self.reporter,
                    "hook",
                    hook,
                    &registration.owner,
                    registration.callback_id,
                    &registration.callback,
                    payload,
                ) {
                    Ok(CallbackInvocation::Returned(Some(value))) => {
                        outcome.results.push(PluginHookResult {
                            owner: registration.owner.clone(),
                            value,
                        });
                    }
                    Ok(CallbackInvocation::Returned(None)) => {}
                    Ok(CallbackInvocation::Failed(failure)) => outcome.failures.push(failure),
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(outcome)
    }

    /// Subscribe `callback` to `event` on behalf of plugin `owner`, appended in
    /// registration order. Fail-closed for an invalid owner slug or event name,
    /// for a new event beyond [`MAX_DISTINCT_PLUGIN_EVENTS`], and when the
    /// per-owner or registry-wide subscription cap is already reached.
    pub fn subscribe_event(
        &mut self,
        owner: &str,
        event: &str,
        callback: Arc<PluginCallbackFn>,
    ) -> HermesResult<()> {
        validate_slug(owner, "plugin")?;
        validate_plugin_event_name(event)?;
        if !self.events.contains_key(event) && self.events.len() >= MAX_DISTINCT_PLUGIN_EVENTS {
            return Err(HermesError::Security(format!(
                "plugin event registry already tracks {} distinct events, at the maximum of \
                 {MAX_DISTINCT_PLUGIN_EVENTS}",
                self.events.len()
            )));
        }
        let owner_subscriptions = self.event_subscriptions_for_owner(owner);
        if owner_subscriptions >= MAX_EVENT_SUBSCRIPTIONS_PER_OWNER {
            return Err(HermesError::Security(format!(
                "plugin '{owner}' already holds {owner_subscriptions} event subscriptions, \
                 at the per-owner maximum of {MAX_EVENT_SUBSCRIPTIONS_PER_OWNER}"
            )));
        }
        let total_subscriptions = self.event_subscription_count();
        if total_subscriptions >= MAX_EVENT_SUBSCRIPTIONS_TOTAL {
            return Err(HermesError::Security(format!(
                "plugin event registry already holds {total_subscriptions} subscriptions, \
                 at the total maximum of {MAX_EVENT_SUBSCRIPTIONS_TOTAL}"
            )));
        }
        let callback_id = self.next_callback_id.fetch_add(1, Ordering::Relaxed);
        self.events
            .entry(event.to_owned())
            .or_default()
            .push(PluginEventSubscription {
                owner: owner.to_owned(),
                callback_id,
                callback,
            });
        Ok(())
    }

    fn event_subscription_count(&self) -> usize {
        self.events.values().map(Vec::len).sum()
    }

    fn event_subscriptions_for_owner(&self, owner: &str) -> usize {
        self.events
            .values()
            .flat_map(|subscriptions| subscriptions.iter())
            .filter(|subscription| subscription.owner == owner)
            .count()
    }

    /// Callback registration ids for `event`, in registration order.
    #[must_use]
    pub fn event_callback_ids(&self, event: &str) -> Vec<u64> {
        self.events
            .get(event)
            .map_or_else(Vec::new, |subscriptions| {
                subscriptions
                    .iter()
                    .map(|subscription| subscription.callback_id)
                    .collect()
            })
    }

    /// Subscribers of `event`, in registration order.
    #[must_use]
    pub fn event_subscribers(&self, event: &str) -> Vec<&str> {
        let Some(subscriptions) = self.events.get(event) else {
            return Vec::new();
        };
        subscriptions
            .iter()
            .map(|subscription| subscription.owner.as_str())
            .collect()
    }

    /// Queue `payload` for every subscriber of `event`, returning immediately.
    ///
    /// Subscriber callbacks are snapshotted in registration order and delivered
    /// by the dedicated worker. The caller never waits for a subscriber, never
    /// runs subscriber code, and never blocks when [`MAX_EVENT_PENDING`] emits
    /// are already queued or in flight: the overflow emit is dropped with
    /// [`PluginEventOutcome::overflow_dropped`] set fail-closed. When the
    /// worker thread's event emit depth is already at
    /// [`MAX_PLUGIN_EVENT_EMIT_DEPTH`] the emit is dropped non-fatally with
    /// [`PluginEventOutcome::depth_cap_dropped`] set.
    ///
    /// Subscriber results are not collected (events are observers); failures are
    /// isolated and returned by [`Self::flush_events`].
    pub fn dispatch_event(
        &self,
        event: &str,
        payload: &serde_json::Value,
    ) -> HermesResult<PluginEventOutcome> {
        validate_plugin_event_name(event)?;
        let subscriptions = self.events.get(event).cloned().unwrap_or_default();
        self.event_bus.dispatch(event, payload, subscriptions)
    }

    /// Wait up to `timeout` for every accepted event emit and subscriber to
    /// finish, then return failures and drop counters accumulated since the
    /// previous flush. Fails with [`HermesError::Timeout`] without blocking past
    /// the deadline; queued work continues on the worker.
    ///
    /// This is deterministic for tests and for graceful shutdown because it
    /// waits for both the queue and the currently executing subscriber. It is
    /// rejected when called from the event worker's own callback, where waiting
    /// would deadlock.
    pub fn flush_events(&self, timeout: Duration) -> HermesResult<PluginEventFlushOutcome> {
        self.event_bus.flush(timeout)
    }

    /// Stop the event worker gracefully, draining already accepted emits for at
    /// most `timeout`. A timeout leaves the bus marked shut down and returns
    /// [`HermesError::Timeout`]; later emits fail closed.
    pub fn shutdown_events(&self, timeout: Duration) -> HermesResult<()> {
        self.event_bus.shutdown(timeout)
    }

    /// Emits currently queued (excluding the one in flight), at most
    /// [`MAX_EVENT_PENDING`]. Fails closed if the event-bus lock is poisoned.
    pub fn pending_event_count(&self) -> HermesResult<usize> {
        self.event_bus.pending()
    }

    /// Emits currently executing on the worker (zero or one). Fails closed if
    /// the event-bus lock is poisoned.
    pub fn in_flight_event_count(&self) -> HermesResult<usize> {
        self.event_bus.in_flight()
    }

    /// Cumulative emits dropped because the pending queue was full. Fails
    /// closed if the event-bus lock is poisoned.
    pub fn event_overflow_dropped_count(&self) -> HermesResult<u64> {
        self.event_bus.overflow_dropped()
    }

    /// Cumulative emits dropped by the recursion-depth cap. Fails closed if the
    /// event-bus lock is poisoned.
    pub fn event_depth_cap_dropped_count(&self) -> HermesResult<u64> {
        self.event_bus.depth_cap_dropped()
    }

    /// Number of distinct failure reports currently retained for deduplication.
    /// Never exceeds [`MAX_REPORTED_FAILURES`], and no owner exceeds
    /// [`MAX_REPORTED_FAILURES_PER_OWNER`]. Fails closed if the reporter lock is
    /// poisoned.
    pub fn reported_failure_count(&self) -> HermesResult<usize> {
        self.reporter.len()
    }

    /// Number of distinct failure reports retained for one owner. Never exceeds
    /// [`MAX_REPORTED_FAILURES_PER_OWNER`]. Fails closed if the reporter lock is
    /// poisoned.
    pub fn reported_failure_count_for_owner(&self, owner: &str) -> HermesResult<usize> {
        self.reporter.owner_len(owner)
    }

    /// Remove every hook registration and event subscription owned by `owner`,
    /// returning the per-surface counts. Queued-but-not-running event deliveries
    /// for the owner are removed too, so a reload cannot replay stale queued
    /// callbacks; an already executing callback cannot be cancelled safely.
    /// Registrations of other plugins are untouched, and the owner's recorded
    /// failure reports are dropped with its registrations so a reloaded
    /// plugin's first failure reports again.
    pub fn unregister_plugin(&mut self, owner: &str) -> HermesResult<PluginUnregisterReport> {
        validate_slug(owner, "plugin")?;
        let mut report = PluginUnregisterReport::default();
        self.event_bus.remove_queued_owner(owner)?;
        for registrations in self.hooks.values_mut() {
            let before = registrations.len();
            registrations.retain(|registration| registration.owner != owner);
            report.hooks += before - registrations.len();
        }
        self.hooks
            .retain(|_, registrations| !registrations.is_empty());
        for subscriptions in self.events.values_mut() {
            let before = subscriptions.len();
            subscriptions.retain(|subscription| subscription.owner != owner);
            report.events += before - subscriptions.len();
        }
        self.events
            .retain(|_, subscriptions| !subscriptions.is_empty());
        self.reporter.retain_owner_removed(owner)?;
        Ok(report)
    }
}

impl std::fmt::Debug for PluginHookRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = f.debug_struct("PluginHookRegistry");
        debug
            .field("hooks", &self.hooks.keys().collect::<Vec<_>>())
            .field(
                "hook_registrations",
                &self.hooks.values().map(Vec::len).collect::<Vec<_>>(),
            )
            .field("events", &self.events.keys().collect::<Vec<_>>())
            .field(
                "event_subscriptions",
                &self.events.values().map(Vec::len).collect::<Vec<_>>(),
            );
        match self.reporter.len() {
            Ok(count) => {
                debug.field("reported_failures", &count);
            }
            Err(_) => {
                debug.field("reported_failures", &"poisoned");
            }
        }
        debug
            .field("event_bus", &self.event_bus)
            .finish_non_exhaustive()
    }
}

/// User-local path prefixes scrubbed from plugin failure messages. Matching is
/// ASCII case-insensitive because Windows and macOS filesystems commonly
/// normalize path casing. The whole path token is replaced, so neither the
/// account name nor the file layout leaks.
const LOCAL_PATH_PREFIXES: &[&str] = &[
    "/home/",
    "/Users/",
    "/root/",
    "/tmp/",
    "/private/tmp/",
    "/private/var/folders/",
    "/var/folders/",
    "/workspace/",
    "~/",
    "$HOME/",
    "${HOME}/",
    "%USERPROFILE%",
    "C:\\Users\\",
    "c:\\users\\",
    "C:/Users/",
    "c:/users/",
    "\\\\?\\C:\\Users\\",
];

/// Whether `character` is a Unicode bidi control, zero-width formatter, tag, or
/// other invisible formatting character that must never reach a terminal or log
/// line unescaped.
fn is_bidi_or_invisible(character: char) -> bool {
    matches!(
        u32::from(character),
        0x061C | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x2064 | 0x2066..=0x206F
            | 0xFEFF | 0xE0000..=0xE007F
    )
}

fn is_path_terminator(character: char) -> bool {
    character.is_whitespace()
        || character.is_control()
        || matches!(
            character,
            '\'' | '"' | '`' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | ',' | ';' | '|'
        )
}

fn local_path_prefix_len(input: &str, index: usize) -> Option<usize> {
    let rest = input.get(index..)?;
    LOCAL_PATH_PREFIXES.iter().find_map(|prefix| {
        let prefix_len = prefix.len();
        let matches = rest.is_char_boundary(prefix_len)
            && rest
                .get(..prefix_len)
                .is_some_and(|head| head.eq_ignore_ascii_case(prefix));
        matches.then_some(prefix_len)
    })
}

fn path_end(input: &str, start: usize) -> usize {
    input
        .get(start..)
        .and_then(|rest| {
            rest.char_indices()
                .find(|(_, character)| is_path_terminator(*character))
                .map(|(offset, _)| start.saturating_add(offset))
        })
        .unwrap_or(input.len())
}

/// Replace whole tokens beginning with a known user-local path prefix.
fn redact_local_path_prefixes(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut index = 0;
    while index < input.len() {
        if let Some(prefix_len) = local_path_prefix_len(input, index) {
            let end = path_end(input, index.saturating_add(prefix_len));
            output.push_str("[LOCAL_PATH]");
            index = end;
            continue;
        }
        match input.get(index..).and_then(|rest| rest.chars().next()) {
            Some(character) => {
                output.push(character);
                index = index.saturating_add(character.len_utf8());
            }
            None => break,
        }
    }
    output
}

/// Escape terminal control characters and invisible/bidi formatting characters.
/// Ordinary printable text (including non-ASCII words) is preserved.
fn escape_controls_and_bidi(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    for character in input.chars() {
        if character.is_control() {
            output.extend(character.escape_default());
        } else if is_bidi_or_invisible(character) {
            let _ = write!(output, "\\u{{{:x}}}", u32::from(character));
        } else {
            output.push(character);
        }
    }
    output
}

/// Bound and escape an untrusted value before reflecting it in an error.
///
/// Only the first [`MAX_REFLECTED_INPUT_CHARS`] characters are inspected and
/// the escaped result is capped at the same count, so an attacker-controlled
/// multi-megabyte event name or version range cannot inflate a validation
/// error and cannot inject terminal controls or bidi overrides.
fn bounded_escaped_input(input: &str) -> String {
    let bounded: String = input.chars().take(MAX_REFLECTED_INPUT_CHARS).collect();
    escape_controls_and_bidi(&bounded)
        .chars()
        .take(MAX_REFLECTED_INPUT_CHARS)
        .collect()
}

/// Bound a plugin-controlled failure message to a UTF-8-safe scan prefix.
fn bounded_failure_scan(raw: &str) -> &str {
    if raw.len() <= MAX_PLUGIN_FAILURE_SCAN_BYTES {
        return raw;
    }
    let mut end = MAX_PLUGIN_FAILURE_SCAN_BYTES;
    while end > 0 && !raw.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    &raw[..end]
}

/// Sanitize callback error text before it enters [`PluginHookFailure::error`].
///
/// The raw plugin-controlled string is first sliced to at most
/// [`MAX_PLUGIN_FAILURE_SCAN_BYTES`] on a UTF-8 boundary, preserving
/// credential-redaction context at the prefix while bounding CPU and memory for
/// multi-megabyte errors. Then the order is deliberate: redact credential
/// shapes, scrub whole user-local path tokens, escape control/bidi characters,
/// and only then truncate to [`MAX_PLUGIN_HOOK_ERROR_CHARS`]. Truncating the
/// final text before redaction could split a credential into an unrecognizable
/// fragment and defeat the redactor.
fn sanitize_plugin_failure_error(raw: &str) -> String {
    let redacted = Redactor::redact_text(bounded_failure_scan(raw), None);
    let without_paths = redact_local_path_prefixes(&redacted);
    escape_controls_and_bidi(&without_paths)
        .chars()
        .take(MAX_PLUGIN_HOOK_ERROR_CHARS)
        .collect()
}

/// Validate one plugin event name.
///
/// Accepted form: one or more lowercase `[a-z0-9._-]` segments separated by a
/// single `:`. Each segment starts with a lowercase letter or digit, so leading,
/// trailing, doubled, and empty separators are rejected (`:bad`, `bad:`,
/// `a::b`). The whole name is bounded by [`MAX_PLUGIN_EVENT_NAME_BYTES`];
/// uppercase, whitespace, controls, slashes, `.`/`..` traversal segments, and
/// other characters are rejected. Colon qualification (for example
/// `emitter:tick`) lets an emitter namespace its events without weakening
/// validation.
pub fn validate_plugin_event_name(event: &str) -> HermesResult<()> {
    let valid = !event.is_empty()
        && event.len() <= MAX_PLUGIN_EVENT_NAME_BYTES
        && event.split(':').all(|segment| {
            !segment.is_empty()
                && segment != "."
                && segment != ".."
                && segment
                    .bytes()
                    .next()
                    .is_some_and(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
                && segment.bytes().all(|byte| {
                    byte.is_ascii_lowercase()
                        || byte.is_ascii_digit()
                        || matches!(byte, b'_' | b'.' | b'-')
                })
        });
    if valid {
        Ok(())
    } else {
        let reflected = bounded_escaped_input(event);
        Err(HermesError::Validation(format!(
            "invalid plugin event name '{reflected}': expected 1..={MAX_PLUGIN_EVENT_NAME_BYTES} \
             bytes of colon-separated [a-z0-9._-] segments, each starting with a letter or digit"
        )))
    }
}

/// Shell hook exit code that answers a blocking event rather than crashing.
pub const HOOK_BLOCK_EXIT_CODE: i32 = 2;

/// Async hook exit code that supplies a wake answer.
pub const HOOK_WAKE_EXIT_CODE: i32 = 42;

/// Smoke-run semantics needed to distinguish an answer from a failed hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HookSmokeSpec {
    /// Whether this is an async rewake hook.
    pub async_rewake: bool,
    /// Whether exit code 2 is a valid block answer for this event.
    pub blocking_event: bool,
    /// Whether the synthetic tool call matches the hook's tool matcher.
    pub tool_matches: bool,
}

/// Process result passed through both hook doctor and smoke-test reporting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookSmokeRun {
    /// Process exit status, or `None` when no status could be collected.
    pub return_code: Option<i32>,
    /// Standard output, which may contain a valid directive answer.
    pub stdout: String,
    /// Standard error, sanitized before any diagnostic is returned.
    pub stderr: String,
    /// Whether the hook exceeded its smoke budget.
    pub timed_out: bool,
}

/// Explicit smoke/doctor outcome, including sanitized diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookSmokeReport {
    /// Whether this run proves the hook executed without an unanswered error.
    pub success: bool,
    /// Human-readable crash/exit/timeout failure, absent on success.
    pub failure: Option<String>,
    /// Sanitized final stderr line retained for diagnostics.
    pub stderr: Option<String>,
    /// Whether a tool matcher meant the synthetic call never reached the hook.
    pub skipped_tool_mismatch: bool,
    /// Whether a nonzero exit was a valid block, wake, or directive answer.
    pub directive_accepted: bool,
}

fn stdout_contains_hook_directive(stdout: &str) -> bool {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(stdout.trim()) else {
        return false;
    };
    value.as_object().is_some_and(|object| {
        [
            "action",
            "decision",
            "permission",
            "wake",
            "continue",
            "hookSpecificOutput",
        ]
        .into_iter()
        .any(|key| object.contains_key(key))
    })
}

/// Evaluate one finished smoke run. Any unanswered nonzero code, negative
/// signal, missing status, or timeout is an explicit failure. Blocking/wake
/// codes and valid stdout directives remain answers, while a tool the matcher
/// excludes proves nothing and is reported as skipped rather than failed.
#[must_use]
pub fn evaluate_hook_smoke_run(spec: HookSmokeSpec, run: &HookSmokeRun) -> HookSmokeReport {
    let stderr = run
        .stderr
        .lines()
        .rev()
        .find(|line| !line.trim().is_empty())
        .map(sanitize_plugin_failure_error)
        .filter(|line| !line.is_empty());
    let skipped_tool_mismatch = !spec.tool_matches;
    let code = run.return_code;
    let directive_accepted = !skipped_tool_mismatch
        && code.is_some_and(|code| {
            if spec.async_rewake {
                code == HOOK_WAKE_EXIT_CODE
            } else {
                (code == HOOK_BLOCK_EXIT_CODE && spec.blocking_event)
                    || (code != 0 && stdout_contains_hook_directive(&run.stdout))
            }
        });
    let failure = if run.timed_out {
        Some("timed out on synthetic payload".to_owned())
    } else if skipped_tool_mismatch || code == Some(0) || directive_accepted {
        None
    } else {
        match code {
            Some(code) if code < 0 => {
                Some(format!("was killed by signal {}", code.saturating_neg()))
            }
            Some(code) => Some(format!("exited with code {code}")),
            None => Some("did not return an exit status".to_owned()),
        }
    };
    HookSmokeReport {
        success: failure.is_none() && !skipped_tool_mismatch,
        failure,
        stderr,
        skipped_tool_mismatch,
        directive_accepted,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::similar_names)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    use hermes_core::{HermesError, HermesResult};
    use serde_json::json;

    use super::{
        MAX_DISTINCT_PLUGIN_EVENTS, MAX_EVENT_PENDING, MAX_EVENT_SUBSCRIPTIONS_PER_OWNER,
        MAX_EVENT_SUBSCRIPTIONS_TOTAL, MAX_HOOK_REGISTRATIONS_PER_OWNER,
        MAX_HOOK_REGISTRATIONS_TOTAL, MAX_PLUGIN_DEPENDENCIES, MAX_PLUGIN_EVENT_EMIT_DEPTH,
        MAX_PLUGIN_EVENT_NAME_BYTES, MAX_PLUGIN_HOOK_ERROR_CHARS, MAX_PLUGIN_VERSION_RANGE_BYTES,
        MAX_REPORTED_FAILURES, MAX_REPORTED_FAILURES_PER_OWNER, PluginCallbackFn, PluginDependency,
        PluginEventOutcome, PluginHookRegistry, PluginLifecycleLedger, PluginLifecycleState,
        PluginLoadEntry, hook_config_problems, resolve_plugin_activation_order,
        resolve_plugin_load_order, sanitize_plugin_failure_error, validate_plugin_dependencies,
        validate_plugin_event_name,
    };
    use crate::plugins::LLM_HTTP_RESPONSE_HOOK;

    type TestCallback = Arc<PluginCallbackFn>;

    fn dependency(id: &str, version_range: Option<&str>) -> PluginDependency {
        PluginDependency {
            id: id.to_owned(),
            version_range: version_range.map(str::to_owned),
        }
    }

    fn load_entry(key: &str, name: &str, dependencies: &[&str]) -> PluginLoadEntry {
        PluginLoadEntry {
            key: key.to_owned(),
            name: name.to_owned(),
            dependencies: dependencies.iter().map(|id| dependency(id, None)).collect(),
        }
    }

    fn static_callback(value: &'static str) -> TestCallback {
        Arc::new(move |_payload: &serde_json::Value| {
            Ok(Some(serde_json::Value::String(value.to_owned())))
        })
    }

    fn failing_callback(message: &'static str) -> TestCallback {
        Arc::new(move |_payload: &serde_json::Value| {
            Err(HermesError::Validation(message.to_owned()))
        })
    }

    fn panicking_callback() -> TestCallback {
        Arc::new(
            |_payload: &serde_json::Value| -> HermesResult<Option<serde_json::Value>> {
                panic!("plugin callback exploded")
            },
        )
    }

    fn recording_callback(sink: &Arc<Mutex<Vec<String>>>, label: &str) -> TestCallback {
        let sink = Arc::clone(sink);
        let label = label.to_owned();
        Arc::new(move |_payload: &serde_json::Value| {
            sink.lock().unwrap().push(label.clone());
            Ok(None)
        })
    }

    fn failing_callback_owned(message: impl Into<String>) -> TestCallback {
        let message = message.into();
        Arc::new(move |_payload: &serde_json::Value| Err(HermesError::Validation(message.clone())))
    }

    type TestGate = Arc<(Mutex<bool>, Condvar)>;

    fn test_gate() -> TestGate {
        Arc::new((Mutex::new(false), Condvar::new()))
    }

    fn open_test_gate(gate: &TestGate) {
        let (open, changed) = &**gate;
        *open.lock().unwrap() = true;
        changed.notify_all();
    }

    fn gated_recording_callback(
        gate: TestGate,
        started: Arc<AtomicBool>,
        sink: &Arc<Mutex<Vec<String>>>,
        label: &str,
    ) -> TestCallback {
        let sink = Arc::clone(sink);
        let label = label.to_owned();
        Arc::new(move |_payload: &serde_json::Value| {
            started.store(true, Ordering::Release);
            let (open, changed) = &*gate;
            let mut open = open.lock().unwrap();
            while !*open {
                let (next, _) = changed.wait_timeout(open, Duration::from_secs(5)).unwrap();
                open = next;
            }
            drop(open);
            sink.lock().unwrap().push(label.clone());
            Ok(None)
        })
    }

    fn gated_failing_callback(gate: TestGate, started: Arc<AtomicBool>) -> TestCallback {
        Arc::new(move |_payload: &serde_json::Value| {
            started.store(true, Ordering::Release);
            let (open, changed) = &*gate;
            let mut open = open.lock().unwrap();
            while !*open {
                let (next, _) = changed.wait_timeout(open, Duration::from_secs(5)).unwrap();
                open = next;
            }
            drop(open);
            Err(HermesError::Validation("fatal after gate".to_owned()))
        })
    }

    fn wait_until_started(started: &Arc<AtomicBool>) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while !started.load(Ordering::Acquire) {
            assert!(
                Instant::now() < deadline,
                "event worker did not start in time"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }

    // ---------------------------------------------------------------------
    // Dependency declarations and load order
    // ---------------------------------------------------------------------

    #[test]
    fn validate_plugin_dependencies_accepts_the_cap_and_documented_ranges() {
        let at_cap: Vec<PluginDependency> = (0..MAX_PLUGIN_DEPENDENCIES)
            .map(|index| dependency(&format!("dep-{index:02}"), None))
            .collect();
        validate_plugin_dependencies("demo", &at_cap).unwrap();

        for range in [
            "*",
            "1.x",
            "1.2.3",
            "^1.2",
            "~1.3",
            ">=1.0.0",
            "<2.0.0",
            "==1.0.0",
            "!=0.9.0",
            ">=1.0.0, <2.0.0",
            ">= 1.0.0",
        ] {
            validate_plugin_dependencies("demo", &[dependency("dep-a", Some(range))])
                .unwrap_or_else(|err| panic!("{range}: {err}"));
        }

        let at_limit = format!("1.{}", "a".repeat(MAX_PLUGIN_VERSION_RANGE_BYTES - 2));
        assert_eq!(at_limit.len(), MAX_PLUGIN_VERSION_RANGE_BYTES);
        validate_plugin_dependencies("demo", &[dependency("dep-a", Some(&at_limit))]).unwrap();
    }

    #[test]
    fn validate_plugin_dependencies_rejects_malformed_declarations_fail_closed() {
        for (dependencies, expected) in [
            (
                vec![dependency("Not-A-Slug", None)],
                "invalid dependency id",
            ),
            (vec![dependency("demo", None)], "dependency on itself"),
            (
                vec![dependency("dep-a", None), dependency("dep-a", None)],
                "duplicate dependency",
            ),
            (vec![dependency("dep-a", Some(""))], "version range"),
            (vec![dependency("dep-a", Some(" 1.0.0"))], "version range"),
            (vec![dependency("dep-a", Some("1.0.0 "))], "version range"),
            (vec![dependency("dep-a", Some("abc"))], "version range"),
            (vec![dependency("dep-a", Some(">=alpha"))], "version range"),
            (vec![dependency("dep-a", Some(">=1.0,,"))], "version range"),
            (
                vec![dependency("dep-a", Some(">=1.0\n<2.0"))],
                "version range",
            ),
        ] {
            let err = validate_plugin_dependencies("demo", &dependencies).unwrap_err();
            assert!(
                matches!(&err, HermesError::Validation(message) if message.contains(expected)),
                "{dependencies:?}: {err}"
            );
        }
    }

    #[test]
    fn validate_plugin_dependencies_rejects_above_cap_and_overlong_ranges() {
        let above_cap: Vec<PluginDependency> = (0..=MAX_PLUGIN_DEPENDENCIES)
            .map(|index| dependency(&format!("dep-{index:02}"), None))
            .collect();
        let err = validate_plugin_dependencies("demo", &above_cap).unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(message) if message.contains("maximum")),
            "{err}"
        );

        let over_limit = format!("1.{}", "a".repeat(MAX_PLUGIN_VERSION_RANGE_BYTES - 1));
        assert_eq!(over_limit.len(), MAX_PLUGIN_VERSION_RANGE_BYTES + 1);
        let err = validate_plugin_dependencies("demo", &[dependency("dep-a", Some(&over_limit))])
            .unwrap_err();
        assert!(
            matches!(&err, HermesError::Validation(message) if message.contains("version range")),
            "{err}"
        );
    }

    #[test]
    fn resolve_plugin_load_order_places_dependencies_before_dependents() {
        // a requires b and c; b requires d: batches are {c, d}, then {b}, then {a},
        // alphabetical within each batch.
        let entries = vec![
            load_entry("a", "a", &["b", "c"]),
            load_entry("b", "b", &["d"]),
            load_entry("c", "c", &[]),
            load_entry("d", "d", &[]),
        ];
        let order = resolve_plugin_load_order(&entries).unwrap();
        assert_eq!(
            order.order,
            vec![
                "c".to_owned(),
                "d".to_owned(),
                "b".to_owned(),
                "a".to_owned()
            ]
        );
        assert_eq!(order.missing_dependencies, Vec::new());
    }

    #[test]
    fn resolve_plugin_load_order_resolves_manifest_names_and_empty_passes() {
        // Dependency ids resolve against manifest names too: k1 declares "beta",
        // which is k2's manifest name, so k2 loads first.
        let by_name = vec![
            load_entry("k1", "alpha", &["beta"]),
            load_entry("k2", "beta", &[]),
        ];
        let order = resolve_plugin_load_order(&by_name).unwrap();
        assert_eq!(order.order, vec!["k2".to_owned(), "k1".to_owned()]);

        let order = resolve_plugin_load_order(&[]).unwrap();
        assert_eq!(order.order, Vec::<String>::new());
        assert_eq!(order.missing_dependencies, Vec::new());
    }

    #[test]
    fn resolve_plugin_load_order_records_missing_dependencies_as_advisory() {
        let entries = vec![
            load_entry("a", "a", &["ghost-z"]),
            load_entry("b", "b", &["ghost-a"]),
        ];
        let order = resolve_plugin_load_order(&entries).unwrap();
        assert_eq!(order.order, vec!["a".to_owned(), "b".to_owned()]);
        assert_eq!(
            order.missing_dependencies,
            vec![
                ("a".to_owned(), "ghost-z".to_owned()),
                ("b".to_owned(), "ghost-a".to_owned()),
            ]
        );
    }

    #[test]
    fn resolve_plugin_activation_order_fails_closed_on_missing_dependencies() {
        let err = resolve_plugin_activation_order(&[load_entry("a", "a", &["ghost"])]).unwrap_err();
        assert!(
            matches!(&err, HermesError::Validation(message)
                if message.contains('a') && message.contains("ghost")),
            "{err}"
        );

        let order = resolve_plugin_activation_order(&[
            load_entry("dependent", "dependent", &["base"]),
            load_entry("base", "base", &[]),
        ])
        .unwrap();
        assert_eq!(order.order, vec!["base".to_owned(), "dependent".to_owned()]);
        assert_eq!(order.missing_dependencies, Vec::new());
    }

    #[test]
    fn resolve_plugin_load_order_rejects_duplicate_plugin_ids_fail_closed() {
        let entries = vec![
            load_entry("one", "dup-plug", &[]),
            load_entry("two", "dup-plug", &[]),
        ];
        let err = resolve_plugin_load_order(&entries).unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(message)
                if message.contains("dup-plug")
                    && message.contains("one")
                    && message.contains("two")),
            "{err}"
        );

        let err = resolve_plugin_load_order(&[
            load_entry("same", "a", &[]),
            load_entry("same", "b", &[]),
        ])
        .unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(message) if message.contains("duplicate")),
            "{err}"
        );

        let err = resolve_plugin_load_order(&[load_entry("../escape", "escape", &[])]).unwrap_err();
        assert!(matches!(&err, HermesError::Validation(_)), "{err}");
    }

    #[test]
    fn resolve_plugin_load_order_rejects_cycles_and_self_dependencies_fail_closed() {
        let cycle = vec![load_entry("a", "a", &["b"]), load_entry("b", "b", &["a"])];
        let err = resolve_plugin_load_order(&cycle).unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(message)
                if message.contains("cycle") && message.contains('a') && message.contains('b')),
            "{err}"
        );

        let self_named = vec![load_entry("a", "a", &["a"])];
        let err = resolve_plugin_load_order(&self_named).unwrap_err();
        assert!(
            matches!(&err, HermesError::Validation(message) if message.contains("itself")),
            "{err}"
        );

        let cross = vec![load_entry("a", "a", &[]), load_entry("b", "b", &["a"])];
        let order = resolve_plugin_load_order(&cross).unwrap();
        assert_eq!(order.order, vec!["a".to_owned(), "b".to_owned()]);
    }

    #[test]
    fn resolve_plugin_load_order_rejects_cross_namespace_name_key_shadowing() {
        let entries = vec![
            load_entry("alpha", "beta", &[]),
            load_entry("beta", "gamma", &[]),
        ];
        let err = resolve_plugin_load_order(&entries).unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(message)
                if message.contains("shadows")
                    && message.contains("alpha")
                    && message.contains("beta")),
            "{err}"
        );

        // Distinct names and keys that do not collide stay resolvable, with
        // dependency ids still resolving against manifest names.
        let benign = vec![
            load_entry("key-one", "name-one", &[]),
            load_entry("key-two", "name-two", &["name-one"]),
        ];
        let order = resolve_plugin_load_order(&benign).unwrap();
        assert_eq!(
            order.order,
            vec!["key-one".to_owned(), "key-two".to_owned()]
        );
    }

    #[test]
    fn resolve_plugin_load_order_validates_raw_dependency_declarations() {
        let mut invalid_id = load_entry("alpha", "alpha", &[]);
        invalid_id.dependencies = vec![dependency("Not-A-Slug", None)];
        let err = resolve_plugin_load_order(&[invalid_id]).unwrap_err();
        assert!(
            matches!(&err, HermesError::Validation(message)
                if message.contains("invalid dependency id")),
            "{err}"
        );

        let mut too_many = load_entry("beta", "beta", &[]);
        too_many.dependencies = (0..=MAX_PLUGIN_DEPENDENCIES)
            .map(|index| dependency(&format!("dep-{index:02}"), None))
            .collect();
        let err = resolve_plugin_load_order(&[too_many]).unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(message) if message.contains("maximum")),
            "{err}"
        );

        let over_limit = format!("1.{}", "a".repeat(MAX_PLUGIN_VERSION_RANGE_BYTES));
        let mut overlong_range = load_entry("gamma", "gamma", &[]);
        overlong_range.dependencies = vec![dependency("dep-a", Some(&over_limit))];
        let err = resolve_plugin_load_order(&[overlong_range]).unwrap_err();
        assert!(
            matches!(&err, HermesError::Validation(message) if message.contains("version range")),
            "{err}"
        );
    }

    // ---------------------------------------------------------------------
    // Lifecycle ledger
    // ---------------------------------------------------------------------

    #[test]
    fn lifecycle_ledger_enforces_safe_transitions_and_mints_activation_identity() {
        let mut ledger = PluginLifecycleLedger::new();
        assert_eq!(
            ledger.admit("widget").unwrap(),
            PluginLifecycleState::Discovered
        );
        assert_eq!(ledger.activation("widget"), Some(0));
        assert_eq!(ledger.active_activation("widget"), None);

        assert_eq!(
            ledger.admit("widget").unwrap(),
            PluginLifecycleState::Discovered
        );
        assert_eq!(
            ledger.enable("widget").unwrap(),
            PluginLifecycleState::Enabled
        );
        let first = ledger.active_activation("widget").unwrap();
        assert_eq!(first, 1);

        assert_eq!(
            ledger.enable("widget").unwrap(),
            PluginLifecycleState::Enabled
        );
        assert_eq!(ledger.active_activation("widget"), Some(first));

        assert_eq!(
            ledger.disable("widget").unwrap(),
            PluginLifecycleState::Disabled
        );
        assert_eq!(ledger.active_activation("widget"), None);
        assert_eq!(ledger.activation("widget"), Some(first));
        assert_eq!(
            ledger.disable("widget").unwrap(),
            PluginLifecycleState::Disabled
        );

        assert_eq!(
            ledger.enable("widget").unwrap(),
            PluginLifecycleState::Enabled
        );
        let second = ledger.active_activation("widget").unwrap();
        assert_ne!(second, first);
        assert_eq!(
            ledger.reload("widget").unwrap(),
            PluginLifecycleState::Enabled
        );
        let third = ledger.active_activation("widget").unwrap();
        assert!(third > second);

        assert_eq!(
            ledger.unload("widget").unwrap(),
            PluginLifecycleState::Unloaded
        );
        assert_eq!(ledger.active_activation("widget"), None);
        assert_eq!(ledger.activation("widget"), Some(third));
    }

    #[test]
    fn lifecycle_ledger_rejects_transitions_on_absent_and_unloaded_plugins() {
        let mut ledger = PluginLifecycleLedger::new();

        for transition in ["enable", "disable", "reload", "unload"] {
            let err = match transition {
                "enable" => ledger.enable("ghost").err(),
                "disable" => ledger.disable("ghost").err(),
                "reload" => ledger.reload("ghost").err(),
                _ => ledger.unload("ghost").err(),
            };
            assert!(
                matches!(err, Some(HermesError::NotFound(_))),
                "{transition}: {err:?}"
            );
        }

        ledger.admit("gone").unwrap();
        ledger.unload("gone").unwrap();
        for transition in ["enable", "disable", "reload"] {
            let err = match transition {
                "enable" => ledger.enable("gone").err(),
                "disable" => ledger.disable("gone").err(),
                _ => ledger.reload("gone").err(),
            };
            assert!(
                matches!(err, Some(HermesError::Security(ref message))
                    if message.contains("re-discovered")),
                "{transition}: {err:?}"
            );
        }
        assert!(matches!(
            ledger.unload("gone").unwrap_err(),
            HermesError::Validation(_)
        ));

        ledger.admit("fresh").unwrap();
        assert!(matches!(
            ledger.reload("fresh").unwrap_err(),
            HermesError::Validation(_)
        ));
        ledger.disable("fresh").unwrap();
        assert!(matches!(
            ledger.reload("fresh").unwrap_err(),
            HermesError::Validation(_)
        ));
        assert_eq!(
            ledger.enable("fresh").unwrap(),
            PluginLifecycleState::Enabled
        );
    }

    #[test]
    fn lifecycle_ledger_readmission_after_unload_discards_stale_identity() {
        let mut ledger = PluginLifecycleLedger::new();
        ledger.admit("widget").unwrap();
        ledger.enable("widget").unwrap();
        let stale = ledger.active_activation("widget").unwrap();
        ledger.unload("widget").unwrap();

        assert_eq!(
            ledger.admit("widget").unwrap(),
            PluginLifecycleState::Discovered
        );
        assert_eq!(ledger.activation("widget"), Some(0));
        assert_eq!(ledger.active_activation("widget"), None);
        ledger.enable("widget").unwrap();
        let fresh = ledger.active_activation("widget").unwrap();
        assert_ne!(fresh, stale);
        assert!(fresh > stale);
    }

    #[test]
    fn lifecycle_ledger_names_are_deterministic_and_slugs_are_validated() {
        let mut ledger = PluginLifecycleLedger::new();
        for name in ["charlie", "alpha", "bravo"] {
            ledger.admit(name).unwrap();
        }
        assert_eq!(
            ledger.names(),
            vec!["alpha".to_owned(), "bravo".to_owned(), "charlie".to_owned()]
        );
        assert_eq!(
            ledger.state("alpha"),
            Some(PluginLifecycleState::Discovered)
        );
        assert_eq!(ledger.state("missing"), None);

        for bad in ["../escape", "", "UPPER", "has space"] {
            let err = ledger.admit(bad).unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "{bad}: {err}");
        }
    }

    #[test]
    fn reload_identity_change_drives_handler_rewiring() {
        let mut ledger = PluginLifecycleLedger::new();
        let registry = Arc::new(Mutex::new(PluginHookRegistry::new()));
        ledger.attach_hook_registry(Arc::clone(&registry));
        ledger.admit("widget").unwrap();
        ledger.enable("widget").unwrap();
        registry
            .lock()
            .unwrap()
            .register_hook("widget", LLM_HTTP_RESPONSE_HOOK, static_callback("v1"))
            .unwrap();
        let outcome = registry
            .lock()
            .unwrap()
            .dispatch_hook(LLM_HTTP_RESPONSE_HOOK, &json!({}))
            .unwrap();
        assert_eq!(
            outcome.results[0].value,
            serde_json::Value::String("v1".to_owned())
        );

        ledger.reload("widget").unwrap();
        let stale = ledger.activation("widget").unwrap();
        assert_eq!(
            registry.lock().unwrap().hook_owners(LLM_HTTP_RESPONSE_HOOK),
            Vec::<&str>::new()
        );
        registry
            .lock()
            .unwrap()
            .register_hook("widget", LLM_HTTP_RESPONSE_HOOK, static_callback("v2"))
            .unwrap();
        let outcome = registry
            .lock()
            .unwrap()
            .dispatch_hook(LLM_HTTP_RESPONSE_HOOK, &json!({}))
            .unwrap();
        assert_eq!(
            outcome.results[0].value,
            serde_json::Value::String("v2".to_owned())
        );

        ledger.unload("widget").unwrap();
        assert_eq!(ledger.active_activation("widget"), None);
        assert_eq!(ledger.activation("widget"), Some(stale));
        assert_eq!(
            registry.lock().unwrap().hook_owners(LLM_HTTP_RESPONSE_HOOK),
            Vec::<&str>::new()
        );
    }

    // ---------------------------------------------------------------------
    // Hook dispatch and failure reporting
    // ---------------------------------------------------------------------

    #[test]
    fn hook_dispatch_collects_results_in_registration_order_and_isolates_failures() {
        let mut registry = PluginHookRegistry::new();
        registry
            .register_hook("first", LLM_HTTP_RESPONSE_HOOK, static_callback("one"))
            .unwrap();
        registry
            .register_hook("broken", LLM_HTTP_RESPONSE_HOOK, failing_callback("boom"))
            .unwrap();
        registry
            .register_hook("crasher", LLM_HTTP_RESPONSE_HOOK, panicking_callback())
            .unwrap();
        registry
            .register_hook("last", LLM_HTTP_RESPONSE_HOOK, static_callback("four"))
            .unwrap();

        let outcome = registry
            .dispatch_hook(LLM_HTTP_RESPONSE_HOOK, &json!({"model": "m"}))
            .unwrap();
        assert_eq!(
            outcome
                .results
                .iter()
                .map(|result| result.owner.as_str())
                .collect::<Vec<_>>(),
            vec!["first", "last"]
        );
        assert_eq!(
            outcome.results[0].value,
            serde_json::Value::String("one".to_owned())
        );
        assert_eq!(outcome.failures.len(), 2);
        assert_eq!(outcome.failures[0].owner, "broken");
        assert!(
            outcome.failures[0].error.contains("boom"),
            "{}",
            outcome.failures[0].error
        );
        assert!(outcome.failures[0].first_report);
        assert_eq!(outcome.failures[1].owner, "crasher");
        assert_eq!(outcome.failures[1].error, "plugin callback panicked");

        let again = registry
            .dispatch_hook(LLM_HTTP_RESPONSE_HOOK, &json!({}))
            .unwrap();
        assert_eq!(again.results.len(), 2);
        assert_eq!(again.failures.len(), 2);

        let none = PluginHookRegistry::new()
            .dispatch_hook(LLM_HTTP_RESPONSE_HOOK, &json!({}))
            .unwrap();
        assert_eq!(none.results, Vec::new());
        assert_eq!(none.failures, Vec::new());
    }

    #[test]
    fn hook_configuration_diagnostics_name_every_entry_that_will_not_run() {
        let malformed: serde_yaml_ng::Value = serde_yaml_ng::from_str(
            "pre_tool_call:\n  - command: /tmp/guard.sh\n    matcher: '['\n    timeout: .inf\nunknown_event: []\nllm_http_response: []\n",
        )
        .unwrap();
        let problems = hook_config_problems(Some(&malformed));
        assert!(
            problems
                .iter()
                .any(|line| line.contains("not a valid regex"))
        );
        assert!(problems.iter().any(|line| line.contains("timeout")));
        assert!(problems.iter().any(|line| line.contains("unknown_event")));
        assert!(
            problems
                .iter()
                .any(|line| line.contains("Python-plugin-only"))
        );

        let empty: serde_yaml_ng::Value = serde_yaml_ng::from_str("[]").unwrap();
        assert_eq!(hook_config_problems(Some(&empty)).len(), 0);
        let wrong: serde_yaml_ng::Value = serde_yaml_ng::from_str("mistyped").unwrap();
        assert_eq!(hook_config_problems(Some(&wrong)).len(), 1);
    }

    #[test]
    fn hook_registration_and_dispatch_fail_closed_on_unknown_hooks_and_bad_owners() {
        let mut registry = PluginHookRegistry::new();
        for owner in ["../escape", "", "UPPER"] {
            let err = registry
                .register_hook(owner, LLM_HTTP_RESPONSE_HOOK, static_callback("x"))
                .unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "{owner}: {err}");
            let err = registry
                .subscribe_event(owner, "gateway_message", static_callback("x"))
                .unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "{owner}: {err}");
        }
        for hook in ["not-a-hook", "pre_api_request", ""] {
            let err = registry
                .register_hook("owner", hook, static_callback("x"))
                .unwrap_err();
            assert!(
                matches!(&err, HermesError::Validation(message) if message.contains("not supported")),
                "{hook}: {err}"
            );
            let err = registry.dispatch_hook(hook, &json!({})).unwrap_err();
            assert!(
                matches!(&err, HermesError::Validation(message) if message.contains("not supported")),
                "{hook}: {err}"
            );
        }
        assert_eq!(
            registry.hook_owners(LLM_HTTP_RESPONSE_HOOK),
            Vec::<&str>::new()
        );
    }

    #[test]
    fn hook_registration_caps_fail_closed_per_owner_and_in_total() {
        let mut per_owner = PluginHookRegistry::new();
        for _ in 0..MAX_HOOK_REGISTRATIONS_PER_OWNER {
            per_owner
                .register_hook("owner-a", LLM_HTTP_RESPONSE_HOOK, static_callback("x"))
                .unwrap();
        }
        let err = per_owner
            .register_hook("owner-a", LLM_HTTP_RESPONSE_HOOK, static_callback("x"))
            .unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(message)
                if message.contains("per-owner maximum")),
            "{err}"
        );

        let mut total = PluginHookRegistry::new();
        let owners = MAX_HOOK_REGISTRATIONS_TOTAL / MAX_HOOK_REGISTRATIONS_PER_OWNER;
        assert_eq!(
            owners.saturating_mul(MAX_HOOK_REGISTRATIONS_PER_OWNER),
            MAX_HOOK_REGISTRATIONS_TOTAL
        );
        for owner_index in 0..owners {
            let owner = format!("owner-{owner_index}");
            for _ in 0..MAX_HOOK_REGISTRATIONS_PER_OWNER {
                total
                    .register_hook(&owner, LLM_HTTP_RESPONSE_HOOK, static_callback("x"))
                    .unwrap();
            }
        }
        assert_eq!(
            total.hook_registration_count(),
            MAX_HOOK_REGISTRATIONS_TOTAL
        );
        let err = total
            .register_hook(
                "owner-overflow",
                LLM_HTTP_RESPONSE_HOOK,
                static_callback("x"),
            )
            .unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(message)
                if message.contains("total maximum")),
            "{err}"
        );
    }

    #[test]
    fn failure_reports_deduplicate_identical_errors_per_owner() {
        let mut registry = PluginHookRegistry::new();
        registry
            .register_hook("noisy", LLM_HTTP_RESPONSE_HOOK, failing_callback("boom"))
            .unwrap();
        registry
            .register_hook(
                "other",
                LLM_HTTP_RESPONSE_HOOK,
                failing_callback("different"),
            )
            .unwrap();

        let first = registry
            .dispatch_hook(LLM_HTTP_RESPONSE_HOOK, &json!({}))
            .unwrap();
        assert_eq!(first.failures.len(), 2);
        assert!(first.failures.iter().all(|failure| failure.first_report));

        let repeat = registry
            .dispatch_hook(LLM_HTTP_RESPONSE_HOOK, &json!({}))
            .unwrap();
        assert_eq!(repeat.failures.len(), 2);
        assert!(repeat.failures.iter().all(|failure| !failure.first_report));

        registry.unregister_plugin("noisy").unwrap();
        registry
            .register_hook("noisy", LLM_HTTP_RESPONSE_HOOK, failing_callback("boom"))
            .unwrap();
        let after = registry
            .dispatch_hook(LLM_HTTP_RESPONSE_HOOK, &json!({}))
            .unwrap();
        let noisy = after
            .failures
            .iter()
            .find(|failure| failure.owner == "noisy")
            .unwrap();
        assert!(noisy.first_report);
        let other = after
            .failures
            .iter()
            .find(|failure| failure.owner == "other")
            .unwrap();
        assert!(!other.first_report);
    }

    #[test]
    fn distinct_callbacks_owned_by_the_same_plugin_each_report_first_failure() {
        let mut registry = PluginHookRegistry::new();
        registry
            .register_hook("noisy", LLM_HTTP_RESPONSE_HOOK, failing_callback("boom"))
            .unwrap();
        registry
            .register_hook("noisy", LLM_HTTP_RESPONSE_HOOK, failing_callback("boom"))
            .unwrap();
        let ids = registry.hook_callback_ids(LLM_HTTP_RESPONSE_HOOK);
        assert_eq!(ids.len(), 2);
        assert_ne!(ids[0], ids[1]);

        let first = registry
            .dispatch_hook(LLM_HTTP_RESPONSE_HOOK, &json!({}))
            .unwrap();
        assert_eq!(first.failures.len(), 2);
        assert!(first.failures.iter().all(|failure| failure.first_report));
        assert_eq!(first.failures[0].callback_id, ids[0]);
        assert_eq!(first.failures[1].callback_id, ids[1]);

        let repeat = registry
            .dispatch_hook(LLM_HTTP_RESPONSE_HOOK, &json!({}))
            .unwrap();
        assert_eq!(repeat.failures.len(), 2);
        assert!(repeat.failures.iter().all(|failure| !failure.first_report));
        assert_eq!(repeat.failures[0].callback_id, ids[0]);
        assert_eq!(repeat.failures[1].callback_id, ids[1]);
    }

    #[test]
    fn failure_errors_redact_credentials_controls_and_local_paths() {
        let mut registry = PluginHookRegistry::new();
        let api_fixture = ["sk-", "secret123456"].join("");
        let bearer_fixture = ["abcdef", "ghijklmnop"].join("");
        let payload = format!(
            "token={api_fixture} Authorization: Bearer {bearer_fixture} \
             failed at /home/alice/.hermes/plugins/x.rs \x1b[31mboom\x1b[0m \u{202e}tail"
        );
        registry
            .register_hook(
                "leaky",
                LLM_HTTP_RESPONSE_HOOK,
                failing_callback_owned(payload),
            )
            .unwrap();
        let outcome = registry
            .dispatch_hook(LLM_HTTP_RESPONSE_HOOK, &json!({}))
            .unwrap();
        assert_eq!(outcome.failures.len(), 1);
        let error = &outcome.failures[0].error;
        assert!(!error.contains(&api_fixture), "{error}");
        assert!(!error.contains(&bearer_fixture), "{error}");
        assert!(!error.contains("/home/alice"), "{error}");
        assert!(error.contains("[REDACTED]"), "{error}");
        assert!(error.contains("[LOCAL_PATH]"), "{error}");
        assert!(!error.contains('\u{1b}'), "{error}");
        assert!(!error.contains('\u{202e}'), "{error}");
        assert!(error.contains("\\u{1b}"), "{error}");
        assert!(error.contains("\\u{202e}"), "{error}");
        assert!(error.chars().count() <= super::MAX_PLUGIN_HOOK_ERROR_CHARS);
    }

    #[test]
    fn sanitize_plugin_failure_error_bounds_multi_megabyte_inputs() {
        let api_fixture = ["sk-", "live-secret123456"].join("");
        let raw = format!(
            "token={api_fixture} failed at /home/alice/plugins/x.rs {}",
            "a".repeat(4 * 1024 * 1024)
        );
        let sanitized = sanitize_plugin_failure_error(&raw);
        assert!(
            sanitized.chars().count() <= MAX_PLUGIN_HOOK_ERROR_CHARS,
            "{} chars",
            sanitized.chars().count()
        );
        assert!(!sanitized.contains(&api_fixture), "{sanitized}");
        assert!(!sanitized.contains("/home/alice"), "{sanitized}");
        assert!(sanitized.contains("[REDACTED]"), "{sanitized}");
        assert!(sanitized.contains("[LOCAL_PATH]"), "{sanitized}");

        // The scan cap must land on a UTF-8 boundary even when a multi-byte
        // character straddles byte 4096.
        let mut boundary = "a".repeat(4095);
        boundary.push('é');
        boundary.push_str(&"b".repeat(1024));
        let sanitized = sanitize_plugin_failure_error(&boundary);
        assert_eq!(sanitized.chars().count(), MAX_PLUGIN_HOOK_ERROR_CHARS);
    }

    #[test]
    fn local_path_scrubbing_is_case_insensitive_for_windows_and_macos() {
        for raw in [
            r"failed at c:\users\alice\plugins\x.rs",
            r"failed at C:\Users\alice\plugins\x.rs",
            r"failed at /users/alice/plugins/x.rs",
            r"failed at /USERS/ALICE/plugins/x.rs",
            "failed at /private/tmp/alice/plugins/x.rs",
            "failed at /private/var/folders/alice/plugins/x.rs",
            "failed at ~/alice/plugins/x.rs",
            r"failed at %USERPROFILE%\alice\plugins\x.rs",
            r"failed at \\?\C:\Users\alice\plugins\x.rs",
        ] {
            let sanitized = sanitize_plugin_failure_error(raw);
            assert!(sanitized.contains("[LOCAL_PATH]"), "{raw} => {sanitized}");
            let lowered = sanitized.to_ascii_lowercase();
            assert!(!lowered.contains("alice"), "{raw} => {sanitized}");
            assert!(!lowered.contains("plugins"), "{raw} => {sanitized}");
        }
    }

    #[test]
    fn validation_errors_escape_and_bound_reflected_inputs() {
        let event = format!("bad\u{202e}name\n{}", "x".repeat(4096));
        let err = validate_plugin_event_name(&event).unwrap_err();
        let HermesError::Validation(message) = err else {
            panic!("expected a validation error");
        };
        assert!(message.contains("\\u{202e}"), "{message}");
        assert!(message.contains("\\n"), "{message}");
        assert!(!message.contains('\u{202e}'), "{message}");
        assert!(
            message.chars().count() < 512,
            "{} chars",
            message.chars().count()
        );

        let range = format!(">=1.0\u{202e}\n{}", "9".repeat(4096));
        let err =
            validate_plugin_dependencies("demo", &[dependency("dep-a", Some(&range))]).unwrap_err();
        let HermesError::Validation(message) = err else {
            panic!("expected a validation error");
        };
        assert!(message.contains("\\u{202e}"), "{message}");
        assert!(message.contains("\\n"), "{message}");
        assert!(!message.contains('\u{202e}'), "{message}");
        assert!(
            message.chars().count() < 1024,
            "{} chars",
            message.chars().count()
        );
    }

    #[test]
    fn reported_failure_dedup_memory_is_strictly_bounded() {
        let mut registry = PluginHookRegistry::new();
        let counter = Arc::new(AtomicUsize::new(0));
        let owners = ["owner-a", "owner-b", "owner-c", "owner-d", "owner-e"];
        for owner in owners {
            let counter = Arc::clone(&counter);
            registry
                .register_hook(
                    owner,
                    LLM_HTTP_RESPONSE_HOOK,
                    Arc::new(move |_payload: &serde_json::Value| {
                        let index = counter.fetch_add(1, Ordering::Relaxed);
                        Err(HermesError::Validation(format!(
                            "request id {index} failed with a changing nonce"
                        )))
                    }),
                )
                .unwrap();
        }
        let rounds = MAX_REPORTED_FAILURES_PER_OWNER + 4;
        for _ in 0..rounds {
            let outcome = registry
                .dispatch_hook(LLM_HTTP_RESPONSE_HOOK, &json!({}))
                .unwrap();
            assert_eq!(outcome.failures.len(), owners.len());
        }
        assert!(
            registry.reported_failure_count().unwrap() <= MAX_REPORTED_FAILURES,
            "{} > {MAX_REPORTED_FAILURES}",
            registry.reported_failure_count().unwrap()
        );
        for owner in owners {
            assert!(
                registry.reported_failure_count_for_owner(owner).unwrap()
                    <= MAX_REPORTED_FAILURES_PER_OWNER,
                "{owner}: {}",
                registry.reported_failure_count_for_owner(owner).unwrap()
            );
        }
    }

    #[test]
    fn unregister_plugin_removes_only_the_owner_registrations() {
        let mut registry = PluginHookRegistry::new();
        let delivered = Arc::new(Mutex::new(Vec::<String>::new()));
        registry
            .register_hook("keeper", LLM_HTTP_RESPONSE_HOOK, static_callback("kept"))
            .unwrap();
        registry
            .register_hook("gone", LLM_HTTP_RESPONSE_HOOK, static_callback("dropped"))
            .unwrap();
        registry
            .subscribe_event(
                "keeper",
                "gateway_message",
                recording_callback(&delivered, "keeper"),
            )
            .unwrap();
        registry
            .subscribe_event(
                "gone",
                "gateway_message",
                recording_callback(&delivered, "gone"),
            )
            .unwrap();

        let report = registry.unregister_plugin("gone").unwrap();
        assert_eq!(report.hooks, 1);
        assert_eq!(report.events, 1);

        assert_eq!(registry.hook_owners(LLM_HTTP_RESPONSE_HOOK), vec!["keeper"]);
        assert_eq!(
            registry.event_subscribers("gateway_message"),
            vec!["keeper"]
        );
        let outcome = registry
            .dispatch_hook(LLM_HTTP_RESPONSE_HOOK, &json!({}))
            .unwrap();
        assert_eq!(
            outcome
                .results
                .iter()
                .map(|result| result.owner.as_str())
                .collect::<Vec<_>>(),
            vec!["keeper"]
        );
        let events = registry
            .dispatch_event("gateway_message", &json!({}))
            .unwrap();
        assert_eq!(events.attempted, 1);
        assert!(events.queued);
        let flushed = registry.flush_events(Duration::from_secs(2)).unwrap();
        assert_eq!(flushed.delivered, 1);
        assert_eq!(*delivered.lock().unwrap(), vec!["keeper".to_owned()]);

        let ghost = registry.unregister_plugin("ghost").unwrap();
        assert_eq!(ghost.hooks, 0);
        assert_eq!(ghost.events, 0);
        assert!(matches!(
            registry.unregister_plugin("../evil").unwrap_err(),
            HermesError::Validation(_)
        ));
        registry.shutdown_events(Duration::from_secs(2)).unwrap();
    }

    #[test]
    fn unregister_plugin_drops_queued_owner_event_deliveries() {
        let mut registry = PluginHookRegistry::new();
        let gate = test_gate();
        let started = Arc::new(AtomicBool::new(false));
        let delivered = Arc::new(Mutex::new(Vec::<String>::new()));
        registry
            .subscribe_event(
                "blocker",
                "blocking_event",
                gated_recording_callback(
                    Arc::clone(&gate),
                    Arc::clone(&started),
                    &delivered,
                    "blocker",
                ),
            )
            .unwrap();
        registry
            .subscribe_event(
                "gone",
                "queued_event",
                recording_callback(&delivered, "gone"),
            )
            .unwrap();

        let blocking = registry
            .dispatch_event("blocking_event", &json!({}))
            .unwrap();
        assert!(blocking.queued);
        wait_until_started(&started);

        let queued = registry.dispatch_event("queued_event", &json!({})).unwrap();
        assert!(queued.queued);
        assert_eq!(registry.pending_event_count().unwrap(), 1);

        let report = registry.unregister_plugin("gone").unwrap();
        assert_eq!(report.events, 1);
        assert_eq!(registry.pending_event_count().unwrap(), 0);

        open_test_gate(&gate);
        let flushed = registry.flush_events(Duration::from_secs(5)).unwrap();
        assert_eq!(flushed.delivered, 1);
        assert_eq!(*delivered.lock().unwrap(), vec!["blocker".to_owned()]);
        registry.shutdown_events(Duration::from_secs(2)).unwrap();
    }

    // ---------------------------------------------------------------------
    // Event bus
    // ---------------------------------------------------------------------

    #[test]
    fn event_dispatch_isolates_subscribers_and_preserves_registration_order() {
        let mut registry = PluginHookRegistry::new();
        let delivered = Arc::new(Mutex::new(Vec::<String>::new()));
        registry
            .subscribe_event(
                "alpha",
                "gateway_message",
                recording_callback(&delivered, "alpha"),
            )
            .unwrap();
        registry
            .subscribe_event(
                "beta",
                "gateway_message",
                failing_callback("subscriber boom"),
            )
            .unwrap();
        registry
            .subscribe_event(
                "gamma",
                "gateway_message",
                recording_callback(&delivered, "gamma"),
            )
            .unwrap();

        let outcome = registry
            .dispatch_event("gateway_message", &json!({"n": 1}))
            .unwrap();
        assert_eq!(outcome.attempted, 3);
        assert!(outcome.queued);
        assert!(!outcome.overflow_dropped);
        assert!(!outcome.depth_cap_dropped);
        let flushed = registry.flush_events(Duration::from_secs(2)).unwrap();
        assert_eq!(flushed.delivered, 3);
        assert_eq!(flushed.failures.len(), 1);
        assert_eq!(flushed.failures[0].owner, "beta");
        assert_eq!(flushed.failures[0].surface, "gateway_message");
        assert_eq!(
            *delivered.lock().unwrap(),
            vec!["alpha".to_owned(), "gamma".to_owned()]
        );

        let quiet = registry.dispatch_event("quiet_event", &json!({})).unwrap();
        assert_eq!(quiet.attempted, 0);
        assert!(!quiet.queued);
        assert_eq!(
            registry
                .flush_events(Duration::from_millis(50))
                .unwrap()
                .failures,
            Vec::new()
        );
        registry.shutdown_events(Duration::from_secs(2)).unwrap();
    }

    #[test]
    fn event_dispatch_is_non_blocking_and_delivers_later_subscribers() {
        let mut registry = PluginHookRegistry::new();
        let gate = test_gate();
        let started = Arc::new(AtomicBool::new(false));
        let delivered = Arc::new(Mutex::new(Vec::<String>::new()));
        registry
            .subscribe_event(
                "slow",
                "parity_event",
                gated_recording_callback(
                    Arc::clone(&gate),
                    Arc::clone(&started),
                    &delivered,
                    "slow",
                ),
            )
            .unwrap();
        registry
            .subscribe_event(
                "later",
                "parity_event",
                recording_callback(&delivered, "later"),
            )
            .unwrap();

        let begin = Instant::now();
        let outcome = registry
            .dispatch_event("parity_event", &json!({"n": 1}))
            .unwrap();
        let elapsed = begin.elapsed();
        assert!(
            elapsed < Duration::from_secs(2),
            "dispatch_event blocked for {elapsed:?}"
        );
        assert_eq!(outcome.attempted, 2);
        assert!(outcome.queued);
        assert!(!outcome.overflow_dropped);
        assert!(delivered.lock().unwrap().is_empty());

        open_test_gate(&gate);
        let flushed = registry.flush_events(Duration::from_secs(5)).unwrap();
        assert_eq!(flushed.delivered, 2);
        assert_eq!(flushed.failures, Vec::new());
        assert!(started.load(Ordering::Acquire));
        assert_eq!(
            *delivered.lock().unwrap(),
            vec!["slow".to_owned(), "later".to_owned()]
        );
        registry.shutdown_events(Duration::from_secs(2)).unwrap();
    }

    #[test]
    fn event_dispatch_overflow_is_bounded_and_never_blocks() {
        let mut registry = PluginHookRegistry::new();
        let gate = test_gate();
        let started = Arc::new(AtomicBool::new(false));
        let delivered = Arc::new(Mutex::new(Vec::<String>::new()));
        registry
            .subscribe_event(
                "slow",
                "overflow_event",
                gated_recording_callback(
                    Arc::clone(&gate),
                    Arc::clone(&started),
                    &delivered,
                    "slow",
                ),
            )
            .unwrap();

        let extra = 8;
        let mut accepted = 0;
        let mut overflow = 0;
        for _ in 0..(MAX_EVENT_PENDING + extra) {
            let outcome = registry
                .dispatch_event("overflow_event", &json!({}))
                .unwrap();
            if outcome.queued {
                accepted += 1;
            }
            if outcome.overflow_dropped {
                overflow += 1;
            }
            assert!(outcome.queue_depth <= MAX_EVENT_PENDING);
        }
        assert_eq!(accepted, MAX_EVENT_PENDING);
        assert_eq!(overflow, extra);
        assert!(
            registry
                .pending_event_count()
                .unwrap()
                .saturating_add(registry.in_flight_event_count().unwrap())
                <= MAX_EVENT_PENDING
        );
        assert!(registry.event_overflow_dropped_count().unwrap() >= u64::try_from(extra).unwrap());

        open_test_gate(&gate);
        let flushed = registry.flush_events(Duration::from_secs(10)).unwrap();
        assert_eq!(flushed.delivered, MAX_EVENT_PENDING);
        assert_eq!(delivered.lock().unwrap().len(), MAX_EVENT_PENDING);
        assert!(started.load(Ordering::Acquire));
        registry.shutdown_events(Duration::from_secs(2)).unwrap();
    }

    #[test]
    fn event_dispatch_enforces_the_recursion_depth_cap() {
        let mut registry = PluginHookRegistry::new();
        let nested_outcomes = Arc::new(Mutex::new(Vec::<PluginEventOutcome>::new()));
        let nested_handle: Arc<Mutex<Option<std::sync::Weak<PluginHookRegistry>>>> =
            Arc::new(Mutex::new(None));
        let nested_handle_for_closure = Arc::clone(&nested_handle);
        let nested_sink = Arc::clone(&nested_outcomes);
        registry
            .subscribe_event(
                "recursion",
                "chained_event",
                Arc::new(move |payload: &serde_json::Value| {
                    let registry = nested_handle_for_closure
                        .lock()
                        .unwrap()
                        .as_ref()
                        .and_then(std::sync::Weak::upgrade);
                    if let Some(registry) = registry {
                        let outcome = registry.dispatch_event("chained_event", payload)?;
                        nested_sink.lock().unwrap().push(outcome);
                    }
                    Ok(None)
                }),
            )
            .unwrap();
        let registry = Arc::new(registry);
        *nested_handle.lock().unwrap() = Some(Arc::downgrade(&registry));

        let outer = registry
            .dispatch_event("chained_event", &json!({"n": 1}))
            .unwrap();
        assert_eq!(outer.attempted, 1);
        assert!(outer.queued);
        assert!(!outer.depth_cap_dropped);
        let flushed = registry.flush_events(Duration::from_secs(2)).unwrap();
        assert_eq!(flushed.delivered, MAX_PLUGIN_EVENT_EMIT_DEPTH);
        let nested = nested_outcomes.lock().unwrap();
        assert_eq!(nested.len(), MAX_PLUGIN_EVENT_EMIT_DEPTH);
        assert_eq!(
            nested
                .iter()
                .filter(|outcome| outcome.depth_cap_dropped)
                .count(),
            1
        );
        assert!(nested.last().unwrap().depth_cap_dropped);
        assert!(
            nested[..MAX_PLUGIN_EVENT_EMIT_DEPTH - 1]
                .iter()
                .all(|outcome| outcome.queued && !outcome.depth_cap_dropped)
        );
        drop(nested);
        registry.shutdown_events(Duration::from_secs(2)).unwrap();
    }

    #[test]
    fn event_names_are_validated_fail_closed() {
        let too_long = "a".repeat(MAX_PLUGIN_EVENT_NAME_BYTES + 1);
        for bad in [
            "",
            "UPPER",
            "-leading",
            ".leading",
            ":bad",
            "bad:",
            "a::b",
            "bad event",
            "a:..:b",
            "has/slash",
            "tab\tname",
            too_long.as_str(),
        ] {
            let err = validate_plugin_event_name(bad).unwrap_err();
            assert!(
                matches!(&err, HermesError::Validation(message) if message.contains("event name")),
                "{bad}: {err}"
            );
        }
        let at_limit = "a".repeat(MAX_PLUGIN_EVENT_NAME_BYTES);
        for good in [
            "a",
            "gateway_message",
            "0start",
            "a.b-c_d",
            "emitter:tick",
            "a.b:c-d:0event",
            at_limit.as_str(),
        ] {
            validate_plugin_event_name(good).unwrap_or_else(|err| panic!("{good}: {err}"));
        }
    }

    #[test]
    fn event_subscription_caps_fail_closed_per_owner_distinct_and_in_total() {
        let mut per_owner = PluginHookRegistry::new();
        for _ in 0..MAX_EVENT_SUBSCRIPTIONS_PER_OWNER {
            per_owner
                .subscribe_event("owner-a", "cap_event", static_callback("x"))
                .unwrap();
        }
        let err = per_owner
            .subscribe_event("owner-a", "cap_event", static_callback("x"))
            .unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(message)
                if message.contains("per-owner maximum")),
            "{err}"
        );

        let mut distinct = PluginHookRegistry::new();
        for index in 0..MAX_DISTINCT_PLUGIN_EVENTS {
            let owner = format!("owner-{index:03}");
            let event = format!("event-{index:03}");
            distinct
                .subscribe_event(&owner, &event, static_callback("x"))
                .unwrap();
        }
        assert_eq!(distinct.events.len(), MAX_DISTINCT_PLUGIN_EVENTS);
        let err = distinct
            .subscribe_event("owner-extra", "one-event-too-many", static_callback("x"))
            .unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(message) if message.contains("distinct events")),
            "{err}"
        );

        let mut total = PluginHookRegistry::new();
        for index in 0..MAX_DISTINCT_PLUGIN_EVENTS {
            let event = format!("event-{index:03}");
            for prefix in ["owner-a", "owner-b"] {
                let owner = format!("{prefix}-{index:03}");
                total
                    .subscribe_event(&owner, &event, static_callback("x"))
                    .unwrap();
            }
        }
        assert_eq!(
            total.event_subscription_count(),
            MAX_EVENT_SUBSCRIPTIONS_TOTAL
        );
        let err = total
            .subscribe_event("owner-overflow", "event-000", static_callback("x"))
            .unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(message) if message.contains("total maximum")),
            "{err}"
        );
    }

    #[test]
    fn flush_without_events_is_empty_and_counters_are_zero() {
        let registry = PluginHookRegistry::new();
        let outcome = registry.flush_events(Duration::from_millis(50)).unwrap();
        assert_eq!(outcome.failures, Vec::new());
        assert_eq!(outcome.delivered, 0);
        assert_eq!(outcome.overflow_dropped, 0);
        assert_eq!(outcome.depth_cap_dropped, 0);
        assert_eq!(registry.pending_event_count().unwrap(), 0);
        assert_eq!(registry.in_flight_event_count().unwrap(), 0);
        assert_eq!(registry.event_overflow_dropped_count().unwrap(), 0);
        assert_eq!(registry.event_depth_cap_dropped_count().unwrap(), 0);
        registry.shutdown_events(Duration::from_secs(2)).unwrap();
    }

    #[test]
    fn event_flush_and_shutdown_accept_duration_max() {
        let mut registry = PluginHookRegistry::new();
        let gate = test_gate();
        let started = Arc::new(AtomicBool::new(false));
        let delivered = Arc::new(Mutex::new(Vec::<String>::new()));
        registry
            .subscribe_event(
                "owner",
                "max_timeout_event",
                gated_recording_callback(
                    Arc::clone(&gate),
                    Arc::clone(&started),
                    &delivered,
                    "owner",
                ),
            )
            .unwrap();
        let outcome = registry
            .dispatch_event("max_timeout_event", &json!({}))
            .unwrap();
        assert!(outcome.queued);
        wait_until_started(&started);

        let flusher = registry.clone();
        let flushing = thread::spawn(move || flusher.flush_events(Duration::MAX));
        // Without a clamped deadline this flush would compute an immediate
        // expiry and fail while the callback is still gated.
        thread::sleep(Duration::from_millis(50));
        open_test_gate(&gate);

        let flushed = flushing.join().unwrap().unwrap();
        assert_eq!(flushed.delivered, 1);
        assert_eq!(*delivered.lock().unwrap(), vec!["owner".to_owned()]);
        registry.shutdown_events(Duration::MAX).unwrap();
    }

    #[test]
    fn event_flush_fails_closed_when_the_worker_records_a_fatal_error() {
        let mut registry = PluginHookRegistry::new();
        let gate = test_gate();
        let started = Arc::new(AtomicBool::new(false));
        let delivered = Arc::new(Mutex::new(Vec::<String>::new()));
        registry
            .subscribe_event(
                "blocker",
                "fatal_event",
                gated_failing_callback(Arc::clone(&gate), Arc::clone(&started)),
            )
            .unwrap();
        registry
            .subscribe_event(
                "queued",
                "queued_after_fatal",
                recording_callback(&delivered, "queued"),
            )
            .unwrap();

        let blocking = registry.dispatch_event("fatal_event", &json!({})).unwrap();
        assert!(blocking.queued);
        wait_until_started(&started);
        let queued = registry
            .dispatch_event("queued_after_fatal", &json!({}))
            .unwrap();
        assert!(queued.queued);
        assert_eq!(registry.pending_event_count().unwrap(), 1);

        // Poison the shared failure reporter: the blocked callback's error can
        // then no longer be recorded, which drives the worker into `fatal_error`.
        let reporter = Arc::clone(&registry.reporter.reported_failures);
        let poisoned = thread::spawn(move || {
            let _guard = reporter.lock().unwrap();
            panic!("poison the failure reporter mid-flush");
        })
        .join();
        assert!(poisoned.is_err());

        let flusher = registry.clone();
        let flushing = thread::spawn(move || flusher.flush_events(Duration::from_secs(5)));
        // Give the flush thread a chance to park on the event-bus condvar; even
        // if it starts later, the fatal check must still fail it closed.
        thread::sleep(Duration::from_millis(50));
        open_test_gate(&gate);

        let err = flushing.join().unwrap().unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(message) if message.contains("worker failed")),
            "{err}"
        );
        assert_eq!(registry.pending_event_count().unwrap(), 0);
        assert!(delivered.lock().unwrap().is_empty());
    }

    #[test]
    fn drop_clears_queued_event_jobs_on_the_detached_worker() {
        let mut registry = PluginHookRegistry::new();
        let gate = test_gate();
        let started = Arc::new(AtomicBool::new(false));
        let delivered = Arc::new(Mutex::new(Vec::<String>::new()));
        registry
            .subscribe_event(
                "blocker",
                "drop_blocking_event",
                gated_recording_callback(
                    Arc::clone(&gate),
                    Arc::clone(&started),
                    &delivered,
                    "blocker",
                ),
            )
            .unwrap();
        registry
            .subscribe_event(
                "queued",
                "drop_queued_event",
                recording_callback(&delivered, "queued"),
            )
            .unwrap();

        let blocking = registry
            .dispatch_event("drop_blocking_event", &json!({}))
            .unwrap();
        assert!(blocking.queued);
        wait_until_started(&started);
        let queued = registry
            .dispatch_event("drop_queued_event", &json!({}))
            .unwrap();
        assert!(queued.queued);
        assert_eq!(registry.pending_event_count().unwrap(), 1);

        drop(registry);
        open_test_gate(&gate);

        let deadline = Instant::now() + Duration::from_secs(2);
        while delivered.lock().unwrap().is_empty() {
            assert!(
                Instant::now() < deadline,
                "in-flight callback did not finish after the registry was dropped"
            );
            thread::sleep(Duration::from_millis(5));
        }
        // The queued job must never run once the last registry handle is gone.
        thread::sleep(Duration::from_millis(50));
        assert_eq!(*delivered.lock().unwrap(), vec!["blocker".to_owned()]);
    }

    #[test]
    fn shutdown_events_drains_and_rejects_later_emits() {
        let mut registry = PluginHookRegistry::new();
        let delivered = Arc::new(Mutex::new(Vec::<String>::new()));
        registry
            .subscribe_event(
                "owner",
                "shutdown_event",
                recording_callback(&delivered, "owner"),
            )
            .unwrap();
        let outcome = registry
            .dispatch_event("shutdown_event", &json!({}))
            .unwrap();
        assert!(outcome.queued);
        registry.shutdown_events(Duration::from_secs(2)).unwrap();
        assert_eq!(*delivered.lock().unwrap(), vec!["owner".to_owned()]);

        let err = registry
            .dispatch_event("shutdown_event", &json!({}))
            .unwrap_err();
        assert!(
            matches!(&err, HermesError::Validation(message) if message.contains("shut down")),
            "{err}"
        );
    }

    #[test]
    fn registry_clones_share_callback_identity_and_event_worker() {
        let mut first = PluginHookRegistry::new();
        let mut second = first.clone();
        first
            .register_hook("owner-a", LLM_HTTP_RESPONSE_HOOK, static_callback("a"))
            .unwrap();
        let first_ids = first.hook_callback_ids(LLM_HTTP_RESPONSE_HOOK);
        assert_eq!(first_ids.len(), 1);
        second
            .register_hook("owner-b", LLM_HTTP_RESPONSE_HOOK, static_callback("b"))
            .unwrap();
        let second_ids = second.hook_callback_ids(LLM_HTTP_RESPONSE_HOOK);
        assert_eq!(second_ids.len(), 1);
        assert_ne!(first_ids[0], second_ids[0]);

        let delivered = Arc::new(Mutex::new(Vec::<String>::new()));
        first
            .subscribe_event(
                "owner-a",
                "clone_event",
                recording_callback(&delivered, "owner-a"),
            )
            .unwrap();
        let outcome = first.dispatch_event("clone_event", &json!({})).unwrap();
        assert!(outcome.queued);
        second.shutdown_events(Duration::from_secs(2)).unwrap();
        let flushed = first.flush_events(Duration::from_secs(2)).unwrap();
        assert_eq!(flushed.delivered, 1);
        assert_eq!(*delivered.lock().unwrap(), vec!["owner-a".to_owned()]);
        let err = first.dispatch_event("clone_event", &json!({})).unwrap_err();
        assert!(
            matches!(&err, HermesError::Validation(message) if message.contains("shut down")),
            "{err}"
        );
    }

    #[test]
    fn poisoned_failure_reporter_fails_closed() {
        let mut registry = PluginHookRegistry::new();
        registry
            .register_hook("leaky", LLM_HTTP_RESPONSE_HOOK, failing_callback("boom"))
            .unwrap();
        let reporter = Arc::clone(&registry.reporter.reported_failures);
        let poisoned = thread::spawn(move || {
            let _guard = reporter.lock().unwrap();
            panic!("poison the failure reporter");
        })
        .join();
        assert!(poisoned.is_err());

        let err = registry
            .dispatch_hook(LLM_HTTP_RESPONSE_HOOK, &json!({}))
            .unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(message) if message.contains("poisoned")),
            "{err}"
        );
        assert!(registry.reported_failure_count().is_err());
        assert!(registry.reported_failure_count_for_owner("leaky").is_err());
    }

    #[test]
    fn poisoned_event_bus_state_fails_closed() {
        let mut registry = PluginHookRegistry::new();
        registry
            .subscribe_event("owner", "poison_event", static_callback("x"))
            .unwrap();
        let inner = Arc::clone(&registry.event_bus.inner);
        let poisoned = thread::spawn(move || {
            let _guard = inner.state.lock().unwrap();
            panic!("poison the event bus state");
        })
        .join();
        assert!(poisoned.is_err());

        let err = registry
            .dispatch_event("poison_event", &json!({}))
            .unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(message) if message.contains("poisoned")),
            "{err}"
        );
        assert!(registry.pending_event_count().is_err());
        assert!(registry.shutdown_events(Duration::from_millis(50)).is_err());
    }

    fn smoke_run(code: Option<i32>, stdout: &str, stderr: &str) -> super::HookSmokeRun {
        super::HookSmokeRun {
            return_code: code,
            stdout: stdout.to_owned(),
            stderr: stderr.to_owned(),
            timed_out: false,
        }
    }

    #[test]
    fn smoke_and_doctor_report_nonzero_and_signal_crashes_with_sanitized_stderr() {
        let spec = super::HookSmokeSpec {
            async_rewake: false,
            blocking_event: true,
            tool_matches: true,
        };
        let sample_fixture = concat!("sk-test-", "1234567890", "abcdef");
        let crash = super::evaluate_hook_smoke_run(
            spec,
            &smoke_run(
                Some(7),
                "",
                &format!("setup failed\nOPENAI_API_KEY={sample_fixture}"),
            ),
        );
        assert!(!crash.success);
        assert_eq!(crash.failure.as_deref(), Some("exited with code 7"));
        let diagnostic = crash.stderr.as_deref().unwrap();
        assert!(!diagnostic.contains(sample_fixture), "{diagnostic}");
        assert!(diagnostic.contains("OPENAI_API_KEY") || diagnostic.contains("REDACTED"));

        let signal = super::evaluate_hook_smoke_run(spec, &smoke_run(Some(-9), "", "killed"));
        assert_eq!(signal.failure.as_deref(), Some("was killed by signal 9"));
        let missing = super::evaluate_hook_smoke_run(spec, &smoke_run(None, "", "spawn failed"));
        assert!(missing.failure.is_some());
        let mut timeout_run = smoke_run(Some(0), "", "");
        timeout_run.timed_out = true;
        assert!(
            super::evaluate_hook_smoke_run(spec, &timeout_run)
                .failure
                .is_some()
        );
    }

    #[test]
    fn smoke_answers_and_matcher_skips_are_not_misreported_as_crashes() {
        let blocking = super::HookSmokeSpec {
            async_rewake: false,
            blocking_event: true,
            tool_matches: true,
        };
        let block = super::evaluate_hook_smoke_run(
            blocking,
            &smoke_run(Some(super::HOOK_BLOCK_EXIT_CODE), "", ""),
        );
        assert!(block.success && block.directive_accepted);
        let directive = super::evaluate_hook_smoke_run(
            blocking,
            &smoke_run(Some(3), r#"{"decision":"block"}"#, ""),
        );
        assert!(directive.success && directive.directive_accepted);
        let non_directive = super::evaluate_hook_smoke_run(
            blocking,
            &smoke_run(Some(3), "ordinary diagnostics", ""),
        );
        assert!(!non_directive.success);

        let wake = super::evaluate_hook_smoke_run(
            super::HookSmokeSpec {
                async_rewake: true,
                blocking_event: false,
                tool_matches: true,
            },
            &smoke_run(Some(super::HOOK_WAKE_EXIT_CODE), "", ""),
        );
        assert!(wake.success && wake.directive_accepted);
        let skipped = super::evaluate_hook_smoke_run(
            super::HookSmokeSpec {
                async_rewake: false,
                blocking_event: true,
                tool_matches: false,
            },
            &smoke_run(Some(9), "", "not invoked"),
        );
        assert!(skipped.skipped_tool_mismatch);
        assert!(skipped.failure.is_none());
        assert!(!skipped.success);
    }
}
