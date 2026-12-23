//! Request state and owner capability negotiation at a compaction boundary.
//!
//! A compaction may rebuild the running system prompt and tool list before it
//! stores the compacted transcript. When that store aborts, the request must
//! keep the prompt and tools it was already sending: otherwise the chat changes
//! its request now and silently changes it back when the session is reopened.
//! The same boundary is where a worker learns, from its owner's adoption
//! answer, whether the owner accepts the prompt inside the transcript receipt.

#![forbid(unsafe_code)]

use hermes_core::Message;
use hermes_providers::types::ToolDefinition;
use serde_json::{Map, Value};

/// One published provider-facing tool list.
///
/// The generation orders concurrent refreshes; the owner token identifies the
/// refresh that published this exact snapshot. A rollback only takes back the
/// snapshot it published itself, so a reload that finished in between keeps
/// its newer tools.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolSnapshot {
    /// Provider-facing definitions in published order.
    pub definitions: Vec<ToolDefinition>,
    /// Monotonic generation of this snapshot.
    pub generation: u64,
    /// Owner token of the refresh that published this snapshot.
    pub owner: u64,
    /// Selection key the snapshot was built for, when one exists.
    pub selection: Option<String>,
    /// Delegation backend its delegate tool was built from, when any.
    pub delegation_backend: Option<String>,
}

impl ToolSnapshot {
    /// Construct a snapshot for `definitions` at `generation`, published by `owner`.
    #[must_use]
    pub fn new(definitions: Vec<ToolDefinition>, generation: u64, owner: u64) -> Self {
        Self {
            definitions,
            generation,
            owner,
            selection: None,
            delegation_backend: None,
        }
    }

    /// Record the tool selection this snapshot was built for.
    #[must_use]
    pub fn with_selection(mut self, selection: impl Into<String>) -> Self {
        self.selection = Some(selection.into());
        self
    }

    /// Record the delegation backend the delegate tool was built from.
    #[must_use]
    pub fn with_delegation_backend(mut self, backend: impl Into<String>) -> Self {
        self.delegation_backend = Some(backend.into());
        self
    }

    /// Whether both snapshots publish the same request-facing tool list.
    ///
    /// Generation and owner tokens are bookkeeping, not part of what a model is
    /// asked to use, so they never make two otherwise equal snapshots differ.
    #[must_use]
    pub fn same_request_tools(&self, other: &Self) -> bool {
        self.definitions == other.definitions
            && self.selection == other.selection
            && self.delegation_backend == other.delegation_backend
    }
}

/// What one tool refresh replaced and what it published.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolRefresh {
    /// Owner token the refresh published under.
    pub owner: u64,
    /// Snapshot captured immediately before the refresh published.
    pub replaced: ToolSnapshot,
    /// Snapshot the refresh published.
    pub published: ToolSnapshot,
}

impl ToolRefresh {
    /// Construct a refresh record from its two snapshots.
    #[must_use]
    pub fn new(replaced: ToolSnapshot, published: ToolSnapshot) -> Self {
        Self {
            owner: published.owner,
            replaced,
            published,
        }
    }

    /// Whether `live` is still exactly the snapshot this refresh published.
    #[must_use]
    pub fn owns(&self, live: &ToolSnapshot) -> bool {
        live.owner == self.owner && live == &self.published
    }
}

/// The prompt and tools a compaction boundary started from and rebuilt.
#[derive(Debug, Clone)]
pub struct RequestState {
    prompt: Option<Message>,
    rebuilt_prompt: Option<Message>,
    tool_state: ToolSnapshot,
    rebuilt_tool_state: ToolSnapshot,
    refresh: Option<ToolRefresh>,
}

impl RequestState {
    /// Capture the request before the boundary rebuild.
    #[must_use]
    pub fn capture(prompt: Option<Message>, tool_state: ToolSnapshot) -> Self {
        Self {
            rebuilt_prompt: prompt.clone(),
            prompt,
            rebuilt_tool_state: tool_state.clone(),
            tool_state,
            refresh: None,
        }
    }

    /// Record the prompt and tool list the boundary rebuilt.
    pub fn rebuilt(&mut self, prompt: Option<Message>, tool_state: ToolSnapshot) {
        self.rebuilt_prompt = prompt;
        self.rebuilt_tool_state = tool_state;
    }

    /// Record the tool refresh this boundary performed, if it performed one.
    pub fn note_tool_refresh(&mut self, refresh: ToolRefresh) {
        self.refresh = Some(refresh);
    }

    /// Choose the prompt and tools the next request must send.
    ///
    /// A committed compaction keeps the rebuilt request. An aborted one puts
    /// back the previous prompt, and takes back its tool refresh only while the
    /// live snapshot is still the one that refresh published: a reload that
    /// finished later is newer than this boundary and stays.
    #[must_use]
    pub fn settle(&self, rolled_back: bool, live: &ToolSnapshot) -> RequestSettlement {
        if !rolled_back {
            return RequestSettlement {
                prompt: self.rebuilt_prompt.clone(),
                tool_state: live.clone(),
            };
        }
        let tool_state = match self.refresh.as_ref() {
            Some(refresh) if refresh.owns(live) => refresh.replaced.clone(),
            None if live == &self.rebuilt_tool_state => self.tool_state.clone(),
            _ => live.clone(),
        };
        RequestSettlement {
            prompt: self.prompt.clone(),
            tool_state,
        }
    }
}

/// The request a compaction boundary leaves for the next provider call.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestSettlement {
    /// Prompt to send next.
    pub prompt: Option<Message>,
    /// Tool list to send next.
    pub tool_state: ToolSnapshot,
}

/// Failures from post-commit row annotation work.
///
/// The transcript is already durable when annotations run, so an annotation
/// failure is recorded and logged by the caller; it never turns a committed
/// compaction into an aborted one or makes the next flush repeat those rows.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PostCommitAnnotations {
    failures: Vec<String>,
}

impl PostCommitAnnotations {
    /// Construct an empty annotation log.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Run one annotation pass, recording a failure instead of propagating it.
    pub fn apply(&mut self, annotations: impl FnOnce() -> Result<(), String>) {
        if let Err(error) = annotations() {
            self.failures.push(error);
        }
    }

    /// Whether every annotation pass succeeded.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.failures.is_empty()
    }

    /// The failures recorded so far, in the order they happened.
    #[must_use]
    pub fn failures(&self) -> &[String] {
        &self.failures
    }
}

/// What an owner's `worker.adopt` answer supports for compression receipts.
///
/// An owner that predates a field omits it, which reads as unsupported here.
/// The capability is negotiated again on every adoption and is not inherited
/// by a successor that reattached to a detached worker without being asked.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct CompactionOwnerCapability {
    /// An occupied-ID dispatch refusal is recorded as a replayable receipt.
    pub dispatch_receipts: bool,
    /// `compression.publish` accepts excluded tail identifiers.
    pub publish_excluded_tail_ids: bool,
    /// `compression.archive` accepts `system_prompt` and commits it with the transcript.
    pub compaction_prompt: bool,
}

impl CompactionOwnerCapability {
    /// Read the capability from one adoption answer.
    ///
    /// Only a literal `true` advertises support; a missing, false, or non-boolean
    /// field keeps the older payload shape.
    #[must_use]
    pub fn from_adoption(answer: &Value) -> Self {
        let flag = |name: &str| answer.get(name).and_then(Value::as_bool) == Some(true);
        Self {
            dispatch_receipts: flag("dispatch_receipts"),
            publish_excluded_tail_ids: flag("publish_excluded_tail_ids"),
            compaction_prompt: flag("compaction_prompt"),
        }
    }

    /// The capability of a successor that reattached without being asked.
    ///
    /// Nothing carries over from the owner that preceded it: without a new
    /// adoption answer the worker sends the legacy payload.
    #[must_use]
    pub const fn successor_without_adoption() -> Self {
        Self {
            dispatch_receipts: false,
            publish_excluded_tail_ids: false,
            compaction_prompt: false,
        }
    }

    /// Whether the owner commits the prompt together with the transcript.
    #[must_use]
    pub const fn accepts_compaction_prompt(self) -> bool {
        self.compaction_prompt
    }

    /// Add the prompt to an archive payload only when the owner accepts it.
    ///
    /// A transcript-only owner gets the previous payload byte for byte. The
    /// caller stores the prompt with a second receipt instead, and never
    /// rewrites a journaled entry to the other shape.
    pub fn archive_prompt(
        self,
        payload: &mut Map<String, Value>,
        system_prompt: Option<&str>,
    ) -> ArchivePromptShape {
        match system_prompt {
            Some(system_prompt) if self.compaction_prompt => {
                payload.insert(
                    "system_prompt".to_owned(),
                    Value::String(system_prompt.to_owned()),
                );
                ArchivePromptShape::Atomic
            }
            _ => ArchivePromptShape::Separate,
        }
    }
}

/// Where a compaction's rebuilt prompt reaches the store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchivePromptShape {
    /// The prompt travels inside the transcript receipt and commits with it.
    Atomic,
    /// The transcript commits first and the prompt follows in a second receipt.
    Separate,
}

/// The worker-side store operations a compression receipt needs.
///
/// A managed worker implements this over its owner transport instead of
/// importing the gateway's concrete store. The owner capability is read from
/// the latest adoption answer; the archive reports which prompt shape it used
/// so a transcript-only owner can be followed by exactly one separate prompt
/// write.
pub trait CompactionWorkerStore {
    /// The capability the owner advertised on its latest adoption.
    fn owner_capability(&self) -> CompactionOwnerCapability;

    /// Commit a replacement transcript, with the prompt only when accepted.
    ///
    /// Returns the shape actually used. A refusal is reported to the caller and
    /// is never retried in the other shape.
    fn archive(
        &mut self,
        payload: &mut Map<String, Value>,
        system_prompt: Option<&str>,
    ) -> Result<ArchivePromptShape, String>;

    /// Store the prompt after a transcript-only archive committed.
    ///
    /// The transcript is already durable, so the caller logs a failure here
    /// instead of reporting an aborted compaction.
    fn store_prompt_after_commit(&mut self, system_prompt: &str) -> Result<(), String>;
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use serde_json::{Value, json};

    use super::{
        ArchivePromptShape, CompactionOwnerCapability, CompactionWorkerStore,
        PostCommitAnnotations, RequestState, ToolRefresh, ToolSnapshot,
    };
    use hermes_core::Message;
    use hermes_providers::types::ToolDefinition;

    fn tool(name: &str, description: &str) -> ToolDefinition {
        ToolDefinition {
            name: name.to_owned(),
            description: description.to_owned(),
            parameters: json!({"type": "object"}),
        }
    }

    fn snapshot(generation: u64, owner: u64, name: &str) -> ToolSnapshot {
        ToolSnapshot::new(vec![tool(name, "does work")], generation, owner)
    }

    #[test]
    fn an_aborted_compaction_restores_the_prompt_and_tool_list_it_used() {
        let prompt = Message::system("old prompt");
        let old_tools = snapshot(1, 10, "old_tool");
        let mut state = RequestState::capture(Some(prompt.clone()), old_tools.clone());
        let rebuilt_tools = snapshot(2, 11, "new_tool");
        state.rebuilt(
            Some(Message::system("rebuilt prompt")),
            rebuilt_tools.clone(),
        );
        state.note_tool_refresh(ToolRefresh::new(old_tools.clone(), rebuilt_tools.clone()));

        let settlement = state.settle(true, &rebuilt_tools);
        assert_eq!(settlement.prompt, Some(prompt));
        assert_eq!(settlement.tool_state, old_tools);
    }

    #[test]
    fn a_committed_compaction_keeps_the_rebuilt_prompt_and_live_tools() {
        let mut state = RequestState::capture(
            Some(Message::system("old prompt")),
            snapshot(1, 10, "old_tool"),
        );
        let rebuilt_prompt = Message::system("rebuilt prompt");
        let rebuilt_tools = snapshot(2, 11, "new_tool");
        state.rebuilt(Some(rebuilt_prompt.clone()), rebuilt_tools.clone());
        state.note_tool_refresh(ToolRefresh::new(
            snapshot(1, 10, "old_tool"),
            rebuilt_tools.clone(),
        ));

        let settlement = state.settle(false, &rebuilt_tools);
        assert_eq!(settlement.prompt, Some(rebuilt_prompt));
        assert_eq!(settlement.tool_state, rebuilt_tools);
    }

    #[test]
    fn a_newer_reload_is_not_undone_by_an_older_rollback() {
        let old_tools = snapshot(1, 10, "old_tool");
        let mut state =
            RequestState::capture(Some(Message::system("old prompt")), old_tools.clone());
        let rebuilt_tools = snapshot(2, 11, "new_tool");
        state.rebuilt(
            Some(Message::system("rebuilt prompt")),
            rebuilt_tools.clone(),
        );
        state.note_tool_refresh(ToolRefresh::new(old_tools, rebuilt_tools));
        let reloaded = snapshot(3, 12, "reloaded_tool");

        let settlement = state.settle(true, &reloaded);
        assert_eq!(
            settlement.tool_state, reloaded,
            "a reload that finished after the boundary is newer than it"
        );
    }

    #[test]
    fn a_reload_that_landed_before_the_refresh_is_still_restored() {
        let reloaded = snapshot(1, 9, "reloaded_tool");
        let mut state =
            RequestState::capture(Some(Message::system("old prompt")), reloaded.clone());
        let rebuilt_tools = snapshot(2, 11, "compaction_tool");
        state.rebuilt(
            Some(Message::system("rebuilt prompt")),
            rebuilt_tools.clone(),
        );
        state.note_tool_refresh(ToolRefresh::new(reloaded.clone(), rebuilt_tools.clone()));

        let settlement = state.settle(true, &rebuilt_tools);
        assert_eq!(settlement.tool_state, reloaded);
    }

    #[test]
    fn a_failed_row_annotation_does_not_abort_the_commit() {
        let mut annotations = PostCommitAnnotations::new();
        annotations.apply(|| Ok(()));
        annotations.apply(|| Err("row annotation refused".to_owned()));
        annotations.apply(|| Ok(()));

        assert!(!annotations.is_clean());
        assert_eq!(annotations.failures()[0].as_str(), "row annotation refused");
    }

    #[test]
    fn each_adoption_renegotiates_the_prompt_field() {
        let current = json!({"dispatch_receipts": true, "compaction_prompt": true});
        let legacy = json!({"dispatch_receipts": true});
        assert!(CompactionOwnerCapability::from_adoption(&current).accepts_compaction_prompt());
        let capability = CompactionOwnerCapability::from_adoption(&legacy);
        assert!(!capability.accepts_compaction_prompt());
        assert!(capability.dispatch_receipts);
        assert!(
            !CompactionOwnerCapability::from_adoption(&json!({"compaction_prompt": 1}))
                .accepts_compaction_prompt(),
            "only a literal true advertises support"
        );
    }

    #[test]
    fn a_successor_that_reattached_without_adoption_gets_the_legacy_shape() {
        let negotiated = CompactionOwnerCapability::from_adoption(
            &json!({"dispatch_receipts": true, "compaction_prompt": true}),
        );
        assert!(negotiated.accepts_compaction_prompt());
        let successor = CompactionOwnerCapability::successor_without_adoption();
        assert!(!successor.accepts_compaction_prompt());
        assert!(!successor.dispatch_receipts);
    }

    #[test]
    fn an_absent_prompt_leaves_a_transcript_only_payload_unchanged() {
        let capability =
            CompactionOwnerCapability::from_adoption(&json!({"compaction_prompt": true}));
        let mut payload = serde_json::Map::new();
        payload.insert("messages".to_owned(), json!([]));
        let before = Value::Object(payload.clone());
        assert_eq!(
            capability.archive_prompt(&mut payload, None),
            ArchivePromptShape::Separate
        );
        assert_eq!(Value::Object(payload), before);
    }

    #[test]
    fn a_transcript_only_owner_never_receives_the_prompt_field() {
        let capability =
            CompactionOwnerCapability::from_adoption(&json!({"dispatch_receipts": true}));
        let mut payload = serde_json::Map::new();
        payload.insert("messages".to_owned(), json!([]));
        assert_eq!(
            capability.archive_prompt(&mut payload, Some("new prompt")),
            ArchivePromptShape::Separate
        );
        assert!(!payload.contains_key("system_prompt"));
    }

    #[test]
    fn an_accepting_owner_gets_the_prompt_in_the_archive_payload() {
        let capability =
            CompactionOwnerCapability::from_adoption(&json!({"compaction_prompt": true}));
        let mut payload = serde_json::Map::new();
        assert_eq!(
            capability.archive_prompt(&mut payload, Some("new prompt")),
            ArchivePromptShape::Atomic
        );
        assert_eq!(payload.get("system_prompt"), Some(&json!("new prompt")));
    }

    #[test]
    fn same_request_tools_ignores_bookkeeping_tokens() {
        let first = snapshot(1, 10, "tool");
        let second = snapshot(2, 20, "tool");
        assert!(first.same_request_tools(&second));
        assert_ne!(first, second);
    }

    struct TestWorker {
        capability: CompactionOwnerCapability,
        separate_prompt: Option<String>,
    }

    impl CompactionWorkerStore for TestWorker {
        fn owner_capability(&self) -> CompactionOwnerCapability {
            self.capability
        }

        fn archive(
            &mut self,
            payload: &mut serde_json::Map<String, Value>,
            system_prompt: Option<&str>,
        ) -> Result<ArchivePromptShape, String> {
            Ok(self.capability.archive_prompt(payload, system_prompt))
        }

        fn store_prompt_after_commit(&mut self, system_prompt: &str) -> Result<(), String> {
            self.separate_prompt = Some(system_prompt.to_owned());
            Ok(())
        }
    }

    #[test]
    fn a_transcript_only_worker_stores_the_prompt_after_the_archive() {
        let mut worker = TestWorker {
            capability: CompactionOwnerCapability::from_adoption(
                &json!({"dispatch_receipts": true}),
            ),
            separate_prompt: None,
        };
        let mut payload = serde_json::Map::new();
        payload.insert("messages".to_owned(), json!([]));
        assert_eq!(
            worker.archive(&mut payload, Some("new prompt")),
            Ok(ArchivePromptShape::Separate)
        );
        assert!(!payload.contains_key("system_prompt"));
        assert!(
            worker.store_prompt_after_commit("new prompt").is_ok(),
            "the separate prompt write succeeds"
        );
        assert_eq!(worker.separate_prompt.as_deref(), Some("new prompt"));
    }

    #[test]
    fn an_atomic_worker_commits_the_prompt_with_the_archive() {
        let mut worker = TestWorker {
            capability: CompactionOwnerCapability::from_adoption(
                &json!({"compaction_prompt": true}),
            ),
            separate_prompt: None,
        };
        let mut payload = serde_json::Map::new();
        payload.insert("messages".to_owned(), json!([]));
        assert_eq!(
            worker.archive(&mut payload, Some("new prompt")),
            Ok(ArchivePromptShape::Atomic)
        );
        assert_eq!(payload.get("system_prompt"), Some(&json!("new prompt")));
        assert_eq!(worker.separate_prompt, None);
    }
}
