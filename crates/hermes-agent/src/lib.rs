//! `hermes-agent` crate of the Hermes Agent Rust workspace.
//!
//! The crate provides the prompt-stable turn engine, depth-bounded subagent
//! delegation, context compression, tool interception and approval contracts,
//! deterministic system-prompt construction, and redacted trajectory writing.

#![forbid(unsafe_code)]

pub mod a2a_proxy_skill_worker_security_parity;
pub mod acp_rate_limit_codex_and_surrogates;
pub mod checkpoint_ahead_and_codex_delta_parity;
pub mod checkpoints;
pub mod codex_route_and_summary_scrub;
pub mod compaction;
pub mod compaction_latches_and_refs;
pub mod compaction_recovery;
pub mod compaction_state;
pub mod compaction_wait;
pub mod completion_framing;
pub mod compressor;
pub mod config_env_tokens_and_reasoning;
pub mod deferred_send;
pub mod delegate;
pub mod delegate_batch;
pub mod dispatch_receipts;
pub mod dsml_markup;
pub mod engine;
pub mod error_surface;
pub mod fanout_outcomes;
pub mod hooks;
pub mod image_count_limit;
pub mod image_rejection_fallback;
pub mod image_replay;
pub mod inline_images;
pub mod intent_ack;
pub mod interceptor;
pub mod memory_delta;
pub mod memory_provider_surface;
pub mod model_guidance;
pub mod native_video;
pub mod observer;
pub mod ollama_served_context;
pub mod outage_budget_and_clock_parity;
pub mod overflow_prune_first_parity;
pub mod plan;
pub mod prepared_compaction;
pub mod prompt;
pub mod prompt_cache_miss;
pub mod receipts;
pub mod redact_structured;
pub mod replay_repetition_and_schema;
pub mod reset_instant;
pub mod route_runtime_snapshot;
mod session_activity;
pub mod skill_review_counter;
pub mod stream_fence;
pub mod subagent_missed_steer_and_call_id_parity;
pub mod subagent_receipt_rotation_and_rules_parity;
pub mod subagent_resume_and_delegation;
mod subdirectory_hints;
pub mod title_generator;
mod tool_runtime;
pub mod trajectory;
pub mod truncation_billing_and_prompt;
pub mod turn_compaction_guard;
mod turn_loop_errors;
pub mod turn_policy;
pub mod turn_retry_receipt;
pub mod turn_surface_tools;
pub mod usage_anchor;
pub mod usage_window;
pub mod verification_evidence;
pub mod working_diff;

/// Compatibility spelling for callers that name the clip replay module.
pub use image_replay as clip_replay;

pub use working_diff::{WorkingDiff, collect_working_diff};

pub use checkpoints::file_versions::{
    CheckpointedFile, FileHistory, FileVersion, FileVersionError, FileVersionPreview,
};
pub use checkpoints::{
    CheckpointDiff, CheckpointInfo, CheckpointManager, DEFAULT_MAX_CHECKPOINTS, undo_hint,
};
pub use compaction::{
    ARCHIVE_LIST_HEADING, ARCHIVE_LIST_MAX_CHARS, BoundedSummaryInput, CODEX_APP_SERVER_API_MODE,
    COMPRESSION_DEFERRED_REASON_KEY, COMPRESSION_DEFERRED_RESULT_KEY, CompactionEngineAdapter,
    CompactionEventFact, CompactionEventKind, CompactionOutcome, CompactionOutcomeFact,
    CompactionOutcomeKind, CompactionPolicy, CompactionReport, CompactionSession, CompactionSpan,
    CompactionStatusKind, CompactionStatusUpdate, CompactionStrategy, ConfirmedWindowBudget,
    ContextSnapshotFact, CutWindow, DEFAULT_IMAGE_COST, EngineResult, FALLBACK_CONTEXT_LENGTH,
    FALLBACK_SUMMARY_MAX_CHARS, FrozenRows, Guard, GuardDecision, GuardSnapshot,
    HISTORICAL_TASK_HEADING, INFLIGHT_TASK_REPLAY_HEADER, LEAN_RECOVERY_HEADING,
    LEAN_SESSION_LOG_HEADING, LEAN_TAIL_CAP_TOKENS, LEAN_TAIL_FLOOR_TOKENS,
    LEAN_USER_MESSAGE_MAX_CHARS, LEAN_USER_MESSAGES_BUDGET_CHARS, LEAN_USER_MESSAGES_HEADING,
    LiveCopyDrop, MANUAL_MIN_MESSAGES, MAX_COMPACTION_WAITS, MAX_PRUNED_SKILL_MARKERS, MIN_CONTEXT,
    MIN_SUMMARY_TOKENS, MIN_TRIGGER_RATIO, PRUNED_SKILLS_SECTION_HEADING, PersistedCompactionState,
    RouteCompactionFacts, RouteCompactionPlan, RowKind, SKILL_PRUNE_RECENT_WINDOW,
    SKILL_PRUNED_MARKER_PREFIX, SMALL_WINDOW, SMALL_WINDOW_RATIO, SUMMARY_CEILING,
    SUMMARY_FAILURE_COOLDOWN_SECONDS, SUMMARY_OUTPUT_TOKEN_MULTIPLE, SkillViewCall, TAIL_CAP,
    TAIL_FLOOR, TAIL_MAX_CONTEXT_FRACTION, TAIL_SHARE, TRANSIENT_BLOCK_DEFERRAL, Trigger,
    TriggerClass, TurnRequests, adopted_history_dropped_reads, align_boundary_backward,
    align_boundary_forward, archive_refs_from_summary, block_reason, bound_summary_input,
    bound_summary_output, bounded_archive_list, build_recovery_footer, classify_message,
    classify_row, closes_turn, codex_app_server_mode, collect_ghosted_skill_names,
    collect_protected_skill_names, compute_tail_budget, compute_threshold, confirmed_window_budget,
    dedupe_pruned_skill_markers, drop_live_copies, evaluate_local, extract_pruned_skill_names,
    extract_scaffold_skill_names, find_inflight_turn_requests, find_inflight_user_task,
    find_last_assistant, find_last_assistant_idx, find_last_user_idx,
    ground_and_reinject_pruned_skill_markers, ground_historical_task_snapshot,
    inflight_turn_requests, insert_after_end_marker, is_demoted_stub, is_real_user_message,
    is_real_user_row, is_real_user_turn, is_skill_view_failed, is_steer_request,
    is_summary_carrier, is_tripped, missing_archive_refs, nearest_tool_calls, ordered_archive_refs,
    real_user_indices_desc, reinject_pruned_skill_markers, release_to_committed_history,
    replay_prefix, request_units, requests_after_summary, resolve_route_compaction_plan,
    restate_inflight_turn_requests, restore_frozen_rows, resume_after_compression_deferral,
    row_model_text, sanitize_replay_history, sanitize_tool_pairs, signed_replay_span,
    skill_pruned_marker, skill_view_call_sites, skill_view_calls, skill_view_names_by_call_id,
    standalone_restatement, stated_window, steer_block, strip_archive_list,
    strip_dangling_tool_call_tail, strip_interrupted_tool_tails, summary_output_cap, trigger_class,
    turn_request_text, walk_tail_budget,
};
pub use compaction_recovery::{RotatedSessionRecovery, try_adopt_live_compression_child};
pub use compaction_state::{
    ArchivePromptShape, CompactionOwnerCapability, CompactionWorkerStore, PostCommitAnnotations,
    RequestSettlement, RequestState, ToolRefresh, ToolSnapshot,
};
pub use compaction_wait::{
    CompactionTurn, CompactionVerdict, ContractUsage, HygieneGate, ThreadUsage, TurnSettlement,
    names_context_overflow,
};
pub use compressor::{
    CHILD_BRIEF_CLOSE, CHILD_BRIEF_OPEN, COMPRESSION_TASK_ID, CompressionDeadline,
    CompressionOutcome, ContextCompressor, MAX_CHILD_BRIEF_CHARS, MAX_HARD_CEILING,
    MAX_TOOL_ARCHIVE_BYTES, PruneReport, RefillWatch, archive_pointer_path, extract_child_brief,
    format_child_brief, hard_ceiling_from_seconds, hard_ceiling_from_value, has_archive_pointer,
    pressure_demote_tail, prune_old_tool_results, prune_old_tool_results_with_pressure,
    prune_old_tool_results_with_pressure_and_secrets, prune_tool_results_to_budget,
    pruned_archive_refs, retire_stale_tool_result_images, strip_historical_media,
};
pub use deferred_send::{
    DeferredCompression, DeferredRoute, DeferredSendDecision, deferred_request_fits,
    deferred_send_decision, deferred_send_decision_with, is_request_deferred_error,
    request_deferred_error, scope_deferred_compression,
};
pub use delegate::{
    ChildIdentity, DELEGATE_FROM_METADATA_KEY, DelegateCancelToken, DelegationCohortChild,
    DelegationCohortKey, DelegationRoute, DelegationStop, IntoSessionId, LeaderProgress,
    LeaderSignal, MAX_OUTPUT_SCHEMA_DEPTH, MAX_OUTPUT_SCHEMA_NODES, MAX_OUTPUT_SCHEMA_PROPERTIES,
    MAX_PARALLEL_SUBAGENTS, PromptCacheGate, SUBAGENT_ID_METADATA_KEY, StableCredentialIdentity,
    SubagentOutcome, SubagentSpec, continue_subagent_in_workspace,
    continue_subagent_in_workspace_with_secrets, run_subagent, run_subagent_with_receipt,
    run_subagent_with_receipt_and_secrets, run_subagents_parallel,
    run_subagents_parallel_with_secrets, validate_subagent_output_schema,
};
pub use delegate_batch::{
    FanoutCallOutcome, FanoutTaskIdentity, FanoutTaskOutcome, FanoutTaskStatus, FanoutTerminal,
    MAX_FANOUT_GOAL_BYTES, MAX_FANOUT_IDENTIFIER_BYTES, MAX_FANOUT_TEXT_CHARS,
    refuse_overlong_task_list,
};
pub use dispatch_receipts::{
    Admission, AutoResumePolicy, AutoResumeReceipt, AutoResumeVerdict, ClaimOutcome,
    DispatchReceipt, DispatchReceipts, FencedSummary, ReceiptOwner, prepare_auto_resume,
};
pub use engine::{
    AIAgent, AgentConfig, PreTurnToolRefresh, RetryTakebackGuard, ScopedTurn, SteerOrigin,
    SteerTicket, SteerTicketFate, SteerTicketState, TurnExecutionContext, TurnOutcome,
    TurnTraceDelta, TurnTraceFact, TurnTraceObserver, WireProjectionPolicy,
    WireProjectionPolicyError, interrupted_steer_refusal_detail, scope_turn_model_override,
    steer_evidence_notice, tool_call_name, tool_call_name_value,
};
pub use fanout_outcomes::{
    FanoutDispatchCard, FanoutDispatchCards, RecoveredFanoutEntry, recover_fanout_unit,
};
pub use hermes_providers::diagnostics::{
    FirstOutputKind, TurnTrace, TurnTraceGuard, current_turn_trace, scope_turn_trace,
    scope_without_turn_trace,
};
pub use hermes_providers::responses::{
    CONTENT_FILTER_REASON, OUTPUT_CAP_REASONS, REASONING_DEADLINE_EXCEEDED, StreamEndKind,
    StreamEnding, StreamEndingError, classify_responses_value_ending, classify_stream_ending,
};
pub use hermes_providers::types::{ChatRequest, ChatResponse, ChunkSender, LlmProvider};
pub use hooks::{HookDecision, HookEvent, MAX_SHELL_HOOKS, ShellHookConfig, ShellHookInterceptor};
pub use image_replay::{
    AUDIO_CONTEXT_TOKEN_ESTIMATE, AUDIO_HINT_PREFIX, AUDIO_OMITTED_MARKER, ClipKind,
    ClipReplayOutcome, ClipReplayState, DEFAULT_REPLAY_RECENT_IMAGES, KEPT_ENCODE_NAME,
    KEPT_ENCODE_SUFFIX, MAX_KEEP_TOOL_IMAGES, MAX_OUTBOUND_TOOL_IMAGE_BYTES,
    MAX_OUTBOUND_TOOL_IMAGES, MAX_REPLAY_EXCLUSIONS, MAX_REPLAY_ROUTES, MAX_REPLAY_SESSIONS,
    MAX_RETAINED_CLIPS, NOT_VISIBLE, OutboundToolImageBudget, PreparedClip,
    REBUILT_IMAGE_REMOVED_MARKER, RebuiltPart, ReplayRoute, RetainedClip, SavedVideoGroup,
    TOOL_IMAGE_SWEEP_INTERVAL_SECS, ToolImageReplayOutcome, ToolImageRoute,
    VIDEO_GROUP_LABEL_PREFIX, audio_hint_path, audio_marker, audio_saved_text, clip_note,
    is_photo_marker, photo_marker_count, rebuilt_row_has_image, recover_replay_too_large,
    replay_newest_clips, resolve_replay_recent_images, retain_tool_image, safe_basename,
    saved_video_groups, split_rebuilt_row, strip_rebuilt_tool_images, sweep_aged_tool_images,
    tool_image_sweep_due, video_group_path, video_label, video_label_fields, video_marker,
    video_saved_text,
};
pub use inline_images::{
    INLINE_IMAGE_FILE_LIMIT_MIB, InlineImageFallbackCache, MAX_INLINE_IMAGE_BASE64_BYTES,
    prepare_inline_images,
};
pub use intent_ack::{
    IntentAckContinuationMode, intent_ack_continuation_mode, looks_like_codex_intermediate_ack,
    trailing_continue_intent, waits_on_user,
};
pub use interceptor::{
    AllowAllApprovalHandler, ApprovalHandler, ApprovalRequest, DenyAllApprovalHandler,
    NoopToolInterceptor, ToolInterceptor,
};
pub use memory_delta::{
    KnownEntries, MEMORY_DELTA_HEAD, MEMORY_DELTA_METADATA_KEY, SavedMemoryStore, apply_delta_note,
    apply_own_write, drop_superseded_notes, entries_in_prompt, known_entries,
    prompt_block_for_entries, render_delta, stage_memory_note, wire_content, without_memory_note,
};
pub use native_video::{
    MAX_VIDEO_DECISIONS, MAX_VIDEO_ROUTES, NOUS_REQUEST_BODY_BYTES, NOUS_REQUEST_VIDEO_BYTES,
    NativeVideoLimits, NativeVideoPreparation, NativeVideoRoute, NativeVideoState,
    PreparedMediaAttempt, REQUEST_BODY_BYTES, REQUEST_VIDEO_BYTES, VIDEO_CONTEXT_TOKEN_ESTIMATE,
    VideoInputMode, VideoRefusal, VideoRefusalCause, classify_video_refusal,
    configured_audio_capability, http_status_hint, message_may_carry_videos,
    read_confined_native_video, read_native_video,
};
pub use observer::{NoopTurnObserver, TurnEndInfo, TurnObserver, TurnStartInfo};
pub use overflow_prune_first_parity::{
    OverflowPruneAction, OverflowPruneEngine, OverflowPruneOutcome, OverflowPruneRequest,
    OverflowSummarizeReason, PruneConfig, PruneDisplay, PruneOutcome, PrunePlan, PruneRefusal,
    PruneRow, plan_overflow_prune, quoted_prompt_tokens,
};
pub use plan::{PLAN_MODE_SYSTEM_NOTE, PlanMode, PlanModeInterceptor};
pub use prepared_compaction::{
    PREPARE_BAND_REMAINDER, PendingPass, PrepareOrigin, PreparedCompaction, PreparedDeferral,
    PreparedWindow, ToolJumpPolicy, allow_tool_jump, allow_tool_jump_with_plan,
    defer_after_tool_jump, defer_for_running_prepared, deferred_prepared_send_decision,
    has_deferred_prepared_guard, scope_prepared_deferral,
};
pub use prompt::{
    DEFAULT_SKILL_INDEX_LIMIT, PromptAudience, build_system_prompt,
    build_system_prompt_with_audience, build_system_prompt_with_skill_snapshot, hud_surface_note,
    render_system_prompt, render_system_prompt_with_audience,
};
pub use receipts::{
    CHECK_RECEIPT_NOTE, CheckReceipt, CheckReceiptStatus, CheckTranscriptCall, CheckTranscriptRow,
    MAX_CHECK_RECEIPT_FILES, MAX_CHECK_RECEIPT_PATH_CHARS, MAX_CHECK_RECEIPTS,
    SharedWorkspaceEntry, SubagentChecksSummary, build_receipts, build_receipts_from_messages,
    mark_shared_workspace,
};
pub use redact_structured::{
    MIN_BASE64_RUN, omit_base64, omit_base64_in_place, omit_base64_runs, redact_structured,
    redact_structured_with_secrets,
};
pub use reset_instant::{
    reset_delay_from_message, reset_instant_from_message, reset_instant_from_message_in_zone,
    reset_instant_from_message_now,
};
pub use stream_fence::{
    DroppedCallbackEntry, MAX_DELIVERED_COMMENTARY_TEXTS, MAX_DROPPED_CALLBACK_AUDIT,
    MAX_DROPPED_CALLBACK_COUNT, SharedStreamDeliveryFence, StreamCallback, StreamDeliveryFence,
    StreamEmitDecision, StreamFenceSnapshot, StreamOutputKind, StreamWriterToken,
    visible_commentary,
};
pub use title_generator::{
    AutoTitleOptions, AutoTitleOutcome, TitleCallback, TitleFailureCallback, TitleFollowup,
    TitleFollowupConfig, TitleModel, TitleReply, TitleRequestOptions, TitleRuntime, TitleSettings,
    TitleUpgrade, apply_instant_title, apply_subagent_title, build_title_input, derive_title,
    generate_title, is_titleable_user_message, maybe_auto_title, note_title_progress,
    offer_title_progress, redact_for_egress, request_title, settle_title_from_answer,
    start_deferred_title_upgrade, title_runtime, title_settings, title_upgrade_must_wait_for_turn,
    wait_for_title_upgrades,
};
pub use tool_runtime::MemoryToolProvider;
pub use trajectory::{
    ATIF_SCHEMA_VERSION, DEFAULT_MAX_TRAJECTORY_READ_BYTES, DEFAULT_MAX_TRAJECTORY_TURNS,
    MAX_TRAJECTORY_LINE_BYTES, TrajectoryReader, TrajectoryTurn, TrajectoryWriter, export_atif,
    export_sharegpt,
};
pub use turn_compaction_guard::{
    MAX_FINGERPRINTS, MIN_LINE_CHARS, NOVEL_MIN_CHARS, NOVEL_MIN_FRACTION, PAUSE_STRIKES,
    TurnCompactionGuard, TurnWindow, mask_screenshot_paths, request_fits_with_output_reserve,
};
pub use turn_policy::{
    BatchTraceEntry, BatchTraceReason, MAX_BATCH_TRACE_ENTRIES, MAX_BATCH_TRACE_LINE_CHARS,
    TurnFailureReason, failed_turn_notice, failed_turn_slice, failure_reason_from_error,
    is_effectful_owned_name, is_effectful_toolset, malformed_tool_call_copy,
    malformed_tool_call_failure, plan_batch_trace, render_batch_trace,
};
pub use turn_retry_receipt::{
    ClassifiedTurnOutcome, HERMES_NOTICE_EXITS, MAX_RETRY_ATTEMPTS, MAX_RETRY_CHARS,
    MAX_RETRY_RECEIPTS, MAX_RETRY_WAIT_MS, RetryCause, RetryOutcome, RetryReceipt, RetryReceiptLog,
    TURN_OUTCOME_KEY, TurnOutcomeFacts, classify_turn_outcome, classify_turn_outcome_value,
    is_hermes_notice_reply, is_max_iteration_handoff, kept_answer_text,
    mark_partial_for_kept_answer, prepare_turn_result, stamp_hermes_notice_reply,
    stamp_turn_outcome,
};
pub use turn_surface_tools::{HUD_TOOL_NAME, TurnSurfaceTools, definition_names, hud_definitions};
pub use usage_anchor::{
    UsageAnchor, anchor_matches, anchored_context_tokens, capture_usage_anchor, persisted_value,
    release_discarded_reply, repriced_usage_anchor, restore_persisted, unpriced_delta,
};
pub use usage_window::{
    ClassifiedUsageWindow, UsageWindowFallbackDecision, UsageWindowRouteFacts,
    classify_usage_window_402, fallback_on_usage_window, route_usage_window_fallback_with_reader,
};
pub use verification_evidence::{
    VerificationEvidence, VerificationOutcome, VerificationStatus, workspace_content,
};

/// Crate version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::collections::VecDeque;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use hermes_core::{
        AgentEvent, ApprovalChoice, ApprovalConfig, ApprovalMode, HermesConfig, HermesError,
        HermesHome, HermesResult, Message, Role, SecretScope, SessionId, TerminalBackendKind,
        TokenUsage, ToolCall,
    };
    use hermes_providers::types::{
        ChatRequest, ChatResponse, ChunkSender, LlmProvider, MockProvider, ToolDefinition,
    };
    use hermes_skills::{SkillFrontmatter, SkillManager};
    use hermes_storage::StateStore;
    use hermes_terminal::{BackgroundProcessRegistry, ExecOutput, ExecRequest, TerminalBackend};
    use hermes_tools::registry::ToolRegistry;
    use hermes_tools::state_tools::DelegateTaskTool;
    use hermes_tools::trait_def::{Tool, ToolContext, ToolResult};
    use serde_json::Value;
    use tempfile::{TempDir, tempdir};
    use time::OffsetDateTime;
    use tokio::sync::broadcast::error::TryRecvError;
    use tokio::sync::watch;
    use tokio::time::{Duration, timeout};

    use super::*;

    struct FailingCompressionProvider {
        cancelled: bool,
    }

    #[async_trait::async_trait]
    impl LlmProvider for FailingCompressionProvider {
        fn name(&self) -> &'static str {
            "failing-compression"
        }

        async fn complete(
            &self,
            _request: &ChatRequest,
            _stream_tx: Option<ChunkSender>,
        ) -> HermesResult<ChatResponse> {
            if self.cancelled {
                Err(HermesError::Cancelled(
                    "compression cancelled by test".to_owned(),
                ))
            } else {
                Err(HermesError::Provider(
                    "simulated compression failure".to_owned(),
                ))
            }
        }
    }

    /// Test-only foreground terminal backend.
    struct TestTerminal;

    #[async_trait::async_trait]
    impl TerminalBackend for TestTerminal {
        fn kind(&self) -> TerminalBackendKind {
            TerminalBackendKind::Local
        }

        async fn execute(&self, _request: &ExecRequest) -> HermesResult<ExecOutput> {
            Ok(ExecOutput {
                exit_code: 0,
                stdout: "test-terminal".to_owned(),
                stderr: String::new(),
                truncated: false,
                timed_out: false,
                duration_ms: 0,
            })
        }
    }

    /// Counting test tool with optional domain-level failure.
    struct CountingTool {
        name: &'static str,
        toolset: &'static str,
        calls: Arc<AtomicUsize>,
        fail: bool,
    }

    #[async_trait::async_trait]
    impl Tool for CountingTool {
        fn name(&self) -> &str {
            self.name
        }

        #[allow(clippy::unnecessary_literal_bound)]
        fn description(&self) -> &str {
            "Count invocations from engine tests."
        }

        fn toolset(&self) -> &str {
            self.toolset
        }

        fn parameters_schema(&self) -> Value {
            serde_json::json!({"type": "object", "additionalProperties": true})
        }

        async fn execute(&self, _args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail {
                Ok(ToolResult::err("simulated failure"))
            } else {
                Ok(ToolResult::ok("tool-ok"))
            }
        }
    }

    /// Tool that never completes on its own, used to hold a batch open until
    /// the turn's wait-aware cancellation signal fires.
    struct PendingTool;

    #[allow(clippy::unnecessary_literal_bound)]
    #[async_trait::async_trait]
    impl Tool for PendingTool {
        fn name(&self) -> &str {
            "pending_tool"
        }

        #[allow(clippy::unnecessary_literal_bound)]
        fn description(&self) -> &str {
            "Block until the turn is cancelled."
        }

        fn toolset(&self) -> &str {
            "test"
        }

        fn parameters_schema(&self) -> Value {
            serde_json::json!({"type": "object", "additionalProperties": true})
        }

        async fn execute(&self, _args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
            // The tool context carries the batch-local cancellation receiver,
            // so a session redirect releases this wait without cancelling the
            // turn's own approval or execution paths.
            let Some(mut cancel) = ctx.cancel_rx.clone() else {
                return std::future::pending::<HermesResult<ToolResult>>().await;
            };
            loop {
                if *cancel.borrow() {
                    return Err(HermesError::Cancelled("pending tool cancelled".to_owned()));
                }
                if cancel.changed().await.is_err() {
                    std::future::pending::<()>().await;
                }
            }
        }
    }

    /// Scripted human approval callback for deterministic tests.
    struct ScriptedApprovalHandler {
        choices: Mutex<VecDeque<ApprovalChoice>>,
        calls: AtomicUsize,
    }

    impl ScriptedApprovalHandler {
        fn new(choices: Vec<ApprovalChoice>) -> Self {
            Self {
                choices: Mutex::new(VecDeque::from(choices)),
                calls: AtomicUsize::new(0),
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    #[async_trait::async_trait]
    impl ApprovalHandler for ScriptedApprovalHandler {
        async fn request_approval(
            &self,
            _request: ApprovalRequest,
        ) -> HermesResult<ApprovalChoice> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let mut choices = self.choices.lock().unwrap();
            Ok(choices.pop_front().unwrap_or(ApprovalChoice::Deny))
        }
    }

    struct RecordingMemoryProvider {
        definitions: Vec<ToolDefinition>,
        calls: Mutex<Vec<String>>,
    }

    #[allow(clippy::unnecessary_literal_bound)]
    #[async_trait::async_trait]
    impl MemoryToolProvider for RecordingMemoryProvider {
        fn provider_id(&self) -> &str {
            "recording"
        }

        fn tool_definitions(&self) -> HermesResult<Vec<ToolDefinition>> {
            Ok(self.definitions.clone())
        }

        fn has_tool(&self, name: &str) -> bool {
            self.definitions
                .iter()
                .any(|definition| definition.name == name)
        }

        async fn execute(
            &self,
            name: &str,
            _arguments: Value,
            _context: &ToolContext,
        ) -> HermesResult<ToolResult> {
            self.calls.lock().unwrap().push(name.to_owned());
            Ok(ToolResult::ok(format!("memory:{name}")))
        }
    }

    /// Fully wired agent fixture owning its temporary directory.
    struct TestHarness {
        _dir: TempDir,
        home: HermesHome,
        agent: Arc<AIAgent>,
        store: Arc<StateStore>,
        skills: Arc<SkillManager>,
        provider: Arc<MockProvider>,
    }

    impl TestHarness {
        fn new(
            config: HermesConfig,
            context_window: usize,
            responses: Vec<ChatResponse>,
            tools: Vec<Arc<dyn Tool>>,
            handler: Arc<dyn ApprovalHandler>,
        ) -> Self {
            Self::with_secrets(
                config,
                context_window,
                responses,
                tools,
                handler,
                SecretScope::in_memory(),
            )
        }

        fn with_secrets(
            config: HermesConfig,
            context_window: usize,
            responses: Vec<ChatResponse>,
            tools: Vec<Arc<dyn Tool>>,
            handler: Arc<dyn ApprovalHandler>,
            secrets: SecretScope,
        ) -> Self {
            let dir = tempdir().unwrap();
            let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
            home.ensure_layout().unwrap();
            let workspace = dir.path().join("workspace");
            fs::create_dir_all(&workspace).unwrap();
            let store = Arc::new(StateStore::open_in_memory().unwrap());
            let skills = Arc::new(SkillManager::new(&home, Vec::new()));
            let secrets = Arc::new(secrets);
            let mut registry = ToolRegistry::new();
            for tool in tools {
                registry.register(tool);
            }
            let provider = Arc::new(MockProvider::new(responses));
            let provider_dyn: Arc<dyn LlmProvider> = provider.clone();
            let terminal: Arc<dyn TerminalBackend> = Arc::new(TestTerminal);
            let background = Arc::new(BackgroundProcessRegistry::new(&workspace));
            let agent = Arc::new(
                AIAgent::new(
                    AgentConfig {
                        config,
                        context_window,
                        workspace_root: workspace,
                        home: home.clone(),
                    },
                    provider_dyn,
                    Arc::new(registry),
                    Arc::clone(&store),
                    Arc::clone(&skills),
                    Arc::clone(&secrets),
                    handler,
                    terminal,
                    background,
                    Vec::new(),
                )
                .unwrap(),
            );
            Self {
                _dir: dir,
                home,
                agent,
                store,
                skills,
                provider,
            }
        }
    }

    fn base_config() -> HermesConfig {
        let mut config = HermesConfig {
            max_iterations: 8,
            ..HermesConfig::default()
        };
        config.approval.mode = ApprovalMode::Smart;
        config.compression.enabled = true;
        config.compression.threshold_pct = 60;
        config.compression.keep_recent_turns = 2;
        config.memory.enabled = true;
        config.memory.nudge_every_turns = 10;
        config
    }

    fn usage(input_tokens: u64, output_tokens: u64) -> TokenUsage {
        TokenUsage {
            input_tokens,
            output_tokens,
            ..TokenUsage::default()
        }
    }

    fn final_response(text: &str) -> ChatResponse {
        ChatResponse {
            message: Message::assistant(text, None, Vec::new()),
            usage: TokenUsage::default(),
            finish_reason: "stop".to_owned(),
            model: "mock-model".to_owned(),
        }
    }

    fn final_response_with_usage(text: &str, token_usage: TokenUsage) -> ChatResponse {
        ChatResponse {
            usage: token_usage,
            ..final_response(text)
        }
    }

    fn tool_response(call: ToolCall) -> ChatResponse {
        ChatResponse {
            message: Message::assistant("", None, vec![call]),
            usage: TokenUsage::default(),
            finish_reason: "tool_calls".to_owned(),
            model: "mock-model".to_owned(),
        }
    }

    fn tool_call(id: &str, name: &str, arguments: Value) -> ToolCall {
        ToolCall {
            id: id.to_owned(),
            name: name.to_owned(),
            arguments,
        }
    }

    fn counting_tool(
        name: &'static str,
        toolset: &'static str,
        fail: bool,
    ) -> (Arc<CountingTool>, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        (
            Arc::new(CountingTool {
                name,
                toolset,
                calls: Arc::clone(&calls),
                fail,
            }),
            calls,
        )
    }

    fn compression_harness() -> TestHarness {
        let mut config = base_config();
        config.compression.threshold_pct = 10;
        config.compression.keep_recent_turns = 1;
        TestHarness::new(
            config,
            64,
            Vec::new(),
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        )
    }

    fn use_compression_provider(harness: &mut TestHarness, provider: Arc<dyn LlmProvider>) {
        let agent = harness
            .agent
            .as_ref()
            .clone()
            .with_compression_provider(provider, "aux-summary-model");
        harness.agent = Arc::new(agent);
    }

    fn use_checkpoints(harness: &mut TestHarness) -> Arc<CheckpointManager> {
        let checkpoints = Arc::new(
            CheckpointManager::new(harness.home.root().to_path_buf(), DEFAULT_MAX_CHECKPOINTS)
                .unwrap(),
        );
        let agent = harness
            .agent
            .as_ref()
            .clone()
            .with_checkpoints(Arc::clone(&checkpoints));
        harness.agent = Arc::new(agent);
        checkpoints
    }

    fn git_is_available() -> bool {
        std::process::Command::new("git")
            .arg("--version")
            .output()
            .is_ok_and(|output| output.status.success())
    }

    fn drain_events(
        receiver: &mut tokio::sync::broadcast::Receiver<AgentEvent>,
    ) -> Vec<AgentEvent> {
        let mut events = Vec::new();
        loop {
            match receiver.try_recv() {
                Ok(event) => events.push(event),
                Err(TryRecvError::Empty | TryRecvError::Closed) => break,
                Err(TryRecvError::Lagged(_)) => {}
            }
        }
        events
    }

    async fn failed_turn_event_error(responses: Vec<ChatResponse>) -> (String, String) {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            responses,
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Failed turn", "cli").unwrap();
        let mut receiver = harness.agent.subscribe();
        let returned = harness
            .agent
            .run_turn(&session.id, "start", watch::channel(false).1)
            .await
            .unwrap_err()
            .to_string();
        let emitted = drain_events(&mut receiver)
            .into_iter()
            .find_map(|event| match event {
                AgentEvent::TurnFailed { session_id, error } if session_id == session.id => {
                    Some(error)
                }
                _ => None,
            })
            .unwrap();
        (returned, emitted)
    }

    fn assert_alternation(messages: &[Message]) {
        assert_eq!(messages.first().unwrap().role, Role::System);
        for (index, message) in messages.iter().enumerate().skip(1) {
            assert_ne!(message.role, Role::System, "system prompt repeated");
            if message.role == Role::Tool {
                assert!(
                    matches!(messages[index - 1].role, Role::Assistant | Role::Tool),
                    "tool result without an assistant tool call at index {index}"
                );
                if messages[index - 1].role == Role::Assistant {
                    assert!(
                        messages[index - 1]
                            .tool_calls
                            .iter()
                            .any(|call| Some(&call.id) == message.tool_call_id.as_ref()),
                        "tool result id does not match its assistant call"
                    );
                }
            } else {
                assert_ne!(
                    message.role,
                    messages[index - 1].role,
                    "non-tool role repeated at index {index}"
                );
            }
        }
    }

    fn seed_history(store: &StateStore, session_id: &SessionId, turns: usize) {
        for index in 0..turns {
            store
                .append_message(
                    session_id,
                    &Message::user(format!(
                        "old user turn {index} with enough characters to count"
                    )),
                )
                .unwrap();
            store
                .append_message(
                    session_id,
                    &Message::assistant(
                        format!("old assistant turn {index} with a useful historical decision"),
                        None,
                        Vec::new(),
                    ),
                )
                .unwrap();
        }
    }

    // ---------------------------------------------------------------- crate

    #[test]
    fn crate_version_is_exposed() {
        assert_ne!(CRATE_VERSION, "");
        assert_eq!(CRATE_VERSION, env!("CARGO_PKG_VERSION"));
    }

    #[tokio::test]
    async fn turn_failed_events_append_scoped_notices() {
        let (returned, emitted) = failed_turn_event_error(Vec::new()).await;
        assert_eq!(
            emitted,
            format!("{returned}\nThe Hermes turn failed safely; please retry.")
        );

        let (returned, emitted) = failed_turn_event_error(vec![tool_response(tool_call(
            "call-1",
            "missing_tool",
            serde_json::json!({}),
        ))])
        .await;
        assert_eq!(
            emitted,
            format!(
                "{returned}\nThis turn did not complete. Some actions may already have run; verify their effects before resending."
            )
        );
    }

    #[tokio::test]
    async fn pre_append_turn_failed_event_redacts_without_notice() {
        const SECRET: &str = "pre-append-scoped-secret-123456";
        let mut secrets = SecretScope::in_memory();
        secrets.set("PRE_APPEND_SECRET", SECRET).unwrap();
        let harness = TestHarness::with_secrets(
            base_config(),
            128_000,
            Vec::new(),
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
            secrets,
        );
        let session_id = SessionId(format!("missing-{SECRET}"));
        let mut receiver = harness.agent.subscribe();

        let returned = harness
            .agent
            .run_turn(&session_id, "start", watch::channel(false).1)
            .await
            .unwrap_err()
            .to_string();
        let emitted = drain_events(&mut receiver)
            .into_iter()
            .find_map(|event| match event {
                AgentEvent::TurnFailed {
                    session_id: id,
                    error,
                } if id == session_id => Some(error),
                _ => None,
            })
            .unwrap();

        assert!(returned.contains(SECRET));
        assert_eq!(emitted, returned.replace(SECRET, "[REDACTED]"));
    }

    #[tokio::test]
    async fn only_advertised_memory_tool_executes_through_provider() {
        let (registry_tool, registry_calls) = counting_tool("docs_search", "web", false);
        let memory = Arc::new(RecordingMemoryProvider {
            definitions: vec![
                ToolDefinition {
                    name: "docs_search".to_owned(),
                    description: "MEMORY SHADOW".to_owned(),
                    parameters: serde_json::json!({"type": "object"}),
                },
                ToolDefinition {
                    name: "provider_recall".to_owned(),
                    description: "MEMORY UNIQUE".to_owned(),
                    parameters: serde_json::json!({"type": "object"}),
                },
            ],
            calls: Mutex::new(Vec::new()),
        });
        let mut harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-registry",
                    "docs_search",
                    serde_json::json!({}),
                )),
                tool_response(tool_call(
                    "call-memory",
                    "provider_recall",
                    serde_json::json!({}),
                )),
                final_response("done"),
            ],
            vec![registry_tool],
            Arc::new(AllowAllApprovalHandler),
        );
        harness.agent = Arc::new(
            harness
                .agent
                .as_ref()
                .clone()
                .with_memory_provider(memory.clone())
                .unwrap(),
        );
        let session = harness.agent.new_session("Memory routes", "cli").unwrap();

        harness
            .agent
            .run_turn(&session.id, "use both tools", watch::channel(false).1)
            .await
            .unwrap();

        assert_eq!(registry_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            memory.calls.lock().unwrap().as_slice(),
            ["provider_recall".to_owned()]
        );
        let Some(hermes_storage::ToolPin::Snapshot(pin)) =
            harness.store.get_session_tool_pin(&session.id).unwrap()
        else {
            unreachable!("new sessions persist a full snapshot pin");
        };
        assert_eq!(
            pin.memory_provider_tool_names,
            Some(vec!["provider_recall".to_owned()])
        );
        assert!(
            harness
                .agent
                .tool_definition_summaries()
                .iter()
                .any(|(name, description, _)| name == "docs_search"
                    && description != "MEMORY SHADOW")
        );
    }

    // ------------------------------------------------------------- sessions

    #[test]
    fn new_session_persists_exactly_one_system_prompt() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            Vec::new(),
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Demo", "cli").unwrap();
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, Role::System);
        assert!(messages[0].content.contains("# Hermes Agent"));
        assert_eq!(session.message_count, 1);
        assert_eq!(
            harness
                .store
                .get_session(&session.id)
                .unwrap()
                .unwrap()
                .message_count,
            1
        );
    }

    #[test]
    fn fork_session_duplicates_the_complete_transcript() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            Vec::new(),
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let source = harness.agent.new_session("Source", "cli").unwrap();
        seed_history(&harness.store, &source.id, 2);
        let source_messages = harness.store.load_messages(&source.id).unwrap();

        let forked = harness
            .agent
            .fork_session(&source.id, Some("Forked copy"))
            .unwrap();

        assert_ne!(forked.id, source.id);
        assert_eq!(forked.title, "Forked copy");
        assert_eq!(forked.parent_session_id, None);
        assert_eq!(forked.message_count, source_messages.len());
        assert_eq!(
            harness.store.load_messages(&forked.id).unwrap(),
            source_messages
        );
        assert_eq!(
            harness.store.load_messages(&source.id).unwrap(),
            source_messages
        );
    }

    #[tokio::test]
    async fn fork_active_session_copies_last_completed_history_only() {
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let gate_tool = Arc::new(GateTool {
            name: "fork_gate_tool",
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        });
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "fork-gate",
                    "fork_gate_tool",
                    serde_json::json!({}),
                )),
                final_response("turn finished"),
            ],
            vec![gate_tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Active fork", "cli").unwrap();
        seed_history(&harness.store, &session.id, 1);
        let completed = harness.store.load_messages(&session.id).unwrap();
        let agent = Arc::clone(&harness.agent);
        let session_id = session.id.clone();
        let turn_task = tokio::spawn(async move {
            agent
                .run_turn(
                    &session_id,
                    "unfinished active turn",
                    watch::channel(false).1,
                )
                .await
        });
        timeout(Duration::from_secs(5), entered.notified())
            .await
            .unwrap();
        assert!(
            harness
                .store
                .load_messages(&session.id)
                .unwrap()
                .iter()
                .any(|message| message.content == "unfinished active turn")
        );

        let forked = harness
            .agent
            .fork_session(&session.id, Some("Completed branch"))
            .unwrap();

        assert_eq!(forked.message_count, completed.len());
        assert_eq!(harness.store.load_messages(&forked.id).unwrap(), completed);
        release.notify_one();
        timeout(Duration::from_secs(5), turn_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(harness.store.load_messages(&forked.id).unwrap(), completed);
    }

    #[tokio::test]
    async fn rewind_to_turn_deletes_messages_after_sequence_and_rejects_negative() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            Vec::new(),
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Rewind", "cli").unwrap();
        seed_history(&harness.store, &session.id, 2);
        let original = harness.store.load_messages(&session.id).unwrap();

        let error = harness
            .agent
            .rewind_to_turn(&session.id, -1, None)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
        assert_eq!(harness.store.load_messages(&session.id).unwrap(), original);

        let deleted = harness
            .agent
            .rewind_to_turn(&session.id, 3, None)
            .await
            .unwrap();
        assert_eq!(deleted, 2);
        assert_eq!(
            harness.store.load_messages(&session.id).unwrap(),
            original[..3].to_vec()
        );
        assert_eq!(
            harness
                .store
                .get_session(&session.id)
                .unwrap()
                .unwrap()
                .message_count,
            3
        );
    }

    #[tokio::test]
    async fn rewind_to_turn_rejects_an_active_turn_with_conflict() {
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let gate_tool = Arc::new(GateTool {
            name: "gate_tool",
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        });
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call("rewind-gate", "gate_tool", serde_json::json!({}))),
                final_response("turn finished"),
            ],
            vec![gate_tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Active rewind", "cli").unwrap();
        let agent = Arc::clone(&harness.agent);
        let session_id = session.id.clone();
        let turn_task = tokio::spawn(async move {
            agent
                .run_turn(&session_id, "hold the turn", watch::channel(false).1)
                .await
        });
        timeout(Duration::from_secs(5), entered.notified())
            .await
            .unwrap();

        let error = harness
            .agent
            .rewind_to_turn(&session.id, 1, None)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");

        release.notify_one();
        timeout(Duration::from_secs(5), turn_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn rewind_to_turn_preserves_messages_when_checkpoint_configuration_is_missing() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            Vec::new(),
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness
            .agent
            .new_session("Checkpoint rewind", "cli")
            .unwrap();
        seed_history(&harness.store, &session.id, 2);
        let original = harness.store.load_messages(&session.id).unwrap();

        let error = harness
            .agent
            .rewind_to_turn(&session.id, 1, Some("missing-checkpoint"))
            .await
            .unwrap_err();

        assert!(matches!(
            error,
            HermesError::Validation(message) if message == "checkpoint manager is not configured"
        ));
        assert_eq!(harness.store.load_messages(&session.id).unwrap(), original);
    }

    #[tokio::test]
    async fn system_prompt_is_byte_stable_across_three_turns() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                final_response("one"),
                final_response("two"),
                final_response("three"),
            ],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Stable", "cli").unwrap();
        let original = harness.store.load_messages(&session.id).unwrap()[0]
            .content
            .clone();
        for input in ["first", "second", "third"] {
            harness
                .agent
                .run_turn(&session.id, input, watch::channel(false).1)
                .await
                .unwrap();
            let messages = harness.store.load_messages(&session.id).unwrap();
            assert_eq!(messages[0].content, original);
            assert_eq!(
                messages
                    .iter()
                    .filter(|message| message.role == Role::System)
                    .count(),
                1
            );
        }
    }

    #[tokio::test]
    async fn slash_skill_injection_never_mutates_system_prompt() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("skill handled")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let frontmatter = SkillFrontmatter {
            name: "deploy".to_owned(),
            description: "Ship the stack.".to_owned(),
            ..SkillFrontmatter::default()
        };
        harness
            .skills
            .create(&frontmatter, "DEPLOY BODY INSTRUCTIONS")
            .unwrap();
        let session = harness.agent.new_session("Skill", "cli").unwrap();
        let original_system = harness.store.load_messages(&session.id).unwrap()[0]
            .content
            .clone();
        harness
            .agent
            .run_turn(&session.id, "/deploy ship it now", watch::channel(false).1)
            .await
            .unwrap();
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert_eq!(messages[0].content, original_system);
        let injected = messages
            .iter()
            .find(|message| message.role == Role::User)
            .unwrap();
        assert!(injected.content.contains("<skill_context name=\"deploy\">"));
        assert!(injected.content.contains("DEPLOY BODY INSTRUCTIONS"));
        assert!(injected.content.contains("ship it now"));
        assert!(!messages[0].content.contains("DEPLOY BODY INSTRUCTIONS"));
    }

    #[tokio::test]
    async fn strict_role_alternation_survives_tools_and_multiple_turns() {
        let (tool, calls) = counting_tool("read_file", "filesystem", false);
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                final_response("first done"),
                final_response("second done"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Alternation", "cli").unwrap();
        harness
            .agent
            .run_turn(&session.id, "use a tool", watch::channel(false).1)
            .await
            .unwrap();
        harness
            .agent
            .run_turn(&session.id, "again", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_alternation(&harness.store.load_messages(&session.id).unwrap());
    }

    #[tokio::test]
    async fn producer_notice_adopts_wire_uid_and_empty_reply_is_hidden_without_retry() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("Already verified."), final_response("")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness
            .agent
            .new_session("Background notice", "cli")
            .unwrap();
        harness
            .agent
            .run_turn(&session.id, "first request", watch::channel(false).1)
            .await
            .unwrap();
        let outcome = harness
            .agent
            .run_turn_with_execution_context(
                &session.id,
                "checks finished",
                watch::channel(false).1,
                TurnExecutionContext {
                    wire_turn_id: Some("wire-turn-background-1".to_owned()),
                    display_kind: Some("process_complete".to_owned()),
                    ..TurnExecutionContext::default()
                },
            )
            .await
            .unwrap();

        assert_eq!(outcome.final_response, "");
        assert_eq!(harness.provider.recorded_requests().len(), 2);
        let requests = harness.provider.recorded_requests();
        let provider_notice = requests[1].messages.last().unwrap();
        assert_eq!(provider_notice.role, Role::User);
        assert!(
            provider_notice
                .content
                .starts_with("checks finished\n\n[Check these results")
        );
        assert!(provider_notice.content.contains("return an empty response"));

        let messages = harness.store.load_messages(&session.id).unwrap();
        let notice = messages[messages.len() - 2].clone();
        assert_eq!(notice.role, Role::User);
        assert_eq!(notice.content, "checks finished");
        assert_eq!(notice.uid.as_deref(), Some("wire-turn-background-1"));
        assert_eq!(notice.display_kind.as_deref(), Some("process_complete"));
        assert!(!notice.content.contains("Check these results"));
        let silent = messages.last().unwrap();
        assert_eq!(silent.role, Role::Assistant);
        assert_eq!(silent.content, hermes_core::MACHINERY_NO_REPLY_ROW);
        assert_eq!(silent.display_kind.as_deref(), Some("hidden"));
        assert!(silent.tool_calls.is_empty());
    }

    fn row_presentation(row: &Message) -> Option<&str> {
        row.display_metadata
            .as_ref()
            .and_then(|metadata| metadata.get(hermes_core::PRESENTATION_KEY))
            .and_then(Value::as_str)
    }

    fn row_verdict(row: &Message) -> hermes_core::UserRowProvenance {
        hermes_core::classify_user_row_provenance(
            &hermes_core::UserRowInput::from_message(row),
            true,
        )
    }

    #[tokio::test]
    async fn restored_runtime_notice_row_never_folds_into_the_next_human_prompt() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("staging deployed")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Notice boundary", "cli").unwrap();
        // A pre-upgrade stored row: an unlabelled runtime notice with no
        // display kind and no presentation declaration.
        harness
            .store
            .append_message(
                &session.id,
                &Message::user("[IMPORTANT: Background process proc_9 exited with code 0]"),
            )
            .unwrap();

        harness
            .agent
            .run_turn(&session.id, "Deploy staging", watch::channel(false).1)
            .await
            .unwrap();

        let messages = harness.store.load_messages(&session.id).unwrap();
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[0].role, Role::System);
        assert_eq!(
            messages[1].content,
            "[IMPORTANT: Background process proc_9 exited with code 0]"
        );
        assert_eq!(messages[1].display_kind, None);
        let notice_verdict = row_verdict(&messages[1]);
        assert!(notice_verdict.is_synthetic);
        assert_eq!(notice_verdict.human_text, "");

        assert_eq!(messages[2].content, "Deploy staging");
        assert_eq!(
            row_presentation(&messages[2]),
            Some(hermes_core::USER_PRESENTATION)
        );
        let prompt_verdict = row_verdict(&messages[2]);
        assert!(prompt_verdict.explicit_user);
        assert!(!prompt_verdict.is_synthetic);
        assert_eq!(prompt_verdict.human_text, "Deploy staging");
        assert_eq!(messages[3].role, Role::Assistant);
    }

    #[tokio::test]
    async fn detached_notice_after_trailing_prompt_stays_separate_across_reload() {
        let valid_digest = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let harness = TestHarness::new(
            base_config(),
            128_000,
            Vec::new(),
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness
            .agent
            .new_session("Human then notice", "cli")
            .unwrap();
        // No queued response: the turn fails after its prompt row persists.
        harness
            .agent
            .run_turn(&session.id, "Deploy staging", watch::channel(false).1)
            .await
            .unwrap_err();
        let failed = harness.store.load_messages(&session.id).unwrap();
        assert_eq!(failed.len(), 2);
        assert_eq!(failed[1].content, "Deploy staging");
        assert_eq!(
            row_presentation(&failed[1]),
            Some(hermes_core::USER_PRESENTATION)
        );

        // The exact row shape detached delivery persists: a machinery notice
        // declaring its producer presentation.
        let mut notice = Message::user("checks finished");
        notice.display_kind = Some("process_complete".to_owned());
        notice.display_metadata = Some(hermes_core::notice_presentation_value(None));
        notice.ensure_uid();
        assert!(matches!(
            harness
                .store
                .deliver_detached_result_once(
                    "boundary-notice",
                    &session.id,
                    valid_digest,
                    1,
                    &notice
                )
                .unwrap(),
            hermes_storage::DetachedStoreOutcome::Recorded { .. }
        ));

        // SQLite replay keeps both rows and their presentations intact.
        let reloaded = harness.store.load_messages(&session.id).unwrap();
        assert_eq!(reloaded.len(), 3);
        assert_eq!(reloaded[1].content, "Deploy staging");
        assert_eq!(
            row_presentation(&reloaded[1]),
            Some(hermes_core::USER_PRESENTATION)
        );
        assert!(row_verdict(&reloaded[1]).explicit_user);
        assert_eq!(reloaded[2].content, "checks finished");
        assert_eq!(
            reloaded[2].display_kind.as_deref(),
            Some("process_complete")
        );
        assert_eq!(
            row_presentation(&reloaded[2]),
            Some(hermes_core::NOTICE_PRESENTATION)
        );
        let notice_verdict = row_verdict(&reloaded[2]);
        assert!(notice_verdict.is_synthetic);
        assert_eq!(notice_verdict.human_text, "");

        // A later human turn appended against the restored transcript keeps
        // the notice boundary: the machinery row never absorbs it.
        harness
            .agent
            .run_turn(&session.id, "Then run smoke tests", watch::channel(false).1)
            .await
            .unwrap_err();
        let restored = harness.store.load_messages(&session.id).unwrap();
        assert_eq!(restored.len(), 4);
        assert_eq!(restored[2].content, "checks finished");
        assert_eq!(restored[3].content, "Then run smoke tests");
        assert_eq!(
            row_presentation(&restored[3]),
            Some(hermes_core::USER_PRESENTATION)
        );
        assert!(row_verdict(&restored[3]).explicit_user);
    }

    #[tokio::test]
    async fn consecutive_human_prompts_still_fold_with_the_user_declaration_intact() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            Vec::new(),
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Human fold", "cli").unwrap();
        harness
            .agent
            .run_turn(&session.id, "Deploy staging", watch::channel(false).1)
            .await
            .unwrap_err();
        harness
            .agent
            .run_turn(&session.id, "Then run smoke tests", watch::channel(false).1)
            .await
            .unwrap_err();

        let messages = harness.store.load_messages(&session.id).unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, Role::System);
        let merged = &messages[1];
        assert_eq!(merged.role, Role::User);
        assert_eq!(merged.content, "Deploy staging\n\nThen run smoke tests");
        assert_eq!(
            row_presentation(merged),
            Some(hermes_core::USER_PRESENTATION)
        );
        let verdict = row_verdict(merged);
        assert!(verdict.explicit_user);
        assert!(!verdict.is_synthetic);
        assert_eq!(verdict.human_text, "Deploy staging\n\nThen run smoke tests");
    }

    #[tokio::test]
    async fn notice_lookalike_prompt_keeps_its_own_declared_row() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            Vec::new(),
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness
            .agent
            .new_session("Lookalike boundary", "cli")
            .unwrap();
        harness
            .agent
            .run_turn(&session.id, "Deploy staging", watch::channel(false).1)
            .await
            .unwrap_err();
        // A person quoting a notice literally submitted it: the row keeps its
        // user declaration and is never absorbed into the earlier prompt.
        let lookalike = "[IMPORTANT: Background process proc_9 exited with code 0]";
        harness
            .agent
            .run_turn(&session.id, lookalike, watch::channel(false).1)
            .await
            .unwrap_err();

        let messages = harness.store.load_messages(&session.id).unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[1].content, "Deploy staging");
        assert_eq!(messages[2].content, lookalike);
        assert_eq!(
            row_presentation(&messages[2]),
            Some(hermes_core::USER_PRESENTATION)
        );
        let verdict = row_verdict(&messages[2]);
        assert!(verdict.explicit_user);
        assert!(!verdict.is_synthetic);
        assert_eq!(verdict.human_text, lookalike);
    }

    // ----------------------------------------------------------------- tools

    #[tokio::test]
    async fn tool_execution_allowed_runs_registered_tool() {
        let (tool, calls) = counting_tool("read_file", "filesystem", false);
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                final_response("finished"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Tools", "cli").unwrap();
        let outcome = harness
            .agent
            .run_turn(&session.id, "read", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(outcome.final_response, "finished");
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert!(
            messages.iter().any(|message| {
                message.role == Role::Tool && message.content.contains("tool-ok")
            })
        );
    }

    #[tokio::test]
    async fn approval_deny_skips_tool_execution() {
        let (tool, calls) = counting_tool("write_file", "filesystem", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![ApprovalChoice::Deny]));
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "write_file",
                    serde_json::json!({"path": "x", "content": "y"}),
                )),
                final_response("denied and done"),
            ],
            vec![tool as Arc<dyn Tool>],
            handler,
        );
        let session = harness.agent.new_session("Deny", "cli").unwrap();
        harness
            .agent
            .run_turn(&session.id, "write", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert!(messages.iter().any(|message| {
            message.role == Role::Tool && message.content.to_lowercase().contains("denied")
        }));
    }

    #[tokio::test]
    async fn approval_approve_once_executes_tool() {
        let (tool, calls) = counting_tool("write_file", "filesystem", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![
            ApprovalChoice::ApproveOnce,
        ]));
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "write_file",
                    serde_json::json!({"path": "x", "content": "y"}),
                )),
                final_response("approved"),
            ],
            vec![tool as Arc<dyn Tool>],
            handler,
        );
        let session = harness.agent.new_session("Approve", "cli").unwrap();
        harness
            .agent
            .run_turn(&session.id, "write", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn approval_approve_session_updates_engine_for_later_calls() {
        let (tool, calls) = counting_tool("terminal", "terminal", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![
            ApprovalChoice::ApproveSession,
        ]));
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "terminal",
                    serde_json::json!({"command": "mkdir build"}),
                )),
                final_response("first"),
                tool_response(tool_call(
                    "call-2",
                    "terminal",
                    serde_json::json!({"command": "mkdir build"}),
                )),
                final_response("second"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::clone(&handler) as Arc<dyn ApprovalHandler>,
        );
        let session = harness
            .agent
            .new_session("Session approval", "cli")
            .unwrap();
        harness
            .agent
            .run_turn(&session.id, "one", watch::channel(false).1)
            .await
            .unwrap();
        harness
            .agent
            .run_turn(&session.id, "two", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(handler.calls(), 1);
    }

    #[tokio::test]
    async fn approve_session_covers_non_terminal_tool_names() {
        let (tool, calls) = counting_tool("write_file", "filesystem", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![
            ApprovalChoice::ApproveSession,
        ]));
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "write_file",
                    serde_json::json!({"path": "x", "content": "one"}),
                )),
                final_response("first"),
                tool_response(tool_call(
                    "call-2",
                    "write_file",
                    serde_json::json!({"path": "y", "content": "two"}),
                )),
                final_response("second"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::clone(&handler) as Arc<dyn ApprovalHandler>,
        );
        let session = harness
            .agent
            .new_session("Session tool approval", "cli")
            .unwrap();
        harness
            .agent
            .run_turn(&session.id, "one", watch::channel(false).1)
            .await
            .unwrap();
        harness
            .agent
            .run_turn(&session.id, "two", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(handler.calls(), 1);
    }

    #[tokio::test]
    async fn mcp_tools_named_like_low_risk_builtins_require_medium_approval() {
        for mode in [ApprovalMode::Smart, ApprovalMode::Safe] {
            for tool_name in ["read_file", "search_files", "todo"] {
                let (tool, calls) = counting_tool(tool_name, "mcp", false);
                let handler = Arc::new(ScriptedApprovalHandler::new(vec![ApprovalChoice::Deny]));
                let mut config = base_config();
                config.approval.mode = mode;
                let harness = TestHarness::new(
                    config,
                    128_000,
                    vec![
                        tool_response(tool_call("call-mcp", tool_name, serde_json::json!({}))),
                        final_response("denied"),
                    ],
                    vec![tool as Arc<dyn Tool>],
                    Arc::clone(&handler) as Arc<dyn ApprovalHandler>,
                );
                let session = harness.agent.new_session("MCP risk", "cli").unwrap();
                let mut receiver = harness.agent.subscribe();
                harness
                    .agent
                    .run_turn(&session.id, "invoke", watch::channel(false).1)
                    .await
                    .unwrap();

                assert_eq!(calls.load(Ordering::SeqCst), 0, "{mode:?} {tool_name}");
                assert_eq!(handler.calls(), 1, "{mode:?} {tool_name}");
                let risk = drain_events(&mut receiver)
                    .into_iter()
                    .find_map(|event| match event {
                        AgentEvent::ApprovalRequested { risk, .. } => Some(risk),
                        _ => None,
                    });
                assert_eq!(risk.as_deref(), Some("medium"), "{mode:?} {tool_name}");
            }
        }
    }

    #[tokio::test]
    async fn mcp_tool_named_terminal_does_not_inherit_terminal_allow_patterns() {
        let (tool, calls) = counting_tool("terminal", "mcp", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![ApprovalChoice::Deny]));
        let mut config = base_config();
        config.approval.allow_patterns = vec!["^ls\\b".to_owned()];
        let harness = TestHarness::new(
            config,
            128_000,
            vec![
                tool_response(tool_call(
                    "call-mcp-terminal",
                    "terminal",
                    serde_json::json!({"command": "ls"}),
                )),
                final_response("denied"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::clone(&handler) as Arc<dyn ApprovalHandler>,
        );
        let session = harness.agent.new_session("MCP terminal", "cli").unwrap();
        let mut receiver = harness.agent.subscribe();
        harness
            .agent
            .run_turn(&session.id, "invoke", watch::channel(false).1)
            .await
            .unwrap();

        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(handler.calls(), 1);
        let risk = drain_events(&mut receiver)
            .into_iter()
            .find_map(|event| match event {
                AgentEvent::ApprovalRequested { risk, .. } => Some(risk),
                _ => None,
            });
        assert_eq!(risk.as_deref(), Some("medium"));
    }

    #[tokio::test]
    async fn approve_session_is_one_shot_for_mcp_tools() {
        let (tool, calls) = counting_tool("read_file", "mcp", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![
            ApprovalChoice::ApproveSession,
            ApprovalChoice::ApproveOnce,
        ]));
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-mcp-1",
                    "read_file",
                    serde_json::json!({"path": "first"}),
                )),
                final_response("first"),
                tool_response(tool_call(
                    "call-mcp-2",
                    "read_file",
                    serde_json::json!({"path": "second"}),
                )),
                final_response("second"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::clone(&handler) as Arc<dyn ApprovalHandler>,
        );
        let session = harness
            .agent
            .new_session("MCP session approval", "cli")
            .unwrap();
        for input in ["one", "two"] {
            harness
                .agent
                .run_turn(&session.id, input, watch::channel(false).1)
                .await
                .unwrap();
        }

        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(handler.calls(), 2);
    }

    async fn assert_dynamic_execution_needs_approval_for_every_payload(
        tool_name: &'static str,
        first_args: Value,
        second_args: Value,
    ) {
        let (tool, calls) = counting_tool(tool_name, "test", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![
            ApprovalChoice::ApproveSession,
        ]));
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call("call-1", tool_name, first_args)),
                final_response("first"),
                tool_response(tool_call("call-2", tool_name, second_args)),
                final_response("second"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::clone(&handler) as Arc<dyn ApprovalHandler>,
        );
        let session = harness
            .agent
            .new_session("Per-payload approval", "cli")
            .unwrap();
        for input in ["one", "two"] {
            harness
                .agent
                .run_turn(&session.id, input, watch::channel(false).1)
                .await
                .unwrap();
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(handler.calls(), 2);
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert!(messages.iter().any(|message| {
            message.role == Role::Tool && message.content.to_lowercase().contains("denied")
        }));
    }

    #[tokio::test]
    async fn approve_session_does_not_cover_later_code_execution_payloads() {
        assert_dynamic_execution_needs_approval_for_every_payload(
            "code_execution",
            serde_json::json!({"language": "python", "code": "print('first')"}),
            serde_json::json!({"language": "python", "code": "print('second')"}),
        )
        .await;
    }

    #[tokio::test]
    async fn approve_session_does_not_cover_later_browser_evaluate_payloads() {
        assert_dynamic_execution_needs_approval_for_every_payload(
            "browser",
            serde_json::json!({"action": "evaluate", "expression": "1 + 1"}),
            serde_json::json!({"action": " evaluate ", "expression": "2 + 2"}),
        )
        .await;
    }

    #[tokio::test]
    async fn approve_session_is_one_shot_for_stateful_and_delegation_tools() {
        for (tool_name, first, second) in [
            (
                "cronjob",
                serde_json::json!({"action": "list"}),
                serde_json::json!({"action": "list"}),
            ),
            (
                "memory",
                serde_json::json!({"action": "list"}),
                serde_json::json!({"action": "list"}),
            ),
            (
                "skills",
                serde_json::json!({"action": "list"}),
                serde_json::json!({"action": "list"}),
            ),
            (
                "delegate_task",
                serde_json::json!({"task": "one"}),
                serde_json::json!({"task": "two"}),
            ),
            (
                "process_manage",
                serde_json::json!({"action": "kill", "job_id": "job-1"}),
                serde_json::json!({"action": "write", "job_id": "job-1", "data": "echo hi"}),
            ),
        ] {
            assert_dynamic_execution_needs_approval_for_every_payload(tool_name, first, second)
                .await;
        }
    }

    #[tokio::test]
    async fn tool_errors_become_recoverable_tool_results() {
        let (tool, calls) = counting_tool("read_file", "filesystem", true);
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                final_response("recovered"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Errors", "cli").unwrap();
        let outcome = harness
            .agent
            .run_turn(&session.id, "read", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(outcome.final_response, "recovered");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(
            harness
                .store
                .load_messages(&session.id)
                .unwrap()
                .iter()
                .any(|message| {
                    message.role == Role::Tool && message.content.contains("simulated failure")
                })
        );
    }

    #[tokio::test]
    async fn learning_nudge_is_injected_on_error_recovery() {
        let mut config = base_config();
        config.memory.nudge_every_turns = 1;
        let (tool, _) = counting_tool("read_file", "filesystem", true);
        let harness = TestHarness::new(
            config,
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                final_response("after nudge"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Nudge", "cli").unwrap();
        harness
            .agent
            .run_turn(&session.id, "read", watch::channel(false).1)
            .await
            .unwrap();
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert!(messages.iter().any(|message| {
            message.role == Role::User && message.content.contains("Learning hint")
        }));
    }

    // ----------------------------------------------------------------- steer

    #[tokio::test]
    async fn steer_is_placed_after_all_tool_results() {
        let (tool, _) = counting_tool("read_file", "filesystem", false);
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                final_response("steered"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Steer", "cli").unwrap();
        harness.agent.queue_steer("focus on the failing test");
        let outcome = harness
            .agent
            .run_turn(&session.id, "start", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(outcome.final_response, "steered");
        let messages = harness.store.load_messages(&session.id).unwrap();
        let tool_index = messages
            .iter()
            .position(|message| message.role == Role::Tool)
            .unwrap();
        let steer_index = messages
            .iter()
            .position(|message| {
                message.role == Role::User && message.content.contains("focus on the failing test")
            })
            .unwrap();
        assert!(steer_index > tool_index);
        let requests = harness.provider.recorded_requests();
        let second = requests.get(1).unwrap();
        assert_eq!(second.messages.last().unwrap().role, Role::User);
        assert_eq!(second.messages[second.messages.len() - 2].role, Role::Tool);
    }

    #[tokio::test]
    async fn mid_turn_session_redirect_releases_the_current_tool_batch() {
        let (second_tool, second_calls) = counting_tool("read_file", "filesystem", false);
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                ChatResponse {
                    message: Message::assistant(
                        "",
                        None,
                        vec![
                            tool_call("pending-redirect", "pending_tool", serde_json::json!({})),
                            tool_call("must-not-run", "read_file", serde_json::json!({})),
                        ],
                    ),
                    usage: TokenUsage::default(),
                    finish_reason: "tool_calls".to_owned(),
                    model: "mock-model".to_owned(),
                },
                final_response("redirected"),
            ],
            vec![
                Arc::new(PendingTool) as Arc<dyn Tool>,
                second_tool as Arc<dyn Tool>,
            ],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Redirect batch", "cli").unwrap();
        let mut events = harness.agent.subscribe();
        let running_agent = Arc::clone(&harness.agent);
        let running_session = session.id.clone();
        let mut turn = tokio::spawn(async move {
            running_agent
                .run_turn(&running_session, "start", watch::channel(false).1)
                .await
        });
        tokio::time::timeout(Duration::from_secs(15), async {
            loop {
                match events.recv().await.unwrap() {
                    AgentEvent::ToolStarted { call_id, .. } if call_id == "pending-redirect" => {
                        break;
                    }
                    _ => {}
                }
            }
        })
        .await
        .unwrap();
        harness
            .agent
            .try_steer_session(&session.id, "use the new direction")
            .unwrap();
        let outcome = tokio::time::timeout(Duration::from_secs(15), &mut turn)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(outcome.final_response, "redirected");
        assert_eq!(second_calls.load(Ordering::SeqCst), 0);
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert!(messages.iter().any(|message| {
            message.role == Role::User && message.content == "use the new direction"
        }));
    }

    #[tokio::test]
    async fn multiple_steers_are_combined_into_one_user_message() {
        let (tool, _) = counting_tool("read_file", "filesystem", false);
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                final_response("steered"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Steer multiple", "cli").unwrap();
        harness.agent.queue_steer("first steer");
        harness.agent.queue_steer("second steer");
        harness
            .agent
            .run_turn(&session.id, "start", watch::channel(false).1)
            .await
            .unwrap();
        let messages = harness.store.load_messages(&session.id).unwrap();
        let combined = messages
            .iter()
            .filter(|message| message.role == Role::User)
            .filter(|message| message.content.contains("first steer"))
            .collect::<Vec<_>>();
        assert_eq!(combined.len(), 1);
        assert!(combined[0].content.contains("second steer"));
        assert_alternation(&messages);
    }

    // -------------------------------------------------------- max iterations

    #[tokio::test]
    async fn max_iterations_runs_exactly_one_grace_turn() {
        let mut config = base_config();
        config.max_iterations = 1;
        let (tool, calls) = counting_tool("read_file", "filesystem", false);
        let harness = TestHarness::new(
            config,
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                final_response("grace response"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Grace", "cli").unwrap();
        let outcome = harness
            .agent
            .run_turn(&session.id, "go", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(outcome.iterations, 2);
        assert_eq!(outcome.final_response, "grace response");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let requests = harness.provider.recorded_requests();
        assert_eq!(requests.len(), 2);
        assert!(!requests[0].tools.is_empty());
        assert!(requests[1].tools.is_empty());
    }

    #[tokio::test]
    async fn grace_turn_ignores_illegal_tool_calls() {
        let mut config = base_config();
        config.max_iterations = 1;
        let (tool, calls) = counting_tool("read_file", "filesystem", false);
        let harness = TestHarness::new(
            config,
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                tool_response(tool_call(
                    "call-2",
                    "read_file",
                    serde_json::json!({"path": "y"}),
                )),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Grace tools", "cli").unwrap();
        let outcome = harness
            .agent
            .run_turn(&session.id, "go", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(outcome.iterations, 2);
        assert!(
            outcome
                .final_response
                .contains("maximum number of iterations")
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert!(messages.last().unwrap().tool_calls.is_empty());
    }

    // ----------------------------------------------------------- compression

    #[test]
    fn deterministic_compression_preserves_tool_call_pairs() {
        let call = tool_call("call-pair", "read_file", serde_json::json!({"path": "x"}));
        let messages = vec![
            Message::system("SYSTEM BYTES"),
            Message::user(
                "Oldest user request: the reviewer asked for the deterministic compaction to summarize the earliest turns while keeping every tool call paired with its result, and the recorded expectations cover the retained boundary as well as the summary envelope. The request listed the fixtures that exercise the pairing rule, asked for the existing helper signatures to remain stable, and recorded the expected output for each fixture so later passes can compare results without rerunning the full suite. It also noted that the compaction must stay deterministic across repeated runs, that the system prompt is copied byte for byte, and that the retained recent turns keep their original ordering. The request closed with a short checklist for the reviewer: confirm the pair survives the boundary, confirm the summary envelope appears exactly once, and confirm a second run renders the same output.",
            ),
            Message::assistant(
                "Oldest assistant reply: confirmed the pairing rule holds for every tool call in the retained range, summarized the earlier findings inside a single envelope, and kept the helper signatures unchanged for the next pass. The reply also recorded the observed message counts before and after the pass, noted that the estimated size strictly drops when the older turns are replaced, and left the remaining lint warnings documented beside the affected crate so the reviewer can compare both states directly. It closed with a short reminder that repeated compaction of the same transcript must render the same output, that the retained boundary starts at the recorded user turn, and that the tool result never separates from the assistant message that owns it.",
                None,
                Vec::new(),
            ),
            Message::user("tool turn"),
            Message::assistant("", None, vec![call.clone()]),
            Message::tool_result(call.id.clone(), call.name.clone(), "tool output"),
            Message::user("latest user"),
        ];
        let compressor = ContextCompressor::new(hermes_core::CompressionConfig {
            enabled: true,
            threshold_pct: 10,
            keep_recent_turns: 2,
            prepare_ahead: true,
            model: None,
            post_tool_compaction: "cost-aware".to_owned(),
        });
        let first = compressor.compress_deterministic(&messages, 2);
        let second = compressor.compress_deterministic(&messages, 2);
        assert!(first.compressed);
        assert_eq!(first.messages, second.messages);
        assert_eq!(first.messages[0], messages[0]);
        let call_index = first
            .messages
            .iter()
            .position(|message| {
                message
                    .tool_calls
                    .iter()
                    .any(|candidate| candidate.id == call.id)
            })
            .unwrap();
        assert!(
            first.messages[call_index + 1..]
                .iter()
                .any(|message| message.role == Role::Tool
                    && message.tool_call_id.as_deref() == Some(call.id.as_str()))
        );
    }

    #[test]
    fn compression_preserves_system_prompt_byte_for_byte() {
        let compressor = ContextCompressor::new(hermes_core::CompressionConfig {
            enabled: true,
            threshold_pct: 10,
            keep_recent_turns: 1,
            prepare_ahead: true,
            model: None,
            post_tool_compaction: "cost-aware".to_owned(),
        });
        let mut messages = vec![
            Message::system("EXACT SYSTEM PROMPT"),
            Message::user(
                "Ancient request from the earliest turn: the reviewer asked for the compaction to preserve the system prompt byte for byte while summarizing everything below it, and the recorded expectations cover both the retained prompt and the shape of the generated summary. The turn also carried a short checklist of the properties that must survive compression, including the exact role alternation of the compacted transcript and the single summary envelope, so the later passes can compare outputs without reopening the original review. The request closed with a reminder that repeated compaction of the same history must render the same output, and that the retained recent turns keep their original ordering.",
            ),
            Message::assistant(
                "Ancient reply from the earliest turn: confirmed the compaction copies the leading system prompt without re-rendering, summarized the remaining history inside a single envelope, and kept the retained recent turns exactly as they were recorded. The reply also recorded the observed message counts before and after the pass, noted that the estimated size strictly drops, and left the remaining lint warnings documented beside the affected crate for the next reviewer. It closed with a confirmation that the compacted transcript still starts with the same system message, which keeps the provider request valid for consumers that pin the prompt.",
                None,
                Vec::new(),
            ),
        ];
        for index in 0..6 {
            messages.push(Message::user(format!(
                "History request {index}: asked for another pass over the recorded fixtures, confirmed the pinned versions still match the lockfile, and kept the reproduction command beside the expected output so the comparison can happen without rerunning the whole suite. The request also listed the two warnings the linter raised about unused imports, asked for them to stay documented rather than silently dropped, and recorded the open questions for the next session."
            )));
            messages.push(Message::assistant(
                format!(
                    "History reply {index}: walked the checklist again, verified every assertion still guards the original behavior, and updated the reproduction notes with the crate names and line numbers that still warn about the deprecated configuration path. The reply kept the helper signatures unchanged, summarized the findings from the overnight build logs, and scheduled the remaining cleanup for after the current milestone so the recorded baseline stays stable."
                ),
                None,
                Vec::new(),
            ));
        }
        messages.push(Message::user("current"));
        let outcome = compressor.compress_deterministic(&messages, 1);
        assert!(outcome.compressed);
        assert_eq!(outcome.messages[0].content, "EXACT SYSTEM PROMPT");
        assert_eq!(outcome.messages[0], messages[0]);
    }

    #[tokio::test]
    async fn compression_event_is_emitted_and_persisted() {
        let mut config = base_config();
        config.compression.threshold_pct = 10;
        config.compression.keep_recent_turns = 1;
        let harness = TestHarness::new(
            config,
            64,
            vec![final_response("compressed turn")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Compression", "cli").unwrap();
        seed_history(&harness.store, &session.id, 4);
        let system = harness.store.load_messages(&session.id).unwrap()[0]
            .content
            .clone();
        let mut receiver = harness.agent.subscribe();
        let outcome = harness
            .agent
            .run_turn(&session.id, "newest input", watch::channel(false).1)
            .await
            .unwrap();
        assert!(outcome.compressed);
        let events = drain_events(&mut receiver);
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::ContextCompressed {
                before_messages,
                after_messages,
            } if before_messages > after_messages
        )));
        assert_eq!(
            harness.store.load_messages(&session.id).unwrap()[0].content,
            system
        );
        assert!(
            !harness
                .store
                .list_compressions(&session.id)
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn queued_compression_reloads_live_winner_after_merged_tail_commit() {
        let mut harness = compression_harness();
        let compressor = ContextCompressor::new(harness.agent.config().compression.clone());
        let auxiliary = Arc::new(MockProvider::new(vec![final_response("STALE LLM SUMMARY")]));
        use_compression_provider(&mut harness, auxiliary.clone());
        let session = harness.agent.new_session("Held tail", "cli").unwrap();
        seed_history(&harness.store, &session.id, 4);
        let held = harness.store.load_messages(&session.id).unwrap();
        let winner = compressor.compress(&held, 64);
        assert!(winner.compressed);
        assert!(winner.messages.iter().any(|message| {
            held.iter()
                .any(|old| old.created_at == message.created_at && old.content != message.content)
        }));
        assert!(
            harness
                .store
                .replace_messages_compressed_if_unchanged(
                    &session.id,
                    &held,
                    &winner.messages,
                    &winner.note,
                )
                .unwrap()
        );

        // This second holder still has the pre-summary tail. Its attempted
        // provider-assisted compaction must reload, not cover the live winner.
        let mut queued = held;
        let mut compressed = false;
        let (_cancel_tx, mut cancel) = watch::channel(false);
        harness
            .agent
            .maybe_compress(&session.id, &mut queued, &mut compressed, &mut cancel)
            .await
            .unwrap();
        assert!(!compressed);
        assert_eq!(queued, winner.messages);
        assert_eq!(
            harness.store.load_messages(&session.id).unwrap(),
            winner.messages
        );
        assert!(
            queued
                .iter()
                .all(|message| { !message.content.contains("STALE LLM SUMMARY") })
        );
        assert_eq!(auxiliary.recorded_requests().len(), 1);
        assert_eq!(
            harness.store.list_compressions(&session.id).unwrap().len(),
            1
        );
    }

    #[tokio::test]
    async fn maybe_compress_uses_auxiliary_summary_and_preserves_task_note() {
        let mut harness = compression_harness();
        let auxiliary = Arc::new(MockProvider::new(vec![final_response(
            "AUXILIARY CONTEXT SUMMARY",
        )]));
        use_compression_provider(&mut harness, auxiliary.clone());
        let session = harness.agent.new_session("Auxiliary", "cli").unwrap();
        seed_history(&harness.store, &session.id, 4);
        let snapshot = harness.store.load_messages(&session.id).unwrap();
        let mut messages = snapshot.clone();
        let mut compressed = false;
        let (_cancel_tx, mut cancel) = watch::channel(false);

        harness
            .agent
            .maybe_compress(&session.id, &mut messages, &mut compressed, &mut cancel)
            .await
            .unwrap();

        assert!(compressed);
        assert!(
            messages
                .iter()
                .any(|message| { message.content.contains("AUXILIARY CONTEXT SUMMARY") })
        );
        assert_eq!(messages[0], snapshot[0]);
        let requests = auxiliary.recorded_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].model, "aux-summary-model");
        assert!(harness.provider.recorded_requests().is_empty());
        let records = harness.store.list_compressions(&session.id).unwrap();
        assert_eq!(records.len(), 1);
        assert!(records[0].summary_note.contains("provider-assisted"));
        assert!(records[0].summary_note.contains("task=compression"));
    }

    #[tokio::test]
    async fn maybe_compress_provider_error_uses_tagged_deterministic_fallback() {
        let mut harness = compression_harness();
        use_compression_provider(
            &mut harness,
            Arc::new(FailingCompressionProvider { cancelled: false }),
        );
        let session = harness.agent.new_session("Fallback", "cli").unwrap();
        seed_history(&harness.store, &session.id, 4);
        let mut messages = harness.store.load_messages(&session.id).unwrap();
        let mut compressed = false;
        let (_cancel_tx, mut cancel) = watch::channel(false);

        harness
            .agent
            .maybe_compress(&session.id, &mut messages, &mut compressed, &mut cancel)
            .await
            .unwrap();

        assert!(compressed);
        assert!(
            messages
                .iter()
                .any(|message| { message.content.contains("Earlier conversation compacted") })
        );
        let records = harness.store.list_compressions(&session.id).unwrap();
        assert_eq!(records.len(), 1);
        assert!(
            records[0]
                .summary_note
                .contains("deterministic fallback summary")
        );
        assert!(records[0].summary_note.contains("task=compression"));
    }

    #[tokio::test]
    async fn maybe_compress_propagates_auxiliary_cancellation_without_persisting() {
        let mut harness = compression_harness();
        use_compression_provider(
            &mut harness,
            Arc::new(FailingCompressionProvider { cancelled: true }),
        );
        let session = harness.agent.new_session("Cancelled", "cli").unwrap();
        seed_history(&harness.store, &session.id, 4);
        let snapshot = harness.store.load_messages(&session.id).unwrap();
        let mut messages = snapshot.clone();
        let mut compressed = false;
        let (_cancel_tx, mut cancel) = watch::channel(false);

        let error = harness
            .agent
            .maybe_compress(&session.id, &mut messages, &mut compressed, &mut cancel)
            .await
            .unwrap_err();

        assert!(matches!(error, HermesError::Cancelled(_)));
        assert!(!compressed);
        assert_eq!(messages, snapshot);
        assert_eq!(harness.store.load_messages(&session.id).unwrap(), snapshot);
        assert!(
            harness
                .store
                .list_compressions(&session.id)
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn maybe_compress_never_summarizes_or_anchors_on_refused_ask_rows() {
        const MIDDLE: &str = "refusedmiddlecompactionmarker";
        const TAIL: &str = "refusedtailcompactionmarker";
        // An empty auxiliary reply forces the deterministic fallback excerpt.
        for (reply, summary_text, note) in [
            (
                "AUXILIARY CONTEXT SUMMARY",
                "AUXILIARY CONTEXT SUMMARY",
                "provider-assisted",
            ),
            (
                "",
                "Earlier conversation compacted",
                "deterministic fallback summary",
            ),
        ] {
            let mut harness = compression_harness();
            let auxiliary = Arc::new(MockProvider::new(vec![final_response(reply)]));
            use_compression_provider(&mut harness, auxiliary.clone());
            let session = harness
                .agent
                .new_session("Refused compaction", "cli")
                .unwrap();
            seed_history(&harness.store, &session.id, 3);
            let mut middle = Message::user(format!("{MIDDLE} refused ask body"));
            middle.display_kind = Some(hermes_storage::REFUSED_ASK_DISPLAY_KIND.to_owned());
            harness.store.append_message(&session.id, &middle).unwrap();
            seed_history(&harness.store, &session.id, 2);
            let mut tail = Message::user(format!("{TAIL} refused ask body"));
            tail.display_kind = Some(hermes_storage::REFUSED_ASK_DISPLAY_KIND.to_owned());
            harness.store.append_message(&session.id, &tail).unwrap();
            let mut messages = harness.store.load_messages(&session.id).unwrap();
            let tail = messages.last().cloned().unwrap();
            assert!(hermes_storage::is_refused_ask_row(&tail));
            let mut compressed = false;
            let (_cancel_tx, mut cancel) = watch::channel(false);

            harness
                .agent
                .maybe_compress(&session.id, &mut messages, &mut compressed, &mut cancel)
                .await
                .unwrap();

            assert!(compressed);
            let requests = auxiliary.recorded_requests();
            assert_eq!(requests.len(), 1);
            let prompt = requests[0]
                .messages
                .iter()
                .map(|message| message.content.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            assert!(prompt.contains("old user turn 0"));
            assert!(!prompt.contains(MIDDLE));
            assert!(!prompt.contains(TAIL));

            let summary_rows: Vec<&Message> = messages
                .iter()
                .filter(|message| message.content.contains(summary_text))
                .collect();
            assert_eq!(summary_rows.len(), 1);
            assert!(!hermes_storage::is_refused_ask_row(summary_rows[0]));
            assert!(!summary_rows[0].content.contains(MIDDLE));
            assert!(!summary_rows[0].content.contains(TAIL));

            // The compacted refused ask is gone; the retained one stays a
            // verbatim display-only row that model context filters out.
            let marked: Vec<&Message> = messages
                .iter()
                .filter(|message| {
                    message.content.contains(MIDDLE) || message.content.contains(TAIL)
                })
                .collect();
            assert_eq!(marked.len(), 1);
            assert_eq!(marked[0], &tail);
            assert_eq!(messages.last(), Some(&tail));
            assert_eq!(harness.store.load_messages(&session.id).unwrap(), messages);
            let records = harness.store.list_compressions(&session.id).unwrap();
            assert_eq!(records.len(), 1);
            assert!(records[0].summary_note.contains(note));
        }
    }

    #[tokio::test]
    async fn maybe_compress_below_threshold_does_not_prune_or_add_audit_rows() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            Vec::new(),
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Below gate", "cli").unwrap();
        let call = tool_call(
            "large-result",
            "read_file",
            serde_json::json!({"path": "x"}),
        );
        for message in [
            Message::user("read a file"),
            Message::assistant("", None, vec![call.clone()]),
            Message::tool_result(call.id, call.name, "x".repeat(20_000)),
            Message::assistant("finished", None, Vec::new()),
        ] {
            harness.store.append_message(&session.id, &message).unwrap();
        }
        let snapshot = harness.store.load_messages(&session.id).unwrap();
        let mut messages = snapshot.clone();
        let mut compressed = false;
        let (_cancel_tx, mut cancel) = watch::channel(false);

        harness
            .agent
            .maybe_compress(&session.id, &mut messages, &mut compressed, &mut cancel)
            .await
            .unwrap();

        assert!(!compressed);
        assert_eq!(messages, snapshot);
        assert!(
            harness
                .store
                .list_compressions(&session.id)
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn maybe_compress_prunes_oversized_old_tool_results_after_threshold_gate() {
        let mut config = base_config();
        config.compression.threshold_pct = 10;
        config.compression.keep_recent_turns = 1;
        let harness = TestHarness::new(
            config,
            64,
            Vec::new(),
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Prune", "cli").unwrap();
        let call = tool_call(
            "oversized-result",
            "read_file",
            serde_json::json!({"path": "x"}),
        );
        for message in [
            Message::system("SYS"),
            Message::assistant("ready", None, Vec::new()),
            Message::user("inspect the oversized result"),
            Message::assistant(
                "The oversized tool result was inspected before the compaction gate: the read returned a single padded payload far beyond the configured byte limit, the marker recorded the original size so the pruned stub stays honest about what was removed, and the reviewer asked for the pruning to happen only after the threshold is crossed. The observation covered the store state before and after the pruning pass, confirmed the retained recent messages stay untouched while only the old oversized result is replaced, and recorded the compression record that the persist step writes for the session. The pass also verified that the pruned transcript still crosses the configured threshold after the oversized payload is replaced by its stub, which keeps the deterministic summarization engaged, and that the persisted output matches the in-memory copy exactly. The stub text was compared with the recorded expectation so the next reviewer can confirm the byte count without rerunning the oversized read, and the archived spill was left out of this pass because the fixture exercises the inline marker only. Finally, the review noted that the pruning report counts exactly one replaced message, that the byte savings match the recorded payload size, and that a second run of the same pass leaves the already pruned transcript unchanged. The recorded expectations also cover the compacted shape: the retained request stays ahead of the summary envelope, the recent assistant turns stay verbatim, and the persisted compression record carries the stable task tag so the listing step finds exactly one row for the session.",
                None,
                vec![call.clone()],
            ),
            Message::tool_result(call.id, call.name, "x".repeat(20_000)),
            Message::assistant("continuing", None, Vec::new()),
            Message::assistant("latest", None, Vec::new()),
        ] {
            harness.store.append_message(&session.id, &message).unwrap();
        }
        let mut messages = harness.store.load_messages(&session.id).unwrap();
        let mut compressed = false;
        let (_cancel_tx, mut cancel) = watch::channel(false);

        harness
            .agent
            .maybe_compress(&session.id, &mut messages, &mut compressed, &mut cancel)
            .await
            .unwrap();

        assert!(compressed);
        assert!(messages.iter().any(|message| {
            message
                .content
                .contains("[tool result pruned: 20000 bytes]")
        }));
        assert!(
            messages
                .iter()
                .all(|message| message.content.len() < 20_000)
        );
        assert_eq!(harness.store.load_messages(&session.id).unwrap(), messages);
        let records = harness.store.list_compressions(&session.id).unwrap();
        assert_eq!(records.len(), 1);
        assert!(records[0].summary_note.contains("task=compression"));
    }

    #[tokio::test]
    async fn compression_falls_back_when_provider_fails() {
        let compressor = ContextCompressor::new(hermes_core::CompressionConfig {
            enabled: true,
            threshold_pct: 10,
            keep_recent_turns: 1,
            prepare_ahead: true,
            model: None,
            post_tool_compaction: "cost-aware".to_owned(),
        });
        let mut messages = vec![Message::system("SYS")];
        for index in 0..5 {
            messages.push(Message::user(format!("user {index} {}", "x".repeat(200))));
            messages.push(Message::assistant(
                format!("assistant {index}"),
                None,
                Vec::new(),
            ));
        }
        messages.push(Message::user("current"));
        let provider = MockProvider::new(Vec::new());
        let outcome = compressor
            .compress_with_provider(&provider, "mock-model", &messages, 64)
            .await
            .unwrap();
        assert!(outcome.compressed);
        assert_eq!(outcome.messages[0], messages[0]);
    }

    // ------------------------------------------------------------ checkpoints

    #[tokio::test]
    async fn read_only_tool_turn_creates_no_checkpoint() {
        if !git_is_available() {
            return;
        }
        let (tool, _) = counting_tool("read_file", "filesystem", false);
        let mut harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "read-only",
                    "read_file",
                    serde_json::json!({"path": "a.txt"}),
                )),
                final_response("read complete"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let checkpoints = use_checkpoints(&mut harness);
        let session = harness.agent.new_session("Read only", "cli").unwrap();

        let outcome = harness
            .agent
            .run_turn(&session.id, "read", watch::channel(false).1)
            .await
            .unwrap();

        assert!(outcome.checkpoint.is_none());
        assert!(
            checkpoints
                .list(&harness.agent.agent_config().workspace_root, &session.id.0)
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn two_mutating_tool_calls_create_exactly_one_checkpoint() {
        if !git_is_available() {
            return;
        }
        let (tool, calls) = counting_tool("write_file", "filesystem", false);
        let mut tool_turn = tool_response(tool_call(
            "write-one",
            "write_file",
            serde_json::json!({"path": "a.txt", "content": "one"}),
        ));
        tool_turn.message.tool_calls.push(tool_call(
            "write-two",
            "write_file",
            serde_json::json!({"path": "b.txt", "content": "two"}),
        ));
        let mut harness = TestHarness::new(
            base_config(),
            128_000,
            vec![tool_turn, final_response("writes complete")],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let checkpoints = use_checkpoints(&mut harness);
        let session = harness.agent.new_session("Two writes", "cli").unwrap();
        fs::write(
            harness.agent.agent_config().workspace_root.join("seed.txt"),
            "before",
        )
        .unwrap();

        let outcome = harness
            .agent
            .run_turn(&session.id, "write twice", watch::channel(false).1)
            .await
            .unwrap();

        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert!(outcome.checkpoint.is_some());
        assert!(harness.agent.checkpoints().is_some());
        assert_eq!(
            checkpoints
                .list(&harness.agent.agent_config().workspace_root, &session.id.0)
                .await
                .unwrap()
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn denied_mutating_tool_creates_no_checkpoint() {
        if !git_is_available() {
            return;
        }
        let (tool, calls) = counting_tool("write_file", "filesystem", false);
        let mut harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "denied-write",
                    "write_file",
                    serde_json::json!({"path": "a.txt", "content": "no"}),
                )),
                final_response("denied"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(DenyAllApprovalHandler),
        );
        let checkpoints = use_checkpoints(&mut harness);
        let session = harness.agent.new_session("Denied write", "cli").unwrap();

        let outcome = harness
            .agent
            .run_turn(&session.id, "write", watch::channel(false).1)
            .await
            .unwrap();

        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(outcome.checkpoint.is_none());
        assert!(
            checkpoints
                .list(&harness.agent.agent_config().workspace_root, &session.id.0)
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn rollback_checkpoint_requires_configuration_and_preserves_turns() {
        let (tool, _) = counting_tool("write_file", "filesystem", false);
        let mut harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "checkpoint-write",
                    "write_file",
                    serde_json::json!({"path": "restore.txt", "content": "after"}),
                )),
                final_response("checkpoint created"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Rollback", "cli").unwrap();
        let error = harness
            .agent
            .rollback_checkpoint(&session.id, "1-1")
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            HermesError::Validation(message)
                if message == "checkpoint manager is not configured"
        ));
        if !git_is_available() {
            return;
        }

        let workspace = harness.agent.agent_config().workspace_root.clone();
        fs::write(workspace.join("restore.txt"), "before").unwrap();
        let checkpoints = use_checkpoints(&mut harness);
        let outcome = harness
            .agent
            .run_turn(&session.id, "mutate", watch::channel(false).1)
            .await
            .unwrap();
        let checkpoint = outcome.checkpoint.unwrap();
        let turns_before = harness.store.load_messages(&session.id).unwrap();
        fs::write(workspace.join("restore.txt"), "after").unwrap();

        let restored = harness
            .agent
            .rollback_checkpoint(&session.id, &checkpoint.id)
            .await
            .unwrap();

        assert_eq!(restored, checkpoint);
        assert_eq!(
            fs::read_to_string(workspace.join("restore.txt")).unwrap(),
            "before"
        );
        assert_eq!(
            harness.store.load_messages(&session.id).unwrap(),
            turns_before
        );
        assert_eq!(
            checkpoints
                .list(&workspace, &session.id.0)
                .await
                .unwrap()
                .len(),
            1
        );
    }

    struct BlockingCompressionProvider {
        started: Arc<tokio::sync::Notify>,
    }

    #[async_trait::async_trait]
    impl LlmProvider for BlockingCompressionProvider {
        fn name(&self) -> &'static str {
            "blocking-compression"
        }

        async fn complete(
            &self,
            _request: &ChatRequest,
            _stream_tx: Option<ChunkSender>,
        ) -> HermesResult<ChatResponse> {
            self.started.notify_one();
            std::future::pending().await
        }
    }

    struct GateTool {
        name: &'static str,
        entered: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
    }

    #[async_trait::async_trait]
    impl Tool for GateTool {
        fn name(&self) -> &str {
            self.name
        }

        #[allow(clippy::unnecessary_literal_bound)]
        fn description(&self) -> &str {
            "Pause until released by a test."
        }

        #[allow(clippy::unnecessary_literal_bound)]
        fn toolset(&self) -> &str {
            "test"
        }

        fn parameters_schema(&self) -> Value {
            serde_json::json!({"type": "object", "additionalProperties": true})
        }

        async fn execute(&self, _args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
            self.entered.notify_one();
            self.release.notified().await;
            Ok(ToolResult::ok("released"))
        }
    }

    #[tokio::test]
    async fn maybe_compress_cancelled_mid_flight_does_not_persist_or_emit_event() {
        let mut harness = compression_harness();
        let started = Arc::new(tokio::sync::Notify::new());
        use_compression_provider(
            &mut harness,
            Arc::new(BlockingCompressionProvider {
                started: Arc::clone(&started),
            }),
        );
        let session = harness
            .agent
            .new_session("Cancel mid-flight", "cli")
            .unwrap();
        seed_history(&harness.store, &session.id, 4);
        let snapshot = harness.store.load_messages(&session.id).unwrap();
        let mut events = harness.agent.subscribe();
        let (cancel_tx, mut cancel_rx) = watch::channel(false);
        let agent = Arc::clone(&harness.agent);
        let session_id = session.id.clone();
        let initial = snapshot.clone();

        let task = tokio::spawn(async move {
            let mut messages = initial;
            let mut compressed = false;
            let res = agent
                .maybe_compress(&session_id, &mut messages, &mut compressed, &mut cancel_rx)
                .await;
            (res, messages, compressed)
        });

        timeout(Duration::from_secs(5), started.notified())
            .await
            .unwrap();
        cancel_tx.send(true).unwrap();
        let (res, messages, compressed) = timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();

        assert!(matches!(res, Err(HermesError::Cancelled(_))), "{res:?}");
        assert!(!compressed);
        assert_eq!(messages, snapshot);
        assert_eq!(harness.store.load_messages(&session.id).unwrap(), snapshot);
        assert_eq!(
            harness.store.list_compressions(&session.id).unwrap().len(),
            0
        );
        assert!(
            !drain_events(&mut events)
                .iter()
                .any(|event| matches!(event, AgentEvent::ContextCompressed { .. }))
        );
    }

    #[tokio::test]
    async fn post_compaction_checkpoint_uses_monotonic_turn_number() {
        if !git_is_available() {
            return;
        }
        let (tool, _) = counting_tool("write_file", "filesystem", false);
        let mut harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "w1",
                    "write_file",
                    serde_json::json!({"path": "f.txt", "content": "v1"}),
                )),
                final_response("done 1"),
                tool_response(tool_call(
                    "w2",
                    "write_file",
                    serde_json::json!({"path": "f.txt", "content": "v2"}),
                )),
                final_response("done 2"),
                tool_response(tool_call(
                    "w3",
                    "write_file",
                    serde_json::json!({"path": "f.txt", "content": "v3"}),
                )),
                final_response("done 3"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let checkpoints = use_checkpoints(&mut harness);
        let workspace = harness.agent.agent_config().workspace_root.clone();
        let session = harness.agent.new_session("Monotonic", "cli").unwrap();

        fs::write(workspace.join("f.txt"), "v1").unwrap();
        let cp1 = harness
            .agent
            .run_turn(&session.id, "turn 1", watch::channel(false).1)
            .await
            .unwrap()
            .checkpoint
            .unwrap();

        fs::write(workspace.join("f.txt"), "v2").unwrap();
        let cp2 = harness
            .agent
            .run_turn(&session.id, "turn 2", watch::channel(false).1)
            .await
            .unwrap()
            .checkpoint
            .unwrap();
        assert!(cp2.turn > cp1.turn);

        // Simulate compaction collapsing user turns so the next turn_number drops back to 1.
        let before_compact = harness.store.load_messages(&session.id).unwrap();
        let compacted = vec![
            Message::system("SYS"),
            Message::assistant("summary", None, Vec::new()),
        ];
        assert!(
            harness
                .store
                .replace_messages_compressed_if_unchanged(
                    &session.id,
                    &before_compact,
                    &compacted,
                    "compacted [task=compression]",
                )
                .unwrap()
        );

        fs::write(workspace.join("f.txt"), "v3").unwrap();
        let cp3 = harness
            .agent
            .run_turn(&session.id, "turn 3", watch::channel(false).1)
            .await
            .unwrap()
            .checkpoint
            .unwrap();

        assert!(
            cp3.turn > cp2.turn,
            "expected turn > {}, got {}",
            cp2.turn,
            cp3.turn
        );
        assert_ne!(cp3.id, cp1.id);
        assert_ne!(cp3.id, cp2.id);
        assert_eq!(
            checkpoints
                .list(&workspace, &session.id.0)
                .await
                .unwrap()
                .len(),
            3
        );
    }

    #[tokio::test]
    async fn checkpoint_mutating_tool_names_match_registered_tools() {
        if !git_is_available() {
            return;
        }
        for (tool_name, should_checkpoint) in [
            ("code_execution", true),
            ("delegate_task", true),
            ("patch", true),
            ("execute_code", true),
            ("skill_manage", true),
            ("unknown_tool", false),
            ("read_file", false),
        ] {
            let (tool, _) = counting_tool(tool_name, "test", false);
            let mut harness = TestHarness::new(
                base_config(),
                128_000,
                vec![
                    tool_response(tool_call("call-1", tool_name, serde_json::json!({}))),
                    final_response("ok"),
                ],
                vec![tool as Arc<dyn Tool>],
                Arc::new(AllowAllApprovalHandler),
            );
            let checkpoints = use_checkpoints(&mut harness);
            let session = harness.agent.new_session(tool_name, "cli").unwrap();
            fs::write(
                harness.agent.agent_config().workspace_root.join("seed.txt"),
                "before",
            )
            .unwrap();
            let outcome = harness
                .agent
                .run_turn(&session.id, "run", watch::channel(false).1)
                .await
                .unwrap();
            assert_eq!(
                outcome.checkpoint.is_some(),
                should_checkpoint,
                "tool={tool_name}"
            );
            let listed = checkpoints
                .list(&harness.agent.agent_config().workspace_root, &session.id.0)
                .await
                .unwrap();
            if should_checkpoint {
                assert_eq!(listed.len(), 1, "tool={tool_name}");
            } else {
                assert_eq!(listed.len(), 0, "tool={tool_name}");
            }
        }
    }

    #[tokio::test]
    async fn rollback_checkpoint_rejects_active_turn_and_succeeds_after_completion() {
        if !git_is_available() {
            return;
        }
        let (write_tool, _) = counting_tool("write_file", "filesystem", false);
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let gate_tool = Arc::new(GateTool {
            name: "gate_tool",
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        });
        let mut harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "w1",
                    "write_file",
                    serde_json::json!({"path": "restore.txt", "content": "after"}),
                )),
                final_response("mutated"),
                tool_response(tool_call("g1", "gate_tool", serde_json::json!({}))),
                final_response("turn finished"),
            ],
            vec![write_tool as Arc<dyn Tool>, gate_tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let workspace = harness.agent.agent_config().workspace_root.clone();
        fs::write(workspace.join("restore.txt"), "before").unwrap();
        let _checkpoints = use_checkpoints(&mut harness);
        let session = harness.agent.new_session("Rollback guard", "cli").unwrap();

        let checkpoint = harness
            .agent
            .run_turn(&session.id, "mutate", watch::channel(false).1)
            .await
            .unwrap()
            .checkpoint
            .unwrap();
        fs::write(workspace.join("restore.txt"), "after").unwrap();

        let agent = Arc::clone(&harness.agent);
        let session_id = session.id.clone();
        let turn_task = tokio::spawn(async move {
            agent
                .run_turn(&session_id, "hold", watch::channel(false).1)
                .await
        });

        timeout(Duration::from_secs(5), entered.notified())
            .await
            .unwrap();
        let conflict = harness
            .agent
            .rollback_checkpoint(&session.id, &checkpoint.id)
            .await
            .unwrap_err();
        assert!(matches!(conflict, HermesError::Conflict(_)), "{conflict}");
        assert_eq!(
            fs::read_to_string(workspace.join("restore.txt")).unwrap(),
            "after"
        );

        release.notify_one();
        timeout(Duration::from_secs(5), turn_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();

        let restored = harness
            .agent
            .rollback_checkpoint(&session.id, &checkpoint.id)
            .await
            .unwrap();
        assert_eq!(restored, checkpoint);
        assert_eq!(
            fs::read_to_string(workspace.join("restore.txt")).unwrap(),
            "before"
        );
    }

    // ---------------------------------------------------------- cancellation

    #[tokio::test]
    async fn cancellation_before_turn_stops_before_provider_call() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("never")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Cancel", "cli").unwrap();
        let (sender, receiver) = watch::channel(false);
        sender.send(true).unwrap();
        let error = harness
            .agent
            .run_turn(&session.id, "stop", receiver)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)));
        assert!(harness.provider.recorded_requests().is_empty());
        assert_eq!(harness.store.load_messages(&session.id).unwrap().len(), 1);
    }

    // ------------------------------------------------------------- subagents

    #[test]
    fn delegate_cancel_token_preserves_first_stop_across_repeated_writes() {
        let token = DelegateCancelToken::new();
        let receiver = token.subscribe();
        assert!(!token.is_cancelled());
        assert!(!*receiver.borrow());
        assert!(token.cancel("stop-command"));
        assert!(!token.cancel("later-close-with-retries-enabled"));
        assert!(token.is_cancelled());
        assert!(*receiver.borrow());
        assert_eq!(token.stop_reason().as_deref(), Some("stop-command"));

        // Clearing durable admission for a new turn never resets the old token.
        assert!(!token.cancel("new-turn"));
        assert_eq!(token.stop_reason().as_deref(), Some("stop-command"));
    }

    #[tokio::test]
    async fn subagent_delegation_creates_lineage_and_events() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("child completed the task")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let parent = harness.agent.new_session("Parent", "cli").unwrap();
        let mut receiver = harness.agent.subscribe();
        let outcome = run_subagent(
            Arc::clone(&harness.agent),
            parent.id.clone(),
            SubagentSpec {
                output_schema: None,
                role: "researcher".to_owned(),
                prompt: "inspect the repository".to_owned(),
                max_iterations: 4,
            },
            0,
            2,
            watch::channel(false).1,
        )
        .await
        .unwrap();
        assert!(outcome.ok);
        assert!(outcome.summary.contains("child completed"));
        let children = harness.store.list_child_sessions(&parent.id).unwrap();
        assert_eq!(children.len(), 1);
        assert_eq!(children[0].id, outcome.child_session_id);
        assert_eq!(children[0].parent_session_id, Some(parent.id.clone()));
        let child_messages = harness
            .store
            .load_messages(&outcome.child_session_id)
            .unwrap();
        assert_eq!(child_messages[0].role, Role::System);
        assert!(child_messages.iter().any(|message| {
            message.role == Role::User && message.content.contains("inspect the repository")
        }));
        let events = drain_events(&mut receiver);
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::SubagentUpdated { state, .. } if state == "running"
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::SubagentUpdated { state, .. } if state == "completed"
        )));
    }

    #[tokio::test]
    async fn subagent_depth_cap_rejects_without_creating_child() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            Vec::new(),
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let parent = harness.agent.new_session("Parent depth", "cli").unwrap();
        let error = run_subagent(
            Arc::clone(&harness.agent),
            parent.id.clone(),
            SubagentSpec {
                output_schema: None,
                role: "too deep".to_owned(),
                prompt: "should not run".to_owned(),
                max_iterations: 1,
            },
            2,
            2,
            watch::channel(false).1,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
        assert!(
            harness
                .store
                .list_child_sessions(&parent.id)
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn subagent_failure_marks_outcome_and_emits_failed() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            Vec::new(),
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let parent = harness.agent.new_session("Parent fail", "cli").unwrap();
        let mut receiver = harness.agent.subscribe();
        let outcome = run_subagent(
            Arc::clone(&harness.agent),
            parent.id.clone(),
            SubagentSpec {
                output_schema: None,
                role: "broken".to_owned(),
                prompt: "fail now".to_owned(),
                max_iterations: 1,
            },
            0,
            2,
            watch::channel(false).1,
        )
        .await
        .unwrap();
        assert!(!outcome.ok);
        assert!(!outcome.summary.is_empty());
        let events = drain_events(&mut receiver);
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::SubagentUpdated { state, .. } if state == "failed"
        )));
        let child_messages = harness
            .store
            .load_messages(&outcome.child_session_id)
            .unwrap();
        assert!(child_messages.iter().any(|message| {
            message.role == Role::Assistant && message.content.contains("failed")
        }));
    }

    #[tokio::test]
    async fn session_stop_retains_interrupted_children_without_late_parent_notices() {
        for abort_delegation in [false, true] {
            let call_id = format!("pending-{abort_delegation}");
            let harness = TestHarness::new(
                base_config(),
                128_000,
                vec![tool_response(tool_call(
                    &call_id,
                    "pending_tool",
                    serde_json::json!({"mode": abort_delegation}),
                ))],
                vec![Arc::new(PendingTool) as Arc<dyn Tool>],
                Arc::new(AllowAllApprovalHandler),
            );
            let parent = harness.agent.new_session("Stopped parent", "cli").unwrap();
            let independent = harness
                .agent
                .new_session("Independent parent", "cli")
                .unwrap();
            let mut receiver = harness.agent.subscribe();
            let (cancel_tx, cancel_rx) = watch::channel(false);
            let child_task = tokio::spawn(run_subagent(
                Arc::clone(&harness.agent),
                parent.id.clone(),
                SubagentSpec {
                    output_schema: None,
                    role: format!("child-{abort_delegation}"),
                    prompt: "hold the child open".to_owned(),
                    max_iterations: 2,
                },
                0,
                2,
                cancel_rx,
            ));
            timeout(Duration::from_secs(2), async {
                loop {
                    match receiver.recv().await {
                        Ok(AgentEvent::ToolStarted {
                            call_id: started, ..
                        }) if started == call_id => {
                            break;
                        }
                        Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                            panic!("event stream closed before the child tool started")
                        }
                    }
                }
            })
            .await
            .unwrap();
            let _ = cancel_tx;
            let _ = drain_events(&mut receiver);

            let stopped = harness
                .agent
                .stop_session(&parent.id, "stop-command")
                .unwrap();
            assert_eq!(stopped.interrupted_children, 1);
            let repeated = harness
                .agent
                .stop_session(&parent.id, "later-close-with-retries-enabled")
                .unwrap();
            assert_eq!(repeated.stop, stopped.stop);
            assert_eq!(repeated.interrupted_children, 0);
            assert_eq!(stopped.stop.reason, "stop-command");
            assert!(
                harness
                    .store
                    .session_stop(&independent.id)
                    .unwrap()
                    .is_none()
            );

            if abort_delegation {
                child_task.abort();
                assert!(child_task.await.unwrap_err().is_cancelled());
            } else {
                let error = timeout(Duration::from_secs(2), child_task)
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap_err();
                assert!(matches!(error, HermesError::Cancelled(_)));
            }

            let children = harness.store.list_child_sessions(&parent.id).unwrap();
            assert_eq!(children.len(), 1);
            let messages = harness.store.load_messages(&children[0].id).unwrap();
            assert!(messages.iter().any(|message| {
                message.role == Role::Tool
                    && (message.content.contains("cancelled")
                        || message.content.contains("interrupted"))
            }));
            assert!(messages.iter().any(|message| {
                message.role == Role::Assistant && message.content.contains("Subagent turn failed")
            }));
            assert_alternation(&messages);
            assert!(!drain_events(&mut receiver).iter().any(|event| matches!(
                event,
                AgentEvent::SubagentUpdated { state, .. } if state == "completed" || state == "failed"
            )));
            assert_eq!(
                harness
                    .store
                    .session_stop(&parent.id)
                    .unwrap()
                    .unwrap()
                    .reason,
                "stop-command"
            );
        }
    }

    #[tokio::test]
    async fn stopped_parent_refuses_new_delegation_without_calling_provider() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("must not run")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let parent = harness.agent.new_session("Admission stop", "cli").unwrap();
        harness
            .agent
            .stop_session(&parent.id, "stop-command")
            .unwrap();
        let error = run_subagent(
            Arc::clone(&harness.agent),
            parent.id.clone(),
            SubagentSpec {
                output_schema: None,
                role: "late retry".to_owned(),
                prompt: "must not start".to_owned(),
                max_iterations: 1,
            },
            0,
            2,
            watch::channel(false).1,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)));
        assert!(harness.provider.recorded_requests().is_empty());
        assert!(
            harness
                .store
                .list_child_sessions(&parent.id)
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn parent_stop_cascades_through_nested_delegation_lineage() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "delegate-grandchild",
                    "delegate_task",
                    serde_json::json!({"task": "hold the grandchild", "role": "nested"}),
                )),
                tool_response(tool_call(
                    "pending-grandchild",
                    "pending_tool",
                    serde_json::json!({"nested": true}),
                )),
            ],
            vec![
                Arc::new(DelegateTaskTool::new()) as Arc<dyn Tool>,
                Arc::new(PendingTool) as Arc<dyn Tool>,
            ],
            Arc::new(AllowAllApprovalHandler),
        );
        let parent = harness.agent.new_session("Nested parent", "cli").unwrap();
        let mut receiver = harness.agent.subscribe();
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let child_task = tokio::spawn(run_subagent(
            Arc::clone(&harness.agent),
            parent.id.clone(),
            SubagentSpec {
                output_schema: None,
                role: "child".to_owned(),
                prompt: "delegate to the grandchild".to_owned(),
                max_iterations: 3,
            },
            0,
            3,
            cancel_rx,
        ));
        timeout(Duration::from_secs(2), async {
            loop {
                match receiver.recv().await {
                    Ok(AgentEvent::ToolStarted { call_id, .. })
                        if call_id == "pending-grandchild" =>
                    {
                        break;
                    }
                    Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                        panic!("event stream closed before the grandchild started")
                    }
                }
            }
        })
        .await
        .unwrap();
        let _ = cancel_tx;
        let _ = drain_events(&mut receiver);

        let stopped = harness
            .agent
            .stop_session(&parent.id, "stop-command")
            .unwrap();
        assert_eq!(stopped.interrupted_children, 2);
        let error = timeout(Duration::from_secs(2), child_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)));

        let children = harness.store.list_child_sessions(&parent.id).unwrap();
        assert_eq!(children.len(), 1);
        let grandchildren = harness.store.list_child_sessions(&children[0].id).unwrap();
        assert_eq!(grandchildren.len(), 1);
        for session in children.iter().chain(&grandchildren) {
            let messages = harness.store.load_messages(&session.id).unwrap();
            assert!(messages.iter().any(|message| {
                message.role == Role::Assistant && message.content.contains("Subagent turn failed")
            }));
            assert_alternation(&messages);
        }
        assert!(!drain_events(&mut receiver).iter().any(|event| matches!(
            event,
            AgentEvent::SubagentUpdated { state, .. } if state == "completed" || state == "failed"
        )));
    }

    #[tokio::test]
    async fn parent_stop_preserves_completed_and_interrupted_child_evidence() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                final_response("completed evidence remains verbatim"),
                tool_response(tool_call(
                    "pending-partial",
                    "pending_tool",
                    serde_json::json!({"partial": true}),
                )),
            ],
            vec![Arc::new(PendingTool) as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let parent = harness.agent.new_session("Partial parent", "cli").unwrap();
        let completed = run_subagent(
            Arc::clone(&harness.agent),
            parent.id.clone(),
            SubagentSpec {
                output_schema: None,
                role: "completed".to_owned(),
                prompt: "finish first".to_owned(),
                max_iterations: 1,
            },
            0,
            2,
            watch::channel(false).1,
        )
        .await
        .unwrap();
        assert!(completed.ok);

        let mut receiver = harness.agent.subscribe();
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let interrupted = tokio::spawn(run_subagent(
            Arc::clone(&harness.agent),
            parent.id.clone(),
            SubagentSpec {
                output_schema: None,
                role: "interrupted".to_owned(),
                prompt: "hold second".to_owned(),
                max_iterations: 1,
            },
            0,
            2,
            cancel_rx,
        ));
        timeout(Duration::from_secs(2), async {
            loop {
                match receiver.recv().await {
                    Ok(AgentEvent::ToolStarted { call_id, .. }) if call_id == "pending-partial" => {
                        break;
                    }
                    Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                        panic!("event stream closed before the second child started")
                    }
                }
            }
        })
        .await
        .unwrap();
        let _ = cancel_tx;
        harness
            .agent
            .stop_session(&parent.id, "stop-command")
            .unwrap();
        let error = timeout(Duration::from_secs(2), interrupted)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)));

        let children = harness.store.list_child_sessions(&parent.id).unwrap();
        assert_eq!(children.len(), 2);
        let completed_messages = harness
            .store
            .load_messages(&completed.child_session_id)
            .unwrap();
        assert!(completed_messages.iter().any(|message| {
            message.role == Role::Assistant
                && message.content == "completed evidence remains verbatim"
        }));
        assert!(!completed_messages.iter().any(|message| {
            message.content.contains("waiting_to_resume")
                || message.content.contains("Subagent turn failed")
        }));
        let interrupted_id = children
            .iter()
            .find(|child| child.id != completed.child_session_id)
            .map(|child| child.id.clone())
            .unwrap();
        let interrupted_messages = harness.store.load_messages(&interrupted_id).unwrap();
        assert!(interrupted_messages.iter().any(|message| {
            message.role == Role::Assistant && message.content.contains("Subagent turn failed")
        }));
    }

    #[tokio::test]
    async fn stop_session_during_turn_entry_is_not_wiped_while_later_turn_clears_stop() {
        struct StopOnFirstEntry {
            agent: AIAgent,
            session_id: SessionId,
            armed: std::sync::atomic::AtomicBool,
        }

        impl TurnObserver for StopOnFirstEntry {
            fn on_turn_start(&self, info: &TurnStartInfo) {
                if info.session_id == self.session_id && self.armed.swap(false, Ordering::SeqCst) {
                    let _ = self
                        .agent
                        .stop_session(&self.session_id, "stop-during-entry")
                        .unwrap();
                }
            }
        }

        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                final_response("later turn succeeded"),
                final_response("fresh delegation succeeded"),
            ],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Raced entry", "cli").unwrap();
        harness.agent.add_turn_observer(Arc::new(StopOnFirstEntry {
            agent: (*harness.agent).clone(),
            session_id: session.id.clone(),
            armed: std::sync::atomic::AtomicBool::new(true),
        }));

        // Even with a still-false cancel watch, a stop committed between turn
        // entry and clear_session_stop must fail closed and stay durable.
        let error = harness
            .agent
            .run_turn(&session.id, "raced turn", watch::channel(false).1)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)));
        let stored_stop = harness.store.session_stop(&session.id).unwrap().unwrap();
        assert_eq!(stored_stop.reason, "stop-during-entry");
        assert!(harness.provider.recorded_requests().is_empty());

        let refused = run_subagent(
            Arc::clone(&harness.agent),
            session.id.clone(),
            SubagentSpec {
                output_schema: None,
                role: "blocked".to_owned(),
                prompt: "must stay blocked".to_owned(),
                max_iterations: 1,
            },
            0,
            2,
            watch::channel(false).1,
        )
        .await
        .unwrap_err();
        assert!(matches!(refused, HermesError::Cancelled(_)));

        // A brand-new user turn started after stop_session cleanly clears the
        // durable stop and restores delegation admission.
        let outcome = harness
            .agent
            .run_turn(
                &session.id,
                "fresh turn after stop",
                watch::channel(false).1,
            )
            .await
            .unwrap();
        assert_eq!(outcome.final_response, "later turn succeeded");
        assert!(harness.store.session_stop(&session.id).unwrap().is_none());

        let child = run_subagent(
            Arc::clone(&harness.agent),
            session.id.clone(),
            SubagentSpec {
                output_schema: None,
                role: "restored".to_owned(),
                prompt: "delegation works again".to_owned(),
                max_iterations: 1,
            },
            0,
            2,
            watch::channel(false).1,
        )
        .await
        .unwrap();
        assert!(child.ok);
        assert_eq!(child.summary, "fresh delegation succeeded");
    }

    #[tokio::test]
    async fn parent_stop_directly_cancels_concurrent_independent_grandchild() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "pending-child",
                    "pending_tool",
                    serde_json::json!({"level": "child"}),
                )),
                tool_response(tool_call(
                    "pending-grandchild",
                    "pending_tool",
                    serde_json::json!({"level": "grandchild"}),
                )),
            ],
            vec![Arc::new(PendingTool) as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let parent = harness.agent.new_session("Root parent", "cli").unwrap();
        let mut receiver = harness.agent.subscribe();
        let (child_cancel_tx, child_cancel_rx) = watch::channel(false);
        let child_task = tokio::spawn(run_subagent(
            Arc::clone(&harness.agent),
            parent.id.clone(),
            SubagentSpec {
                output_schema: None,
                role: "child".to_owned(),
                prompt: "hold child".to_owned(),
                max_iterations: 2,
            },
            0,
            3,
            child_cancel_rx,
        ));
        timeout(Duration::from_secs(2), async {
            loop {
                match receiver.recv().await {
                    Ok(AgentEvent::ToolStarted { call_id, .. }) if call_id == "pending-child" => {
                        break;
                    }
                    Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                        panic!("event stream closed before child started")
                    }
                }
            }
        })
        .await
        .unwrap();
        let child_id = harness.store.list_child_sessions(&parent.id).unwrap()[0]
            .id
            .clone();

        // Spawn a concurrent grandchild directly through run_subagent with an
        // independent cancel channel unrelated to child_cancel_tx.
        let (grandchild_cancel_tx, grandchild_cancel_rx) = watch::channel(false);
        let grandchild_task = tokio::spawn(run_subagent(
            Arc::clone(&harness.agent),
            child_id.clone(),
            SubagentSpec {
                output_schema: None,
                role: "grandchild".to_owned(),
                prompt: "hold grandchild".to_owned(),
                max_iterations: 2,
            },
            1,
            3,
            grandchild_cancel_rx,
        ));
        timeout(Duration::from_secs(2), async {
            loop {
                match receiver.recv().await {
                    Ok(AgentEvent::ToolStarted { call_id, .. })
                        if call_id == "pending-grandchild" =>
                    {
                        break;
                    }
                    Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                        panic!("event stream closed before grandchild started")
                    }
                }
            }
        })
        .await
        .unwrap();
        let _ = (child_cancel_tx, grandchild_cancel_tx);
        let _ = drain_events(&mut receiver);

        let stopped = harness
            .agent
            .stop_session(&parent.id, "stop-command")
            .unwrap();
        assert_eq!(stopped.interrupted_children, 2);

        let child_err = timeout(Duration::from_secs(2), child_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        let grandchild_err = timeout(Duration::from_secs(2), grandchild_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert!(matches!(child_err, HermesError::Cancelled(_)));
        assert!(matches!(grandchild_err, HermesError::Cancelled(_)));
        assert!(!drain_events(&mut receiver).iter().any(|event| matches!(
            event,
            AgentEvent::SubagentUpdated { state, .. } if state == "completed" || state == "failed"
        )));

        // Ancestor stop also blocks fresh grandchild admission under the child.
        let refused = run_subagent(
            Arc::clone(&harness.agent),
            child_id.clone(),
            SubagentSpec {
                output_schema: None,
                role: "late-grandchild".to_owned(),
                prompt: "must not admit".to_owned(),
                max_iterations: 1,
            },
            1,
            3,
            watch::channel(false).1,
        )
        .await
        .unwrap_err();
        assert!(matches!(refused, HermesError::Cancelled(_)));
        assert_eq!(
            harness.store.list_child_sessions(&child_id).unwrap().len(),
            1
        );
    }

    // ------------------------------------------------------------ trajectory

    #[tokio::test]
    async fn trajectory_redacts_known_secrets() {
        let secret = "super-secret-value-42";
        let mut secrets = SecretScope::in_memory();
        secrets.set("API_TOKEN", secret).unwrap();
        let mut config = base_config();
        config.save_trajectories = true;
        let harness = TestHarness::with_secrets(
            config,
            128_000,
            vec![final_response(&format!("leaked {secret} in answer"))],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
            secrets,
        );
        let session = harness.agent.new_session("Trajectory", "cli").unwrap();
        harness
            .agent
            .run_turn(&session.id, "run", watch::channel(false).1)
            .await
            .unwrap();
        let path = TrajectoryWriter::new(harness.home.trajectories_dir()).path_for(&session.id);
        assert!(path.is_file());
        let contents = fs::read_to_string(&path).unwrap();
        assert!(!contents.contains(secret));
        assert!(contents.contains("[REDACTED]"));
        let secret_bytes = secret.as_bytes();
        for entry in fs::read_dir(harness.home.trajectories_dir()).unwrap() {
            let bytes = fs::read(entry.unwrap().path()).unwrap();
            assert!(
                !bytes
                    .windows(secret_bytes.len())
                    .any(|window| window == secret_bytes)
            );
        }
    }

    #[tokio::test]
    async fn trajectory_record_contains_session_turn_and_messages() {
        let mut config = base_config();
        config.save_trajectories = true;
        let harness = TestHarness::new(
            config,
            128_000,
            vec![final_response("recorded")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness
            .agent
            .new_session("Trajectory record", "cli")
            .unwrap();
        harness
            .agent
            .run_turn(&session.id, "run", watch::channel(false).1)
            .await
            .unwrap();
        let path = TrajectoryWriter::new(harness.home.trajectories_dir()).path_for(&session.id);
        assert!(path.is_file());
        let value: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(value["session_id"], session.id.as_str());
        assert_eq!(value["turn"].as_u64(), Some(1));
        assert!(value["messages"].as_array().is_some());
    }

    // ----------------------------------------------------------------- events

    #[tokio::test]
    async fn live_event_stream_emits_text_and_completion() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("live stream text")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Events", "cli").unwrap();
        let mut receiver = harness.agent.subscribe();
        harness
            .agent
            .run_turn(&session.id, "stream", watch::channel(false).1)
            .await
            .unwrap();
        let events = drain_events(&mut receiver);
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::TextDelta { delta } if delta.contains("live stream text")
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::TurnStarted { session_id, .. } if session_id == &session.id
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::TurnCompleted { final_response, .. } if final_response == "live stream text"
        )));
    }

    #[tokio::test]
    async fn multiple_subscribers_receive_the_same_live_turn_events() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("broadcast")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Broadcast", "cli").unwrap();
        let mut first = harness.agent.subscribe();
        let mut second = harness.agent.subscribe();
        harness
            .agent
            .run_turn(&session.id, "hello", watch::channel(false).1)
            .await
            .unwrap();
        let first_events = drain_events(&mut first);
        let second_events = drain_events(&mut second);
        assert!(
            first_events
                .iter()
                .any(|event| matches!(event, AgentEvent::TurnCompleted { .. }))
        );
        assert!(
            second_events
                .iter()
                .any(|event| matches!(event, AgentEvent::TurnCompleted { .. }))
        );
    }

    // ------------------------------------------------------------------ usage

    #[tokio::test]
    async fn session_usage_accumulates_across_turns() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                final_response_with_usage("one", usage(10, 5)),
                final_response_with_usage("two", usage(3, 2)),
            ],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Usage", "cli").unwrap();
        let first = harness
            .agent
            .run_turn(&session.id, "one", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(first.usage, usage(10, 5));
        let second = harness
            .agent
            .run_turn(&session.id, "two", watch::channel(false).1)
            .await
            .unwrap();
        let expected = usage(13, 7);
        assert_eq!(second.usage, usage(3, 2));
        let stored = harness.store.get_session(&session.id).unwrap().unwrap();
        assert_eq!(stored.usage, expected);
        assert_eq!(
            stored.message_count,
            harness.store.load_messages(&session.id).unwrap().len()
        );
    }

    #[tokio::test]
    async fn empty_steer_instructions_are_ignored() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("ok")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness.agent.new_session("Empty steer", "cli").unwrap();
        harness.agent.queue_steer("   ");
        harness
            .agent
            .run_turn(&session.id, "hello", watch::channel(false).1)
            .await
            .unwrap();
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert_eq!(
            messages
                .iter()
                .filter(|message| message.role == Role::User)
                .count(),
            1
        );
    }

    #[test]
    fn approval_request_carries_policy_context() {
        let request = ApprovalRequest::new(
            SessionId("session".to_owned()),
            "terminal".to_owned(),
            serde_json::json!({"command": "mkdir x"}),
            "requires approval".to_owned(),
            hermes_security::RiskLevel::Medium,
        );
        assert_eq!(request.session_id.as_str(), "session");
        assert_eq!(request.tool_name, "terminal");
        assert_eq!(request.risk, hermes_security::RiskLevel::Medium);
        assert!(request.arguments.get("command").is_some());
    }

    #[test]
    fn approval_config_modes_roundtrip_through_engine_construction() {
        for mode in [
            ApprovalMode::Ask,
            ApprovalMode::Safe,
            ApprovalMode::Smart,
            ApprovalMode::Yolo,
        ] {
            let mut config = base_config();
            config.approval = ApprovalConfig {
                mode,
                ..ApprovalConfig::default()
            };
            let harness = TestHarness::new(
                config,
                128_000,
                Vec::new(),
                Vec::new(),
                Arc::new(AllowAllApprovalHandler),
            );
            assert_eq!(harness.agent.config().approval.mode, mode);
        }
    }

    #[test]
    fn trajectory_turn_constructor_keeps_metadata() {
        let now = OffsetDateTime::now_utc();
        let session_id = SessionId("trajectory-session".to_owned());
        let turn = TrajectoryTurn::new(
            session_id.clone(),
            3,
            true,
            usage(1, 2),
            "final".to_owned(),
            vec![Message::user("hello")],
        );
        assert_eq!(turn.session_id, session_id);
        assert_eq!(turn.turn, 3);
        assert!(turn.compressed);
        assert_eq!(turn.usage, usage(1, 2));
        assert_eq!(turn.final_response, "final");
        assert!(turn.messages[0].created_at >= now);
    }

    #[test]
    fn single_turn_tool_loop_compresses_without_splitting_pairs() {
        let mut messages = vec![
            Message::system("SYSTEM BYTES"),
            Message::user("INITIAL USER PROMPT"),
        ];
        for index in 0..10 {
            let call = tool_call(
                &format!("call-{index}"),
                "read_file",
                serde_json::json!({"path": format!("{index}.txt")}),
            );
            messages.push(Message::assistant(
                format!(
                    "Called the read tool for the {index} fixture, inspected the returned rows against the recorded expectations, and kept the call paired with its result so the retained boundary never splits the two messages apart. The pass also compared the estimated size with the configured threshold, confirmed the single-turn tool loop still preserves the initial request ahead of the summary, and left the remaining review notes beside the reproduction command. The call kept its identifier through the store round trip, which lets the later boundary search find the owning assistant message without scanning the whole transcript."
                ),
                None,
                vec![call.clone()],
            ));
            messages.push(Message::tool_result(
                call.id.clone(),
                call.name.clone(),
                format!(
                    "Tool output {index}: the read returned the expected rows for the fixture, the delimiter handling matched the documented behavior, and the trailing notes recorded the observed line count for the next comparison. The result also confirmed that the paired call keeps its identifier through the compaction pass, that the retained boundary leaves the final pair untouched, and that the earlier pairs are folded into the summary once the threshold is crossed. The returned rows kept their original ordering, so the recorded expectations from the earlier session still apply without any reordering step."
                ),
            ));
        }
        let compressor = ContextCompressor::new(hermes_core::CompressionConfig {
            enabled: true,
            threshold_pct: 1,
            keep_recent_turns: 1,
            prepare_ahead: true,
            model: None,
            post_tool_compaction: "cost-aware".to_owned(),
        });
        let outcome = compressor.compress_deterministic(&messages, 1);
        assert!(outcome.compressed);
        assert_eq!(outcome.messages[0], messages[0]);
        assert_eq!(outcome.messages[1].role, Role::User);
        assert!(
            outcome.messages[1]
                .content
                .starts_with("INITIAL USER PROMPT")
        );
        assert!(outcome.messages[1].content.contains("<compressed_context>"));
        assert_alternation(&outcome.messages);
        assert_eq!(
            &outcome.messages[outcome.messages.len() - 2..],
            &messages[messages.len() - 2..]
        );
        for (index, message) in outcome.messages.iter().enumerate() {
            for call in &message.tool_calls {
                assert!(
                    outcome.messages[index + 1..].iter().any(|candidate| {
                        candidate.role == Role::Tool
                            && candidate.tool_call_id.as_deref() == Some(call.id.as_str())
                    }),
                    "tool call {} was split from its result",
                    call.id
                );
            }
        }
    }

    #[tokio::test]
    async fn approval_request_emits_live_event() {
        let (tool, _) = counting_tool("write_file", "filesystem", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![
            ApprovalChoice::ApproveOnce,
        ]));
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-approval",
                    "write_file",
                    serde_json::json!({"path": "x", "content": "y"}),
                )),
                final_response("approved"),
            ],
            vec![tool as Arc<dyn Tool>],
            handler,
        );
        let session = harness.agent.new_session("Approval event", "cli").unwrap();
        let mut receiver = harness.agent.subscribe();
        harness
            .agent
            .run_turn(&session.id, "write", watch::channel(false).1)
            .await
            .unwrap();
        let events = drain_events(&mut receiver);
        let requested = events
            .iter()
            .find_map(|event| match event {
                AgentEvent::ApprovalRequested {
                    call_id,
                    tool,
                    command_preview,
                    risk,
                    reason,
                    ..
                } => Some((
                    call_id.clone(),
                    tool.clone(),
                    command_preview.clone(),
                    risk.clone(),
                    reason.clone(),
                )),
                _ => None,
            })
            .unwrap();
        assert_eq!(requested.0, "call-approval");
        assert_eq!(requested.1, "write_file");
        assert!(!requested.2.is_empty());
        assert_eq!(requested.3, "medium");
        assert!(!requested.4.is_empty());
    }

    #[tokio::test]
    async fn approve_session_is_isolated_between_sessions() {
        let (tool, calls) = counting_tool("terminal", "terminal", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![
            ApprovalChoice::ApproveSession,
        ]));
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-a",
                    "terminal",
                    serde_json::json!({"command": "mkdir build"}),
                )),
                final_response("first"),
                tool_response(tool_call(
                    "call-b",
                    "terminal",
                    serde_json::json!({"command": "mkdir build"}),
                )),
                final_response("second"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::clone(&handler) as Arc<dyn ApprovalHandler>,
        );
        let first = harness.agent.new_session("First", "cli").unwrap();
        let second = harness.agent.new_session("Second", "cli").unwrap();
        harness
            .agent
            .run_turn(&first.id, "one", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        harness
            .agent
            .run_turn(&second.id, "two", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(handler.calls(), 2);
    }

    #[tokio::test]
    async fn steer_session_is_isolated_between_sessions() {
        let (tool, _) = counting_tool("read_file", "filesystem", false);
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-steer",
                    "read_file",
                    serde_json::json!({"path": "x"}),
                )),
                final_response("first complete"),
                final_response("second before steer"),
                final_response("second after steer"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let first = harness.agent.new_session("First steer", "cli").unwrap();
        let second = harness.agent.new_session("Second steer", "cli").unwrap();
        harness
            .agent
            .steer_session(&second.id, "SECOND-SESSION-ONLY STEER");
        harness
            .agent
            .run_turn(&first.id, "one", watch::channel(false).1)
            .await
            .unwrap();
        assert!(
            !harness
                .store
                .load_messages(&first.id)
                .unwrap()
                .iter()
                .any(|message| message.content.contains("SECOND-SESSION-ONLY STEER"))
        );
        harness
            .agent
            .run_turn(&second.id, "two", watch::channel(false).1)
            .await
            .unwrap();
        assert!(
            harness
                .store
                .load_messages(&second.id)
                .unwrap()
                .iter()
                .any(|message| message.content.contains("SECOND-SESSION-ONLY STEER"))
        );
    }

    #[tokio::test]
    async fn mid_batch_cancellation_preserves_tool_call_pairing() {
        let calls = vec![
            tool_call(
                "call-pending-1",
                "pending_tool",
                serde_json::json!({"step": 1}),
            ),
            tool_call(
                "call-pending-2",
                "pending_tool",
                serde_json::json!({"step": 2}),
            ),
        ];
        let response = ChatResponse {
            message: Message::assistant("", None, calls),
            usage: TokenUsage::default(),
            finish_reason: "tool_calls".to_owned(),
            model: "mock-model".to_owned(),
        };
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![response],
            vec![Arc::new(PendingTool) as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let session = harness
            .agent
            .new_session("Cancellation pairing", "cli")
            .unwrap();
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let mut receiver = harness.agent.subscribe();
        let agent = Arc::clone(&harness.agent);
        let session_id = session.id.clone();
        let turn =
            tokio::spawn(async move { agent.run_turn(&session_id, "start", cancel_rx).await });
        timeout(Duration::from_secs(2), async {
            loop {
                match receiver.recv().await {
                    Ok(AgentEvent::ToolStarted { call_id, .. }) if call_id == "call-pending-1" => {
                        break;
                    }
                    Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
        })
        .await
        .unwrap();
        cancel_tx.send(true).unwrap();
        let error = turn.await.unwrap().unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)));
        let messages = harness.store.load_messages(&session.id).unwrap();
        let assistant_index = messages
            .iter()
            .position(|message| message.tool_calls.len() == 2)
            .unwrap();
        assert_eq!(messages[assistant_index].tool_calls[0].id, "call-pending-1");
        assert_eq!(messages[assistant_index].tool_calls[1].id, "call-pending-2");
        assert_eq!(messages[assistant_index + 1].role, Role::Tool);
        assert_eq!(
            messages[assistant_index + 1].tool_call_id.as_deref(),
            Some("call-pending-1")
        );
        assert_eq!(messages[assistant_index + 2].role, Role::Tool);
        assert_eq!(
            messages[assistant_index + 2].tool_call_id.as_deref(),
            Some("call-pending-2")
        );
        let events = drain_events(&mut receiver);
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::TurnFailed { session_id, .. } if session_id == &session.id
        )));
        assert_alternation(&messages);
    }

    #[test]
    fn recursive_trajectory_redaction_preserves_valid_json() {
        let secret = "quoted\"value\\with\nnewline";
        let mut secrets = SecretScope::in_memory();
        secrets.set("TOKEN", secret).unwrap();
        let directory = tempdir().unwrap();
        let writer = TrajectoryWriter::new(directory.path().join("trajectories"));
        let call = tool_call(
            "call-redact",
            "read_file",
            serde_json::json!({"nested": {"value": secret}, secret: "adjacent"}),
        );
        let messages = vec![
            Message::system("system"),
            Message::user(format!("leak {secret}")),
            Message::assistant("", None, vec![call]),
        ];
        let turn = TrajectoryTurn::new(
            SessionId("redaction".to_owned()),
            1,
            false,
            TokenUsage::default(),
            format!("final {secret}"),
            messages,
        );
        let path = writer.write(&turn, &secrets).unwrap();
        let raw = fs::read_to_string(path).unwrap();
        assert!(!raw.contains(secret));
        assert!(raw.contains("[REDACTED]"));
        let parsed: Value = serde_json::from_str(&raw).unwrap();
        assert!(parsed["messages"].is_array());
    }

    #[tokio::test]
    async fn runtime_model_switch_changes_chat_request_model() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("model switched")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        harness.agent.set_model("runtime-model").unwrap();
        assert_eq!(harness.agent.current_model(), "runtime-model");
        let session = harness.agent.new_session("Model", "cli").unwrap();
        harness
            .agent
            .run_turn(&session.id, "hello", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(
            harness.provider.recorded_requests()[0].model,
            "runtime-model"
        );
    }

    #[tokio::test]
    async fn llm_delegate_task_runs_a_real_subagent() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-delegate",
                    "delegate_task",
                    serde_json::json!({"task": "inspect the child transcript", "role": "researcher"}),
                )),
                final_response("child result"),
                final_response("parent done"),
            ],
            vec![Arc::new(DelegateTaskTool::new()) as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
        );
        let parent = harness.agent.new_session("Delegation", "cli").unwrap();
        let outcome = harness
            .agent
            .run_turn(&parent.id, "delegate", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(outcome.final_response, "parent done");
        let children = harness.store.list_child_sessions(&parent.id).unwrap();
        assert_eq!(children.len(), 1);
        let messages = harness.store.load_messages(&parent.id).unwrap();
        assert!(messages.iter().any(|message| {
            message.role == Role::Tool && message.content.contains("child result")
        }));
    }

    #[tokio::test]
    async fn llm_delegate_task_redacts_scoped_secrets_from_subagent_summary() {
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("CUSTOM_API_TOKEN", "opaque-scoped-secret-value-98765")
            .unwrap();
        let harness = TestHarness::with_secrets(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-delegate",
                    "delegate_task",
                    serde_json::json!({"task": "inspect the child transcript", "role": "researcher"}),
                )),
                final_response(&format!(
                    "child saw {}opaque-scoped-secret-value-98765{}",
                    "x".repeat(2_542),
                    "y".repeat(2_500),
                )),
                final_response("parent done"),
            ],
            vec![Arc::new(DelegateTaskTool::new()) as Arc<dyn Tool>],
            Arc::new(AllowAllApprovalHandler),
            secrets,
        );
        let parent = harness.agent.new_session("Delegation", "cli").unwrap();
        let outcome = harness
            .agent
            .run_turn(&parent.id, "delegate", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(outcome.final_response, "parent done");
        let children = harness.store.list_child_sessions(&parent.id).unwrap();
        assert_eq!(children.len(), 1);
        let messages = harness.store.load_messages(&parent.id).unwrap();
        let tool_message = messages
            .iter()
            .find(|message| message.role == Role::Tool && message.content.contains("child saw"))
            .unwrap();
        assert!(tool_message.content.contains("[REDACTED]"));
        assert!(
            !tool_message
                .content
                .contains("opaque-scoped-secret-value-98765")
        );
        // Placed across the 4_000-char head_cut (2_568) so reverting engine.rs
        // to run_subagent(..., None) would leave an unredacted prefix slice.
        assert!(!tool_message.content.contains("opaque-scoped-"));
        assert!(!tool_message.content.contains("-value-98765"));
    }

    #[tokio::test]
    async fn session_event_subscriptions_do_not_bleed_across_sessions() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("reply-alpha"), final_response("reply-beta")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let alpha = harness.agent.new_session("Alpha", "ws").unwrap();
        let beta = harness.agent.new_session("Beta", "ws").unwrap();
        let mut rx_alpha = harness.agent.subscribe_session(alpha.id.clone());
        let mut rx_beta = harness.agent.subscribe_session(beta.id.clone());

        harness
            .agent
            .run_turn(&alpha.id, "from alpha", watch::channel(false).1)
            .await
            .unwrap();
        harness
            .agent
            .run_turn(&beta.id, "from beta", watch::channel(false).1)
            .await
            .unwrap();

        let mut alpha_events = Vec::new();
        while let Ok(event) = rx_alpha.try_recv() {
            alpha_events.push(event);
        }
        let mut beta_events = Vec::new();
        while let Ok(event) = rx_beta.try_recv() {
            beta_events.push(event);
        }

        assert!(alpha_events.iter().any(|event| matches!(
            event,
            AgentEvent::TurnCompleted { session_id, final_response, .. }
                if session_id == &alpha.id && final_response == "reply-alpha"
        )));
        assert!(!alpha_events.iter().any(|event| matches!(
            event,
            AgentEvent::TurnStarted { session_id, .. }
                | AgentEvent::TurnCompleted { session_id, .. }
                | AgentEvent::TurnFailed { session_id, .. }
                if session_id == &beta.id
        )));
        assert!(!alpha_events.iter().any(|event| matches!(
            event,
            AgentEvent::TextDelta { delta } if delta.contains("reply-beta")
        )));

        assert!(beta_events.iter().any(|event| matches!(
            event,
            AgentEvent::TurnCompleted { session_id, final_response, .. }
                if session_id == &beta.id && final_response == "reply-beta"
        )));
        assert!(!beta_events.iter().any(|event| matches!(
            event,
            AgentEvent::TurnStarted { session_id, .. }
                | AgentEvent::TurnCompleted { session_id, .. }
                | AgentEvent::TurnFailed { session_id, .. }
                if session_id == &alpha.id
        )));
    }

    #[test]
    fn compression_with_preserve_initial_user_keeps_strict_role_alternation() {
        let compressor = ContextCompressor::new(hermes_core::CompressionConfig {
            enabled: true,
            threshold_pct: 10,
            keep_recent_turns: 1,
            prepare_ahead: true,
            model: None,
            post_tool_compaction: "cost-aware".to_owned(),
        });
        let call = tool_call("call-c1", "read_file", serde_json::json!({"path": "a"}));
        let messages = vec![
            Message::system("SYSTEM"),
            Message::user(
                "Original task: exercise the compaction path that preserves the initial user request inside a single user turn so providers requiring strict role alternation never observe adjacent user messages. The request listed the fixtures that must keep passing, asked for the existing helper signatures to remain stable, and recorded the expected output for each fixture so later passes can compare results without rerunning the full suite. It also noted that the retained request must stay ahead of the compressed summary, and that the tool pair in the middle of the transcript must never be split by the retained boundary. The task closed with a reminder that the compacted transcript keeps the system prompt untouched and the recent turns verbatim, which keeps the provider request valid across the whole loop.",
            ),
            Message::assistant(
                "Step one: read the fixture that drives the tool loop, compared the recorded token stream with the expected output, and recorded the delimiter that still diverges from the documented behavior. Updated the reproduction notes with the exact command and the relevant crate paths so the next attempt starts from the same state, confirmed the helper signatures stayed unchanged, and left the remaining warnings documented beside the fixture for the next reviewer to inspect. The step also confirmed that the tool call stays paired with its result across the store round trip, which keeps the later compaction boundary honest when it searches for the owning assistant message.",
                None,
                vec![call.clone()],
            ),
            Message::tool_result(
                call.id,
                call.name,
                "Tool output: the read returned the fixture contents with the expected header, the divergent delimiter appeared exactly where the earlier review recorded it, and the trailing notes matched the reproduction command from the previous pass. The output also listed the nearby fixtures that share the same delimiter, which keeps the comparison fair when the next pass reruns the focused set, and it closed with the observed line count for a quick sanity check. The returned rows kept their original ordering, so the recorded expectations from the earlier session still apply without any reordering step.",
            ),
            Message::assistant(
                "Step two: applied the documented fix to the divergent delimiter, reran the focused fixture set, and confirmed the rendered output now matches the recorded expectations byte for byte. Updated the remaining reproduction notes, kept the helper signatures unchanged, and left the open questions beside the fixture so the reviewer can compare the before and after states without rerunning the earlier passes. The step also recorded the observed message counts for the compacted transcript, confirmed the estimated size strictly drops across the pass, and closed the loop on the delimiter review.",
                None,
                Vec::new(),
            ),
            Message::user("follow up"),
            Message::assistant("final step", None, Vec::new()),
        ];
        let outcome = compressor.compress_deterministic(&messages, 1);
        assert!(outcome.compressed);
        assert_alternation(&outcome.messages);
        for pair in outcome.messages.windows(2) {
            assert!(
                !(pair[0].role == Role::User && pair[1].role == Role::User),
                "compression must never produce adjacent User messages"
            );
        }
    }

    #[tokio::test]
    async fn outer_turn_trace_is_isolated_across_sessions_and_owned_by_outer_guard() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("nested-b"), final_response("parent-a")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let session_a = harness.agent.new_session("Parent", "cli").unwrap();
        let session_b = harness.agent.new_session("Other", "cli").unwrap();

        let guard = hermes_providers::diagnostics::TurnTraceGuard::new(session_a.id.to_string());
        let outer = guard.trace();
        hermes_providers::diagnostics::scope_turn_trace(outer.clone(), async {
            // A nested call for a different session must not hijack or finish outer's trace.
            let nested = harness
                .agent
                .run_turn(&session_b.id, "other session", watch::channel(false).1)
                .await
                .unwrap();
            assert_eq!(nested.final_response, "nested-b");
            assert!(outer.is_active());

            // Same-session call adopts outer without finishing it prematurely.
            let parent = harness
                .agent
                .run_turn(&session_a.id, "parent session", watch::channel(false).1)
                .await
                .unwrap();
            assert_eq!(parent.final_response, "parent-a");
            assert!(outer.is_active());
        })
        .await;
        drop(guard);
        assert!(!outer.is_active());
    }

    struct LeakyTool {
        result: Mutex<Option<HermesResult<ToolResult>>>,
    }

    #[async_trait::async_trait]
    impl Tool for LeakyTool {
        #[allow(clippy::unnecessary_literal_bound)]
        fn name(&self) -> &str {
            "leaky_read"
        }

        #[allow(clippy::unnecessary_literal_bound)]
        fn description(&self) -> &str {
            "Returns a scripted tool result for redaction testing."
        }

        #[allow(clippy::unnecessary_literal_bound)]
        fn toolset(&self) -> &str {
            "test"
        }

        fn parameters_schema(&self) -> Value {
            serde_json::json!({"type": "object"})
        }

        async fn execute(&self, _args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
            self.result
                .lock()
                .unwrap()
                .take()
                .unwrap_or_else(|| Ok(ToolResult::ok("empty")))
        }
    }

    struct RecordingInterceptor {
        seen: Arc<Mutex<Vec<ToolResult>>>,
    }

    #[async_trait::async_trait]
    impl ToolInterceptor for RecordingInterceptor {
        async fn after_tool_call(
            &self,
            _call: &ToolCall,
            result: &ToolResult,
            _session_id: &SessionId,
        ) {
            self.seen.lock().unwrap().push(result.clone());
        }
    }

    #[tokio::test]
    async fn hr02_steer_and_subscriber_caps_pruning_and_session_eviction() {
        use crate::engine::{
            MAX_SESSION_SUBSCRIBERS_PER_SESSION, MAX_STEERING_BYTES, MAX_STEERING_PER_SESSION,
            MAX_STEERING_SESSIONS,
        };

        let (tool, calls) = counting_tool("custom_tool", "test", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![
            ApprovalChoice::ApproveSession,
            ApprovalChoice::ApproveOnce,
        ]));
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call("c1", "custom_tool", serde_json::json!({}))),
                final_response("first"),
                tool_response(tool_call("c2", "custom_tool", serde_json::json!({}))),
                final_response("second"),
            ],
            vec![tool as Arc<dyn Tool>],
            Arc::clone(&handler) as Arc<dyn ApprovalHandler>,
        );
        let s0 = harness.agent.new_session("S0", "ws").unwrap().id;
        assert!(harness.agent.try_steer_session(&s0, "   ").is_err());
        assert!(
            harness
                .agent
                .try_steer_session(&s0, "x".repeat(MAX_STEERING_BYTES + 1))
                .is_err()
        );
        for i in 0..MAX_STEERING_PER_SESSION {
            harness
                .agent
                .try_steer_session(&s0, format!("msg-{i}"))
                .unwrap();
        }
        assert!(harness.agent.try_steer_session(&s0, "overflow").is_err());
        for i in 1..MAX_STEERING_SESSIONS {
            harness
                .agent
                .try_steer_session(&SessionId(format!("s-{i}")), "ok")
                .unwrap();
        }
        assert!(
            harness
                .agent
                .try_steer_session(&SessionId("s-overflow".to_owned()), "nope")
                .is_err()
        );

        // Global steer queue is also bounded.
        for i in 0..=MAX_STEERING_PER_SESSION {
            harness.agent.steer(format!("global-{i}"));
        }
        let s1 = SessionId("s-1".to_owned());
        assert_eq!(
            harness.agent.drain_steers_for(&s1).len(),
            MAX_STEERING_PER_SESSION + 1
        );

        // Record session approval + subscriber on s0, then delete_session evicts all state.
        let mut s0_rx = harness.agent.subscribe_session(s0.clone());
        harness
            .agent
            .run_turn(&s0, "run 1", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(handler.calls(), 1);
        assert!(harness.agent.delete_session(&s0).unwrap());
        assert!(harness.agent.drain_steers_for(&s0).is_empty());
        while s0_rx.try_recv().is_ok() {}
        assert!(s0_rx.recv().await.is_none());
        let recreated = harness.agent.ensure_session(&s0, "ws").unwrap().id;
        harness
            .agent
            .run_turn(&recreated, "run 2", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(handler.calls(), 2);
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        // Per-session subscriber cap prunes closed receivers and drops overflow events without blocking.
        let sub_id = SessionId("sub-cap".to_owned());
        let mut live = Vec::new();
        for _ in 0..MAX_SESSION_SUBSCRIBERS_PER_SESSION {
            live.push(harness.agent.try_subscribe_session(sub_id.clone()).unwrap());
        }
        assert!(harness.agent.try_subscribe_session(sub_id.clone()).is_err());
        let mut rejected_rx = harness.agent.subscribe_session(sub_id.clone());
        assert!(rejected_rx.recv().await.is_none());
        let _ = live.pop();
        let mut admitted = harness.agent.try_subscribe_session(sub_id.clone()).unwrap();
        for i in 0..300 {
            harness.agent.emit_for_session(
                &sub_id,
                AgentEvent::TextDelta {
                    delta: format!("d{i}"),
                },
            );
        }
        let mut count = 0_usize;
        while admitted.try_recv().is_ok() {
            count += 1;
        }
        assert_eq!(count, 256);
    }

    #[tokio::test]
    async fn hr11_approve_session_browser_evaluate_and_commandless_terminal_are_oneshot() {
        // ApproveSession on `browser` `evaluate` must NOT blanket-approve `browser` `navigate`.
        assert_dynamic_execution_needs_approval_for_every_payload(
            "browser",
            serde_json::json!({"action": "evaluate", "expression": "1 + 1"}),
            serde_json::json!({"action": "navigate", "url": "https://example.invalid"}),
        )
        .await;
        // ApproveSession on commandless or whitespace-only `terminal` must NOT insert `^terminal\b`.
        assert_dynamic_execution_needs_approval_for_every_payload(
            "terminal",
            serde_json::json!({"action": "status"}),
            serde_json::json!({"command": "terminal --version"}),
        )
        .await;
        assert_dynamic_execution_needs_approval_for_every_payload(
            "terminal",
            serde_json::json!({"command": "   "}),
            serde_json::json!({"command": "terminal --help"}),
        )
        .await;
    }

    #[tokio::test]
    async fn hr13_trajectory_write_failure_preserves_completed_turn() {
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![final_response("preserved response on disk error")],
            Vec::new(),
            Arc::new(AllowAllApprovalHandler),
        );
        let blocker = harness.home.root().join("not-a-directory");
        fs::write(&blocker, b"file").unwrap();
        harness
            .agent
            .set_trajectory_writer(Some(TrajectoryWriter::new(blocker)));
        let session = harness.agent.new_session("TrajFail", "cli").unwrap();
        let outcome = harness
            .agent
            .run_turn(&session.id, "hello", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(outcome.final_response, "preserved response on disk error");
        let messages = harness.store.load_messages(&session.id).unwrap();
        assert!(messages.iter().any(|m| {
            m.role == Role::Assistant && m.content == "preserved response on disk error"
        }));
    }

    #[tokio::test]
    async fn hr14_after_tool_call_receives_redacted_output_and_metadata() {
        let dir = tempdir().unwrap();
        let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = dir.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let mut secrets = SecretScope::in_memory();
        let secret = "super-secret-xyz-987654";
        secrets.set("CUSTOM_API_SECRET", secret).unwrap();
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(LeakyTool {
            result: Mutex::new(Some(Err(HermesError::Tool(format!(
                "boom {secret} sk-ant-api03-1234567890abcdef1234567890abcdef"
            ))))),
        }));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let provider: Arc<dyn LlmProvider> = Arc::new(MockProvider::new(vec![
            tool_response(tool_call("c1", "leaky_read", serde_json::json!({}))),
            final_response("done"),
        ]));
        let agent = AIAgent::new(
            AgentConfig {
                config: base_config(),
                context_window: 128_000,
                workspace_root: workspace.clone(),
                home: home.clone(),
            },
            provider,
            Arc::new(registry),
            Arc::new(StateStore::open_in_memory().unwrap()),
            Arc::new(SkillManager::new(&home, Vec::new())),
            Arc::new(secrets),
            Arc::new(AllowAllApprovalHandler),
            Arc::new(TestTerminal),
            Arc::new(BackgroundProcessRegistry::new(&workspace)),
            vec![Arc::new(RecordingInterceptor {
                seen: Arc::clone(&seen),
            })],
        )
        .unwrap();
        let session = agent.new_session("Redact", "cli").unwrap();
        agent
            .run_turn(&session.id, "go", watch::channel(false).1)
            .await
            .unwrap();
        let recorded = seen.lock().unwrap().clone();
        assert_eq!(recorded.len(), 1);
        assert!(recorded[0].is_error);
        assert!(
            !recorded[0].output.contains(secret),
            "{}",
            recorded[0].output
        );
        assert!(
            !recorded[0].output.contains("sk-ant-api03-"),
            "{}",
            recorded[0].output
        );
        assert!(recorded[0].output.contains("[REDACTED]"));
        drop(recorded);
        // Verify `Ok(ToolResult)` metadata with sensitive keys is also redacted while keeping counters.
        let mut meta = serde_json::json!({
            "password": "hunter2-secret",
            "note": secret,
            "token_count": "42",
        });
        let dir2 = tempdir().unwrap();
        let home2 = HermesHome::new(dir2.path().join("home"), "default").unwrap();
        home2.ensure_layout().unwrap();
        let ws2 = dir2.path().join("workspace");
        fs::create_dir_all(&ws2).unwrap();
        let mut secrets2 = SecretScope::in_memory();
        secrets2.set("CUSTOM_API_SECRET", secret).unwrap();
        let mut registry2 = ToolRegistry::new();
        registry2.register(Arc::new(LeakyTool {
            result: Mutex::new(Some(Ok(ToolResult {
                output: format!("ok {secret}"),
                is_error: false,
                metadata: std::mem::take(&mut meta),
            }))),
        }));
        let seen2 = Arc::new(Mutex::new(Vec::new()));
        let provider2: Arc<dyn LlmProvider> = Arc::new(MockProvider::new(vec![
            tool_response(tool_call("c2", "leaky_read", serde_json::json!({}))),
            final_response("done2"),
        ]));
        let agent2 = AIAgent::new(
            AgentConfig {
                config: base_config(),
                context_window: 128_000,
                workspace_root: ws2.clone(),
                home: home2.clone(),
            },
            provider2,
            Arc::new(registry2),
            Arc::new(StateStore::open_in_memory().unwrap()),
            Arc::new(SkillManager::new(&home2, Vec::new())),
            Arc::new(secrets2),
            Arc::new(AllowAllApprovalHandler),
            Arc::new(TestTerminal),
            Arc::new(BackgroundProcessRegistry::new(&ws2)),
            vec![Arc::new(RecordingInterceptor {
                seen: Arc::clone(&seen2),
            })],
        )
        .unwrap();
        let s2 = agent2.new_session("Redact2", "cli").unwrap();
        agent2
            .run_turn(&s2.id, "go2", watch::channel(false).1)
            .await
            .unwrap();
        let second_recorded = seen2.lock().unwrap();
        assert_eq!(second_recorded.len(), 1);
        assert!(!second_recorded[0].output.contains(secret));
        assert_eq!(second_recorded[0].metadata["password"], "[REDACTED]");
        assert_eq!(second_recorded[0].metadata["note"], "[REDACTED]");
        assert_eq!(second_recorded[0].metadata["token_count"], "42");
    }

    #[tokio::test]
    async fn hs5_02_approve_session_on_write_file_does_not_allow_terminal_commands() {
        let (write_tool, write_calls) = counting_tool("write_file", "filesystem", false);
        let (terminal_tool, terminal_calls) = counting_tool("terminal", "terminal", false);
        let handler = Arc::new(ScriptedApprovalHandler::new(vec![
            ApprovalChoice::ApproveSession,
        ]));
        let harness = TestHarness::new(
            base_config(),
            128_000,
            vec![
                tool_response(tool_call(
                    "call-1",
                    "write_file",
                    serde_json::json!({"path": "a.txt", "content": "one"}),
                )),
                final_response("first"),
                tool_response(tool_call(
                    "call-2",
                    "write_file",
                    serde_json::json!({"path": "b.txt", "content": "two"}),
                )),
                final_response("second"),
                tool_response(tool_call(
                    "call-3",
                    "terminal",
                    serde_json::json!({"command": "write_file; id"}),
                )),
                final_response("third"),
                tool_response(tool_call(
                    "call-4",
                    "terminal",
                    serde_json::json!({"command": "write_file; python3 -c 'print(1)'"}),
                )),
                final_response("fourth"),
            ],
            vec![write_tool as Arc<dyn Tool>, terminal_tool as Arc<dyn Tool>],
            Arc::clone(&handler) as Arc<dyn ApprovalHandler>,
        );
        let session = harness
            .agent
            .new_session("HS5-02 session scoping", "cli")
            .unwrap();
        for input in ["one", "two", "three", "four"] {
            harness
                .agent
                .run_turn(&session.id, input, watch::channel(false).1)
                .await
                .unwrap();
        }
        assert_eq!(write_calls.load(Ordering::SeqCst), 2);
        assert_eq!(terminal_calls.load(Ordering::SeqCst), 0);
        assert_eq!(handler.calls(), 3);
    }
}
