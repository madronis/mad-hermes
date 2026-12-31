//! Pure transcript compaction primitives.

#![forbid(unsafe_code)]

pub mod attempt;
pub mod background_reviews_and_prompts;
pub mod cut_plan;
pub mod decision;
pub mod facts;
pub mod guard;
pub mod host_views;
pub mod inflight_turn;
pub mod mid_turn_replay;
pub mod overflow_deferral;
pub mod persistence;
pub mod phase2_foundation;
pub mod policy;
pub mod prepared_freshness;
pub mod route_plan;
pub mod row_kinds;
pub mod session;
pub mod session_search_and_recovery_gate;
pub mod skills;
pub mod transient_outage;
pub mod uncertain_writes_and_codex_ctx;
pub mod unread_subagent_verbatim;

pub use attempt::{
    ARCHIVE_LIST_HEADING, ARCHIVE_LIST_MAX_CHARS, BoundedSummaryInput, CONVERSATION_END,
    CONVERSATION_START, CallKey, CompactionSpan, FALLBACK_SUMMARY_MAX_CHARS, FrozenRows,
    INTERNAL_CONTEXT_LEAD, LEGACY_SAMPLED_INPUT_SLICES, NO_RESULT, RESULT_NOT_SHOWN,
    SAMPLED_INPUT_SLICES, SUMMARY_INPUT_MAX_CHARS, SUMMARY_OUTPUT_TOKEN_MULTIPLE, SampledRecord,
    SampledSlice, SampledSummaryInput, SummaryInputCoverage, TYPED_TURNS_POINTER,
    archive_refs_from_summary, bound_summary_input, bound_summary_output, bounded_archive_list,
    call_arguments, calls_by_result, coerce_tool_name, is_text_only_content, missing_archive_refs,
    nearest_tool_calls, ordered_archive_refs, records_elided_marker, restore_frozen_rows,
    sample_summary_records, sampled_input_slices, signed_replay_span, strip_archive_list,
    summary_output_cap, summary_turns_input_cap, typed_summary_messages,
};
pub use background_reviews_and_prompts::{
    BackgroundReviewLifecycle, ContextFileDecodeError, GoalJudgeCall, GoalJudgeRuntime,
    GoalRouteError, ReviewCancellation, ReviewCompletion, ReviewScope, ReviewStartRefusal,
    RuntimeMutationFence, SessionLineage, SessionListRow, SessionRoute, decode_context_file,
    listed_fence_is_current, project_compression_tip, project_session_page, read_context_file,
    run_goal_judgment,
};
pub use cut_plan::{
    CutWindow, align_boundary_backward, align_boundary_forward, find_last_assistant,
    find_last_assistant_idx, find_last_user_idx, has_scaffolding_flag, is_real_user_turn,
    is_user_role_scaffolding, real_user_indices_desc, reply_turn_start_candidates,
    sanitize_replay_history, sanitize_tool_pairs, strip_dangling_tool_call_tail,
    strip_interrupted_tool_tails, walk_tail_budget,
};
pub use decision::{
    COMPRESSION_DEFERRED_REASON_KEY, COMPRESSION_DEFERRED_RESULT_KEY, MAX_COMPACTION_WAITS,
    TRANSIENT_BLOCK_DEFERRAL, compression_deferral_reason, resume_after_compression_deferral,
};
pub use facts::{
    CompactionEventFact, CompactionEventKind, CompactionOutcomeFact, CompactionOutcomeKind,
    CompactionStatusKind, CompactionStatusUpdate, ContextSnapshotFact,
};
pub use guard::{
    Guard, GuardDecision, GuardSnapshot, INEFFECTIVE_BREAKER_STRIKES, RAPID_REFILL_REASON, Trigger,
    TriggerClass, block_reason, evaluate_local, is_tripped, trigger_class,
};
pub use inflight_turn::{
    ABSORBED_MESSAGE_UIDS_METADATA_KEY, API_CONTENT_METADATA_KEY, INFLIGHT_TASK_REPLAY_HEADER,
    INFLIGHT_TASK_RESTATEMENT_METADATA_KEY, LiveCopyDrop, MODEL_ONLY_DISPLAY_METADATA_KEY,
    STEER_MARKER_CLOSE, STEER_MARKER_LEAD, SUMMARY_END_MARKER, TurnRequests, closes_turn,
    drop_live_copies, find_inflight_turn_requests, find_inflight_user_task, inflight_turn_requests,
    insert_after_end_marker, is_steer_request, model_text_sidecar, request_units,
    requests_after_summary, restate_inflight_turn_requests, row_model_text, standalone_restatement,
    steer_block, turn_request_text,
};
pub use overflow_deferral::{
    BlockKind, CompactionAction, CompactionDecision, CompactionGuard, CompactionSnapshot,
    CompactionStrategy as OverflowCompactionStrategy, ContextReduction, CooldownResendVerdict,
    LOCK_SIGNAL, OVERFLOW_DEFERRAL_CAP, OverflowDeferral, OverflowDeferralState, OverflowPolicy,
    OverflowPreflight, OverflowRequest, PreparedPassFacts, PreparedPassWait, RepeatedReadGuard,
    SessionStamp, UNREAD_ROWS_REASON, block_kind, cooldown_block_reason,
    defer_for_running_prepared, evaluate_compaction_decision, self_clearing, settled_block_reason,
    should_reset_repeated_reads,
};
pub use persistence::{
    PersistedCompactionState, adopted_history_dropped_reads, release_to_committed_history,
    replay_prefix,
};
pub use policy::{
    CompactionPolicy, CutPlanFact, DEFAULT_IMAGE_COST, FALLBACK_CONTEXT_LENGTH,
    MAX_TAIL_MESSAGE_FLOOR, MIN_CONTEXT, MIN_SUMMARY_TOKENS, MIN_TRIGGER_RATIO,
    ROW_OVERHEAD_TOKENS, SMALL_WINDOW, SMALL_WINDOW_RATIO, SUMMARY_CEILING, TAIL_CAP, TAIL_FLOOR,
    TAIL_MAX_THRESHOLD_FRACTION, TAIL_SHARE, clamp_protect_count, compute_tail_budget,
    compute_threshold, lean_trigger_limit, min_tail_rows, plan_compaction_cut, plan_head_end,
    stated_window, tail_soft_ceiling,
};
pub use route_plan::{
    CODEX_APP_SERVER_API_MODE, CompactionStrategy, ConfirmedWindowBudget, RouteCompactionFacts,
    RouteCompactionPlan, codex_app_server_mode, confirmed_window_budget,
    resolve_route_compaction_plan,
};
pub use row_kinds::{
    RowKind, classify_message, classify_row, is_real_user_message, is_real_user_row,
    is_summary_carrier,
};
pub use session::{
    CompactionEngineAdapter, CompactionOutcome, CompactionReport, CompactionSession, EngineResult,
    MANUAL_MIN_MESSAGES, SUMMARY_FAILURE_COOLDOWN_SECONDS,
};
pub use skills::{
    HISTORICAL_TASK_HEADING, LEAN_RECOVERY_HEADING, LEAN_SESSION_LOG_HEADING, LEAN_TAIL_CAP_TOKENS,
    LEAN_TAIL_FLOOR_TOKENS, LEAN_USER_MESSAGE_MAX_CHARS, LEAN_USER_MESSAGES_BUDGET_CHARS,
    LEAN_USER_MESSAGES_HEADING, MAX_PRUNED_SKILL_MARKERS, PRUNED_SKILLS_SECTION_HEADING,
    SKILL_PRUNE_RECENT_WINDOW, SKILL_PRUNED_MARKER_PREFIX, SkillViewCall,
    TAIL_MAX_CONTEXT_FRACTION, build_recovery_footer, collect_ghosted_skill_names,
    collect_protected_skill_names, dedupe_pruned_skill_markers, extract_pruned_skill_names,
    extract_scaffold_skill_names, ground_and_reinject_pruned_skill_markers,
    ground_historical_task_snapshot, is_demoted_stub, is_skill_view_failed,
    reinject_pruned_skill_markers, skill_pruned_marker, skill_view_call_sites, skill_view_calls,
    skill_view_names_by_call_id,
};
pub use uncertain_writes_and_codex_ctx::{
    BUDGET_REMOVAL_NOTICE, BUNDLED_PERSISTENT_INSTRUCTIONS, CodexPersistentBudget,
    CodexPersistentCatalog, CodexPersistentRequest, CodexPersistentTurnState,
    DUPLICATE_RESULT_STUB, PERSISTENT_CLOSE, PERSISTENT_OPEN, PERSISTENT_REMOVAL_NOTICE,
    PRUNE_MIN_CHARS, REMOVAL_NOTICE, REPLACEMENT_NOTICE, REQUEST_OVERHEAD_TOKENS,
    SALVAGED_RESULT_STUB, apply_codex_persistent_turn, deduplicate_tool_results,
    is_uncertain_write, project_codex_persistent_turn, projected_request_fits,
    projected_request_tokens, salvage_grown_transcript, shorten_lean_tail_result,
    shorten_tool_results, shortened_result, should_wait_for_running_summary,
    tool_calls_by_result_index,
};
