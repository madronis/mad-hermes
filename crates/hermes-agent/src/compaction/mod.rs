//! Pure transcript compaction primitives.

#![forbid(unsafe_code)]

pub mod cut_plan;
pub mod guard;
pub mod policy;
pub mod row_kinds;
pub mod session;
pub mod skills;

pub use cut_plan::{
    CutWindow, align_boundary_backward, align_boundary_forward, find_last_assistant,
    find_last_assistant_idx, find_last_user_idx, is_real_user_turn, real_user_indices_desc,
    sanitize_replay_history, sanitize_tool_pairs, strip_dangling_tool_call_tail,
    strip_interrupted_tool_tails, walk_tail_budget,
};
pub use guard::{
    Guard, GuardDecision, GuardSnapshot, INEFFECTIVE_BREAKER_STRIKES, RAPID_REFILL_REASON, Trigger,
    TriggerClass, block_reason, evaluate_local, is_tripped, trigger_class,
};
pub use policy::{
    CompactionPolicy, DEFAULT_IMAGE_COST, FALLBACK_CONTEXT_LENGTH, MIN_CONTEXT, MIN_SUMMARY_TOKENS,
    MIN_TRIGGER_RATIO, SMALL_WINDOW, SMALL_WINDOW_RATIO, SUMMARY_CEILING, TAIL_CAP, TAIL_FLOOR,
    TAIL_SHARE, compute_tail_budget, compute_threshold, stated_window,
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
    LEAN_RECOVERY_HEADING, LEAN_SESSION_LOG_HEADING, LEAN_TAIL_CAP_TOKENS, LEAN_TAIL_FLOOR_TOKENS,
    LEAN_USER_MESSAGE_MAX_CHARS, LEAN_USER_MESSAGES_BUDGET_CHARS, LEAN_USER_MESSAGES_HEADING,
    PRUNED_SKILLS_SECTION_HEADING, SKILL_PRUNE_RECENT_WINDOW, SKILL_PRUNED_MARKER_PREFIX,
    SkillViewCall, TAIL_MAX_CONTEXT_FRACTION, build_recovery_footer, collect_ghosted_skill_names,
    collect_protected_skill_names, extract_pruned_skill_names, extract_scaffold_skill_names,
    is_demoted_stub, is_skill_view_failed, reinject_pruned_skill_markers, skill_pruned_marker,
    skill_view_call_sites, skill_view_calls, skill_view_names_by_call_id,
};
