//! Pure transcript compaction primitives.

#![forbid(unsafe_code)]

pub mod cut_plan;
pub mod guard;
pub mod policy;
pub mod row_kinds;
pub mod session;

pub use cut_plan::{
    CutWindow, align_boundary_backward, align_boundary_forward, find_last_assistant,
    find_last_assistant_idx, find_last_user_idx, is_real_user_turn, real_user_indices_desc,
    sanitize_tool_pairs, walk_tail_budget,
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
