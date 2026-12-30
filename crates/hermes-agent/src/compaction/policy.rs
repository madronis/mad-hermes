//! Typed compaction policy parsed from `compression.*`, the route window, and
//! provider-stated overflow windows, plus the pure cut planner.
//!
//! The policy is pure: configuration values are parsed once into a
//! [`CompactionPolicy`], and every trigger, tail, and summary decision is a
//! deterministic function of that value. No ambient state or I/O participates.
//! [`plan_compaction_cut`] turns a transcript snapshot plus that policy into a
//! [`CutPlanFact`], the cut's value type.

#![forbid(unsafe_code)]

use std::ops::Range;
use std::sync::OnceLock;

use hermes_core::{HermesError, Message, Role};
use regex::Regex;
use serde_json::Value;

use crate::compaction::attempt::is_text_only_content;
use crate::compaction::cut_plan::{
    align_boundary_backward, align_boundary_forward, find_last_assistant_idx, find_last_user_idx,
    is_real_user_turn, reply_turn_start_candidates, walk_tail_budget,
};

/// Context length used when neither configuration nor the route knows a window.
pub const FALLBACK_CONTEXT_LENGTH: usize = 256_000;
/// Trigger floor for windows large enough to compact above it.
pub const MIN_CONTEXT: usize = 64_000;
/// Windows below this size use [`SMALL_WINDOW_RATIO`].
pub const SMALL_WINDOW: usize = 512_000;
/// Minimum trigger ratio for a small window.
pub const SMALL_WINDOW_RATIO: f64 = 0.75;
/// Trigger never exceeds this share of the effective input window.
pub const MIN_TRIGGER_RATIO: f64 = 0.85;
/// Nominal floor of the verbatim recent-row budget before the trigger share applies.
pub const TAIL_FLOOR: usize = 10_000;
/// Maximum verbatim recent-row budget.
pub const TAIL_CAP: usize = 25_000;
/// Largest share of the window the optional tail rows may claim.
pub const TAIL_SHARE: f64 = 0.20;
/// Minimum summary token target.
pub const MIN_SUMMARY_TOKENS: usize = 2_000;
/// Maximum summary token target.
pub const SUMMARY_CEILING: usize = 10_000;
/// Tokens charged for one picture until provider usage reports a better price.
pub const DEFAULT_IMAGE_COST: usize = 1_500;
/// Hard floor of verbatim recent rows when the budget is exhausted; the full
/// protected-row count would recreate the nothing-compactable large-tool-output case.
pub const MAX_TAIL_MESSAGE_FLOOR: usize = 8;
/// Largest share of the trigger the lean tail may claim.
pub const TAIL_MAX_THRESHOLD_FRACTION: f64 = 0.50;
/// Wire overhead one empty row costs in the tail walk.
pub const ROW_OVERHEAD_TOKENS: usize = 10;

/// Share of the window, in parts per thousand, scaling the tail budget.
const TAIL_WINDOW_PERMILLE: usize = 25;
/// Share of the threshold, in parts per hundred, the tail budget is held to.
const TAIL_THRESHOLD_PERCENT: usize = 50;

/// Lowest provider-stated context window accepted.
const STATED_WINDOW_MIN: usize = 1_024;
/// Highest provider-stated context window accepted.
const STATED_WINDOW_MAX: usize = 10_000_000;
/// Bytes scanned from each end of an oversized error message.
const STATED_SCAN_BYTES: usize = 1_048_576;

/// Provider overflow-error patterns, most specific first.
const STATED_WINDOW_PATTERNS: [&str; 8] = [
    r"max_model_len\s*(?:is\s*)?[:=(]?\s*(\d{4,})",
    r"maximum model length\s*(?:is\s*)?[:=(]?\s*(\d{4,})",
    r"(?:max(?:imum)?|limit)\s*(?:context\s*)?(?:length|size|window)?\s*(?:is|of|:)?\s*(\d{4,})",
    r"context\s*(?:length|size|window)\s*(?:is|of|:)?\s*(\d{4,})",
    r"(\d{4,})\s*(?:token)?\s*(?:context|limit)",
    r">\s*(\d{4,})\s*(?:max|limit|token)",
    r"(\d{4,})\s*(?:max(?:imum)?)\b",
    r"supports?\s+(?:only\s+)?up\s+to\s+(\d{4,})",
];

/// Typed `compression.*`, route window, and output reservation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionPolicy {
    /// Whether automatic compaction is enabled.
    pub enabled: bool,
    /// Full context window before the output reservation.
    pub context_length: usize,
    /// Token count that triggers compaction.
    pub threshold: usize,
    /// Tokens of verbatim recent rows retained.
    pub tail_budget: usize,
    /// Rows kept ahead of the summary until the first compaction.
    pub protect_first_n: usize,
    /// Rows kept after the summary until the first compaction.
    pub protect_last_n: usize,
    /// Compactions attempted per turn.
    pub max_attempts: usize,
    /// Whether a failed summary leaves rows unchanged instead of falling back.
    pub abort_on_failure: bool,
    /// Context window minus the output reservation.
    pub input_window: usize,
    /// Tokens one picture costs on this route.
    pub image_cost: usize,
}

impl CompactionPolicy {
    /// Construct a validated policy from already-resolved values.
    ///
    /// # Errors
    ///
    /// Returns a validation error when an integer floor is violated: a plugin
    /// engine may report a zero window, trigger, budget, or row count, but none
    /// may be negative, `max_attempts` must be at least 1, and `image_cost`
    /// must be at least 1.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        enabled: bool,
        context_length: usize,
        threshold: usize,
        tail_budget: usize,
        protect_first_n: usize,
        protect_last_n: usize,
        max_attempts: usize,
        abort_on_failure: bool,
        input_window: usize,
        image_cost: usize,
    ) -> Result<Self, HermesError> {
        let policy = Self {
            enabled,
            context_length,
            threshold,
            tail_budget,
            protect_first_n,
            protect_last_n,
            max_attempts,
            abort_on_failure,
            input_window,
            image_cost,
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Validate every upstream integer floor and boolean invariant.
    ///
    /// # Errors
    ///
    /// Returns a validation error when `max_attempts` is zero or `image_cost`
    /// is zero. The remaining fields are unsigned or boolean by type, so their
    /// upstream floors hold by construction.
    pub fn validate(&self) -> Result<(), HermesError> {
        if self.max_attempts == 0 {
            return Err(HermesError::Validation(
                "CompactionPolicy.max_attempts must be >= 1".to_owned(),
            ));
        }
        if self.image_cost == 0 {
            return Err(HermesError::Validation(
                "CompactionPolicy.image_cost must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }

    /// Parse `compression.*` over the route and provider-stated windows.
    #[must_use]
    pub fn from_config(
        config: Option<&Value>,
        window: Option<usize>,
        stated: Option<usize>,
        image_cost: Option<usize>,
    ) -> Self {
        let empty = serde_json::Map::new();
        let config = config.and_then(Value::as_object).unwrap_or(&empty);
        let section = config
            .get("compression")
            .and_then(Value::as_object)
            .unwrap_or(&empty);
        let model = config
            .get("model")
            .and_then(Value::as_object)
            .unwrap_or(&empty);
        let agent = config
            .get("agent")
            .and_then(Value::as_object)
            .unwrap_or(&empty);

        let configured_window = parse_int(model.get("context_length"), 0, 1, None);
        let resolved_window = stated
            .filter(|value| *value > 0)
            .or_else(|| (configured_window > 0).then_some(configured_window))
            .or_else(|| window.filter(|value| *value > 0))
            .unwrap_or(FALLBACK_CONTEXT_LENGTH);
        let reserve = parse_int(agent.get("max_tokens"), 0, 0, None);
        let input_window = resolved_window
            .checked_sub(reserve)
            .filter(|value| *value > 0)
            .unwrap_or(resolved_window);
        let mut ratio = parse_float(section.get("threshold"), 0.5, 0.01, 1.0);
        if resolved_window < SMALL_WINDOW {
            ratio = ratio.max(SMALL_WINDOW_RATIO);
        }
        let mut threshold = compute_threshold(input_window, ratio);
        let threshold_cap = parse_int(section.get("threshold_tokens"), 0, 1, None);
        if threshold_cap != 0 {
            threshold = threshold.min(threshold_cap.min(resolved_window));
        }
        let tail_budget = compute_tail_budget(resolved_window, threshold);

        Self {
            enabled: parse_bool(section.get("enabled"), true),
            context_length: resolved_window,
            threshold,
            tail_budget,
            protect_first_n: parse_protected_count(section.get("protect_first_n"), 3),
            protect_last_n: parse_protected_count(section.get("protect_last_n"), 20),
            max_attempts: parse_int(section.get("max_attempts"), 3, 1, Some(10)),
            abort_on_failure: parse_bool(section.get("abort_on_summary_failure"), false),
            input_window,
            image_cost: image_cost.unwrap_or(DEFAULT_IMAGE_COST).max(1),
        }
    }

    /// Optional tail rows may overrun the budget by half, never past a fifth
    /// of the window.
    #[must_use]
    pub fn soft_ceiling(&self) -> usize {
        tail_soft_ceiling(self.tail_budget, self.context_length)
    }

    /// Largest summary target for this window.
    #[must_use]
    pub fn max_summary_tokens(&self) -> usize {
        scaled_tokens(self.context_length, 0.05).min(SUMMARY_CEILING)
    }

    /// Target summary budget for a summarized slice of `input_tokens`.
    #[must_use]
    pub fn summary_budget(&self, input_tokens: usize) -> usize {
        scaled_tokens(input_tokens, 0.20)
            .min(self.max_summary_tokens())
            .max(MIN_SUMMARY_TOKENS)
    }
}

/// Where one transcript snapshot is cut: head `[0, head_end)`, summarized middle
/// `[head_end, tail_start)`, verbatim tail `[tail_start, n_messages)`.
///
/// Pure data with no row references, so a cut decision is inspectable and
/// comparable without borrowing the transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CutPlanFact {
    /// Total transcript row count.
    pub n_messages: usize,
    /// First summarized row index.
    pub head_end: usize,
    /// First verbatim tail row index.
    pub tail_start: usize,
    /// Rows the tail keeps whatever their price.
    pub min_tail: usize,
    /// Token ceiling for optional tail rows.
    pub soft_ceiling: usize,
    /// An oversized active turn was cut mid-turn instead of anchoring its request.
    pub split_active_turn: bool,
}

impl CutPlanFact {
    /// Construct a cut fact, rejecting an out-of-order window.
    ///
    /// # Errors
    ///
    /// Returns a validation error unless `0 <= head_end <= tail_start <= n_messages`.
    pub fn new(
        n_messages: usize,
        head_end: usize,
        tail_start: usize,
        min_tail: usize,
        soft_ceiling: usize,
        split_active_turn: bool,
    ) -> Result<Self, HermesError> {
        let fact = Self {
            n_messages,
            head_end,
            tail_start,
            min_tail,
            soft_ceiling,
            split_active_turn,
        };
        fact.validate()?;
        Ok(fact)
    }

    /// Validate the window ordering invariant.
    ///
    /// # Errors
    ///
    /// Returns a validation error unless `head_end <= tail_start <= n_messages`.
    pub fn validate(&self) -> Result<(), HermesError> {
        if self.head_end > self.tail_start || self.tail_start > self.n_messages {
            return Err(HermesError::Validation(format!(
                "CutPlanFact needs 0 <= head_end <= tail_start <= n_messages, got {}, {}, {}",
                self.head_end, self.tail_start, self.n_messages
            )));
        }
        Ok(())
    }

    /// Half-open range of the summarized middle rows.
    #[must_use]
    pub fn middle_range(&self) -> Range<usize> {
        self.head_end..self.tail_start
    }

    /// Number of summarized middle rows.
    #[must_use]
    pub fn middle_count(&self) -> usize {
        self.tail_start.saturating_sub(self.head_end)
    }

    /// Whether the summarized middle is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tail_start == self.head_end
    }
}

/// First compressible index: the system prompt plus `protect_first_n` rows,
/// pushed past orphan tool results; `len(messages)` when the protected head
/// covers the whole transcript.
#[must_use]
pub fn plan_head_end(messages: &[Message], protect_first_n: usize) -> usize {
    let n = messages.len();
    let system_rows = usize::from(
        messages
            .first()
            .is_some_and(|message| message.role == Role::System),
    );
    let head = system_rows.saturating_add(protect_first_n);
    if head >= n {
        n
    } else {
        align_boundary_forward(messages, head)
    }
}

/// End of the user turn pair that opens at `user_idx`.
fn turn_pair_end(messages: &[Message], user_idx: usize) -> usize {
    let idx = user_idx.saturating_add(1);
    if idx >= messages.len() || messages[idx].role != Role::Assistant {
        return idx;
    }
    align_boundary_forward(messages, idx.saturating_add(1))
}

/// Keep the latest actionable user turn in the tail; when the `head_end + 1`
/// clamp would strand it without its reply, push past the whole turn pair so
/// the completed pair is summarized together.
fn user_anchored_cut(messages: &[Message], cut: usize, head_end: usize) -> usize {
    let Some(last_user) = find_last_user_idx(messages, head_end) else {
        return cut;
    };
    if last_user >= cut {
        return cut;
    }
    let adjusted = last_user.max(head_end.saturating_add(1));
    if adjusted > last_user {
        turn_pair_end(messages, last_user).max(head_end.saturating_add(1))
    } else {
        adjusted
    }
}

/// Keep the latest visible assistant reply in the tail, unless (under
/// `allow_split_turn`) the reply turn's tool-call span is over the soft ceiling.
fn assistant_anchored_cut<F, S>(
    messages: &[Message],
    cut: usize,
    head_end: usize,
    price: F,
    allow_split_turn: bool,
    soft_ceiling: usize,
    is_summary: S,
) -> usize
where
    F: Fn(usize) -> usize,
    S: Fn(&Message) -> bool,
{
    let Some(last_asst) = find_last_assistant_idx(messages, head_end, &is_summary) else {
        return cut;
    };
    for anchor in reply_turn_start_candidates(
        messages,
        last_asst,
        &is_summary,
        head_end,
        Some(&is_real_user_turn),
    ) {
        if anchor >= cut {
            return cut;
        }
        let new_cut = align_boundary_backward(messages, anchor).max(head_end.saturating_add(1));
        let spans_over_ceiling = new_cut < cut
            && allow_split_turn
            && messages[new_cut..cut]
                .iter()
                .any(|message| !message.tool_calls.is_empty())
            && (new_cut..cut).map(&price).sum::<usize>() > soft_ceiling;
        if !spans_over_ceiling {
            return new_cut;
        }
    }
    cut
}

/// Lowest cut that leaves the window a row the handoff scan keeps.
fn progress_floor<F>(messages: &[Message], head_end: usize, cut: usize, is_summary: F) -> usize
where
    F: Fn(&Message) -> bool,
{
    let floor = head_end.saturating_add(1);
    let newest = messages
        .iter()
        .enumerate()
        .skip(head_end.min(messages.len()))
        .rev()
        .find_map(|(index, message)| is_summary(message).then_some(index));
    let Some(newest) = newest else {
        return floor;
    };
    let span_end = cut.max(newest.saturating_add(1)).min(messages.len());
    let span_start = head_end.min(span_end);
    if !messages[span_start..span_end].iter().all(is_summary) {
        return floor;
    }
    let raised = align_boundary_forward(messages, newest.saturating_add(2));
    let last_user = find_last_user_idx(messages, newest.saturating_add(1));
    if raised >= messages.len() || last_user.is_some_and(|last_user| last_user < raised) {
        floor
    } else {
        raised
    }
}

/// Cut `messages` by `policy`: a pure function of the snapshot, the policy,
/// and the per-row `price`.
///
/// `protect_first_n` overrides `policy.protect_first_n` (the compressor decays
/// it after the first compaction); `lean` applies the lean trigger share to
/// optional tail rows. The tail walk keeps `min_tail_rows` rows, accepts
/// optional rows up to the soft ceiling, never splits an `assistant(tool_calls)`
/// from its results, keeps the latest user turn and visible assistant reply,
/// and always leaves the newest row in the tail. Covers the single-user-anchor
/// configuration without unread delegation results.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn plan_compaction_cut<F, S>(
    messages: &[Message],
    policy: &CompactionPolicy,
    price: F,
    protect_first_n: Option<usize>,
    lean: bool,
    allow_split_turn: bool,
    row_overhead: usize,
    is_summary: S,
) -> CutPlanFact
where
    F: Fn(usize) -> usize,
    S: Fn(&Message) -> bool,
{
    let n = messages.len();
    let protect_first_n = protect_first_n.unwrap_or(policy.protect_first_n);
    let head_end = plan_head_end(messages, protect_first_n);
    if head_end >= n {
        return CutPlanFact {
            n_messages: n,
            head_end: n,
            tail_start: n,
            min_tail: 0,
            soft_ceiling: 0,
            split_active_turn: false,
        };
    }
    let budget = policy.tail_budget;
    let min_tail = min_tail_rows(n, head_end, policy.protect_last_n);
    let soft = tail_soft_ceiling(budget, policy.context_length);
    let optional = if lean {
        lean_trigger_limit(soft, policy.threshold, false)
    } else {
        soft
    };
    // The continuity floor wins when even the wire overhead of empty rows exceeds the ceiling.
    let walk_floor = if soft >= min_tail.saturating_mul(row_overhead) {
        0
    } else {
        min_tail
    };
    let (mut cut, accumulated) =
        walk_tail_budget(messages, head_end, optional, walk_floor, false, &price);
    if cut <= head_end && accumulated > 0 && accumulated <= soft {
        // The whole transcript fits the soft ceiling: re-cut by the raw budget so a worthwhile middle exists.
        cut = walk_tail_budget(messages, head_end, budget, min_tail, true, &price).0;
    }
    // The newest row never leaves the tail.
    cut = cut.min(n.saturating_sub(walk_floor.max(1)));
    if cut <= head_end {
        cut = n.saturating_sub(min_tail).max(head_end.saturating_add(1));
    }
    cut = align_boundary_backward(messages, cut);
    let last_user = find_last_user_idx(messages, head_end);
    let user_cut = user_anchored_cut(messages, cut, head_end);
    let split = allow_split_turn
        && user_cut < cut
        && last_user.is_some_and(|last_user| {
            is_text_only_content(&messages[last_user])
                && price(last_user) <= soft
                && messages[last_user..cut]
                    .iter()
                    .any(|message| !message.tool_calls.is_empty())
                && walk_tail_budget(messages, user_cut, soft, 0, false, &price).0 > user_cut
        });
    let cut = if split {
        cut
    } else {
        assistant_anchored_cut(
            messages,
            user_cut,
            head_end,
            &price,
            allow_split_turn,
            soft,
            &is_summary,
        )
    };
    let floor = progress_floor(messages, head_end, cut, &is_summary);
    let cut = align_boundary_forward(messages, cut.max(floor)).min(n);
    CutPlanFact {
        n_messages: n,
        head_end,
        tail_start: cut,
        min_tail,
        soft_ceiling: soft,
        split_active_turn: split,
    }
}

/// Compute the token trigger threshold for an effective input window and ratio.
#[must_use]
pub fn compute_threshold(effective: usize, ratio: f64) -> usize {
    if effective <= 1 {
        return effective.max(1);
    }
    let ratio = normalized_ratio(ratio);
    let pct = scaled_tokens(effective, ratio);
    let mut floored = pct.max(MIN_CONTEXT);
    let cap = scaled_tokens(effective, MIN_TRIGGER_RATIO);
    if floored > pct && floored > cap {
        floored = pct.max(cap);
    }
    if floored >= effective {
        cap.min(effective.saturating_sub(1)).max(1)
    } else {
        floored
    }
}

/// Compute the verbatim recent-row token budget for a window and threshold.
///
/// The window term is 2.5 percent of the window, capped at [`TAIL_CAP`]. A zero
/// threshold keeps [`TAIL_FLOOR`] or the window term, whichever is larger.
/// Otherwise the floor is held to half the threshold, and so is the window term
/// once the threshold exceeds [`MIN_SUMMARY_TOKENS`]. At or below it the
/// summary alone fills the trigger, so the window term is kept whole.
#[must_use]
pub fn compute_tail_budget(context_length: usize, threshold: usize) -> usize {
    if context_length == 0 {
        return TAIL_FLOOR;
    }
    let window_term = TAIL_CAP.min(context_length.saturating_mul(TAIL_WINDOW_PERMILLE) / 1_000);
    if threshold == 0 {
        return TAIL_FLOOR.max(window_term);
    }
    let half = threshold.saturating_mul(TAIL_THRESHOLD_PERCENT) / 100;
    let floor_lim = TAIL_FLOOR.min(half);
    let win_lim = if threshold <= MIN_SUMMARY_TOKENS {
        window_term
    } else {
        window_term.min(half)
    };
    floor_lim.max(win_lim)
}

/// Optional tail rows may overrun `tail_budget` by 1.5x so whole rows are
/// kept, but never past a fifth of a known window; required anchors and
/// atomic tool groups may still exceed it.
#[must_use]
pub fn tail_soft_ceiling(tail_budget: usize, context_length: usize) -> usize {
    let ceiling = scaled_tokens(tail_budget, 1.5);
    let ceiling = if context_length > 0 {
        ceiling.min(scaled_tokens(context_length, TAIL_SHARE))
    } else {
        ceiling
    };
    ceiling.max(tail_budget)
}

/// Apply the lean trigger share to the nominal budget and to the optional
/// whole-row allowance.
///
/// Below the trigger the lean share is not applied (and the summary never
/// budgets less). With `floor`, the share applies even at or below the minimum
/// summary target.
#[must_use]
pub fn lean_trigger_limit(tokens: usize, threshold: usize, floor: bool) -> usize {
    if threshold == 0 || (!floor && threshold <= MIN_SUMMARY_TOKENS) {
        return tokens;
    }
    tokens.min(scaled_tokens(threshold, TAIL_MAX_THRESHOLD_FRACTION))
}

/// Rows the tail keeps whatever their price: `protect_last_n` capped at
/// [`MAX_TAIL_MESSAGE_FLOOR`], leaving at least two non-head rows summarizable
/// so a tiny middle still saves something.
#[must_use]
pub fn min_tail_rows(n_messages: usize, head_end: usize, protect_last_n: usize) -> usize {
    let available = n_messages.saturating_sub(head_end).saturating_sub(1);
    if available <= 1 {
        return 0;
    }
    let floor = MAX_TAIL_MESSAGE_FLOOR.min(protect_last_n).max(3);
    floor.min(available.saturating_sub(2).max(3)).min(available)
}

/// Extract the context window a provider's overflow error states.
///
/// Returns `None` when the error names no window, including an output-limit
/// error that never mentions a context window. Only windows from
/// `STATED_WINDOW_MIN` through `STATED_WINDOW_MAX` are accepted. Huge
/// messages are scanned from their first and last bounded slices so an
/// oversized log cannot force an unbounded copy.
#[must_use]
pub fn stated_window(message: &str) -> Option<usize> {
    let has_context = contains_ascii_case_insensitive(message, "context");
    if !has_context
        && ["output limit", "output tokens", "output token"]
            .iter()
            .any(|marker| contains_ascii_case_insensitive(message, marker))
    {
        return None;
    }
    let lowered_slices = lowered_scan_slices(message);
    for pattern in stated_patterns() {
        for lowered in &lowered_slices {
            if let Some(limit) = pattern
                .captures(lowered)
                .and_then(|captures| captures.get(1))
                .and_then(|digits| digits.as_str().parse::<usize>().ok())
                .filter(|limit| (STATED_WINDOW_MIN..=STATED_WINDOW_MAX).contains(limit))
            {
                return Some(limit);
            }
        }
    }
    None
}

fn stated_patterns() -> &'static [Regex] {
    static PATTERNS: OnceLock<Vec<Regex>> = OnceLock::new();
    PATTERNS.get_or_init(|| {
        STATED_WINDOW_PATTERNS
            .iter()
            .filter_map(|pattern| Regex::new(pattern).ok())
            .collect()
    })
}

fn normalized_ratio(ratio: f64) -> f64 {
    if ratio.is_nan() {
        0.0
    } else {
        ratio.clamp(0.0, 1.0)
    }
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn scaled_tokens(base: usize, factor: f64) -> usize {
    if base == 0 || !factor.is_finite() || factor <= 0.0 {
        return 0;
    }
    let scaled = base as f64 * factor;
    if scaled >= usize::MAX as f64 {
        usize::MAX
    } else {
        scaled as usize
    }
}

fn parse_bool(value: Option<&Value>, default: bool) -> bool {
    match value {
        Some(Value::Bool(value)) => *value,
        Some(Value::String(text)) => match text.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            _ => default,
        },
        _ => default,
    }
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn json_integer(value: Option<&Value>) -> Option<i128> {
    match value? {
        Value::Number(number) => number
            .as_i64()
            .map(i128::from)
            .or_else(|| number.as_u64().map(i128::from))
            .or_else(|| {
                let float = number.as_f64()?;
                if !float.is_finite() || float < i128::MIN as f64 || float > i128::MAX as f64 {
                    return None;
                }
                Some(float.trunc() as i128)
            }),
        Value::String(text) => text.trim().parse::<i128>().ok(),
        _ => None,
    }
}

fn parse_int(value: Option<&Value>, default: usize, lo: usize, hi: Option<usize>) -> usize {
    let Some(parsed) = json_integer(value).and_then(|parsed| usize::try_from(parsed).ok()) else {
        return default;
    };
    if parsed < lo || hi.is_some_and(|hi| parsed > hi) {
        return default;
    }
    parsed
}

/// Parse a protected-row count, clamping a negative JSON integer to zero.
///
/// A negative count always meant zero; the default applies only when the value
/// is missing or not an integer. Oversized positives saturate through the
/// shared [`clamp_protect_count`] clamp.
fn parse_protected_count(value: Option<&Value>, default: usize) -> usize {
    let Some(parsed) = json_integer(value) else {
        return default;
    };
    // Route through the shared signed-count clamp: negatives become zero and
    // an oversized positive saturates instead of wrapping.
    let bounded = i64::try_from(parsed).unwrap_or(if parsed < 0 { i64::MIN } else { i64::MAX });
    clamp_protect_count(bounded)
}

/// Clamp a signed protected-row count to the non-negative range.
///
/// Negative inputs from configuration JSON or `i64`/`isize` boundaries clamp
/// to zero, and an oversized positive saturates instead of wrapping.
#[must_use]
pub fn clamp_protect_count(value: i64) -> usize {
    if value <= 0 {
        0
    } else {
        usize::try_from(value).unwrap_or(usize::MAX)
    }
}

fn parse_float(value: Option<&Value>, default: f64, lo: f64, hi: f64) -> f64 {
    let Some(value) = value else {
        return default;
    };
    let parsed = match value {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => text.trim().parse::<f64>().ok(),
        _ => None,
    };
    let Some(parsed) = parsed.filter(|parsed| parsed.is_finite()) else {
        return default;
    };
    if parsed < lo || parsed > hi {
        return default;
    }
    parsed
}

fn contains_ascii_case_insensitive(haystack: &str, needle: &str) -> bool {
    let needle = needle.as_bytes();
    if needle.is_empty() {
        return true;
    }
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|window| window.eq_ignore_ascii_case(needle))
}

fn lowered_scan_slices(message: &str) -> Vec<String> {
    if message.len() <= STATED_SCAN_BYTES.saturating_mul(2) {
        return vec![message.to_lowercase()];
    }
    let prefix_end = floor_char_boundary(message, STATED_SCAN_BYTES);
    let suffix_start = ceil_char_boundary(message, message.len().saturating_sub(STATED_SCAN_BYTES));
    let mut slices = Vec::with_capacity(2);
    if let Some(prefix) = message.get(..prefix_end) {
        slices.push(prefix.to_lowercase());
    }
    if let Some(suffix) = message.get(suffix_start..) {
        slices.push(suffix.to_lowercase());
    }
    slices
}

fn floor_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn ceil_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index < text.len() && !text.is_char_boundary(index) {
        index += 1;
    }
    index
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::compaction::row_kinds::is_summary_carrier;

    #[test]
    fn default_policy_uses_the_fallback_window_and_small_window_ratio() {
        let policy = CompactionPolicy::from_config(None, None, None, None);
        assert!(policy.enabled);
        assert_eq!(policy.context_length, FALLBACK_CONTEXT_LENGTH);
        assert_eq!(policy.input_window, FALLBACK_CONTEXT_LENGTH);
        assert_eq!(policy.threshold, 192_000);
        assert_eq!(policy.tail_budget, TAIL_FLOOR);
        assert_eq!(policy.protect_first_n, 3);
        assert_eq!(policy.protect_last_n, 20);
        assert_eq!(policy.max_attempts, 3);
        assert!(!policy.abort_on_failure);
        assert_eq!(policy.image_cost, DEFAULT_IMAGE_COST);
        assert_eq!(policy.soft_ceiling(), 15_000);
        assert_eq!(policy.max_summary_tokens(), 10_000);
    }

    #[test]
    fn policy_invariants_hold_across_windows_and_reserves() {
        for window in [2_000_usize, 64_000, 256_000, 512_000, 1_000_000] {
            for reserve in [0_usize, 8_000, 64_000] {
                for ratio in [0.05_f64, 0.5, 0.99] {
                    let config = json!({
                        "model": {"context_length": window},
                        "agent": {"max_tokens": reserve},
                        "compression": {"threshold": ratio},
                    });
                    let policy = CompactionPolicy::from_config(Some(&config), None, None, None);
                    assert_eq!(policy.context_length, window);
                    assert!(policy.input_window >= 1);
                    assert!(policy.input_window <= window);
                    assert!(
                        policy.threshold < policy.input_window || policy.input_window == 1,
                        "window {window}, reserve {reserve}, ratio {ratio}"
                    );
                    assert!(policy.tail_budget >= 1);
                    assert!(policy.tail_budget <= TAIL_CAP);
                    assert!(policy.soft_ceiling() >= policy.tail_budget);
                    assert!(policy.max_summary_tokens() <= SUMMARY_CEILING);
                }
            }
        }
    }

    #[test]
    fn from_config_parses_string_bools_numbers_and_counts() {
        let config = json!({
            "model": {"context_length": "128000"},
            "agent": {"max_tokens": 8_000},
            "compression": {
                "enabled": "YES",
                "threshold": "0.5",
                "threshold_tokens": "90000",
                "protect_first_n": "4",
                "protect_last_n": 12,
                "max_attempts": 4,
                "abort_on_summary_failure": "on"
            }
        });
        let policy = CompactionPolicy::from_config(Some(&config), Some(999_999), None, Some(0));
        assert!(policy.enabled);
        assert_eq!(policy.context_length, 128_000);
        assert_eq!(policy.input_window, 120_000);
        assert_eq!(policy.threshold, 90_000);
        assert_eq!(policy.tail_budget, TAIL_FLOOR);
        assert_eq!(policy.protect_first_n, 4);
        assert_eq!(policy.protect_last_n, 12);
        assert_eq!(policy.max_attempts, 4);
        assert!(policy.abort_on_failure);
        assert_eq!(policy.image_cost, 1);
    }

    #[test]
    fn from_config_rejects_bools_for_numeric_fields() {
        let config = json!({
            "model": {"context_length": true},
            "agent": {"max_tokens": false},
            "compression": {
                "threshold": true,
                "threshold_tokens": true,
                "protect_first_n": true,
                "protect_last_n": false,
                "max_attempts": true,
                "abort_on_summary_failure": 1,
                "enabled": 0
            }
        });
        let policy = CompactionPolicy::from_config(Some(&config), None, None, None);
        assert_eq!(policy.context_length, FALLBACK_CONTEXT_LENGTH);
        assert_eq!(policy.input_window, FALLBACK_CONTEXT_LENGTH);
        assert_eq!(policy.threshold, 192_000);
        assert_eq!(policy.protect_first_n, 3);
        assert_eq!(policy.protect_last_n, 20);
        assert_eq!(policy.max_attempts, 3);
        assert!(!policy.abort_on_failure);
        assert!(policy.enabled);
    }

    #[test]
    fn from_config_truncates_float_counts_and_defaults_out_of_bounds_values() {
        let config = json!({
            "compression": {
                "protect_first_n": 4.9,
                "protect_last_n": 0,
                "max_attempts": 10.9,
                "threshold": 1.5,
                "threshold_tokens": "4.5"
            }
        });
        let policy = CompactionPolicy::from_config(Some(&config), None, None, None);
        assert_eq!(policy.protect_first_n, 4);
        assert_eq!(policy.protect_last_n, 0);
        assert_eq!(policy.max_attempts, 10);
        assert_eq!(policy.threshold, 192_000);

        let invalid = json!({
            "compression": {
                "protect_first_n": -1,
                "protect_last_n": -5,
                "max_attempts": 0,
                "threshold_tokens": 0,
                "threshold": 0.0
            }
        });
        let policy = CompactionPolicy::from_config(Some(&invalid), None, None, None);
        assert_eq!(policy.protect_first_n, 0);
        assert_eq!(policy.protect_last_n, 0);
        assert_eq!(policy.max_attempts, 3);
        assert_eq!(policy.threshold, 192_000);
    }

    #[test]
    fn from_config_prefers_the_stated_window_and_accepts_the_route_window() {
        let config = json!({"model": {"context_length": 100_000}});
        let stated =
            CompactionPolicy::from_config(Some(&config), Some(400_000), Some(200_000), Some(2_000));
        assert_eq!(stated.context_length, 200_000);
        assert_eq!(stated.input_window, 200_000);
        assert_eq!(stated.image_cost, 2_000);

        assert_eq!(
            CompactionPolicy::from_config(None, Some(0), None, None).context_length,
            FALLBACK_CONTEXT_LENGTH
        );
        assert_eq!(
            CompactionPolicy::from_config(None, Some(100_000), None, None).context_length,
            100_000
        );
        assert_eq!(
            CompactionPolicy::from_config(None, Some(100_000), Some(0), None).context_length,
            100_000
        );
    }

    #[test]
    fn from_config_ignores_non_object_sections() {
        let policy =
            CompactionPolicy::from_config(Some(&json!("not an object")), Some(100_000), None, None);
        assert_eq!(policy.context_length, 100_000);

        let config = json!({
            "model": [],
            "agent": 5,
            "compression": "off"
        });
        let policy = CompactionPolicy::from_config(Some(&config), Some(100_000), None, None);
        assert_eq!(policy.context_length, 100_000);
        assert!(policy.enabled);
        assert_eq!(policy.threshold, 75_000);
    }

    #[test]
    fn threshold_tokens_caps_the_ratio_threshold() {
        let config = json!({
            "model": {"context_length": 1_000_000},
            "compression": {"threshold": 0.5, "threshold_tokens": 100_000}
        });
        let policy = CompactionPolicy::from_config(Some(&config), None, None, None);
        assert_eq!(policy.context_length, 1_000_000);
        assert_eq!(policy.threshold, 100_000);
        assert_eq!(policy.tail_budget, TAIL_CAP);
    }

    #[test]
    fn summary_budget_respects_floor_and_ceiling() {
        let policy = CompactionPolicy::from_config(None, None, None, Some(1_500));
        assert_eq!(policy.max_summary_tokens(), SUMMARY_CEILING);
        assert_eq!(policy.summary_budget(0), MIN_SUMMARY_TOKENS);
        assert_eq!(policy.summary_budget(9_999), MIN_SUMMARY_TOKENS);
        assert_eq!(policy.summary_budget(50_000), policy.max_summary_tokens());
        assert_eq!(policy.summary_budget(usize::MAX), SUMMARY_CEILING);
    }

    #[test]
    fn compute_threshold_stays_inside_the_window_for_every_ratio() {
        for effective in [2_usize, 1_000, 64_000, 256_000, 1_000_000] {
            for ratio in [0.0_f64, 0.05, 0.5, 0.85, 1.0] {
                let threshold = compute_threshold(effective, ratio);
                assert!(threshold >= 1);
                assert!(
                    threshold < effective,
                    "effective {effective}, ratio {ratio}, threshold {threshold}"
                );
            }
        }
        assert_eq!(compute_threshold(0, 0.5), 1);
        assert_eq!(compute_threshold(1, 0.5), 1);
    }

    #[test]
    fn compute_threshold_clamps_non_finite_and_out_of_range_ratios() {
        for ratio in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -2.0, 2.0] {
            let threshold = compute_threshold(256_000, ratio);
            assert!(threshold >= 1);
            assert!(threshold < 256_000);
        }
    }

    #[test]
    fn compute_tail_budget_keeps_the_floor_when_the_threshold_is_zero() {
        assert_eq!(compute_tail_budget(0, 0), TAIL_FLOOR);
        assert_eq!(compute_tail_budget(20_000, 0), TAIL_FLOOR);
        assert_eq!(compute_tail_budget(100_000, 0), TAIL_FLOOR);
        assert_eq!(compute_tail_budget(400_000, 0), TAIL_FLOOR);
        assert_eq!(compute_tail_budget(800_000, 0), 20_000);
        assert_eq!(compute_tail_budget(1_000_000, 0), TAIL_CAP);
        assert_eq!(compute_tail_budget(2_000_000, 0), TAIL_CAP);
        assert_eq!(compute_tail_budget(usize::MAX, 0), TAIL_CAP);
    }

    #[test]
    fn compute_tail_budget_holds_the_floor_and_window_to_half_the_threshold() {
        assert_eq!(compute_tail_budget(128_000, 12_000), 6_000);
        assert_eq!(compute_tail_budget(128_000, 16_000), 8_000);
        assert_eq!(compute_tail_budget(128_000, 24_000), 10_000);
        assert_eq!(compute_tail_budget(128_000, 48_000), 10_000);

        assert_eq!(compute_tail_budget(2_000_000, 12_000), 6_000);
        assert_eq!(compute_tail_budget(2_000_000, 16_000), 8_000);
        assert_eq!(compute_tail_budget(2_000_000, 24_000), 12_000);
        assert_eq!(compute_tail_budget(2_000_000, 48_000), 24_000);
        assert_eq!(compute_tail_budget(2_000_000, 50_000), TAIL_CAP);
        assert_eq!(compute_tail_budget(usize::MAX, usize::MAX), TAIL_CAP);
    }

    #[test]
    fn compute_tail_budget_keeps_the_window_term_at_or_below_the_minimum_summary() {
        assert_eq!(compute_tail_budget(128_000, 1), 3_200);
        assert_eq!(compute_tail_budget(128_000, MIN_SUMMARY_TOKENS), 3_200);
        assert_eq!(compute_tail_budget(128_000, MIN_SUMMARY_TOKENS + 1), 1_000);
        assert_eq!(compute_tail_budget(2_000_000, 1), TAIL_CAP);
        assert_eq!(compute_tail_budget(39, 1), 0);
        assert_eq!(compute_tail_budget(40, 1), 1);
        assert_eq!(compute_tail_budget(0, 1), TAIL_FLOOR);
    }

    #[test]
    fn stated_window_extracts_every_provider_limit_pattern() {
        let cases = [
            ("max_model_len=100000", Some(100_000)),
            ("maximum model length is 200000", Some(200_000)),
            ("maximum context length is 100000 tokens", Some(100_000)),
            ("context window of 128000 tokens", Some(128_000)),
            ("200000 token context", Some(200_000)),
            ("prompt is 999999 > 100000 maximum", Some(100_000)),
            ("model 64000 maximum", Some(64_000)),
            ("model supports up to 32000 tokens", Some(32_000)),
            ("CONTEXT LENGTH IS 128000", Some(128_000)),
        ];
        for (message, expected) in cases {
            assert_eq!(stated_window(message), expected, "{message}");
        }
    }

    #[test]
    fn stated_window_rejects_output_only_errors_and_out_of_range_values() {
        assert_eq!(stated_window("exceeded output token limit of 8192"), None);
        assert_eq!(stated_window("output limit is 16384"), None);
        assert_eq!(stated_window("context length is 1000"), None);
        assert_eq!(stated_window("context length is 1024"), Some(1_024));
        assert_eq!(
            stated_window("context length is 10000000"),
            Some(10_000_000)
        );
        assert_eq!(stated_window("context length is 10000001"), None);
        assert_eq!(stated_window("no window is stated here"), None);
    }

    #[test]
    fn stated_window_scans_the_bounded_ends_of_an_oversized_message() {
        let suffix = format!("{} context length is 128000", "x".repeat(2_200_000));
        assert_eq!(stated_window(&suffix), Some(128_000));
        let prefix = format!("context length is 128000 {}", "x".repeat(2_200_000));
        assert_eq!(stated_window(&prefix), Some(128_000));
    }

    #[test]
    fn policy_validation_rejects_zero_attempts_and_image_cost() {
        let valid = CompactionPolicy::new(
            true, 128_000, 64_000, 10_000, 3, 20, 3, false, 120_000, 1_500,
        );
        assert!(valid.is_ok());
        let zero_attempts = CompactionPolicy::new(
            true, 128_000, 64_000, 10_000, 3, 20, 0, false, 120_000, 1_500,
        );
        assert!(zero_attempts.is_err());
        let zero_image =
            CompactionPolicy::new(true, 128_000, 64_000, 10_000, 3, 20, 3, false, 120_000, 0);
        assert!(zero_image.is_err());
    }

    #[test]
    fn policy_validate_catches_a_hand_built_invalid_policy() {
        let policy = CompactionPolicy {
            enabled: true,
            context_length: 128_000,
            threshold: 64_000,
            tail_budget: 10_000,
            protect_first_n: 3,
            protect_last_n: 20,
            max_attempts: 0,
            abort_on_failure: false,
            input_window: 120_000,
            image_cost: 1_500,
        };
        assert!(policy.validate().is_err());
        let mut valid = policy;
        valid.max_attempts = 1;
        assert!(valid.validate().is_ok());
    }

    #[test]
    fn clamp_protect_count_clamps_signed_boundaries_to_zero() {
        assert_eq!(clamp_protect_count(i64::MIN), 0);
        assert_eq!(clamp_protect_count(-1), 0);
        assert_eq!(clamp_protect_count(0), 0);
        assert_eq!(clamp_protect_count(1), 1);
        assert_eq!(clamp_protect_count(20), 20);
        assert_eq!(
            clamp_protect_count(i64::MAX),
            usize::try_from(i64::MAX).unwrap_or(usize::MAX)
        );
    }

    #[test]
    fn from_config_clamps_negative_protected_counts_to_zero() {
        let config = json!({
            "compression": {"protect_first_n": -3, "protect_last_n": -1}
        });
        let policy = CompactionPolicy::from_config(Some(&config), None, None, None);
        assert_eq!(policy.protect_first_n, 0);
        assert_eq!(policy.protect_last_n, 0);
        let missing = CompactionPolicy::from_config(None, None, None, None);
        assert_eq!(missing.protect_first_n, 3);
        assert_eq!(missing.protect_last_n, 20);
    }

    #[test]
    fn tail_soft_ceiling_respects_the_window_share_and_the_nominal_budget() {
        assert_eq!(tail_soft_ceiling(6_000, 128_000), 9_000);
        assert_eq!(tail_soft_ceiling(6_000, 1_000), 6_000);
        assert_eq!(tail_soft_ceiling(0, 128_000), 0);
        assert_eq!(tail_soft_ceiling(10_000, 0), 15_000);
        assert_eq!(tail_soft_ceiling(usize::MAX, usize::MAX), usize::MAX);
    }

    #[test]
    fn lean_trigger_limit_applies_the_share_only_above_the_minimum_summary() {
        assert_eq!(lean_trigger_limit(9_000, 12_000, false), 6_000);
        assert_eq!(lean_trigger_limit(9_000, 12_000, true), 6_000);
        assert_eq!(lean_trigger_limit(9_000, MIN_SUMMARY_TOKENS, false), 9_000);
        assert_eq!(lean_trigger_limit(9_000, MIN_SUMMARY_TOKENS, true), 1_000);
        assert_eq!(lean_trigger_limit(9_000, 0, false), 9_000);
        assert_eq!(lean_trigger_limit(9_000, 0, true), 9_000);
        let limit = lean_trigger_limit(usize::MAX, usize::MAX, false);
        // `(usize::MAX as f64) * 0.5` rounds to 2^63 on 64-bit, one past
        // `usize::MAX / 2`, so the float-scaled half is verified as a range.
        assert!(
            limit >= usize::MAX / 2 && limit <= (usize::MAX / 2).saturating_add(1),
            "float-scaled half of usize::MAX: {limit}"
        );
    }

    #[test]
    fn min_tail_rows_keeps_a_floor_and_leaves_two_rows_summarizable() {
        assert_eq!(min_tail_rows(0, 0, 20), 0);
        assert_eq!(min_tail_rows(5, 4, 20), 0);
        assert_eq!(min_tail_rows(6, 4, 20), 0);
        assert_eq!(min_tail_rows(7, 4, 20), 2);
        assert_eq!(min_tail_rows(10, 4, 20), 3);
        assert_eq!(min_tail_rows(100, 4, 20), MAX_TAIL_MESSAGE_FLOOR);
        assert_eq!(min_tail_rows(100, 4, 2), 3);
        assert_eq!(min_tail_rows(100, 4, 0), 3);
        assert_eq!(
            min_tail_rows(usize::MAX, 0, usize::MAX),
            MAX_TAIL_MESSAGE_FLOOR
        );
    }

    #[test]
    fn cut_plan_fact_validates_window_ordering_and_projects_the_middle() {
        let fact =
            CutPlanFact::new(10, 2, 7, 3, 9_000, false).unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(fact.n_messages, 10);
        assert_eq!(fact.head_end, 2);
        assert_eq!(fact.tail_start, 7);
        assert_eq!(fact.min_tail, 3);
        assert_eq!(fact.soft_ceiling, 9_000);
        assert!(!fact.split_active_turn);
        assert_eq!(fact.middle_range(), 2..7);
        assert_eq!(fact.middle_count(), 5);
        assert!(!fact.is_empty());

        let empty =
            CutPlanFact::new(10, 4, 4, 0, 0, true).unwrap_or_else(|error| panic!("{error}"));
        assert!(empty.is_empty());
        assert_eq!(empty.middle_count(), 0);
        assert!(empty.split_active_turn);
    }

    #[test]
    fn cut_plan_fact_rejects_an_out_of_order_window() {
        assert!(CutPlanFact::new(10, 7, 2, 0, 0, false).is_err());
        assert!(CutPlanFact::new(10, 2, 11, 0, 0, false).is_err());
        assert!(CutPlanFact::new(10, 11, 11, 0, 0, false).is_err());
        let mut fact =
            CutPlanFact::new(10, 2, 7, 0, 0, false).unwrap_or_else(|error| panic!("{error}"));
        fact.tail_start = 11;
        assert!(fact.validate().is_err());
    }

    #[test]
    fn plan_head_end_pushes_past_orphan_tool_results() {
        let messages = vec![
            Message::system("sys"),
            Message::user("ask"),
            Message::tool_result("orphan", "read", "stale"),
            Message::assistant("reply", None, Vec::new()),
        ];
        assert_eq!(plan_head_end(&messages, 0), 1);
        assert_eq!(plan_head_end(&messages, 1), 3);
        assert_eq!(plan_head_end(&messages, 99), messages.len());
        assert_eq!(plan_head_end(&[], 3), 0);
    }

    #[test]
    fn plan_compaction_cut_is_deterministic_and_keeps_the_newest_row() {
        let mut messages = vec![Message::system("sys")];
        for index in 0..40 {
            messages.push(Message::user(format!("ask {index} ")));
            messages.push(Message::assistant(
                format!("reply {index} "),
                None,
                Vec::new(),
            ));
        }
        let policy = CompactionPolicy::from_config(None, Some(128_000), None, None);
        let price = |index: usize| messages[index].content.chars().count() / 4 + 1;
        let first = plan_compaction_cut(
            &messages,
            &policy,
            price,
            None,
            true,
            true,
            ROW_OVERHEAD_TOKENS,
            is_summary_carrier,
        );
        let second = plan_compaction_cut(
            &messages,
            &policy,
            price,
            None,
            true,
            true,
            ROW_OVERHEAD_TOKENS,
            is_summary_carrier,
        );
        assert_eq!(first, second);
        assert_eq!(first.n_messages, messages.len());
        assert!(first.head_end <= first.tail_start);
        assert!(first.tail_start <= first.n_messages);
        assert!(
            first.tail_start < first.n_messages,
            "newest row stays in the tail"
        );
        assert!(!first.is_empty());
        assert_eq!(first.middle_count(), first.tail_start - first.head_end);
        assert_eq!(first.middle_range(), first.head_end..first.tail_start);
        assert!(first.soft_ceiling >= policy.tail_budget);
    }

    #[test]
    fn plan_compaction_cut_covers_the_transcript_when_the_head_protects_it_all() {
        let messages = vec![Message::system("sys"), Message::user("ask")];
        let policy = CompactionPolicy::from_config(None, Some(128_000), None, None);
        let price = |index: usize| messages[index].content.chars().count() / 4 + 1;
        let fact = plan_compaction_cut(
            &messages,
            &policy,
            price,
            Some(99),
            true,
            true,
            ROW_OVERHEAD_TOKENS,
            is_summary_carrier,
        );
        assert_eq!(fact.head_end, fact.n_messages);
        assert_eq!(fact.tail_start, fact.n_messages);
        assert!(fact.is_empty());
        assert_eq!(fact.min_tail, 0);
        assert_eq!(fact.soft_ceiling, 0);
    }

    #[test]
    fn plan_compaction_cut_never_splits_a_tool_call_from_its_results() {
        let messages = vec![
            Message::system("sys"),
            Message::user("go"),
            Message::assistant(
                "",
                None,
                vec![hermes_core::ToolCall {
                    id: "c1".to_owned(),
                    name: "read".to_owned(),
                    arguments: serde_json::json!({}),
                }],
            ),
            Message::tool_result("c1", "read", "ok"),
            Message::assistant("done", None, Vec::new()),
            Message::user("next"),
        ];
        let policy = CompactionPolicy::from_config(None, Some(128_000), None, None);
        let price = |index: usize| messages[index].content.chars().count() / 4 + 1;
        for lean in [true, false] {
            let fact = plan_compaction_cut(
                &messages,
                &policy,
                price,
                None,
                lean,
                true,
                ROW_OVERHEAD_TOKENS,
                is_summary_carrier,
            );
            assert!(fact.head_end <= fact.tail_start);
            assert!(fact.tail_start <= fact.n_messages);
            // The tail never opens on an orphan tool result.
            if let Some(tail) = messages.get(fact.tail_start) {
                assert_ne!(tail.role, Role::Tool, "lean {lean}");
            }
        }
    }

    #[test]
    fn plan_compaction_cut_holds_invariants_across_deterministic_transcripts() {
        for seed in 1..=60usize {
            let mut messages = Vec::new();
            if seed % 2 == 0 {
                messages.push(Message::system("sys"));
            }
            let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            for index in 0..(seed % 19) {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                match (state >> 32) % 6 {
                    0 => messages.push(Message::user(format!("ask {index}"))),
                    1 => messages.push(Message::assistant(
                        format!("reply {index}"),
                        None,
                        Vec::new(),
                    )),
                    2 => messages.push(Message::assistant(
                        "",
                        None,
                        vec![hermes_core::ToolCall {
                            id: format!("call-{index}"),
                            name: "read".to_owned(),
                            arguments: serde_json::json!({}),
                        }],
                    )),
                    3 => messages.push(Message::tool_result(format!("call-{index}"), "read", "ok")),
                    4 => messages.push(Message::user("   ")),
                    _ => messages.push(Message::assistant("", None, Vec::new())),
                }
            }
            let policy = CompactionPolicy::from_config(None, Some(128_000), None, None);
            let price = |index: usize| messages[index].content.chars().count() / 4 + 1;
            for lean in [true, false] {
                let fact = plan_compaction_cut(
                    &messages,
                    &policy,
                    price,
                    None,
                    lean,
                    true,
                    ROW_OVERHEAD_TOKENS,
                    is_summary_carrier,
                );
                assert_eq!(fact.n_messages, messages.len(), "seed {seed}");
                assert!(fact.head_end <= fact.tail_start, "seed {seed}");
                assert!(fact.tail_start <= fact.n_messages, "seed {seed}");
                assert_eq!(fact.middle_count(), fact.tail_start - fact.head_end);
                assert_eq!(fact.middle_range(), fact.head_end..fact.tail_start);
                assert_eq!(fact.is_empty(), fact.head_end == fact.tail_start);
                if fact.tail_start < fact.n_messages {
                    assert_ne!(messages[fact.tail_start].role, Role::Tool, "seed {seed}");
                }
            }
        }
    }
}
