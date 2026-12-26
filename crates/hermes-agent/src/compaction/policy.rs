//! Typed compaction policy parsed from `compression.*`, the route window, and
//! provider-stated overflow windows.
//!
//! The policy is pure: configuration values are parsed once into a
//! [`CompactionPolicy`], and every trigger, tail, and summary decision is a
//! deterministic function of that value. No ambient state or I/O participates.

#![forbid(unsafe_code)]

use std::sync::OnceLock;

use regex::Regex;
use serde_json::Value;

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
            protect_first_n: parse_int(section.get("protect_first_n"), 3, 0, None),
            protect_last_n: parse_int(section.get("protect_last_n"), 20, 1, None),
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
        scaled_tokens(self.tail_budget, 1.5)
            .min(scaled_tokens(self.context_length, TAIL_SHARE))
            .max(self.tail_budget)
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
        assert_eq!(policy.protect_last_n, 20);
        assert_eq!(policy.max_attempts, 10);
        assert_eq!(policy.threshold, 192_000);

        let invalid = json!({
            "compression": {
                "protect_first_n": -1,
                "max_attempts": 0,
                "threshold_tokens": 0,
                "threshold": 0.0
            }
        });
        let policy = CompactionPolicy::from_config(Some(&invalid), None, None, None);
        assert_eq!(policy.protect_first_n, 3);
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
}
