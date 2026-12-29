//! Switch-trigger previews and non-fatal output-cap recovery.
#![forbid(unsafe_code)]

/// Minimum context size used by an external engine's switch preview.
pub const MINIMUM_CONTEXT_LENGTH: u64 = 64_000;
const SMALL_WINDOW: u64 = 512_000;
const SMALL_WINDOW_RATIO: f64 = 0.75;
const MIN_TRIGGER_RATIO: f64 = 0.85;

/// The route facts needed by a switch preview.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Route {
    /// Total context window in tokens.
    pub context_window: u64,
    /// Output tokens reserved when the request has no explicit cap.
    pub implicit_output_cap: Option<u64>,
}

/// The engine policy used to preview a route switch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PreviewEngine {
    /// The built-in compressor, including its small-window floor and absolute cap.
    BuiltIn {
        /// Configured trigger ratio.
        threshold_percent: f64,
        /// Optional absolute trigger cap.
        threshold_tokens_cap: Option<u64>,
    },
    /// A plugin or hosted view that owns its policy and has no output reservation.
    External {
        /// Engine-provided trigger ratio.
        threshold_percent: f64,
    },
}

/// The window and trigger a hypothetical route would install.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutePlan {
    /// Total context window in tokens.
    pub context_window: u64,
    /// Input window after the output reservation.
    pub input_window: u64,
    /// Compaction trigger, capped to a nonzero context window.
    pub threshold_tokens: u64,
}

/// Result of recovering from an output-cap rejection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputCapRecovery {
    /// Retry the request with this ephemeral output cap.
    Retry {
        /// Clamped ephemeral maximum output tokens for the retry request.
        max_output_tokens: u64,
    },
    /// Compression returned a deferred recovery verdict.
    Deferred,
}

fn positive(value: Option<u64>) -> Option<u64> {
    value.filter(|value| *value > 0)
}

fn ratio(value: f64, fallback: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        fallback
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn scaled(tokens: u64, ratio: f64) -> u64 {
    (tokens as f64 * ratio) as u64
}

fn input_window(window: u64, reservation: Option<u64>) -> u64 {
    let left = window.saturating_sub(positive(reservation).unwrap_or(0));
    if left > 0 { left } else { window }
}

fn compute_threshold(effective: u64, percent: f64) -> u64 {
    if effective <= 1 {
        return effective.max(1);
    }
    let percent_tokens = scaled(effective, percent);
    let mut floored = percent_tokens.max(MINIMUM_CONTEXT_LENGTH);
    let cap = scaled(effective, MIN_TRIGGER_RATIO);
    if floored > percent_tokens && floored > cap {
        floored = percent_tokens.max(cap);
    }
    if floored >= effective {
        cap.min(effective - 1).max(1)
    } else {
        floored
    }
}

/// Resolve the incoming route's cap without changing the outgoing route.
#[must_use]
pub fn switched_route_output_reservation(
    incoming: &Route,
    sent_output_cap: Option<u64>,
) -> Option<u64> {
    positive(sent_output_cap).or_else(|| positive(incoming.implicit_output_cap))
}

/// Build the route plan used by hygienic previews and switch warnings.
#[must_use]
pub fn hypothetical_route_plan(
    context_window: u64,
    threshold_percent: f64,
    previewed_threshold: Option<u64>,
    output_reservation: Option<u64>,
) -> RoutePlan {
    let percent = ratio(threshold_percent, 0.0);
    let mut threshold = previewed_threshold.unwrap_or_else(|| scaled(context_window, percent));
    let mut usable_input = input_window(context_window, output_reservation);
    if context_window > 0 {
        threshold = threshold.min(context_window);
        usable_input = usable_input.min(context_window);
    }
    RoutePlan {
        context_window,
        input_window: usable_input,
        threshold_tokens: threshold,
    }
}

/// Preview the trigger a switch installs, querying a reservation only for the built-in engine.
pub fn switch_preview_threshold(
    engine: PreviewEngine,
    context_window: u64,
    incoming_reservation: impl FnOnce() -> Option<u64>,
) -> u64 {
    let (previewed, reservation) = match engine {
        PreviewEngine::BuiltIn {
            threshold_percent,
            threshold_tokens_cap,
        } => {
            let reservation = positive(incoming_reservation());
            let percent = ratio(threshold_percent, 0.5);
            let percent = if context_window > 0 && context_window < SMALL_WINDOW {
                percent.max(SMALL_WINDOW_RATIO)
            } else {
                percent
            };
            let mut threshold =
                compute_threshold(input_window(context_window, reservation), percent);
            if let Some(cap) = positive(threshold_tokens_cap) {
                threshold = threshold.min(cap.min(context_window));
            }
            (threshold, reservation)
        }
        PreviewEngine::External { threshold_percent } => {
            let percent = ratio(threshold_percent, 0.5);
            (
                scaled(context_window, percent).max(MINIMUM_CONTEXT_LENGTH),
                None,
            )
        }
    };
    hypothetical_route_plan(context_window, 0.5, Some(previewed), reservation).threshold_tokens
}

fn format_tokens(tokens: u64) -> String {
    let digits = tokens.to_string();
    let mut rendered = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, byte) in digits.bytes().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            rendered.push(',');
        }
        rendered.push(char::from(byte));
    }
    rendered
}

/// Render the preflight warning exactly at or above the installed trigger.
#[must_use]
pub fn preflight_compression_warning(
    model: &str,
    estimate: u64,
    route: &Route,
    threshold: u64,
) -> Option<String> {
    if estimate < threshold {
        return None;
    }
    Some(format!(
        "Session is ~{} tokens; {model} allows {} (auto-compress at ~{}). Your next message will run preflight compression before the model replies.",
        format_tokens(estimate),
        format_tokens(route.context_window),
        format_tokens(threshold),
    ))
}

/// Clamp the output cap and optionally compress, never making admission or compression errors fatal.
///
/// The admission result is `Ok(true)` to allow a pass, `Ok(false)` to refuse it, or an error.
/// Compression returns `Ok(true)` for a deferred verdict. Every refusal or error still retries.
pub fn recover_output_cap<E>(
    available_output: u64,
    request_input: u64,
    context_window: u64,
    mut admitted: impl FnMut(u64) -> Result<bool, E>,
    mut compress: impl FnMut(u64) -> Result<bool, E>,
) -> OutputCapRecovery {
    let local_available = context_window.saturating_sub(request_input);
    let bounded = if local_available > 0 {
        available_output.min(local_available)
    } else {
        available_output
    };
    let clamped = bounded.saturating_sub(64).max(1);
    if matches!(admitted(request_input), Ok(true)) && matches!(compress(request_input), Ok(true)) {
        return OutputCapRecovery::Deferred;
    }
    OutputCapRecovery::Retry {
        max_output_tokens: clamped,
    }
}

#[cfg(test)]
#[allow(clippy::too_many_lines)]
mod tests {
    use std::cell::Cell;

    use super::*;

    fn routes() -> [(&'static str, &'static str, Route); 4] {
        [
            (
                "anthropic",
                "claude-sonnet-4-5",
                Route {
                    context_window: 200_000,
                    implicit_output_cap: Some(64_000),
                },
            ),
            (
                "gemini_native",
                "gemma-3-27b-it",
                Route {
                    context_window: 131_072,
                    implicit_output_cap: Some(65_535),
                },
            ),
            (
                "nvidia",
                "meta/llama-3.1-8b-instruct",
                Route {
                    context_window: 131_072,
                    implicit_output_cap: Some(16_384),
                },
            ),
            (
                "openrouter",
                "openai/gpt-4.1",
                Route {
                    context_window: 1_047_576,
                    implicit_output_cap: None,
                },
            ),
        ]
    }

    fn installed_threshold(
        window: u64,
        percent: f64,
        cap: Option<u64>,
        reservation: Option<u64>,
    ) -> u64 {
        let effective_percent = if window > 0 && window < SMALL_WINDOW {
            percent.max(SMALL_WINDOW_RATIO)
        } else {
            percent
        };
        let mut threshold = compute_threshold(input_window(window, reservation), effective_percent);
        if let Some(cap) = positive(cap) {
            threshold = threshold.min(cap.min(window));
        }
        threshold.min(window)
    }

    #[test]
    fn switch_warning_fires_exactly_at_the_incoming_routes_installed_trigger() {
        for (_start_name, _start_model, start) in routes() {
            for (_target_name, target_model, target) in routes() {
                for sent_cap in [None, Some(4_096)] {
                    let before = start;
                    let incoming = switched_route_output_reservation(&target, sent_cap);
                    let trigger = switch_preview_threshold(
                        PreviewEngine::BuiltIn {
                            threshold_percent: 0.5,
                            threshold_tokens_cap: None,
                        },
                        target.context_window,
                        || incoming,
                    );
                    assert_eq!(start, before);
                    assert_eq!(
                        trigger,
                        installed_threshold(target.context_window, 0.5, None, incoming)
                    );
                    let plan = hypothetical_route_plan(
                        target.context_window,
                        0.5,
                        Some(trigger),
                        incoming,
                    );
                    assert_eq!(
                        plan.input_window,
                        input_window(target.context_window, incoming)
                    );

                    for offset in [-40_000, -1, 0, 1, 40_000] {
                        let estimate = trigger.saturating_add_signed(offset);
                        let warning =
                            preflight_compression_warning(target_model, estimate, &target, trigger);
                        assert_eq!(warning.is_some(), estimate >= trigger);
                        if let Some(warning) = warning {
                            assert!(warning.contains(&format!(
                                "auto-compress at ~{}",
                                format_tokens(trigger)
                            )));
                            assert!(warning.contains(&format!(
                                "allows {}",
                                format_tokens(target.context_window)
                            )));
                        }
                    }
                }
            }
        }

        let nvidia = routes()[2].2;
        assert_eq!(
            switch_preview_threshold(
                PreviewEngine::BuiltIn {
                    threshold_percent: 0.5,
                    threshold_tokens_cap: None,
                },
                nvidia.context_window,
                || switched_route_output_reservation(&nvidia, None),
            ),
            86_016
        );
    }

    #[test]
    fn external_engine_uses_its_ratio_without_requesting_an_output_budget() {
        for (_target_name, target_model, target) in routes() {
            let trigger = MINIMUM_CONTEXT_LENGTH
                .max(target.context_window / 2)
                .min(target.context_window);
            let used_values = [
                1_000,
                trigger.saturating_sub(1),
                trigger,
                trigger.saturating_add(1),
                900_000,
            ];
            for used in used_values {
                let reservation_calls = Cell::new(0);
                let quoted = switch_preview_threshold(
                    PreviewEngine::External {
                        threshold_percent: 0.5,
                    },
                    target.context_window,
                    || {
                        reservation_calls.set(reservation_calls.get() + 1);
                        Some(32_768)
                    },
                );
                assert_eq!(quoted, trigger);
                assert_eq!(reservation_calls.get(), 0);
                let warning = preflight_compression_warning(target_model, used, &target, quoted);
                assert_eq!(warning.is_some(), used >= trigger);
                if used >= trigger {
                    assert!(warning.is_some_and(|text| {
                        text.contains(&format!("auto-compress at ~{}", format_tokens(trigger)))
                    }));
                }
            }
        }
    }

    #[test]
    fn hypothetical_triggers_stay_reachable_and_keep_the_reserved_input_window() {
        for window in [0, 1, 16_384, 200_000, 3_000_000] {
            for percent in [0.0, 0.1, 0.5, 1.5, f64::NAN] {
                for previewed in [None, Some(0), Some(5_000_000)] {
                    for reservation in [None, Some(4_096), Some(3_000_000)] {
                        let plan = hypothetical_route_plan(window, percent, previewed, reservation);
                        assert_eq!(plan.context_window, window);
                        if window > 0 {
                            assert!(plan.threshold_tokens <= window);
                            assert!(plan.input_window <= window);
                        }
                        assert_eq!(plan.input_window, input_window(window, reservation));
                        if previewed.is_none() {
                            let expected = scaled(window, ratio(percent, 0.0));
                            assert_eq!(
                                plan.threshold_tokens,
                                if window > 0 {
                                    expected.min(window)
                                } else {
                                    expected
                                }
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn built_in_preview_matches_the_live_trigger_for_every_cap() {
        for window in [16_384, 200_000, 512_000, 2_000_000] {
            for percent in [0.1, 0.5, 0.95] {
                for cap in [None, Some(1_000), Some(3_000_000)] {
                    for reservation in [None, Some(4_096), Some(65_535), Some(3_000_000)] {
                        let quoted = switch_preview_threshold(
                            PreviewEngine::BuiltIn {
                                threshold_percent: percent,
                                threshold_tokens_cap: cap,
                            },
                            window,
                            || reservation,
                        );
                        assert_eq!(
                            quoted,
                            installed_threshold(window, percent, cap, reservation)
                        );
                        assert!(quoted <= window);
                    }
                }
            }
        }
    }

    #[test]
    fn output_cap_retry_compresses_only_when_the_session_admits_it() {
        for enabled in [false, true] {
            for available in [200, 1_000, 4_096, 60_000] {
                for turns in [30, 47, 60] {
                    let mut rows = (0..turns).collect::<Vec<_>>();
                    let original_rows = rows.clone();
                    let admissions = Cell::new(0);
                    let summaries = Cell::new(0);
                    let recovery = recover_output_cap(
                        available,
                        150_000,
                        200_000,
                        |request| {
                            assert_eq!(request, 150_000);
                            admissions.set(admissions.get() + 1);
                            Ok::<bool, &str>(enabled)
                        },
                        |request| {
                            assert_eq!(request, 150_000);
                            summaries.set(summaries.get() + 1);
                            rows.clear();
                            Ok::<bool, &str>(false)
                        },
                    );
                    let OutputCapRecovery::Retry { max_output_tokens } = recovery else {
                        panic!("a completed optional pass must still retry");
                    };
                    assert!((1..=available).contains(&max_output_tokens));
                    assert_eq!(admissions.get(), 1);
                    assert_eq!(summaries.get(), usize::from(enabled));
                    if enabled {
                        assert_eq!(rows, Vec::<i32>::new());
                    } else {
                        assert_eq!(rows, original_rows);
                    }
                }
            }
        }
    }

    #[test]
    fn admission_and_compression_errors_still_retry_on_the_clamped_cap() {
        for admission_fails in [true, false] {
            for available in [200, 1_000, 60_000] {
                for turns in [30, 43, 50] {
                    let mut rows = (0..turns).collect::<Vec<_>>();
                    let original_rows = rows.clone();
                    let summaries = Cell::new(0);
                    let recovery = recover_output_cap(
                        available,
                        150_000,
                        200_000,
                        |_request| {
                            if admission_fails {
                                Err::<bool, &str>("legacy latch signature")
                            } else {
                                Ok::<bool, &str>(true)
                            }
                        },
                        |_request| {
                            summaries.set(summaries.get() + 1);
                            rows.clear();
                            Err::<bool, &str>("summary failed")
                        },
                    );
                    let OutputCapRecovery::Retry { max_output_tokens } = recovery else {
                        panic!("an optional-pass error must not end the turn");
                    };
                    assert!((1..=available).contains(&max_output_tokens));
                    assert_eq!(summaries.get(), usize::from(!admission_fails));
                    if admission_fails {
                        assert_eq!(rows, original_rows);
                    }
                }
            }
        }
    }

    #[test]
    fn a_deferred_compression_verdict_is_preserved() {
        let recovery = recover_output_cap(
            50_000,
            150_000,
            200_000,
            |_request| Ok::<bool, &str>(true),
            |_request| Ok::<bool, &str>(true),
        );
        assert_eq!(recovery, OutputCapRecovery::Deferred);
    }
}
