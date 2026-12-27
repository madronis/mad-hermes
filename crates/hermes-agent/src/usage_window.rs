//! Opt-in provider fallback for an exhausted included usage window.

#![forbid(unsafe_code)]

use serde_json::Value as JsonValue;

/// Structured code identifying the plan usage-window 402.
pub const USAGE_WINDOW_402_CODE: &str = "usage_window_and_credits_exhausted";
/// Maximum server-provided display-message characters retained.
pub const MAX_USAGE_WINDOW_MESSAGE_CHARS: usize = 500;

/// Billing classification for a provider failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassifiedUsageWindow {
    /// Whether this is the dedicated included-usage-window failure.
    pub usage_window: bool,
    /// Provider error class remains billing and never defaults to eager fallback.
    pub should_fallback: bool,
    /// Optional server-provided display wording.
    pub display_message: Option<String>,
}

/// Classify the dedicated provider usage-window 402, keeping every other 402 distinct.
#[must_use]
pub fn classify_usage_window_402(
    status_code: u16,
    provider: &str,
    base_url: &str,
    code: &str,
    body: Option<&JsonValue>,
) -> Option<ClassifiedUsageWindow> {
    if status_code != 402 || code != USAGE_WINDOW_402_CODE || !is_nous_route(provider, base_url) {
        return None;
    }
    Some(ClassifiedUsageWindow {
        usage_window: true,
        should_fallback: false,
        display_message: body.and_then(usage_window_display_message),
    })
}

/// Existing recovery facts that participate in fallback admission.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UsageWindowRouteFacts {
    /// A veto supplied by the active policy hooks.
    pub hook_declines_fallback: bool,
    /// Whether at least one configured fallback remains.
    pub has_fallback: bool,
    /// Whether rotating within the current credential pool may still recover.
    pub pool_may_recover: bool,
    /// Whether the failure came through an upstream aggregator.
    pub upstream_aggregator: bool,
    /// Whether the failure is a transport error, not a rate-limit class.
    pub transport_failure: bool,
    /// Current retry count, used only for transport fallback.
    pub retry_count: u32,
    /// Whether a wrapped output-cap budget forbids eager fallback.
    pub wrapped_output_cap_budget: Option<usize>,
    /// Reset supplied by the current error context, when one exists.
    pub error_reset_at: Option<f64>,
    /// Reset learned from the provider's usage headers.
    pub plan_reset_at: Option<f64>,
}

impl Default for UsageWindowRouteFacts {
    fn default() -> Self {
        Self {
            hook_declines_fallback: false,
            has_fallback: false,
            pool_may_recover: true,
            upstream_aggregator: false,
            transport_failure: false,
            retry_count: 0,
            wrapped_output_cap_budget: None,
            error_reset_at: None,
            plan_reset_at: None,
        }
    }
}

/// One gated usage-window recovery outcome.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UsageWindowFallbackDecision {
    /// Continue the ordinary terminal or retry handling without activating a route.
    Fallthrough,
    /// Activate the next configured route and bench the refused model until this reset.
    ActivateFallback {
        /// Provider-supplied reset, or `None` to use the normal route cooldown.
        reset_at: Option<f64>,
    },
}

/// Read the current opt-in and decide whether a usage-window failure may fail over.
///
/// The reader is invoked only after the ordinary route gates admit consideration,
/// and is invoked again on every call. Errors, malformed input, a warm cached
/// assumption, a hook veto, a missing route, and a viable credential-pool
/// recovery all fail closed without touching provider fallback safety.
#[must_use]
pub fn route_usage_window_fallback_with_reader<E>(
    classified: &ClassifiedUsageWindow,
    facts: &UsageWindowRouteFacts,
    mut read_current_config: impl FnMut() -> Result<String, E>,
) -> UsageWindowFallbackDecision {
    if !classified.usage_window
        || facts.hook_declines_fallback
        || !facts.has_fallback
        || facts.wrapped_output_cap_budget.is_some()
        || (facts.transport_failure && facts.retry_count < 2)
    {
        return UsageWindowFallbackDecision::Fallthrough;
    }
    if facts.pool_may_recover && !facts.upstream_aggregator {
        return UsageWindowFallbackDecision::Fallthrough;
    }
    let enabled = read_current_config().is_ok_and(|config| fallback_on_usage_window(&config));
    if !enabled {
        return UsageWindowFallbackDecision::Fallthrough;
    }
    UsageWindowFallbackDecision::ActivateFallback {
        reset_at: facts
            .error_reset_at
            .or(facts.plan_reset_at)
            .filter(|reset| reset.is_finite() && *reset > 0.0),
    }
}

const MAX_USAGE_WINDOW_CONFIG_BYTES: usize = 65_536;

/// Parse the opt-in from a bounded, complete current configuration document.
///
/// Boolean and quoted `true` are accepted. Missing, false, non-scalar, and
/// malformed values return false; no previous result is remembered.
#[must_use]
pub fn fallback_on_usage_window(config: &str) -> bool {
    if config.len() > MAX_USAGE_WINDOW_CONFIG_BYTES {
        return false;
    }
    let Ok(document) = serde_yaml_ng::from_str::<serde_yaml_ng::Value>(config) else {
        return false;
    };
    let Some(fallback) = mapping_get(&document, "fallback") else {
        return false;
    };
    let Some(value) = mapping_get(fallback, "on_usage_window") else {
        return false;
    };
    match value {
        serde_yaml_ng::Value::Bool(enabled) => *enabled,
        serde_yaml_ng::Value::String(enabled) => enabled.trim().eq_ignore_ascii_case("true"),
        _ => false,
    }
}

fn mapping_get<'a>(value: &'a serde_yaml_ng::Value, key: &str) -> Option<&'a serde_yaml_ng::Value> {
    value
        .as_mapping()?
        .get(serde_yaml_ng::Value::String(key.to_owned()))
}

fn is_nous_route(provider: &str, base_url: &str) -> bool {
    if provider.trim().eq_ignore_ascii_case("nous") {
        return true;
    }
    let url = base_url.trim().to_ascii_lowercase();
    let remainder = url
        .split_once("://")
        .map_or(url.as_str(), |(_, remainder)| remainder);
    let authority = remainder
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default()
        .rsplit('@')
        .next()
        .unwrap_or_default();
    let host = authority
        .rsplit_once(':')
        .filter(|(_, port)| port.bytes().all(|byte| byte.is_ascii_digit()))
        .map_or(authority, |(host, _)| host)
        .trim_end_matches('.');
    host == "nousresearch.com" || host.ends_with(".nousresearch.com")
}

fn usage_window_display_message(body: &JsonValue) -> Option<String> {
    let object = body.as_object()?;
    std::iter::once(object)
        .chain(object.get("error").and_then(JsonValue::as_object))
        .find_map(|holder| {
            holder
                .get("display_message")
                .and_then(JsonValue::as_str)
                .map(str::trim)
                .filter(|message| !message.is_empty())
                .map(|message| {
                    message
                        .chars()
                        .take(MAX_USAGE_WINDOW_MESSAGE_CHARS)
                        .collect()
                })
        })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{
        ClassifiedUsageWindow, UsageWindowFallbackDecision, UsageWindowRouteFacts,
        classify_usage_window_402, fallback_on_usage_window,
        route_usage_window_fallback_with_reader,
    };

    const RESET_AT: f64 = 1_900_000_000.0;

    fn route_facts() -> UsageWindowRouteFacts {
        UsageWindowRouteFacts {
            has_fallback: true,
            pool_may_recover: false,
            ..UsageWindowRouteFacts::default()
        }
    }

    #[test]
    fn defaults_require_an_explicit_route_and_exhausted_pool() {
        let defaults = UsageWindowRouteFacts::default();
        assert!(!defaults.has_fallback);
        assert!(defaults.pool_may_recover);
        let explicit_route = UsageWindowRouteFacts {
            has_fallback: true,
            ..UsageWindowRouteFacts::default()
        };
        for facts in [defaults, explicit_route] {
            let mut reads = 0_usize;
            let decision =
                route_usage_window_fallback_with_reader::<()>(&classified(), &facts, || {
                    reads = reads.saturating_add(1);
                    Ok("fallback: {on_usage_window: true}\n".to_owned())
                });
            assert_eq!(decision, UsageWindowFallbackDecision::Fallthrough);
            assert_eq!(reads, 0);
        }
    }

    fn classified() -> ClassifiedUsageWindow {
        let body = json!({
            "code": super::USAGE_WINDOW_402_CODE,
            "message": "Your included usage for today is used up."
        });
        let classified = classify_usage_window_402(
            402,
            "nous",
            "https://inference-api.nousresearch.com/v1",
            super::USAGE_WINDOW_402_CODE,
            Some(&body),
        );
        assert!(
            classified
                .as_ref()
                .is_some_and(|value| value.usage_window && !value.should_fallback)
        );
        classified.unwrap_or(ClassifiedUsageWindow {
            usage_window: false,
            should_fallback: false,
            display_message: None,
        })
    }

    #[test]
    fn routes_only_by_current_opt_in_and_honors_reset_and_hook_veto() {
        let cases = [
            ("fallback: {on_usage_window: \"true\"}\n", false, true),
            ("fallback: {on_usage_window: \"false\"}\n", false, false),
            ("{}\n", false, false),
            ("fallback: {on_usage_window: false}\n", false, false),
            ("fallback: {on_usage_window: true}\n", false, true),
            ("fallback: {on_usage_window: true}\n", true, false),
        ];
        for (config, hook_veto, expected_switch) in cases {
            let facts = UsageWindowRouteFacts {
                hook_declines_fallback: hook_veto,
                plan_reset_at: Some(RESET_AT),
                ..route_facts()
            };
            let mut reads = 0_usize;
            let decision =
                route_usage_window_fallback_with_reader::<()>(&classified(), &facts, || {
                    reads = reads.saturating_add(1);
                    Ok(config.to_owned())
                });
            if expected_switch {
                assert_eq!(
                    decision,
                    UsageWindowFallbackDecision::ActivateFallback {
                        reset_at: Some(RESET_AT)
                    },
                    "{config}"
                );
                assert_eq!(reads, 1);
            } else {
                assert_eq!(
                    decision,
                    UsageWindowFallbackDecision::Fallthrough,
                    "{config}"
                );
            }
        }
    }

    #[test]
    fn unreadable_and_malformed_current_configs_override_a_warm_enable() {
        for malformed in [false, true] {
            let mut responses = vec![
                Ok("fallback: {on_usage_window: true}\n".to_owned()),
                if malformed {
                    Ok("fallback: [".to_owned())
                } else {
                    Err("unreadable")
                },
                Ok("fallback: {on_usage_window: true}\n".to_owned()),
            ]
            .into_iter();
            let facts = UsageWindowRouteFacts {
                plan_reset_at: Some(RESET_AT),
                ..route_facts()
            };
            let first = route_usage_window_fallback_with_reader(&classified(), &facts, || {
                responses.next().unwrap_or(Err("missing fixture"))
            });
            assert_eq!(
                first,
                UsageWindowFallbackDecision::ActivateFallback {
                    reset_at: Some(RESET_AT)
                }
            );
            let second = route_usage_window_fallback_with_reader(&classified(), &facts, || {
                responses.next().unwrap_or(Err("missing fixture"))
            });
            assert_eq!(second, UsageWindowFallbackDecision::Fallthrough);
            let third = route_usage_window_fallback_with_reader(&classified(), &facts, || {
                responses.next().unwrap_or(Err("missing fixture"))
            });
            assert_eq!(
                third,
                UsageWindowFallbackDecision::ActivateFallback {
                    reset_at: Some(RESET_AT)
                }
            );
        }
    }

    #[test]
    fn all_existing_provider_fallback_safety_gates_stay_in_force() {
        let config = || Ok::<_, ()>("fallback: {on_usage_window: true}\n".to_owned());
        for facts in [
            UsageWindowRouteFacts {
                has_fallback: false,
                ..route_facts()
            },
            UsageWindowRouteFacts {
                pool_may_recover: true,
                ..route_facts()
            },
            UsageWindowRouteFacts {
                wrapped_output_cap_budget: Some(100),
                ..route_facts()
            },
            UsageWindowRouteFacts {
                transport_failure: true,
                retry_count: 1,
                ..route_facts()
            },
        ] {
            assert_eq!(
                route_usage_window_fallback_with_reader(&classified(), &facts, config),
                UsageWindowFallbackDecision::Fallthrough
            );
        }
        let facts = UsageWindowRouteFacts {
            pool_may_recover: true,
            upstream_aggregator: true,
            transport_failure: true,
            retry_count: 2,
            error_reset_at: Some(RESET_AT + 10.0),
            plan_reset_at: Some(RESET_AT),
            ..route_facts()
        };
        assert_eq!(
            route_usage_window_fallback_with_reader(&classified(), &facts, config),
            UsageWindowFallbackDecision::ActivateFallback {
                reset_at: Some(RESET_AT + 10.0)
            }
        );
    }

    #[test]
    fn classification_requires_exact_code_status_and_real_provider_route() {
        let body = json!({"display_message": "  usage used up  "});
        for (status, provider, code) in [
            (429, "nous", super::USAGE_WINDOW_402_CODE),
            (402, "other", super::USAGE_WINDOW_402_CODE),
            (402, "nous", "other_code"),
        ] {
            assert!(classify_usage_window_402(status, provider, "", code, Some(&body)).is_none());
        }
        let classified =
            classify_usage_window_402(402, "nous", "", super::USAGE_WINDOW_402_CODE, Some(&body));
        assert_eq!(
            classified
                .and_then(|value| value.display_message)
                .as_deref(),
            Some("usage used up")
        );
        assert!(
            classify_usage_window_402(
                402,
                "",
                "https://nousresearch.com.invalid/v1",
                super::USAGE_WINDOW_402_CODE,
                None
            )
            .is_none()
        );
    }

    #[test]
    fn bare_hosts_ports_paths_and_trailing_dots_match_the_provider_route() {
        for base_url in [
            "inference-api.nousresearch.com/v1",
            "inference-api.nousresearch.com:443/v1",
            "inference-api.nousresearch.com./v1",
            "NOUSRESEARCH.COM.",
            "https://inference-api.nousresearch.com./v1",
        ] {
            assert!(
                classify_usage_window_402(402, "", base_url, super::USAGE_WINDOW_402_CODE, None)
                    .is_some(),
                "{base_url}"
            );
        }
        for base_url in [
            "nousresearch.com.invalid/v1",
            "https://notnousresearch.com/v1",
            "/v1",
        ] {
            assert!(
                classify_usage_window_402(402, "", base_url, super::USAGE_WINDOW_402_CODE, None)
                    .is_none(),
                "{base_url}"
            );
        }
    }

    #[test]
    fn config_parser_fails_closed_on_every_non_boolean_or_unknown_shape() {
        for config in [
            "",
            "fallback: [",
            "fallback: {on_usage_window: yes}",
            "fallback: {on_usage_window: 1}",
            "fallback: {on_usage_window: [true]}",
            "fallback: {on_usage_window: null}",
        ] {
            assert!(!fallback_on_usage_window(config), "{config}");
        }
        assert!(fallback_on_usage_window(
            "fallback: {on_usage_window: true}\n"
        ));
        assert!(fallback_on_usage_window(
            "fallback: {on_usage_window: \"TRUE\"}\n"
        ));
        let oversized = format!(
            "fallback: {{on_usage_window: true}}\n#{}",
            "x".repeat(super::MAX_USAGE_WINDOW_CONFIG_BYTES)
        );
        assert!(oversized.len() > super::MAX_USAGE_WINDOW_CONFIG_BYTES);
        assert!(!fallback_on_usage_window(&oversized));
    }
}
