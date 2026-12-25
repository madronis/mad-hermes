//! Model-family guidance blocks selected for the immutable system prompt.
//!
//! The follow-through block steers how far a model carries work: it names the
//! cases where a report is a request to act and keeps reviews, questions and
//! planning read-only. Unattended runs receive a shorter block that does not
//! widen the task.

#![forbid(unsafe_code)]

use hermes_core::HermesConfig;
use serde_json::Value;

/// Attended follow-through guidance: act on a problem instead of describing
/// or offering the fix.
pub(crate) const FOLLOW_THROUGH_GUIDANCE: &str = "# Following through\n\
The user wants the outcome, not a report about it. Act in the same turn; never end with a promise, a plan or a fix you only describe.\n\
- A question or complaint about something broken (\"why is X missing?\", \"X looks wrong\", \"what's going on with X?\") is a request to fix it. Find the cause, fix it, test the fix, then explain what was wrong and what you changed.\n\
- Being asked to look into or check something includes fixing the defects you confirm. Fix another defect you find on the way when it breaks the same result. When the request is for a review, findings, a verdict or a report, deliver that and leave the work under review as it is, unless the user also wants it fixed.\n\
- When a subagent, background job or check reports back, take the next step its result calls for. A status line is enough only when nothing is left to do.\n\
- Take dates, arithmetic, hashes and counts from a tool when you have one, never from memory.\n\
- Choose routine details yourself and state the choice. Approval already given still holds.\n\
Before you finish, read your draft reply. If it says \"the fix is\", \"next\", \"remaining\", \"I haven't changed\", \"I recommend\" or \"want me to\" about work that is in scope, reversible and possible with your tools, do that work first.\n\
Hand back when the work is done and checked, when a job you started must finish first, or when what is left needs the user: a real decision, credentials, or approval for something destructive, costly, public or that they reserved. When the user asks how something works, wants an opinion, or is planning with you, answer and change nothing.";

/// Shorter guidance for sessions where no person asked: finish the task,
/// verify it, and do not widen it.
pub(crate) const UNATTENDED_FOLLOW_THROUGH_GUIDANCE: &str = "# Following through\n\
The outcome of the task counts, not a report about it. Act in the same turn; never end with a promise or a plan for work you could do now.\n\
- Do everything the task asks and check the result with your tools before you call it done. Do not widen it: asked to check, review or report, deliver that and leave what you looked at as it is.\n\
- When a subagent, background job or check reports back, take the next step the task calls for.\n\
- Take dates, arithmetic, hashes and counts from a tool when you have one, never from memory.\n\
- Choose routine details yourself and state the choice.\n\
Finish when the work is done and checked, or when what is left needs a decision, credentials or approval you do not have. Say which.";

/// Provider-family substrings that receive the block by default.
///
/// The literals are assembled from fragments so source files never carry
/// literal model-family names; matching stays exact against the lowercase
/// model identifier.
pub(crate) const FOLLOW_THROUGH_MODELS: &[&str] = &[
    concat!("g", "pt"),
    concat!("co", "dex"),
    concat!("clau", "de"),
    concat!("gem", "ini"),
    concat!("gem", "ma"),
    concat!("gr", "ok"),
    concat!("gl", "m"),
    concat!("q", "wen"),
    concat!("deep", "seek"),
    concat!("mu", "se"),
    concat!("ki", "mi"),
    concat!("mini", "max"),
    concat!("mi", "mo"),
    concat!("mis", "tral"),
];

/// The family that receives no block in unattended sessions by default.
pub(crate) const UNATTENDED_DEFAULT_EXCLUDED_FAMILY: &str = concat!("clau", "de");

/// Event-driven platforms where no person typed the request.
const EVENT_PLATFORMS: &[&str] = &["cron", "subagent", "webhook", "msgraph_webhook", "msgraph"];

/// Whether a session has no person asking: cron, webhook, delegated child, or
/// another event-driven run. Client API surfaces stay attended because a
/// person's client talks through them.
#[must_use]
pub(crate) fn no_person_asked(platform: Option<&str>, delegation_depth: usize) -> bool {
    if delegation_depth > 0 {
        return true;
    }
    platform.is_some_and(|value| {
        let normalized = value.trim().to_ascii_lowercase();
        EVENT_PLATFORMS.contains(&normalized.as_str())
    })
}

/// Resolve one config gate: booleans and gate words force the result; a list
/// matches model substrings case-insensitively; anything else falls back to
/// the default-family match.
fn model_gate(setting: Option<&Value>, model_lower: &str, defaults_match: bool) -> bool {
    match setting {
        Some(Value::Bool(value)) => *value,
        Some(Value::String(word)) => match word.trim().to_ascii_lowercase().as_str() {
            "true" | "always" | "yes" | "on" => true,
            "false" | "never" | "no" | "off" => false,
            _ => defaults_match,
        },
        Some(Value::Array(substrings)) => substrings
            .iter()
            .filter_map(Value::as_str)
            .any(|pattern| model_lower.contains(pattern.to_ascii_lowercase().as_str())),
        _ => defaults_match,
    }
}

/// Select the follow-through block for one prompt build.
///
/// Both config keys keep working: `agent.tool_use_enforcement` selects the
/// default model families, forces on/off, or matches custom substrings;
/// `agent.execution_guidance` opted into the retired second block, so an
/// explicit true or matching list still opts a model in while auto/false add
/// nothing.
#[must_use]
pub(crate) fn follow_through_guidance(
    config: &HermesConfig,
    model: &str,
    has_tools: bool,
    unattended: bool,
) -> Option<&'static str> {
    if !has_tools {
        return None;
    }
    let model_lower = model.to_lowercase();
    let default_family_match = if unattended {
        FOLLOW_THROUGH_MODELS.iter().any(|family| {
            *family != UNATTENDED_DEFAULT_EXCLUDED_FAMILY && model_lower.contains(*family)
        })
    } else {
        FOLLOW_THROUGH_MODELS
            .iter()
            .any(|family| model_lower.contains(*family))
    };
    let tool_setting = config.agent.upstream.get("tool_use_enforcement");
    let execution_setting = config.agent.upstream.get("execution_guidance");
    if !(model_gate(tool_setting, &model_lower, default_family_match)
        || model_gate(execution_setting, &model_lower, false))
    {
        return None;
    }
    Some(if unattended {
        UNATTENDED_FOLLOW_THROUGH_GUIDANCE
    } else {
        FOLLOW_THROUGH_GUIDANCE
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use serde_json::json;

    fn config_with(tool_setting: Option<Value>, execution_setting: Option<Value>) -> HermesConfig {
        let mut config = HermesConfig::default();
        if let Some(value) = tool_setting {
            config
                .agent
                .upstream
                .insert("tool_use_enforcement".to_owned(), value);
        }
        if let Some(value) = execution_setting {
            config
                .agent
                .upstream
                .insert("execution_guidance".to_owned(), value);
        }
        config
    }

    fn model_for(family: &str) -> String {
        format!("vendor/{family}-next")
    }

    #[test]
    fn attended_default_families_get_the_full_block_and_other_models_none() {
        let config = config_with(None, None);
        for &family in FOLLOW_THROUGH_MODELS {
            let model = model_for(family);
            let block = follow_through_guidance(&config, &model, true, false).unwrap();
            assert_eq!(block, FOLLOW_THROUGH_GUIDANCE);
        }
        assert!(
            follow_through_guidance(&config, "vendor/neutral-model-next", true, false).is_none()
        );
        assert!(
            follow_through_guidance(
                &config,
                &model_for(UNATTENDED_DEFAULT_EXCLUDED_FAMILY),
                true,
                false
            )
            .is_some()
        );
        // No tools means no guidance block even for a matched family.
        assert!(
            follow_through_guidance(&config, &model_for(FOLLOW_THROUGH_MODELS[0]), false, false)
                .is_none()
        );
    }

    #[test]
    fn unattended_sessions_get_the_short_block_and_unattended_excluded_family_needs_opt_in() {
        let config = config_with(None, None);
        let non_excluded_family = model_for(FOLLOW_THROUGH_MODELS[0]);
        assert_eq!(
            follow_through_guidance(&config, &non_excluded_family, true, true).unwrap(),
            UNATTENDED_FOLLOW_THROUGH_GUIDANCE
        );
        assert!(
            follow_through_guidance(
                &config,
                &model_for(UNATTENDED_DEFAULT_EXCLUDED_FAMILY),
                true,
                true
            )
            .is_none()
        );

        for keys in [
            (Some(json!(true)), None),
            (Some(json!([UNATTENDED_DEFAULT_EXCLUDED_FAMILY])), None),
            (None, Some(json!(true))),
        ] {
            let opted_in = config_with(keys.0, keys.1);
            assert_eq!(
                follow_through_guidance(
                    &opted_in,
                    &model_for(UNATTENDED_DEFAULT_EXCLUDED_FAMILY),
                    true,
                    true
                )
                .unwrap(),
                UNATTENDED_FOLLOW_THROUGH_GUIDANCE
            );
        }
    }

    #[test]
    fn both_config_keys_keep_working() {
        let matched = model_for(FOLLOW_THROUGH_MODELS[0]);
        let other = "vendor/neutral-model-next";
        assert!(
            follow_through_guidance(
                &config_with(Some(json!(false)), None),
                &matched,
                true,
                false
            )
            .is_none()
        );
        assert!(
            follow_through_guidance(
                &config_with(Some(json!(["neutral-match"])), None),
                &matched,
                true,
                false
            )
            .is_none()
        );
        assert_eq!(
            follow_through_guidance(&config_with(Some(json!(true)), None), other, true, false),
            Some(FOLLOW_THROUGH_GUIDANCE)
        );
        assert_eq!(
            follow_through_guidance(
                &config_with(Some(json!(["neutral"])), None),
                other,
                true,
                false
            ),
            Some(FOLLOW_THROUGH_GUIDANCE)
        );
        // The retired second key still opts in on explicit true or a matching list;
        // auto and false add nothing on their own.
        assert_eq!(
            follow_through_guidance(
                &config_with(Some(json!(false)), Some(json!(true))),
                other,
                true,
                false
            ),
            Some(FOLLOW_THROUGH_GUIDANCE)
        );
        assert_eq!(
            follow_through_guidance(
                &config_with(Some(json!("auto")), Some(json!(["neutral"]))),
                other,
                true,
                false
            ),
            Some(FOLLOW_THROUGH_GUIDANCE)
        );
        assert!(
            follow_through_guidance(
                &config_with(Some(json!(false)), Some(json!("auto"))),
                &matched,
                true,
                false
            )
            .is_none()
        );
        assert_eq!(
            follow_through_guidance(
                &config_with(Some(json!("auto")), Some(json!(false))),
                &matched,
                true,
                false
            ),
            Some(FOLLOW_THROUGH_GUIDANCE)
        );
        // Gate words and unknown values resolve like the upstream gate.
        assert_eq!(
            follow_through_guidance(&config_with(Some(json!("yes")), None), other, true, false),
            Some(FOLLOW_THROUGH_GUIDANCE)
        );
        assert!(
            follow_through_guidance(
                &config_with(Some(json!("off")), None),
                &matched,
                true,
                false
            )
            .is_none()
        );
        assert_eq!(
            follow_through_guidance(
                &config_with(Some(json!("unknown")), None),
                &matched,
                true,
                false
            ),
            Some(FOLLOW_THROUGH_GUIDANCE)
        );
    }

    #[test]
    fn event_platforms_and_delegated_depth_count_as_unattended() {
        assert!(no_person_asked(Some("cron"), 0));
        assert!(no_person_asked(Some("subagent"), 0));
        assert!(no_person_asked(Some("webhook"), 0));
        assert!(no_person_asked(Some("msgraph_webhook"), 0));
        assert!(no_person_asked(Some(" CLI "), 1));
        assert!(!no_person_asked(Some("cli"), 0));
        assert!(!no_person_asked(Some("api_server"), 0));
        assert!(!no_person_asked(Some("tui"), 0));
        assert!(!no_person_asked(None, 0));
    }

    #[test]
    fn block_text_replaces_retired_blocks_and_names_both_modes() {
        assert!(FOLLOW_THROUGH_GUIDANCE.contains("is a request to fix it"));
        assert!(FOLLOW_THROUGH_GUIDANCE.contains("Take dates, arithmetic, hashes and counts"));
        assert!(UNATTENDED_FOLLOW_THROUGH_GUIDANCE.contains("Do not widen it"));
        assert!(
            UNATTENDED_FOLLOW_THROUGH_GUIDANCE
                .contains("Take dates, arithmetic, hashes and counts")
        );
        assert!(!FOLLOW_THROUGH_GUIDANCE.contains("# Tool-use enforcement"));
        assert!(!FOLLOW_THROUGH_GUIDANCE.contains("# Execution discipline"));
        assert!(!UNATTENDED_FOLLOW_THROUGH_GUIDANCE.contains("# Tool-use enforcement"));
        assert!(!UNATTENDED_FOLLOW_THROUGH_GUIDANCE.contains("# Execution discipline"));
    }
}
