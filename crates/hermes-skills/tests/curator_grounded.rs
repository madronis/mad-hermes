#![forbid(unsafe_code)]
//! Grounded integration tests for the learning curator's nudge cadence.

use hermes_skills::{LearningCurator, LearningNudgeConfig};

#[test]
fn config_defaults_are_equal_and_custom_values_differ() {
    let first = LearningNudgeConfig::default();
    let second = LearningNudgeConfig::default();
    assert_eq!(first, second);
    assert_eq!(first.min_tool_calls, second.min_tool_calls);
    assert_eq!(
        first.min_turns_between_nudges,
        second.min_turns_between_nudges
    );

    let custom = LearningNudgeConfig {
        min_tool_calls: 4,
        min_turns_between_nudges: 2,
    };
    assert_ne!(first, custom);
}

#[test]
fn curator_default_matches_new_with_default_config() {
    let from_default = LearningCurator::default();
    let from_new = LearningCurator::new(LearningNudgeConfig::default());
    assert_eq!(
        from_default.turns_since_nudge(),
        from_new.turns_since_nudge()
    );
    assert_eq!(from_default, from_new);
}

#[test]
fn record_nudge_resets_the_cadence_window() {
    let config = LearningNudgeConfig {
        min_tool_calls: 1,
        min_turns_between_nudges: 2,
    };
    let mut curator = LearningCurator::new(config);
    for _ in 0..5 {
        let _nudged = curator.should_nudge(0, false);
    }
    assert_ne!(curator.turns_since_nudge(), 0);

    curator.record_nudge();
    assert_eq!(curator.turns_since_nudge(), 0);

    curator.record_nudge();
    assert_eq!(curator.turns_since_nudge(), 0);
}

#[test]
fn should_nudge_stays_quiet_until_the_window_elapses() {
    let config = LearningNudgeConfig {
        min_tool_calls: 2,
        min_turns_between_nudges: 5,
    };
    let mut curator = LearningCurator::new(config);

    assert!(!curator.should_nudge(99, false));
    assert!(!curator.should_nudge(99, true));

    for _ in 0..10 {
        assert!(!curator.should_nudge(0, false));
    }

    assert!(curator.should_nudge(2, false));
}

#[test]
fn should_nudge_triggers_on_error_recovery_after_window() {
    let config = LearningNudgeConfig {
        min_tool_calls: 3,
        min_turns_between_nudges: 4,
    };
    let mut curator = LearningCurator::new(config);
    assert!(!curator.should_nudge(0, true));

    for _ in 0..10 {
        let _nudged = curator.should_nudge(0, false);
    }
    assert!(curator.should_nudge(0, true));
}

#[test]
fn should_nudge_respects_record_nudge_before_window_elapses() {
    let config = LearningNudgeConfig {
        min_tool_calls: 1,
        min_turns_between_nudges: 3,
    };
    let mut curator = LearningCurator::new(config);
    curator.record_nudge();
    assert_eq!(curator.turns_since_nudge(), 0);

    assert!(!curator.should_nudge(9, false));
    assert!(!curator.should_nudge(9, false));

    for _ in 0..10 {
        let _nudged = curator.should_nudge(0, false);
    }
    assert!(curator.should_nudge(9, false));
}

#[test]
fn render_nudge_hint_is_stable_and_non_empty() {
    let config = LearningNudgeConfig {
        min_tool_calls: 2,
        min_turns_between_nudges: 1,
    };
    let first = LearningCurator::new(config);
    let second = LearningCurator::new(config);
    let hint_a = first.render_nudge_hint();
    let hint_b = second.render_nudge_hint();
    assert_ne!(hint_a, "");
    assert_eq!(hint_a, hint_b);
    assert_eq!(hint_a, first.render_nudge_hint());
}
