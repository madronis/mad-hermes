//! The skill secret prompt: when a skill with a missing required
//! environment variable may ask for its value.
//!
//! A local viewer's turn binds a secret-capture callback so a skill load
//! missing a required variable can ask the person for the value through a
//! secure prompt. A finite run - a single-query run - ends its run and has
//! no person to answer a prompt, the same reason the approval gate skips
//! waiting for one: binding the callback would leave the skill load parked
//! for the whole [`SECRET_PROMPT_TIMEOUT_S`] before the tool returns the
//! same "setup needed" note anyway. The skill still loads, with the missing
//! variable reported as before.
//!
//! Unattended surfaces (a messaging platform, an API turn) never bind the
//! callback at all: they get the setup hint without prompting.

/// Seconds a bound secret prompt waits for the viewer's value.
///
/// A run nobody can answer never waits a second of it: the capture returns
/// the setup note at once instead of parking the tool call.
pub const SECRET_PROMPT_TIMEOUT_S: u64 = 120;

/// How the run carrying a skill was started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SecretPromptRun {
    /// A local viewer's interactive turn: a person is there to answer.
    Interactive,
    /// A single-query run: it ends its run, so nobody can answer a prompt.
    Finite,
    /// An unattended surface (a messaging platform, an API turn): no
    /// callback can prompt, so the setup hint is returned instead.
    Unattended,
}

/// One required environment variable a skill declares.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequiredEnvEntry {
    /// Environment variable name.
    pub name: String,
    /// Prompt shown when asking for the value.
    pub prompt: String,
}

impl RequiredEnvEntry {
    /// Declare one required variable.
    #[must_use]
    pub fn new(name: impl Into<String>, prompt: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            prompt: prompt.into(),
        }
    }
}

/// What a skill load's required-variable capture decided.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequiredEnvCapture {
    /// Required variables the environment does not hold.
    pub missing_names: Vec<String>,
    /// Whether the capture asked the viewer for the value (so the tool call
    /// waited for it); `false` means the setup note returned immediately.
    pub prompted: bool,
    /// Whether the result carries the setup hint naming the missing
    /// variables, for surfaces that cannot prompt.
    pub gateway_setup_hint: bool,
}

/// Whether a turn binds its secret-capture callback at all.
///
/// Only a local viewer's interactive turn does: a finite run has no person
/// to answer, and an unattended surface has no viewer to ask.
#[must_use]
pub fn binds_turn_secret_callback(run: SecretPromptRun) -> bool {
    matches!(run, SecretPromptRun::Interactive)
}

/// Capture one skill load's required environment variables.
///
/// `present` answers whether a named variable already holds a value.
/// `callback_bound` says whether the turn bound the secret-capture callback
/// (see [`binds_turn_secret_callback`]); a bound callback is the only path
/// that asks for a value, so the tool call waits only when someone can
/// answer. Everything else returns at once with the missing names and the
/// setup hint.
#[must_use]
pub fn capture_required_environment_variables(
    entries: &[RequiredEnvEntry],
    present: impl Fn(&str) -> bool,
    callback_bound: bool,
) -> RequiredEnvCapture {
    let missing_names = entries
        .iter()
        .filter(|entry| !present(entry.name.as_str()))
        .map(|entry| entry.name.clone())
        .collect::<Vec<_>>();
    if missing_names.is_empty() {
        return RequiredEnvCapture {
            missing_names,
            prompted: false,
            gateway_setup_hint: false,
        };
    }
    let prompted = callback_bound;
    RequiredEnvCapture {
        missing_names,
        prompted,
        gateway_setup_hint: !prompted,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries() -> Vec<RequiredEnvEntry> {
        vec![
            RequiredEnvEntry::new("HOME_KEY", "the home key"),
            RequiredEnvEntry::new("OTHER_KEY", "the other key"),
        ]
    }

    /// A predicate holding only the home key.
    fn partial(name: &str) -> bool {
        name == "HOME_KEY"
    }

    fn none_present(_name: &str) -> bool {
        false
    }

    #[test]
    fn a_finite_turn_skips_the_secret_prompt_and_returns_immediately() {
        // A single-query run ends its run and has nobody to answer a prompt:
        // the turn never binds the callback.
        assert!(!binds_turn_secret_callback(SecretPromptRun::Finite));
        let capture = capture_required_environment_variables(&entries(), partial, false);
        assert_eq!(capture.missing_names, vec!["OTHER_KEY".to_owned()]);
        assert!(!capture.prompted, "nobody was asked to type the value");
        assert!(capture.gateway_setup_hint);
    }

    #[test]
    fn an_interactive_local_turn_still_prompts() {
        assert!(binds_turn_secret_callback(SecretPromptRun::Interactive));
        let capture = capture_required_environment_variables(&entries(), partial, true);
        assert_eq!(capture.missing_names, vec!["OTHER_KEY".to_owned()]);
        assert!(capture.prompted, "the viewer was asked for the value");
        assert!(!capture.gateway_setup_hint);
    }

    #[test]
    fn an_unattended_surface_never_binds_the_callback() {
        assert!(!binds_turn_secret_callback(SecretPromptRun::Unattended));
        let capture = capture_required_environment_variables(&entries(), none_present, false);
        assert_eq!(
            capture.missing_names,
            vec!["HOME_KEY".to_owned(), "OTHER_KEY".to_owned()]
        );
        assert!(!capture.prompted);
        assert!(capture.gateway_setup_hint);
    }

    #[test]
    fn a_ready_environment_prompts_nothing() {
        let ready = |_name: &str| true;
        for bound in [true, false] {
            let capture = capture_required_environment_variables(&entries(), ready, bound);
            assert!(capture.missing_names.is_empty());
            assert!(!capture.prompted);
            assert!(!capture.gateway_setup_hint);
        }
    }
}
