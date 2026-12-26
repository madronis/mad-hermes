//! The skill secret prompt: when a skill with a missing required
//! environment variable may ask for its value.
//!
//! A local viewer's turn binds a secret-capture callback so a skill load
//! missing a required variable can ask the person for the value through a
//! secure prompt. Whether anyone can answer is decided where the prompt is
//! raised, not where the turn binds its callback: a job run from an open
//! chat inherits that chat's callback with its context, so a binding-level
//! check would still hold the job on the chat's prompt for the whole
//! [`SECRET_PROMPT_TIMEOUT_S`].
//!
//! The rule is [`no_user_can_answer`]: a single-query run (it ends its run),
//! a scheduled job (even one started from an open chat), and an unattended
//! surface (a messaging platform, an API turn) each have nobody to type the
//! value, so their capture returns the missing names with the setup hint at
//! once - the skill still loads, with the missing variable reported as
//! before - while an interactive local turn keeps its prompt.

/// Seconds a bound secret prompt waits for the viewer's value.
///
/// A run nobody can answer never waits a second of it: the capture returns
/// the setup note at once instead of parking the tool call.
pub const SECRET_PROMPT_TIMEOUT_S: u64 = 120;

/// How the run carrying a skill was started.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SecretPromptRun {
    /// A local viewer's interactive turn: a person is there to answer.
    #[default]
    Interactive,
    /// A single-query run: it ends its run, so nobody can answer a prompt.
    Finite,
    /// A scheduled job: even one started from an open chat, which inherits
    /// that chat's callback with its context, has nobody typing the value.
    Scheduled,
    /// An unattended surface (a messaging platform, an API turn): no
    /// callback can prompt, so the setup hint is returned instead.
    Unattended,
}

/// Whether the run has nobody who can type a missing secret's value.
///
/// The same rule the vault prompts use: a single-query run, a scheduled job,
/// or an unattended surface never asks, whatever callback the run inherited.
#[must_use]
pub fn no_user_can_answer(run: SecretPromptRun) -> bool {
    matches!(
        run,
        SecretPromptRun::Finite | SecretPromptRun::Scheduled | SecretPromptRun::Unattended
    )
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
/// Every local viewer turn does, whatever query form started it: whether
/// anyone can answer is [`no_user_can_answer`]'s business, decided where the
/// prompt is raised. An unattended surface has no viewer to ask, so it never
/// binds.
#[must_use]
pub fn binds_turn_secret_callback(run: SecretPromptRun) -> bool {
    !matches!(run, SecretPromptRun::Unattended)
}

/// Capture one skill load's required environment variables.
///
/// `present` answers whether a named variable already holds a value.
/// `callback_bound` says whether the turn bound the secret-capture callback -
/// a job started from an open chat inherits that chat's callback, so a
/// bound callback is not proof anyone can answer. The run decides here, at
/// the point the prompt would be raised: when [`no_user_can_answer`] the
/// capture never asks and returns at once with the missing names and the
/// setup hint; otherwise a bound callback is the only path that asks for a
/// value, so the tool call waits only when someone can answer.
#[must_use]
pub fn capture_required_environment_variables(
    entries: &[RequiredEnvEntry],
    present: impl Fn(&str) -> bool,
    run: SecretPromptRun,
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
    // Checked here, not where the turn binds its callback: a job started
    // from an open chat inherits that chat's callback with its context, and
    // asking would hold the tool for the prompt's whole timeout.
    let callback = if no_user_can_answer(run) {
        false
    } else {
        callback_bound
    };
    RequiredEnvCapture {
        missing_names,
        prompted: callback,
        gateway_setup_hint: !callback,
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
    fn a_run_nobody_can_answer_never_asks_for_the_secret() {
        // A single-query run, and a scheduled job started from an open chat
        // that inherits the chat's callback with its context: each would
        // hold the skill load for the whole prompt timeout, then return
        // this same result.
        for run in [
            SecretPromptRun::Finite,
            SecretPromptRun::Scheduled,
            SecretPromptRun::Unattended,
        ] {
            assert!(no_user_can_answer(run), "{run:?} has nobody to ask");
            let capture = capture_required_environment_variables(&entries(), partial, run, true);
            assert_eq!(capture.missing_names, vec!["OTHER_KEY".to_owned()]);
            assert!(!capture.prompted, "{run:?} never asks for the value");
            assert!(capture.gateway_setup_hint, "{run:?} carries the hint");
        }
    }

    #[test]
    fn an_interactive_local_turn_still_prompts() {
        assert!(binds_turn_secret_callback(SecretPromptRun::Interactive));
        assert!(!no_user_can_answer(SecretPromptRun::Interactive));
        let capture = capture_required_environment_variables(
            &entries(),
            partial,
            SecretPromptRun::Interactive,
            true,
        );
        assert_eq!(capture.missing_names, vec!["OTHER_KEY".to_owned()]);
        assert!(capture.prompted, "the viewer was asked for the value");
        assert!(!capture.gateway_setup_hint);
    }

    #[test]
    fn every_local_viewer_turn_binds_the_callback() {
        // Whether anyone can answer is decided where the prompt is raised,
        // not where the turn binds its callback, so a finite local query
        // still binds: the capture's run check does the refusing.
        assert!(binds_turn_secret_callback(SecretPromptRun::Finite));
        // An unattended surface has no viewer to ask.
        assert!(!binds_turn_secret_callback(SecretPromptRun::Unattended));
    }

    #[test]
    fn an_unbound_interactive_turn_returns_the_hint_without_asking() {
        let capture = capture_required_environment_variables(
            &entries(),
            none_present,
            SecretPromptRun::Interactive,
            false,
        );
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
        for run in [
            SecretPromptRun::Interactive,
            SecretPromptRun::Finite,
            SecretPromptRun::Scheduled,
            SecretPromptRun::Unattended,
        ] {
            let capture = capture_required_environment_variables(&entries(), ready, run, true);
            assert_eq!(capture.missing_names.len(), 0);
            assert!(!capture.prompted);
            assert!(!capture.gateway_setup_hint);
        }
    }
}
