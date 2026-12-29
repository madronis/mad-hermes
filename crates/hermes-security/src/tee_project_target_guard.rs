//! The `tee` rule for a project's env and config files.
//!
//! `tee` copies its standard input into every file named as an operand, so
//! `echo x | tee .env` overwrites the project's environment file and
//! `tee a/config.yaml` rewrites its configuration, exactly as a redirect would.
//! Either write asks for approval. The operand may sit under any directory, may
//! carry the shell's quotes, and the write still counts when more of the
//! command follows it (`tee .env; ls`).
//!
//! A project keeps several env files side by side, and the suffix belongs to
//! the file name: `.env.local`, `.env.production` and `.env.example` each match
//! as a whole. Only a target that ends the shell word counts, so
//! `tee config.yaml.bak` and `tee .envrc` name other files and stay quiet.
//!
//! After `tee` the target is searched for by its bare file name, never as a
//! directory run that leads up to it. After a free `.*` the bare name matches
//! exactly when `<dir>/.../<name>` does, while the longer form walks the
//! directory run again from every position the `.*` gives up, which on a long
//! word without spaces (a file passed as base64) costs quadratic time. The
//! rule ignores letter case and crosses line breaks, as the upstream rule does.
//!
//! [`detect_tee_project_target`] is a pure function of the command text. It
//! compiles one regular expression the first time it is called, and the
//! `regex` engine never backtracks: the scan takes time linear in the length
//! of the command.

#![forbid(unsafe_code)]

use std::sync::LazyLock;

use regex::{Regex, RegexBuilder};

/// Description reported by the approval rule when `tee` writes a project env or
/// config file.
pub const TEE_PROJECT_TARGET_DESCRIPTION: &str = "overwrite project env/config via tee";

/// `tee` as a word, any text, then the target with an optional quote on either
/// side, ending the shell word.
///
/// The target is `.env` with an optional suffix (`.env.local`, `.env.example`)
/// or `config.yaml`. The last group stands where the upstream rule keeps a
/// lookahead for what follows the target: the `regex` engine has no
/// lookaround, and for a yes-or-no answer consuming that character tests the
/// same condition.
const TEE_PROJECT_TARGET_SOURCE: &str =
    r#"\btee\b.*["']?(?:\.env(?:\.[^/\s"'`]+)?|config\.yaml)["']?(?:[\s;&|<>"']|$)"#;

/// The compiled rule, or `None` when the `regex` engine refused its source.
static TEE_PROJECT_TARGET_PATTERN: LazyLock<Option<Regex>> = LazyLock::new(|| {
    RegexBuilder::new(TEE_PROJECT_TARGET_SOURCE)
        .case_insensitive(true)
        .dot_matches_new_line(true)
        .build()
        .ok()
});

/// Whether `command` has `tee` write a project env or config file. A rule the
/// `regex` engine refused never clears a command.
#[must_use]
fn writes_project_target(pattern: Option<&Regex>, command: &str) -> bool {
    pattern.is_none_or(|compiled| compiled.is_match(command))
}

/// The approval rule a `tee` into a project env or config file raises, if
/// `command` runs one.
///
/// The operand may sit under any directory, may carry the shell's quotes, and
/// keeps its whole name: `.env`, `.env.local` and `.env.example` are each a
/// target, and so is `config.yaml`. Whatever else the command does before or
/// after the write does not matter. `None` means no such write.
///
/// The scan is a single pass over `command`, so a long word after an earlier
/// `tee` costs time in proportion to its length.
#[must_use]
pub fn detect_tee_project_target(command: &str) -> Option<&'static str> {
    writes_project_target(TEE_PROJECT_TARGET_PATTERN.as_ref(), command)
        .then_some(TEE_PROJECT_TARGET_DESCRIPTION)
}

#[cfg(test)]
mod tests {
    use super::{
        TEE_PROJECT_TARGET_DESCRIPTION, TEE_PROJECT_TARGET_PATTERN, detect_tee_project_target,
        writes_project_target,
    };

    #[test]
    fn tee_into_a_project_env_or_config_asks() {
        for command in [
            "echo x | tee .env",
            "echo x | tee a/b/.env",
            "echo x | tee -a ./.env.local",
            "echo x | tee 'a b/.env'",
            "echo x | tee \"../conf/config.yaml\"",
            "echo x | tee a/config.yaml; ls",
            "echo start | tee .env; printf '%s' 'Qx/9+k' | base64 -d > img.png",
        ] {
            assert_eq!(
                detect_tee_project_target(command),
                Some(TEE_PROJECT_TARGET_DESCRIPTION),
                "{command}"
            );
        }
    }

    #[test]
    fn a_long_word_after_an_earlier_tee_is_scanned_once() {
        // 48 KB without a space after an earlier `tee`: the directory-run form of the target
        // walked the word again from every position the free `.*` reached, about 20 s per
        // command. The bare file name is looked for once, in linear time.
        let word = "Qx/9+k".repeat(8000);
        for command in [
            format!("tee img.b64 <<< '{word}'; true"),
            format!("echo start | tee build.log; printf '%s' '{word}' | base64 -d > img.png"),
        ] {
            let started = std::time::Instant::now();
            assert_eq!(detect_tee_project_target(&command), None);
            assert!(
                started.elapsed() < std::time::Duration::from_secs(1),
                "{} bytes took {:?}",
                command.len(),
                started.elapsed()
            );
        }
    }

    #[test]
    fn a_suffixed_env_file_is_a_whole_target() {
        // The suffix belongs to the file name, so `.env.example` is the write `.env.local` is:
        // ending the name at `.env` would leave the suffix outside the word boundary.
        for suffix in ["local", "production", "example", "sample", "template"] {
            let command = format!("echo x | tee .env.{suffix}");
            assert_eq!(
                detect_tee_project_target(&command),
                Some(TEE_PROJECT_TARGET_DESCRIPTION),
                "{command}"
            );
        }
        assert_eq!(
            detect_tee_project_target("echo x | tee .env.production.local"),
            Some(TEE_PROJECT_TARGET_DESCRIPTION)
        );
    }

    #[test]
    fn tee_into_any_other_file_stays_quiet() {
        for command in [
            "echo x | tee build.log",
            "echo x | tee img.b64",
            "echo x | tee config.yml",
            "echo x | tee config.yaml.bak",
            "echo x | tee .envrc",
            "echo x | tee .environment",
            "ls -la",
        ] {
            assert_eq!(detect_tee_project_target(command), None, "{command}");
        }
    }

    #[test]
    fn the_rule_ignores_letter_case_and_crosses_line_breaks() {
        for command in [
            "echo x | TEE .ENV",
            "echo x | tee a/CONFIG.YAML",
            "Tee notes.txt\ncp .env.example .env",
        ] {
            assert_eq!(
                detect_tee_project_target(command),
                Some(TEE_PROJECT_TARGET_DESCRIPTION),
                "{command}"
            );
        }
    }

    #[test]
    fn the_rule_compiles_and_a_refused_rule_never_clears_a_command() {
        assert!(TEE_PROJECT_TARGET_PATTERN.is_some());
        assert!(writes_project_target(None, "ls -la"));
        assert!(writes_project_target(
            TEE_PROJECT_TARGET_PATTERN.as_ref(),
            "echo x | tee .env"
        ));
        assert!(!writes_project_target(
            TEE_PROJECT_TARGET_PATTERN.as_ref(),
            "echo x | tee build.log"
        ));
    }
}
