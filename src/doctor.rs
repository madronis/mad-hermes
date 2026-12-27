//! Safe profile diagnostics that report key presence without exposing credentials.

use std::path::Path;

use hermes_core::{HermesConfig, HermesError, SecretScope, TerminalBackendKind};
use hermes_security::boundary::{
    BoundaryFacts, DockerBoundaryConfig, Knowledge, derive_boundary_facts, format_boundary_summary,
};
use hermes_skills::SkillManager;
use hermes_storage::StateStore;
use hermes_terminal::{DockerTerminal, LocalTerminal, SshTerminal};
use serde::Serialize;

use crate::Cli;
use crate::app::{apply_runtime_overrides, provider_secret_name, resolve_home};
use crate::output::{Printer, redact_display_text};

/// One PASS/WARN diagnostic result.
#[derive(Debug, Serialize)]
struct DoctorCheck {
    name: &'static str,
    status: &'static str,
    detail: String,
}

/// Complete, secret-free doctor report.
#[derive(Debug, Serialize)]
struct DoctorReport {
    profile: String,
    home: String,
    status: &'static str,
    passed: usize,
    warnings: usize,
    checks: Vec<DoctorCheck>,
}

/// Inspect layout, configuration, secrets permissions, database, skills, and provider keys.
#[allow(clippy::too_many_lines)]
pub(crate) fn execute(cli: &Cli, printer: &mut Printer<'_>) -> hermes_core::HermesResult<()> {
    let home = resolve_home(cli)?;
    let mut checks = Vec::new();

    if home.root().is_dir() {
        pass(
            &mut checks,
            "home",
            format!("profile home is {}", home.display_path()),
        );
    } else {
        warn(
            &mut checks,
            "home",
            format!(
                "profile home {} is missing; run `hermes setup`",
                home.display_path()
            ),
        );
    }

    let loaded_secrets = SecretScope::load(
        &home.env_file(),
        home.profile() == hermes_core::DEFAULT_PROFILE,
    );
    let fallback_secrets = SecretScope::in_memory();

    let config_path = home.config_file();
    let mut config = match HermesConfig::load(&config_path) {
        Ok(config) if config_path.is_file() => {
            pass(&mut checks, "config", "config.yaml is valid".to_owned());
            config
        }
        Ok(config) => {
            warn(
                &mut checks,
                "config",
                "config.yaml is absent; defaults are available".to_owned(),
            );
            config
        }
        Err(error) => {
            let secrets = loaded_secrets.as_ref().unwrap_or(&fallback_secrets);
            warn(
                &mut checks,
                "config",
                format!(
                    "config.yaml is invalid: {}",
                    redact_display_text(&error.to_string(), secrets)
                ),
            );
            HermesConfig::default()
        }
    };

    let inspection_secrets = loaded_secrets.as_ref().unwrap_or(&fallback_secrets);
    check_ignored_config_sections(&config_path, inspection_secrets, &mut checks);

    let loaded_secrets = match loaded_secrets {
        Ok(mut secrets) => {
            check_env_permissions(&home, &mut checks);
            if let Err(error) = apply_effective_overrides(cli, &mut config, &mut secrets) {
                warn(
                    &mut checks,
                    "overrides",
                    format!(
                        "effective runtime overrides could not be applied: {}",
                        redact_display_text(&error.to_string(), &secrets)
                    ),
                );
            }
            check_provider_key(&config, &secrets, &mut checks);
            Some(secrets)
        }
        Err(error) => {
            warn(
                &mut checks,
                "secrets",
                format!(
                    ".env could not be loaded safely: {}",
                    redact_display_text(&error.to_string(), &SecretScope::in_memory())
                ),
            );
            None
        }
    };
    check_retired_micro_compact(&config_path, &mut checks);
    check_deprecated_in_place_compression(&config_path, &mut checks);
    let secrets = loaded_secrets.as_ref().unwrap_or(&fallback_secrets);
    check_approval_boundary(&config, secrets, &mut checks);

    if home.db_file().is_file() {
        match StateStore::open(&home.db_file()).and_then(|store| store.list_sessions(1, 0)) {
            Ok(_) => pass(
                &mut checks,
                "state.db",
                "state.db opens and its schema is readable".to_owned(),
            ),
            Err(error) => warn(
                &mut checks,
                "state.db",
                format!(
                    "state.db failed its integrity read: {}",
                    redact_display_text(&error.to_string(), secrets)
                ),
            ),
        }
    } else {
        warn(
            &mut checks,
            "state.db",
            "state.db is absent; run `hermes setup`".to_owned(),
        );
    }

    match SkillManager::new(&home, Vec::new()).discover() {
        Ok(skills) => pass(
            &mut checks,
            "skills",
            format!("{} skill(s) discovered", skills.len()),
        ),
        Err(error) => warn(
            &mut checks,
            "skills",
            format!(
                "skill discovery failed: {}",
                redact_display_text(&error.to_string(), secrets)
            ),
        ),
    }

    let passed = checks.iter().filter(|check| check.status == "PASS").count();
    let warnings = checks.len().saturating_sub(passed);
    let status = if warnings == 0 { "PASS" } else { "WARN" };
    let report = DoctorReport {
        profile: home.profile().to_owned(),
        home: home.display_path(),
        status,
        passed,
        warnings,
        checks,
    };

    if printer.json {
        return printer.value(&report);
    }

    printer.line(&format!("Hermes doctor - {}", report.status))?;
    printer.line(&format!("Profile: {}", report.profile))?;
    printer.line(&format!("Home: {}", report.home))?;
    for check in &report.checks {
        printer.line(&format!(
            "{} {:<10} {}",
            check.status, check.name, check.detail
        ))?;
    }
    printer.line(&format!(
        "Summary: {} passed, {} warning(s)",
        report.passed, report.warnings
    ))
}

const MAX_IGNORED_CONFIG_SECTIONS: usize = 16;
const MAX_IGNORED_CONFIG_SECTION_BYTES: usize = 64;
const MAX_IGNORED_CONFIG_DETAIL_BYTES: usize = 512;

fn sanitize_ignored_config_key(raw: &str, secrets: &SecretScope) -> String {
    let stripped: String = raw
        .chars()
        .filter(|character| !character.is_control())
        .take(MAX_IGNORED_CONFIG_SECTION_BYTES)
        .collect();
    let redacted = hermes_security::Redactor::redact_text(&stripped, Some(secrets));
    let sensitive = redacted != stripped || crate::output::is_sensitive_key(raw);
    let identifier = !raw.is_empty()
        && raw.len() <= MAX_IGNORED_CONFIG_SECTION_BYTES
        && stripped == raw
        && raw.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')
        });
    let safe = if sensitive {
        "[REDACTED]".to_owned()
    } else if identifier {
        stripped
    } else {
        "[redacted-key]".to_owned()
    };
    hermes_security::Redactor::redact_text(&safe, Some(secrets))
}

fn truncate_utf8(value: &mut String, max_bytes: usize) {
    if value.len() <= max_bytes {
        return;
    }
    let mut boundary = max_bytes;
    while !value.is_char_boundary(boundary) {
        boundary -= 1;
    }
    value.truncate(boundary);
}

fn format_inspection_error(error: &HermesError, secrets: &SecretScope) -> String {
    let mut detail = redact_display_text(&error.to_string(), secrets)
        .chars()
        .filter(|character| !character.is_control())
        .collect::<String>();
    truncate_utf8(&mut detail, MAX_IGNORED_CONFIG_DETAIL_BYTES);
    detail
}

fn format_ignored_config_sections(sections: &[String], secrets: &SecretScope) -> String {
    let mut detail = sections
        .iter()
        .take(MAX_IGNORED_CONFIG_SECTIONS)
        .map(|section| sanitize_ignored_config_key(section, secrets))
        .collect::<Vec<_>>()
        .join(", ");
    let omitted = sections.len().saturating_sub(MAX_IGNORED_CONFIG_SECTIONS);
    let suffix = if omitted == 0 {
        String::new()
    } else {
        format!(" (+{omitted} more)")
    };
    let available = MAX_IGNORED_CONFIG_DETAIL_BYTES.saturating_sub(suffix.len());
    truncate_utf8(&mut detail, available);
    detail.push_str(&suffix);
    detail
}

/// Report top-level config sections this build ignores.
///
/// Section names are sanitized, redacted, and bounded because a pasted
/// credential can appear as a YAML key. A config file that exists but cannot be
/// inspected safely (oversized, symlinked, or otherwise rejected) surfaces its
/// redacted error instead of being silently swallowed; a missing config file
/// produces no check.
fn check_ignored_config_sections(
    config_path: &Path,
    secrets: &SecretScope,
    checks: &mut Vec<DoctorCheck>,
) {
    match HermesConfig::ignored_top_level_keys_from_path(config_path) {
        Ok(sections) => {
            if !sections.is_empty() {
                warn(
                    checks,
                    "config sections this build ignores",
                    format_ignored_config_sections(&sections, secrets),
                );
            }
        }
        Err(error) => {
            if config_path.exists() || std::fs::symlink_metadata(config_path).is_ok() {
                warn(
                    checks,
                    "config sections this build ignores",
                    format_inspection_error(&error, secrets),
                );
            }
        }
    }
}

fn check_env_permissions(home: &hermes_core::HermesHome, checks: &mut Vec<DoctorCheck>) {
    if !home.env_file().exists() {
        return warn(
            checks,
            ".env",
            ".env is absent; provider credentials are not configured in the profile".to_owned(),
        );
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        match std::fs::metadata(home.env_file()).map(|metadata| metadata.permissions().mode()) {
            Ok(mode) if mode.trailing_zeros() >= 6 => {
                pass(checks, ".env", ".env permissions are owner-only".to_owned());
            }
            Ok(mode) => warn(
                checks,
                ".env",
                format!(
                    ".env permissions are too open (mode {:o}); use 0600",
                    mode & 0o777
                ),
            ),
            Err(error) => warn(
                checks,
                ".env",
                format!(".env permissions could not be inspected: {error}"),
            ),
        }
    }

    #[cfg(not(unix))]
    {
        pass(checks, ".env", ".env is present and parseable".to_owned());
    }
}

/// Resolve the effective runtime provider for the key check: the config-driven
/// `provider: local` endpoint uses its scoped `LOCAL_API_KEY`, followed by the
/// CLI `--provider` override applied by `effective_config`. Checking anything
/// else would report the raw `config.yaml` provider, which is not the provider
/// that serves requests.
fn apply_effective_overrides(
    cli: &Cli,
    config: &mut HermesConfig,
    secrets: &mut SecretScope,
) -> hermes_core::HermesResult<()> {
    apply_runtime_overrides(config, secrets)?;
    if let Some(provider) = &cli.provider {
        let provider = provider.trim();
        if provider.is_empty() {
            return Err(HermesError::Validation(
                "--provider must not be empty".to_owned(),
            ));
        }
        provider.clone_into(&mut config.provider);
    }
    Ok(())
}

fn check_provider_key(config: &HermesConfig, secrets: &SecretScope, checks: &mut Vec<DoctorCheck>) {
    // Only the provider's own scoped key confirms readiness: the runtime resolver
    // never sends an ambient vendor key such as OPENAI_API_KEY to a `local` or
    // `compatible` custom endpoint (those key LOCAL_API_KEY/COMPATIBLE_API_KEY),
    // so its presence must not report a confirmed credential here either.
    let key_name = provider_secret_name(&config.provider);
    if secrets.get(key_name).is_some() {
        pass(
            checks,
            "provider key",
            format!("credential presence confirmed for {}", config.provider),
        );
    } else {
        warn(
            checks,
            "provider key",
            format!("{key_name} is not present in the profile or process environment"),
        );
    }
}

/// Maximum rendered byte length kept for the approval-boundary doctor detail.
const MAX_APPROVAL_BOUNDARY_DETAIL_BYTES: usize = 2_048;

/// Report the active terminal backend's approval boundary without probing it.
///
/// The checks above validate profile presence; this read-only entry explains
/// where commands would run, how well that backend's availability is known,
/// which container-side filesystem entries are exposed, and what network reach
/// applies. It never contacts Docker, SSH, or a cloud sandbox, and every
/// rendered line is redacted and stripped of terminal controls before entering
/// the report.
fn check_approval_boundary(
    config: &HermesConfig,
    secrets: &SecretScope,
    checks: &mut Vec<DoctorCheck>,
) {
    let (facts, configured) = approval_boundary_facts(config);
    let detail = sanitize_boundary_summary(&format_boundary_summary(&facts), secrets);
    let known = matches!(
        facts.availability,
        Knowledge::Verified | Knowledge::Configured
    );
    if configured && known {
        pass(checks, "approval_boundary", detail);
    } else {
        warn(checks, "approval_boundary", detail);
    }
}

/// Derive boundary facts for the configured terminal backend.
///
/// The returned boolean is false when the backend configuration is incomplete
/// or invalid; the facts still describe the fail-closed boundary (unavailable,
/// with no fallback) so the check can surface a warning instead of silently
/// omitting the configured backend.
fn approval_boundary_facts(config: &HermesConfig) -> (BoundaryFacts, bool) {
    let terminal = &config.terminal;
    match terminal.backend {
        TerminalBackendKind::Local => (LocalTerminal::new(".").boundary_facts(None), true),
        TerminalBackendKind::Docker => {
            // The runtime builds the backend from the raw config value, so a
            // padded image fails its validation there; doctor must validate
            // the same raw value instead of trimming it into a passing
            // configuration the runtime would refuse.
            let Some(image) = terminal
                .docker_image
                .as_deref()
                .filter(|image| !image.is_empty())
            else {
                return unavailable_terminal_facts(
                    "docker",
                    "terminal.docker_image is not configured; the Docker backend is unavailable.",
                );
            };
            let backend = DockerTerminal::with_limits(
                image.to_owned(),
                terminal.timeout_secs,
                terminal.max_output_bytes,
            );
            if let Err(error) = backend.validate() {
                let mut facts = derive_boundary_facts(
                    "docker",
                    Some(&hardened_docker_boundary_config()),
                    false,
                    Some(Knowledge::Unavailable),
                );
                facts
                    .notes
                    .push(format!("terminal.docker_image is invalid: {error}"));
                return (facts, false);
            }
            (backend.boundary_facts(None), true)
        }
        TerminalBackendKind::Ssh => {
            // Validate the raw target exactly like the runtime backend does:
            // surrounding whitespace is invalid at runtime, so doctor must
            // not trim it into a configured-looking value.
            let Some(target) = terminal
                .ssh_target
                .as_deref()
                .filter(|target| !target.is_empty())
            else {
                return unavailable_terminal_facts(
                    "ssh",
                    "terminal.ssh_target is not configured; the SSH backend is unavailable.",
                );
            };
            let backend = SshTerminal::with_limits(
                target.to_owned(),
                terminal.timeout_secs,
                terminal.max_output_bytes,
            );
            if let Err(error) = backend.validate() {
                let mut facts =
                    derive_boundary_facts("ssh", None, false, Some(Knowledge::Unavailable));
                facts
                    .notes
                    .push(format!("terminal.ssh_target is invalid: {error}"));
                return (facts, false);
            }
            (backend.boundary_facts(None), true)
        }
        TerminalBackendKind::Kubernetes => {
            (derive_boundary_facts("kubernetes", None, false, None), true)
        }
        TerminalBackendKind::Modal => (derive_boundary_facts("modal", None, false, None), true),
        TerminalBackendKind::Daytona => (derive_boundary_facts("daytona", None, false, None), true),
        TerminalBackendKind::Vercel => (
            derive_boundary_facts("vercel_sandbox", None, false, None),
            true,
        ),
    }
}

/// Boundary configuration matching the hardened Docker sandbox argv.
fn hardened_docker_boundary_config() -> DockerBoundaryConfig {
    DockerBoundaryConfig {
        docker_volumes: Vec::new(),
        docker_extra_args: Vec::new(),
        docker_network: false,
        container_persistent: false,
        automatic_mounts: false,
        cwd: String::new(),
    }
}

/// Fail-closed boundary facts for a backend whose required configuration is missing.
fn unavailable_terminal_facts(env_type: &str, note: &str) -> (BoundaryFacts, bool) {
    let docker = (env_type == "docker").then(hardened_docker_boundary_config);
    let mut facts = derive_boundary_facts(
        env_type,
        docker.as_ref(),
        false,
        Some(Knowledge::Unavailable),
    );
    facts.notes.push(note.to_owned());
    (facts, false)
}

/// Redact secrets and strip control or bidi characters from a boundary summary.
fn sanitize_boundary_summary(summary: &str, secrets: &SecretScope) -> String {
    let redacted = redact_display_text(summary, secrets);
    let sanitized: String = redacted
        .chars()
        .filter(|character| {
            *character == '\n' || (!character.is_control() && !is_boundary_bidi_char(*character))
        })
        .collect();
    let mut detail = redact_display_text(&sanitized, secrets);
    truncate_utf8(&mut detail, MAX_APPROVAL_BOUNDARY_DETAIL_BYTES);
    detail
}

/// Whether a character can reorder or hide terminal output.
const fn is_boundary_bidi_char(character: char) -> bool {
    matches!(
        character,
        '\u{061C}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
    )
}

/// Warn about the retired post-turn micro-compaction opt-in.
///
/// Rolling micro-compaction was removed upstream: background prepared
/// compaction is enabled by default and covers the same goal without
/// per-turn cache breaks. A legacy `compression.micro_compact: true` in
/// `config.yaml` stays loadable (ignored with a one-time deprecation
/// warning), the check runs on the on-disk config, the warning never fails
/// the report, and `config.yaml` is never rewritten.
fn check_retired_micro_compact(config_path: &Path, checks: &mut Vec<DoctorCheck>) {
    if matches!(
        HermesConfig::has_retired_micro_compact_from_path(config_path),
        Ok(true)
    ) {
        warn(
            checks,
            "deprecated config",
            format!(
                "Deprecated: {} (warn-only, not auto-migrated)",
                hermes_core::MICRO_COMPACT_DEPRECATION_WARNING
            ),
        );
    }
}

fn check_deprecated_in_place_compression(config_path: &Path, checks: &mut Vec<DoctorCheck>) {
    if matches!(
        HermesConfig::has_deprecated_in_place_false_from_path(config_path),
        Ok(true)
    ) {
        warn(
            checks,
            "deprecated config",
            format!(
                "Deprecated: {} (warn-only, not auto-migrated)",
                hermes_core::IN_PLACE_DEPRECATION_WARNING
            ),
        );
    }
}

fn pass(checks: &mut Vec<DoctorCheck>, name: &'static str, detail: String) {
    checks.push(DoctorCheck {
        name,
        status: "PASS",
        detail,
    });
}

fn warn(checks: &mut Vec<DoctorCheck>, name: &'static str, detail: String) {
    checks.push(DoctorCheck {
        name,
        status: "WARN",
        detail,
    });
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use clap::Parser;

    use super::*;

    #[test]
    fn ignored_config_sections_are_redacted_and_inspection_errors_surface() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.yaml");
        let mut secrets = SecretScope::in_memory();
        let section_name = "sk-section-name-123456";
        secrets.set("SECTION_NAME_TOKEN", section_name).unwrap();

        // A missing config file produces no check.
        let mut checks = Vec::new();
        check_ignored_config_sections(&config_path, &secrets, &mut checks);
        assert_eq!(checks.len(), 0);

        // Unknown top-level sections are reported with their names redacted.
        std::fs::write(
            &config_path,
            format!("{section_name}:\n  nested: true\nprovider: openai\n"),
        )
        .unwrap();
        checks.clear();
        check_ignored_config_sections(&config_path, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "WARN");
        assert_eq!(checks[0].name, "config sections this build ignores");
        assert!(
            checks[0].detail.contains("[REDACTED]"),
            "{}",
            checks[0].detail
        );
        assert!(!checks[0].detail.contains(section_name));

        // A config file that exists but cannot be inspected safely surfaces
        // its redacted error instead of being silently swallowed.
        #[cfg(unix)]
        {
            let real = dir.path().join("real.yaml");
            std::fs::write(&real, "provider: openai\n").unwrap();
            let linked = dir.path().join("linked.yaml");
            std::os::unix::fs::symlink(&real, &linked).unwrap();
            checks.clear();
            check_ignored_config_sections(&linked, &secrets, &mut checks);
            assert_eq!(checks.len(), 1);
            assert_eq!(checks[0].status, "WARN");
            assert_ne!(checks[0].detail, "");
        }
    }

    #[test]
    fn inspection_error_details_are_bounded_and_control_free() {
        let secrets = SecretScope::in_memory();
        let oversized = format!("\u{1b}[31m{}\u{1b}[0m\n", "é".repeat(300));
        let detail = super::format_inspection_error(&HermesError::Config(oversized), &secrets);
        assert!(detail.len() <= MAX_IGNORED_CONFIG_DETAIL_BYTES);
        assert!(detail.is_char_boundary(detail.len()));
        assert!(!detail.chars().any(char::is_control));
    }

    #[test]
    fn doctor_does_not_confirm_custom_endpoints_with_the_ambient_openai_key() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "sk-openai-only").unwrap();
        for (provider, key_name) in [
            ("compatible", "COMPATIBLE_API_KEY"),
            ("local", "LOCAL_API_KEY"),
        ] {
            let cfg = HermesConfig {
                provider: provider.to_owned(),
                ..HermesConfig::default()
            };
            let mut checks = Vec::new();
            check_provider_key(&cfg, &secrets, &mut checks);
            assert_eq!(checks.len(), 1);
            assert_eq!(checks[0].status, "WARN");
            assert!(checks[0].detail.contains(key_name));

            secrets.set(key_name, "sk-own-endpoint").unwrap();
            checks.clear();
            check_provider_key(&cfg, &secrets, &mut checks);
            assert_eq!(checks.len(), 1);
            assert_eq!(checks[0].status, "PASS");

            assert!(secrets.remove(key_name));
        }
    }

    #[test]
    fn doctor_checks_the_configured_local_provider_and_scoped_key() {
        // A config-driven `local` provider requires its scoped key, so an
        // ambient OpenAI key must not confirm readiness.
        let cli = Cli::try_parse_from(["hermes", "doctor"]).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "sk-openai-only").unwrap();
        let mut config = HermesConfig {
            provider: "local".to_owned(),
            base_url: Some("http://127.0.0.1:8080/v1".to_owned()),
            ..HermesConfig::default()
        };
        apply_effective_overrides(&cli, &mut config, &mut secrets).unwrap();
        assert_eq!(config.provider, "local");
        assert_eq!(config.base_url.as_deref(), Some("http://127.0.0.1:8080/v1"));
        let mut checks = Vec::new();
        check_provider_key(&config, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "WARN");
        assert!(checks[0].detail.contains("LOCAL_API_KEY"));

        // `LOCAL_API_KEY` confirms the effective credential without any
        // ambient OpenAI key.
        let mut secrets = SecretScope::in_memory();
        secrets.set("LOCAL_API_KEY", "sk-local").unwrap();
        let mut config = HermesConfig {
            provider: "local".to_owned(),
            base_url: Some("http://127.0.0.1:8080/v1".to_owned()),
            ..HermesConfig::default()
        };
        apply_effective_overrides(&cli, &mut config, &mut secrets).unwrap();
        assert_eq!(config.provider, "local");
        let mut checks = Vec::new();
        check_provider_key(&config, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "PASS");
        assert!(checks[0].detail.contains("local"));

        // The CLI `--provider` override redirects the check away from the
        // configured provider.
        let cli = Cli::try_parse_from(["hermes", "--provider", "local", "doctor"]).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "sk-openai-only").unwrap();
        let mut config = HermesConfig {
            provider: "openai".to_owned(),
            ..HermesConfig::default()
        };
        apply_effective_overrides(&cli, &mut config, &mut secrets).unwrap();
        assert_eq!(config.provider, "local");
        let mut checks = Vec::new();
        check_provider_key(&config, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "WARN");
        assert!(checks[0].detail.contains("LOCAL_API_KEY"));
    }

    #[test]
    fn doctor_resolves_preset_secret_names_without_borrowing_openai_key() {
        assert_eq!(provider_secret_name("groq"), "GROQ_API_KEY");
        assert_eq!(provider_secret_name("grok"), "XAI_API_KEY");
        assert_eq!(provider_secret_name("HF"), "HF_TOKEN");
        assert_eq!(provider_secret_name("lmstudio"), "LMSTUDIO_API_KEY");
        assert_eq!(provider_secret_name("lm-studio"), "LMSTUDIO_API_KEY");
        assert_eq!(provider_secret_name("local"), "LOCAL_API_KEY");
        assert_eq!(provider_secret_name("unknown"), "OPENAI_API_KEY");

        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "sk-openai-only").unwrap();
        let cfg = HermesConfig {
            provider: "groq".to_owned(),
            ..HermesConfig::default()
        };
        let mut checks = Vec::new();
        check_provider_key(&cfg, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "WARN");
        assert!(checks[0].detail.contains("GROQ_API_KEY"));

        secrets.set("XAI_API_KEY", "sk-xai").unwrap();
        let alias_cfg = HermesConfig {
            provider: "grok".to_owned(),
            ..HermesConfig::default()
        };
        checks.clear();
        check_provider_key(&alias_cfg, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "PASS");
    }

    #[test]
    fn ignored_config_sections_hide_opaque_and_secret_keys() {
        let opaque = "not an identifier!";
        let scoped = "synthetic-test-value-123456";
        let patterned = "sk-section-name-123456";
        let mut secrets = SecretScope::in_memory();
        secrets.set("SECTION_VALUE", scoped).unwrap();
        let sections = vec![
            opaque.to_owned(),
            scoped.to_owned(),
            patterned.to_owned(),
            "service.api_key".to_owned(),
        ];

        let detail = super::format_ignored_config_sections(&sections, &secrets);

        assert!(detail.contains("[redacted-key]"), "{detail}");
        assert!(detail.contains("[REDACTED]"), "{detail}");
        for sensitive in [opaque, scoped, patterned, "service.api_key"] {
            assert!(!detail.contains(sensitive), "{detail}");
        }
    }

    #[test]
    fn ignored_config_sections_remove_terminal_escape_input() {
        let secrets = SecretScope::in_memory();
        let injected = "\u{1b}[31mfirst\u{1b}[0m\nsecond";

        let detail = super::format_ignored_config_sections(&[injected.to_owned()], &secrets);

        assert_eq!(detail, "[redacted-key]");
        assert!(!detail.contains('\u{1b}'));
        assert!(!detail.contains('\n'));
    }

    #[test]
    fn ignored_config_sections_bound_key_count_and_detail_length() {
        let secrets = SecretScope::in_memory();
        let oversized = (0..20)
            .map(|index| format!("section_{index}_{}", "x".repeat(65)))
            .collect::<Vec<_>>();
        let detail = super::format_ignored_config_sections(&oversized, &secrets);
        assert_eq!(detail.matches("[redacted-key]").count(), 16);
        assert!(detail.ends_with(" (+4 more)"), "{detail}");
        assert!(detail.len() <= 512);

        let long_identifiers = (0..20)
            .map(|index| format!("section_{index:02}_{}", "x".repeat(48)))
            .collect::<Vec<_>>();
        let detail = super::format_ignored_config_sections(&long_identifiers, &secrets);
        assert!(detail.len() <= 512);
        assert!(detail.ends_with(" (+4 more)"), "{detail}");
        assert!(!detail.contains("section_19"));
    }

    #[test]
    fn retired_micro_compact_opt_in_warns_without_migrating_config() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.yaml");
        let original = "compression:\n  micro_compact: true\n  micro_compact_every_n_turns: 5\n  micro_compact_defrag_threshold_tokens: 4000\n";
        std::fs::write(&config_path, original).unwrap();
        let cli = Cli::try_parse_from(["hermes", "--home", dir.path().to_str().unwrap()]).unwrap();
        let mut output = Vec::new();
        let mut printer = Printer::new(&mut output, true);
        execute(&cli, &mut printer).unwrap();
        let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
        let checks = report["checks"].as_array().unwrap();
        let flagged: Vec<&serde_json::Value> = checks
            .iter()
            .filter(|check| {
                check["detail"].as_str().is_some_and(|detail| {
                    detail.contains("compression.micro_compact is deprecated")
                })
            })
            .collect();
        assert_eq!(flagged.len(), 1);
        assert_eq!(flagged[0]["name"].as_str(), Some("deprecated config"));
        assert_eq!(flagged[0]["status"].as_str(), Some("WARN"));
        assert!(flagged[0]["detail"].as_str().is_some_and(|detail| {
            detail.contains(hermes_core::MICRO_COMPACT_DEPRECATION_WARNING)
                && detail.contains("warn-only, not auto-migrated")
        }));
        assert!(
            checks.iter().any(|check| {
                check["name"].as_str() == Some("config") && check["status"].as_str() == Some("PASS")
            }),
            "legacy micro-compaction config must still load"
        );
        assert_eq!(std::fs::read(&config_path).unwrap(), original.as_bytes());
    }

    #[test]
    fn inactive_micro_compact_settings_emit_no_deprecated_check() {
        for original in [
            "compression:\n  micro_compact: 'false'\n",
            "compression:\n  micro_compact: null\n",
            "compression:\n  micro_compact_every_n_turns: 5\n",
            "compression:\n  micro_compact_defrag_threshold_tokens: 4000\n",
        ] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("config.yaml"), original).unwrap();
            let cli =
                Cli::try_parse_from(["hermes", "--home", dir.path().to_str().unwrap()]).unwrap();
            let mut output = Vec::new();
            let mut printer = Printer::new(&mut output, true);
            execute(&cli, &mut printer).unwrap();
            let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
            let checks = report["checks"].as_array().unwrap();
            assert!(
                checks.iter().any(|check| {
                    check["name"].as_str() == Some("config")
                        && check["status"].as_str() == Some("PASS")
                }),
                "legacy config {original:?} must still load"
            );
            assert!(
                !checks.iter().any(|check| {
                    check["detail"]
                        .as_str()
                        .is_some_and(|detail| detail.contains("compression.micro_compact"))
                }),
                "unexpected deprecated micro-compaction check for {original:?}"
            );
        }
    }

    #[test]
    fn deprecated_in_place_false_warns_without_migrating_config() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.yaml");
        let original = "compression:\n  in_place: false\n";
        std::fs::write(&config_path, original).unwrap();
        let cli = Cli::try_parse_from(["hermes", "--home", dir.path().to_str().unwrap()]).unwrap();
        let mut output = Vec::new();
        let mut printer = Printer::new(&mut output, true);
        execute(&cli, &mut printer).unwrap();
        let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
        let checks = report["checks"].as_array().unwrap();
        let flagged: Vec<&serde_json::Value> = checks
            .iter()
            .filter(|check| {
                check["detail"]
                    .as_str()
                    .is_some_and(|detail| detail.contains("compression.in_place"))
            })
            .collect();
        assert_eq!(flagged.len(), 1);
        assert_eq!(flagged[0]["name"].as_str(), Some("deprecated config"));
        assert_eq!(flagged[0]["status"].as_str(), Some("WARN"));
        assert!(flagged[0]["detail"].as_str().is_some_and(|detail| {
            detail.contains(hermes_core::IN_PLACE_DEPRECATION_WARNING)
                && detail.contains("warn-only, not auto-migrated")
        }));
        assert_eq!(std::fs::read(&config_path).unwrap(), original.as_bytes());
    }

    #[test]
    fn active_null_or_absent_in_place_emits_no_deprecated_check() {
        for original in [
            "compression:\n  in_place: true\n",
            "compression:\n  in_place: null\n",
            "compression:\n  enabled: true\n",
        ] {
            let dir = tempfile::tempdir().unwrap();
            let config_path = dir.path().join("config.yaml");
            std::fs::write(&config_path, original).unwrap();
            let cli =
                Cli::try_parse_from(["hermes", "--home", dir.path().to_str().unwrap()]).unwrap();
            let mut output = Vec::new();
            let mut printer = Printer::new(&mut output, true);
            execute(&cli, &mut printer).unwrap();
            let report: serde_json::Value = serde_json::from_slice(&output).unwrap();
            let checks = report["checks"].as_array().unwrap();
            assert!(
                !checks.iter().any(|check| {
                    check["detail"]
                        .as_str()
                        .is_some_and(|detail| detail.contains("compression.in_place"))
                }),
                "unexpected in-place warning for {original:?}"
            );
            assert_eq!(std::fs::read(&config_path).unwrap(), original.as_bytes());
        }
    }

    #[test]
    fn retired_micro_compact_check_flags_only_truthy_opt_in_files() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.yaml");
        std::fs::write(&config_path, "compression:\n  micro_compact: true\n").unwrap();
        let mut checks = Vec::new();
        check_retired_micro_compact(&config_path, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].name, "deprecated config");
        assert_eq!(checks[0].status, "WARN");
        assert!(
            checks[0]
                .detail
                .contains(hermes_core::MICRO_COMPACT_DEPRECATION_WARNING)
        );
        assert!(checks[0].detail.contains("warn-only, not auto-migrated"));

        checks.clear();
        std::fs::write(&config_path, "compression:\n  micro_compact: 1\n").unwrap();
        check_retired_micro_compact(&config_path, &mut checks);
        assert_eq!(checks.len(), 1);

        checks.clear();
        std::fs::write(&config_path, "compression:\n  micro_compact: 'false'\n").unwrap();
        check_retired_micro_compact(&config_path, &mut checks);
        assert!(checks.is_empty());

        checks.clear();
        check_retired_micro_compact(&dir.path().join("missing.yaml"), &mut checks);
        assert!(checks.is_empty());
    }

    #[test]
    fn approval_boundary_check_reflects_configured_terminal_backend() {
        let secrets = SecretScope::in_memory();
        let mut checks = Vec::new();
        let mut config = HermesConfig::default();

        check_approval_boundary(&config, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].name, "approval_boundary");
        assert_eq!(checks[0].status, "PASS");
        assert!(
            checks[0].detail.contains("Runs on: this process"),
            "{}",
            checks[0].detail
        );
        assert!(
            checks[0].detail.contains("Network: unrestricted"),
            "{}",
            checks[0].detail
        );

        config.terminal.backend = TerminalBackendKind::Docker;
        config.terminal.docker_image = Some("alpine:3.20".to_owned());
        checks.clear();
        check_approval_boundary(&config, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "PASS");
        assert!(
            checks[0].detail.contains("Runs on: the agent's tool host"),
            "{}",
            checks[0].detail
        );
        assert!(
            checks[0].detail.contains("Files: not reported"),
            "{}",
            checks[0].detail
        );
        assert!(
            checks[0].detail.contains("Network: off"),
            "{}",
            checks[0].detail
        );

        config.terminal.docker_image = None;
        checks.clear();
        check_approval_boundary(&config, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "WARN");
        assert!(
            checks[0].detail.contains("unavailable"),
            "{}",
            checks[0].detail
        );

        config.terminal.backend = TerminalBackendKind::Ssh;
        config.terminal.ssh_target = Some("ops@example.invalid".to_owned());
        checks.clear();
        check_approval_boundary(&config, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "PASS");
        assert!(
            checks[0].detail.contains("Runs on: the agent's SSH host"),
            "{}",
            checks[0].detail
        );
        assert!(
            checks[0].detail.contains("Network: unknown"),
            "{}",
            checks[0].detail
        );
    }

    #[test]
    fn approval_boundary_facts_reject_whitespace_padded_backend_values() {
        let mut config = HermesConfig::default();

        // The runtime builds the backend from the raw config value, so a
        // padded image fails validation there; doctor must fail it the same
        // way instead of trimming it into a passing configuration.
        config.terminal.backend = TerminalBackendKind::Docker;
        config.terminal.docker_image = Some(" alpine:3.20 ".to_owned());
        let (facts, configured) = approval_boundary_facts(&config);
        assert!(!configured, "a padded image is not a configured backend");
        assert!(matches!(facts.availability, Knowledge::Unavailable));
        assert!(
            facts
                .notes
                .iter()
                .any(|note| note.contains("terminal.docker_image is invalid")),
            "{:?}",
            facts.notes
        );

        // The same holds for a padded SSH target.
        config.terminal.backend = TerminalBackendKind::Ssh;
        config.terminal.docker_image = None;
        config.terminal.ssh_target = Some(" ops@example.invalid ".to_owned());
        let (facts, configured) = approval_boundary_facts(&config);
        assert!(!configured, "a padded target is not a configured backend");
        assert!(matches!(facts.availability, Knowledge::Unavailable));
        assert!(
            facts
                .notes
                .iter()
                .any(|note| note.contains("terminal.ssh_target is invalid")),
            "{:?}",
            facts.notes
        );

        // Clean values still configure their backends.
        config.terminal.ssh_target = None;
        config.terminal.backend = TerminalBackendKind::Docker;
        config.terminal.docker_image = Some("alpine:3.20".to_owned());
        let (_facts, configured) = approval_boundary_facts(&config);
        assert!(configured);
    }

    #[test]
    fn approval_boundary_summary_is_redacted_and_control_free() {
        let sentinel = concat!("doctor-boundary-", "canary-4821");
        let mut secrets = SecretScope::in_memory();
        secrets.set("BOUNDARY_TEST_TOKEN", sentinel).unwrap();
        let summary = format!(
            "Runs on: this process\nFiles: /root/{sentinel}\u{1b}[31m\nNetwork: off\u{202E}"
        );
        let sanitized = sanitize_boundary_summary(&summary, &secrets);
        assert!(sanitized.contains("Runs on: this process"));
        assert!(!sanitized.contains(sentinel), "{sanitized}");
        assert!(
            !sanitized
                .chars()
                .any(|character| character.is_control() && character != '\n'),
            "{sanitized:?}"
        );
        assert!(!sanitized.contains('\u{202E}'), "{sanitized:?}");
    }
}
