//! Safe profile diagnostics that report key presence without exposing credentials.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use hermes_core::{HermesConfig, HermesError, HermesResult, SecretScope, TerminalBackendKind};
use hermes_platforms::matrix::{MATRIX_E2EE_BACKEND_ENV, MatrixE2eeBackend};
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
    check_hook_config(&config_path, inspection_secrets, &mut checks);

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
    check_retired_xai_models(&config_path, secrets, &mut checks);
    check_approval_boundary(&config, secrets, &mut checks);
    check_gateway_service_environment(&home, secrets, &mut checks);
    check_matrix_e2ee_backend(secrets, &mut checks);
    check_left_core_labs_platforms(&home, profile_env_lookup(&home), &mut checks);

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

const MAX_DOCTOR_CONFIG_BYTES: u64 = 1024 * 1024;

fn check_hook_config(config_path: &Path, secrets: &SecretScope, checks: &mut Vec<DoctorCheck>) {
    let (file, metadata) =
        match hermes_core::open_regular_nofollow(config_path, "config file", false) {
            Ok(Some(parts)) => parts,
            Ok(None) => return,
            Err(error) => {
                return warn(checks, "hooks", format_inspection_error(&error, secrets));
            }
        };
    if metadata.len() > MAX_DOCTOR_CONFIG_BYTES {
        return warn(
            checks,
            "hooks",
            "config.yaml is too large to inspect".to_owned(),
        );
    }
    let mut text = String::new();
    if let Err(error) = file
        .take(MAX_DOCTOR_CONFIG_BYTES.saturating_add(1))
        .read_to_string(&mut text)
    {
        return warn(
            checks,
            "hooks",
            format_inspection_error(&HermesError::Io(error), secrets),
        );
    }
    if u64::try_from(text.len()).unwrap_or(u64::MAX) > MAX_DOCTOR_CONFIG_BYTES {
        return warn(
            checks,
            "hooks",
            "config.yaml is too large to inspect".to_owned(),
        );
    }
    let Ok(document) = serde_yaml_ng::from_str::<serde_yaml_ng::Value>(&text) else {
        return;
    };
    let problems = hermes_ecosystem::plugin_hooks::hook_config_problems(document.get("hooks"));
    if problems.is_empty() {
        pass(checks, "hooks", "hook configuration is valid".to_owned());
    } else {
        for problem in problems {
            warn(checks, "hooks", redact_display_text(&problem, secrets));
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

/// Doctor check name for the Matrix E2EE crypto backend selection.
const MATRIX_E2EE_CHECK: &str = "matrix e2ee backend";

/// Validate the configured Matrix E2EE crypto backend selection.
///
/// The E2EE runtime itself lives in the upstream Python gateway (mautrix over
/// vodozemac, or the deprecated python-olm/libolm binding as a fallback), but
/// the port owns the `MATRIX_E2EE_BACKEND` configuration contract: an
/// unrecognized value selects no backend, so an encrypted-room deployment
/// fails closed on connect instead of silently downgrading its cryptography.
/// That failure mode and the deprecated libolm fallback are surfaced here as
/// warnings rather than being silently ignored. The raw value is never
/// reported; only the resolved backend name is.
fn check_matrix_e2ee_backend(secrets: &SecretScope, checks: &mut Vec<DoctorCheck>) {
    let configured = secrets.get(MATRIX_E2EE_BACKEND_ENV);
    match MatrixE2eeBackend::parse(configured.as_deref().map(String::as_str)) {
        Ok(backend) => {
            if let Some(notice) = backend.deprecation_notice() {
                warn(
                    checks,
                    MATRIX_E2EE_CHECK,
                    format!(
                        "{MATRIX_E2EE_BACKEND_ENV} resolves to {}: {notice}",
                        backend.as_str()
                    ),
                );
                return;
            }
            let selected = if configured.is_some() {
                "resolves to"
            } else {
                "is unset; defaults to"
            };
            pass(
                checks,
                MATRIX_E2EE_CHECK,
                format!(
                    "{MATRIX_E2EE_BACKEND_ENV} {selected} {} (encrypted rooms fail closed on an unrecognized value)",
                    backend.as_str()
                ),
            );
        }
        Err(error) => warn(
            checks,
            MATRIX_E2EE_CHECK,
            format!(
                "{MATRIX_E2EE_BACKEND_ENV} selects no backend, so encrypted rooms fail closed: {error}"
            ),
        ),
    }
}

/// Doctor check name for retired xAI model references in config.yaml.
const XAI_RETIREMENT_CHECK: &str = "xAI model retirements";
/// Doctor check name for the sorted migration guides of retired xAI picks.
const XAI_RETIREMENT_GUIDES_CHECK: &str = "xAI migration guides";

/// Surface retired xAI main, auxiliary, web-search, and image-generation picks.
///
/// Issue text carries model ids and config paths only, never secret values.
fn check_retired_xai_models(
    config_path: &Path,
    secrets: &SecretScope,
    checks: &mut Vec<DoctorCheck>,
) {
    let issues = match hermes_core::xai_retirement::find_retired_xai_refs_in_file(config_path) {
        Ok(issues) => issues,
        Err(error) => {
            warn(
                checks,
                XAI_RETIREMENT_CHECK,
                format!(
                    "xAI retirement check skipped: {}",
                    redact_display_text(&error.to_string(), secrets)
                ),
            );
            return;
        }
    };
    if issues.is_empty() {
        return pass(
            checks,
            XAI_RETIREMENT_CHECK,
            "No retired xAI models in config".to_owned(),
        );
    }
    for issue in &issues {
        warn(
            checks,
            XAI_RETIREMENT_CHECK,
            redact_display_text(&hermes_core::xai_retirement::format_issue(issue), secrets),
        );
    }
    let guides = hermes_core::xai_retirement::guide_urls(&issues);
    if !guides.is_empty() {
        warn(
            checks,
            XAI_RETIREMENT_GUIDES_CHECK,
            format!(
                "Update {} retired xAI model reference(s) in config.yaml - see {}",
                issues.len(),
                guides.join(", ")
            ),
        );
    }
}

/// Doctor check name for platforms that left core for Hermes Labs plugins.
const LEFT_CORE_LABS_CHECK: &str = "left-core labs platforms";

/// Build the environment lookup doctor detection judges platform credentials by.
///
/// The profile `.env` wins (it is what the profile's own gateway and agent
/// load); only the default profile falls back to the process environment, as
/// at agent start, exactly like the `.env` load above. A named profile never
/// sees the launching process' environment. Values never leave the lookup:
/// findings carry key names only.
fn profile_env_lookup(home: &hermes_core::HermesHome) -> impl Fn(&str) -> Option<String> {
    let file_secrets = SecretScope::load(
        &home.env_file(),
        home.profile() == hermes_core::DEFAULT_PROFILE,
    )
    .ok();
    move |key| {
        file_secrets
            .as_ref()
            .and_then(|scope| scope.get(key))
            .map(|value| value.to_string())
    }
}

/// Surface the Hermes Labs migration for platforms this profile still uses.
///
/// Config v66 moved Raft, SimpleX Chat, and SMS (Twilio) out of upstream core
/// into Hermes Labs catalog plugins, and the v68 step records IRC the same
/// way. A profile that still uses one (config block, credential environment,
/// toolset selection, or its own gateway record) keeps working unchanged, and
/// doctor reports it truthfully: an informational pass for the platforms this
/// Rust build still ships built-in, a warning for one that is no longer
/// bundled, with evidence key names only. Detection is read-only and never
/// rewrites the config.
fn check_left_core_labs_platforms(
    home: &hermes_core::HermesHome,
    env_value: impl Fn(&str) -> Option<String>,
    checks: &mut Vec<DoctorCheck>,
) {
    let findings = hermes_ecosystem::plugin_inventory_and_profile_env::left_core_labs_findings(
        &home.config_file(),
        home.root(),
        home.profile(),
        env_value,
    );
    if findings.is_empty() {
        return pass(
            checks,
            LEFT_CORE_LABS_CHECK,
            "no configured platform moved to a Hermes Labs plugin".to_owned(),
        );
    }
    let config = HermesConfig::load(&home.config_file()).unwrap_or_default();
    let config_json = serde_json::to_value(config).unwrap_or(serde_json::Value::Null);
    let managed = home.root().join(".managed").exists();
    for finding in &findings {
        let notice = finding
            .notice_for_delivery(&config_json, managed, true, false)
            .unwrap_or_else(|| finding.notice());
        let host_isolated = hermes_ecosystem::plugins::adapter_isolation_notice(
            &config_json,
            finding.platform.label,
            managed,
        )
        .is_some();
        if finding.platform.shipped_in_rust_core && !host_isolated {
            pass(
                checks,
                LEFT_CORE_LABS_CHECK,
                format!(
                    "{} This Rust build still ships built-in {} support, so the profile keeps \
                     working unchanged. Evidence: {}.",
                    notice,
                    finding.platform.label,
                    finding.evidence.join("; ")
                ),
            );
        } else {
            warn(
                checks,
                LEFT_CORE_LABS_CHECK,
                format!(
                    "{} {} is not bundled or cannot load in this profile. Run `hermes plugins \
                     list` to see installed plugins, and see the plugin installation docs to add \
                     or enable the Labs plugin. Evidence: {}.",
                    notice,
                    finding.platform.label,
                    finding.evidence.join("; ")
                ),
            );
        }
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

/// Doctor check name for the gateway service's optional systemd manager
/// environment.
const GATEWAY_SERVICE_ENV_CHECK: &str = "gateway_service_env";
/// Process environment override carrying the raw gateway service manager
/// environment in `systemctl show-environment` form.
const HERMES_SYSTEMD_MANAGER_ENV_VAR: &str = "HERMES_SYSTEMD_MANAGER_ENV";
/// Optional process environment override carrying the raw `UnsetEnvironment=`
/// value for the gateway service.
const HERMES_SYSTEMD_UNSET_ENV_VAR: &str = "HERMES_SYSTEMD_UNSET_ENV";
/// Profile-home file naming the optional gateway service manager environment.
const GATEWAY_SERVICE_ENV_FILE_NAME: &str = "gateway.systemd.env";
/// Unix user-unit path, relative to `$XDG_CONFIG_HOME`, carrying the gateway
/// service unit file.
#[cfg(unix)]
const GATEWAY_SERVICE_UNIT_RELPATH: &str = "systemd/user/hermes-gateway.service";

/// One optional systemd manager environment input for the gateway service.
struct GatewayServiceEnvInput {
    /// Raw newline-delimited manager environment in `systemctl
    /// show-environment` form.
    raw_env: String,
    /// Raw `UnsetEnvironment=` value, empty when the source declares none.
    raw_unset: String,
}

/// Report the gateway service's optional systemd manager environment.
///
/// Sources are inspected in order: the `HERMES_SYSTEMD_MANAGER_ENV` process
/// override (with the optional `HERMES_SYSTEMD_UNSET_ENV`), then the bounded,
/// symlink-free `gateway.systemd.env` file in the profile home, then (on Unix)
/// the `Environment=` and `UnsetEnvironment=` lines of the user unit file.
/// Values never reach the report: only variable counts and sorted key names
/// pass through [`sanitize_boundary_summary`], and parse or read failures fail
/// closed to a warning carrying a redacted, bounded summary.
fn check_gateway_service_environment(
    home: &hermes_core::HermesHome,
    secrets: &SecretScope,
    checks: &mut Vec<DoctorCheck>,
) {
    match gateway_service_env_input(home) {
        Ok(input) => check_gateway_service_env_with_input(input, secrets, checks),
        Err(error) => warn(
            checks,
            GATEWAY_SERVICE_ENV_CHECK,
            sanitize_boundary_summary(&format_inspection_error(&error, secrets), secrets),
        ),
    }
}

/// Decode one resolved manager environment input, apply its unset directives,
/// and report key names only. `None` means no source exists: empty input is
/// still parsed cleanly and the healthy absence reported.
fn check_gateway_service_env_with_input(
    input: Option<GatewayServiceEnvInput>,
    secrets: &SecretScope,
    checks: &mut Vec<DoctorCheck>,
) {
    let Some(input) = input else {
        // No source is configured: parse empty input cleanly, then report the
        // healthy absence without any override detail.
        let env =
            hermes_core::systemd_env::parse_systemd_manager_environment("").unwrap_or_default();
        return pass(
            checks,
            GATEWAY_SERVICE_ENV_CHECK,
            sanitize_boundary_summary(&format_gateway_service_env_summary(&env), secrets),
        );
    };
    let inspected = hermes_core::systemd_env::parse_systemd_manager_environment(&input.raw_env)
        .and_then(|mut env| {
            hermes_core::systemd_env::apply_systemd_unset_environment(&mut env, &input.raw_unset)
                .map(|()| env)
        });
    match inspected {
        Ok(env) => pass(
            checks,
            GATEWAY_SERVICE_ENV_CHECK,
            sanitize_boundary_summary(&format_gateway_service_env_summary(&env), secrets),
        ),
        Err(error) => warn(
            checks,
            GATEWAY_SERVICE_ENV_CHECK,
            sanitize_boundary_summary(&format_inspection_error(&error, secrets), secrets),
        ),
    }
}

/// Report only the variable count and sorted key names of an inspected
/// manager environment; values never leave the parser. `BTreeMap` iteration is
/// already key-sorted, and the summary is redacted, control-stripped, and
/// bounded downstream by [`sanitize_boundary_summary`].
fn format_gateway_service_env_summary(env: &BTreeMap<String, String>) -> String {
    if env.is_empty() {
        return "no systemd gateway service environment overrides configured".to_owned();
    }
    let keys = env
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "inspected {} gateway service environment variable(s): {keys}",
        env.len()
    )
}

/// Decode the optional `HERMES_SYSTEMD_UNSET_ENV` process override.
///
/// Non-UTF-8 bytes are a validation error so the check fails closed to WARN
/// instead of silently treating the override as empty. Kept separate from the
/// process environment read so the `VarError` arms are unit-testable without
/// mutating global environment variables (unsafe under edition 2024).
fn systemd_unset_env_value(value: Result<String, std::env::VarError>) -> HermesResult<String> {
    match value {
        Ok(v) => Ok(v),
        Err(std::env::VarError::NotPresent) => Ok(String::new()),
        Err(std::env::VarError::NotUnicode(_)) => Err(HermesError::Validation(
            "HERMES_SYSTEMD_UNSET_ENV is not valid UTF-8".to_owned(),
        )),
    }
}

/// Resolve the optional gateway service manager environment input.
///
/// Process environment overrides win (the unset override is validated even
/// when set alone); otherwise the profile-home file is inspected, then (on
/// Unix) the user unit file. A source that exists but cannot be read safely
/// (symlink, non-regular file, oversized, invalid UTF-8) is an error rather
/// than a silent skip. `Ok(None)` means no source exists.
fn gateway_service_env_input(
    home: &hermes_core::HermesHome,
) -> HermesResult<Option<GatewayServiceEnvInput>> {
    let unset_env = std::env::var(HERMES_SYSTEMD_UNSET_ENV_VAR);
    let unset_present = unset_env.is_ok();
    let raw_unset = systemd_unset_env_value(unset_env)?;
    let manager_env = std::env::var_os(HERMES_SYSTEMD_MANAGER_ENV_VAR);
    if manager_env.is_some() || unset_present {
        let raw_env = match manager_env {
            Some(raw) => raw.into_string().map_err(|_| {
                HermesError::Validation(format!(
                    "{HERMES_SYSTEMD_MANAGER_ENV_VAR} is not valid UTF-8"
                ))
            })?,
            None => String::new(),
        };
        return Ok(Some(GatewayServiceEnvInput { raw_env, raw_unset }));
    }
    let home_file = home.root().join(GATEWAY_SERVICE_ENV_FILE_NAME);
    if let Some(content) =
        read_gateway_service_env_file(&home_file, "gateway service environment file")?
    {
        // A profile-home file carrying `Environment=`/`UnsetEnvironment=`
        // lines is read as a unit file; otherwise its content is the raw
        // manager environment itself.
        let (raw_env, raw_unset) =
            systemd_unit_env_lines(&content)?.unwrap_or_else(|| (content, String::new()));
        return Ok(Some(GatewayServiceEnvInput { raw_env, raw_unset }));
    }
    #[cfg(unix)]
    {
        if let Some(config_home) = std::env::var_os("XDG_CONFIG_HOME") {
            return gateway_service_unit_env_input(Path::new(&config_home), home.root());
        }
    }
    Ok(None)
}

/// Resolve the optional environment overrides declared by the Unix user unit
/// file under `config_home`.
///
/// An ordinary `.service` unit with neither `Environment=` nor
/// `UnsetEnvironment=` is not an environment source: returning `Ok(None)`
/// avoids feeding the entire unit file into the unset parser as `raw_unset`.
#[cfg(unix)]
fn gateway_service_unit_env_input(
    config_home: &Path,
    home_root: &Path,
) -> HermesResult<Option<GatewayServiceEnvInput>> {
    let unit_path = config_home.join(GATEWAY_SERVICE_UNIT_RELPATH);
    let Some(content) = read_gateway_service_env_file(&unit_path, "gateway service unit file")?
    else {
        return Ok(None);
    };
    // A value no unit line can carry means the file cannot be read as
    // systemd would read it; fail closed before any key is reported.
    hermes_core::systemd_env::validate_systemd_unit_text(&content)?;
    let names_this_gateway =
        hermes_core::systemd_env::systemd_unit_references_source(&content, home_root, home_root)
            || content.lines().any(|line| {
                line.strip_prefix("ExecStart=").is_some_and(|command| {
                    command.contains("hermes") && command.contains("gateway")
                })
            });
    if !names_this_gateway {
        return Ok(None);
    }
    let Some((raw_env, raw_unset)) = systemd_unit_env_lines(&content)? else {
        return Ok(None);
    };
    Ok(Some(GatewayServiceEnvInput { raw_env, raw_unset }))
}

/// Read one bounded, symlink-free gateway service environment source file.
///
/// `Ok(None)` means the file does not exist (or is a directory). Symlinks,
/// non-regular files, oversized inputs, and invalid UTF-8 are errors: the
/// check fails closed with a redacted summary instead of silently skipping a
/// source an operator configured.
fn read_gateway_service_env_file(path: &Path, label: &str) -> HermesResult<Option<String>> {
    let Some((file, metadata)) = hermes_core::open_regular_nofollow(path, label, true)? else {
        return Ok(None);
    };
    let limit = u64::try_from(hermes_core::systemd_env::MAX_SYSTEMD_ENV_BYTES)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    if metadata.len() > limit {
        return Err(HermesError::Validation(format!(
            "{label} exceeds the {} byte limit",
            hermes_core::systemd_env::MAX_SYSTEMD_ENV_BYTES
        )));
    }
    let mut content = String::new();
    file.take(limit).read_to_string(&mut content)?;
    if content.len() > hermes_core::systemd_env::MAX_SYSTEMD_ENV_BYTES {
        return Err(HermesError::Validation(format!(
            "{label} exceeds the {} byte limit",
            hermes_core::systemd_env::MAX_SYSTEMD_ENV_BYTES
        )));
    }
    Ok(Some(content))
}

/// Split a unit file's `Environment=` and `UnsetEnvironment=` property lines.
///
/// Leading whitespace is insignificant, as in systemd unit files. Returns
/// `None` when the file declares neither property, so the caller can treat the
/// content as a raw manager environment instead. Multiple property lines are
/// joined in file order: environment values as newline-delimited entries and
/// unset values as whitespace-separated tokens, both matching the parser's
/// grammar.
///
/// An `Environment=` value may carry several space-separated `KEY=VALUE`
/// assignments, each optionally wrapped in a matching pair of double or single
/// quotes. Each word becomes one entry with such an outer pair removed (see
/// [`environment_assignment_entries`]), so no reported key keeps a quote
/// character.
///
/// # Errors
///
/// Returns [`HermesError::Validation`] when an `Environment=` value cannot be
/// split with certainty, such as a quote left unterminated or a bare trailing
/// backslash; the check then fails closed instead of reporting a key that
/// still carries a quote.
fn systemd_unit_env_lines(content: &str) -> HermesResult<Option<(String, String)>> {
    let mut declared = false;
    let mut env_values: Vec<String> = Vec::new();
    let mut unset_values: Vec<&str> = Vec::new();
    for line in content.lines() {
        let line = line.trim_start();
        if let Some(value) = line.strip_prefix("Environment=") {
            declared = true;
            env_values.extend(
                environment_assignment_entries(value)?
                    .into_iter()
                    .map(|entry| entry.replace("%%", "%")),
            );
        } else if let Some(value) = line.strip_prefix("UnsetEnvironment=") {
            declared = true;
            unset_values.push(value.trim_end());
        }
    }
    if !declared {
        return Ok(None);
    }
    Ok(Some((env_values.join("\n"), unset_values.join(" "))))
}

/// Where the current word stands with regard to an opening quote.
#[derive(PartialEq, Eq)]
enum OuterQuote {
    /// The word did not open with a quote.
    None,
    /// The opening quote is still open; it is removed from the entry.
    Open,
    /// The opening quote has closed; only whitespace or the end may follow.
    Closed,
}

/// Which quote is currently open in a word.
#[derive(Clone, Copy)]
enum Quote {
    /// An opening single quote.
    Single,
    /// An opening double quote.
    Double,
}

impl Quote {
    /// The character that opened the quote.
    fn character(self) -> char {
        match self {
            Self::Single => '\'',
            Self::Double => '"',
        }
    }
}

/// Refusal for an `Environment=` value that ends in a bare backslash.
fn bare_backslash() -> HermesError {
    HermesError::Validation(
        "an Environment= value ends with a bare backslash that escapes nothing".to_owned(),
    )
}

/// Split one `Environment=` property value into its `KEY=VALUE` entries.
///
/// systemd splits the value at whitespace outside quotes, and each resulting
/// word may be wrapped in a matching pair of double or single quotes, which it
/// removes. The same split is applied here, so `Environment="A=1" "B=2"`
/// yields the two entries `A=1` and `B=2`. A word that is not wrapped as a
/// whole keeps its inner quotes untouched, so a `$'...'` value still reaches
/// the manager-environment parser verbatim.
///
/// A backslash escapes the next character outside quotes and inside double
/// quotes, following the unset tokenizer of `hermes_core::systemd_env`: `\"`
/// does not close an open double quote and `\\` is one literal backslash,
/// while an escaped character that is neither keeps its backslash. Inside
/// single quotes a backslash is an ordinary character.
///
/// # Errors
///
/// Returns [`HermesError::Validation`] when a quote is left unterminated, the
/// value ends in a bare backslash, an opening quote does not wrap its word as
/// a whole, or a quote remains in a variable name. Each message names neither
/// a key nor a value.
fn environment_assignment_entries(value: &str) -> HermesResult<Vec<String>> {
    let mut entries: Vec<String> = Vec::new();
    let mut current = String::new();
    // Whether the current word has begun, where it stands with regard to an
    // opening quote, and which quote is currently open.
    let mut started = false;
    let mut outer = OuterQuote::None;
    let mut quote: Option<Quote> = None;
    let mut characters = value.chars();
    while let Some(character) = characters.next() {
        match quote {
            // The matching quote closes; it is dropped when it wrapped the
            // word as a whole and kept when it opened inside the word.
            Some(active) if character == active.character() => {
                quote = None;
                if outer == OuterQuote::Open {
                    outer = OuterQuote::Closed;
                } else {
                    current.push(character);
                }
            }
            // Inside single quotes every other character is literal.
            Some(Quote::Single) => current.push(character),
            // Inside double quotes a backslash escapes the next character.
            Some(Quote::Double) => match character {
                '\\' => match characters.next() {
                    Some(escaped @ ('"' | '\\')) => current.push(escaped),
                    Some(other) => {
                        current.push('\\');
                        current.push(other);
                    }
                    None => return Err(bare_backslash()),
                },
                _ => current.push(character),
            },
            None => match character {
                ' ' | '\t' => {
                    if started {
                        entries.push(std::mem::take(&mut current));
                        started = false;
                        outer = OuterQuote::None;
                    }
                }
                // An opening quote has to wrap the word as a whole.
                _ if outer == OuterQuote::Closed => {
                    return Err(HermesError::Validation(
                        "an Environment= quote does not wrap its assignment as a whole".to_owned(),
                    ));
                }
                // A quote opening inside the word stays in the entry.
                '\'' | '"' => {
                    if started {
                        current.push(character);
                    } else {
                        outer = OuterQuote::Open;
                    }
                    quote = Some(match character {
                        '\'' => Quote::Single,
                        _ => Quote::Double,
                    });
                    started = true;
                }
                '\\' => {
                    let Some(escaped) = characters.next() else {
                        return Err(bare_backslash());
                    };
                    current.push(escaped);
                    started = true;
                }
                _ => {
                    current.push(character);
                    started = true;
                }
            },
        }
    }
    if let Some(unterminated) = quote {
        return Err(HermesError::Validation(format!(
            "an Environment= value has an unterminated {} quote",
            unterminated.character()
        )));
    }
    if started {
        entries.push(current);
    }
    // systemd rejects an assignment whose variable name carries a quote, so
    // refuse it instead of reporting a quoted key.
    for entry in &entries {
        let name = entry
            .split_once('=')
            .map_or(entry.as_str(), |(name, _)| name);
        if name.contains(['"', '\'']) {
            return Err(HermesError::Validation(
                "an Environment= assignment has a quote in its variable name".to_owned(),
            ));
        }
    }
    Ok(entries)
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

    #[test]
    fn gateway_service_env_reports_key_names_only_and_applies_unsets() {
        let dir = tempfile::tempdir().unwrap();
        let home = hermes_core::HermesHome::resolve(Some(dir.path()), None).unwrap();
        std::fs::write(
            home.root().join(super::GATEWAY_SERVICE_ENV_FILE_NAME),
            "Environment=KEEP_ME=$'tab\\there'\n\
             Environment=DROP_ME=$'voice-secret-7731'\n\
             Environment=OTHER=plain\n\
             UnsetEnvironment=DROP_ME\n",
        )
        .unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("GATEWAY_ENV_CANARY", "voice-secret-7731")
            .unwrap();

        let mut checks = Vec::new();
        check_gateway_service_environment(&home, &secrets, &mut checks);

        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].name, "gateway_service_env");
        assert_eq!(checks[0].status, "PASS");
        // Only the variable count and sorted key names may reach the report.
        assert!(checks[0].detail.contains('2'), "{}", checks[0].detail);
        assert!(checks[0].detail.contains("KEEP_ME"), "{}", checks[0].detail);
        assert!(checks[0].detail.contains("OTHER"), "{}", checks[0].detail);
        // The unset key and every decoded value must never appear.
        assert!(
            !checks[0].detail.contains("DROP_ME"),
            "{}",
            checks[0].detail
        );
        assert!(!checks[0].detail.contains('\t'), "{}", checks[0].detail);
        assert!(
            !checks[0].detail.contains("voice-secret-7731"),
            "{}",
            checks[0].detail
        );
        assert!(!checks[0].detail.contains("plain"), "{}", checks[0].detail);
    }

    #[test]
    fn matrix_e2ee_backend_check_passes_known_values_and_the_auto_default() {
        // Unset: the auto default is reported without echoing any value.
        let mut checks = Vec::new();
        check_matrix_e2ee_backend(&SecretScope::in_memory(), &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].name, MATRIX_E2EE_CHECK);
        assert_eq!(checks[0].status, "PASS");
        assert!(checks[0].detail.contains("unset"), "{}", checks[0].detail);
        assert!(checks[0].detail.contains("auto"), "{}", checks[0].detail);

        for (raw, expected) in [("vodozemac", "vodozemac"), ("AUTO", "auto"), ("  ", "auto")] {
            let mut secrets = SecretScope::in_memory();
            secrets.set(MATRIX_E2EE_BACKEND_ENV, raw).unwrap();
            checks.clear();
            check_matrix_e2ee_backend(&secrets, &mut checks);
            assert_eq!(checks.len(), 1, "{raw}");
            assert_eq!(checks[0].status, "PASS", "{raw}");
            assert!(checks[0].detail.contains(expected), "{}", checks[0].detail);
        }
    }

    #[test]
    fn matrix_e2ee_backend_check_warns_on_unknown_values_and_libolm() {
        // An unrecognized value selects no backend: fail closed with a
        // warning that names the accepted choices but never the raw value.
        let mut secrets = SecretScope::in_memory();
        secrets.set(MATRIX_E2EE_BACKEND_ENV, "olm-please").unwrap();
        let mut checks = Vec::new();
        check_matrix_e2ee_backend(&secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "WARN");
        assert!(
            checks[0].detail.contains("fail closed"),
            "{}",
            checks[0].detail
        );
        assert!(
            checks[0].detail.contains("vodozemac"),
            "{}",
            checks[0].detail
        );
        assert!(
            !checks[0].detail.contains("olm-please"),
            "{}",
            checks[0].detail
        );

        // The deprecated libolm fallback is reported with its deprecation.
        let mut secrets = SecretScope::in_memory();
        secrets.set(MATRIX_E2EE_BACKEND_ENV, "libolm").unwrap();
        checks.clear();
        check_matrix_e2ee_backend(&secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "WARN");
        assert!(checks[0].detail.contains("libolm"), "{}", checks[0].detail);
        assert!(
            checks[0].detail.contains("deprecated"),
            "{}",
            checks[0].detail
        );
    }

    #[test]
    fn gateway_service_env_unit_lines_extract_both_properties_in_order() {
        let content = "Description=hermes gateway\n\
                       [Service]\n\
                       ExecStart=/usr/bin/hermes\n\
                       Environment=FIRST=one\n\
                       Environment=SECOND=$'two\\nlines'\n\
                       UnsetEnvironment=LEGACY_TOKEN\n";
        let (raw_env, raw_unset) = systemd_unit_env_lines(content).unwrap().unwrap();
        assert_eq!(raw_env, "FIRST=one\nSECOND=$'two\\nlines'");
        assert_eq!(raw_unset, "LEGACY_TOKEN");

        // A file without either property is not a unit-style environment.
        assert!(
            systemd_unit_env_lines("[Service]\nExecStart=/bin/true\n")
                .unwrap()
                .is_none()
        );
        // An unset-only file still declares an environment source.
        let (raw_env, raw_unset) = systemd_unit_env_lines("UnsetEnvironment=ONLY_UNSET\n")
            .unwrap()
            .unwrap();
        assert_eq!(raw_env, "");
        assert_eq!(raw_unset, "ONLY_UNSET");
    }

    #[test]
    fn gateway_service_env_unit_lines_unquote_environment_assignments() {
        // Every quoted assignment becomes one entry whose key carries no
        // quote, several space-separated pairs split cleanly, and a `$'...'`
        // value that is not wrapped as a whole stays verbatim.
        let content = "[Service]\n\
                       Environment=\"FIRST=alpha-value-1\" 'SECOND=beta-value-2'\n\
                       Environment=THIRD=$'gamma\\nvalue' FOURTH=delta-value-4\n\
                       UnsetEnvironment=LEGACY_TOKEN\n";
        let (raw_env, raw_unset) = systemd_unit_env_lines(content).unwrap().unwrap();
        assert_eq!(
            raw_env,
            "FIRST=alpha-value-1\nSECOND=beta-value-2\nTHIRD=$'gamma\\nvalue'\nFOURTH=delta-value-4"
        );
        assert_eq!(raw_unset, "LEGACY_TOKEN");

        // The manager-environment parser now sees bare key names, so the
        // report lists every key and never a value.
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("GATEWAY_ENV_CANARY", "leaked-value-5207")
            .unwrap();
        let mut checks = Vec::new();
        check_gateway_service_env_with_input(
            Some(super::GatewayServiceEnvInput {
                raw_env,
                raw_unset: String::new(),
            }),
            &secrets,
            &mut checks,
        );
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "PASS", "{}", checks[0].detail);
        for key in ["FIRST", "SECOND", "THIRD", "FOURTH"] {
            assert!(checks[0].detail.contains(key), "{}", checks[0].detail);
            assert!(
                !checks[0].detail.contains(&format!("\"{key}")),
                "key kept a leading quote: {}",
                checks[0].detail
            );
        }
        for value in ["alpha-value-1", "beta-value-2", "delta-value-4"] {
            assert!(!checks[0].detail.contains(value), "{}", checks[0].detail);
        }

        // An unterminated quote fails closed and names neither key nor value.
        let error = systemd_unit_env_lines("Environment=\"FIRST=alpha-value-1\n").unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error:?}");
        assert!(
            error.to_string().contains("unterminated"),
            "unexpected refusal: {error}"
        );
        assert!(!error.to_string().contains("alpha-value-1"), "{error}");

        // A word without an assignment is still handed to the parser, which
        // refuses it without echoing it.
        let (raw_env, _) = systemd_unit_env_lines("Environment=FIRST=alpha-value-1 leaky-word\n")
            .unwrap()
            .unwrap();
        checks.clear();
        check_gateway_service_env_with_input(
            Some(super::GatewayServiceEnvInput {
                raw_env,
                raw_unset: String::new(),
            }),
            &secrets,
            &mut checks,
        );
        assert_eq!(checks[0].status, "WARN", "{}", checks[0].detail);
        assert!(
            !checks[0].detail.contains("leaky-word"),
            "{}",
            checks[0].detail
        );
        assert!(
            !checks[0].detail.contains("alpha-value-1"),
            "{}",
            checks[0].detail
        );
    }

    #[test]
    fn gateway_service_env_unit_lines_honor_backslash_escapes() {
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("GATEWAY_ENV_CANARY", "leaked-value-5309")
            .unwrap();
        let mut checks = Vec::new();

        // Inside double quotes a backslash escapes the next character: an
        // escaped double quote neither closes the opening quote nor splits
        // the assignment, and only key names reach the report.
        let (raw_env, raw_unset) = systemd_unit_env_lines(
            "[Service]\n\
             Environment=\"FIRST=alpha\\\"bravo\\\"charlie\" \"SECOND=delta\\\"echo\" THIRD=foxtrot\n",
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            raw_env,
            "FIRST=alpha\"bravo\"charlie\nSECOND=delta\"echo\nTHIRD=foxtrot"
        );
        assert_eq!(raw_unset, "");
        check_gateway_service_env_with_input(
            Some(super::GatewayServiceEnvInput {
                raw_env,
                raw_unset: String::new(),
            }),
            &secrets,
            &mut checks,
        );
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "PASS", "{}", checks[0].detail);
        for key in ["FIRST", "SECOND", "THIRD"] {
            assert!(checks[0].detail.contains(key), "{}", checks[0].detail);
            assert!(
                !checks[0].detail.contains(&format!("\"{key}")),
                "key kept a leading quote: {}",
                checks[0].detail
            );
        }
        for value in ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"] {
            assert!(!checks[0].detail.contains(value), "{}", checks[0].detail);
        }

        // An escaped backslash is one literal backslash, inside double quotes
        // and outside them alike, so the assignments still split cleanly. The
        // manager-environment parser then refuses the value while naming the
        // key only.
        let (raw_env, _) = systemd_unit_env_lines(
            "[Service]\nEnvironment=\"FIRST=alpha\\\\bravo\" SECOND=charlie\\\\delta\n",
        )
        .unwrap()
        .unwrap();
        assert_eq!(raw_env, "FIRST=alpha\\bravo\nSECOND=charlie\\delta");
        checks.clear();
        check_gateway_service_env_with_input(
            Some(super::GatewayServiceEnvInput {
                raw_env,
                raw_unset: String::new(),
            }),
            &secrets,
            &mut checks,
        );
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "WARN", "{}", checks[0].detail);
        assert!(checks[0].detail.contains("FIRST"), "{}", checks[0].detail);
        for value in ["alpha", "bravo", "charlie", "delta"] {
            assert!(!checks[0].detail.contains(value), "{}", checks[0].detail);
        }

        // Inside single quotes a backslash is an ordinary character: it does
        // not escape the matching quote and is never a bare trailing one.
        let (raw_env, _) = systemd_unit_env_lines(
            "[Service]\nEnvironment='FIRST=alpha\\bravo' 'SECOND=charlie\\'\n",
        )
        .unwrap()
        .unwrap();
        assert_eq!(raw_env, "FIRST=alpha\\bravo\nSECOND=charlie\\");

        // An escaped double quote that leaves the opening quote unterminated
        // fails closed: the refusal names neither key nor value.
        let error = systemd_unit_env_lines("Environment=\"FIRST=alpha\\\"bravo\n").unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error:?}");
        assert!(
            error.to_string().contains("unterminated"),
            "unexpected refusal: {error}"
        );
        for private in ["FIRST", "alpha", "bravo"] {
            assert!(!error.to_string().contains(private), "{error}");
        }
        // Through the report the same line is a warning that never shows a
        // key, quoted or not.
        let dir = tempfile::tempdir().unwrap();
        let home = hermes_core::HermesHome::resolve(Some(dir.path()), None).unwrap();
        std::fs::write(
            home.root().join(super::GATEWAY_SERVICE_ENV_FILE_NAME),
            "Environment=\"FIRST=alpha\\\"\n",
        )
        .unwrap();
        checks.clear();
        check_gateway_service_environment(&home, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "WARN", "{}", checks[0].detail);
        assert!(
            checks[0].detail.contains("unterminated"),
            "{}",
            checks[0].detail
        );
        assert!(!checks[0].detail.contains("FIRST"), "{}", checks[0].detail);

        // A bare trailing backslash fails closed outside quotes and inside
        // double quotes alike, and the refusal names neither key nor value.
        for content in ["Environment=FIRST=alpha\\", "Environment=\"FIRST=alpha\\"] {
            let error = systemd_unit_env_lines(content).unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error:?}");
            assert!(
                error.to_string().contains("backslash"),
                "unexpected refusal: {error}"
            );
            for private in ["FIRST", "alpha"] {
                assert!(!error.to_string().contains(private), "{error}");
            }
        }
    }

    #[test]
    fn gateway_service_env_unit_lines_refuse_quotes_around_a_variable_name() {
        // An opening quote must wrap its whole word, and no escaped or embedded
        // quote may end up in a variable name: each refusal fails closed and
        // names neither key nor value.
        for (content, refusal) in [
            ("Environment=\"FIRST=alpha\"bravo\n", "wrap"),
            ("Environment=\\\"FIRST=alpha\\\"\n", "variable name"),
            ("Environment=FIRST\\\"alpha=bravo\n", "variable name"),
        ] {
            let error = systemd_unit_env_lines(content).unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error:?}");
            assert!(
                error.to_string().contains(refusal),
                "unexpected refusal: {error}"
            );
            for private in ["FIRST", "alpha", "bravo"] {
                assert!(!error.to_string().contains(private), "{error}");
            }
        }
    }

    #[test]
    fn gateway_service_env_malformed_or_oversized_input_fails_closed() {
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("GATEWAY_ENV_CANARY", "leaked-value-4417")
            .unwrap();

        // A backslash outside $'...' is rejected; the diagnostic names the key
        // but never the value.
        let malformed = super::GatewayServiceEnvInput {
            raw_env: "BAD_KEY=raw\\leaked-value-4417\n".to_owned(),
            raw_unset: String::new(),
        };
        let mut checks = Vec::new();
        check_gateway_service_env_with_input(Some(malformed), &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].name, "gateway_service_env");
        assert_eq!(checks[0].status, "WARN");
        assert!(checks[0].detail.contains("BAD_KEY"), "{}", checks[0].detail);
        assert!(
            !checks[0].detail.contains("leaked-value-4417"),
            "{}",
            checks[0].detail
        );

        // An oversized manager environment fails the parser's byte limit.
        let oversized = super::GatewayServiceEnvInput {
            raw_env: "x".repeat(hermes_core::systemd_env::MAX_SYSTEMD_ENV_BYTES + 1),
            raw_unset: String::new(),
        };
        checks.clear();
        check_gateway_service_env_with_input(Some(oversized), &secrets, &mut checks);
        assert_eq!(checks[0].status, "WARN");
        assert!(checks[0].detail.contains("exceeds"), "{}", checks[0].detail);
        assert!(
            !checks[0].detail.contains("xxxx"),
            "oversized content must not leak into the report"
        );

        // A malformed unset directive fails closed as well.
        let bad_unset = super::GatewayServiceEnvInput {
            raw_env: "GOOD_KEY=ok\n".to_owned(),
            raw_unset: "'unterminated".to_owned(),
        };
        checks.clear();
        check_gateway_service_env_with_input(Some(bad_unset), &secrets, &mut checks);
        assert_eq!(checks[0].status, "WARN");
        assert!(
            !checks[0].detail.contains("GOOD_KEY"),
            "{}",
            checks[0].detail
        );
    }

    #[test]
    fn gateway_service_env_absent_source_passes_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let home = hermes_core::HermesHome::resolve(Some(dir.path()), None).unwrap();
        let secrets = SecretScope::in_memory();

        let mut checks = Vec::new();
        check_gateway_service_env_with_input(None, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].name, "gateway_service_env");
        assert_eq!(checks[0].status, "PASS");
        assert_eq!(
            checks[0].detail,
            "no systemd gateway service environment overrides configured"
        );

        // The full check also passes cleanly when no source file exists.
        checks.clear();
        check_gateway_service_environment(&home, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "PASS");
        assert_eq!(
            checks[0].detail,
            "no systemd gateway service environment overrides configured"
        );
    }

    #[cfg(unix)]
    #[test]
    fn gateway_service_env_ordinary_unit_file_passes_without_spurious_warn() {
        let dir = tempfile::tempdir().unwrap();
        let unit_dir = dir.path().join("systemd/user");
        std::fs::create_dir_all(&unit_dir).unwrap();
        let unit_path = unit_dir.join("hermes-gateway.service");
        std::fs::write(
            &unit_path,
            "[Unit]\n\
             Description=Hermes Gateway\n\
             [Service]\n\
             ExecStart=/usr/bin/hermes gateway\n\
             Restart=on-failure\n",
        )
        .unwrap();
        let secrets = SecretScope::in_memory();

        // A unit with no `Environment=`/`UnsetEnvironment=` is not an
        // environment source; it must not be fed to the unset parser.
        let input = super::gateway_service_unit_env_input(dir.path(), dir.path()).unwrap();
        assert!(input.is_none());
        let mut checks = Vec::new();
        check_gateway_service_env_with_input(input, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].name, "gateway_service_env");
        assert_eq!(checks[0].status, "PASS");
        assert_eq!(
            checks[0].detail,
            "no systemd gateway service environment overrides configured"
        );

        // A unit declaring the properties still resolves as an input.
        std::fs::write(
            &unit_path,
            "[Unit]\n\
             Description=Hermes Gateway\n\
             [Service]\n\
             ExecStart=/usr/bin/hermes gateway\n\
             Environment=UNIT_KEY=unit-value-9137\n\
             UnsetEnvironment=LEGACY_KEY\n",
        )
        .unwrap();
        let input = super::gateway_service_unit_env_input(dir.path(), dir.path())
            .unwrap()
            .unwrap();
        assert_eq!(input.raw_env, "UNIT_KEY=unit-value-9137");
        assert_eq!(input.raw_unset, "LEGACY_KEY");
        checks.clear();
        check_gateway_service_env_with_input(Some(input), &secrets, &mut checks);
        assert_eq!(checks[0].status, "PASS");
        assert!(
            checks[0].detail.contains("UNIT_KEY"),
            "{}",
            checks[0].detail
        );
        assert!(
            !checks[0].detail.contains("unit-value-9137"),
            "{}",
            checks[0].detail
        );
    }

    #[cfg(any(unix, windows))]
    fn invalid_utf8_os_string() -> std::ffi::OsString {
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            std::ffi::OsString::from_vec(vec![0xff, 0xfe])
        }
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStringExt;
            std::ffi::OsString::from_wide(&[0xd800])
        }
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn gateway_service_env_non_utf8_unset_override_fails_closed() {
        let secrets = SecretScope::in_memory();
        let error = super::systemd_unset_env_value(Err(std::env::VarError::NotUnicode(
            invalid_utf8_os_string(),
        )))
        .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error:?}");
        let mut checks = Vec::new();
        warn(
            &mut checks,
            super::GATEWAY_SERVICE_ENV_CHECK,
            sanitize_boundary_summary(&format_inspection_error(&error, &secrets), &secrets),
        );
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "WARN");
        assert!(
            checks[0].detail.contains("HERMES_SYSTEMD_UNSET_ENV"),
            "{}",
            checks[0].detail
        );
        assert!(checks[0].detail.contains("UTF-8"), "{}", checks[0].detail);

        // Absent and valid overrides remain clean.
        assert_eq!(
            super::systemd_unset_env_value(Err(std::env::VarError::NotPresent)).unwrap(),
            ""
        );
        assert_eq!(
            super::systemd_unset_env_value(Ok("LEGACY_KEY".to_owned())).unwrap(),
            "LEGACY_KEY"
        );
    }

    #[cfg(unix)]
    #[test]
    fn gateway_service_env_refuses_symlinked_source_files() {
        let dir = tempfile::tempdir().unwrap();
        let home = hermes_core::HermesHome::resolve(Some(dir.path()), None).unwrap();
        let real = dir.path().join("real.env");
        std::fs::write(&real, "SECRET_KEY=real-value-8842\n").unwrap();
        std::os::unix::fs::symlink(
            &real,
            home.root().join(super::GATEWAY_SERVICE_ENV_FILE_NAME),
        )
        .unwrap();
        let secrets = SecretScope::in_memory();

        let mut checks = Vec::new();
        check_gateway_service_environment(&home, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].name, "gateway_service_env");
        assert_eq!(checks[0].status, "WARN");
        assert!(checks[0].detail.contains("symlink"), "{}", checks[0].detail);
        assert!(
            !checks[0].detail.contains("real-value-8842"),
            "{}",
            checks[0].detail
        );
    }

    #[test]
    fn retired_xai_models_clean_config_passes_without_warnings() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.yaml");
        std::fs::write(
            &config_path,
            "provider: xai\nmodel: grok-4.3\nweb:\n  xai:\n    model: grok-4.7\nimage_gen:\n  provider: xai\n  model: grok-imagine-image-2.0\n",
        )
        .unwrap();
        let secrets = SecretScope::in_memory();
        let mut checks = Vec::new();
        check_retired_xai_models(&config_path, &secrets, &mut checks);
        assert_eq!(checks.len(), 1, "{checks:?}");
        assert_eq!(checks[0].name, XAI_RETIREMENT_CHECK);
        assert_eq!(checks[0].status, "PASS");
        assert!(checks[0].detail.contains("No retired xAI models"));
    }

    #[test]
    fn retired_xai_models_report_mixed_picks_and_sorted_guides() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.yaml");
        std::fs::write(
            &config_path,
            "provider: xai\nmodel: grok-3\nsecret_probe: sentinel-secret-value\nauxiliary:\n  vision:\n    model: grok-4-fast-non-reasoning\nweb:\n  xai:\n    model: grok-build-0.1\nimage_gen:\n  provider: xai\n  model: grok-imagine-image-quality\n",
        )
        .unwrap();
        let secrets = SecretScope::in_memory();
        let mut checks = Vec::new();
        check_retired_xai_models(&config_path, &secrets, &mut checks);
        assert_eq!(checks.len(), 5, "{checks:?}");
        assert!(checks.iter().all(|check| check.status == "WARN"));
        assert!(
            checks
                .iter()
                .all(|check| !check.detail.contains('\u{2014}')),
            "{checks:?}"
        );
        assert!(
            checks
                .iter()
                .all(|check| !check.detail.contains("sentinel-secret-value")),
            "{checks:?}"
        );
        let joined = checks
            .iter()
            .map(|check| check.detail.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        for expected in [
            "model: 'grok-3'",
            "auxiliary.vision.model: 'grok-4-fast-non-reasoning'",
            "May 15, 2026",
            "web.xai.model: 'grok-build-0.1'",
            "November 19, 2026",
            "image_gen.model: 'grok-imagine-image-quality'",
            "grok-imagine-image-2.0",
            "November 2, 2026",
        ] {
            assert!(joined.contains(expected), "missing {expected}: {joined}");
        }
        let guide_check = checks
            .iter()
            .find(|check| check.name == XAI_RETIREMENT_GUIDES_CHECK)
            .unwrap();
        let first = "https://docs.x.ai/developers/migration/imagine-image-quality-nov-2";
        let second = "https://docs.x.ai/developers/migration/may-15-retirement";
        let third = "https://docs.x.ai/developers/release-notes";
        let ordered = guide_check.detail.find(first).unwrap()
            < guide_check.detail.find(second).unwrap()
            && guide_check.detail.find(second).unwrap() < guide_check.detail.find(third).unwrap();
        assert!(ordered, "{}", guide_check.detail);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn left_core_labs_platforms_report_shipped_and_unbundled_truthfully() {
        let dir = tempfile::tempdir().unwrap();
        let home = hermes_core::HermesHome::resolve(Some(dir.path()), None).unwrap();
        std::fs::create_dir_all(home.root()).unwrap();

        // A platform this Rust build still ships surfaces as an informational
        // pass: upstream moved it to Labs, the built-in adapter keeps the
        // profile working, no enable command is suggested, and the configured
        // value never surfaces.
        std::fs::write(
            home.config_file(),
            "platforms:\n  simplex:\n    ws_url: ws://127.0.0.1:9944\n",
        )
        .unwrap();
        let mut checks = Vec::new();
        check_left_core_labs_platforms(&home, |_| None, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].name, LEFT_CORE_LABS_CHECK);
        assert_eq!(checks[0].status, "PASS");
        assert!(
            checks[0]
                .detail
                .contains("SimpleX Chat is now a Hermes Labs plugin"),
            "{}",
            checks[0].detail
        );
        assert!(
            checks[0].detail.contains("still ships built-in"),
            "{}",
            checks[0].detail
        );
        assert!(
            !checks[0].detail.contains("hermes plugins enable"),
            "{}",
            checks[0].detail
        );
        assert!(
            !checks[0].detail.contains("ws://127.0.0.1:9944"),
            "{}",
            checks[0].detail
        );

        // IRC left core one release later (config v68) and still ships
        // built-in here: the same informational pass names the platform and
        // keeps the configured server and channel out of the report.
        std::fs::write(
            home.config_file(),
            "platforms:\n  irc:\n    server: irc.example.org\n    channel: '#hermes'\n",
        )
        .unwrap();
        let mut checks = Vec::new();
        check_left_core_labs_platforms(&home, |_| None, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].name, LEFT_CORE_LABS_CHECK);
        assert_eq!(checks[0].status, "PASS");
        assert!(
            checks[0].detail.contains("IRC is now a Hermes Labs plugin"),
            "{}",
            checks[0].detail
        );
        assert!(
            checks[0].detail.contains("still ships built-in"),
            "{}",
            checks[0].detail
        );
        assert!(
            !checks[0].detail.contains("irc.example.org"),
            "{}",
            checks[0].detail
        );

        // A platform no longer bundled warns, points at `hermes plugins list`
        // and the plugin installation docs, never suggests the failing
        // `hermes plugins enable` for an uninstalled plugin, and keeps the
        // configured value out of the report.
        std::fs::write(
            home.config_file(),
            "platforms:\n  raft:\n    bridge_token: example-bridge-token\n",
        )
        .unwrap();
        let mut checks = Vec::new();
        check_left_core_labs_platforms(&home, |_| None, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "WARN");
        assert!(
            checks[0]
                .detail
                .contains("Raft is now a Hermes Labs plugin"),
            "{}",
            checks[0].detail
        );
        assert!(
            checks[0].detail.contains("hermes plugins list"),
            "{}",
            checks[0].detail
        );
        assert!(
            !checks[0].detail.contains("hermes plugins enable"),
            "{}",
            checks[0].detail
        );
        assert!(
            !checks[0].detail.contains("example-bridge-token"),
            "{}",
            checks[0].detail
        );

        // An unconfigured profile passes cleanly.
        std::fs::write(home.config_file(), "provider: openai\n").unwrap();
        let mut checks = Vec::new();
        check_left_core_labs_platforms(&home, |_| None, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "PASS");
        assert!(
            checks[0]
                .detail
                .contains("no configured platform moved to a Hermes Labs plugin"),
            "{}",
            checks[0].detail
        );

        // The full Twilio credential set in the profile `.env` surfaces the
        // SMS row as an informational pass naming the keys, never the values.
        std::fs::write(
            home.env_file(),
            "TWILIO_ACCOUNT_SID=example-account-sid\n\
             TWILIO_AUTH_TOKEN=example-auth-token\n\
             TWILIO_PHONE_NUMBER=+15550000000\n",
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(home.env_file(), std::fs::Permissions::from_mode(0o600))
                .unwrap();
        }
        std::fs::write(home.config_file(), "provider: openai\n").unwrap();
        let mut checks = Vec::new();
        check_left_core_labs_platforms(&home, profile_env_lookup(&home), &mut checks);
        assert_eq!(checks.len(), 1, "{checks:?}");
        assert_eq!(checks[0].status, "PASS", "{}", checks[0].detail);
        for key in [
            "TWILIO_ACCOUNT_SID",
            "TWILIO_AUTH_TOKEN",
            "TWILIO_PHONE_NUMBER",
        ] {
            assert!(
                checks[0]
                    .detail
                    .contains(&format!("{key} is set in the profile environment")),
                "{}",
                checks[0].detail
            );
        }
        assert!(
            checks
                .iter()
                .all(|check| !check.detail.contains("example-account-sid")
                    && !check.detail.contains("example-auth-token")),
            "{checks:?}"
        );
    }

    #[test]
    fn profile_env_lookup_never_leaks_process_env_into_named_profiles() {
        let dir = tempfile::tempdir().unwrap();
        let default = hermes_core::HermesHome::resolve(Some(dir.path()), None).unwrap();
        std::fs::create_dir_all(default.root()).unwrap();

        // The default profile falls back to the process environment, as at
        // agent start.
        let lookup = profile_env_lookup(&default);
        assert!(lookup("PATH").is_some(), "process env fallback expected");

        // A named profile reads its own `.env` and never the process
        // environment.
        let named = hermes_core::HermesHome::resolve(Some(dir.path()), Some("ops")).unwrap();
        std::fs::create_dir_all(named.root()).unwrap();
        std::fs::write(named.env_file(), "RAFT_PROFILE=example-profile-token\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(named.env_file(), std::fs::Permissions::from_mode(0o600))
                .unwrap();
        }
        let lookup = profile_env_lookup(&named);
        assert_eq!(
            lookup("RAFT_PROFILE").as_deref(),
            Some("example-profile-token")
        );
        assert_eq!(lookup("PATH"), None, "process env must not leak");
    }
}
