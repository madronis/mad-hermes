#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

//! Command-line entry point for the `hermes-xtask` release helper.
//!
//! The helper lives in its own workspace so the audited release
//! workspace keeps its member set, lockfile, and vet store untouched.
//! The `sbom` and `package` subcommands produce deterministic release
//! artifacts; the CI helper subcommands back the GitHub workflows so
//! they run no Python. See their modules for the exact guarantees.

use std::collections::HashSet;
use std::path::PathBuf;
use std::process::ExitCode;

mod ci;
mod licenses;
mod package;
mod sbom;

use crate::ci::CiError;
use crate::licenses::LicensesCommand;
use crate::package::PackageCommand;
use crate::sbom::{SbomCommand, VerifySbomCommand};

/// Exit status for command-line misuse, matching the reference parser.
const USAGE_EXIT: u8 = 2;
/// Exit status for a fail-closed generation error.
const FATAL_EXIT: u8 = 1;
/// Exit status for a retryable draft-asset verification state: the
/// release workflow re-reads the draft release and tries again.
const RETRY_EXIT: u8 = 10;

/// Help text printed for `--help` and, with a trailing error line, for
/// usage failures.
pub(crate) const USAGE: &str = "\
hermes-xtask - release helper for the hermes workspace

Usage: hermes-xtask <SUBCOMMAND> [OPTIONS]

Subcommands:
  sbom                 Generate the deterministic CycloneDX 1.5 SBOM for
                       the hermes release binary from the pinned
                       release inputs.
  verify-sbom          Verify a CycloneDX 1.5/1.6 SBOM against the
                       telemetry, Python, and Node.js dependency policy.
  third-party-licenses
                       Generate the deterministic
                       THIRD_PARTY_LICENSES.txt inventory for the hermes
                       release binary from the pinned cargo metadata
                       output.
  package              Package the hermes release archive, staged SBOM,
                       and checksums for one target.
  workspace-version    Read a [workspace.package] field of the workspace
                       manifest (default: version) and print it.
  release-manifest     Hash the dist release assets and write the
                       deterministic RELEASE-MANIFEST.json.
  release-id           Resolve the numeric id of the draft GitHub
                       release for a tag from a releases listing.
  verify-draft-assets  Verify the assets of a draft GitHub release
                       against the local release manifest.
  parse-sync-state     Parse SYNC_STATE.toml or the legacy SYNC_STATE
                       marker and print its fields as KEY=VALUE lines.
  docs-check           Validate the mdBook documentation site under
                       docs/site.

Options (sbom):
  --target <TRIPLE>         Rust target triple (required)
  --metadata <PATH>         cargo metadata output filtered for the target (required)
  --lockfile <PATH>         workspace lockfile [default: Cargo.lock]
  --manifest <PATH>         workspace manifest [default: Cargo.toml]
  --toolchain-file <PATH>   pinned toolchain file [default: rust-toolchain.toml]
  --toolchain <PATH>        alias for --toolchain-file
  --output <PATH>           output path, or - for standard output [default: -]
  --help                    print this help

Options (verify-sbom):
  <PATH>                    CycloneDX SBOM file to verify (required)
  --self-test               run the built-in fixture suite
  --help                    print this help

Options (third-party-licenses):
  --target <TRIPLE>         Rust target triple (required)
  --metadata <PATH>         cargo metadata output filtered for the target (required)
  --output <PATH>           output path, or - for standard output [default: -]
  --help                    print this help

Options (package):
  --binary <PATH>            release binary built for the target (required)
  --sbom <PATH>              generated sbom.cdx.json (required)
  --licenses <PATH>          generated THIRD_PARTY_LICENSES.txt (required)
  --target <TRIPLE>          Rust target triple (required)
  --version <VERSION>        workspace release version (required)
  --dist <PATH>              output directory [default: dist]
  --license <PATH>           license file [default: LICENSE]
  --notice <PATH>            notice file [default: NOTICE]
  --readme <PATH>            readme file [default: README.md]
  --upstream-attribution <PATH>
                             upstream attribution file [default:
                             UPSTREAM_ATTRIBUTION.md]
  --skills-root <PATH>       skills tree bundled as share/hermes/skills/
                             [default: skills]
  --optional-skills-root <PATH>
                             optional-skills tree bundled as
                             share/hermes/optional-skills/
                             [default: optional-skills]
  --locales-root <PATH>      locales tree bundled as share/hermes/locales/
                             [default: locales]
  --web-dist-root <PATH>     dashboard bundle bundled as share/hermes/web/dist/
                             when present [default: web/dist]
  --help                     print this help

Options (workspace-version):
  --manifest <PATH>         workspace manifest [default: Cargo.toml]
  --field <KEY>             [workspace.package] key to read [default: version]
  --help                    print this help

Options (release-manifest):
  --dist <PATH>             release asset directory (required)
  --tag <TAG>               release tag recorded in the manifest (required)
  --commit <SHA>            release commit recorded in the manifest (required)
  --source-date-epoch <N>   reproducible build timestamp (required)
  --output <PATH>           manifest output path (required)
  --dry-run                 expect the unsigned dry-run asset set
  --help                    print this help

Options (release-id):
  --input <PATH>            releases listing, or - for standard input (required)
  --tag <TAG>               release tag to resolve (required)
  --help                    print this help

Options (verify-draft-assets):
  --assets-json <PATH>      release read-back, or - for standard input (required)
  --dist <PATH>             directory holding RELEASE-MANIFEST.json (required)
  --tag <TAG>               release tag (required)
  --commit <SHA>            release commit (required)
  --release-id <N>          numeric id of the draft release (required)
  --help                    print this help

Options (parse-sync-state):
  --file <PATH>             SYNC_STATE.toml or the legacy SYNC_STATE marker (required)
  --help                    print this help

Options (docs-check):
  --site <PATH>             documentation site root [default: docs/site]
  --help                    print this help
";

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => failure.report(),
    }
}

/// Dispatches the requested subcommand.
fn run(arguments: &[String]) -> Result<(), Failure> {
    let Some((subcommand, rest)) = arguments.split_first() else {
        return Err(Failure::Usage("missing subcommand (see --help)".to_owned()));
    };
    match subcommand.as_str() {
        "sbom" => sbom::run(&parse_sbom_args(rest)?).map_err(Failure::Fatal),
        "verify-sbom" => sbom::run_verify(&parse_verify_sbom_args(rest)?).map_err(Failure::Fatal),
        "third-party-licenses" => {
            licenses::run(&parse_licenses_args(rest)?).map_err(Failure::Fatal)
        }
        "package" => package::run(&parse_package_args(rest)?).map_err(Failure::Fatal),
        "workspace-version"
        | "release-manifest"
        | "release-id"
        | "verify-draft-assets"
        | "parse-sync-state"
        | "docs-check" => ci::run(subcommand, rest).map_err(Failure::from_ci),
        "--help" | "-h" | "help" => {
            print!("{USAGE}");
            Ok(())
        }
        other => Err(Failure::Usage(format!("unknown subcommand `{other}`"))),
    }
}

/// How a failed invocation reports itself.
enum Failure {
    /// Help was requested at a position where an option token is valid.
    Help,
    /// Command-line misuse: prints the failure and usage guidance.
    Usage(String),
    /// Fail-closed generation error: prints the failure only.
    Fatal(String),
    /// Retryable draft-asset verification state: the release workflow
    /// re-reads the draft release before the assets are consistent.
    Retryable(String),
}

impl Failure {
    /// Wraps a CI helper failure.
    fn from_ci(error: CiError) -> Failure {
        match error {
            CiError::Help => Failure::Help,
            CiError::Usage(message) => Failure::Usage(message),
            CiError::Fatal(message) => Failure::Fatal(message),
            CiError::Retryable(message) => Failure::Retryable(message),
        }
    }

    /// Human-readable failure text.
    #[cfg(test)]
    fn message(&self) -> &str {
        match self {
            Failure::Help => "help requested",
            Failure::Usage(text) | Failure::Fatal(text) | Failure::Retryable(text) => text,
        }
    }

    /// Prints the failure and returns the process exit status.
    fn report(&self) -> ExitCode {
        let (status, output) = self.report_output();
        eprint!("{output}");
        status
    }

    /// Renders terminal-safe failure output and its process exit status.
    fn report_output(&self) -> (ExitCode, String) {
        match self {
            Failure::Help => (ExitCode::SUCCESS, USAGE.to_owned()),
            Failure::Usage(message) => (
                ExitCode::from(USAGE_EXIT),
                format!(
                    "hermes-xtask: {}\n\n{USAGE}",
                    sanitize_terminal_text(message)
                ),
            ),
            Failure::Fatal(message) => (
                ExitCode::from(FATAL_EXIT),
                format!("hermes-xtask: {}\n", sanitize_terminal_text(message)),
            ),
            Failure::Retryable(message) => (
                ExitCode::from(RETRY_EXIT),
                format!("hermes-xtask: {}\n", sanitize_terminal_text(message)),
            ),
        }
    }
}

/// Escapes control characters before untrusted text reaches a terminal.
fn sanitize_terminal_text(text: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";

    let mut sanitized = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '\n' => sanitized.push_str("\\n"),
            '\r' => sanitized.push_str("\\r"),
            '\t' => sanitized.push_str("\\t"),
            control if control <= '\u{1f}' || control == '\u{7f}' => {
                let value = control as usize;
                sanitized.push_str("\\x");
                sanitized.push(char::from(HEX[value >> 4]));
                sanitized.push(char::from(HEX[value & 0x0f]));
            }
            control if ('\u{80}'..='\u{9f}').contains(&control) => {
                let value = control as usize;
                sanitized.push_str("\\u{00");
                sanitized.push(char::from(HEX[(value >> 4) & 0x0f]));
                sanitized.push(char::from(HEX[value & 0x0f]));
                sanitized.push('}');
            }
            safe => sanitized.push(safe),
        }
    }
    sanitized
}

/// Consumes one value for a flag that may be supplied only once.
fn take_unique_value(
    seen: &mut HashSet<String>,
    canonical_flag: &str,
    flag: &str,
    inline_value: Option<&str>,
    tokens: &[String],
    index: &mut usize,
) -> Result<String, Failure> {
    if !seen.insert(canonical_flag.to_owned()) {
        return Err(Failure::Usage(format!(
            "option `{canonical_flag}` may only be specified once"
        )));
    }
    take_value(flag, inline_value, tokens, index)
}

/// Parses the `sbom` subcommand options, mirroring the reference
/// generator's flags and defaults.
fn parse_sbom_args(tokens: &[String]) -> Result<SbomCommand, Failure> {
    let mut target: Option<String> = None;
    let mut metadata: Option<PathBuf> = None;
    let mut lockfile = PathBuf::from("Cargo.lock");
    let mut manifest = PathBuf::from("Cargo.toml");
    let mut toolchain = PathBuf::from("rust-toolchain.toml");
    let mut output = String::from("-");
    let mut seen = HashSet::new();

    let mut index = 0;
    while index < tokens.len() {
        let token = tokens[index].as_str();
        index += 1;
        let (flag, inline_value) = match token.split_once('=') {
            Some((flag, value)) => (flag, Some(value)),
            None => (token, None),
        };
        if matches!(flag, "--help" | "-h") && inline_value.is_none() {
            return Err(Failure::Help);
        }
        match flag {
            "--target" => {
                target = Some(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--metadata" => {
                metadata = Some(PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?));
            }
            "--lockfile" => {
                lockfile = PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--manifest" => {
                manifest = PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--toolchain-file" | "--toolchain" => {
                toolchain = PathBuf::from(take_unique_value(
                    &mut seen,
                    "--toolchain-file",
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--output" => {
                output =
                    take_unique_value(&mut seen, flag, flag, inline_value, tokens, &mut index)?;
            }
            _ => return Err(Failure::Usage(format!("unrecognized argument `{token}`"))),
        }
    }
    let Some(target) = target else {
        return Err(Failure::Usage(
            "missing required option `--target`".to_owned(),
        ));
    };
    let Some(metadata) = metadata else {
        return Err(Failure::Usage(
            "missing required option `--metadata`".to_owned(),
        ));
    };
    Ok(SbomCommand {
        target,
        metadata,
        lockfile,
        manifest,
        toolchain,
        output,
    })
}

/// Parses the `third-party-licenses` subcommand options, mirroring the
/// `sbom` subcommand's flags and defaults.
fn parse_licenses_args(tokens: &[String]) -> Result<LicensesCommand, Failure> {
    let mut target: Option<String> = None;
    let mut metadata: Option<PathBuf> = None;
    let mut output = String::from("-");
    let mut seen = HashSet::new();

    let mut index = 0;
    while index < tokens.len() {
        let token = tokens[index].as_str();
        index += 1;
        let (flag, inline_value) = match token.split_once('=') {
            Some((flag, value)) => (flag, Some(value)),
            None => (token, None),
        };
        if matches!(flag, "--help" | "-h") && inline_value.is_none() {
            return Err(Failure::Help);
        }
        match flag {
            "--target" => {
                target = Some(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--metadata" => {
                metadata = Some(PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?));
            }
            "--output" => {
                output =
                    take_unique_value(&mut seen, flag, flag, inline_value, tokens, &mut index)?;
            }
            _ => return Err(Failure::Usage(format!("unrecognized argument `{token}`"))),
        }
    }
    let Some(target) = target else {
        return Err(Failure::Usage(
            "missing required option `--target`".to_owned(),
        ));
    };
    let Some(metadata) = metadata else {
        return Err(Failure::Usage(
            "missing required option `--metadata`".to_owned(),
        ));
    };
    Ok(LicensesCommand {
        target,
        metadata,
        output,
    })
}

/// Parses the `verify-sbom` subcommand arguments: one SBOM path or
/// `--self-test`.
fn parse_verify_sbom_args(tokens: &[String]) -> Result<VerifySbomCommand, Failure> {
    let mut path: Option<PathBuf> = None;
    let mut self_test = false;
    for token in tokens {
        let token = token.as_str();
        if matches!(token, "--help" | "-h") {
            return Err(Failure::Help);
        }
        if token == "--self-test" && path.is_none() {
            if self_test {
                return Err(Failure::Usage(
                    "option `--self-test` may only be specified once".to_owned(),
                ));
            }
            self_test = true;
            continue;
        }
        if token.starts_with('-') || self_test || path.is_some() {
            return Err(Failure::Usage(format!("unrecognized argument `{token}`")));
        }
        path = Some(PathBuf::from(token));
    }
    if self_test {
        return Ok(VerifySbomCommand::SelfTest);
    }
    match path {
        Some(path) => Ok(VerifySbomCommand::Check(path)),
        None => Err(Failure::Usage(
            "missing required SBOM path (see --help)".to_owned(),
        )),
    }
}

/// Parses the `package` subcommand options, mirroring the reference
/// packager's flags and defaults.
#[allow(clippy::too_many_lines)]
fn parse_package_args(tokens: &[String]) -> Result<PackageCommand, Failure> {
    let mut binary: Option<PathBuf> = None;
    let mut sbom: Option<PathBuf> = None;
    let mut licenses: Option<PathBuf> = None;
    let mut target: Option<String> = None;
    let mut version: Option<String> = None;
    let mut dist = PathBuf::from("dist");
    let mut license = PathBuf::from("LICENSE");
    let mut notice = PathBuf::from("NOTICE");
    let mut readme = PathBuf::from("README.md");
    let mut upstream_attribution = PathBuf::from("UPSTREAM_ATTRIBUTION.md");
    let mut skills_root = PathBuf::from("skills");
    let mut optional_skills_root = PathBuf::from("optional-skills");
    let mut locales_root = PathBuf::from("locales");
    let mut web_dist_root = PathBuf::from("web/dist");
    let mut seen = HashSet::new();

    let mut index = 0;
    while index < tokens.len() {
        let token = tokens[index].as_str();
        index += 1;
        let (flag, inline_value) = match token.split_once('=') {
            Some((flag, value)) => (flag, Some(value)),
            None => (token, None),
        };
        if matches!(flag, "--help" | "-h") && inline_value.is_none() {
            return Err(Failure::Help);
        }
        match flag {
            "--binary" => {
                binary = Some(PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?));
            }
            "--sbom" => {
                sbom = Some(PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?));
            }
            "--licenses" => {
                licenses = Some(PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?));
            }
            "--target" => {
                target = Some(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--version" => {
                version = Some(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--dist" => {
                dist = PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--license" => {
                license = PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--notice" => {
                notice = PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--readme" => {
                readme = PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--upstream-attribution" => {
                upstream_attribution = PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--skills-root" => {
                skills_root = PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--optional-skills-root" => {
                optional_skills_root = PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--locales-root" => {
                locales_root = PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            "--web-dist-root" => {
                web_dist_root = PathBuf::from(take_unique_value(
                    &mut seen,
                    flag,
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?);
            }
            _ => return Err(Failure::Usage(format!("unrecognized argument `{token}`"))),
        }
    }
    let Some(binary) = binary else {
        return Err(Failure::Usage(
            "missing required option `--binary`".to_owned(),
        ));
    };
    let Some(sbom) = sbom else {
        return Err(Failure::Usage(
            "missing required option `--sbom`".to_owned(),
        ));
    };
    let Some(licenses) = licenses else {
        return Err(Failure::Usage(
            "missing required option `--licenses`".to_owned(),
        ));
    };
    let Some(target) = target else {
        return Err(Failure::Usage(
            "missing required option `--target`".to_owned(),
        ));
    };
    let Some(version) = version else {
        return Err(Failure::Usage(
            "missing required option `--version`".to_owned(),
        ));
    };
    Ok(PackageCommand {
        binary,
        sbom,
        licenses,
        target,
        version,
        dist,
        license,
        notice,
        readme,
        upstream_attribution,
        skills_root,
        optional_skills_root,
        locales_root,
        web_dist_root,
    })
}

/// Consumes a flag value: either the `--flag=value` inline form or the
/// next token, which must not itself look like an option.
fn take_value(
    flag: &str,
    inline_value: Option<&str>,
    tokens: &[String],
    index: &mut usize,
) -> Result<String, Failure> {
    if let Some(value) = inline_value {
        return Ok(value.to_owned());
    }
    let Some(value) = tokens.get(*index) else {
        return Err(Failure::Usage(format!("option `{flag}` requires a value")));
    };
    if value.starts_with('-') && value.as_str() != "-" {
        return Err(Failure::Usage(format!("option `{flag}` requires a value")));
    }
    *index += 1;
    Ok(value.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(list: &[&str]) -> Vec<String> {
        list.iter().map(|token| (*token).to_owned()).collect()
    }

    fn parsed(list: &[&str]) -> SbomCommand {
        match parse_sbom_args(&tokens(list)) {
            Ok(command) => command,
            Err(failure) => panic!("parse failed: {}", failure.message()),
        }
    }

    fn usage_error(list: &[&str]) -> String {
        match parse_sbom_args(&tokens(list)) {
            Err(Failure::Usage(message)) => message,
            Ok(_) | Err(Failure::Help | Failure::Fatal(_) | Failure::Retryable(_)) => {
                panic!("expected a usage error")
            }
        }
    }

    fn parsed_package(list: &[&str]) -> PackageCommand {
        let Ok(command) = parse_package_args(&tokens(list)) else {
            panic!("expected package arguments to parse");
        };
        command
    }

    fn package_usage_error(list: &[&str]) -> String {
        match parse_package_args(&tokens(list)) {
            Err(Failure::Usage(message)) => message,
            Ok(_) | Err(Failure::Help | Failure::Fatal(_) | Failure::Retryable(_)) => {
                panic!("expected a usage error")
            }
        }
    }

    fn parsed_licenses(list: &[&str]) -> LicensesCommand {
        match parse_licenses_args(&tokens(list)) {
            Ok(command) => command,
            Err(failure) => panic!("parse failed: {}", failure.message()),
        }
    }

    fn licenses_usage_error(list: &[&str]) -> String {
        match parse_licenses_args(&tokens(list)) {
            Err(Failure::Usage(message)) => message,
            Ok(_) | Err(Failure::Help | Failure::Fatal(_) | Failure::Retryable(_)) => {
                panic!("expected a usage error")
            }
        }
    }

    fn run_usage_error(list: &[&str]) -> String {
        match run(&tokens(list)) {
            Err(Failure::Usage(message)) => message,
            Ok(()) | Err(Failure::Help | Failure::Fatal(_) | Failure::Retryable(_)) => {
                panic!("expected a usage error")
            }
        }
    }

    #[test]
    fn parses_all_flags_and_inline_values() {
        let command = parsed(&[
            "--target",
            "x86_64-unknown-linux-gnu",
            "--metadata",
            "metadata.json",
            "--lockfile=lock.toml",
            "--manifest",
            "Cargo.toml",
            "--toolchain-file",
            "rust-toolchain.toml",
            "--output",
            "sbom.json",
        ]);
        assert_eq!(command.target, "x86_64-unknown-linux-gnu");
        assert_eq!(command.metadata, PathBuf::from("metadata.json"));
        assert_eq!(command.lockfile, PathBuf::from("lock.toml"));
        assert_eq!(command.manifest, PathBuf::from("Cargo.toml"));
        assert_eq!(command.toolchain, PathBuf::from("rust-toolchain.toml"));
        assert_eq!(command.output, "sbom.json");
    }

    #[test]
    fn fills_defaults_for_optional_flags() {
        let command = parsed(&[
            "--target",
            "x86_64-unknown-linux-gnu",
            "--metadata",
            "metadata.json",
        ]);
        assert_eq!(command.lockfile, PathBuf::from("Cargo.lock"));
        assert_eq!(command.manifest, PathBuf::from("Cargo.toml"));
        assert_eq!(command.toolchain, PathBuf::from("rust-toolchain.toml"));
        assert_eq!(command.output, "-");
    }

    #[test]
    fn accepts_the_toolchain_alias() {
        let command = parsed(&[
            "--target",
            "x86_64-unknown-linux-gnu",
            "--metadata",
            "metadata.json",
            "--toolchain",
            "pinned.toml",
        ]);
        assert_eq!(command.toolchain, PathBuf::from("pinned.toml"));
    }

    #[test]
    fn accepts_a_lone_dash_as_a_value() {
        let command = parsed(&[
            "--target",
            "x86_64-unknown-linux-gnu",
            "--metadata",
            "metadata.json",
            "--output",
            "-",
        ]);
        assert_eq!(command.output, "-");
    }

    #[test]
    fn rejects_missing_required_options() {
        assert_eq!(
            usage_error(&["--metadata", "metadata.json"]),
            "missing required option `--target`"
        );
        assert_eq!(
            usage_error(&["--target", "x86_64-unknown-linux-gnu"]),
            "missing required option `--metadata`"
        );
    }

    #[test]
    fn rejects_unknown_arguments() {
        assert_eq!(
            usage_error(&[
                "--target",
                "x86_64-unknown-linux-gnu",
                "--metadata",
                "metadata.json",
                "--verbose"
            ]),
            "unrecognized argument `--verbose`"
        );
        assert_eq!(
            usage_error(&[
                "--target",
                "x86_64-unknown-linux-gnu",
                "--metadata",
                "metadata.json",
                "extra"
            ]),
            "unrecognized argument `extra`"
        );
    }

    #[test]
    fn rejects_missing_and_option_like_values() {
        assert_eq!(
            usage_error(&[
                "--target",
                "x86_64-unknown-linux-gnu",
                "--metadata",
                "metadata.json",
                "--output"
            ]),
            "option `--output` requires a value"
        );
        assert_eq!(
            usage_error(&[
                "--target",
                "x86_64-unknown-linux-gnu",
                "--metadata",
                "metadata.json",
                "--output",
                "--verbose"
            ]),
            "option `--output` requires a value"
        );
    }

    #[test]
    fn rejects_duplicate_flags_across_subcommand_parsers() {
        assert_eq!(
            usage_error(&["--target", "first", "--target", "second"]),
            "option `--target` may only be specified once"
        );
        assert_eq!(
            usage_error(&[
                "--target",
                "target",
                "--metadata",
                "metadata.json",
                "--output=-",
                "--output",
                "sbom.json"
            ]),
            "option `--output` may only be specified once"
        );
        assert_eq!(
            usage_error(&[
                "--target",
                "target",
                "--metadata",
                "metadata.json",
                "--toolchain",
                "one.toml",
                "--toolchain-file",
                "two.toml"
            ]),
            "option `--toolchain-file` may only be specified once"
        );
        assert_eq!(
            licenses_usage_error(&["--metadata", "one.json", "--metadata=two.json"]),
            "option `--metadata` may only be specified once"
        );
        assert_eq!(
            package_usage_error(&["--version", "1.0.0", "--version=2.0.0"]),
            "option `--version` may only be specified once"
        );
        match parse_verify_sbom_args(&tokens(&["--self-test", "--self-test"])) {
            Err(Failure::Usage(message)) => {
                assert_eq!(message, "option `--self-test` may only be specified once");
            }
            Ok(_) | Err(Failure::Help | Failure::Fatal(_) | Failure::Retryable(_)) => {
                panic!("expected a duplicate option error");
            }
        }

        let cases = [
            (
                &["workspace-version", "--field", "one", "--field=two"][..],
                "--field",
            ),
            (
                &["release-manifest", "--tag", "one", "--tag=two"][..],
                "--tag",
            ),
            (
                &["release-id", "--input", "one", "--input=two"][..],
                "--input",
            ),
            (
                &["verify-draft-assets", "--release-id", "1", "--release-id=2"][..],
                "--release-id",
            ),
            (
                &["parse-sync-state", "--file", "one", "--file=two"][..],
                "--file",
            ),
            (&["docs-check", "--site", "one", "--site=two"][..], "--site"),
        ];
        for (arguments, flag) in cases {
            assert_eq!(
                run_usage_error(arguments),
                format!("option `{flag}` may only be specified once")
            );
        }
    }

    #[test]
    fn treats_help_as_an_option_only_outside_flag_values() {
        assert_eq!(
            usage_error(&[
                "--target",
                "target",
                "--metadata",
                "metadata.json",
                "--output",
                "-h"
            ]),
            "option `--output` requires a value"
        );
        assert_eq!(
            run_usage_error(&["release-id", "--tag", "--help"]),
            "option `--tag` requires a value"
        );
        assert_eq!(
            parsed(&[
                "--target",
                "target",
                "--metadata",
                "metadata.json",
                "--output=-h"
            ])
            .output,
            "-h"
        );
        assert!(matches!(
            parse_sbom_args(&tokens(&["--help"])),
            Err(Failure::Help)
        ));
        assert!(matches!(
            parse_package_args(&tokens(&["-h"])),
            Err(Failure::Help)
        ));
        assert!(matches!(
            run(&tokens(&["release-id", "--help"])),
            Err(Failure::Help)
        ));
    }

    #[test]
    fn sanitizes_control_sequences_in_reported_cli_errors() {
        let raw = "--bad\u{1b}[31m\r\n\u{009b}\u{0007}";
        let failure = match parse_sbom_args(&tokens(&[raw])) {
            Err(failure @ Failure::Usage(_)) => failure,
            Ok(_) | Err(Failure::Help | Failure::Fatal(_) | Failure::Retryable(_)) => {
                panic!("expected an unknown option error");
            }
        };
        let (_, output) = failure.report_output();
        assert_eq!(
            output,
            format!(
                "hermes-xtask: unrecognized argument \
                 `--bad\\x1b[31m\\r\\n\\u{{009b}}\\x07`\n\n{USAGE}"
            )
        );
    }

    #[test]
    fn dispatches_subcommands() {
        assert!(run(&tokens(&["sbom", "--target"])).is_err());
        assert!(run(&tokens(&["verify-sbom"])).is_err());
        assert!(run(&tokens(&["third-party-licenses", "--target"])).is_err());
        assert!(run(&tokens(&["package", "--target"])).is_err());
        assert!(run(&tokens(&["unknown"])).is_err());
        assert!(run(&tokens(&[])).is_err());
    }

    #[test]
    fn parses_verify_sbom_path_and_self_test() {
        match parse_verify_sbom_args(&tokens(&["sbom.cdx.json"])) {
            Ok(VerifySbomCommand::Check(path)) => {
                assert_eq!(path, PathBuf::from("sbom.cdx.json"));
            }
            Ok(VerifySbomCommand::SelfTest) | Err(_) => {
                panic!("expected an SBOM path invocation");
            }
        }
        match parse_verify_sbom_args(&tokens(&["--self-test"])) {
            Ok(VerifySbomCommand::SelfTest) => {}
            Ok(VerifySbomCommand::Check(_)) | Err(_) => {
                panic!("expected the self-test invocation");
            }
        }
    }

    #[test]
    fn rejects_verify_sbom_misuse() {
        let cases: [&[&str]; 3] = [&[], &["--verbose"], &["one.json", "two.json"]];
        for bad in cases {
            match parse_verify_sbom_args(&tokens(bad)) {
                Err(Failure::Usage(_)) => {}
                Ok(_) | Err(Failure::Help | Failure::Fatal(_) | Failure::Retryable(_)) => {
                    panic!("expected a usage error for {bad:?}");
                }
            }
        }
    }

    #[test]
    fn parses_licenses_flags_and_inline_values() {
        let command = parsed_licenses(&[
            "--target",
            "x86_64-unknown-linux-gnu",
            "--metadata=metadata.json",
            "--output",
            "THIRD_PARTY_LICENSES.txt",
        ]);
        assert_eq!(command.target, "x86_64-unknown-linux-gnu");
        assert_eq!(command.metadata, PathBuf::from("metadata.json"));
        assert_eq!(command.output, "THIRD_PARTY_LICENSES.txt");
    }

    #[test]
    fn fills_licenses_defaults() {
        let command = parsed_licenses(&[
            "--target",
            "x86_64-unknown-linux-gnu",
            "--metadata",
            "metadata.json",
        ]);
        assert_eq!(command.output, "-");
    }

    #[test]
    fn rejects_licenses_missing_required_options() {
        assert_eq!(
            licenses_usage_error(&["--metadata", "metadata.json"]),
            "missing required option `--target`"
        );
        assert_eq!(
            licenses_usage_error(&["--target", "x86_64-unknown-linux-gnu"]),
            "missing required option `--metadata`"
        );
    }

    #[test]
    fn rejects_licenses_unknown_and_option_like_arguments() {
        assert_eq!(
            licenses_usage_error(&[
                "--target",
                "x86_64-unknown-linux-gnu",
                "--metadata",
                "metadata.json",
                "--verbose"
            ]),
            "unrecognized argument `--verbose`"
        );
        assert_eq!(
            licenses_usage_error(&[
                "--target",
                "x86_64-unknown-linux-gnu",
                "--metadata",
                "metadata.json",
                "--output"
            ]),
            "option `--output` requires a value"
        );
    }

    #[test]
    fn parses_package_flags_and_inline_values() {
        let command = parsed_package(&[
            "--binary",
            "target/release/hermes",
            "--sbom=sbom.cdx.json",
            "--licenses",
            "THIRD_PARTY_LICENSES.txt",
            "--target",
            "x86_64-unknown-linux-gnu",
            "--version",
            "0.1.0",
            "--dist",
            "release",
            "--license",
            "COPYING",
            "--notice",
            "NOTICE.txt",
            "--readme",
            "INTRO.md",
            "--upstream-attribution",
            "ATTRIBUTION.md",
            "--skills-root",
            "packaged-skills",
            "--optional-skills-root",
            "packaged-optional-skills",
            "--locales-root",
            "packaged-locales",
            "--web-dist-root",
            "packaged-web-dist",
        ]);
        assert_eq!(command.binary, PathBuf::from("target/release/hermes"));
        assert_eq!(command.sbom, PathBuf::from("sbom.cdx.json"));
        assert_eq!(command.licenses, PathBuf::from("THIRD_PARTY_LICENSES.txt"));
        assert_eq!(command.target, "x86_64-unknown-linux-gnu");
        assert_eq!(command.version, "0.1.0");
        assert_eq!(command.dist, PathBuf::from("release"));
        assert_eq!(command.license, PathBuf::from("COPYING"));
        assert_eq!(command.notice, PathBuf::from("NOTICE.txt"));
        assert_eq!(command.readme, PathBuf::from("INTRO.md"));
        assert_eq!(
            command.upstream_attribution,
            PathBuf::from("ATTRIBUTION.md")
        );
        assert_eq!(command.skills_root, PathBuf::from("packaged-skills"));
        assert_eq!(
            command.optional_skills_root,
            PathBuf::from("packaged-optional-skills")
        );
        assert_eq!(command.locales_root, PathBuf::from("packaged-locales"));
        assert_eq!(command.web_dist_root, PathBuf::from("packaged-web-dist"));
    }

    #[test]
    fn fills_package_defaults() {
        let command = parsed_package(&[
            "--binary",
            "hermes",
            "--sbom",
            "sbom.cdx.json",
            "--licenses",
            "THIRD_PARTY_LICENSES.txt",
            "--target",
            "x86_64-unknown-linux-gnu",
            "--version",
            "0.1.0",
        ]);
        assert_eq!(command.dist, PathBuf::from("dist"));
        assert_eq!(command.license, PathBuf::from("LICENSE"));
        assert_eq!(command.notice, PathBuf::from("NOTICE"));
        assert_eq!(command.readme, PathBuf::from("README.md"));
        assert_eq!(
            command.upstream_attribution,
            PathBuf::from("UPSTREAM_ATTRIBUTION.md")
        );
        assert_eq!(command.skills_root, PathBuf::from("skills"));
        assert_eq!(
            command.optional_skills_root,
            PathBuf::from("optional-skills")
        );
        assert_eq!(command.locales_root, PathBuf::from("locales"));
        assert_eq!(command.web_dist_root, PathBuf::from("web/dist"));
    }

    #[test]
    fn rejects_package_missing_required_options() {
        assert_eq!(
            package_usage_error(&[
                "--sbom",
                "s",
                "--licenses",
                "l",
                "--target",
                "t",
                "--version",
                "v"
            ]),
            "missing required option `--binary`"
        );
        assert_eq!(
            package_usage_error(&[
                "--binary",
                "b",
                "--licenses",
                "l",
                "--target",
                "t",
                "--version",
                "v"
            ]),
            "missing required option `--sbom`"
        );
        assert_eq!(
            package_usage_error(&[
                "--binary",
                "b",
                "--sbom",
                "s",
                "--target",
                "t",
                "--version",
                "v"
            ]),
            "missing required option `--licenses`"
        );
        assert_eq!(
            package_usage_error(&[
                "--binary",
                "b",
                "--sbom",
                "s",
                "--licenses",
                "l",
                "--version",
                "v"
            ]),
            "missing required option `--target`"
        );
        assert_eq!(
            package_usage_error(&[
                "--binary",
                "b",
                "--sbom",
                "s",
                "--licenses",
                "l",
                "--target",
                "t"
            ]),
            "missing required option `--version`"
        );
    }

    #[test]
    fn rejects_package_unknown_arguments() {
        assert_eq!(
            package_usage_error(&[
                "--binary",
                "b",
                "--sbom",
                "s",
                "--target",
                "t",
                "--version",
                "v",
                "--force"
            ]),
            "unrecognized argument `--force`"
        );
        assert_eq!(
            package_usage_error(&[
                "--binary",
                "b",
                "--sbom",
                "s",
                "--target",
                "t",
                "--version",
                "v",
                "extra"
            ]),
            "unrecognized argument `extra`"
        );
    }

    #[test]
    fn rejects_package_missing_and_option_like_values() {
        assert_eq!(
            package_usage_error(&["--binary", "b", "--sbom", "s", "--target", "t", "--version"]),
            "option `--version` requires a value"
        );
        assert_eq!(
            package_usage_error(&[
                "--binary",
                "b",
                "--sbom",
                "s",
                "--target",
                "t",
                "--version",
                "--force"
            ]),
            "option `--version` requires a value"
        );
    }
}
