#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

//! Command-line entry point for the `hermes-xtask` release helper.
//!
//! The helper lives in its own workspace so the audited release
//! workspace keeps its member set, lockfile, and vet store untouched.
//! The `sbom` subcommand re-implements the reference generator
//! byte-for-byte; see the `sbom` module for the guarantees. The
//! `package` subcommand re-implements the reference packager with
//! byte-deterministic archives; see the `package` module for the
//! guarantees.

use std::path::PathBuf;
use std::process::ExitCode;

mod package;
mod sbom;

use crate::package::PackageCommand;
use crate::sbom::SbomCommand;

/// Exit status for command-line misuse, matching the reference parser.
const USAGE_EXIT: u8 = 2;
/// Exit status for a fail-closed generation error.
const FATAL_EXIT: u8 = 1;

/// Help text printed for `--help` and, with a trailing error line, for
/// usage failures.
const USAGE: &str = "\
hermes-xtask — release helper for the hermes workspace

Usage: hermes-xtask <SUBCOMMAND> [OPTIONS]

Subcommands:
  sbom      Generate the deterministic CycloneDX 1.5 SBOM for the hermes
            release binary from the pinned release inputs.
  package   Package the hermes release archive, staged SBOM, and
            checksums for one target.

Options (sbom):
  --target <TRIPLE>         Rust target triple (required)
  --metadata <PATH>         cargo metadata output filtered for the target (required)
  --lockfile <PATH>         workspace lockfile [default: Cargo.lock]
  --manifest <PATH>         workspace manifest [default: Cargo.toml]
  --toolchain-file <PATH>   pinned toolchain file [default: rust-toolchain.toml]
  --toolchain <PATH>        alias for --toolchain-file
  --output <PATH>           output path, or - for standard output [default: -]
  --help                    print this help

Options (package):
  --binary <PATH>           release binary built for the target (required)
  --sbom <PATH>             generated sbom.cdx.json (required)
  --target <TRIPLE>         Rust target triple (required)
  --version <VERSION>       workspace release version (required)
  --dist <PATH>             output directory [default: dist]
  --license <PATH>          license file [default: LICENSE]
  --readme <PATH>           readme file [default: README.md]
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
        return Err(Failure::Usage(
            "missing subcommand (expected `sbom` or `package`)".to_owned(),
        ));
    };
    match subcommand.as_str() {
        "sbom" => sbom::run(&parse_sbom_args(rest)?).map_err(Failure::Fatal),
        "package" => package::run(&parse_package_args(rest)?).map_err(Failure::Fatal),
        "--help" | "-h" | "help" => {
            print!("{USAGE}");
            Ok(())
        }
        other => Err(Failure::Usage(format!("unknown subcommand `{other}`"))),
    }
}

/// How a failed invocation reports itself.
enum Failure {
    /// Command-line misuse: prints the failure and usage guidance.
    Usage(String),
    /// Fail-closed generation error: prints the failure only.
    Fatal(String),
}

impl Failure {
    /// Human-readable failure text.
    fn message(&self) -> &str {
        match self {
            Failure::Usage(text) | Failure::Fatal(text) => text,
        }
    }

    /// Prints the failure and returns the process exit status.
    fn report(&self) -> ExitCode {
        let (status, with_usage) = match self {
            Failure::Usage(_) => (USAGE_EXIT, true),
            Failure::Fatal(_) => (FATAL_EXIT, false),
        };
        eprintln!("hermes-xtask: {}", self.message());
        if with_usage {
            eprintln!();
            eprint!("{USAGE}");
        }
        ExitCode::from(status)
    }
}

/// Parses the `sbom` subcommand options, mirroring the reference
/// generator's flags and defaults.
fn parse_sbom_args(tokens: &[String]) -> Result<SbomCommand, Failure> {
    // The reference parser exits successfully wherever --help appears.
    if tokens
        .iter()
        .any(|token| token == "--help" || token == "-h")
    {
        print!("{USAGE}");
        std::process::exit(0);
    }
    let mut target: Option<String> = None;
    let mut metadata: Option<PathBuf> = None;
    let mut lockfile = PathBuf::from("Cargo.lock");
    let mut manifest = PathBuf::from("Cargo.toml");
    let mut toolchain = PathBuf::from("rust-toolchain.toml");
    let mut output = String::from("-");

    let mut index = 0;
    while index < tokens.len() {
        let token = tokens[index].as_str();
        index += 1;
        let (flag, inline_value) = match token.split_once('=') {
            Some((flag, value)) => (flag, Some(value)),
            None => (token, None),
        };
        match flag {
            "--target" => target = Some(take_value(flag, inline_value, tokens, &mut index)?),
            "--metadata" => {
                metadata = Some(PathBuf::from(take_value(
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?));
            }
            "--lockfile" => {
                lockfile = PathBuf::from(take_value(flag, inline_value, tokens, &mut index)?);
            }
            "--manifest" => {
                manifest = PathBuf::from(take_value(flag, inline_value, tokens, &mut index)?);
            }
            "--toolchain-file" | "--toolchain" => {
                toolchain = PathBuf::from(take_value(flag, inline_value, tokens, &mut index)?);
            }
            "--output" => output = take_value(flag, inline_value, tokens, &mut index)?,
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

/// Parses the `package` subcommand options, mirroring the reference
/// packager's flags and defaults.
fn parse_package_args(tokens: &[String]) -> Result<PackageCommand, Failure> {
    // The reference parser exits successfully wherever --help appears.
    if tokens
        .iter()
        .any(|token| token == "--help" || token == "-h")
    {
        print!("{USAGE}");
        std::process::exit(0);
    }
    let mut binary: Option<PathBuf> = None;
    let mut sbom: Option<PathBuf> = None;
    let mut target: Option<String> = None;
    let mut version: Option<String> = None;
    let mut dist = PathBuf::from("dist");
    let mut license = PathBuf::from("LICENSE");
    let mut readme = PathBuf::from("README.md");

    let mut index = 0;
    while index < tokens.len() {
        let token = tokens[index].as_str();
        index += 1;
        let (flag, inline_value) = match token.split_once('=') {
            Some((flag, value)) => (flag, Some(value)),
            None => (token, None),
        };
        match flag {
            "--binary" => {
                binary = Some(PathBuf::from(take_value(
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?));
            }
            "--sbom" => {
                sbom = Some(PathBuf::from(take_value(
                    flag,
                    inline_value,
                    tokens,
                    &mut index,
                )?));
            }
            "--target" => target = Some(take_value(flag, inline_value, tokens, &mut index)?),
            "--version" => version = Some(take_value(flag, inline_value, tokens, &mut index)?),
            "--dist" => {
                dist = PathBuf::from(take_value(flag, inline_value, tokens, &mut index)?);
            }
            "--license" => {
                license = PathBuf::from(take_value(flag, inline_value, tokens, &mut index)?);
            }
            "--readme" => {
                readme = PathBuf::from(take_value(flag, inline_value, tokens, &mut index)?);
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
        target,
        version,
        dist,
        license,
        readme,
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
            Ok(_) | Err(Failure::Fatal(_)) => panic!("expected a usage error"),
        }
    }

    fn parsed_package(list: &[&str]) -> PackageCommand {
        match parse_package_args(&tokens(list)) {
            Ok(command) => command,
            Err(failure) => panic!("parse failed: {}", failure.message()),
        }
    }

    fn package_usage_error(list: &[&str]) -> String {
        match parse_package_args(&tokens(list)) {
            Err(Failure::Usage(message)) => message,
            Ok(_) | Err(Failure::Fatal(_)) => panic!("expected a usage error"),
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
    fn dispatches_subcommands() {
        assert!(run(&tokens(&["sbom", "--target"])).is_err());
        assert!(run(&tokens(&["package", "--target"])).is_err());
        assert!(run(&tokens(&["unknown"])).is_err());
        assert!(run(&tokens(&[])).is_err());
    }

    #[test]
    fn parses_package_flags_and_inline_values() {
        let command = parsed_package(&[
            "--binary",
            "target/release/hermes",
            "--sbom=sbom.cdx.json",
            "--target",
            "x86_64-unknown-linux-gnu",
            "--version",
            "0.1.0",
            "--dist",
            "release",
            "--license",
            "COPYING",
            "--readme",
            "INTRO.md",
        ]);
        assert_eq!(command.binary, PathBuf::from("target/release/hermes"));
        assert_eq!(command.sbom, PathBuf::from("sbom.cdx.json"));
        assert_eq!(command.target, "x86_64-unknown-linux-gnu");
        assert_eq!(command.version, "0.1.0");
        assert_eq!(command.dist, PathBuf::from("release"));
        assert_eq!(command.license, PathBuf::from("COPYING"));
        assert_eq!(command.readme, PathBuf::from("INTRO.md"));
    }

    #[test]
    fn fills_package_defaults() {
        let command = parsed_package(&[
            "--binary",
            "hermes",
            "--sbom",
            "sbom.cdx.json",
            "--target",
            "x86_64-unknown-linux-gnu",
            "--version",
            "0.1.0",
        ]);
        assert_eq!(command.dist, PathBuf::from("dist"));
        assert_eq!(command.license, PathBuf::from("LICENSE"));
        assert_eq!(command.readme, PathBuf::from("README.md"));
    }

    #[test]
    fn rejects_package_missing_required_options() {
        assert_eq!(
            package_usage_error(&["--sbom", "s", "--target", "t", "--version", "v"]),
            "missing required option `--binary`"
        );
        assert_eq!(
            package_usage_error(&["--binary", "b", "--target", "t", "--version", "v"]),
            "missing required option `--sbom`"
        );
        assert_eq!(
            package_usage_error(&["--binary", "b", "--sbom", "s", "--version", "v"]),
            "missing required option `--target`"
        );
        assert_eq!(
            package_usage_error(&["--binary", "b", "--sbom", "s", "--target", "t"]),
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
