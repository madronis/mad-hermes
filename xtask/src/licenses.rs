//! Deterministic third-party license inventory for the `hermes` release
//! binary.
//!
//! The generator reads the same pinned `cargo metadata --format-version 1
//! --locked` output the SBOM generator consumes and walks the identical
//! resolve-graph closure: every normal and build dependency of the root
//! binary package, minus the root package itself, whose own license
//! ships as the archive `LICENSE` member. Dev-only and target-irrelevant
//! packages therefore never reach the inventory, and the SBOM components
//! and the inventory always describe the same package set.
//!
//! Output is byte-deterministic for identical inputs: a fixed header,
//! entries sorted by `(name, version, package id)`, LF line endings, and
//! zero timestamps or environment capture. Every input fails closed,
//! exactly like the SBOM generator.

use std::fs;
use std::io::Write as _;
use std::path::PathBuf;

use crate::sbom::{
    find_root_binary_package, is_valid_target_triple, metadata_packages, parse_metadata, read_text,
    resolved_runtime_ids,
};

/// Fully parsed `hermes-xtask third-party-licenses` invocation.
pub(crate) struct LicensesCommand {
    /// Rust target triple the metadata was filtered for.
    pub(crate) target: String,
    /// Path of the `cargo metadata` output for the target.
    pub(crate) metadata: PathBuf,
    /// Output path, or `-` for standard output.
    pub(crate) output: String,
}

/// Generated inventory plus the fact needed for the completion summary.
struct Generated {
    /// Rendered inventory, trailing newline included.
    document: String,
    /// Number of package entries in the document.
    packages: usize,
}

/// One rendered inventory entry: the package identity plus the manifest
/// facts the inventory reports.
struct LicenseRow {
    /// Unique package id, kept as the deterministic sort tiebreak for
    /// duplicate `(name, version)` pairs.
    id: String,
    /// Package name.
    name: String,
    /// Package version.
    version: String,
    /// SPDX license expression the manifest declares.
    license: Option<String>,
    /// Repository URL the manifest declares.
    repository: Option<String>,
    /// Source URL the package was resolved from; `None` marks a
    /// workspace path package.
    source: Option<String>,
    /// Manifest authors in document order.
    authors: Vec<String>,
}

/// Fixed explanation appended to the inventory header. It states the
/// generation input, the covered package set, the sort order, and the
/// determinism guarantees, so the file explains itself wherever it is
/// shipped.
const EXPLANATION: &str = "Generated deterministically by hermes-xtask from the release-pinned
`cargo metadata --format-version 1 --locked` output filtered for the
target above. Entries list every package linked into the release binary
besides the binary's own root workspace package, which is the same
normal and build dependency closure the CycloneDX SBOM records, sorted
by (name, version). Each License field is the SPDX license expression
the package manifest declares; a manifest that declares none reports
\"none declared\". This file records no timestamps: identical inputs
produce byte-identical output with LF line endings.
";

/// Placeholder rendered for a manifest field the package does not
/// declare.
const NONE_DECLARED: &str = "none declared";
/// Placeholder rendered for a package whose manifest lists no authors.
const NONE_LISTED: &str = "none listed";
/// Source line rendered for a workspace path package, which `cargo
/// metadata` reports without a `source` field.
const WORKSPACE_PATH: &str = "workspace path";

/// Executes the `third-party-licenses` subcommand: validates the
/// invocation, reads the pinned metadata, generates the inventory, and
/// writes it to the configured output.
pub(crate) fn run(command: &LicensesCommand) -> Result<(), String> {
    if !is_valid_target_triple(&command.target) {
        return Err(format!("invalid target triple: '{}'", command.target));
    }
    if !command.metadata.is_file() {
        return Err(format!(
            "missing pinned input: {}",
            command.metadata.display()
        ));
    }
    let metadata = read_text(&command.metadata)?;
    let generated = generate(command, &metadata)?;
    if command.output == "-" {
        let stdout = std::io::stdout();
        let mut handle = stdout.lock();
        handle
            .write_all(generated.document.as_bytes())
            .map_err(|error| format!("cannot write standard output: {error}"))?;
        handle
            .flush()
            .map_err(|error| format!("cannot write standard output: {error}"))?;
    } else {
        fs::write(command.output.as_str(), generated.document.as_bytes())
            .map_err(|error| format!("cannot write {}: {error}", command.output))?;
        println!(
            "wrote {}: {} third-party packages, target {}",
            command.output, generated.packages, command.target
        );
    }
    Ok(())
}

/// Generates the rendered inventory from raw metadata text.
///
/// Parsing and validation mirror the SBOM generator: the metadata
/// document is parsed, its packages indexed, the root binary package
/// resolved, and the runtime closure walked before rendering.
fn generate(command: &LicensesCommand, metadata: &str) -> Result<Generated, String> {
    let document = parse_metadata(metadata, &command.metadata)?;
    let index = metadata_packages(&document, &command.metadata)?;
    let root_position = find_root_binary_package(&index, &command.metadata)?;
    let root_id = index.entries[root_position].id.clone();
    let included = resolved_runtime_ids(&document, &root_id, &command.metadata)?;

    let mut rows: Vec<LicenseRow> = Vec::new();
    for package_id in &included {
        let Some(entry) = index.entry(package_id) else {
            return Err(format!(
                "resolved node '{package_id}' has no package entry in {}",
                command.metadata.display()
            ));
        };
        rows.push(LicenseRow {
            id: entry.id.clone(),
            name: entry.name.clone(),
            version: entry.version.clone(),
            license: entry.license.clone(),
            repository: entry.repository.clone(),
            source: entry.source.clone(),
            authors: entry.authors.clone(),
        });
    }
    if rows.is_empty() {
        return Err(
            "no third-party packages found after excluding the root binary package".to_owned(),
        );
    }
    // The sort key carries the package id so duplicate `(name, version)`
    // pairs - the same crate resolved from different sources - keep a
    // total, deterministic order.
    rows.sort_by(|left, right| {
        (&left.name, &left.version, &left.id).cmp(&(&right.name, &right.version, &right.id))
    });

    let mut rendered = String::new();
    push_header(&mut rendered, &command.target);
    for row in &rows {
        push_entry(&mut rendered, row);
    }
    Ok(Generated {
        document: rendered,
        packages: rows.len(),
    })
}

/// Appends the fixed inventory header: title, target, the explanation,
/// and the blank line that separates it from the first entry rule.
fn push_header(out: &mut String, target: &str) {
    out.push_str("Third-party license inventory for the hermes release binary\n");
    out.push_str("Target: ");
    out.push_str(target);
    out.push_str("\n\n");
    out.push_str(EXPLANATION);
    out.push('\n');
}

/// Appends one package entry: the rule line, the package identity line,
/// and the manifest fact lines.
fn push_entry(out: &mut String, row: &LicenseRow) {
    push_rule(out);
    out.push_str(&row.name);
    out.push(' ');
    out.push_str(&row.version);
    out.push('\n');
    push_field(
        out,
        "License",
        row.license.as_deref().unwrap_or(NONE_DECLARED),
    );
    push_field(
        out,
        "Repository",
        row.repository.as_deref().unwrap_or(NONE_DECLARED),
    );
    let authors = if row.authors.is_empty() {
        NONE_LISTED.to_owned()
    } else {
        row.authors.join("; ")
    };
    push_field(out, "Authors", &authors);
    push_field(
        out,
        "Source",
        row.source.as_deref().unwrap_or(WORKSPACE_PATH),
    );
}

/// Appends one `label: value` line with two-space indentation.
fn push_field(out: &mut String, label: &str, value: &str) {
    out.push_str("  ");
    out.push_str(label);
    out.push_str(": ");
    out.push_str(value);
    out.push('\n');
}

/// Appends the eighty-dash rule line separating the header and the
/// package entries.
fn push_rule(out: &mut String) {
    for _ in 0..80 {
        out.push('-');
    }
    out.push('\n');
}

#[cfg(test)]
mod tests {
    use super::*;

    const METADATA: &str = r#"{
  "packages": [
    {
      "id": "path+file:///repo",
      "name": "hermes",
      "version": "0.1.0",
      "authors": ["Hermes maintainers"],
      "license": "MIT",
      "targets": [{"kind": ["bin"], "name": "hermes"}]
    },
    {
      "id": "path+file:///repo/crates/hermes-core",
      "name": "hermes-core",
      "version": "0.1.0",
      "license": "MIT",
      "targets": [{"kind": ["lib"], "name": "hermes_core"}]
    },
    {
      "id": "git+https://example.invalid/displaydoc.git#displaydoc@0.2.7",
      "name": "displaydoc",
      "version": "0.2.7",
      "license": "MIT",
      "source": "git+https://example.invalid/displaydoc.git",
      "targets": [{"kind": ["lib"], "name": "displaydoc"}]
    },
    {
      "id": "registry+https://github.com/rust-lang/crates.io-index#displaydoc@0.2.7",
      "name": "displaydoc",
      "version": "0.2.7",
      "license": "MIT",
      "repository": "https://github.com/dtolnay/displaydoc",
      "authors": ["David Tolnay"],
      "source": "registry+https://github.com/rust-lang/crates.io-index",
      "targets": [{"kind": ["lib"], "name": "displaydoc"}]
    },
    {
      "id": "registry+https://github.com/rust-lang/crates.io-index#serde@1.0.230",
      "name": "serde",
      "version": "1.0.230",
      "license": "MIT OR Apache-2.0",
      "repository": "https://github.com/serde-rs/serde",
      "authors": ["Erick Tryzelaar", "David Tolnay"],
      "source": "registry+https://github.com/rust-lang/crates.io-index",
      "targets": [{"kind": ["lib"], "name": "serde"}]
    },
    {
      "id": "registry+https://github.com/rust-lang/crates.io-index#tempfile@3.27.0",
      "name": "tempfile",
      "version": "3.27.0",
      "license": "Apache-2.0",
      "source": "registry+https://github.com/rust-lang/crates.io-index",
      "targets": [{"kind": ["lib"], "name": "tempfile"}]
    },
    {
      "id": "registry+https://github.com/rust-lang/crates.io-index#unicode-ident@1.0.27",
      "name": "unicode-ident",
      "version": "1.0.27",
      "repository": "https://github.com/dtolnay/unicode-ident",
      "authors": [],
      "source": "registry+https://github.com/rust-lang/crates.io-index",
      "targets": [{"kind": ["lib"], "name": "unicode_ident"}]
    }
  ],
  "resolve": {
    "nodes": [
      {
        "id": "path+file:///repo",
        "deps": [
          {"pkg": "registry+https://github.com/rust-lang/crates.io-index#serde@1.0.230", "dep_kinds": [{"kind": null}]},
          {"pkg": "registry+https://github.com/rust-lang/crates.io-index#tempfile@3.27.0", "dep_kinds": [{"kind": "dev"}]},
          {"pkg": "path+file:///repo/crates/hermes-core", "dep_kinds": [{"kind": null}]}
        ]
      },
      {
        "id": "registry+https://github.com/rust-lang/crates.io-index#serde@1.0.230",
        "deps": [{"pkg": "registry+https://github.com/rust-lang/crates.io-index#unicode-ident@1.0.27", "dep_kinds": [{"kind": "build"}]}]
      },
      {
        "id": "path+file:///repo/crates/hermes-core",
        "deps": [
          {"pkg": "git+https://example.invalid/displaydoc.git#displaydoc@0.2.7", "dep_kinds": [{"kind": null}]},
          {"pkg": "registry+https://github.com/rust-lang/crates.io-index#displaydoc@0.2.7", "dep_kinds": [{"kind": null}]}
        ]
      },
      {"id": "registry+https://github.com/rust-lang/crates.io-index#tempfile@3.27.0", "deps": []},
      {"id": "registry+https://github.com/rust-lang/crates.io-index#unicode-ident@1.0.27", "deps": []},
      {"id": "git+https://example.invalid/displaydoc.git#displaydoc@0.2.7", "deps": []},
      {"id": "registry+https://github.com/rust-lang/crates.io-index#displaydoc@0.2.7", "deps": []}
    ]
  }
}
"#;

    const GOLDEN: &str = r#"Third-party license inventory for the hermes release binary
Target: x86_64-unknown-linux-gnu

Generated deterministically by hermes-xtask from the release-pinned
`cargo metadata --format-version 1 --locked` output filtered for the
target above. Entries list every package linked into the release binary
besides the binary's own root workspace package, which is the same
normal and build dependency closure the CycloneDX SBOM records, sorted
by (name, version). Each License field is the SPDX license expression
the package manifest declares; a manifest that declares none reports
"none declared". This file records no timestamps: identical inputs
produce byte-identical output with LF line endings.

--------------------------------------------------------------------------------
displaydoc 0.2.7
  License: MIT
  Repository: none declared
  Authors: none listed
  Source: git+https://example.invalid/displaydoc.git
--------------------------------------------------------------------------------
displaydoc 0.2.7
  License: MIT
  Repository: https://github.com/dtolnay/displaydoc
  Authors: David Tolnay
  Source: registry+https://github.com/rust-lang/crates.io-index
--------------------------------------------------------------------------------
hermes-core 0.1.0
  License: MIT
  Repository: none declared
  Authors: none listed
  Source: workspace path
--------------------------------------------------------------------------------
serde 1.0.230
  License: MIT OR Apache-2.0
  Repository: https://github.com/serde-rs/serde
  Authors: Erick Tryzelaar; David Tolnay
  Source: registry+https://github.com/rust-lang/crates.io-index
--------------------------------------------------------------------------------
unicode-ident 1.0.27
  License: none declared
  Repository: https://github.com/dtolnay/unicode-ident
  Authors: none listed
  Source: registry+https://github.com/rust-lang/crates.io-index
"#;

    fn command() -> LicensesCommand {
        LicensesCommand {
            target: "x86_64-unknown-linux-gnu".to_owned(),
            metadata: PathBuf::from("metadata.json"),
            output: "-".to_owned(),
        }
    }

    fn generate_with(metadata: &str) -> Result<Generated, String> {
        generate(&command(), metadata)
    }

    fn expect_error(metadata: &str) -> String {
        match generate_with(metadata) {
            Ok(_) => panic!("expected a failure, got a document"),
            Err(message) => message,
        }
    }

    /// Extracts the package identity lines of an inventory: each line
    /// that directly follows a rule line.
    fn entry_headers(document: &str) -> Vec<String> {
        let mut headers = Vec::new();
        let mut after_rule = false;
        for line in document.lines() {
            if after_rule {
                headers.push(line.to_owned());
                after_rule = false;
            } else if line.len() == 80 && line.bytes().all(|byte| byte == b'-') {
                after_rule = true;
            }
        }
        headers
    }

    #[test]
    fn matches_golden_output() -> Result<(), String> {
        let generated = generate_with(METADATA)?;
        assert_eq!(generated.document, GOLDEN);
        assert_eq!(generated.packages, 5);
        Ok(())
    }

    #[test]
    fn output_is_deterministic() -> Result<(), String> {
        let first = generate_with(METADATA)?;
        let second = generate_with(METADATA)?;
        assert_eq!(first.document, second.document);
        Ok(())
    }

    #[test]
    fn excludes_dev_dependencies_and_the_root_binary_package() -> Result<(), String> {
        let generated = generate_with(METADATA)?;
        assert!(!generated.document.contains("tempfile"));
        assert!(!generated.document.contains("\nhermes 0.1.0\n"));
        assert!(generated.document.contains("serde 1.0.230\n"));
        assert!(generated.document.contains("unicode-ident 1.0.27\n"));
        Ok(())
    }

    #[test]
    fn entries_are_sorted_by_name_and_version() -> Result<(), String> {
        let generated = generate_with(METADATA)?;
        let headers = entry_headers(&generated.document);
        let mut sorted = headers.clone();
        sorted.sort();
        assert_eq!(headers, sorted);
        Ok(())
    }

    #[test]
    fn rejects_metadata_without_packages() {
        assert_eq!(
            expect_error("{\"resolve\": {}}"),
            "metadata.json has no packages array (pass cargo metadata output, not --no-deps)"
        );
    }

    #[test]
    fn rejects_unresolvable_root() {
        let metadata = r#"{
  "packages": [
    {"id": "registry+https://github.com/rust-lang/crates.io-index#serde@1.0.230", "name": "serde", "version": "1.0.230", "targets": []}
  ],
  "resolve": {"nodes": []}
}"#;
        assert_eq!(
            expect_error(metadata),
            "cannot resolve the root binary package in metadata.json: no package provides the hermes binary and none is named hermes-cli"
        );
    }

    #[test]
    fn rejects_an_empty_dependency_closure() {
        let metadata = r#"{
  "packages": [
    {"id": "path+file:///repo", "name": "hermes", "version": "0.1.0", "targets": [{"kind": ["bin"], "name": "hermes"}]}
  ],
  "resolve": {"nodes": [{"id": "path+file:///repo", "deps": []}]}
}"#;
        assert_eq!(
            expect_error(metadata),
            "no third-party packages found after excluding the root binary package"
        );
    }

    #[test]
    fn rejects_malformed_authors() {
        let non_array = r#"{
  "packages": [
    {"id": "root", "name": "hermes", "version": "0.1.0", "authors": "oops", "targets": [{"kind": ["bin"], "name": "hermes"}]}
  ],
  "resolve": {"nodes": [{"id": "root", "deps": []}]}
}"#;
        assert_eq!(
            expect_error(non_array),
            "metadata.json has a non-array authors list for package root"
        );
        let non_string = r#"{
  "packages": [
    {"id": "root", "name": "hermes", "version": "0.1.0", "authors": [42], "targets": [{"kind": ["bin"], "name": "hermes"}]}
  ],
  "resolve": {"nodes": [{"id": "root", "deps": []}]}
}"#;
        assert_eq!(
            expect_error(non_string),
            "metadata.json has a non-string author for package root"
        );
    }

    #[test]
    fn rejects_non_string_license_repository_and_source() {
        for (key, raw_value) in [("license", "42"), ("repository", "true"), ("source", "[]")] {
            let metadata = format!(
                r#"{{
  "packages": [
    {{"id": "root", "name": "hermes", "version": "0.1.0", "{key}": {raw_value}, "targets": [{{"kind": ["bin"], "name": "hermes"}}]}}
  ],
  "resolve": {{"nodes": [{{"id": "root", "deps": []}}]}}
}}"#
            );
            assert_eq!(
                expect_error(&metadata),
                format!("metadata.json has a non-string {key} field for package root")
            );
        }
    }

    #[test]
    fn rejects_control_characters_in_rendered_fields() {
        for (field, package) in [
            (
                "name",
                r#"{"id": "dep", "name": "evil\rname", "version": "1.0.230", "targets": []}"#,
            ),
            (
                "version",
                r#"{"id": "dep", "name": "serde", "version": "1.0\r.230", "targets": []}"#,
            ),
            (
                "license",
                r#"{"id": "dep", "name": "serde", "version": "1.0.230", "license": "MIT\r\nDual", "targets": []}"#,
            ),
            (
                "repository",
                r#"{"id": "dep", "name": "serde", "version": "1.0.230", "repository": "https://github.com/\rserde-rs/\nserde", "targets": []}"#,
            ),
            (
                "authors",
                r#"{"id": "dep", "name": "serde", "version": "1.0.230", "authors": ["Evil\r\nAuthor"], "targets": []}"#,
            ),
            (
                "source",
                r#"{"id": "dep", "name": "serde", "version": "1.0.230", "source": "registry+\r\nhttps://crates.io", "targets": []}"#,
            ),
        ] {
            let metadata = format!(
                r#"{{
  "packages": [
    {{"id": "root", "name": "hermes", "version": "0.1.0", "targets": [{{"kind": ["bin"], "name": "hermes"}}]}},
    {package}
  ],
  "resolve": {{"nodes": [
    {{"id": "root", "deps": [{{"pkg": "dep", "dep_kinds": [{{"kind": null}}]}}]}},
    {{"id": "dep", "deps": []}}
  ]}}
}}"#
            );
            assert_eq!(
                expect_error(&metadata),
                format!(
                    "metadata.json has a control character in the {field} field for package dep"
                )
            );
        }
    }

    #[test]
    fn renders_null_metadata_fields_as_undeclared() -> Result<(), String> {
        let metadata = r#"{
  "packages": [
    {"id": "root", "name": "hermes", "version": "0.1.0", "targets": [{"kind": ["bin"], "name": "hermes"}]},
    {"id": "dep", "name": "serde", "version": "1.0.230", "license": null, "repository": null, "source": null, "authors": null, "targets": []}
  ],
  "resolve": {"nodes": [
    {"id": "root", "deps": [{"pkg": "dep", "dep_kinds": [{"kind": null}]}]},
    {"id": "dep", "deps": []}
  ]}
}"#;
        let generated = generate_with(metadata)?;
        assert!(generated.document.contains("  License: none declared\n"));
        assert!(generated.document.contains("  Repository: none declared\n"));
        assert!(generated.document.contains("  Authors: none listed\n"));
        assert!(generated.document.contains("  Source: workspace path\n"));
        Ok(())
    }

    #[test]
    fn run_rejects_invalid_target_triple() {
        let mut invocation = command();
        invocation.target = "not a triple".to_owned();
        match run(&invocation) {
            Ok(()) => panic!("expected an invalid-target failure"),
            Err(message) => assert_eq!(message, "invalid target triple: 'not a triple'"),
        }
    }

    #[test]
    fn run_rejects_missing_pinned_input() {
        let mut invocation = command();
        invocation.metadata = PathBuf::from("missing-metadata.json");
        match run(&invocation) {
            Ok(()) => panic!("expected a missing-input failure"),
            Err(message) => assert_eq!(message, "missing pinned input: missing-metadata.json"),
        }
    }

    #[test]
    fn run_writes_the_inventory_to_the_output_file() -> Result<(), String> {
        let directory =
            std::env::temp_dir().join(format!("hermes-xtask-licenses-test-{}", std::process::id()));
        fs::create_dir_all(&directory)
            .map_err(|error| format!("cannot create {}: {error}", directory.display()))?;
        fs::write(directory.join("metadata.json"), METADATA)
            .map_err(|error| format!("cannot write metadata.json: {error}"))?;
        let mut invocation = command();
        invocation.metadata = directory.join("metadata.json");
        invocation.output = directory
            .join("THIRD_PARTY_LICENSES.txt")
            .to_string_lossy()
            .into_owned();
        run(&invocation)?;
        let written = fs::read_to_string(directory.join("THIRD_PARTY_LICENSES.txt"))
            .map_err(|error| format!("cannot read output: {error}"))?;
        assert_eq!(written, GOLDEN);
        let _ = fs::remove_dir_all(&directory);
        Ok(())
    }
}
