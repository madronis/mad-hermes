//! Deterministic release archive packaging for the `hermes` binary.
//!
//! The packager builds the per-target release archive (`.tar.gz` on
//! Unix targets, `.zip` on Windows targets), stages the CycloneDX SBOM
//! under its target-suffixed name, and writes the
//! `SHA256SUMS-<target>` checksum file. Release archives bundle the
//! release documents - `LICENSE`, `NOTICE`, `README.md`, the generated
//! `THIRD_PARTY_LICENSES.txt` inventory, and
//! `UPSTREAM_ATTRIBUTION.md` - next to the binary, plus the runtime
//! assets under `share/hermes/` - the `skills/`, `optional-skills/`,
//! and `locales/` trees plus the `web/dist/` dashboard bundle when it
//! is present - so an installed binary finds its bundled skills and
//! locales next to the executable. Archive members carry fixed
//! metadata - zero mtimes, zero ownership, explicit modes, and the
//! earliest representable DOS timestamp - so identical inputs produce
//! byte-identical archives on every run. Every input fails closed: it
//! must exist as a regular file and must not be a symlink, and asset
//! trees must be real directories without symlinks or non-UTF-8 file
//! names.

use std::fs;
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::GzBuilder;
use sha2::{Digest, Sha256};

use crate::sbom::is_valid_target_triple;

/// Mode of the executable binary member.
const BINARY_MODE: u32 = 0o755;
/// Mode of the documentation members.
const DOC_MODE: u32 = 0o644;
/// Mode of a bundled asset file whose source carries an execute bit
/// (Unix packaging hosts only).
#[cfg(unix)]
const ASSET_EXEC_MODE: u32 = 0o755;
/// Fixed tar member mtime.
const FIXED_MTIME: u64 = 0;
/// Archive prefix every bundled runtime asset is packaged under.
const ASSET_PREFIX: &str = "share/hermes";

/// Fully parsed `hermes-xtask package` invocation.
pub(crate) struct PackageCommand {
    /// Path of the release binary built for the target.
    pub(crate) binary: PathBuf,
    /// Path of the generated `sbom.cdx.json`.
    pub(crate) sbom: PathBuf,
    /// Path of the generated `THIRD_PARTY_LICENSES.txt` inventory.
    pub(crate) licenses: PathBuf,
    /// Rust target triple.
    pub(crate) target: String,
    /// Workspace release version.
    pub(crate) version: String,
    /// Output directory.
    pub(crate) dist: PathBuf,
    /// Path of the license file.
    pub(crate) license: PathBuf,
    /// Path of the notice file.
    pub(crate) notice: PathBuf,
    /// Path of the readme file.
    pub(crate) readme: PathBuf,
    /// Path of the upstream attribution file.
    pub(crate) upstream_attribution: PathBuf,
    /// Skills tree bundled as `share/hermes/skills/`.
    pub(crate) skills_root: PathBuf,
    /// Optional-skills tree bundled as `share/hermes/optional-skills/`.
    pub(crate) optional_skills_root: PathBuf,
    /// Locales tree bundled as `share/hermes/locales/`.
    pub(crate) locales_root: PathBuf,
    /// Web dashboard bundle bundled as `share/hermes/web/dist/` when present.
    pub(crate) web_dist_root: PathBuf,
}

/// One archive member: its name inside the archive, its permission
/// bits, and its exact bytes.
struct Member {
    /// Name of the file inside the archive.
    name: String,
    /// Unix permission bits recorded for the member.
    mode: u32,
    /// Exact file bytes stored in the archive.
    data: Vec<u8>,
}

impl Member {
    /// Reads the archive member from an input path.
    fn new(name: &str, mode: u32, path: &Path) -> Result<Member, String> {
        let data =
            fs::read(path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
        Ok(Member {
            name: name.to_owned(),
            mode,
            data,
        })
    }
}

/// One bundled runtime asset tree: its directory inside the archive and
/// its source root on disk.
struct AssetTree {
    /// Directory under `share/hermes/` in the archive (e.g. `skills`).
    name: &'static str,
    /// Source directory walked for members.
    root: PathBuf,
    /// Whether packaging fails when the source root is missing.
    required: bool,
}

impl AssetTree {
    /// Collects the tree's members, failing closed unless the root is a
    /// real directory (never a symlink) whose files all have UTF-8
    /// names. A missing optional root bundles nothing.
    fn members(&self) -> Result<Vec<Member>, String> {
        let Ok(metadata) = fs::symlink_metadata(&self.root) else {
            if self.required {
                return Err(format!(
                    "missing {} asset root: {}",
                    self.name,
                    self.root.display()
                ));
            }
            return Ok(Vec::new());
        };
        if metadata.file_type().is_symlink() {
            return Err(format!(
                "symlink-escape {} asset root: {}",
                self.name,
                self.root.display()
            ));
        }
        if !metadata.is_dir() {
            return Err(format!(
                "not a directory {} asset root: {}",
                self.name,
                self.root.display()
            ));
        }
        let mut members = Vec::new();
        self.walk(&self.root, "", &mut members)?;
        Ok(members)
    }

    /// Walks one directory of the tree, recording regular files as
    /// members and descending into subdirectories. Symlinks and any
    /// other non-regular, non-directory entries fail closed because
    /// they could escape the packaging root.
    fn walk(&self, dir: &Path, relative: &str, members: &mut Vec<Member>) -> Result<(), String> {
        let entries = fs::read_dir(dir).map_err(|error| {
            format!(
                "cannot list the {} asset directory {}: {error}",
                self.name,
                dir.display()
            )
        })?;
        for entry in entries {
            let entry = entry.map_err(|error| {
                format!(
                    "cannot list the {} asset directory {}: {error}",
                    self.name,
                    dir.display()
                )
            })?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                return Err(format!(
                    "{} asset name is not valid UTF-8: {}",
                    self.name,
                    entry.path().display()
                ));
            };
            let relative_name = if relative.is_empty() {
                name.to_owned()
            } else {
                format!("{relative}/{name}")
            };
            let path = entry.path();
            let metadata = fs::symlink_metadata(&path).map_err(|error| {
                format!(
                    "cannot inspect the {} asset {}: {error}",
                    self.name,
                    path.display()
                )
            })?;
            let file_type = metadata.file_type();
            if file_type.is_symlink() {
                return Err(format!(
                    "symlink-escape {} asset: {}",
                    self.name,
                    path.display()
                ));
            }
            if file_type.is_dir() {
                self.walk(&path, &relative_name, members)?;
            } else if file_type.is_file() {
                let mode = normalized_asset_mode(&metadata);
                members.push(Member::new(
                    &format!("{ASSET_PREFIX}/{}/{relative_name}", self.name),
                    mode,
                    &path,
                )?);
            } else {
                return Err(format!(
                    "not a file {} asset: {}",
                    self.name,
                    path.display()
                ));
            }
        }
        Ok(())
    }
}

/// Fixed permission policy for bundled asset members: a source file
/// that carries any execute bit is packaged `0755` and every other
/// file `0644`, so packaged skills keep runnable scripts while the
/// archive never depends on the packaging machine's umask.
#[cfg(unix)]
fn normalized_asset_mode(metadata: &fs::Metadata) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    if metadata.permissions().mode() & 0o111 != 0 {
        ASSET_EXEC_MODE
    } else {
        DOC_MODE
    }
}

/// Non-Unix fallback for [`normalized_asset_mode`]: executable bits are
/// not portable off the packaging host, so every asset is `0644`.
#[cfg(not(unix))]
fn normalized_asset_mode(_metadata: &fs::Metadata) -> u32 {
    DOC_MODE
}

/// Executes the `package` subcommand: validates the invocation and
/// inputs, builds the deterministic archive, stages the SBOM, writes
/// the checksum file, and prints the completion summary.
pub(crate) fn run(command: &PackageCommand) -> Result<(), String> {
    if !is_valid_target_triple(&command.target) {
        return Err(format!("invalid target triple: '{}'", command.target));
    }
    if !is_valid_version(&command.version) {
        return Err(format!("invalid version: '{}'", command.version));
    }
    for (label, path) in [
        ("binary", &command.binary),
        ("sbom", &command.sbom),
        ("license", &command.license),
        ("licenses", &command.licenses),
        ("notice", &command.notice),
        ("readme", &command.readme),
        ("upstream-attribution", &command.upstream_attribution),
    ] {
        require_regular_file(label, path)?;
    }

    let windows = command.target.ends_with("-msvc") || command.target.contains("-windows-");
    let binary_name = if windows { "hermes.exe" } else { "hermes" };
    let trees = [
        AssetTree {
            name: "skills",
            root: command.skills_root.clone(),
            required: true,
        },
        AssetTree {
            name: "optional-skills",
            root: command.optional_skills_root.clone(),
            required: true,
        },
        AssetTree {
            name: "locales",
            root: command.locales_root.clone(),
            required: true,
        },
        AssetTree {
            name: "web/dist",
            root: command.web_dist_root.clone(),
            required: false,
        },
    ];
    let mut asset_members = Vec::new();
    for tree in trees {
        asset_members.extend(tree.members()?);
    }
    // Sorted asset members keep the member stream - and therefore the
    // archive bytes - independent of the directory iteration order.
    asset_members.sort_by(|left, right| left.name.cmp(&right.name));
    let bundled_assets = asset_members.len();
    let mut members = vec![
        Member::new(binary_name, BINARY_MODE, &command.binary)?,
        Member::new("LICENSE", DOC_MODE, &command.license)?,
        Member::new("NOTICE", DOC_MODE, &command.notice)?,
        Member::new("README.md", DOC_MODE, &command.readme)?,
        Member::new("THIRD_PARTY_LICENSES.txt", DOC_MODE, &command.licenses)?,
        Member::new(
            "UPSTREAM_ATTRIBUTION.md",
            DOC_MODE,
            &command.upstream_attribution,
        )?,
    ];
    members.extend(asset_members);
    let sbom_bytes = fs::read(&command.sbom)
        .map_err(|error| format!("cannot read {}: {error}", command.sbom.display()))?;
    fs::create_dir_all(&command.dist)
        .map_err(|error| format!("cannot create {}: {error}", command.dist.display()))?;

    let target = command.target.as_str();
    let version = command.version.as_str();
    let extension = if windows { "zip" } else { "tar.gz" };
    let archive_name = format!("hermes-{version}-{target}.{extension}");
    let archive_bytes = if windows {
        write_zip(&members)?
    } else {
        write_tar_gz(&members)?
    };
    let archive_path = command.dist.join(&archive_name);
    fs::write(&archive_path, &archive_bytes)
        .map_err(|error| format!("cannot write {}: {error}", archive_path.display()))?;

    let staged_sbom_name = format!("sbom-{target}.cdx.json");
    let staged_sbom_path = command.dist.join(&staged_sbom_name);
    fs::write(&staged_sbom_path, &sbom_bytes)
        .map_err(|error| format!("cannot write {}: {error}", staged_sbom_path.display()))?;

    let archive_digest = sha256_hex(&archive_bytes);
    let sbom_digest = sha256_hex(&sbom_bytes);
    let checksum_name = format!("SHA256SUMS-{target}");
    let checksum_path = command.dist.join(&checksum_name);
    let checksums =
        format!("{archive_digest}  {archive_name}\n{sbom_digest}  {staged_sbom_name}\n");
    fs::write(&checksum_path, checksums.as_bytes())
        .map_err(|error| format!("cannot write {}: {error}", checksum_path.display()))?;

    let archive_len = archive_bytes.len();
    println!("packaged {archive_name} ({archive_len} bytes)");
    println!("bundled {bundled_assets} runtime asset files");
    println!("staged {staged_sbom_name}");
    println!("wrote {checksum_name}");
    Ok(())
}

/// Checks a release version against the packaging grammar: non-empty,
/// ASCII graphic characters only, and no `/`, `\`, or `..` so the
/// version can never traverse out of the dist directory through the
/// archive name.
fn is_valid_version(version: &str) -> bool {
    !version.is_empty()
        && version
            .bytes()
            .all(|byte| byte.is_ascii_graphic() && byte != b'/' && byte != b'\\')
        && !version.contains("..")
}

/// Fails closed unless `path` is an existing regular file: missing
/// paths, non-files, and symlinks (which could escape the packaging
/// root) are all rejected.
fn require_regular_file(label: &str, path: &Path) -> Result<(), String> {
    let metadata =
        fs::symlink_metadata(path).map_err(|_| format!("missing {label}: {}", path.display()))?;
    let file_type = metadata.file_type();
    if file_type.is_symlink() {
        return Err(format!("symlink-escape {label}: {}", path.display()));
    }
    if !file_type.is_file() {
        return Err(format!("not a file {label}: {}", path.display()));
    }
    Ok(())
}

/// Computes the lowercase SHA-256 hex digest of the input bytes.
fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex::encode(digest.as_slice())
}

/// Builds the deterministic `.tar.gz` archive in memory: a gzip
/// stream with a fixed header (mtime zero, no filename) at maximum
/// compression wrapping a GNU tar stream with fixed member metadata.
fn write_tar_gz(members: &[Member]) -> Result<Vec<u8>, String> {
    let compressed = GzBuilder::new()
        .mtime(0)
        .filename("")
        .write(Cursor::new(Vec::new()), Compression::best());
    let mut archive = tar::Builder::new(compressed);
    for member in members {
        append_tar_member(&mut archive, member)?;
    }
    let compressed = archive
        .into_inner()
        .map_err(|error| format!("cannot finish the tar stream: {error}"))?;
    let sink = compressed
        .finish()
        .map_err(|error| format!("cannot finish the gzip stream: {error}"))?;
    Ok(sink.into_inner())
}

/// Appends one member with fully fixed metadata: regular entry type,
/// explicit mode, zero mtime, zero ownership, and empty user and
/// group names. The tar builder recomputes the header checksum after
/// setting the path, keeping every header byte deterministic.
fn append_tar_member<W: Write>(
    archive: &mut tar::Builder<W>,
    member: &Member,
) -> Result<(), String> {
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::Regular);
    header.set_mode(member.mode);
    header.set_mtime(FIXED_MTIME);
    header.set_uid(0);
    header.set_gid(0);
    header.set_size(member.data.len() as u64);
    header
        .set_username("")
        .map_err(|error| format!("cannot encode the tar user name: {error}"))?;
    header
        .set_groupname("")
        .map_err(|error| format!("cannot encode the tar group name: {error}"))?;
    header.set_cksum();
    archive
        .append_data(&mut header, member.name.as_str(), member.data.as_slice())
        .map_err(|error| format!("cannot append {} to the tar stream: {error}", member.name))
}

/// Returns the fixed DOS timestamp for zip members: the earliest
/// instant the zip format can represent, since the format has no
/// pre-1980 dates.
fn fixed_zip_timestamp() -> Result<zip::DateTime, String> {
    zip::DateTime::from_date_and_time(1980, 1, 1, 0, 0, 0)
        .map_err(|_| "the fixed zip timestamp is out of range".to_owned())
}

/// Builds the deterministic `.zip` archive in memory: deflate at the
/// maximum level, the fixed DOS timestamp, and explicit Unix
/// permission bits per member.
fn write_zip(members: &[Member]) -> Result<Vec<u8>, String> {
    let timestamp = fixed_zip_timestamp()?;
    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for member in members {
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated)
            .compression_level(Some(9))
            .last_modified_time(timestamp)
            .unix_permissions(member.mode);
        writer
            .start_file(member.name.as_str(), options)
            .map_err(|error| format!("cannot start {} in the zip stream: {error}", member.name))?;
        writer.write_all(&member.data).map_err(|error| {
            format!("cannot write {} into the zip stream: {error}", member.name)
        })?;
    }
    let sink = writer
        .finish()
        .map_err(|error| format!("cannot finish the zip stream: {error}"))?;
    Ok(sink.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::licenses::LicensesCommand;
    use std::io::Read as _;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Fixture bytes standing in for the release binary.
    fn binary_fixture() -> Vec<u8> {
        let mut bytes = Vec::new();
        for block in 0..64u8 {
            for offset in 0..=255u8 {
                bytes.push(block.wrapping_mul(31).wrapping_add(offset));
            }
        }
        bytes
    }

    /// Fixture bytes of the license input.
    const LICENSE: &[u8] = b"MIT License\n\nA fixture license for archive tests.\n";

    /// Fixture bytes of the notice input.
    const NOTICE: &[u8] = b"A fixture notice for archive tests.\n";

    /// Fixture bytes of the readme input.
    const README: &[u8] = b"# hermes\n\nA fixture readme for archive tests.\n";

    /// Fixture bytes of the generated third-party license inventory
    /// input, in the exact shape the `third-party-licenses` subcommand
    /// renders.
    const LICENSES: &[u8] = b"Third-party license inventory for the hermes release binary
Target: x86_64-unknown-linux-gnu

--------------------------------------------------------------------------------
serde 1.0.230
  License: MIT OR Apache-2.0
  Repository: https://github.com/serde-rs/serde
  Authors: Erick Tryzelaar; David Tolnay
  Source: registry+https://github.com/rust-lang/crates.io-index
";

    /// Fixture bytes of the upstream attribution input.
    const UPSTREAM_ATTRIBUTION: &[u8] =
        b"# Upstream Attribution\n\nA fixture attribution for archive tests.\n";

    /// Fixture cargo metadata document the `third-party-licenses`
    /// subcommand consumes in the archive-member test below.
    const METADATA_FOR_LICENSES: &str = r#"{
  "packages": [
    {
      "id": "path+file:///repo",
      "name": "hermes",
      "version": "0.1.0",
      "license": "MIT",
      "targets": [{"kind": ["bin"], "name": "hermes"}]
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
      "id": "registry+https://github.com/rust-lang/crates.io-index#zzz-lib@0.2.0",
      "name": "zzz-lib",
      "version": "0.2.0",
      "license": "Apache-2.0",
      "source": "registry+https://github.com/rust-lang/crates.io-index",
      "targets": [{"kind": ["lib"], "name": "zzz_lib"}]
    }
  ],
  "resolve": {
    "nodes": [
      {
        "id": "path+file:///repo",
        "deps": [
          {"pkg": "registry+https://github.com/rust-lang/crates.io-index#zzz-lib@0.2.0", "dep_kinds": [{"kind": null}]},
          {"pkg": "registry+https://github.com/rust-lang/crates.io-index#serde@1.0.230", "dep_kinds": [{"kind": null}]}
        ]
      },
      {"id": "registry+https://github.com/rust-lang/crates.io-index#serde@1.0.230", "deps": []},
      {"id": "registry+https://github.com/rust-lang/crates.io-index#zzz-lib@0.2.0", "deps": []}
    ]
  }
}
"#;

    /// Fixture bytes of the generated SBOM input.
    const SBOM: &[u8] = b"{\"bomFormat\": \"CycloneDX\", \"specVersion\": \"1.5\"}\n";

    /// Fixture bytes of a bundled skills tree readme.
    const SKILLS_AGENTS: &[u8] = b"# bundled skills\n";

    /// Fixture bytes of a bundled skill definition.
    const CREATIVE_SKILL: &[u8] = b"---\nname: creative\n---\n";

    /// Fixture bytes of a bundled skill setup script.
    const SETUP_SCRIPT: &[u8] = b"#!/bin/sh\nexit 0\n";

    /// Fixture bytes of a bundled optional-skills description.
    const OPTIONAL_DESCRIPTION: &[u8] = b"# optional skills\n";

    /// Fixture bytes of a bundled devops skill definition.
    const DEVOPS_SKILL: &[u8] = b"---\nname: devops\n---\n";

    /// Fixture bytes of a bundled locale catalog.
    const LOCALE_EN: &[u8] = b"en: {}\n";

    /// Fixture bytes of a bundled TUI locale overlay.
    const LOCALE_DE_TUI: &[u8] = b"de: {}\n";

    /// Fixture bytes of the bundled dashboard index.
    const WEB_INDEX: &[u8] = b"<!doctype html><title>hermes</title>\n";

    /// Fixture bytes of a bundled dashboard asset.
    const WEB_ASSET: &[u8] = b"console.log('hermes');\n";

    /// The Unix target used across the fixtures.
    const TARGET_UNIX: &str = "x86_64-unknown-linux-gnu";
    /// The Windows target that selects the zip format via `-msvc`.
    const TARGET_MSVC: &str = "x86_64-pc-windows-msvc";
    /// The Windows target that selects the zip format via `-windows-`.
    const TARGET_WINDOWS_GNU: &str = "x86_64-pc-windows-gnu";

    /// A unique temporary directory removed when the scratch value
    /// drops.
    struct Scratch(PathBuf);

    impl Scratch {
        /// Creates a fresh scratch directory under the system temp
        /// directory.
        fn new(label: &str) -> Result<Scratch, String> {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let serial = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "hermes-xtask-package-{}-{serial}-{label}",
                std::process::id()
            ));
            fs::create_dir_all(&dir)
                .map_err(|error| format!("cannot create {}: {error}", dir.display()))?;
            Ok(Scratch(dir))
        }

        /// Path of a file directly inside the scratch directory.
        fn path(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }

        /// Writes a fixture file directly inside the scratch directory.
        fn write(&self, name: &str, contents: &[u8]) -> Result<(), String> {
            fs::write(self.path(name), contents)
                .map_err(|error| format!("cannot write {name}: {error}"))
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Writes a fixture file at `root/relative` inside the scratch directory.
    fn write_tree_file(
        scratch: &Scratch,
        root: &str,
        relative: &str,
        contents: &[u8],
    ) -> Result<(), String> {
        let path = scratch.path(root).join(relative);
        let parent = path
            .parent()
            .ok_or_else(|| format!("invalid fixture path: {relative}"))?;
        fs::create_dir_all(parent)
            .map_err(|error| format!("cannot create the {root} fixture dirs: {error}"))?;
        fs::write(&path, contents)
            .map_err(|error| format!("cannot write {root}/{relative}: {error}"))
    }

    /// Marks a fixture file executable. The odd `0741` source mode proves
    /// the packaged mode is normalized to the two-value asset policy
    /// instead of copied from the source tree.
    #[cfg(unix)]
    fn mark_executable(path: &Path) -> Result<(), String> {
        use std::os::unix::fs::PermissionsExt;
        let mut permissions = fs::metadata(path)
            .map_err(|error| format!("cannot read {}: {error}", path.display()))?
            .permissions();
        permissions.set_mode(0o741);
        fs::set_permissions(path, permissions)
            .map_err(|error| format!("cannot chmod {}: {error}", path.display()))
    }

    /// Non-Unix fallback for [`mark_executable`]: executable bits are not
    /// portable off the packaging host, so the fixture stays `0644`.
    #[cfg(not(unix))]
    fn mark_executable(_path: &Path) -> Result<(), String> {
        Ok(())
    }

    /// Writes the package inputs and the bundled asset trees into the
    /// scratch directory.
    fn prepare_inputs(scratch: &Scratch) -> Result<(), String> {
        scratch.write("binary", &binary_fixture())?;
        scratch.write("sbom.cdx.json", SBOM)?;
        scratch.write("LICENSE", LICENSE)?;
        scratch.write("NOTICE", NOTICE)?;
        scratch.write("README.md", README)?;
        scratch.write("THIRD_PARTY_LICENSES.txt", LICENSES)?;
        scratch.write("UPSTREAM_ATTRIBUTION.md", UPSTREAM_ATTRIBUTION)?;
        write_tree_file(scratch, "skills", "AGENTS.md", SKILLS_AGENTS)?;
        write_tree_file(scratch, "skills", "creative/SKILL.md", CREATIVE_SKILL)?;
        write_tree_file(scratch, "skills", "creative/scripts/setup.sh", SETUP_SCRIPT)?;
        mark_executable(&scratch.path("skills/creative/scripts/setup.sh"))?;
        write_tree_file(
            scratch,
            "optional-skills",
            "DESCRIPTION.md",
            OPTIONAL_DESCRIPTION,
        )?;
        write_tree_file(
            scratch,
            "optional-skills",
            "devops/skill/SKILL.md",
            DEVOPS_SKILL,
        )?;
        write_tree_file(scratch, "locales", "en.yaml", LOCALE_EN)?;
        write_tree_file(scratch, "locales", "de.tui.yaml", LOCALE_DE_TUI)?;
        write_tree_file(scratch, "web-dist", "index.html", WEB_INDEX)?;
        write_tree_file(scratch, "web-dist", "assets/app.js", WEB_ASSET)?;
        Ok(())
    }

    /// A fully populated invocation targeting `target`.
    fn command(scratch: &Scratch, target: &str) -> PackageCommand {
        PackageCommand {
            binary: scratch.path("binary"),
            sbom: scratch.path("sbom.cdx.json"),
            licenses: scratch.path("THIRD_PARTY_LICENSES.txt"),
            target: target.to_owned(),
            version: "0.1.0".to_owned(),
            dist: scratch.path("dist"),
            license: scratch.path("LICENSE"),
            notice: scratch.path("NOTICE"),
            readme: scratch.path("README.md"),
            upstream_attribution: scratch.path("UPSTREAM_ATTRIBUTION.md"),
            skills_root: scratch.path("skills"),
            optional_skills_root: scratch.path("optional-skills"),
            locales_root: scratch.path("locales"),
            web_dist_root: scratch.path("web-dist"),
        }
    }

    /// The full expected member stream for a `binary_name` release: the
    /// binary, the release documents in name order, then the bundled
    /// `share/hermes/` assets in sorted name order. The setup script is
    /// executable on Unix hosts only.
    fn expected_members(binary_name: &str) -> Vec<(String, u32, Vec<u8>)> {
        let exec_mode = if cfg!(unix) { 0o755 } else { 0o644 };
        vec![
            (binary_name.to_owned(), 0o755, binary_fixture()),
            ("LICENSE".to_owned(), 0o644, LICENSE.to_vec()),
            ("NOTICE".to_owned(), 0o644, NOTICE.to_vec()),
            ("README.md".to_owned(), 0o644, README.to_vec()),
            (
                "THIRD_PARTY_LICENSES.txt".to_owned(),
                0o644,
                LICENSES.to_vec(),
            ),
            (
                "UPSTREAM_ATTRIBUTION.md".to_owned(),
                0o644,
                UPSTREAM_ATTRIBUTION.to_vec(),
            ),
            (
                "share/hermes/locales/de.tui.yaml".to_owned(),
                0o644,
                LOCALE_DE_TUI.to_vec(),
            ),
            (
                "share/hermes/locales/en.yaml".to_owned(),
                0o644,
                LOCALE_EN.to_vec(),
            ),
            (
                "share/hermes/optional-skills/DESCRIPTION.md".to_owned(),
                0o644,
                OPTIONAL_DESCRIPTION.to_vec(),
            ),
            (
                "share/hermes/optional-skills/devops/skill/SKILL.md".to_owned(),
                0o644,
                DEVOPS_SKILL.to_vec(),
            ),
            (
                "share/hermes/skills/AGENTS.md".to_owned(),
                0o644,
                SKILLS_AGENTS.to_vec(),
            ),
            (
                "share/hermes/skills/creative/SKILL.md".to_owned(),
                0o644,
                CREATIVE_SKILL.to_vec(),
            ),
            (
                "share/hermes/skills/creative/scripts/setup.sh".to_owned(),
                exec_mode,
                SETUP_SCRIPT.to_vec(),
            ),
            (
                "share/hermes/web/dist/assets/app.js".to_owned(),
                0o644,
                WEB_ASSET.to_vec(),
            ),
            (
                "share/hermes/web/dist/index.html".to_owned(),
                0o644,
                WEB_INDEX.to_vec(),
            ),
        ]
    }

    /// The failure message of a rejected invocation.
    fn run_error(invocation: &PackageCommand) -> String {
        match run(invocation) {
            Ok(()) => panic!("expected the invocation to fail"),
            Err(message) => message,
        }
    }

    /// Reads a packaged artifact from the dist directory.
    fn read_artifact(scratch: &Scratch, name: &str) -> Result<Vec<u8>, String> {
        let path = scratch.path("dist").join(name);
        fs::read(&path).map_err(|error| format!("cannot read {}: {error}", path.display()))
    }

    #[test]
    fn tar_gz_output_is_deterministic() -> Result<(), String> {
        let first = Scratch::new("deterministic-tar-a")?;
        let second = Scratch::new("deterministic-tar-b")?;
        prepare_inputs(&first)?;
        prepare_inputs(&second)?;
        run(&command(&first, TARGET_UNIX))?;
        run(&command(&second, TARGET_UNIX))?;
        for name in [
            "hermes-0.1.0-x86_64-unknown-linux-gnu.tar.gz",
            "sbom-x86_64-unknown-linux-gnu.cdx.json",
            "SHA256SUMS-x86_64-unknown-linux-gnu",
        ] {
            let left = read_artifact(&first, name)?;
            let right = read_artifact(&second, name)?;
            assert_eq!(left, right, "{name} differs between identical runs");
        }
        Ok(())
    }

    #[test]
    fn zip_output_is_deterministic() -> Result<(), String> {
        let first = Scratch::new("deterministic-zip-a")?;
        let second = Scratch::new("deterministic-zip-b")?;
        prepare_inputs(&first)?;
        prepare_inputs(&second)?;
        run(&command(&first, TARGET_MSVC))?;
        run(&command(&second, TARGET_MSVC))?;
        for name in [
            "hermes-0.1.0-x86_64-pc-windows-msvc.zip",
            "sbom-x86_64-pc-windows-msvc.cdx.json",
            "SHA256SUMS-x86_64-pc-windows-msvc",
        ] {
            let left = read_artifact(&first, name)?;
            let right = read_artifact(&second, name)?;
            assert_eq!(left, right, "{name} differs between identical runs");
        }
        Ok(())
    }

    /// One decoded tar member: path, regular-file flag, mode, mtime,
    /// uid, gid, and bytes.
    struct TarRow {
        /// Path of the member inside the archive.
        path: PathBuf,
        /// Whether the member entry type is a regular file.
        is_regular: bool,
        /// Permission bits recorded for the member.
        mode: u32,
        /// Mtime recorded for the member.
        mtime: u64,
        /// Uid recorded for the member.
        uid: u64,
        /// Gid recorded for the member.
        gid: u64,
        /// Exact member bytes.
        data: Vec<u8>,
    }

    /// Decompresses and decodes every tar member of a `.tar.gz`
    /// archive.
    fn tar_rows(archive: &[u8]) -> Result<Vec<TarRow>, String> {
        let mut entries = tar::Archive::new(flate2::read::GzDecoder::new(archive));
        let mut rows = Vec::new();
        for entry in entries
            .entries()
            .map_err(|error| format!("cannot list the tar members: {error}"))?
        {
            let mut entry = entry.map_err(|error| format!("cannot read a tar member: {error}"))?;
            let path = entry
                .path()
                .map_err(|error| format!("cannot decode a tar member path: {error}"))?
                .into_owned();
            let header = entry.header();
            let mode = header
                .mode()
                .map_err(|error| format!("cannot read a tar mode: {error}"))?;
            let mtime = header
                .mtime()
                .map_err(|error| format!("cannot read a tar mtime: {error}"))?;
            let uid = header
                .uid()
                .map_err(|error| format!("cannot read a tar uid: {error}"))?;
            let gid = header
                .gid()
                .map_err(|error| format!("cannot read a tar gid: {error}"))?;
            let is_regular = header.entry_type() == tar::EntryType::Regular;
            let mut data = Vec::new();
            entry
                .read_to_end(&mut data)
                .map_err(|error| format!("cannot read the tar member bytes: {error}"))?;
            rows.push(TarRow {
                path,
                is_regular,
                mode,
                mtime,
                uid,
                gid,
                data,
            });
        }
        Ok(rows)
    }

    #[test]
    fn tar_gz_members_carry_fixed_metadata() -> Result<(), String> {
        let scratch = Scratch::new("tar-members")?;
        prepare_inputs(&scratch)?;
        run(&command(&scratch, TARGET_UNIX))?;
        let archive = read_artifact(&scratch, "hermes-0.1.0-x86_64-unknown-linux-gnu.tar.gz")?;
        let rows = tar_rows(&archive)?;
        let expected = expected_members("hermes");
        assert_eq!(rows.len(), expected.len());
        for (row, (name, mode, data)) in rows.iter().zip(expected) {
            assert_eq!(row.path, Path::new(&name), "member order or name mismatch");
            assert!(row.is_regular);
            assert_eq!(row.mode, mode);
            assert_eq!(row.mtime, 0);
            assert_eq!(row.uid, 0);
            assert_eq!(row.gid, 0);
            assert_eq!(row.data, data);
        }
        Ok(())
    }

    #[test]
    fn tar_gz_bundles_sorted_share_hermes_assets() -> Result<(), String> {
        let scratch = Scratch::new("asset-members")?;
        prepare_inputs(&scratch)?;
        run(&command(&scratch, TARGET_UNIX))?;
        let archive = read_artifact(&scratch, "hermes-0.1.0-x86_64-unknown-linux-gnu.tar.gz")?;
        let rows = tar_rows(&archive)?;
        let expected = expected_members("hermes");
        assert_eq!(rows.len(), expected.len());
        for (row, (name, _mode, _data)) in rows.iter().zip(expected) {
            assert_eq!(row.path, Path::new(&name), "bundled member order mismatch");
        }
        // The asset tail is sorted by member name so the archive bytes
        // never depend on directory iteration order.
        let asset_names: Vec<&Path> = rows.iter().skip(6).map(|row| row.path.as_path()).collect();
        let mut sorted = asset_names.clone();
        sorted.sort();
        assert_eq!(asset_names, sorted);
        Ok(())
    }

    #[test]
    fn web_dist_root_is_bundled_only_when_present() -> Result<(), String> {
        let scratch = Scratch::new("web-dist-optional")?;
        prepare_inputs(&scratch)?;
        let mut invocation = command(&scratch, TARGET_UNIX);
        invocation.web_dist_root = scratch.path("absent-web-dist");
        run(&invocation)?;
        let archive = read_artifact(&scratch, "hermes-0.1.0-x86_64-unknown-linux-gnu.tar.gz")?;
        let rows = tar_rows(&archive)?;
        assert!(
            rows.iter()
                .all(|row| !row.path.starts_with("share/hermes/web"))
        );
        for present in [
            "share/hermes/skills/AGENTS.md",
            "share/hermes/optional-skills/DESCRIPTION.md",
            "share/hermes/locales/en.yaml",
        ] {
            assert!(
                rows.iter().any(|row| row.path == Path::new(present)),
                "missing bundled member {present}"
            );
        }

        // Once the invocation points at the web dashboard bundle root
        // prepared by `prepare_inputs`, it is packaged under
        // share/hermes/web/dist/.
        run(&command(&scratch, TARGET_UNIX))?;
        let archive = read_artifact(&scratch, "hermes-0.1.0-x86_64-unknown-linux-gnu.tar.gz")?;
        let rows = tar_rows(&archive)?;
        assert!(
            rows.iter()
                .any(|row| row.path == Path::new("share/hermes/web/dist/index.html"))
        );
        Ok(())
    }

    /// Extracts the package identity lines of a generated
    /// THIRD_PARTY_LICENSES.txt: each line that directly follows a rule
    /// line.
    fn license_entry_headers(text: &str) -> Vec<String> {
        let mut headers = Vec::new();
        let mut after_rule = false;
        for line in text.lines() {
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
    fn third_party_licenses_member_is_deterministic_sorted_and_present() -> Result<(), String> {
        let first = Scratch::new("licenses-member-a")?;
        let second = Scratch::new("licenses-member-b")?;
        let zip_scratch = Scratch::new("licenses-member-zip")?;
        for scratch in [&first, &second, &zip_scratch] {
            prepare_inputs(scratch)?;
            fs::write(scratch.path("metadata.json"), METADATA_FOR_LICENSES)
                .map_err(|error| format!("cannot write metadata.json: {error}"))?;
            // Regenerate the inventory with the real generator so the
            // packaged member is the artifact the release pipeline ships
            // instead of the static fixture bytes.
            crate::licenses::run(&LicensesCommand {
                target: TARGET_UNIX.to_owned(),
                metadata: scratch.path("metadata.json"),
                output: scratch
                    .path("THIRD_PARTY_LICENSES.txt")
                    .to_string_lossy()
                    .into_owned(),
            })?;
        }
        run(&command(&first, TARGET_UNIX))?;
        run(&command(&second, TARGET_UNIX))?;
        let mut members = Vec::new();
        for scratch in [&first, &second] {
            let archive = read_artifact(scratch, "hermes-0.1.0-x86_64-unknown-linux-gnu.tar.gz")?;
            let rows = tar_rows(&archive)?;
            let Some(row) = rows
                .iter()
                .find(|row| row.path == Path::new("THIRD_PARTY_LICENSES.txt"))
            else {
                panic!("expected the tar archive to carry THIRD_PARTY_LICENSES.txt");
            };
            members.push(row.data.clone());
        }
        assert_eq!(
            members[0], members[1],
            "the THIRD_PARTY_LICENSES.txt member differs between identical runs"
        );
        assert!(
            !members[0].is_empty(),
            "the THIRD_PARTY_LICENSES.txt member is empty"
        );
        let text = String::from_utf8(members[0].clone())
            .map_err(|_| "the licenses member is not valid UTF-8".to_owned())?;
        let headers = license_entry_headers(&text);
        let mut sorted = headers.clone();
        sorted.sort();
        assert_eq!(
            headers, sorted,
            "the licenses member entries are not sorted"
        );
        assert_eq!(
            headers,
            vec!["serde 1.0.230".to_owned(), "zzz-lib 0.2.0".to_owned()]
        );

        // The zip archive format carries the same member.
        run(&command(&zip_scratch, TARGET_MSVC))?;
        let archive = read_artifact(&zip_scratch, "hermes-0.1.0-x86_64-pc-windows-msvc.zip")?;
        let mut bundle = zip::ZipArchive::new(Cursor::new(archive))
            .map_err(|error| format!("cannot open the zip archive: {error}"))?;
        assert!(
            bundle.by_name("THIRD_PARTY_LICENSES.txt").is_ok(),
            "expected the zip archive to carry THIRD_PARTY_LICENSES.txt"
        );
        Ok(())
    }

    /// The fixed DOS timestamp every zip member carries.
    fn zip_timestamp() -> zip::DateTime {
        match zip::DateTime::from_date_and_time(1980, 1, 1, 0, 0, 0) {
            Ok(timestamp) => timestamp,
            Err(error) => panic!("the fixed zip timestamp is out of range: {error}"),
        }
    }

    #[test]
    fn zip_members_carry_fixed_metadata() -> Result<(), String> {
        let scratch = Scratch::new("zip-members")?;
        prepare_inputs(&scratch)?;
        run(&command(&scratch, TARGET_WINDOWS_GNU))?;
        let archive = read_artifact(&scratch, "hermes-0.1.0-x86_64-pc-windows-gnu.zip")?;
        let mut bundle = zip::ZipArchive::new(Cursor::new(archive))
            .map_err(|error| format!("cannot open the zip archive: {error}"))?;
        let expected = expected_members("hermes.exe");
        assert_eq!(bundle.len(), expected.len());
        let timestamp = zip_timestamp();
        for (position, (name, mode, data)) in expected.iter().enumerate() {
            let mut member = bundle
                .by_index(position)
                .map_err(|error| format!("cannot open the zip member {position}: {error}"))?;
            let member_name = member
                .name()
                .map_err(|error| format!("invalid zip member name at {position}: {error}"))?;
            assert_eq!(member_name.as_ref(), name.as_str());
            assert_eq!(member.last_modified(), Some(timestamp));
            assert_eq!(member.unix_mode(), Some(0o100_000 | *mode));
            let mut contents = Vec::new();
            member
                .read_to_end(&mut contents)
                .map_err(|error| format!("cannot read the zip member bytes: {error}"))?;
            assert_eq!(contents, *data);
        }
        Ok(())
    }

    #[test]
    fn checksums_and_staged_sbom_have_the_exact_format() -> Result<(), String> {
        let scratch = Scratch::new("checksums")?;
        prepare_inputs(&scratch)?;
        run(&command(&scratch, TARGET_UNIX))?;
        let archive = read_artifact(&scratch, "hermes-0.1.0-x86_64-unknown-linux-gnu.tar.gz")?;
        let sbom = read_artifact(&scratch, "sbom-x86_64-unknown-linux-gnu.cdx.json")?;
        assert_eq!(sbom, SBOM);
        let archive_digest = sha256_hex(&archive);
        let sbom_digest = sha256_hex(&sbom);
        let expected = format!(
            "{archive_digest}  hermes-0.1.0-x86_64-unknown-linux-gnu.tar.gz\n{sbom_digest}  sbom-x86_64-unknown-linux-gnu.cdx.json\n"
        );
        let written = String::from_utf8(read_artifact(
            &scratch,
            "SHA256SUMS-x86_64-unknown-linux-gnu",
        )?)
        .map_err(|_| "the checksum file is not valid UTF-8".to_owned())?;
        assert_eq!(written, expected);
        Ok(())
    }

    #[test]
    fn run_rejects_missing_inputs() -> Result<(), String> {
        let scratch = Scratch::new("missing-inputs")?;
        prepare_inputs(&scratch)?;
        for (label, name) in [
            ("binary", "absent-binary"),
            ("sbom", "absent-sbom.cdx.json"),
            ("license", "absent-LICENSE"),
            ("licenses", "absent-THIRD_PARTY_LICENSES.txt"),
            ("notice", "absent-NOTICE"),
            ("readme", "absent-README.md"),
            ("upstream-attribution", "absent-UPSTREAM_ATTRIBUTION.md"),
        ] {
            let mut invocation = command(&scratch, TARGET_UNIX);
            let missing = scratch.path(name);
            match label {
                "binary" => invocation.binary = missing,
                "sbom" => invocation.sbom = missing,
                "license" => invocation.license = missing,
                "licenses" => invocation.licenses = missing,
                "notice" => invocation.notice = missing,
                "readme" => invocation.readme = missing,
                _ => invocation.upstream_attribution = missing,
            }
            assert_eq!(
                run_error(&invocation),
                format!("missing {label}: {}", scratch.path(name).display())
            );
        }
        assert!(!scratch.path("dist").exists());
        Ok(())
    }

    #[test]
    fn run_rejects_non_file_inputs() -> Result<(), String> {
        let scratch = Scratch::new("non-file-inputs")?;
        prepare_inputs(&scratch)?;
        fs::create_dir(scratch.path("a-directory"))
            .map_err(|error| format!("cannot create the directory: {error}"))?;
        let mut invocation = command(&scratch, TARGET_UNIX);
        invocation.binary = scratch.path("a-directory");
        assert_eq!(
            run_error(&invocation),
            format!(
                "not a file binary: {}",
                scratch.path("a-directory").display()
            )
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn run_rejects_symlinked_inputs() -> Result<(), String> {
        let scratch = Scratch::new("symlinked-inputs")?;
        prepare_inputs(&scratch)?;
        std::os::unix::fs::symlink(scratch.path("sbom.cdx.json"), scratch.path("sbom-link"))
            .map_err(|error| format!("cannot create the symlink: {error}"))?;
        let mut invocation = command(&scratch, TARGET_UNIX);
        invocation.sbom = scratch.path("sbom-link");
        assert_eq!(
            run_error(&invocation),
            format!(
                "symlink-escape sbom: {}",
                scratch.path("sbom-link").display()
            )
        );
        Ok(())
    }

    #[test]
    fn run_rejects_invalid_target_and_versions() -> Result<(), String> {
        let scratch = Scratch::new("invalid-values")?;
        prepare_inputs(&scratch)?;
        assert_eq!(
            run_error(&command(&scratch, "hermes")),
            "invalid target triple: 'hermes'"
        );
        for version in ["", "1.0/rc", "1.0\\rc", "..", "../evil", "1 0", "1.0\n0"] {
            let mut invocation = command(&scratch, TARGET_UNIX);
            invocation.version = version.to_owned();
            assert_eq!(
                run_error(&invocation),
                format!("invalid version: '{version}'")
            );
        }
        Ok(())
    }

    #[test]
    fn run_rejects_missing_asset_roots() -> Result<(), String> {
        let scratch = Scratch::new("missing-asset-roots")?;
        prepare_inputs(&scratch)?;
        for name in ["skills", "optional-skills", "locales"] {
            let mut invocation = command(&scratch, TARGET_UNIX);
            let missing = scratch.path("absent-asset-root");
            match name {
                "skills" => invocation.skills_root = missing.clone(),
                "optional-skills" => invocation.optional_skills_root = missing.clone(),
                _ => invocation.locales_root = missing.clone(),
            }
            assert_eq!(
                run_error(&invocation),
                format!(
                    "missing {name} asset root: {}",
                    scratch.path("absent-asset-root").display()
                )
            );
        }
        assert!(!scratch.path("dist").exists());
        Ok(())
    }

    #[test]
    fn run_rejects_non_directory_asset_roots() -> Result<(), String> {
        let scratch = Scratch::new("non-directory-asset-roots")?;
        prepare_inputs(&scratch)?;
        let mut invocation = command(&scratch, TARGET_UNIX);
        invocation.locales_root = scratch.path("LICENSE");
        assert_eq!(
            run_error(&invocation),
            format!(
                "not a directory locales asset root: {}",
                scratch.path("LICENSE").display()
            )
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn run_rejects_symlinked_asset_roots_and_members() -> Result<(), String> {
        let scratch = Scratch::new("symlinked-assets")?;
        prepare_inputs(&scratch)?;
        std::os::unix::fs::symlink(
            scratch.path("skills/AGENTS.md"),
            scratch.path("skills/linked.md"),
        )
        .map_err(|error| format!("cannot create the symlink: {error}"))?;
        assert_eq!(
            run_error(&command(&scratch, TARGET_UNIX)),
            format!(
                "symlink-escape skills asset: {}",
                scratch.path("skills/linked.md").display()
            )
        );
        fs::remove_file(scratch.path("skills/linked.md"))
            .map_err(|error| format!("cannot remove the symlink: {error}"))?;

        std::os::unix::fs::symlink(scratch.path("locales"), scratch.path("locales-link"))
            .map_err(|error| format!("cannot create the symlink: {error}"))?;
        let mut linked = command(&scratch, TARGET_UNIX);
        linked.locales_root = scratch.path("locales-link");
        assert_eq!(
            run_error(&linked),
            format!(
                "symlink-escape locales asset root: {}",
                scratch.path("locales-link").display()
            )
        );
        assert!(!scratch.path("dist").exists());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn run_rejects_non_utf8_asset_names() -> Result<(), String> {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        let scratch = Scratch::new("non-utf8-asset")?;
        prepare_inputs(&scratch)?;
        let path = scratch
            .path("skills")
            .join(OsStr::from_bytes(b"invalid-\xff.md"));
        fs::write(&path, b"fixture")
            .map_err(|error| format!("cannot write the fixture: {error}"))?;
        let error = run_error(&command(&scratch, TARGET_UNIX));
        assert!(
            error.starts_with("skills asset name is not valid UTF-8:"),
            "unexpected failure message: {error}"
        );
        assert!(!scratch.path("dist").exists());
        Ok(())
    }

    #[test]
    fn validates_versions() {
        assert!(is_valid_version("0.1.0"));
        assert!(is_valid_version("1.0.0-beta.1+exp"));
        assert!(is_valid_version("2026.12.21"));
        assert!(!is_valid_version(""));
        assert!(!is_valid_version("1.0 rc"));
        assert!(!is_valid_version("1.0\nrc"));
        assert!(!is_valid_version("1.0/rc"));
        assert!(!is_valid_version("1.0\\rc"));
        assert!(!is_valid_version(".."));
        assert!(!is_valid_version("../evil"));
        assert!(!is_valid_version("a..b"));
        assert!(!is_valid_version("café"));
    }

    /// Target triple `scripts/install.sh` detects on this host, or
    /// `None` when the installer does not support it.
    #[cfg(unix)]
    fn install_script_target() -> Option<&'static str> {
        match (std::env::consts::OS, std::env::consts::ARCH) {
            ("linux", "x86_64") => Some("x86_64-unknown-linux-gnu"),
            ("linux", "aarch64") => Some("aarch64-unknown-linux-gnu"),
            ("macos", "aarch64") => Some("aarch64-apple-darwin"),
            _ => None,
        }
    }

    /// Builds the `.tar.gz` fixture `scripts/install.sh` installs: one
    /// `hermes` binary, the release document members, and optionally a
    /// bundled `share/hermes/skills/AGENTS.md` asset tree member.
    #[cfg(unix)]
    fn install_script_archive(binary: &[u8], with_assets: bool) -> Result<Vec<u8>, String> {
        let mut members = vec![
            Member {
                name: "hermes".to_owned(),
                mode: 0o755,
                data: binary.to_vec(),
            },
            Member {
                name: "LICENSE".to_owned(),
                mode: 0o644,
                data: LICENSE.to_vec(),
            },
            Member {
                name: "NOTICE".to_owned(),
                mode: 0o644,
                data: NOTICE.to_vec(),
            },
            Member {
                name: "README.md".to_owned(),
                mode: 0o644,
                data: README.to_vec(),
            },
            Member {
                name: "THIRD_PARTY_LICENSES.txt".to_owned(),
                mode: 0o644,
                data: LICENSES.to_vec(),
            },
            Member {
                name: "UPSTREAM_ATTRIBUTION.md".to_owned(),
                mode: 0o644,
                data: UPSTREAM_ATTRIBUTION.to_vec(),
            },
        ];
        if with_assets {
            members.push(Member {
                name: "share/hermes/skills/AGENTS.md".to_owned(),
                mode: 0o644,
                data: SKILLS_AGENTS.to_vec(),
            });
        }
        write_tar_gz(&members)
    }

    /// Writes an offline release directory holding the fixture archive,
    /// the staged SBOM, and their `SHA256SUMS-<target>` rows.
    #[cfg(unix)]
    fn write_install_release(
        scratch: &Scratch,
        target: &str,
        version: &str,
        binary: &[u8],
        with_assets: bool,
    ) -> Result<PathBuf, String> {
        let release = scratch.path("install-release");
        fs::create_dir_all(&release)
            .map_err(|error| format!("cannot create {}: {error}", release.display()))?;
        let archive_name = format!("hermes-{}-{target}.tar.gz", version.trim_start_matches('v'));
        let archive = install_script_archive(binary, with_assets)?;
        fs::write(release.join(&archive_name), &archive)
            .map_err(|error| format!("cannot write the install fixture archive: {error}"))?;
        let sbom_name = format!("sbom-{target}.cdx.json");
        let sums = format!(
            "{}  {}\n{}  {}\n",
            sha256_hex(&archive),
            archive_name,
            sha256_hex(SBOM),
            sbom_name
        );
        fs::write(release.join(format!("SHA256SUMS-{target}")), sums)
            .map_err(|error| format!("cannot write the install fixture sums: {error}"))?;
        fs::write(release.join(&sbom_name), SBOM)
            .map_err(|error| format!("cannot write the install fixture SBOM: {error}"))?;
        Ok(release)
    }

    /// Runs `scripts/install.sh` in offline mode against a fixture
    /// release directory and an install destination.
    #[cfg(unix)]
    fn run_install_script(
        script: &Path,
        release: &Path,
        install: &Path,
        version: &str,
    ) -> Result<std::process::Output, String> {
        run_install_script_with_args(script, release, install, version, &[])
    }

    /// Runs `scripts/install.sh` like [`run_install_script`], appending
    /// `extra_args` (for example `--force`) to the command line.
    #[cfg(unix)]
    fn run_install_script_with_args(
        script: &Path,
        release: &Path,
        install: &Path,
        version: &str,
        extra_args: &[&str],
    ) -> Result<std::process::Output, String> {
        std::process::Command::new("sh")
            .arg(script)
            .arg("--version")
            .arg(version)
            .arg("--offline-dir")
            .arg(release)
            .arg("--dest")
            .arg(install)
            .arg("--unsafe-skip-signature-verify")
            .args(extra_args)
            .output()
            .map_err(|error| format!("cannot run {}: {error}", script.display()))
    }

    /// Renders the installer output for a failed assertion message.
    #[cfg(unix)]
    fn install_script_output(output: &std::process::Output) -> String {
        format!(
            "stdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    }

    #[cfg(unix)]
    #[test]
    fn install_script_validates_assets_before_replacing_an_installation() -> Result<(), String> {
        let Some(target) = install_script_target() else {
            return Ok(());
        };
        let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../scripts/install.sh");
        let scratch = Scratch::new("install-script-assets")?;
        let version = "v1.2.3-alpha";
        let new_binary: &[u8] = b"#!/bin/sh\necho 'new-install-fixture'\n";
        let release = write_install_release(&scratch, target, version, new_binary, true)?;
        let original: &[u8] = b"#!/bin/sh\necho 'Hermes Rust 0.1.0'\n";

        // A symlinked share/hermes destination fails closed before the
        // existing binary is replaced or deleted, even with --force (which
        // also gets the run past the existing-binary overwrite guard).
        let symlink_install = scratch.path("install-symlink");
        fs::create_dir_all(symlink_install.join("share")).map_err(|error| {
            format!("cannot create the symlink fixture share directory: {error}")
        })?;
        fs::write(symlink_install.join("hermes"), original)
            .map_err(|error| format!("cannot write the symlink fixture binary: {error}"))?;
        mark_executable(&symlink_install.join("hermes"))?;
        let symlink_target = scratch.path("asset-target");
        fs::create_dir_all(&symlink_target)
            .map_err(|error| format!("cannot create the asset target: {error}"))?;
        fs::write(symlink_target.join("keep.txt"), b"keep\n")
            .map_err(|error| format!("cannot write the asset target marker: {error}"))?;
        std::os::unix::fs::symlink(&symlink_target, symlink_install.join("share/hermes"))
            .map_err(|error| format!("cannot create the share/hermes symlink: {error}"))?;

        let output = run_install_script_with_args(
            &script,
            &release,
            &symlink_install,
            version,
            &["--force"],
        )?;
        assert!(
            !output.status.success(),
            "install.sh must fail closed on a symlinked share/hermes: {}",
            install_script_output(&output)
        );
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("/share/hermes'"),
            "install.sh must reject the share/hermes symlink itself: {}",
            install_script_output(&output)
        );
        assert_eq!(
            fs::read(symlink_install.join("hermes"))
                .map_err(|error| format!("cannot read the preserved binary: {error}"))?,
            original.to_vec(),
            "the pre-existing binary must be neither replaced nor deleted"
        );
        assert!(
            fs::symlink_metadata(symlink_install.join("share/hermes"))
                .map_err(|error| format!("cannot inspect the share/hermes symlink: {error}"))?
                .file_type()
                .is_symlink(),
            "the share/hermes symlink must be left in place"
        );
        assert_eq!(
            fs::read(symlink_target.join("keep.txt"))
                .map_err(|error| format!("cannot read the asset target marker: {error}"))?,
            b"keep\n".to_vec(),
            "the symlink target must not be modified"
        );

        let upgrade_install = scratch.path("install-upgrade");
        fs::create_dir_all(upgrade_install.join("share/hermes"))
            .map_err(|error| format!("cannot create the upgrade fixture assets: {error}"))?;
        fs::write(upgrade_install.join("hermes"), original)
            .map_err(|error| format!("cannot write the upgrade fixture binary: {error}"))?;
        mark_executable(&upgrade_install.join("hermes"))?;
        fs::write(upgrade_install.join("share/hermes/old.txt"), b"old\n")
            .map_err(|error| format!("cannot write the stale asset: {error}"))?;

        // Without --force, an existing binary is never overwritten and
        // neither install slot is touched.
        let output = run_install_script(&script, &release, &upgrade_install, version)?;
        assert!(
            !output.status.success(),
            "install.sh must refuse to overwrite an existing binary without --force: {}",
            install_script_output(&output)
        );
        assert!(
            String::from_utf8_lossy(&output.stderr)
                .contains("refusing to overwrite the existing 'hermes'"),
            "install.sh must name the overwrite refusal: {}",
            install_script_output(&output)
        );
        assert_eq!(
            fs::read(upgrade_install.join("hermes"))
                .map_err(|error| format!("cannot read the preserved binary: {error}"))?,
            original.to_vec(),
            "a refused install must leave the existing binary untouched"
        );
        assert_eq!(
            fs::read(upgrade_install.join("share/hermes/old.txt"))
                .map_err(|error| format!("cannot read the preserved asset: {error}"))?,
            b"old\n".to_vec(),
            "a refused install must leave the existing asset tree untouched"
        );
        assert!(
            !upgrade_install.join("share/hermes/skills").exists(),
            "a refused install must not stage the bundled asset tree"
        );

        // With --force, replacing an existing installation with bundled
        // assets updates both the binary and the share/hermes tree.
        let output = run_install_script_with_args(
            &script,
            &release,
            &upgrade_install,
            version,
            &["--force"],
        )?;
        assert!(
            output.status.success(),
            "install.sh --force must replace both slots cleanly: {}",
            install_script_output(&output)
        );
        assert_eq!(
            fs::read(upgrade_install.join("hermes"))
                .map_err(|error| format!("cannot read the upgraded binary: {error}"))?,
            new_binary.to_vec(),
            "the binary must be replaced with the new release"
        );
        assert_eq!(
            fs::read(upgrade_install.join("share/hermes/skills/AGENTS.md"))
                .map_err(|error| { format!("cannot read the installed asset: {error}") })?,
            SKILLS_AGENTS.to_vec(),
            "the bundled asset tree must be replaced"
        );
        assert!(
            !upgrade_install.join("share/hermes/old.txt").exists(),
            "the previous asset tree must not leave stale files behind"
        );
        Ok(())
    }
}
