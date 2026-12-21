//! Deterministic release archive packaging for the `hermes` binary.
//!
//! The packager builds the per-target release archive (`.tar.gz` on
//! Unix targets, `.zip` on Windows targets), stages the CycloneDX SBOM
//! under its target-suffixed name, and writes the
//! `SHA256SUMS-<target>` checksum file. Archive members carry fixed
//! metadata — zero mtimes, zero ownership, explicit modes, and the
//! earliest representable DOS timestamp — so identical inputs produce
//! byte-identical archives on every run. Every input fails closed: it
//! must exist as a regular file and must not be a symlink.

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
/// Fixed tar member mtime.
const FIXED_MTIME: u64 = 0;

/// Fully parsed `hermes-xtask package` invocation.
pub(crate) struct PackageCommand {
    /// Path of the release binary built for the target.
    pub(crate) binary: PathBuf,
    /// Path of the generated `sbom.cdx.json`.
    pub(crate) sbom: PathBuf,
    /// Rust target triple.
    pub(crate) target: String,
    /// Workspace release version.
    pub(crate) version: String,
    /// Output directory.
    pub(crate) dist: PathBuf,
    /// Path of the license file.
    pub(crate) license: PathBuf,
    /// Path of the readme file.
    pub(crate) readme: PathBuf,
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
        ("readme", &command.readme),
    ] {
        require_regular_file(label, path)?;
    }

    let windows = command.target.ends_with("-msvc") || command.target.contains("-windows-");
    let binary_name = if windows { "hermes.exe" } else { "hermes" };
    let members = [
        Member::new(binary_name, BINARY_MODE, &command.binary)?,
        Member::new("LICENSE", DOC_MODE, &command.license)?,
        Member::new("README.md", DOC_MODE, &command.readme)?,
    ];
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

    /// Fixture bytes of the readme input.
    const README: &[u8] = b"# hermes\n\nA fixture readme for archive tests.\n";

    /// Fixture bytes of the generated SBOM input.
    const SBOM: &[u8] = b"{\"bomFormat\": \"CycloneDX\", \"specVersion\": \"1.5\"}\n";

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

    /// Writes the four package inputs into the scratch directory.
    fn prepare_inputs(scratch: &Scratch) -> Result<(), String> {
        scratch.write("binary", &binary_fixture())?;
        scratch.write("sbom.cdx.json", SBOM)?;
        scratch.write("LICENSE", LICENSE)?;
        scratch.write("README.md", README)?;
        Ok(())
    }

    /// A fully populated invocation targeting `target`.
    fn command(scratch: &Scratch, target: &str) -> PackageCommand {
        PackageCommand {
            binary: scratch.path("binary"),
            sbom: scratch.path("sbom.cdx.json"),
            target: target.to_owned(),
            version: "0.1.0".to_owned(),
            dist: scratch.path("dist"),
            license: scratch.path("LICENSE"),
            readme: scratch.path("README.md"),
        }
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
        let binary = binary_fixture();
        let expected: [(&str, u32, &[u8]); 3] = [
            ("hermes", 0o755, binary.as_slice()),
            ("LICENSE", 0o644, LICENSE),
            ("README.md", 0o644, README),
        ];
        assert_eq!(rows.len(), expected.len());
        for (row, (name, mode, data)) in rows.iter().zip(expected) {
            assert_eq!(row.path, Path::new(name));
            assert!(row.is_regular);
            assert_eq!(row.mode, mode);
            assert_eq!(row.mtime, 0);
            assert_eq!(row.uid, 0);
            assert_eq!(row.gid, 0);
            assert_eq!(row.data, data);
        }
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
        assert_eq!(bundle.len(), 3);
        let binary = binary_fixture();
        let expected: [(&str, u32, &[u8]); 3] = [
            ("hermes.exe", 0o755, binary.as_slice()),
            ("LICENSE", 0o644, LICENSE),
            ("README.md", 0o644, README),
        ];
        let timestamp = zip_timestamp();
        for (position, (name, mode, data)) in expected.iter().enumerate() {
            let mut member = bundle
                .by_index(position)
                .map_err(|error| format!("cannot open the zip member {position}: {error}"))?;
            let member_name = member
                .name()
                .map_err(|error| format!("invalid zip member name at {position}: {error}"))?;
            assert_eq!(member_name.as_ref(), *name);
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
            ("readme", "absent-README.md"),
        ] {
            let mut invocation = command(&scratch, TARGET_UNIX);
            let missing = scratch.path(name);
            match label {
                "binary" => invocation.binary = missing,
                "sbom" => invocation.sbom = missing,
                "license" => invocation.license = missing,
                _ => invocation.readme = missing,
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
}
