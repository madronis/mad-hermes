//! Self-update manifest checking, strict SemVer downgrade protection, and SHA-256 verified staging.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use hermes_core::{HermesError, HermesResult, ensure_private_dir};
use hermes_security::{PathPolicy, Redactor, SsrfPolicy};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::support::{
    DEFAULT_HTTP_TIMEOUT_SECS, atomic_write_private, enforce_https_download,
    http_get_bounded_with_policy, normalize_sha256_hex,
};

/// Default maximum size of a remote release manifest JSON payload (256 KiB).
pub const DEFAULT_MAX_MANIFEST_BYTES: usize = 256 * 1024;

/// Default maximum size of a downloaded release artifact (64 MiB).
pub const DEFAULT_MAX_ARTIFACT_BYTES: usize = 64 * 1024 * 1024;

/// Domain-separation tag prefixed to every release-manifest Ed25519 signing payload.
pub const MANIFEST_SIGNING_DOMAIN: &[u8] = b"hermes-release-manifest-v1\n";

/// Exact length of an Ed25519 public key in bytes.
const ED25519_PUBLIC_KEY_BYTES: usize = 32;

/// Exact length of an Ed25519 signature in bytes.
const ED25519_SIGNATURE_BYTES: usize = 64;

/// One dot-separated SemVer 2.0 pre-release identifier.
///
/// Purely numeric identifiers compare numerically and sort before any
/// alphanumeric identifier; identifiers containing letters or hyphens
/// compare lexically.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PrereleaseIdentifier {
    /// Identifier consisting only of digits, without leading zeros.
    Numeric(u64),
    /// Identifier containing at least one letter or hyphen.
    Alphanumeric(String),
}

impl PrereleaseIdentifier {
    /// Renders the identifier exactly as it appeared in the version.
    fn render(&self) -> String {
        match self {
            Self::Numeric(value) => value.to_string(),
            Self::Alphanumeric(raw) => raw.clone(),
        }
    }
}

/// Full SemVer 2.0 version: `major.minor.patch[-prerelease][+build]`.
///
/// Pre-release identifiers follow SemVer 2.0: one or more dot-separated
/// identifiers (`1.2.3-alpha`, `1.2.3-rc1`, `1.2.3-rc.1`), each
/// non-empty `[0-9A-Za-z-]`, with purely numeric identifiers carrying
/// no leading zeros. Empty identifiers (`1.2.3-`, `1.2.3-rc..1`),
/// leading-zero numeric identifiers (`1.2.3-01`, `1.2.3-rc.01`), and
/// invalid characters are rejected. Build metadata is parsed and
/// displayed but ignored for ordering and equality, per SemVer 2.0. A
/// version without a pre-release outranks every pre-release of the same
/// `major.minor.patch`, so `0.1.0` never "upgrades" to `0.1.0-rc.1`.
#[derive(Debug, Clone, Eq)]
pub struct SemVer {
    /// Major version component (breaking changes).
    pub major: u64,
    /// Minor version component (backward-compatible additions).
    pub minor: u64,
    /// Patch version component (backward-compatible fixes).
    pub patch: u64,
    /// Dot-separated pre-release identifiers; empty for a final release.
    pub pre_release: Vec<PrereleaseIdentifier>,
    /// Dot-separated build metadata identifiers; ignored for precedence.
    pub build: Option<String>,
}

impl SemVer {
    /// Construct a [`SemVer`] from explicit numeric components: a final
    /// release without pre-release identifiers or build metadata.
    pub const fn new(major: u64, minor: u64, patch: u64) -> Self {
        Self {
            major,
            minor,
            patch,
            pre_release: Vec::new(),
            build: None,
        }
    }

    /// Strictly parse a full SemVer 2.0 version string:
    /// `major.minor.patch[-prerelease][+build]`.
    ///
    /// Rejects leading zeros on multi-digit numeric components (both in
    /// the version triple and in numeric pre-release identifiers),
    /// missing or extra segments, whitespace, signs, empty pre-release
    /// or build identifiers (`1.2.3-`, `1.2.3-rc..1`), and invalid
    /// pre-release characters. Both single-identifier (`1.2.3-rc1`) and
    /// dotted (`1.2.3-rc.1`) pre-releases are valid SemVer 2.0.
    pub fn parse(raw: &str) -> HermesResult<Self> {
        let (core, build) = match raw.split_once('+') {
            Some((core, build)) => (core, Some(validate_build(build, raw)?)),
            None => (raw, None),
        };
        let (triple, pre_release) = match core.split_once('-') {
            Some((triple, pre_release)) => (triple, parse_prerelease(pre_release, raw)?),
            None => (core, Vec::new()),
        };
        let (major, minor, patch) = parse_triple(triple, raw)?;
        Ok(Self {
            major,
            minor,
            patch,
            pre_release,
            build,
        })
    }

    /// Parse a release tag that may optionally carry a single leading `v` prefix (e.g. `v1.2.3`, `v0.1.0-rc.1`).
    pub fn parse_tag(raw: &str) -> HermesResult<Self> {
        let stripped = raw.strip_prefix('v').unwrap_or(raw);
        Self::parse(stripped)
    }
}

/// Parses the `major.minor.patch` triple: exactly three all-digit
/// components without leading zeros.
fn parse_triple(triple: &str, full: &str) -> HermesResult<(u64, u64, u64)> {
    let mut parts = triple.split('.');
    let major = parts.next().unwrap_or_default();
    let minor = parts.next().unwrap_or_default();
    let patch = parts.next().unwrap_or_default();
    if parts.next().is_some() {
        return Err(invalid_semver(full));
    }
    Ok((
        parse_semver_component(major, full)?,
        parse_semver_component(minor, full)?,
        parse_semver_component(patch, full)?,
    ))
}

/// Parses one dot-separated pre-release identifier list. SemVer 2.0
/// requires one or more identifiers, so a single identifier (`rc1`) is
/// valid while an empty list (from a bare trailing `-`) is rejected;
/// each identifier is validated separately.
fn parse_prerelease(pre_release: &str, full: &str) -> HermesResult<Vec<PrereleaseIdentifier>> {
    let identifiers: Vec<&str> = pre_release.split('.').collect();
    if identifiers.is_empty() {
        return Err(invalid_semver(full));
    }
    identifiers
        .iter()
        .map(|identifier| parse_prerelease_identifier(identifier, full))
        .collect()
}

/// Parses one pre-release identifier into its numeric or alphanumeric
/// form: non-empty `[0-9A-Za-z-]`, with purely numeric identifiers
/// carrying no leading zeros.
fn parse_prerelease_identifier(identifier: &str, full: &str) -> HermesResult<PrereleaseIdentifier> {
    if identifier.is_empty()
        || !identifier
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
    {
        return Err(invalid_semver(full));
    }
    if identifier.bytes().all(|byte| byte.is_ascii_digit()) {
        if identifier.len() > 1 && identifier.starts_with('0') {
            return Err(invalid_semver(full));
        }
        return identifier
            .parse::<u64>()
            .map(PrereleaseIdentifier::Numeric)
            .map_err(|_| invalid_semver(full));
    }
    Ok(PrereleaseIdentifier::Alphanumeric(identifier.to_owned()))
}

/// Validates a dot-separated build metadata segment: at least one
/// non-empty `[0-9A-Za-z-]` identifier. Leading zeros are allowed per
/// SemVer 2.0 and build metadata is ignored for precedence.
fn validate_build(build: &str, full: &str) -> HermesResult<String> {
    if build.is_empty()
        || !build.split('.').all(|identifier| {
            !identifier.is_empty()
                && identifier
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        })
    {
        return Err(invalid_semver(full));
    }
    Ok(build.to_owned())
}

fn parse_semver_component(segment: &str, full: &str) -> HermesResult<u64> {
    if segment.is_empty() || !segment.bytes().all(|b| b.is_ascii_digit()) {
        return Err(invalid_semver(full));
    }
    if segment.len() > 1 && segment.starts_with('0') {
        return Err(invalid_semver(full));
    }
    segment.parse::<u64>().map_err(|_| invalid_semver(full))
}

fn invalid_semver(raw: &str) -> HermesError {
    HermesError::Validation(format!(
        "invalid semantic version '{raw}': expected major.minor.patch with an optional pre-release"
    ))
}

/// SemVer 2.0 precedence for pre-release identifier lists: a missing
/// pre-release outranks any pre-release; identifiers compare left to
/// right, numerically when both are numeric (numeric sorts before
/// alphanumeric), lexically otherwise; a longer identifier list wins
/// when every shared position is equal. Build metadata is ignored.
fn compare_pre_release(left: &[PrereleaseIdentifier], right: &[PrereleaseIdentifier]) -> Ordering {
    match (left.is_empty(), right.is_empty()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            for (left_identifier, right_identifier) in left.iter().zip(right.iter()) {
                let ordering = match (left_identifier, right_identifier) {
                    (
                        PrereleaseIdentifier::Numeric(left_value),
                        PrereleaseIdentifier::Numeric(right_value),
                    ) => left_value.cmp(right_value),
                    (PrereleaseIdentifier::Numeric(_), PrereleaseIdentifier::Alphanumeric(_)) => {
                        Ordering::Less
                    }
                    (PrereleaseIdentifier::Alphanumeric(_), PrereleaseIdentifier::Numeric(_)) => {
                        Ordering::Greater
                    }
                    (
                        PrereleaseIdentifier::Alphanumeric(left_raw),
                        PrereleaseIdentifier::Alphanumeric(right_raw),
                    ) => left_raw.cmp(right_raw),
                };
                if ordering != Ordering::Equal {
                    return ordering;
                }
            }
            left.len().cmp(&right.len())
        }
    }
}

/// Equality ignores build metadata, matching SemVer 2.0 precedence.
impl PartialEq for SemVer {
    fn eq(&self, other: &Self) -> bool {
        self.major == other.major
            && self.minor == other.minor
            && self.patch == other.patch
            && self.pre_release == other.pre_release
    }
}

/// Ordering implements SemVer 2.0 precedence and ignores build metadata.
impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        self.major
            .cmp(&other.major)
            .then_with(|| self.minor.cmp(&other.minor))
            .then_with(|| self.patch.cmp(&other.patch))
            .then_with(|| compare_pre_release(&self.pre_release, &other.pre_release))
    }
}

/// Hashing ignores build metadata so it stays consistent with
/// [`PartialEq`].
impl Hash for SemVer {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.major.hash(state);
        self.minor.hash(state);
        self.patch.hash(state);
        self.pre_release.hash(state);
    }
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)?;
        if !self.pre_release.is_empty() {
            write!(f, "-")?;
            for (position, identifier) in self.pre_release.iter().enumerate() {
                if position > 0 {
                    write!(f, ".")?;
                }
                write!(f, "{}", identifier.render())?;
            }
        }
        if let Some(build) = &self.build {
            write!(f, "+{build}")?;
        }
        Ok(())
    }
}

impl FromStr for SemVer {
    type Err = HermesError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl Serialize for SemVer {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for SemVer {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::parse(&raw).map_err(serde::de::Error::custom)
    }
}

/// Release metadata published at the update manifest endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseManifest {
    /// Strict semantic version of this release.
    pub version: SemVer,
    /// Expected 64-character hex SHA-256 digest of the release artifact.
    pub sha256: String,
    /// Direct HTTP(S) download URL of the release artifact (SSRF-validated).
    pub download_url: String,
    /// Human-readable release notes.
    #[serde(default)]
    pub notes: String,
    /// Optional 128-character hex-encoded 64-byte Ed25519 signature over
    /// [`canonical_signing_payload`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature_ed25519: Option<String>,
}

/// Maximum number of lines accepted in a `SHA256SUMS` release manifest.
///
/// Release events carry a few dozen assets; a larger document is
/// treated as malformed instead of being parsed unboundedly.
const MAX_SHA256SUMS_LINES: usize = 1024;

/// Maximum byte length of one `SHA256SUMS` line.
const MAX_SHA256SUMS_LINE_BYTES: usize = 4096;

impl ReleaseManifest {
    /// Build a [`ReleaseManifest`] from a `SHA256SUMS` document for one
    /// release tag and target, exactly as published by the release
    /// workflow.
    ///
    /// The archive entry for `target` must be listed with a valid SHA-256
    /// digest, and the download URL is `<releases_base>/<tag>/<archive>`,
    /// matching the GitHub Releases layout. Fails closed on malformed
    /// manifests, missing target entries, and invalid digests.
    pub fn from_sha256_sums(
        raw_sums: &str,
        tag: &str,
        target: &str,
        releases_base: &str,
    ) -> HermesResult<Self> {
        let sums = parse_sha256_sums(raw_sums)?;
        let version = SemVer::parse_tag(tag)?;
        let archive = release_archive_name(&version, target)?;
        Self::from_release_assets(&version, tag, &archive, &sums, releases_base)
    }

    /// Shared fail-closed construction from resolved archive metadata:
    /// the archive must be listed, its digest must normalize, and the
    /// constructed download URL must be HTTPS.
    fn from_release_assets(
        version: &SemVer,
        tag: &str,
        archive: &str,
        sums: &BTreeMap<String, String>,
        releases_base: &str,
    ) -> HermesResult<Self> {
        let sha256 = sums.get(archive).ok_or_else(|| {
            HermesError::Security(format!("release manifest does not list '{archive}'"))
        })?;
        let sha256 = normalize_sha256_hex(sha256)?;
        let base = releases_base.trim().trim_end_matches('/');
        if base.is_empty() {
            return Err(HermesError::Validation(
                "the releases base URL must not be empty".to_owned(),
            ));
        }
        let download_url = format!("{base}/{tag}/{archive}");
        enforce_https_download(&download_url, true)?;
        Ok(Self {
            version: version.clone(),
            sha256,
            download_url,
            notes: String::new(),
            signature_ed25519: None,
        })
    }
}

/// Parse a `SHA256SUMS` release manifest — the exact format the release
/// workflow publishes: one `<64-hex>  <file>` line per asset, with an
/// optional `*` binary-mode marker before the file name (as written by
/// `shasum`).
///
/// Fails closed on malformed manifests: lines without exactly two
/// whitespace-separated fields, digests that are not 64 hexadecimal
/// characters, duplicate file names, unsafe file names (`/`, `\`, `.`,
/// `..`), blank-only documents, and oversized lines or documents are
/// all rejected. Blank lines are tolerated. Digests are returned
/// normalized to lowercase, keyed by file name.
pub fn parse_sha256_sums(raw: &str) -> HermesResult<BTreeMap<String, String>> {
    let mut entries = BTreeMap::new();
    for (index, line) in raw.lines().enumerate() {
        let line_number = index.saturating_add(1);
        if line.len() > MAX_SHA256SUMS_LINE_BYTES {
            return Err(HermesError::Security(format!(
                "SHA256SUMS line {line_number} exceeds {MAX_SHA256SUMS_LINE_BYTES} bytes"
            )));
        }
        if line_number > MAX_SHA256SUMS_LINES {
            return Err(HermesError::Security(format!(
                "SHA256SUMS manifest exceeds {MAX_SHA256SUMS_LINES} lines"
            )));
        }
        if line.trim().is_empty() {
            continue;
        }
        let mut fields = line.split_whitespace();
        let (Some(digest), Some(name), None) = (fields.next(), fields.next(), fields.next()) else {
            return Err(HermesError::Security(format!(
                "malformed SHA256SUMS line {line_number}"
            )));
        };
        let name = name.strip_prefix('*').unwrap_or(name);
        if name.is_empty()
            || name == "."
            || name == ".."
            || name.contains('/')
            || name.contains('\\')
        {
            return Err(HermesError::Security(format!(
                "SHA256SUMS entry '{name}' has an unsafe file name"
            )));
        }
        let digest = normalize_sha256_hex(digest)?;
        if entries.insert(name.to_owned(), digest).is_some() {
            return Err(HermesError::Security(format!(
                "SHA256SUMS lists '{name}' more than once"
            )));
        }
    }
    if entries.is_empty() {
        return Err(HermesError::Security(
            "SHA256SUMS manifest lists no assets".to_owned(),
        ));
    }
    Ok(entries)
}

/// One asset record of the `RELEASE-MANIFEST.json` document written by
/// the release pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReleaseAssetRecord {
    /// File name of the asset inside the release.
    pub name: String,
    /// Lowercase SHA-256 digest of the asset bytes.
    pub sha256: String,
    /// Size of the asset in bytes.
    pub bytes: u64,
}

/// Parsed `RELEASE-MANIFEST.json` document emitted by the release
/// pipeline: the release tag, commit, reproducible timestamp, and the
/// hashed asset set.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReleaseManifestDocument {
    /// Release tag (`vX.Y.Z`).
    pub tag: String,
    /// Commit the release was built from.
    pub commit_sha: String,
    /// Reproducible build timestamp (unix seconds).
    pub source_date_epoch: u64,
    /// Hashed release assets.
    pub assets: Vec<ReleaseAssetRecord>,
}

impl ReleaseManifestDocument {
    /// Parse a `RELEASE-MANIFEST.json` document, failing closed on
    /// malformed JSON, unknown fields, an empty tag or commit, an empty
    /// asset set, invalid SHA-256 digests, and unsafe or duplicate asset
    /// names.
    pub fn parse(raw: &[u8]) -> HermesResult<Self> {
        let document: Self = serde_json::from_slice(raw).map_err(|error| {
            HermesError::Security(format!("malformed release manifest document: {error}"))
        })?;
        if document.tag.trim().is_empty() || document.commit_sha.trim().is_empty() {
            return Err(HermesError::Security(
                "release manifest document has an empty tag or commit".to_owned(),
            ));
        }
        if document.assets.is_empty() {
            return Err(HermesError::Security(
                "release manifest document lists no assets".to_owned(),
            ));
        }
        let mut names = BTreeSet::new();
        for asset in &document.assets {
            if asset.name.is_empty()
                || asset.name == "."
                || asset.name == ".."
                || asset.name.contains('/')
                || asset.name.contains('\\')
            {
                return Err(HermesError::Security(format!(
                    "release manifest document asset '{}' has an unsafe file name",
                    asset.name
                )));
            }
            normalize_sha256_hex(&asset.sha256)?;
            if !names.insert(asset.name.as_str()) {
                return Err(HermesError::Security(format!(
                    "release manifest document lists '{}' more than once",
                    asset.name
                )));
            }
        }
        Ok(document)
    }

    /// Build a [`ReleaseManifest`] for one target from this document,
    /// failing closed when the target's archive entry is missing or
    /// carries an invalid digest.
    pub fn release_manifest(
        &self,
        target: &str,
        releases_base: &str,
    ) -> HermesResult<ReleaseManifest> {
        let version = SemVer::parse_tag(&self.tag)?;
        let archive = release_archive_name(&version, target)?;
        let sums: BTreeMap<String, String> = self
            .assets
            .iter()
            .map(|asset| (asset.name.clone(), asset.sha256.clone()))
            .collect();
        ReleaseManifest::from_release_assets(&version, &self.tag, &archive, &sums, releases_base)
    }
}

/// Validates a Rust target triple for embedding in a release asset
/// name: non-empty, ASCII alphanumeric plus `-`/`_`/`.` only, and no
/// `..`, so a target can never traverse out of the asset name.
fn validate_release_target(target: &str) -> HermesResult<()> {
    if target.is_empty()
        || !target.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_' || byte == b'.'
        })
        || target.contains("..")
    {
        return Err(HermesError::Validation(format!(
            "invalid release target '{target}'"
        )));
    }
    Ok(())
}

/// Whether `target` selects the Windows zip archive format.
fn is_windows_target(target: &str) -> bool {
    target.ends_with("-msvc") || target.contains("-windows-")
}

/// Asset name of the release archive for `version` on `target`, matching
/// the names the release packager emits:
/// `hermes-<version>-<target>.tar.gz` on Unix targets and
/// `hermes-<version>-<target>.zip` on Windows targets.
pub fn release_archive_name(version: &SemVer, target: &str) -> HermesResult<String> {
    validate_release_target(target)?;
    let extension = if is_windows_target(target) {
        "zip"
    } else {
        "tar.gz"
    };
    Ok(format!("hermes-{version}-{target}.{extension}"))
}

/// Trust outcome for a release manifest evaluated by [`UpdateChecker::verify_manifest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignatureStatus {
    /// The manifest signature was verified against the configured trusted key.
    Verified,
    /// No trusted key was configured and signature verification was not required.
    Unsigned,
}

/// Append an 8-byte big-endian length prefix followed by the exact field bytes.
fn push_length_prefixed(payload: &mut Vec<u8>, field: &[u8]) {
    let length = u64::try_from(field.len()).unwrap_or(u64::MAX);
    payload.extend_from_slice(&length.to_be_bytes());
    payload.extend_from_slice(field);
}

/// Build the canonical, domain-separated payload covered by an Ed25519 release signature.
///
/// The exact byte format is:
///
/// 1. the ASCII domain tag [`MANIFEST_SIGNING_DOMAIN`] (`hermes-release-manifest-v1\n`);
/// 2. the canonical `major.minor.patch` version string, prefixed by its 8-byte big-endian length;
/// 3. the exact `download_url` UTF-8 bytes, prefixed by their 8-byte big-endian length;
/// 4. the normalized lowercase 64-character hex `sha256` digest, prefixed by its 8-byte
///    big-endian length.
///
/// Release notes, signatures, and unrelated metadata are intentionally excluded so the
/// three security-critical fields are bound together under a dedicated domain tag.
pub fn canonical_signing_payload(manifest: &ReleaseManifest) -> Vec<u8> {
    let version = manifest.version.to_string();
    let sha256 = manifest.sha256.trim().to_ascii_lowercase();
    let mut payload = Vec::new();
    payload.extend_from_slice(MANIFEST_SIGNING_DOMAIN);
    push_length_prefixed(&mut payload, version.as_bytes());
    push_length_prefixed(&mut payload, manifest.download_url.as_bytes());
    push_length_prefixed(&mut payload, sha256.as_bytes());
    payload
}

/// Decode exactly `N` bytes from a strict, fixed-length hexadecimal string.
fn parse_fixed_hex<const N: usize>(raw: &str, label: &str) -> HermesResult<[u8; N]> {
    let expected_chars = N.saturating_mul(2);
    if raw.len() != expected_chars || !raw.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(HermesError::Security(format!(
            "{label} must be a {expected_chars}-character hex string"
        )));
    }
    let decoded = hex::decode(raw).map_err(|_| {
        HermesError::Security(format!("{label} must contain only hexadecimal characters"))
    })?;
    let bytes: [u8; N] = decoded
        .try_into()
        .map_err(|_| HermesError::Security(format!("{label} must decode to exactly {N} bytes")))?;
    Ok(bytes)
}

/// Parse a trusted Ed25519 public key from exactly 64 hexadecimal characters.
///
/// Whitespace, prefixes, separators, and any other non-hex characters are rejected.
pub fn parse_ed25519_public_key_hex(raw: &str) -> HermesResult<[u8; ED25519_PUBLIC_KEY_BYTES]> {
    parse_fixed_hex(raw, "trusted Ed25519 public key")
}

/// Verify the manifest's Ed25519 signature over [`canonical_signing_payload`].
///
/// Fails closed with [`HermesError::Security`] when the signature is missing,
/// malformed, or does not verify against `public_key`.
pub fn verify_manifest_signature(
    manifest: &ReleaseManifest,
    public_key: &[u8; ED25519_PUBLIC_KEY_BYTES],
) -> HermesResult<()> {
    let signature_hex = manifest.signature_ed25519.as_deref().ok_or_else(|| {
        HermesError::Security(
            "release manifest is missing signature_ed25519; refusing unsigned update".to_owned(),
        )
    })?;
    let signature = parse_fixed_hex::<ED25519_SIGNATURE_BYTES>(
        signature_hex,
        "release manifest Ed25519 signature",
    )?;
    let payload = canonical_signing_payload(manifest);
    ring::signature::UnparsedPublicKey::new(&ring::signature::ED25519, public_key.as_slice())
        .verify(payload.as_slice(), signature.as_slice())
        .map_err(|_| {
            HermesError::Security(
                "release manifest Ed25519 signature verification failed".to_owned(),
            )
        })
}

/// Outcome of evaluating a release manifest or verifying a downloaded artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum UpdateDecision {
    /// The installed version already matches the advertised release.
    UpToDate {
        /// Currently installed version.
        current: SemVer,
        /// Latest version advertised by the manifest.
        latest: SemVer,
    },
    /// A valid update (or explicitly authorized downgrade) is available to stage.
    Available {
        /// Currently installed version.
        current: SemVer,
        /// Validated release manifest ready for download.
        release: ReleaseManifest,
    },
    /// The manifest version is lower than the current version and downgrades are disabled.
    BlockedDowngrade {
        /// Currently installed version.
        current: SemVer,
        /// Lower candidate version rejected by the downgrade guard.
        candidate: SemVer,
    },
    /// The downloaded artifact's SHA-256 digest did not match the release manifest.
    DigestMismatch {
        /// Expected normalized SHA-256 digest from the manifest.
        expected: String,
        /// Actual computed SHA-256 digest of the downloaded bytes.
        actual: String,
    },
}

/// Metadata for a verified release artifact atomically staged on disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedUpdate {
    /// Version of the staged release artifact.
    pub version: SemVer,
    /// Verified lowercase hex SHA-256 digest of the staged file.
    pub sha256: String,
    /// Confined path to the staged artifact file.
    pub staged_path: PathBuf,
    /// Exact byte size written.
    pub bytes_written: usize,
}

/// Result returned by [`UpdateChecker::download_and_stage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageOutcome {
    /// Artifact passed downgrade and SHA-256 checks and was atomically staged on disk.
    Staged(StagedUpdate),
    /// Staging was skipped or refused due to an [`UpdateDecision`] (e.g. downgrade or digest mismatch).
    Decision(UpdateDecision),
}

/// SSRF-guarded release update checker with strict downgrade protection and digest verification.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct UpdateChecker {
    current_version: SemVer,
    manifest_url: String,
    allow_downgrade: bool,
    allow_private: bool,
    require_https_downloads: bool,
    max_manifest_bytes: usize,
    max_artifact_bytes: usize,
    timeout_secs: u64,
    trusted_public_key: Option<[u8; ED25519_PUBLIC_KEY_BYTES]>,
    require_signature: bool,
}

impl UpdateChecker {
    /// Construct an update checker anchored at `current_version` and `manifest_url`.
    ///
    /// Defaults to `allow_downgrade = false`, `require_https_downloads = true`,
    /// `require_signature = true`, and strict public-only SSRF validation. Callers must
    /// explicitly use [`Self::with_require_signature`] with `false` to accept unsigned manifests.
    pub fn new(current_version: SemVer, manifest_url: impl Into<String>) -> Self {
        Self {
            current_version,
            manifest_url: manifest_url.into(),
            allow_downgrade: false,
            allow_private: false,
            require_https_downloads: true,
            max_manifest_bytes: DEFAULT_MAX_MANIFEST_BYTES,
            max_artifact_bytes: DEFAULT_MAX_ARTIFACT_BYTES,
            timeout_secs: DEFAULT_HTTP_TIMEOUT_SECS,
            trusted_public_key: None,
            require_signature: true,
        }
    }

    /// Configure a trusted Ed25519 public key and require valid manifest signatures.
    ///
    /// Once a key is configured, every manifest is verified against it regardless of
    /// [`Self::with_require_signature`], and missing or invalid signatures fail closed.
    pub const fn with_trusted_public_key(mut self, key: [u8; ED25519_PUBLIC_KEY_BYTES]) -> Self {
        self.trusted_public_key = Some(key);
        self.require_signature = true;
        self
    }

    /// Explicitly require or permit unsigned manifests when no trusted key is configured.
    ///
    /// Signatures are required by default; pass `false` to deliberately accept unsigned manifests.
    /// A configured trusted key still requires a valid signature when this is `false`.
    pub const fn with_require_signature(mut self, require: bool) -> Self {
        self.require_signature = require;
        self
    }

    /// Explicitly allow or forbid installing versions lower than `current_version`.
    pub const fn with_allow_downgrade(mut self, allow_downgrade: bool) -> Self {
        self.allow_downgrade = allow_downgrade;
        self
    }

    /// Allow or forbid private/loopback network destinations (for loopback tests only).
    pub const fn with_allow_private(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Require HTTPS downloads except for explicitly permitted loopback mirrors.
    pub const fn with_require_https_downloads(mut self, required: bool) -> Self {
        self.require_https_downloads = required;
        self
    }

    /// Override the maximum allowed download size for release artifacts.
    pub const fn with_max_artifact_bytes(mut self, max_bytes: usize) -> Self {
        self.max_artifact_bytes = max_bytes;
        self
    }

    /// Return the currently installed semantic version.
    pub fn current_version(&self) -> SemVer {
        self.current_version.clone()
    }

    /// Return whether downgrades are currently permitted.
    pub const fn allow_downgrade(&self) -> bool {
        self.allow_downgrade
    }

    /// Return whether a trusted Ed25519 public key is configured.
    pub const fn has_trusted_public_key(&self) -> bool {
        self.trusted_public_key.is_some()
    }

    /// Return whether signature verification is mandatory.
    pub const fn require_signature(&self) -> bool {
        self.require_signature
    }

    /// Fail closed when signature verification is required without a trusted key.
    fn ensure_signature_configuration(&self) -> HermesResult<()> {
        if self.require_signature && self.trusted_public_key.is_none() {
            return Err(HermesError::Config(
                "update signature verification required but no trusted Ed25519 public key configured"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Apply the configured trust policy to `manifest`.
    ///
    /// A configured trusted key always verifies `manifest.signature_ed25519`, even after
    /// [`Self::with_require_signature`] is called with `false`. Without a configured key, a manifest
    /// is accepted as [`SignatureStatus::Unsigned`] only when signatures are not required.
    pub fn verify_manifest(&self, manifest: &ReleaseManifest) -> HermesResult<SignatureStatus> {
        self.ensure_signature_configuration()?;
        if let Some(public_key) = self.trusted_public_key.as_ref() {
            verify_manifest_signature(manifest, public_key)?;
            Ok(SignatureStatus::Verified)
        } else {
            Ok(SignatureStatus::Unsigned)
        }
    }

    /// Pure version-comparison policy implementing the downgrade guard.
    ///
    /// This method intentionally does not evaluate signatures; call [`Self::verify_manifest`]
    /// before approving a manifest.
    pub fn evaluate_manifest(&self, manifest: &ReleaseManifest) -> UpdateDecision {
        if manifest.version == self.current_version {
            UpdateDecision::UpToDate {
                current: self.current_version.clone(),
                latest: manifest.version.clone(),
            }
        } else if manifest.version > self.current_version || self.allow_downgrade {
            UpdateDecision::Available {
                current: self.current_version.clone(),
                release: manifest.clone(),
            }
        } else {
            UpdateDecision::BlockedDowngrade {
                current: self.current_version.clone(),
                candidate: manifest.version.clone(),
            }
        }
    }

    /// Fetch and validate the remote release manifest, returning its signature status and the
    /// [`UpdateDecision`].
    ///
    /// Signature verification is enforced before any download URL or SSRF validation so an
    /// unauthenticated manifest cannot trigger outbound URL or DNS activity, and before a
    /// manifest can be approved as an update.
    pub async fn check_with_signature_status(
        &self,
    ) -> HermesResult<(SignatureStatus, UpdateDecision)> {
        self.ensure_signature_configuration()?;
        let bytes = http_get_bounded_with_policy(
            &self.manifest_url,
            self.allow_private,
            self.timeout_secs,
            self.max_manifest_bytes,
            self.require_https_downloads,
        )
        .await?;
        let mut manifest: ReleaseManifest = serde_json::from_slice(&bytes)?;
        manifest.sha256 = normalize_sha256_hex(&manifest.sha256)?;
        // Verify the signature before any download URL or SSRF validation so an unauthenticated
        // manifest cannot trigger URL policy checks or DNS resolution of attacker-chosen hosts.
        let signature_status = self.verify_manifest(&manifest)?;
        enforce_https_download(&manifest.download_url, self.require_https_downloads)?;
        let _ = SsrfPolicy::validate_url(&manifest.download_url, self.allow_private)?;
        Ok((signature_status, self.evaluate_manifest(&manifest)))
    }

    /// Fetch and validate the remote release manifest and return the [`UpdateDecision`].
    pub async fn check(&self) -> HermesResult<UpdateDecision> {
        let (_, decision) = self.check_with_signature_status().await?;
        Ok(decision)
    }

    /// Verify the manifest signature, then download a candidate release artifact, enforce the
    /// downgrade guard, verify its SHA-256 digest in constant time, and atomically stage the
    /// verified binary inside `staging_dir`.
    ///
    /// Signature verification happens before version evaluation, any network request, or any
    /// disk write, so an unsigned or tampered manifest is rejected before the artifact is
    /// fetched. Writes nothing to disk when signature verification fails, the downgrade guard
    /// triggers, or the digest mismatches.
    pub async fn stage_update(
        &self,
        manifest: &ReleaseManifest,
        staging_dir: &Path,
    ) -> HermesResult<StageOutcome> {
        self.verify_manifest(manifest)?;
        let decision = self.evaluate_manifest(manifest);
        match decision {
            UpdateDecision::BlockedDowngrade { .. } | UpdateDecision::UpToDate { .. } => {
                return Ok(StageOutcome::Decision(decision));
            }
            UpdateDecision::Available { .. } | UpdateDecision::DigestMismatch { .. } => {}
        }

        let expected_sha = normalize_sha256_hex(&manifest.sha256)?;
        let artifact_bytes = http_get_bounded_with_policy(
            &manifest.download_url,
            self.allow_private,
            self.timeout_secs,
            self.max_artifact_bytes,
            self.require_https_downloads,
        )
        .await?;

        let actual_sha = Redactor::sha256_hex(&artifact_bytes);
        if !Redactor::constant_time_eq(actual_sha.as_bytes(), expected_sha.as_bytes()) {
            return Ok(StageOutcome::Decision(UpdateDecision::DigestMismatch {
                expected: expected_sha,
                actual: actual_sha,
            }));
        }

        ensure_private_dir(staging_dir)?;
        let policy = PathPolicy::new(staging_dir)?;
        let file_name = format!("hermes-{}.bin", manifest.version);
        let staged_path = policy.check_write(Path::new(&file_name))?;
        atomic_write_private(&staged_path, &artifact_bytes)?;

        Ok(StageOutcome::Staged(StagedUpdate {
            version: manifest.version.clone(),
            sha256: actual_sha,
            staged_path,
            bytes_written: artifact_bytes.len(),
        }))
    }

    /// Backward-compatible alias for [`Self::stage_update`].
    pub async fn download_and_stage(
        &self,
        manifest: &ReleaseManifest,
        staging_dir: &Path,
    ) -> HermesResult<StageOutcome> {
        self.stage_update(manifest, staging_dir).await
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::Json;
    use axum::Router;
    use axum::routing::get;
    use ring::signature::Ed25519KeyPair;
    use tempfile::tempdir;

    use super::*;

    const TEST_SEED: [u8; 32] = [0x42; 32];

    fn test_keypair() -> Ed25519KeyPair {
        Ed25519KeyPair::from_seed_unchecked(&TEST_SEED).unwrap()
    }

    fn public_key_bytes(keypair: &Ed25519KeyPair) -> [u8; ED25519_PUBLIC_KEY_BYTES] {
        let mut key = [0u8; ED25519_PUBLIC_KEY_BYTES];
        key.copy_from_slice(
            <Ed25519KeyPair as ring::signature::KeyPair>::public_key(keypair).as_ref(),
        );
        key
    }

    fn sign_manifest(manifest: &mut ReleaseManifest, keypair: &Ed25519KeyPair) {
        let signature = keypair.sign(&canonical_signing_payload(manifest));
        manifest.signature_ed25519 = Some(hex::encode(signature.as_ref()));
    }

    fn sample_manifest(download_url: impl Into<String>) -> ReleaseManifest {
        ReleaseManifest {
            version: SemVer::new(9, 9, 9),
            sha256: "a".repeat(64),
            download_url: download_url.into(),
            notes: "Signed release fixtures".to_owned(),
            signature_ed25519: None,
        }
    }

    async fn serve_counting_artifact(counter: Arc<AtomicUsize>, body: Vec<u8>) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new().route(
            "/artifact.bin",
            get(move || {
                let counter = Arc::clone(&counter);
                let body = body.clone();
                async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    body
                }
            }),
        );
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        base
    }

    #[tokio::test]
    async fn updater_requires_https_by_default_and_allows_opt_out() {
        let checker = UpdateChecker::new(SemVer::new(1, 0, 0), "http://192.0.2.10/release.json")
            .with_require_signature(false);
        assert!(checker.require_https_downloads);
        let err = checker.check().await.unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(msg) if msg.contains("non-https") && msg.contains("require_https_downloads")),
            "{err:?}"
        );

        let opted_out = checker.with_require_https_downloads(false);
        assert!(!opted_out.require_https_downloads);
    }

    #[test]
    fn canonical_signing_payload_is_domain_separated_and_length_prefixed() {
        let manifest = ReleaseManifest {
            version: SemVer::new(1, 2, 3),
            sha256: "AB".repeat(32),
            download_url: "https://releases.example.invalid/hermes-1.2.3".to_owned(),
            notes: "ignored metadata".to_owned(),
            signature_ed25519: None,
        };
        let payload = canonical_signing_payload(&manifest);
        let lowercase_sha = "ab".repeat(32);
        let fields = [
            "1.2.3",
            "https://releases.example.invalid/hermes-1.2.3",
            lowercase_sha.as_str(),
        ];
        let mut expected = MANIFEST_SIGNING_DOMAIN.to_vec();
        for field in fields {
            expected.extend_from_slice(&u64::try_from(field.len()).unwrap().to_be_bytes());
            expected.extend_from_slice(field.as_bytes());
        }
        assert_eq!(payload, expected);
        assert!(payload.starts_with(b"hermes-release-manifest-v1\n"));

        let mut changed_notes = manifest.clone();
        changed_notes.notes = "different metadata".to_owned();
        assert_eq!(canonical_signing_payload(&changed_notes), payload);

        let mut changed_signature = manifest;
        changed_signature.signature_ed25519 = Some("00".repeat(ED25519_SIGNATURE_BYTES));
        assert_eq!(canonical_signing_payload(&changed_signature), payload);
    }

    #[test]
    fn unsigned_manifest_json_remains_backward_compatible() {
        let manifest = sample_manifest("https://releases.example.invalid/hermes-9.9.9");
        let value = serde_json::to_value(&manifest).unwrap();
        assert!(value.get("signature_ed25519").is_none());
        let decoded: ReleaseManifest = serde_json::from_value(value).unwrap();
        assert_eq!(decoded, manifest);

        let mut signed = manifest;
        signed.signature_ed25519 = Some("00".repeat(ED25519_SIGNATURE_BYTES));
        let value = serde_json::to_value(&signed).unwrap();
        assert_eq!(
            value["signature_ed25519"].as_str(),
            signed.signature_ed25519.as_deref()
        );
        let decoded: ReleaseManifest = serde_json::from_value(value).unwrap();
        assert_eq!(decoded, signed);
    }

    #[test]
    fn ed25519_public_key_hex_is_strictly_validated() {
        let keypair = test_keypair();
        let expected = public_key_bytes(&keypair);
        let encoded = hex::encode(expected);
        assert_eq!(parse_ed25519_public_key_hex(&encoded).unwrap(), expected);
        assert_eq!(
            parse_ed25519_public_key_hex(&encoded.to_ascii_uppercase()).unwrap(),
            expected
        );

        for invalid in [
            String::new(),
            encoded[..62].to_owned(),
            format!("{encoded}00"),
            "zz".repeat(32),
            format!(" {encoded}"),
            format!("{encoded}\n"),
        ] {
            let error = parse_ed25519_public_key_hex(&invalid).unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{error:?}");
        }
    }

    #[test]
    fn signed_manifest_rejects_tampering_and_wrong_keys() {
        let keypair = test_keypair();
        let public_key = public_key_bytes(&keypair);
        let mut manifest = sample_manifest("https://releases.example.invalid/hermes-9.9.9");
        sign_manifest(&mut manifest, &keypair);
        verify_manifest_signature(&manifest, &public_key).unwrap();

        let other_keypair = Ed25519KeyPair::from_seed_unchecked(&[0x24; 32]).unwrap();
        let other_public_key = public_key_bytes(&other_keypair);
        let wrong_key_error = verify_manifest_signature(&manifest, &other_public_key).unwrap_err();
        assert!(
            matches!(wrong_key_error, HermesError::Security(_)),
            "{wrong_key_error:?}"
        );

        let wrong_checker = UpdateChecker::new(
            SemVer::new(1, 0, 0),
            "https://releases.example.invalid/release.json",
        )
        .with_trusted_public_key(other_public_key);
        let checker_error = wrong_checker.verify_manifest(&manifest).unwrap_err();
        assert!(
            matches!(checker_error, HermesError::Security(_)),
            "{checker_error:?}"
        );

        let mut version_tampered = manifest.clone();
        version_tampered.version = SemVer::new(9, 9, 8);
        assert!(matches!(
            verify_manifest_signature(&version_tampered, &public_key).unwrap_err(),
            HermesError::Security(_)
        ));

        let mut url_tampered = manifest.clone();
        url_tampered.download_url = "https://releases.example.invalid/hermes-9.9.8".to_owned();
        assert!(matches!(
            verify_manifest_signature(&url_tampered, &public_key).unwrap_err(),
            HermesError::Security(_)
        ));

        let mut sha_tampered = manifest.clone();
        sha_tampered.sha256 = "f".repeat(64);
        assert!(matches!(
            verify_manifest_signature(&sha_tampered, &public_key).unwrap_err(),
            HermesError::Security(_)
        ));

        let mut uppercase_sha = manifest;
        uppercase_sha.sha256 = uppercase_sha.sha256.to_ascii_uppercase();
        verify_manifest_signature(&uppercase_sha, &public_key).unwrap();
    }

    #[test]
    fn missing_or_malformed_signatures_fail_closed_when_key_is_configured() {
        let keypair = test_keypair();
        let public_key = public_key_bytes(&keypair);
        let checker = UpdateChecker::new(
            SemVer::new(1, 0, 0),
            "https://releases.example.invalid/release.json",
        )
        .with_trusted_public_key(public_key)
        .with_require_signature(false);
        let mut manifest = sample_manifest("https://releases.example.invalid/hermes-9.9.9");

        let missing_error = checker.verify_manifest(&manifest).unwrap_err();
        assert!(
            matches!(missing_error, HermesError::Security(_)),
            "{missing_error:?}"
        );

        for signature in [
            String::new(),
            "00".to_owned(),
            "0".repeat(126),
            "0".repeat(130),
            "z".repeat(128),
            "0".repeat(128),
        ] {
            manifest.signature_ed25519 = Some(signature);
            let error = checker.verify_manifest(&manifest).unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{error:?}");
        }

        manifest.signature_ed25519 = None;
        let direct_error = verify_manifest_signature(&manifest, &public_key).unwrap_err();
        assert!(
            matches!(direct_error, HermesError::Security(_)),
            "{direct_error:?}"
        );
    }

    #[test]
    fn new_refuses_unsigned_manifest_by_default_without_key() {
        let checker = UpdateChecker::new(
            SemVer::new(1, 0, 0),
            "https://releases.example.invalid/release.json",
        );
        assert!(checker.require_signature());
        assert!(!checker.has_trusted_public_key());

        let manifest = sample_manifest("https://releases.example.invalid/hermes-9.9.9");
        let error = checker.verify_manifest(&manifest).unwrap_err();
        assert!(
            matches!(
                &error,
                HermesError::Config(message)
                    if message == "update signature verification required but no trusted Ed25519 public key configured"
            ),
            "{error:?}"
        );
    }

    #[tokio::test]
    async fn require_signature_without_key_fails_before_network_or_staging() {
        let checker = UpdateChecker::new(SemVer::new(1, 0, 0), "http://192.0.2.10/release.json")
            .with_require_signature(true);
        let check_error = checker.check().await.unwrap_err();
        assert!(
            matches!(check_error, HermesError::Config(_)),
            "{check_error:?}"
        );

        let dir = tempdir().unwrap();
        let manifest = sample_manifest("https://releases.example.invalid/hermes-9.9.9");
        let stage_error = checker
            .stage_update(&manifest, &dir.path().join("stage"))
            .await
            .unwrap_err();
        assert!(
            matches!(stage_error, HermesError::Config(_)),
            "{stage_error:?}"
        );
        assert!(!dir.path().join("stage").exists());
    }

    #[tokio::test]
    async fn unsigned_or_forged_manifests_fail_signature_before_url_or_ssrf_validation() {
        let keypair = test_keypair();
        let public_key = public_key_bytes(&keypair);

        // Both manifests advertise a non-HTTPS, non-loopback download URL that would fail
        // URL validation; the signature error must surface before any URL or SSRF check.
        let unsigned = sample_manifest("http://192.0.2.10/artifact.bin");
        let mut badly_signed = unsigned.clone();
        badly_signed.signature_ed25519 = Some("0".repeat(ED25519_SIGNATURE_BYTES * 2));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new()
            .route(
                "/unsigned.json",
                get(move || {
                    let manifest = unsigned.clone();
                    async move { Json(manifest) }
                }),
            )
            .route(
                "/badly-signed.json",
                get(move || {
                    let manifest = badly_signed.clone();
                    async move { Json(manifest) }
                }),
            );
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let checker = UpdateChecker::new(SemVer::new(1, 0, 0), format!("{base}/unsigned.json"))
            .with_allow_private(true)
            .with_trusted_public_key(public_key);
        let unsigned_error = checker.check_with_signature_status().await.unwrap_err();
        assert!(
            matches!(&unsigned_error, HermesError::Security(message)
                if message.contains("signature_ed25519") && !message.contains("non-https")),
            "{unsigned_error:?}"
        );

        let forged_checker =
            UpdateChecker::new(SemVer::new(1, 0, 0), format!("{base}/badly-signed.json"))
                .with_allow_private(true)
                .with_trusted_public_key(public_key);
        let forged_error = forged_checker.check().await.unwrap_err();
        assert!(
            matches!(&forged_error, HermesError::Security(message)
                if message.contains("signature") && !message.contains("non-https")),
            "{forged_error:?}"
        );
    }

    #[tokio::test]
    async fn signed_manifest_passes_check_and_stage_update() {
        let keypair = test_keypair();
        let public_key = public_key_bytes(&keypair);
        let artifact_bytes = b"hermes-release-binary-9.9.9".to_vec();
        let sha256 = Redactor::sha256_hex(&artifact_bytes);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let mut manifest = ReleaseManifest {
            version: SemVer::new(9, 9, 9),
            sha256,
            download_url: format!("{base}/artifact.bin"),
            notes: "Signed release".to_owned(),
            signature_ed25519: None,
        };
        sign_manifest(&mut manifest, &keypair);

        let release_manifest = manifest.clone();
        let route_artifact = artifact_bytes.clone();
        let app = Router::new()
            .route(
                "/release.json",
                get(move || {
                    let manifest = release_manifest.clone();
                    async move { Json(manifest) }
                }),
            )
            .route(
                "/artifact.bin",
                get(move || {
                    let artifact = route_artifact.clone();
                    async move { artifact }
                }),
            );
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let checker = UpdateChecker::new(SemVer::new(1, 0, 0), format!("{base}/release.json"))
            .with_allow_private(true)
            .with_trusted_public_key(public_key)
            .with_require_signature(false);

        let decision = checker.check().await.unwrap();
        assert!(matches!(&decision, UpdateDecision::Available { .. }));

        let (status, decision_with_status) = checker.check_with_signature_status().await.unwrap();
        assert_eq!(status, SignatureStatus::Verified);
        assert_eq!(decision_with_status, decision);
        assert_eq!(
            checker.verify_manifest(&manifest).unwrap(),
            SignatureStatus::Verified
        );

        let dir = tempdir().unwrap();
        let outcome = checker
            .stage_update(&manifest, &dir.path().join("stage"))
            .await
            .unwrap();
        let StageOutcome::Staged(staged) = outcome else {
            panic!("expected a staged update");
        };
        assert_eq!(staged.sha256, manifest.sha256);
        assert_eq!(std::fs::read(&staged.staged_path).unwrap(), artifact_bytes);
    }

    #[tokio::test]
    async fn tampered_manifests_fail_before_artifact_download() {
        let keypair = test_keypair();
        let public_key = public_key_bytes(&keypair);
        let artifact_bytes = b"hermes-release-binary-9.9.9".to_vec();
        let sha256 = Redactor::sha256_hex(&artifact_bytes);
        let downloads = Arc::new(AtomicUsize::new(0));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let mut signed = ReleaseManifest {
            version: SemVer::new(9, 9, 9),
            sha256,
            download_url: format!("{base}/artifact.bin"),
            notes: "Signed release".to_owned(),
            signature_ed25519: None,
        };
        sign_manifest(&mut signed, &keypair);

        let mut tampered_for_check = signed.clone();
        tampered_for_check.version = SemVer::new(9, 9, 8);
        let route_artifact = artifact_bytes;
        let route_downloads = Arc::clone(&downloads);
        let app = Router::new()
            .route(
                "/tampered.json",
                get(move || {
                    let manifest = tampered_for_check.clone();
                    async move { Json(manifest) }
                }),
            )
            .route(
                "/artifact.bin",
                get(move || {
                    let downloads = Arc::clone(&route_downloads);
                    let artifact = route_artifact.clone();
                    async move {
                        downloads.fetch_add(1, Ordering::SeqCst);
                        artifact
                    }
                }),
            );
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let checker = UpdateChecker::new(SemVer::new(1, 0, 0), format!("{base}/tampered.json"))
            .with_allow_private(true)
            .with_trusted_public_key(public_key)
            .with_require_signature(false);
        let check_error = checker.check().await.unwrap_err();
        assert!(
            matches!(check_error, HermesError::Security(_)),
            "{check_error:?}"
        );

        let dir = tempdir().unwrap();
        let mut version_tampered = signed.clone();
        version_tampered.version = SemVer::new(9, 9, 8);
        let version_error = checker
            .stage_update(&version_tampered, &dir.path().join("version"))
            .await
            .unwrap_err();
        assert!(
            matches!(version_error, HermesError::Security(_)),
            "{version_error:?}"
        );

        let mut url_tampered = signed.clone();
        url_tampered.download_url = format!("{base}/artifact.bin?tampered=1");
        let url_error = checker
            .stage_update(&url_tampered, &dir.path().join("url"))
            .await
            .unwrap_err();
        assert!(
            matches!(url_error, HermesError::Security(_)),
            "{url_error:?}"
        );

        let mut sha_tampered = signed.clone();
        sha_tampered.sha256 = "f".repeat(64);
        let sha_error = checker
            .stage_update(&sha_tampered, &dir.path().join("sha"))
            .await
            .unwrap_err();
        assert!(
            matches!(sha_error, HermesError::Security(_)),
            "{sha_error:?}"
        );

        let mut missing_signature = signed;
        missing_signature.signature_ed25519 = None;
        let missing_error = checker
            .stage_update(&missing_signature, &dir.path().join("missing"))
            .await
            .unwrap_err();
        assert!(
            matches!(missing_error, HermesError::Security(_)),
            "{missing_error:?}"
        );

        assert_eq!(downloads.load(Ordering::SeqCst), 0);
        assert!(!dir.path().join("version").exists());
        assert!(!dir.path().join("url").exists());
        assert!(!dir.path().join("sha").exists());
        assert!(!dir.path().join("missing").exists());
    }

    #[tokio::test]
    async fn unsigned_manifest_is_allowed_with_explicit_opt_out_without_configured_key() {
        let artifact_bytes = b"unsigned-release-binary-9.9.9".to_vec();
        let downloads = Arc::new(AtomicUsize::new(0));
        let base = serve_counting_artifact(Arc::clone(&downloads), artifact_bytes.clone()).await;
        let manifest = ReleaseManifest {
            version: SemVer::new(9, 9, 9),
            sha256: Redactor::sha256_hex(&artifact_bytes),
            download_url: format!("{base}/artifact.bin"),
            notes: "Unsigned release".to_owned(),
            signature_ed25519: None,
        };
        let checker = UpdateChecker::new(
            SemVer::new(1, 0, 0),
            "https://releases.example.invalid/release.json",
        )
        .with_allow_private(true)
        .with_require_signature(false);
        assert!(!checker.require_signature());
        assert_eq!(
            checker.verify_manifest(&manifest).unwrap(),
            SignatureStatus::Unsigned
        );

        let dir = tempdir().unwrap();
        let outcome = checker
            .stage_update(&manifest, &dir.path().join("stage"))
            .await
            .unwrap();
        let StageOutcome::Staged(staged) = outcome else {
            panic!("expected an unsigned staged update");
        };
        assert_eq!(std::fs::read(&staged.staged_path).unwrap(), artifact_bytes);
        assert_eq!(downloads.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn tampered_digest_stages_nothing_and_downloads_once() {
        let artifact_bytes = b"hermes-release-binary-9.9.9".to_vec();
        let downloads = Arc::new(AtomicUsize::new(0));
        let base = serve_counting_artifact(Arc::clone(&downloads), artifact_bytes).await;
        // The manifest claims a digest computed over different bytes.
        let manifest = ReleaseManifest {
            version: SemVer::new(9, 9, 9),
            sha256: Redactor::sha256_hex(b"tampered-bytes"),
            download_url: format!("{base}/artifact.bin"),
            notes: "Tampered digest".to_owned(),
            signature_ed25519: None,
        };
        let checker = UpdateChecker::new(
            SemVer::new(1, 0, 0),
            "https://releases.example.invalid/release.json",
        )
        .with_allow_private(true)
        .with_require_signature(false);
        let dir = tempdir().unwrap();
        let outcome = checker
            .stage_update(&manifest, &dir.path().join("stage"))
            .await
            .unwrap();
        assert!(
            matches!(
                outcome,
                StageOutcome::Decision(UpdateDecision::DigestMismatch { .. })
            ),
            "expected a digest mismatch decision, got {outcome:?}"
        );
        assert_eq!(downloads.load(Ordering::SeqCst), 1);
        assert!(!dir.path().join("stage").exists());
    }

    #[test]
    fn semver_parses_full_prerelease_and_build_grammar() {
        for raw in [
            "0.1.0",
            "1.2.3",
            "1.2.3-alpha",
            "1.2.3-rc1",
            "0.1.0-rc.1",
            "0.1.0-rc.10",
            "0.1.0-alpha.1",
            "0.1.0-alpha.beta",
            "0.1.0-rc.1+build.5",
            "0.1.0+exp.sha.256",
        ] {
            let parsed = SemVer::parse(raw)
                .unwrap_or_else(|error| panic!("expected '{raw}' to parse: {error:?}"));
            assert_eq!(
                parsed.to_string(),
                raw,
                "display must round-trip the parsed version"
            );
        }
        assert_eq!(
            SemVer::parse_tag("v0.1.0-rc.1").unwrap().to_string(),
            "0.1.0-rc.1"
        );
        assert_eq!(
            SemVer::parse_tag("v0.1.0-beta").unwrap().to_string(),
            "0.1.0-beta"
        );
        assert_eq!(
            SemVer::parse_tag("v1.2.3").unwrap(),
            SemVer::parse("1.2.3").unwrap()
        );

        for invalid in [
            "",
            "1.2",
            "1.2.3.4",
            "01.0.0",
            "1.02.0",
            "1.2.3-rc.",
            "1.2.3-rc..1",
            "1.2.3-rc.01",
            "1.2.3-01",
            "1.2.3-",
            "1.2.3+",
            "1.2.3+a..b",
            "1.2.3-rc.1+",
            " 1.2.3",
            "1.2.3 ",
            "v1.2.3",
            "18446744073709551616.0.0",
            "1.2.3-rc.18446744073709551616",
            "1.2.3-rc.1+bu ild",
        ] {
            assert!(
                SemVer::parse(invalid).is_err(),
                "expected '{invalid}' to be rejected"
            );
        }
    }

    #[test]
    fn semver_orders_prereleases_per_semver_2_0() {
        let rc1 = SemVer::parse("0.1.0-rc.1").unwrap();
        let rc2 = SemVer::parse("0.1.0-rc.2").unwrap();
        let rc10 = SemVer::parse("0.1.0-rc.10").unwrap();
        let release = SemVer::parse("0.1.0").unwrap();
        assert!(rc1 < rc2);
        // Numeric identifiers compare numerically: 2 < 10.
        assert!(rc2 < rc10);
        // A pre-release always sorts below its final release.
        assert!(rc10 < release);
        // A longer identifier list wins when every shared position is equal.
        assert!(rc1 < SemVer::parse("0.1.0-rc.1.1").unwrap());
        // Alphanumeric identifiers compare lexically.
        assert!(SemVer::parse("0.1.0-alpha.1").unwrap() < SemVer::parse("0.1.0-beta.1").unwrap());
        // Numeric identifiers sort before alphanumeric ones.
        assert!(SemVer::parse("0.1.0-2.0").unwrap() < SemVer::parse("0.1.0-alpha.0").unwrap());
        // Pre-release ordering never crosses release boundaries.
        assert!(SemVer::parse("0.1.9-rc.1").unwrap() < SemVer::parse("0.2.0-rc.1").unwrap());

        // Single-identifier pre-releases follow the same SemVer 2.0
        // precedence as dotted ones.
        let alpha = SemVer::parse("1.2.3-alpha").unwrap();
        let alpha_one = SemVer::parse("1.2.3-alpha.1").unwrap();
        let beta = SemVer::parse("1.2.3-beta").unwrap();
        let rc_dotted = SemVer::parse("1.2.3-rc.1").unwrap();
        let rc_joined = SemVer::parse("1.2.3-rc1").unwrap();
        let final_release = SemVer::parse("1.2.3").unwrap();
        assert!(alpha < alpha_one);
        assert!(alpha_one < beta);
        assert!(beta < rc_dotted);
        assert!(rc_dotted < rc_joined);
        assert!(rc_joined < final_release);

        // Build metadata is ignored for both ordering and equality.
        let with_build = SemVer::parse("0.1.0-rc.1+build.7").unwrap();
        assert_eq!(with_build.cmp(&rc1), std::cmp::Ordering::Equal);
        assert_eq!(with_build, rc1);
    }

    #[test]
    fn updater_never_downgrades_a_final_release_to_its_prerelease() {
        let checker = UpdateChecker::new(
            SemVer::parse("0.1.0").unwrap(),
            "https://releases.example.invalid/release.json",
        )
        .with_require_signature(false);
        let mut candidate = sample_manifest("https://releases.example.invalid/hermes-0.1.0-rc.1");
        candidate.version = SemVer::parse("0.1.0-rc.1").unwrap();
        match checker.evaluate_manifest(&candidate) {
            UpdateDecision::BlockedDowngrade { current, candidate } => {
                assert_eq!(current.to_string(), "0.1.0");
                assert_eq!(candidate.to_string(), "0.1.0-rc.1");
            }
            other => panic!("expected a blocked downgrade, got {other:?}"),
        }

        let rc_checker = UpdateChecker::new(
            SemVer::parse("0.1.0-rc.1").unwrap(),
            "https://releases.example.invalid/release.json",
        )
        .with_require_signature(false);
        let mut final_release = sample_manifest("https://releases.example.invalid/hermes-0.1.0");
        final_release.version = SemVer::parse("0.1.0").unwrap();
        assert!(matches!(
            rc_checker.evaluate_manifest(&final_release),
            UpdateDecision::Available { .. }
        ));
        let mut same_rc = sample_manifest("https://releases.example.invalid/hermes-0.1.0-rc.1");
        same_rc.version = SemVer::parse("0.1.0-rc.1").unwrap();
        assert!(matches!(
            rc_checker.evaluate_manifest(&same_rc),
            UpdateDecision::UpToDate { .. }
        ));
    }

    #[test]
    fn sha256_sums_parser_matches_the_release_format() {
        let archive_digest = "a".repeat(64);
        let sbom_digest = "0".repeat(64);
        let archive = "hermes-0.1.0-x86_64-unknown-linux-gnu.tar.gz";
        let raw = format!(
            "{archive_digest}  {archive}\n{sbom_digest}  sbom-x86_64-unknown-linux-gnu.cdx.json\n"
        );
        let parsed = parse_sha256_sums(&raw).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed.get(archive), Some(&archive_digest));

        // Uppercase digests normalize to lowercase, the `*` binary-mode
        // marker is accepted, and blank lines are tolerated.
        let starred = format!("{} *{archive}\n\n", archive_digest.to_ascii_uppercase());
        let parsed = parse_sha256_sums(&starred).unwrap();
        assert_eq!(parsed.get(archive), Some(&archive_digest));
    }

    #[test]
    fn sha256_sums_parser_fails_closed() {
        let digest = "a".repeat(64);
        let archive = "hermes-0.1.0-x86_64-unknown-linux-gnu.tar.gz";
        for raw in [
            String::new(),
            "\n\n".to_owned(),
            digest.clone(),
            format!("{digest}  {archive}  extra"),
            format!("{}  {archive}", digest[..63].to_owned()),
            format!("{}  {archive}", "z".repeat(64)),
            format!("{digest}  {archive}\n{digest}  {archive}"),
            format!("{digest}  ../evil"),
            format!("{digest}  a/b"),
            format!("{digest}  a\\b"),
            format!("{digest}  ."),
            format!("{digest}  .."),
            format!("{}\n", "x".repeat(5000)),
        ] {
            let error = parse_sha256_sums(&raw).unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                "{raw:?}: {error:?}"
            );
        }
    }

    #[test]
    fn release_archive_names_match_the_packager() {
        let version = SemVer::new(0, 1, 0);
        assert_eq!(
            release_archive_name(&version, "x86_64-unknown-linux-gnu").unwrap(),
            "hermes-0.1.0-x86_64-unknown-linux-gnu.tar.gz"
        );
        assert_eq!(
            release_archive_name(&version, "aarch64-apple-darwin").unwrap(),
            "hermes-0.1.0-aarch64-apple-darwin.tar.gz"
        );
        assert_eq!(
            release_archive_name(&version, "x86_64-pc-windows-msvc").unwrap(),
            "hermes-0.1.0-x86_64-pc-windows-msvc.zip"
        );
        assert_eq!(
            release_archive_name(&version, "x86_64-pc-windows-gnu").unwrap(),
            "hermes-0.1.0-x86_64-pc-windows-gnu.zip"
        );
        assert_eq!(
            release_archive_name(
                &SemVer::parse("0.1.0-rc.1").unwrap(),
                "x86_64-unknown-linux-gnu"
            )
            .unwrap(),
            "hermes-0.1.0-rc.1-x86_64-unknown-linux-gnu.tar.gz"
        );
        for target in ["", "../evil", "a/b", "a\\b", "target with spaces", "a..b"] {
            assert!(
                release_archive_name(&version, target).is_err(),
                "expected target '{target}' to be rejected"
            );
        }
    }

    #[test]
    fn release_manifest_from_sha256_sums_resolves_and_fails_closed() {
        let archive_digest = "a".repeat(64);
        let sbom_digest = "0".repeat(64);
        let archive = "hermes-0.1.0-x86_64-unknown-linux-gnu.tar.gz";
        let sums = format!(
            "{archive_digest}  {archive}\n{sbom_digest}  sbom-x86_64-unknown-linux-gnu.cdx.json\n"
        );
        let manifest = ReleaseManifest::from_sha256_sums(
            &sums,
            "v0.1.0",
            "x86_64-unknown-linux-gnu",
            "https://github.com/madronis/mad-hermes/releases/download",
        )
        .unwrap();
        assert_eq!(manifest.version, SemVer::new(0, 1, 0));
        assert_eq!(manifest.sha256, archive_digest);
        assert_eq!(
            manifest.download_url,
            "https://github.com/madronis/mad-hermes/releases/download/v0.1.0/hermes-0.1.0-x86_64-unknown-linux-gnu.tar.gz"
        );

        // A missing target entry fails closed.
        let missing = ReleaseManifest::from_sha256_sums(
            &sums,
            "v0.1.0",
            "aarch64-apple-darwin",
            "https://releases.example.invalid",
        );
        assert!(matches!(missing.unwrap_err(), HermesError::Security(_)));

        // A non-HTTPS releases base fails closed.
        let insecure = ReleaseManifest::from_sha256_sums(
            &sums,
            "v0.1.0",
            "x86_64-unknown-linux-gnu",
            "http://releases.example.invalid",
        );
        assert!(matches!(insecure.unwrap_err(), HermesError::Security(_)));

        // An invalid digest fails closed at parse time.
        let invalid_digest = format!("{}  {archive}\n", "z".repeat(64));
        let invalid = ReleaseManifest::from_sha256_sums(
            &invalid_digest,
            "v0.1.0",
            "x86_64-unknown-linux-gnu",
            "https://releases.example.invalid",
        );
        assert!(invalid.is_err());

        // An invalid release tag fails closed.
        let bad_tag = ReleaseManifest::from_sha256_sums(
            &sums,
            "v0.1.0-01",
            "x86_64-unknown-linux-gnu",
            "https://releases.example.invalid",
        );
        assert!(bad_tag.is_err());
    }

    #[test]
    fn release_manifest_document_parses_and_fails_closed() {
        let archive = "hermes-0.1.0-x86_64-unknown-linux-gnu.tar.gz";
        let digest = "a".repeat(64);
        let document = format!(
            "{{\"tag\":\"v0.1.0\",\"commit_sha\":\"abc123\",\"source_date_epoch\":42,\"assets\":[{{\"name\":\"{archive}\",\"sha256\":\"{digest}\",\"bytes\":123}}]}}\n"
        );
        let parsed = ReleaseManifestDocument::parse(document.as_bytes()).unwrap();
        assert_eq!(parsed.tag, "v0.1.0");
        assert_eq!(parsed.assets.len(), 1);
        let manifest = parsed
            .release_manifest(
                "x86_64-unknown-linux-gnu",
                "https://github.com/madronis/mad-hermes/releases/download",
            )
            .unwrap();
        assert_eq!(manifest.sha256, digest);
        assert_eq!(manifest.version, SemVer::new(0, 1, 0));

        // A target the document does not list fails closed.
        let missing =
            parsed.release_manifest("aarch64-apple-darwin", "https://releases.example.invalid");
        assert!(matches!(missing.unwrap_err(), HermesError::Security(_)));

        let asset = format!("{{\"name\":\"{archive}\",\"sha256\":\"{digest}\",\"bytes\":1}}");
        for raw in [
            String::new(),
            "not json".to_owned(),
            // Unknown fields are rejected.
            format!(
                "{{\"tag\":\"v0.1.0\",\"commit_sha\":\"a\",\"source_date_epoch\":0,\"assets\":[{asset}],\"extra\":1}}"
            ),
            // Empty tag, commit, and asset set are rejected.
            format!(
                "{{\"tag\":\"\",\"commit_sha\":\"a\",\"source_date_epoch\":0,\"assets\":[{asset}]}}"
            ),
            format!(
                "{{\"tag\":\"v0.1.0\",\"commit_sha\":\"\",\"source_date_epoch\":0,\"assets\":[{asset}]}}"
            ),
            "{\"tag\":\"v0.1.0\",\"commit_sha\":\"a\",\"source_date_epoch\":0,\"assets\":[]}"
                .to_owned(),
            // Invalid digests, unsafe names, and duplicates are rejected.
            "{\"tag\":\"v0.1.0\",\"commit_sha\":\"a\",\"source_date_epoch\":0,\"assets\":[{\"name\":\"x\",\"sha256\":\"zz\",\"bytes\":1}]}"
                .to_owned(),
            format!(
                "{{\"tag\":\"v0.1.0\",\"commit_sha\":\"a\",\"source_date_epoch\":0,\"assets\":[{{\"name\":\"a/b\",\"sha256\":\"{digest}\",\"bytes\":1}}]}}"
            ),
            format!(
                "{{\"tag\":\"v0.1.0\",\"commit_sha\":\"a\",\"source_date_epoch\":0,\"assets\":[{asset},{asset}]}}"
            ),
        ] {
            let error = ReleaseManifestDocument::parse(raw.as_bytes()).unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                "{raw}: {error:?}"
            );
        }
    }
}
