//! Self-update manifest checking, strict SemVer downgrade protection, and SHA-256 verified staging.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

pub use hermes_core::profiles::ProfileStateCompatReport;
use hermes_core::profiles::check_profile_state_compat;
use hermes_core::{HermesError, HermesResult, ensure_private_dir};
use hermes_security::{PathPolicy, Redactor, SsrfPolicy};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use url::Url;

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

/// Maximum byte length of a parsed semantic version string.
const MAX_SEMVER_BYTES: usize = 128;

/// Maximum number of dot-separated pre-release identifiers.
const MAX_SEMVER_PRERELEASE_IDENTIFIERS: usize = 16;

/// Maximum number of dot-separated build identifiers.
const MAX_SEMVER_BUILD_IDENTIFIERS: usize = 16;

/// Maximum characters of an untrusted string echoed into an error message.
const MAX_ERROR_EXCERPT_CHARS: usize = 64;

/// Maximum byte length of a staged artifact file name.
const MAX_STAGED_FILE_NAME_BYTES: usize = 255;

/// Maximum number of assets accepted in a release manifest document.
const MAX_RELEASE_ASSETS: usize = 1024;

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
    /// dotted (`1.2.3-rc.1`) pre-releases are valid SemVer 2.0. The
    /// raw string is bounded to `MAX_SEMVER_BYTES` and the
    /// pre-release/build identifier counts to
    /// `MAX_SEMVER_PRERELEASE_IDENTIFIERS`/`MAX_SEMVER_BUILD_IDENTIFIERS`.
    pub fn parse(raw: &str) -> HermesResult<Self> {
        if raw.len() > MAX_SEMVER_BYTES {
            return Err(invalid_semver(raw));
        }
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
    if identifiers.is_empty() || identifiers.len() > MAX_SEMVER_PRERELEASE_IDENTIFIERS {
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
/// non-empty `[0-9A-Za-z-]` identifier, with no more than
/// [`MAX_SEMVER_BUILD_IDENTIFIERS`] identifiers. Leading zeros are
/// allowed per SemVer 2.0 and build metadata is ignored for
/// precedence.
fn validate_build(build: &str, full: &str) -> HermesResult<String> {
    let mut identifiers = 0;
    let all_valid = build.split('.').all(|identifier| {
        identifiers += 1;
        identifiers <= MAX_SEMVER_BUILD_IDENTIFIERS
            && !identifier.is_empty()
            && identifier
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
    });
    if build.is_empty() || !all_valid {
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
        "invalid semantic version '{}': expected major.minor.patch with an optional pre-release",
        safe_excerpt(raw)
    ))
}

/// Bound and sanitize an untrusted string for inclusion in an error
/// message: ASCII control characters are replaced, and the excerpt is
/// truncated to [`MAX_ERROR_EXCERPT_CHARS`] characters.
fn safe_excerpt(value: &str) -> String {
    let mut excerpt = String::new();
    let mut truncated = false;
    for (position, character) in value.chars().enumerate() {
        if position == MAX_ERROR_EXCERPT_CHARS {
            truncated = true;
            break;
        }
        if character.is_control() {
            excerpt.push('\u{fffd}');
        } else {
            excerpt.push(character);
        }
    }
    if truncated {
        excerpt.push_str("...");
    }
    excerpt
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
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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
    /// Rust target triple this release artifact is built for
    /// (e.g. `x86_64-unknown-linux-gnu`); a signed manifest cannot be
    /// replayed for a different target because the field is covered by
    /// [`canonical_signing_payload`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// Optional expiration of this manifest in Unix epoch seconds; once
    /// the current time passes it, the manifest fails closed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<u64>,
}

impl fmt::Debug for ReleaseManifest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReleaseManifest")
            .field("version", &self.version)
            .field("sha256", &self.sha256)
            .field("download_url", &redact_url_for_debug(&self.download_url))
            .field("notes", &safe_excerpt(&self.notes))
            .field("signature_ed25519", &self.signature_ed25519)
            .field("target", &self.target)
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

/// Render a URL for `Debug` output with userinfo, query, and fragment
/// removed; unparseable values fall back to the shared text redactor.
fn redact_url_for_debug(raw: &str) -> String {
    match Url::parse(raw) {
        Ok(mut url) => {
            let _ = url.set_username("");
            let _ = url.set_password(None);
            url.set_query(None);
            url.set_fragment(None);
            url.to_string()
        }
        Err(_) => Redactor::redact_text(raw, None),
    }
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
        Self::from_release_assets(&version, tag, &archive, target, &sums, releases_base)
    }

    /// Build a signed [`ReleaseManifest`] from a `SHA256SUMS` document:
    /// [`Self::from_sha256_sums`] with an attached hex-encoded Ed25519
    /// signature, so callers can keep signature verification required.
    ///
    /// The signature must be computed over
    /// [`canonical_signing_payload`] of the resulting manifest; a
    /// malformed signature hex string fails closed.
    pub fn from_sha256_sums_signed(
        raw_sums: &str,
        tag: &str,
        target: &str,
        releases_base: &str,
        signature_hex: &str,
    ) -> HermesResult<Self> {
        Self::from_sha256_sums(raw_sums, tag, target, releases_base)?
            .with_signature_ed25519(signature_hex)
    }

    /// Attach a hex-encoded Ed25519 signature to this manifest, failing
    /// closed unless the signature is exactly 128 hexadecimal characters.
    pub fn with_signature_ed25519(mut self, signature_hex: &str) -> HermesResult<Self> {
        parse_fixed_hex::<ED25519_SIGNATURE_BYTES>(
            signature_hex,
            "release manifest Ed25519 signature",
        )?;
        self.signature_ed25519 = Some(signature_hex.to_ascii_lowercase());
        Ok(self)
    }

    /// Shared fail-closed construction from resolved archive metadata:
    /// the archive must be listed, its digest must normalize, the
    /// releases base must be a strictly validated HTTPS origin, and the
    /// constructed download URL must pass the same validation.
    fn from_release_assets(
        version: &SemVer,
        tag: &str,
        archive: &str,
        target: &str,
        sums: &BTreeMap<String, String>,
        releases_base: &str,
    ) -> HermesResult<Self> {
        let sha256 = sums.get(archive).ok_or_else(|| {
            HermesError::Security(format!(
                "release manifest does not list '{}'",
                safe_excerpt(archive)
            ))
        })?;
        let sha256 = normalize_sha256_hex(sha256)?;
        validate_release_base(releases_base)?;
        let base = releases_base.trim().trim_end_matches('/');
        let download_url = format!("{base}/{tag}/{archive}");
        SsrfPolicy::validate_url(&download_url, false)?;
        Ok(Self {
            version: version.clone(),
            sha256,
            download_url,
            notes: String::new(),
            signature_ed25519: None,
            target: Some(target.to_owned()),
            expires_at: None,
        })
    }
}

/// Validate a releases base URL before any download URL is formatted
/// from it: it must parse, be HTTPS (loopback HTTP is still refused by
/// the strict SSRF pass below), carry no username, password, query, or
/// fragment, and pass the no-private-address SSRF policy.
fn validate_release_base(releases_base: &str) -> HermesResult<()> {
    let base = releases_base.trim().trim_end_matches('/');
    if base.is_empty() {
        return Err(HermesError::Validation(
            "the releases base URL must not be empty".to_owned(),
        ));
    }
    let parsed = Url::parse(base)
        .map_err(|error| HermesError::Validation(format!("invalid releases base URL: {error}")))?;
    enforce_https_download(base, true)?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(HermesError::Security(
            "releases base URL must not embed username or password credentials".to_owned(),
        ));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(HermesError::Security(
            "releases base URL must not carry a query or fragment".to_owned(),
        ));
    }
    SsrfPolicy::validate_url(base, false)?;
    Ok(())
}

/// Whether an asset file name is unsafe for embedding in download URLs
/// or staged paths: empty, `.`/`..`, path separators, drive-colons,
/// NUL, or any ASCII control character.
fn is_unsafe_asset_name(name: &str) -> bool {
    name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains(':')
        || name.contains('\0')
        || name.bytes().any(|byte| byte.is_ascii_control())
}

/// Parse a `SHA256SUMS` release manifest - the exact format the release
/// workflow publishes: one `<64-hex>  <file>` line per asset, with an
/// optional `*` binary-mode marker before the file name (as written by
/// `shasum`).
///
/// Fails closed on malformed manifests: documents above
/// [`DEFAULT_MAX_MANIFEST_BYTES`], lines without exactly two
/// whitespace-separated fields, digests that are not 64 hexadecimal
/// characters, duplicate file names, unsafe file names (`/`, `\`, `:`,
/// `.`, `..`, NUL, ASCII control characters), and oversized lines or
/// documents are all rejected. Blank lines are tolerated. Digests are
/// returned normalized to lowercase, keyed by file name.
pub fn parse_sha256_sums(raw: &str) -> HermesResult<BTreeMap<String, String>> {
    if raw.len() > DEFAULT_MAX_MANIFEST_BYTES {
        return Err(HermesError::Security(format!(
            "SHA256SUMS manifest exceeds {DEFAULT_MAX_MANIFEST_BYTES} bytes"
        )));
    }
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
        if is_unsafe_asset_name(name) {
            return Err(HermesError::Security(format!(
                "SHA256SUMS entry '{}' has an unsafe file name",
                safe_excerpt(name)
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
    /// documents above [`DEFAULT_MAX_MANIFEST_BYTES`], malformed JSON,
    /// unknown fields, an empty tag or commit, a tag that is not a
    /// strict version tag, a commit that is not 7..=64 ASCII hex
    /// characters, an empty or oversized asset set, invalid SHA-256
    /// digests, and unsafe or duplicate asset names.
    pub fn parse(raw: &[u8]) -> HermesResult<Self> {
        if raw.len() > DEFAULT_MAX_MANIFEST_BYTES {
            return Err(HermesError::Security(format!(
                "release manifest document exceeds {DEFAULT_MAX_MANIFEST_BYTES} bytes"
            )));
        }
        let document: Self = serde_json::from_slice(raw).map_err(|error| {
            HermesError::Security(format!("malformed release manifest document: {error}"))
        })?;
        if document.tag.trim().is_empty() || document.commit_sha.trim().is_empty() {
            return Err(HermesError::Security(
                "release manifest document has an empty tag or commit".to_owned(),
            ));
        }
        SemVer::parse_tag(&document.tag)?;
        validate_commit_sha(&document.commit_sha)?;
        if document.assets.is_empty() {
            return Err(HermesError::Security(
                "release manifest document lists no assets".to_owned(),
            ));
        }
        if document.assets.len() > MAX_RELEASE_ASSETS {
            return Err(HermesError::Security(format!(
                "release manifest document exceeds {MAX_RELEASE_ASSETS} assets"
            )));
        }
        let mut names = BTreeSet::new();
        for asset in &document.assets {
            if is_unsafe_asset_name(&asset.name) {
                return Err(HermesError::Security(format!(
                    "release manifest document asset '{}' has an unsafe file name",
                    safe_excerpt(&asset.name)
                )));
            }
            normalize_sha256_hex(&asset.sha256)?;
            if !names.insert(asset.name.as_str()) {
                return Err(HermesError::Security(format!(
                    "release manifest document lists '{}' more than once",
                    safe_excerpt(&asset.name)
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
        ReleaseManifest::from_release_assets(
            &version,
            &self.tag,
            &archive,
            target,
            &sums,
            releases_base,
        )
    }

    /// Build a signed [`ReleaseManifest`] for one target from this
    /// document, attaching a hex-encoded Ed25519 signature so callers
    /// can keep signature verification required. Fails closed on a
    /// malformed signature hex string.
    pub fn release_manifest_signed(
        &self,
        target: &str,
        releases_base: &str,
        signature_hex: &str,
    ) -> HermesResult<ReleaseManifest> {
        self.release_manifest(target, releases_base)?
            .with_signature_ed25519(signature_hex)
    }
}

/// Validate a release commit: 7..=64 ASCII hexadecimal characters.
fn validate_commit_sha(commit: &str) -> HermesResult<()> {
    let length = commit.len();
    if !(7..=64).contains(&length) || !commit.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(HermesError::Security(
            "release manifest document has an invalid commit_sha".to_owned(),
        ));
    }
    Ok(())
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
            "invalid release target '{}'",
            safe_excerpt(target)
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

/// Render `version` for a staged file name: the `major.minor.patch`
/// triple plus the optional dotted pre-release, with build metadata
/// excluded so the name stays bounded and filesystem-safe.
fn stage_file_label(version: &SemVer) -> String {
    let mut label = format!("{}.{}.{}", version.major, version.minor, version.patch);
    if !version.pre_release.is_empty() {
        label.push('-');
        for (position, identifier) in version.pre_release.iter().enumerate() {
            if position > 0 {
                label.push('.');
            }
            label.push_str(&identifier.render());
        }
    }
    label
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
///    big-endian length;
/// 5. the `target` triple, prefixed by its 8-byte big-endian length (empty when absent);
/// 6. the `expires_at` epoch seconds in decimal, prefixed by their 8-byte big-endian
///    length (empty when absent).
///
/// Release notes, signatures, and unrelated metadata are intentionally excluded so the
/// security-critical fields are bound together under a dedicated domain tag. The `target`
/// and `expires_at` fields are always present in the payload (empty when absent on the
/// manifest), so stripping or altering either one on a signed manifest invalidates the
/// signature: a manifest signed for one target cannot be replayed for another, and a
/// signed expiration cannot be removed or extended.
pub fn canonical_signing_payload(manifest: &ReleaseManifest) -> HermesResult<Vec<u8>> {
    let version = manifest.version.to_string();
    let sha256 = normalize_sha256_hex(&manifest.sha256)?;
    let target = manifest.target.as_deref().unwrap_or_default();
    let expires_at = manifest
        .expires_at
        .map_or_default(|seconds| seconds.to_string());
    let mut payload = Vec::new();
    payload.extend_from_slice(MANIFEST_SIGNING_DOMAIN);
    push_length_prefixed(&mut payload, version.as_bytes());
    push_length_prefixed(&mut payload, manifest.download_url.as_bytes());
    push_length_prefixed(&mut payload, sha256.as_bytes());
    push_length_prefixed(&mut payload, target.as_bytes());
    push_length_prefixed(&mut payload, expires_at.as_bytes());
    Ok(payload)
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
    let payload = canonical_signing_payload(manifest)?;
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
    /// The candidate is a pre-release that would otherwise be offered, but automatic
    /// pre-release upgrades are disabled for this checker.
    SkippedPrerelease {
        /// Currently installed version.
        current: SemVer,
        /// Pre-release candidate withheld by the pre-release guard.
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
#[derive(Clone)]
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
    expected_target: Option<String>,
    allowed_download_hosts: Option<Vec<String>>,
    allow_prerelease: bool,
}

impl fmt::Debug for UpdateChecker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UpdateChecker")
            .field("current_version", &self.current_version)
            .field("manifest_url", &redact_url_for_debug(&self.manifest_url))
            .field("allow_downgrade", &self.allow_downgrade)
            .field("allow_private", &self.allow_private)
            .field("require_https_downloads", &self.require_https_downloads)
            .field("max_manifest_bytes", &self.max_manifest_bytes)
            .field("max_artifact_bytes", &self.max_artifact_bytes)
            .field("timeout_secs", &self.timeout_secs)
            .field("trusted_public_key", &self.trusted_public_key)
            .field("require_signature", &self.require_signature)
            .field("expected_target", &self.expected_target)
            .field("allowed_download_hosts", &self.allowed_download_hosts)
            .field("allow_prerelease", &self.allow_prerelease)
            .finish()
    }
}

/// Release target triple of the platform running this binary, matching
/// the asset naming of the release packager (e.g.
/// `x86_64-unknown-linux-gnu`).
pub fn current_release_target() -> String {
    let arch = std::env::consts::ARCH;
    match std::env::consts::OS {
        "linux" => format!("{arch}-unknown-linux-gnu"),
        "macos" => format!("{arch}-apple-darwin"),
        "windows" => format!("{arch}-pc-windows-msvc"),
        other => format!("{arch}-{other}"),
    }
}

/// Run the fail-closed saved-state profile preflight for one Hermes root
/// before an update is applied.
///
/// Dangling profile symlinks hold no saved state, so the scan skips them and
/// exposes their warnings separately; symlink loops, unreadable entries, and
/// non-directory targets keep the report incompatible.
#[must_use]
pub fn check_update_profile_state_compat(home_root: &Path) -> ProfileStateCompatReport {
    check_profile_state_compat(home_root)
}

impl UpdateChecker {
    /// Construct an update checker anchored at `current_version` and `manifest_url`.
    ///
    /// Defaults to `allow_downgrade = false`, `require_https_downloads = true`,
    /// `require_signature = true`, strict public-only SSRF validation, no expected
    /// target, no download-host pinning beyond the `manifest_url` origin, and
    /// pre-release upgrades permitted only when `current_version` is itself a
    /// pre-release. Callers must explicitly use [`Self::with_require_signature`]
    /// with `false` to accept unsigned manifests.
    pub fn new(current_version: SemVer, manifest_url: impl Into<String>) -> Self {
        Self {
            allow_prerelease: !current_version.pre_release.is_empty(),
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
            expected_target: None,
            allowed_download_hosts: None,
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

    /// Require every verified manifest to declare exactly this release
    /// target triple, failing closed on a missing or mismatched target.
    ///
    /// Use [`current_release_target`] to pin manifests to the platform
    /// running this binary.
    pub fn with_expected_target(mut self, target: impl Into<String>) -> Self {
        self.expected_target = Some(target.into());
        self
    }

    /// Explicitly allow download hosts in addition to the `manifest_url`
    /// origin (e.g. a CDN), so pinned downloads are not limited to the
    /// manifest host.
    pub fn with_allowed_download_hosts<I, S>(mut self, hosts: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allowed_download_hosts = Some(hosts.into_iter().map(Into::into).collect());
        self
    }

    /// Explicitly allow or forbid offering pre-release versions as updates.
    ///
    /// Pre-release upgrades are permitted by default only when the current
    /// version is itself a pre-release; a stable install never auto-upgrades
    /// to a pre-release unless this is called with `true`.
    pub const fn with_allow_prerelease(mut self, allow: bool) -> Self {
        self.allow_prerelease = allow;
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

    /// Return whether pre-release versions are offered as updates.
    pub const fn allow_prerelease(&self) -> bool {
        self.allow_prerelease
    }

    /// Return the release target every verified manifest must declare.
    pub fn expected_target(&self) -> Option<&str> {
        self.expected_target.as_deref()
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

    /// Apply the configured trust policy to `manifest` at the current time.
    ///
    /// A configured trusted key always verifies `manifest.signature_ed25519`, even after
    /// [`Self::with_require_signature`] is called with `false`. Without a configured key, a manifest
    /// is accepted as [`SignatureStatus::Unsigned`] only when signatures are not required.
    /// Independently of the signature outcome, the manifest digest must normalize, a declared
    /// target must match [`Self::expected_target`], and a declared `expires_at` in the past
    /// fails closed.
    pub fn verify_manifest(&self, manifest: &ReleaseManifest) -> HermesResult<SignatureStatus> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_err(|_| {
            HermesError::Security(
                "system clock precedes the unix epoch; refusing to evaluate manifest expiration"
                    .to_owned(),
            )
        })?;
        self.verify_manifest_at(manifest, now.as_secs())
    }

    /// Deterministic variant of [`Self::verify_manifest`] evaluated at
    /// `now_epoch_secs`: the manifest fails closed when its `expires_at`
    /// is set and strictly before `now_epoch_secs`.
    pub fn verify_manifest_at(
        &self,
        manifest: &ReleaseManifest,
        now_epoch_secs: u64,
    ) -> HermesResult<SignatureStatus> {
        self.ensure_signature_configuration()?;
        normalize_sha256_hex(&manifest.sha256)?;
        if let Some(target) = manifest.target.as_deref() {
            validate_release_target(target)?;
        }
        if let Some(expected) = self.expected_target.as_deref()
            && manifest.target.as_deref() != Some(expected)
        {
            let declared = match manifest.target.as_deref() {
                Some(target) => format!("'{}'", safe_excerpt(target)),
                None => "none".to_owned(),
            };
            return Err(HermesError::Security(format!(
                "release manifest declares target {declared} instead of the expected '{expected}'"
            )));
        }
        if let Some(expires_at) = manifest.expires_at
            && now_epoch_secs > expires_at
        {
            return Err(HermesError::Security(format!(
                "release manifest expired at {expires_at} (current time {now_epoch_secs})"
            )));
        }
        if let Some(public_key) = self.trusted_public_key.as_ref() {
            verify_manifest_signature(manifest, public_key)?;
            Ok(SignatureStatus::Verified)
        } else {
            Ok(SignatureStatus::Unsigned)
        }
    }

    /// Pin `manifest.download_url` to the configured download origins.
    ///
    /// When the checker is anchored at a non-empty `manifest_url`, or explicit hosts
    /// were configured with [`Self::with_allowed_download_hosts`], the download host
    /// must match one of them, so a manifest cannot redirect downloads to an
    /// unrelated origin. No pinning is enforced when no origin policy is configured.
    fn ensure_download_host_pinned(&self, manifest: &ReleaseManifest) -> HermesResult<()> {
        let mut allowed_hosts: Vec<String> =
            self.allowed_download_hosts.clone().unwrap_or_default();
        let manifest_url = self.manifest_url.trim();
        if !manifest_url.is_empty() {
            let origin = Url::parse(manifest_url).map_err(|error| {
                HermesError::Validation(format!("invalid manifest URL: {error}"))
            })?;
            let host = origin.host_str().ok_or_else(|| {
                HermesError::Validation("manifest URL has no host component".to_owned())
            })?;
            allowed_hosts.push(host.to_owned());
        }
        if allowed_hosts.is_empty() {
            return Ok(());
        }
        let download = Url::parse(&manifest.download_url)
            .map_err(|error| HermesError::Validation(format!("invalid download URL: {error}")))?;
        let download_host = download.host_str().ok_or_else(|| {
            HermesError::Security("download URL has no host component".to_owned())
        })?;
        if allowed_hosts
            .iter()
            .any(|allowed| allowed.eq_ignore_ascii_case(download_host))
        {
            Ok(())
        } else {
            Err(HermesError::Security(format!(
                "refusing download from host '{download_host}' outside the allowed origins"
            )))
        }
    }

    /// Pure version-comparison policy implementing the downgrade and
    /// pre-release guards.
    ///
    /// This method intentionally does not evaluate signatures; call [`Self::verify_manifest`]
    /// before approving a manifest. A pre-release candidate is withheld as
    /// [`UpdateDecision::SkippedPrerelease`] whenever [`Self::allow_prerelease`] is disabled and
    /// the candidate would otherwise be offered (an upgrade or an explicitly allowed
    /// downgrade); a pre-release below the current version remains a
    /// [`UpdateDecision::BlockedDowngrade`].
    pub fn evaluate_manifest(&self, manifest: &ReleaseManifest) -> UpdateDecision {
        if manifest.version == self.current_version {
            UpdateDecision::UpToDate {
                current: self.current_version.clone(),
                latest: manifest.version.clone(),
            }
        } else if (manifest.version > self.current_version || self.allow_downgrade)
            && !self.allow_prerelease
            && !manifest.version.pre_release.is_empty()
        {
            UpdateDecision::SkippedPrerelease {
                current: self.current_version.clone(),
                candidate: manifest.version.clone(),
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

    /// Decode either a target manifest or the aggregate document published by the release workflow.
    fn parse_remote_manifest(&self, bytes: &[u8]) -> HermesResult<ReleaseManifest> {
        match serde_json::from_slice::<ReleaseManifest>(bytes) {
            Ok(manifest) => Ok(manifest),
            Err(direct_error) => {
                const ASSET_SUFFIX: &str = "/RELEASE-MANIFEST.json";
                let invalid = || {
                    HermesError::Serialization(format!(
                        "remote update manifest is invalid: {direct_error}"
                    ))
                };
                let document_url = self
                    .manifest_url
                    .strip_suffix(ASSET_SUFFIX)
                    .ok_or_else(&invalid)?;
                let releases_base =
                    if let Some(repository_base) = document_url.strip_suffix("/latest/download") {
                        format!("{repository_base}/download")
                    } else {
                        let (releases_base, _tag) =
                            document_url.rsplit_once('/').ok_or_else(&invalid)?;
                        if !releases_base.ends_with("/download") {
                            return Err(invalid());
                        }
                        releases_base.to_owned()
                    };
                let target = self.expected_target.as_deref().ok_or_else(|| {
                    HermesError::Config(
                        "an aggregate release document requires an expected target".to_owned(),
                    )
                })?;
                ReleaseManifestDocument::parse(bytes)?.release_manifest(target, &releases_base)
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
        let mut manifest = self.parse_remote_manifest(&bytes)?;
        manifest.sha256 = normalize_sha256_hex(&manifest.sha256)?;
        // Verify the signature before any download URL or SSRF validation so an unauthenticated
        // manifest cannot trigger URL policy checks or DNS resolution of attacker-chosen hosts.
        let signature_status = self.verify_manifest(&manifest)?;
        enforce_https_download(&manifest.download_url, self.require_https_downloads)?;
        let _ = SsrfPolicy::validate_url(&manifest.download_url, self.allow_private)?;
        self.ensure_download_host_pinned(&manifest)?;
        Ok((signature_status, self.evaluate_manifest(&manifest)))
    }

    /// Fetch and validate the remote release manifest and return the [`UpdateDecision`].
    pub async fn check(&self) -> HermesResult<UpdateDecision> {
        let (_, decision) = self.check_with_signature_status().await?;
        Ok(decision)
    }

    /// Verify the manifest signature, target binding, and expiration, then pin the
    /// download origin, download a candidate release artifact, enforce the downgrade
    /// and pre-release guards, verify its SHA-256 digest in constant time, and
    /// atomically stage the verified binary inside `staging_dir`.
    ///
    /// Signature verification happens before version evaluation, any network request, or any
    /// disk write, so an unsigned or tampered manifest is rejected before the artifact is
    /// fetched. Writes nothing to disk when signature verification fails, the downgrade or
    /// pre-release guard triggers, or the digest mismatches.
    pub async fn stage_update(
        &self,
        manifest: &ReleaseManifest,
        staging_dir: &Path,
    ) -> HermesResult<StageOutcome> {
        self.verify_manifest(manifest)?;
        self.ensure_download_host_pinned(manifest)?;
        let decision = self.evaluate_manifest(manifest);
        match decision {
            UpdateDecision::BlockedDowngrade { .. }
            | UpdateDecision::UpToDate { .. }
            | UpdateDecision::SkippedPrerelease { .. } => {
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
        // Build metadata is excluded from the staged file name so it stays
        // bounded and free of `+` characters regardless of tag formatting.
        let file_name = format!("hermes-{}.bin", stage_file_label(&manifest.version));
        if file_name.len() > MAX_STAGED_FILE_NAME_BYTES {
            return Err(HermesError::Validation(format!(
                "staged file name exceeds {MAX_STAGED_FILE_NAME_BYTES} bytes"
            )));
        }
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
        let signature = keypair.sign(&canonical_signing_payload(manifest).unwrap());
        manifest.signature_ed25519 = Some(hex::encode(signature.as_ref()));
    }

    fn sample_manifest(download_url: impl Into<String>) -> ReleaseManifest {
        ReleaseManifest {
            version: SemVer::new(9, 9, 9),
            sha256: "a".repeat(64),
            download_url: download_url.into(),
            notes: "Signed release fixtures".to_owned(),
            signature_ed25519: None,
            target: None,
            expires_at: None,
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
            target: None,
            expires_at: None,
        };
        let payload = canonical_signing_payload(&manifest).unwrap();
        let lowercase_sha = "ab".repeat(32);
        let fields = [
            "1.2.3",
            "https://releases.example.invalid/hermes-1.2.3",
            lowercase_sha.as_str(),
            "",
            "",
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
        assert_eq!(canonical_signing_payload(&changed_notes).unwrap(), payload);

        let mut changed_signature = manifest.clone();
        changed_signature.signature_ed25519 = Some("00".repeat(ED25519_SIGNATURE_BYTES));
        assert_eq!(
            canonical_signing_payload(&changed_signature).unwrap(),
            payload
        );

        // Binding a target or an expiration changes the signed payload, so
        // neither can be stripped from or altered on a signed manifest.
        let mut with_target = manifest.clone();
        with_target.target = Some("x86_64-unknown-linux-gnu".to_owned());
        assert_ne!(canonical_signing_payload(&with_target).unwrap(), payload);
        let replayed = {
            let mut other_target = with_target.clone();
            other_target.target = Some("aarch64-apple-darwin".to_owned());
            canonical_signing_payload(&other_target).unwrap()
        };
        assert_ne!(canonical_signing_payload(&with_target).unwrap(), replayed);

        let mut with_expiry = manifest;
        with_expiry.expires_at = Some(1_700_000_000);
        let expected_expiry = "1700000000";
        let mut expiry_payload = MANIFEST_SIGNING_DOMAIN.to_vec();
        for field in ["1.2.3", "https://releases.example.invalid/hermes-1.2.3"] {
            expiry_payload.extend_from_slice(&u64::try_from(field.len()).unwrap().to_be_bytes());
            expiry_payload.extend_from_slice(field.as_bytes());
        }
        expiry_payload
            .extend_from_slice(&u64::try_from(lowercase_sha.len()).unwrap().to_be_bytes());
        expiry_payload.extend_from_slice(lowercase_sha.as_bytes());
        expiry_payload.extend_from_slice(&u64::try_from(0_usize).unwrap().to_be_bytes());
        expiry_payload
            .extend_from_slice(&u64::try_from(expected_expiry.len()).unwrap().to_be_bytes());
        expiry_payload.extend_from_slice(expected_expiry.as_bytes());
        assert_eq!(
            canonical_signing_payload(&with_expiry).unwrap(),
            expiry_payload
        );

        // A malformed digest fails payload construction entirely.
        let mut bad_digest = with_expiry;
        bad_digest.sha256 = "z".repeat(64);
        assert!(canonical_signing_payload(&bad_digest).is_err());
    }

    #[test]
    fn unsigned_manifest_json_remains_backward_compatible() {
        let manifest = sample_manifest("https://releases.example.invalid/hermes-9.9.9");
        let value = serde_json::to_value(&manifest).unwrap();
        assert!(value.get("signature_ed25519").is_none());
        assert!(value.get("target").is_none());
        assert!(value.get("expires_at").is_none());
        let decoded: ReleaseManifest = serde_json::from_value(value).unwrap();
        assert_eq!(decoded, manifest);

        let mut signed = manifest;
        signed.signature_ed25519 = Some("00".repeat(ED25519_SIGNATURE_BYTES));
        signed.target = Some("x86_64-unknown-linux-gnu".to_owned());
        signed.expires_at = Some(1_700_000_000);
        let value = serde_json::to_value(&signed).unwrap();
        assert_eq!(
            value["signature_ed25519"].as_str(),
            signed.signature_ed25519.as_deref()
        );
        assert_eq!(value["target"].as_str(), signed.target.as_deref());
        assert_eq!(value["expires_at"].as_u64(), signed.expires_at);
        let decoded: ReleaseManifest = serde_json::from_value(value).unwrap();
        assert_eq!(decoded, signed);

        // Unknown fields are rejected.
        let mut extra = serde_json::to_value(&signed).unwrap();
        extra["unexpected"] = serde_json::json!(true);
        assert!(serde_json::from_value::<ReleaseManifest>(extra).is_err());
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
            target: None,
            expires_at: None,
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
            target: None,
            expires_at: None,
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
            target: None,
            expires_at: None,
        };
        let checker = UpdateChecker::new(SemVer::new(1, 0, 0), format!("{base}/release.json"))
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
            target: None,
            expires_at: None,
        };
        let checker = UpdateChecker::new(SemVer::new(1, 0, 0), format!("{base}/release.json"))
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
        assert_eq!(manifest.target.as_deref(), Some("x86_64-unknown-linux-gnu"));
        assert_eq!(manifest.expires_at, None);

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

        // Credential-bearing, query-carrying, fragment-carrying, and
        // SSRF-rejected releases bases fail closed before the download
        // URL is even formatted.
        for base in [
            "https://user:token@releases.example.invalid",
            "https://releases.example.invalid?mirror=1",
            "https://releases.example.invalid#section",
            "https://127.0.0.1:8443/releases",
            "https://169.254.169.254/releases",
            "not a url",
            "   ",
        ] {
            let error = ReleaseManifest::from_sha256_sums(
                &sums,
                "v0.1.0",
                "x86_64-unknown-linux-gnu",
                base,
            );
            assert!(
                matches!(
                    error,
                    Err(HermesError::Security(_) | HermesError::Validation(_))
                ),
                "expected base '{base}' to be rejected"
            );
        }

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
    fn malformed_release_base_error_does_not_leak_embedded_credentials() {
        let malformed = "https://alice:hunter2_secret@example.com:99999/releases";
        let error = validate_release_base(malformed).unwrap_err();
        let rendered = format!("{error} {error:?}");
        assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");
        assert!(!rendered.contains("alice"), "{rendered}");
        assert!(!rendered.contains("hunter2_secret"), "{rendered}");
    }

    #[test]
    fn release_manifest_document_parses_and_fails_closed() {
        let archive = "hermes-0.1.0-x86_64-unknown-linux-gnu.tar.gz";
        let digest = "a".repeat(64);
        let document = format!(
            "{{\"tag\":\"v0.1.0\",\"commit_sha\":\"abc1234\",\"source_date_epoch\":42,\"assets\":[{{\"name\":\"{archive}\",\"sha256\":\"{digest}\",\"bytes\":123}}]}}\n"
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
        assert_eq!(manifest.target.as_deref(), Some("x86_64-unknown-linux-gnu"));

        let checker = UpdateChecker::new(
            SemVer::new(0, 0, 1),
            "https://github.com/me/fork/releases/latest/download/RELEASE-MANIFEST.json",
        )
        .with_expected_target("x86_64-unknown-linux-gnu");
        let remote = checker.parse_remote_manifest(document.as_bytes()).unwrap();
        assert_eq!(remote.version, SemVer::new(0, 1, 0));
        assert_eq!(remote.sha256, digest);
        assert_eq!(
            remote.download_url,
            format!("https://github.com/me/fork/releases/download/v0.1.0/{archive}")
        );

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
            // A tag that is not a strict version tag is rejected.
            "{\"tag\":\"release\",\"commit_sha\":\"abc1234\",\"source_date_epoch\":0,\"assets\":[{asset}]}"
                .to_owned(),
            // A commit that is not 7..=64 hex characters is rejected.
            "{\"tag\":\"v0.1.0\",\"commit_sha\":\"abc123\",\"source_date_epoch\":0,\"assets\":[{asset}]}"
                .to_owned(),
            format!(
                "{{\"tag\":\"v0.1.0\",\"commit_sha\":\"{}\",\"source_date_epoch\":0,\"assets\":[{asset}]}}",
                "a".repeat(65)
            ),
            "{\"tag\":\"v0.1.0\",\"commit_sha\":\"xyz\",\"source_date_epoch\":0,\"assets\":[{asset}]}"
                .to_owned(),
            // Invalid digests, unsafe names, and duplicates are rejected.
            "{\"tag\":\"v0.1.0\",\"commit_sha\":\"a\",\"source_date_epoch\":0,\"assets\":[{\"name\":\"x\",\"sha256\":\"zz\",\"bytes\":1}]}"
                .to_owned(),
            format!(
                "{{\"tag\":\"v0.1.0\",\"commit_sha\":\"a\",\"source_date_epoch\":0,\"assets\":[{{\"name\":\"a/b\",\"sha256\":\"{digest}\",\"bytes\":1}}]}}"
            ),
            format!(
                "{{\"tag\":\"v0.1.0\",\"commit_sha\":\"a\",\"source_date_epoch\":0,\"assets\":[{{\"name\":\"a:b\",\"sha256\":\"{digest}\",\"bytes\":1}}]}}"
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

        // An oversized document is rejected before deserialization.
        let oversized = vec![b' '; DEFAULT_MAX_MANIFEST_BYTES + 1];
        let error = ReleaseManifestDocument::parse(&oversized).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error:?}");

        // A document with more than the asset cap is rejected.
        let mut too_many_assets = String::from(
            "{\"tag\":\"v0.1.0\",\"commit_sha\":\"abc1234\",\"source_date_epoch\":0,\"assets\":[",
        );
        for index in 0..=(MAX_RELEASE_ASSETS + 1) {
            if index > 0 {
                too_many_assets.push(',');
            }
            let _ = std::fmt::Write::write_fmt(
                &mut too_many_assets,
                format_args!("{{\"name\":\"asset-{index}\",\"sha256\":\"{digest}\",\"bytes\":1}}"),
            );
        }
        too_many_assets.push_str("]}");
        let error = ReleaseManifestDocument::parse(too_many_assets.as_bytes()).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error:?}");

        // A 64-character commit remains valid at the upper bound.
        let long_commit = format!(
            "{{\"tag\":\"v0.1.0\",\"commit_sha\":\"{}\",\"source_date_epoch\":0,\"assets\":[{asset}]}}",
            "f".repeat(64)
        );
        assert!(ReleaseManifestDocument::parse(long_commit.as_bytes()).is_ok());
    }

    #[test]
    fn expected_target_binding_fails_closed() {
        let checker = UpdateChecker::new(
            SemVer::new(1, 0, 0),
            "https://releases.example.invalid/release.json",
        )
        .with_require_signature(false)
        .with_expected_target("x86_64-unknown-linux-gnu");
        assert_eq!(checker.expected_target(), Some("x86_64-unknown-linux-gnu"));

        let mut manifest = sample_manifest("https://releases.example.invalid/hermes-9.9.9");
        manifest.target = Some("x86_64-unknown-linux-gnu".to_owned());
        assert_eq!(
            checker.verify_manifest(&manifest).unwrap(),
            SignatureStatus::Unsigned
        );

        // A missing or mismatched target fails closed.
        let missing = sample_manifest("https://releases.example.invalid/hermes-9.9.9");
        let error = checker.verify_manifest(&missing).unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(message)
                if message.contains("instead of the expected") && message.contains("none")),
            "{error:?}"
        );
        let mut mismatched = manifest.clone();
        mismatched.target = Some("aarch64-apple-darwin".to_owned());
        let error = checker.verify_manifest(&mismatched).unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(message)
                if message.contains("aarch64-apple-darwin")),
            "{error:?}"
        );

        // A malformed declared target is rejected even without an expectation.
        let unbound = UpdateChecker::new(
            SemVer::new(1, 0, 0),
            "https://releases.example.invalid/release.json",
        )
        .with_require_signature(false);
        let mut malformed = sample_manifest("https://releases.example.invalid/hermes-9.9.9");
        malformed.target = Some("../evil".to_owned());
        assert!(matches!(
            unbound.verify_manifest(&malformed).unwrap_err(),
            HermesError::Validation(_)
        ));

        // A signed manifest cannot be replayed for a different target: the
        // signature breaks and the policy check rejects the mismatch.
        let keypair = test_keypair();
        let public_key = public_key_bytes(&keypair);
        let mut signed = manifest;
        sign_manifest(&mut signed, &keypair);
        let mut replayed = signed.clone();
        replayed.target = Some("aarch64-apple-darwin".to_owned());
        assert!(matches!(
            verify_manifest_signature(&replayed, &public_key).unwrap_err(),
            HermesError::Security(_)
        ));
        let strict = UpdateChecker::new(
            SemVer::new(1, 0, 0),
            "https://releases.example.invalid/release.json",
        )
        .with_trusted_public_key(public_key)
        .with_expected_target("x86_64-unknown-linux-gnu");
        let error = strict.verify_manifest(&replayed).unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(message)
                if message.contains("instead of the expected")),
            "{error:?}"
        );
        assert_eq!(
            strict.verify_manifest(&signed).unwrap(),
            SignatureStatus::Verified
        );
    }

    #[test]
    fn signed_release_constructors_attach_verifiable_signatures() {
        let keypair = test_keypair();
        let public_key = public_key_bytes(&keypair);
        let archive_digest = "a".repeat(64);
        let archive = "hermes-0.1.0-x86_64-unknown-linux-gnu.tar.gz";
        let sums = format!("{archive_digest}  {archive}\n");
        let base = "https://releases.example.invalid";

        let unsigned =
            ReleaseManifest::from_sha256_sums(&sums, "v0.1.0", "x86_64-unknown-linux-gnu", base)
                .unwrap();
        let signature = hex::encode(
            keypair
                .sign(&canonical_signing_payload(&unsigned).unwrap())
                .as_ref(),
        );
        let signed = ReleaseManifest::from_sha256_sums_signed(
            &sums,
            "v0.1.0",
            "x86_64-unknown-linux-gnu",
            base,
            &signature,
        )
        .unwrap();
        assert_eq!(
            signed.signature_ed25519.as_deref(),
            Some(signature.as_str())
        );

        // The signed constructor feeds a checker that keeps signatures required.
        let checker = UpdateChecker::new(SemVer::new(0, 0, 9), format!("{base}/release.json"))
            .with_expected_target("x86_64-unknown-linux-gnu")
            .with_trusted_public_key(public_key);
        assert_eq!(
            checker.verify_manifest(&signed).unwrap(),
            SignatureStatus::Verified
        );
        assert!(matches!(
            checker.evaluate_manifest(&signed),
            UpdateDecision::Available { .. }
        ));

        // Malformed signature hex strings fail closed at construction.
        let invalid_hex = "z".repeat(ED25519_SIGNATURE_BYTES * 2);
        let too_long_hex = "0".repeat(130);
        for malformed in ["", "00", invalid_hex.as_str(), too_long_hex.as_str()] {
            assert!(
                ReleaseManifest::from_sha256_sums_signed(
                    &sums,
                    "v0.1.0",
                    "x86_64-unknown-linux-gnu",
                    base,
                    malformed
                )
                .is_err(),
                "expected signature '{malformed}' to be rejected"
            );
        }

        // The document constructor attaches signatures the same way, and
        // uppercase hex is normalized.
        let document = ReleaseManifestDocument {
            tag: "v0.1.0".to_owned(),
            commit_sha: "abc1234".to_owned(),
            source_date_epoch: 0,
            assets: vec![ReleaseAssetRecord {
                name: archive.to_owned(),
                sha256: archive_digest,
                bytes: 12,
            }],
        };
        let plain = document
            .release_manifest("x86_64-unknown-linux-gnu", base)
            .unwrap();
        let signature = hex::encode(
            keypair
                .sign(&canonical_signing_payload(&plain).unwrap())
                .as_ref(),
        );
        let signed = document
            .release_manifest_signed("x86_64-unknown-linux-gnu", base, &signature)
            .unwrap();
        assert_eq!(
            checker.verify_manifest(&signed).unwrap(),
            SignatureStatus::Verified
        );
        let normalized = document
            .release_manifest_signed(
                "x86_64-unknown-linux-gnu",
                base,
                &signature.to_ascii_uppercase(),
            )
            .unwrap();
        assert_eq!(
            normalized.signature_ed25519.as_deref(),
            Some(signature.as_str())
        );
    }

    #[test]
    fn manifest_expiration_fails_closed_deterministically() {
        let checker = UpdateChecker::new(
            SemVer::new(1, 0, 0),
            "https://releases.example.invalid/release.json",
        )
        .with_require_signature(false);
        let mut manifest = sample_manifest("https://releases.example.invalid/hermes-9.9.9");
        manifest.expires_at = Some(1_000);

        // The boundary instant is still valid; anything strictly after it fails.
        assert_eq!(
            checker.verify_manifest_at(&manifest, 999).unwrap(),
            SignatureStatus::Unsigned
        );
        assert_eq!(
            checker.verify_manifest_at(&manifest, 1_000).unwrap(),
            SignatureStatus::Unsigned
        );
        let error = checker.verify_manifest_at(&manifest, 1_001).unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(message) if message.contains("expired")),
            "{error:?}"
        );

        // The real-clock path fails closed for a long-expired manifest.
        assert!(checker.verify_manifest(&manifest).is_err());

        // A manifest without an expiration remains valid.
        let mut unexpired = sample_manifest("https://releases.example.invalid/hermes-9.9.9");
        unexpired.expires_at = None;
        assert_eq!(
            checker.verify_manifest_at(&unexpired, 1_001).unwrap(),
            SignatureStatus::Unsigned
        );

        // The expiration is bound into the signed payload.
        let keypair = test_keypair();
        let public_key = public_key_bytes(&keypair);
        let mut signed = manifest.clone();
        sign_manifest(&mut signed, &keypair);
        let verifying = UpdateChecker::new(
            SemVer::new(1, 0, 0),
            "https://releases.example.invalid/release.json",
        )
        .with_trusted_public_key(public_key);
        assert_eq!(
            verifying.verify_manifest_at(&signed, 500).unwrap(),
            SignatureStatus::Verified
        );
        let mut extended = signed.clone();
        extended.expires_at = Some(2_000);
        assert!(matches!(
            verify_manifest_signature(&extended, &public_key).unwrap_err(),
            HermesError::Security(_)
        ));
        let mut stripped = signed;
        stripped.expires_at = None;
        assert!(matches!(
            verify_manifest_signature(&stripped, &public_key).unwrap_err(),
            HermesError::Security(_)
        ));
    }

    #[tokio::test]
    async fn expired_manifest_fails_before_staging_or_download() {
        let artifact_bytes = b"hermes-release-binary-9.9.9".to_vec();
        let downloads = Arc::new(AtomicUsize::new(0));
        let base = serve_counting_artifact(Arc::clone(&downloads), artifact_bytes).await;
        let mut manifest = sample_manifest(format!("{base}/artifact.bin"));
        manifest.expires_at = Some(1);
        let checker = UpdateChecker::new(SemVer::new(1, 0, 0), format!("{base}/release.json"))
            .with_allow_private(true)
            .with_require_signature(false);
        let dir = tempdir().unwrap();
        let error = checker
            .stage_update(&manifest, &dir.path().join("stage"))
            .await
            .unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(message) if message.contains("expired")),
            "{error:?}"
        );
        assert_eq!(downloads.load(Ordering::SeqCst), 0);
        assert!(!dir.path().join("stage").exists());
    }

    #[tokio::test]
    async fn download_host_pinning_restricts_download_origins() {
        let artifact_bytes = b"hermes-release-binary-9.9.9".to_vec();
        let downloads = Arc::new(AtomicUsize::new(0));
        let base = serve_counting_artifact(Arc::clone(&downloads), artifact_bytes.clone()).await;
        let mut manifest = sample_manifest(format!("{base}/artifact.bin"));
        manifest.sha256 = Redactor::sha256_hex(&artifact_bytes);

        // Anchored at a different manifest origin, the loopback download is refused.
        let checker = UpdateChecker::new(
            SemVer::new(1, 0, 0),
            "https://manifests.example.invalid/release.json",
        )
        .with_allow_private(true)
        .with_require_signature(false);
        let dir = tempdir().unwrap();
        let error = checker
            .stage_update(&manifest, &dir.path().join("stage"))
            .await
            .unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(message)
                if message.contains("outside the allowed origins")),
            "{error:?}"
        );
        assert_eq!(downloads.load(Ordering::SeqCst), 0);
        assert!(!dir.path().join("stage").exists());

        // Explicitly allowed download hosts unblock the staging.
        let pinned = checker.with_allowed_download_hosts(["127.0.0.1"]);
        let outcome = pinned
            .stage_update(&manifest, &dir.path().join("stage"))
            .await
            .unwrap();
        let StageOutcome::Staged(staged) = outcome else {
            panic!("expected a staged update");
        };
        assert_eq!(std::fs::read(&staged.staged_path).unwrap(), artifact_bytes);
        assert_eq!(downloads.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn check_path_enforces_download_host_pinning() {
        let manifest = sample_manifest("https://downloads.example.invalid/hermes-9.9.9.bin");
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new().route(
            "/release.json",
            get(move || {
                let manifest = manifest.clone();
                async move { Json(manifest) }
            }),
        );
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        // The manifest origin does not match the advertised download host.
        let checker = UpdateChecker::new(SemVer::new(1, 0, 0), format!("{base}/release.json"))
            .with_allow_private(true)
            .with_require_signature(false);
        let error = checker.check().await.unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(message)
                if message.contains("outside the allowed origins")),
            "{error:?}"
        );

        // Allowing the download host restores the available decision.
        let pinned = checker.with_allowed_download_hosts(["downloads.example.invalid"]);
        assert!(matches!(
            pinned.check().await.unwrap(),
            UpdateDecision::Available { .. }
        ));
    }

    #[test]
    fn prerelease_guard_withholds_prerelease_upgrades_from_stable_installs() {
        let stable = UpdateChecker::new(
            SemVer::parse("0.1.0").unwrap(),
            "https://releases.example.invalid/release.json",
        )
        .with_require_signature(false);
        assert!(!stable.allow_prerelease());
        let mut candidate = sample_manifest("https://releases.example.invalid/hermes-0.2.0-rc.1");
        candidate.version = SemVer::parse("0.2.0-rc.1").unwrap();
        match stable.evaluate_manifest(&candidate) {
            UpdateDecision::SkippedPrerelease { current, candidate } => {
                assert_eq!(current.to_string(), "0.1.0");
                assert_eq!(candidate.to_string(), "0.2.0-rc.1");
            }
            other => panic!("expected a skipped pre-release, got {other:?}"),
        }

        // An explicit opt-in offers the pre-release.
        let allowing = stable.clone().with_allow_prerelease(true);
        assert!(allowing.allow_prerelease());
        assert!(matches!(
            allowing.evaluate_manifest(&candidate),
            UpdateDecision::Available { .. }
        ));

        // A pre-release install tracks the pre-release channel by default.
        let tracking = UpdateChecker::new(
            SemVer::parse("0.1.0-rc.1").unwrap(),
            "https://releases.example.invalid/release.json",
        )
        .with_require_signature(false);
        assert!(tracking.allow_prerelease());
        let mut next_rc = sample_manifest("https://releases.example.invalid/hermes-0.1.0-rc.2");
        next_rc.version = SemVer::parse("0.1.0-rc.2").unwrap();
        assert!(matches!(
            tracking.evaluate_manifest(&next_rc),
            UpdateDecision::Available { .. }
        ));

        // Final releases are never withheld by the pre-release guard.
        let mut final_release = sample_manifest("https://releases.example.invalid/hermes-0.2.0");
        final_release.version = SemVer::new(0, 2, 0);
        assert!(matches!(
            stable.evaluate_manifest(&final_release),
            UpdateDecision::Available { .. }
        ));
    }

    #[tokio::test]
    async fn skipped_prerelease_stages_nothing_and_downloads_nothing() {
        let artifact_bytes = b"hermes-release-binary-9.9.9-rc.1".to_vec();
        let downloads = Arc::new(AtomicUsize::new(0));
        let base = serve_counting_artifact(Arc::clone(&downloads), artifact_bytes).await;
        let mut manifest = sample_manifest(format!("{base}/artifact.bin"));
        manifest.version = SemVer::parse("9.9.9-rc.1").unwrap();
        let checker = UpdateChecker::new(SemVer::new(1, 0, 0), format!("{base}/release.json"))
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
                StageOutcome::Decision(UpdateDecision::SkippedPrerelease { .. })
            ),
            "expected a skipped pre-release decision, got {outcome:?}"
        );
        assert_eq!(downloads.load(Ordering::SeqCst), 0);
        assert!(!dir.path().join("stage").exists());
    }

    #[test]
    fn semver_parse_bounds_length_and_identifier_counts() {
        // The overall raw string is bounded to 128 bytes.
        let long_valid = format!("1.2.3-{}", "a".repeat(122));
        assert_eq!(SemVer::parse(&long_valid).unwrap().to_string(), long_valid);
        let long_invalid = format!("1.2.3-{}", "a".repeat(123));
        assert!(SemVer::parse(&long_invalid).is_err());

        // Pre-release identifier counts are bounded to 16.
        let sixteen = format!("1.2.3-{}a", "a.".repeat(15));
        assert!(SemVer::parse(&sixteen).is_ok());
        let seventeen = format!("1.2.3-{}a", "a.".repeat(16));
        assert!(SemVer::parse(&seventeen).is_err());

        // Build identifier counts are bounded to 16.
        let build_sixteen = format!("1.2.3+{}a", "a.".repeat(15));
        assert!(SemVer::parse(&build_sixteen).is_ok());
        let build_seventeen = format!("1.2.3+{}a", "a.".repeat(16));
        assert!(SemVer::parse(&build_seventeen).is_err());

        // Rejected versions are echoed only as bounded, sanitized excerpts.
        let message = SemVer::parse(&long_invalid).unwrap_err().to_string();
        assert!(!message.contains(&"a".repeat(100)), "{message}");
        let message = SemVer::parse("1.2.3-a\u{1}b").unwrap_err().to_string();
        assert!(!message.contains('\u{1}'), "{message}");
        assert!(message.contains('\u{fffd}'), "{message}");
    }

    #[tokio::test]
    async fn stage_update_strips_build_metadata_from_staged_file_name() {
        let artifact_bytes = b"hermes-release-binary-9.9.9".to_vec();
        let downloads = Arc::new(AtomicUsize::new(0));
        let base = serve_counting_artifact(Arc::clone(&downloads), artifact_bytes.clone()).await;
        let checker = UpdateChecker::new(SemVer::new(1, 0, 0), format!("{base}/release.json"))
            .with_allow_private(true)
            .with_allow_prerelease(true)
            .with_require_signature(false);

        let dir = tempdir().unwrap();
        let mut manifest = sample_manifest(format!("{base}/artifact.bin"));
        manifest.version = SemVer::parse("9.9.9-rc.2+build.97").unwrap();
        manifest.sha256 = Redactor::sha256_hex(&artifact_bytes);
        let outcome = checker
            .stage_update(&manifest, &dir.path().join("stage"))
            .await
            .unwrap();
        let StageOutcome::Staged(staged) = outcome else {
            panic!("expected a staged update");
        };
        assert_eq!(
            staged
                .staged_path
                .file_name()
                .and_then(|name| name.to_str()),
            Some("hermes-9.9.9-rc.2.bin")
        );

        let mut plain = sample_manifest(format!("{base}/artifact.bin"));
        plain.version = SemVer::parse("9.9.9+build.5").unwrap();
        plain.sha256 = Redactor::sha256_hex(&artifact_bytes);
        let outcome = checker
            .stage_update(&plain, &dir.path().join("plain"))
            .await
            .unwrap();
        let StageOutcome::Staged(staged) = outcome else {
            panic!("expected a staged update");
        };
        assert_eq!(
            staged
                .staged_path
                .file_name()
                .and_then(|name| name.to_str()),
            Some("hermes-9.9.9.bin")
        );
        assert_eq!(downloads.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn sha256_sums_parser_rejects_oversized_documents_upfront() {
        // A document above the manifest byte cap is refused before any
        // line is scanned, distinct from the per-line and per-document
        // line limits.
        let oversized = "\n".repeat(DEFAULT_MAX_MANIFEST_BYTES + 1);
        let error = parse_sha256_sums(&oversized).unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(message)
                if message.contains("262144") && message.contains("bytes")),
            "{error:?}"
        );
    }

    #[test]
    fn asset_names_reject_colons_nuls_and_control_characters() {
        let digest = "a".repeat(64);
        for name in ["a:b", "a\u{0}b", "a\u{1}b", "a\u{7f}b"] {
            let raw = format!("{digest}  {name}\n");
            let error = parse_sha256_sums(&raw).unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                "{name:?}: {error:?}"
            );

            let document = serde_json::to_string(&serde_json::json!({
                "tag": "v0.1.0",
                "commit_sha": "abc1234",
                "source_date_epoch": 0,
                "assets": [{ "name": name, "sha256": digest, "bytes": 1 }]
            }))
            .unwrap();
            let error = ReleaseManifestDocument::parse(document.as_bytes()).unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                "{name:?}: {error:?}"
            );
        }
    }

    #[test]
    fn manifest_debug_redacts_urls_and_bounds_notes() {
        let mut manifest = sample_manifest(
            "https://user:secret-token@releases.example.invalid/hermes-9.9.9?api_key=q-7731#frag",
        );
        manifest.notes = "n".repeat(200);
        let rendered = format!("{manifest:?}");
        assert!(rendered.contains("releases.example.invalid"), "{rendered}");
        assert!(!rendered.contains("secret-token"), "{rendered}");
        assert!(!rendered.contains("api_key"), "{rendered}");
        assert!(!rendered.contains("q-7731"), "{rendered}");
        assert!(rendered.contains("..."), "{rendered}");
        assert!(!rendered.contains(&"n".repeat(100)), "{rendered}");

        let checker = UpdateChecker::new(
            SemVer::new(1, 0, 0),
            "https://ci:token@manifests.example.invalid/release.json?token=t-7731",
        )
        .with_require_signature(false);
        let rendered = format!("{checker:?}");
        assert!(rendered.contains("manifests.example.invalid"), "{rendered}");
        assert!(!rendered.contains("ci:token"), "{rendered}");
        assert!(!rendered.contains("t-7731"), "{rendered}");
        assert!(rendered.contains("allow_prerelease"), "{rendered}");
    }
}
