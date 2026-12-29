//! Skill provenance reports, local-only isolation, portable `allowed-tools`
//! frontmatter, and managed gateway-skill metadata.
//!
//! A report labels every row with the same four ownership questions. Resolving
//! those questions once per report keeps a large library linear instead of
//! walking every skill tree once per row. Local reports are stricter: they
//! never consult an external skill folder, and any symlink encountered on the
//! path to the local root or below it is a refusal rather than a traversal.
//!
//! The module also accepts both spellings of `allowed-tools` documented by
//! Agent Skills hosts while preserving the value verbatim, and owns the static
//! metadata for managed gateway skills. It performs no network access.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// Largest local skill document read while building a report.
pub const MAX_SKILL_FILE_BYTES: u64 = 1_024 * 1_024;
/// Largest number of local skill documents inspected in one report.
pub const MAX_LOCAL_SKILL_FILES: usize = 10_000;
/// Largest aggregate local skill bytes read in one report.
pub const MAX_LOCAL_SKILL_BYTES: u64 = 64 * 1_024 * 1_024;
/// Deepest local directory walk accepted by a report.
pub const MAX_LOCAL_SCAN_DEPTH: usize = 32;
/// Index limit for a managed gateway skill's description.
pub const MAX_MANAGED_SKILL_DESCRIPTION_CHARS: usize = 60;
/// The managed gateway skill name for Hermes Mail.
pub const HERMES_MAIL_SKILL_NAME: &str = "gateway:hermes-mail";
/// The managed toolkit name backing Hermes Mail.
pub const HERMES_MAIL_TOOLKIT: &str = "hermes_mail";
/// The managed feature gate for Hermes Mail.
pub const HERMES_MAIL_GATE: &str = "hermes-mail";
/// The index-safe Hermes Mail description.
pub const HERMES_MAIL_DESCRIPTION: &str =
    "Use for the agent's own Hermes Mail, drafts and calendar.";
/// The inbox-first guide returned for Hermes Mail.
pub const HERMES_MAIL_INBOX_GUIDE: &str = "# Hermes Mail\n\n\
Hermes Mail is the agent's own inbox. Use it to read incoming mail, inspect drafts, and review \
calendar invitations. Send or change calendar entries only through the managed gateway tools \
available to this session.";

/// A failure while inspecting local skills or resolving provenance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProvenanceError {
    /// A filesystem read failed.
    Io,
    /// A symlink was encountered in a tree that must stay local and physical.
    SymlinkRefused,
    /// The directory walk exceeded its depth bound.
    DepthExceeded,
    /// A report found too many skill documents.
    TooManySkillFiles,
    /// One skill document exceeded its byte bound.
    SkillTooLarge,
    /// The aggregate skill bytes exceeded the report bound.
    TotalBytesExceeded,
    /// A skill document was not UTF-8.
    InvalidUtf8,
    /// A frontmatter document was missing or malformed.
    InvalidFrontmatter,
    /// External provenance was requested from a local-only report.
    ExternalIsolation,
}

impl fmt::Display for ProvenanceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Io => "skill provenance storage was unavailable",
            Self::SymlinkRefused => "skill provenance refused a symlink",
            Self::DepthExceeded => "skill provenance exceeded its depth bound",
            Self::TooManySkillFiles => "skill provenance exceeded its file bound",
            Self::SkillTooLarge => "a skill document exceeded its byte bound",
            Self::TotalBytesExceeded => "skill provenance exceeded its byte budget",
            Self::InvalidUtf8 => "a skill document was not UTF-8",
            Self::InvalidFrontmatter => "a skill document had invalid frontmatter",
            Self::ExternalIsolation => "a local report does not read external skills",
        })
    }
}

impl std::error::Error for ProvenanceError {}

/// A skill's origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Provenance {
    /// Installed from the hub's lock file.
    Hub,
    /// Bundled with the installation.
    Bundled,
    /// Mounted from an external directory and absent locally.
    External,
    /// Agent-authored or a local hand-made skill.
    Agent,
}

impl Provenance {
    /// Canonical report label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hub => "hub",
            Self::Bundled => "bundled",
            Self::External => "external",
            Self::Agent => "agent",
        }
    }
}

/// Source of the four ownership sets used by a report.
pub trait ProvenanceSource: Send + Sync {
    /// Names installed from the hub.
    fn hub_names(&self) -> Result<BTreeSet<String>, ProvenanceError>;
    /// Names shipped with the installation.
    fn bundled_names(&self) -> Result<BTreeSet<String>, ProvenanceError>;
    /// Names present in the local skills tree.
    fn local_skill_names(&self) -> Result<BTreeSet<String>, ProvenanceError>;
    /// Names present only in external skill roots.
    fn external_skill_names(&self) -> Result<BTreeSet<String>, ProvenanceError>;
}

type ExternalLoader = dyn Fn() -> Result<BTreeSet<String>, ProvenanceError> + Send + Sync + 'static;

/// Ownership answers resolved once for a whole report.
///
/// `hub`, `bundled`, and `local` are copied up front. `external` is loaded
/// lazily and only for a name the first three do not settle, matching the
/// scalar lookup. A local-only index never installs a loader at all.
pub struct ProvenanceIndex {
    hub: BTreeSet<String>,
    bundled: BTreeSet<String>,
    local: BTreeSet<String>,
    external_loader: Option<Arc<ExternalLoader>>,
    external: OnceLock<Result<BTreeSet<String>, ProvenanceError>>,
}

impl fmt::Debug for ProvenanceIndex {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProvenanceIndex")
            .field("hub", &self.hub.len())
            .field("bundled", &self.bundled.len())
            .field("local", &self.local.len())
            .field("external_enabled", &self.external_loader.is_some())
            .field("external_loaded", &self.external.get().is_some())
            .finish()
    }
}

impl ProvenanceIndex {
    /// Resolve the three eager sets once and keep the external lookup lazy.
    pub fn from_source(source: &Arc<dyn ProvenanceSource>) -> Result<Self, ProvenanceError> {
        let hub = source.hub_names()?;
        let bundled = source.bundled_names()?;
        let local = source.local_skill_names()?;
        let loader_source = Arc::clone(source);
        let external_loader: Arc<ExternalLoader> =
            Arc::new(move || loader_source.external_skill_names());
        Ok(Self {
            hub,
            bundled,
            local,
            external_loader: Some(external_loader),
            external: OnceLock::new(),
        })
    }

    /// Build an index that is physically unable to read external folders.
    #[must_use]
    pub fn local_only(
        hub: BTreeSet<String>,
        bundled: BTreeSet<String>,
        local: BTreeSet<String>,
    ) -> Self {
        Self {
            hub,
            bundled,
            local,
            external_loader: None,
            external: OnceLock::new(),
        }
    }

    /// The eager hub set.
    #[must_use]
    pub fn hub_names(&self) -> &BTreeSet<String> {
        &self.hub
    }

    /// The eager bundled set.
    #[must_use]
    pub fn bundled_names(&self) -> &BTreeSet<String> {
        &self.bundled
    }

    /// The eager local set.
    #[must_use]
    pub fn local_names(&self) -> &BTreeSet<String> {
        &self.local
    }

    /// Whether this index is allowed to read external folders.
    #[must_use]
    pub const fn reads_external(&self) -> bool {
        self.external_loader.is_some()
    }

    /// Resolve the external set at most once.
    ///
    /// A local-only index returns [`ProvenanceError::ExternalIsolation`]
    /// without touching any filesystem or source callback.
    pub fn external_names(&self) -> Result<&BTreeSet<String>, ProvenanceError> {
        if self.external_loader.is_none() {
            return Err(ProvenanceError::ExternalIsolation);
        }
        let loaded = self.external.get_or_init(|| {
            self.external_loader
                .as_ref()
                .map_or(Err(ProvenanceError::ExternalIsolation), |loader| {
                    (loader.as_ref())()
                })
        });
        loaded.as_ref().map_err(|error| *error)
    }

    /// Resolve one name using the cached report sets.
    pub fn provenance(&self, name: &str) -> Result<Provenance, ProvenanceError> {
        if self.hub.contains(name) {
            return Ok(Provenance::Hub);
        }
        if self.bundled.contains(name) {
            return Ok(Provenance::Bundled);
        }
        if self.local.contains(name) {
            return Ok(Provenance::Agent);
        }
        if self.external_loader.is_none() {
            return Ok(Provenance::Agent);
        }
        if self.external_names()?.contains(name) {
            Ok(Provenance::External)
        } else {
            Ok(Provenance::Agent)
        }
    }

    /// Build report rows from names already discovered by one scan.
    pub fn rows(&self, names: &BTreeSet<String>) -> Result<Vec<SkillReportRow>, ProvenanceError> {
        names
            .iter()
            .map(|name| {
                Ok(SkillReportRow {
                    name: name.clone(),
                    provenance: self.provenance(name)?,
                })
            })
            .collect()
    }

    /// Whether a skill may be curated under the supplied policy.
    pub fn is_curation_eligible(
        &self,
        name: &str,
        prune_builtins: bool,
        protected_builtins: &BTreeSet<String>,
    ) -> Result<bool, ProvenanceError> {
        if protected_builtins.contains(name) || self.hub.contains(name) {
            return Ok(false);
        }
        if self.bundled.contains(name) {
            return Ok(prune_builtins);
        }
        if self.local.contains(name) {
            return Ok(true);
        }
        if self.external_loader.is_none() {
            return Ok(false);
        }
        Ok(!self.external_names()?.contains(name))
    }
}

/// Resolve a scalar provenance lookup without a report cache.
///
/// This intentionally performs the fresh reads the report index exists to
/// avoid. Tests use it to prove the cache is not a second opinion.
pub fn provenance_uncached(
    source: &dyn ProvenanceSource,
    name: &str,
) -> Result<Provenance, ProvenanceError> {
    if source.hub_names()?.contains(name) {
        return Ok(Provenance::Hub);
    }
    if source.bundled_names()?.contains(name) {
        return Ok(Provenance::Bundled);
    }
    let local = source.local_skill_names()?;
    if local.contains(name) {
        return Ok(Provenance::Agent);
    }
    if source.external_skill_names()?.contains(name) {
        Ok(Provenance::External)
    } else {
        Ok(Provenance::Agent)
    }
}

/// One row of a skill provenance report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillReportRow {
    /// Skill name.
    pub name: String,
    /// Resolved provenance.
    pub provenance: Provenance,
}

/// A local skill document discovered by one scan.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct LocalSkillRecord {
    /// Frontmatter name, or the directory name when absent.
    pub name: String,
}

/// A report over local skills only.
///
/// Construction never accepts external roots, so there is no code path from a
/// local report to an external mount.
#[derive(Debug)]
pub struct LocalSkillReport {
    index: ProvenanceIndex,
    names: BTreeSet<String>,
    rows: Vec<SkillReportRow>,
}

impl LocalSkillReport {
    /// Scan one local root and label its skills.
    pub fn build(
        local_root: &Path,
        hub: BTreeSet<String>,
        bundled: BTreeSet<String>,
    ) -> Result<Self, ProvenanceError> {
        let records = scan_local_skills(local_root)?;
        let names: BTreeSet<String> = records.into_iter().map(|record| record.name).collect();
        let index = ProvenanceIndex::local_only(hub, bundled, names.clone());
        let rows = index.rows(&names)?;
        Ok(Self { index, names, rows })
    }

    /// Report rows sorted by skill name.
    #[must_use]
    pub fn rows(&self) -> &[SkillReportRow] {
        &self.rows
    }

    /// Local names discovered by the scan.
    #[must_use]
    pub fn local_names(&self) -> &BTreeSet<String> {
        &self.names
    }

    /// The local-only index backing this report.
    #[must_use]
    pub fn index(&self) -> &ProvenanceIndex {
        &self.index
    }
}

/// Convenience wrapper for [`LocalSkillReport::build`].
pub fn build_local_skill_report(
    local_root: &Path,
    hub: BTreeSet<String>,
    bundled: BTreeSet<String>,
) -> Result<LocalSkillReport, ProvenanceError> {
    LocalSkillReport::build(local_root, hub, bundled)
}

/// Scan a local skills tree once.
///
/// Every component of the path to the root, the root, and every descendant
/// are inspected without following links. A symlink at any depth is refused,
/// including a link to another path inside the same tree. A link above the
/// root is refused the same way: resolving it would move the whole walk to
/// another tree while every entry below it still looked physical. Missing
/// roots produce an empty report.
pub fn scan_local_skills(root: &Path) -> Result<Vec<LocalSkillRecord>, ProvenanceError> {
    let metadata = match fs::symlink_metadata(root) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(_) => return Err(ProvenanceError::Io),
    };
    if metadata.file_type().is_symlink() {
        return Err(ProvenanceError::SymlinkRefused);
    }
    if !metadata.is_dir() {
        return Err(ProvenanceError::Io);
    }
    refuse_linked_ancestors(root)?;
    let mut records = Vec::new();
    let mut files = 0_usize;
    let mut bytes = 0_u64;
    walk_local_skills(root, 0, &mut files, &mut bytes, &mut records)?;
    records.sort();
    Ok(records)
}

/// Refuse a link in any component above the root.
///
/// The root is made absolute first, so the directories behind a relative
/// root are inspected as well. Each ancestor is inspected without following
/// it, which reports a link to a directory as the link rather than as the
/// directory it names. The root itself was reached before this call, so
/// every ancestor exists and any other read failure is an I/O error.
fn refuse_linked_ancestors(root: &Path) -> Result<(), ProvenanceError> {
    let absolute = std::path::absolute(root).map_err(|_| ProvenanceError::Io)?;
    for ancestor in absolute.ancestors().skip(1) {
        let metadata = fs::symlink_metadata(ancestor).map_err(|_| ProvenanceError::Io)?;
        if metadata.file_type().is_symlink() {
            return Err(ProvenanceError::SymlinkRefused);
        }
    }
    Ok(())
}

fn walk_local_skills(
    directory: &Path,
    depth: usize,
    files: &mut usize,
    bytes: &mut u64,
    records: &mut Vec<LocalSkillRecord>,
) -> Result<(), ProvenanceError> {
    if depth > MAX_LOCAL_SCAN_DEPTH {
        return Err(ProvenanceError::DepthExceeded);
    }
    let entries = fs::read_dir(directory).map_err(|_| ProvenanceError::Io)?;
    let mut entries = entries
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| ProvenanceError::Io)?;
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries {
        let file_type = entry.file_type().map_err(|_| ProvenanceError::Io)?;
        if file_type.is_symlink() {
            return Err(ProvenanceError::SymlinkRefused);
        }
        if file_type.is_dir() {
            walk_local_skills(
                &entry.path(),
                depth.saturating_add(1),
                files,
                bytes,
                records,
            )?;
            continue;
        }
        if !file_type.is_file() || entry.file_name() != "SKILL.md" {
            continue;
        }
        *files = (*files).saturating_add(1);
        if *files > MAX_LOCAL_SKILL_FILES {
            return Err(ProvenanceError::TooManySkillFiles);
        }
        let metadata = fs::symlink_metadata(entry.path()).map_err(|_| ProvenanceError::Io)?;
        if metadata.file_type().is_symlink() {
            return Err(ProvenanceError::SymlinkRefused);
        }
        if metadata.len() > MAX_SKILL_FILE_BYTES {
            return Err(ProvenanceError::SkillTooLarge);
        }
        *bytes = (*bytes).saturating_add(metadata.len());
        if *bytes > MAX_LOCAL_SKILL_BYTES {
            return Err(ProvenanceError::TotalBytesExceeded);
        }
        let entry_path = entry.path();
        let raw = fs::read(&entry_path).map_err(|_| ProvenanceError::Io)?;
        let text = std::str::from_utf8(&raw).map_err(|_| ProvenanceError::InvalidUtf8)?;
        let fallback = entry_path
            .parent()
            .and_then(Path::file_name)
            .and_then(std::ffi::OsStr::to_str)
            .unwrap_or_default();
        let name = frontmatter_name(text).unwrap_or_else(|| fallback.to_owned());
        if !name.trim().is_empty() {
            records.push(LocalSkillRecord {
                name: name.trim().to_owned(),
            });
        }
    }
    Ok(())
}

/// The YAML between a document's opening and closing `---` lines.
///
/// The opening `---` must be the first line. The block ends at the first
/// later line that is exactly `---`, allowing a trailing `\r` and trailing
/// horizontal whitespace. Such a line closes the block before a newline and
/// at the end of the document alike. A line such as `---invalid` is content
/// and never a closing delimiter. `None` when no closing delimiter exists.
fn frontmatter_source(raw: &str) -> Option<&str> {
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let rest = raw
        .strip_prefix("---\n")
        .or_else(|| raw.strip_prefix("---\r\n"))?;
    let mut cursor = 0;
    for line in rest.split_inclusive('\n') {
        if is_closing_delimiter(line) {
            return rest.get(..cursor);
        }
        cursor = cursor.saturating_add(line.len());
    }
    None
}

/// Whether one line, newline included, is a closing `---` delimiter.
fn is_closing_delimiter(line: &str) -> bool {
    let line = line.strip_suffix('\n').unwrap_or(line);
    let line = line.strip_suffix('\r').unwrap_or(line);
    line.trim_end_matches([' ', '\t']) == "---"
}

/// Read the `name` scalar from a SKILL.md frontmatter block.
fn frontmatter_name(raw: &str) -> Option<String> {
    let frontmatter = frontmatter_source(raw)?;
    for line in frontmatter.lines() {
        let line = line.trim();
        let Some(value) = line.strip_prefix("name:") else {
            continue;
        };
        let value = value.trim();
        let value = value
            .strip_prefix('"')
            .and_then(|inner| inner.strip_suffix('"'))
            .or_else(|| {
                value
                    .strip_prefix('\'')
                    .and_then(|inner| inner.strip_suffix('\''))
            })
            .unwrap_or(value);
        if !value.is_empty() {
            return Some(value.to_owned());
        }
    }
    None
}

/// A portable skill's `allowed-tools` declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AllowedTools {
    /// The frontmatter omitted the field.
    Absent,
    /// The spec's space-separated string form, preserved as written.
    Scalar(String),
    /// The de-facto YAML-list form, preserved as written.
    List(Vec<String>),
}

impl AllowedTools {
    /// Borrow every declared tool token, or an empty slice when absent.
    #[must_use]
    pub fn values(&self) -> Vec<&str> {
        match self {
            Self::Absent => Vec::new(),
            Self::Scalar(value) => vec![value.as_str()],
            Self::List(values) => values.iter().map(String::as_str).collect(),
        }
    }
}

/// Why `allowed-tools` was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllowedToolsError {
    /// The YAML document did not parse.
    InvalidYaml,
    /// The SKILL.md had no frontmatter block.
    MissingFrontmatter,
    /// The value was neither a string nor a YAML list.
    UnsupportedType,
    /// A YAML list contained a non-string entry.
    NonStringListEntry,
}

impl fmt::Display for AllowedToolsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidYaml => "allowed-tools YAML was invalid",
            Self::MissingFrontmatter => "SKILL.md did not carry frontmatter",
            Self::UnsupportedType => "allowed-tools must be a string or a YAML list of strings",
            Self::NonStringListEntry => "allowed-tools list entries must be strings",
        })
    }
}

impl std::error::Error for AllowedToolsError {}

/// Parse an `allowed-tools` YAML value without normalizing it.
pub fn parse_allowed_tools_value(
    value: &serde_yaml_ng::Value,
) -> Result<AllowedTools, AllowedToolsError> {
    match value {
        serde_yaml_ng::Value::String(value) => Ok(AllowedTools::Scalar(value.clone())),
        serde_yaml_ng::Value::Sequence(values) => {
            let mut parsed = Vec::with_capacity(values.len());
            for value in values {
                let Some(value) = value.as_str() else {
                    return Err(AllowedToolsError::NonStringListEntry);
                };
                parsed.push(value.to_owned());
            }
            Ok(AllowedTools::List(parsed))
        }
        _ => Err(AllowedToolsError::UnsupportedType),
    }
}

/// Parse `allowed-tools` from a SKILL.md frontmatter block.
pub fn allowed_tools_from_skill_markdown(raw: &str) -> Result<AllowedTools, AllowedToolsError> {
    let frontmatter = frontmatter_source(raw).ok_or(AllowedToolsError::MissingFrontmatter)?;
    let document: serde_yaml_ng::Value =
        serde_yaml_ng::from_str(frontmatter).map_err(|_| AllowedToolsError::InvalidYaml)?;
    let Some(mapping) = document.as_mapping() else {
        return Err(AllowedToolsError::InvalidYaml);
    };
    let key = serde_yaml_ng::Value::String("allowed-tools".to_owned());
    mapping
        .get(&key)
        .map_or(Ok(AllowedTools::Absent), parse_allowed_tools_value)
}

/// Static metadata for one managed gateway skill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ManagedGatewaySkill {
    /// Fully qualified skill name.
    pub name: &'static str,
    /// Index description, at most [`MAX_MANAGED_SKILL_DESCRIPTION_CHARS`].
    pub description: &'static str,
    /// Managed toolkit flag required to list the skill.
    pub toolkit: &'static str,
    /// Managed feature flag required to list the skill.
    pub gate: &'static str,
    /// Static guide text returned for the skill.
    pub guide: &'static str,
}

impl ManagedGatewaySkill {
    /// Number of Unicode scalar values in the description.
    #[must_use]
    pub fn description_chars(&self) -> usize {
        self.description.chars().count()
    }

    /// Validate the static metadata invariants locally.
    pub fn validate(&self) -> Result<(), MetadataError> {
        if !self.name.starts_with("gateway:") || self.name.len() <= "gateway:".len() {
            return Err(MetadataError::InvalidName);
        }
        if self.description.trim().is_empty()
            || self.description.chars().any(char::is_control)
            || self.description_chars() > MAX_MANAGED_SKILL_DESCRIPTION_CHARS
        {
            return Err(MetadataError::InvalidDescription);
        }
        if self.toolkit.trim().is_empty() || self.gate.trim().is_empty() {
            return Err(MetadataError::InvalidGate);
        }
        if self.guide.trim().is_empty() {
            return Err(MetadataError::MissingGuide);
        }
        Ok(())
    }

    /// Whether the local JWT-managed tool and feature flag both allow listing.
    #[must_use]
    pub fn listed(&self, managed_tools: &BTreeSet<String>, flags: &BTreeSet<String>) -> bool {
        managed_tools.contains(self.toolkit) && flags.contains(self.gate)
    }
}

/// Invalid managed gateway skill metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetadataError {
    /// The skill name is not a qualified gateway name.
    InvalidName,
    /// The description is empty, control-bearing, or too long.
    InvalidDescription,
    /// The toolkit or gate is empty.
    InvalidGate,
    /// The guide is empty.
    MissingGuide,
}

impl fmt::Display for MetadataError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidName => "managed gateway skill name is invalid",
            Self::InvalidDescription => "managed gateway skill description is invalid",
            Self::InvalidGate => "managed gateway skill gate is invalid",
            Self::MissingGuide => "managed gateway skill guide is missing",
        })
    }
}

impl std::error::Error for MetadataError {}

/// Existing hosted-artifacts managed gateway skill.
pub const HOSTED_ARTIFACTS_SKILL: ManagedGatewaySkill = ManagedGatewaySkill {
    name: "gateway:hosted-artifacts",
    description: "Use when publishing, reading or updating Hosted Artifacts.",
    toolkit: "artifacts",
    gate: "hosted-artifacts",
    guide: "# Hosted Artifacts\n\nPublish, read, and update hosted artifacts through the managed gateway tools.",
};

/// The managed Hermes Mail gateway skill.
pub const HERMES_MAIL_SKILL: ManagedGatewaySkill = ManagedGatewaySkill {
    name: HERMES_MAIL_SKILL_NAME,
    description: HERMES_MAIL_DESCRIPTION,
    toolkit: HERMES_MAIL_TOOLKIT,
    gate: HERMES_MAIL_GATE,
    guide: HERMES_MAIL_INBOX_GUIDE,
};

/// Every managed gateway skill known to this build.
pub const MANAGED_GATEWAY_SKILLS: &[ManagedGatewaySkill] =
    &[HOSTED_ARTIFACTS_SKILL, HERMES_MAIL_SKILL];

/// Find a managed gateway skill by exact name.
#[must_use]
pub fn managed_gateway_skill(name: &str) -> Option<&'static ManagedGatewaySkill> {
    MANAGED_GATEWAY_SKILLS
        .iter()
        .find(|skill| skill.name == name)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Mutex;
    use tempfile::tempdir;

    #[derive(Default)]
    struct Counts {
        hub: usize,
        bundled: usize,
        local: usize,
        external: usize,
    }

    struct CountingSource {
        hub: BTreeSet<String>,
        bundled: BTreeSet<String>,
        local: BTreeSet<String>,
        external: BTreeSet<String>,
        counts: Arc<Mutex<Counts>>,
        external_fails: bool,
    }

    impl ProvenanceSource for CountingSource {
        fn hub_names(&self) -> Result<BTreeSet<String>, ProvenanceError> {
            self.counts.lock().unwrap().hub += 1;
            Ok(self.hub.clone())
        }

        fn bundled_names(&self) -> Result<BTreeSet<String>, ProvenanceError> {
            self.counts.lock().unwrap().bundled += 1;
            Ok(self.bundled.clone())
        }

        fn local_skill_names(&self) -> Result<BTreeSet<String>, ProvenanceError> {
            self.counts.lock().unwrap().local += 1;
            Ok(self.local.clone())
        }

        fn external_skill_names(&self) -> Result<BTreeSet<String>, ProvenanceError> {
            self.counts.lock().unwrap().external += 1;
            if self.external_fails {
                Err(ProvenanceError::Io)
            } else {
                Ok(self.external.clone())
            }
        }
    }

    fn set(values: &[&str]) -> BTreeSet<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn write_skill(root: &Path, name: &str) {
        let directory = root.join(name);
        fs::create_dir_all(&directory).unwrap();
        fs::write(
            directory.join("SKILL.md"),
            format!("---\nname: {name}\ndescription: test\n---\nbody\n"),
        )
        .unwrap();
    }

    /// A fresh temporary directory addressed by its physical path.
    ///
    /// A host may route its temp tree through a symbolic link (`/var` on
    /// macOS), and a scan refuses a link in any ancestor of its root. The
    /// returned directory must stay alive for as long as its path is used.
    fn physical_tempdir() -> (tempfile::TempDir, PathBuf) {
        let dir = tempdir().unwrap();
        let path = fs::canonicalize(dir.path()).unwrap();
        (dir, path)
    }

    fn counting_source() -> (Arc<CountingSource>, Arc<Mutex<Counts>>) {
        let counts = Arc::new(Mutex::new(Counts::default()));
        let source = Arc::new(CountingSource {
            hub: set(&["hub-one"]),
            bundled: set(&["bundle-one"]),
            local: set(&["local-one", "both"]),
            external: set(&["external-one", "both"]),
            counts: Arc::clone(&counts),
            external_fails: false,
        });
        (source, counts)
    }

    #[test]
    fn reports_resolve_each_ownership_set_once_not_per_row() {
        let (source, counts) = counting_source();
        let source: Arc<dyn ProvenanceSource> = source;
        let index = ProvenanceIndex::from_source(&source).unwrap();
        let names = set(&[
            "hub-one",
            "bundle-one",
            "local-one",
            "external-one",
            "both",
            "ghost-a",
            "ghost-b",
            "ghost-c",
        ]);
        let rows = index.rows(&names).unwrap();
        assert_eq!(rows.len(), names.len());
        let counts = counts.lock().unwrap();
        assert_eq!(counts.hub, 1);
        assert_eq!(counts.bundled, 1);
        assert_eq!(counts.local, 1);
        assert_eq!(counts.external, 1, "external stays lazy and cached");
    }

    #[test]
    fn index_matches_the_scalar_lookup() {
        let (source, _counts) = counting_source();
        let source: Arc<dyn ProvenanceSource> = source;
        let index = ProvenanceIndex::from_source(&source).unwrap();
        for probe in [
            "hub-one",
            "bundle-one",
            "local-one",
            "external-one",
            "both",
            "ghost",
        ] {
            assert_eq!(
                index.provenance(probe).unwrap(),
                provenance_uncached(source.as_ref(), probe).unwrap()
            );
        }
    }

    #[test]
    fn a_local_copy_wins_over_an_external_copy() {
        let (source, _counts) = counting_source();
        let source: Arc<dyn ProvenanceSource> = source;
        let index = ProvenanceIndex::from_source(&source).unwrap();
        assert_eq!(index.provenance("both").unwrap(), Provenance::Agent);
        assert_eq!(
            index.provenance("external-one").unwrap(),
            Provenance::External
        );
    }

    #[test]
    fn local_report_never_reads_external_mounts() {
        let (_home, base) = physical_tempdir();
        let skills = base.join("skills");
        for name in ["managed", "loose"] {
            write_skill(&skills, name);
        }
        let report =
            LocalSkillReport::build(&skills, set(&["hub-one"]), set(&["bundled"])).unwrap();
        assert_eq!(
            report
                .rows()
                .iter()
                .map(|row| (row.name.as_str(), row.provenance))
                .collect::<Vec<_>>(),
            vec![("loose", Provenance::Agent), ("managed", Provenance::Agent)]
        );
        assert!(!report.index().reads_external());
        assert_eq!(
            report.index().external_names(),
            Err(ProvenanceError::ExternalIsolation)
        );
    }

    #[test]
    fn local_report_ignores_a_stale_external_source() {
        let (source, counts) = counting_source();
        let index = ProvenanceIndex::local_only(set(&[]), set(&[]), set(&["local-one"]));
        assert_eq!(index.provenance("local-one").unwrap(), Provenance::Agent);
        assert_eq!(counts.lock().unwrap().external, 0);
        assert_eq!(
            source.external_skill_names(),
            Ok(set(&["external-one", "both"]))
        );
        assert_eq!(counts.lock().unwrap().external, 1);
    }

    #[test]
    fn local_scan_refuses_symlink_root_and_children() {
        let (_home, base) = physical_tempdir();
        let real = base.join("real");
        fs::create_dir_all(&real).unwrap();
        write_skill(&real, "inside");
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let root_link = base.join("root-link");
            symlink(&real, &root_link).unwrap();
            assert_eq!(
                scan_local_skills(&root_link),
                Err(ProvenanceError::SymlinkRefused)
            );

            let nested_link = real.join("nested-link");
            symlink(base.join("somewhere-else"), &nested_link).unwrap();
            assert_eq!(
                scan_local_skills(&real),
                Err(ProvenanceError::SymlinkRefused)
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn local_scan_refuses_a_symlinked_ancestor_of_the_root() {
        use std::os::unix::fs::symlink;

        // The skills live in a second directory, which no path under `base`
        // reaches without a link.
        let (_elsewhere, elsewhere) = physical_tempdir();
        let tree = elsewhere.join("tree");
        write_skill(&tree.join("skills"), "inside");
        let (_home, base) = physical_tempdir();

        symlink(&tree, base.join("alias")).unwrap();
        let through_alias = base.join("alias").join("skills");
        assert_eq!(
            fs::canonicalize(&through_alias).unwrap(),
            tree.join("skills"),
            "the fixture must resolve the root through the link"
        );
        assert_eq!(
            scan_local_skills(&through_alias),
            Err(ProvenanceError::SymlinkRefused)
        );
        // A parent step through the link does not make the path physical.
        assert_eq!(
            scan_local_skills(&base.join("alias").join("..").join("tree").join("skills")),
            Err(ProvenanceError::SymlinkRefused)
        );
        // The physical path to the same skills is still scanned.
        assert_eq!(
            scan_local_skills(&tree.join("skills"))
                .unwrap()
                .iter()
                .map(|record| record.name.as_str())
                .collect::<Vec<_>>(),
            vec!["inside"]
        );
    }

    #[test]
    fn local_scan_is_deterministic_and_uses_frontmatter_names() {
        let (_home, base) = physical_tempdir();
        let skills = base.join("skills");
        let directory = skills.join("folder-name");
        fs::create_dir_all(&directory).unwrap();
        fs::write(
            directory.join("SKILL.md"),
            "---\nname: frontmatter-name\ndescription: d\n---\nbody\n",
        )
        .unwrap();
        let records = scan_local_skills(&skills).unwrap();
        assert_eq!(
            records,
            vec![LocalSkillRecord {
                name: "frontmatter-name".to_owned()
            }]
        );
        assert_eq!(scan_local_skills(&base.join("missing")), Ok(Vec::new()));
    }

    #[test]
    fn curation_eligibility_uses_the_cached_index() {
        let (source, counts) = counting_source();
        let source: Arc<dyn ProvenanceSource> = source;
        let index = ProvenanceIndex::from_source(&source).unwrap();
        let protected = set(&["bundle-one"]);
        assert!(
            !index
                .is_curation_eligible("hub-one", true, &protected)
                .unwrap()
        );
        assert!(
            index
                .is_curation_eligible("local-one", false, &protected)
                .unwrap()
        );
        assert!(
            index
                .is_curation_eligible("local-one", true, &BTreeSet::new())
                .unwrap()
        );
        assert!(
            !index
                .is_curation_eligible("external-one", true, &BTreeSet::new())
                .unwrap()
        );
        assert_eq!(counts.lock().unwrap().external, 1);
    }

    #[test]
    fn allowed_tools_accepts_a_scalar_string_and_preserves_it() {
        let raw = "---\nname: tooled\ndescription: d\nallowed-tools: Bash(git:*) Read\n---\nbody\n";
        assert_eq!(
            allowed_tools_from_skill_markdown(raw).unwrap(),
            AllowedTools::Scalar("Bash(git:*) Read".to_owned())
        );
    }

    #[test]
    fn allowed_tools_accepts_a_yaml_list_and_preserves_spaces() {
        let raw = "---\nname: tooled\ndescription: d\nallowed-tools:\n  - Bash(stripe *)\n  - Bash(which stripe)\n  - Skill\n  - Read\n---\nbody\n";
        assert_eq!(
            allowed_tools_from_skill_markdown(raw).unwrap(),
            AllowedTools::List(vec![
                "Bash(stripe *)".to_owned(),
                "Bash(which stripe)".to_owned(),
                "Skill".to_owned(),
                "Read".to_owned(),
            ])
        );
    }

    #[test]
    fn allowed_tools_rejects_other_shapes() {
        let number: serde_yaml_ng::Value = serde_yaml_ng::from_str("1").unwrap();
        assert_eq!(
            parse_allowed_tools_value(&number),
            Err(AllowedToolsError::UnsupportedType)
        );
        let mut mapping = serde_yaml_ng::Mapping::new();
        mapping.insert(
            serde_yaml_ng::Value::String("terminal".to_owned()),
            serde_yaml_ng::Value::Bool(true),
        );
        assert_eq!(
            parse_allowed_tools_value(&serde_yaml_ng::Value::Mapping(mapping)),
            Err(AllowedToolsError::UnsupportedType)
        );
        let mixed: serde_yaml_ng::Value = serde_yaml_ng::from_str("[terminal, 1]").unwrap();
        assert_eq!(
            parse_allowed_tools_value(&mixed),
            Err(AllowedToolsError::NonStringListEntry)
        );
    }

    #[test]
    fn allowed_tools_is_absent_when_the_field_is_omitted() {
        let raw = "---\nname: plain\ndescription: d\n---\nbody\n";
        assert_eq!(
            allowed_tools_from_skill_markdown(raw).unwrap(),
            AllowedTools::Absent
        );
        assert_eq!(
            allowed_tools_from_skill_markdown("no frontmatter"),
            Err(AllowedToolsError::MissingFrontmatter)
        );
    }

    #[test]
    fn only_an_exact_line_closes_the_frontmatter() {
        let cases = [
            ("---\nname: a\n---\nbody\n", Some("name: a\n")),
            (
                "\u{feff}---\r\nname: a\r\n--- \t\r\nbody\r\n",
                Some("name: a\r\n"),
            ),
            ("---\nname: a\n---", Some("name: a\n")),
            (
                "---\nname: a\n---invalid\nname: b\n---\n",
                Some("name: a\n---invalid\nname: b\n"),
            ),
            ("---\nname: a\n----\n", None),
            ("---\nname: a\n--- tool\n", None),
            ("---\nname: a\n", None),
            ("name: a\n---\n", None),
        ];
        for (raw, expected) in cases {
            assert_eq!(frontmatter_source(raw), expected, "{raw:?}");
        }
    }

    #[test]
    fn a_line_starting_with_dashes_does_not_close_the_frontmatter_early() {
        let raw = "---\ndescription: d\n---invalid\nname: late-name\n---\nbody\n";
        assert_eq!(frontmatter_name(raw).as_deref(), Some("late-name"));
        // The junk line is content, so the block now runs to the real
        // delimiter and the declaration it hid is no longer cut away.
        assert_eq!(
            allowed_tools_from_skill_markdown(
                "---\nname: tooled\n---invalid\nallowed-tools: Read\n---\nbody\n"
            ),
            Err(AllowedToolsError::InvalidYaml)
        );
    }

    #[test]
    fn hermes_mail_metadata_is_index_safe_and_requires_both_gates() {
        HERMES_MAIL_SKILL.validate().unwrap();
        assert_eq!(HERMES_MAIL_SKILL.name, "gateway:hermes-mail");
        assert!(HERMES_MAIL_SKILL.description_chars() <= MAX_MANAGED_SKILL_DESCRIPTION_CHARS);
        assert!(HERMES_MAIL_SKILL.guide.contains("agent's own inbox"));
        assert!(
            MANAGED_GATEWAY_SKILLS
                .iter()
                .all(|skill| skill.validate().is_ok())
        );

        let tools = set(&[HERMES_MAIL_TOOLKIT]);
        let flags = set(&[HERMES_MAIL_GATE]);
        assert!(!HERMES_MAIL_SKILL.listed(&BTreeSet::new(), &flags));
        assert!(!HERMES_MAIL_SKILL.listed(&tools, &BTreeSet::new()));
        assert!(HERMES_MAIL_SKILL.listed(&tools, &flags));
        assert_eq!(
            managed_gateway_skill(HERMES_MAIL_SKILL_NAME),
            Some(&HERMES_MAIL_SKILL)
        );
        assert!(managed_gateway_skill("gateway:missing").is_none());
    }

    #[test]
    fn managed_gateway_metadata_rejects_an_overlong_description() {
        let overlong_description: &'static str = Box::leak(
            "x".repeat(MAX_MANAGED_SKILL_DESCRIPTION_CHARS + 1)
                .into_boxed_str(),
        );
        let overlong = ManagedGatewaySkill {
            name: "gateway:test",
            description: overlong_description,
            toolkit: "tool",
            gate: "flag",
            guide: "guide",
        };
        assert_eq!(overlong.validate(), Err(MetadataError::InvalidDescription));
    }
}
