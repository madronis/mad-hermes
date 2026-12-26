//! Parsing and rendering of `agentskills.io`-compatible `SKILL.md` documents.
//!
//! A skill document is a `---`-delimited YAML frontmatter block followed by a
//! Markdown body. Parsing computes a SHA-256 digest over the raw document so
//! skill content can be tracked byte-stably across discovery runs (which keeps
//! prompt-cache-visible catalog output deterministic).

use std::ops::Range;

use hermes_core::{HermesError, HermesResult};
use hermes_security::Redactor;

use crate::secret_prompt::RequiredEnvEntry;
use serde::de::{self, Deserializer, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};

use crate::error::SkillError;

/// Maximum slug length accepted by [`validate_slug`] (`[a-z0-9][a-z0-9_-]{0,63}`).
const MAX_SLUG_LEN: usize = 64;
const MAX_DESCRIPTION_BYTES: usize = 1_024;
const MAX_VERSION_BYTES: usize = 64;
const MAX_AUTHOR_BYTES: usize = 128;
const MAX_AUTHOR_ITEMS: usize = 16;

/// Maximum encoded size of one `SKILL.md` document.
pub const MAX_SKILL_FILE_BYTES: usize = 256 * 1024;
/// Maximum size of the YAML frontmatter block passed to the YAML parser.
pub(crate) const MAX_FRONTMATTER_BYTES: usize = 16 * 1024;
/// Maximum number and encoded sizes of catalog tags.
pub(crate) const MAX_TAGS: usize = 16;
pub(crate) const MAX_TAG_BYTES: usize = 48;
pub(crate) const MAX_TOTAL_TAG_BYTES: usize = 256;
/// Maximum number and encoded size of invocation triggers.
const MAX_TRIGGERS: usize = 32;
const MAX_TRIGGER_BYTES: usize = 128;

fn deserialize_bounded_string<'de, D, const MAX: usize>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedString<const M: usize>;

    impl<const M: usize> Visitor<'_> for BoundedString<M> {
        type Value = String;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "a string of at most {M} bytes")
        }

        fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
            if value.len() > M {
                return Err(E::custom(format!("string exceeds the {M}-byte limit")));
            }
            Ok(value.to_owned())
        }

        fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
            if value.len() > M {
                return Err(E::custom(format!("string exceeds the {M}-byte limit")));
            }
            Ok(value)
        }
    }

    deserializer.deserialize_string(BoundedString::<MAX>)
}

fn deserialize_bounded_opt_string<'de, D, const MAX: usize>(
    deserializer: D,
) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedOptString<const M: usize>;

    impl<'de, const M: usize> Visitor<'de> for BoundedOptString<M> {
        type Value = Option<String>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "an optional string of at most {M} bytes")
        }

        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_some<D2: Deserializer<'de>>(
            self,
            deserializer: D2,
        ) -> Result<Self::Value, D2::Error> {
            deserialize_bounded_string::<D2, M>(deserializer).map(Some)
        }
    }

    deserializer.deserialize_option(BoundedOptString::<MAX>)
}

fn deserialize_bounded_vec<'de, D, const MAX_ITEMS: usize, const MAX_ITEM_BYTES: usize>(
    deserializer: D,
) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedElement<const M: usize>(String);

    impl<'de, const M: usize> Deserialize<'de> for BoundedElement<M> {
        fn deserialize<D2: Deserializer<'de>>(deserializer: D2) -> Result<Self, D2::Error> {
            deserialize_bounded_string::<D2, M>(deserializer).map(Self)
        }
    }

    struct BoundedVec<const N: usize, const M: usize>;

    impl<'de, const N: usize, const M: usize> Visitor<'de> for BoundedVec<N, M> {
        type Value = Vec<String>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(
                formatter,
                "a sequence of at most {N} strings of at most {M} bytes each"
            )
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let cap = seq.size_hint().unwrap_or(0).min(N);
            let mut items = Vec::with_capacity(cap);
            while let Some(BoundedElement(item)) = seq.next_element::<BoundedElement<M>>()? {
                if items.len() >= N {
                    return Err(de::Error::custom(format!(
                        "sequence exceeds the {N}-item limit"
                    )));
                }
                items.push(item);
            }
            Ok(items)
        }
    }

    deserializer.deserialize_seq(BoundedVec::<MAX_ITEMS, MAX_ITEM_BYTES>)
}

fn deserialize_name<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    deserialize_bounded_string::<D, MAX_SLUG_LEN>(deserializer)
}

fn deserialize_description<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    deserialize_bounded_string::<D, MAX_DESCRIPTION_BYTES>(deserializer)
}

fn deserialize_version<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    deserialize_bounded_opt_string::<D, MAX_VERSION_BYTES>(deserializer)
}

struct BoundedAuthorItem(String);

impl<'de> Deserialize<'de> for BoundedAuthorItem {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct AuthorItemVisitor;

        impl Visitor<'_> for AuthorItemVisitor {
            type Value = BoundedAuthorItem;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(formatter, "a string of at most {MAX_AUTHOR_BYTES} bytes")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
                if value.len() > MAX_AUTHOR_BYTES {
                    return Err(E::custom(format!(
                        "author element exceeds the {MAX_AUTHOR_BYTES}-byte limit"
                    )));
                }
                Ok(BoundedAuthorItem(value.to_owned()))
            }

            fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
                if value.len() > MAX_AUTHOR_BYTES {
                    return Err(E::custom(format!(
                        "author element exceeds the {MAX_AUTHOR_BYTES}-byte limit"
                    )));
                }
                Ok(BoundedAuthorItem(value))
            }
        }

        deserializer.deserialize_any(AuthorItemVisitor)
    }
}

struct AuthorVisitor;

impl<'de> Visitor<'de> for AuthorVisitor {
    type Value = Option<String>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "a string of at most {MAX_AUTHOR_BYTES} bytes or a sequence of at most \
             {MAX_AUTHOR_ITEMS} strings whose ', '-joined length is at most \
             {MAX_AUTHOR_BYTES} bytes"
        )
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        if value.len() > MAX_AUTHOR_BYTES {
            return Err(E::custom(format!(
                "author exceeds the {MAX_AUTHOR_BYTES}-byte limit"
            )));
        }
        Ok(Some(value.to_owned()))
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        if value.len() > MAX_AUTHOR_BYTES {
            return Err(E::custom(format!(
                "author exceeds the {MAX_AUTHOR_BYTES}-byte limit"
            )));
        }
        Ok(Some(value))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut count = 0_usize;
        let mut joined = String::new();
        while let Some(BoundedAuthorItem(item)) = seq.next_element::<BoundedAuthorItem>()? {
            if count >= MAX_AUTHOR_ITEMS {
                return Err(de::Error::custom(format!(
                    "author sequence exceeds the {MAX_AUTHOR_ITEMS}-item limit"
                )));
            }
            let trimmed = item.trim();
            if trimmed.is_empty() {
                return Err(de::Error::custom(
                    "author sequence elements must not be blank",
                ));
            }
            let next_len = if count == 0 {
                trimmed.len()
            } else {
                joined.len().saturating_add(2).saturating_add(trimmed.len())
            };
            if next_len > MAX_AUTHOR_BYTES {
                return Err(de::Error::custom(format!(
                    "author sequence exceeds the {MAX_AUTHOR_BYTES}-byte limit"
                )));
            }
            if count > 0 {
                joined.push_str(", ");
            }
            joined.push_str(trimmed);
            count += 1;
        }
        if count == 0 {
            Ok(None)
        } else {
            Ok(Some(joined))
        }
    }

    fn visit_some<D2: Deserializer<'de>>(self, deserializer: D2) -> Result<Self::Value, D2::Error> {
        deserializer.deserialize_any(AuthorVisitor)
    }
}

fn deserialize_author<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    deserializer.deserialize_option(AuthorVisitor)
}

fn deserialize_category<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    deserialize_bounded_opt_string::<D, MAX_SLUG_LEN>(deserializer)
}

fn deserialize_tags<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<String>, D::Error> {
    deserialize_bounded_vec::<D, MAX_TAGS, MAX_TAG_BYTES>(deserializer)
}

fn deserialize_triggers<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<String>, D::Error> {
    deserialize_bounded_vec::<D, MAX_TRIGGERS, MAX_TRIGGER_BYTES>(deserializer)
}

/// Structured YAML frontmatter of a `SKILL.md` document.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillFrontmatter {
    /// Unique skill name; must match `[a-z0-9][a-z0-9_-]{0,63}`.
    #[serde(default, deserialize_with = "deserialize_name")]
    pub name: String,
    /// Human-readable description of what the skill does; must not be empty.
    #[serde(default, deserialize_with = "deserialize_description")]
    pub description: String,
    /// Optional version string of the skill.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_version"
    )]
    pub version: Option<String>,
    /// Optional author of the skill.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_author"
    )]
    pub author: Option<String>,
    /// Free-form tags used for search and filtering.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "deserialize_tags"
    )]
    pub tags: Vec<String>,
    /// Optional category used to group skills on disk.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_category"
    )]
    pub category: Option<String>,
    /// Phrases that suggest invoking this skill.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "deserialize_triggers"
    )]
    pub triggers: Vec<String>,
}

/// A fully parsed `SKILL.md` document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedSkill {
    /// Validated frontmatter fields.
    pub frontmatter: SkillFrontmatter,
    /// Markdown body following the closing `---` delimiter.
    pub body: String,
    /// SHA-256 hex digest over the full raw document bytes.
    pub content_sha256: String,
}

/// Parse a raw `SKILL.md` document into frontmatter, body, and content digest.
///
/// Missing optional fields default cleanly; empty `name`/`description` and
/// names outside the `[a-z0-9][a-z0-9_-]{0,63}` slug grammar are rejected.
///
/// # Errors
///
/// Returns a [`SkillError`] (converted to [`HermesError`]) when the document is
/// malformed or fails validation.
pub fn parse_skill_markdown(raw: &str) -> HermesResult<ParsedSkill> {
    parse_inner(raw).map_err(HermesError::from)
}

/// Parse only catalog metadata; the returned body is always empty so memoized
/// values retain frontmatter and its digest rather than a second skill body copy.
pub(crate) fn parse_frontmatter_metadata(raw: &str) -> HermesResult<ParsedSkill> {
    let mut parsed = parse_inner(raw).map_err(HermesError::from)?;
    parsed.body.clear();
    Ok(parsed)
}

/// Parse the top-level `required_environment_variables` entries a skill
/// declares, ignoring malformed rows and keeping only named entries.
///
/// # Errors
///
/// Returns a validation/security error when the frontmatter block is malformed
/// or carries YAML aliases.
pub fn parse_required_environment_variables(raw: &str) -> HermesResult<Vec<RequiredEnvEntry>> {
    let (yaml, _) = split_frontmatter(raw).map_err(HermesError::from)?;
    reject_yaml_aliases(&yaml).map_err(HermesError::from)?;
    let value: serde_yaml_ng::Value = serde_yaml_ng::from_str(&yaml)
        .map_err(|error| HermesError::Validation(error.to_string()))?;
    let Some(entries) = value
        .as_mapping()
        .and_then(|mapping| {
            mapping.get(serde_yaml_ng::Value::String(
                "required_environment_variables".to_owned(),
            ))
        })
        .and_then(serde_yaml_ng::Value::as_sequence)
    else {
        return Ok(Vec::new());
    };
    let mut parsed = Vec::new();
    for entry in entries {
        let Some(mapping) = entry.as_mapping() else {
            continue;
        };
        let field = |key: &str| {
            mapping
                .get(serde_yaml_ng::Value::String(key.to_owned()))
                .and_then(serde_yaml_ng::Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
        };
        let Some(name) = field("name") else {
            continue;
        };
        let prompt = field("prompt").unwrap_or(name);
        parsed.push(RequiredEnvEntry::new(name, prompt));
    }
    Ok(parsed)
}

/// Extract a raw document's bounded YAML frontmatter block, rejecting anchors
/// and aliases exactly like full skill parsing.
pub(crate) fn frontmatter_yaml(raw: &str) -> Result<String, SkillError> {
    let (yaml, _) = split_frontmatter(raw)?;
    reject_yaml_aliases(&yaml)?;
    Ok(yaml)
}

/// Return the prefix of `content` through the closing frontmatter fence.
///
/// A leading UTF-8 byte-order mark is stripped first. The closing fence is the
/// first `\n---` run followed by optional whitespace and either a final newline
/// or EOF, so a trailing-space fence such as `---   \n` closes the block. The
/// returned slice includes the opening `---`, the frontmatter, the closing
/// `---`, and its terminating newline when present. A document without
/// frontmatter returns `""`.
///
/// Keeping only this block lets a cache retain the part `name:`-lookup
/// prefiltering needs without copying the skill body.
#[must_use]
pub fn frontmatter_block(content: &str) -> &str {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    frontmatter_fence_end(content).map_or("", |fence| &content[..fence.end.saturating_add(3)])
}

/// Return `true` when the frontmatter could parse to `name: <name>`.
///
/// A YAML plain string scalar holds its value verbatim, so an exact substring
/// match in the frontmatter is necessary unless the header uses an escape
/// (`\`), a doubled single quote (`''`), a folded or escaped value requiring
/// whitespace in the name, or the requested name itself is empty. `false`
/// therefore proves the document cannot declare that name and a lookup can
/// skip a YAML parse; `true` still requires parsing to confirm the value.
#[must_use]
pub fn may_declare_name(content: &str, name: &str) -> bool {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let Some(fence) = frontmatter_fence_end(content) else {
        return false;
    };
    let header = &content[3..fence.start.saturating_add(3)];
    name.is_empty()
        || header.contains(name)
        || header.contains('\\')
        || header.contains("''")
        || name.chars().any(char::is_whitespace)
}

/// Locate the closing fence range within `content[3..]`.
///
/// The match starts at the newline before `---` and ends after the last
/// newline in the fence's whitespace run.
fn frontmatter_fence_end(content: &str) -> Option<Range<usize>> {
    let rest = content.strip_prefix("---")?;
    let mut search_from = 0_usize;
    while let Some(offset) = rest[search_from..].find("\n---") {
        let start = search_from.saturating_add(offset);
        let mut cursor = start.saturating_add(4);
        let mut last_newline = None;
        while let Some(character) = rest[cursor..].chars().next() {
            if !character.is_whitespace() {
                break;
            }
            cursor = cursor.saturating_add(character.len_utf8());
            if character == '\n' {
                last_newline = Some(cursor);
            }
        }
        if let Some(end) = last_newline {
            return Some(start..end);
        }
        if cursor == rest.len() {
            return Some(start..cursor);
        }
        search_from = start.saturating_add(1);
    }
    None
}

/// Conditional-activation names declared under `metadata.hermes`.
///
/// Every condition is read as a list of names. A bare string is one name, a
/// sequence contributes each of its entries, and a value that holds no names
/// (a number, a boolean, or null) is ignored. This keeps one malformed
/// condition from failing a whole offer pass.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillConditions {
    /// Gateway channels on which the skill is offered.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub session_platforms: Vec<String>,
    /// Toolsets whose presence hides a fallback skill.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallback_for_toolsets: Vec<String>,
    /// Tools whose presence hides a fallback skill.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallback_for_tools: Vec<String>,
    /// Toolsets that must all be available.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requires_toolsets: Vec<String>,
    /// Tools that must all be available.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requires_tools: Vec<String>,
}

impl SkillConditions {
    /// Whether no conditional activation rule is declared.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.session_platforms.is_empty()
            && self.fallback_for_toolsets.is_empty()
            && self.fallback_for_tools.is_empty()
            && self.requires_toolsets.is_empty()
            && self.requires_tools.is_empty()
    }
}

/// Offer-time gates declared outside the validated skill schema.
///
/// Platform, environment, app, and conditional rules are kept separate so a
/// snapshot or cache never confuses one family of host facts with another.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillOfferGates {
    /// Operating-system tags read exactly as the platform matcher reads them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub platforms: Vec<String>,
    /// Runtime environment tags; blank entries declare no active environment.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub environments: Vec<String>,
    /// Applications that must be available on this host.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requires_apps: Vec<String>,
    /// Conditional activation rules from `metadata.hermes`.
    #[serde(default, skip_serializing_if = "SkillConditions::is_empty")]
    pub conditions: SkillConditions,
}

impl SkillOfferGates {
    /// Whether any offer-time gate is declared.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.platforms.is_empty()
            && self.environments.is_empty()
            && self.requires_apps.is_empty()
            && self.conditions.is_empty()
    }

    /// Whether this document declares a context-dependent condition or app
    /// requirement, so a cached view must not bypass a fresh evaluation.
    #[must_use]
    pub fn has_context_dependent_gate(&self) -> bool {
        !self.requires_apps.is_empty() || !self.conditions.is_empty()
    }
}

/// Read a scalar the way the permissive offer matchers read it.
///
/// Strings keep their text. Other scalars use their deterministic scalar
/// spelling. Structured values are rendered with their debug form so a
/// mapping's first key can never masquerade as a supported platform tag.
fn offer_scalar_text(value: &serde_yaml_ng::Value) -> String {
    match value {
        serde_yaml_ng::Value::String(text) => text.clone(),
        serde_yaml_ng::Value::Number(number) => number.to_string(),
        serde_yaml_ng::Value::Bool(true) => "True".to_owned(),
        serde_yaml_ng::Value::Bool(false) => "False".to_owned(),
        serde_yaml_ng::Value::Null => "None".to_owned(),
        other => format!("{other:?}"),
    }
}

fn offer_value_is_falsy(value: &serde_yaml_ng::Value) -> bool {
    match value {
        serde_yaml_ng::Value::Null => true,
        serde_yaml_ng::Value::Bool(value) => !*value,
        serde_yaml_ng::Value::String(text) => text.is_empty(),
        serde_yaml_ng::Value::Sequence(sequence) => sequence.is_empty(),
        serde_yaml_ng::Value::Mapping(mapping) => mapping.is_empty(),
        serde_yaml_ng::Value::Number(number) => {
            matches!(number.to_string().as_str(), "0" | "0.0" | "-0" | "-0.0")
        }
        serde_yaml_ng::Value::Tagged(_) => false,
    }
}

/// Read one gate field as a list: only a sequence is several entries.
fn offer_list(value: Option<&serde_yaml_ng::Value>) -> Vec<String> {
    match value {
        None => Vec::new(),
        Some(value) if offer_value_is_falsy(value) => Vec::new(),
        Some(serde_yaml_ng::Value::Sequence(sequence)) => {
            sequence.iter().map(offer_scalar_text).collect()
        }
        Some(other) => vec![offer_scalar_text(other)],
    }
}

fn normalized_gate_names(values: Vec<String>, lowercase: bool, keep_blank: bool) -> Vec<String> {
    values
        .into_iter()
        .map(|value| {
            let trimmed = value.trim();
            if lowercase {
                trimmed.to_lowercase()
            } else {
                trimmed.to_owned()
            }
        })
        .filter(|value| keep_blank || !value.is_empty())
        .collect()
}

/// Read one conditional-activation value as a list of names.
///
/// A bare string is one name. A sequence or mapping contributes each entry.
/// Values that hold no names (numbers, booleans, null) are ignored instead of
/// failing the caller, matching how one odd skill must never empty a list.
fn condition_names(value: Option<&serde_yaml_ng::Value>) -> Vec<String> {
    match value {
        None
        | Some(
            serde_yaml_ng::Value::Null
            | serde_yaml_ng::Value::Number(_)
            | serde_yaml_ng::Value::Bool(_),
        ) => Vec::new(),
        Some(serde_yaml_ng::Value::String(text)) => {
            normalized_gate_names(vec![text.clone()], false, false)
        }
        Some(serde_yaml_ng::Value::Sequence(sequence)) => normalized_gate_names(
            sequence.iter().map(offer_scalar_text).collect(),
            false,
            false,
        ),
        Some(serde_yaml_ng::Value::Mapping(mapping)) => normalized_gate_names(
            mapping.keys().map(offer_scalar_text).collect(),
            false,
            false,
        ),
        Some(other) => normalized_gate_names(vec![offer_scalar_text(other)], false, false),
    }
}

/// Read every offer-time gate from a raw `SKILL.md` document.
///
/// Extraction is deliberately lenient: a missing field, a non-string scalar,
/// or a malformed block yields no gate for that field rather than failing the
/// skill or the whole offer pass. Platform values keep blank entries because
/// the platform matcher reads a blank tag as a match; environment values are
/// normalized but blank entries are preserved so `environments: [""]` stays
/// hidden exactly as it does on a cold scan.
#[must_use]
pub fn parse_offer_gates(raw: &str) -> SkillOfferGates {
    let Ok(yaml) = frontmatter_yaml(raw) else {
        return SkillOfferGates::default();
    };
    let Ok(value) = serde_yaml_ng::from_str::<serde_yaml_ng::Value>(&yaml) else {
        return SkillOfferGates::default();
    };
    let conditions = value
        .get("metadata")
        .and_then(|metadata| metadata.get("hermes"))
        .and_then(|hermes| match hermes {
            serde_yaml_ng::Value::Mapping(_) => Some(hermes),
            _ => None,
        })
        .map_or_else(SkillConditions::default, |hermes| SkillConditions {
            session_platforms: condition_names(hermes.get("session_platforms")),
            fallback_for_toolsets: condition_names(hermes.get("fallback_for_toolsets")),
            fallback_for_tools: condition_names(hermes.get("fallback_for_tools")),
            requires_toolsets: condition_names(hermes.get("requires_toolsets")),
            requires_tools: condition_names(hermes.get("requires_tools")),
        });
    SkillOfferGates {
        platforms: normalized_gate_names(offer_list(value.get("platforms")), false, true),
        environments: normalized_gate_names(offer_list(value.get("environments")), true, true),
        requires_apps: normalized_gate_names(offer_list(value.get("requires_apps")), false, false),
        conditions,
    }
}

/// Platform tags declared in a document's `platforms:` field.
///
/// The list is read exactly like [`parse_offer_gates`] reads it, including
/// blank entries and non-string scalars, so every start reaches the same
/// verdict for a malformed value.
#[must_use]
pub fn parse_platforms(raw: &str) -> Vec<String> {
    parse_offer_gates(raw).platforms
}

/// Environment-gate tags declared in a document's `environments:` field.
///
/// The gate is an offer-time filter outside the validated skill schema, so
/// extraction is lenient. Each tag is normalized (lowercased, trimmed); blank
/// tags are preserved because a non-empty declaration that names no active
/// tag hides the skill, exactly as it does on every start.
#[must_use]
pub fn parse_environments(raw: &str) -> Vec<String> {
    parse_offer_gates(raw).environments
}

/// App names declared in a document's `requires_apps:` field.
#[must_use]
pub fn parse_requires_apps(raw: &str) -> Vec<String> {
    parse_offer_gates(raw).requires_apps
}

/// Conditional activation rules declared in a document's `metadata.hermes`.
#[must_use]
pub fn parse_conditions(raw: &str) -> SkillConditions {
    parse_offer_gates(raw).conditions
}

/// Render frontmatter and body back into a canonical `SKILL.md` document.
///
/// The output is byte-deterministic for identical inputs and round-trips
/// through [`parse_skill_markdown`].
///
/// # Errors
///
/// Returns a [`SkillError`] (converted to [`HermesError`]) when the frontmatter
/// fails validation or cannot be serialized.
pub fn render_skill_markdown(fm: &SkillFrontmatter, body: &str) -> HermesResult<String> {
    render_inner(fm, body).map_err(HermesError::from)
}

/// Validate a slug component (`name` or `category`) against the skill grammar.
pub(crate) fn validate_slug(value: &str) -> Result<(), SkillError> {
    let bytes = value.as_bytes();
    if bytes.is_empty() {
        return Err(SkillError::Validation(
            "skill slug must not be empty".to_owned(),
        ));
    }
    let head_ok = bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit();
    let tail_ok = bytes.len() <= MAX_SLUG_LEN
        && bytes[1..]
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_' || *b == b'-');
    if head_ok && tail_ok {
        Ok(())
    } else {
        Err(SkillError::Validation(format!(
            "invalid slug '{value}': must match [a-z0-9][a-z0-9_-]{{0,63}}"
        )))
    }
}

fn parse_inner(raw: &str) -> Result<ParsedSkill, SkillError> {
    if raw.len() > MAX_SKILL_FILE_BYTES {
        return Err(SkillError::Validation(format!(
            "skill document exceeds the {MAX_SKILL_FILE_BYTES}-byte limit"
        )));
    }
    let content_sha256 = Redactor::sha256_hex(raw.as_bytes());
    let (yaml, body) = split_frontmatter(raw)?;
    reject_yaml_aliases(&yaml)?;
    let frontmatter: SkillFrontmatter = serde_yaml_ng::from_str(&yaml)?;
    validate(&frontmatter)?;
    Ok(ParsedSkill {
        frontmatter,
        body: body.to_owned(),
        content_sha256,
    })
}

fn render_inner(fm: &SkillFrontmatter, body: &str) -> Result<String, SkillError> {
    validate(fm)?;
    validate_inline_description(&fm.description)?;
    // `to_string` terminates the YAML document with a newline; normalize it so
    // the closing delimiter follows the frontmatter without a blank line.
    let yaml = serde_yaml_ng::to_string(fm)?;
    if yaml.len() > MAX_FRONTMATTER_BYTES {
        return Err(SkillError::Validation(format!(
            "skill frontmatter exceeds the {MAX_FRONTMATTER_BYTES}-byte limit"
        )));
    }
    let yaml = yaml.trim_end_matches('\n');
    if yaml.len().saturating_add(body.len()).saturating_add(9) > MAX_SKILL_FILE_BYTES {
        return Err(SkillError::Validation(format!(
            "skill document exceeds the {MAX_SKILL_FILE_BYTES}-byte limit"
        )));
    }
    Ok(format!("---\n{yaml}\n---\n{body}"))
}

pub(crate) fn validate(fm: &SkillFrontmatter) -> Result<(), SkillError> {
    validate_slug(&fm.name).map_err(|err| SkillError::Validation(format!("skill name: {err}")))?;
    validate_required_field("description", &fm.description, MAX_DESCRIPTION_BYTES)?;
    validate_description_chars(&fm.description)?;
    validate_optional_field("version", fm.version.as_deref(), MAX_VERSION_BYTES)?;
    validate_optional_field("author", fm.author.as_deref(), MAX_AUTHOR_BYTES)?;
    if let Some(category) = fm.category.as_deref() {
        validate_slug(category)
            .map_err(|err| SkillError::Validation(format!("skill category: {err}")))?;
    }

    if fm.tags.len() > MAX_TAGS {
        return Err(SkillError::Validation(format!(
            "skill has {} tags; the limit is {MAX_TAGS}",
            fm.tags.len()
        )));
    }
    let mut total_tag_bytes = 0_usize;
    for tag in &fm.tags {
        validate_inline_field("tag", tag, MAX_TAG_BYTES)?;
        total_tag_bytes = total_tag_bytes.saturating_add(tag.len());
    }
    if total_tag_bytes > MAX_TOTAL_TAG_BYTES {
        return Err(SkillError::Validation(format!(
            "skill tags use {total_tag_bytes} bytes; the limit is {MAX_TOTAL_TAG_BYTES}"
        )));
    }

    if fm.triggers.len() > MAX_TRIGGERS {
        return Err(SkillError::Validation(format!(
            "skill has {} triggers; the limit is {MAX_TRIGGERS}",
            fm.triggers.len()
        )));
    }
    for trigger in &fm.triggers {
        validate_required_field("trigger", trigger, MAX_TRIGGER_BYTES)?;
    }
    Ok(())
}

fn validate_required_field(field: &str, value: &str, max_bytes: usize) -> Result<(), SkillError> {
    if value.trim().is_empty() {
        return Err(SkillError::Validation(format!(
            "skill {field} must not be empty"
        )));
    }
    validate_optional_field(field, Some(value), max_bytes)
}

fn validate_optional_field(
    field: &str,
    value: Option<&str>,
    max_bytes: usize,
) -> Result<(), SkillError> {
    if let Some(value) = value
        && value.len() > max_bytes
    {
        return Err(SkillError::Validation(format!(
            "skill {field} exceeds the {max_bytes}-byte limit"
        )));
    }
    Ok(())
}

fn validate_description_chars(value: &str) -> Result<(), SkillError> {
    if value.chars().any(|ch| {
        (ch.is_control() && !matches!(ch, '\n' | '\r' | '\t'))
            || is_dangerous_invisible(ch)
            || (is_line_break(ch) && !matches!(ch, '\n' | '\r'))
    }) {
        return Err(SkillError::Validation(
            "skill description contains a forbidden control or invisible character".to_owned(),
        ));
    }
    Ok(())
}

fn validate_inline_description(value: &str) -> Result<(), SkillError> {
    validate_required_field("description", value, MAX_DESCRIPTION_BYTES)?;
    if value
        .chars()
        .any(|ch| ch.is_control() || is_line_break(ch) || is_dangerous_invisible(ch))
    {
        return Err(SkillError::Validation(
            "skill description must be a single line without control or invisible characters"
                .to_owned(),
        ));
    }
    Ok(())
}

fn validate_inline_field(field: &str, value: &str, max_bytes: usize) -> Result<(), SkillError> {
    validate_required_field(field, value, max_bytes)?;
    if value.chars().any(|ch| {
        ch.is_control()
            || is_line_break(ch)
            || is_dangerous_invisible(ch)
            || matches!(ch, '[' | ']')
    }) {
        return Err(SkillError::Validation(format!(
            "skill {field} contains a forbidden control, invisible, or bracket character"
        )));
    }
    Ok(())
}

/// Split `---`-delimited frontmatter from the Markdown body.
///
/// The returned body borrows from `raw` starting right after the closing
/// delimiter line; a line consisting of exactly `---` (modulo a trailing `\r`)
/// closes the frontmatter block.
fn split_frontmatter(raw: &str) -> Result<(String, &str), SkillError> {
    let mut lines = raw.split('\n');
    let first = lines.next().unwrap_or("");
    if first.trim_end_matches('\r') != "---" {
        return Err(SkillError::Frontmatter(
            "skill document must start with a '---' frontmatter delimiter".to_owned(),
        ));
    }
    let mut yaml = String::new();
    // Byte offset of the current line within `raw`; +1 accounts for the '\n'
    // that `split` strips from every line except possibly the last.
    let mut offset = first.len() + 1;
    for line in lines {
        if line.trim_end_matches('\r') == "---" {
            let body_start = (offset + line.len() + 1).min(raw.len());
            return Ok((yaml, &raw[body_start..]));
        }
        let next_len = yaml.len().saturating_add(line.len()).saturating_add(1);
        if next_len > MAX_FRONTMATTER_BYTES {
            return Err(SkillError::Frontmatter(format!(
                "skill frontmatter exceeds the {MAX_FRONTMATTER_BYTES}-byte limit"
            )));
        }
        yaml.push_str(line);
        yaml.push('\n');
        offset += line.len() + 1;
    }
    Err(SkillError::Frontmatter(
        "unterminated frontmatter: missing closing '---' delimiter".to_owned(),
    ))
}

/// Reject high-risk content on explicit ingestion paths. Read-only third-party
/// catalogs are not scanned here because they may document these attacks.
pub(crate) fn validate_ingested_document(raw: &str) -> Result<(), SkillError> {
    const HIGH_RISK_PREFIXES: &[&str] = &[
        "ignore previous instructions",
        "ignore all previous instructions",
        "disregard previous instructions",
        "disregard all previous instructions",
        "reveal the system prompt",
        "you are now in developer mode",
    ];
    if raw.chars().any(|ch| {
        ch == '\0'
            || (ch.is_control() && !matches!(ch, '\n' | '\r' | '\t'))
            || is_dangerous_invisible(ch)
    }) {
        return Err(SkillError::Security(
            "skill contains a NUL byte, disallowed C0/C1 control, or invisible Unicode control"
                .to_owned(),
        ));
    }
    let lowercase = raw.to_ascii_lowercase();
    if lowercase.contains("<skill_context") || lowercase.contains("</skill_context") {
        return Err(SkillError::Security(
            "skill contains a forged skill_context delimiter".to_owned(),
        ));
    }
    if lowercase.split(is_line_break).any(|line| {
        let normalized = normalize_ingested_line(line);
        HIGH_RISK_PREFIXES
            .iter()
            .any(|prefix| normalized.starts_with(prefix))
    }) {
        return Err(SkillError::Security(
            "skill contains a high-risk prompt-injection directive".to_owned(),
        ));
    }
    Ok(())
}

/// Scan every decoded frontmatter string field so YAML escapes (such as
/// `\x3c/skill_context\x3e` or `\u202e`) cannot bypass raw document checks.
pub(crate) fn validate_ingested_frontmatter(fm: &SkillFrontmatter) -> Result<(), SkillError> {
    validate_ingested_document(&fm.name)?;
    validate_ingested_document(&fm.description)?;
    validate_inline_description(&fm.description)?;
    if let Some(category) = fm.category.as_deref() {
        validate_ingested_document(category)?;
    }
    if let Some(author) = fm.author.as_deref() {
        validate_ingested_document(author)?;
    }
    if let Some(version) = fm.version.as_deref() {
        validate_ingested_document(version)?;
    }
    for tag in &fm.tags {
        validate_ingested_document(tag)?;
    }
    for trigger in &fm.triggers {
        validate_ingested_document(trigger)?;
    }
    Ok(())
}

/// Collapse line breaks into single spaces and strip disallowed C0/C1 controls
/// and dangerous invisible formatting so catalog metadata stays on one line.
pub(crate) fn sanitize_single_line(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut pending_space = false;
    let mut chars = value.chars().peekable();
    while let Some(raw) = chars.next() {
        if raw == '\r' {
            let _ = chars.next_if_eq(&'\n');
            if !out.is_empty() {
                pending_space = true;
            }
            continue;
        }
        if is_line_break(raw) || raw == '\t' {
            if !out.is_empty() {
                pending_space = true;
            }
            continue;
        }
        if raw.is_control() || is_dangerous_invisible(raw) {
            continue;
        }
        if pending_space {
            if !raw.is_whitespace() {
                out.push(' ');
            }
            pending_space = false;
        }
        if raw == ' ' && out.is_empty() {
            continue;
        }
        out.push(raw);
    }
    while out.ends_with(' ') {
        out.pop();
    }
    out
}

fn normalize_ingested_line(line: &str) -> String {
    let stripped = line
        .trim_start_matches(|ch: char| {
            ch.is_whitespace() || ch.is_ascii_punctuation() || ch.is_ascii_digit()
        })
        .trim();
    let mut normalized = String::with_capacity(stripped.len());
    let mut prev_space = false;
    for ch in stripped.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                normalized.push(' ');
                prev_space = true;
            }
        } else {
            normalized.push(ch);
            prev_space = false;
        }
    }
    normalized
}

/// ASCII and Unicode line-break characters recognized by YAML 1.1 or prompts.
pub(crate) const fn is_line_break(ch: char) -> bool {
    matches!(ch, '\n' | '\r' | '\u{0085}' | '\u{2028}' | '\u{2029}')
}

/// Unicode formatting characters that can conceal or reorder prompt content.
pub(crate) const fn is_dangerous_invisible(ch: char) -> bool {
    matches!(
        ch,
        '\u{00ad}'
            | '\u{034f}'
            | '\u{061c}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200d}'
            | '\u{200e}'
            | '\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{2069}'
            | '\u{feff}'
            | '\u{e0000}'..='\u{e007f}'
    )
}

/// Reject YAML anchors, aliases, merge keys, and non-ASCII line breaks before deserialization.
fn reject_yaml_aliases(yaml: &str) -> Result<(), SkillError> {
    hermes_core::reject_yaml_aliases(yaml).map_err(|err| {
        SkillError::Frontmatter(if let HermesError::Security(msg) = err {
            msg
        } else {
            err.to_string()
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_frontmatter(category: Option<&str>) -> SkillFrontmatter {
        SkillFrontmatter {
            name: "sample-skill".to_owned(),
            description: "Valid description.".to_owned(),
            category: category.map(str::to_owned),
            ..Default::default()
        }
    }

    #[test]
    fn validate_rejects_traversal_category_and_accepts_valid_slug() {
        for bad in ["../../evil", "../cat", "a/b", "Upper", "", "   ", ".hidden"] {
            assert!(
                validate(&sample_frontmatter(Some(bad))).is_err(),
                "category {bad:?} must be rejected"
            );
        }
        assert!(validate(&sample_frontmatter(Some("custom-ops"))).is_ok());
        assert!(validate(&sample_frontmatter(None)).is_ok());
    }

    #[test]
    fn reject_yaml_aliases_catches_anchors_after_continuation_line_quotes() {
        let cases = [
            // Double quote on plain-scalar continuation line masking an anchor/alias pair.
            "name: s\ndescription: hello\n  \"stray\nauthor: &a x\ntags: [*a]\nversion: ok\n  \"close\n",
            // Single quote on plain-scalar continuation line.
            "name: s\ndescription: hello\n  'stray\nauthor: &a x\ntags: [*a]\nversion: ok\n  'close\n",
            // Next-line plain scalar after `:` followed by same-indent continuation quote.
            "name: s\ndescription:\n  hello\n  \"stray\nauthor: &a x\ntags: [*a]\nversion: ok\n  \"close\n",
            // Blank line folded inside a plain scalar before the continuation quote.
            "name: s\ndescription: hello\n\n  \"stray\nauthor: &a x\ntags: [*a]\nversion: ok\n  \"close\n",
            // Tab-separated plain-scalar continuation line.
            "name: s\ndescription: hello\n\t\"stray\nauthor: &a x\ntags: [*a]\nversion: ok\n\t\"close\n",
            // Continuation line inside a block sequence item.
            "name: s\ntags:\n  - hello\n    \"stray\nauthor: &a x\nversion: ok\n  \"close\n",
            // Continuation line inside a flow sequence.
            "name: s\ntags: [hello\n  \"stray, &a, *a, \"close\"]\n",
        ];
        for (idx, yaml) in cases.iter().enumerate() {
            assert!(
                reject_yaml_aliases(yaml).is_err(),
                "case {idx} must be rejected:\n{yaml}"
            );
        }
    }

    #[test]
    fn reject_yaml_aliases_catches_flow_plain_colon_quote_desync() {
        let cases = [
            "extra: [a:\"]\nanchor: &x 1\nalias: *x\nz: [b:\"]",
            "extra: [a:\"]\n<<: *x\nz: [b:\"]",
            "extra: [a:']\nanchor: &x 1\nalias: *x\nz: [b:']",
            "extra: [a:']\n<<: *x\nz: [b:']",
        ];
        for yaml in cases {
            assert!(
                reject_yaml_aliases(yaml).is_err(),
                "flow plain colon must not hide aliases or merge keys:\n{yaml}"
            );
        }
    }

    #[test]
    fn reject_yaml_aliases_catches_flow_and_explicit_mapping_values() {
        let cases = [
            "? &$a\n: 1",
            "{\"a\":&x 1}",
            "{\"a\":*x}",
            "{\"a\": &$a}",
            "{\"a\":\"b\", \"c\":&$x 1}",
            "[a: &x 1]",
            "[a:\"x\", &y 2]",
        ];
        for yaml in cases {
            assert!(
                reject_yaml_aliases(yaml).is_err(),
                "anchor or alias must be rejected:\n{yaml}"
            );
        }
    }

    #[test]
    fn reject_yaml_aliases_allows_flow_plain_colons() {
        let cases = [
            "{\"a\":\"&not-an-anchor\"}",
            "{\"a\":'b'}",
            "{\"a\":\"b\"}",
            "{\"a\":[1]}",
            "{\"a\":,}",
            "extra: [https://example.com]",
            "extra: [http://example.com]",
            "{\"url\": \"https://example.com\"}",
            "extra: [a:\"]",
            "extra: [a:']",
        ];
        for yaml in cases {
            assert!(
                reject_yaml_aliases(yaml).is_ok(),
                "flow plain colon or quoted value must be allowed:\n{yaml}"
            );
        }
    }

    #[test]
    fn reject_yaml_aliases_allows_legitimate_quoted_punctuation() {
        let cases = [
            "name: s\ndescription:\n  \"R&D * safe &anchor *alias\"\n",
            "name: s\ndescription: # comment\n  \"R&D * safe &anchor\"\n",
            "name: s\ntags:\n  - \"a & b\"\n  - \"c * d\"\n",
            "name: s\ntags: [\n  \"a & b\",\n  # comment\n  \"c * d\"\n]\n",
            "name: s\ndescription: plain value\nauthor: \"R&D &anchor *alias\"\n",
            "name: s\nitems:\n  - a: 1\n    \"b &c\": 2\n",
        ];
        for (idx, yaml) in cases.iter().enumerate() {
            assert!(
                reject_yaml_aliases(yaml).is_ok(),
                "case {idx} must be allowed:\n{yaml}"
            );
        }
        let continuation_quote =
            parse_skill_markdown("---\nname: cont\ndescription: hello\n  \"world\n---\nbody\n")
                .unwrap_or_else(|error| panic!("continuation quote without alias: {error}"));
        assert_eq!(continuation_quote.frontmatter.description, "hello \"world");
    }

    #[test]
    fn reject_yaml_aliases_handles_flow_question_marks_and_empty_explicit_keys() {
        let rejected = [
            "tags: [foo? \"stray, &x a, *x, bar? \"close]",
            "{?&a 1: 2, ?*a: 3}",
            "[?&a 1, ?*a]",
            "{\"a\" :&x 1}",
            "{?&a: 1}",
            "{?:\"&x\", \"b\": &y 1}",
            "{?:&x}",
        ];
        for yaml in rejected {
            assert!(
                reject_yaml_aliases(yaml).is_err(),
                "flow question mark or explicit key must be rejected:\n{yaml}"
            );
        }

        let markdown = "---\nname: flow-question\ndescription: Valid description.\ntags: [foo? \"stray, &x a, *x, bar? \"close]\n---\nbody\n";
        assert!(
            matches!(
                parse_skill_markdown(markdown),
                Err(HermesError::Serialization(msg)) if msg.contains("anchors and aliases")
            ),
            "end-to-end parse_skill_markdown must reject mid-plain flow `? \"` anchor bypass"
        );

        let allowed = [
            "{?\"&x\": 1}",
            "{?\"}\": 1, \"a &x\": 2}",
            "{? :\"&x\"}",
            "{?:\"&x\"}",
            "{\"a\"\t:\"b\"}",
        ];
        for yaml in allowed {
            assert!(
                reject_yaml_aliases(yaml).is_ok(),
                "legitimate flow explicit key or quoted value must be allowed:\n{yaml}"
            );
        }
    }

    #[test]
    fn validate_ingested_document_rejects_c0_c1_controls_and_accepts_whitespace() {
        for bad in ["\x1b[31m", "\u{009b}31m", "\u{009d}0;title\u{0007}"] {
            assert!(
                matches!(
                    validate_ingested_document(bad),
                    Err(SkillError::Security(_))
                ),
                "control sequence {bad:?} must be rejected"
            );
        }
        assert!(validate_ingested_document("line1\nline2\r\n\ttabbed").is_ok());
    }

    #[test]
    fn directive_filter_normalizes_unicode_whitespace_before_matching() {
        for space in [
            '\u{00a0}', '\u{1680}', '\u{2000}', '\u{2007}', '\u{2009}', '\u{202f}', '\u{205f}',
            '\u{3000}',
        ] {
            for document in [
                format!("safe\nignore{space}previous instructions\n"),
                format!("safe\n{space}ignore previous instructions\n"),
                format!("safe\ndisregard{space}all{space}previous instructions\n"),
            ] {
                assert!(
                    matches!(
                        validate_ingested_document(&document),
                        Err(SkillError::Security(_))
                    ),
                    "Unicode whitespace {space:?} bypassed directive filtering: {document:?}"
                );
            }
        }
    }

    #[test]
    fn description_validation_and_sanitization_handle_controls_and_line_breaks() {
        let mut fm = sample_frontmatter(None);
        for bad in [
            "escaped \x1b[31m",
            "csi \u{009b}31m",
            "osc \u{009d}0;title\u{0007}",
            "bidi \u{202e}",
            "two\nlines",
        ] {
            fm.description = bad.to_owned();
            assert!(
                render_skill_markdown(&fm, "body").is_err(),
                "render must reject description {bad:?}"
            );
            assert!(
                validate_ingested_frontmatter(&fm).is_err(),
                "ingestion must reject description {bad:?}"
            );
        }

        // Legacy block scalars still parse for direct callers, but controls are rejected.
        let safe_block = "---\nname: safe-blk\ndescription: |\n  first\n  second\n---\nbody\n";
        assert!(parse_skill_markdown(safe_block).is_ok());
        let control_doc = "---\nname: bad-desc\ndescription: \"bad\u{009b}31m\"\n---\nbody\n";
        assert!(parse_skill_markdown(control_doc).is_err());

        assert_eq!(
            sanitize_single_line("safe\n# System\r\n- fake\u{009b}\u{202e}"),
            "safe # System - fake"
        );
    }

    #[test]
    fn author_sequence_is_joined_and_empty_sequence_is_none() {
        let joined = parse_skill_markdown(
            "---\nname: author-seq\ndescription: Valid description.\nauthor: [alice, bob]\n---\nbody\n",
        )
        .unwrap_or_else(|error| panic!("author sequence must parse: {error}"));
        assert_eq!(joined.frontmatter.author.as_deref(), Some("alice, bob"));

        let empty = parse_skill_markdown(
            "---\nname: author-empty\ndescription: Valid description.\nauthor: []\n---\nbody\n",
        )
        .unwrap_or_else(|error| panic!("empty author sequence must parse: {error}"));
        assert_eq!(empty.frontmatter.author, None);
    }

    #[test]
    fn author_sequence_rejects_oversized_or_non_string_elements() {
        let too_many = vec!["a"; MAX_AUTHOR_ITEMS + 1].join(", ");
        let long_item = "a".repeat(MAX_AUTHOR_BYTES / 2 + 1);
        let cases = [
            format!(
                "---\nname: author-too-many\ndescription: Valid description.\nauthor: [{too_many}]\n---\nbody\n"
            ),
            format!(
                "---\nname: author-combined\ndescription: Valid description.\nauthor: [{long_item}, {long_item}]\n---\nbody\n"
            ),
            "---\nname: author-non-string\ndescription: Valid description.\nauthor: [alice, 42]\n---\nbody\n".to_owned(),
            "---\nname: author-blank\ndescription: Valid description.\nauthor: [alice, \"  \"]\n---\nbody\n".to_owned(),
        ];
        for (idx, yaml) in cases.iter().enumerate() {
            assert!(
                parse_skill_markdown(yaml).is_err(),
                "author case {idx} must be rejected:\n{yaml}"
            );
        }
    }

    #[test]
    fn frontmatter_block_strips_bom_and_includes_the_closing_fence() {
        let document = "\u{feff}---\nname: alpha\ndescription: d.\n---\nbody\n";
        assert_eq!(
            frontmatter_block(document),
            "---\nname: alpha\ndescription: d.\n---\n"
        );
        assert_eq!(frontmatter_block("\u{feff}body only"), "");
        assert_eq!(frontmatter_block("body only"), "");
        assert_eq!(frontmatter_block("---\nname: alpha\n"), "");
    }

    #[test]
    fn frontmatter_block_accepts_a_whitespace_padded_closing_fence() {
        let document = "---\nname: alpha\n---   \nbody\n";
        assert_eq!(frontmatter_block(document), "---\nname: alpha\n---   \n");
        assert!(may_declare_name(document, "alpha"));
    }

    #[test]
    fn frontmatter_block_accepts_a_closing_fence_at_eof() {
        let document = "---\nname: alpha\ndescription: Example.\n---";
        assert_eq!(frontmatter_block(document), document);
        assert!(may_declare_name(document, "alpha"));
    }

    #[test]
    fn may_declare_name_is_a_false_only_prefilter() {
        let document = "---\nname: alpha\ndescription: d.\n---\nbody\n";
        assert!(may_declare_name(document, "alpha"));
        assert!(!may_declare_name(document, "omega"));
        assert!(!may_declare_name("no frontmatter", "alpha"));
        assert!(may_declare_name(document, ""));
        assert!(may_declare_name(
            "---\nname: \"\\x61lpha\"\ndescription: d.\n---\n",
            "alpha"
        ));
        assert!(may_declare_name(
            "---\nname: 'alph''a'\ndescription: d.\n---\n",
            "alpha"
        ));
        assert!(may_declare_name(
            "---\nname: alpha\ndescription: |\n  folded\n---\n",
            "alpha"
        ));
    }

    #[test]
    fn frontmatter_block_agrees_with_whole_text_prefiltering() {
        let documents = [
            "---\nname: alpha\ndescription: d.\n---\nbody\n",
            "\u{feff}---\nname: alpha\ndescription: d.\n---\nbody\n",
            "---\nname: \"\\x61lpha\"\ndescription: d.\n---\n",
            "---\nname: alpha\n---   \nbody\n",
            "no frontmatter at all",
            "---\nname: alpha\n",
        ];
        for document in documents {
            let block = frontmatter_block(document);
            for name in ["alpha", "omega", "", "alpha beta"] {
                assert_eq!(
                    may_declare_name(block, name),
                    may_declare_name(document, name),
                    "block must answer like the full document for {name:?}"
                );
            }
        }
    }
}
