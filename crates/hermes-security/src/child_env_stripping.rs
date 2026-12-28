//! Child-process environment scrubbing for profile-suffixed, managed-config, and
//! plugin-declared credentials.
//!
//! A model-run child process must not inherit a credential merely because the
//! credential is also spelled with a profile suffix. Hermes stores a
//! profile-scoped credential as `<KEY>__<PROFILE>` (and accepts the single
//! underscore spelling `<KEY>_<PROFILE>`); that spelling is the same credential
//! as `<KEY>`, so an external child that is refused `<KEY>` is refused its
//! profile-suffixed spellings too. The bound profile, the launch profile, and
//! the target profile are judged one at a time because one profile name can end
//! with another (`work` and `key-work`).
//!
//! A child Hermes runs for itself (a gateway, an internal helper, or a
//! `key_cmd`) keeps the suffixed spelling: its own configuration may name that
//! very variable. Exact always-withheld names are still removed from it.
//!
//! Managed-config credential names and plugin-declared secret names are
//! credentials of the provider/tool tier: they are withheld from external
//! children and kept for Hermes's own children. The variables that redirect the
//! managed-config location are withheld from external children as well.

use std::collections::{BTreeMap, BTreeSet};

/// An environment map keyed by the variable name as the child would receive it.
pub type EnvMap = BTreeMap<String, String>;

/// Which kind of child process an environment is being built for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChildProcessKind {
    /// A model-run child: a terminal, `execute_code` script, or tool subprocess.
    External,
    /// A child Hermes starts for itself, such as a gateway or `key_cmd`.
    HermesInternal,
}

/// Environment variables that relocate or override Hermes's managed scope.
///
/// These are operator controls rather than credentials, but an untrusted child
/// that can rewrite them can redirect later configuration reads, so external
/// children do not receive them.
pub const MANAGED_CONFIG_OVERRIDE_ENV_KEYS: &[&str] = &[
    "HERMES_MANAGED_DIR",
    "HERMES_MANAGED_CONFIG",
    "HERMES_MANAGED_CONFIG_DIR",
    "HERMES_CONFIG",
    "HERMES_CONFIG_PATH",
];

/// The profiles a child environment is judged for.
///
/// The three fields stay separate on purpose. Merging them would let a shorter
/// profile name consume the suffix of a longer one; each lookup is applied to
/// the name independently and any match with a withheld base withholds the
/// variable.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProfileSuffixes {
    bound: Option<String>,
    launch: Option<String>,
    target: Option<String>,
}

impl ProfileSuffixes {
    /// Create an empty profile set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Judge the profile the current process is bound to.
    #[must_use]
    pub fn with_bound(mut self, profile: &str) -> Self {
        self.bound = normalize_profile(profile);
        self
    }

    /// Judge the profile the process was launched with.
    #[must_use]
    pub fn with_launch(mut self, profile: &str) -> Self {
        self.launch = normalize_profile(profile);
        self
    }

    /// Judge the profile whose home the child is being built for.
    #[must_use]
    pub fn with_target(mut self, profile: &str) -> Self {
        self.target = normalize_profile(profile);
        self
    }

    /// Iterate over the judged profiles, one at a time and without merging.
    pub fn profiles(&self) -> impl Iterator<Item = &str> + '_ {
        self.bound
            .iter()
            .chain(self.launch.iter())
            .chain(self.target.iter())
            .map(String::as_str)
    }

    /// The `<BASE>__<PROFILE>` and `<BASE>_<PROFILE>` spellings of `base` for
    /// every judged profile.
    ///
    /// The result is upper-folded like every membership set this module uses.
    #[must_use]
    pub fn suffixed_names(&self, base: &str) -> BTreeSet<String> {
        let folded_base = base.trim().to_ascii_uppercase();
        let mut names = BTreeSet::new();
        if !is_env_key_name(&folded_base) {
            return names;
        }
        for profile in self.profiles() {
            names.insert(format!("{folded_base}__{profile}"));
            names.insert(format!("{folded_base}_{profile}"));
        }
        names
    }
}

/// A fail-closed policy for scrubbing a child environment.
///
/// The default policy withholds the [`MANAGED_CONFIG_OVERRIDE_ENV_KEYS`] from
/// external children. Callers add the names their profile and plugins declare.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChildEnvPolicy {
    always_withheld: BTreeSet<String>,
    external_withheld: BTreeSet<String>,
    managed_overrides: BTreeSet<String>,
    profiles: ProfileSuffixes,
}

impl Default for ChildEnvPolicy {
    fn default() -> Self {
        let mut policy = Self {
            always_withheld: BTreeSet::new(),
            external_withheld: BTreeSet::new(),
            managed_overrides: BTreeSet::new(),
            profiles: ProfileSuffixes::default(),
        };
        extend_names(
            &mut policy.managed_overrides,
            MANAGED_CONFIG_OVERRIDE_ENV_KEYS,
        );
        policy
    }
}

impl ChildEnvPolicy {
    /// Create a policy that already withholds the managed-config overrides.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Withhold `names` from every child, including Hermes's own children.
    ///
    /// This is the Tier-1 set: names Hermes never lets a child inherit.
    #[must_use]
    pub fn with_always_withheld(mut self, names: &[&str]) -> Self {
        extend_names(&mut self.always_withheld, names);
        self
    }

    /// Withhold `names` from external children only.
    #[must_use]
    pub fn with_external_withheld(mut self, names: &[&str]) -> Self {
        extend_names(&mut self.external_withheld, names);
        self
    }

    /// Withhold the environment names a plugin declares as its own secrets.
    ///
    /// A plugin secret name may look public (`USERBASE_PIN`, `XDG_PROBE_SEAT`),
    /// so it cannot be recognized by shape. The manifest that declares it is
    /// the authority.
    #[must_use]
    pub fn with_plugin_secret_names(mut self, names: &[&str]) -> Self {
        extend_names(&mut self.external_withheld, names);
        self
    }

    /// Withhold the credential names declared by the managed-scope config.
    ///
    /// An administrator's `key_env`, `api_key`, or remote MCP header is merged
    /// into every profile's config, so its variable is a Hermes credential in
    /// every profile.
    #[must_use]
    pub fn with_managed_config_names(mut self, names: &[&str]) -> Self {
        extend_names(&mut self.external_withheld, names);
        self
    }

    /// Withhold additional managed-config override variables from external
    /// children. The built-in set is already present.
    #[must_use]
    pub fn with_managed_config_overrides(mut self, names: &[&str]) -> Self {
        extend_names(&mut self.managed_overrides, names);
        self
    }

    /// Judge these profile suffixes as well.
    #[must_use]
    pub fn with_profiles(mut self, profiles: ProfileSuffixes) -> Self {
        self.profiles = profiles;
        self
    }

    /// Return whether `name` is withheld for `kind`.
    ///
    /// Matching is ASCII-case-insensitive because the Windows environment block
    /// is. A profile-suffixed name is withheld only when its base is withheld
    /// and only for an external child.
    #[must_use]
    pub fn is_withheld(&self, name: &str, kind: ChildProcessKind) -> bool {
        let folded = name.to_ascii_uppercase();
        if self.always_withheld.contains(&folded) {
            return true;
        }
        if kind == ChildProcessKind::HermesInternal {
            return false;
        }
        if self.external_withheld.contains(&folded) || self.managed_overrides.contains(&folded) {
            return true;
        }
        for profile in self.profiles.profiles() {
            if let Some(base) = profile_alias(&folded, profile)
                && (self.always_withheld.contains(base)
                    || self.external_withheld.contains(base)
                    || self.managed_overrides.contains(base))
            {
                return true;
            }
        }
        false
    }

    /// Scrub `env`, returning the environment an external or internal child gets.
    #[must_use]
    pub fn scrub(&self, env: &EnvMap, kind: ChildProcessKind) -> EnvMap {
        env.iter()
            .filter(|(name, _)| !self.is_withheld(name.as_str(), kind))
            .map(|(name, value)| (name.as_str().to_owned(), value.as_str().to_owned()))
            .collect()
    }

    /// The variable names whose values belong in a redaction set.
    ///
    /// This includes every withheld credential name and every profile-suffixed
    /// spelling of it.
    #[must_use]
    pub fn redaction_names(&self) -> BTreeSet<String> {
        let mut names = self.external_withheld.clone();
        names.extend(self.always_withheld.iter().cloned());
        for base in self
            .external_withheld
            .iter()
            .chain(self.always_withheld.iter())
        {
            names.extend(self.profiles.suffixed_names(base));
        }
        names
    }

    /// Collect the non-empty values of withheld credentials from `env`.
    ///
    /// A plugin secret value and its profile-suffixed spelling are both
    /// included, so an `execute_code` redaction set cannot miss the second
    /// spelling of a declared secret.
    #[must_use]
    pub fn redaction_values(&self, env: &EnvMap) -> BTreeSet<String> {
        let names = self.redaction_names();
        let mut values = BTreeSet::new();
        for (name, value) in env {
            if value.is_empty() {
                continue;
            }
            let folded = name.to_ascii_uppercase();
            if names.contains(&folded) {
                values.insert(value.clone());
            }
        }
        values
    }
}

/// Return the `<BASE>` when `folded_name` is `<BASE>__<PROFILE>` or
/// `<BASE>_<PROFILE>`.
fn profile_alias<'a>(folded_name: &'a str, profile: &str) -> Option<&'a str> {
    let head = folded_name.strip_suffix(profile)?;
    if let Some(base) = head.strip_suffix("__") {
        return (!base.is_empty()).then_some(base);
    }
    if let Some(base) = head.strip_suffix('_') {
        return (!base.is_empty()).then_some(base);
    }
    None
}

/// Normalize one profile name for suffix matching.
fn normalize_profile(profile: &str) -> Option<String> {
    let trimmed = profile.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut normalized = String::with_capacity(trimmed.len());
    for character in trimmed.chars() {
        if character == '-' {
            normalized.push('_');
        } else if character.is_ascii_alphanumeric() || character == '_' {
            normalized.push(character.to_ascii_uppercase());
        } else {
            return None;
        }
    }
    Some(normalized)
}

/// Return whether `name` can be stored in an environment block at all.
fn is_env_key_name(name: &str) -> bool {
    !name.is_empty() && !name.contains('=') && !name.contains('\0')
}

/// Fold and add `names` to `target`.
fn extend_names(target: &mut BTreeSet<String>, names: &[&str]) {
    for name in names {
        let folded = name.trim().to_ascii_uppercase();
        if is_env_key_name(&folded) {
            target.insert(folded);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;

    fn env(pairs: &[(&str, &str)]) -> EnvMap {
        pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect()
    }

    fn keys(map: &EnvMap) -> Vec<&str> {
        map.keys().map(String::as_str).collect()
    }

    #[test]
    fn profile_suffixed_provider_credentials_are_withheld_from_external_children() {
        let map = env(&[
            ("OPENAI_API_KEY", "base-secret"),
            ("OPENAI_API_KEY__WORK", "double-secret"),
            ("OPENAI_API_KEY_WORK", "single-secret"),
            ("OPENAI_API_KEY_NOTE", "public-note"),
            ("PATH", "/usr/bin"),
        ]);
        let policy = ChildEnvPolicy::new()
            .with_external_withheld(&["OPENAI_API_KEY"])
            .with_profiles(ProfileSuffixes::new().with_bound("work"));
        let scrubbed = policy.scrub(&map, ChildProcessKind::External);
        assert_eq!(keys(&scrubbed), vec!["OPENAI_API_KEY_NOTE", "PATH"]);
        assert_eq!(scrubbed["PATH"], "/usr/bin");
        assert_eq!(scrubbed["OPENAI_API_KEY_NOTE"], "public-note");
    }

    #[test]
    fn hermes_internal_children_keep_profile_suffixed_credentials() {
        let map = env(&[
            ("OPENAI_API_KEY", "base-secret"),
            ("OPENAI_API_KEY__WORK", "double-secret"),
            ("HERMES_VAULT_TOKEN", "always-secret"),
            ("HERMES_VAULT_TOKEN__WORK", "internal-suffixed"),
        ]);
        let policy = ChildEnvPolicy::new()
            .with_always_withheld(&["HERMES_VAULT_TOKEN"])
            .with_external_withheld(&["OPENAI_API_KEY"])
            .with_profiles(ProfileSuffixes::new().with_bound("work"));
        let scrubbed = policy.scrub(&map, ChildProcessKind::HermesInternal);
        assert_eq!(
            keys(&scrubbed),
            vec![
                "HERMES_VAULT_TOKEN__WORK",
                "OPENAI_API_KEY",
                "OPENAI_API_KEY__WORK"
            ]
        );
    }

    #[test]
    fn bound_and_target_suffixes_are_judged_separately() {
        let map = env(&[
            ("OPENAI_API_KEY", "base-secret"),
            ("OPENAI_API_KEY__WORK", "bound-secret"),
            ("OPENAI_API_KEY__KEY_WORK", "target-secret"),
        ]);
        let bound_only = ChildEnvPolicy::new()
            .with_external_withheld(&["OPENAI_API_KEY"])
            .with_profiles(ProfileSuffixes::new().with_bound("work"));
        let scrubbed = bound_only.scrub(&map, ChildProcessKind::External);
        assert_eq!(keys(&scrubbed), vec!["OPENAI_API_KEY__KEY_WORK"]);

        let target_only = ChildEnvPolicy::new()
            .with_external_withheld(&["OPENAI_API_KEY"])
            .with_profiles(ProfileSuffixes::new().with_target("key-work"));
        let scrubbed = target_only.scrub(&map, ChildProcessKind::External);
        assert_eq!(keys(&scrubbed), vec!["OPENAI_API_KEY__WORK"]);
    }

    #[test]
    fn a_longer_profile_name_can_end_with_a_shorter_one() {
        let map = env(&[
            ("OPENAI_API_KEY__WORK", "short-profile"),
            ("OPENAI_API_KEY__KEY_WORK", "long-profile"),
        ]);
        let policy = ChildEnvPolicy::new()
            .with_external_withheld(&["OPENAI_API_KEY"])
            .with_profiles(
                ProfileSuffixes::new()
                    .with_bound("work")
                    .with_target("key-work"),
            );
        let scrubbed = policy.scrub(&map, ChildProcessKind::External);
        assert!(scrubbed.is_empty(), "both profile spellings are the key");
    }

    #[test]
    fn profile_dashes_fold_to_underscores_and_names_fold_to_uppercase() {
        let map = env(&[
            ("openai_api_key__key_work", "lowercase"),
            ("OPENAI_API_KEY_KEY_WORK", "single-underscore"),
        ]);
        let policy = ChildEnvPolicy::new()
            .with_external_withheld(&["openai_api_key"])
            .with_profiles(ProfileSuffixes::new().with_target("key-work"));
        let scrubbed = policy.scrub(&map, ChildProcessKind::External);
        assert!(scrubbed.is_empty(), "case and dash folding applies");
    }

    #[test]
    fn managed_config_overrides_are_withheld_only_from_external_children() {
        let map = env(&[
            ("HERMES_MANAGED_DIR", "/etc/hermes-managed"),
            ("HERMES_MANAGED_DIR__WORK", "/etc/elsewhere"),
            ("HERMES_HOME", "/home/operator/.hermes"),
        ]);
        let policy = ChildEnvPolicy::new().with_profiles(ProfileSuffixes::new().with_bound("work"));
        let external = policy.scrub(&map, ChildProcessKind::External);
        assert_eq!(keys(&external), vec!["HERMES_HOME"]);
        let internal = policy.scrub(&map, ChildProcessKind::HermesInternal);
        assert_eq!(internal, map);
    }

    #[test]
    fn managed_config_credentials_are_withheld_only_from_external_children() {
        let map = env(&[
            ("ACME_API_KEY", "managed-secret"),
            ("ACME_API_KEY__WORK", "managed-profile-secret"),
            ("PATH", "/usr/bin"),
        ]);
        let policy = ChildEnvPolicy::new()
            .with_managed_config_names(&["ACME_API_KEY"])
            .with_profiles(ProfileSuffixes::new().with_bound("work"));
        let external = policy.scrub(&map, ChildProcessKind::External);
        assert_eq!(keys(&external), vec!["PATH"]);
        let internal = policy.scrub(&map, ChildProcessKind::HermesInternal);
        assert_eq!(internal, map);
    }

    #[test]
    fn plugin_declared_secret_names_are_withheld_even_when_they_look_public() {
        let map = env(&[
            ("USERBASE_PIN", "plugin-secret"),
            ("XDG_PROBE_SEAT", "plugin-seat"),
            ("LANGTOOL_REQUIRED_PHRASE", "plugin-phrase"),
            ("USERBASE_REGION", "eu"),
            ("LANGTOOL_PLAIN_ENV", "plain"),
            ("USER_PLAIN_VAR", "plain"),
        ]);
        let policy = ChildEnvPolicy::new().with_plugin_secret_names(&[
            "USERBASE_PIN",
            "XDG_PROBE_SEAT",
            "LANGTOOL_REQUIRED_PHRASE",
        ]);
        let scrubbed = policy.scrub(&map, ChildProcessKind::External);
        assert_eq!(
            keys(&scrubbed),
            vec!["LANGTOOL_PLAIN_ENV", "USERBASE_REGION", "USER_PLAIN_VAR"]
        );
    }

    #[test]
    fn plugin_secret_profile_spellings_are_withheld_and_redacted() {
        let map = env(&[
            ("USERBASE_PIN", "base-value"),
            ("USERBASE_PIN__WORK", "profile-value"),
            ("USERBASE_PIN__EMPTY", ""),
        ]);
        let policy = ChildEnvPolicy::new()
            .with_plugin_secret_names(&["USERBASE_PIN"])
            .with_profiles(ProfileSuffixes::new().with_bound("work"));
        assert!(policy.is_withheld("USERBASE_PIN__WORK", ChildProcessKind::External));
        let values = policy.redaction_values(&map);
        assert!(values.contains("base-value"));
        assert!(values.contains("profile-value"));
        assert!(!values.contains(""));
        let names = policy.redaction_names();
        assert!(names.contains("USERBASE_PIN"));
        assert!(names.contains("USERBASE_PIN__WORK"));
        assert!(names.contains("USERBASE_PIN_WORK"));
    }

    #[test]
    fn empty_and_invalid_profiles_do_not_panic_or_match() {
        let map = env(&[("OPENAI_API_KEY", "secret")]);
        let policy = ChildEnvPolicy::new()
            .with_external_withheld(&["OPENAI_API_KEY", "", "BAD=NAME"])
            .with_profiles(
                ProfileSuffixes::new()
                    .with_bound("")
                    .with_launch("   ")
                    .with_target("bad/profile"),
            );
        let scrubbed = policy.scrub(&map, ChildProcessKind::External);
        assert!(scrubbed.is_empty());
        assert!(policy.redaction_values(&map).contains("secret"));
    }

    #[test]
    fn suffixed_names_cover_both_separators_for_every_judged_profile() {
        let profiles = ProfileSuffixes::new()
            .with_bound("work")
            .with_launch("launch")
            .with_target("target");
        let names = profiles.suffixed_names("token");
        assert_eq!(
            names,
            BTreeSet::from([
                "TOKEN_LAUNCH".to_owned(),
                "TOKEN_TARGET".to_owned(),
                "TOKEN_WORK".to_owned(),
                "TOKEN__LAUNCH".to_owned(),
                "TOKEN__TARGET".to_owned(),
                "TOKEN__WORK".to_owned(),
            ])
        );
    }
}
