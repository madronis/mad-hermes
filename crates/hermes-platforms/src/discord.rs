//! Which mentions a Discord message may ping: one policy for the live client
//! and the REST sender.
//!
//! The live client and the out-of-process REST sender share one policy: a
//! message never pings `@everyone`, `@here`, or a role unless the operator
//! opts in, while user and replied-user pings stay on. Without the
//! `allowed_mentions` key a REST send parses every mention in the text, so a
//! cron or `hermes send` message carrying `@everyone` would ping the whole
//! server even though the live path blocks it.
//!
//! `allow_all_mentions_in_direct_sends` is its own key because
//! `allow_mentions.*` also governs the bot's replies, and a script that pages
//! a role should not have to let the model do the same in chat.

#![forbid(unsafe_code)]

use serde_json::{Map, Value};

/// The words a boolean environment variable or YAML value accepts as true.
const TRUE_WORDS: [&str; 4] = ["true", "1", "yes", "on"];

/// The four mention permissions a Discord send may grant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct MentionFlags {
    /// Whether `@everyone` and `@here` ping.
    pub everyone: bool,
    /// Whether `@role` pings.
    pub roles: bool,
    /// Whether `@user` pings.
    pub users: bool,
    /// Whether the reply-ping author pings.
    pub replied_user: bool,
}

impl Default for MentionFlags {
    fn default() -> Self {
        Self {
            everyone: false,
            roles: false,
            users: true,
            replied_user: true,
        }
    }
}

/// Resolve the four mention permissions from the profile's `extra` config and
/// the process environment.
///
/// Override via `discord.allow_mentions.*` in config.yaml
/// (`extra["allow_mentions"]`, per profile) or env - a secondary multiplex
/// profile never sees the default profile's env:
///
/// - `DISCORD_ALLOW_MENTION_EVERYONE` default false - `@everyone` + `@here`
/// - `DISCORD_ALLOW_MENTION_ROLES` default false - `@role` pings
/// - `DISCORD_ALLOW_MENTION_USERS` default true - `@user` pings
/// - `DISCORD_ALLOW_MENTION_REPLIED_USER` default true - reply-ping author
///
/// An explicit (scoped) env value wins over this profile's YAML, which wins
/// over the safe default; a scoped miss never reads another profile's bridged
/// env, and an explicit `=false` beats `everyone: true`.
#[must_use]
pub fn allow_mentions_flags(extra: Option<&Map<String, Value>>) -> MentionFlags {
    resolve_mentions_flags(extra, |name| {
        std::env::var_os(name).map(|value| value.to_string_lossy().into_owned())
    })
}

fn resolve_mentions_flags(
    extra: Option<&Map<String, Value>>,
    env: impl Fn(&str) -> Option<String>,
) -> MentionFlags {
    let configured = extra
        .and_then(|extra| extra.get("allow_mentions"))
        .and_then(Value::as_object);
    MentionFlags {
        everyone: mention_flag(
            configured,
            "everyone",
            "DISCORD_ALLOW_MENTION_EVERYONE",
            false,
            &env,
        ),
        roles: mention_flag(
            configured,
            "roles",
            "DISCORD_ALLOW_MENTION_ROLES",
            false,
            &env,
        ),
        users: mention_flag(
            configured,
            "users",
            "DISCORD_ALLOW_MENTION_USERS",
            true,
            &env,
        ),
        replied_user: mention_flag(
            configured,
            "replied_user",
            "DISCORD_ALLOW_MENTION_REPLIED_USER",
            true,
            &env,
        ),
    }
}

fn mention_flag(
    configured: Option<&Map<String, Value>>,
    key: &str,
    env_name: &str,
    default: bool,
    env: &dyn Fn(&str) -> Option<String>,
) -> bool {
    if let Some(raw) = env(env_name)
        && !raw.trim().is_empty()
    {
        return parse_true_word(&raw);
    }
    let Some(value) = configured.and_then(|configured| configured.get(key)) else {
        return default;
    };
    if let Value::Bool(flag) = value {
        return *flag;
    }
    if let Value::Null = value {
        return default;
    }
    let text = match value {
        Value::String(raw) => raw.clone(),
        other => other.to_string(),
    };
    if text.trim().is_empty() {
        return default;
    }
    parse_true_word(&text)
}

fn parse_true_word(raw: &str) -> bool {
    TRUE_WORDS.contains(&raw.trim().to_ascii_lowercase().as_str())
}

/// REST `allowed_mentions` body for the out-of-process sender.
///
/// Same policy as the live client. `discord.allow_all_mentions_in_direct_sends:
/// true` exempts these sends (`hermes send`, the `send_message` tool, cron's
/// REST fallback): every mention in the text pings, as it did before this
/// sender had a policy.
#[must_use]
pub fn allowed_mentions_payload(extra: Option<&Map<String, Value>>) -> Map<String, Value> {
    let exempt = extra
        .and_then(|extra| extra.get("allow_all_mentions_in_direct_sends"))
        .is_some_and(|value| match value {
            Value::Bool(flag) => *flag,
            Value::String(raw) => parse_true_word(raw),
            _ => false,
        });
    let flags = allow_mentions_flags(extra);
    let parse: Vec<Value> = if exempt {
        vec!["everyone", "users", "roles"]
    } else {
        let mut names = Vec::new();
        if flags.everyone {
            names.push("everyone");
        }
        if flags.users {
            names.push("users");
        }
        if flags.roles {
            names.push("roles");
        }
        names
    }
    .into_iter()
    .map(Value::from)
    .collect();
    let mut payload = Map::new();
    payload.insert("parse".to_owned(), Value::Array(parse));
    // The direct-send exemption restores every ping, including the reply ping
    // to the author, exactly as the pre-policy REST sender behaved.
    payload.insert(
        "replied_user".to_owned(),
        Value::Bool(exempt || flags.replied_user),
    );
    payload
}

/// The JSON body of a Discord webhook send: the content plus the shared
/// mention policy, so a webhook never pings more than the live client would.
#[must_use]
pub fn discord_webhook_payload(
    content: &str,
    extra: Option<&Map<String, Value>>,
) -> Map<String, Value> {
    let mut payload = Map::new();
    payload.insert("content".to_owned(), Value::String(content.to_owned()));
    payload.insert(
        "allowed_mentions".to_owned(),
        Value::Object(allowed_mentions_payload(extra)),
    );
    payload
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn discord_extra(allow_mentions: Value) -> Map<String, Value> {
        let mut extra = Map::new();
        extra.insert("allow_mentions".to_owned(), allow_mentions);
        extra
    }

    fn env_map<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            pairs
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        }
    }

    #[test]
    fn defaults_allow_only_user_and_replied_user_pings() {
        let flags = resolve_mentions_flags(None, |_| None);
        assert_eq!(
            flags,
            MentionFlags {
                everyone: false,
                roles: false,
                users: true,
                replied_user: true,
            }
        );
    }

    #[test]
    fn yaml_values_beat_the_safe_default_and_env_beats_yaml() {
        let extra = discord_extra(serde_json::json!({
            "everyone": true,
            "roles": "yes",
            "users": false,
            "replied_user": 0,
        }));
        let flags = resolve_mentions_flags(Some(&extra), |_| None);
        assert_eq!(
            flags,
            MentionFlags {
                everyone: true,
                roles: true,
                users: false,
                replied_user: false,
            }
        );
        let env = env_map(&[
            ("DISCORD_ALLOW_MENTION_EVERYONE", "false"),
            ("DISCORD_ALLOW_MENTION_ROLES", "1"),
        ]);
        let flags = resolve_mentions_flags(Some(&extra), env);
        assert!(!flags.everyone);
        assert!(flags.roles);
        assert!(!flags.users);
        assert!(!flags.replied_user);
    }

    #[test]
    fn blank_env_and_blank_yaml_fall_through_to_the_next_rung() {
        let extra = discord_extra(serde_json::json!({"everyone": true, "users": "  "}));
        let env = env_map(&[("DISCORD_ALLOW_MENTION_EVERYONE", "   ")]);
        let flags = resolve_mentions_flags(Some(&extra), env);
        assert!(flags.everyone);
        assert!(flags.users);
        let null_extra = discord_extra(serde_json::json!({"everyone": null}));
        assert!(!resolve_mentions_flags(Some(&null_extra), |_| None).everyone);
    }

    #[test]
    fn rest_payload_lists_only_the_enabled_parse_classes_in_order() {
        let extra = discord_extra(serde_json::json!({"everyone": true, "users": false}));
        let payload = allowed_mentions_payload(Some(&extra));
        assert_eq!(
            payload.get("parse").cloned().unwrap_or(Value::Null),
            serde_json::json!(["everyone"])
        );
        assert_eq!(payload.get("replied_user"), Some(&Value::Bool(true)));
        let default = allowed_mentions_payload(None);
        assert_eq!(
            default.get("parse").cloned().unwrap_or(Value::Null),
            serde_json::json!(["users"])
        );
    }

    #[test]
    fn direct_send_exemption_keeps_every_parse_class() {
        let mut extra = discord_extra(serde_json::json!({"everyone": false, "users": false}));
        extra.insert(
            "allow_all_mentions_in_direct_sends".to_owned(),
            Value::Bool(true),
        );
        let payload = allowed_mentions_payload(Some(&extra));
        assert_eq!(
            payload.get("parse").cloned().unwrap_or(Value::Null),
            serde_json::json!(["everyone", "users", "roles"])
        );
        assert_eq!(payload.get("replied_user"), Some(&Value::Bool(true)));
        let mut as_string = discord_extra(serde_json::json!({"everyone": false}));
        as_string.insert(
            "allow_all_mentions_in_direct_sends".to_owned(),
            Value::String("YES".to_owned()),
        );
        assert_eq!(
            allowed_mentions_payload(Some(&as_string))
                .get("parse")
                .cloned()
                .unwrap_or(Value::Null),
            serde_json::json!(["everyone", "users", "roles"])
        );
    }

    #[test]
    fn webhook_payload_carries_content_and_the_shared_policy() {
        let payload = discord_webhook_payload("hello @everyone", None);
        assert_eq!(
            payload.get("content"),
            Some(&Value::String("hello @everyone".to_owned()))
        );
        assert_eq!(
            payload
                .get("allowed_mentions")
                .and_then(Value::as_object)
                .and_then(|mentions| mentions.get("parse"))
                .cloned()
                .unwrap_or(Value::Null),
            serde_json::json!(["users"])
        );
    }
}
