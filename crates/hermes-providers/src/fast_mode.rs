//! OpenAI fast-mode service-tier eligibility for direct and custom routes.
//!
//! A `provider: openai` session runs as `custom` at OpenAI's own endpoint, and
//! that identity is what resumed credentials and pools are keyed on. Tier
//! eligibility is therefore decided here, next to the route, without relabeling
//! the provider: a `custom` route on an official OpenAI host is eligible exactly
//! like `openai-api`, while any proxy host stays ineligible.

use url::{Host, Url};

/// `service_tier` value granted to an eligible OpenAI fast-mode route.
pub const SERVICE_TIER_PRIORITY: &str = "priority";

const OFFICIAL_OPENAI_DOMAIN: &str = "api.openai.com";
const MAX_DNS_NAME_LEN: usize = 253;
const MAX_DNS_LABEL_LEN: usize = 63;
const OPENAI_FAST_PREFIXES: [&str; 4] = ["gpt-", "o1", "o3", "o4"];
const EU_FAST_MODELS: [&str; 5] = [
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "gpt-6.1-sol",
    "gpt-6.1-terra",
    "gpt-6-luna",
];

/// Return whether `base_url` is an official OpenAI API host.
///
/// The URL must be HTTPS, carry no userinfo, and name `api.openai.com` or a
/// `*.api.openai.com` subdomain whose labels are all valid RFC 1123 names. The
/// comparison is on the parsed, lowercased, trailing-dot-stripped host, never a
/// substring of the raw URL.
#[must_use]
pub fn is_official_openai_host(base_url: &str) -> bool {
    https_url_host(base_url).is_some_and(|host| is_official_openai_hostname(&host))
}

/// Return whether a documented regional OpenAI host allows fast tiers for `model`.
///
/// Only `us.api.openai.com` (all fast models) and `eu.api.openai.com` (the
/// documented EU Fast set) qualify; other regions and proxies do not.
#[must_use]
pub fn openai_fast_region_allows(base_url: &str, model: &str) -> bool {
    https_url_host(base_url).is_some_and(|host| openai_fast_region_allows_host(&host, model))
}

/// Resolve the `service_tier` value an OpenAI fast-mode route may send.
///
/// A `custom` route on an official OpenAI host is judged as `openai-api` for
/// eligibility only; its provider identity is unchanged. A third-party proxy, a
/// non-fast model (including Codex), or any other provider yields `None`.
#[must_use]
pub fn resolve_service_tier_eligibility(
    provider: &str,
    base_url: Option<&str>,
    model: &str,
) -> Option<&'static str> {
    if !is_openai_fast_model(model) {
        return None;
    }
    let normalized = normalize_provider(provider);
    let mut effective = normalized.as_str();
    let host = match base_url {
        Some(raw) => Some(https_url_host(raw)?),
        None => None,
    };
    if effective == "custom" && host.as_deref().is_some_and(is_official_openai_hostname) {
        effective = "openai-api";
    }
    if !matches!(effective, "" | "openai" | "openai-api" | "openai-codex") {
        return None;
    }
    if host
        .as_deref()
        .is_some_and(|host| openai_fast_region_allows_host(host, model))
    {
        return Some(SERVICE_TIER_PRIORITY);
    }
    match host.as_deref() {
        None | Some("api.openai.com" | "chatgpt.com") => Some(SERVICE_TIER_PRIORITY),
        Some(_) => None,
    }
}

fn normalize_provider(provider: &str) -> String {
    match provider.trim().to_ascii_lowercase().as_str() {
        "chatgpt" | "chatgpt-codex" => "openai-codex".to_owned(),
        other => other.to_owned(),
    }
}

fn is_openai_fast_model(model: &str) -> bool {
    let base = openai_model_base(model);
    !base.is_empty()
        && !base.contains("codex")
        && OPENAI_FAST_PREFIXES
            .iter()
            .any(|prefix| base.starts_with(prefix))
}

fn openai_model_base(model: &str) -> String {
    let raw = model.trim().to_ascii_lowercase();
    let without_variant = raw.strip_suffix("-900k").unwrap_or(&raw);
    let without_vendor = without_variant
        .split_once('/')
        .map_or(without_variant, |(_, name)| name);
    without_vendor
        .split(':')
        .next()
        .unwrap_or(without_vendor)
        .to_owned()
}

fn openai_fast_region_allows_host(host: &str, model: &str) -> bool {
    match host {
        "us.api.openai.com" => true,
        "eu.api.openai.com" => {
            let base = openai_model_base(model);
            EU_FAST_MODELS.contains(&base.as_str())
        }
        _ => false,
    }
}

fn is_official_openai_hostname(host: &str) -> bool {
    host == OFFICIAL_OPENAI_DOMAIN
        || host
            .strip_suffix(".api.openai.com")
            .is_some_and(|label| !label.is_empty())
}

fn https_url_host(base_url: &str) -> Option<String> {
    let url = Url::parse(base_url.trim()).ok()?;
    if url.scheme() != "https"
        || url.port().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return None;
    }
    let Host::Domain(domain) = url.host()? else {
        return None;
    };
    let normalized = domain
        .strip_suffix('.')
        .unwrap_or(domain)
        .to_ascii_lowercase();
    is_valid_dns_name(&normalized).then_some(normalized)
}

fn is_valid_dns_name(host: &str) -> bool {
    !host.is_empty() && host.len() <= MAX_DNS_NAME_LEN && host.split('.').all(is_valid_dns_label)
}

fn is_valid_dns_label(label: &str) -> bool {
    !label.is_empty()
        && label.len() <= MAX_DNS_LABEL_LEN
        && !label.starts_with('-')
        && !label.ends_with('-')
        && label
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
}

#[cfg(test)]
mod tests {
    use super::{
        SERVICE_TIER_PRIORITY, is_official_openai_host, openai_fast_region_allows,
        resolve_service_tier_eligibility,
    };

    #[test]
    fn accepts_official_openai_hosts_with_normalized_case_and_trailing_dot() {
        for url in [
            "https://api.openai.com/v1",
            "https://us.api.openai.com/v1",
            "https://eu.api.openai.com/v1",
            "https://US.API.OPENAI.COM/v1",
            "https://api.openai.com./v1",
            "https://US.API.OPENAI.COM.:443/v1",
        ] {
            assert!(is_official_openai_host(url), "{url}");
        }
    }

    #[test]
    fn rejects_lookalike_userinfo_non_https_and_proxy_hosts() {
        for url in [
            "http://api.openai.com/v1",
            "https://evil-api.openai.com/v1",
            "https://notapi.openai.com/v1",
            "https://api.openai.com.evil.example/v1",
            "https://us.api.openai.com@proxy.example.com/v1",
            "https://user@api.openai.com/v1",
            "https://proxy.example.com/api.openai.com/v1",
            "https://proxy.example.com/v1",
            "https://api.openai.com:notaport/v1",
            "https://api.openai.com:444/v1",
            "https://us.api.openai.com:8443/v1",
            "api.openai.com",
            "",
        ] {
            assert!(!is_official_openai_host(url), "{url}");
        }
    }

    #[test]
    fn explicit_default_https_port_is_accepted_but_other_ports_are_not() {
        assert!(is_official_openai_host("https://api.openai.com:443/v1"));
        assert!(is_official_openai_host("https://us.api.openai.com:443/v1"));
        assert!(!is_official_openai_host("https://api.openai.com:444/v1"));
        assert!(!is_official_openai_host(
            "https://us.api.openai.com:8443/v1"
        ));
    }

    #[test]
    fn regional_gate_matches_the_documented_eu_model_set() {
        assert!(openai_fast_region_allows(
            "https://us.api.openai.com/v1",
            "gpt-6.1-sol"
        ));
        assert!(openai_fast_region_allows(
            "https://eu.api.openai.com/v1",
            "gpt-6.1-sol"
        ));
        assert!(openai_fast_region_allows(
            "https://eu.api.openai.com/v1",
            "openai/gpt-6.2-astra-900k"
        ));
        assert!(!openai_fast_region_allows(
            "https://eu.api.openai.com/v1",
            "gpt-6-astra"
        ));
        assert!(!openai_fast_region_allows(
            "https://eu.api.openai.com/v1",
            "gpt-6-sol"
        ));
        assert!(!openai_fast_region_allows(
            "https://au.api.openai.com/v1",
            "gpt-6.1-sol"
        ));
        assert!(!openai_fast_region_allows(
            "https://api.openai.com/v1",
            "gpt-6.1-sol"
        ));
        assert!(!openai_fast_region_allows(
            "https://proxy.example.com/v1",
            "gpt-6.1-sol"
        ));
    }

    #[test]
    fn custom_route_on_openais_host_is_eligible_without_relabeling() {
        assert_eq!(
            resolve_service_tier_eligibility(
                "custom",
                Some("https://us.api.openai.com/v1"),
                "gpt-6.1-sol"
            ),
            Some(SERVICE_TIER_PRIORITY)
        );
        assert_eq!(
            resolve_service_tier_eligibility(
                "custom",
                Some("https://api.openai.com/v1"),
                "gpt-6.1-sol"
            ),
            Some(SERVICE_TIER_PRIORITY)
        );
        assert_eq!(
            resolve_service_tier_eligibility(
                "custom",
                Some("https://eu.api.openai.com/v1"),
                "gpt-6.1-sol"
            ),
            Some(SERVICE_TIER_PRIORITY)
        );
        assert_eq!(
            resolve_service_tier_eligibility(
                "custom",
                Some("https://eu.api.openai.com/v1"),
                "gpt-6-astra"
            ),
            None
        );
        assert_eq!(
            resolve_service_tier_eligibility(
                "custom",
                Some("https://proxy.example.com/v1"),
                "gpt-6.1-sol"
            ),
            None
        );
        assert_eq!(
            resolve_service_tier_eligibility("custom", None, "gpt-6.1-sol"),
            None
        );
    }

    #[test]
    fn first_party_openai_routes_match_the_upstream_gate() {
        for provider in ["openai", "openai-api"] {
            for url in [
                "https://api.openai.com/v1",
                "https://us.api.openai.com/v1",
                "https://eu.api.openai.com/v1",
            ] {
                assert_eq!(
                    resolve_service_tier_eligibility(provider, Some(url), "gpt-6.1-sol"),
                    Some(SERVICE_TIER_PRIORITY),
                    "{provider} at {url}"
                );
            }
            assert_eq!(
                resolve_service_tier_eligibility(
                    provider,
                    Some("https://api.openai.com.evil.example/v1"),
                    "gpt-6.1-sol"
                ),
                None
            );
            assert_eq!(
                resolve_service_tier_eligibility(
                    provider,
                    Some("https://proxy.example.com/v1"),
                    "gpt-6.1-sol"
                ),
                None
            );
            assert_eq!(
                resolve_service_tier_eligibility(provider, None, "gpt-6.1-sol"),
                Some(SERVICE_TIER_PRIORITY)
            );
        }
        assert_eq!(
            resolve_service_tier_eligibility(
                "openai-codex",
                Some("https://chatgpt.com/backend-api/codex"),
                "gpt-6.1-sol"
            ),
            Some(SERVICE_TIER_PRIORITY)
        );
        assert_eq!(
            resolve_service_tier_eligibility(
                "openai-codex",
                Some("https://proxy.example.com/backend-api/codex"),
                "gpt-6.1-sol"
            ),
            None
        );
    }

    #[test]
    fn non_openai_models_providers_and_hosts_are_not_eligible() {
        assert_eq!(
            resolve_service_tier_eligibility(
                "openai-api",
                Some("https://us.api.openai.com/v1"),
                "gpt-5-codex"
            ),
            None
        );
        assert_eq!(
            resolve_service_tier_eligibility(
                "openrouter",
                Some("https://us.api.openai.com/v1"),
                "gpt-6.1-sol"
            ),
            None
        );
        assert_eq!(
            resolve_service_tier_eligibility(
                "anthropic",
                Some("https://api.anthropic.com"),
                "claude-opus-5.5"
            ),
            None
        );
        assert_eq!(
            resolve_service_tier_eligibility(
                "openai-api",
                Some("http://api.openai.com/v1"),
                "gpt-6.1-sol"
            ),
            None
        );
        assert_eq!(
            resolve_service_tier_eligibility(
                "openai-api",
                Some("https://api.openai.com@proxy.example.com/v1"),
                "gpt-6.1-sol"
            ),
            None
        );
    }
}
