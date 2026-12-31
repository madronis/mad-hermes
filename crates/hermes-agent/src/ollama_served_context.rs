//! Non-blocking detection of a smaller context window actually served by a
//! local Ollama OpenAI-compatible endpoint.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::time::Duration;

use reqwest::Url;

const MAX_TRACKED_ROUTES: usize = 32;

/// Identity of one model on one server root.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ServedContextRoute {
    /// Model whose loaded process is inspected.
    pub model: String,
    /// OpenAI-compatible endpoint configured for the route.
    pub base_url: String,
}

#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Default)]
struct Check {
    served: Option<usize>,
    reply_complete: bool,
    probing: bool,
    probed: bool,
    warned: bool,
}

/// Per-model served windows and warning delivery state.
#[derive(Debug, Default)]
pub struct ServedContextTracker {
    checks: HashMap<ServedContextRoute, Check>,
}

impl ServedContextTracker {
    /// Mark a reply active and return whether this route may need a probe.
    #[must_use]
    pub fn begin_reply(&mut self, route: &ServedContextRoute) -> bool {
        if !self.checks.contains_key(route)
            && self.checks.len() >= MAX_TRACKED_ROUTES
            && let Some(oldest) = self.checks.keys().next().cloned()
        {
            self.checks.remove(&oldest);
        }
        let check = self.checks.entry(route.clone()).or_default();
        check.reply_complete = false;
        !check.probed
    }

    /// Claim the single background probe for this route.
    #[must_use]
    pub fn needs_probe(&mut self, route: &ServedContextRoute) -> bool {
        if !self.checks.contains_key(route)
            && self.checks.len() >= MAX_TRACKED_ROUTES
            && let Some(oldest) = self.checks.keys().next().cloned()
        {
            self.checks.remove(&oldest);
        }
        let check = self.checks.entry(route.clone()).or_default();
        if check.probed || check.probing {
            return false;
        }
        check.probing = true;
        true
    }

    /// Mark the response complete and return a warning already ready to emit.
    #[must_use]
    pub fn reply_complete(
        &mut self,
        route: &ServedContextRoute,
        model: &str,
        wanted: usize,
    ) -> Option<String> {
        let check = self.checks.entry(route.clone()).or_default();
        check.reply_complete = true;
        warning_if_ready(check, model, wanted)
    }

    /// Record a completed probe and return a warning when the reply also ended.
    #[must_use]
    pub fn record_served(
        &mut self,
        route: &ServedContextRoute,
        served: Option<usize>,
        model: &str,
        wanted: usize,
    ) -> Option<String> {
        let check = self.checks.entry(route.clone()).or_default();
        check.served = served;
        check.probed = true;
        check.probing = false;
        warning_if_ready(check, model, wanted)
    }

    /// Context bound later turns must use for this route.
    #[must_use]
    pub fn clamp(&self, route: &ServedContextRoute, wanted: usize) -> usize {
        self.checks
            .get(route)
            .and_then(|check| check.served)
            .map_or(wanted, |served| served.min(wanted))
    }
}

fn warning_if_ready(check: &mut Check, model: &str, wanted: usize) -> Option<String> {
    let served = check.served?;
    if check.warned || !check.reply_complete || served >= wanted {
        return None;
    }
    check.warned = true;
    Some(format!(
        "Ollama loaded {model} with a {served}-token context window, but the session asked for {wanted}. Its /v1 route can ignore num_ctx and cut longer prompts, including instructions. Set OLLAMA_CONTEXT_LENGTH={wanted} or PARAMETER num_ctx {wanted}; to keep the smaller window, set model.context_length to {served}."
    ))
}

fn server_root(base_url: &str) -> Option<Url> {
    let mut url = Url::parse(base_url).ok()?;
    let host = url.host_str()?;
    if !matches!(host, "localhost" | "127.0.0.1" | "::1") {
        return None;
    }
    url.set_path("");
    url.set_query(None);
    url.set_fragment(None);
    Some(url)
}

fn bare_model(model: &str) -> &str {
    model.strip_prefix("ollama/").unwrap_or(model)
}

/// Query `/api/ps` without redirects or credentials for one locally loaded model.
#[must_use]
pub async fn query_served_context(model: &str, base_url: &str) -> Option<usize> {
    let root = server_root(base_url)?;
    let endpoint = root.join("api/ps").ok()?;
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(3))
        .build()
        .ok()?;
    let response = client.get(endpoint).send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    let payload = response.json::<serde_json::Value>().await.ok()?;
    let bare = bare_model(model);
    let latest = format!("{bare}:latest");
    payload
        .get("models")?
        .as_array()?
        .iter()
        .filter(|row| {
            ["name", "model"].into_iter().any(|key| {
                row.get(key)
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|name| name == bare || name == latest)
            })
        })
        .find_map(|row| {
            row.get("context_length")?
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .filter(|value| *value > 0)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route() -> ServedContextRoute {
        ServedContextRoute {
            model: "big".to_owned(),
            base_url: "http://localhost:11434/v1".to_owned(),
        }
    }

    #[test]
    fn a_smaller_window_waits_for_reply_end_warns_once_and_clamps() {
        let mut tracker = ServedContextTracker::default();
        assert!(tracker.begin_reply(&route()));
        assert!(tracker.needs_probe(&route()));
        assert_eq!(
            tracker.record_served(&route(), Some(4_096), "big", 131_072),
            None
        );
        assert_eq!(tracker.clamp(&route(), 131_072), 4_096);
        let warning = tracker.reply_complete(&route(), "big", 131_072);
        assert!(
            warning
                .as_deref()
                .is_some_and(|text| text.contains("4,096") || text.contains("4096"))
        );
        assert_eq!(tracker.reply_complete(&route(), "big", 131_072), None);
    }

    #[test]
    fn each_model_keeps_its_own_window() {
        let mut tracker = ServedContextTracker::default();
        let small = ServedContextRoute {
            model: "small".to_owned(),
            ..route()
        };
        let _ = tracker.record_served(&route(), Some(131_072), "big", 131_072);
        let _ = tracker.record_served(&small, Some(8_192), "small", 65_536);
        assert_eq!(tracker.clamp(&route(), 131_072), 131_072);
        assert_eq!(tracker.clamp(&small, 65_536), 8_192);
    }

    #[test]
    fn only_local_openai_roots_are_probed() {
        assert_eq!(
            server_root("http://localhost:11434/v1")
                .map(|url| url.to_string())
                .as_deref(),
            Some("http://localhost:11434/")
        );
        assert!(server_root("https://relay.invalid/v1").is_none());
    }
}
