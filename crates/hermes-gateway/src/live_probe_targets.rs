//! Selection of live credential probes for the dashboard's configuration view.
//!
//! A vendor metadata probe must only send the vendor's key to the vendor. A
//! configured self-hosted endpoint owns that key, so the vendor probe is
//! reported as skipped instead of being sent to `api.openai.com`,
//! `api.groq.com`, `api.elevenlabs.io`, or `api.firecrawl.dev`.
//!
//! The selector performs no network call and never returns key material or a
//! configured endpoint: the dashboard only needs to show which probes apply.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

use serde::Serialize;

/// Firecrawl's cloud metadata endpoint.
pub const FIRECRAWL_PROBE_URL: &str = "https://api.firecrawl.dev/";
/// OpenAI's cloud models endpoint.
pub const OPENAI_PROBE_URL: &str = "https://api.openai.com/v1/models";
/// Groq's cloud models endpoint.
pub const GROQ_PROBE_URL: &str = "https://api.groq.com/openai/v1/models";
/// ElevenLabs' cloud voices endpoint.
pub const ELEVENLABS_PROBE_URL: &str = "https://api.elevenlabs.io/v1/voices";

/// The OpenAI speech skip that covers streamed text-to-speech only.
pub const STREAMED_ONLY_DETAIL: &str = "(OPENAI_BASE_URL is for streamed speech only; other speech calls api.openai.com unless tts.openai.base_url is set; the key was not checked)";

/// One probe row shown by the dashboard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LiveProbeTarget {
    /// Probe name, such as `TTS` or `Firecrawl`.
    pub name: String,
    /// `probe`, `skip`, or `warn`.
    pub status: &'static str,
    /// Why the probe is skipped or what it needs, without any credential.
    pub detail: String,
}

/// Whether a configured endpoint names a host other than the vendor's.
///
/// An empty value keeps the vendor probe; a value that does not parse as a URL
/// is treated as another host so nothing is sent to the vendor on a guess.
#[must_use]
pub fn self_hosted_probe_skip(configured: &str, vendor_probe_url: &str) -> Option<String> {
    let configured = configured.trim();
    if configured.is_empty() {
        return None;
    }
    let same_host = match (
        reqwest::Url::parse(configured),
        reqwest::Url::parse(vendor_probe_url),
    ) {
        (Ok(configured), Ok(vendor)) => configured.host_str() == vendor.host_str(),
        _ => false,
    };
    (!same_host)
        .then(|| "(self-hosted endpoint configured; the vendor probe does not apply)".to_owned())
}

/// The process environment, read once without panicking on a non-Unicode entry.
///
/// The dashboard asks for the probe list on every `/api/config` GET, so the
/// snapshot is built on first use instead of copied each time. Only the keys
/// this module reads are consulted, and none of their values is returned.
#[must_use]
pub fn process_environment() -> &'static BTreeMap<String, String> {
    static ENVIRONMENT: OnceLock<BTreeMap<String, String>> = OnceLock::new();
    ENVIRONMENT.get_or_init(|| {
        std::env::vars_os()
            .filter_map(|(key, value)| Some((key.into_string().ok()?, value.into_string().ok()?)))
            .collect()
    })
}

/// Speech endpoints a profile's own configuration points at.
///
/// Only the keys that change which host a probe would reach are read.
/// `stt.groq.base_url` is deliberately absent: Groq transcription reads
/// `GROQ_BASE_URL` alone, so that key changes nothing there.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConfiguredSpeechEndpoints {
    /// `tts.openai.base_url`
    pub tts_openai: Option<String>,
    /// `stt.openai.base_url`
    pub stt_openai: Option<String>,
    /// `stt.elevenlabs.base_url`
    pub stt_elevenlabs: Option<String>,
}

/// Read the speech endpoints of the profile rooted at `home`.
///
/// A missing home, unreadable document, or absent speech section points at
/// nothing, so the environment's overrides decide exactly as before.
#[must_use]
pub fn profile_speech_endpoints(home: Option<&Path>) -> ConfiguredSpeechEndpoints {
    let Some(home) = home else {
        return ConfiguredSpeechEndpoints::default();
    };
    let Ok(document) = std::fs::read_to_string(home.join("config.yaml")) else {
        return ConfiguredSpeechEndpoints::default();
    };
    let Ok(document) = serde_yaml_ng::from_str::<serde_yaml_ng::Value>(&document) else {
        return ConfiguredSpeechEndpoints::default();
    };
    ConfiguredSpeechEndpoints {
        tts_openai: speech_base_url(&document, "tts", "openai"),
        stt_openai: speech_base_url(&document, "stt", "openai"),
        stt_elevenlabs: speech_base_url(&document, "stt", "elevenlabs"),
    }
}

fn speech_base_url(document: &serde_yaml_ng::Value, kind: &str, provider: &str) -> Option<String> {
    document
        .get(kind)?
        .get(provider)?
        .get("base_url")?
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

fn lookup(env: &BTreeMap<String, String>, key: &str) -> Option<String> {
    env.get(key)
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

#[allow(clippy::too_many_arguments)] // one probe row's five facts plus both override sources
fn probe_or_skip(
    target: &mut Vec<LiveProbeTarget>,
    name: &str,
    provider: &str,
    key_env: &str,
    key: Option<&str>,
    configured: Option<&str>,
    url_env: Option<&str>,
    vendor_probe_url: &str,
) {
    if key.is_none_or(str::is_empty) {
        target.push(LiveProbeTarget {
            name: name.to_owned(),
            status: "warn",
            detail: format!("(provider '{provider}' configured but {key_env} is not set)"),
        });
        return;
    }
    // The profile's own `base_url` wins over the environment's override, the
    // way the speech call reads it.
    if let Some(configured) = configured
        .map(str::trim)
        .filter(|configured| !configured.is_empty())
        .or(url_env)
        && let Some(detail) = self_hosted_probe_skip(configured, vendor_probe_url)
    {
        target.push(LiveProbeTarget {
            name: name.to_owned(),
            status: "skip",
            detail: format!("({provider}) {detail}"),
        });
        return;
    }
    target.push(LiveProbeTarget {
        name: name.to_owned(),
        status: "probe",
        detail: format!("({provider}) (metadata GET only)"),
    });
}

/// Decide which live probes the dashboard should offer.
///
/// Both inputs are passed in so the selection is deterministic in tests and
/// never mutates the process. `FIRECRAWL_API_URL`, `OPENAI_BASE_URL`,
/// `STT_OPENAI_BASE_URL`, `GROQ_BASE_URL`, and `ELEVENLABS_STT_BASE_URL` are
/// the environment overrides the doctor reads, and a profile's own
/// [`ConfiguredSpeechEndpoints`] outrank them.
#[must_use]
pub fn live_probe_targets(
    environment: &BTreeMap<String, String>,
    endpoints: &ConfiguredSpeechEndpoints,
) -> Vec<LiveProbeTarget> {
    let mut targets = Vec::new();

    let firecrawl_key = lookup(environment, "FIRECRAWL_API_KEY");
    if firecrawl_key.is_none() {
        targets.push(LiveProbeTarget {
            name: "Firecrawl".to_owned(),
            status: "skip",
            detail: "(not configured)".to_owned(),
        });
    } else if let Some(configured) = lookup(environment, "FIRECRAWL_API_URL")
        && let Some(detail) = self_hosted_probe_skip(&configured, FIRECRAWL_PROBE_URL)
    {
        targets.push(LiveProbeTarget {
            name: "Firecrawl".to_owned(),
            status: "skip",
            detail,
        });
    } else {
        targets.push(LiveProbeTarget {
            name: "Firecrawl".to_owned(),
            status: "probe",
            detail: "(metadata GET only)".to_owned(),
        });
    }

    // Streamed text-to-speech reads OPENAI_BASE_URL, but the other speech calls
    // keep calling the vendor, so an environment-only skip says exactly what it
    // covers. A `tts.openai.base_url` in the profile covers every speech call.
    if let Some(configured) = endpoints
        .tts_openai
        .as_deref()
        .map(str::trim)
        .filter(|configured| !configured.is_empty())
        && let Some(detail) = self_hosted_probe_skip(configured, OPENAI_PROBE_URL)
    {
        targets.push(LiveProbeTarget {
            name: "TTS".to_owned(),
            status: "skip",
            detail: format!("(openai) {detail}"),
        });
    } else if let Some(base) = lookup(environment, "OPENAI_BASE_URL")
        && self_hosted_probe_skip(&base, OPENAI_PROBE_URL).is_some()
    {
        targets.push(LiveProbeTarget {
            name: "TTS".to_owned(),
            status: "skip",
            detail: STREAMED_ONLY_DETAIL.to_owned(),
        });
    } else {
        probe_or_skip(
            &mut targets,
            "TTS",
            "openai",
            "OPENAI_API_KEY",
            lookup(environment, "OPENAI_API_KEY").as_deref(),
            None,
            None,
            OPENAI_PROBE_URL,
        );
    }

    probe_or_skip(
        &mut targets,
        "STT",
        "openai",
        "OPENAI_API_KEY",
        lookup(environment, "OPENAI_API_KEY").as_deref(),
        endpoints.stt_openai.as_deref(),
        lookup(environment, "STT_OPENAI_BASE_URL").as_deref(),
        OPENAI_PROBE_URL,
    );
    probe_or_skip(
        &mut targets,
        "STT",
        "groq",
        "GROQ_API_KEY",
        lookup(environment, "GROQ_API_KEY").as_deref(),
        None,
        lookup(environment, "GROQ_BASE_URL").as_deref(),
        GROQ_PROBE_URL,
    );
    probe_or_skip(
        &mut targets,
        "STT",
        "elevenlabs",
        "ELEVENLABS_API_KEY",
        lookup(environment, "ELEVENLABS_API_KEY").as_deref(),
        endpoints.stt_elevenlabs.as_deref(),
        lookup(environment, "ELEVENLABS_STT_BASE_URL").as_deref(),
        ELEVENLABS_PROBE_URL,
    );
    targets
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn environment(entries: &[(&str, &str)]) -> BTreeMap<String, String> {
        entries
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    }

    fn probe_targets(environment: &BTreeMap<String, String>) -> Vec<LiveProbeTarget> {
        live_probe_targets(environment, &ConfiguredSpeechEndpoints::default())
    }

    #[test]
    fn a_self_hosted_firecrawl_skips_the_cloud_credit_probe() {
        let env = environment(&[
            ("FIRECRAWL_API_KEY", "fc-local"),
            ("FIRECRAWL_API_URL", "http://127.0.0.1:3002"),
        ]);
        let target = probe_targets(&env)
            .into_iter()
            .find(|target| target.name == "Firecrawl")
            .unwrap();
        assert_eq!(target.status, "skip");
        assert!(target.detail.contains("self-hosted"), "{target:?}");
        assert!(!target.detail.contains("3002"), "{target:?}");
    }

    #[test]
    fn the_firecrawl_cloud_url_is_still_probed() {
        let env = environment(&[
            ("FIRECRAWL_API_KEY", "fc-test"),
            ("FIRECRAWL_API_URL", "https://api.firecrawl.dev/"),
        ]);
        let target = probe_targets(&env)
            .into_iter()
            .find(|target| target.name == "Firecrawl")
            .unwrap();
        assert_eq!(target.status, "probe");
    }

    #[test]
    fn an_audio_key_for_a_self_hosted_server_is_never_sent_to_the_vendor() {
        for (provider, key_env, url_env) in [
            ("openai", "OPENAI_API_KEY", "STT_OPENAI_BASE_URL"),
            ("groq", "GROQ_API_KEY", "GROQ_BASE_URL"),
            (
                "elevenlabs",
                "ELEVENLABS_API_KEY",
                "ELEVENLABS_STT_BASE_URL",
            ),
        ] {
            let env = environment(&[(key_env, "tok-TEST"), (url_env, "http://127.0.0.1:8880/v1")]);
            let marker = format!("({provider})");
            let target = probe_targets(&env)
                .into_iter()
                .find(|target| target.name == "STT" && target.detail.starts_with(&marker))
                .unwrap();
            assert_eq!(target.status, "skip", "{key_env}");
            assert!(target.detail.contains("self-hosted"), "{target:?}");
        }
    }

    #[test]
    fn a_self_hosted_speech_server_without_a_key_still_warns() {
        let env = environment(&[
            ("GROQ_BASE_URL", "https://speech.example.com/v1"),
            ("GROQ_API_KEY", ""),
        ]);
        let target = probe_targets(&env)
            .into_iter()
            .find(|target| target.detail.contains("GROQ_API_KEY"))
            .unwrap();
        assert_eq!(target.status, "warn");
        assert!(target.detail.contains("GROQ_API_KEY"), "{target:?}");
    }

    #[test]
    fn the_openai_base_url_skip_says_it_covers_streamed_speech_only() {
        let env = environment(&[
            ("OPENAI_API_KEY", "tok-TEST"),
            ("OPENAI_BASE_URL", "https://proxy.example.com/v1"),
        ]);
        let target = probe_targets(&env)
            .into_iter()
            .find(|target| target.name == "TTS")
            .unwrap();
        assert_eq!(target.status, "skip");
        assert!(target.detail.contains("streamed speech only"));
        assert!(target.detail.contains("tts.openai.base_url"));
    }

    #[test]
    fn a_profile_speech_endpoint_outranks_the_environment_and_covers_every_call() {
        let directory = tempfile::tempdir().unwrap();
        let document = concat!(
            "tts:\n",
            "  openai:\n",
            "    base_url: http://127.0.0.1:9123/v1\n",
            "stt:\n",
            "  openai:\n",
            "    base_url: http://127.0.0.1:9123/v1\n",
            "  groq:\n",
            "    base_url: http://127.0.0.1:9123/v1\n",
        );
        std::fs::write(directory.path().join("config.yaml"), document).unwrap();
        let endpoints = profile_speech_endpoints(Some(directory.path()));
        assert_eq!(
            endpoints.tts_openai.as_deref(),
            Some("http://127.0.0.1:9123/v1")
        );
        assert_eq!(
            endpoints.stt_openai.as_deref(),
            Some("http://127.0.0.1:9123/v1")
        );

        let env = environment(&[
            ("OPENAI_API_KEY", "tok-TEST"),
            ("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            ("STT_OPENAI_BASE_URL", "https://api.openai.com/v1"),
        ]);
        let targets = live_probe_targets(&env, &endpoints);
        // A configured base_url covers every speech call, so the skip is not
        // the streamed-only one; neither endpoint is echoed back.
        let speech = targets.iter().find(|target| target.name == "TTS").unwrap();
        assert_eq!(speech.status, "skip");
        assert!(speech.detail.contains("self-hosted"), "{speech:?}");
        assert!(!speech.detail.contains("9123"), "{speech:?}");
        assert!(
            !speech.detail.contains("streamed speech only"),
            "{speech:?}"
        );
        let transcription = targets
            .iter()
            .find(|target| target.name == "STT" && target.detail.contains("(openai)"))
            .unwrap();
        assert_eq!(transcription.status, "skip");
        assert!(!transcription.detail.contains("9123"), "{transcription:?}");
        // Groq transcription reads GROQ_BASE_URL alone, so its config key
        // changes nothing.
        let groq_missing_key = targets
            .iter()
            .find(|target| target.name == "STT" && target.detail.contains("GROQ_API_KEY"))
            .unwrap();
        assert_eq!(groq_missing_key.status, "warn");
        assert!(
            groq_missing_key.detail.contains("GROQ_API_KEY"),
            "{groq_missing_key:?}"
        );
    }

    #[test]
    fn a_missing_or_unreadable_profile_points_at_nothing() {
        assert_eq!(
            profile_speech_endpoints(None),
            ConfiguredSpeechEndpoints::default()
        );
        let directory = tempfile::tempdir().unwrap();
        assert_eq!(
            profile_speech_endpoints(Some(directory.path())),
            ConfiguredSpeechEndpoints::default()
        );
        std::fs::write(directory.path().join("config.yaml"), "tts: [unclosed").unwrap();
        assert_eq!(
            profile_speech_endpoints(Some(directory.path())),
            ConfiguredSpeechEndpoints::default()
        );
    }

    #[test]
    fn a_matching_vendor_url_and_an_empty_override_keep_the_probe() {
        assert_eq!(
            self_hosted_probe_skip("https://api.groq.com/openai/v1", GROQ_PROBE_URL),
            None
        );
        assert_eq!(self_hosted_probe_skip("  ", GROQ_PROBE_URL), None);
        assert!(self_hosted_probe_skip("http://127.0.0.1:8880/v1", GROQ_PROBE_URL).is_some());
    }
}
