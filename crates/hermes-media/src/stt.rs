//! Speech-to-text provider contracts and hardened OpenAI, TinyASR, and local
//! command implementations.
//!
//! TinyASR (`hermes-asr`) is the default on-device engine: one static program
//! run once per clip, with a small language detector choosing which per-language
//! model pack to load. `stt.language` may name several languages with commas:
//! TinyASR judges a clip among them, while an engine that takes one code forces
//! it only when exactly one language is named. Whisper remains available by
//! choosing a Whisper size or a language TinyASR cannot write. The OpenAI
//! transport manually frames a bounded `multipart/form-data` body (the workspace
//! uses an intentionally small `reqwest` feature set) and accepts only JSON
//! transcripts. A quiet WAV bound for a cloud engine has its pauses collapsed at
//! a threshold that follows the recording's own gated loudness, so a soft voice
//! is not cut out. The command transport receives a temporary audio path through
//! an argv template, runs with a cleared environment, and captures bounded UTF-8
//! standard output.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesHome, HermesResult};
use reqwest::header::CONTENT_TYPE;
use serde_json::Value;
use url::Url;
use uuid::Uuid;
use zeroize::Zeroizing;

use crate::audio::{
    AudioFormat, MAX_AUDIO_BYTES, build_wav_pcm16, ensure_audio_size, parse_wav_header,
};
use crate::http::{
    build_pinned_client, join_endpoint, parse_json_response, read_bounded_response_with_secret,
    read_error_body, sanitize_secret_text, status_error, transport_error_with_secret,
    validate_media_endpoint,
};
use crate::process::{
    CommandPlan, TempMediaFile, contains_placeholder, render_args, run_command,
    validate_substituted_option,
};

/// Maximum accepted transcript size (1 MiB).
pub const MAX_TRANSCRIPT_BYTES: usize = 1024 * 1024;

/// Maximum UTF-8 bytes of a multipart transcription request (audio plus framing).
const MAX_STT_UPLOAD_BYTES: usize = MAX_AUDIO_BYTES + 1024 * 1024;

/// Maximum JSON response bytes accepted from a transcription endpoint.
const MAX_STT_RESPONSE_BYTES: usize = MAX_TRANSCRIPT_BYTES * 2 + 64 * 1024;

/// Request deadline for remote STT providers.
const STT_TIMEOUT: Duration = Duration::from_secs(180);

/// Cloud silence-trim threshold in dBFS; audio below this level is silence.
pub const CLOUD_TRIM_THRESHOLD_DB_DEFAULT: f64 = -40.0;

/// Loudness of a normal recording in dBFS, which the default threshold is
/// meant for. A quieter recording drops the threshold by as much as it is
/// quieter than this, so its words are not cut out as silence.
pub const CLOUD_TRIM_NORMAL_LOUDNESS_DBFS: f64 = -20.0;

/// Pause kept when an interior silence is collapsed for a cloud upload.
pub const CLOUD_TRIM_KEEP_MS_DEFAULT: u32 = 300;

/// Use the trimmed copy only when it is at least this much shorter.
const CLOUD_TRIM_MIN_SAVING: f64 = 0.10;

/// Never upload a trimmed clip shorter than this; pauses alone are not speech.
const CLOUD_TRIM_MIN_RESULT_SECONDS: f64 = 0.3;

/// Frames quieter than this are pauses, not part of the loudness estimate.
const CLOUD_LOUDNESS_FLOOR_DBFS: f64 = -70.0;

/// Level of a full-scale PCM16 sample.
const PCM16_FULL_SCALE: f64 = 32_768.0;

/// Default OpenAI transcription model.
const OPENAI_DEFAULT_MODEL: &str = "whisper-1";

/// Default command-provider deadline.
const COMMAND_TIMEOUT: Duration = Duration::from_secs(300);

/// Maximum standard-error bytes retained from a command provider.
const MAX_COMMAND_STDERR: usize = 64 * 1024;

/// Default local speech-to-text model: TinyASR, the on-device engine.
pub const TINYASR_MODEL: &str = "tinyasr";

/// Default local model name. TinyASR replaced Whisper as the shipped default.
pub const DEFAULT_LOCAL_MODEL: &str = TINYASR_MODEL;

/// Whisper size used when no Whisper size was chosen but Whisper is needed.
pub const DEFAULT_WHISPER_MODEL: &str = "base";

/// Default local STT language. This is a shipped default, not a user preference.
pub const DEFAULT_LOCAL_STT_LANGUAGE: &str = "en";

/// Environment variable pinning the local speech-to-text language.
pub const LOCAL_STT_LANGUAGE_ENV: &str = "HERMES_LOCAL_STT_LANGUAGE";

/// Environment variable selecting an external local STT command.
pub const LOCAL_STT_COMMAND_ENV: &str = "HERMES_LOCAL_STT_COMMAND";

/// Config version whose migration moved the old default (Whisper `base`) to TinyASR.
pub const TINYASR_SINCE_CONFIG: u64 = 67;

/// Local model choices exposed by configuration and the dashboard picker.
pub const STT_MODEL_CATALOG: &[&str] = &[
    TINYASR_MODEL,
    "base",
    "tiny",
    "small",
    "medium",
    "large-v3",
    "turbo",
];

/// Human labels for the built-in speech-to-text providers.
pub const BUILTIN_STT_LABELS: &[(&str, &str)] = &[
    ("local", "Local transcription"),
    ("local_command", "Local command"),
    ("groq", "Groq"),
    ("openai", "OpenAI"),
    ("mistral", "Mistral Voxtral"),
    ("xai", "xAI"),
    ("elevenlabs", "ElevenLabs Scribe"),
    ("deepinfra", "DeepInfra"),
    ("gemini", "Google Gemini"),
];

/// Setup hint shown when no speech-to-text provider can run.
const SETUP_HINT: &str = "Set it up in this agent's Voice settings or with `hermes tools`.";

/// Failure text when local transcription has no installed engine.
pub const LOCAL_STT_NOT_INSTALLED: &str = "Local transcription can't run: its engine is not installed. Set it up in this agent's Voice settings or with `hermes tools`.";

/// Cloud-only model names a local provider cannot run.
const CLOUD_ONLY_LOCAL_MODELS: &[&str] = &[
    "whisper-1",
    "gpt-4o-mini-transcribe",
    "gpt-4o-transcribe",
    "gpt-transcribe",
    "whisper-large-v3",
    "whisper-large-v3-turbo",
    "distil-whisper-large-v3-en",
];

/// Language aliases a user or an operating system may write instead of TinyASR's code.
const LANGUAGE_ALIASES: &[(&str, &str)] = &[
    ("nb", "no-Bokmål"),
    ("nn", "no-Nynorsk"),
    ("no", "no-Bokmål"),
    ("ku", "ku-Kurmanji"),
    ("ckb", "ku-Sorani"),
    ("uz", "uz-Latn"),
    ("fil", "tl"),
    ("iw", "he"),
    ("in", "id"),
];

/// Script or region subtags that select Traditional Chinese.
const TRADITIONAL_CHINESE: &[&str] = &["hant", "tw", "hk", "mo"];

/// Languages one `stt.language` setting or request may name.
pub const MAX_STT_LANGUAGES: usize = 16;

/// OpenAI transcription models that take a `languages` list, one code per
/// item, instead of a single `language`.
pub const OPENAI_LANGUAGE_LIST_MODELS: &[&str] = &["gpt-transcribe", "gpt-live-transcribe"];

/// Parts in the longest language code the pack table names (`uz-Latin-Russian`).
///
/// A longer tag is matched by this many leading parts at most before a script
/// is inferred from its region or its base language.
const MAX_EXACT_CODE_PARTS: usize = 3;

/// Present name of a renamed speech extra.
///
/// Plugins and older instructions still say `stt-whisper`; the package manager
/// and configuration now call it `whisper`.
#[must_use]
pub fn current_extra_name(extra: &str) -> &str {
    match extra {
        "stt-whisper" => "whisper",
        other => other,
    }
}

/// Keep the `whisper` extra only when some profile actually runs Whisper.
#[must_use]
pub fn without_unused_whisper<'a>(
    extras: impl IntoIterator<Item = &'a str>,
    whisper_used: bool,
) -> Vec<&'a str> {
    extras
        .into_iter()
        .filter(|extra| *extra != "whisper" || whisper_used)
        .collect()
}

/// Return a valid local model name, falling back to the TinyASR default.
///
/// Cloud-only names such as `whisper-1` cannot run on this machine, so they warn
/// once and use the default instead of failing on the first dictated clip.
#[must_use]
pub fn normalize_local_model(model_name: Option<&str>) -> &str {
    let Some(name) = model_name.map(str::trim).filter(|name| !name.is_empty()) else {
        return DEFAULT_LOCAL_MODEL;
    };
    if CLOUD_ONLY_LOCAL_MODELS.contains(&name) {
        tracing::warn!(
            "STT model '{name}' is a cloud-only name and cannot be used with the local provider. Falling back to '{DEFAULT_LOCAL_MODEL}'. Set stt.local.model to a valid local model ({}).",
            STT_MODEL_CATALOG.join(", ")
        );
        return DEFAULT_LOCAL_MODEL;
    }
    name
}

/// The Whisper size to run for a local model name: TinyASR's own name is not one.
#[must_use]
pub fn whisper_model(model_name: Option<&str>) -> &str {
    let name = normalize_local_model(model_name);
    if name == TINYASR_MODEL {
        DEFAULT_WHISPER_MODEL
    } else {
        name
    }
}

/// Whether this host's Whisper path is whisper.cpp (Windows on ARM64).
///
/// `faster-whisper` publishes no Windows ARM64 wheel, so the managed
/// whisper.cpp binary serves that machine instead.
#[must_use]
pub fn whisper_cpp_supported(os: &str, arch: &str) -> bool {
    os.trim().eq_ignore_ascii_case("windows")
        && matches!(
            arch.trim().to_ascii_lowercase().as_str(),
            "aarch64" | "arm64"
        )
}

/// Rejection for a Whisper size the Windows ARM64 build cannot run.
///
/// The message names the one supported size and points at TinyASR, which is the
/// engine every other install runs by default.
#[must_use]
pub fn whisper_cpp_model_error(model_name: &str) -> Option<String> {
    let model = model_name.trim();
    if model.is_empty() || model == DEFAULT_WHISPER_MODEL {
        return None;
    }
    Some(format!(
        "Whisper '{model}' is not available on Windows ARM64, only '{DEFAULT_WHISPER_MODEL}' is. Use the default local engine instead: `hermes config set stt.local.model tinyasr`"
    ))
}

/// Default Groq transcription model.
const GROQ_DEFAULT_MODEL: &str = "whisper-large-v3-turbo";

/// OpenAI transcription models that Groq does not serve.
const OPENAI_ONLY_STT_MODELS: &[&str] = &[
    "gpt-4o-mini-transcribe",
    "gpt-4o-transcribe",
    "gpt-4o-transcribe-diarize",
    "gpt-transcribe",
    "whisper-1",
];

/// Groq transcription models that OpenAI does not serve.
const GROQ_ONLY_STT_MODELS: &[&str] = &["whisper-large-v3", "whisper-large-v3-turbo"];

/// Groq models that were shut down: a config still naming one is remapped.
const RETIRED_GROQ_STT_MODELS: &[&str] = &["distil-whisper-large-v3-en"];

/// Host of OpenAI's own API.
const OPENAI_API_HOST: &str = "api.openai.com";

/// The model a transcription request sends to `provider`, given the one its
/// config names.
///
/// A name the vendor does not serve (it belongs to the other vendor, or Groq
/// shut it down) is replaced by the vendor's default, and only where that
/// vendor really receives the request:
///
/// - `groq` always replaces it: a proxy in front of Groq still hands the
///   request to Groq, which serves only its own models;
/// - `openai` replaces it for OpenAI itself (`base_url` unset, or on host
///   `api.openai.com`) and for the Nous gateway that passes speech on to
///   OpenAI (`is_managed_openai_audio_gateway`).
///
/// Any other `openai` address may be someone's own OpenAI-compatible server,
/// which can serve any name, so the configured name is kept there. Every other
/// provider serves the name it is given. A model that was not configured is
/// the vendor's own default.
#[must_use]
pub fn resolve_served_stt_model(
    provider: &str,
    configured_model: &str,
    base_url: Option<&str>,
    is_managed_openai_audio_gateway: bool,
) -> String {
    let provider = provider.trim();
    let model = configured_model.trim();
    let (foreign, default) = if provider.eq_ignore_ascii_case("groq") {
        (Some(OPENAI_ONLY_STT_MODELS), GROQ_DEFAULT_MODEL)
    } else if provider.eq_ignore_ascii_case("openai") {
        let reaches_openai = base_url_reaches_openai(base_url) || is_managed_openai_audio_gateway;
        (
            reaches_openai.then_some(GROQ_ONLY_STT_MODELS),
            OPENAI_DEFAULT_MODEL,
        )
    } else {
        return model.to_owned();
    };
    if model.is_empty() {
        return default.to_owned();
    }
    let unserved = foreign.is_some_and(|foreign| {
        foreign
            .iter()
            .chain(RETIRED_GROQ_STT_MODELS)
            .any(|name| name.eq_ignore_ascii_case(model))
    });
    if unserved {
        tracing::info!("STT model '{model}' is not available on {provider}, using {default}");
        default.to_owned()
    } else {
        model.to_owned()
    }
}

/// Whether a base URL reaches OpenAI's own API: none is configured, or its
/// host is OpenAI's.
fn base_url_reaches_openai(base_url: Option<&str>) -> bool {
    base_url.is_none_or(|base_url| {
        base_url.trim().is_empty() || base_url_host_matches(base_url, OPENAI_API_HOST)
    })
}

/// Whether the host of `base_url` is `domain` or one of its subdomains.
///
/// The host is read from the parsed URL, so a lookalike (`domain` used as a
/// path segment, or as the end of a longer name) does not match. A bare
/// `host[:port][/path]` is read as well as a full URL.
fn base_url_host_matches(base_url: &str, domain: &str) -> bool {
    let trimmed = base_url.trim();
    let candidate = if trimmed.contains("://") {
        trimmed.to_owned()
    } else {
        format!("http://{trimmed}")
    };
    let Ok(url) = Url::parse(&candidate) else {
        return false;
    };
    let domain = domain.trim().trim_end_matches('.').to_ascii_lowercase();
    url.host_str().is_some_and(|host| {
        let host = host.trim_end_matches('.').to_ascii_lowercase();
        host == domain
            || host
                .strip_suffix(domain.as_str())
                .is_some_and(|label| label.len() > 1 && label.ends_with('.'))
    })
}

/// The model one OpenAI-compatible transcription endpoint actually serves.
///
/// A Groq destination reached through a compatible base URL runs Groq's
/// models, and every other destination is an OpenAI-style route. The
/// configured name is kept unless that vendor cannot serve it; an unset name
/// becomes the vendor's own default.
fn resolved_model_for_endpoint(configured: Option<&str>, endpoint: &Url) -> String {
    let provider = if base_url_host_matches(endpoint.as_str(), "api.groq.com")
        || base_url_host_matches(endpoint.as_str(), "groq.com")
    {
        "groq"
    } else {
        "openai"
    };
    resolve_served_stt_model(
        provider,
        configured.unwrap_or(""),
        Some(endpoint.as_str()),
        false,
    )
}

/// The vocabulary a Mistral Voxtral transcription sends, and the entries
/// that were split to build it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedMistralContextBias {
    /// One token per item, in the order the config lists them.
    pub tokens: Vec<String>,
    /// Config entries that held a space or a comma, each once and in the
    /// order written, so the caller warns about each of them once.
    pub split_multi_token_entries: Vec<String>,
}

/// The vocabulary bias a Mistral transcription sends.
///
/// `mistral_bias` (`stt.mistral.context_bias`) is used when it yields at
/// least one token; otherwise `global_bias` (`stt.context_bias`) is read the
/// same way. The API answers HTTP 400 (code 3051) to an item holding a space
/// or a comma, so every entry is split on commas and whitespace into single
/// tokens. An entry split into several is reported in
/// [`ResolvedMistralContextBias::split_multi_token_entries`].
#[must_use]
pub fn resolve_mistral_context_bias(
    mistral_bias: Option<&[String]>,
    global_bias: Option<&[String]>,
) -> ResolvedMistralContextBias {
    for source in [mistral_bias, global_bias].into_iter().flatten() {
        let resolved = split_context_bias(source);
        if !resolved.tokens.is_empty() {
            return resolved;
        }
    }
    ResolvedMistralContextBias {
        tokens: Vec::new(),
        split_multi_token_entries: Vec::new(),
    }
}

/// Split every entry of one `context_bias` list into the tokens it names.
fn split_context_bias(entries: &[String]) -> ResolvedMistralContextBias {
    let mut resolved = ResolvedMistralContextBias {
        tokens: Vec::new(),
        split_multi_token_entries: Vec::new(),
    };
    for entry in entries {
        let mut entry_tokens = 0_usize;
        for token in entry
            .split(|character: char| character == ',' || character.is_whitespace())
            .filter(|token| !token.is_empty())
        {
            entry_tokens += 1;
            resolved.tokens.push(token.to_owned());
        }
        let split = entry_tokens > 1;
        if split && !resolved.split_multi_token_entries.contains(entry) {
            resolved.split_multi_token_entries.push(entry.clone());
        }
    }
    resolved
}

/// What an error message says when it names the vocabulary, or the status
/// that may have refused it.
const MISTRAL_BIAS_REJECTION_MARKERS: &[&str] = &["context_bias", "context bias", "status 400"];

/// Whether a failed Mistral request is worth one retry without the vocabulary:
/// the status is 400, or the error names the vocabulary.
///
/// This decides that a retry is worth its cost, not that the vocabulary is at
/// fault. The server names the vocabulary only sometimes, so an unrelated 400
/// (an unknown model, corrupt audio) qualifies as well. An outage, a refused
/// key or a timeout is left alone: neither its status nor its message says so.
#[must_use]
pub fn may_be_mistral_context_bias_rejection(
    status_code: Option<u16>,
    error_message: &str,
) -> bool {
    if status_code == Some(400) {
        return true;
    }
    let message = error_message.to_ascii_lowercase();
    MISTRAL_BIAS_REJECTION_MARKERS
        .iter()
        .any(|marker| message.contains(*marker))
}

/// How a Mistral transcription sent with a vocabulary bias ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MistralSttAttemptOutcome<T, E> {
    /// The request produced its result.
    Transcribed {
        /// What the request that succeeded returned.
        value: T,
        /// Vocabulary terms the request that produced `value` carried.
        active_bias_terms: usize,
        /// The vocabulary was refused and `value` came from a retry without
        /// it. The retry succeeding is what earns the warning about the
        /// configured vocabulary: when the retry fails too, the vocabulary is
        /// not shown to be at fault and nothing is said about it.
        earned_vocabulary_rejection_warning: bool,
    },
    /// The transcription failed: the error of the first request, also when a
    /// retry was made.
    Failed(E),
}

/// Run one Mistral transcription with its vocabulary `tokens`, retrying once
/// without the vocabulary when the server may have refused it.
///
/// A refused vocabulary must never cost the transcription, so a failure that
/// [`may_be_mistral_context_bias_rejection`] accepts is retried once with no
/// tokens. The retry succeeding earns the vocabulary warning
/// ([`MistralSttAttemptOutcome::Transcribed`]); when the retry fails too, the
/// first request's error is the one returned and the vocabulary is not blamed
/// for a failure it did not cause.
#[must_use]
pub fn run_mistral_stt_with_bias_fallback<T, E, F>(
    tokens: &[String],
    mut attempt: F,
) -> MistralSttAttemptOutcome<T, E>
where
    F: FnMut(&[String]) -> Result<T, (Option<u16>, String, E)>,
{
    match attempt(tokens) {
        Ok(value) => MistralSttAttemptOutcome::Transcribed {
            value,
            active_bias_terms: tokens.len(),
            earned_vocabulary_rejection_warning: false,
        },
        Err((status, message, original_error)) => {
            retry_without_vocabulary(tokens, status, &message, original_error, &mut attempt)
        }
    }
}

/// Retry a failed request without its vocabulary, or return the original
/// failure.
fn retry_without_vocabulary<T, E, F>(
    tokens: &[String],
    status: Option<u16>,
    message: &str,
    original_error: E,
    attempt: &mut F,
) -> MistralSttAttemptOutcome<T, E>
where
    F: FnMut(&[String]) -> Result<T, (Option<u16>, String, E)>,
{
    let may_be_refused =
        !tokens.is_empty() && may_be_mistral_context_bias_rejection(status, message);
    if !may_be_refused {
        return MistralSttAttemptOutcome::Failed(original_error);
    }
    match attempt(&[]) {
        Ok(value) => MistralSttAttemptOutcome::Transcribed {
            value,
            active_bias_terms: 0,
            earned_vocabulary_rejection_warning: true,
        },
        Err(_) => MistralSttAttemptOutcome::Failed(original_error),
    }
}

/// TinyASR's canonical language code for a language as a user or an OS writes it.
///
/// Accepts `pt-BR`, `zh_TW`, `no`, `iw`, and the Chinese script names; returns
/// `None` when no TinyASR model pack covers the language. A script or dialect
/// the tag names is kept (`zh-Hans-HK` stays Simplified, `uz-Cyrl-UZ` keeps
/// Cyrillic) before one is inferred from the region or the base language.
#[must_use]
pub fn language_code(value: &str) -> Option<&'static str> {
    let raw = value.trim();
    if raw.is_empty() {
        return None;
    }
    let primary = raw.split('.').next().unwrap_or(raw).replace('_', "-");
    let folded = primary.to_ascii_lowercase();
    let parts: Vec<&str> = folded.split('-').collect();
    let first = *parts.first()?;
    // Prefer the longest named script or dialect before inferring one from the
    // region (zh-Hans-HK) or the base language (uz-Cyrl-UZ).
    let longest = parts.len().min(MAX_EXACT_CODE_PARTS);
    let named = (2..=longest)
        .rev()
        .find_map(|size| exact_language(&parts[..size].join("-")));
    if let Some(exact) = named {
        return Some(exact);
    }
    if first == "zh" || matches!(raw, "繁體中文" | "简体中文" | "繁体中文" | "簡體中文")
    {
        let traditional =
            raw.starts_with('繁') || parts.iter().any(|part| TRADITIONAL_CHINESE.contains(part));
        return Some(if traditional { "zh-Hant" } else { "zh-Hans" });
    }
    let base = language_alias(first);
    if base == "sr" && parts.contains(&"latn") {
        return Some("sr_latn");
    }
    canonical_language(base)
}

/// Every language a comma-separated hint names, trimmed and deduplicated in
/// the order written. `"en, ko"` names two languages for someone who speaks
/// both; an empty hint names none.
#[must_use]
pub fn language_codes(hint: &str) -> Vec<String> {
    let mut codes: Vec<String> = Vec::new();
    for part in hint.split(',') {
        let code = part.trim();
        if !code.is_empty() && !codes.iter().any(|known| known.as_str() == code) {
            codes.push(code.to_owned());
        }
    }
    codes
}

/// The one language to force on an engine that takes a single code, or `None`
/// when none or several are named so the engine detects instead.
#[must_use]
pub fn single_language(hint: &str) -> Option<String> {
    let mut codes = language_codes(hint);
    if codes.len() == 1 { codes.pop() } else { None }
}

/// The request fields carrying a language hint to an OpenAI transcription
/// model, keyed by field name.
///
/// `gpt-transcribe` and `gpt-live-transcribe` take a `languages` array with
/// one normalized ISO code per item; every other model takes one `language`.
/// An empty map means the request carries no hint and the engine detects.
#[must_use]
pub fn openai_language_fields(model: &str, language: &str) -> serde_json::Map<String, Value> {
    let mut fields = serde_json::Map::new();
    if OPENAI_LANGUAGE_LIST_MODELS
        .iter()
        .any(|listed| listed.eq_ignore_ascii_case(model.trim()))
    {
        let codes: Vec<Value> = language_codes(language)
            .into_iter()
            .filter_map(|code| iso_language(&code).map(Value::String))
            .collect();
        if !codes.is_empty() {
            fields.insert("languages".to_owned(), Value::Array(codes));
        }
        return fields;
    }
    if let Some(code) = single_language(language).and_then(|code| iso_language(&code)) {
        fields.insert("language".to_owned(), Value::String(code));
    }
    fields
}

/// Canonical TinyASR language code for a written code, when a pack covers it.
fn canonical_language(value: &str) -> Option<&'static str> {
    exact_language(&value.replace('_', "-").to_ascii_lowercase())
}

/// The pack-table code spelled like `key`, which is already lowercase with `-`
/// between its parts.
fn exact_language(key: &str) -> Option<&'static str> {
    TINYASR_PACKS
        .iter()
        .rev()
        .flat_map(|(_, languages)| languages.iter().copied())
        .find(|language| language.replace('_', "-").to_ascii_lowercase() == key)
}

/// Map one primary language subtag to the code TinyASR names it by.
fn language_alias(code: &str) -> &str {
    LANGUAGE_ALIASES
        .iter()
        .find_map(|(alias, canonical)| (*alias == code).then_some(*canonical))
        .unwrap_or(code)
}

/// Three-letter ISO 639-2/3 codes, and retired or narrower two-letter ones,
/// with the ISO 639-1 form each is reported as.
///
/// Providers report spoken languages in every spelling: some answer with
/// three-letter codes, others with two, and either may carry a region or
/// script. [`iso_language`] reduces all of them to one form.
const ISO_639_1: &[(&str, &str)] = &[
    ("aar", "aa"),
    ("abk", "ab"),
    ("afr", "af"),
    ("aka", "ak"),
    ("alb", "sq"),
    ("amh", "am"),
    ("ara", "ar"),
    ("arb", "ar"),
    ("arg", "an"),
    ("arm", "hy"),
    ("asm", "as"),
    ("ava", "av"),
    ("ave", "ae"),
    ("aym", "ay"),
    ("aze", "az"),
    ("azj", "az"),
    ("bak", "ba"),
    ("bam", "bm"),
    ("baq", "eu"),
    ("bel", "be"),
    ("ben", "bn"),
    ("bis", "bi"),
    ("bod", "bo"),
    ("bos", "bs"),
    ("bre", "br"),
    ("bul", "bg"),
    ("bur", "my"),
    ("cat", "ca"),
    ("ces", "cs"),
    ("cha", "ch"),
    ("che", "ce"),
    ("chi", "zh"),
    ("chu", "cu"),
    ("chv", "cv"),
    ("ckb", "ku"),
    ("cmn", "zh"),
    ("cor", "kw"),
    ("cos", "co"),
    ("cre", "cr"),
    ("cym", "cy"),
    ("cze", "cs"),
    ("dan", "da"),
    ("deu", "de"),
    ("div", "dv"),
    ("dut", "nl"),
    ("dzo", "dz"),
    ("ekk", "et"),
    ("ell", "el"),
    ("eng", "en"),
    ("epo", "eo"),
    ("est", "et"),
    ("eus", "eu"),
    ("ewe", "ee"),
    ("fao", "fo"),
    ("fas", "fa"),
    ("fij", "fj"),
    ("fil", "tl"),
    ("fin", "fi"),
    ("fra", "fr"),
    ("fre", "fr"),
    ("fry", "fy"),
    ("ful", "ff"),
    ("geo", "ka"),
    ("ger", "de"),
    ("gla", "gd"),
    ("gle", "ga"),
    ("glg", "gl"),
    ("glv", "gv"),
    ("gre", "el"),
    ("grn", "gn"),
    ("guj", "gu"),
    ("hat", "ht"),
    ("hau", "ha"),
    ("hbs", "sh"),
    ("heb", "he"),
    ("her", "hz"),
    ("hin", "hi"),
    ("hmo", "ho"),
    ("hrv", "hr"),
    ("hun", "hu"),
    ("hye", "hy"),
    ("ibo", "ig"),
    ("ice", "is"),
    ("ido", "io"),
    ("iii", "ii"),
    ("iku", "iu"),
    ("ile", "ie"),
    ("in", "id"),
    ("ina", "ia"),
    ("ind", "id"),
    ("ipk", "ik"),
    ("isl", "is"),
    ("ita", "it"),
    ("iw", "he"),
    ("jav", "jv"),
    ("jpn", "ja"),
    ("jw", "jv"),
    ("kal", "kl"),
    ("kan", "kn"),
    ("kas", "ks"),
    ("kat", "ka"),
    ("kau", "kr"),
    ("kaz", "kk"),
    ("khk", "mn"),
    ("khm", "km"),
    ("kik", "ki"),
    ("kin", "rw"),
    ("kir", "ky"),
    ("kmr", "ku"),
    ("kom", "kv"),
    ("kon", "kg"),
    ("kor", "ko"),
    ("kua", "kj"),
    ("kur", "ku"),
    ("lao", "lo"),
    ("lat", "la"),
    ("lav", "lv"),
    ("lim", "li"),
    ("lin", "ln"),
    ("lit", "lt"),
    ("ltz", "lb"),
    ("lub", "lu"),
    ("lug", "lg"),
    ("lvs", "lv"),
    ("mac", "mk"),
    ("mah", "mh"),
    ("mal", "ml"),
    ("mao", "mi"),
    ("mar", "mr"),
    ("may", "ms"),
    ("mkd", "mk"),
    ("mlg", "mg"),
    ("mlt", "mt"),
    ("mon", "mn"),
    ("mri", "mi"),
    ("msa", "ms"),
    ("mya", "my"),
    ("nau", "na"),
    ("nav", "nv"),
    ("nb", "no"),
    ("nbl", "nr"),
    ("nde", "nd"),
    ("ndo", "ng"),
    ("nep", "ne"),
    ("nld", "nl"),
    ("nn", "no"),
    ("nno", "no"),
    ("nob", "no"),
    ("nor", "no"),
    ("npi", "ne"),
    ("nya", "ny"),
    ("oci", "oc"),
    ("oji", "oj"),
    ("ori", "or"),
    ("orm", "om"),
    ("ory", "or"),
    ("oss", "os"),
    ("pan", "pa"),
    ("per", "fa"),
    ("pes", "fa"),
    ("pli", "pi"),
    ("pol", "pl"),
    ("por", "pt"),
    ("pus", "ps"),
    ("que", "qu"),
    ("roh", "rm"),
    ("ron", "ro"),
    ("rum", "ro"),
    ("run", "rn"),
    ("rus", "ru"),
    ("sag", "sg"),
    ("san", "sa"),
    ("sin", "si"),
    ("slk", "sk"),
    ("slo", "sk"),
    ("slv", "sl"),
    ("sme", "se"),
    ("smo", "sm"),
    ("sna", "sn"),
    ("snd", "sd"),
    ("som", "so"),
    ("sot", "st"),
    ("spa", "es"),
    ("sqi", "sq"),
    ("srd", "sc"),
    ("srp", "sr"),
    ("ssw", "ss"),
    ("sun", "su"),
    ("swa", "sw"),
    ("swe", "sv"),
    ("swh", "sw"),
    ("tah", "ty"),
    ("tam", "ta"),
    ("tat", "tt"),
    ("tel", "te"),
    ("tgk", "tg"),
    ("tgl", "tl"),
    ("tha", "th"),
    ("tib", "bo"),
    ("tir", "ti"),
    ("ton", "to"),
    ("tsn", "tn"),
    ("tso", "ts"),
    ("tuk", "tk"),
    ("tur", "tr"),
    ("twi", "tw"),
    ("uig", "ug"),
    ("ukr", "uk"),
    ("urd", "ur"),
    ("uzb", "uz"),
    ("uzn", "uz"),
    ("ven", "ve"),
    ("vie", "vi"),
    ("vol", "vo"),
    ("wel", "cy"),
    ("wln", "wa"),
    ("wol", "wo"),
    ("xho", "xh"),
    ("yid", "yi"),
    ("yor", "yo"),
    ("zha", "za"),
    ("zho", "zh"),
    ("zsm", "ms"),
    ("zul", "zu"),
];

/// ISO 639 codes that name no single spoken language: "uncoded", "several",
/// "undetermined", and "not speech".
const NO_LANGUAGE_CODES: &[&str] = &["mis", "mul", "und", "zxx"];

/// The spoken language in the form plugins read: ISO 639-1 (`en`), or ISO 639-3
/// where no two-letter form exists (`yue`).
///
/// Region, script, and dialect are dropped (`pt-BR`, `zh-Hans`): providers
/// disagree on them. `None` for anything that is not a language code.
#[must_use]
pub fn iso_language(value: &str) -> Option<String> {
    let base = value
        .trim()
        .replace('_', "-")
        .to_lowercase()
        .split('-')
        .next()?
        .to_owned();
    if base.is_empty() || !base.bytes().all(|byte| byte.is_ascii_alphabetic()) {
        return None;
    }
    let mapped = ISO_639_1
        .iter()
        .find(|(code, _)| *code == base)
        .map_or_else(|| base, |(_, iso)| (*iso).to_owned());
    match mapped.len() {
        2 | 3 if !NO_LANGUAGE_CODES.contains(&mapped.as_str()) => Some(mapped),
        _ => None,
    }
}

/// The one language every part of a recording was heard in, or `None` when they
/// differ or any part is unknown.
///
/// Each segment of a chunked transcription is detected on its own, so none of
/// them speaks for the whole recording. An empty listing names no language
/// either: agreement needs exactly one heard language.
#[must_use]
pub fn agreed_language<'a, I>(heard: I) -> Option<String>
where
    I: IntoIterator<Item = &'a str>,
{
    let agreed: BTreeSet<String> = heard
        .into_iter()
        .map(iso_language)
        .collect::<Option<BTreeSet<_>>>()?;
    if agreed.len() != 1 {
        return None;
    }
    agreed.into_iter().next()
}

/// Transcript texts Whisper is known to emit for silence.
///
/// Names of subtitle sites and a Japanese sign-off: marks nobody can say.
const WHISPER_HALLUCINATIONS: &[&str] = &[
    "amara.org",
    "www.mooji.org",
    "\u{3054}\u{8996}\u{8074}\u{3042}\u{308a}\u{304c}\u{3068}\u{3046}\u{3054}\u{3056}\u{3044}\u{307e}\u{3057}\u{305f}",
];

/// Punctuation and whitespace a filler run may be built from.
fn is_filler_mark(character: char) -> bool {
    matches!(character, '.' | ',' | '!') || character.is_whitespace()
}

/// Whether the whole text is one bare `ok`/`okay` with trailing marks.
///
/// One "Okay." is an answer, so the filler run never calls it silence.
fn is_bare_okay(text: &str) -> bool {
    let stripped = text.trim_matches(is_filler_mark);
    stripped == "ok" || stripped == "okay"
}

/// Whether the text is nothing but fillers and marks.
///
/// Mirrors the upstream filler run: any sequence of "thank you", "thanks",
/// "bye", "you", "ok", "okay", "beep", "the end", and `.`, `,`, `!`, or
/// whitespace.
fn is_filler_run(text: &str) -> bool {
    const FILLERS: [&str; 8] = [
        "thank you",
        "the end",
        "thanks",
        "okay",
        "bye",
        "you",
        "beep",
        "ok",
    ];
    if is_bare_okay(text) {
        return false;
    }
    let mut at = 0;
    while let Some(character) = text[at..].chars().next() {
        if is_filler_mark(character) {
            at += character.len_utf8();
            continue;
        }
        let rest = &text.as_bytes()[at..];
        let Some(filler) = FILLERS.iter().find(|filler| {
            rest.get(..filler.len())
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case(filler.as_bytes()))
        }) else {
            return false;
        };
        at += filler.len();
    }
    true
}

/// The text with every run of marks folded into one space, lowercased.
fn normalized_marks(text: &str) -> String {
    let mut normalized = String::with_capacity(text.len());
    let mut in_run = false;
    for character in text.chars() {
        if is_filler_mark(character) {
            if !in_run {
                normalized.push(' ');
                in_run = true;
            }
        } else {
            in_run = false;
            normalized.extend(character.to_lowercase());
        }
    }
    normalized
}

/// Whether the text is the sign-off chats received for silence.
///
/// "All right, thank you so much. Bye. Bye." with any mark spacing, and at
/// least one "bye".
fn is_silence_sign_off(text: &str) -> bool {
    let normalized = normalized_marks(text);
    let body = normalized
        .strip_prefix("all right ")
        .or_else(|| normalized.strip_prefix("allright "))
        .unwrap_or(&normalized);
    let Some(mut rest) = body.strip_prefix("thank you so much") else {
        return false;
    };
    let mut byes = 0;
    while let Some(after) = rest.strip_prefix(" bye") {
        byes += 1;
        rest = after;
    }
    byes >= 1 && rest.trim().is_empty()
}

/// One sound-caption element: `**BEEP**`, `[music]`, `(laughter)`,
/// `==== Transcribed by ... ====`, or one `music note` run.
fn caption_element(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    match text.chars().next()? {
        '*' => {
            let open = bytes
                .iter()
                .take(3)
                .take_while(|byte| **byte == b'*')
                .count();
            if bytes.get(open) == Some(&b'*') {
                return None;
            }
            let body_end = open + text[open..].find('*')?;
            if body_end == open {
                return None;
            }
            let close = text[body_end..]
                .bytes()
                .take_while(|byte| *byte == b'*')
                .count();
            if close != open || bytes.get(body_end + close) == Some(&b'*') {
                return None;
            }
            Some(body_end + close)
        }
        '[' => {
            let end = text.find(']')?;
            (end > 1 && !text[1..end].contains(['[', ']'])).then_some(end + 1)
        }
        '(' => {
            let end = text.find(')')?;
            (end > 1 && !text[1..end].contains(['(', ')'])).then_some(end + 1)
        }
        '=' => {
            let open = bytes.iter().take_while(|byte| **byte == b'=').count();
            if open < 2 || bytes.get(open) == Some(&b'=') {
                return None;
            }
            let body_end = open + text[open..].find('=')?;
            if body_end == open {
                return None;
            }
            let close = text[body_end..]
                .bytes()
                .take_while(|byte| *byte == b'=')
                .count();
            let end = body_end + close;
            (close >= 2 && bytes.get(end) != Some(&b'=')).then_some(end)
        }
        '\u{266a}' => {
            let note = '\u{266a}';
            // The closing note is three bytes, so its match index within the
            // slice after the opening note needs one more note length to be
            // absolute (e.g. "♪abc♪" consumes all 9 bytes).
            Some(
                text[note.len_utf8()..]
                    .find(note)
                    .map_or(text.len(), |index| index + 2 * note.len_utf8()),
            )
        }
        _ => None,
    }
}

/// Whether the text is nothing but sound captions and whitespace.
fn is_caption_run(text: &str) -> bool {
    let mut rest = text;
    let mut matched = false;
    loop {
        rest = rest.trim_start_matches(char::is_whitespace);
        if rest.is_empty() {
            return matched;
        }
        let Some(consumed) = caption_element(rest) else {
            return false;
        };
        rest = &rest[consumed..];
        matched = true;
    }
}

/// Whether a transcript is empty or a known Whisper hallucination on silence.
///
/// `model` is the result's model: TinyASR writes nothing for a clip without
/// speech, so its "Okay." and "Thank you." were said and are never filtered.
#[must_use]
pub fn is_whisper_hallucination(transcript: &str, model: Option<&str>) -> bool {
    let cleaned = transcript.trim().to_lowercase();
    if !cleaned.is_empty() && model.is_some_and(|model| model.eq_ignore_ascii_case("tinyasr")) {
        return false;
    }
    if cleaned.is_empty() {
        return true;
    }
    let stripped = strip_trailing_marks(&cleaned);
    WHISPER_HALLUCINATIONS.contains(&stripped)
        || is_filler_run(&cleaned)
        || is_silence_sign_off(&cleaned)
        || is_caption_run(&cleaned)
}

/// Trailing punctuation, marks, and emoji a hallucination check ignores.
fn strip_trailing_marks(text: &str) -> &str {
    text.trim_end_matches(|character: char| {
        matches!(character, '.' | '!' | '\u{fe0f}')
            || character.is_whitespace()
            || ('\u{2600}'..='\u{27bf}').contains(&character)
            || ('\u{1f300}'..='\u{1faff}').contains(&character)
    })
}

/// Local speech-to-text settings resolved from one profile's `stt` section.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SttSettings {
    /// Explicit provider (`stt.provider`); absent means the local default.
    pub provider: Option<String>,
    /// Shared language (`stt.language`).
    pub language: Option<String>,
    /// Language from [`LOCAL_STT_LANGUAGE_ENV`].
    pub env_language: Option<String>,
    /// Local model (`stt.local.model`).
    pub local_model: Option<String>,
    /// Local language override (`stt.local.language`).
    pub local_language: Option<String>,
    /// Optional decoder hint (`stt.local.initial_prompt`).
    pub initial_prompt: Option<String>,
    /// Raw `_config_version`; absent means the profile predates the migration.
    pub config_version: Option<u64>,
    /// `stt.enabled`; absent means enabled.
    pub enabled: Option<bool>,
}

impl SttSettings {
    /// Read either a top-level home configuration or one bare `stt` object.
    ///
    /// For a bare object, a top-level home `_config_version` is unavailable and
    /// should be passed through [`Self::from_home_config`] or
    /// [`Self::from_config_with_version`]. An embedded `_config_version` remains
    /// supported for backward compatibility.
    #[must_use]
    pub fn from_config_value(value: &Value) -> Self {
        if value.get("stt").is_some() {
            return Self::from_home_config(value);
        }
        let config_version = value.get("_config_version").and_then(Value::as_u64);
        Self::from_config_with_version(value, config_version)
    }

    /// Read the `stt` section and migration version from a top-level home config.
    #[must_use]
    pub fn from_home_config(home_config: &Value) -> Self {
        let config_version = home_config.get("_config_version").and_then(Value::as_u64);
        match home_config.get("stt") {
            Some(stt_config) => Self::from_config_with_version(stt_config, config_version),
            None => Self {
                config_version,
                ..Self::default()
            },
        }
    }

    /// Read one `stt` object with its top-level home migration version.
    #[must_use]
    pub fn from_config_with_version(stt_config: &Value, config_version: Option<u64>) -> Self {
        let local = stt_config.get("local");
        Self {
            provider: config_text(stt_config, "provider"),
            language: config_text(stt_config, "language"),
            env_language: None,
            local_model: local.and_then(|local| config_text(local, "model")),
            local_language: local.and_then(|local| config_text(local, "language")),
            initial_prompt: local.and_then(|local| config_text(local, "initial_prompt")),
            config_version,
            enabled: stt_config.get("enabled").and_then(Value::as_bool),
        }
    }

    /// Whether speech-to-text is enabled; absent configuration means enabled.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled.unwrap_or(true)
    }

    /// Explicit provider name, or `None` when the local default applies.
    #[must_use]
    pub fn explicit_provider(&self) -> Option<&str> {
        self.provider
            .as_deref()
            .map(str::trim)
            .filter(|provider| !provider.is_empty())
    }

    /// The language the user set, as written, or `None` when TinyASR should detect it.
    ///
    /// `stt.language: en` is the shipped default (and seeded into config by the
    /// installers) because Whisper guesses short clips badly; it says nothing
    /// about what the user speaks, so it never pins the engine.
    #[must_use]
    pub fn pinned_language(&self) -> Option<String> {
        if let Some(own) = self
            .local_language
            .as_deref()
            .map(str::trim)
            .filter(|language| !language.is_empty())
        {
            return (!own.eq_ignore_ascii_case("auto")).then(|| own.to_owned());
        }
        let shared = [self.language.as_deref(), self.env_language.as_deref()]
            .into_iter()
            .flatten()
            .map(str::trim)
            .find(|language| !language.is_empty())?;
        (!shared.eq_ignore_ascii_case("en") && !shared.eq_ignore_ascii_case("auto"))
            .then(|| shared.to_owned())
    }

    /// Every language the configured hint names, as written. `stt.language:
    /// "en, ko"` names two for someone who speaks both.
    #[must_use]
    pub fn language_codes(&self) -> Vec<String> {
        self.pinned_language()
            .map_or_else(Vec::new, |hint| language_codes(&hint))
    }

    /// Can TinyASR write every language in this hint (or the configured one
    /// when `language` is absent)?
    #[must_use]
    pub fn covers(&self, language: Option<&str>) -> bool {
        let pinned = match language
            .map(str::trim)
            .filter(|language| !language.is_empty() && !language.eq_ignore_ascii_case("auto"))
        {
            Some(language) => Some(language.to_owned()),
            None => self.pinned_language(),
        };
        pinned.is_none_or(|languages| {
            language_codes(&languages)
                .iter()
                .all(|language| language_code(language).is_some())
        })
    }

    /// Is TinyASR the engine for this config?
    #[must_use]
    pub fn uses_tinyasr(&self) -> bool {
        normalize_local_model(self.local_model.as_deref()) == TINYASR_MODEL && self.covers(None)
    }

    /// Does TinyASR transcribe this clip and so run the voice detector itself?
    ///
    /// TinyASR writes nothing for a clip without speech, so a hands-free take
    /// it transcribes is never put to the room-noise gate, which would only
    /// repeat its work. A Whisper size the caller named (`model`), or a
    /// language TinyASR cannot write (`language`, one a hook supplied, say),
    /// sends the clip to Whisper, which has no detector.
    #[must_use]
    pub fn tinyasr_checks_speech(&self, model: Option<&str>, language: Option<&str>) -> bool {
        let chosen = model
            .map(str::trim)
            .filter(|model| !model.is_empty())
            .or(self.local_model.as_deref());
        normalize_local_model(chosen) == TINYASR_MODEL && self.covers(language)
    }

    /// Does the room-noise gate ask the voice detector about a take that
    /// silence ended on an open microphone, before `provider` transcribes it?
    ///
    /// A cloud engine writes a plausible sentence for room noise, so it is
    /// always asked. The local provider is asked unless TinyASR runs the
    /// detector itself ([`Self::tinyasr_checks_speech`]). A profile with no
    /// provider transcribes nothing and asks nothing. A take the user ended by
    /// hand is never asked about, whichever provider transcribes it.
    #[must_use]
    pub fn hands_free_speech_checked(
        &self,
        provider: &str,
        model: Option<&str>,
        language: Option<&str>,
    ) -> bool {
        match provider {
            "local" => !self.tinyasr_checks_speech(model, language),
            "none" => false,
            _ => true,
        }
    }

    /// Does this home's raw configuration run Whisper on this machine?
    ///
    /// True for a chosen Whisper size or a language TinyASR does not cover. An
    /// unversioned or pre-migration profile that still holds the old default
    /// (`base`) is treated as the TinyASR default, not a choice.
    #[must_use]
    pub fn needs_whisper(&self) -> bool {
        if let Some(provider) = self.explicit_provider()
            && !provider.eq_ignore_ascii_case("local")
        {
            return false;
        }
        let model = self.local_model.as_deref().map_or("", str::trim);
        let legacy_base_default = self
            .config_version
            .is_none_or(|version| version < TINYASR_SINCE_CONFIG);
        let chosen = model.is_empty()
            || model == TINYASR_MODEL
            || (legacy_base_default && model == DEFAULT_WHISPER_MODEL);
        let pinned = self.pinned_language();
        !chosen
            || pinned.is_some_and(|languages| {
                !language_codes(&languages)
                    .iter()
                    .all(|language| language_code(language).is_some())
            })
    }

    /// May the action path install the local engine here?
    #[must_use]
    pub fn local_stt_installable(&self, host: &LocalSttHost) -> bool {
        if self.uses_tinyasr() {
            return host.tinyasr_installable;
        }
        (host.whisper_extra_supported || host.whisper_cpp) && host.lazy_installs_allowed
    }

    /// Which installed local backend resolves for this config, never installing.
    #[must_use]
    pub fn detect_local_backend(&self, host: &LocalSttHost) -> Option<LocalSttEngine> {
        if self.uses_tinyasr() {
            if host.local_command {
                return Some(LocalSttEngine::LocalCommand);
            }
            if host.tinyasr_engine {
                return Some(LocalSttEngine::TinyAsr);
            }
            return None;
        }
        if host.faster_whisper {
            return Some(LocalSttEngine::FasterWhisper);
        }
        host.local_command.then_some(LocalSttEngine::LocalCommand)
    }

    /// Passive provider resolution: explicit selection, local backend, or a Nous sign-in.
    ///
    /// Resolution must never install; the action path performs the on-demand
    /// install on first transcription.
    #[must_use]
    pub fn provider(&self, host: &LocalSttHost, nous_ready: bool) -> String {
        if !self.is_enabled() {
            return "none".to_owned();
        }
        if let Some(explicit) = self.explicit_provider() {
            return self.explicit_route(explicit, host);
        }
        let local = self.detect_local_backend(host);
        if local.is_none() && nous_ready && !self.local_stt_installable(host) {
            return "openai".to_owned();
        }
        local.map_or_else(|| "none".to_owned(), |engine| engine.provider().to_owned())
    }

    /// Resolve one explicit `stt.provider` selection.
    fn explicit_route(&self, explicit: &str, host: &LocalSttHost) -> String {
        if explicit.eq_ignore_ascii_case("local") {
            return self
                .detect_local_backend(host)
                .map_or_else(|| "none".to_owned(), |engine| engine.provider().to_owned());
        }
        if explicit.eq_ignore_ascii_case("local_command") {
            if host.local_command {
                return "local_command".to_owned();
            }
            return self
                .detect_local_backend(host)
                .map_or_else(|| "none".to_owned(), |engine| engine.provider().to_owned());
        }
        explicit.to_owned()
    }

    /// Local engine a fallback transcription should try first.
    ///
    /// A Whisper size the user chose runs on Whisper where it is installed;
    /// TinyASR still answers where Whisper is not. A default profile always
    /// prefers the on-device engine when its binary is present.
    #[must_use]
    pub fn fallback_engine(&self, host: &LocalSttHost) -> Option<LocalSttEngine> {
        let whisper_first = normalize_local_model(self.local_model.as_deref()) != TINYASR_MODEL
            && (host.faster_whisper || host.local_command);
        if !whisper_first && self.covers(None) && host.tinyasr_engine {
            return Some(LocalSttEngine::TinyAsr);
        }
        self.detect_local_backend(host)
    }

    /// Provider an action (transcription or warm-up) runs, including a local install.
    #[must_use]
    pub fn action_provider(&self, host: &LocalSttHost, nous_ready: bool) -> String {
        if !self.is_enabled() {
            return "none".to_owned();
        }
        let provider = self.provider(host, nous_ready);
        if provider == "none"
            && self.local_stt_installable(host)
            && matches!(self.explicit_provider(), None | Some("local"))
        {
            return "local".to_owned();
        }
        provider
    }

    /// Local engine an action should run, or `None` for a cloud/disabled route.
    #[must_use]
    pub fn action_engine(&self, host: &LocalSttHost, nous_ready: bool) -> Option<LocalSttEngine> {
        match self.action_provider(host, nous_ready).as_str() {
            "local" => self
                .detect_local_backend(host)
                .or_else(|| self.installable_engine(host)),
            "local_command" => Some(LocalSttEngine::LocalCommand),
            _ => None,
        }
    }

    /// The engine an on-demand install would produce.
    fn installable_engine(&self, host: &LocalSttHost) -> Option<LocalSttEngine> {
        if !self.local_stt_installable(host) {
            return None;
        }
        if self.uses_tinyasr() {
            Some(LocalSttEngine::TinyAsr)
        } else if host.whisper_cpp {
            Some(LocalSttEngine::WhisperCpp)
        } else if host.whisper_extra_supported {
            Some(LocalSttEngine::FasterWhisper)
        } else {
            None
        }
    }

    /// Whether a wake word or voice session can send this utterance to transcription.
    #[must_use]
    pub fn stt_ready(&self, host: &LocalSttHost, nous_ready: bool) -> bool {
        self.is_enabled() && self.action_provider(host, nous_ready) != "none"
    }

    /// Why no speech-to-text provider is available on this machine.
    #[must_use]
    pub fn no_provider_error(&self, host: &LocalSttHost, lazy_install_failed: bool) -> String {
        let whisper = self.explicit_provider().is_none_or(|provider| {
            provider.eq_ignore_ascii_case("local") || provider.eq_ignore_ascii_case("local_command")
        }) && !self.uses_tinyasr();
        if whisper
            && !lazy_install_failed
            && self.covers(None)
            && (host.tinyasr_engine || host.tinyasr_installable)
        {
            return "Whisper can't be installed here. Use the default local engine instead: `hermes config set stt.local.model tinyasr`".to_owned();
        }
        let engine = if whisper {
            "Whisper, which your stt.local.model or language needs,"
        } else {
            "Local transcription"
        };
        format!(
            "No STT provider available: {engine} can't be installed here. Configure {LOCAL_STT_COMMAND_ENV} or a local whisper CLI, sign in to Nous Portal, or pick a cloud provider (Groq, OpenAI, Mistral, xAI, ElevenLabs, DeepInfra, Gemini). {SETUP_HINT}"
        )
    }
}

/// What this machine can run for local transcription.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LocalSttHost {
    /// A `faster-whisper` runtime is importable.
    pub faster_whisper: bool,
    /// This platform can install the Whisper extra.
    pub whisper_extra_supported: bool,
    /// The managed whisper.cpp binary serves this target.
    pub whisper_cpp: bool,
    /// A user command is configured through [`LOCAL_STT_COMMAND_ENV`].
    pub local_command: bool,
    /// The TinyASR engine binary is present.
    pub tinyasr_engine: bool,
    /// The TinyASR engine can be installed on this machine.
    pub tinyasr_installable: bool,
    /// Lazy installs are allowed by policy.
    pub lazy_installs_allowed: bool,
}

/// Local transcription engine selected for one profile on this machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalSttEngine {
    /// TinyASR (`hermes-asr`), the default on-device engine.
    TinyAsr,
    /// `faster-whisper` running a chosen Whisper size.
    FasterWhisper,
    /// Managed whisper.cpp, used on Windows ARM64.
    WhisperCpp,
    /// A user-provided local command.
    LocalCommand,
}

impl LocalSttEngine {
    /// Provider name this engine reports to status and tooling.
    #[must_use]
    pub const fn provider(self) -> &'static str {
        match self {
            Self::TinyAsr | Self::FasterWhisper | Self::WhisperCpp => "local",
            Self::LocalCommand => "local_command",
        }
    }
}

/// Read one trimmed non-empty string from a JSON configuration section.
fn config_text(section: &Value, key: &str) -> Option<String> {
    section
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

/// Voice-mode status label for a built-in provider.
///
/// The local label is deliberately not "Local Whisper": the default engine is
/// TinyASR, and the same provider also runs a chosen Whisper size.
#[must_use]
pub fn voice_native_stt_label(provider: &str) -> Option<&'static str> {
    match provider {
        "local" => Some("on this machine"),
        "local_command" => Some("local command"),
        "groq" => Some("Groq"),
        "openai" => Some("OpenAI"),
        "mistral" => Some("Mistral Voxtral"),
        "xai" => Some("xAI"),
        "elevenlabs" => Some("ElevenLabs Scribe"),
        "deepinfra" => Some("DeepInfra"),
        "gemini" => Some("Google Gemini"),
        _ => None,
    }
}

/// Label shown in speech-to-text pickers for a built-in provider.
#[must_use]
pub fn builtin_stt_label(provider: &str) -> Option<&'static str> {
    BUILTIN_STT_LABELS
        .iter()
        .find_map(|(name, label)| (*name == provider).then_some(*label))
}

/// The `stt provider:` status line shown by `/voice status`.
#[must_use]
pub fn voice_stt_status_line(
    settings: &SttSettings,
    host: &LocalSttHost,
    nous_ready: bool,
) -> String {
    if !settings.is_enabled() {
        return "STT provider: DISABLED in config (stt.enabled: false)".to_owned();
    }
    let provider = settings.action_provider(host, nous_ready);
    if let Some(label) = voice_native_stt_label(&provider) {
        return format!("STT provider: OK ({label})");
    }
    "STT provider: MISSING (run `hermes tools` and configure Speech-to-Text: Local transcription or a cloud provider)".to_owned()
}

/// Why local transcription cannot run, naming a failed install's own reason.
#[must_use]
pub fn local_stt_unavailable_message(install_failure: Option<&str>) -> String {
    install_failure.map_or_else(
        || LOCAL_STT_NOT_INSTALLED.to_owned(),
        |reason| format!("Local transcription couldn't be set up: {reason}"),
    )
}

/// Pinned TinyASR model revision, the files the engine is tested with.
pub const TINYASR_REVISION: &str = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239";

/// TinyASR model pack extension.
pub const TINYASR_PACK_EXTENSION: &str = "tzf";

/// Voice-activity model file.
pub const TINYASR_VAD_FILE: &str = "silero_vad.onnx";

/// Language-identification model file.
pub const TINYASR_LID_FILE: &str = "tinylid.bin";

/// One compressed TinyASR model archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TinyAsrModelFile {
    /// Compressed file name (`en-ru-uk.tzf.gz`, `silero_vad.onnx.gz`, ...).
    pub name: &'static str,
    /// Hex SHA-256 of the compressed file.
    pub sha256: &'static str,
    /// Compressed size in bytes.
    pub bytes: u64,
}

/// The TinyASR model files Hermes downloads, with the checksums they are pinned to.
pub const TINYASR_MODEL_FILES: &[TinyAsrModelFile] = &[
    TinyAsrModelFile {
        name: "am.tzf.gz",
        sha256: "51a75b6df8bdc1b1d220015c5a9849499dfe63b8e1c59b7e9d4fa5777f6bb827",
        bytes: 36_730_123,
    },
    TinyAsrModelFile {
        name: "ar.tzf.gz",
        sha256: "ab77dcb6a17fd2b4b0d0ecf1534f6b1147ab28dbabcd6e5a4c4340bdd5eeb4e3",
        bytes: 31_288_180,
    },
    TinyAsrModelFile {
        name: "be.tzf.gz",
        sha256: "550c75a2e67f7d9a8f9a294a30d174ea3d4e6823035ce7905581f034c406f744",
        bytes: 36_771_925,
    },
    TinyAsrModelFile {
        name: "bg-sr-hr-bs-sl-mk.tzf.gz",
        sha256: "5a0818f88129b4ca15a6e5684901329a056661d9b8b8025d69ac8bb242d9d189",
        bytes: 36_792_910,
    },
    TinyAsrModelFile {
        name: "bn.tzf.gz",
        sha256: "acf676cdf33b97072f83224a5af7af105f1a4d86d7e448b6a4afc5d387cba791",
        bytes: 35_834_382,
    },
    TinyAsrModelFile {
        name: "el.tzf.gz",
        sha256: "d3f8672c1908d2bcc34c92ee33b32ea89deea0c0e94559b923d5b4a7f3cc2361",
        bytes: 35_845_004,
    },
    TinyAsrModelFile {
        name: "en-es-it-pt.tzf.gz",
        sha256: "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20",
        bytes: 32_201_841,
    },
    TinyAsrModelFile {
        name: "en-km.tzf.gz",
        sha256: "3c967ecf85208ef859f8610084df306b844f01a82f072aeda1413f960774d590",
        bytes: 30_127_841,
    },
    TinyAsrModelFile {
        name: "en-ru-uk.tzf.gz",
        sha256: "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53",
        bytes: 33_400_935,
    },
    TinyAsrModelFile {
        name: "fa.tzf.gz",
        sha256: "88dce8f9af55e337f325834222808017fe5764a35e5a8ac52375b4779808e71f",
        bytes: 35_815_690,
    },
    TinyAsrModelFile {
        name: "fr-de.tzf.gz",
        sha256: "bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226",
        bytes: 32_274_593,
    },
    TinyAsrModelFile {
        name: "gu-bn-pa-si-or-as.tzf.gz",
        sha256: "5199fb8981ed019731d7baa1b078043607814b9c10ee76f0ef741a4583d9c83d",
        bytes: 38_290_793,
    },
    TinyAsrModelFile {
        name: "he.tzf.gz",
        sha256: "dcda824d137c690816796803af6dfccaab82beb3a1d9387e446803b12aa2d365",
        bytes: 37_799_563,
    },
    TinyAsrModelFile {
        name: "hi-mr-ur.tzf.gz",
        sha256: "e3e961db0dfb0fc7508b70015280a1e7aae97d5a458840ca08b7d475e59a94ed",
        bytes: 31_845_582,
    },
    TinyAsrModelFile {
        name: "hu-fi-et.tzf.gz",
        sha256: "1a9748a89206e1dd0d34111d36e9c26e6ce81118da9258287601adcaaebca353",
        bytes: 37_774_766,
    },
    TinyAsrModelFile {
        name: "id-ms.tzf.gz",
        sha256: "5f4dc3a9a59b4ffbac3dfcef3cbd487c1859cb3967f38c1400e7a85230ae7eac",
        bytes: 31_307_736,
    },
    TinyAsrModelFile {
        name: "ja.tzf.gz",
        sha256: "a45ae9ceefd835f445129186d305162ee40a2c7603b2c8bd762e4a51cbb303d7",
        bytes: 38_764_152,
    },
    TinyAsrModelFile {
        name: "ka-hy.tzf.gz",
        sha256: "28977ea8f4dae34968e1bc8f717dc8c34773fdbad97e5991c4fa369e22e5d73b",
        bytes: 36_813_389,
    },
    TinyAsrModelFile {
        name: "kk-ky.tzf.gz",
        sha256: "9af0bc3bb49824d7c5e02a9f81118b19d5d8984af75479a8ab18e8e0ccc7bd12",
        bytes: 37_766_858,
    },
    TinyAsrModelFile {
        name: "ko.tzf.gz",
        sha256: "90628502ceb88b0d06f7d47a0d01f2a2c5be7ff5df940050c8a58837396a24f0",
        bytes: 37_771_646,
    },
    TinyAsrModelFile {
        name: "ku.tzf.gz",
        sha256: "142e1985f19571e75761fecd7d40d27d67f6c21090e4245cdebbb28205b08ae8",
        bytes: 36_787_158,
    },
    TinyAsrModelFile {
        name: "lt-lv.tzf.gz",
        sha256: "908d833e27a77289c20ff114b9567e45836d33eb7b79af037df649906b7d6991",
        bytes: 36_807_639,
    },
    TinyAsrModelFile {
        name: "mn.tzf.gz",
        sha256: "4ad0c074a4996f2e7de27a96504b5967fb53dc218b1c701c7c7b34d87f50f295",
        bytes: 36_715_471,
    },
    TinyAsrModelFile {
        name: "my.tzf.gz",
        sha256: "d0deec7b8c745e5f66424c3b98e745d300b0c5f881372a040216dfcbdffda7ce",
        bytes: 35_838_550,
    },
    TinyAsrModelFile {
        name: "nl-sv-no-da-is-af.tzf.gz",
        sha256: "f3953e13b986071c11fc333ae6d9ca973fc0a67e9364fb5203e4ac7082e8d234",
        bytes: 38_278_216,
    },
    TinyAsrModelFile {
        name: "pl-cs-sk.tzf.gz",
        sha256: "66ecf9a7b787e9dc77e8b1eb56357e38f309101ea8c531825b34961f8da891fd",
        bytes: 31_813_763,
    },
    TinyAsrModelFile {
        name: "ro-sq.tzf.gz",
        sha256: "3ded1e7a2330cf38ebabbf1521d90f91ab6f3c32fbf01be009910fc190546d91",
        bytes: 36_809_390,
    },
    TinyAsrModelFile {
        name: "ta-te-kn-ml.tzf.gz",
        sha256: "650a602c38c3472f0edc7aed79419fa059dc1b8887dc2e49e2333503add04853",
        bytes: 38_749_394,
    },
    TinyAsrModelFile {
        name: "tg.tzf.gz",
        sha256: "362f72d70df36b7c7dfeb78b440165d2c3035468dcb39eed0997aa371ebe2f69",
        bytes: 36_742_394,
    },
    TinyAsrModelFile {
        name: "th-lo.tzf.gz",
        sha256: "0293cfe94a3a344c308365e348570427d6436f7bcc737da961d69eedc4c2b7d8",
        bytes: 36_804_870,
    },
    TinyAsrModelFile {
        name: "tk.tzf.gz",
        sha256: "17c8a03f92f6a80f3d20536fea81b685b8fe801f7b2226c767cf0f27fb27c967",
        bytes: 36_778_359,
    },
    TinyAsrModelFile {
        name: "tr-az.tzf.gz",
        sha256: "8c24de3262e4615cb0734a32be7ebf9e48eaddf60d9a9bfd4f95d16bb0691a78",
        bytes: 31_313_496,
    },
    TinyAsrModelFile {
        name: "tt-ba.tzf.gz",
        sha256: "3417ec872ce7cd9fff0935534a01d788d05b66d5c3e1b6c84f2b46d020442052",
        bytes: 37_754_681,
    },
    TinyAsrModelFile {
        name: "uz.tzf.gz",
        sha256: "28593eb4d94907077162a508c3953913e25ee1ae7e1c49888812e86e4a955546",
        bytes: 34_192_838,
    },
    TinyAsrModelFile {
        name: "vi.tzf.gz",
        sha256: "57435cb0ccc03aabd571b15fe550dcb5474f7abc75d4e7f541aaa7d5cf6d25fe",
        bytes: 36_794_068,
    },
    TinyAsrModelFile {
        name: "yue.tzf.gz",
        sha256: "8e7cce5aed5c546930259bb7f0eb5073b72194c2a403775b5b30e00c32fec29e",
        bytes: 39_728_127,
    },
    TinyAsrModelFile {
        name: "zh.tzf.gz",
        sha256: "533cd1ccf30fc6f4e0308dfa81f80f0323bacc51a927c1850a24e7a8e176bb59",
        bytes: 37_248_428,
    },
    TinyAsrModelFile {
        name: "silero_vad.onnx.gz",
        sha256: "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
        bytes: 1_936_861,
    },
    TinyAsrModelFile {
        name: "tinylid.bin.gz",
        sha256: "40237963d6012b31ac8a62a3efe887f0a1a1a07ed6dd99bf0b3e48b739029876",
        bytes: 3_877_996,
    },
];

/// TinyASR language packs and the language codes each covers.
///
/// Where several packs cover a language, the later entry is the more accurate
/// one and owns it in [`tinyasr_pack_of`].
pub const TINYASR_PACKS: &[(&str, &[&str])] = &[
    ("am", &["am"]),
    (
        "ar",
        &[
            "ar",
            "ar-DZ",
            "ar-EG",
            "ar-Gulf",
            "ar-IQ",
            "ar-LY",
            "ar-Levantine",
            "ar-MA",
            "ar-MR",
            "ar-SD",
            "ar-TN",
            "ar-YE",
        ],
    ),
    ("be", &["be"]),
    (
        "bg-sr-hr-bs-sl-mk",
        &["bg", "bs", "hr", "mk", "sl", "sr", "sr_latn"],
    ),
    ("bn", &["bn"]),
    ("el", &["el"]),
    ("en-es-it-pt", &["es", "it", "pt"]),
    ("en-km", &["km"]),
    ("en-ru-uk", &["en", "ru", "uk"]),
    ("fa", &["fa"]),
    ("fr-de", &["de", "fr"]),
    ("gu-bn-pa-si-or-as", &["as", "gu", "or", "pa", "si"]),
    ("he", &["he"]),
    ("hi-mr-ur", &["hi", "hi-Deva", "mr", "mr-Deva", "ur"]),
    ("hu-fi-et", &["et", "fi", "hu"]),
    ("id-ms", &["id", "ms"]),
    ("ja", &["ja", "ja-Hira", "ja-Kana"]),
    ("ka-hy", &["hy", "ka"]),
    ("kk-ky", &["kk", "ky"]),
    ("ko", &["ko"]),
    ("ku", &["ku-Kurmanji", "ku-Sorani"]),
    ("lt-lv", &["lt", "lv"]),
    ("mn", &["mn"]),
    ("my", &["my"]),
    (
        "nl-sv-no-da-is-af",
        &["af", "da", "is", "nl", "no-Bokmål", "no-Nynorsk", "sv"],
    ),
    ("pl-cs-sk", &["cs", "pl", "sk"]),
    ("ro-sq", &["ro", "sq"]),
    ("ta-te-kn-ml", &["kn", "ml", "ta", "te"]),
    ("tg", &["tg"]),
    ("th-lo", &["lo", "th"]),
    ("tk", &["tk"]),
    ("tr-az", &["az", "tr"]),
    ("tt-ba", &["ba", "tt"]),
    ("uz", &["uz-Cyrl", "uz-Latin-Russian", "uz-Latn"]),
    ("vi", &["vi"]),
    ("yue", &["yue"]),
    ("zh", &["zh-Hans", "zh-Hant"]),
];

/// The model pack that covers `language`, or `None` for an uncovered language.
#[must_use]
pub fn tinyasr_pack_of(language: &str) -> Option<&'static str> {
    let key = language.replace('_', "-").to_ascii_lowercase();
    TINYASR_PACKS.iter().rev().find_map(|(pack, languages)| {
        languages
            .iter()
            .any(|code| code.replace('_', "-").to_ascii_lowercase() == key)
            .then_some(*pack)
    })
}

/// File name of the pack that covers `language` (`en-ru-uk.tzf`).
#[must_use]
pub fn tinyasr_pack_file(language: &str) -> Option<String> {
    tinyasr_pack_of(language).map(|pack| format!("{pack}.{TINYASR_PACK_EXTENSION}"))
}

/// Model archive metadata for a compressed or uncompressed file name.
#[must_use]
pub fn tinyasr_model_file(name: &str) -> Option<TinyAsrModelFile> {
    TINYASR_MODEL_FILES
        .iter()
        .copied()
        .find(|file| file.name == name || file.name.strip_suffix(".gz") == Some(name))
}

/// Download URL of one TinyASR model archive.
///
/// `HF_ENDPOINT` mirrors the Hugging Face catalog, as the upstream downloader
/// does; the repository and revision are pinned.
#[must_use]
pub fn tinyasr_model_url(name: &str) -> Option<String> {
    let file = tinyasr_model_file(name)?;
    let endpoint = std::env::var("HF_ENDPOINT")
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_owned());
    Some(format!(
        "{endpoint}/TelegramMessenger/TinyASR/resolve/{TINYASR_REVISION}/models/{}",
        file.name
    ))
}

/// TinyASR model directory under one Hermes root.
#[must_use]
pub fn tinyasr_models_dir(home_root: &Path) -> PathBuf {
    home_root.join("models").join("speech")
}

/// Environment variable naming an explicit `hermes-asr` executable.
pub const TINYASR_ENGINE_ENV: &str = "HERMES_ASR_BIN";

/// Environment variable naming an explicit ffmpeg executable.
pub const FFMPEG_ENV: &str = "HERMES_FFMPEG";

/// Binary name of the TinyASR engine.
pub const TINYASR_ENGINE_BINARY: &str = "hermes-asr";

/// Package name of the default on-device engine.
pub const HERMES_ASR_PACKAGE: &str = "hermes-asr";

/// Package name of the managed Windows ARM64 Whisper build.
pub const WHISPER_CPP_PACKAGE: &str = "whispercpp-cpu";

/// The only target whose Whisper path is whisper.cpp.
pub const WHISPER_CPP_TARGET: &str = "win32-arm64";

/// Sample rate every clip is decoded to before the engine reads it.
const TINYASR_SAMPLE_RATE: u32 = 16_000;

/// Bytes per second of mono PCM16 audio at [`TINYASR_SAMPLE_RATE`].
const TINYASR_PCM_BYTES_PER_SECOND: usize = 2 * TINYASR_SAMPLE_RATE as usize;

/// Quiet run put in front of every window the voice detector reads: it needs a
/// moment of silence before the first word.
const SPEECH_CHECK_LEAD_BYTES: usize = TINYASR_PCM_BYTES_PER_SECOND / 2;

/// Audio in one window: the detector reads 30 seconds at most.
const SPEECH_CHECK_WINDOW_BYTES: usize = 29 * TINYASR_PCM_BYTES_PER_SECOND;

/// Distance between the starts of two windows. They overlap, so a word on the
/// seam is whole in one of them.
const SPEECH_CHECK_STEP_BYTES: usize = 28 * TINYASR_PCM_BYTES_PER_SECOND;

/// The longest clip the voice detector reads; a longer one is not checked.
const SPEECH_CHECK_LONGEST_SECONDS: f64 = 120.0;

/// Time allowed for one speech check, reading the clip included.
const SPEECH_CHECK_TIME_LIMIT: Duration = Duration::from_secs(2);

/// What the voice detector could tell about one clip.
///
/// Only [`Self::Silence`] drops a hands-free take. Whenever the detector cannot
/// tell it answers [`Self::Unknown`], so a check that fails never costs the
/// user their words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechPresence {
    /// Speech was heard somewhere in the clip.
    Speech,
    /// The detector read the whole clip and heard nobody speak.
    Silence,
    /// The detector is not on this machine, could not read the clip, or ran
    /// out of time.
    Unknown,
}

/// Seconds of speech below which a clip is judged only among known languages.
const TINYASR_SHORT_SPEECH_SECONDS: f64 = 3.0;

/// How sure the detector must be of another language on a short clip when
/// only English is known. Unsure answers were wrong far more often than clear
/// ones, so they keep the user's own language.
const TINYASR_SHORT_PROBABILITY: f64 = 0.7;

/// Seconds of clear speech required before a detected language is remembered.
const TINYASR_LEARN_SPEECH_SECONDS: f64 = 5.0;

/// Detector probability required before a detected language is remembered.
const TINYASR_LEARN_PROBABILITY: f64 = 0.9;

/// How many recently spoken languages stay in the short list.
const MAX_LEARNED_LANGUAGES: usize = 3;

/// Codes the detector may not answer with: spelling or regional variants of another listed code.
const TINYASR_VARIANTS: &[&str] = &[
    "zh-Hant",
    "sr_latn",
    "hi-Deva",
    "mr-Deva",
    "ja-Hira",
    "ja-Kana",
    "uz-Latin-Russian",
    "uz-Cyrl",
    "no-Nynorsk",
];

/// Count of live guards that currently suspend TinyASR model downloads.
static TINYASR_DOWNLOADS_OFF: AtomicUsize = AtomicUsize::new(0);

/// RAII guard that suspends TinyASR model downloads while it lives.
#[derive(Debug)]
pub struct TinyAsrDownloadsOffGuard {
    active: bool,
}

impl Drop for TinyAsrDownloadsOffGuard {
    fn drop(&mut self) {
        if self.active {
            TINYASR_DOWNLOADS_OFF.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Use only model files already on disk for as long as the guard lives.
///
/// Live previews and fallbacks take this lane: a partial must not wait on a
/// model download, and a language guess from the first words may be wrong.
#[must_use]
pub fn tinyasr_downloads_off() -> TinyAsrDownloadsOffGuard {
    TINYASR_DOWNLOADS_OFF.fetch_add(1, Ordering::SeqCst);
    TinyAsrDownloadsOffGuard { active: true }
}

/// Whether TinyASR may fetch model files right now.
#[must_use]
pub fn tinyasr_downloads_allowed() -> bool {
    TINYASR_DOWNLOADS_OFF.load(Ordering::SeqCst) == 0
}

/// Rust target triple for one package-manager target name.
fn rust_target_triple(target: &str) -> Option<&'static str> {
    match target {
        "linux-x64" => Some("x86_64-unknown-linux-gnu"),
        "linux-arm64" | "linux-arm64-bionic" => Some("aarch64-unknown-linux-gnu"),
        "darwin-x64" => Some("x86_64-apple-darwin"),
        "darwin-arm64" => Some("aarch64-apple-darwin"),
        "win32-x64" => Some("x86_64-pc-windows-msvc"),
        "win32-arm64" => Some("aarch64-pc-windows-msvc"),
        _ => None,
    }
}

/// Release asset URL for the TinyASR engine on one target.
///
/// The Linux builds are static musl executables, so the bionic target uses the
/// same file as every other Linux target.
#[must_use]
pub fn hermes_asr_asset_name(version: &str, target: &str) -> Option<String> {
    let version = version.trim();
    if version.is_empty() {
        return None;
    }
    let target = if target == "linux-arm64-bionic" {
        "linux-arm64"
    } else {
        target
    };
    let triple = rust_target_triple(target)?.replace("-unknown-linux-gnu", "-unknown-linux-musl");
    let extension = if target.starts_with("win32") {
        "zip"
    } else {
        "tar.gz"
    };
    Some(format!(
        "https://github.com/NousResearch/hermes-asr/releases/download/v{version}/hermes-asr-{version}-{triple}.{extension}"
    ))
}

/// Why the managed whisper.cpp package is unavailable on a target.
#[must_use]
pub fn whisper_cpp_missing_reason(target: &str) -> Option<&'static str> {
    (target != WHISPER_CPP_TARGET).then_some("uses faster-whisper")
}

/// Release asset URL for the Windows ARM64 whisper.cpp build.
#[must_use]
pub fn whisper_cpp_asset_url(version: &str) -> String {
    format!(
        "https://github.com/ggml-org/whisper.cpp/releases/download/{version}/whisper-bin-win-cpu-arm64.zip"
    )
}

/// Find an executable in explicit directories without reading the environment.
#[must_use]
pub fn find_executable_in(binary: &str, directories: &[PathBuf]) -> Option<PathBuf> {
    let names = if cfg!(windows) && !binary.to_ascii_lowercase().ends_with(".exe") {
        vec![format!("{binary}.exe"), binary.to_owned()]
    } else {
        vec![binary.to_owned()]
    };
    for directory in directories {
        for name in &names {
            let candidate = directory.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Find an executable on one `PATH` value.
fn find_on_path_in(binary: &str, path: Option<OsString>) -> Option<PathBuf> {
    let directories: Vec<PathBuf> = std::env::split_paths(&path?).collect();
    find_executable_in(binary, &directories)
}

/// Find an executable on this process's `PATH`.
fn find_on_path(binary: &str) -> Option<PathBuf> {
    find_on_path_in(binary, std::env::var_os("PATH"))
}

/// Locate the TinyASR engine from its explicit override or `PATH`.
#[must_use]
pub fn find_tinyasr_engine() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os(TINYASR_ENGINE_ENV) {
        let path = PathBuf::from(explicit);
        if path.is_file() {
            return Some(path);
        }
    }
    find_on_path(TINYASR_ENGINE_BINARY)
}

/// The ffmpeg an operator pinned through [`FFMPEG_ENV`], when one is set.
///
/// An empty value is an unset override. The path is returned as pinned even
/// when it names no regular file, so the resolver fails closed on it instead
/// of silently decoding through another binary.
fn ffmpeg_override(override_value: Option<OsString>) -> Option<PathBuf> {
    let value = override_value?;
    (!value.is_empty()).then(|| PathBuf::from(value))
}

/// The ffmpeg pinned for a provider: its configured path, else [`FFMPEG_ENV`].
fn pinned_ffmpeg(configured: Option<&Path>, override_value: Option<OsString>) -> Option<PathBuf> {
    configured
        .map(Path::to_path_buf)
        .or_else(|| ffmpeg_override(override_value))
}

/// Locate ffmpeg from its explicit override or `PATH`.
///
/// A process started outside the `hermes` launcher does not inherit the PM
/// tools directory, so the engine decodes through whatever ffmpeg it can find.
/// A set override that names no regular file answers `None` instead of
/// falling back to `PATH`: the operator pinned that exact binary.
#[must_use]
pub fn find_ffmpeg_binary() -> Option<PathBuf> {
    find_ffmpeg_binary_in(std::env::var_os(FFMPEG_ENV), std::env::var_os("PATH"))
}

/// [`find_ffmpeg_binary`] over explicit environment values.
fn find_ffmpeg_binary_in(
    override_value: Option<OsString>,
    path: Option<OsString>,
) -> Option<PathBuf> {
    if let Some(explicit) = ffmpeg_override(override_value) {
        return explicit.is_file().then_some(explicit);
    }
    find_on_path_in("ffmpeg", path)
}

/// Resolve the ffmpeg a TinyASR clip decodes through.
///
/// The explicit override wins, then `PATH`, then a package-managed copy that
/// already exists. An explicit override that is missing or not a regular file
/// fails closed immediately: the operator pinned that exact binary, so
/// silently decoding through `PATH` or a managed copy would run something
/// other than what was configured. Installing a missing copy is attempted
/// only when `allow_install` is true: a live preview or a fallback whose
/// downloads are disabled must report the missing tool instead of fetching
/// one behind the user's back.
fn resolve_ffmpeg_executable(
    explicit: Option<&Path>,
    managed: Option<&Path>,
    path_lookup: impl FnOnce() -> Option<PathBuf>,
    install: impl FnOnce() -> Option<PathBuf>,
    allow_install: bool,
) -> HermesResult<PathBuf> {
    if let Some(path) = explicit {
        if !path.is_file() {
            return Err(HermesError::Config(format!(
                "the configured ffmpeg path {} is missing or not a regular file; fix or remove the override",
                path.display()
            )));
        }
        return Ok(path.to_path_buf());
    }
    if let Some(path) = path_lookup() {
        return Ok(path);
    }
    if let Some(path) = managed.filter(|path| path.is_file()) {
        return Ok(path.to_path_buf());
    }
    if allow_install && let Some(path) = install() {
        return Ok(path);
    }
    Err(HermesError::Config(
        "ffmpeg is needed to read this audio and was not found; install ffmpeg or set HERMES_FFMPEG"
            .to_owned(),
    ))
}

/// Result of pre-loading a speech-to-text engine before dictation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SttWarmReport {
    /// Provider name this report describes.
    pub provider: String,
    /// Whether the engine was already ready (or was made ready).
    pub warmed: bool,
    /// One of `cached`, `loaded`, `noop`, or `error`.
    pub action: &'static str,
    /// Failure detail when `action` is `error`.
    pub error: Option<String>,
    /// Time spent preparing the engine.
    pub elapsed_ms: u64,
}

/// Build one warm-up report.
fn warm_report(
    provider: &str,
    warmed: bool,
    action: &'static str,
    error: Option<String>,
    elapsed_ms: u64,
) -> SttWarmReport {
    SttWarmReport {
        provider: provider.to_owned(),
        warmed,
        action,
        error,
        elapsed_ms,
    }
}

/// Elapsed milliseconds since `started`, saturating instead of truncating.
fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// The one deadline a speech check shares between reading the clip and each of
/// its windows.
#[derive(Debug, Clone, Copy)]
struct SpeechCheckBudget {
    deadline: Instant,
}

impl SpeechCheckBudget {
    /// A budget of `limit` starting at `now`.
    fn starting_at(now: Instant, limit: Duration) -> Option<Self> {
        now.checked_add(limit).map(|deadline| Self { deadline })
    }

    /// Time left at `now`, or `None` once the check is out of time.
    fn left_at(&self, now: Instant) -> Option<Duration> {
        self.deadline
            .checked_duration_since(now)
            .filter(|left| !left.is_zero())
    }
}

/// Failure of a speech check whose deadline has passed.
fn speech_check_timeout() -> HermesError {
    HermesError::Timeout("the speech check ran out of time".to_owned())
}

/// The windows the voice detector reads over a clip of 16 kHz mono PCM16, each
/// preceded by a short run of quiet.
fn speech_check_windows(pcm: &[u8]) -> impl Iterator<Item = Vec<u8>> {
    (0..pcm.len())
        .step_by(SPEECH_CHECK_STEP_BYTES)
        .map(|start| {
            let end = (start + SPEECH_CHECK_WINDOW_BYTES).min(pcm.len());
            let mut window = Vec::with_capacity(SPEECH_CHECK_LEAD_BYTES + end - start);
            window.resize(SPEECH_CHECK_LEAD_BYTES, 0);
            window.extend_from_slice(&pcm[start..end]);
            window
        })
}

/// Ask `detect` about each window of `pcm` with the time left, under one
/// deadline shared by the whole check: the windows of a long take get the
/// remainder instead of the full limit each. The answer is whether any window
/// held speech; running out of time is an error.
async fn speech_in_windows<D, Fut>(
    pcm: &[u8],
    budget: SpeechCheckBudget,
    now: &mut impl FnMut() -> Instant,
    mut detect: D,
) -> HermesResult<bool>
where
    D: FnMut(Vec<u8>, Duration) -> Fut,
    Fut: Future<Output = HermesResult<f64>>,
{
    for window in speech_check_windows(pcm) {
        let left = budget.left_at(now()).ok_or_else(speech_check_timeout)?;
        if detect(window, left).await? > 0.0 {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Seconds of speech the detector reported for one window.
///
/// Only a finite, non-negative number is an answer. Anything else, including a
/// missing field, is an error, so a malformed answer never reads as silence.
fn detected_speech_seconds(found: &Value) -> HermesResult<f64> {
    let reported = match found.get("speech") {
        Some(Value::Number(number)) => number.as_f64(),
        Some(Value::String(text)) => text.trim().parse::<f64>().ok(),
        _ => None,
    };
    reported
        .filter(|seconds| seconds.is_finite() && *seconds >= 0.0)
        .ok_or_else(|| {
            HermesError::Provider(
                "the TinyASR engine did not report how much speech it heard".to_owned(),
            )
        })
}

/// The little-endian PCM16 samples in `bytes`, or `None` when a half sample is
/// left over at the end.
fn pcm16_samples(bytes: &[u8]) -> Option<Vec<i16>> {
    let (pairs, rest) = bytes.as_chunks::<2>();
    rest.is_empty().then(|| {
        pairs
            .iter()
            .map(|&[low, high]| i16::from_le_bytes([low, high]))
            .collect()
    })
}

/// Pre-load the configured STT engine so the next transcription starts hot.
///
/// TinyASR keeps nothing resident, so this only proves its engine and model
/// files are present. A user command and whisper.cpp run per clip, so both are
/// `noop`. Cloud providers are remote. A `faster-whisper` model is warmed by the
/// runtime that owns its cache, which is not this crate.
#[must_use]
pub fn warm_stt_provider(
    settings: &SttSettings,
    host: &LocalSttHost,
    tinyasr: Option<&TinyAsrProvider>,
    nous_ready: bool,
) -> SttWarmReport {
    let started = Instant::now();
    if !settings.is_enabled() {
        return warm_report("none", false, "noop", None, elapsed_ms(started));
    }
    let provider = settings.action_provider(host, nous_ready);
    if provider == "local_command" {
        return warm_report("local_command", true, "noop", None, elapsed_ms(started));
    }
    if provider != "local" {
        return warm_report(&provider, false, "noop", None, elapsed_ms(started));
    }
    if settings.uses_tinyasr() {
        return match tinyasr {
            Some(tinyasr) => tinyasr.warm(),
            None => warm_report(
                "local",
                false,
                "error",
                Some("the TinyASR engine is not installed; run `hermes tools`".to_owned()),
                elapsed_ms(started),
            ),
        };
    }
    if host.whisper_cpp && !host.faster_whisper {
        return warm_report("local", false, "noop", None, elapsed_ms(started));
    }
    if !host.faster_whisper {
        return warm_report(
            "local",
            false,
            "error",
            Some(local_stt_unavailable_message(None)),
            elapsed_ms(started),
        );
    }
    warm_report("local", false, "noop", None, elapsed_ms(started))
}

/// TinyASR, the default on-device speech-to-text engine.
///
/// The engine is one small static program run once per clip: a crash in native
/// code cannot take the gateway down, and no model stays in memory between
/// clips. A clip is first passed to a small language detector so only the pack
/// that language needs is loaded.
#[derive(Debug, Clone)]
pub struct TinyAsrProvider {
    engine: PathBuf,
    models_dir: PathBuf,
    settings: SttSettings,
    interface_language: Option<String>,
    system_language: Option<String>,
    learned_languages_path: Option<PathBuf>,
    ffmpeg: Option<PathBuf>,
    managed_ffmpeg: Option<PathBuf>,
    downloads: bool,
}

impl TinyAsrProvider {
    /// Construct a provider over explicit engine and model paths.
    #[must_use]
    pub fn new(engine: impl Into<PathBuf>, models_dir: impl Into<PathBuf>) -> Self {
        Self {
            engine: engine.into(),
            models_dir: models_dir.into(),
            settings: SttSettings {
                local_model: Some(TINYASR_MODEL.to_owned()),
                ..SttSettings::default()
            },
            interface_language: None,
            system_language: None,
            learned_languages_path: None,
            ffmpeg: None,
            managed_ffmpeg: None,
            downloads: true,
        }
    }

    /// Resolve the installed engine and the model directory for one home.
    pub fn from_home(home: &HermesHome) -> HermesResult<Self> {
        Self::for_engine(home, find_tinyasr_engine())
    }

    /// The engine installed for `home`, when it can answer without fetching
    /// anything.
    ///
    /// Only files already on disk count: the engine is located, never
    /// installed, and its voice-activity and language-detector models have to
    /// be present. The answer refuses to download a missing model, so a second
    /// opinion costs no network traffic. A missing engine, or a missing model,
    /// answers `None`.
    #[must_use]
    pub fn installed_for(home: &HermesHome) -> Option<Self> {
        Self::installed_at(home, find_tinyasr_engine())
    }

    /// [`Self::installed_for`] over an explicitly located engine.
    fn installed_at(home: &HermesHome, engine: Option<PathBuf>) -> Option<Self> {
        let provider = Self::for_engine(home, engine).ok()?.with_downloads(false);
        provider.available().then_some(provider)
    }

    /// [`Self::from_home`] over an explicitly located engine.
    fn for_engine(home: &HermesHome, engine: Option<PathBuf>) -> HermesResult<Self> {
        let engine = engine.ok_or_else(|| {
            HermesError::Config(
                "TinyASR is not installed on this machine; run `hermes tools` to set up local transcription"
                    .to_owned(),
            )
        })?;
        let mut provider = Self::new(engine, tinyasr_models_dir(home.root()));
        provider.learned_languages_path = Some(home.cache_dir().join("speech-languages.json"));
        provider.settings.env_language = std::env::var(LOCAL_STT_LANGUAGE_ENV)
            .ok()
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty());
        provider.system_language = ["LC_ALL", "LC_MESSAGES", "LANG"]
            .iter()
            .find_map(|key| std::env::var(key).ok())
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty());
        Ok(provider)
    }

    /// Set the configured language used when a request carries none.
    #[must_use]
    pub fn with_language(mut self, language: &str) -> Self {
        let language = language.trim();
        self.settings.local_language = (!language.is_empty()).then(|| language.to_owned());
        self
    }

    /// Set the full local speech-to-text settings this provider reads.
    #[must_use]
    pub fn with_settings(mut self, settings: SttSettings) -> Self {
        self.settings = settings;
        self
    }

    /// Set the interface language used to pick the user's home language.
    #[must_use]
    pub fn with_home_language(mut self, language: &str) -> Self {
        let language = language.trim();
        self.interface_language = (!language.is_empty()).then(|| language.to_owned());
        self
    }

    /// Set the system locale used when the interface language is English.
    #[must_use]
    pub fn with_system_language(mut self, language: &str) -> Self {
        let language = language.trim();
        self.system_language = (!language.is_empty()).then(|| language.to_owned());
        self
    }

    /// Set where the short list of recently spoken languages is remembered.
    #[must_use]
    pub fn with_learned_languages_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.learned_languages_path = Some(path.into());
        self
    }

    /// Set an explicit ffmpeg executable.
    #[must_use]
    pub fn with_ffmpeg(mut self, ffmpeg: impl Into<PathBuf>) -> Self {
        self.ffmpeg = Some(ffmpeg.into());
        self
    }

    /// Set the package-managed ffmpeg copy this provider may fall back to.
    ///
    /// A managed copy is read only when it already exists: a preview or
    /// fallback whose downloads are disabled never installs one.
    #[must_use]
    pub fn with_managed_ffmpeg(mut self, ffmpeg: impl Into<PathBuf>) -> Self {
        self.managed_ffmpeg = Some(ffmpeg.into());
        self
    }

    /// Whether this provider may fetch missing model files.
    #[must_use]
    pub const fn with_downloads(mut self, downloads: bool) -> Self {
        self.downloads = downloads;
        self
    }

    /// Whether this provider may fetch missing model files.
    #[must_use]
    pub const fn downloads_enabled(&self) -> bool {
        self.downloads
    }

    /// Engine executable this provider runs.
    #[must_use]
    pub fn engine(&self) -> &Path {
        &self.engine
    }

    /// Model directory this provider reads.
    #[must_use]
    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    /// Whether every named model file is already on disk.
    #[must_use]
    pub fn models_present(&self, names: &[&str]) -> bool {
        names
            .iter()
            .all(|name| self.models_dir.join(*name).is_file())
    }

    /// Whether the engine, voice-activity model, and language detector are on disk.
    #[must_use]
    pub fn available(&self) -> bool {
        self.engine.is_file() && self.models_present(&[TINYASR_LID_FILE, TINYASR_VAD_FILE])
    }

    /// Check the files the next clip is likely to need.
    #[must_use]
    pub fn warm(&self) -> SttWarmReport {
        let started = Instant::now();
        let mut missing: Vec<String> = Vec::new();
        if !self.engine.is_file() {
            missing.push(TINYASR_ENGINE_BINARY.to_owned());
        }
        for name in [TINYASR_LID_FILE, TINYASR_VAD_FILE] {
            if !self.models_dir.join(name).is_file() {
                missing.push(name.to_owned());
            }
        }
        let named = Self::named_languages(self.settings.pinned_language().as_deref());
        let languages = if named.is_empty() {
            vec![self.home_language()]
        } else {
            named
        };
        let mut packs: Vec<String> = Vec::new();
        for language in languages {
            if let Some(pack) = tinyasr_pack_file(language)
                && !packs.contains(&pack)
            {
                packs.push(pack);
            }
        }
        for pack in packs {
            if !self.models_dir.join(pack.as_str()).is_file() {
                missing.push(pack);
            }
        }
        if missing.is_empty() {
            return warm_report("local", true, "cached", None, elapsed_ms(started));
        }
        warm_report(
            "local",
            false,
            "error",
            Some(format!(
                "TinyASR is missing {}; run `hermes tools` to install local speech models.",
                missing.join(", ")
            )),
            elapsed_ms(started),
        )
    }

    /// TinyASR's codes for the languages in `hint`, none when it should
    /// detect any. A language TinyASR cannot write is left out, so a mixed
    /// hint still runs the packs it can.
    fn named_languages(hint: Option<&str>) -> Vec<&'static str> {
        let mut named = Vec::new();
        for part in language_codes(hint.unwrap_or_default()) {
            if let Some(code) = language_code(&part) {
                let code = normalize_arabic(code);
                if !named.contains(&code) {
                    named.push(code);
                }
            }
        }
        named
    }

    /// Transcribe a live-preview partial without downloading a model.
    ///
    /// The clone keeps every other setting, so the preview runs with exactly the
    /// engine and files already admitted for this profile.
    pub async fn transcribe_preview(&self, request: &SttRequest) -> HermesResult<SttResponse> {
        let mut provider = self.clone();
        provider.downloads = false;
        provider.transcribe(request).await
    }

    /// Error for a clip whose model files are absent.
    fn missing_models_error(&self) -> HermesError {
        if self.downloads && tinyasr_downloads_allowed() {
            HermesError::Config(
                "TinyASR is not set up on this machine yet; run `hermes tools` to install local speech models."
                    .to_owned(),
            )
        } else {
            HermesError::Config(
                "Local transcription skipped: TinyASR model files are not downloaded.".to_owned(),
            )
        }
    }

    /// Decode one audio file to 16 kHz mono PCM16 and report its length in seconds.
    async fn decode(&self, file_path: &Path) -> HermesResult<(Vec<u8>, f64)> {
        self.decode_within(file_path, Duration::from_mins(15)).await
    }

    /// [`Self::decode`] under a deadline for the decode step, for a caller
    /// whose whole budget is bounded.
    async fn decode_within(
        &self,
        file_path: &Path,
        timeout: Duration,
    ) -> HermesResult<(Vec<u8>, f64)> {
        let bytes = std::fs::read(file_path)?;
        if let Ok(header) = parse_wav_header(&bytes)
            && header.sample_rate == TINYASR_SAMPLE_RATE
            && header.channels == 1
        {
            let start = usize::try_from(header.data_offset).map_err(|_| {
                HermesError::Validation("WAV data offset exceeds this platform".to_owned())
            })?;
            let length = usize::try_from(header.data_len).map_err(|_| {
                HermesError::Validation("WAV data length exceeds this platform".to_owned())
            })?;
            let end = start
                .checked_add(length)
                .ok_or_else(|| HermesError::Validation("WAV data range overflowed".to_owned()))?;
            let pcm = bytes.get(start..end).ok_or_else(|| {
                HermesError::Validation("WAV data chunk extends past the payload".to_owned())
            })?;
            return Ok((pcm.to_vec(), pcm_seconds(pcm.len())));
        }
        let ffmpeg = self.ffmpeg_path()?;
        let output = TempMediaFile::reserve("tinyasr-pcm", "pcm")?;
        let program = ffmpeg.to_string_lossy().into_owned();
        let target = output.path().to_string_lossy().into_owned();
        let args = vec![
            "-nostdin".to_owned(),
            "-v".to_owned(),
            "error".to_owned(),
            "-y".to_owned(),
            "-i".to_owned(),
            file_path.to_string_lossy().into_owned(),
            "-vn".to_owned(),
            "-ac".to_owned(),
            "1".to_owned(),
            "-ar".to_owned(),
            TINYASR_SAMPLE_RATE.to_string(),
            "-f".to_owned(),
            "s16le".to_owned(),
            target,
        ];
        run_command(CommandPlan {
            program: &program,
            args: &args,
            stdin: None,
            timeout,
            max_stdout: 8 * 1024,
            max_stderr: MAX_COMMAND_STDERR,
            label: "TinyASR ffmpeg",
        })
        .await?;
        let pcm = std::fs::read(output.path())?;
        if !pcm.len().is_multiple_of(2) {
            return Err(HermesError::Provider(
                "ffmpeg produced an odd number of PCM bytes".to_owned(),
            ));
        }
        let seconds = pcm_seconds(pcm.len());
        Ok((pcm, seconds))
    }

    /// ffmpeg from the explicit path, `HERMES_FFMPEG`, `PATH`, or a managed
    /// copy that already exists, erroring with install guidance when none is
    /// available.
    ///
    /// A pinned path, configured or from the environment, that names no
    /// regular file fails closed before `PATH` or a managed copy is tried.
    ///
    /// The managed copy is installed only when this provider may download:
    /// [`TinyAsrProvider::transcribe_preview`] clears that flag, so a preview
    /// never starts an install.
    fn ffmpeg_path(&self) -> HermesResult<PathBuf> {
        let pinned = pinned_ffmpeg(self.ffmpeg.as_deref(), std::env::var_os(FFMPEG_ENV));
        resolve_ffmpeg_executable(
            pinned.as_deref(),
            self.managed_ffmpeg.as_deref(),
            || find_on_path("ffmpeg"),
            || None,
            self.downloads && tinyasr_downloads_allowed(),
        )
    }

    /// Run the engine once with PCM on standard input and parse its JSON answer.
    async fn run_engine(&self, pcm: &[u8], seconds: f64, args: &[String]) -> HermesResult<Value> {
        let timeout = Duration::from_secs_f64(120.0 + 5.0 * seconds.clamp(0.0, 7_200.0));
        self.run_engine_within(pcm, args, timeout).await
    }

    /// [`Self::run_engine`] with an explicit deadline instead of one that
    /// grows with the length of the clip.
    async fn run_engine_within(
        &self,
        pcm: &[u8],
        args: &[String],
        timeout: Duration,
    ) -> HermesResult<Value> {
        let program = self.engine.to_string_lossy().into_owned();
        let mut cmd_args = args.to_vec();
        cmd_args.push("--threads".to_owned());
        cmd_args.push(engine_threads().to_string());
        let output = run_command(CommandPlan {
            program: &program,
            args: &cmd_args,
            stdin: Some(pcm),
            timeout,
            max_stdout: MAX_TRANSCRIPT_BYTES.saturating_mul(2),
            max_stderr: MAX_COMMAND_STDERR,
            label: "TinyASR",
        })
        .await
        .map_err(|error| match error {
            HermesError::Timeout(_) => {
                HermesError::Timeout("Local transcription timed out.".to_owned())
            }
            other => HermesError::Provider(format!("Local transcription failed: {other}")),
        })?;
        serde_json::from_slice::<Value>(&output.stdout).map_err(|error| {
            HermesError::Provider(format!("the TinyASR engine returned invalid JSON: {error}"))
        })
    }

    /// Transcribe one language's PCM with its model pack.
    async fn write(
        &self,
        pcm: &[u8],
        seconds: f64,
        language: &str,
        prompt: Option<&str>,
    ) -> HermesResult<String> {
        let pack = tinyasr_pack_file(language).ok_or_else(|| {
            HermesError::Provider(format!("TinyASR has no model pack for '{language}'"))
        })?;
        let pack_path = self.models_dir.join(pack.as_str());
        if !pack_path.is_file() {
            return Err(self.missing_models_error());
        }
        let mut args = vec![
            "transcribe".to_owned(),
            "--model".to_owned(),
            pack_path.to_string_lossy().into_owned(),
            "--vad".to_owned(),
            self.models_dir
                .join(TINYASR_VAD_FILE)
                .to_string_lossy()
                .into_owned(),
            "--language".to_owned(),
            language.to_owned(),
        ];
        if let Some(prompt) = prompt.filter(|prompt| !prompt.trim().is_empty()) {
            args.push("--context".to_owned());
            args.push(prompt.to_owned());
        }
        let value = self.run_engine(pcm, seconds, &args).await?;
        Ok(value
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_owned())
    }

    /// Detect a clip's language among `candidates`.
    async fn detect(&self, pcm: &[u8], seconds: f64, candidates: &[&str]) -> HermesResult<Value> {
        let args = self.detector_args(&candidates.join(","));
        self.run_engine(pcm, seconds.min(30.0), &args).await
    }

    /// Arguments that run the voice detector over standard input, judging the
    /// language among `candidates`.
    fn detector_args(&self, candidates: &str) -> Vec<String> {
        vec![
            "detect".to_owned(),
            "--lid".to_owned(),
            self.models_dir
                .join(TINYASR_LID_FILE)
                .to_string_lossy()
                .into_owned(),
            "--vad".to_owned(),
            self.models_dir
                .join(TINYASR_VAD_FILE)
                .to_string_lossy()
                .into_owned(),
            "--candidates".to_owned(),
            candidates.to_owned(),
        ]
    }

    /// Run the voice detector over one window to hear whether it holds speech.
    async fn detect_speech(&self, window: &[u8], timeout: Duration) -> HermesResult<Value> {
        let args = self.detector_args("en");
        self.run_engine_within(window, &args, timeout).await
    }

    /// Did anybody speak in this clip?
    ///
    /// Asked before a take that silence ended on an open microphone becomes a
    /// user turn: Whisper and the cloud engines write a plausible sentence for
    /// room noise, while the voice detector that ships with this engine answers
    /// from the audio instead of guessing from the words, whichever engine
    /// transcribes. Only [`SpeechPresence::Silence`] is a clear answer. When the
    /// detector is not on this machine, cannot read the clip, or takes too
    /// long, the answer is [`SpeechPresence::Unknown`] and the clip goes on as
    /// if nothing had been asked. A television is speech: this does not stop it.
    ///
    /// Nothing is downloaded: the engine, its voice-activity model, and its
    /// language detector are used only when they are already on disk.
    pub async fn speech_in(&self, audio: &[u8], format: AudioFormat) -> SpeechPresence {
        self.speech_in_within(audio, format, SPEECH_CHECK_TIME_LIMIT)
            .await
    }

    /// [`Self::speech_in`] under a different time limit.
    async fn speech_in_within(
        &self,
        audio: &[u8],
        format: AudioFormat,
        limit: Duration,
    ) -> SpeechPresence {
        match self.check_speech(audio, format, limit).await {
            Ok(true) => SpeechPresence::Speech,
            Ok(false) => SpeechPresence::Silence,
            Err(error) => {
                tracing::debug!(%error, "speech check skipped");
                SpeechPresence::Unknown
            }
        }
    }

    /// The detector's answer for one clip, or the reason it could not give one.
    async fn check_speech(
        &self,
        audio: &[u8],
        format: AudioFormat,
        limit: Duration,
    ) -> HermesResult<bool> {
        if !self.available() {
            return Err(HermesError::Config(
                "the voice detector is not installed; run `hermes tools` to set up local transcription"
                    .to_owned(),
            ));
        }
        let now = Instant::now();
        let budget = SpeechCheckBudget::starting_at(now, limit).ok_or_else(speech_check_timeout)?;
        let left = budget.left_at(now).ok_or_else(speech_check_timeout)?;
        ensure_audio_size(audio.len())?;
        let input = TempMediaFile::create("speech-check", format.extension(), audio)?;
        // The check reads only what is already on disk, so it runs with the
        // same downloads-off setting a live preview has.
        let mut reader = self.clone();
        reader.downloads = false;
        let (pcm, seconds) = reader.decode_within(input.path(), left).await?;
        if !(0.0 < seconds && seconds <= SPEECH_CHECK_LONGEST_SECONDS) {
            return Err(HermesError::Validation(format!(
                "a clip of {seconds} seconds is not checked for speech"
            )));
        }
        let mut now = Instant::now;
        speech_in_windows(&pcm, budget, &mut now, |window, left| async move {
            let found = self.detect_speech(&window, left).await?;
            detected_speech_seconds(&found)
        })
        .await
    }

    /// [`Self::speech_in`] for s16le mono samples from a live stream.
    ///
    /// A sample rate [`build_wav_pcm16`] cannot frame, or a half sample left
    /// over at the end, leaves the answer [`SpeechPresence::Unknown`].
    pub async fn speech_in_pcm(&self, pcm: &[u8], sample_rate: u32) -> SpeechPresence {
        let wav =
            pcm16_samples(pcm).and_then(|samples| build_wav_pcm16(&samples, sample_rate, 1).ok());
        let Some(wav) = wav else {
            return SpeechPresence::Unknown;
        };
        self.speech_in(&wav, AudioFormat::Wav).await
    }

    /// Choose the language a clip is in and whether it was clear enough to
    /// remember. Only `named` languages are candidates when the user set
    /// some; otherwise the detector may answer any language it covers.
    async fn choose_language(
        &self,
        pcm: &[u8],
        seconds: f64,
        named: &[&'static str],
    ) -> HermesResult<(&'static str, bool)> {
        let candidates = if named.is_empty() {
            self.detectable_languages()
        } else {
            named.to_vec()
        };
        let mut found = self.detect(pcm, seconds, &candidates).await?;
        let mut speech = found.get("speech").and_then(Value::as_f64).unwrap_or(0.0);
        if speech < TINYASR_SHORT_SPEECH_SECONDS && named.is_empty() {
            let known = self.known_languages();
            if known.len() > 1 {
                found = self.detect(pcm, seconds, &known).await?;
                speech = found.get("speech").and_then(Value::as_f64).unwrap_or(0.0);
            } else if let Some(only) = known.first().copied() {
                let detected = found
                    .get("language")
                    .and_then(Value::as_str)
                    .and_then(language_code);
                let probability = found.get("p").and_then(Value::as_f64).unwrap_or(0.0);
                if detected.is_none() || probability < TINYASR_SHORT_PROBABILITY {
                    return Ok((only, false));
                }
            }
        }
        let probability = found.get("p").and_then(Value::as_f64).unwrap_or(0.0);
        let Some(language) = found
            .get("language")
            .and_then(Value::as_str)
            .and_then(language_code)
        else {
            return Ok((self.fallback_language(named), false));
        };
        let clear = named.is_empty()
            && speech >= TINYASR_LEARN_SPEECH_SECONDS
            && probability >= TINYASR_LEARN_PROBABILITY;
        Ok((language, clear))
    }

    /// The language to use when the detector chose none: the user's own when
    /// it is among the named ones, else the first named language.
    fn fallback_language(&self, named: &[&'static str]) -> &'static str {
        let home = self.home_language();
        if named.is_empty() || named.contains(&home) {
            home
        } else {
            named.first().copied().unwrap_or(home)
        }
    }

    /// Languages a short clip is judged among: English, home, and recently spoken.
    fn known_languages(&self) -> Vec<&'static str> {
        let mut known = vec!["en", self.home_language()];
        known.extend(self.learned_languages());
        let mut unique = Vec::with_capacity(known.len());
        for code in known {
            if !unique.contains(&code) {
                unique.push(code);
            }
        }
        unique
    }

    /// Every language a detector may answer with, minus spelling variants.
    fn detectable_languages(&self) -> Vec<&'static str> {
        let home = self.home_language();
        TINYASR_PACKS
            .iter()
            .flat_map(|(_, languages)| languages.iter().copied())
            .filter(|code| !TINYASR_VARIANTS.contains(code) && !code.starts_with("ar-"))
            .map(|code| {
                if home == "zh-Hant" && code == "zh-Hans" {
                    home
                } else {
                    code
                }
            })
            .collect()
    }

    /// The user's own language: interface, else system, else English.
    fn home_language(&self) -> &'static str {
        if let Some(interface) = self.interface_language.as_deref().and_then(language_code)
            && interface != "en"
        {
            return normalize_arabic(interface);
        }
        let system = language_code(self.system_language.as_deref().unwrap_or_default())
            .unwrap_or(DEFAULT_LOCAL_STT_LANGUAGE);
        normalize_arabic(system)
    }

    /// Recently remembered languages, most recent last.
    fn learned_languages(&self) -> Vec<&'static str> {
        let Some(path) = self.learned_languages_path.as_deref() else {
            return Vec::new();
        };
        let Ok(contents) = std::fs::read_to_string(path) else {
            return Vec::new();
        };
        let contents = contents.trim_start_matches('\u{feff}');
        let Ok(names) = serde_json::from_str::<Vec<String>>(contents) else {
            return Vec::new();
        };
        names
            .iter()
            .filter_map(|name| language_code(name.as_str()))
            .collect()
    }

    /// Remember the language spoken last; the oldest one falls off the short list.
    fn learn(&self, language: &str) {
        let Some(path) = self.learned_languages_path.as_deref() else {
            return;
        };
        let mut known: Vec<String> = self
            .learned_languages()
            .into_iter()
            .map(str::to_owned)
            .collect();
        if known.last().is_some_and(|last| last.as_str() == language) {
            return;
        }
        known.retain(|existing| existing.as_str() != language);
        known.push(language.to_owned());
        let keep_from = known.len().saturating_sub(MAX_LEARNED_LANGUAGES);
        known.drain(..keep_from);
        if let Some(parent) = path.parent()
            && let Err(error) = std::fs::create_dir_all(parent)
        {
            tracing::debug!(%error, path = %path.display(), "could not record the spoken language");
            return;
        }
        let Ok(encoded) = serde_json::to_string(&known) else {
            return;
        };
        if let Err(error) = std::fs::write(path, encoded) {
            tracing::debug!(%error, path = %path.display(), "could not record the spoken language");
        }
    }
}

/// Collapse a language region to the dialect-neutral Arabic pack.
fn normalize_arabic(language: &'static str) -> &'static str {
    if language.starts_with("ar-") {
        "ar"
    } else {
        language
    }
}

/// PCM16 length in seconds.
#[allow(clippy::cast_precision_loss)]
fn pcm_seconds(bytes: usize) -> f64 {
    bytes as f64 / TINYASR_PCM_BYTES_PER_SECOND as f64
}

/// Gated loudness of the spoken parts of a mono PCM16 clip, in dBFS.
///
/// Pauses and frames below `CLOUD_LOUDNESS_FLOOR_DBFS` are left out of the
/// energy average. One loud bump sets that average alone, so the answer is the
/// lower of it and the level three quarters of the sounding frames stay under:
/// a door slam cannot make a quiet voice measure loud and lose its words to a
/// silence trim. `None` when no frame holds sound.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn recording_loudness(samples: &[i16], sample_rate: u32) -> Option<f64> {
    if samples.is_empty() || sample_rate == 0 {
        return None;
    }
    let window = usize::try_from(sample_rate / 100).map_or(1, |window| window.max(1));
    let mut levels = Vec::new();
    let mut energy = 0.0_f64;
    let mut counted = 0_usize;
    for frame in samples.chunks(window) {
        let sum_squares: f64 = frame
            .iter()
            .map(|sample| {
                let value = f64::from(*sample);
                value * value
            })
            .sum();
        let rms = (sum_squares / frame.len() as f64).sqrt();
        let level = 20.0 * (rms / PCM16_FULL_SCALE).log10();
        if level.is_finite() && level > CLOUD_LOUDNESS_FLOOR_DBFS {
            levels.push(level);
            energy += rms * rms;
            counted += 1;
        }
    }
    if levels.is_empty() || counted == 0 {
        return None;
    }
    levels.sort_by(f64::total_cmp);
    let percentile = levels
        .get(levels.len() * 3 / 4)
        .copied()
        .filter(|level| level.is_finite())?;
    let mean_square = energy / counted as f64;
    let integrated = 10.0 * (mean_square / (PCM16_FULL_SCALE * PCM16_FULL_SCALE)).log10();
    integrated.is_finite().then(|| integrated.min(percentile))
}

/// The silence threshold a cloud trim should use for one clip.
///
/// A normal recording keeps `base_threshold_db`. A quieter one drops the
/// threshold by as much as it is quieter than
/// [`CLOUD_TRIM_NORMAL_LOUDNESS_DBFS`], so its words no longer sit under the
/// threshold and survive the trim. An unknown loudness keeps the base.
#[must_use]
pub fn cloud_trim_threshold_db(base_threshold_db: f64, loudness_dbfs: Option<f64>) -> f64 {
    let adjustment = loudness_dbfs
        .filter(|level| level.is_finite())
        .map_or(0.0, |level| {
            (level - CLOUD_TRIM_NORMAL_LOUDNESS_DBFS).min(0.0)
        });
    base_threshold_db + adjustment
}

/// Collapse leading, trailing, and interior silence in mono PCM16 audio.
///
/// Leading and trailing silence is removed and every interior pause longer
/// than `keep_ms` is shortened to it, keeping the words on both sides whole.
/// `None` when nobody spoke, when the copy saves under ten percent, or when it
/// would be shorter than `CLOUD_TRIM_MIN_RESULT_SECONDS`: a clip of kept
/// pauses alone must never upload as speech.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn trim_silence_for_cloud_stt(
    samples: &[i16],
    sample_rate: u32,
    threshold_db: f64,
    keep_ms: u32,
) -> Option<Vec<i16>> {
    if samples.is_empty() || sample_rate == 0 || !threshold_db.is_finite() {
        return None;
    }
    let rate = usize::try_from(sample_rate).ok()?;
    let window = (rate / 100).max(1);
    let keep = usize::try_from(keep_ms).ok()?.saturating_mul(rate) / 1000;
    let amplitude = PCM16_FULL_SCALE * 10_f64.powf(threshold_db / 20.0);
    let frames: Vec<bool> = samples
        .chunks(window)
        .map(|frame| {
            frame
                .iter()
                .any(|sample| f64::from(sample.unsigned_abs()) > amplitude)
        })
        .collect();

    let mut trimmed = Vec::with_capacity(samples.len());
    let mut previous_end = None;
    let mut frame = 0_usize;
    while frame < frames.len() {
        if !frames[frame] {
            frame += 1;
            continue;
        }
        let start_frame = frame;
        while frame < frames.len() && frames[frame] {
            frame += 1;
        }
        let start = start_frame.saturating_mul(window).min(samples.len());
        let end = frame.saturating_mul(window).min(samples.len());
        if let Some(previous_end) = previous_end {
            let gap = start.saturating_sub(previous_end);
            let retained = keep.min(gap);
            trimmed.extend_from_slice(&samples[start - retained..start]);
        }
        trimmed.extend_from_slice(&samples[start..end]);
        previous_end = Some(end);
    }

    let result_seconds = trimmed.len() as f64 / rate as f64;
    if result_seconds < CLOUD_TRIM_MIN_RESULT_SECONDS {
        return None;
    }
    let saving = 1.0 - trimmed.len() as f64 / samples.len() as f64;
    (saving >= CLOUD_TRIM_MIN_SAVING).then_some(trimmed)
}

/// Threads the engine may use for one clip.
fn engine_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(4)
}

/// Silence-guard one finished transcript before it is returned.
///
/// `model` is the request's model: a Whisper-family transcript that is empty or
/// a known hallucination on silence becomes an empty transcript, while TinyASR
/// writes nothing for a clip without speech, so its "Okay." and "Thank you."
/// were said and are never filtered.
fn guard_transcription_silence(mut response: SttResponse, model: Option<&str>) -> SttResponse {
    if is_whisper_hallucination(&response.text, model) {
        response.text = String::new();
    }
    response
}

/// Give an empty cloud transcript one local TinyASR second opinion.
///
/// A configured remote engine can miss a quiet or unusual voice note while
/// TinyASR, which is already installed, still hears words. Only TinyASR is
/// tried, only after a non-TinyASR response with no text, and only through
/// [`TinyAsrProvider::transcribe_preview`], which never downloads a model or
/// contacts a cloud service. Any unavailable engine or failed attempt leaves
/// the original empty answer in place.
pub async fn tinyasr_second_opinion(
    request: &SttRequest,
    first: &SttResponse,
    tinyasr: Option<&TinyAsrProvider>,
) -> Option<SttResponse> {
    if !first.text.trim().is_empty() || first.provider.eq_ignore_ascii_case(TINYASR_MODEL) {
        return None;
    }
    let tinyasr = tinyasr.filter(|provider| provider.available())?;
    let mut request = request.clone();
    request.model = Some(TINYASR_MODEL.to_owned());
    let response = match tinyasr.transcribe_preview(&request).await {
        Ok(response) => response,
        Err(error) => {
            tracing::debug!(%error, "TinyASR second opinion skipped");
            return None;
        }
    };
    if response.text.trim().is_empty() {
        None
    } else {
        Some(response)
    }
}

#[async_trait]
impl SttProvider for TinyAsrProvider {
    fn name(&self) -> &str {
        "tinyasr"
    }

    async fn transcribe(&self, request: &SttRequest) -> HermesResult<SttResponse> {
        request.validate()?;
        if let Some(model) = request.model.as_deref() {
            let model = model.trim();
            if !model.is_empty() && model != TINYASR_MODEL {
                return Err(HermesError::Validation(format!(
                    "TinyASR cannot run the local model '{model}'; it transcribes with the TinyASR engine"
                )));
            }
        }
        if !self.engine.is_file() {
            return Err(HermesError::Config(
                "TinyASR is not installed on this machine; run `hermes tools` to set up local transcription"
                    .to_owned(),
            ));
        }
        if !self.models_present(&[TINYASR_LID_FILE, TINYASR_VAD_FILE]) {
            return Err(self.missing_models_error());
        }
        let input =
            TempMediaFile::create("tinyasr-input", request.format.extension(), &request.audio)?;
        let (pcm, seconds) = self.decode(input.path()).await?;
        let configured = request
            .language
            .as_deref()
            .map(str::trim)
            .filter(|language| !language.is_empty() && !language.eq_ignore_ascii_case("auto"));
        let hint = configured
            .map(str::to_owned)
            .or_else(|| self.settings.pinned_language());
        let named = Self::named_languages(hint.as_deref());
        let fixed = if named.len() == 1 {
            named.first().copied()
        } else {
            None
        };
        let had_fixed = fixed.is_some();
        let (mut language, clear) = match fixed {
            Some(code) => (code, false),
            None => self.choose_language(&pcm, seconds, &named).await?,
        };
        let prompt = request
            .prompt
            .as_deref()
            .map(str::trim)
            .filter(|prompt| !prompt.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                self.settings
                    .initial_prompt
                    .as_deref()
                    .map(str::trim)
                    .filter(|prompt| !prompt.is_empty())
                    .map(str::to_owned)
            });
        let mut text = self
            .write(&pcm, seconds, language, prompt.as_deref())
            .await?;
        let fallback = self.fallback_language(&named);
        if text.is_empty() && !had_fixed && language != fallback {
            language = fallback;
            text = self
                .write(&pcm, seconds, language, prompt.as_deref())
                .await?;
        }
        if !text.is_empty() && clear {
            self.learn(language);
        }
        tracing::info!(
            path = %input.path().display(),
            language,
            seconds,
            "transcribed with TinyASR"
        );
        Ok(guard_transcription_silence(
            SttResponse {
                text,
                language: Some(language.to_owned()),
                duration_secs: Some(seconds),
                provider: self.name().to_owned(),
            },
            Some(TINYASR_MODEL),
        ))
    }
}

/// One speech-to-text transcription request.
#[derive(Debug, Clone, PartialEq)]
pub struct SttRequest {
    /// Encoded audio bytes, bounded by [`MAX_AUDIO_BYTES`].
    pub audio: Vec<u8>,
    /// Container or raw format of `audio`.
    pub format: AudioFormat,
    /// Optional provider-specific model identifier.
    pub model: Option<String>,
    /// Optional BCP-47/ISO language hint.
    pub language: Option<String>,
    /// Optional decoder prompt or vocabulary hint.
    pub prompt: Option<String>,
    /// Optional safe upload filename; defaults to `audio.<extension>`.
    pub filename: Option<String>,
}

impl SttRequest {
    /// Build a request with provider defaults.
    #[must_use]
    pub fn new(audio: Vec<u8>, format: AudioFormat) -> Self {
        Self {
            audio,
            format,
            model: None,
            language: None,
            prompt: None,
            filename: None,
        }
    }

    /// Validate audio bounds, metadata fields, and filename safety.
    pub fn validate(&self) -> HermesResult<()> {
        ensure_audio_size(self.audio.len())?;
        validate_label("STT model", self.model.as_deref())?;
        if let Some(language) = self.language.as_deref() {
            validate_language_hint(language)?;
        }
        if let Some(prompt) = self.prompt.as_deref() {
            if prompt.contains('\0') {
                return Err(HermesError::Validation(
                    "STT prompt must not contain NUL bytes".to_owned(),
                ));
            }
            if prompt.chars().count() > 2_000 {
                return Err(HermesError::Validation(
                    "STT prompt must be at most 2000 characters".to_owned(),
                ));
            }
        }
        if let Some(filename) = self.filename.as_deref() {
            validate_filename(filename)?;
        }
        Ok(())
    }

    /// Safe upload filename, falling back to the format's conventional extension.
    #[must_use]
    pub fn upload_filename(&self) -> String {
        self.filename
            .clone()
            .unwrap_or_else(|| format!("audio.{}", self.format.extension()))
    }
}

impl Default for SttRequest {
    fn default() -> Self {
        Self::new(Vec::new(), AudioFormat::Wav)
    }
}

/// Reject a language hint that names no usable code or too many codes.
///
/// Each comma-separated item is one language, so `"en, ko"` is accepted while
/// a bare separator, an oversized code, or a control character is refused.
fn validate_language_hint(language: &str) -> HermesResult<()> {
    let codes = language_codes(language);
    if codes.is_empty() || codes.len() > MAX_STT_LANGUAGES {
        return Err(HermesError::Validation(format!(
            "STT language must name 1-{MAX_STT_LANGUAGES} comma-separated codes"
        )));
    }
    if codes.iter().any(|code| {
        code.len() > 32
            || !code.chars().all(|character| {
                character.is_ascii_alphanumeric() || matches!(character, '-' | '_')
            })
    }) {
        return Err(HermesError::Validation(
            "STT language must be 1-32 alphanumeric, '-' or '_' characters per code".to_owned(),
        ));
    }
    Ok(())
}

/// Reject empty or control-bearing optional provider labels.
fn validate_label(label: &str, value: Option<&str>) -> HermesResult<()> {
    if let Some(value) = value {
        if value.trim().is_empty() {
            return Err(HermesError::Validation(format!(
                "{label} must not be empty"
            )));
        }
        if value.chars().any(char::is_control) {
            return Err(HermesError::Validation(format!(
                "{label} must not contain control characters"
            )));
        }
        if value.chars().count() > 256 {
            return Err(HermesError::Validation(format!(
                "{label} must be at most 256 characters"
            )));
        }
    }
    Ok(())
}

/// Reject path separators, quotes, control characters, and traversal prefixes.
fn validate_filename(filename: &str) -> HermesResult<()> {
    let valid = !filename.is_empty()
        && filename.len() <= 128
        && !filename.starts_with('.')
        && !filename.contains(['/', '\\', '"', '\0'])
        && !filename.chars().any(char::is_control)
        && filename.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '.' | '-' | '_')
        });
    if valid {
        Ok(())
    } else {
        Err(HermesError::Validation(
            "STT filename must be 1-128 safe ASCII filename characters".to_owned(),
        ))
    }
}

/// Transcript returned by an STT provider.
#[derive(Debug, Clone, PartialEq)]
pub struct SttResponse {
    /// Recognized text, at most [`MAX_TRANSCRIPT_BYTES`] bytes before JSON escaping.
    pub text: String,
    /// Detected or requested language when the provider reports one.
    pub language: Option<String>,
    /// Audio duration in seconds when the provider reports one.
    pub duration_secs: Option<f64>,
    /// Stable provider identifier that produced the transcript.
    pub provider: String,
}

/// Asynchronous speech-to-text provider contract.
#[async_trait]
pub trait SttProvider: Send + Sync {
    /// Stable provider identifier used in responses and diagnostics.
    fn name(&self) -> &str;

    /// Transcribe `request` into bounded UTF-8 text.
    async fn transcribe(&self, request: &SttRequest) -> HermesResult<SttResponse>;
}

/// OpenAI-compatible transcription provider (`POST /v1/audio/transcriptions`).
pub struct OpenAiSttProvider {
    api_key: Zeroizing<String>,
    endpoint: Url,
    allow_loopback: bool,
}

impl std::fmt::Debug for OpenAiSttProvider {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OpenAiSttProvider")
            .field("endpoint", &self.endpoint.as_str())
            .field("allow_loopback", &self.allow_loopback)
            .field("api_key", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

impl OpenAiSttProvider {
    /// Construct a provider, requiring a public destination.
    pub fn new(api_key: impl Into<String>, base_url: &str) -> HermesResult<Self> {
        Self::build(api_key.into(), base_url, false)
    }

    /// Construct a provider that additionally permits loopback destinations.
    pub fn new_with_loopback(api_key: impl Into<String>, base_url: &str) -> HermesResult<Self> {
        Self::build(api_key.into(), base_url, true)
    }

    /// Shared constructor with an explicit loopback decision.
    fn build(api_key: String, base_url: &str, allow_loopback: bool) -> HermesResult<Self> {
        if api_key.trim().is_empty() {
            return Err(HermesError::Config(
                "OpenAI STT API key is not configured".to_owned(),
            ));
        }
        let base = validate_media_endpoint(base_url, allow_loopback)?;
        let endpoint = join_endpoint(&base, "v1/audio/transcriptions")?;
        Ok(Self {
            api_key: Zeroizing::new(api_key),
            endpoint,
            allow_loopback,
        })
    }

    /// Fully resolved transcription endpoint.
    #[must_use]
    pub fn endpoint(&self) -> &Url {
        &self.endpoint
    }
}

#[async_trait]
impl SttProvider for OpenAiSttProvider {
    fn name(&self) -> &str {
        "openai-stt"
    }

    async fn transcribe(&self, request: &SttRequest) -> HermesResult<SttResponse> {
        request.validate()?;
        let trimmed = trim_request_for_cloud_stt(request);
        let upload = trimmed.as_ref().unwrap_or(request);
        let served_model = resolved_model_for_endpoint(upload.model.as_deref(), &self.endpoint);
        let (content_type, body) = build_multipart(upload, &served_model)?;
        let (endpoint, client) =
            build_pinned_client(self.endpoint.as_str(), self.allow_loopback, STT_TIMEOUT).await?;
        let response = client
            .post(endpoint)
            .bearer_auth(self.api_key.as_str())
            .header(CONTENT_TYPE, content_type)
            .body(body)
            .send()
            .await
            .map_err(|error| {
                transport_error_with_secret("OpenAI STT", error, Some(self.api_key.as_str()))
            })?;
        let status = response.status();
        if !status.is_success() {
            let error_body = read_error_body(response).await;
            return Err(status_error(
                "OpenAI STT",
                status,
                &error_body,
                Some(self.api_key.as_str()),
            ));
        }
        let payload = read_bounded_response_with_secret(
            response,
            MAX_STT_RESPONSE_BYTES,
            "OpenAI STT",
            Some(self.api_key.as_str()),
        )
        .await?;
        let value = parse_json_response(&payload, "OpenAI STT")?;
        let text = value
            .get("text")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                HermesError::Provider("OpenAI STT response is missing the text field".to_owned())
            })?
            .to_owned();
        if text.len() > MAX_TRANSCRIPT_BYTES {
            return Err(HermesError::Provider(format!(
                "OpenAI STT transcript exceeded the {MAX_TRANSCRIPT_BYTES}-byte limit"
            )));
        }
        Ok(guard_transcription_silence(
            SttResponse {
                text,
                // gpt-transcribe lists the languages it heard as {"code": ..} objects; a
                // compatible server may list bare codes. When every heard language agrees it
                // stands in for the response's own `language` field.
                language: agreed_transcription_language(&value).or_else(|| {
                    value
                        .get("language")
                        .and_then(Value::as_str)
                        .map(|language| sanitize_secret_text(language, Some(self.api_key.as_str())))
                }),
                duration_secs: value.get("duration").and_then(Value::as_f64),
                provider: self.name().to_owned(),
            },
            request.model.as_deref(),
        ))
    }
}

/// The language every entry of a transcription response's `languages` listing
/// agrees on, in whatever JSON shape the server writes it.
///
/// `gpt-transcribe` lists objects with a `code`; an OpenAI-compatible server
/// may list bare codes, or objects naming the code under `language` or `lang`.
/// Every entry must resolve: a malformed or unknown entry means the parts did
/// not speak for one language, so the listing names nothing. `None` when the
/// field is missing or the entries disagree.
fn agreed_transcription_language(value: &Value) -> Option<String> {
    let entries = value.get("languages")?.as_array()?;
    let heard = entries
        .iter()
        .map(|entry| {
            entry.as_str().map_or_else(
                || {
                    entry
                        .as_object()
                        .and_then(|object| {
                            object
                                .get("code")
                                .or_else(|| object.get("language"))
                                .or_else(|| object.get("lang"))
                        })
                        .and_then(Value::as_str)
                },
                Some,
            )
        })
        .collect::<Option<Vec<_>>>()?;
    (!heard.is_empty())
        .then(|| agreed_language(heard))
        .flatten()
}

/// A mono WAV request with its pauses collapsed and its quiet words kept.
///
/// A cloud engine mishears a quiet voice note whose words sit under the
/// default silence threshold. The threshold follows the recording's own gated
/// loudness, so one bump on the microphone cannot raise it and cut the voice
/// out. Other formats are uploaded unchanged: decoding them needs a tool this
/// transport does not own.
fn trim_request_for_cloud_stt(request: &SttRequest) -> Option<SttRequest> {
    if request.format != AudioFormat::Wav {
        return None;
    }
    let header = parse_wav_header(&request.audio).ok()?;
    if header.channels != 1 {
        return None;
    }
    let start = usize::try_from(header.data_offset).ok()?;
    let length = usize::try_from(header.data_len).ok()?;
    let end = start.checked_add(length)?;
    let pcm = request.audio.get(start..end)?;
    let samples: Vec<i16> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&chunk| i16::from_le_bytes(chunk))
        .collect();
    let loudness = recording_loudness(&samples, header.sample_rate);
    let threshold = cloud_trim_threshold_db(CLOUD_TRIM_THRESHOLD_DB_DEFAULT, loudness);
    let trimmed = trim_silence_for_cloud_stt(
        &samples,
        header.sample_rate,
        threshold,
        CLOUD_TRIM_KEEP_MS_DEFAULT,
    )?;
    let audio = build_wav_pcm16(&trimmed, header.sample_rate, 1).ok()?;
    ensure_audio_size(audio.len()).ok()?;
    Some(SttRequest {
        audio,
        ..request.clone()
    })
}

/// Build a bounded `multipart/form-data` body for the OpenAI transcription API.
///
/// `served_model` is the vendor-resolved model the endpoint will run, so the
/// `model` part and the language parts both describe the request the vendor
/// actually serves.
fn build_multipart(request: &SttRequest, served_model: &str) -> HermesResult<(String, Vec<u8>)> {
    let boundary = format!("hermes-boundary-{}", Uuid::new_v4().simple());
    let mut body = Vec::with_capacity(request.audio.len().saturating_add(1_024));
    push_form_field(&mut body, &boundary, "model", served_model);
    if let Some(language) = request.language.as_deref() {
        for (name, value) in &openai_language_fields(served_model, language) {
            match value {
                // The OpenAI list-taking transcription models read one form
                // part per language code. A JSON array in a single part is
                // not the wire shape they accept.
                Value::Array(items) => {
                    for item in items {
                        if let Value::String(text) = item {
                            push_form_field(&mut body, &boundary, name, text);
                        }
                    }
                }
                Value::String(text) => push_form_field(&mut body, &boundary, name, text),
                _ => {}
            }
        }
    }
    if let Some(prompt) = request.prompt.as_deref() {
        push_form_field(&mut body, &boundary, "prompt", prompt);
    }
    let filename = request.upload_filename();
    validate_filename(&filename)?;
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: {}\r\n\r\n",
            request.format.mime_type()
        )
        .as_bytes(),
    );
    body.extend_from_slice(&request.audio);
    body.extend_from_slice(b"\r\n");
    push_form_field(&mut body, &boundary, "response_format", "json");
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    if body.len() > MAX_STT_UPLOAD_BYTES {
        return Err(HermesError::Validation(format!(
            "STT multipart body of {} bytes exceeds the {MAX_STT_UPLOAD_BYTES}-byte limit",
            body.len()
        )));
    }
    Ok((format!("multipart/form-data; boundary={boundary}"), body))
}

/// Append one multipart text field.
fn push_form_field(body: &mut Vec<u8>, boundary: &str, name: &str, value: &str) {
    body.extend_from_slice(
        format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n")
            .as_bytes(),
    );
    body.extend_from_slice(value.as_bytes());
    body.extend_from_slice(b"\r\n");
}

/// Local command-based transcription provider using an argv template.
///
/// Placeholders substituted literally in arguments are `{audio}`, `{format}`,
/// `{language}`, and `{model}`. The audio argument points at a file inside a private
/// mode-`0700` temporary directory that is removed after the command completes. When
/// `{audio}` is absent the encoded audio is streamed to standard input instead and no
/// temporary audio file is created.
/// `{language}` and `{model}` values beginning with `-` or containing control
/// characters are refused so they cannot inject extra CLI options. Standard output is
/// trimmed and capped at [`MAX_TRANSCRIPT_BYTES`].
#[derive(Debug, Clone)]
pub struct CommandSttProvider {
    program: String,
    args: Vec<String>,
    timeout: Duration,
}

impl CommandSttProvider {
    /// Create a command provider with a 300-second timeout.
    #[must_use]
    pub fn new(program: impl Into<String>, args: Vec<String>) -> Self {
        Self {
            program: program.into(),
            args,
            timeout: COMMAND_TIMEOUT,
        }
    }

    /// Override the command deadline.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

#[async_trait]
impl SttProvider for CommandSttProvider {
    fn name(&self) -> &str {
        "command-stt"
    }

    async fn transcribe(&self, request: &SttRequest) -> HermesResult<SttResponse> {
        request.validate()?;
        // A command CLI takes one code; of several named languages it gets the
        // first, as the local command transport has always done.
        let language = language_codes(request.language.as_deref().unwrap_or_default())
            .into_iter()
            .next()
            .unwrap_or_default();
        let model = request.model.as_deref().unwrap_or_default();
        if contains_placeholder(&self.args, "{language}") {
            validate_substituted_option("STT language", &language)?;
        }
        if contains_placeholder(&self.args, "{model}") {
            validate_substituted_option("STT model", model)?;
        }
        let audio_in_argv = contains_placeholder(&self.args, "{audio}");
        let audio_file = if audio_in_argv {
            Some(TempMediaFile::create(
                "stt-input",
                request.format.extension(),
                &request.audio,
            )?)
        } else {
            None
        };
        let audio_path = audio_file.as_ref().map_or_else(String::new, |file| {
            file.path().to_string_lossy().into_owned()
        });
        let rendered = render_args(
            &self.args,
            &[
                ("{audio}", audio_path.as_str()),
                ("{format}", request.format.as_str()),
                ("{language}", language.as_str()),
                ("{model}", model),
            ],
        );
        let stdin = if audio_in_argv {
            None
        } else {
            Some(request.audio.as_slice())
        };
        let output = run_command(CommandPlan {
            program: &self.program,
            args: &rendered,
            stdin,
            timeout: self.timeout,
            max_stdout: MAX_TRANSCRIPT_BYTES,
            max_stderr: MAX_COMMAND_STDERR,
            label: "STT",
        })
        .await?;
        let text = String::from_utf8(output.stdout).map_err(|error| {
            HermesError::Provider(format!("STT command output was not valid UTF-8: {error}"))
        })?;
        let text = text.trim().to_owned();
        if text.len() > MAX_TRANSCRIPT_BYTES {
            return Err(HermesError::Provider(format!(
                "STT command transcript exceeded the {MAX_TRANSCRIPT_BYTES}-byte limit"
            )));
        }
        Ok(guard_transcription_silence(
            SttResponse {
                text,
                language: request.language.clone(),
                duration_secs: None,
                provider: self.name().to_owned(),
            },
            request.model.as_deref(),
        ))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    #[cfg(unix)]
    use std::collections::BTreeSet;
    #[cfg(unix)]
    use std::path::PathBuf;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;

    // These diagnostic phrases are emitted by the HTTP client itself. Using one as an
    // opaque provider key makes exact-value scrubbing observable without a key shape
    // that the generic redactor would already recognize.
    const TRANSPORT_ERROR_KEY: &str = "error sending request";
    const BODY_ERROR_KEY: &str = "error decoding response body";

    #[tokio::test]
    async fn openai_stt_language_metadata_is_sanitized() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::Router;
        use axum::routing::post;

        let key = "stt-low-entropy-value";
        let dirty_language = format!("en-{key}");
        let calls = Arc::new(AtomicUsize::new(0));
        let handler_calls = Arc::clone(&calls);
        let app = Router::new().route(
            "/v1/audio/transcriptions",
            post(move || {
                let dirty_language = dirty_language.clone();
                let calls = Arc::clone(&handler_calls);
                async move {
                    let language = if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                        dirty_language
                    } else {
                        "en".to_owned()
                    };
                    axum::Json(serde_json::json!({"text": "ok", "language": language}))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let provider =
            OpenAiSttProvider::new_with_loopback(key, &format!("http://{address}")).unwrap();

        let dirty = provider
            .transcribe(&SttRequest::new(b"audio".to_vec(), AudioFormat::Wav))
            .await
            .unwrap();
        let language = dirty.language.as_deref().unwrap();
        assert!(!language.contains(key), "{language}");
        assert!(language.contains("[REDACTED]"), "{language}");

        let clean = provider
            .transcribe(&SttRequest::new(b"audio".to_vec(), AudioFormat::Wav))
            .await
            .unwrap();
        handle.abort();
        assert_eq!(clean.language.as_deref(), Some("en"));
    }

    #[tokio::test]
    async fn openai_stt_transport_error_scrubs_exact_non_regex_api_key() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        drop(listener);

        let provider =
            OpenAiSttProvider::new_with_loopback(TRANSPORT_ERROR_KEY, &format!("http://{address}"))
                .unwrap();
        let error = provider
            .transcribe(&SttRequest::new(b"audio".to_vec(), AudioFormat::Wav))
            .await
            .unwrap_err();
        let rendered = error.to_string();
        assert!(!rendered.contains(TRANSPORT_ERROR_KEY), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
    }

    async fn malformed_chunked_server() -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0_u8; 16 * 1024];
            let _ = stream.read(&mut request).await;
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\nzz\r\n",
                )
                .await
                .unwrap();
            let _ = stream.shutdown().await;
        });
        (format!("http://{address}"), handle)
    }

    #[tokio::test]
    async fn openai_stt_body_stream_error_scrubs_exact_non_regex_api_key() {
        let (base_url, server) = malformed_chunked_server().await;
        let provider = OpenAiSttProvider::new_with_loopback(BODY_ERROR_KEY, &base_url).unwrap();
        let error = provider
            .transcribe(&SttRequest::new(b"audio".to_vec(), AudioFormat::Wav))
            .await
            .unwrap_err();
        server.await.unwrap();

        let rendered = error.to_string();
        assert!(
            rendered.contains("OpenAI STT body stream failed"),
            "{rendered}"
        );
        assert!(!rendered.contains(BODY_ERROR_KEY), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
    }

    #[cfg(unix)]
    fn stt_input_paths(extension: &str) -> BTreeSet<PathBuf> {
        let mut paths = BTreeSet::new();
        let suffix = format!(".{extension}");
        let Ok(directories) = std::fs::read_dir(std::env::temp_dir()) else {
            return paths;
        };
        for directory in directories.flatten() {
            let Ok(entries) = std::fs::read_dir(directory.path()) else {
                continue;
            };
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.starts_with("hermes-stt-input-") && name.ends_with(&suffix) {
                    paths.insert(entry.path());
                }
            }
        }
        paths
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn command_stt_stdin_only_streams_audio_without_temp_file() {
        const EXTENSION: &str = "m4a";

        let baseline = stt_input_paths(EXTENSION);
        let provider = CommandSttProvider::new(
            "/bin/sh",
            vec!["-c".to_owned(), "/bin/cat; /bin/sleep 1".to_owned()],
        )
        .with_timeout(Duration::from_secs(5));
        let request = SttRequest::new(b"stdin-only transcript".to_vec(), AudioFormat::M4a);
        let task = tokio::spawn(async move { provider.transcribe(&request).await });

        let mut observed = None;
        for _ in 0..100 {
            tokio::time::sleep(Duration::from_millis(10)).await;
            if let Some(path) = stt_input_paths(EXTENSION)
                .difference(&baseline)
                .next()
                .cloned()
            {
                observed = Some(path);
                break;
            }
            if task.is_finished() {
                break;
            }
        }

        let response = task.await.unwrap().unwrap();
        assert_eq!(response.text, "stdin-only transcript");
        assert!(observed.is_none(), "stdin-only STT created {observed:?}");
    }

    #[test]
    fn language_codes_normalize_aliases_and_scripts() {
        for (written, expected) in [
            ("pt-BR", Some("pt")),
            ("zh_TW", Some("zh-Hant")),
            ("zh-CN", Some("zh-Hans")),
            ("繁體中文", Some("zh-Hant")),
            ("nb", Some("no-Bokmål")),
            ("ckb", Some("ku-Sorani")),
            ("uz-Cyrl", Some("uz-Cyrl")),
            ("uz", Some("uz-Latn")),
            ("sr-Latn", Some("sr_latn")),
            ("iw", Some("he")),
            ("zh-Hans-HK", Some("zh-Hans")),
            ("zh-HK", Some("zh-Hant")),
            ("uz_Cyrl_UZ.UTF-8", Some("uz-Cyrl")),
            ("ja-Kana-JP", Some("ja-Kana")),
            ("uz-Latin-Russian", Some("uz-Latin-Russian")),
            ("fil", None),
            ("", None),
            ("xx", None),
        ] {
            assert_eq!(language_code(written), expected, "{written}");
        }
        assert_eq!(tinyasr_pack_of("en"), Some("en-ru-uk"));
        assert_eq!(tinyasr_pack_file("en").as_deref(), Some("en-ru-uk.tzf"));
        assert!(tinyasr_model_file("silero_vad.onnx").is_some());
        let url = tinyasr_model_url("silero_vad.onnx").unwrap();
        assert!(url.ends_with(&format!(
            "/TelegramMessenger/TinyASR/resolve/{TINYASR_REVISION}/models/silero_vad.onnx.gz"
        )));
        assert!(tinyasr_model_url("missing.onnx").is_none());
        assert_eq!(TINYASR_MODEL_FILES.len(), 39);
    }

    #[test]
    fn a_language_hint_names_every_language_and_forces_only_one() {
        assert_eq!(language_codes(""), Vec::<String>::new());
        assert_eq!(
            language_codes(" en, ko, "),
            ["en".to_owned(), "ko".to_owned()]
        );
        assert_eq!(language_codes("en,en"), ["en".to_owned()]);
        assert_eq!(single_language("ko").as_deref(), Some("ko"));
        assert_eq!(single_language(" en, ko "), None);
        assert_eq!(single_language(""), None);

        // A request may carry both, and still refuses a malformed code.
        let mut request = SttRequest::new(vec![1_u8], AudioFormat::Wav);
        request.language = Some(" en, ko, ".to_owned());
        assert!(request.validate().is_ok());
        request.language = Some("en, ?".to_owned());
        assert!(request.validate().is_err());
    }

    #[test]
    fn openai_language_lists_get_one_normalized_code_per_item() {
        let list = openai_language_fields("gpt-transcribe", " en, ko, ");
        assert_eq!(
            list.get("languages").cloned(),
            Some(serde_json::json!(["en", "ko"]))
        );
        assert!(!list.contains_key("language"));

        let normalized = openai_language_fields("gpt-live-transcribe", "eng");
        assert_eq!(
            normalized.get("languages").cloned(),
            Some(serde_json::json!(["en"]))
        );

        let single = openai_language_fields("whisper-1", "ko");
        assert_eq!(
            single.get("language").cloned(),
            Some(serde_json::json!("ko"))
        );
        assert!(!single.contains_key("languages"));
        // Several languages for a single-code model: let the engine detect.
        assert_eq!(openai_language_fields("whisper-1", "en, ko").len(), 0);
    }

    /// Values of every repeated multipart text part with one field name.
    fn multipart_text_fields(body: &[u8], field: &str) -> Vec<String> {
        let text = String::from_utf8_lossy(body);
        let text: &str = text.as_ref();
        let marker = format!("name=\"{field}\"\r\n\r\n");
        let mut values = Vec::new();
        let mut rest = text;
        while let Some(start) = rest.find(marker.as_str()) {
            let after = &rest[start.saturating_add(marker.len())..];
            let Some(end) = after.find("\r\n") else {
                break;
            };
            values.push(after[..end].to_owned());
            rest = &after[end.saturating_add(2)..];
        }
        values
    }

    #[test]
    fn openai_multipart_sends_one_language_field_per_code() {
        let wav = crate::audio::build_wav_pcm16(&[0_i16; 160], 16_000, 1).unwrap();
        let mut request = SttRequest::new(wav, AudioFormat::Wav);
        request.model = Some("gpt-transcribe".to_owned());
        request.language = Some(" en, ko, ".to_owned());
        let (_, body) = build_multipart(&request, "gpt-transcribe").unwrap();
        assert_eq!(multipart_text_fields(&body, "model"), ["gpt-transcribe"]);
        let languages = multipart_text_fields(&body, "languages");
        assert_eq!(languages, ["en", "ko"]);
        assert_eq!(languages.len(), 2);
        assert_eq!(multipart_text_fields(&body, "language").len(), 0);
        let text = String::from_utf8_lossy(&body);
        assert!(!text.contains("[\"en\",\"ko\"]"), "{text}");

        // A model that takes one code gets one singular field, not a list.
        request.model = Some("whisper-1".to_owned());
        request.language = Some(" eng ".to_owned());
        let (_, body) = build_multipart(&request, "whisper-1").unwrap();
        assert_eq!(multipart_text_fields(&body, "model"), ["whisper-1"]);
        assert_eq!(multipart_text_fields(&body, "language"), ["en"]);
        assert_eq!(multipart_text_fields(&body, "languages").len(), 0);
    }

    #[test]
    fn openai_stt_endpoints_resolve_the_vendor_served_model() {
        let groq = Url::parse("https://api.groq.com/openai/v1/audio/transcriptions").unwrap();
        assert_eq!(resolved_model_for_endpoint(None, &groq), GROQ_DEFAULT_MODEL);
        // Groq cannot serve an OpenAI-only name.
        assert_eq!(
            resolved_model_for_endpoint(Some("whisper-1"), &groq),
            GROQ_DEFAULT_MODEL
        );
        assert_eq!(
            resolved_model_for_endpoint(Some("whisper-large-v3"), &groq),
            "whisper-large-v3"
        );
        let openai = Url::parse("https://api.openai.com/v1/audio/transcriptions").unwrap();
        assert_eq!(
            resolved_model_for_endpoint(None, &openai),
            OPENAI_DEFAULT_MODEL
        );
        assert_eq!(
            resolved_model_for_endpoint(Some("whisper-large-v3"), &openai),
            OPENAI_DEFAULT_MODEL
        );
        // A custom OpenAI-compatible host keeps whatever it is configured with.
        let custom = Url::parse("http://127.0.0.1:9/v1/audio/transcriptions").unwrap();
        assert_eq!(
            resolved_model_for_endpoint(Some("sensevoice-small"), &custom),
            "sensevoice-small"
        );
        assert_eq!(
            resolved_model_for_endpoint(None, &custom),
            OPENAI_DEFAULT_MODEL
        );
    }

    #[tokio::test]
    async fn openai_stt_sends_the_resolved_model_on_the_live_provider() {
        use std::sync::Arc;
        use std::sync::Mutex as StdMutex;

        use axum::Router;
        use axum::routing::post;

        let bodies = Arc::new(StdMutex::new(Vec::<Vec<u8>>::new()));
        let handler_bodies = Arc::clone(&bodies);
        let app = Router::new().route(
            "/v1/audio/transcriptions",
            post(move |body: axum::body::Bytes| {
                let bodies = Arc::clone(&handler_bodies);
                async move {
                    if let Ok(mut bodies) = bodies.lock() {
                        bodies.push(body.to_vec());
                    }
                    axum::Json(serde_json::json!({"text": "ok"}))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let provider =
            OpenAiSttProvider::new_with_loopback("stt-loopback-key", &format!("http://{address}"))
                .unwrap();
        provider
            .transcribe(&SttRequest::new(b"audio".to_vec(), AudioFormat::Wav))
            .await
            .unwrap();
        let mut configured = SttRequest::new(b"audio".to_vec(), AudioFormat::Wav);
        configured.model = Some("sensevoice-small".to_owned());
        provider.transcribe(&configured).await.unwrap();
        handle.abort();

        let bodies = bodies.lock().unwrap();
        assert_eq!(bodies.len(), 2);
        assert_eq!(
            multipart_text_fields(&bodies[0], "model"),
            [OPENAI_DEFAULT_MODEL]
        );
        assert_eq!(
            multipart_text_fields(&bodies[1], "model"),
            ["sensevoice-small"]
        );
    }

    #[test]
    fn a_multi_language_setting_needs_every_language_named() {
        let config = SttSettings {
            language: Some("en, ko-KR".to_owned()),
            ..SttSettings::default()
        };
        assert_eq!(config.pinned_language().as_deref(), Some("en, ko-KR"));
        assert!(config.covers(None));
        assert!(!config.needs_whisper());
        assert_eq!(config.language_codes().len(), 2);

        let uncovered = SttSettings {
            language: Some("en, ca".to_owned()),
            ..SttSettings::default()
        };
        assert!(!uncovered.covers(None));
        assert!(uncovered.needs_whisper());
        // A local override still wins over the shared list.
        let local = SttSettings {
            language: Some("en, ca".to_owned()),
            local_language: Some("ko".to_owned()),
            ..SttSettings::default()
        };
        assert!(local.covers(None));
        assert!(!local.needs_whisper());
    }

    #[test]
    fn a_microphone_bump_cannot_raise_the_quiet_trim_threshold() {
        let rate = 16_000_u32;
        let second = usize::try_from(rate).unwrap();
        let quiet = vec![200_i16; 4 * second];
        let mut bumped = vec![0_i16; 2 * second];
        bumped.extend(vec![12_000_i16; second / 10]);
        bumped.extend(vec![200_i16; 4 * second]);

        let quiet_level = recording_loudness(&quiet, rate).unwrap();
        let bumped_level = recording_loudness(&bumped, rate).unwrap();
        assert!((bumped_level - quiet_level).abs() < 1.0);
        assert!(bumped_level < -35.0);

        let quiet_threshold = cloud_trim_threshold_db(-40.0, Some(quiet_level));
        assert!(quiet_threshold < -40.0);
        assert!((cloud_trim_threshold_db(-40.0, None) + 40.0).abs() < f64::EPSILON);
        // A normal recording keeps the base threshold.
        assert!(
            (cloud_trim_threshold_db(-40.0, Some(CLOUD_TRIM_NORMAL_LOUDNESS_DBFS)) + 40.0).abs()
                < f64::EPSILON
        );
    }

    #[test]
    fn a_quiet_voice_note_loses_its_pauses_not_its_words() {
        let rate = 16_000_u32;
        let second = usize::try_from(rate).unwrap();
        let mut samples = vec![400_i16; 5 * second];
        samples.extend(vec![150_i16; 5 * second]);
        samples.extend(vec![0_i16; 6 * second]);
        samples.extend(vec![200_i16; 5 * second]);

        let level = recording_loudness(&samples, rate).unwrap();
        let threshold = cloud_trim_threshold_db(CLOUD_TRIM_THRESHOLD_DB_DEFAULT, Some(level));
        let trimmed =
            trim_silence_for_cloud_stt(&samples, rate, threshold, CLOUD_TRIM_KEEP_MS_DEFAULT)
                .unwrap();
        let millis = trimmed.len() * 1000 / second;
        assert!((15_200..=15_400).contains(&millis), "{millis}");
        // Words quieter than the old fixed threshold survive.
        assert!(trimmed.contains(&150));
        assert!(trimmed.contains(&200));

        // All silence and a clip that barely shrinks are never uploaded.
        assert!(trim_silence_for_cloud_stt(&vec![0_i16; second], rate, -40.0, 300).is_none());
        assert!(trim_silence_for_cloud_stt(&vec![3_000_i16; second], rate, -40.0, 300).is_none());
    }

    #[test]
    fn a_quiet_wav_request_uploads_with_its_words_kept() {
        let rate = 16_000_u32;
        let second = usize::try_from(rate).unwrap();
        let mut samples = vec![400_i16; 2 * second];
        samples.extend(vec![200_i16; 2 * second]);
        samples.extend(vec![0_i16; 4 * second]);
        samples.extend(vec![200_i16; 2 * second]);
        let wav = crate::audio::build_wav_pcm16(&samples, rate, 1).unwrap();
        let request = SttRequest::new(wav, AudioFormat::Wav);
        let trimmed = trim_request_for_cloud_stt(&request).unwrap();
        assert!(trimmed.audio.len() < request.audio.len());
        let header = parse_wav_header(&trimmed.audio).unwrap();
        let start = usize::try_from(header.data_offset).unwrap();
        let end = start + usize::try_from(header.data_len).unwrap();
        let data = &trimmed.audio[start..end];
        assert!(
            data.as_chunks::<2>()
                .0
                .iter()
                .any(|&chunk| i16::from_le_bytes(chunk) == 200)
        );
        // A format this transport cannot decode is uploaded unchanged.
        let compressed = SttRequest::new(vec![1_u8; 8], AudioFormat::Mp3);
        assert!(trim_request_for_cloud_stt(&compressed).is_none());
    }

    #[test]
    fn regional_tags_keep_the_script_the_tag_names() {
        // A named script beats the region: a tag that says Simplified stays
        // Simplified even for a region that otherwise means Traditional.
        for (written, expected) in [
            ("zh-Hans-HK", "zh-Hans"),
            ("zh-Hans-TW", "zh-Hans"),
            ("zh-Hans-SG", "zh-Hans"),
            ("zh-Hant-CN", "zh-Hant"),
            ("zh-Hant-HK", "zh-Hant"),
            ("zh-Hant", "zh-Hant"),
            ("zh-Hans", "zh-Hans"),
            ("zh", "zh-Hans"),
            ("zh-HK", "zh-Hant"),
            ("zh-TW", "zh-Hant"),
            ("zh-MO", "zh-Hant"),
            ("zh-CN", "zh-Hans"),
            ("zh-SG", "zh-Hans"),
            // A named dialect or script beats the base language's default.
            ("uz-Cyrl-UZ", "uz-Cyrl"),
            ("uz_Cyrl_UZ.UTF-8", "uz-Cyrl"),
            ("uz-Latn-UZ", "uz-Latn"),
            ("uz-Latin-Russian", "uz-Latin-Russian"),
            ("uz-UZ", "uz-Latn"),
            ("ja-Kana-JP", "ja-Kana"),
            ("ja-Hira-JP", "ja-Hira"),
            ("hi-Deva-IN", "hi-Deva"),
            ("mr-Deva-IN", "mr-Deva"),
            ("sr-Latn-RS", "sr_latn"),
            ("sr-Cyrl-RS", "sr"),
            ("yue-Hant-HK", "yue"),
            ("yue-Hans-CN", "yue"),
            ("no-Nynorsk-NO", "no-Nynorsk"),
            ("no-Bokmål-NO", "no-Bokmål"),
            ("ku-Sorani-IQ", "ku-Sorani"),
            ("ku-Arab-IQ", "ku-Kurmanji"),
            ("ar-EG", "ar-EG"),
            // A region nothing names is dropped.
            ("pt-BR", "pt"),
            ("en-US.UTF-8", "en"),
        ] {
            assert_eq!(language_code(written), Some(expected), "{written}");
        }
    }

    #[test]
    fn the_longest_pack_code_bounds_how_much_of_a_tag_is_matched_by_name() {
        let longest = TINYASR_PACKS
            .iter()
            .flat_map(|(_, languages)| languages.iter())
            .map(|code| code.replace('_', "-").split('-').count())
            .max();
        assert_eq!(longest, Some(MAX_EXACT_CODE_PARTS));
        // A tag longer than that is matched by its leading parts.
        assert_eq!(
            language_code("uz-Latin-Russian-UZ"),
            Some("uz-Latin-Russian")
        );
        assert_eq!(language_code("zh-Hans-HK-x-private"), Some("zh-Hans"));
        // The base language alone is still the last resort.
        assert_eq!(language_code("uz-Arab-UZ"), Some("uz-Latn"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn tinyasr_writes_in_the_script_a_regional_tag_names() {
        use std::os::unix::fs::PermissionsExt as _;

        let directory = tempfile::tempdir().unwrap();
        let engine = directory.path().join("hermes-asr");
        // The engine answers with the arguments it was given, so the test can
        // read which language it was asked to write in.
        std::fs::write(
            &engine,
            "#!/bin/sh\ncat >/dev/null\nprintf '{\"text\":\"%s\"}' \"$*\"\n",
        )
        .unwrap();
        let mut permissions = std::fs::metadata(&engine).unwrap().permissions();
        permissions.set_mode(0o700);
        std::fs::set_permissions(&engine, permissions).unwrap();
        for name in [TINYASR_LID_FILE, TINYASR_VAD_FILE, "zh.tzf", "uz.tzf"] {
            std::fs::write(directory.path().join(name), b"model").unwrap();
        }
        let wav = crate::audio::build_wav_pcm16(&[0_i16; 320], 16_000, 1).unwrap();
        for (tag, script) in [
            ("zh-Hans-HK", "zh-Hans"),
            ("zh-Hant-CN", "zh-Hant"),
            ("uz-Cyrl-UZ", "uz-Cyrl"),
        ] {
            let provider =
                TinyAsrProvider::new(engine.as_path(), directory.path()).with_language(tag);
            let request = SttRequest::new(wav.clone(), AudioFormat::Wav);
            let response = provider.transcribe(&request).await.unwrap();
            let wanted = format!("--language {script}");
            assert!(response.text.contains(&wanted), "{}", response.text);
            assert_eq!(response.language.as_deref(), Some(script), "{tag}");
        }
    }

    #[test]
    fn iso_language_folds_every_provider_spelling_to_one_form() {
        for (written, expected) in [
            ("en", Some("en")),
            ("EN", Some("en")),
            ("eng", Some("en")),
            ("de", Some("de")),
            ("deu", Some("de")),
            ("ger", Some("de")),
            ("fra", Some("fr")),
            ("fre", Some("fr")),
            ("zho", Some("zh")),
            ("cmn", Some("zh")),
            ("chi", Some("zh")),
            ("iw", Some("he")),
            ("in", Some("id")),
            ("fil", Some("tl")),
            ("pt-BR", Some("pt")),
            ("zh-Hans", Some("zh")),
            ("yue", Some("yue")),
            ("ckb", Some("ku")),
            ("zxx", None),
            ("und", None),
            ("mul", None),
            ("mis", None),
            ("", None),
            ("123", None),
            ("toolong4", None),
        ] {
            assert_eq!(iso_language(written).as_deref(), expected, "{written}");
        }
    }

    #[test]
    fn agreed_language_needs_every_part_to_agree() {
        assert_eq!(
            agreed_language(["en", "eng", "en-US"]),
            Some("en".to_owned())
        );
        assert_eq!(agreed_language(["yue"]), Some("yue".to_owned()));
        assert_eq!(agreed_language(["en", "fra"]), None);
        assert_eq!(agreed_language(["en", "klingon"]), None);
        assert_eq!(agreed_language([""]), None);
        assert_eq!(agreed_language::<[&str; 0]>([]), None);
    }

    #[test]
    fn openai_transcription_languages_are_read_in_custom_shapes() {
        assert_eq!(
            agreed_transcription_language(&serde_json::json!({
                "text": "hello",
                "languages": [{"code": "eng"}, {"code": "en"}]
            })),
            Some("en".to_owned())
        );
        assert_eq!(
            agreed_transcription_language(&serde_json::json!({
                "text": "hello",
                "languages": ["fra", "fr", "fr-FR"]
            })),
            Some("fr".to_owned())
        );
        assert_eq!(
            agreed_transcription_language(&serde_json::json!({
                "text": "hello",
                "languages": [{"language": "de"}]
            })),
            Some("de".to_owned())
        );
        assert_eq!(
            agreed_transcription_language(&serde_json::json!({
                "text": "hello",
                "languages": [{"lang": "spa"}]
            })),
            Some("es".to_owned())
        );
        // Disagreeing entries, malformed shapes, and a missing listing say nothing.
        assert_eq!(
            agreed_transcription_language(&serde_json::json!({"languages": ["en", "fr"]})),
            None
        );
        assert_eq!(
            agreed_transcription_language(&serde_json::json!({"languages": [{"other": "en"}]})),
            None
        );
        assert_eq!(
            agreed_transcription_language(&serde_json::json!({"languages": "en"})),
            None
        );
        assert_eq!(
            agreed_transcription_language(&serde_json::json!({"text": "hello"})),
            None
        );
    }

    #[test]
    fn voice_transcript_filters_keep_short_answers_and_drop_silence_marks() {
        // One "Okay." is an answer: TinyASR writes nothing without speech, and a bare
        // acknowledgement must pass the voice filters.
        assert!(!is_whisper_hallucination("Okay.", Some("tinyasr")));
        assert!(!is_whisper_hallucination("Okay.", Some("whisper-1")));
        assert!(!is_whisper_hallucination("Thank you.", Some("tinyasr")));
        assert!(!is_whisper_hallucination(
            "All right, thank you.",
            Some("tinyasr")
        ));
        // Whisper's fillers-only and sign-off hallucinations on silence stay filtered.
        assert!(is_whisper_hallucination(
            "Thank you. Thank you.",
            Some("whisper-1")
        ));
        assert!(is_whisper_hallucination(
            "All right, thank you so much. Bye. Bye.",
            Some("whisper-1")
        ));
        assert!(is_whisper_hallucination("**BEEP**", Some("whisper-1")));
        assert!(is_whisper_hallucination("[music]", Some("whisper-1")));
        assert!(is_whisper_hallucination(
            "==== Transcribed by whisper ====",
            Some("whisper-1")
        ));
        assert!(is_whisper_hallucination("amara.org", Some("whisper-1")));
        assert!(is_whisper_hallucination("   ", Some("whisper-1")));
        assert!(is_whisper_hallucination("", None));
        // Anything somebody could actually say passes.
        assert!(!is_whisper_hallucination(
            "Okay, let's start the deploy.",
            Some("whisper-1")
        ));
        assert!(!is_whisper_hallucination(
            "Thank you very much.",
            Some("whisper-1")
        ));
    }

    #[test]
    fn caption_runs_slice_music_notes_on_char_boundaries() {
        // Regression: '♪' is three bytes, so slicing at byte 1 panicked on a
        // transcript that opens with a music note.
        assert!(is_caption_run("\u{266a}"));
        assert!(is_caption_run("\u{266a}\u{266a}"));
        assert_eq!(
            caption_element("\u{266a}abc\u{266a}"),
            Some("\u{266a}abc\u{266a}".len())
        );
        assert!(is_caption_run("\u{266a}jazz\u{266a} \u{266a}blues\u{266a}"));
        assert!(is_caption_run("\u{266a}words after the note"));
        assert_eq!(caption_element("abc\u{266a}"), None);
    }

    #[test]
    fn transcription_responses_are_silence_guarded_with_their_model() {
        let guarded = guard_transcription_silence(
            SttResponse {
                text: "Thank you. Thank you.".to_owned(),
                language: Some("en".to_owned()),
                duration_secs: Some(1.0),
                provider: "openai-stt".to_owned(),
            },
            Some("whisper-1"),
        );
        assert_eq!(guarded.text, "");
        assert_eq!(guarded.language.as_deref(), Some("en"));
        // TinyASR writes nothing without speech, so its short answers were said.
        let spoken = guard_transcription_silence(
            SttResponse {
                text: "Okay.".to_owned(),
                language: Some("en".to_owned()),
                duration_secs: Some(1.0),
                provider: "tinyasr".to_owned(),
            },
            Some("tinyasr"),
        );
        assert_eq!(spoken.text, "Okay.");
    }

    #[test]
    fn pinned_language_ignores_the_shipped_default() {
        let defaulted = SttSettings {
            language: Some("en".to_owned()),
            ..SttSettings::default()
        };
        assert!(defaulted.pinned_language().is_none());

        let own = SttSettings {
            language: Some("de".to_owned()),
            local_language: Some("pt-BR".to_owned()),
            ..SttSettings::default()
        };
        assert_eq!(own.pinned_language().as_deref(), Some("pt-BR"));

        let automatic = SttSettings {
            language: Some("de".to_owned()),
            local_language: Some("auto".to_owned()),
            ..SttSettings::default()
        };
        assert!(automatic.pinned_language().is_none());

        let environment = SttSettings {
            env_language: Some("fr".to_owned()),
            ..SttSettings::default()
        };
        assert_eq!(environment.pinned_language().as_deref(), Some("fr"));
    }

    #[test]
    fn needs_whisper_tracks_the_model_version_and_language() {
        let defaulted = SttSettings {
            local_model: Some(TINYASR_MODEL.to_owned()),
            config_version: Some(TINYASR_SINCE_CONFIG),
            ..SttSettings::default()
        };
        assert!(!defaulted.needs_whisper());

        let legacy = SttSettings {
            local_model: Some("base".to_owned()),
            ..SttSettings::default()
        };
        assert!(!legacy.needs_whisper());

        let chosen = SttSettings {
            local_model: Some("base".to_owned()),
            config_version: Some(TINYASR_SINCE_CONFIG),
            ..SttSettings::default()
        };
        assert!(chosen.needs_whisper());

        let uncovered = SttSettings {
            local_model: Some(TINYASR_MODEL.to_owned()),
            language: Some("tl".to_owned()),
            ..SttSettings::default()
        };
        assert!(uncovered.needs_whisper());
        assert!(!uncovered.covers(None));

        let cloud = SttSettings {
            provider: Some("groq".to_owned()),
            local_model: Some("base".to_owned()),
            config_version: Some(TINYASR_SINCE_CONFIG),
            ..SttSettings::default()
        };
        assert!(!cloud.needs_whisper());
    }

    #[test]
    fn local_engine_resolution_distinguishes_install_from_presence() {
        let settings = SttSettings {
            local_model: Some(TINYASR_MODEL.to_owned()),
            ..SttSettings::default()
        };
        let installed = LocalSttHost {
            tinyasr_engine: true,
            ..LocalSttHost::default()
        };
        assert!(settings.stt_ready(&installed, false));
        assert_eq!(settings.action_provider(&installed, false), "local");
        assert_eq!(
            voice_stt_status_line(&settings, &installed, false),
            "STT provider: OK (on this machine)"
        );

        let pending_install = LocalSttHost {
            tinyasr_installable: true,
            lazy_installs_allowed: true,
            ..LocalSttHost::default()
        };
        assert_eq!(settings.action_provider(&pending_install, false), "local");
        assert_eq!(
            settings.action_engine(&pending_install, false),
            Some(LocalSttEngine::TinyAsr)
        );
        assert_eq!(settings.provider(&pending_install, false), "none");

        let empty = LocalSttHost::default();
        assert!(!settings.stt_ready(&empty, false));
        assert_eq!(settings.action_provider(&empty, false), "none");
        assert!(settings.stt_ready(&empty, true));
        assert_eq!(settings.action_provider(&empty, true), "openai");
        assert_eq!(
            voice_stt_status_line(&settings, &empty, true),
            "STT provider: OK (OpenAI)"
        );

        let disabled = SttSettings {
            enabled: Some(false),
            ..settings.clone()
        };
        assert!(!disabled.stt_ready(&installed, false));
        assert_eq!(
            voice_stt_status_line(&disabled, &installed, false),
            "STT provider: DISABLED in config (stt.enabled: false)"
        );
    }

    #[test]
    fn whisper_on_windows_arm64_resolves_through_the_managed_build() {
        let whisper = SttSettings {
            local_model: Some(DEFAULT_WHISPER_MODEL.to_owned()),
            config_version: Some(TINYASR_SINCE_CONFIG),
            ..SttSettings::default()
        };
        let arm = LocalSttHost {
            whisper_cpp: true,
            lazy_installs_allowed: true,
            ..LocalSttHost::default()
        };
        assert!(whisper.needs_whisper());
        assert_eq!(whisper.provider(&arm, false), "none");
        assert_eq!(whisper.action_provider(&arm, false), "local");
        assert_eq!(
            whisper.action_engine(&arm, false),
            Some(LocalSttEngine::WhisperCpp)
        );
        let guidance = LocalSttHost {
            tinyasr_installable: true,
            lazy_installs_allowed: true,
            ..LocalSttHost::default()
        };
        assert!(
            whisper
                .no_provider_error(&guidance, false)
                .contains("stt.local.model tinyasr")
        );
        assert!(
            whisper
                .no_provider_error(&guidance, true)
                .contains("No STT provider available")
        );
    }

    #[test]
    fn fallback_prefers_tinyasr_unless_a_whisper_size_is_installed() {
        let defaulted = SttSettings {
            local_model: Some(TINYASR_MODEL.to_owned()),
            ..SttSettings::default()
        };
        let engine_ready = LocalSttHost {
            tinyasr_engine: true,
            faster_whisper: true,
            ..LocalSttHost::default()
        };
        assert_eq!(
            defaulted.fallback_engine(&engine_ready),
            Some(LocalSttEngine::TinyAsr)
        );

        let whisper = SttSettings {
            local_model: Some("small".to_owned()),
            config_version: Some(TINYASR_SINCE_CONFIG),
            ..SttSettings::default()
        };
        assert_eq!(
            whisper.fallback_engine(&engine_ready),
            Some(LocalSttEngine::FasterWhisper)
        );
        let command_only = LocalSttHost {
            local_command: true,
            ..LocalSttHost::default()
        };
        assert_eq!(
            whisper.fallback_engine(&command_only),
            Some(LocalSttEngine::LocalCommand)
        );
    }

    #[test]
    fn whisper_helpers_preserve_explicit_sizes_and_guide_arm64() {
        assert_eq!(normalize_local_model(None), TINYASR_MODEL);
        assert_eq!(normalize_local_model(Some("large-v3")), "large-v3");
        assert_eq!(normalize_local_model(Some("whisper-1")), TINYASR_MODEL);
        assert_eq!(whisper_model(Some(TINYASR_MODEL)), DEFAULT_WHISPER_MODEL);
        assert_eq!(whisper_model(Some("small")), "small");
        assert!(whisper_cpp_supported("Windows", "ARM64"));
        assert!(!whisper_cpp_supported("linux", "aarch64"));
        let error = whisper_cpp_model_error("small").unwrap();
        assert!(error.contains("hermes config set stt.local.model tinyasr"));
        assert!(whisper_cpp_model_error(DEFAULT_WHISPER_MODEL).is_none());
        assert_eq!(current_extra_name("stt-whisper"), "whisper");
        assert_eq!(current_extra_name("voice"), "voice");
        assert_eq!(
            without_unused_whisper(["voice", "whisper"], false).as_slice(),
            ["voice"].as_slice()
        );
        assert_eq!(
            without_unused_whisper(["voice", "whisper"], true).as_slice(),
            ["voice", "whisper"].as_slice()
        );
    }

    #[test]
    fn speech_package_assets_follow_the_release_layout() {
        let linux = hermes_asr_asset_name("1.2.3", "linux-arm64-bionic").unwrap();
        assert!(linux.contains("aarch64-unknown-linux-musl"));
        assert!(linux.ends_with(".tar.gz"));
        let windows = hermes_asr_asset_name("1.2.3", "win32-arm64").unwrap();
        assert!(
            std::path::Path::new(&windows)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("zip"))
        );
        assert!(hermes_asr_asset_name("", "linux-x64").is_none());
        assert!(hermes_asr_asset_name("1.2.3", "solaris").is_none());
        assert_eq!(
            whisper_cpp_missing_reason("linux-x64"),
            Some("uses faster-whisper")
        );
        assert!(whisper_cpp_missing_reason(WHISPER_CPP_TARGET).is_none());
        assert!(whisper_cpp_asset_url("1.9").contains("whisper-bin-win-cpu-arm64.zip"));
    }

    #[test]
    fn download_guard_is_reentrant_and_restores_downloads() {
        assert!(tinyasr_downloads_allowed());
        {
            let _outer = tinyasr_downloads_off();
            assert!(!tinyasr_downloads_allowed());
            {
                let _inner = tinyasr_downloads_off();
                assert!(!tinyasr_downloads_allowed());
            }
            assert!(!tinyasr_downloads_allowed());
        }
        assert!(tinyasr_downloads_allowed());
    }

    #[test]
    fn executable_lookup_uses_the_given_directories() {
        let directory = tempfile::tempdir().unwrap();
        let binary = directory.path().join("ffmpeg");
        std::fs::write(&binary, b"binary").unwrap();
        assert_eq!(
            find_executable_in("ffmpeg", &[directory.path().to_path_buf()]),
            Some(binary)
        );
        assert!(find_executable_in("ffprobe", &[directory.path().to_path_buf()]).is_none());
    }

    #[test]
    fn settings_read_the_stt_section() {
        let value = serde_json::json!({
            "provider": "local",
            "language": "pt-BR",
            "enabled": false,
            "_config_version": 67,
            "local": {"model": "small", "language": "auto", "initial_prompt": "names"}
        });
        let settings = SttSettings::from_config_value(&value);
        assert_eq!(settings.provider.as_deref(), Some("local"));
        assert_eq!(settings.local_model.as_deref(), Some("small"));
        assert_eq!(settings.local_language.as_deref(), Some("auto"));
        assert_eq!(settings.initial_prompt.as_deref(), Some("names"));
        assert_eq!(settings.config_version, Some(67));
        assert!(!settings.is_enabled());
        assert!(settings.pinned_language().is_none());
        assert!(settings.needs_whisper());
    }

    #[test]
    fn home_config_preserves_post_migration_whisper_choices() {
        let chosen = serde_json::json!({
            "_config_version": 67,
            "stt": {"local": {"model": "base"}}
        });
        assert!(SttSettings::from_home_config(&chosen).needs_whisper());
        assert!(SttSettings::from_config_value(&chosen).needs_whisper());

        let stt_config = serde_json::json!({"local": {"model": "base"}});
        assert!(SttSettings::from_config_with_version(&stt_config, Some(67)).needs_whisper());
        assert!(!SttSettings::from_config_with_version(&stt_config, Some(66)).needs_whisper());
        assert!(!SttSettings::from_config_with_version(&stt_config, None).needs_whisper());

        let legacy = serde_json::json!({"stt": {"local": {"model": "base"}}});
        assert!(!SttSettings::from_home_config(&legacy).needs_whisper());
        assert!(!SttSettings::from_config_value(&legacy).needs_whisper());
    }

    #[test]
    fn warm_reports_missing_and_cached_tinyasr_files() {
        let directory = tempfile::tempdir().unwrap();
        let provider = TinyAsrProvider::new(
            directory.path().join("hermes-asr").as_path(),
            directory.path(),
        )
        .with_system_language("en");
        let missing = provider.warm();
        assert_eq!(missing.action, "error");
        assert!(!missing.warmed);
        assert!(missing.error.unwrap().contains("hermes-asr"));

        std::fs::write(directory.path().join("hermes-asr"), b"#!/bin/sh\n").unwrap();
        std::fs::write(directory.path().join(TINYASR_LID_FILE), b"lid").unwrap();
        std::fs::write(directory.path().join(TINYASR_VAD_FILE), b"vad").unwrap();
        std::fs::write(directory.path().join("en-ru-uk.tzf"), b"pack").unwrap();
        let cached = provider.warm();
        assert_eq!(cached.action, "cached");
        assert!(cached.warmed);

        let settings = SttSettings {
            local_model: Some(TINYASR_MODEL.to_owned()),
            ..SttSettings::default()
        };
        let host = LocalSttHost {
            tinyasr_engine: true,
            ..LocalSttHost::default()
        };
        let report = warm_stt_provider(&settings, &host, Some(&provider), false);
        assert_eq!(report.action, "cached");
    }

    #[test]
    fn learned_languages_keep_three_most_recent() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("languages.json");
        let provider = TinyAsrProvider::new(
            directory.path().join("hermes-asr").as_path(),
            directory.path(),
        )
        .with_system_language("en")
        .with_learned_languages_path(path.as_path());
        for code in ["fr", "de", "es", "it"] {
            provider.learn(code);
        }
        let saved: Vec<String> =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(saved.join(","), "de,es,it");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn tinyasr_transcribes_with_a_detected_language() {
        use std::os::unix::fs::PermissionsExt as _;

        let directory = tempfile::tempdir().unwrap();
        let engine = directory.path().join("hermes-asr");
        std::fs::write(
            &engine,
            "#!/bin/sh\ncat >/dev/null\nif [ \"$1\" = \"detect\" ]; then\n  printf '%s' '{\"language\":\"en\",\"speech\":6.0,\"p\":0.95}'\nelse\n  printf '%s' '{\"text\":\"hello world\"}'\nfi\n",
        )
        .unwrap();
        let mut permissions = std::fs::metadata(&engine).unwrap().permissions();
        permissions.set_mode(0o700);
        std::fs::set_permissions(&engine, permissions).unwrap();
        std::fs::write(directory.path().join(TINYASR_LID_FILE), b"lid").unwrap();
        std::fs::write(directory.path().join(TINYASR_VAD_FILE), b"vad").unwrap();
        std::fs::write(directory.path().join("en-ru-uk.tzf"), b"pack").unwrap();
        let path = directory.path().join("languages.json");
        let provider = TinyAsrProvider::new(engine.as_path(), directory.path())
            .with_system_language("en")
            .with_learned_languages_path(path.as_path());
        let wav = crate::audio::build_wav_pcm16(&[0_i16; 320], 16_000, 1).unwrap();
        let request = SttRequest::new(wav, AudioFormat::Wav);
        let response = provider.transcribe(&request).await.unwrap();
        assert_eq!(response.text, "hello world");
        assert_eq!(response.language.as_deref(), Some("en"));
        assert_eq!(response.provider, "tinyasr");
        let saved: Vec<String> =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(saved.join(","), "en");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_short_clip_follows_a_sure_detection_over_the_english_default() {
        for (probability, expected) in [("0.95", "ko"), ("0.4", "en")] {
            let directory = tempfile::tempdir().unwrap();
            speech_models(directory.path());
            for pack in ["ko.tzf", "en-ru-uk.tzf"] {
                std::fs::write(directory.path().join(pack), b"pack").unwrap();
            }
            let body = format!(
                r#"cat >/dev/null
if [ "$1" = "detect" ]; then printf '%s' '{{"language":"ko","p":{probability},"speech":1.4}}'; else printf '%s' '{{"text":"good morning"}}'; fi"#
            );
            let engine = speech_engine(directory.path(), &body);
            let provider = TinyAsrProvider::new(engine, directory.path())
                .with_settings(SttSettings {
                    local_model: Some(TINYASR_MODEL.to_owned()),
                    language: Some("en".to_owned()),
                    ..SttSettings::default()
                })
                .with_system_language("en");
            let wav = crate::audio::build_wav_pcm16(&[0_i16; 320], 16_000, 1).unwrap();
            let response = provider
                .transcribe(&SttRequest::new(wav, AudioFormat::Wav))
                .await
                .unwrap();
            assert_eq!(
                response.language.as_deref(),
                Some(expected),
                "{probability}"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn tinyasr_preview_skips_missing_models() {
        let directory = tempfile::tempdir().unwrap();
        let engine = directory.path().join("hermes-asr");
        std::fs::write(&engine, b"#!/bin/sh\n").unwrap();
        let provider = TinyAsrProvider::new(engine.as_path(), directory.path());
        let request = SttRequest::new(b"audio".to_vec(), AudioFormat::Wav);
        let error = provider.transcribe_preview(&request).await.unwrap_err();
        assert!(error.to_string().contains("skipped"), "{error}");
        assert!(provider.downloads_enabled());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn an_empty_remote_transcript_gets_one_local_tinyasr_try() {
        let directory = tempfile::tempdir().unwrap();
        speech_models(directory.path());
        std::fs::write(directory.path().join("en-ru-uk.tzf"), b"pack").unwrap();
        let body = r#"cat >/dev/null
if [ "$1" = "detect" ]; then
  printf '%s' '{"language":"en","speech":6.0,"p":0.95}'
else
  printf '%s' '{"text":"recovered words"}'
fi"#;
        let engine = speech_engine(directory.path(), body);
        let provider = TinyAsrProvider::new(engine, directory.path())
            .with_language("en")
            .with_system_language("en");
        let wav = crate::audio::build_wav_pcm16(&[0_i16; 320], 16_000, 1).unwrap();
        let request = SttRequest::new(wav, AudioFormat::Wav);
        let empty = SttResponse {
            text: "  ".to_owned(),
            language: Some("en".to_owned()),
            duration_secs: Some(1.0),
            provider: "openai".to_owned(),
        };
        let recovered = tinyasr_second_opinion(&request, &empty, Some(&provider))
            .await
            .unwrap();
        assert_eq!(recovered.text, "recovered words");
        assert_eq!(recovered.provider, "tinyasr");

        // A transcript with words is final, and a TinyASR transcript never
        // consults itself for a second opinion.
        let spoken = SttResponse {
            text: "already spoken".to_owned(),
            ..empty.clone()
        };
        assert!(
            tinyasr_second_opinion(&request, &spoken, Some(&provider))
                .await
                .is_none()
        );
        let tiny = SttResponse {
            provider: TINYASR_MODEL.to_owned(),
            ..empty
        };
        assert!(
            tinyasr_second_opinion(&request, &tiny, Some(&provider))
                .await
                .is_none()
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn the_second_opinion_never_downloads_a_missing_pack() {
        let directory = tempfile::tempdir().unwrap();
        speech_models(directory.path());
        let body = r#"cat >/dev/null
printf '%s' '{"text":"must not run"}'"#;
        let engine = speech_engine(directory.path(), body);
        let provider = TinyAsrProvider::new(engine, directory.path()).with_language("en");
        let before = std::fs::read_dir(directory.path()).unwrap().count();
        let wav = crate::audio::build_wav_pcm16(&[0_i16; 320], 16_000, 1).unwrap();
        let request = SttRequest::new(wav, AudioFormat::Wav);
        let empty = SttResponse {
            text: String::new(),
            language: Some("en".to_owned()),
            duration_secs: None,
            provider: "openai".to_owned(),
        };
        assert!(
            tinyasr_second_opinion(&request, &empty, Some(&provider))
                .await
                .is_none()
        );
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), before);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn an_installed_engine_answers_a_second_opinion_without_downloading() {
        use std::os::unix::fs::PermissionsExt as _;

        let directory = tempfile::tempdir().unwrap();
        let home = HermesHome::new(directory.path(), "default").unwrap();
        let models = tinyasr_models_dir(home.root());
        std::fs::create_dir_all(&models).unwrap();
        for name in [TINYASR_LID_FILE, TINYASR_VAD_FILE, "en-ru-uk.tzf"] {
            std::fs::write(models.join(name), b"model").unwrap();
        }
        let engine = directory.path().join("hermes-asr");
        std::fs::write(
            &engine,
            r#"#!/bin/sh
cat >/dev/null
if [ "$1" = "detect" ]; then
  printf '%s' '{"language":"en","speech":6.0,"p":0.95}'
else
  printf '%s' '{"text":"recovered words"}'
fi
"#,
        )
        .unwrap();
        let mut permissions = std::fs::metadata(&engine).unwrap().permissions();
        permissions.set_mode(0o700);
        std::fs::set_permissions(&engine, permissions).unwrap();

        // No engine on this machine answers no second opinion.
        assert!(TinyAsrProvider::installed_at(&home, None).is_none());
        let provider = TinyAsrProvider::installed_at(&home, Some(engine)).unwrap();
        assert!(provider.available());
        assert!(!provider.downloads_enabled());
        assert_eq!(provider.models_dir(), models.as_path());

        let wav = crate::audio::build_wav_pcm16(&[0_i16; 320], 16_000, 1).unwrap();
        let request = SttRequest::new(wav, AudioFormat::Wav);
        let empty = SttResponse {
            text: String::new(),
            language: Some("en".to_owned()),
            duration_secs: None,
            provider: "openai".to_owned(),
        };
        let recovered = tinyasr_second_opinion(&request, &empty, Some(&provider))
            .await
            .unwrap();
        assert_eq!(recovered.text, "recovered words");
        assert_eq!(recovered.provider, TINYASR_MODEL);

        // A detector model that is not on disk leaves nothing to consult.
        std::fs::remove_file(models.join(TINYASR_VAD_FILE)).unwrap();
        let engine = provider.engine().to_path_buf();
        assert!(TinyAsrProvider::installed_at(&home, Some(engine)).is_none());
    }

    fn seconds_of_audio(seconds: usize) -> Vec<u8> {
        vec![0_u8; seconds * TINYASR_PCM_BYTES_PER_SECOND]
    }

    #[test]
    fn speech_check_reads_a_long_clip_in_overlapping_windows() {
        let mut pcm = seconds_of_audio(60);
        for (index, byte) in pcm.iter_mut().enumerate() {
            *byte = u8::try_from(index % 251).unwrap();
        }
        let mut windows = speech_check_windows(&pcm);
        // Every window opens with the quiet the detector needs, then reads on.
        let first = windows.next().unwrap();
        assert_eq!(
            first[SPEECH_CHECK_LEAD_BYTES..].len(),
            SPEECH_CHECK_WINDOW_BYTES
        );
        assert_eq!(
            &first[SPEECH_CHECK_LEAD_BYTES..],
            &pcm[..SPEECH_CHECK_WINDOW_BYTES]
        );
        // The next window starts one second into the one before it, so a word
        // on the seam is whole in one of them.
        let second = windows.next().unwrap();
        assert_eq!(
            &second[SPEECH_CHECK_LEAD_BYTES..],
            &pcm[SPEECH_CHECK_STEP_BYTES..SPEECH_CHECK_STEP_BYTES + SPEECH_CHECK_WINDOW_BYTES]
        );
        assert_eq!(
            &first[..SPEECH_CHECK_LEAD_BYTES],
            &second[..SPEECH_CHECK_LEAD_BYTES]
        );
        assert_eq!(first[..SPEECH_CHECK_LEAD_BYTES].iter().sum::<u8>(), 0);
        assert_eq!(windows.count(), 1);

        // One short clip is one window; the longest clip still gets whole windows.
        assert_eq!(speech_check_windows(&seconds_of_audio(1)).count(), 1);
        assert_eq!(speech_check_windows(&seconds_of_audio(120)).count(), 5);
        assert_eq!(speech_check_windows(&[]).count(), 0);
    }

    #[tokio::test]
    async fn one_deadline_covers_the_whole_speech_check() {
        // The windows of a long take share the limit instead of getting it each.
        let started = Instant::now();
        let budget = SpeechCheckBudget::starting_at(started, Duration::from_secs(2)).unwrap();
        let clock = std::cell::Cell::new(started);
        let mut limits = Vec::new();
        let mut now = || clock.get();
        let answer = speech_in_windows(
            &seconds_of_audio(110),
            budget,
            &mut now,
            |_window, timeout| {
                limits.push(timeout);
                clock.set(clock.get() + Duration::from_millis(900));
                async { Ok(0.0) }
            },
        )
        .await;
        assert!(matches!(answer, Err(HermesError::Timeout(_))), "{answer:?}");
        // Four windows of 0.9 s do not fit in 2 s: the fourth gets no time at all.
        assert_eq!(
            limits,
            [
                Duration::from_millis(2_000),
                Duration::from_millis(1_100),
                Duration::from_millis(200)
            ]
        );
        // Speech in any window ends the check early.
        let budget = SpeechCheckBudget::starting_at(clock.get(), Duration::from_secs(2)).unwrap();
        let mut asked = 0;
        let heard = speech_in_windows(
            &seconds_of_audio(110),
            budget,
            &mut now,
            |_window, _left| {
                asked += 1;
                let seconds = f64::from(asked == 2);
                async move { Ok(seconds) }
            },
        )
        .await
        .unwrap();
        assert!(heard);
        assert_eq!(asked, 2);
    }

    #[test]
    fn a_malformed_detector_answer_never_reads_as_silence() {
        assert_eq!(
            detected_speech_seconds(&serde_json::json!({"speech": 0.0})).unwrap(),
            0.0
        );
        assert_eq!(
            detected_speech_seconds(&serde_json::json!({"speech": 0.6})).unwrap(),
            0.6
        );
        assert_eq!(
            detected_speech_seconds(&serde_json::json!({"speech": "0.6"})).unwrap(),
            0.6
        );
        for malformed in [
            serde_json::json!({"language": "en"}),
            serde_json::json!({"speech": "quiet"}),
            serde_json::json!({"speech": null}),
            serde_json::json!({"speech": -1.0}),
            serde_json::json!({"speech": true}),
            serde_json::json!({}),
        ] {
            assert!(detected_speech_seconds(&malformed).is_err(), "{malformed}");
        }
    }

    #[test]
    fn live_samples_are_read_only_when_whole() {
        assert_eq!(
            pcm16_samples(&[0x01, 0x00, 0xFF, 0xFF]).unwrap(),
            [1_i16, -1]
        );
        assert_eq!(pcm16_samples(&[]).unwrap(), Vec::<i16>::new());
        assert_eq!(pcm16_samples(&[0x01]), None);
    }

    #[test]
    fn hands_free_gate_asks_only_where_no_engine_checks_speech_itself() {
        let settings = SttSettings::default();
        // TinyASR runs the voice detector itself, so nothing is asked.
        assert!(!settings.hands_free_speech_checked("local", None, None));
        // A cloud-only name cannot run locally and falls back to TinyASR.
        assert!(!settings.hands_free_speech_checked("local", Some("whisper-1"), None));
        // A Whisper size the caller named, or a language TinyASR cannot write,
        // sends the clip to Whisper, which has no detector.
        assert!(settings.hands_free_speech_checked("local", Some("base"), None));
        assert!(settings.hands_free_speech_checked("local", None, Some("ca")));
        assert!(!settings.hands_free_speech_checked("local", Some("  "), None));
        // Cloud engines are always asked; a profile with no provider never is.
        for provider in ["groq", "openai", "local_command"] {
            assert!(
                settings.hands_free_speech_checked(provider, None, None),
                "{provider}"
            );
        }
        assert!(!settings.hands_free_speech_checked("none", None, None));

        let chosen_whisper = SttSettings {
            local_model: Some("small".to_owned()),
            ..SttSettings::default()
        };
        assert!(chosen_whisper.hands_free_speech_checked("local", None, None));
        // A language TinyASR cannot write leaves it for Whisper, and a script
        // the tag names keeps the clip on TinyASR.
        let catalan = SttSettings {
            language: Some("ca".to_owned()),
            ..SttSettings::default()
        };
        assert!(catalan.hands_free_speech_checked("local", None, None));
        let regional = SttSettings {
            local_language: Some("zh-Hans-HK".to_owned()),
            ..SttSettings::default()
        };
        assert!(!regional.hands_free_speech_checked("local", None, None));
    }

    #[cfg(unix)]
    fn speech_engine(directory: &Path, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt as _;

        let engine = directory.join("hermes-asr");
        std::fs::write(&engine, format!("#!/bin/sh\n{body}\n")).unwrap();
        let mut permissions = std::fs::metadata(&engine).unwrap().permissions();
        permissions.set_mode(0o700);
        std::fs::set_permissions(&engine, permissions).unwrap();
        engine
    }

    #[cfg(unix)]
    fn speech_models(directory: &Path) {
        for name in [TINYASR_LID_FILE, TINYASR_VAD_FILE] {
            std::fs::write(directory.join(name), b"model").unwrap();
        }
    }

    #[cfg(unix)]
    async fn speech_answer(root: &Path, body: &str, wav: &[u8]) -> SpeechPresence {
        let engine = speech_engine(root, body);
        let provider = TinyAsrProvider::new(engine, root);
        provider
            .speech_in_within(wav, AudioFormat::Wav, Duration::from_secs(60))
            .await
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn speech_check_answers_from_the_detector_and_never_guesses() {
        const SILENT: &str =
            "cat >/dev/null\nprintf '%s' '{\"language\":\"en\",\"p\":1.0,\"speech\":0.0}'";
        const SPOKEN: &str =
            "cat >/dev/null\nprintf '%s' '{\"language\":\"en\",\"p\":1.0,\"speech\":0.6}'";
        let directory = tempfile::tempdir().unwrap();
        speech_models(directory.path());
        let wav = crate::audio::build_wav_pcm16(&vec![1_200_i16; 16_000], 16_000, 1).unwrap();
        let root = directory.path();
        assert_eq!(
            speech_answer(root, SILENT, &wav).await,
            SpeechPresence::Silence
        );
        assert_eq!(
            speech_answer(root, SPOKEN, &wav).await,
            SpeechPresence::Speech
        );
        // Anything that is not a clear answer from the detector leaves the clip alone.
        for failed in [
            "cat >/dev/null\nprintf 'not json'",
            "cat >/dev/null\nprintf '%s' '{\"language\":\"en\"}'",
            "exit 3",
        ] {
            assert_eq!(
                speech_answer(root, failed, &wav).await,
                SpeechPresence::Unknown,
                "{failed}"
            );
        }
        // No detector on this machine.
        let absent = TinyAsrProvider::new(directory.path().join("absent"), directory.path());
        assert_eq!(
            absent.speech_in(&wav, AudioFormat::Wav).await,
            SpeechPresence::Unknown
        );
        // No detector models: the check fetches nothing, so they are still missing.
        let bare = tempfile::tempdir().unwrap();
        let engine = speech_engine(bare.path(), SILENT);
        let provider = TinyAsrProvider::new(engine, bare.path());
        assert_eq!(
            provider.speech_in(&wav, AudioFormat::Wav).await,
            SpeechPresence::Unknown
        );
        let left = std::fs::read_dir(bare.path()).unwrap().count();
        assert_eq!(left, 1, "the check must not download anything");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn speech_check_leaves_clips_it_cannot_read_alone() {
        let directory = tempfile::tempdir().unwrap();
        speech_models(directory.path());
        // The detector records the size of every window it is asked about.
        let runs = directory.path().join("runs");
        let body = format!(
            "cat | wc -c >> '{}'\nprintf '%s' '{{\"language\":\"en\",\"speech\":0.0}}'",
            runs.display()
        );
        let engine = speech_engine(directory.path(), &body);
        let provider = TinyAsrProvider::new(engine, directory.path());
        let limit = Duration::from_secs(60);

        // Empty, over-long, and unreadable clips are never asked about.
        let nothing: Vec<u8> = Vec::new();
        let empty = crate::audio::build_wav_pcm16(&[], 16_000, 1).unwrap();
        let long = crate::audio::build_wav_pcm16(&vec![0_i16; 16_000 * 121], 16_000, 1).unwrap();
        for clip in [
            (nothing.as_slice(), AudioFormat::Wav),
            (empty.as_slice(), AudioFormat::Wav),
            (long.as_slice(), AudioFormat::Wav),
            (b"not audio".as_slice(), AudioFormat::Mp3),
        ] {
            assert_eq!(
                provider.speech_in_within(clip.0, clip.1, limit).await,
                SpeechPresence::Unknown
            );
        }
        assert_eq!(std::fs::read(&runs).ok(), None);

        // A 110-second take is read in four overlapping windows.
        let take = crate::audio::build_wav_pcm16(&vec![0_i16; 16_000 * 110], 16_000, 1).unwrap();
        assert_eq!(
            provider
                .speech_in_within(&take, AudioFormat::Wav, limit)
                .await,
            SpeechPresence::Silence
        );
        let sizes: Vec<usize> = std::fs::read_to_string(&runs)
            .unwrap()
            .lines()
            .map(|line| line.trim().parse().unwrap())
            .collect();
        let full = SPEECH_CHECK_LEAD_BYTES + SPEECH_CHECK_WINDOW_BYTES;
        let last = SPEECH_CHECK_LEAD_BYTES + 26 * TINYASR_PCM_BYTES_PER_SECOND;
        assert_eq!(sizes, [full, full, full, last]);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn live_samples_get_the_answer_their_clip_gets() {
        const SILENT: &str = "cat >/dev/null\nprintf '%s' '{\"language\":\"en\",\"speech\":0.0}'";
        let directory = tempfile::tempdir().unwrap();
        speech_models(directory.path());
        let engine = speech_engine(directory.path(), SILENT);
        let provider = TinyAsrProvider::new(engine, directory.path());
        let wav = crate::audio::build_wav_pcm16(&[0_i16; 1_600], 16_000, 1).unwrap();
        let pcm = &wav[crate::audio::WAV_HEADER_BYTES..];
        assert_eq!(
            provider.speech_in_pcm(pcm, 16_000).await,
            SpeechPresence::Silence
        );
        // A half sample at the end, or a rate that cannot be framed, is not read.
        let mut odd = pcm.to_vec();
        odd.push(0);
        assert_eq!(
            provider.speech_in_pcm(&odd, 16_000).await,
            SpeechPresence::Unknown
        );
        assert_eq!(
            provider.speech_in_pcm(pcm, 0).await,
            SpeechPresence::Unknown
        );
    }

    #[test]
    fn tinyasr_ffmpeg_uses_an_existing_managed_copy_without_installing() {
        let directory = tempfile::tempdir().unwrap();
        let managed = directory.path().join("managed-ffmpeg");
        std::fs::write(&managed, b"binary").unwrap();
        let installed = std::cell::Cell::new(false);

        let resolved = resolve_ffmpeg_executable(
            None,
            Some(managed.as_path()),
            || None,
            || {
                installed.set(true);
                Some(directory.path().join("installed-ffmpeg"))
            },
            false,
        )
        .unwrap();

        assert_eq!(resolved, managed);
        assert!(
            !installed.get(),
            "a downloads-off lookup must never install ffmpeg"
        );
    }

    #[test]
    fn tinyasr_ffmpeg_installs_only_when_downloads_are_allowed() {
        let directory = tempfile::tempdir().unwrap();
        let installed = std::cell::Cell::new(false);
        let candidate = directory.path().join("installed-ffmpeg");

        let resolved = resolve_ffmpeg_executable(
            None,
            None,
            || None,
            || {
                installed.set(true);
                Some(candidate.clone())
            },
            true,
        )
        .unwrap();

        assert_eq!(resolved, candidate);
        assert!(installed.get(), "an explicit install request may fetch one");
    }

    #[test]
    fn tinyasr_ffmpeg_prefers_an_explicit_path_and_fails_closed() {
        let directory = tempfile::tempdir().unwrap();
        let explicit = directory.path().join("explicit-ffmpeg");
        std::fs::write(&explicit, b"binary").unwrap();
        let from_path = directory.path().join("path-ffmpeg");
        let resolved = resolve_ffmpeg_executable(
            Some(explicit.as_path()),
            None,
            || Some(from_path.clone()),
            || None,
            true,
        )
        .unwrap();
        assert_eq!(resolved, explicit);

        let error = resolve_ffmpeg_executable(None, None, || None, || None, false).unwrap_err();
        assert!(error.to_string().contains("ffmpeg is needed"), "{error}");
    }

    #[test]
    fn tinyasr_ffmpeg_missing_explicit_path_never_falls_back() {
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("not-installed-ffmpeg");
        let from_path = directory.path().join("path-ffmpeg");
        let managed = directory.path().join("managed-ffmpeg");
        std::fs::write(&managed, b"binary").unwrap();
        let installed = std::cell::Cell::new(false);

        let error = resolve_ffmpeg_executable(
            Some(missing.as_path()),
            Some(managed.as_path()),
            || Some(from_path.clone()),
            || {
                installed.set(true);
                Some(directory.path().join("installed-ffmpeg"))
            },
            true,
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("not-installed-ffmpeg"),
            "{error}"
        );
        assert!(
            !installed.get(),
            "a pinned but missing override must not fetch anything"
        );
        // A path that exists but is a directory is equally refused.
        let error = resolve_ffmpeg_executable(
            Some(directory.path()),
            None,
            || Some(from_path),
            || None,
            true,
        )
        .unwrap_err();
        assert!(error.to_string().contains("not a regular file"), "{error}");
    }

    #[test]
    fn tinyasr_ffmpeg_invalid_env_override_never_falls_back_to_path() {
        let directory = tempfile::tempdir().unwrap();
        let from_path = directory.path().join("ffmpeg");
        std::fs::write(&from_path, b"binary").unwrap();
        let path = std::env::join_paths([directory.path()]).unwrap();

        // Without an override, or with an empty one, the PATH lookup answers.
        assert_eq!(
            find_ffmpeg_binary_in(None, Some(path.clone())),
            Some(from_path.clone())
        );
        assert_eq!(
            find_ffmpeg_binary_in(Some(OsString::new()), Some(path.clone())),
            Some(from_path.clone())
        );
        // A valid override wins over PATH.
        let pinned = directory.path().join("pinned-ffmpeg");
        std::fs::write(&pinned, b"binary").unwrap();
        assert_eq!(
            find_ffmpeg_binary_in(Some(pinned.clone().into_os_string()), Some(path.clone())),
            Some(pinned)
        );
        // A set override naming no regular file answers None beside a PATH
        // that could have answered instead.
        let missing = directory.path().join("missing-ffmpeg");
        assert_eq!(
            find_ffmpeg_binary_in(Some(missing.into_os_string()), Some(path.clone())),
            None
        );
        // A directory is not a regular file either.
        assert_eq!(
            find_ffmpeg_binary_in(
                Some(directory.path().as_os_str().to_os_string()),
                Some(path)
            ),
            None
        );
    }

    #[test]
    fn tinyasr_ffmpeg_env_override_is_pinned_and_fails_closed() {
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("not-installed-env-ffmpeg");
        // An unset and an empty override pin nothing.
        assert_eq!(pinned_ffmpeg(None, None), None);
        assert_eq!(pinned_ffmpeg(None, Some(OsString::new())), None);
        // A set override is pinned exactly as named, even when it is missing.
        assert_eq!(
            pinned_ffmpeg(None, Some(missing.clone().into_os_string())),
            Some(missing.clone())
        );
        // A configured path wins over the environment.
        let configured = directory.path().join("configured-ffmpeg");
        assert_eq!(
            pinned_ffmpeg(
                Some(configured.as_path()),
                Some(missing.clone().into_os_string())
            ),
            Some(configured)
        );

        // The pinned override then fails closed through the resolver: no PATH,
        // no managed copy, and no install.
        let from_path = directory.path().join("path-ffmpeg");
        let managed = directory.path().join("managed-ffmpeg");
        std::fs::write(&managed, b"binary").unwrap();
        let installed = std::cell::Cell::new(false);
        let error = resolve_ffmpeg_executable(
            pinned_ffmpeg(None, Some(missing.clone().into_os_string())).as_deref(),
            Some(managed.as_path()),
            || Some(from_path.clone()),
            || {
                installed.set(true);
                Some(directory.path().join("installed-ffmpeg"))
            },
            true,
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("not-installed-env-ffmpeg"),
            "{error}"
        );
        assert!(error.to_string().contains("not a regular file"), "{error}");
        assert!(
            !installed.get(),
            "a pinned but missing override must not fetch anything"
        );
    }

    fn words(entries: &[&str]) -> Vec<String> {
        entries.iter().map(|entry| (*entry).to_owned()).collect()
    }

    #[test]
    fn openai_itself_is_served_a_model_openai_serves() {
        for base_url in [
            None,
            Some(""),
            Some("   "),
            Some("https://api.openai.com/v1"),
            Some("api.openai.com"),
            Some("https://eu.api.openai.com/v1"),
        ] {
            assert_eq!(
                resolve_served_stt_model("openai", "whisper-large-v3", base_url, false),
                "whisper-1",
                "{base_url:?}"
            );
            assert_eq!(
                resolve_served_stt_model("openai", "distil-whisper-large-v3-en", base_url, false),
                "whisper-1",
                "{base_url:?}"
            );
            assert_eq!(
                resolve_served_stt_model("openai", "gpt-4o-mini-transcribe", base_url, false),
                "gpt-4o-mini-transcribe",
                "{base_url:?}"
            );
        }
        // The Nous gateway passes the speech on to OpenAI.
        assert_eq!(
            resolve_served_stt_model(
                "openai",
                "whisper-large-v3",
                Some("https://gateway.example.invalid/openai-audio/v1"),
                true
            ),
            "whisper-1"
        );
    }

    #[test]
    fn a_self_hosted_openai_compatible_server_serves_the_name_it_is_given() {
        for self_hosted in [
            "http://127.0.0.1:8000/v1",
            "https://speech.example.invalid/v1",
        ] {
            assert_eq!(
                resolve_served_stt_model("openai", "whisper-large-v3", Some(self_hosted), false),
                "whisper-large-v3",
                "{self_hosted}"
            );
            assert_eq!(
                resolve_served_stt_model(
                    "openai",
                    "distil-whisper-large-v3-en",
                    Some(self_hosted),
                    false
                ),
                "distil-whisper-large-v3-en",
                "{self_hosted}"
            );
        }
        // A host that merely looks like OpenAI's is somebody else's server.
        for lookalike in [
            "https://api.openai.com.evil.example/v1",
            "https://evil.example/api.openai.com/v1",
            "https://notapi.openai.com/v1",
        ] {
            assert_eq!(
                resolve_served_stt_model("openai", "whisper-large-v3", Some(lookalike), false),
                "whisper-large-v3",
                "{lookalike}"
            );
        }
    }

    #[test]
    fn groq_is_served_a_model_groq_serves_even_behind_a_proxy() {
        for base_url in [
            None,
            Some("https://api.groq.com/openai/v1"),
            Some("https://proxy.example.invalid/v1"),
        ] {
            for foreign in [
                "whisper-1",
                "gpt-4o-mini-transcribe",
                "gpt-4o-transcribe",
                "gpt-4o-transcribe-diarize",
                "gpt-transcribe",
                "distil-whisper-large-v3-en",
            ] {
                assert_eq!(
                    resolve_served_stt_model("groq", foreign, base_url, false),
                    "whisper-large-v3-turbo",
                    "{foreign} {base_url:?}"
                );
            }
            // The models Groq serves stay.
            assert_eq!(
                resolve_served_stt_model("groq", "whisper-large-v3", base_url, false),
                "whisper-large-v3",
                "{base_url:?}"
            );
        }
    }

    #[test]
    fn another_provider_and_an_unset_model_are_served_as_configured() {
        let deepinfra = Some("https://api.deepinfra.example.invalid/v1");
        // Another provider is never second-guessed, gateway or not.
        assert_eq!(
            resolve_served_stt_model("deepinfra", "whisper-large-v3", deepinfra, true),
            "whisper-large-v3"
        );
        assert_eq!(
            resolve_served_stt_model("mistral", "whisper-1", None, false),
            "whisper-1"
        );
        assert_eq!(
            resolve_served_stt_model("deepinfra", "distil-whisper-large-v3-en", None, false),
            "distil-whisper-large-v3-en"
        );
        // A model that was not configured is the vendor's own default.
        assert_eq!(
            resolve_served_stt_model("groq", "  ", None, false),
            "whisper-large-v3-turbo"
        );
        assert_eq!(
            resolve_served_stt_model("openai", "", Some("http://127.0.0.1:8000/v1"), false),
            "whisper-1"
        );
        assert_eq!(resolve_served_stt_model("deepinfra", " ", None, false), "");
        // Names are matched without regard to case or surrounding space.
        assert_eq!(
            resolve_served_stt_model("groq", " Whisper-1 ", None, false),
            "whisper-large-v3-turbo"
        );
        assert_eq!(
            resolve_served_stt_model(
                " OpenAI ",
                " Whisper-Large-V3-Turbo ",
                Some("https://api.openai.com/v1"),
                false
            ),
            "whisper-1"
        );
    }

    #[test]
    fn a_mistral_vocabulary_is_split_into_single_tokens() {
        let configured = words(&["Le Jockey Tricolore", "Soundboks", "Paris,France"]);
        let resolved = resolve_mistral_context_bias(Some(&configured), None);
        assert_eq!(
            resolved.tokens,
            words(&["Le", "Jockey", "Tricolore", "Soundboks", "Paris", "France"])
        );
        assert_eq!(
            resolved.split_multi_token_entries,
            words(&["Le Jockey Tricolore", "Paris,France"])
        );
    }

    #[test]
    fn a_split_vocabulary_entry_is_reported_once_in_the_order_written() {
        let configured = words(&[
            "Paris,France",
            "Le\u{3000}Jockey",
            "Paris,France",
            "Le Jockey",
            "Soundboks",
            ",,",
            " ",
        ]);
        let resolved = resolve_mistral_context_bias(Some(&configured), None);
        // Every token is kept, a repeated one too, and a comma or any kind of
        // whitespace splits an entry.
        assert_eq!(
            resolved.tokens,
            words(&[
                "Paris",
                "France",
                "Le",
                "Jockey",
                "Paris",
                "France",
                "Le",
                "Jockey",
                "Soundboks",
            ])
        );
        assert_eq!(
            resolved.split_multi_token_entries,
            words(&["Paris,France", "Le\u{3000}Jockey", "Le Jockey"])
        );
    }

    #[test]
    fn the_mistral_section_wins_over_the_shared_stt_section() {
        let global = words(&["LJT"]);
        let mistral = words(&["Soundboks"]);
        let resolved = resolve_mistral_context_bias(Some(&mistral), Some(&global));
        assert_eq!(resolved.tokens, ["Soundboks"]);
        assert_eq!(resolved.split_multi_token_entries, Vec::<String>::new());
        // The shared list is used when the mistral one is absent or names
        // nothing.
        let shared = resolve_mistral_context_bias(None, Some(&global));
        assert_eq!(shared.tokens, ["LJT"]);
        let blank = words(&[" , ", ""]);
        assert_eq!(
            resolve_mistral_context_bias(Some(&blank), Some(&global)).tokens,
            ["LJT"]
        );
        let empty: [String; 0] = [];
        assert_eq!(
            resolve_mistral_context_bias(Some(&empty), Some(&global)).tokens,
            ["LJT"]
        );
        assert_eq!(
            resolve_mistral_context_bias(Some(&empty), None),
            ResolvedMistralContextBias {
                tokens: Vec::new(),
                split_multi_token_entries: Vec::new(),
            }
        );
    }

    #[test]
    fn only_a_bad_request_or_a_named_vocabulary_is_worth_a_retry() {
        for (status, message) in [
            (Some(400_u16), ""),
            (None, "{\"message\": \"Context bias rejected\"}"),
            (None, "the Context_Bias field is too long"),
            (None, "API error occurred: Status 400."),
        ] {
            assert!(
                may_be_mistral_context_bias_rejection(status, message),
                "{message}"
            );
        }
        for (status, message) in [
            (Some(500_u16), "internal error"),
            (Some(502_u16), "bad gateway"),
            (Some(503_u16), "upstream down"),
            (Some(401_u16), "unauthorized"),
            (Some(404_u16), "not found"),
            (None, "request timed out"),
            (None, "connection reset by peer"),
            (None, "API error occurred: Status 404."),
        ] {
            assert!(
                !may_be_mistral_context_bias_rejection(status, message),
                "{message}"
            );
        }
    }

    #[test]
    fn a_vocabulary_the_api_accepts_is_sent_once() {
        let calls = std::cell::Cell::new(0_u32);
        let outcome = run_mistral_stt_with_bias_fallback::<String, &str, _>(
            &words(&["Soundboks", "Connemara"]),
            |bias| {
                calls.set(calls.get() + 1);
                assert_eq!(bias.len(), 2);
                Ok("bonjour".to_owned())
            },
        );
        assert_eq!(calls.get(), 1);
        assert_eq!(
            outcome,
            MistralSttAttemptOutcome::Transcribed {
                value: "bonjour".to_owned(),
                active_bias_terms: 2,
                earned_vocabulary_rejection_warning: false,
            }
        );
    }

    #[test]
    fn a_split_vocabulary_reaches_the_request_as_its_tokens() {
        let resolved =
            resolve_mistral_context_bias(Some(&words(&["Le Jockey Tricolore", "Soundboks"])), None);
        let sent = std::cell::RefCell::new(Vec::new());
        let outcome =
            run_mistral_stt_with_bias_fallback::<String, &str, _>(&resolved.tokens, |bias| {
                sent.borrow_mut().push(bias.to_vec());
                Ok("bonjour".to_owned())
            });
        assert_eq!(
            *sent.borrow(),
            vec![words(&["Le", "Jockey", "Tricolore", "Soundboks"])]
        );
        assert_eq!(
            outcome,
            MistralSttAttemptOutcome::Transcribed {
                value: "bonjour".to_owned(),
                active_bias_terms: 4,
                earned_vocabulary_rejection_warning: false,
            }
        );
    }

    #[test]
    fn a_refused_vocabulary_costs_a_retry_not_the_transcription() {
        let tokens = words(&["Soundboks"]);
        let attempts = std::cell::RefCell::new(Vec::new());
        let outcome = run_mistral_stt_with_bias_fallback::<String, &str, _>(&tokens, |bias| {
            attempts.borrow_mut().push(bias.to_vec());
            if bias.is_empty() {
                Ok("bonjour".to_owned())
            } else {
                let refused = "API error occurred: Status 400. Body: {\"message\": \"Context bias rejected\"}";
                Err((Some(400_u16), refused.to_owned(), "context bias rejected"))
            }
        });
        // The retry carried no vocabulary, and its success is what earns the
        // warning about the configured vocabulary.
        assert_eq!(
            *attempts.borrow(),
            vec![tokens.clone(), Vec::<String>::new()]
        );
        assert_eq!(
            outcome,
            MistralSttAttemptOutcome::Transcribed {
                value: "bonjour".to_owned(),
                active_bias_terms: 0,
                earned_vocabulary_rejection_warning: true,
            }
        );
    }

    #[test]
    fn an_unrelated_failure_is_not_blamed_on_the_vocabulary() {
        let calls = std::cell::Cell::new(0_u32);
        let outcome =
            run_mistral_stt_with_bias_fallback::<String, &str, _>(&words(&["Soundboks"]), |bias| {
                calls.set(calls.get() + 1);
                let cause = if bias.is_empty() {
                    "the retry failed too"
                } else {
                    "unknown model 'm'"
                };
                Err((
                    Some(400_u16),
                    "API error occurred: Status 400. Body: unknown model".to_owned(),
                    cause,
                ))
            });
        // A 400 still buys the retry, but with nothing to show that the
        // vocabulary is at fault, the first request's error is the one reported.
        assert_eq!(calls.get(), 2);
        assert_eq!(
            outcome,
            MistralSttAttemptOutcome::Failed("unknown model 'm'")
        );
    }

    #[test]
    fn an_outage_is_neither_retried_nor_blamed_on_the_vocabulary() {
        let calls = std::cell::Cell::new(0_u32);
        let outcome =
            run_mistral_stt_with_bias_fallback::<String, &str, _>(&words(&["LJT"]), |bias| {
                calls.set(calls.get() + 1);
                assert_eq!(bias.len(), 1);
                Err((
                    Some(503_u16),
                    "API error occurred: Status 503. Body: upstream down".to_owned(),
                    "upstream down",
                ))
            });
        assert_eq!(calls.get(), 1);
        assert_eq!(outcome, MistralSttAttemptOutcome::Failed("upstream down"));
        // Without a vocabulary there is nothing a retry could drop.
        let blank_calls = std::cell::Cell::new(0_u32);
        let blank = run_mistral_stt_with_bias_fallback::<String, &str, _>(&[], |_bias| {
            blank_calls.set(blank_calls.get() + 1);
            Err((Some(400_u16), "Status 400".to_owned(), "bad request"))
        });
        assert_eq!(blank_calls.get(), 1);
        assert_eq!(blank, MistralSttAttemptOutcome::Failed("bad request"));
    }
}
