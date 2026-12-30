//! Curated model metadata, provider presets, catalog lookup, and cost estimation.
#![forbid(unsafe_code)]

use hermes_core::TokenUsage;
use hermes_security::Redactor;

/// Default context window used when a model is not present in the catalog.
const DEFAULT_CONTEXT_WINDOW: usize = 128_000;

/// Exact curated model identifiers whose routes accept native video input.
///
/// The lookup is a positive exact match, never a substring test: a lookalike
/// such as `custom/not-gemini` must not inherit Gemini's modality metadata.
/// Each entry is the bare model identifier; a provider-qualified spelling is
/// reduced to its final segment before comparison. Operators can still
/// declare a custom model as video-capable through the native video route
/// override.
const VIDEO_INPUT_MODEL_IDS: &[&str] = &[
    "gemini-2.0-flash",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-3",
    "gemini-3-flash",
    "gemini-3-pro",
    "glm-4.5v",
    "glm-4.6v",
    "glm-4v",
    "glm-4v-plus",
    "kimi-vl",
    "kimi-vl-a3b-instruct",
    "kimi-vl-a3b-thinking",
    "mimo-vl",
    "mimo-vl-7b-rl",
    "qwen-video",
    "qwen-vl-max",
    "qwen-vl-plus",
    "qwen2.5-vl-72b-instruct",
    "qwen3-vl",
    "qwen3-vl-plus",
];

/// Model identifier prefixes whose routes accept native raster-image input.
///
/// The lookup reduces a provider-qualified identifier to its final segment and
/// requires a prefix match, so `anthropic/claude-sonnet-4` inherits Claude's
/// vision capability while `custom/not-claude` never does. Positive entries are
/// checked before text-only entries, so a family such as `llama-4-` stays
/// vision-capable without weakening the `llama-3.3` text-only verdict. A
/// specific positive entry also outranks a broader text-only one:
/// `deepseek-v4.1-flash` reads images although `deepseek-v4` is text-only, and
/// `kimi-k3` and `kimi-k2.5` although `kimi-k2` is.
const IMAGE_INPUT_MODEL_PREFIXES: &[&str] = &[
    "claude-",
    "chatgpt-4o",
    "gpt-4o",
    "gpt-4.1",
    "gpt-4-turbo",
    "gpt-5",
    "o1",
    "o3",
    "o4-",
    "gemini-",
    "gemma-3",
    "gemma-4",
    "grok-2-vision",
    "grok-3",
    "grok-4",
    "grok-vision",
    "qwen-vl",
    "qwen2-vl",
    "qwen2.5-vl",
    "qwen3-vl",
    "qwen2.5-omni",
    "qwen3-omni",
    "llava",
    "bakllava",
    "pixtral",
    "internvl",
    "minicpm-v",
    "molmo",
    "idefics",
    "phi-3.5-vision",
    "phi-4-multimodal",
    "glm-4v",
    "glm-4.1v",
    "glm-4.5v",
    "glm-4.6v",
    "kimi-k2.5",
    "kimi-k3",
    "kimi-vl",
    "mimo-vl",
    "deepseek-v4.1-flash",
    "deepseek-vl",
    "llama-3.2-11b-vision",
    "llama-3.2-90b-vision",
    "llama-4-",
    "mistral-small-3",
    "mistral-medium-3",
    "nova-",
    "step-1v",
    "yi-vision",
    "dots-vision",
];

/// Model identifier prefixes that are known to reject native raster-image input.
///
/// These models are routinely offered by approved multi-model providers such as
/// OpenRouter and Nous Portal, so the provider allowlist alone can never prove
/// that a route accepts pixels. A text-only verdict here always wins once no
/// positive entry matched.
const TEXT_ONLY_IMAGE_MODEL_PREFIXES: &[&str] = &[
    "command-r",
    "deepseek-chat",
    "deepseek-coder",
    "deepseek-reasoner",
    "deepseek-v3",
    "deepseek-v4",
    "falcon",
    "gemma-2",
    "glm-4.5-air",
    "glm-4.5",
    "glm-4.6",
    "gpt-3.5",
    "hermes-2",
    "hermes-3",
    "hermes-4",
    "jamba",
    "kimi-k1",
    "kimi-k2",
    "llama-2",
    "llama-3-",
    "llama-3.1",
    "llama-3.3",
    "llama3",
    "mimo-v2",
    "minimax-m1",
    "minimax-text",
    "mistral-7b",
    "mistral-large",
    "mixtral",
    "olmo",
    "phi-3-mini",
    "phi-4",
    "qwen-plus",
    "qwen-turbo",
    "qwen-max",
    "qwen2.5-72b",
    "qwen2.5-coder",
    "qwen3-32b",
    "qwen3-235b",
    "qwen3-coder",
    "stablelm",
    "vicuna",
    "wizardlm",
    "zephyr",
];

/// Resolve native raster-image capability for a provider/model pair.
///
/// `Some(true)` means the model is known to accept native image input,
/// `Some(false)` means it is known to reject it, and `None` means the curated
/// catalog has no verdict. Callers fail closed on `None`.
#[must_use]
pub fn model_supports_image_input(provider: &str, model: &str) -> Option<bool> {
    let provider = provider.trim().to_ascii_lowercase();
    let model = model.trim().to_ascii_lowercase();
    let model = model.rsplit('/').next().unwrap_or(model.as_str());
    // Xiaomi MiMo rejects list-type tool content even where the model reads
    // images, so the route never receives native tool images.
    if provider == "xiaomi" || (model.starts_with("mimo-") && !model.starts_with("mimo-vl")) {
        return Some(false);
    }
    if IMAGE_INPUT_MODEL_PREFIXES
        .iter()
        .any(|prefix| model.starts_with(*prefix))
    {
        return Some(true);
    }
    if TEXT_ONLY_IMAGE_MODEL_PREFIXES
        .iter()
        .any(|prefix| model.starts_with(*prefix))
    {
        return Some(false);
    }
    None
}

/// Providers whose curated chat models are known to reject `video_url` input.
const TEXT_IMAGE_ONLY_VIDEO_PROVIDERS: &[&str] = &[
    "anthropic",
    "deepseek",
    "fireworks",
    "groq",
    "openai",
    "openai-codex",
];

/// Resolve native video capability for a provider/model pair.
///
/// `Some(true)` means the route is known to accept `video_url` input,
/// `Some(false)` means it is known not to, and `None` means the curated
/// catalog has no verdict. Callers fail closed on `None`.
#[must_use]
pub fn model_supports_video_input(provider: &str, model: &str) -> Option<bool> {
    let provider = provider.trim().to_ascii_lowercase();
    if TEXT_IMAGE_ONLY_VIDEO_PROVIDERS.contains(&provider.as_str()) {
        return Some(false);
    }
    let model = model.trim().to_ascii_lowercase();
    let model = model.rsplit('/').next().unwrap_or(model.as_str());
    if VIDEO_INPUT_MODEL_IDS.contains(&model) {
        Some(true)
    } else {
        None
    }
}

/// Static metadata for a model available through a configured provider.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    /// Provider-specific model identifier.
    pub id: String,
    /// Stable provider identifier such as `openai`, `ollama`, or `vllm`.
    pub provider: String,
    /// Human-readable label suitable for menus and status displays.
    pub display_name: String,
    /// Maximum input context size in tokens.
    pub context_window: usize,
    /// Maximum number of completion tokens the model can emit.
    pub max_output_tokens: usize,
    /// Whether the model accepts tool/function definitions.
    pub supports_tools: bool,
    /// Whether the model exposes a reasoning or thinking channel.
    pub supports_reasoning: bool,
    /// Input cost in US dollars per million tokens.
    pub input_cost_per_mtok: f64,
    /// Output cost in US dollars per million tokens.
    pub output_cost_per_mtok: f64,
}

impl ModelInfo {
    /// Whether the curated catalog records native video input for this model.
    #[must_use]
    pub fn supports_video_input(&self) -> bool {
        model_supports_video_input(&self.provider, &self.id) == Some(true)
    }

    /// Whether the curated catalog records native raster-image input.
    #[must_use]
    pub fn supports_image_input(&self) -> bool {
        model_supports_image_input(&self.provider, &self.id) == Some(true)
    }
}

/// In-memory catalog of curated model metadata.
#[derive(Debug, Clone)]
pub struct ModelCatalog {
    /// Models in display preference order.
    models: Vec<ModelInfo>,
}

/// The final `/`-separated slug of a model identifier, or `None` when it is empty.
///
/// A provider-qualified identifier such as `relay/kimi-k3.1-pro` reduces to
/// `kimi-k3.1-pro`. An identifier with nothing after its last slash has no
/// slug to compare, so a lookup built on it never matches.
fn final_model_slug(model_id: &str) -> Option<&str> {
    let slug = model_id
        .trim()
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .trim();
    (!slug.is_empty()).then_some(slug)
}

/// Final slugs that name a route setting rather than a specific model.
///
/// The catalog carries them as `openrouter/auto` and `vllm/local`. A bare
/// `auto` or `local` is what a route sets to pick its own model, so a lookup
/// by slug must never resolve it to either entry and hand the route another
/// provider's limits and pricing.
const GENERIC_MODEL_SLUGS: [&str; 2] = ["auto", "local"];

impl ModelCatalog {
    /// Returns the process-wide curated catalog.
    pub fn shared() -> &'static Self {
        static CATALOG: std::sync::LazyLock<ModelCatalog> =
            std::sync::LazyLock::new(ModelCatalog::default_catalog);
        &CATALOG
    }

    /// Builds the curated catalog spanning hosted and local providers.
    #[allow(clippy::too_many_lines)]
    pub fn default_catalog() -> Self {
        Self {
            models: vec![
                ModelInfo {
                    id: "openrouter/auto".to_owned(),
                    provider: "openrouter".to_owned(),
                    display_name: "OpenRouter Auto".to_owned(),
                    context_window: 200_000,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "deepseek/deepseek-v4.1-flash-1214".to_owned(),
                    provider: "openrouter".to_owned(),
                    display_name: "DeepSeek V4.1 Flash 1214 (OpenRouter)".to_owned(),
                    context_window: 1_048_576,
                    max_output_tokens: 65_536,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "anthropic/claude-sonnet-4.5".to_owned(),
                    provider: "openrouter".to_owned(),
                    display_name: "Claude Sonnet 4.5 (OpenRouter)".to_owned(),
                    context_window: 200_000,
                    max_output_tokens: 64_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 3.0,
                    output_cost_per_mtok: 15.0,
                },
                ModelInfo {
                    id: "claude-opus-5-6".to_owned(),
                    provider: "anthropic".to_owned(),
                    display_name: "Claude Opus 5.6".to_owned(),
                    context_window: 1_000_000,
                    max_output_tokens: 128_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 4.0,
                    output_cost_per_mtok: 20.0,
                },
                ModelInfo {
                    id: "claude-sonnet-5-6".to_owned(),
                    provider: "anthropic".to_owned(),
                    display_name: "Claude Sonnet 5.6".to_owned(),
                    context_window: 1_000_000,
                    max_output_tokens: 128_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 2.0,
                    output_cost_per_mtok: 10.0,
                },
                ModelInfo {
                    id: "claude-opus-4-5".to_owned(),
                    provider: "anthropic".to_owned(),
                    display_name: "Claude Opus 4.5".to_owned(),
                    context_window: 200_000,
                    max_output_tokens: 64_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 5.0,
                    output_cost_per_mtok: 25.0,
                },
                ModelInfo {
                    id: "claude-opus-4-1".to_owned(),
                    provider: "anthropic".to_owned(),
                    display_name: "Claude Opus 4.1".to_owned(),
                    context_window: 200_000,
                    max_output_tokens: 32_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 15.0,
                    output_cost_per_mtok: 75.0,
                },
                ModelInfo {
                    id: "claude-sonnet-4-5".to_owned(),
                    provider: "anthropic".to_owned(),
                    display_name: "Claude Sonnet 4.5".to_owned(),
                    context_window: 200_000,
                    max_output_tokens: 64_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 3.0,
                    output_cost_per_mtok: 15.0,
                },
                ModelInfo {
                    id: "claude-haiku-4-5".to_owned(),
                    provider: "anthropic".to_owned(),
                    display_name: "Claude Haiku 4.5".to_owned(),
                    context_window: 200_000,
                    max_output_tokens: 64_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 1.0,
                    output_cost_per_mtok: 5.0,
                },
                ModelInfo {
                    id: "gpt-5.2".to_owned(),
                    provider: "openai".to_owned(),
                    display_name: "GPT-5.2".to_owned(),
                    context_window: 400_000,
                    max_output_tokens: 128_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 1.75,
                    output_cost_per_mtok: 14.0,
                },
                ModelInfo {
                    id: "gpt-5".to_owned(),
                    provider: "openai".to_owned(),
                    display_name: "GPT-5".to_owned(),
                    context_window: 400_000,
                    max_output_tokens: 128_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 1.25,
                    output_cost_per_mtok: 10.0,
                },
                ModelInfo {
                    id: "gpt-4.1".to_owned(),
                    provider: "openai".to_owned(),
                    display_name: "GPT-4.1".to_owned(),
                    context_window: 1_047_576,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 2.0,
                    output_cost_per_mtok: 8.0,
                },
                ModelInfo {
                    id: "gpt-4o".to_owned(),
                    provider: "openai".to_owned(),
                    display_name: "GPT-4o".to_owned(),
                    context_window: 128_000,
                    max_output_tokens: 16_384,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 2.5,
                    output_cost_per_mtok: 10.0,
                },
                ModelInfo {
                    id: "kimi-k2".to_owned(),
                    provider: "kimi".to_owned(),
                    display_name: "Kimi K2".to_owned(),
                    context_window: 262_144,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.6,
                    output_cost_per_mtok: 2.5,
                },
                ModelInfo {
                    id: "kimi-k2-thinking".to_owned(),
                    provider: "kimi".to_owned(),
                    display_name: "Kimi K2 Thinking".to_owned(),
                    context_window: 262_144,
                    max_output_tokens: 64_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.6,
                    output_cost_per_mtok: 2.5,
                },
                ModelInfo {
                    id: "moonshotai/Kimi-K3.1-Pro".to_owned(),
                    provider: "kimi".to_owned(),
                    display_name: "Kimi K3.1 Pro".to_owned(),
                    context_window: 1_048_576,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "deepseek-chat".to_owned(),
                    provider: "deepseek".to_owned(),
                    display_name: "DeepSeek Chat".to_owned(),
                    context_window: 128_000,
                    max_output_tokens: 8_192,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.28,
                    output_cost_per_mtok: 0.42,
                },
                ModelInfo {
                    id: "deepseek-reasoner".to_owned(),
                    provider: "deepseek".to_owned(),
                    display_name: "DeepSeek Reasoner".to_owned(),
                    context_window: 128_000,
                    max_output_tokens: 65_536,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.28,
                    output_cost_per_mtok: 0.42,
                },
                ModelInfo {
                    id: "deepseek-v3.2".to_owned(),
                    provider: "deepseek".to_owned(),
                    display_name: "DeepSeek V3.2".to_owned(),
                    context_window: 163_840,
                    max_output_tokens: 65_536,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.28,
                    output_cost_per_mtok: 0.42,
                },
                ModelInfo {
                    id: "deepseek-ai/DeepSeek-V4.1-Flash-1214".to_owned(),
                    provider: "deepseek".to_owned(),
                    display_name: "DeepSeek V4.1 Flash 1214".to_owned(),
                    context_window: 1_048_576,
                    max_output_tokens: 65_536,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "deepseek-ai/DeepSeek-V4.1-Flash-1017".to_owned(),
                    provider: "deepseek".to_owned(),
                    display_name: "DeepSeek V4.1 Flash 1017".to_owned(),
                    context_window: 1_048_576,
                    max_output_tokens: 65_536,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "glm-4.6".to_owned(),
                    provider: "glm".to_owned(),
                    display_name: "GLM-4.6".to_owned(),
                    context_window: 200_000,
                    max_output_tokens: 128_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.6,
                    output_cost_per_mtok: 2.2,
                },
                ModelInfo {
                    id: "glm-4.5-air".to_owned(),
                    provider: "glm".to_owned(),
                    display_name: "GLM-4.5 Air".to_owned(),
                    context_window: 128_000,
                    max_output_tokens: 96_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.2,
                    output_cost_per_mtok: 1.1,
                },
                ModelInfo {
                    id: "deepseek/deepseek-v4.1-flash-1214".to_owned(),
                    provider: "nous".to_owned(),
                    display_name: "DeepSeek V4.1 Flash 1214 (Nous)".to_owned(),
                    context_window: 1_048_576,
                    max_output_tokens: 65_536,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "nousresearch/hermes-4-405b".to_owned(),
                    provider: "nous".to_owned(),
                    display_name: "Nous Hermes 4 405B".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.9,
                    output_cost_per_mtok: 0.9,
                },
                ModelInfo {
                    id: "nousresearch/hermes-4-70b".to_owned(),
                    provider: "nous".to_owned(),
                    display_name: "Nous Hermes 4 70B".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.13,
                    output_cost_per_mtok: 0.4,
                },
                ModelInfo {
                    id: "grok-4".to_owned(),
                    provider: "xai".to_owned(),
                    display_name: "Grok 4".to_owned(),
                    context_window: 200_000,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "llama-3.3-70b-versatile".to_owned(),
                    provider: "groq".to_owned(),
                    display_name: "Llama 3.3 70B Versatile (Groq)".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "accounts/fireworks/models/deepseek-v3".to_owned(),
                    provider: "fireworks".to_owned(),
                    display_name: "DeepSeek V3 (Fireworks)".to_owned(),
                    context_window: 163_840,
                    max_output_tokens: 65_536,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "meta-llama/Llama-3.3-70B-Instruct".to_owned(),
                    provider: "deepinfra".to_owned(),
                    display_name: "Llama 3.3 70B Instruct (DeepInfra)".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 16_384,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "meta-llama/Llama-3.3-70B-Instruct-Turbo".to_owned(),
                    provider: "together".to_owned(),
                    display_name: "Llama 3.3 70B Instruct Turbo (Together)".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 16_384,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "Qwen/Qwen2.5-72B-Instruct".to_owned(),
                    provider: "huggingface".to_owned(),
                    display_name: "Qwen 2.5 72B Instruct (Hugging Face)".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 8_192,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "qwen-plus".to_owned(),
                    provider: "alibaba".to_owned(),
                    display_name: "Qwen Plus (DashScope)".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 8_192,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "MiniMax-M1".to_owned(),
                    provider: "minimax".to_owned(),
                    display_name: "MiniMax M1".to_owned(),
                    context_window: 1_048_576,
                    max_output_tokens: 65_536,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "glm-4.5".to_owned(),
                    provider: "zai".to_owned(),
                    display_name: "GLM-4.5".to_owned(),
                    context_window: 128_000,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "llama3.3".to_owned(),
                    provider: "ollama-cloud".to_owned(),
                    display_name: "Llama 3.3 (Ollama Cloud)".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 8_192,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "ollama/llama3.3".to_owned(),
                    provider: "ollama".to_owned(),
                    display_name: "Llama 3.3 (Ollama)".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 8_192,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "ollama/qwen3-coder".to_owned(),
                    provider: "ollama".to_owned(),
                    display_name: "Qwen3 Coder (Ollama)".to_owned(),
                    context_window: 262_144,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "vllm/local".to_owned(),
                    provider: "vllm".to_owned(),
                    display_name: "Local vLLM Model".to_owned(),
                    context_window: 128_000,
                    max_output_tokens: 8_192,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "vllm/qwen3-32b".to_owned(),
                    provider: "vllm".to_owned(),
                    display_name: "Qwen3 32B (vLLM)".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "local-model".to_owned(),
                    provider: "lmstudio".to_owned(),
                    display_name: "Local Model (LM Studio)".to_owned(),
                    context_window: 128_000,
                    max_output_tokens: 8_192,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
            ],
        }
    }

    /// Looks up a model by bare or provider-qualified identifier, case-insensitively.
    ///
    /// An exact id match wins, then a `provider/id` match on the entry's own
    /// provider. Failing both, the final `/`-separated slug of the identifier
    /// is compared with every entry's final slug, so a route that prefixes a
    /// catalogued model with its own namespace (`relay/kimi-k3.1-pro`) still
    /// resolves the entry and its limits instead of the default context window.
    /// A generic slug never takes that last step: `auto` and `local` name a
    /// route setting, so `openrouter/auto` and `vllm/local` stay reachable
    /// only by their exact or provider-qualified identifier.
    pub fn lookup(&self, model_id: &str) -> Option<&ModelInfo> {
        let needle = model_id.trim();
        if let Some(model) = self
            .models
            .iter()
            .find(|model| model.id.eq_ignore_ascii_case(needle))
        {
            return Some(model);
        }

        if let Some((provider, id)) = needle.split_once('/')
            && let Some(model) = self.models.iter().find(|model| {
                model.provider.eq_ignore_ascii_case(provider) && model.id.eq_ignore_ascii_case(id)
            })
        {
            return Some(model);
        }

        let slug = final_model_slug(needle)?;
        for generic in GENERIC_MODEL_SLUGS {
            if slug.eq_ignore_ascii_case(generic) {
                return None;
            }
        }
        self.models.iter().find(|model| {
            final_model_slug(&model.id).is_some_and(|entry| slug.eq_ignore_ascii_case(entry))
        })
    }

    /// Lists models in catalog order, optionally filtered by provider.
    pub fn list(&self, provider_filter: Option<&str>) -> Vec<&ModelInfo> {
        match provider_filter {
            Some(provider) => {
                let provider = provider.trim();
                self.models
                    .iter()
                    .filter(|model| model.provider.eq_ignore_ascii_case(provider))
                    .collect()
            }
            None => self.models.iter().collect(),
        }
    }

    /// Estimates the US-dollar cost of a usage record, or zero for unknown models.
    #[allow(clippy::cast_precision_loss)]
    pub fn estimate_cost_usd(&self, model_id: &str, usage: TokenUsage) -> f64 {
        match self.lookup(model_id) {
            Some(model) => {
                let input_cost = model.input_cost_per_mtok * usage.input_tokens as f64;
                let output_cost = model.output_cost_per_mtok * usage.output_tokens as f64;
                (input_cost + output_cost) / 1_000_000.0
            }
            None => 0.0,
        }
    }

    /// Returns a model's context window, defaulting to 128,000 tokens when unknown.
    pub fn context_window_for(&self, model_id: &str) -> usize {
        self.lookup(model_id)
            .map_or(DEFAULT_CONTEXT_WINDOW, |model| model.context_window)
    }
}

impl Default for ModelCatalog {
    fn default() -> Self {
        Self::default_catalog()
    }
}

/// Curated description of one OpenAI-compatible provider preset.
///
/// A preset carries only static, non-secret wiring: the canonical provider
/// slug, its default API root, the scoped-secret key holding its API key, and
/// its private-endpoint policy. Credentials are always resolved through the
/// scoped secret store under `api_key_env`; presets never read ambient
/// environment variables directly and never fall back to another provider's
/// key (such as `OPENAI_API_KEY`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProviderPreset {
    /// Canonical lowercase provider slug (`deepseek`, `groq`, `lmstudio`, ...).
    pub id: &'static str,
    /// Human-readable provider label suitable for menus and diagnostics.
    pub display_name: &'static str,
    /// Alternative lowercase lookup names resolved exactly like the canonical id.
    pub aliases: &'static [&'static str],
    /// Default API root used when no `base_url` is configured.
    ///
    /// Remote presets always use HTTPS; only the local-loopback `lmstudio`
    /// preset uses a plaintext `http://127.0.0.1` endpoint.
    pub default_base_url: &'static str,
    /// Scoped-secret key holding this provider's API key.
    pub api_key_env: &'static str,
    /// Model identifier used when none is configured.
    pub default_model: &'static str,
    /// Whether loopback and private-network endpoints are permitted by default.
    ///
    /// `true` only for the local-loopback `lmstudio` preset; every remote
    /// preset keeps the SSRF default of refusing private endpoints unless the
    /// user explicitly opts in through the `allow_private` configuration flag.
    pub allow_private_default: bool,
    /// Whether constructing the provider fails closed when no key is configured.
    pub requires_api_key: bool,
}

/// Curated registry of OpenAI-compatible provider presets.
pub const OPENAI_COMPATIBLE_PRESETS: &[ProviderPreset] = &[
    ProviderPreset {
        id: "deepseek",
        display_name: "DeepSeek",
        aliases: &[],
        default_base_url: "https://api.deepseek.com/v1",
        api_key_env: "DEEPSEEK_API_KEY",
        default_model: "deepseek-chat",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "xai",
        display_name: "xAI (Grok)",
        aliases: &["grok"],
        default_base_url: "https://api.x.ai/v1",
        api_key_env: "XAI_API_KEY",
        default_model: "grok-4",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "groq",
        display_name: "Groq",
        aliases: &[],
        default_base_url: "https://api.groq.com/openai/v1",
        api_key_env: "GROQ_API_KEY",
        default_model: "llama-3.3-70b-versatile",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "fireworks",
        display_name: "Fireworks AI",
        aliases: &["fireworks-ai"],
        default_base_url: "https://api.fireworks.ai/inference/v1",
        api_key_env: "FIREWORKS_API_KEY",
        default_model: "accounts/fireworks/models/deepseek-v3",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "deepinfra",
        display_name: "DeepInfra",
        aliases: &[],
        default_base_url: "https://api.deepinfra.com/v1/openai",
        api_key_env: "DEEPINFRA_API_KEY",
        default_model: "meta-llama/Llama-3.3-70B-Instruct",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "together",
        display_name: "Together AI",
        aliases: &["together-ai"],
        default_base_url: "https://api.together.xyz/v1",
        api_key_env: "TOGETHER_API_KEY",
        default_model: "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "huggingface",
        display_name: "Hugging Face",
        aliases: &["hf"],
        default_base_url: "https://router.huggingface.co/v1",
        api_key_env: "HF_TOKEN",
        default_model: "Qwen/Qwen2.5-72B-Instruct",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "alibaba",
        display_name: "Alibaba DashScope",
        aliases: &["dashscope", "qwen"],
        default_base_url: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        api_key_env: "DASHSCOPE_API_KEY",
        default_model: "qwen-plus",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "minimax",
        display_name: "MiniMax",
        aliases: &[],
        default_base_url: "https://api.minimax.io/v1",
        api_key_env: "MINIMAX_API_KEY",
        default_model: "MiniMax-M1",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "zai",
        display_name: "Z.ai (Zhipu)",
        aliases: &["z.ai", "zhipu"],
        default_base_url: "https://api.z.ai/api/paas/v4",
        api_key_env: "ZAI_API_KEY",
        default_model: "glm-4.5",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "ollama-cloud",
        display_name: "Ollama Cloud",
        aliases: &[],
        default_base_url: "https://ollama.com/v1",
        api_key_env: "OLLAMA_API_KEY",
        default_model: "llama3.3",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "lmstudio",
        display_name: "LM Studio",
        aliases: &["lm-studio"],
        default_base_url: "http://127.0.0.1:1234/v1",
        api_key_env: "LMSTUDIO_API_KEY",
        default_model: "local-model",
        allow_private_default: true,
        requires_api_key: false,
    },
];

/// Find a provider preset by canonical id or alias, ASCII case-insensitively.
///
/// Surrounding whitespace is ignored. Returns the first preset whose `id` or
/// one of its `aliases` matches the trimmed name.
#[must_use]
pub fn find_provider_preset(name: &str) -> Option<&'static ProviderPreset> {
    let needle = name.trim();
    OPENAI_COMPATIBLE_PRESETS.iter().find(|preset| {
        needle.eq_ignore_ascii_case(preset.id)
            || preset
                .aliases
                .iter()
                .any(|alias| needle.eq_ignore_ascii_case(alias))
    })
}

/// List every curated provider preset in registry order.
#[must_use]
pub const fn list_provider_presets() -> &'static [ProviderPreset] {
    OPENAI_COMPATIBLE_PRESETS
}

// ------------------------------------------------- fast known-model switch

/// One account on one endpoint, identified without auth.json.
///
/// Unlike the credential fingerprint it ignores auth.json, which every routed
/// switch rewrites (pool counters, rotated tokens).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CatalogRoute {
    /// Normalized base URL (trimmed, trailing slash removed, lowercased).
    pub base_url: String,
    /// Credential fingerprint of the API key.
    pub key_fingerprint: String,
}

impl CatalogRoute {
    /// Build the route for `api_key` on `base_url`, or `None` when either is
    /// unknown.
    pub fn new(api_key: &str, base_url: &str) -> Option<Self> {
        let url = base_url.trim().trim_end_matches('/').to_ascii_lowercase();
        let key = api_key.trim();
        if key.is_empty() || url.is_empty() {
            return None;
        }
        Some(Self {
            base_url: url,
            key_fingerprint: Redactor::sha256_hex(key.as_bytes()),
        })
    }

    /// The stable route key, `url#fingerprint`.
    #[must_use]
    pub fn key(&self) -> String {
        format!(
            "{base_url}#{key_fingerprint}",
            base_url = self.base_url,
            key_fingerprint = self.key_fingerprint
        )
    }
}

/// The route key for `api_key` on `base_url`, or `None` when either is unknown.
pub fn catalog_route_key(api_key: &str, base_url: &str) -> Option<String> {
    CatalogRoute::new(api_key, base_url)
        .as_ref()
        .map(CatalogRoute::key)
}

/// One saved provider-model list row.
#[derive(Debug, Clone, PartialEq)]
pub struct SavedCatalogEntry {
    /// Credential fingerprint the row was fetched under.
    pub fingerprint: String,
    /// Model identifiers the account's catalog listed.
    pub models: Vec<String>,
    /// Whether the row is a curated fallback.
    pub fallback: bool,
    /// The account and endpoint that answered, when recorded.
    pub route: Option<String>,
}

/// The saved provider-model lists, keyed by provider.
pub type SavedCatalogLists = std::collections::BTreeMap<String, SavedCatalogEntry>;

/// Whether the list saved for this account and endpoint, at any age, names
/// `model`. Never fetches.
///
/// A row without a recorded route is a login row: only the external-process
/// logins (and OpenAI Codex) keep a fingerprint a token refresh does not
/// change, so `login_fingerprint` is the current credential fingerprint for
/// those providers and `None` for everyone else.
#[must_use]
pub fn saved_catalog_lists(
    provider: &str,
    model: &str,
    api_key: &str,
    base_url: Option<&str>,
    login_fingerprint: Option<&str>,
    lists: &SavedCatalogLists,
) -> bool {
    let Some(entry) = lists.get(provider) else {
        return false;
    };
    if entry.fallback || !entry.models.iter().any(|saved| saved == model) {
        return false;
    }
    if let Some(route) = &entry.route {
        return catalog_route_key(api_key, base_url.unwrap_or_default())
            .is_some_and(|key| key == *route);
    }
    login_fingerprint.is_some_and(|fingerprint| entry.fingerprint == fingerprint)
}

/// Managed local providers that keep their own validation.
const MANAGED_LOCAL: [&str; 3] = ["llamacpp", "llama.cpp", "llama-cpp"];

/// Whether `provider` is a managed local provider with its own validation.
#[must_use]
pub fn is_managed_local_provider(provider: &str) -> bool {
    let provider = provider.trim();
    MANAGED_LOCAL
        .iter()
        .any(|managed| provider.eq_ignore_ascii_case(managed))
}

/// One cached custom-endpoint model list: cache key, API mode, and model ids.
pub type CustomCachedModelList<'a> = (&'a str, Option<&'a str>, &'a [String]);

/// One known-model validation request.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct KnownModelRequest<'a> {
    /// The requested model identifier, already reduced to its lookup form.
    pub lookup: &'a str,
    /// The normalized provider slug.
    pub normalized: &'a str,
    /// The API key for the route, when the provider uses one.
    pub api_key: Option<&'a str>,
    /// The base URL for the route, when configured.
    pub base_url: Option<&'a str>,
    /// The resolved API mode for the route, when known.
    pub api_mode: Option<&'a str>,
    /// Whether the request carries headers that pick the account.
    pub has_headers: bool,
    /// Whether the user's config lists the id for this provider.
    pub declared: bool,
    /// Whether the config is trusted (the endpoint is not being saved).
    pub trust_config: bool,
    /// The saved provider-model lists, keyed by provider.
    pub saved_lists: &'a SavedCatalogLists,
    /// Cached custom-endpoint model lists, each with its cache key and API mode.
    pub custom_cached_models: &'a [CustomCachedModelList<'a>],
    /// The Nous pricing catalog rows for this key, keyed by model.
    pub nous_rows: &'a std::collections::BTreeMap<String, serde_json::Value>,
    /// Whether the Nous key's JWT says no org policy is present.
    pub nous_policy_absent: bool,
    /// The provider profile's own base URL, when it has one.
    pub profile_base_url: Option<&'a str>,
    /// The provider registry's inference base URL, when it has one.
    pub registry_inference_base_url: Option<&'a str>,
    /// The provider profile's models URL, when it has one.
    pub profile_models_url: Option<&'a str>,
    /// The static curated catalog for the provider.
    pub static_catalog: &'a [String],
    /// Whether the base URL is an official OpenAI host.
    pub is_official_openai_host: bool,
    /// The current credential fingerprint for a login provider, when any.
    pub login_fingerprint: Option<&'a str>,
}

/// The verdict of a known-model validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KnownModelVerdict {
    /// The name is known for this account and endpoint; accept without asking
    /// the provider.
    Known,
    /// Any doubt: the listing checks decide as usual.
    Unknown,
}

/// Accept a name Hermes already holds for this endpoint and account, without
/// asking the provider.
///
/// A name proves spelling, not access: a revoked model fails on its first
/// request. Any doubt returns [`KnownModelVerdict::Unknown`] and the listing
/// checks below decide as usual. Managed local providers keep their own
/// validation and are never decided here.
#[must_use]
pub fn validate_known_model(request: &KnownModelRequest<'_>) -> KnownModelVerdict {
    if is_managed_local_provider(request.normalized) {
        return KnownModelVerdict::Unknown;
    }
    let known = if is_custom_provider(request.normalized) {
        known_on_custom_endpoint(request)
    } else if request.api_key.is_none() {
        return KnownModelVerdict::Unknown;
    } else if request.normalized.eq_ignore_ascii_case("nous") {
        known_on_nous(request)
    } else {
        let mut known = !request.has_headers
            && saved_catalog_lists(
                request.normalized,
                request.lookup,
                request.api_key.unwrap_or_default(),
                request.base_url,
                request.login_fingerprint,
                request.saved_lists,
            );
        if !known && !openai_listing_decides(request) && !owns_catalog_endpoint(request) {
            known = (request.declared && request.trust_config) || curated_for_own_host(request);
        }
        known
    };
    if known {
        KnownModelVerdict::Known
    } else {
        KnownModelVerdict::Unknown
    }
}

/// Whether `provider` names a custom endpoint.
fn is_custom_provider(provider: &str) -> bool {
    provider.trim().eq_ignore_ascii_case("custom")
}

/// The cache key for a custom endpoint, treating the no-key placeholder as
/// the empty key the picker saves under.
fn custom_cache_key(api_key: Option<&str>) -> &str {
    match api_key {
        Some(key) if key != "no-key-required" => key,
        _ => "",
    }
}

/// Cached custom-endpoint lists for this key under the resolved API mode or
/// without one. Each entry is yielded at most once.
fn known_on_custom_endpoint_entries<'a, 'data>(
    request: &'a KnownModelRequest<'data>,
) -> impl Iterator<Item = CustomCachedModelList<'data>> + 'a
where
    'data: 'a,
{
    let cache_key = custom_cache_key(request.api_key);
    let api_mode = request.api_mode;
    request
        .custom_cached_models
        .iter()
        .copied()
        .filter(move |entry| {
            let (entry_key, entry_mode, _) = *entry;
            entry_key == cache_key && (entry_mode == api_mode || entry_mode.is_none())
        })
}

/// The custom-endpoint branch: a declared name, or a cache-only lookup that
/// treats `"no-key-required"` as the empty key.
fn known_on_custom_endpoint(request: &KnownModelRequest<'_>) -> bool {
    if request.declared {
        return true;
    }
    known_on_custom_endpoint_entries(request)
        .any(|(_, _, models)| models.iter().any(|model| model == request.lookup))
}

/// The Nous branch: a cached row proves the name when it is not generation-only
/// and does not disable tools. Without a row, only a key that says no org
/// policy is present, and a declared or own-host curated name, is enough.
fn known_on_nous(request: &KnownModelRequest<'_>) -> bool {
    if let Some(row) = request.nous_rows.get(request.lookup) {
        let tools_ok = row
            .get("tools")
            .is_none_or(|tools| !matches!(tools, serde_json::Value::Bool(false)));
        let generation_ok = json_falsy(row.get("generation"));
        return tools_ok && generation_ok;
    }
    request.nous_policy_absent && (request.declared || curated_for_own_host(request))
}

/// Whether `value` is JSON-falsy (`None`, null, false, zero, empty).
fn json_falsy(value: Option<&serde_json::Value>) -> bool {
    match value {
        None | Some(serde_json::Value::Null) => true,
        Some(serde_json::Value::Bool(flag)) => !*flag,
        Some(serde_json::Value::Number(number)) => {
            number.as_f64().is_some_and(|number| number == 0.0)
        }
        Some(serde_json::Value::String(text)) => text.is_empty(),
        Some(serde_json::Value::Array(items)) => items.is_empty(),
        Some(serde_json::Value::Object(object)) => object.is_empty(),
    }
}

/// The curated list describes the provider's own service, not a relay behind
/// the same slug.
fn curated_for_own_host(request: &KnownModelRequest<'_>) -> bool {
    if !request
        .static_catalog
        .iter()
        .any(|model| model == request.lookup)
    {
        return false;
    }
    let Some(host) = base_url_hostname(request.base_url.unwrap_or_default()) else {
        return false;
    };
    request
        .profile_base_url
        .and_then(base_url_hostname)
        .into_iter()
        .chain(
            request
                .registry_inference_base_url
                .and_then(base_url_hostname),
        )
        .any(|own| own == host)
}

/// Official OpenAI listings are scoped to the key: a model absent from one is
/// a 400 at first use.
fn openai_listing_decides(request: &KnownModelRequest<'_>) -> bool {
    matches!(request.normalized, "openai" | "openai-api") && request.is_official_openai_host
}

/// The profile lists models from an endpoint of its own, so only that listing
/// decides.
fn owns_catalog_endpoint(request: &KnownModelRequest<'_>) -> bool {
    let Some(models_url) = request.profile_models_url else {
        return false;
    };
    let own = request
        .profile_base_url
        .unwrap_or_default()
        .trim_end_matches('/');
    let base_matches = request
        .base_url
        .is_none_or(|base| base.trim().is_empty() || base.trim_end_matches('/') == own);
    base_matches && models_url.trim_end_matches('/') != format!("{own}/models")
}

/// The lowercased host of `url`, or `None` when it has no host.
fn base_url_hostname(url: &str) -> Option<String> {
    let parsed = url::Url::parse(url).ok()?;
    parsed.host_str().map(str::to_ascii_lowercase)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn native_video_capability_is_positive_and_fail_closed() {
        assert_eq!(
            model_supports_video_input("openrouter", "google/gemini-3"),
            Some(true)
        );
        assert_eq!(
            model_supports_video_input("openai", "gpt-6.3-astra"),
            Some(false)
        );
        assert_eq!(model_supports_video_input("custom", "unknown"), None);
        // A substring lookalike must never inherit a curated modality: the
        // lookup is an exact positive catalog match.
        assert_eq!(
            model_supports_video_input("custom", "custom/not-gemini"),
            None
        );
        assert_eq!(
            model_supports_video_input("custom", "not-a-qwen-clone"),
            None
        );
        assert_eq!(model_supports_video_input("custom", "gemini-3-text"), None);
        assert_eq!(model_supports_video_input("custom", "gemini-3"), Some(true));
        assert_eq!(
            model_supports_video_input("openrouter", "google/gemini-3-pro"),
            Some(true)
        );
        assert_eq!(model_supports_video_input("openai", "gpt-4o"), Some(false));
        assert_eq!(
            model_supports_video_input("anthropic", "claude-opus-5-6"),
            Some(false)
        );
        let mut model = ModelInfo {
            id: "qwen-video".to_owned(),
            provider: "custom".to_owned(),
            display_name: "Qwen".to_owned(),
            context_window: 1_000,
            max_output_tokens: 100,
            supports_tools: true,
            supports_reasoning: false,
            input_cost_per_mtok: 0.0,
            output_cost_per_mtok: 0.0,
        };
        assert!(model.supports_video_input());
        model.id = "unknown".to_owned();
        assert!(!model.supports_video_input());
    }

    #[test]
    fn native_image_capability_is_positive_and_fail_closed() {
        assert_eq!(
            model_supports_image_input("openrouter", "anthropic/claude-sonnet-4"),
            Some(true)
        );
        assert_eq!(
            model_supports_image_input("nous", "anthropic/claude-sonnet-4"),
            Some(true)
        );
        assert_eq!(model_supports_image_input("openai", "gpt-4o"), Some(true));
        assert_eq!(
            model_supports_image_input("openrouter", "google/gemini-3-pro"),
            Some(true)
        );
        // Text-only models on approved multi-model providers must fail closed.
        assert_eq!(
            model_supports_image_input("openrouter", "deepseek/deepseek-chat"),
            Some(false)
        );
        assert_eq!(
            model_supports_image_input("nous", "nousresearch/hermes-4-405b"),
            Some(false)
        );
        assert_eq!(
            model_supports_image_input("openrouter", "deepseek/deepseek-chat"),
            Some(false)
        );
        assert_eq!(
            model_supports_image_input("xiaomi", "mimo-v2.5"),
            Some(false)
        );
        // Unknown families stay unknown so callers can fail closed.
        assert_eq!(model_supports_image_input("custom", "unknown"), None);
        assert_eq!(
            model_supports_image_input("custom", "custom/not-claude"),
            None
        );
        assert_eq!(model_supports_image_input("custom", "gemini-3"), Some(true));
        let mut model = ModelInfo {
            id: "gpt-4.1".to_owned(),
            provider: "openai".to_owned(),
            display_name: "GPT".to_owned(),
            context_window: 1_000,
            max_output_tokens: 100,
            supports_tools: true,
            supports_reasoning: false,
            input_cost_per_mtok: 0.0,
            output_cost_per_mtok: 0.0,
        };
        assert!(model.supports_image_input());
        model.id = "deepseek-chat".to_owned();
        assert!(!model.supports_image_input());
    }

    #[test]
    fn deepseek_v4_1_flash_and_kimi_k3_read_images_while_older_models_stay_text_only() {
        // A specific vision entry outranks the broader text-only family.
        for (provider, model) in [
            ("openrouter", "deepseek/deepseek-v4.1-flash-1214"),
            ("deepseek", "deepseek-ai/DeepSeek-V4.1-Flash-1214"),
            ("custom", "deepseek-v4.1-flash-1017"),
            ("custom", "relay/kimi-k3"),
            ("custom", "moonshotai/Kimi-K3.1-Pro"),
            ("custom", "kimi-k31"),
            ("custom", "kimi-k2.5"),
        ] {
            assert_eq!(
                model_supports_image_input(provider, model),
                Some(true),
                "{model}"
            );
        }
        for (provider, model) in [
            ("openrouter", "deepseek/deepseek-chat"),
            ("deepseek", "deepseek-reasoner"),
            ("custom", "deepseek-v4"),
            ("custom", "kimi-k2"),
            ("custom", "kimi-k2-thinking"),
            ("custom", "kimi-k2.6"),
        ] {
            assert_eq!(
                model_supports_image_input(provider, model),
                Some(false),
                "{model}"
            );
        }
    }

    #[test]
    fn deepseek_v4_1_flash_and_kimi_k3_1_pro_entries_carry_native_limits() {
        let catalog = ModelCatalog::default();
        for (id, provider, max_output_tokens) in [
            (
                "deepseek-ai/DeepSeek-V4.1-Flash-1214",
                "deepseek",
                65_536_usize,
            ),
            ("deepseek-ai/DeepSeek-V4.1-Flash-1017", "deepseek", 65_536),
            ("moonshotai/Kimi-K3.1-Pro", "kimi", 32_768),
        ] {
            let model = catalog.lookup(id).unwrap();
            assert_eq!(model.id, id);
            assert_eq!(model.provider, provider, "{id}");
            assert_eq!(model.context_window, 1_048_576, "{id}");
            assert_eq!(model.max_output_tokens, max_output_tokens, "{id}");
            assert!(model.supports_tools, "{id}");
            assert!(model.supports_reasoning, "{id}");
            assert!(model.supports_image_input(), "{id}");
            assert_eq!(catalog.context_window_for(id), 1_048_576, "{id}");
        }
    }

    #[test]
    fn lookup_resolves_a_variant_prefixed_id_by_its_final_slug() {
        let catalog = ModelCatalog::default();
        let kimi = catalog.lookup("moonshotai/Kimi-K3.1-Pro").unwrap();
        for variant in [
            "relay/kimi-k3.1-pro",
            " RELAY/MOONSHOTAI/KIMI-K3.1-PRO ",
            " Kimi-K3.1-Pro",
            "kimi-k3.1-pro",
        ] {
            assert_eq!(catalog.lookup(variant), Some(kimi), "{variant}");
        }
        assert_eq!(catalog.context_window_for("relay/kimi-k3.1-pro"), 1_048_576);
        let flash = catalog
            .lookup("deepseek-ai/DeepSeek-V4.1-Flash-1017")
            .unwrap();
        assert_eq!(
            catalog.lookup("relay/DeepSeek-V4.1-Flash-1017"),
            Some(flash)
        );

        // Exact and provider-qualified matches keep precedence over the slug.
        assert_eq!(
            catalog
                .lookup("nous/deepseek/deepseek-v4.1-flash-1214")
                .map(|model| model.provider.as_str()),
            Some("nous")
        );
        // A slug that several entries share resolves to the first in catalog order.
        assert_eq!(
            catalog
                .lookup("relay/deepseek-v4.1-flash-1214")
                .map(|model| model.provider.as_str()),
            Some("openrouter")
        );

        // An unknown slug, or no slug at all, resolves to nothing.
        for unknown in [
            "custom/not-kimi-k3.1-pro",
            "kimi-k3.1-pro-",
            "   ",
            "relay/",
            "/",
            "//",
        ] {
            assert_eq!(catalog.lookup(unknown), None, "{unknown}");
        }
    }

    #[test]
    fn lookup_never_resolves_a_generic_slug_by_its_final_segment() {
        let catalog = ModelCatalog::default();
        // A generic slug names a route setting, bare or behind a namespace,
        // so it inherits no catalog entry's limits.
        for generic in ["auto", "local", " AUTO ", "relay/auto", "default"] {
            assert_eq!(catalog.lookup(generic), None, "{generic}");
            assert_eq!(
                catalog.context_window_for(generic),
                DEFAULT_CONTEXT_WINDOW,
                "{generic}"
            );
        }
        // The generic entries stay reachable by their exact identifier.
        for id in ["openrouter/auto", "vllm/local"] {
            assert_eq!(
                catalog.lookup(id).map(|model| model.id.as_str()),
                Some(id),
                "{id}"
            );
        }
        // A specific slug still resolves by its final segment, whichever
        // namespace the route puts in front of it.
        assert_eq!(
            catalog
                .lookup("relay/DeepSeek-V4.1-Flash-1214")
                .map(|model| model.provider.as_str()),
            Some("openrouter")
        );
        assert_eq!(
            catalog
                .lookup("outscale/Kimi-K3.1-Pro")
                .map(|model| model.id.as_str()),
            Some("moonshotai/Kimi-K3.1-Pro")
        );
        assert_eq!(
            catalog.context_window_for("outscale/Kimi-K3.1-Pro"),
            1_048_576
        );
    }

    #[test]
    fn kimi_entries_share_one_provider_partition() {
        let catalog = ModelCatalog::default();
        let kimi: Vec<_> = catalog
            .list(Some("kimi"))
            .into_iter()
            .map(|model| model.id.as_str())
            .collect();
        assert_eq!(
            kimi,
            ["kimi-k2", "kimi-k2-thinking", "moonshotai/Kimi-K3.1-Pro"]
        );
        // The provider-qualified identifier resolves on the entry's provider.
        assert_eq!(
            catalog.lookup("kimi/moonshotai/Kimi-K3.1-Pro"),
            catalog.lookup("moonshotai/Kimi-K3.1-Pro")
        );
    }

    #[test]
    fn claude_5_6_entries_carry_limits_capabilities_and_pricing() {
        let catalog = ModelCatalog::shared();
        for (id, input_cost, output_cost) in [
            ("claude-opus-5-6", 4.0, 20.0),
            ("claude-sonnet-5-6", 2.0, 10.0),
        ] {
            let model = catalog.lookup(id).unwrap();
            assert_eq!(model.provider, "anthropic");
            assert_eq!(model.context_window, 1_000_000);
            assert_eq!(model.max_output_tokens, 128_000);
            assert!(model.supports_tools);
            assert!(model.supports_reasoning);
            assert_eq!(model.input_cost_per_mtok, input_cost);
            assert_eq!(model.output_cost_per_mtok, output_cost);
            let qualified = format!("anthropic/{id}");
            assert_eq!(catalog.lookup(&qualified), Some(model));
        }
    }

    #[test]
    fn preset_registry_ids_are_unique() {
        let presets = list_provider_presets();
        assert_eq!(presets.len(), 12);
        for (index, preset) in presets.iter().enumerate() {
            assert_eq!(preset.id, preset.id.to_ascii_lowercase(), "{}", preset.id);
            assert!(!preset.id.is_empty(), "{}", preset.id);
            for other in &presets[index + 1..] {
                assert_ne!(preset.id, other.id, "duplicate preset id {}", preset.id);
            }
        }
    }

    #[test]
    fn presets_resolve_by_id_and_alias_case_insensitively() {
        for preset in list_provider_presets() {
            for name in [preset.id]
                .into_iter()
                .chain(preset.aliases.iter().copied())
            {
                let padded = format!("  {}  ", name.to_ascii_uppercase());
                let found = find_provider_preset(&padded);
                assert_eq!(
                    found.map(|found| found.id),
                    Some(preset.id),
                    "failed to resolve {name}"
                );
            }
        }
        assert!(find_provider_preset("").is_none());
        assert!(find_provider_preset("   ").is_none());
        assert!(find_provider_preset("not-a-preset").is_none());
        // Built-in router providers are intentionally not presets.
        assert!(find_provider_preset("openai").is_none());
        assert!(find_provider_preset("anthropic").is_none());
        assert!(find_provider_preset("openrouter").is_none());
        assert!(find_provider_preset("nous").is_none());
        assert!(find_provider_preset("compatible").is_none());
        assert!(find_provider_preset("local").is_none());
    }

    #[test]
    fn remote_presets_default_to_https_and_fail_closed() {
        for preset in list_provider_presets() {
            if preset.id == "lmstudio" {
                continue;
            }
            assert!(
                preset.default_base_url.starts_with("https://"),
                "{} must default to an HTTPS base URL",
                preset.id
            );
            assert!(
                !preset.allow_private_default,
                "{} must not allow private endpoints by default",
                preset.id
            );
            assert!(
                preset.requires_api_key,
                "{} must require an API key",
                preset.id
            );
        }
    }

    #[test]
    fn lmstudio_preset_targets_loopback_without_requiring_a_key() {
        let preset = find_provider_preset("lm-studio").unwrap();
        assert_eq!(preset.id, "lmstudio");
        assert_eq!(preset.default_base_url, "http://127.0.0.1:1234/v1");
        assert!(preset.allow_private_default);
        assert!(!preset.requires_api_key);
        assert_eq!(preset.api_key_env, "LMSTUDIO_API_KEY");
        assert_eq!(preset.default_model, "local-model");
    }

    #[test]
    fn preset_default_models_exist_in_the_model_catalog() {
        let catalog = ModelCatalog::default();
        for preset in list_provider_presets() {
            let Some(found) = catalog.lookup(preset.default_model) else {
                panic!("missing catalog entry for {}", preset.default_model);
            };
            assert_eq!(
                found.provider, preset.id,
                "{} default model must be listed under its preset",
                preset.id
            );
        }
    }

    static EMPTY_LISTS: SavedCatalogLists = SavedCatalogLists::new();
    static EMPTY_NOUS: std::collections::BTreeMap<String, serde_json::Value> =
        std::collections::BTreeMap::new();

    fn empty_lists() -> SavedCatalogLists {
        SavedCatalogLists::new()
    }

    fn empty_nous() -> std::collections::BTreeMap<String, serde_json::Value> {
        std::collections::BTreeMap::new()
    }

    fn request<'a>(lookup: &'a str, normalized: &'a str) -> KnownModelRequest<'a> {
        KnownModelRequest {
            lookup,
            normalized,
            api_key: Some("synthetic-key"),
            base_url: Some("https://api.example.com/v1"),
            api_mode: None,
            has_headers: false,
            declared: false,
            trust_config: true,
            saved_lists: &EMPTY_LISTS,
            custom_cached_models: &[],
            nous_rows: &EMPTY_NOUS,
            nous_policy_absent: false,
            profile_base_url: None,
            registry_inference_base_url: None,
            profile_models_url: None,
            static_catalog: &[],
            is_official_openai_host: false,
            login_fingerprint: None,
        }
    }

    #[test]
    fn catalog_route_key_normalizes_and_binds_key_and_endpoint() {
        let first = catalog_route_key("synthetic-key", "https://API.Example.com/v1/").unwrap();
        let second = catalog_route_key("synthetic-key", "https://api.example.com/v1").unwrap();
        assert_eq!(first, second);
        assert!(first.starts_with("https://api.example.com/v1#"));
        assert_ne!(
            first,
            catalog_route_key("another-key", "https://api.example.com/v1").unwrap()
        );
        assert_eq!(catalog_route_key("", "https://api.example.com/v1"), None);
        assert_eq!(catalog_route_key("synthetic-key", "  "), None);
    }

    #[test]
    fn saved_catalog_lists_match_the_route_before_the_login_fingerprint() {
        let route = catalog_route_key("synthetic-key", "https://api.example.com/v1").unwrap();
        let mut lists = empty_lists();
        lists.insert(
            "openrouter".to_owned(),
            SavedCatalogEntry {
                fingerprint: "fp".to_owned(),
                models: vec!["model-a".to_owned()],
                fallback: false,
                route: Some(route),
            },
        );
        assert!(saved_catalog_lists(
            "openrouter",
            "model-a",
            "synthetic-key",
            Some("https://api.example.com/v1"),
            None,
            &lists
        ));
        assert!(!saved_catalog_lists(
            "openrouter",
            "model-a",
            "another-key",
            Some("https://api.example.com/v1"),
            None,
            &lists
        ));
        assert!(!saved_catalog_lists(
            "openrouter",
            "model-b",
            "synthetic-key",
            Some("https://api.example.com/v1"),
            None,
            &lists
        ));

        let mut login = empty_lists();
        login.insert(
            "openai-codex".to_owned(),
            SavedCatalogEntry {
                fingerprint: "login-fp".to_owned(),
                models: vec!["model-a".to_owned()],
                fallback: false,
                route: None,
            },
        );
        assert!(saved_catalog_lists(
            "openai-codex",
            "model-a",
            "synthetic-key",
            None,
            Some("login-fp"),
            &login
        ));
        assert!(!saved_catalog_lists(
            "openai-codex",
            "model-a",
            "synthetic-key",
            None,
            Some("another-fp"),
            &login
        ));
        assert!(!saved_catalog_lists(
            "openai-codex",
            "model-a",
            "synthetic-key",
            None,
            None,
            &login
        ));

        let mut fallback = empty_lists();
        fallback.insert(
            "openrouter".to_owned(),
            SavedCatalogEntry {
                fingerprint: "fp".to_owned(),
                models: vec!["model-a".to_owned()],
                fallback: true,
                route: None,
            },
        );
        assert!(!saved_catalog_lists(
            "openrouter",
            "model-a",
            "synthetic-key",
            None,
            Some("fp"),
            &fallback
        ));
    }

    #[test]
    fn known_model_switch_skips_managed_local_providers() {
        for provider in ["llamacpp", "llama.cpp", "llama-cpp"] {
            let mut request = request("any-model", provider);
            request.declared = true;
            assert_eq!(
                validate_known_model(&request),
                KnownModelVerdict::Unknown,
                "{provider}"
            );
        }
    }

    #[test]
    fn known_model_switch_accepts_a_declared_custom_endpoint_name() {
        let mut request = request("model-a", "custom");
        request.declared = true;
        assert_eq!(validate_known_model(&request), KnownModelVerdict::Known);
        request.declared = false;
        assert_eq!(validate_known_model(&request), KnownModelVerdict::Unknown);
        let models = ["model-a".to_owned()];
        let cached = [("synthetic-key", None, models.as_slice())];
        request.custom_cached_models = &cached;
        assert_eq!(validate_known_model(&request), KnownModelVerdict::Known);
    }

    #[test]
    fn known_model_switch_normalizes_no_key_required_for_custom_cache() {
        let models = ["model-a".to_owned()];
        let cached = [("", Some("chat_completions"), models.as_slice())];
        let mut request = request("model-a", "custom");
        request.api_key = Some("no-key-required");
        request.api_mode = Some("chat_completions");
        request.custom_cached_models = &cached;
        assert_eq!(validate_known_model(&request), KnownModelVerdict::Known);

        request.api_key = Some("another-key");
        assert_eq!(validate_known_model(&request), KnownModelVerdict::Unknown);
    }

    #[test]
    fn known_model_switch_probes_custom_cache_without_an_api_mode() {
        let models = ["model-a".to_owned()];
        let cached = [("synthetic-key", None, models.as_slice())];
        let mut request = request("model-a", "custom");
        request.api_mode = Some("chat_completions");
        request.custom_cached_models = &cached;
        assert_eq!(validate_known_model(&request), KnownModelVerdict::Known);
    }

    #[test]
    fn known_model_switch_accepts_a_saved_list_for_the_same_account() {
        let route = catalog_route_key("synthetic-key", "https://api.example.com/v1").unwrap();
        let mut lists = empty_lists();
        lists.insert(
            "openrouter".to_owned(),
            SavedCatalogEntry {
                fingerprint: "fp".to_owned(),
                models: vec!["model-a".to_owned()],
                fallback: false,
                route: Some(route),
            },
        );
        let mut request = request("model-a", "openrouter");
        request.saved_lists = &lists;
        assert_eq!(validate_known_model(&request), KnownModelVerdict::Known);
        request.has_headers = true;
        assert_eq!(validate_known_model(&request), KnownModelVerdict::Unknown);
    }

    #[test]
    fn known_model_switch_never_accepts_a_name_from_another_account() {
        let route = catalog_route_key("synthetic-key", "https://api.example.com/v1").unwrap();
        let mut lists = empty_lists();
        lists.insert(
            "openrouter".to_owned(),
            SavedCatalogEntry {
                fingerprint: "fp".to_owned(),
                models: vec!["model-a".to_owned()],
                fallback: false,
                route: Some(route),
            },
        );
        let mut request = request("model-a", "openrouter");
        request.saved_lists = &lists;
        request.api_key = Some("another-key");
        assert_eq!(validate_known_model(&request), KnownModelVerdict::Unknown);
    }

    #[test]
    fn known_model_switch_uses_the_nous_cached_row_and_policy_gate() {
        let mut nous = empty_nous();
        nous.insert("model-a".to_owned(), serde_json::json!({"tools": true}));
        {
            let mut req = request("model-a", "nous");
            req.nous_rows = &nous;
            assert_eq!(validate_known_model(&req), KnownModelVerdict::Known);
        }
        nous.insert("model-a".to_owned(), serde_json::json!({"tools": false}));
        {
            let mut req = request("model-a", "nous");
            req.nous_rows = &nous;
            assert_eq!(validate_known_model(&req), KnownModelVerdict::Unknown);
        }
        nous.insert(
            "model-a".to_owned(),
            serde_json::json!({"generation": true}),
        );
        {
            let mut req = request("model-a", "nous");
            req.nous_rows = &nous;
            assert_eq!(validate_known_model(&req), KnownModelVerdict::Unknown);
        }
        nous.remove("model-a");
        let mut req = request("model-a", "nous");
        req.nous_rows = &nous;
        req.nous_policy_absent = true;
        req.declared = true;
        assert_eq!(validate_known_model(&req), KnownModelVerdict::Known);
        req.declared = false;
        assert_eq!(validate_known_model(&req), KnownModelVerdict::Unknown);
    }

    #[test]
    fn known_model_switch_gates_a_curated_name_on_the_own_host() {
        let static_catalog = ["model-a".to_owned()];
        let mut request = request("model-a", "deepseek");
        request.static_catalog = &static_catalog;
        request.profile_base_url = Some("https://api.deepseek.com/v1");
        request.base_url = Some("https://api.deepseek.com/v1");
        assert_eq!(validate_known_model(&request), KnownModelVerdict::Known);
        request.base_url = Some("https://relay.example.com/v1");
        assert_eq!(validate_known_model(&request), KnownModelVerdict::Unknown);
        request.base_url = Some("https://api.deepseek.com/v1");
        request.trust_config = false;
        request.declared = true;
        assert_eq!(validate_known_model(&request), KnownModelVerdict::Known);
    }

    #[test]
    fn known_model_switch_lets_the_official_openai_listing_decide() {
        let static_catalog = ["model-a".to_owned()];
        let mut request = request("model-a", "openai");
        request.static_catalog = &static_catalog;
        request.profile_base_url = Some("https://api.openai.com/v1");
        request.base_url = Some("https://api.openai.com/v1");
        request.is_official_openai_host = true;
        assert_eq!(validate_known_model(&request), KnownModelVerdict::Unknown);
        request.is_official_openai_host = false;
        assert_eq!(validate_known_model(&request), KnownModelVerdict::Known);
    }

    #[test]
    fn known_model_switch_honors_a_profile_that_owns_its_catalog_endpoint() {
        let static_catalog = ["model-a".to_owned()];
        let mut request = request("model-a", "anthropic");
        request.static_catalog = &static_catalog;
        request.profile_base_url = Some("https://api.anthropic.com");
        request.profile_models_url = Some("https://api.anthropic.com/models");
        request.base_url = Some("https://api.anthropic.com");
        assert_eq!(validate_known_model(&request), KnownModelVerdict::Known);
        request.profile_models_url = Some("https://api.anthropic.com/v1/models");
        assert_eq!(validate_known_model(&request), KnownModelVerdict::Unknown);
    }
}
