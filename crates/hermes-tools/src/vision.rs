//! Hardened raster-image analysis through an optional multimodal provider.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
#[cfg(test)]
use hermes_core::MAX_IMAGE_BASE64_BYTES;
use hermes_core::{
    HermesError, HermesResult, ImageInput, MAX_IMAGE_BYTES, MAX_VIDEO_BASE64_BYTES,
    MAX_VIDEO_BYTES, Message, SecretScope, VideoInput,
};
use hermes_providers::{ChatRequest, LlmProvider};
use hermes_security::{
    OutboundPathDenial, OutboundSafetyPolicy, Redactor, SsrfPolicy, ToolImageStore, check_raw_path,
    strip_windows_verbatim_drive,
};
use reqwest::header::CONTENT_TYPE;
use reqwest::{Client, Response, redirect::Policy};
use serde_json::{Value, json};
use url::{Host, Url};

use crate::bounded_compact_json;
use crate::fs_tools::file_safety_policy_for;
use crate::hosted_video::{
    HostedVideoReadTransport, HostedVideoRoute, analyze_video_via_hosted_read,
};
use crate::trait_def::{Tool, ToolContext, ToolResult};
use crate::web_tools::resolve_and_validate_url_bounded;

const MAX_IMAGE_BYTES_U64: u64 = 10 * 1024 * 1024;
const MAX_VIDEO_BYTES_U64: u64 = 37 * 1024 * 1024;
const MAX_VIDEO_URL_BYTES: usize = 4096;
const MAX_QUESTION_BYTES: usize = 64 * 1024;
const MAX_ANALYSIS_BYTES: usize = 256 * 1024;
const MAX_ERROR_CHARS: usize = 8 * 1024;
/// Default decoded-byte target for one embedded native image.
const DEFAULT_NATIVE_TOOL_IMAGE_BUDGET_BYTES: usize = 262_144;
const VISION_TIMEOUT: Duration = Duration::from_secs(30);
const VIDEO_DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(60);

/// Gemini-family provider labels, including Google's hosted ultra route.
const GEMINI_TOOL_MEDIA_PROVIDERS: &[&str] = &[
    "google",
    "gemini",
    "google-gemini",
    "google-vertex-gemini",
    "google-ai-ultra",
];

/// Whether `provider` is one of the Gemini-family routes.
#[must_use]
pub fn is_gemini_tool_media_provider(provider: &str) -> bool {
    let provider = provider.trim().to_ascii_lowercase();
    GEMINI_TOOL_MEDIA_PROVIDERS.contains(&provider.as_str())
}

/// Whether this Gemini model is new enough to accept images in a function response.
///
/// Gemini 3 and later, the unversioned newer ids (`gemini-pro`,
/// `gemini-flash`, `gemini-ultra`) and their `-latest` aliases use the
/// thinking-level adapter. Anything older drops image parts silently.
#[must_use]
pub fn gemini_uses_thinking_level(model: &str) -> bool {
    let model = model.trim().to_ascii_lowercase();
    let short = model.rsplit('/').next().unwrap_or(model.as_str());
    let Some(rest) = short.strip_prefix("gemini-") else {
        return false;
    };
    let major = rest
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>();
    if let Ok(version) = major.parse::<u32>() {
        return version >= 3;
    }
    rest.ends_with("-latest") || matches!(rest.split('-').next(), Some("pro" | "flash" | "ultra"))
}

/// Hard veto for a Gemini model that cannot carry images inside a tool result.
///
/// Google's own API refuses those images before Gemini 3, so the adapter leaves
/// them out without an error. The catalog still calls those models
/// vision-capable because user images work, and that must not send a picture
/// the model never receives.
#[must_use]
pub fn gemini_drops_tool_media(provider: &str, model: &str) -> bool {
    is_gemini_tool_media_provider(provider) && !gemini_uses_thinking_level(model)
}

/// Whether the running agent already saw this route refuse tool-result images.
///
/// The agent records the provider/model key of a route whose model rejected
/// image parts. Checking it per call keeps tool availability independent of one
/// chat's refusal while still letting a fallback route change the decision
/// mid-turn.
#[must_use]
pub fn tool_images_refused(route_key: &str, refused_route_keys: &BTreeSet<String>) -> bool {
    !route_key.is_empty() && refused_route_keys.contains(route_key)
}

/// The per-call native-vision decision: refusal first, then the static gate.
///
/// A refused route takes the text path even when the tool was constructed with
/// native tool images enabled.
#[must_use]
pub const fn native_vision_for_this_call(fast_path: bool, refused: bool) -> bool {
    fast_path && !refused
}

/// A log-safe size notice for a prompt whose text must not reach INFO logs.
///
/// `hermes debug share` uploads INFO and above, so the user's prompt text stays
/// out of every recorded line; only its character count is reported.
fn prompt_size_note(prompt: &str) -> String {
    let characters = prompt.chars().count();
    format!("{characters} characters")
}

/// Extension-to-MIME mapping carried by the upstream video analysis entrypoint.
///
/// Order mirrors the upstream table; AVI and MKV containers fall back to the
/// MP4 declaration.
pub const VIDEO_MIME_TYPES: &[(&str, &str)] = &[
    (".mp4", "video/mp4"),
    (".webm", "video/webm"),
    (".mov", "video/mov"),
    (".avi", "video/mp4"),
    (".mkv", "video/mp4"),
    (".mpeg", "video/mpeg"),
    (".mpg", "video/mpeg"),
];

/// Supported extensions in the exact wording of the upstream rejection.
const SUPPORTED_VIDEO_EXTENSIONS: &str = ".avi, .mkv, .mov, .mp4, .mpeg, .mpg, .webm";

/// Video MIME type from a file extension, or `None` when unsupported.
#[must_use]
pub fn detect_video_mime_type(path: &Path) -> Option<&'static str> {
    let extension = path.extension().and_then(|extension| extension.to_str())?;
    VIDEO_MIME_TYPES.iter().find_map(|(suffix, media_type)| {
        extension
            .eq_ignore_ascii_case(&suffix[1..])
            .then_some(*media_type)
    })
}

/// Upstream-worded rejection for a video path with an unsupported extension.
fn unsupported_video_extension(path: &Path) -> HermesError {
    let suffix = path
        .extension()
        .map_or_default(|extension| format!(".{}", extension.to_string_lossy()));
    HermesError::Validation(format!(
        "Unsupported video format: '{suffix}'. Supported: {SUPPORTED_VIDEO_EXTENSIONS}"
    ))
}

/// Backdrop shades tried when flattening a transparent image.
///
/// White is first so it wins a tie, matching how most viewers show a document.
const TRANSPARENCY_BACKDROPS: [[u8; 3]; 3] = [[255, 255, 255], [0, 0, 0], [128, 128, 128]];

/// Half-width of the luminance band one backdrop is scored over.
const BACKDROP_TONE_BAND: usize = 48;

/// Whether any pixel in an RGBA buffer is not fully opaque.
#[must_use]
pub fn image_has_transparency(rgba: &[u8]) -> bool {
    rgba.as_chunks::<4>().0.iter().any(|pixel| pixel[3] != 255)
}

/// Perceived luminance of one RGB pixel, on the 0 through 255 scale.
fn perceptual_luminance(pixel: &[u8]) -> usize {
    let red = usize::from(pixel[0]);
    let green = usize::from(pixel[1]);
    let blue = usize::from(pixel[2]);
    (299 * red + 587 * green + 114 * blue) / 1_000
}

/// Choose the plain backdrop a transparent image's visible pixels stand out from.
///
/// A bare RGB conversion shows the colour stored under transparent pixels,
/// usually black, so a dark logo becomes black on black; a fixed white backdrop
/// does the same to a white logo. Content that is both dark and light gets
/// mid-grey. The histogram covers only pixels above a quarter of the image's
/// maximum alpha, so a faint picture still counts.
#[must_use]
pub fn choose_transparency_backdrop(rgba: &[u8]) -> [u8; 3] {
    let (pixels, _) = rgba.as_chunks::<4>();
    let max_alpha = pixels
        .iter()
        .map(|pixel| pixel[3])
        .max()
        .unwrap_or_default();
    let cutoff = max_alpha / 4;
    let mut tones = [0_usize; 256];
    for pixel in pixels {
        if pixel[3] > cutoff {
            let tone = perceptual_luminance(pixel);
            tones[tone] = tones[tone].saturating_add(1);
        }
    }
    let mut best = TRANSPARENCY_BACKDROPS[0];
    let mut best_score = usize::MAX;
    for backdrop in TRANSPARENCY_BACKDROPS {
        let center = usize::from(backdrop[0]);
        let start = center.saturating_sub(BACKDROP_TONE_BAND);
        let end = center
            .saturating_add(BACKDROP_TONE_BAND)
            .saturating_add(1)
            .min(tones.len());
        let score = tones
            .get(start..end)
            .map_or(usize::MAX, |band| band.iter().sum::<usize>());
        if score < best_score {
            best_score = score;
            best = backdrop;
        }
    }
    best
}

/// Composite an RGBA buffer onto the backdrop chosen for it.
///
/// The output is packed RGB. `None` is returned for empty dimensions or a
/// buffer shorter than `width * height * 4`; a caller never receives a
/// partially composited image.
#[must_use]
pub fn flatten_transparency(rgba: &[u8], width: usize, height: usize) -> Option<Vec<u8>> {
    let pixels = width.checked_mul(height)?;
    if pixels == 0 || rgba.len() < pixels.checked_mul(4)? {
        return None;
    }
    let backdrop = choose_transparency_backdrop(rgba);
    let mut output = Vec::with_capacity(pixels.checked_mul(3)?);
    for pixel in rgba.as_chunks::<4>().0.iter().take(pixels) {
        let alpha = u32::from(pixel[3]);
        for (channel, background) in pixel.iter().zip(backdrop) {
            let value = (u32::from(*channel) * alpha
                + u32::from(background) * (255_u32.saturating_sub(alpha))
                + 127)
                / 255;
            output.push(u8::try_from(value).unwrap_or(u8::MAX));
        }
    }
    Some(output)
}

/// Shared auxiliary multimodal completion backend.
#[derive(Clone)]
struct MultimodalBackend {
    provider: Arc<dyn LlmProvider>,
    /// Provider label the route was configured with, used by the tool-media veto.
    provider_name: String,
    model: String,
}

/// Outcome of one auxiliary completion after a blank-reasoning retry.
enum AuxiliaryCompletion {
    /// Non-blank analysis text, redacted before it is returned, with whether
    /// the provider stopped at its output limit.
    Analysis {
        /// Visible analysis text, already redacted.
        text: String,
        /// Whether `finish_reason` was the output limit.
        cut: bool,
    },
    /// Both attempts returned only whitespace for a non-limit reason.
    Empty,
    /// The output limit was spent without any visible text.
    OutputLimit,
    /// A provider request failed; the message is already redacted.
    Failed(String),
}

/// Notice appended to a vision reply stopped at the provider's output limit.
const LENGTH_CUT_NOTE: &str = "\n\n[Incomplete: the vision model hit its output limit \
(finish_reason=length) before finishing, so the analysis above is cut off. Ask a narrower \
question, or crop an image with `region`, to get the rest.]";

/// Failure text when hidden reasoning spent the whole output budget.
const OUTPUT_LIMIT_EMPTY: &str = "the vision model hit its output limit \
(finish_reason=length) before writing any visible text. Ask a narrower question";

/// Whether a provider stop reason names the output limit.
fn finish_reason_is_length(reason: &str) -> bool {
    reason.trim().eq_ignore_ascii_case("length")
}

impl MultimodalBackend {
    /// Complete one auxiliary request, retrying a blank reply exactly once.
    ///
    /// A non-blank reply, even one with surrounding whitespace, is returned
    /// unchanged on the first attempt unless it stopped at the output limit, in
    /// which case the caller is told so the partial text is not presented as a
    /// finished analysis. Provider failures are terminal and are never retried
    /// through this path.
    async fn complete_analysis(
        &self,
        kind: &str,
        request: &ChatRequest,
        secrets: &SecretScope,
    ) -> AuxiliaryCompletion {
        for attempt in 0..2 {
            match self.provider.complete(request, None).await {
                Ok(response) => {
                    let cut = finish_reason_is_length(&response.finish_reason);
                    if cut {
                        tracing::warn!(
                            "{kind} LLM stopped at its output limit (finish_reason=length)"
                        );
                    }
                    let analysis = Redactor::redact_text(&response.message.content, Some(secrets));
                    if !analysis.trim().is_empty() {
                        return AuxiliaryCompletion::Analysis {
                            text: analysis,
                            cut,
                        };
                    }
                    if attempt == 0 {
                        tracing::warn!(
                            "{kind} provider returned a blank analysis; retrying exactly once"
                        );
                        continue;
                    }
                    if cut {
                        return AuxiliaryCompletion::OutputLimit;
                    }
                }
                Err(error) => {
                    return AuxiliaryCompletion::Failed(format!(
                        "{kind} provider request failed: {}",
                        Redactor::redact_text(&error.to_string(), Some(secrets))
                    ));
                }
            }
        }
        AuxiliaryCompletion::Empty
    }
}

/// Analyze one image from a confined file, public HTTPS URL, or inline data URL.
#[derive(Clone)]
pub struct VisionAnalyzeTool {
    backend: Option<MultimodalBackend>,
    native_tool_images: bool,
    /// The active agent already saw its model refuse tool-result images.
    tool_images_refused: bool,
    embed_target_bytes: usize,
}

impl Default for VisionAnalyzeTool {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for VisionAnalyzeTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("VisionAnalyzeTool")
            .field("provider_configured", &self.backend.is_some())
            .field("native_tool_images", &self.native_tool_images)
            .field("tool_images_refused", &self.tool_images_refused)
            .field("embed_target_bytes", &self.embed_target_bytes)
            .finish()
    }
}

impl VisionAnalyzeTool {
    /// Construct an offline tool that returns structured configuration errors.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            backend: None,
            native_tool_images: false,
            tool_images_refused: false,
            embed_target_bytes: DEFAULT_NATIVE_TOOL_IMAGE_BUDGET_BYTES,
        }
    }

    /// Enable the native fast path that returns the image itself to the main model.
    ///
    /// Enable this only when the active main route accepts image parts inside a
    /// tool result (see `hermes_agent::image_replay::ToolImageRoute`). The
    /// image is retained under the active profile store and named by an
    /// `[Image attached at: <path>]` hint so a rebuilt turn re-attaches it.
    #[must_use]
    pub fn with_native_tool_images(mut self, enabled: bool) -> Self {
        self.native_tool_images = enabled;
        self
    }

    /// Record that the running agent saw its model refuse tool-result images.
    ///
    /// A refused route takes the text path up front: message preparation would
    /// otherwise strip the pixels and leave "image loaded" text behind. The
    /// flag is per tool instance because tool descriptions and availability are
    /// shared between chats.
    #[must_use]
    pub const fn with_tool_images_refused(mut self, refused: bool) -> Self {
        self.tool_images_refused = refused;
        self
    }

    /// Set the decoded-byte target for one embedded native image.
    ///
    /// A payload above this budget is not retained natively: the tool falls
    /// back to text analysis instead of silently ignoring `vision.embed_target_bytes`.
    #[must_use]
    pub fn with_native_image_budget(mut self, embed_target_bytes: usize) -> Self {
        self.embed_target_bytes = embed_target_bytes;
        self
    }

    /// Attach the provider and model used for non-streaming image analysis.
    #[must_use]
    pub fn with_provider(provider: Arc<dyn LlmProvider>, model: impl Into<String>) -> Self {
        let provider_name = provider.name().to_owned();
        let model = model.into().trim().to_owned();
        let backend = if model.is_empty() {
            None
        } else {
            Some(MultimodalBackend {
                provider,
                provider_name,
                model,
            })
        };
        Self {
            backend,
            native_tool_images: false,
            tool_images_refused: false,
            embed_target_bytes: DEFAULT_NATIVE_TOOL_IMAGE_BUDGET_BYTES,
        }
    }

    /// Override the provider label used by the Gemini tool-media veto.
    ///
    /// [`Self::with_provider`] records the wrapped client's own name. A generic
    /// adapter can expose a different label than the configured provider, so
    /// this pins the label the route actually uses.
    #[must_use]
    pub fn with_route_provider(mut self, provider: impl Into<String>) -> Self {
        if let Some(backend) = self.backend.as_mut() {
            backend.provider_name = provider.into().trim().to_ascii_lowercase();
        }
        self
    }

    /// Whether this route cannot carry images inside a tool result.
    fn route_drops_tool_media(&self) -> bool {
        self.backend
            .as_ref()
            .is_some_and(|backend| gemini_drops_tool_media(&backend.provider_name, &backend.model))
    }

    /// Return the retained image as a native tool result when the fast path is on.
    ///
    /// The bytes are committed under the active profile store and the returned
    /// text names the exact retained path, so every rebuilt turn can re-attach
    /// the identical image. Any retention failure or an image above the
    /// configured embed target falls back to ordinary text analysis instead of
    /// failing the tool. Hashing and atomic publication run on the blocking
    /// pool so the async executor never stalls on image-sized I/O.
    async fn native_tool_result(
        &self,
        question: &str,
        image: &ImageInput,
        ctx: &ToolContext,
    ) -> Option<ToolResult> {
        if !native_vision_for_this_call(self.native_tool_images, self.tool_images_refused)
            || self.route_drops_tool_media()
        {
            return None;
        }
        if image.decoded_len() > self.embed_target_bytes {
            return None;
        }
        let store = ToolImageStore::for_home(&ctx.hermes_home);
        let pending = image.clone();
        let retained = match tokio::task::spawn_blocking(move || store.retain(&pending)).await {
            Ok(Ok(Some(retained))) => retained,
            Ok(Ok(None)) => return None,
            Ok(Err(_)) | Err(_) => {
                tracing::warn!(
                    "native vision image could not be retained; falling back to text analysis"
                );
                return None;
            }
        };
        let mut text = String::from(
            "Image loaded into your context - you can see it natively now. Use your built-in vision to answer the user.",
        );
        if !question.trim().is_empty() {
            text.push_str("\n\nQuestion: ");
            text.push_str(question.trim());
        }
        text.push_str("\n\n");
        text.push_str(retained.hint());
        text.push_str("\n[screenshot");
        if let Some(detail) = retained.image().detail.as_deref() {
            text.push_str(" detail=");
            text.push_str(detail);
        }
        text.push(']');
        let hint = retained.hint().to_owned();
        let image = retained.into_image();
        Some(ToolResult::ok(text).with_native_image(image, hint))
    }

    async fn analyze(
        &self,
        question: String,
        region: Option<[u64; 4]>,
        image: ImageInput,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        let Some(backend) = &self.backend else {
            return Ok(structured_failure(
                "vision provider is not configured",
                ctx.secrets.as_ref(),
                "vision analysis failed",
            ));
        };
        let media_type = image.media_type.clone();
        let bytes = image.decoded_len();
        let prompt = match region {
            Some([x1, y1, x2, y2]) => format!(
                "{question}\n\nAnalyze only the rectangular region [x1={x1}, y1={y1}, x2={x2}, y2={y2}]."
            ),
            None => question,
        };
        tracing::debug!(
            prompt_size = %prompt_size_note(&prompt),
            media_type = %media_type,
            image_bytes = bytes,
            "vision analysis request prepared"
        );
        let request = ChatRequest {
            model: backend.model.clone(),
            messages: vec![Message::with_images(prompt, vec![image])],
            tools: Vec::new(),
            max_tokens: Some(4_096),
            temperature: None,
            stream: false,
            reasoning_effort: None,
            thinking_budget: None,
            tool_choice: None,
            service_tier: None,
            response_format: None,
            extra_body: std::collections::BTreeMap::new(),
            auxiliary_metadata: None,
            watched_turn_fast_retry: None,
        };
        let analysis = match backend
            .complete_analysis("vision", &request, ctx.secrets.as_ref())
            .await
        {
            AuxiliaryCompletion::Analysis { text, cut } => bounded_analysis_with_cut(&text, cut),
            AuxiliaryCompletion::Empty => {
                return Ok(structured_failure(
                    "vision provider returned an empty analysis",
                    ctx.secrets.as_ref(),
                    "vision analysis failed",
                ));
            }
            AuxiliaryCompletion::OutputLimit => {
                return Ok(structured_failure(
                    OUTPUT_LIMIT_EMPTY,
                    ctx.secrets.as_ref(),
                    "vision analysis failed",
                ));
            }
            AuxiliaryCompletion::Failed(message) => {
                return Ok(structured_failure(
                    message,
                    ctx.secrets.as_ref(),
                    "vision analysis failed",
                ));
            }
        };
        let value = json!({
            "success": true,
            "analysis": analysis,
            "media_type": media_type,
            "bytes": bytes,
        });
        let output =
            bounded_compact_json(&value, MAX_ANALYSIS_BYTES + 4_096, "vision analysis output")?;
        Ok(ToolResult {
            output,
            is_error: false,
            metadata: value,
        })
    }
}

#[async_trait]
impl Tool for VisionAnalyzeTool {
    fn name(&self) -> &str {
        "vision_analyze"
    }

    fn description(&self) -> &str {
        "Analyze a PNG, JPEG, GIF, or WebP image from a confined file path, public HTTPS URL, or base64 data URL, optionally limited to a rectangular region."
    }

    fn toolset(&self) -> &str {
        "vision"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "image_url": {
                    "type": "string",
                    "description": "Public HTTPS URL, confined local file path, or data:image/<type>;base64 URL."
                },
                "question": {
                    "type": "string",
                    "description": "Question to answer about the image."
                },
                "region": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "Optional rectangle [x1, y1, x2, y2] with x2 > x1 and y2 > y1."
                }
            },
            "required": ["image_url", "question"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let source = required_string(&args, "image_url")?;
        let question = required_string(&args, "question")?;
        if question.len() > MAX_QUESTION_BYTES {
            return Err(HermesError::Validation(format!(
                "'question' exceeds the {MAX_QUESTION_BYTES}-byte limit"
            )));
        }
        let region = parse_region(&args)?;
        let image = ingest_image(source, ctx).await?;
        if native_vision_for_this_call(self.native_tool_images, self.tool_images_refused)
            && !self.route_drops_tool_media()
        {
            let native_question = match region {
                Some([x1, y1, x2, y2]) => format!(
                    "{question}\n\nAnalyze only the rectangular region [x1={x1}, y1={y1}, x2={x2}, y2={y2}]."
                ),
                None => question.to_owned(),
            };
            if let Some(result) = self.native_tool_result(&native_question, &image, ctx).await {
                return Ok(result);
            }
        }
        self.analyze(question.to_owned(), region, image, ctx).await
    }
}

/// Analyze one video from a confined file or public HTTPS URL.
#[derive(Clone, Default)]
pub struct VideoAnalyzeTool {
    backend: Option<MultimodalBackend>,
    hosted: Option<HostedVideoBackend>,
}

#[derive(Clone)]
struct HostedVideoBackend {
    transport: Arc<dyn HostedVideoReadTransport>,
    route: HostedVideoRoute,
}

impl std::fmt::Debug for VideoAnalyzeTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("VideoAnalyzeTool")
            .field("provider_configured", &self.backend.is_some())
            .field("hosted_configured", &self.hosted.is_some())
            .finish()
    }
}

impl VideoAnalyzeTool {
    /// Construct an offline tool that returns structured configuration errors.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            backend: None,
            hosted: None,
        }
    }

    /// Attach the provider and model used for non-streaming video analysis.
    #[must_use]
    pub fn with_provider(provider: Arc<dyn LlmProvider>, model: impl Into<String>) -> Self {
        let provider_name = provider.name().to_owned();
        let model = model.into().trim().to_owned();
        let backend = if model.is_empty() {
            None
        } else {
            Some(MultimodalBackend {
                provider,
                provider_name,
                model,
            })
        };
        Self {
            backend,
            hosted: None,
        }
    }

    /// Attach the official OpenAI API hosted-video transport.
    ///
    /// The transport is only invoked when the base URL, model, and absence of
    /// function tools satisfy [`HostedVideoRoute::eligible`]. Any hosted
    /// failure falls back to the configured multimodal provider.
    #[must_use]
    pub fn with_hosted_video_read(
        mut self,
        transport: Arc<dyn HostedVideoReadTransport>,
        base_url: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        self.hosted = Some(HostedVideoBackend {
            transport,
            route: HostedVideoRoute::new(base_url, model, false),
        });
        self
    }

    async fn analyze(
        &self,
        question: String,
        video: VideoInput,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        let media_type = video.media_type.clone();
        let bytes = video.decoded_len();
        let prompt = format!(
            "Fully describe and explain everything happening in this video, \
including visual content, motion, audio cues, text overlays, and scene \
transitions. Then answer the following question:\n\n{question}"
        );
        if let Some(hosted) = &self.hosted {
            let extension = match media_type.as_str() {
                "video/webm" => "webm",
                "video/mov" => "mov",
                "video/mpeg" => "mpeg",
                _ => "mp4",
            };
            let file_name = format!("clip.{extension}");
            if let Some(answer) = analyze_video_via_hosted_read(
                hosted.transport.as_ref(),
                &hosted.route,
                &file_name,
                &video,
                &prompt,
            )
            .await
            {
                let answer = Redactor::redact_text(&answer, Some(ctx.secrets.as_ref()));
                let analysis = bounded_text(&answer, MAX_ANALYSIS_BYTES);
                return Self::successful_result(&media_type, bytes, &analysis);
            }
        }
        let Some(backend) = &self.backend else {
            return Ok(structured_failure(
                "video provider is not configured",
                ctx.secrets.as_ref(),
                "video analysis failed",
            ));
        };
        let request = ChatRequest {
            model: backend.model.clone(),
            messages: vec![Message::with_videos(prompt, vec![video])],
            tools: Vec::new(),
            max_tokens: Some(4_096),
            temperature: None,
            stream: false,
            reasoning_effort: None,
            thinking_budget: None,
            tool_choice: None,
            service_tier: None,
            response_format: None,
            extra_body: std::collections::BTreeMap::new(),
            auxiliary_metadata: None,
            watched_turn_fast_retry: None,
        };
        let analysis = match backend
            .complete_analysis("video", &request, ctx.secrets.as_ref())
            .await
        {
            AuxiliaryCompletion::Analysis { text, cut } => bounded_analysis_with_cut(&text, cut),
            AuxiliaryCompletion::Empty => {
                return Ok(structured_failure(
                    "video provider returned an empty analysis",
                    ctx.secrets.as_ref(),
                    "video analysis failed",
                ));
            }
            AuxiliaryCompletion::OutputLimit => {
                return Ok(structured_failure(
                    OUTPUT_LIMIT_EMPTY,
                    ctx.secrets.as_ref(),
                    "video analysis failed",
                ));
            }
            AuxiliaryCompletion::Failed(message) => {
                return Ok(structured_failure(
                    message,
                    ctx.secrets.as_ref(),
                    "video analysis failed",
                ));
            }
        };
        Self::successful_result(&media_type, bytes, &analysis)
    }

    fn successful_result(
        media_type: &str,
        bytes: usize,
        analysis: &str,
    ) -> HermesResult<ToolResult> {
        let value = json!({
            "success": true,
            "analysis": analysis,
            "media_type": media_type,
            "bytes": bytes,
        });
        let output =
            bounded_compact_json(&value, MAX_ANALYSIS_BYTES + 4_096, "video analysis output")?;
        Ok(ToolResult {
            output,
            is_error: false,
            metadata: value,
        })
    }
}

#[async_trait]
impl Tool for VideoAnalyzeTool {
    fn name(&self) -> &str {
        "video_analyze"
    }

    fn description(&self) -> &str {
        "Analyze an MP4, WebM, MOV, AVI, MKV, or MPEG video from a confined local file path or public HTTPS URL through a video-capable multimodal provider. Use this for video files; for images use vision_analyze instead. Large videos over 20 MB may be slow; the hard ceiling is 50 MB."
    }

    fn toolset(&self) -> &str {
        "video"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "video_url": {
                    "type": "string",
                    "description": "Video URL (http/https) or local file path to analyze."
                },
                "question": {
                    "type": "string",
                    "description": "Your specific question about the video. The analysis describes what happens in the video and answers your question."
                }
            },
            "required": ["video_url", "question"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let source = required_string(&args, "video_url")?;
        let question = required_string(&args, "question")?;
        if question.len() > MAX_QUESTION_BYTES {
            return Err(HermesError::Validation(format!(
                "'question' exceeds the {MAX_QUESTION_BYTES}-byte limit"
            )));
        }
        if source.len() > MAX_VIDEO_URL_BYTES {
            return Err(HermesError::Validation(format!(
                "'video_url' exceeds the {MAX_VIDEO_URL_BYTES}-byte limit"
            )));
        }
        let video = ingest_video(source, ctx).await?;
        self.analyze(question.to_owned(), video, ctx).await
    }
}

/// Materialize a video from a confined local file or a public HTTPS URL.
///
/// `data:` URLs are rejected: upstream resolves videos from terminal-backed
/// paths, local files, or remote URLs only.
async fn ingest_video(source: &str, ctx: &ToolContext) -> HermesResult<VideoInput> {
    let source = source.strip_prefix("file://").unwrap_or(source);
    if source.starts_with("data:") {
        return Err(HermesError::Validation(
            "video data URLs are not supported; provide an HTTP(S) URL or local file path"
                .to_owned(),
        ));
    }
    if let Some((scheme, _)) = source.split_once("://") {
        if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
            return fetch_remote_video(source, ctx.secrets.as_ref()).await;
        }
        return Err(HermesError::Validation(
            "only HTTP(S) video URLs are supported".to_owned(),
        ));
    }
    read_local_video(Path::new(source), ctx).await
}

/// Run one blocking local-media read on a blocking worker.
///
/// A local image or video file can be many megabytes, and reading it parks
/// the thread on the disk. On an async worker that stall would hold every
/// task sharing the worker, so the read runs on a blocking worker instead and
/// the caller is only woken when the bytes are in hand.
async fn run_blocking_read<T, F>(read: F, kind: &str) -> HermesResult<T>
where
    F: FnOnce() -> HermesResult<T> + Send + 'static,
    T: Send + 'static,
{
    tokio::task::spawn_blocking(read)
        .await
        .map_err(|error| HermesError::Tool(format!("{kind} read task failed: {error}")))?
}

/// Everything one local media read needs from the tool context, owned so the
/// blocking read can leave the async worker.
struct LocalMediaRead {
    path: PathBuf,
    workspace_root: PathBuf,
    hermes_home: hermes_core::HermesHome,
    policy: hermes_security::PathPolicy,
}

/// How a file-safety denial is reported for one media kind.
type MediaDenial = fn(OutboundPathDenial) -> HermesError;

impl LocalMediaRead {
    fn new(path: &Path, ctx: &ToolContext) -> Self {
        Self {
            path: path.to_path_buf(),
            workspace_root: ctx.workspace_root.clone(),
            hermes_home: ctx.hermes_home.clone(),
            policy: ctx.path_policy.clone(),
        }
    }

    /// Refuse a path that climbs out of where it was given.
    fn refuse_parent_segments(&self, kind: &str) -> HermesResult<()> {
        if self
            .path
            .components()
            .any(|component| matches!(component, Component::ParentDir))
        {
            return Err(HermesError::Security(format!(
                "{kind} path must not contain '..' components"
            )));
        }
        Ok(())
    }

    /// Pass the path-level gates: the raw path, the anchored request, and
    /// the policy the resolved path is checked against afterwards.
    fn path_gates(&self, deny: MediaDenial) -> HermesResult<OutboundSafetyPolicy> {
        check_raw_path(&self.path).map_err(deny)?;
        let anchored = if self.path.is_absolute() {
            self.path.clone()
        } else {
            strip_windows_verbatim_drive(&self.workspace_root).join(&self.path)
        };
        let safety =
            file_safety_policy_for(&self.workspace_root, &self.hermes_home).map_err(deny)?;
        safety.check_read_path(&anchored).map_err(deny)?;
        Ok(safety)
    }

    /// Open the file confined to the workspace, checking where the open
    /// actually resolved before anything is read from it.
    fn open_confined(
        &self,
        safety: &OutboundSafetyPolicy,
        deny: MediaDenial,
    ) -> HermesResult<std::fs::File> {
        let (file, resolved) = self.policy.open_read_resolved(&self.path)?;
        safety.check_read_path(&resolved).map_err(deny)?;
        Ok(file)
    }

    /// Read at most `limit` bytes from an open file.
    ///
    /// The size is checked on the open handle before anything is read, and
    /// the read is bounded again, so a file that grows in between is cut off.
    fn read_bounded(file: &std::fs::File, limit: u64, kind: &str) -> HermesResult<Vec<u8>> {
        let too_large =
            || HermesError::Validation(format!("{kind} exceeds the {limit}-byte raw size limit"));
        if file.metadata()?.len() > limit {
            return Err(too_large());
        }
        let mut bytes = Vec::new();
        file.take(limit.saturating_add(1)).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > limit {
            return Err(too_large());
        }
        Ok(bytes)
    }

    /// Read a video inside the workspace after every file-safety gate passes.
    ///
    /// Security gates run before the extension allowlist so credential paths
    /// and symlink escapes are refused by policy; the extension check then
    /// rejects unsupported formats before any file is opened.
    fn video(&self) -> HermesResult<VideoInput> {
        self.refuse_parent_segments("video")?;
        let safety = self.path_gates(video_file_safety_error)?;
        let media_type = detect_video_mime_type(&self.path)
            .ok_or_else(|| unsupported_video_extension(&self.path))?;
        let file = self.open_confined(&safety, video_file_safety_error)?;
        let bytes = Self::read_bounded(&file, MAX_VIDEO_BYTES_U64, "video")?;
        video_from_bytes(&bytes, Some(media_type))
    }

    /// Read an image inside the workspace after every file-safety gate passes.
    fn image(&self) -> HermesResult<ImageInput> {
        self.refuse_parent_segments("image")?;
        let safety = self.path_gates(file_safety_error)?;
        let file = self.open_confined(&safety, file_safety_error)?;
        let bytes = Self::read_bounded(&file, MAX_IMAGE_BYTES_U64, "image")?;
        image_from_bytes(&bytes, None)
    }
}

/// Read a video inside the workspace after every file-safety gate passes.
///
/// The gates and the bounded read of a file that can be tens of megabytes run
/// on a blocking worker, so a slow disk never stalls the async workers.
async fn read_local_video(path: &Path, ctx: &ToolContext) -> HermesResult<VideoInput> {
    let read = LocalMediaRead::new(path, ctx);
    run_blocking_read(move || read.video(), "video").await
}

fn video_file_safety_error(denial: OutboundPathDenial) -> HermesError {
    HermesError::Security(format!(
        "video path refused by file-safety policy: {denial}"
    ))
}

/// Download a video after SSRF validation, refusing redirects entirely.
async fn fetch_remote_video(raw_url: &str, secrets: &SecretScope) -> HermesResult<VideoInput> {
    let parsed = Url::parse(raw_url)
        .map_err(|_| HermesError::Security("video URL is invalid".to_owned()))?;
    if parsed.scheme() != "https" {
        return Err(HermesError::Security("video URL must use HTTPS".to_owned()));
    }
    SsrfPolicy::validate_url(raw_url, false)
        .map_err(|_| HermesError::Security("video URL was rejected by SSRF policy".to_owned()))?;
    let (validated_url, addresses) = resolve_and_validate_url_bounded(raw_url.to_owned(), false)
        .await
        .map_err(|error| video_resolution_error(&error))?;
    let declared_media_type = detect_video_mime_type(Path::new(parsed.path()));
    let client = video_client(&validated_url, &addresses, secrets)?;
    let response = client
        .get(validated_url)
        .send()
        .await
        .map_err(|error| video_request_error(error, secrets))?;
    if !response.status().is_success() {
        return Err(HermesError::Tool(format!(
            "video request returned HTTP {}",
            response.status().as_u16()
        )));
    }
    if response
        .content_length()
        .is_some_and(|length| length > MAX_VIDEO_BYTES_U64)
    {
        return Err(HermesError::Validation(format!(
            "remote video exceeds the {MAX_VIDEO_BYTES}-byte raw size limit"
        )));
    }
    let bytes = read_remote_video_body(response, secrets).await?;
    video_from_bytes(&bytes, declared_media_type)
}

fn video_resolution_error(error: &HermesError) -> HermesError {
    match error {
        HermesError::Security(_) => {
            HermesError::Security("video URL was rejected by SSRF policy".to_owned())
        }
        HermesError::Timeout(_) => {
            HermesError::Timeout("video URL resolution timed out".to_owned())
        }
        _ => HermesError::Tool("video URL could not be resolved safely".to_owned()),
    }
}

fn video_client(
    validated_url: &Url,
    addresses: &[std::net::SocketAddr],
    secrets: &SecretScope,
) -> HermesResult<Client> {
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(Policy::none())
        .no_proxy()
        .connect_timeout(VIDEO_DOWNLOAD_TIMEOUT)
        .timeout(VIDEO_DOWNLOAD_TIMEOUT)
        .user_agent(concat!("hermes-tools/", env!("CARGO_PKG_VERSION")));
    if let Some(Host::Domain(domain)) = validated_url.host() {
        builder = builder.resolve_to_addrs(domain, addresses);
    }
    builder
        .build()
        .map_err(|error| video_request_error(error, secrets))
}

async fn read_remote_video_body(
    mut response: Response,
    secrets: &SecretScope,
) -> HermesResult<Vec<u8>> {
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| video_request_error(error, secrets))?
    {
        if bytes.len().saturating_add(chunk.len()) > MAX_VIDEO_BYTES {
            return Err(HermesError::Validation(format!(
                "remote video exceeds the {MAX_VIDEO_BYTES}-byte raw size limit"
            )));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

fn video_request_error(error: reqwest::Error, secrets: &SecretScope) -> HermesError {
    let message = Redactor::redact_text(
        &format!("video request failed: {}", error.without_url()),
        Some(secrets),
    );
    HermesError::Tool(message)
}

/// Build a video from raw bytes, sniffing the container when nothing is declared.
fn video_from_bytes(bytes: &[u8], declared_media_type: Option<&str>) -> HermesResult<VideoInput> {
    let media_type = declared_media_type.or_else(|| sniff_video_media_type(bytes));
    let media_type = media_type.ok_or_else(|| {
        HermesError::Validation(
            "input is not a supported MP4, WebM, MOV, AVI, MKV, or MPEG video".to_owned(),
        )
    })?;
    let video = VideoInput::from_bytes(media_type, bytes)?;
    if video.data_base64.len() > MAX_VIDEO_BASE64_BYTES {
        return Err(HermesError::Validation(format!(
            "video exceeds the {MAX_VIDEO_BASE64_BYTES}-byte base64 size limit"
        )));
    }
    Ok(video)
}

/// Sniff a supported video MIME type from fixed container header bytes.
///
/// AVI and Matroska containers fall back to the MP4 declaration, mirroring
/// the upstream extension mapping. A lone `0x47` sync byte proves nothing, so
/// transport streams must repeat the 188-byte packet rhythm and M2TS must
/// repeat it behind its 4-byte timecode prefix before either counts as MPEG.
fn sniff_video_media_type(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 8 && &bytes[4..8] == b"ftyp" {
        Some("video/mp4")
    } else if bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        Some("video/webm")
    } else if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"AVI " {
        Some("video/mp4")
    } else if is_mpeg_stream(bytes) {
        Some("video/mpeg")
    } else {
        None
    }
}

/// Whether the bytes carry a genuine MPEG program, transport, or M2TS stream.
fn is_mpeg_stream(bytes: &[u8]) -> bool {
    bytes.starts_with(&[0x00, 0x00, 0x01, 0xBA])
        || bytes.starts_with(&[0x00, 0x00, 0x01, 0xB3])
        || (bytes.len() >= 376 && bytes[0] == 0x47 && bytes[188] == 0x47)
        || (bytes.len() >= 384 && bytes[4] == 0x47 && bytes[196] == 0x47)
}

fn required_string<'a>(args: &'a Value, key: &str) -> HermesResult<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| HermesError::Validation(format!("'{key}' must be a non-empty string")))
}

fn parse_region(args: &Value) -> HermesResult<Option<[u64; 4]>> {
    let Some(value) = args.get("region").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let values = value.as_array().ok_or_else(|| {
        HermesError::Validation(
            "'region' must be an array of four non-negative integers".to_owned(),
        )
    })?;
    if values.len() != 4 {
        return Err(HermesError::Validation(
            "'region' must contain exactly four integers".to_owned(),
        ));
    }
    let mut region = [0_u64; 4];
    for (target, value) in region.iter_mut().zip(values) {
        *target = value.as_u64().ok_or_else(|| {
            HermesError::Validation("'region' coordinates must be non-negative integers".to_owned())
        })?;
    }
    if region[2] <= region[0] || region[3] <= region[1] {
        return Err(HermesError::Validation(
            "'region' requires x2 > x1 and y2 > y1".to_owned(),
        ));
    }
    Ok(Some(region))
}

async fn ingest_image(source: &str, ctx: &ToolContext) -> HermesResult<ImageInput> {
    if let Some(data_url) = source.strip_prefix("data:") {
        return ingest_data_url(data_url);
    }
    if let Some((scheme, _)) = source.split_once("://") {
        if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
            return fetch_remote_image(source, ctx.secrets.as_ref()).await;
        }
        return Err(HermesError::Validation(
            "only HTTPS image URLs are supported".to_owned(),
        ));
    }
    read_local_image(Path::new(source), ctx).await
}

fn ingest_data_url(data_url: &str) -> HermesResult<ImageInput> {
    let (metadata, payload) = data_url
        .split_once(',')
        .ok_or_else(|| HermesError::Validation("invalid image data URL".to_owned()))?;
    let declared = metadata.strip_suffix(";base64").ok_or_else(|| {
        HermesError::Validation("image data URL must use base64 encoding".to_owned())
    })?;
    // An unsupported declaration is refused before byte sniffing can relabel
    // it. Within the supported set, magic bytes correct a mismatched label.
    let declared =
        hermes_providers::canonical_inline_image_media_type(declared).ok_or_else(|| {
            HermesError::Validation("image data URL has an unsupported media type".to_owned())
        })?;
    let media_type = hermes_providers::sniff_inline_image_base64_head(payload).unwrap_or(declared);
    ImageInput::new(media_type, payload, None)
}

/// Read an image inside the workspace after every file-safety gate passes.
///
/// The gates and the bounded read of a file that can be several megabytes run
/// on a blocking worker, so a slow disk never stalls the async workers.
async fn read_local_image(path: &Path, ctx: &ToolContext) -> HermesResult<ImageInput> {
    let read = LocalMediaRead::new(path, ctx);
    run_blocking_read(move || read.image(), "image").await
}

fn file_safety_error(denial: OutboundPathDenial) -> HermesError {
    HermesError::Security(format!(
        "image path refused by file-safety policy: {denial}"
    ))
}

async fn fetch_remote_image(raw_url: &str, secrets: &SecretScope) -> HermesResult<ImageInput> {
    let parsed = Url::parse(raw_url)
        .map_err(|_| HermesError::Security("image URL is invalid".to_owned()))?;
    if parsed.scheme() != "https" {
        return Err(HermesError::Security("image URL must use HTTPS".to_owned()));
    }
    SsrfPolicy::validate_url(raw_url, false)
        .map_err(|_| HermesError::Security("image URL was rejected by SSRF policy".to_owned()))?;
    let (validated_url, addresses) = resolve_and_validate_url_bounded(raw_url.to_owned(), false)
        .await
        .map_err(|error| remote_resolution_error(&error))?;
    let client = vision_client(&validated_url, &addresses, secrets)?;
    let response = client
        .get(validated_url)
        .send()
        .await
        .map_err(|error| request_error(error, secrets))?;
    if !response.status().is_success() {
        return Err(HermesError::Tool(format!(
            "image request returned HTTP {}",
            response.status().as_u16()
        )));
    }
    if response
        .content_length()
        .is_some_and(|length| length > MAX_IMAGE_BYTES_U64)
    {
        return Err(HermesError::Validation(format!(
            "remote image exceeds the {MAX_IMAGE_BYTES}-byte raw size limit"
        )));
    }
    let declared_media_type = remote_media_type(&response)?;
    let bytes = read_remote_body(response, secrets).await?;
    image_from_bytes(&bytes, declared_media_type.as_deref())
}

fn remote_resolution_error(error: &HermesError) -> HermesError {
    match error {
        HermesError::Security(_) => {
            HermesError::Security("image URL was rejected by SSRF policy".to_owned())
        }
        HermesError::Timeout(_) => {
            HermesError::Timeout("image URL resolution timed out".to_owned())
        }
        _ => HermesError::Tool("image URL could not be resolved safely".to_owned()),
    }
}

fn vision_client(
    validated_url: &Url,
    addresses: &[std::net::SocketAddr],
    secrets: &SecretScope,
) -> HermesResult<Client> {
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(Policy::none())
        .no_proxy()
        .connect_timeout(VISION_TIMEOUT)
        .timeout(VISION_TIMEOUT)
        .user_agent(concat!("hermes-tools/", env!("CARGO_PKG_VERSION")));
    if let Some(Host::Domain(domain)) = validated_url.host() {
        builder = builder.resolve_to_addrs(domain, addresses);
    }
    builder
        .build()
        .map_err(|error| request_error(error, secrets))
}

fn remote_media_type(response: &Response) -> HermesResult<Option<String>> {
    let Some(value) = response.headers().get(CONTENT_TYPE) else {
        return Ok(None);
    };
    let value = value.to_str().map_err(|_| {
        HermesError::Validation("remote image has a non-UTF-8 Content-Type".to_owned())
    })?;
    let media_type = value
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if !matches!(
        media_type.as_str(),
        "image/png" | "image/jpeg" | "image/jpg" | "image/gif" | "image/webp"
    ) {
        return Err(HermesError::Validation(
            "remote response Content-Type is not a supported raster image".to_owned(),
        ));
    }
    Ok(Some(media_type))
}

async fn read_remote_body(mut response: Response, secrets: &SecretScope) -> HermesResult<Vec<u8>> {
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| request_error(error, secrets))?
    {
        if bytes.len().saturating_add(chunk.len()) > MAX_IMAGE_BYTES {
            return Err(HermesError::Validation(format!(
                "remote image exceeds the {MAX_IMAGE_BYTES}-byte raw size limit"
            )));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

fn request_error(error: reqwest::Error, secrets: &SecretScope) -> HermesError {
    let message = Redactor::redact_text(
        &format!("image request failed: {}", error.without_url()),
        Some(secrets),
    );
    HermesError::Tool(message)
}

fn image_from_bytes(bytes: &[u8], declared_media_type: Option<&str>) -> HermesResult<ImageInput> {
    // Magic bytes are authoritative: the declared type is only a hint, used as
    // the label when the bytes are unrecognized, and the constructor then
    // refuses bytes that do not carry that label's signature.
    let media_type = hermes_providers::sniff_inline_image_media_type(bytes)
        .or_else(|| {
            declared_media_type.and_then(hermes_providers::canonical_inline_image_media_type)
        })
        .ok_or_else(|| {
            HermesError::Validation(
                "input is not a supported PNG, JPEG, GIF, or WebP image".to_owned(),
            )
        })?;
    ImageInput::from_bytes(media_type, bytes, None)
}

fn bounded_text(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    text[..text.floor_char_boundary(max_bytes)].to_owned()
}

/// Bound partial analysis text and append the cut-off notice after the bound,
/// so the notice survives even when the visible text filled the budget.
fn bounded_analysis_with_cut(text: &str, cut: bool) -> String {
    let mut analysis = bounded_text(text, MAX_ANALYSIS_BYTES);
    if cut {
        analysis.push_str(LENGTH_CUT_NOTE);
    }
    analysis
}

fn structured_failure(
    message: impl Into<String>,
    secrets: &SecretScope,
    fallback: &str,
) -> ToolResult {
    let message = Redactor::redact_text(&message.into(), Some(secrets));
    let message: String = message.chars().take(MAX_ERROR_CHARS).collect();
    let metadata = json!({"success": false, "error": message});
    let output = match serde_json::to_string(&metadata) {
        Ok(output) => output,
        Err(_) => format!("{{\"success\":false,\"error\":\"{fallback}\"}}"),
    };
    ToolResult {
        output,
        is_error: true,
        metadata,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::Path as TestPath;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use hermes_core::{Role, TokenUsage};
    use hermes_providers::{ChatResponse, MockProvider};

    use super::*;

    fn context(root: &TestPath) -> ToolContext {
        let home = hermes_core::HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn hermes_terminal::TerminalBackend> =
            Arc::new(hermes_terminal::LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: None,
            cancel_rx: None,
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
                mode: hermes_core::ApprovalMode::Yolo,
                ..hermes_core::ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(hermes_storage::StateStore::open_in_memory().unwrap()),
            skills: Arc::new(hermes_skills::SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
                root.to_path_buf(),
            )),
            session_id: hermes_core::SessionId::generate(),
            secrets: Arc::new(SecretScope::in_memory()),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
            secret_prompt_run: hermes_skills::SecretPromptRun::default(),
            secret_capture: None,
        }
    }

    fn data_url(media_type: &str, bytes: &[u8]) -> String {
        let image = ImageInput::from_bytes(media_type, bytes, None).unwrap();
        format!("data:{media_type};base64,{}", image.data_base64)
    }

    fn completion(content: &str) -> ChatResponse {
        ChatResponse {
            message: Message::assistant(content.to_owned(), None, Vec::new()),
            usage: TokenUsage::default(),
            finish_reason: "stop".to_owned(),
            model: "vision-test".to_owned(),
        }
    }

    fn completion_with_reason(content: &str, finish_reason: &str) -> ChatResponse {
        ChatResponse {
            finish_reason: finish_reason.to_owned(),
            ..completion(content)
        }
    }

    struct HostedVideoMock {
        deletes: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl crate::hosted_video::HostedVideoReadTransport for HostedVideoMock {
        async fn upload_video(
            &self,
            _file_name: &str,
            _bytes: &[u8],
            _expires_after_seconds: u64,
        ) -> hermes_core::HermesResult<String> {
            Ok("file-1".to_owned())
        }

        async fn read_video(
            &self,
            _file_id: &str,
            _prompt: &str,
            _model: &str,
        ) -> hermes_core::HermesResult<crate::hosted_video::HostedVideoAnswer> {
            Ok(crate::hosted_video::HostedVideoAnswer::completed(
                "the hosted model read the clip",
            ))
        }

        async fn delete_video(&self, _file_id: &str) -> hermes_core::HermesResult<()> {
            self.deletes.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[tokio::test]
    async fn video_tool_uses_hosted_read_before_any_sampling() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("clip.mp4"), MP4_BYTES).unwrap();
        let ctx = context(directory.path());
        let transport = Arc::new(HostedVideoMock {
            deletes: AtomicUsize::new(0),
        });
        let tool = VideoAnalyzeTool::new().with_hosted_video_read(
            transport.clone(),
            "https://api.openai.com/v1/",
            "gpt-6.3-astra",
        );
        let result = tool
            .execute(
                json!({"video_url": "clip.mp4", "question": "What happens?"}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(!result.is_error);
        assert_eq!(
            result.metadata["analysis"],
            json!("the hosted model read the clip")
        );
        assert_eq!(result.metadata["media_type"], json!("video/mp4"));
        assert_eq!(result.metadata["bytes"], json!(MP4_BYTES.len()));
        assert_eq!(transport.deletes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn schema_and_magic_bytes_cover_every_supported_raster_format() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let tool = VisionAnalyzeTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(tool.name(), "vision_analyze");
        assert_eq!(tool.toolset(), "vision");
        assert_eq!(schema["required"], json!(["image_url", "question"]));
        assert_eq!(schema["properties"]["region"]["minItems"], 4);
        assert_eq!(schema["properties"]["region"]["maxItems"], 4);

        let cases = [
            ("image/png", b"\x89PNG\r\n\x1a\n".as_slice()),
            ("image/jpeg", b"\xff\xd8\xff".as_slice()),
            ("image/gif", b"GIF87a".as_slice()),
            ("image/gif", b"GIF89a".as_slice()),
            ("image/webp", b"RIFF\0\0\0\0WEBP".as_slice()),
        ];
        for (media_type, bytes) in cases {
            let image = ingest_image(&data_url(media_type, bytes), &ctx)
                .await
                .unwrap();
            assert_eq!(image.media_type, media_type);
            assert_eq!(image.decoded_len(), bytes.len());
        }
        let jpg = ingest_image(&data_url("image/jpg", b"\xff\xd8\xff"), &ctx)
            .await
            .unwrap();
        assert_eq!(jpg.media_type, "image/jpeg");
    }

    #[tokio::test]
    async fn native_tool_images_retain_and_name_the_copy() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("label.png"), b"\x89PNG\r\n\x1a\n\x07").unwrap();
        let ctx = context(directory.path());
        let tool = VisionAnalyzeTool::new().with_native_tool_images(true);
        let result = tool
            .execute(
                json!({"image_url": "label.png", "question": "What is on this label?"}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(!result.is_error);
        assert!(result.output.contains("[screenshot]"));
        let native = result.native_image().expect("native image transport");
        assert_eq!(native.image().media_type, "image/png");
        let path = native
            .hint()
            .strip_prefix("[Image attached at: ")
            .and_then(|hint| hint.strip_suffix(']'))
            .expect("hint names a retained path");
        assert!(std::path::Path::new(path).is_file());
    }

    #[tokio::test]
    async fn native_embeds_above_the_configured_target_fall_back_to_text() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("label.png"), b"\x89PNG\r\n\x1a\n\x07").unwrap();
        let ctx = context(directory.path());
        let tool = VisionAnalyzeTool::new()
            .with_native_tool_images(true)
            .with_native_image_budget(4);
        let result = tool
            .execute(
                json!({"image_url": "label.png", "question": "What is on this label?"}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(result.native_image().is_none());
        assert!(!result.output.contains("[screenshot]"));
        assert!(
            result.is_error,
            "the text-only fallback reports its own failure"
        );
    }

    #[test]
    fn gemini_tool_media_gate_tracks_the_function_response_split() {
        for model in [
            "gemini-3-pro-preview",
            "google/gemini-3.8-flash",
            "gemini-pro-latest",
            "gemini-ultra",
        ] {
            assert!(gemini_uses_thinking_level(model), "{model}");
        }
        for model in [
            "",
            "gemini-2.5-pro",
            "gemini-2.5-flash-latest",
            "gemini-2.0-flash",
            "gemini-1.5-pro",
            "claude-3-5-sonnet",
        ] {
            assert!(!gemini_uses_thinking_level(model), "{model}");
        }
        assert!(gemini_drops_tool_media("google-ai-ultra", "gemini-2.5-pro"));
        assert!(gemini_drops_tool_media(" google ", "gemini-2.0-flash"));
        assert!(!gemini_drops_tool_media("google", "gemini-3-pro"));
        assert!(!gemini_drops_tool_media("openrouter", "gemini-2.5-pro"));
    }

    #[test]
    fn refused_routes_always_take_the_text_path() {
        let mut refused = BTreeSet::new();
        let _ = refused.insert("google/gemini-2.5-pro".to_owned());
        assert!(tool_images_refused("google/gemini-2.5-pro", &refused));
        assert!(!tool_images_refused("google/gemini-3-pro", &refused));
        assert!(!tool_images_refused("", &refused));
        assert!(!native_vision_for_this_call(true, true));
        assert!(native_vision_for_this_call(true, false));
        assert!(!native_vision_for_this_call(false, false));
    }

    #[tokio::test]
    async fn a_refused_route_takes_the_text_path_with_native_images_enabled() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("label.png"), b"\x89PNG\r\n\x1a\n\x07").unwrap();
        let ctx = context(directory.path());
        let provider = Arc::new(MockProvider::new(vec![completion("a label")]));
        let backend: Arc<dyn LlmProvider> = provider;
        let tool = VisionAnalyzeTool::with_provider(backend, "gemini-3-pro-preview")
            .with_native_tool_images(true)
            .with_tool_images_refused(true);
        let result = tool
            .execute(
                json!({"image_url": "label.png", "question": "What is on this label?"}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(result.native_image().is_none());
        assert!(result.output.contains("a label"), "{}", result.output);
    }

    #[tokio::test]
    async fn a_gemini_2_route_never_receives_a_native_tool_image() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("label.png"), b"\x89PNG\r\n\x1a\n\x07").unwrap();
        let ctx = context(directory.path());
        let provider = Arc::new(MockProvider::new(vec![completion("a label")]));
        let backend: Arc<dyn LlmProvider> = provider;
        let tool = VisionAnalyzeTool::with_provider(backend, "gemini-2.5-pro")
            .with_route_provider("google")
            .with_native_tool_images(true);
        let result = tool
            .execute(
                json!({"image_url": "label.png", "question": "What is on this label?"}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(result.native_image().is_none());
        assert!(result.output.contains("a label"), "{}", result.output);
    }

    #[tokio::test]
    async fn data_urls_reject_invalid_non_image_and_oversized_payloads() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let valid = ingest_image("data:image/png;base64,iVBORw0KGgo=", &ctx)
            .await
            .unwrap();
        assert_eq!(valid.decoded_len(), 8);

        // The label is a hint: JPEG bytes under a PNG label are ingested as JPEG.
        let mislabelled = ingest_image("data:image/png;base64,/9j/", &ctx)
            .await
            .unwrap();
        assert_eq!(mislabelled.media_type, "image/jpeg");

        for source in [
            "data:image/svg+xml;base64,PHN2Zz4=",
            "data:text/plain;base64,PHN2Zz4=",
            "data:image/png;base64,PHN2Zz4=",
            "data:image/png;base64,PGh0bWw+",
            "data:image/png;base64,PHNjcmlwdD4=",
            "data:image/png;base64,",
            "data:image/png;base64,not*base64",
            "data:image/png;base64,iVBORw0KGgo",
            "data:image/png,iVBORw0KGgo=",
            "data:image/png;base64",
        ] {
            let error = ingest_image(source, &ctx).await.unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{source}");
        }

        let oversized = format!(
            "data:image/png;base64,{}",
            "A".repeat(MAX_IMAGE_BASE64_BYTES + 4)
        );
        let error = ingest_image(&oversized, &ctx).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
    }

    #[test]
    fn unsupported_data_url_declarations_fail_closed_before_sniffing() {
        for source in ["image/bmp;base64,iVBORw0KGgo=", "image/tiff;base64,/9j/"] {
            let error = ingest_data_url(source).unwrap_err();
            assert!(matches!(&error, HermesError::Validation(_)), "{source}");
            assert!(
                error.to_string().contains("unsupported media type"),
                "{source}: {error}"
            );
        }

        let corrected = ingest_data_url("image/png;base64,/9j/").unwrap();
        assert_eq!(corrected.media_type, "image/jpeg");
    }

    #[tokio::test]
    async fn offline_execution_returns_a_structured_error() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let result = VisionAnalyzeTool::new()
            .execute(
                json!({
                    "image_url": "data:image/png;base64,iVBORw0KGgo=",
                    "question": "What is shown?"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert!(result.is_error);
        assert_eq!(result.metadata["success"], false);
        assert!(
            result.metadata["error"]
                .as_str()
                .unwrap()
                .contains("not configured")
        );
        let decoded: Value = serde_json::from_str(&result.output).unwrap();
        assert_eq!(decoded, result.metadata);
    }

    #[tokio::test]
    async fn confined_file_analysis_sends_the_exact_multimodal_message_and_redacts_output() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("image.png"), b"\x89PNG\r\n\x1a\n").unwrap();
        let mut ctx = context(directory.path());
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("CUSTOM_IMAGE_SECRET", "fixture-scoped-sensitive-value")
            .unwrap();
        ctx.secrets = Arc::new(secrets);
        let response = ChatResponse {
            message: Message::assistant(
                "A safe description with fixture-scoped-sensitive-value and api_key = \"visible123\".",
                None,
                Vec::new(),
            ),
            usage: TokenUsage::default(),
            finish_reason: "stop".to_owned(),
            model: "vision-test".to_owned(),
        };
        let provider = Arc::new(MockProvider::new(vec![response]));
        let backend: Arc<dyn LlmProvider> = provider.clone();
        let tool = VisionAnalyzeTool::with_provider(backend, "vision-test");
        let result = tool
            .execute(
                json!({
                    "image_url": "image.png",
                    "question": "Inspect details",
                    "region": [1, 2, 20, 30]
                }),
                &ctx,
            )
            .await
            .unwrap();

        assert!(!result.is_error);
        assert_eq!(result.metadata["success"], true);
        assert_eq!(result.metadata["media_type"], "image/png");
        assert_eq!(result.metadata["bytes"], 8);
        let analysis = result.metadata["analysis"].as_str().unwrap();
        assert!(analysis.starts_with("A safe description"));
        assert!(!result.output.contains("fixture-scoped-sensitive-value"));
        assert!(!result.output.contains("visible123"));
        assert!(result.output.contains("[REDACTED]"));

        let requests = provider.recorded_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].model, "vision-test");
        assert!(!requests[0].stream);
        assert_eq!(requests[0].tools.len(), 0);
        assert_eq!(requests[0].messages.len(), 1);
        let message = &requests[0].messages[0];
        assert_eq!(message.role, Role::User);
        assert_eq!(
            message.content,
            "Inspect details\n\nAnalyze only the rectangular region [x1=1, y1=2, x2=20, y2=30]."
        );
        assert_eq!(message.images.len(), 1);
        assert_eq!(message.images[0].media_type, "image/png");
        assert_eq!(message.images[0].data_base64, "iVBORw0KGgo=");
        assert_eq!(message.images[0].detail, None);
    }

    #[tokio::test]
    async fn blank_analysis_is_retried_once_and_a_real_reply_is_not_rewritten() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());

        let provider = Arc::new(MockProvider::new(vec![
            completion(" \n\t"),
            completion("  A real description  "),
        ]));
        let backend: Arc<dyn LlmProvider> = provider.clone();
        let result = VisionAnalyzeTool::with_provider(backend, "vision-test")
            .execute(
                json!({
                    "image_url": "data:image/png;base64,iVBORw0KGgo=",
                    "question": "Inspect"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert!(!result.is_error);
        assert_eq!(
            result.metadata["analysis"].as_str(),
            Some("  A real description  ")
        );
        assert_eq!(provider.recorded_requests().len(), 2);

        let provider = Arc::new(MockProvider::new(vec![completion(
            "  Padded but complete response  ",
        )]));
        let backend: Arc<dyn LlmProvider> = provider.clone();
        let result = VisionAnalyzeTool::with_provider(backend, "vision-test")
            .execute(
                json!({
                    "image_url": "data:image/png;base64,iVBORw0KGgo=",
                    "question": "Inspect"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert!(!result.is_error);
        assert_eq!(
            result.metadata["analysis"].as_str(),
            Some("  Padded but complete response  ")
        );
        assert_eq!(provider.recorded_requests().len(), 1);
    }

    #[tokio::test]
    async fn two_blank_analyses_fail_instead_of_returning_filler_text() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let provider = Arc::new(MockProvider::new(vec![completion(""), completion("   ")]));
        let backend: Arc<dyn LlmProvider> = provider.clone();
        let result = VisionAnalyzeTool::with_provider(backend, "vision-test")
            .execute(
                json!({
                    "image_url": "data:image/png;base64,iVBORw0KGgo=",
                    "question": "Inspect"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert!(result.is_error);
        assert_eq!(result.metadata["success"], false);
        assert!(
            result.metadata["error"]
                .as_str()
                .unwrap()
                .contains("empty analysis")
        );
        assert_eq!(provider.recorded_requests().len(), 2);
    }

    #[tokio::test]
    async fn a_length_cut_analysis_keeps_its_text_and_says_it_is_incomplete() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let provider = Arc::new(MockProvider::new(vec![completion_with_reason(
            "Line 1: the quick",
            "length",
        )]));
        let backend: Arc<dyn LlmProvider> = provider.clone();
        let result = VisionAnalyzeTool::with_provider(backend, "vision-test")
            .execute(
                json!({
                    "image_url": "data:image/png;base64,iVBORw0KGgo=",
                    "question": "Inspect"
                }),
                &ctx,
            )
            .await
            .unwrap();
        let analysis = result.metadata["analysis"].as_str().unwrap();
        assert!(analysis.starts_with("Line 1: the quick"), "{analysis}");
        assert!(analysis.contains("finish_reason=length"), "{analysis}");
        assert!(analysis.contains("cut off"), "{analysis}");
        assert_eq!(provider.recorded_requests().len(), 1);

        let complete = Arc::new(MockProvider::new(vec![completion_with_reason(
            "Line 1: done.",
            "stop",
        )]));
        let backend: Arc<dyn LlmProvider> = complete.clone();
        let result = VisionAnalyzeTool::with_provider(backend, "vision-test")
            .execute(
                json!({
                    "image_url": "data:image/png;base64,iVBORw0KGgo=",
                    "question": "Inspect"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(result.metadata["analysis"].as_str(), Some("Line 1: done."));
    }

    #[tokio::test]
    async fn an_empty_length_cut_names_the_output_limit_after_one_retry() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let provider = Arc::new(MockProvider::new(vec![
            completion_with_reason("", "length"),
            completion_with_reason("  ", "length"),
        ]));
        let backend: Arc<dyn LlmProvider> = provider.clone();
        let result = VisionAnalyzeTool::with_provider(backend, "vision-test")
            .execute(
                json!({
                    "image_url": "data:image/png;base64,iVBORw0KGgo=",
                    "question": "Inspect"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert!(result.is_error);
        let error = result.metadata["error"].as_str().unwrap();
        assert!(error.contains("output limit"), "{error}");
        assert!(error.contains("finish_reason=length"), "{error}");
        assert!(!error.contains("empty analysis"), "{error}");
        assert_eq!(provider.recorded_requests().len(), 2);
    }

    #[tokio::test]
    async fn video_blank_analysis_uses_the_same_single_retry() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("clip.mp4"), MP4_BYTES).unwrap();
        let ctx = context(directory.path());
        let provider = Arc::new(MockProvider::new(vec![
            completion(""),
            completion("A real video description"),
        ]));
        let backend: Arc<dyn LlmProvider> = provider.clone();
        let result = VideoAnalyzeTool::with_provider(backend, "video-test")
            .execute(
                json!({"video_url": "clip.mp4", "question": "Inspect"}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(!result.is_error);
        assert_eq!(
            result.metadata["analysis"].as_str(),
            Some("A real video description")
        );
        assert_eq!(provider.recorded_requests().len(), 2);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn local_inputs_reject_symlinks_external_paths_credentials_and_oversized_files() {
        let workspace = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let ctx = context(workspace.path());
        let tool = VisionAnalyzeTool::new();
        let outside_image = outside.path().join("outside.png");
        std::fs::write(&outside_image, b"\x89PNG\r\n\x1a\n").unwrap();
        std::os::unix::fs::symlink(&outside_image, workspace.path().join("linked.png")).unwrap();
        std::fs::write(workspace.path().join(".env"), b"\x89PNG\r\n\x1a\n").unwrap();
        std::fs::create_dir(workspace.path().join("directory.png")).unwrap();
        std::fs::create_dir(workspace.path().join("nested")).unwrap();
        std::fs::write(workspace.path().join("inside.png"), b"\x89PNG\r\n\x1a\n").unwrap();
        let oversized = workspace.path().join("oversized.png");
        std::fs::File::create(&oversized)
            .unwrap()
            .set_len(MAX_IMAGE_BYTES_U64 + 1)
            .unwrap();

        let mut sources = vec![
            "linked.png".to_owned(),
            ".env".to_owned(),
            "directory.png".to_owned(),
            "nested/../inside.png".to_owned(),
            outside_image.display().to_string(),
            "../outside.png".to_owned(),
        ];
        for source in sources.drain(..) {
            let error = tool
                .execute(json!({"image_url": source, "question": "Inspect"}), &ctx)
                .await
                .unwrap_err();
            assert!(matches!(
                error,
                HermesError::Security(_) | HermesError::Io(_)
            ));
        }
        let error = tool
            .execute(
                json!({"image_url": "oversized.png", "question": "Inspect"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
    }

    #[tokio::test]
    async fn remote_inputs_reject_plain_http_private_loopback_metadata_and_userinfo() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let tool = VisionAnalyzeTool::new();
        for source in [
            "http://example.com/image.png",
            "https://127.0.0.1/image.png",
            "https://[::1]/image.png",
            "https://10.0.0.8/image.png",
            "https://169.254.169.254/latest/meta-data?token=hidden-token",
            "https://user:pass@example.com/image.png?api_key=hidden-key",
        ] {
            let error = tool
                .execute(json!({"image_url": source, "question": "Inspect"}), &ctx)
                .await
                .unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(_)),
                "{source}: {error}"
            );
            let rendered = error.to_string();
            assert!(!rendered.contains("hidden-token"), "{rendered}");
            assert!(!rendered.contains("hidden-key"), "{rendered}");
            assert!(!rendered.contains("user:pass"), "{rendered}");
        }
    }

    #[tokio::test]
    async fn invalid_regions_are_rejected_before_image_ingestion() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let tool = VisionAnalyzeTool::new();
        for region in [
            json!([0, 0, 0, 10]),
            json!([0, 0, 10, 0]),
            json!([2, 0, 1, 10]),
            json!([0, 2, 10, 1]),
            json!([-1, 0, 10, 10]),
            json!([0, 0, 10]),
            json!([0, 0, 10, 10, 10]),
            json!([0, 0, 1.5, 10]),
            json!([0, 0, "10", 10]),
            json!("0,0,10,10"),
        ] {
            let error = tool
                .execute(
                    json!({"image_url": "unused", "question": "Inspect", "region": region}),
                    &ctx,
                )
                .await
                .unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{region}");
        }
    }

    const MP4_BYTES: &[u8] = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00";
    const MOV_BYTES: &[u8] = b"\x00\x00\x00\x14ftypqt  \x00\x00\x00\x00";
    const WEBM_BYTES: &[u8] = b"\x1a\x45\xdf\xa3\x01\x00\x00\x00";
    const AVI_BYTES: &[u8] = b"RIFF\x00\x00\x00\x00AVI LIST";
    const MPEG_BYTES: &[u8] = b"\x00\x00\x01\xba\x44\x00\x04\x00";

    /// Two consecutive 188-byte MPEG-TS packets: the packet rhythm, not a
    /// lone sync byte, proves the container.
    fn mpeg_ts_bytes() -> Vec<u8> {
        let mut bytes = vec![0_u8; 376];
        bytes[0] = 0x47;
        bytes[188] = 0x47;
        bytes
    }

    #[test]
    fn video_sniffing_requires_mpeg_stream_structure_not_a_lone_sync_byte() {
        assert_eq!(sniff_video_media_type(MPEG_BYTES), Some("video/mpeg"));
        assert_eq!(
            sniff_video_media_type(b"\x00\x00\x01\xb3\x44\x00\x04\x00"),
            Some("video/mpeg")
        );
        assert_eq!(sniff_video_media_type(&mpeg_ts_bytes()), Some("video/mpeg"));
        let mut m2ts = vec![0_u8; 384];
        m2ts[4] = 0x47;
        m2ts[196] = 0x47;
        assert_eq!(sniff_video_media_type(&m2ts), Some("video/mpeg"));

        assert_eq!(sniff_video_media_type(b"G"), None);
        assert_eq!(sniff_video_media_type(b"\x47\x13\x00\x10\x00"), None);
        let short_ts = vec![0x47_u8; 375];
        assert_eq!(sniff_video_media_type(&short_ts), None);
        let unsynced = {
            let mut bytes = vec![0_u8; 376];
            bytes[0] = 0x47;
            bytes
        };
        assert_eq!(sniff_video_media_type(&unsynced), None);
        assert!(video_from_bytes(b"G", None).is_err());
        assert!(video_from_bytes(&mpeg_ts_bytes(), None).is_ok());
    }

    #[tokio::test]
    async fn video_tool_schema_and_extension_mime_map() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let tool = VideoAnalyzeTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(tool.name(), "video_analyze");
        assert_eq!(tool.toolset(), "video");
        assert_eq!(schema["required"], json!(["video_url", "question"]));
        assert_eq!(schema["properties"]["video_url"]["type"], json!("string"));
        assert_eq!(schema["properties"]["question"]["type"], json!("string"));
        assert_eq!(schema["additionalProperties"], json!(false));

        let ts_bytes = mpeg_ts_bytes();
        let cases = [
            ("clip.mp4", "video/mp4", MP4_BYTES),
            ("clip.webm", "video/webm", WEBM_BYTES),
            ("clip.mov", "video/mov", MOV_BYTES),
            ("clip.avi", "video/mp4", AVI_BYTES),
            ("clip.mkv", "video/mp4", WEBM_BYTES),
            ("clip.mpeg", "video/mpeg", MPEG_BYTES),
            ("clip.mpg", "video/mpeg", ts_bytes.as_slice()),
            ("clip.MP4", "video/mp4", MP4_BYTES),
        ];
        for (file_name, media_type, bytes) in cases {
            std::fs::write(directory.path().join(file_name), bytes).unwrap();
            let video = ingest_video(file_name, &ctx).await.unwrap();
            assert_eq!(video.media_type, media_type, "{file_name}");
            assert_eq!(video.decoded_len(), bytes.len(), "{file_name}");
            assert_eq!(
                detect_video_mime_type(std::path::Path::new(file_name)),
                Some(media_type),
                "{file_name}"
            );
        }
        assert_eq!(
            VIDEO_MIME_TYPES,
            &[
                (".mp4", "video/mp4"),
                (".webm", "video/webm"),
                (".mov", "video/mov"),
                (".avi", "video/mp4"),
                (".mkv", "video/mp4"),
                (".mpeg", "video/mpeg"),
                (".mpg", "video/mpeg"),
            ]
        );
        assert_eq!(
            detect_video_mime_type(std::path::Path::new("clip.gif")),
            None
        );
        assert_eq!(
            detect_video_mime_type(std::path::Path::new("clip.txt")),
            None
        );
        assert_eq!(
            detect_video_mime_type(std::path::Path::new("no-extension")),
            None
        );
    }

    #[tokio::test]
    async fn video_tool_rejects_unsupported_extensions_before_file_access() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let tool = VideoAnalyzeTool::new();
        for source in ["clip.gif", "clip.txt", "clip", "clip.flv"] {
            let error = tool
                .execute(json!({"video_url": source, "question": "Inspect"}), &ctx)
                .await
                .unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{source}");
            assert!(
                error.to_string().contains("Unsupported video format"),
                "{source}: {error}"
            );
        }
        let error = tool
            .execute(
                json!({"video_url": "data:video/mp4;base64,AAAA", "question": "Inspect"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
        assert!(
            error
                .to_string()
                .contains("video data URLs are not supported"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn video_tool_rejects_oversized_arguments() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let tool = VideoAnalyzeTool::new();
        let error = tool
            .execute(
                json!({
                    "video_url": "clip.mp4",
                    "question": "x".repeat(MAX_QUESTION_BYTES + 1)
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));

        let error = tool
            .execute(
                json!({
                    "video_url": format!("{}.mp4", "a".repeat(MAX_VIDEO_URL_BYTES)),
                    "question": "Inspect"
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
        assert!(error.to_string().contains("'video_url' exceeds"), "{error}");

        for missing in [
            json!({"question": "Inspect"}),
            json!({"video_url": "clip.mp4"}),
            json!({}),
        ] {
            let error = tool.execute(missing, &ctx).await.unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)));
        }
    }

    #[tokio::test]
    async fn blank_or_malformed_media_sources_are_refused_not_read_as_omitted() {
        // A blank or non-string media argument is a lost input: it must be
        // refused before any fetch or provider call, never silently read as
        // "not given", which would analyze or bill a different job.
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        for bad in [
            json!(""),
            json!("  \n"),
            json!("\t "),
            json!(null),
            json!(7),
            json!(true),
            json!(["clip.mp4"]),
            json!({"url": "clip.mp4"}),
        ] {
            let error = VisionAnalyzeTool::new()
                .execute(json!({"image_url": bad, "question": "Inspect"}), &ctx)
                .await
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{bad}: {error}"
            );
            assert!(error.to_string().contains("image_url"), "{bad}: {error}");

            let error = VideoAnalyzeTool::new()
                .execute(json!({"video_url": bad, "question": "Inspect"}), &ctx)
                .await
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{bad}: {error}"
            );
            assert!(error.to_string().contains("video_url"), "{bad}: {error}");
        }

        // A present, non-blank source is used trimmed, never read as omitted:
        // both tools resolve it and only then report the missing provider.
        std::fs::write(directory.path().join("clip.mp4"), MP4_BYTES).unwrap();
        let offline = VideoAnalyzeTool::new()
            .execute(
                json!({"video_url": "  clip.mp4  ", "question": "Inspect"}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(offline.is_error);
        assert!(
            offline.metadata["error"]
                .as_str()
                .unwrap()
                .contains("not configured")
        );
        let offline = VisionAnalyzeTool::new()
            .execute(
                json!({
                    "image_url": "  data:image/png;base64,iVBORw0KGgo=  ",
                    "question": "Inspect"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert!(offline.is_error);
        assert!(
            offline.metadata["error"]
                .as_str()
                .unwrap()
                .contains("not configured")
        );
    }

    #[tokio::test]
    async fn video_tool_offline_execution_returns_a_structured_error() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        std::fs::write(directory.path().join("clip.mp4"), MP4_BYTES).unwrap();
        let result = VideoAnalyzeTool::new()
            .execute(
                json!({"video_url": "clip.mp4", "question": "What is shown?"}),
                &ctx,
            )
            .await
            .unwrap();
        assert!(result.is_error);
        assert_eq!(result.metadata["success"], false);
        assert!(
            result.metadata["error"]
                .as_str()
                .unwrap()
                .contains("not configured")
        );
        let decoded: Value = serde_json::from_str(&result.output).unwrap();
        assert_eq!(decoded, result.metadata);
    }

    #[tokio::test]
    async fn video_tool_confined_file_analysis_sends_the_exact_video_message() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("clip.mp4"), MP4_BYTES).unwrap();
        let mut ctx = context(directory.path());
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("CUSTOM_VIDEO_SECRET", "fixture-scoped-sensitive-value")
            .unwrap();
        ctx.secrets = Arc::new(secrets);
        let response = ChatResponse {
            message: Message::assistant(
                "A safe description with fixture-scoped-sensitive-value and api_key = \"visible123\".",
                None,
                Vec::new(),
            ),
            usage: TokenUsage::default(),
            finish_reason: "stop".to_owned(),
            model: "video-test".to_owned(),
        };
        let provider = Arc::new(MockProvider::new(vec![response]));
        let backend: Arc<dyn LlmProvider> = provider.clone();
        let tool = VideoAnalyzeTool::with_provider(backend, "video-test");
        let result = tool
            .execute(
                json!({"video_url": "clip.mp4", "question": "Describe the action"}),
                &ctx,
            )
            .await
            .unwrap();

        assert!(!result.is_error);
        assert_eq!(result.metadata["success"], true);
        assert_eq!(result.metadata["media_type"], "video/mp4");
        assert_eq!(result.metadata["bytes"], MP4_BYTES.len());
        assert!(!result.output.contains("fixture-scoped-sensitive-value"));
        assert!(!result.output.contains("visible123"));
        assert!(result.output.contains("[REDACTED]"));

        let requests = provider.recorded_requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].model, "video-test");
        assert!(!requests[0].stream);
        assert_eq!(requests[0].tools.len(), 0);
        assert_eq!(requests[0].messages.len(), 1);
        let message = &requests[0].messages[0];
        assert_eq!(message.role, Role::User);
        assert_eq!(
            message.content,
            "Fully describe and explain everything happening in this video, including visual \
content, motion, audio cues, text overlays, and scene transitions. Then answer the \
following question:\n\nDescribe the action"
        );
        assert_eq!(message.images.len(), 0);
        assert_eq!(message.videos.len(), 1);
        assert_eq!(message.videos[0].media_type, "video/mp4");
        assert_eq!(message.videos[0].decoded_len(), MP4_BYTES.len());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn video_local_inputs_reject_symlinks_external_paths_credentials_and_oversized() {
        let workspace = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let ctx = context(workspace.path());
        let tool = VideoAnalyzeTool::new();
        let outside_video = outside.path().join("outside.mp4");
        std::fs::write(&outside_video, MP4_BYTES).unwrap();
        std::os::unix::fs::symlink(&outside_video, workspace.path().join("linked.mp4")).unwrap();
        std::fs::write(workspace.path().join(".env"), MP4_BYTES).unwrap();
        std::fs::create_dir(workspace.path().join("directory.mp4")).unwrap();
        std::fs::create_dir(workspace.path().join("nested")).unwrap();
        std::fs::write(workspace.path().join("inside.mp4"), MP4_BYTES).unwrap();
        let oversized = workspace.path().join("oversized.mp4");
        std::fs::File::create(&oversized)
            .unwrap()
            .set_len(MAX_VIDEO_BYTES_U64 + 1)
            .unwrap();

        let mut sources = vec![
            "linked.mp4".to_owned(),
            ".env".to_owned(),
            "directory.mp4".to_owned(),
            "nested/../inside.mp4".to_owned(),
            outside_video.display().to_string(),
            "../outside.mp4".to_owned(),
        ];
        for source in sources.drain(..) {
            let error = tool
                .execute(json!({"video_url": source, "question": "Inspect"}), &ctx)
                .await
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Io(_)),
                "{source}: {error}"
            );
        }
        let error = tool
            .execute(
                json!({"video_url": "oversized.mp4", "question": "Inspect"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
    }

    #[tokio::test]
    async fn video_remote_inputs_reject_plain_http_private_loopback_metadata_and_userinfo() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        let tool = VideoAnalyzeTool::new();
        for source in [
            "http://example.com/clip.mp4",
            "https://127.0.0.1/clip.mp4",
            "https://[::1]/clip.mp4",
            "https://10.0.0.8/clip.mp4",
            "https://169.254.169.254/latest/meta-data?token=hidden-token",
            "https://user:pass@example.com/clip.mp4?api_key=hidden-key",
        ] {
            let error = tool
                .execute(json!({"video_url": source, "question": "Inspect"}), &ctx)
                .await
                .unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(_)),
                "{source}: {error}"
            );
            let rendered = error.to_string();
            assert!(!rendered.contains("hidden-token"), "{rendered}");
            assert!(!rendered.contains("hidden-key"), "{rendered}");
            assert!(!rendered.contains("user:pass"), "{rendered}");
        }
    }

    #[tokio::test]
    async fn video_tool_rejects_mislabeled_magic_bytes() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        std::fs::write(directory.path().join("clip.mp4"), b"not-a-video-file").unwrap();
        let error = VideoAnalyzeTool::new()
            .execute(
                json!({"video_url": "clip.mp4", "question": "Inspect"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
        assert!(error.to_string().contains("magic bytes"), "{error}");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn local_media_reads_run_on_a_blocking_worker() {
        // On a single-threaded runtime the caller runs on the test thread.
        // The read must run somewhere else: on that thread it would hold
        // every task sharing the runtime for as long as the disk takes.
        let caller = std::thread::current().id();
        let reader = run_blocking_read(|| Ok(std::thread::current().id()), "probe")
            .await
            .unwrap();
        assert_ne!(reader, caller);

        // The reads still answer, and still refuse, through the same gates.
        let directory = tempfile::tempdir().unwrap();
        let ctx = context(directory.path());
        std::fs::write(directory.path().join("clip.mp4"), MP4_BYTES).unwrap();
        std::fs::write(directory.path().join("dot.png"), b"\x89PNG\r\n\x1a\n").unwrap();
        std::fs::write(directory.path().join("notes.txt"), "not media").unwrap();
        let video = read_local_video(TestPath::new("clip.mp4"), &ctx)
            .await
            .unwrap();
        assert_eq!(video.media_type, "video/mp4");
        assert_eq!(video.decoded_len(), MP4_BYTES.len());
        let image = read_local_image(TestPath::new("dot.png"), &ctx)
            .await
            .unwrap();
        assert_eq!(image.media_type, "image/png");

        let climbing = read_local_video(TestPath::new("../clip.mp4"), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(climbing, HermesError::Security(_)), "{climbing}");
        assert!(
            climbing
                .to_string()
                .contains("video path must not contain '..' components"),
            "{climbing}"
        );
        let image_climbing = read_local_image(TestPath::new("../dot.png"), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(image_climbing, HermesError::Security(_)));
        let mislabeled = read_local_video(TestPath::new("notes.txt"), &ctx)
            .await
            .unwrap_err();
        assert!(
            matches!(mislabeled, HermesError::Validation(_)),
            "{mislabeled}"
        );
        assert!(
            mislabeled.to_string().contains("Unsupported video format"),
            "{mislabeled}"
        );
    }

    #[test]
    fn prompt_logging_reports_only_the_character_count() {
        let prompt = "describe the private dashboard titled Weekly Revenue";
        let note = super::prompt_size_note(prompt);
        let characters = prompt.chars().count();
        assert_eq!(note, format!("{characters} characters"));
        assert!(!note.contains("dashboard"), "{note}");
        assert!(!note.contains("Revenue"), "{note}");
    }

    #[test]
    fn transparent_logo_gets_a_backdrop_its_visible_pixels_stand_out_from() {
        let dark = [10_u8, 10, 10, 255];
        let light = [250_u8, 250, 250, 255];
        let transparent = [0_u8, 0, 0, 0];
        assert_eq!(
            choose_transparency_backdrop(&[dark, transparent].concat()),
            [255, 255, 255]
        );
        assert_eq!(
            choose_transparency_backdrop(&[light, transparent].concat()),
            [0, 0, 0]
        );
        assert_eq!(
            choose_transparency_backdrop(&[dark, light, transparent].concat()),
            [128, 128, 128]
        );
        assert!(image_has_transparency(&transparent));
        assert!(!image_has_transparency(&dark));
    }

    #[test]
    fn flatten_transparency_composites_onto_the_chosen_backdrop() {
        let rgba = vec![
            255_u8, 0, 0, 128, // half-transparent red
            0, 0, 0, 0, // fully transparent pixel
        ];
        let flattened = flatten_transparency(&rgba, 2, 1).unwrap();
        assert_eq!(flattened, vec![255, 127, 127, 255, 255, 255]);
        assert_eq!(flatten_transparency(&rgba, 0, 1), None);
        assert_eq!(flatten_transparency(&rgba, 3, 1), None);
        assert_eq!(flatten_transparency(&rgba[..4], 2, 1), None);
    }
}
