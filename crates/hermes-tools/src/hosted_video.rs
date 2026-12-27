//! Hosted native-video reading for the official OpenAI API route.
//!
//! The OpenAI API can let a video-capable model read an uploaded file through
//! its server-side `video_read` tool. That route is deliberately narrow: only
//! the official `api.openai.com` origin is eligible, only a model that accepts
//! the hosted form is offered it, and a chat carrying function tools cannot
//! use it. The caller supplies a transport so upload, read, and delete remain
//! explicit, testable operations. Every successful upload is deleted on every
//! exit path; an unread or blank response is never mistaken for an answer.

#![forbid(unsafe_code)]

use async_trait::async_trait;
use hermes_core::{HermesResult, SecretScope, VideoInput};
use url::Url;
use uuid::Uuid;
use zeroize::Zeroizing;

/// Uploaded hosted videos expire server-side after one hour.
pub const HOSTED_VIDEO_UPLOAD_TTL_SECONDS: u64 = 3_600;
/// Maximum provider text accepted from one hosted read.
pub const MAX_HOSTED_VIDEO_ANSWER_BYTES: usize = 256 * 1024;

/// One hosted-read route.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HostedVideoRoute {
    /// OpenAI-compatible base URL.
    pub base_url: String,
    /// Wire model identifier.
    pub model: String,
    /// Whether the surrounding request also carries function tools.
    pub has_function_tools: bool,
}

impl HostedVideoRoute {
    /// Construct a hosted video route.
    #[must_use]
    pub fn new(
        base_url: impl Into<String>,
        model: impl Into<String>,
        has_function_tools: bool,
    ) -> Self {
        Self {
            base_url: base_url.into(),
            model: model.into(),
            has_function_tools,
        }
    }

    /// Whether this route may upload a video for a server-side read.
    #[must_use]
    pub fn eligible(&self) -> bool {
        !self.has_function_tools && hosted_video_read_eligible(&self.base_url, &self.model)
    }
}

/// Whether a base URL is the official OpenAI API origin.
///
/// The comparison is structural, not a string suffix: a user-info component,
/// a non-default port, plain HTTP, or a lookalike hostname never qualifies.
#[must_use]
pub fn openai_api_origin(base_url: &str) -> bool {
    let Ok(url) = Url::parse(base_url) else {
        return false;
    };
    url.scheme() == "https"
        && url.host_str() == Some("api.openai.com")
        && url.port_or_known_default() == Some(443)
        && url.username().is_empty()
        && url.password().is_none()
}

/// Whether a model is the hosted-video reader this route supports.
#[must_use]
pub fn model_reads_hosted_video(model: &str) -> bool {
    let model = model.trim().to_ascii_lowercase();
    model == "gpt-6.3-astra" || model.starts_with("gpt-6.3-astra-")
}

/// Whether a no-tools call may use a hosted video upload.
#[must_use]
pub fn hosted_video_read_eligible(base_url: &str, model: &str) -> bool {
    openai_api_origin(base_url) && model_reads_hosted_video(model)
}

/// The normalized result of one hosted video read.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HostedVideoAnswer {
    /// Provider response status, normally `completed`.
    pub status: String,
    /// Final visible answer, when one was produced.
    pub output_text: Option<String>,
    /// Whether at least one server-side video-read call completed with output.
    pub read_completed: bool,
}

impl HostedVideoAnswer {
    /// A completed response whose hosted video read produced an answer.
    #[must_use]
    pub fn completed(output_text: impl Into<String>) -> Self {
        Self {
            status: "completed".to_owned(),
            output_text: Some(output_text.into()),
            read_completed: true,
        }
    }

    /// A completed response with no usable hosted video-read output.
    #[must_use]
    pub fn unread() -> Self {
        Self {
            status: "completed".to_owned(),
            output_text: None,
            read_completed: false,
        }
    }

    fn usable_answer(self) -> Option<String> {
        if self.status != "completed" || !self.read_completed {
            return None;
        }
        let answer = self.output_text?;
        let answer = answer.trim();
        if answer.is_empty() || answer.len() > MAX_HOSTED_VIDEO_ANSWER_BYTES {
            None
        } else {
            Some(answer.to_owned())
        }
    }
}

/// Explicit upload, read, and cleanup operations for a hosted video route.
#[async_trait]
pub trait HostedVideoReadTransport: Send + Sync {
    /// Upload video bytes under a safe generated name and return the file ID.
    async fn upload_video(
        &self,
        file_name: &str,
        bytes: &[u8],
        expires_after_seconds: u64,
    ) -> HermesResult<String>;

    /// Ask the hosted model to read the uploaded video.
    async fn read_video(
        &self,
        file_id: &str,
        prompt: &str,
        model: &str,
    ) -> HermesResult<HostedVideoAnswer>;

    /// Delete one uploaded file.
    async fn delete_video(&self, file_id: &str) -> HermesResult<()>;
}

/// Try a hosted video read on an eligible route.
///
/// Any upload, read, or validation failure produces `None` so the caller can
/// sample frames instead. Deletion is attempted after every successful upload,
/// including when the read fails or returns an unread answer. A cleanup
/// failure never turns a valid read into a failed analysis, because the upload
/// has a one-hour server-side expiry as its backstop.
pub async fn analyze_video_via_hosted_read<T: HostedVideoReadTransport + ?Sized>(
    transport: &T,
    route: &HostedVideoRoute,
    file_name: &str,
    video: &VideoInput,
    prompt: &str,
) -> Option<String> {
    if !route.eligible() || prompt.trim().is_empty() {
        return None;
    }
    let bytes = video.decoded_bytes().ok()?;
    let file_name = safe_hosted_video_file_name(file_name);
    let file_id = match transport
        .upload_video(&file_name, &bytes, HOSTED_VIDEO_UPLOAD_TTL_SECONDS)
        .await
    {
        Ok(file_id) if !file_id.trim().is_empty() => file_id,
        Ok(_) | Err(_) => return None,
    };
    let answer = match transport.read_video(&file_id, prompt, &route.model).await {
        Ok(answer) => answer.usable_answer(),
        Err(_) => None,
    };
    if transport.delete_video(&file_id).await.is_err() {
        tracing::warn!(
            "hosted video cleanup failed; the upload expires automatically after one hour"
        );
    }
    answer
}

/// Maximum response body accepted from one hosted Files or Responses call.
pub const MAX_HOSTED_VIDEO_RESPONSE_BYTES: usize = 512 * 1024;
/// Request deadline for one hosted upload or read.
pub const HOSTED_VIDEO_REQUEST_TIMEOUT_SECS: u64 = 300;
/// Request deadline for one hosted delete.
pub const HOSTED_VIDEO_DELETE_TIMEOUT_SECS: u64 = 15;

/// Longest provider detail kept in an error, in characters.
const HOSTED_VIDEO_ERROR_CHARS: usize = 512;

/// Production HTTP transport for the official OpenAI-compatible Files API.
///
/// Every request is sent through a reqwest client built with redirects and
/// proxies disabled, a bounded timeout, and DNS addresses pinned from a
/// validated public resolution. Uploads are capped at [`hermes_core::MAX_VIDEO_BYTES`]
/// and every response body is read under [`MAX_HOSTED_VIDEO_RESPONSE_BYTES`].
/// Cleanup is fail-closed: a delete that does not return 2xx is an error the
/// caller logs while the server-side one-hour expiry remains the backstop.
#[derive(Clone)]
pub struct HttpHostedVideoReadTransport {
    base_url: String,
    /// The API key, zeroized when the transport is dropped.
    api_key: Zeroizing<String>,
    /// Scope that knows the key, so the key and its encoded variants are
    /// redacted from every error.
    key_scope: SecretScope,
    #[cfg(test)]
    allow_insecure_loopback: bool,
}

/// A scope holding one API key for redaction.
fn api_key_scope(api_key: &str) -> SecretScope {
    let mut scope = SecretScope::in_memory();
    let _ = scope.set("HOSTED_VIDEO_API_KEY", api_key);
    scope
}

impl std::fmt::Debug for HttpHostedVideoReadTransport {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = formatter.debug_struct("HttpHostedVideoReadTransport");
        debug.field("base_url", &self.base_url);
        debug.field("api_key", &"[REDACTED]");
        // The scope's own Debug prints key names and counts, never values.
        debug.field("key_scope", &self.key_scope);
        #[cfg(test)]
        debug.field("allow_insecure_loopback", &self.allow_insecure_loopback);
        debug.finish()
    }
}

impl HttpHostedVideoReadTransport {
    /// Build the official-origin transport for an OpenAI-compatible base URL.
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> HermesResult<Self> {
        let base_url = normalize_hosted_base_url(base_url.into().as_str())?;
        if !openai_api_origin(&base_url) {
            return Err(hermes_core::HermesError::Security(
                "hosted video reads require the official HTTPS OpenAI API origin".to_owned(),
            ));
        }
        let api_key: String = api_key.into();
        if api_key.trim().is_empty() {
            return Err(hermes_core::HermesError::Validation(
                "hosted video reads require an OpenAI API key".to_owned(),
            ));
        }
        let key_scope = api_key_scope(&api_key);
        Ok(Self {
            base_url,
            api_key: Zeroizing::new(api_key),
            key_scope,
            #[cfg(test)]
            allow_insecure_loopback: false,
        })
    }

    /// Build the transport from scoped `OPENAI_API_KEY` or voice-tools key.
    pub fn from_secrets(base_url: &str, secrets: &hermes_core::SecretScope) -> HermesResult<Self> {
        let key = secrets
            .get("OPENAI_API_KEY")
            .or_else(|| secrets.get("VOICE_TOOLS_OPENAI_KEY"))
            .ok_or_else(|| {
                hermes_core::HermesError::Config(
                    "hosted video reads are configured but no OpenAI API key is available"
                        .to_owned(),
                )
            })?;
        Self::new(base_url, key.as_str())
    }

    #[cfg(test)]
    fn new_loopback_for_tests(base_url: impl Into<String>) -> HermesResult<Self> {
        let base_url = normalize_hosted_base_url(base_url.into().as_str())?;
        let url = Url::parse(&base_url).map_err(|_| {
            hermes_core::HermesError::Validation("invalid loopback hosted video URL".to_owned())
        })?;
        let loopback = matches!(url.host_str(), Some("127.0.0.1" | "localhost"));
        if url.scheme() != "http" || !loopback {
            return Err(hermes_core::HermesError::Security(
                "loopback hosted video transport requires an http loopback origin".to_owned(),
            ));
        }
        let api_key = "test-key";
        Ok(Self {
            base_url,
            api_key: Zeroizing::new(api_key.to_owned()),
            key_scope: api_key_scope(api_key),
            allow_insecure_loopback: true,
        })
    }

    fn endpoint(&self, suffix: &str) -> String {
        format!("{base}{suffix}", base = self.base_url)
    }

    /// Remove the API key, its encoded variants, and credential-shaped text.
    fn scrub(&self, text: &str) -> String {
        let scrubbed = text.replace(self.api_key.as_str(), "[REDACTED]");
        hermes_security::Redactor::redact_text(&scrubbed, Some(&self.key_scope))
    }

    async fn client_for(&self, url: &Url, timeout_secs: u64) -> HermesResult<reqwest::Client> {
        #[cfg(test)]
        if self.allow_insecure_loopback {
            return reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .no_proxy()
                .timeout(std::time::Duration::from_secs(timeout_secs))
                .build()
                .map_err(|error| {
                    hermes_core::HermesError::Tool(format!(
                        "hosted video client failed: {}",
                        error.without_url()
                    ))
                });
        }
        let (validated, pinned) =
            crate::web_tools::resolve_and_validate_url_bounded(url.as_str().to_owned(), false)
                .await?;
        if validated.scheme() != "https" {
            return Err(hermes_core::HermesError::Security(
                "hosted video reads require HTTPS".to_owned(),
            ));
        }
        let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy();
        if let Some(url::Host::Domain(domain)) = validated.host() {
            builder = builder.resolve_to_addrs(domain, &pinned);
        }
        builder
            .timeout(std::time::Duration::from_secs(timeout_secs))
            .user_agent(concat!("hermes-tools/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|error| {
                hermes_core::HermesError::Tool(format!(
                    "hosted video client failed: {}",
                    error.without_url()
                ))
            })
    }

    fn parse_url(raw: &str) -> HermesResult<Url> {
        Url::parse(raw).map_err(|_| {
            hermes_core::HermesError::Validation("invalid hosted video endpoint".to_owned())
        })
    }

    async fn read_error_response(&self, response: reqwest::Response) -> hermes_core::HermesError {
        let status = response.status().as_u16();
        let body = read_bounded_response(response, MAX_HOSTED_VIDEO_RESPONSE_BYTES)
            .await
            .unwrap_or_default();
        self.error_from_body(status, &body)
    }

    /// The error for one provider failure body.
    ///
    /// The whole bounded body is scrubbed before it is cut to size: a key the
    /// limit would otherwise split in half would survive as its readable half.
    fn error_from_body(&self, status: u16, body: &[u8]) -> hermes_core::HermesError {
        let detail = String::from_utf8_lossy(body);
        let scrubbed = self.scrub(&detail);
        hermes_core::HermesError::Provider(format!(
            "hosted video request returned HTTP {status}: {}",
            truncate_chars(&scrubbed, HOSTED_VIDEO_ERROR_CHARS)
        ))
    }
}

#[async_trait]
impl HostedVideoReadTransport for HttpHostedVideoReadTransport {
    async fn upload_video(
        &self,
        file_name: &str,
        bytes: &[u8],
        expires_after_seconds: u64,
    ) -> HermesResult<String> {
        let limit = hermes_core::MAX_VIDEO_BYTES;
        if bytes.is_empty() || bytes.len() > limit {
            return Err(hermes_core::HermesError::Validation(format!(
                "hosted video upload must be between 1 and {limit} bytes"
            )));
        }
        let url = Self::parse_url(&self.endpoint("/files"))?;
        let client = self
            .client_for(&url, HOSTED_VIDEO_REQUEST_TIMEOUT_SECS)
            .await?;
        let boundary = hosted_video_multipart_boundary();
        let body = multipart_files_body(
            &boundary,
            safe_hosted_video_file_name(file_name).as_str(),
            bytes,
            expires_after_seconds,
        );
        let response = client
            .post(url)
            .bearer_auth(self.api_key.as_str())
            .header(
                reqwest::header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(body)
            .send()
            .await
            .map_err(|error| {
                hermes_core::HermesError::Tool(self.scrub(&format!(
                    "hosted video upload failed: {}",
                    error.without_url()
                )))
            })?;
        if !response.status().is_success() {
            return Err(self.read_error_response(response).await);
        }
        let body = read_bounded_response(response, MAX_HOSTED_VIDEO_RESPONSE_BYTES).await?;
        let value: serde_json::Value = serde_json::from_slice(&body).map_err(|_| {
            hermes_core::HermesError::Provider(
                "hosted video upload returned an invalid JSON body".to_owned(),
            )
        })?;
        let file_id = value
            .get("id")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|id| valid_hosted_file_id(id))
            .ok_or_else(|| {
                hermes_core::HermesError::Provider(
                    "hosted video upload did not return a usable file id".to_owned(),
                )
            })?;
        Ok(file_id.to_owned())
    }

    async fn read_video(
        &self,
        file_id: &str,
        prompt: &str,
        model: &str,
    ) -> HermesResult<HostedVideoAnswer> {
        if !valid_hosted_file_id(file_id) {
            return Err(hermes_core::HermesError::Validation(
                "hosted video file id is invalid".to_owned(),
            ));
        }
        if prompt.trim().is_empty() || model.trim().is_empty() {
            return Err(hermes_core::HermesError::Validation(
                "hosted video read requires a prompt and model".to_owned(),
            ));
        }
        let url = Self::parse_url(&self.endpoint("/responses"))?;
        let client = self
            .client_for(&url, HOSTED_VIDEO_REQUEST_TIMEOUT_SECS)
            .await?;
        let payload = hosted_read_request_body(file_id, prompt, model);
        let response = client
            .post(url)
            .bearer_auth(self.api_key.as_str())
            .json(&payload)
            .send()
            .await
            .map_err(|error| {
                hermes_core::HermesError::Tool(self.scrub(&format!(
                    "hosted video read failed: {}",
                    error.without_url()
                )))
            })?;
        if !response.status().is_success() {
            return Err(self.read_error_response(response).await);
        }
        let body = read_bounded_response(response, MAX_HOSTED_VIDEO_RESPONSE_BYTES).await?;
        let value: serde_json::Value = serde_json::from_slice(&body).map_err(|_| {
            hermes_core::HermesError::Provider(
                "hosted video read returned an invalid JSON body".to_owned(),
            )
        })?;
        Ok(hosted_answer_from_json(&value))
    }

    async fn delete_video(&self, file_id: &str) -> HermesResult<()> {
        if !valid_hosted_file_id(file_id) {
            return Err(hermes_core::HermesError::Validation(
                "hosted video file id is invalid".to_owned(),
            ));
        }
        let url = Self::parse_url(&self.endpoint(&format!("/files/{file_id}")))?;
        let client = self
            .client_for(&url, HOSTED_VIDEO_DELETE_TIMEOUT_SECS)
            .await?;
        let response = client
            .delete(url)
            .bearer_auth(self.api_key.as_str())
            .send()
            .await
            .map_err(|error| {
                hermes_core::HermesError::Tool(self.scrub(&format!(
                    "hosted video delete failed: {}",
                    error.without_url()
                )))
            })?;
        if !response.status().is_success() {
            return Err(self.read_error_response(response).await);
        }
        let _ = read_bounded_response(response, MAX_HOSTED_VIDEO_RESPONSE_BYTES).await?;
        Ok(())
    }
}

fn normalize_hosted_base_url(raw: &str) -> HermesResult<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    let url = Url::parse(trimmed).map_err(|_| {
        hermes_core::HermesError::Validation("invalid hosted video base URL".to_owned())
    })?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(hermes_core::HermesError::Security(
            "hosted video base URL must not carry a query or fragment".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

fn valid_hosted_file_id(file_id: &str) -> bool {
    !file_id.is_empty()
        && file_id.len() <= 128
        && file_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

fn truncate_chars(text: &str, limit: usize) -> String {
    text.chars().take(limit).collect()
}

fn hosted_video_multipart_boundary() -> String {
    let nonce = Uuid::new_v4().simple().to_string();
    format!("hermes-hosted-video-{nonce}")
}

fn multipart_files_body(
    boundary: &str,
    file_name: &str,
    bytes: &[u8],
    expires_after_seconds: u64,
) -> Vec<u8> {
    let ttl = expires_after_seconds.to_string();
    let mut body = Vec::with_capacity(bytes.len().saturating_add(512));
    for (name, value) in [
        ("purpose", "user_data"),
        ("expires_after[anchor]", "created_at"),
        ("expires_after[seconds]", ttl.as_str()),
    ] {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{file_name}\"\r\nContent-Type: video/mp4\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

async fn read_bounded_response(
    mut response: reqwest::Response,
    cap: usize,
) -> HermesResult<Vec<u8>> {
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|error| {
        hermes_core::HermesError::Tool(format!(
            "hosted video response failed: {}",
            error.without_url()
        ))
    })? {
        if bytes.len().saturating_add(chunk.len()) > cap {
            return Err(hermes_core::HermesError::Validation(format!(
                "hosted video response exceeds {cap} bytes"
            )));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

fn hosted_read_request_body(file_id: &str, prompt: &str, model: &str) -> serde_json::Value {
    serde_json::json!({
        "model": model,
        "store": false,
        "tools": [{"type": "video_read", "execution": "server"}],
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_video_reference", "execution": "server", "file_id": file_id},
                {"type": "input_text", "text": prompt}
            ]
        }]
    })
}

fn append_within_byte_budget(text: &mut String, chunk: &str, max_bytes: usize) {
    let remaining = max_bytes.saturating_sub(text.len());
    if remaining == 0 {
        return;
    }
    let mut take = remaining.min(chunk.len());
    while !chunk.is_char_boundary(take) {
        take -= 1;
    }
    text.push_str(&chunk[..take]);
}

fn hosted_answer_from_json(value: &serde_json::Value) -> HostedVideoAnswer {
    let status = value
        .get("status")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let mut text = String::new();
    let mut read_completed = false;
    if let Some(output) = value.get("output").and_then(serde_json::Value::as_array) {
        for item in output {
            if item.get("type").and_then(serde_json::Value::as_str)
                == Some("video_read_call_output")
                && item.get("output").is_some_and(|output| !output.is_string())
            {
                read_completed = true;
            }
            let Some(content) = item.get("content").and_then(serde_json::Value::as_array) else {
                continue;
            };
            for part in content {
                if part.get("type").and_then(serde_json::Value::as_str) == Some("output_text")
                    && let Some(chunk) = part.get("text").and_then(serde_json::Value::as_str)
                {
                    append_within_byte_budget(&mut text, chunk, MAX_HOSTED_VIDEO_ANSWER_BYTES);
                }
            }
        }
    }
    let output_text =
        (read_completed && status == "completed" && !text.trim().is_empty()).then_some(text);
    HostedVideoAnswer {
        status,
        output_text,
        read_completed,
    }
}

/// Build a safe upload name that cannot carry a local directory or private stem.
#[must_use]
pub fn safe_hosted_video_file_name(raw: &str) -> String {
    let extension = std::path::Path::new(raw)
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .map_or_else(|| "mp4".to_owned(), str::to_ascii_lowercase);
    let extension = match extension.as_str() {
        "mp4" | "mov" | "webm" | "mpeg" | "mpg" | "avi" | "mkv" => extension,
        _ => "mp4".to_owned(),
    };
    format!("clip.{extension}")
}

/// Whether a provider error says its Chat Completions route rejected `video_url`.
///
/// This is the fallback signal for models that accept video on another route
/// but not through the current chat wire shape. The scan is bounded.
#[must_use]
pub fn is_video_url_unsupported_error(message: &str) -> bool {
    let lower = message
        .chars()
        .take(4_096)
        .collect::<String>()
        .to_ascii_lowercase();
    lower.contains("invalid value: 'video_url'")
        || lower.contains("invalid value: \"video_url\"")
        || lower.contains("codex responses does not support")
}

/// Whether a provider error says input audio is unsupported on this route.
#[must_use]
pub fn is_audio_unsupported_error(message: &str) -> bool {
    let lower = message
        .chars()
        .take(4_096)
        .collect::<String>()
        .to_ascii_lowercase();
    [
        "does not support audio",
        "audio input is not supported",
        "unsupported content type: input_audio",
        "invalid value: 'input_audio'",
        "expected to be either text or image_url",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use hermes_core::{HermesError, HermesResult, VideoInput};

    use super::*;

    const MP4: &[u8] = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00";

    struct RecordingTransport {
        calls: Mutex<Vec<String>>,
        answer: HostedVideoAnswer,
        fail_read: AtomicBool,
    }

    impl RecordingTransport {
        fn new(answer: HostedVideoAnswer) -> Self {
            Self {
                calls: Mutex::new(Vec::new()),
                answer,
                fail_read: AtomicBool::new(false),
            }
        }

        fn calls(&self) -> Vec<String> {
            self.calls.lock().unwrap().clone()
        }
    }

    #[async_trait::async_trait]
    impl HostedVideoReadTransport for RecordingTransport {
        async fn upload_video(
            &self,
            file_name: &str,
            bytes: &[u8],
            expires_after_seconds: u64,
        ) -> HermesResult<String> {
            self.calls.lock().unwrap().push(format!(
                "upload:{file_name}:{}:{expires_after_seconds}",
                bytes.len()
            ));
            Ok("file-1".to_owned())
        }

        async fn read_video(
            &self,
            file_id: &str,
            prompt: &str,
            model: &str,
        ) -> HermesResult<HostedVideoAnswer> {
            self.calls
                .lock()
                .unwrap()
                .push(format!("read:{file_id}:{prompt}:{model}"));
            if self.fail_read.load(Ordering::SeqCst) {
                Err(HermesError::Tool("read failed".to_owned()))
            } else {
                Ok(self.answer.clone())
            }
        }

        async fn delete_video(&self, file_id: &str) -> HermesResult<()> {
            self.calls.lock().unwrap().push(format!("delete:{file_id}"));
            Ok(())
        }
    }

    fn clip() -> VideoInput {
        VideoInput::from_bytes("video/mp4", MP4).unwrap()
    }

    #[tokio::test]
    async fn upload_is_read_then_deleted_and_an_unread_file_is_not_an_answer() {
        let route = HostedVideoRoute::new("https://api.openai.com/v1/", "gpt-6.3-astra", false);
        let transport = RecordingTransport::new(HostedVideoAnswer::completed("red, then blue"));
        let answer = analyze_video_via_hosted_read(
            &transport,
            &route,
            "/tmp/private name.mp4",
            &clip(),
            "what happens?",
        )
        .await;
        assert_eq!(answer.as_deref(), Some("red, then blue"));
        let calls = transport.calls();
        assert_eq!(calls.len(), 3);
        assert!(calls[0].starts_with("upload:clip.mp4:"));
        assert!(!calls[0].contains("private"));
        assert!(calls[1].starts_with("read:file-1:"));
        assert_eq!(calls[2], "delete:file-1");

        transport.fail_read.store(true, Ordering::SeqCst);
        assert!(
            analyze_video_via_hosted_read(
                &transport,
                &route,
                "clip.mp4",
                &clip(),
                "what happens?",
            )
            .await
            .is_none()
        );
        let calls = transport.calls();
        assert_eq!(calls.len(), 6);
        assert_eq!(calls[5], "delete:file-1");

        let unread = RecordingTransport::new(HostedVideoAnswer::unread());
        assert!(
            analyze_video_via_hosted_read(&unread, &route, "clip.mp4", &clip(), "what happens?",)
                .await
                .is_none()
        );
        let calls = unread.calls();
        assert_eq!(calls.last().map(String::as_str), Some("delete:file-1"));
    }

    #[tokio::test]
    async fn nothing_is_uploaded_off_the_official_api_or_beside_tools() {
        assert!(hosted_video_read_eligible(
            "https://api.openai.com/v1",
            "gpt-6.3-astra"
        ));
        let invalid = [
            HostedVideoRoute::new(
                "https://chatgpt.com/backend-api/codex",
                "gpt-6.3-astra",
                false,
            ),
            HostedVideoRoute::new(
                "https://api.openai.com.example.org/v1",
                "gpt-6.3-astra",
                false,
            ),
            HostedVideoRoute::new("https://api.openai.com/v1", "gpt-6.1-terra", false),
            HostedVideoRoute::new("https://api.openai.com/v1", "gpt-6.3-astra", true),
            HostedVideoRoute::new("http://api.openai.com/v1", "gpt-6.3-astra", false),
            HostedVideoRoute::new("https://user@api.openai.com/v1", "gpt-6.3-astra", false),
        ];
        for route in invalid {
            let transport = RecordingTransport::new(HostedVideoAnswer::completed("wrong"));
            assert!(
                analyze_video_via_hosted_read(&transport, &route, "clip.mp4", &clip(), "question",)
                    .await
                    .is_none(),
                "{route:?}"
            );
            assert_eq!(transport.calls(), Vec::<String>::new());
        }
    }

    #[test]
    fn chat_video_rejection_and_unread_answers_are_classified() {
        assert!(is_video_url_unsupported_error(
            "Error code: 400 - Invalid value: 'video_url'. Supported values are: 'text'"
        ));
        assert!(is_video_url_unsupported_error(
            "codex responses does not support raw video parts"
        ));
        assert!(!is_video_url_unsupported_error(
            "maximum context length is 8192 tokens"
        ));
        assert!(is_audio_unsupported_error(
            "Invalid content: expected to be either text or image_url"
        ));
        assert_eq!(safe_hosted_video_file_name("../../secret.MP4"), "clip.mp4");
        assert_eq!(safe_hosted_video_file_name("notes.txt"), "clip.mp4");
    }

    #[test]
    fn error_bodies_are_scrubbed_before_they_are_cut_short() {
        const KEY: &str = "sk-hosted-credential-0123456789";
        let transport =
            HttpHostedVideoReadTransport::new("https://api.openai.com/v1/", KEY).unwrap();
        // The key straddles the cut: cutting first would keep its first half,
        // and the scrubbed marker still fits inside the kept text.
        let body = format!("{}{KEY}{}", "x".repeat(500), "y".repeat(600));
        // The detail is the message inside `HermesError::Provider`; its
        // `Display` adds the category prefix on top.
        let HermesError::Provider(error) = transport.error_from_body(400, body.as_bytes()) else {
            panic!("a provider failure must surface as a provider error");
        };
        assert!(
            error.starts_with("hosted video request returned HTTP 400: "),
            "{error}"
        );
        assert!(!error.contains("sk-ho"), "{error}");
        assert!(!error.contains(KEY), "{error}");
        assert!(
            error.contains("[REDACTED]"),
            "the key is removed whole before the cut: {error}"
        );
        assert!(
            error.chars().count()
                <= "hosted video request returned HTTP 400: ".chars().count()
                    + HOSTED_VIDEO_ERROR_CHARS,
            "{error}"
        );

        // A credential-shaped value and a key split across the body are both
        // removed from the whole bounded body, wherever they sit.
        let other = format!(
            "bad key {} and again {} near the end {}",
            "sk-AAAAAAAAAAAAAAAAAAAAAAAA", KEY, KEY
        );
        let error = transport.error_from_body(401, other.as_bytes()).to_string();
        assert!(!error.contains("sk-AAAA"), "{error}");
        assert!(!error.contains(KEY), "{error}");

        // The key never reaches debug output, and a non-UTF-8 body still
        // yields a bounded message.
        assert!(!format!("{transport:?}").contains(KEY));
        let lossy = transport.error_from_body(502, &[0xff, b'a', 0xfe, b'b']);
        assert!(lossy.to_string().contains("HTTP 502"), "{lossy}");
    }

    #[test]
    fn hosted_read_request_matches_upstream_wire_shape() {
        let payload = hosted_read_request_body("file-1", "what happens?", "gpt-6.3-astra");
        assert_eq!(
            payload,
            serde_json::json!({
                "model": "gpt-6.3-astra",
                "store": false,
                "tools": [{"type": "video_read", "execution": "server"}],
                "input": [{
                    "role": "user",
                    "content": [
                        {"type": "input_video_reference", "execution": "server", "file_id": "file-1"},
                        {"type": "input_text", "text": "what happens?"}
                    ]
                }]
            })
        );
        assert_eq!(payload.get("instructions"), None);
    }

    #[test]
    fn unread_video_apologies_are_never_answers() {
        let answer = hosted_answer_from_json(&serde_json::json!({
            "status": "completed",
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": "The video is unavailable."}]
            }]
        }));
        assert!(!answer.read_completed);
        assert_eq!(answer.output_text, None);
        assert_eq!(answer.usable_answer(), None);

        let answer = hosted_answer_from_json(&serde_json::json!({
            "status": "completed",
            "output": [
                {"type": "video_read_call_output", "output": "The video is unavailable."},
                {"type": "message", "content": [{"type": "output_text", "text": "The video is unavailable."}]}
            ]
        }));
        assert!(!answer.read_completed);
        assert_eq!(answer.output_text, None);
        assert_eq!(answer.usable_answer(), None);

        let answer = hosted_answer_from_json(&serde_json::json!({
            "status": "completed",
            "output": [
                {"type": "video_read_call_output", "output": {"frames": []}},
                {"type": "message", "content": [{"type": "output_text", "text": "red, then blue"}]}
            ]
        }));
        assert!(answer.read_completed);
        assert_eq!(answer.output_text.as_deref(), Some("red, then blue"));
        assert_eq!(answer.usable_answer().as_deref(), Some("red, then blue"));
    }

    #[test]
    fn hosted_answer_text_respects_the_byte_budget_not_the_char_count() {
        let long_text = "\u{e9}".repeat(MAX_HOSTED_VIDEO_ANSWER_BYTES / 2 + 8);
        let answer = hosted_answer_from_json(&serde_json::json!({
            "status": "completed",
            "output": [
                {"type": "video_read_call_output", "output": {"frames": []}},
                {"type": "message", "content": [{"type": "output_text", "text": long_text}]}
            ]
        }));
        assert_eq!(
            answer.output_text.as_ref().map(String::len),
            Some(MAX_HOSTED_VIDEO_ANSWER_BYTES)
        );
        assert_eq!(
            answer.usable_answer().as_ref().map(String::len),
            Some(MAX_HOSTED_VIDEO_ANSWER_BYTES)
        );

        let mut sliced = String::new();
        append_within_byte_budget(&mut sliced, "\u{e9}\u{e9}\u{e9}", 5);
        assert_eq!(sliced, "\u{e9}\u{e9}");
        assert_eq!(sliced.len(), 4);
    }

    #[test]
    fn multipart_boundaries_are_random_per_request() {
        let first = hosted_video_multipart_boundary();
        let second = hosted_video_multipart_boundary();
        assert_ne!(first, second);
        let body = multipart_files_body(&first, "clip.mp4", MP4, 3_600);
        let body = String::from_utf8_lossy(&body);
        assert!(body.contains(&format!("--{first}\r\n")));
        assert!(body.contains("\r\n\r\nuser_data\r\n"));
        assert!(body.contains(&format!("\r\n--{first}--\r\n")));
    }

    fn header_content_length(headers: &str) -> Option<usize> {
        headers.lines().find_map(|line| {
            line.strip_prefix("content-length:")
                .and_then(|value| value.trim().parse().ok())
        })
    }

    async fn serve_hosted_mock(
        listener: tokio::net::TcpListener,
        records: Arc<Mutex<Vec<String>>>,
    ) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let mut buffer = Vec::new();
            let mut chunk = [0_u8; 4096];
            loop {
                let Ok(read) = stream.read(&mut chunk).await else {
                    return;
                };
                if read == 0 {
                    break;
                }
                buffer.extend_from_slice(&chunk[..read]);
                let Some(headers_end) = buffer.windows(4).position(|window| window == b"\r\n\r\n")
                else {
                    continue;
                };
                let headers = String::from_utf8_lossy(&buffer[..headers_end]).to_ascii_lowercase();
                let length = header_content_length(&headers).unwrap_or(0);
                let expected = headers_end.saturating_add(4).saturating_add(length);
                while buffer.len() < expected {
                    let Ok(read) = stream.read(&mut chunk).await else {
                        return;
                    };
                    if read == 0 {
                        break;
                    }
                    buffer.extend_from_slice(&chunk[..read]);
                }
                break;
            }
            let request = String::from_utf8_lossy(&buffer).to_string();
            records.lock().unwrap().push(request.clone());
            let first_line = request.lines().next().unwrap_or_default();
            let body = if first_line.starts_with("POST /v1/files ") {
                assert!(request.contains("name=\"purpose\""));
                assert!(request.contains("expires_after[seconds]"));
                assert!(request.contains("filename=\"clip.mp4\""));
                assert!(request.contains("\r\n\r\nuser_data\r\n"));
                "{\"id\":\"file-test-1\"}"
            } else if first_line.starts_with("POST /v1/responses ") {
                assert!(request.contains("file-test-1"));
                "{\"status\":\"completed\",\"output\":[{\"type\":\"video_read_call_output\",\"output\":{\"frames\":[]}},{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"hosted answer\"}]}]}"
            } else if first_line.starts_with("DELETE /v1/files/file-test-1 ") {
                "{}"
            } else {
                let response =
                    "HTTP/1.1 404 Not Found\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
                let _ = stream.write_all(response.as_bytes()).await;
                let _ = stream.flush().await;
                continue;
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes()).await;
            let _ = stream.flush().await;
            if first_line.starts_with("DELETE ") {
                break;
            }
        }
    }

    #[tokio::test]
    async fn http_transport_uploads_reads_and_deletes_against_a_local_mock() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let records = Arc::new(Mutex::new(Vec::new()));
        let server = tokio::spawn(serve_hosted_mock(listener, Arc::clone(&records)));
        let transport =
            HttpHostedVideoReadTransport::new_loopback_for_tests(format!("http://{address}/v1/"))
                .unwrap();
        let file_id = transport
            .upload_video("clip.mp4", MP4, 3_600)
            .await
            .unwrap();
        assert_eq!(file_id, "file-test-1");
        let answer = transport
            .read_video(&file_id, "what happens?", "gpt-6.3-astra")
            .await
            .unwrap();
        assert_eq!(answer.output_text.as_deref(), Some("hosted answer"));
        assert!(answer.read_completed);
        transport.delete_video(&file_id).await.unwrap();
        server.await.unwrap();
        let records = records.lock().unwrap();
        assert_eq!(records.len(), 3);
        assert!(records[0].starts_with("POST /v1/files "));
        assert!(records[0].contains("clip.mp4"));
        let boundary = records[0]
            .split("boundary=")
            .nth(1)
            .and_then(|rest| rest.split("\r\n").next())
            .unwrap();
        assert!(records[0].contains(&format!("--{boundary}\r\n")));
        let (_, response_body) = records[1].split_once("\r\n\r\n").unwrap();
        let payload: serde_json::Value = serde_json::from_str(response_body).unwrap();
        assert_eq!(
            payload,
            hosted_read_request_body("file-test-1", "what happens?", "gpt-6.3-astra")
        );
        assert!(records[2].starts_with("DELETE /v1/files/file-test-1 "));
    }

    #[tokio::test]
    async fn http_transport_is_official_https_only_and_rejects_bad_ids() {
        for base in [
            "https://api.openai.com.example.org/v1",
            "http://api.openai.com/v1",
            "https://user@api.openai.com/v1",
            "https://api.openai.com/v1?redirect=evil",
        ] {
            assert!(
                HttpHostedVideoReadTransport::new(base, "key").is_err(),
                "{base}"
            );
        }
        let transport =
            HttpHostedVideoReadTransport::new("https://api.openai.com/v1/", "test-key").unwrap();
        assert!(!format!("{transport:?}").contains("test-key"));
        for bad in ["../secret", "file/../x", "", "file id"] {
            assert!(transport.delete_video(bad).await.is_err(), "{bad}");
            assert!(
                transport
                    .read_video(bad, "question", "gpt-6.3-astra")
                    .await
                    .is_err(),
                "{bad}"
            );
        }
        assert_eq!(
            hosted_answer_from_json(&serde_json::json!({
                "status": "completed",
                "output": [
                    {"type": "video_read_call_output", "output": {"frames": []}},
                    {"type": "message", "content": [{"type": "output_text", "text": "looked"}]}
                ]
            }))
            .output_text
            .as_deref(),
            Some("looked")
        );
        assert_eq!(
            hosted_answer_from_json(&serde_json::json!({
                "output": [
                    {"type": "video_read_call_output", "output": {"frames": []}},
                    {"type": "message", "content": [{"type": "output_text", "text": "looked"}]}
                ]
            }))
            .output_text,
            None
        );
        assert!(
            !hosted_answer_from_json(&serde_json::json!({"status": "completed"})).read_completed
        );
    }
}
