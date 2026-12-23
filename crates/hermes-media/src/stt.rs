//! Speech-to-text provider contracts and hardened OpenAI and local command
//! implementations.
//!
//! The OpenAI transport manually frames a bounded `multipart/form-data` body (the
//! workspace uses a intentionally small `reqwest` feature set) and accepts only JSON
//! transcripts. The command transport is designed for local Whisper CLI binaries: it
//! receives a temporary audio path through an argv template, runs with a cleared
//! environment, and captures bounded UTF-8 standard output.

use std::time::Duration;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use reqwest::header::CONTENT_TYPE;
use serde_json::Value;
use url::Url;
use uuid::Uuid;
use zeroize::Zeroizing;

use crate::audio::{AudioFormat, MAX_AUDIO_BYTES, ensure_audio_size};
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

/// Default OpenAI transcription model.
const OPENAI_DEFAULT_MODEL: &str = "whisper-1";

/// Default command-provider deadline.
const COMMAND_TIMEOUT: Duration = Duration::from_secs(300);

/// Maximum standard-error bytes retained from a command provider.
const MAX_COMMAND_STDERR: usize = 64 * 1024;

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
        if let Some(language) = self.language.as_deref()
            && (language.is_empty()
                || language.len() > 32
                || !language.chars().all(|character| {
                    character.is_ascii_alphanumeric() || matches!(character, '-' | '_')
                }))
        {
            return Err(HermesError::Validation(
                "STT language must be 1-32 alphanumeric, '-' or '_' characters".to_owned(),
            ));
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
        let (content_type, body) = build_multipart(request)?;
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
        Ok(SttResponse {
            text,
            language: value
                .get("language")
                .and_then(Value::as_str)
                .map(|language| sanitize_secret_text(language, Some(self.api_key.as_str()))),
            duration_secs: value.get("duration").and_then(Value::as_f64),
            provider: self.name().to_owned(),
        })
    }
}

/// Build a bounded `multipart/form-data` body for the OpenAI transcription API.
fn build_multipart(request: &SttRequest) -> HermesResult<(String, Vec<u8>)> {
    let boundary = format!("hermes-boundary-{}", Uuid::new_v4().simple());
    let mut body = Vec::with_capacity(request.audio.len().saturating_add(1_024));
    push_form_field(
        &mut body,
        &boundary,
        "model",
        request.model.as_deref().unwrap_or(OPENAI_DEFAULT_MODEL),
    );
    if let Some(language) = request.language.as_deref() {
        push_form_field(&mut body, &boundary, "language", language);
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
        let language = request.language.as_deref().unwrap_or_default();
        let model = request.model.as_deref().unwrap_or_default();
        if contains_placeholder(&self.args, "{language}") {
            validate_substituted_option("STT language", language)?;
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
                ("{language}", language),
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
        Ok(SttResponse {
            text,
            language: request.language.clone(),
            duration_secs: None,
            provider: self.name().to_owned(),
        })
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
}
