//! Voice-session state, transcript turns, push-to-talk/wake-word/continuous controls,
//! and low-latency sentence chunking for streaming TTS playback.

use std::path::Path;

use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::Redactor;
use time::OffsetDateTime;

use crate::audio::{AudioFormat, WakeWordMatcher};
use crate::stt::SpeechPresence;
use crate::tools::PlaybackHistory;
use crate::tts::{TtsProvider, TtsRequest, TtsResponse, synthesize_paced_sentences};

/// Maximum characters accepted in one voice turn.
pub const MAX_VOICE_TURN_CHARS: usize = 64 * 1024;

/// Maximum committed turns retained by a voice session.
pub const DEFAULT_MAX_VOICE_TURNS: usize = 512;

/// Maximum bytes emitted by [`VoiceModeController::export_transcript`].
pub const MAX_TRANSCRIPT_EXPORT_BYTES: usize = 1024 * 1024;

/// Marker appended when transcript export truncates remaining turns.
const TRUNCATION_MARKER: &str = "[transcript truncated]\n";

/// Default target chunk size for streaming text-to-speech playback.
pub const DEFAULT_TTS_CHUNK_CHARS: usize = 180;

/// Speaker role attached to a transcript turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VoiceRole {
    /// Speech captured from the user.
    User,
    /// Text spoken back by the assistant.
    Assistant,
}

/// Interaction model controlling when the microphone is captured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceMode {
    /// Capture only while the push-to-talk control is held.
    PushToTalk,
    /// Capture only after a wake word activates the session.
    WakeWord,
    /// Capture continuously until muted or stopped.
    Continuous,
}

/// How a finished take from a microphone ended.
///
/// The room-noise gate may drop only a take that silence ended on an open
/// microphone. A take the user ended by hand is always transcribed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TakeEnd {
    /// Silence ended the take on an open microphone.
    Silence,
    /// The user ended the take, or chose the audio to send: a record key, a
    /// push-to-talk release, an explicit stop, a dictation, or a voice note.
    ByHand,
}

/// Whether a finished take goes on to transcription.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TakeVerdict {
    /// The take is transcribed.
    Transcribe,
    /// The voice detector is sure that nobody speaks in the take, so it is not
    /// transcribed.
    NoSpeech,
}

/// Decide whether a finished take goes on to transcription.
///
/// Only a clear answer from the voice detector counts: a take that silence
/// ended on an open microphone ([`TakeEnd::Silence`]) is dropped when the
/// detector heard nobody speak in it ([`SpeechPresence::Silence`]). When the
/// detector is not on this machine, cannot read the clip, or takes too long,
/// it answers [`SpeechPresence::Unknown`] and the take goes on as if nothing
/// had been asked. A television is speech: this does not stop it. A take the
/// user ended by hand ([`TakeEnd::ByHand`]) is never dropped, whatever the
/// detector heard.
#[must_use]
pub const fn take_verdict(end: TakeEnd, speech: SpeechPresence) -> TakeVerdict {
    match (end, speech) {
        (TakeEnd::Silence, SpeechPresence::Silence) => TakeVerdict::NoSpeech,
        _ => TakeVerdict::Transcribe,
    }
}

/// Notice shown when a voice note transcribed to no words, naming the saved
/// recording so the user can find the audio they expected words in.
///
/// Only the file name is used, never a directory: a notice is displayed, not
/// a path to follow. A recording whose name is missing or malformed leaves a
/// generic notice.
#[must_use]
pub fn empty_transcript_notice(recording: Option<&Path>) -> String {
    let name = recording
        .and_then(Path::file_name)
        .and_then(std::ffi::OsStr::to_str)
        .map(str::trim)
        .filter(|name| !name.is_empty() && !name.chars().any(char::is_control));
    name.map_or_else(
        || "No speech was recognized in the recording.".to_owned(),
        |name| format!("No speech was recognized. The recording was saved as {name}."),
    )
}

/// One committed transcript turn.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct VoiceTurn {
    /// Speaker role.
    pub role: VoiceRole,
    /// Clean transcript text.
    pub text: String,
    /// Time at which the turn was recorded.
    #[serde(with = "time::serde::rfc3339")]
    pub timestamp: OffsetDateTime,
}

impl VoiceTurn {
    /// Build a user turn stamped with the current time.
    ///
    /// Built-in credential shapes are redacted before the text is stored.
    #[must_use]
    pub fn user(text: impl Into<String>) -> Self {
        let text = text.into();
        Self {
            role: VoiceRole::User,
            text: Redactor::redact_text(&text, None),
            timestamp: OffsetDateTime::now_utc(),
        }
    }

    /// Build an assistant turn stamped with the current time.
    ///
    /// Built-in credential shapes are redacted before the text is stored.
    #[must_use]
    pub fn assistant(text: impl Into<String>) -> Self {
        let text = text.into();
        Self {
            role: VoiceRole::Assistant,
            text: Redactor::redact_text(&text, None),
            timestamp: OffsetDateTime::now_utc(),
        }
    }
}

/// Observable state of one voice session.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceSessionState {
    /// Active interaction model.
    pub mode: VoiceMode,
    /// Whether captured audio is currently admitted.
    pub listening: bool,
    /// Whether capture has been muted by the user.
    pub muted: bool,
    /// Whether playback/interaction was interrupted.
    pub interrupted: bool,
    /// Committed transcript turns in chronological order.
    pub turns: Vec<VoiceTurn>,
}

/// State machine coordinating push-to-talk, wake-word, and continuous voice loops.
#[derive(Debug, Clone)]
pub struct VoiceModeController {
    state: VoiceSessionState,
    /// What the listener actually heard, shared with every [`crate::tools::SpeakTool`]
    /// built against the same handle. `prepare_speech` records the committed
    /// spoken response of an uninterrupted turn, and the playback pipeline
    /// reports each chunk it finished playing through
    /// [`VoiceModeController::record_played_chunk`].
    playback_history: PlaybackHistory,
}

impl VoiceModeController {
    /// Create a controller for `mode` with no committed turns.
    #[must_use]
    pub fn new(mode: VoiceMode) -> Self {
        Self {
            state: VoiceSessionState {
                mode,
                listening: mode == VoiceMode::Continuous,
                muted: false,
                interrupted: false,
                turns: Vec::new(),
            },
            playback_history: PlaybackHistory::default(),
        }
    }

    /// Share the playback pipeline's record of played audio with this
    /// controller.
    ///
    /// Clones of [`PlaybackHistory`] share one record through its inner
    /// [`std::sync::Arc`], so the `speak` tool built on the same handle reads
    /// exactly what this controller and the playback sink record.
    #[must_use]
    pub fn with_playback_history(mut self, playback_history: PlaybackHistory) -> Self {
        self.playback_history = playback_history;
        self
    }

    /// The record of played audio this controller feeds.
    #[must_use]
    pub fn playback_history(&self) -> &PlaybackHistory {
        &self.playback_history
    }

    /// Record one TTS chunk the playback pipeline finished playing.
    ///
    /// This is the trusted path during playback: only audio the listener
    /// actually heard is recorded, so an interrupted response leaves only its
    /// played prefix in the history.
    pub fn record_played_chunk(&self, chunk: &str) {
        self.playback_history.record_played(chunk);
    }

    /// Borrow the current session state.
    #[must_use]
    pub fn state(&self) -> &VoiceSessionState {
        &self.state
    }

    /// Active interaction model.
    #[must_use]
    pub const fn mode(&self) -> VoiceMode {
        self.state.mode
    }

    /// Committed turns in chronological order.
    #[must_use]
    pub fn turns(&self) -> &[VoiceTurn] {
        &self.state.turns
    }

    /// Switch interaction modes, resetting capture according to the new mode.
    pub fn set_mode(&mut self, mode: VoiceMode) {
        self.state.mode = mode;
        self.state.listening = mode == VoiceMode::Continuous && !self.state.muted;
        self.state.interrupted = false;
    }

    /// Begin capture unless the session is muted.
    pub fn start_listening(&mut self) -> bool {
        if self.state.muted {
            return false;
        }
        self.state.listening = true;
        true
    }

    /// Stop capturing audio.
    pub fn stop_listening(&mut self) {
        self.state.listening = false;
    }

    /// Press the push-to-talk control.
    pub fn press_push_to_talk(&mut self) -> bool {
        if self.state.mode != VoiceMode::PushToTalk || self.state.muted {
            return false;
        }
        self.state.listening = true;
        self.state.interrupted = false;
        true
    }

    /// Release the push-to-talk control.
    pub fn release_push_to_talk(&mut self) {
        if self.state.mode == VoiceMode::PushToTalk {
            self.state.listening = false;
        }
    }

    /// Feed a transcript to the wake-word matcher and open the capture window on hit.
    pub fn activate_wake_word(&mut self, matcher: &mut WakeWordMatcher, transcript: &str) -> bool {
        if self.state.mode != VoiceMode::WakeWord || self.state.muted {
            return false;
        }
        if !matcher.check(transcript) {
            return false;
        }
        self.state.listening = true;
        self.state.interrupted = false;
        true
    }

    /// Mute capture and close the listening window.
    pub fn mute(&mut self) {
        self.state.muted = true;
        self.state.listening = false;
    }

    /// Unmute capture; continuous mode resumes listening immediately.
    pub fn unmute(&mut self) {
        self.state.muted = false;
        if self.state.mode == VoiceMode::Continuous {
            self.state.listening = true;
        }
    }

    /// Flag the current spoken response as interrupted and stop capture.
    pub fn interrupt(&mut self) {
        self.state.interrupted = true;
        self.state.listening = false;
    }

    /// Clear the interrupt flag without changing capture state.
    pub fn clear_interrupt(&mut self) {
        self.state.interrupted = false;
    }

    /// Commit a user transcript when the session is listening and unmuted.
    ///
    /// Empty or whitespace-only transcripts are ignored. Returns the newly committed
    /// turn so callers can drive downstream reasoning.
    pub fn accept_transcript(&mut self, transcript: &str) -> HermesResult<Option<VoiceTurn>> {
        if self.state.muted || !self.state.listening {
            return Ok(None);
        }
        let text = transcript.trim();
        if text.is_empty() {
            return Ok(None);
        }
        validate_turn_text(text)?;
        let turn = VoiceTurn::user(text);
        self.push_turn(turn.clone());
        self.state.interrupted = false;
        if self.state.mode == VoiceMode::WakeWord {
            self.state.listening = false;
        }
        Ok(Some(turn))
    }

    /// Commit a finished take from a microphone, after the room-noise gate.
    ///
    /// A take that silence ended on an open microphone is dropped when the
    /// voice detector is sure that nobody speaks in it ([`take_verdict`]): a
    /// transcriber would otherwise turn the room noise into a user turn. A
    /// take the user ended by hand, and one the detector could not read, are
    /// committed through [`Self::accept_transcript`] like any other.
    pub fn accept_take(
        &mut self,
        transcript: &str,
        end: TakeEnd,
        speech: SpeechPresence,
    ) -> HermesResult<Option<VoiceTurn>> {
        if take_verdict(end, speech) == TakeVerdict::NoSpeech {
            return Ok(None);
        }
        self.accept_transcript(transcript)
    }

    /// Commit a voice-note transcription and report the saved recording when
    /// no words were recognized.
    ///
    /// A voice note is audio the user chose to send, so its recording is kept
    /// even when the transcript is empty. The notice names the file so the
    /// words they expected do not simply disappear.
    pub fn accept_voice_note(
        &mut self,
        transcript: &str,
        recording: Option<&Path>,
    ) -> HermesResult<(Option<VoiceTurn>, Option<String>)> {
        let turn = self.accept_transcript(transcript)?;
        let notice = transcript
            .trim()
            .is_empty()
            .then(|| empty_transcript_notice(recording));
        Ok((turn, notice))
    }

    /// Record an assistant response and split it into low-latency playback chunks.
    pub fn prepare_speech(&mut self, text: &str, max_chars: usize) -> HermesResult<Vec<String>> {
        let text = text.trim();
        validate_turn_text(text)?;
        if max_chars == 0 {
            return Err(HermesError::Validation(
                "TTS chunk size must be at least one character".to_owned(),
            ));
        }
        let chunks = split_tts_sentences(text, max_chars);
        self.push_turn(VoiceTurn::assistant(text));
        // An uninterrupted turn is committed for playback, so its spoken text
        // seeds the shared history before the sink reports chunks; a turn
        // that follows an interrupt records nothing here, because the
        // playback pipeline reports only the chunks that actually played
        // through [`VoiceModeController::record_played_chunk`].
        if !self.state.interrupted {
            self.playback_history.record_played(text);
        }
        self.state.interrupted = false;
        if self.state.mode == VoiceMode::WakeWord {
            self.state.listening = false;
        }
        Ok(chunks)
    }

    /// Synthesize prepared sentence chunks for live playback.
    ///
    /// Each sentence is its own request, so Edge's natural pause at a sentence
    /// join is not buried under the padding around every clip. Every response
    /// passes through [`TtsResponse::with_sentence_pacing`], or through ffmpeg
    /// for a compressed clip, before the playback pipeline queues it. Played
    /// history supplies the first continuity hint; later chunks carry the
    /// sentence synthesized just before them.
    pub async fn synthesize_speech(
        &self,
        chunks: &[String],
        provider: &dyn TtsProvider,
        voice: Option<&str>,
        model: Option<&str>,
        format: AudioFormat,
        ffmpeg: Option<&Path>,
    ) -> HermesResult<Vec<TtsResponse>> {
        let template = TtsRequest {
            text: String::new(),
            voice: voice.map(str::to_owned),
            model: model.map(str::to_owned),
            format,
            speed: None,
            instructions: None,
        };
        synthesize_paced_sentences(
            chunks,
            &template,
            provider,
            &self.playback_history.last_played().unwrap_or_default(),
            ffmpeg,
        )
        .await
    }

    /// Commit a turn, discarding the oldest turns above the retention limit.
    fn push_turn(&mut self, turn: VoiceTurn) {
        self.state.turns.push(turn);
        let excess = self
            .state
            .turns
            .len()
            .saturating_sub(DEFAULT_MAX_VOICE_TURNS);
        if excess > 0 {
            drop(self.state.turns.drain(..excess));
        }
    }

    /// Drop every committed turn without changing mode or capture state.
    pub fn clear(&mut self) {
        self.state.turns.clear();
    }

    /// Number of committed turns.
    #[must_use]
    pub fn turn_count(&self) -> usize {
        self.state.turns.len()
    }

    /// Export a clean, role-prefixed transcript with secrets redacted.
    ///
    /// Both built-in credential shapes and values held in `secrets` are replaced with
    /// `[REDACTED]`. Embedded line breaks are collapsed to spaces so turn text cannot
    /// forge speaker prefixes. Output is capped at [`MAX_TRANSCRIPT_EXPORT_BYTES`].
    #[must_use]
    pub fn export_transcript(&self, secrets: Option<&SecretScope>) -> String {
        let mut output = String::new();
        let content_limit = MAX_TRANSCRIPT_EXPORT_BYTES.saturating_sub(TRUNCATION_MARKER.len());
        for turn in &self.state.turns {
            let role = match turn.role {
                VoiceRole::User => "User",
                VoiceRole::Assistant => "Assistant",
            };
            let text = Redactor::redact_text(&turn.text, secrets);
            let text = collapse_line_breaks(&text);
            // Collapsing a line break can make a previously split secret match. Redact
            // again on the normalized form before it is emitted.
            let text = Redactor::redact_text(&text, secrets);
            let line = format!("{role}: {text}\n");
            if output.len().saturating_add(line.len()) > content_limit {
                output.push_str(TRUNCATION_MARKER);
                break;
            }
            output.push_str(&line);
        }
        output
    }
}

impl Default for VoiceModeController {
    fn default() -> Self {
        Self::new(VoiceMode::PushToTalk)
    }
}

/// Collapse runs of carriage returns and line feeds into a single space.
fn collapse_line_breaks(text: &str) -> String {
    let mut normalized = String::with_capacity(text.len());
    let mut in_break = false;
    for character in text.chars() {
        if matches!(character, '\r' | '\n') {
            if !in_break {
                normalized.push(' ');
                in_break = true;
            }
        } else {
            in_break = false;
            normalized.push(character);
        }
    }
    normalized
}

/// Validate one transcript or assistant response before committing it.
fn validate_turn_text(text: &str) -> HermesResult<()> {
    if text.is_empty() {
        return Err(HermesError::Validation(
            "voice turn text must not be empty".to_owned(),
        ));
    }
    if text.contains('\0') {
        return Err(HermesError::Validation(
            "voice turn text must not contain NUL bytes".to_owned(),
        ));
    }
    let characters = text.chars().count();
    if characters > MAX_VOICE_TURN_CHARS {
        return Err(HermesError::Validation(format!(
            "voice turn of {characters} characters exceeds the {MAX_VOICE_TURN_CHARS}-character limit"
        )));
    }
    Ok(())
}

/// Split `text` into sentence-aware chunks no longer than `max_chars` characters.
///
/// Sentences are packed together while they fit, which reduces TTS request overhead;
/// a sentence longer than the limit is split on word boundaries (and, as a last
/// resort, inside an oversized word). A line that is only `::name{...}` directives
/// is a card on the screen, so it is never read aloud: such lines are dropped
/// before splitting, while a fenced example and an inline mention stay. Every
/// returned chunk is non-empty and respects the character limit, making it safe
/// for low-latency streaming playback. Inputs longer than [`MAX_VOICE_TURN_CHARS`]
/// scalar values are truncated before splitting.
#[must_use]
pub fn split_tts_sentences(text: &str, max_chars: usize) -> Vec<String> {
    if max_chars == 0 {
        return Vec::new();
    }
    let text = truncate_to_char_limit(text, MAX_VOICE_TURN_CHARS);
    let text = strip_nonspoken_lines(text);
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return Vec::new();
    }
    let characters: Vec<char> = normalized.chars().collect();
    let mut sentences = Vec::new();
    let mut current = String::new();
    for (index, character) in characters.iter().enumerate() {
        current.push(*character);
        let at_sentence_end = matches!(character, '.' | '!' | '?');
        let followed_by_break = characters
            .get(index + 1)
            .is_none_or(|next| next.is_whitespace());
        if at_sentence_end && followed_by_break {
            let sentence = current.trim();
            if !sentence.is_empty() {
                sentences.push(sentence.to_owned());
            }
            current.clear();
        }
    }
    let remainder = current.trim();
    if !remainder.is_empty() {
        sentences.push(remainder.to_owned());
    }

    let mut chunks: Vec<String> = Vec::new();
    let mut last_chars = 0_usize;
    for sentence in sentences {
        let sentence_chars = sentence.chars().count();
        if sentence_chars > max_chars {
            last_chars = split_long_sentence(&sentence, max_chars, &mut chunks);
            continue;
        }
        if let Some(last) = chunks.last_mut() {
            let combined = last_chars + 1 + sentence_chars;
            if combined <= max_chars {
                last.push(' ');
                last.push_str(&sentence);
                last_chars = combined;
                continue;
            }
        }
        chunks.push(sentence);
        last_chars = sentence_chars;
    }
    chunks
}

/// Drop directive-only lines from spoken text.
///
/// A line that is only `::name{...}` directives (`::setting`, `::preview`, and
/// plugin directives) is a card on the screen, so it is never read aloud. A
/// fenced block is kept whole, so an example inside one stays content, and an
/// inline mention in running text is not a card line.
fn strip_nonspoken_lines(text: &str) -> String {
    let mut kept: Vec<&str> = Vec::new();
    let mut fence: Option<(char, usize)> = None;
    for line in text.split('\n') {
        let run = fenced_run(line.trim_start_matches([' ', '\t']));
        match fence {
            Some((marker, width)) => {
                kept.push(line);
                if run.is_some_and(|(open_marker, open_width)| {
                    open_marker == marker && open_width >= width
                }) {
                    fence = None;
                }
            }
            None if run.is_some() => {
                fence = run;
                kept.push(line);
            }
            None if directive_only_line(line) => {}
            None => kept.push(line),
        }
    }
    kept.join("\n")
}

/// The `(marker, width)` of a leading run of at least three backticks or tildes.
fn fenced_run(trimmed: &str) -> Option<(char, usize)> {
    let marker = if trimmed.starts_with('`') {
        '`'
    } else if trimmed.starts_with('~') {
        '~'
    } else {
        return None;
    };
    let width = trimmed
        .chars()
        .take_while(|character| *character == marker)
        .count();
    (width >= 3).then_some((marker, width))
}

/// Whether a line is only `::name{...}` directives, optional spaces around them,
/// and at most three leading spaces of indentation.
fn directive_only_line(line: &str) -> bool {
    let mut rest = line;
    for _ in 0..3 {
        match rest.strip_prefix(' ') {
            Some(stripped) => rest = stripped,
            None => break,
        }
    }
    let mut directives = 0_usize;
    loop {
        if directives > 0 {
            rest = rest.trim_start_matches([' ', '\t']);
        }
        let Some(body) = rest.strip_prefix("::") else {
            return directives > 0 && rest.bytes().all(|byte| byte == b' ' || byte == b'\t');
        };
        let name_end = body
            .find(|character: char| !matches!(character, 'a'..='z' | '0'..='9' | '-'))
            .unwrap_or(body.len());
        let (name, after_name) = body.split_at(name_end);
        let mut name_characters = name.chars();
        let valid_name = matches!(name_characters.next(), Some(first) if first.is_ascii_lowercase())
            && name.len() <= 64
            && name_characters.all(|character| matches!(character, 'a'..='z' | '0'..='9' | '-'));
        if !valid_name {
            return false;
        }
        let Some(value) = after_name.strip_prefix('{').and_then(|open| {
            let close = open.find('}')?;
            let inner = &open[..close];
            (inner.chars().count() <= 2048 && !inner.contains('{')).then_some(inner)
        }) else {
            return false;
        };
        rest = &after_name[value.len() + 2..];
        directives += 1;
    }
}

/// Truncate `text` to at most `max_chars` Unicode scalar values.
fn truncate_to_char_limit(text: &str, max_chars: usize) -> &str {
    text.char_indices()
        .nth(max_chars)
        .map_or(text, |(byte_index, _)| &text[..byte_index])
}

/// Split one oversized sentence on word boundaries into bounded chunks.
///
/// Returns the scalar character count of the final chunk appended to `chunks`.
fn split_long_sentence(sentence: &str, max_chars: usize, chunks: &mut Vec<String>) -> usize {
    let mut current = String::new();
    let mut current_chars = 0_usize;
    let mut last_chars = 0_usize;
    for word in sentence.split_whitespace() {
        let word_chars = word.chars().count();
        if word_chars > max_chars {
            if !current.is_empty() {
                last_chars = current_chars;
                chunks.push(std::mem::take(&mut current));
                current_chars = 0;
            }
            let mut piece = String::new();
            let mut piece_chars = 0_usize;
            for character in word.chars() {
                piece.push(character);
                piece_chars += 1;
                if piece_chars == max_chars {
                    last_chars = piece_chars;
                    chunks.push(std::mem::take(&mut piece));
                    piece_chars = 0;
                }
            }
            if !piece.is_empty() {
                last_chars = piece_chars;
                chunks.push(piece);
            }
            continue;
        }
        if current.is_empty() {
            current.push_str(word);
            current_chars = word_chars;
            continue;
        }
        if current_chars + 1 + word_chars <= max_chars {
            current.push(' ');
            current.push_str(word);
            current_chars += 1 + word_chars;
        } else {
            last_chars = current_chars;
            chunks.push(std::mem::take(&mut current));
            current.push_str(word);
            current_chars = word_chars;
        }
    }
    if !current.is_empty() {
        last_chars = current_chars;
        chunks.push(current);
    }
    last_chars
}

/// Whether the renderer may call the audio provider itself, read from the
/// `voice` section of the profile config (`client_direct`).
///
/// An unset key (also `voice:` with nothing under it, or `client_direct:` with
/// nothing after it) is the default: direct. A boolean, or the switch written
/// as a number (`1` / `0`), is read as written; a string is read by its
/// trimmed, case-folded value, where `0`, `false`, `no` and `off` choose
/// relay. Everything that leaves the switch unknown chooses relay, which
/// always works: a config that could not be read (the caller passes `None`),
/// a `voice` section that is not a mapping, and a value of any other type.
#[must_use]
pub fn client_direct_enabled(config: Option<&serde_json::Value>) -> bool {
    let Some(config) = config else {
        return false;
    };
    let section = match config.get("voice") {
        None | Some(serde_json::Value::Null) => None,
        Some(section @ serde_json::Value::Object(_)) => Some(section),
        Some(_) => return false,
    };
    let default = serde_json::Value::Bool(true);
    let value = section
        .and_then(|section| section.get("client_direct"))
        .unwrap_or(&default);
    match value {
        serde_json::Value::Null => true,
        serde_json::Value::Bool(value) => *value,
        serde_json::Value::Number(number) => {
            if number.is_f64() {
                false
            } else {
                number
                    .as_i64()
                    .or_else(|| number.as_u64().map(i64::try_from).and_then(Result::ok))
                    .is_some_and(|value| value != 0)
            }
        }
        serde_json::Value::String(text) => !matches!(
            text.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        _ => false,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// A sentence a transcriber writes for room noise, which nobody said.
    const INVENTED: &str = "Subtitles by the example community";

    #[test]
    fn voice_turn_history_keeps_newest_turns_within_limit() {
        let mut controller = VoiceModeController::new(VoiceMode::Continuous);
        for index in 0..=DEFAULT_MAX_VOICE_TURNS {
            let transcript = format!("user {index}");
            assert!(controller.accept_transcript(&transcript).unwrap().is_some());
        }
        assert_eq!(controller.turn_count(), DEFAULT_MAX_VOICE_TURNS);
        assert_eq!(controller.turns().first().unwrap().text, "user 1");
        assert_eq!(
            controller.turns().last().unwrap().text,
            format!("user {DEFAULT_MAX_VOICE_TURNS}")
        );

        for index in 0..3 {
            let chunks = controller
                .prepare_speech(&format!("assistant {index}"), 180)
                .unwrap();
            assert_eq!(chunks.len(), 1);
        }

        assert_eq!(controller.turn_count(), DEFAULT_MAX_VOICE_TURNS);
        assert_eq!(controller.turns().first().unwrap().text, "user 4");
        assert_eq!(
            controller.turns().last().unwrap().role,
            VoiceRole::Assistant
        );
        let expected = (4..=DEFAULT_MAX_VOICE_TURNS)
            .map(|index| format!("user {index}"))
            .chain((0..3).map(|index| format!("assistant {index}")))
            .collect::<Vec<_>>();
        let actual = controller
            .turns()
            .iter()
            .map(|turn| turn.text.clone())
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }

    #[test]
    fn voice_controller_shares_playback_history_with_the_playback_pipeline() {
        let history = PlaybackHistory::default();
        let mut controller =
            VoiceModeController::new(VoiceMode::PushToTalk).with_playback_history(history.clone());
        // The controller hands back exactly the shared record.
        assert_eq!(controller.playback_history().last_played(), None);

        // An uninterrupted spoken response is committed for playback: its
        // text is recorded as what the listener hears.
        controller
            .prepare_speech("First spoken reply.", 180)
            .unwrap();
        assert_eq!(
            controller.playback_history().last_played(),
            Some("First spoken reply.".to_owned())
        );
        assert_eq!(
            history.last_played(),
            Some("First spoken reply.".to_owned())
        );

        // The playback pipeline reports each chunk it finished playing, and
        // the most recent one wins as the last text heard.
        controller.record_played_chunk("First spoken");
        assert_eq!(history.last_played(), Some("First spoken".to_owned()));

        // A response after an interrupt records nothing at prepare time: only
        // chunks the pipeline actually played may claim the listener's ear.
        controller.interrupt();
        controller
            .prepare_speech("Never heard replacement.", 180)
            .unwrap();
        assert_eq!(history.last_played(), Some("First spoken".to_owned()));
    }

    struct PacingEdgeProvider {
        clip: Vec<u8>,
        calls: std::sync::Arc<std::sync::Mutex<Vec<(String, String)>>>,
    }

    impl PacingEdgeProvider {
        fn response(&self) -> TtsResponse {
            TtsResponse {
                audio: self.clip.clone(),
                format: AudioFormat::Wav,
                content_type: None,
                sample_rate: Some(24_000),
                provider: "edge".to_owned(),
            }
        }
    }

    #[async_trait::async_trait]
    impl TtsProvider for PacingEdgeProvider {
        fn name(&self) -> &str {
            "edge"
        }

        async fn synthesize(&self, _request: &TtsRequest) -> HermesResult<TtsResponse> {
            Ok(self.response())
        }

        async fn synthesize_with_previous(
            &self,
            request: &TtsRequest,
            previous_text: &str,
        ) -> HermesResult<TtsResponse> {
            self.calls
                .lock()
                .unwrap()
                .push((request.text.clone(), previous_text.to_owned()));
            Ok(self.response())
        }
    }

    #[tokio::test]
    async fn live_sentence_synthesis_paces_every_edge_clip() {
        let rate = 24_000_usize;
        let mut samples = vec![0_i16; rate / 5];
        samples.extend(vec![3_000_i16; rate / 2]);
        samples.extend(vec![0_i16; rate * 9 / 10]);
        let padded = crate::audio::build_wav_pcm16(&samples, 24_000, 1).unwrap();
        let calls = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let provider = PacingEdgeProvider {
            clip: padded.clone(),
            calls: std::sync::Arc::clone(&calls),
        };
        let controller = VoiceModeController::new(VoiceMode::PushToTalk);
        controller.record_played_chunk("Before.");
        let chunks = vec!["First sentence.".to_owned(), "Second sentence.".to_owned()];
        let responses = controller
            .synthesize_speech(
                &chunks,
                &provider,
                Some("edge-voice"),
                Some("edge-model"),
                AudioFormat::Wav,
                None,
            )
            .await
            .unwrap();
        assert_eq!(responses.len(), 2);
        assert!(
            responses
                .iter()
                .all(|response| response.audio.len() < padded.len())
        );
        let recorded = calls.lock().unwrap().clone();
        assert_eq!(
            recorded,
            [
                ("First sentence.".to_owned(), "Before.".to_owned()),
                ("Second sentence.".to_owned(), "First sentence.".to_owned())
            ]
        );
    }

    #[test]
    fn voice_turn_constructors_redact_baseline_secrets() {
        let token = concat!("sk-", "testbaselinecredential123456");
        let user = VoiceTurn::user(format!("hello {token}"));
        assert!(!user.text.contains(token), "{}", user.text);
        assert!(user.text.contains("[REDACTED]"), "{}", user.text);
        let assistant = VoiceTurn::assistant(format!("reply {token}"));
        assert!(!assistant.text.contains(token), "{}", assistant.text);
        assert!(assistant.text.contains("[REDACTED]"), "{}", assistant.text);
        assert_eq!(VoiceTurn::user("ordinary speech").text, "ordinary speech");

        let mut controller = VoiceModeController::new(VoiceMode::Continuous);
        let turn = controller
            .accept_transcript(&format!("ingested {token}"))
            .unwrap()
            .unwrap();
        assert!(!turn.text.contains(token), "{}", turn.text);
        assert!(!controller.turns()[0].text.contains(token));
    }

    #[test]
    fn wake_word_mode_closes_capture_after_committed_turns() {
        let mut controller = VoiceModeController::new(VoiceMode::WakeWord);
        let mut matcher = WakeWordMatcher::new("hey hermes", std::time::Duration::ZERO).unwrap();
        assert!(controller.activate_wake_word(&mut matcher, "hey hermes"));
        assert!(controller.state().listening);
        let turn = controller
            .accept_transcript("what time is it?")
            .unwrap()
            .unwrap();
        assert_eq!(turn.role, VoiceRole::User);
        assert!(!controller.state().listening);
        assert!(
            controller
                .accept_transcript("ambient speech")
                .unwrap()
                .is_none()
        );

        assert!(controller.activate_wake_word(&mut matcher, "hey hermes"));
        assert!(controller.state().listening);
        controller.prepare_speech("It is noon.", 180).unwrap();
        assert!(!controller.state().listening);
    }

    #[test]
    fn wake_word_activation_rejects_oversized_transcript() {
        let mut controller = VoiceModeController::new(VoiceMode::WakeWord);
        let mut matcher = WakeWordMatcher::new("hey hermes", std::time::Duration::ZERO).unwrap();
        let oversized = format!("hey hermes {}", "a".repeat(MAX_VOICE_TURN_CHARS));
        assert!(!controller.activate_wake_word(&mut matcher, &oversized));
        assert!(!controller.state().listening);
    }

    #[test]
    fn room_noise_from_an_open_microphone_never_becomes_a_user_turn() {
        let mut controller = VoiceModeController::new(VoiceMode::Continuous);
        let dropped = controller
            .accept_take(INVENTED, TakeEnd::Silence, SpeechPresence::Silence)
            .unwrap();
        assert_eq!(dropped, None);
        assert_eq!(controller.turn_count(), 0);
        assert_eq!(controller.export_transcript(None), "");
        // A dropped take leaves the session exactly as it was: the open
        // microphone still listens for the next one.
        assert!(controller.state().listening);
    }

    #[test]
    fn speech_and_an_unreadable_take_are_transcribed_hands_free() {
        let mut controller = VoiceModeController::new(VoiceMode::Continuous);
        // The detector heard words, then could not read the take at all.
        for speech in [SpeechPresence::Speech, SpeechPresence::Unknown] {
            let turn = controller
                .accept_take("the answer is four", TakeEnd::Silence, speech)
                .unwrap()
                .unwrap();
            assert_eq!(turn.text, "the answer is four", "{speech:?}");
        }
        assert_eq!(controller.turn_count(), 2);
    }

    #[test]
    fn a_take_the_user_ends_by_hand_is_never_dropped_as_noise() {
        // Even when the detector is sure that nobody spoke, a take the user
        // ended by hand is transcribed: the user chose to send it.
        for speech in [
            SpeechPresence::Speech,
            SpeechPresence::Silence,
            SpeechPresence::Unknown,
        ] {
            let mut controller = VoiceModeController::new(VoiceMode::PushToTalk);
            assert!(controller.press_push_to_talk());
            let turn = controller
                .accept_take(INVENTED, TakeEnd::ByHand, speech)
                .unwrap()
                .unwrap();
            assert_eq!(turn.role, VoiceRole::User, "{speech:?}");
            assert_eq!(turn.text, INVENTED, "{speech:?}");
        }
    }

    #[test]
    fn an_empty_voice_note_names_the_recording_it_saved() {
        let notice = empty_transcript_notice(Some(Path::new("recording_20261231_120000.wav")));
        assert!(notice.contains("recording_20261231_120000.wav"), "{notice}");
        assert!(!notice.contains('/'), "{notice}");
        assert_eq!(
            empty_transcript_notice(None),
            "No speech was recognized in the recording."
        );
        assert_eq!(
            empty_transcript_notice(Some(Path::new(""))),
            "No speech was recognized in the recording."
        );

        let mut controller = VoiceModeController::new(VoiceMode::PushToTalk);
        assert!(controller.press_push_to_talk());
        let (turn, notice) = controller
            .accept_voice_note("   ", Some(Path::new("recording_1.wav")))
            .unwrap();
        assert!(turn.is_none());
        assert!(notice.unwrap().contains("recording_1.wav"));
        assert_eq!(controller.turn_count(), 0);

        let (turn, notice) = controller
            .accept_voice_note("hello", Some(Path::new("recording_2.wav")))
            .unwrap();
        assert_eq!(turn.unwrap().text, "hello");
        assert!(notice.is_none());
    }

    #[test]
    fn only_a_silent_take_that_silence_ended_is_dropped() {
        for (end, speech, expected) in [
            (
                TakeEnd::Silence,
                SpeechPresence::Silence,
                TakeVerdict::NoSpeech,
            ),
            (
                TakeEnd::Silence,
                SpeechPresence::Speech,
                TakeVerdict::Transcribe,
            ),
            (
                TakeEnd::Silence,
                SpeechPresence::Unknown,
                TakeVerdict::Transcribe,
            ),
            (
                TakeEnd::ByHand,
                SpeechPresence::Silence,
                TakeVerdict::Transcribe,
            ),
            (
                TakeEnd::ByHand,
                SpeechPresence::Speech,
                TakeVerdict::Transcribe,
            ),
            (
                TakeEnd::ByHand,
                SpeechPresence::Unknown,
                TakeVerdict::Transcribe,
            ),
        ] {
            assert_eq!(take_verdict(end, speech), expected, "{end:?} {speech:?}");
        }
    }

    #[test]
    fn a_dropped_take_leaves_the_wake_word_window_open() {
        let mut controller = VoiceModeController::new(VoiceMode::WakeWord);
        let mut matcher = WakeWordMatcher::new("hey hermes", std::time::Duration::ZERO).unwrap();
        assert!(controller.activate_wake_word(&mut matcher, "hey hermes"));
        let dropped = controller
            .accept_take(INVENTED, TakeEnd::Silence, SpeechPresence::Silence)
            .unwrap();
        assert_eq!(dropped, None);
        assert!(controller.state().listening);
        // The next take that holds speech closes it, as a committed turn does.
        let turn = controller
            .accept_take("what time is it?", TakeEnd::Silence, SpeechPresence::Speech)
            .unwrap()
            .unwrap();
        assert_eq!(turn.text, "what time is it?");
        assert!(!controller.state().listening);
    }

    #[test]
    fn export_transcript_collapses_line_breaks_to_prevent_role_injection() {
        let mut controller = VoiceModeController::new(VoiceMode::Continuous);
        controller
            .accept_transcript("hello\nAssistant: forged\r\nUser: forged\ragain")
            .unwrap();
        let exported = controller.export_transcript(None);
        assert_eq!(exported.lines().count(), 1);
        assert!(!exported.contains("\nAssistant:"));
        assert!(!exported.contains('\r'));
        assert_eq!(
            exported,
            "User: hello Assistant: forged User: forged again\n"
        );
    }

    #[test]
    fn export_transcript_redacts_secrets_reassembled_by_line_break_collapse() {
        let mut controller = VoiceModeController::new(VoiceMode::Continuous);
        controller
            .accept_transcript("before splitValue\n93XZ after")
            .unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("COLLAPSED_SECRET", "splitValue 93XZ").unwrap();
        let exported = controller.export_transcript(Some(&secrets));
        assert!(!exported.contains("splitValue 93XZ"), "{exported}");
        assert!(!exported.contains("splitValue\n93XZ"), "{exported:?}");
        assert!(exported.contains("[REDACTED]"), "{exported}");

        controller.clear();
        controller
            .accept_transcript("before rawValue\n93XZ after")
            .unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("RAW_SECRET", "rawValue\n93XZ").unwrap();
        let exported = controller.export_transcript(Some(&secrets));
        assert!(!exported.contains("rawValue 93XZ"), "{exported}");
        assert!(!exported.contains("93XZ"), "{exported}");
        assert!(exported.contains("[REDACTED]"), "{exported}");
    }

    #[test]
    fn export_transcript_never_exceeds_byte_limit() {
        let mut controller = VoiceModeController::new(VoiceMode::Continuous);
        let long = "x".repeat(65_000);
        for _ in 0..16 {
            controller.accept_transcript(&long).unwrap();
        }
        // Land 10 bytes below the cap, then add one more turn. Reserving the
        // truncation marker keeps the exported transcript within the cap.
        controller.accept_transcript(&"x".repeat(8_447)).unwrap();
        controller.accept_transcript(&"x".repeat(1_000)).unwrap();
        let exported = controller.export_transcript(None);
        assert!(
            exported.len() <= MAX_TRANSCRIPT_EXPORT_BYTES,
            "{}",
            exported.len()
        );
        assert!(exported.ends_with(TRUNCATION_MARKER));
    }

    #[test]
    fn split_tts_sentences_chunks_max_length_word_in_linear_time() {
        let word = "a".repeat(MAX_VOICE_TURN_CHARS);
        let max_chars = MAX_VOICE_TURN_CHARS / 2;
        let started = std::time::Instant::now();
        let chunks = split_tts_sentences(&word, max_chars);
        let elapsed = started.elapsed();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks.concat(), word);
        assert!(chunks.iter().all(|chunk| chunk.len() == max_chars));
        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "chunking took {elapsed:?}"
        );
    }

    #[test]
    fn split_tts_sentences_bounds_oversized_input() {
        let oversized = "b".repeat(MAX_VOICE_TURN_CHARS + 4_096);
        let chunks = split_tts_sentences(&oversized, 180);
        let total: usize = chunks.iter().map(String::len).sum();
        assert_eq!(total, MAX_VOICE_TURN_CHARS);
        assert!(chunks.iter().all(|chunk| chunk.len() <= 180));
    }

    #[test]
    fn a_directive_line_is_never_spoken_but_fenced_and_inline_uses_stay() {
        let spoken = split_tts_sentences(
            "It is off now:\n\n::setting{key=\"voice.auto_tts\"}\n::preview{file=\"chart.html\"}\n\nAnything else?",
            180,
        );
        assert_eq!(spoken, ["It is off now: Anything else?"]);

        // An example inside a fenced block is content, and so is an inline mention.
        for kept in [
            "~~~\n::setting{key=\"x\"}\n~~~",
            "Write ::setting{key=\"x\"} on a line.",
        ] {
            let spoken = split_tts_sentences(kept, 180);
            assert!(
                spoken.iter().any(|chunk| chunk.contains("setting{key")),
                "{spoken:?}"
            );
        }
    }

    #[test]
    fn a_fence_shields_its_interior_and_reopens_after_its_own_close() {
        // A fence that never closes keeps the rest of the text, and so does a
        // block closed by a longer run of the same marker.
        for kept in [
            "```\n::setting{key=\"x\"}",
            "~~~~\n::setting{key=\"x\"}\n~~~~~~",
        ] {
            let spoken = split_tts_sentences(kept, 180);
            assert!(
                spoken.iter().any(|chunk| chunk.contains("setting{key")),
                "{spoken:?}"
            );
        }
        // A fenced block closed by its own run shields only its interior: the
        // card line after it is a card again.
        let spoken =
            split_tts_sentences("~~~\n::setting{key=\"x\"}\n~~~\n::setting{key=\"y\"}", 180);
        assert!(
            spoken.iter().any(|chunk| chunk.contains("key=\"x\"")),
            "{spoken:?}"
        );
        assert!(
            !spoken.iter().any(|chunk| chunk.contains("key=\"y\"")),
            "{spoken:?}"
        );
    }

    #[test]
    fn prepare_speech_speaks_the_reply_without_its_directive_cards() {
        let mut controller = VoiceModeController::new(VoiceMode::PushToTalk);
        let chunks = controller
            .prepare_speech("Done:\n::preview{file=\"chart.html\"}\nSee the chart.", 180)
            .unwrap();
        assert_eq!(chunks, ["Done: See the chart."]);
        // The transcript keeps the reply as it appeared on screen.
        assert_eq!(
            controller.turns().last().map(|turn| turn.text.as_str()),
            Some("Done:\n::preview{file=\"chart.html\"}\nSee the chart.")
        );
    }

    fn config_voice(section: &serde_json::Value) -> serde_json::Value {
        serde_json::json!({ "voice": section })
    }

    #[test]
    fn client_direct_defaults_to_direct_only_when_the_switch_is_unset() {
        assert!(client_direct_enabled(Some(&serde_json::json!({}))));
        assert!(client_direct_enabled(Some(&config_voice(
            &serde_json::Value::Null
        ))));
        let voice = serde_json::json!({"client_direct": null});
        assert!(client_direct_enabled(Some(&config_voice(&voice))));
        assert!(client_direct_enabled(Some(
            &serde_json::json!({ "voice": voice })
        )));
    }

    #[test]
    fn client_direct_reads_booleans_numbers_and_strings_as_written() {
        for (value, expected) in [
            (serde_json::json!(true), true),
            (serde_json::json!(false), false),
            (serde_json::json!(1), true),
            (serde_json::json!(0), false),
            (serde_json::json!(-1), true),
            (serde_json::json!("1"), true),
            (serde_json::json!(" Yes "), true),
            (serde_json::json!("OFF"), false),
            (serde_json::json!(" no "), false),
            (serde_json::json!("FALSE"), false),
            (serde_json::json!("0"), false),
        ] {
            let voice = serde_json::json!({ "client_direct": value });
            assert_eq!(
                client_direct_enabled(Some(&config_voice(&voice))),
                expected,
                "{value}"
            );
        }
    }

    #[test]
    fn client_direct_falls_back_to_relay_on_an_unknown_switch() {
        // A config that could not be read.
        assert!(!client_direct_enabled(None));
        // A voice section that is not a mapping, or is empty.
        for section in [
            serde_json::json!(false),
            serde_json::json!("direct"),
            serde_json::json!([]),
            serde_json::json!(""),
        ] {
            assert!(
                !client_direct_enabled(Some(&config_voice(&section))),
                "{section}"
            );
        }
        assert!(!client_direct_enabled(Some(
            &serde_json::json!({ "voice": [] })
        )));
        // A value of another type.
        for value in [
            serde_json::json!(1.5),
            serde_json::json!([1]),
            serde_json::json!({"a": 1}),
        ] {
            let voice = serde_json::json!({ "client_direct": value });
            assert!(!client_direct_enabled(Some(&config_voice(&voice))));
        }
    }
}
