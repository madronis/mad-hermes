//! Wake-word engine configuration, built-in model arming, and custom model validation.
//!
//! openWakeWord ships named models (`hey_jarvis`, `alexa`, and others) that are armed
//! through their built-in identity, never through the filesystem. Only values shaped
//! like a path, or names the package does not ship, are opened as files. A custom file
//! must be a readable regular file with a structurally valid TFLite header before it is
//! handed to the native runtime, and every failure names the exact wake setting that
//! must change.

use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use hermes_core::HermesError;

/// Default bundled wake phrase.
pub const DEFAULT_WAKE_WORD_MODEL: &str = "hey_hermes";

/// Built-in openWakeWord model names accepted by the engine configuration.
///
/// These names are resolved through the package's built-in model table and must never
/// be treated as filesystem paths.
pub const BUILTIN_OPENWAKEWORD_MODELS: &[&str] = &[
    "alexa",
    "hey_jarvis",
    "hey_mycroft",
    "hey_rhasspy",
    "okay_nabu",
    "timer",
    "weather",
];

/// Aliases that resolve to the model bundled with this crate.
///
/// The empty value is upstream's "use the default" spelling; it resolves to
/// [`DEFAULT_WAKE_WORD_MODEL`] rather than being reported as a broken setting.
pub const BUNDLED_MODEL_ALIASES: &[&str] = &["", "hermes", "hey hermes", "hey_hermes"];

/// Largest custom wake model accepted from disk (64 MiB).
pub const MAX_WAKE_MODEL_BYTES: u64 = 64 * 1024 * 1024;

/// Smallest structural TFLite model accepted from disk.
pub const MIN_WAKE_MODEL_BYTES: u64 = 8;

/// FlatBuffer file identifier at bytes 4 through 8 of a TFLite model.
const TFLITE_FILE_IDENTIFIER: &[u8; 4] = b"TFL3";

/// Settings that can make wake-word initialization fail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WakeWordSetting {
    /// Engine selector (`wake_word.provider`).
    Provider,
    /// Model name or path (`wake_word.openwakeword.model`).
    Model,
    /// Detection threshold (`wake_word.openwakeword.sensitivity`).
    Sensitivity,
    /// Confirmation frame count (`wake_word.openwakeword.confirmation_frames`).
    ConfirmationFrames,
}

impl WakeWordSetting {
    /// Dotted configuration key a reader can change.
    #[must_use]
    pub const fn config_key(self) -> &'static str {
        match self {
            Self::Provider => "wake_word.provider",
            Self::Model => "wake_word.openwakeword.model",
            Self::Sensitivity => "wake_word.openwakeword.sensitivity",
            Self::ConfirmationFrames => "wake_word.openwakeword.confirmation_frames",
        }
    }

    /// Stable short name of the broken setting.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Provider => "provider",
            Self::Model => "model",
            Self::Sensitivity => "sensitivity",
            Self::ConfirmationFrames => "confirmation_frames",
        }
    }
}

impl fmt::Display for WakeWordSetting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One broken wake-word setting and the reason it could not be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WakeWordConfigError {
    setting: WakeWordSetting,
    detail: String,
}

impl WakeWordConfigError {
    fn new(setting: WakeWordSetting, detail: impl Into<String>) -> Self {
        Self {
            setting,
            detail: detail.into(),
        }
    }

    /// Setting that must be corrected.
    #[must_use]
    pub const fn setting(&self) -> WakeWordSetting {
        self.setting
    }

    /// Dotted configuration key that must be corrected.
    #[must_use]
    pub const fn config_key(&self) -> &'static str {
        self.setting.config_key()
    }

    /// Human-readable reason the value could not be used.
    #[must_use]
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl fmt::Display for WakeWordConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "wake word setting '{}' is invalid: {}",
            self.setting.config_key(),
            self.detail
        )
    }
}

impl std::error::Error for WakeWordConfigError {}

impl From<WakeWordConfigError> for HermesError {
    fn from(error: WakeWordConfigError) -> Self {
        Self::Validation(error.to_string())
    }
}

/// How a configured model value will be armed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WakeWordModelPlan {
    /// The model bundled with the crate, selected through one of its aliases.
    Bundled {
        /// Alias the caller supplied, or the default when none was supplied.
        alias: String,
    },
    /// A named model shipped by the openWakeWord package and armed as a built-in.
    Builtin {
        /// Canonical lowercase built-in name.
        name: String,
    },
    /// A custom model file that passed regular-file and TFLite structure checks.
    Custom {
        /// Absolute or caller-relative path of the validated file.
        path: PathBuf,
    },
}

/// Validated openWakeWord settings ready for engine construction.
#[derive(Debug, Clone, PartialEq)]
pub struct WakeWordInitialization {
    model: WakeWordModelPlan,
    sensitivity: f64,
    confirmation_frames: u32,
}

impl WakeWordInitialization {
    /// Model plan selected from the configured value.
    #[must_use]
    pub const fn model(&self) -> &WakeWordModelPlan {
        &self.model
    }

    /// Raw score threshold a completed audio window must clear.
    #[must_use]
    pub const fn sensitivity(&self) -> f64 {
        self.sensitivity
    }

    /// Number of consecutive scored windows required before a detection fires.
    #[must_use]
    pub const fn confirmation_frames(&self) -> u32 {
        self.confirmation_frames
    }
}

/// Raw wake-word settings as read from configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct WakeWordSettings {
    /// Engine selector: `auto`, `openwakeword`, `oww`, or `local`.
    pub provider: String,
    /// Built-in name, bundled alias, or custom TFLite path.
    pub model: Option<String>,
    /// Raw score threshold in the inclusive range `0.0..=1.0`.
    pub sensitivity: f64,
    /// Consecutive confirmation frames in the inclusive range `1..=16`.
    pub confirmation_frames: u32,
}

impl Default for WakeWordSettings {
    fn default() -> Self {
        Self {
            provider: "openwakeword".to_owned(),
            model: None,
            sensitivity: 0.6,
            confirmation_frames: 2,
        }
    }
}

/// Validate every wake-word setting and resolve the configured model.
///
/// The provider is checked first, then the model, sensitivity, and confirmation
/// frames, so the returned error always names the first setting that must change.
pub fn initialize_wake_word(
    settings: &WakeWordSettings,
) -> Result<WakeWordInitialization, WakeWordConfigError> {
    initialize_wake_word_with(settings, |_| Ok(()))
}

/// Validate wake-word settings and prove a custom model can run.
///
/// `can_run` is called once for a custom model after its file checks pass, and may
/// report a native runtime failure such as an unallocatable TFLite interpreter. A
/// failure is reported against the model setting; built-in and bundled models do not
/// invoke the probe.
pub fn initialize_wake_word_with<F>(
    settings: &WakeWordSettings,
    can_run: F,
) -> Result<WakeWordInitialization, WakeWordConfigError>
where
    F: FnOnce(&Path) -> Result<(), String>,
{
    let provider = settings.provider.trim().to_ascii_lowercase();
    if !matches!(
        provider.as_str(),
        "" | "auto" | "openwakeword" | "oww" | "local"
    ) {
        return Err(WakeWordConfigError::new(
            WakeWordSetting::Provider,
            format!(
                "unsupported wake word provider '{provider}'; expected 'auto', 'openwakeword', 'oww', or 'local'"
            ),
        ));
    }
    let model = resolve_wake_word_model_with(settings.model.as_deref(), can_run)?;
    if !settings.sensitivity.is_finite() || !(0.0..=1.0).contains(&settings.sensitivity) {
        return Err(WakeWordConfigError::new(
            WakeWordSetting::Sensitivity,
            format!(
                "must be a finite score threshold between 0 and 1 (got {})",
                settings.sensitivity
            ),
        ));
    }
    if !(1..=16).contains(&settings.confirmation_frames) {
        return Err(WakeWordConfigError::new(
            WakeWordSetting::ConfirmationFrames,
            format!(
                "must be between 1 and 16 consecutive frames (got {})",
                settings.confirmation_frames
            ),
        ));
    }
    Ok(WakeWordInitialization {
        model,
        sensitivity: settings.sensitivity,
        confirmation_frames: settings.confirmation_frames,
    })
}

/// Resolve a configured model value without touching the filesystem for built-ins.
///
/// A missing or empty value selects the bundled model. A bundled alias, including
/// the space-separated `hey hermes` spelling, selects the bundled model. A name the
/// package ships is armed through its built-in identity, even when the process
/// working directory contains a file with the same name. Every other value is
/// treated as a custom path and must name a readable regular TFLite file.
pub fn resolve_wake_word_model(
    raw: Option<&str>,
) -> Result<WakeWordModelPlan, WakeWordConfigError> {
    resolve_wake_word_model_with(raw, |_| Ok(()))
}

/// Resolve a configured model value and prove a custom model can run.
///
/// Built-in and bundled names never touch the filesystem or invoke `can_run`.
pub fn resolve_wake_word_model_with<F>(
    raw: Option<&str>,
    can_run: F,
) -> Result<WakeWordModelPlan, WakeWordConfigError>
where
    F: FnOnce(&Path) -> Result<(), String>,
{
    let Some(raw) = raw else {
        return Ok(WakeWordModelPlan::Bundled {
            alias: DEFAULT_WAKE_WORD_MODEL.to_owned(),
        });
    };
    let model_ref = raw.trim();
    if model_ref.is_empty() {
        return Ok(WakeWordModelPlan::Bundled {
            alias: DEFAULT_WAKE_WORD_MODEL.to_owned(),
        });
    }
    let lowered = model_ref.to_ascii_lowercase();
    if BUNDLED_MODEL_ALIASES.contains(&lowered.as_str()) {
        return Ok(WakeWordModelPlan::Bundled { alias: lowered });
    }
    if !looks_like_path(model_ref) && BUILTIN_OPENWAKEWORD_MODELS.contains(&lowered.as_str()) {
        return Ok(WakeWordModelPlan::Builtin { name: lowered });
    }
    let path = expand_home_path(model_ref);
    validate_custom_model(&path)?;
    can_run(&path).map_err(|detail| {
        WakeWordConfigError::new(
            WakeWordSetting::Model,
            format!("'{}' cannot be run: {detail}", path.display()),
        )
    })?;
    Ok(WakeWordModelPlan::Custom { path })
}

/// Whether a configured value is shaped like a path rather than a bare model name.
fn looks_like_path(value: &str) -> bool {
    let lowered = value.to_ascii_lowercase();
    value.contains('/')
        || value.contains('\\')
        || value.starts_with('.')
        || value.starts_with('~')
        || std::path::Path::new(&lowered)
            .extension()
            .is_some_and(|ext| {
                ext.eq_ignore_ascii_case("tflite")
                    || ext.eq_ignore_ascii_case("onnx")
                    || ext.eq_ignore_ascii_case("ppn")
            })
}

/// Expand a leading `~` through `HOME`, leaving every other path untouched.
fn expand_home_path(value: &str) -> PathBuf {
    let Some(rest) = value.strip_prefix('~') else {
        return PathBuf::from(value);
    };
    if !(rest.is_empty() || rest.starts_with('/') || rest.starts_with('\\')) {
        return PathBuf::from(value);
    }
    let Some(home) = std::env::var_os("HOME") else {
        return PathBuf::from(value);
    };
    let suffix = rest.trim_start_matches(['/', '\\']);
    if suffix.is_empty() {
        PathBuf::from(home)
    } else {
        PathBuf::from(home).join(suffix)
    }
}

/// Open a custom wake model without following a final-component symlink.
///
/// The path's own directory entry is inspected before the open and again when the
/// open fails: a symlink is named as such and every other non-regular entry (a
/// directory, a FIFO, a device) is reported as `not a regular file`. The
/// inspection before the open is what lets a directory on Windows report its kind,
/// because `File::open` refuses a directory outright. On Unix the descriptor is
/// still opened atomically with `O_NOFOLLOW | O_NONBLOCK`: a symlink swapped in
/// after that inspection fails at open instead of being followed, and a FIFO
/// opens without blocking so the regular-file check on the opened descriptor can
/// reject it.
fn open_custom_model(path: &Path) -> Result<File, WakeWordConfigError> {
    reject_non_regular_entry(path)?;
    #[cfg(unix)]
    let opened = {
        use std::os::unix::fs::OpenOptionsExt;

        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(unix_nofollow_nonblock_flags())
            .open(path)
    };
    #[cfg(not(unix))]
    let opened = std::fs::File::open(path);
    opened.map_err(|error| {
        if let Err(rejection) = reject_non_regular_entry(path) {
            return rejection;
        }
        if error.kind() == std::io::ErrorKind::NotFound {
            return WakeWordConfigError::new(
                WakeWordSetting::Model,
                format!(
                    "'{}' was not found; use {DEFAULT_WAKE_WORD_MODEL}, a built-in name, or a path to a .tflite model",
                    path.display()
                ),
            );
        }
        WakeWordConfigError::new(
            WakeWordSetting::Model,
            format!("'{}' cannot be read: {error}", path.display()),
        )
    })
}

fn model_symlink_error(path: &Path) -> WakeWordConfigError {
    WakeWordConfigError::new(
        WakeWordSetting::Model,
        format!(
            "'{}' is a symlink; point the setting at the model file itself",
            path.display()
        ),
    )
}

fn model_not_regular_file_error(path: &Path) -> WakeWordConfigError {
    WakeWordConfigError::new(
        WakeWordSetting::Model,
        format!("'{}' is not a regular file", path.display()),
    )
}

/// Reject a path whose own directory entry is a symlink or not a regular file.
///
/// Returns `Ok` when the entry is a regular file or cannot be inspected at all,
/// which leaves such a path to the open call and its own error.
fn reject_non_regular_entry(path: &Path) -> Result<(), WakeWordConfigError> {
    let Ok(metadata) = std::fs::symlink_metadata(path) else {
        return Ok(());
    };
    if metadata.file_type().is_symlink() {
        return Err(model_symlink_error(path));
    }
    if !metadata.is_file() {
        return Err(model_not_regular_file_error(path));
    }
    Ok(())
}

#[cfg(unix)]
const fn unix_nofollow_nonblock_flags() -> i32 {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
    ))]
    const FLAGS: i32 = 0x0100 | 0x0004; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "m68k",
        )
    ))]
    const FLAGS: i32 = 0x8000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "riscv32",
            target_arch = "riscv64",
            target_arch = "s390x",
            target_arch = "loongarch64",
        )
    ))]
    const FLAGS: i32 = 0x0002_0000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
    const FLAGS: i32 = 0x0002_0000 | 0x0080; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "sparc", target_arch = "sparc64")
    ))]
    const FLAGS: i32 = 0x0002_0000 | 0x4000; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        target_os = "android",
        any(target_arch = "x86", target_arch = "x86_64")
    ))]
    const FLAGS: i32 = 0x0002_0000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(target_os = "android", target_arch = "riscv64"))]
    const FLAGS: i32 = 0x0002_0000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
        all(
            target_os = "linux",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "riscv32",
                target_arch = "riscv64",
                target_arch = "s390x",
                target_arch = "loongarch64",
                target_arch = "mips",
                target_arch = "mips64",
                target_arch = "sparc",
                target_arch = "sparc64",
            )
        ),
        all(
            target_os = "android",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "riscv64",
            )
        ),
    )))]
    compile_error!("unsupported Unix target for O_NOFOLLOW | O_NONBLOCK");

    FLAGS
}

/// Validate one custom wake model file.
fn validate_custom_model(path: &Path) -> Result<(), WakeWordConfigError> {
    let mut file = open_custom_model(path)?;
    let opened = file.metadata().map_err(|error| {
        WakeWordConfigError::new(
            WakeWordSetting::Model,
            format!("'{}' cannot be read: {error}", path.display()),
        )
    })?;
    if opened.file_type().is_symlink() {
        return Err(model_symlink_error(path));
    }
    if !opened.is_file() {
        return Err(model_not_regular_file_error(path));
    }
    if opened.len() < MIN_WAKE_MODEL_BYTES {
        return Err(WakeWordConfigError::new(
            WakeWordSetting::Model,
            format!(
                "'{}' is too small to be a TFLite model ({} bytes)",
                path.display(),
                opened.len()
            ),
        ));
    }
    if opened.len() > MAX_WAKE_MODEL_BYTES {
        return Err(WakeWordConfigError::new(
            WakeWordSetting::Model,
            format!(
                "'{}' is larger than the {MAX_WAKE_MODEL_BYTES}-byte wake model limit",
                path.display()
            ),
        ));
    }
    let mut header = [0_u8; 8];
    file.read_exact(&mut header).map_err(|error| {
        WakeWordConfigError::new(
            WakeWordSetting::Model,
            format!("'{}' cannot be read: {error}", path.display()),
        )
    })?;
    let root_offset = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
    if header.get(4..8) != Some(&TFLITE_FILE_IDENTIFIER[..]) {
        return Err(WakeWordConfigError::new(
            WakeWordSetting::Model,
            format!(
                "'{}' is not a TFLite model (missing the TFL3 file identifier)",
                path.display()
            ),
        ));
    }
    let root_end = u64::from(root_offset).saturating_add(4);
    if u64::from(root_offset) < MIN_WAKE_MODEL_BYTES || root_end > opened.len() {
        return Err(WakeWordConfigError::new(
            WakeWordSetting::Model,
            format!(
                "'{}' is not a working TFLite model (root offset {root_offset} lies outside the file)",
                path.display()
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    #[cfg(unix)]
    use std::fs::File;
    use std::path::Path;

    use tempfile::tempdir;

    use super::{
        BUILTIN_OPENWAKEWORD_MODELS, BUNDLED_MODEL_ALIASES, DEFAULT_WAKE_WORD_MODEL,
        WakeWordModelPlan, WakeWordSetting, WakeWordSettings, initialize_wake_word,
        initialize_wake_word_with, resolve_wake_word_model, resolve_wake_word_model_with,
    };

    fn valid_tflite_bytes() -> Vec<u8> {
        let mut bytes = vec![0_u8; 64];
        bytes[..4].copy_from_slice(&8_u32.to_le_bytes());
        bytes[4..8].copy_from_slice(b"TFL3");
        bytes
    }

    fn text(path: &Path) -> String {
        path.to_string_lossy().into_owned()
    }

    fn model_error(raw: Option<&str>) -> super::WakeWordConfigError {
        resolve_wake_word_model(raw).unwrap_err()
    }

    fn assert_model_error(raw: Option<&str>, expected: &str) {
        let error = model_error(raw);
        assert_eq!(error.setting(), WakeWordSetting::Model);
        assert_eq!(error.config_key(), "wake_word.openwakeword.model");
        assert!(
            error.detail().contains(expected),
            "unexpected detail: {}",
            error.detail()
        );
    }

    #[test]
    fn built_in_names_are_armed_without_a_filesystem_probe() {
        for name in BUILTIN_OPENWAKEWORD_MODELS {
            let plan = resolve_wake_word_model(Some(*name)).unwrap();
            assert_eq!(
                plan,
                WakeWordModelPlan::Builtin {
                    name: (*name).to_owned()
                }
            );
        }
        let mixed_case = resolve_wake_word_model(Some("Hey_Jarvis")).unwrap();
        assert_eq!(
            mixed_case,
            WakeWordModelPlan::Builtin {
                name: "hey_jarvis".to_owned()
            }
        );
    }

    #[test]
    fn bundled_aliases_and_the_default_select_the_bundled_model() {
        for alias in [
            "hermes",
            "hey_hermes",
            "HEY_HERMES",
            "hey hermes",
            "HEY HERMES",
        ] {
            assert_eq!(
                resolve_wake_word_model(Some(alias)).unwrap(),
                WakeWordModelPlan::Bundled {
                    alias: alias.to_ascii_lowercase()
                }
            );
        }
        for alias in ["", "hermes", "hey hermes", "hey_hermes"] {
            assert!(BUNDLED_MODEL_ALIASES.contains(&alias), "{alias}");
        }
        for raw in [None, Some(""), Some("   ")] {
            assert_eq!(
                resolve_wake_word_model(raw).unwrap(),
                WakeWordModelPlan::Bundled {
                    alias: DEFAULT_WAKE_WORD_MODEL.to_owned()
                }
            );
        }
    }

    #[test]
    fn unknown_bare_names_are_reported_as_a_broken_model_setting() {
        assert_model_error(Some("hey_jarviss"), "was not found");
    }

    #[test]
    fn missing_custom_paths_name_the_model_setting() {
        let directory = tempdir().unwrap();
        let missing = directory.path().join("missing.tflite");
        assert_model_error(Some(text(&missing).as_str()), "was not found");
    }

    #[test]
    fn empty_model_values_select_the_bundled_model() {
        for raw in ["", "   "] {
            assert_eq!(
                resolve_wake_word_model(Some(raw)).unwrap(),
                WakeWordModelPlan::Bundled {
                    alias: DEFAULT_WAKE_WORD_MODEL.to_owned()
                }
            );
        }
    }

    #[test]
    fn provider_aliases_select_the_openwakeword_engine() {
        for provider in ["", "auto", "openwakeword", "oww", "local", "OWW"] {
            let settings = WakeWordSettings {
                provider: provider.to_owned(),
                ..WakeWordSettings::default()
            };
            let initialized = initialize_wake_word(&settings).unwrap();
            assert_eq!(
                initialized.model(),
                &WakeWordModelPlan::Bundled {
                    alias: DEFAULT_WAKE_WORD_MODEL.to_owned()
                }
            );
        }
    }

    #[test]
    fn directory_and_malformed_files_are_rejected_before_native_loading() {
        let directory = tempdir().unwrap();
        assert_model_error(Some(text(directory.path()).as_str()), "not a regular file");

        let empty = directory.path().join("empty.tflite");
        std::fs::write(&empty, b"").unwrap();
        assert_model_error(Some(text(&empty).as_str()), "too small");

        let wrong_type = directory.path().join("wrong.tflite");
        std::fs::write(&wrong_type, vec![0_u8; 64]).unwrap();
        assert_model_error(Some(text(&wrong_type).as_str()), "not a TFLite model");

        let bad_offset = directory.path().join("offset.tflite");
        let mut bytes = valid_tflite_bytes();
        bytes[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        std::fs::write(&bad_offset, bytes).unwrap();
        assert_model_error(Some(text(&bad_offset).as_str()), "root offset");
    }

    #[test]
    fn valid_custom_models_are_accepted() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("custom.tflite");
        std::fs::write(&path, valid_tflite_bytes()).unwrap();
        let plan = resolve_wake_word_model(Some(text(&path).as_str())).unwrap();
        assert_eq!(plan, WakeWordModelPlan::Custom { path });
    }

    #[test]
    fn models_that_open_but_cannot_run_name_the_model_setting() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("unrunnable.tflite");
        std::fs::write(&path, valid_tflite_bytes()).unwrap();
        let settings = WakeWordSettings {
            model: Some(text(&path)),
            ..WakeWordSettings::default()
        };
        let error = initialize_wake_word_with(&settings, |_| {
            Err::<(), String>("interpreter tensor allocation failed".to_owned())
        })
        .unwrap_err();
        assert_eq!(error.setting(), WakeWordSetting::Model);
        assert!(error.detail().contains("cannot be run"));
        assert!(error.to_string().contains("wake_word.openwakeword.model"));

        let mut probes = 0;
        let plan = resolve_wake_word_model_with(Some("hey_jarvis"), |_| {
            probes += 1;
            Ok::<(), String>(())
        })
        .unwrap();
        assert_eq!(
            plan,
            WakeWordModelPlan::Builtin {
                name: "hey_jarvis".to_owned()
            }
        );
        assert_eq!(probes, 0);
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_model_files_are_rejected() {
        let directory = tempdir().unwrap();
        let target = directory.path().join("target.tflite");
        std::fs::write(&target, valid_tflite_bytes()).unwrap();
        let link = directory.path().join("link.tflite");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert_model_error(Some(text(&link).as_str()), "is a symlink");
    }

    #[cfg(unix)]
    #[test]
    fn unreadable_model_files_name_the_model_setting() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let path = directory.path().join("private.tflite");
        std::fs::write(&path, valid_tflite_bytes()).unwrap();
        let mut permissions = std::fs::metadata(&path).unwrap().permissions();
        permissions.set_mode(0o000);
        std::fs::set_permissions(&path, permissions).unwrap();
        let became_unreadable = File::open(&path).is_err();
        let result = resolve_wake_word_model(Some(text(&path).as_str()));
        let mut permissions = std::fs::metadata(&path).unwrap().permissions();
        permissions.set_mode(0o600);
        std::fs::set_permissions(&path, permissions).unwrap();
        if !became_unreadable {
            return;
        }
        let error = result.unwrap_err();
        assert_eq!(error.setting(), WakeWordSetting::Model);
        assert!(error.detail().contains("cannot be read"));
    }

    #[test]
    fn initialization_reports_the_first_broken_setting() {
        let bad_provider = WakeWordSettings {
            provider: "unsupported".to_owned(),
            ..WakeWordSettings::default()
        };
        let error = initialize_wake_word(&bad_provider).unwrap_err();
        assert_eq!(error.setting(), WakeWordSetting::Provider);
        assert!(error.to_string().contains("wake_word.provider"));

        let bad_sensitivity = WakeWordSettings {
            sensitivity: 1.5,
            ..WakeWordSettings::default()
        };
        let error = initialize_wake_word(&bad_sensitivity).unwrap_err();
        assert_eq!(error.setting(), WakeWordSetting::Sensitivity);
        assert!(
            error
                .to_string()
                .contains("wake_word.openwakeword.sensitivity")
        );

        let bad_frames = WakeWordSettings {
            confirmation_frames: 0,
            ..WakeWordSettings::default()
        };
        let error = initialize_wake_word(&bad_frames).unwrap_err();
        assert_eq!(error.setting(), WakeWordSetting::ConfirmationFrames);
        assert!(
            error
                .to_string()
                .contains("wake_word.openwakeword.confirmation_frames")
        );

        let bad_model = WakeWordSettings {
            model: Some("/does/not/exist.tflite".to_owned()),
            ..WakeWordSettings::default()
        };
        let error = initialize_wake_word(&bad_model).unwrap_err();
        assert_eq!(error.setting(), WakeWordSetting::Model);
    }

    #[test]
    fn initialization_returns_validated_values() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("custom.tflite");
        std::fs::write(&path, valid_tflite_bytes()).unwrap();
        let settings = WakeWordSettings {
            model: Some(path.to_string_lossy().into_owned()),
            sensitivity: 0.7,
            confirmation_frames: 3,
            ..WakeWordSettings::default()
        };
        let initialized = initialize_wake_word(&settings).unwrap();
        assert_eq!(initialized.sensitivity(), 0.7);
        assert_eq!(initialized.confirmation_frames(), 3);
        assert!(matches!(
            initialized.model(),
            WakeWordModelPlan::Custom { .. }
        ));
        assert!(Path::new(&path).exists());
    }
}
