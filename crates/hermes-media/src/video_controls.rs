//! Fail-closed `model_options` validation for FAL video generation families.
//!
//! Two upstream contracts are ported: per-family scalar creative controls
//! (booleans, bounded numbers, and integer or string enums keyed by family and
//! generation modality) and operation-specific controls (Seedance editing,
//! extension, and draft tasks plus FLUX keyframe pairing). Both refuse rather
//! than drop or clamp: unknown keys, keys valid only on another modality,
//! wrong types, out-of-range values, whole floats where literal integers are
//! required, conflicting edit, duration, resolution, and aspect settings, and
//! reference inputs without matching keyframe positions all fail with
//! [`HermesError::Validation`] before any payload is built.
//!
//! Inputs are bounded: option maps accept at most [`MAX_MODEL_OPTION_ENTRIES`]
//! entries with keys up to [`MAX_OPTION_KEY_CHARS`] characters and no control
//! characters, and reference URL lists are capped per kind. Numbers are only
//! range-checked after a finiteness gate, so `NaN` and infinities can never
//! slip through a bound.

use std::collections::{BTreeMap, BTreeSet};

use hermes_core::{HermesError, HermesResult};
use serde_json::{Map, Value, json};

/// Maximum `model_options` entries accepted for one request.
///
/// No family exposes anywhere near this many fields, so the bound only
/// short-circuits adversarial maps that would be rejected key by key anyway.
pub const MAX_MODEL_OPTION_ENTRIES: usize = 64;

/// Maximum characters in one `model_options` key.
///
/// Every schema-backed key is far shorter; longer keys are always unknown and
/// are refused up front to keep diagnostics bounded.
pub const MAX_OPTION_KEY_CHARS: usize = 128;

/// Maximum reference URLs accepted per input kind.
pub const MAX_REFERENCE_INPUTS_PER_KIND: usize = 64;

/// Maximum characters in one reference URL.
pub const MAX_REFERENCE_URL_CHARS: usize = 2048;

/// Maximum FLUX keyframe positions paired with reference images.
pub const MAX_FRAME_INDICES: usize = 10;

/// Shortest FLUX keyframe duration in seconds.
pub const FLUX_KEYFRAME_MIN_SECONDS: i64 = 5;

/// Longest FLUX keyframe duration in seconds.
pub const FLUX_KEYFRAME_MAX_SECONDS: i64 = 20;

/// Frame rate used to bound FLUX keyframe positions.
pub const FLUX_KEYFRAME_FPS: i64 = 24;

/// Generation modality selecting which `model_options` apply.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum GenerationModality {
    /// Avatar generation driven by an audio reference.
    Avatar,
    /// Image-to-video generation with at least one image reference.
    Image,
    /// Reference-driven generation mixing image and video references.
    Reference,
    /// Pure text-to-video generation without references.
    Text,
}

impl GenerationModality {
    /// Parse one upstream modality name, failing closed on anything else.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "avatar" => Some(Self::Avatar),
            "image" => Some(Self::Image),
            "reference" => Some(Self::Reference),
            "text" => Some(Self::Text),
            _ => None,
        }
    }

    /// The upstream modality name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avatar => "avatar",
            Self::Image => "image",
            Self::Reference => "reference",
            Self::Text => "text",
        }
    }
}

/// JSON-schema subset describing one scalar `model_options` field.
#[derive(Clone, Copy, Debug)]
enum ControlSchema {
    /// `true` or `false` only; JSON numbers never coerce.
    Boolean,
    /// Integer with an inclusive range; whole floats normalize like `int()`.
    Integer {
        /// Inclusive lower bound.
        minimum: i64,
        /// Inclusive upper bound.
        maximum: i64,
    },
    /// Integer restricted to a closed set of literal values.
    IntegerEnum {
        /// Allowed integer values.
        allowed: &'static [i64],
    },
    /// Finite number with an inclusive range.
    Number {
        /// Inclusive lower bound.
        minimum: f64,
        /// Inclusive upper bound.
        maximum: f64,
    },
    /// String restricted to a closed set.
    StringEnum {
        /// Allowed string values.
        allowed: &'static [&'static str],
    },
    /// Integer without a range bound (Seedance reference-job seeds).
    UnboundedInteger,
    /// FLUX keyframe positions, validated against reference inputs instead.
    FrameIndices,
}

const IMAGE_TEXT: &[GenerationModality] = &[GenerationModality::Image, GenerationModality::Text];
const IMAGE_REFERENCE_TEXT: &[GenerationModality] = &[
    GenerationModality::Image,
    GenerationModality::Reference,
    GenerationModality::Text,
];
const IMAGE_ONLY: &[GenerationModality] = &[GenerationModality::Image];
const TEXT_ONLY: &[GenerationModality] = &[GenerationModality::Text];
const AVATAR_ONLY: &[GenerationModality] = &[GenerationModality::Avatar];

const CFG_SCALE: ControlSchema = ControlSchema::Number {
    minimum: 0.0,
    maximum: 1.0,
};
const GUIDANCE_SCALE: ControlSchema = ControlSchema::Number {
    minimum: 1.0,
    maximum: 10.0,
};
const ENABLE_PROMPT_EXPANSION: ControlSchema = ControlSchema::Boolean;
const VIDEO_QUALITY: ControlSchema = ControlSchema::StringEnum {
    allowed: &["low", "medium", "high", "maximum"],
};
const VIDEO_WRITE_MODE: ControlSchema = ControlSchema::StringEnum {
    allowed: &["fast", "balanced", "small"],
};
const INTERPOLATOR_MODEL: ControlSchema = ControlSchema::StringEnum {
    allowed: &["none", "film", "rife"],
};

/// One creative control field keyed by family and modalities.
#[derive(Clone, Copy)]
struct CreativeControlEntry {
    family: &'static str,
    modalities: &'static [GenerationModality],
    key: &'static str,
    schema: ControlSchema,
}

/// Creative `model_options` fields, sorted by family then key so every
/// diagnostic derived from the table is deterministic.
const CREATIVE_CONTROLS: &[CreativeControlEntry] = &[
    CreativeControlEntry {
        family: "hailuo-02",
        modalities: IMAGE_TEXT,
        key: "prompt_optimizer",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "hailuo-02-pro",
        modalities: IMAGE_TEXT,
        key: "prompt_optimizer",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "hailuo-2.3",
        modalities: IMAGE_TEXT,
        key: "prompt_optimizer",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "hailuo-2.3-pro",
        modalities: IMAGE_TEXT,
        key: "prompt_optimizer",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "happy-wan-prime",
        modalities: IMAGE_REFERENCE_TEXT,
        key: "hdr",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "infinitalk",
        modalities: AVATAR_ONLY,
        key: "acceleration",
        schema: ControlSchema::StringEnum {
            allowed: &["none", "regular", "high"],
        },
    },
    CreativeControlEntry {
        family: "kling-v2.5-turbo-pro",
        modalities: IMAGE_TEXT,
        key: "cfg_scale",
        schema: CFG_SCALE,
    },
    CreativeControlEntry {
        family: "kling-v2.6-pro",
        modalities: TEXT_ONLY,
        key: "cfg_scale",
        schema: CFG_SCALE,
    },
    CreativeControlEntry {
        family: "kling-v3",
        modalities: IMAGE_TEXT,
        key: "cfg_scale",
        schema: CFG_SCALE,
    },
    CreativeControlEntry {
        family: "kling-v3-4k",
        modalities: IMAGE_TEXT,
        key: "cfg_scale",
        schema: CFG_SCALE,
    },
    CreativeControlEntry {
        family: "kling-v3-pro",
        modalities: IMAGE_TEXT,
        key: "cfg_scale",
        schema: CFG_SCALE,
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "acceleration",
        schema: ControlSchema::StringEnum {
            allowed: &["none", "regular", "high", "full"],
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "audio_cfg_scale",
        schema: ControlSchema::Number {
            minimum: 1.0,
            maximum: 20.0,
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "audio_modality_scale",
        schema: ControlSchema::Number {
            minimum: 0.0,
            maximum: 10.0,
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "audio_rescaling_scale",
        schema: ControlSchema::Number {
            minimum: 0.0,
            maximum: 1.0,
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "audio_stg_scale",
        schema: ControlSchema::Number {
            minimum: 0.0,
            maximum: 20.0,
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "camera_lora",
        schema: ControlSchema::StringEnum {
            allowed: &[
                "dolly_in",
                "dolly_out",
                "dolly_left",
                "dolly_right",
                "jib_up",
                "jib_down",
                "static",
                "none",
            ],
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "camera_lora_scale",
        schema: ControlSchema::Number {
            minimum: 0.0,
            maximum: 1.0,
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "distill_lora_first_pass_scale",
        schema: ControlSchema::Number {
            minimum: 0.0,
            maximum: 1.0,
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "distill_lora_second_pass_scale",
        schema: ControlSchema::Number {
            minimum: 0.0,
            maximum: 1.0,
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "enable_prompt_expansion",
        schema: ENABLE_PROMPT_EXPANSION,
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_ONLY,
        key: "end_image_strength",
        schema: ControlSchema::Number {
            minimum: 0.0,
            maximum: 1.0,
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "fps",
        schema: ControlSchema::Number {
            minimum: 1.0,
            maximum: 60.0,
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "gradient_estimation_gamma",
        schema: ControlSchema::Number {
            minimum: 0.0,
            maximum: 10.0,
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_ONLY,
        key: "image_strength",
        schema: ControlSchema::Number {
            minimum: 0.0,
            maximum: 1.0,
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_ONLY,
        key: "interpolation_direction",
        schema: ControlSchema::StringEnum {
            allowed: &["forward", "backward"],
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "num_inference_steps",
        schema: ControlSchema::Integer {
            minimum: 8,
            maximum: 50,
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "scheduler",
        schema: ControlSchema::StringEnum {
            allowed: &["ltx2", "linear_quadratic", "beta"],
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "use_multiscale",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "use_restart_sampling",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "video_cfg_scale",
        schema: ControlSchema::Number {
            minimum: 1.0,
            maximum: 20.0,
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "video_modality_scale",
        schema: ControlSchema::Number {
            minimum: 0.0,
            maximum: 10.0,
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "video_quality",
        schema: VIDEO_QUALITY,
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "video_rescaling_scale",
        schema: ControlSchema::Number {
            minimum: 0.0,
            maximum: 1.0,
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "video_stg_scale",
        schema: ControlSchema::Number {
            minimum: 0.0,
            maximum: 20.0,
        },
    },
    CreativeControlEntry {
        family: "ltx-2.3",
        modalities: IMAGE_TEXT,
        key: "video_write_mode",
        schema: VIDEO_WRITE_MODE,
    },
    CreativeControlEntry {
        family: "ltx-2.3-fast",
        modalities: IMAGE_TEXT,
        key: "fps",
        schema: ControlSchema::IntegerEnum {
            allowed: &[24, 25, 48, 50],
        },
    },
    CreativeControlEntry {
        family: "ltx-2.5",
        modalities: IMAGE_TEXT,
        key: "fps",
        schema: ControlSchema::IntegerEnum {
            allowed: &[24, 25, 48, 50],
        },
    },
    CreativeControlEntry {
        family: "ltx-2.5-pro",
        modalities: IMAGE_TEXT,
        key: "fps",
        schema: ControlSchema::IntegerEnum {
            allowed: &[24, 25, 50],
        },
    },
    CreativeControlEntry {
        family: "luma-ray-3.2",
        modalities: IMAGE_TEXT,
        key: "hdr",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "luma-ray-3.2",
        modalities: IMAGE_TEXT,
        key: "loop",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "minimax-h3",
        modalities: IMAGE_REFERENCE_TEXT,
        key: "prompt_expansion_mode",
        schema: ControlSchema::StringEnum {
            allowed: &["disabled", "fast", "balanced", "quality"],
        },
    },
    CreativeControlEntry {
        family: "pixverse-v6",
        modalities: IMAGE_TEXT,
        key: "generate_multi_clip_switch",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "pixverse-v6",
        modalities: IMAGE_TEXT,
        key: "style",
        schema: ControlSchema::StringEnum {
            allowed: &["anime", "3d_animation", "clay", "comic", "cyberpunk"],
        },
    },
    CreativeControlEntry {
        family: "pixverse-v6",
        modalities: IMAGE_TEXT,
        key: "thinking_type",
        schema: ControlSchema::StringEnum {
            allowed: &["enabled", "disabled", "auto"],
        },
    },
    CreativeControlEntry {
        family: "seedance-1.0-pro",
        modalities: IMAGE_TEXT,
        key: "camera_fixed",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "seedance-1.0-pro-fast",
        modalities: IMAGE_TEXT,
        key: "camera_fixed",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "seedance-1.5-pro",
        modalities: IMAGE_TEXT,
        key: "camera_fixed",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "veo3.1",
        modalities: IMAGE_TEXT,
        key: "auto_fix",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "wan-2.2",
        modalities: IMAGE_TEXT,
        key: "acceleration",
        schema: ControlSchema::StringEnum {
            allowed: &["none", "regular"],
        },
    },
    CreativeControlEntry {
        family: "wan-2.2",
        modalities: IMAGE_TEXT,
        key: "adjust_fps_for_interpolation",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "wan-2.2",
        modalities: IMAGE_TEXT,
        key: "enable_prompt_expansion",
        schema: ENABLE_PROMPT_EXPANSION,
    },
    CreativeControlEntry {
        family: "wan-2.2",
        modalities: IMAGE_TEXT,
        key: "frames_per_second",
        schema: ControlSchema::Integer {
            minimum: 4,
            maximum: 60,
        },
    },
    CreativeControlEntry {
        family: "wan-2.2",
        modalities: IMAGE_TEXT,
        key: "guidance_scale",
        schema: GUIDANCE_SCALE,
    },
    CreativeControlEntry {
        family: "wan-2.2",
        modalities: IMAGE_TEXT,
        key: "guidance_scale_2",
        schema: GUIDANCE_SCALE,
    },
    CreativeControlEntry {
        family: "wan-2.2",
        modalities: IMAGE_TEXT,
        key: "interpolator_model",
        schema: INTERPOLATOR_MODEL,
    },
    CreativeControlEntry {
        family: "wan-2.2",
        modalities: IMAGE_TEXT,
        key: "num_inference_steps",
        schema: ControlSchema::Integer {
            minimum: 2,
            maximum: 40,
        },
    },
    CreativeControlEntry {
        family: "wan-2.2",
        modalities: IMAGE_TEXT,
        key: "num_interpolated_frames",
        schema: ControlSchema::Integer {
            minimum: 0,
            maximum: 4,
        },
    },
    CreativeControlEntry {
        family: "wan-2.2",
        modalities: IMAGE_TEXT,
        key: "shift",
        schema: GUIDANCE_SCALE,
    },
    CreativeControlEntry {
        family: "wan-2.2",
        modalities: IMAGE_TEXT,
        key: "video_quality",
        schema: VIDEO_QUALITY,
    },
    CreativeControlEntry {
        family: "wan-2.2",
        modalities: IMAGE_TEXT,
        key: "video_write_mode",
        schema: VIDEO_WRITE_MODE,
    },
    CreativeControlEntry {
        family: "wan-2.2-5b",
        modalities: IMAGE_TEXT,
        key: "adjust_fps_for_interpolation",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "wan-2.2-5b",
        modalities: IMAGE_TEXT,
        key: "enable_prompt_expansion",
        schema: ENABLE_PROMPT_EXPANSION,
    },
    CreativeControlEntry {
        family: "wan-2.2-5b",
        modalities: IMAGE_TEXT,
        key: "frames_per_second",
        schema: ControlSchema::Integer {
            minimum: 4,
            maximum: 60,
        },
    },
    CreativeControlEntry {
        family: "wan-2.2-5b",
        modalities: IMAGE_TEXT,
        key: "guidance_scale",
        schema: GUIDANCE_SCALE,
    },
    CreativeControlEntry {
        family: "wan-2.2-5b",
        modalities: IMAGE_TEXT,
        key: "interpolator_model",
        schema: INTERPOLATOR_MODEL,
    },
    CreativeControlEntry {
        family: "wan-2.2-5b",
        modalities: IMAGE_TEXT,
        key: "num_inference_steps",
        schema: ControlSchema::Integer {
            minimum: 2,
            maximum: 50,
        },
    },
    CreativeControlEntry {
        family: "wan-2.2-5b",
        modalities: IMAGE_TEXT,
        key: "num_interpolated_frames",
        schema: ControlSchema::Integer {
            minimum: 0,
            maximum: 4,
        },
    },
    CreativeControlEntry {
        family: "wan-2.2-5b",
        modalities: IMAGE_TEXT,
        key: "shift",
        schema: GUIDANCE_SCALE,
    },
    CreativeControlEntry {
        family: "wan-2.2-5b",
        modalities: IMAGE_TEXT,
        key: "video_quality",
        schema: VIDEO_QUALITY,
    },
    CreativeControlEntry {
        family: "wan-2.2-5b",
        modalities: IMAGE_TEXT,
        key: "video_write_mode",
        schema: VIDEO_WRITE_MODE,
    },
    CreativeControlEntry {
        family: "wan-2.2-turbo",
        modalities: IMAGE_TEXT,
        key: "acceleration",
        schema: ControlSchema::StringEnum {
            allowed: &["none", "regular"],
        },
    },
    CreativeControlEntry {
        family: "wan-2.2-turbo",
        modalities: IMAGE_TEXT,
        key: "enable_prompt_expansion",
        schema: ENABLE_PROMPT_EXPANSION,
    },
    CreativeControlEntry {
        family: "wan-2.2-turbo",
        modalities: IMAGE_TEXT,
        key: "video_quality",
        schema: VIDEO_QUALITY,
    },
    CreativeControlEntry {
        family: "wan-2.2-turbo",
        modalities: IMAGE_TEXT,
        key: "video_write_mode",
        schema: VIDEO_WRITE_MODE,
    },
    CreativeControlEntry {
        family: "wan-2.5",
        modalities: IMAGE_TEXT,
        key: "enable_prompt_expansion",
        schema: ENABLE_PROMPT_EXPANSION,
    },
    CreativeControlEntry {
        family: "wan-2.6",
        modalities: IMAGE_REFERENCE_TEXT,
        key: "enable_prompt_expansion",
        schema: ENABLE_PROMPT_EXPANSION,
    },
    CreativeControlEntry {
        family: "wan-2.6",
        modalities: IMAGE_REFERENCE_TEXT,
        key: "multi_shots",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "wan-2.7",
        modalities: IMAGE_TEXT,
        key: "enable_prompt_expansion",
        schema: ENABLE_PROMPT_EXPANSION,
    },
    CreativeControlEntry {
        family: "wan-3.0",
        modalities: IMAGE_REFERENCE_TEXT,
        key: "enable_prompt_expansion",
        schema: ENABLE_PROMPT_EXPANSION,
    },
    CreativeControlEntry {
        family: "wan-3.0",
        modalities: IMAGE_REFERENCE_TEXT,
        key: "enable_thinking",
        schema: ControlSchema::Boolean,
    },
    CreativeControlEntry {
        family: "wan-3.0-prime",
        modalities: IMAGE_REFERENCE_TEXT,
        key: "enable_prompt_expansion",
        schema: ENABLE_PROMPT_EXPANSION,
    },
    CreativeControlEntry {
        family: "wan-3.0-prime",
        modalities: IMAGE_REFERENCE_TEXT,
        key: "enable_thinking",
        schema: ControlSchema::Boolean,
    },
];

const CODEC: ControlSchema = ControlSchema::StringEnum {
    allowed: &["auto", "H264", "H265"],
};
const BITRATE_MODE: ControlSchema = ControlSchema::StringEnum {
    allowed: &["standard", "high"],
};
const TASK: ControlSchema = ControlSchema::StringEnum {
    allowed: &["auto", "reference", "editing", "extension"],
};
const OUTPUT_FORMAT: ControlSchema = ControlSchema::StringEnum {
    allowed: &["mp4", "mov"],
};

/// One operation control field keyed by family.
#[derive(Clone, Copy)]
struct OperationControlEntry {
    family: &'static str,
    key: &'static str,
    schema: ControlSchema,
}

/// Operation `model_options` fields; entries keep each family's upstream
/// declaration order so "Available:" diagnostics match.
const OPERATION_CONTROLS: &[OperationControlEntry] = &[
    OperationControlEntry {
        family: "flux-3",
        key: "frame_indices",
        schema: ControlSchema::FrameIndices,
    },
    OperationControlEntry {
        family: "seedance-2.0",
        key: "codec",
        schema: CODEC,
    },
    OperationControlEntry {
        family: "seedance-2.0",
        key: "return_last_frame",
        schema: ControlSchema::Boolean,
    },
    OperationControlEntry {
        family: "seedance-2.0",
        key: "bitrate_mode",
        schema: BITRATE_MODE,
    },
    OperationControlEntry {
        family: "seedance-2.0-fast",
        key: "codec",
        schema: CODEC,
    },
    OperationControlEntry {
        family: "seedance-2.0-fast",
        key: "return_last_frame",
        schema: ControlSchema::Boolean,
    },
    OperationControlEntry {
        family: "seedance-2.0-fast",
        key: "bitrate_mode",
        schema: BITRATE_MODE,
    },
    OperationControlEntry {
        family: "seedance-2.0-mini",
        key: "codec",
        schema: CODEC,
    },
    OperationControlEntry {
        family: "seedance-2.0-mini",
        key: "return_last_frame",
        schema: ControlSchema::Boolean,
    },
    OperationControlEntry {
        family: "seedance-2.5",
        key: "codec",
        schema: CODEC,
    },
    OperationControlEntry {
        family: "seedance-2.5",
        key: "return_last_frame",
        schema: ControlSchema::Boolean,
    },
    OperationControlEntry {
        family: "seedance-2.5",
        key: "bitrate_mode",
        schema: BITRATE_MODE,
    },
    OperationControlEntry {
        family: "seedance-2.5",
        key: "task",
        schema: TASK,
    },
    OperationControlEntry {
        family: "seedance-2.5",
        key: "output_format",
        schema: OUTPUT_FORMAT,
    },
    OperationControlEntry {
        family: "seedance-2.5",
        key: "draft",
        schema: ControlSchema::Boolean,
    },
    OperationControlEntry {
        family: "seedance-2.5",
        key: "seed",
        schema: ControlSchema::UnboundedInteger,
    },
];

/// Allowed keys for one family and modality, in table (sorted) order.
fn creative_allowed(family_id: &str, modality: GenerationModality) -> Vec<&'static str> {
    CREATIVE_CONTROLS
        .iter()
        .filter(|entry| entry.family == family_id && entry.modalities.contains(&modality))
        .map(|entry| entry.key)
        .collect()
}

/// Schema for one key on one family and modality.
fn creative_schema(
    family_id: &str,
    modality: GenerationModality,
    key: &str,
) -> Option<&'static ControlSchema> {
    CREATIVE_CONTROLS
        .iter()
        .find(|entry| {
            entry.family == family_id && entry.modalities.contains(&modality) && entry.key == key
        })
        .map(|entry| &entry.schema)
}

/// Modalities where a family exposes one key, matching upstream `x-modalities`.
fn creative_key_modalities(family_id: &str, key: &str) -> &'static [GenerationModality] {
    CREATIVE_CONTROLS
        .iter()
        .find(|entry| entry.family == family_id && entry.key == key)
        .map_or(&[], |entry| entry.modalities)
}

/// Declared keys for one family, in upstream declaration order.
fn operation_keys(family_id: &str) -> Vec<&'static str> {
    OPERATION_CONTROLS
        .iter()
        .filter(|entry| entry.family == family_id)
        .map(|entry| entry.key)
        .collect()
}

/// Schema for one operation key on one family.
fn operation_schema(family_id: &str, key: &str) -> Option<&'static ControlSchema> {
    OPERATION_CONTROLS
        .iter()
        .find(|entry| entry.family == family_id && entry.key == key)
        .map(|entry| &entry.schema)
}

/// Reference media inputs bound to one video generation request.
///
/// Bounds keep the contract fail-closed: each list accepts at most
/// [`MAX_REFERENCE_INPUTS_PER_KIND`] URLs, and every URL must be non-empty,
/// control-character free, and at most [`MAX_REFERENCE_URL_CHARS`] characters.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ReferenceInputs {
    images: Vec<String>,
    videos: Vec<String>,
    audios: Vec<String>,
}

impl ReferenceInputs {
    /// Build reference inputs from borrowed URL slices.
    pub fn try_new(
        image_urls: &[&str],
        video_urls: &[&str],
        audio_urls: &[&str],
    ) -> HermesResult<Self> {
        Self::from_owned(
            image_urls.iter().map(|url| (*url).to_owned()).collect(),
            video_urls.iter().map(|url| (*url).to_owned()).collect(),
            audio_urls.iter().map(|url| (*url).to_owned()).collect(),
        )
    }

    /// Build reference inputs from owned URL lists, enforcing the bounds.
    pub fn from_owned(
        images: Vec<String>,
        videos: Vec<String>,
        audios: Vec<String>,
    ) -> HermesResult<Self> {
        for (kind, urls) in [("image", &images), ("video", &videos), ("audio", &audios)] {
            if urls.len() > MAX_REFERENCE_INPUTS_PER_KIND {
                return Err(HermesError::Validation(format!(
                    "{kind} reference inputs accept at most {MAX_REFERENCE_INPUTS_PER_KIND} URLs."
                )));
            }
            for url in urls {
                if url.is_empty() || url.chars().count() > MAX_REFERENCE_URL_CHARS {
                    return Err(HermesError::Validation(format!(
                        "{kind} reference URL must hold 1 to {MAX_REFERENCE_URL_CHARS} characters."
                    )));
                }
                if url.chars().any(char::is_control) {
                    return Err(HermesError::Validation(format!(
                        "{kind} reference URL must not contain control characters."
                    )));
                }
            }
        }
        Ok(Self {
            images,
            videos,
            audios,
        })
    }

    /// Whether no reference input of any kind is present.
    pub fn is_empty(&self) -> bool {
        self.images.is_empty() && self.videos.is_empty() && self.audios.is_empty()
    }

    /// Image reference URLs in request order.
    pub fn image_urls(&self) -> &[String] {
        &self.images
    }

    /// Video reference URLs in request order.
    pub fn video_urls(&self) -> &[String] {
        &self.videos
    }

    /// Audio reference URLs in request order.
    pub fn audio_urls(&self) -> &[String] {
        &self.audios
    }

    /// Whether at least one video reference is present.
    pub fn has_video(&self) -> bool {
        !self.videos.is_empty()
    }
}

/// Convert a JSON number to `i64` when it holds an exact integer value.
///
/// Whole floats normalize like upstream `int(value)`, so `16.0` becomes `16`
/// while `2.5` is refused. The range guard makes the cast below exact.
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn number_as_integer(value: &Value) -> Option<i64> {
    let number = value.as_number()?;
    if let Some(signed) = number.as_i64() {
        return Some(signed);
    }
    if let Some(unsigned) = number.as_u64()
        && let Ok(signed) = i64::try_from(unsigned)
    {
        return Some(signed);
    }
    let float = number.as_f64()?;
    // 2^63 bounds the exclusive upper edge of exactly representable i64 floats.
    if float.is_finite()
        && float.fract() == 0.0
        && (-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&float)
    {
        Some(float as i64)
    } else {
        None
    }
}

/// Convert a JSON number to `i64` only when stored as a literal integer.
///
/// Floats are refused even when whole (`type(i) is not int` upstream), which
/// is what FLUX keyframe positions require.
fn literal_integer(value: &Value) -> Option<i64> {
    let number = value.as_number()?;
    if number.is_f64() {
        None
    } else {
        number.as_i64()
    }
}

/// Check one scalar `model_options` value against its schema.
fn check_option_scalar(key: &str, schema: &ControlSchema, value: &Value) -> HermesResult<Value> {
    let integer_error =
        || HermesError::Validation(format!("model_options.{key} must be an integer."));
    match schema {
        ControlSchema::Boolean => {
            if value.is_boolean() {
                Ok(value.clone())
            } else {
                Err(HermesError::Validation(format!(
                    "model_options.{key} must be a boolean."
                )))
            }
        }
        ControlSchema::Integer { minimum, maximum } => {
            let parsed = number_as_integer(value).ok_or_else(integer_error)?;
            if !(*minimum..=*maximum).contains(&parsed) {
                return Err(HermesError::Validation(format!(
                    "model_options.{key} must be between {minimum} and {maximum}."
                )));
            }
            Ok(Value::from(parsed))
        }
        ControlSchema::IntegerEnum { allowed } => {
            let parsed = number_as_integer(value).ok_or_else(integer_error)?;
            if !allowed.contains(&parsed) {
                let values = allowed
                    .iter()
                    .map(std::string::ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(HermesError::Validation(format!(
                    "model_options.{key} must be one of: {values}."
                )));
            }
            Ok(Value::from(parsed))
        }
        ControlSchema::Number { minimum, maximum } => {
            let number = value.as_number().ok_or_else(|| {
                HermesError::Validation(format!("model_options.{key} must be a number."))
            })?;
            // JSON numbers are always finite; the filter keeps the gate total.
            let numeric = number
                .as_f64()
                .filter(|float| float.is_finite())
                .ok_or_else(|| {
                    HermesError::Validation(format!("model_options.{key} must be a finite number."))
                })?;
            if !(*minimum..=*maximum).contains(&numeric) {
                return Err(HermesError::Validation(format!(
                    "model_options.{key} must be between {minimum} and {maximum}."
                )));
            }
            Ok(value.clone())
        }
        ControlSchema::StringEnum { allowed } => {
            let text = value.as_str().ok_or_else(|| {
                HermesError::Validation(format!("model_options.{key} must be a string."))
            })?;
            if !allowed.contains(&text) {
                return Err(HermesError::Validation(format!(
                    "model_options.{key} must be one of: {}.",
                    allowed.join(", ")
                )));
            }
            Ok(value.clone())
        }
        ControlSchema::UnboundedInteger => {
            let parsed = number_as_integer(value).ok_or_else(integer_error)?;
            Ok(Value::from(parsed))
        }
        ControlSchema::FrameIndices => Err(HermesError::Validation(format!(
            "model_options.{key} is validated against reference inputs."
        ))),
    }
}

/// Refuse oversized option maps before any key is inspected.
fn ensure_option_count(supplied: &Map<String, Value>) -> HermesResult<()> {
    if supplied.len() > MAX_MODEL_OPTION_ENTRIES {
        return Err(HermesError::Validation(format!(
            "model_options accepts at most {MAX_MODEL_OPTION_ENTRIES} entries."
        )));
    }
    Ok(())
}

/// Refuse over-long or control-bearing option keys up front.
fn ensure_bounded_key(key: &str) -> HermesResult<()> {
    if key.chars().count() > MAX_OPTION_KEY_CHARS {
        return Err(HermesError::Validation(format!(
            "model_options keys accept at most {MAX_OPTION_KEY_CHARS} characters."
        )));
    }
    if key.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "model_options keys must not contain control characters.".to_owned(),
        ));
    }
    Ok(())
}

fn unsupported_operation_options(family_id: &str) -> HermesError {
    let keys = operation_keys(family_id);
    let available = if keys.is_empty() {
        "none".to_owned()
    } else {
        keys.join(", ")
    };
    HermesError::Validation(format!(
        "Unsupported model_options for {family_id}. Available: {available}."
    ))
}

fn invalid_flux_frames() -> HermesError {
    HermesError::Validation(
        "Supply one unique frame_indices position per reference image (1–10), from 0 to duration × 24."
            .to_owned(),
    )
}

/// Validate FLUX keyframe positions against the reference images and duration.
fn validate_flux_frames(
    indices: Option<&Value>,
    references: &ReferenceInputs,
    duration: Option<i64>,
) -> HermesResult<()> {
    let seconds = duration.ok_or_else(|| {
        HermesError::Validation(
            "FLUX keyframes need an explicit duration of 5–20 seconds.".to_owned(),
        )
    })?;
    if !(FLUX_KEYFRAME_MIN_SECONDS..=FLUX_KEYFRAME_MAX_SECONDS).contains(&seconds) {
        return Err(HermesError::Validation(
            "FLUX keyframes need an explicit duration of 5–20 seconds.".to_owned(),
        ));
    }
    let items = indices
        .and_then(|value| value.as_array().map(Vec::as_slice))
        .ok_or_else(invalid_flux_frames)?;
    if items.is_empty()
        || items.len() > MAX_FRAME_INDICES
        || items.len() != references.image_urls().len()
    {
        return Err(invalid_flux_frames());
    }
    let max_position = FLUX_KEYFRAME_FPS * seconds;
    let mut seen = BTreeSet::new();
    for item in items {
        let position = literal_integer(item).ok_or_else(invalid_flux_frames)?;
        if !(0..=max_position).contains(&position) || !seen.insert(position) {
            return Err(invalid_flux_frames());
        }
    }
    Ok(())
}

/// Validate creative `model_options` for one family and modality.
///
/// Returns the fal-native fields to merge into the payload. Unknown keys,
/// keys valid only on another modality, wrong types, out-of-range values, and
/// non-object inputs are refused with descriptive
/// [`HermesError::Validation`] messages; `null` values are skipped like
/// upstream.
pub fn validate_video_model_options(
    family_id: &str,
    modality: GenerationModality,
    options: &Value,
) -> HermesResult<BTreeMap<String, Value>> {
    let empty = Map::new();
    let supplied = match options {
        Value::Object(map) => map,
        Value::Null => &empty,
        _ => {
            return Err(HermesError::Validation(
                "model_options must be an object.".to_owned(),
            ));
        }
    };
    ensure_option_count(supplied)?;
    let allowed = creative_allowed(family_id, modality);
    let mut validated = BTreeMap::new();
    for (key, value) in supplied {
        ensure_bounded_key(key)?;
        if let Some(schema) = creative_schema(family_id, modality, key) {
            if value.is_null() {
                continue;
            }
            validated.insert(key.clone(), check_option_scalar(key, schema, value)?);
        } else if creative_key_modalities(family_id, key).is_empty() {
            let available = if allowed.is_empty() {
                "none".to_owned()
            } else {
                allowed.join(", ")
            };
            return Err(HermesError::Validation(format!(
                "Unsupported model_options.{key} for {family_id} {}. Available: {available}.",
                modality.as_str()
            )));
        } else {
            let only = creative_key_modalities(family_id, key)
                .iter()
                .map(|entry| entry.as_str())
                .collect::<Vec<_>>()
                .join("/");
            return Err(HermesError::Validation(format!(
                "model_options.{key} is not available for {} on {family_id} (only {only}).",
                modality.as_str()
            )));
        }
    }
    Ok(validated)
}

/// Resolve creative controls plus their visual cross-field constraints.
///
/// After [`validate_video_model_options`] accepts the fields, the visual
/// contract binds them to the request: Luma `loop` needs standard dynamic
/// range, no end frame, and five seconds (or none) for text generation; Luma
/// HDR needs 720p or 1080p and never ten-second text; Happy Wan Prime HDR
/// needs 4k; and `end_image_strength` needs an end image.
///
/// This is the upstream `creative.visual_options` contract in isolation and
/// receives the resolution verbatim; use [`resolve_visual_options`] for the
/// upstream `controls.visual_options` entrypoint, which defaults an unset
/// resolution to `720p`.
pub fn resolve_creative_controls(
    family_id: &str,
    modality: GenerationModality,
    options: &Value,
    duration: Option<i64>,
    resolution: Option<&str>,
    end_image: bool,
) -> HermesResult<BTreeMap<String, Value>> {
    let fields = validate_video_model_options(family_id, modality, options)?;
    let enabled = |key: &str| fields.get(key) == Some(&Value::Bool(true));
    if family_id == "luma-ray-3.2" {
        if enabled("loop")
            && (enabled("hdr")
                || end_image
                || (modality == GenerationModality::Text && !matches!(duration, None | Some(5))))
        {
            return Err(HermesError::Validation(
                "Luma loop needs standard dynamic range, no end frame and 5 seconds for text generation."
                    .to_owned(),
            ));
        }
        if enabled("hdr")
            && (!matches!(resolution, Some("720p" | "1080p"))
                || (modality == GenerationModality::Text && duration == Some(10)))
        {
            return Err(HermesError::Validation(
                "Luma HDR needs 720p or 1080p and does not support 10-second text generation."
                    .to_owned(),
            ));
        }
    }
    if family_id == "happy-wan-prime"
        && enabled("hdr")
        && !matches!(resolution, Some("4k" | "2160p"))
    {
        return Err(HermesError::Validation(
            "Happy Wan Prime HDR requires 4k resolution.".to_owned(),
        ));
    }
    if fields.contains_key("end_image_strength") && !end_image {
        return Err(HermesError::Validation(
            "end_image_strength needs end_image_url.".to_owned(),
        ));
    }
    Ok(fields)
}

/// Resolve visual controls through the upstream `controls.visual_options`
/// entrypoint.
///
/// Mirrors upstream `controls.visual_options` by forwarding a missing or empty
/// resolution as `720p` to [`resolve_creative_controls`], which stays an exact
/// port of `creative.visual_options`. Explicit resolutions are forwarded
/// unchanged, so family resolution rules still fail closed.
pub fn resolve_visual_options(
    family_id: &str,
    modality: GenerationModality,
    options: &Value,
    duration: Option<i64>,
    resolution: Option<&str>,
    end_image: bool,
) -> HermesResult<BTreeMap<String, Value>> {
    let resolution = resolution.filter(|r| !r.is_empty()).unwrap_or("720p");
    resolve_creative_controls(
        family_id,
        modality,
        options,
        duration,
        Some(resolution),
        end_image,
    )
}

/// Validate operation-specific `model_options` for one request.
///
/// Mirrors the upstream operation contract: unknown keys are refused with the
/// family's available keys, scalar values are checked against their schemas,
/// and FLUX keyframes are validated against the reference inputs and an
/// explicit 5–20 second duration. Seedance tasks and `seed` require reference
/// inputs, editing and extension require a reference video, editing follows
/// the source length so `duration` must be omitted, both follow the source
/// framing so `aspect_ratio` may only be `auto`, and drafts pin 480p.
pub fn validate_operation_settings(
    family_id: &str,
    options: &Value,
    references: &ReferenceInputs,
    duration: Option<i64>,
    resolution: Option<&str>,
    aspect_ratio: Option<&str>,
) -> HermesResult<BTreeMap<String, Value>> {
    let empty = Map::new();
    let supplied = match options {
        Value::Object(map) => map,
        Value::Null => &empty,
        _ => return Err(unsupported_operation_options(family_id)),
    };
    ensure_option_count(supplied)?;
    let mut validated = BTreeMap::new();
    for (key, value) in supplied {
        ensure_bounded_key(key)?;
        let schema = operation_schema(family_id, key)
            .ok_or_else(|| unsupported_operation_options(family_id))?;
        let checked = match schema {
            ControlSchema::FrameIndices => value.clone(),
            schema => check_option_scalar(key, schema, value)?,
        };
        validated.insert(key.clone(), checked);
    }
    if family_id == "flux-3" && (!references.is_empty() || validated.contains_key("frame_indices"))
    {
        validate_flux_frames(validated.get("frame_indices"), references, duration)?;
    }
    let task = validated.get("task").and_then(Value::as_str);
    if references.is_empty() && (validated.contains_key("task") || validated.contains_key("seed")) {
        return Err(HermesError::Validation(
            "Seedance task and model_options.seed require reference inputs.".to_owned(),
        ));
    }
    if matches!(task, Some("editing" | "extension")) && !references.has_video() {
        return Err(HermesError::Validation(
            "Editing and extension require reference_video_urls.".to_owned(),
        ));
    }
    if task == Some("editing") && duration.is_some() {
        return Err(HermesError::Validation(
            "Editing follows the source video length; omit duration.".to_owned(),
        ));
    }
    if matches!(task, Some("editing" | "extension")) && !matches!(aspect_ratio, None | Some("auto"))
    {
        return Err(HermesError::Validation(
            "Editing and extension follow the source framing; omit aspect_ratio.".to_owned(),
        ));
    }
    if validated.get("draft") == Some(&Value::Bool(true))
        && !matches!(resolution, None | Some("480p"))
    {
        return Err(HermesError::Validation(
            "Draft requires 480p; omit resolution or disable draft.".to_owned(),
        ));
    }
    Ok(validated)
}

/// Pair validated FLUX keyframe positions with their reference images.
///
/// Fails closed when the positions are missing, not an integer array, or not
/// exactly one per reference image.
pub fn operation_keyframes(
    references: &ReferenceInputs,
    options: &BTreeMap<String, Value>,
) -> HermesResult<Value> {
    let indices = options.get("frame_indices").ok_or_else(|| {
        HermesError::Validation(
            "model_options.frame_indices is required to pair reference images.".to_owned(),
        )
    })?;
    let items = indices.as_array().ok_or_else(|| {
        HermesError::Validation(
            "model_options.frame_indices must be an array of integers.".to_owned(),
        )
    })?;
    if items.len() != references.image_urls().len() {
        return Err(HermesError::Validation(
            "model_options.frame_indices must supply one position per reference image.".to_owned(),
        ));
    }
    let mut keyframes = Vec::with_capacity(items.len());
    for (index, image) in items.iter().zip(references.image_urls()) {
        let position = literal_integer(index).ok_or_else(|| {
            HermesError::Validation(
                "model_options.frame_indices must be an array of integers.".to_owned(),
            )
        })?;
        keyframes.push(json!({
            "frame_index": position,
            "image_url": image,
        }));
    }
    Ok(json!({ "keyframes": keyframes }))
}

/// Merge validated operation settings into a request payload.
///
/// `frame_indices` never reaches the payload directly; editing and extension
/// pin `aspect_ratio` to `auto`, editing pins `duration` to `auto`, and drafts
/// pin `resolution` to 480p.
pub fn apply_operation_settings(
    payload: &mut Map<String, Value>,
    options: &BTreeMap<String, Value>,
) {
    for (key, value) in options {
        if key != "frame_indices" {
            payload.insert(key.clone(), value.clone());
        }
    }
    let task = options.get("task").and_then(Value::as_str);
    if matches!(task, Some("editing" | "extension")) {
        payload.insert("aspect_ratio".to_owned(), Value::String("auto".to_owned()));
    }
    if task == Some("editing") {
        payload.insert("duration".to_owned(), Value::String("auto".to_owned()));
    }
    if options.get("draft") == Some(&Value::Bool(true)) {
        payload.insert("resolution".to_owned(), Value::String("480p".to_owned()));
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::similar_names
)]
mod tests {
    use super::*;
    use serde_json::json;

    fn references(images: &[&str], videos: &[&str]) -> ReferenceInputs {
        ReferenceInputs::try_new(images, videos, &[]).unwrap()
    }

    fn validated_map(validated: &BTreeMap<String, Value>) -> Value {
        validated
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect()
    }

    #[test]
    fn creative_controls_pass_through_natively() {
        let cases = [
            (
                "seedance-1.5-pro",
                GenerationModality::Image,
                json!({"camera_fixed": true}),
                json!({"camera_fixed": true}),
            ),
            (
                "pixverse-v6",
                GenerationModality::Text,
                json!({"style": "clay", "generate_multi_clip_switch": true}),
                json!({"style": "clay", "generate_multi_clip_switch": true}),
            ),
            (
                "luma-ray-3.2",
                GenerationModality::Text,
                json!({"loop": true}),
                json!({"loop": true}),
            ),
            (
                "wan-2.6",
                GenerationModality::Reference,
                json!({"multi_shots": true, "enable_prompt_expansion": false}),
                json!({"multi_shots": true, "enable_prompt_expansion": false}),
            ),
            (
                "kling-v3",
                GenerationModality::Image,
                json!({"cfg_scale": 0.7}),
                json!({"cfg_scale": 0.7}),
            ),
            (
                "wan-2.2",
                GenerationModality::Text,
                json!({"guidance_scale": 4, "frames_per_second": 16.0}),
                json!({"guidance_scale": 4, "frames_per_second": 16}),
            ),
            (
                "ltx-2.3",
                GenerationModality::Text,
                json!({"fps": 30, "camera_lora": "dolly_in"}),
                json!({"fps": 30, "camera_lora": "dolly_in"}),
            ),
            (
                "minimax-h3",
                GenerationModality::Reference,
                json!({"prompt_expansion_mode": "quality"}),
                json!({"prompt_expansion_mode": "quality"}),
            ),
        ];
        for (family, modality, options, expected) in cases {
            let validated = validate_video_model_options(family, modality, &options)
                .unwrap_or_else(|error| {
                    panic!("{family} rejected {options}: {error}");
                });
            assert_eq!(validated_map(&validated), expected, "{family}");
        }
        let validated =
            validate_video_model_options("kling-v3", GenerationModality::Text, &Value::Null)
                .unwrap();
        assert!(validated.is_empty());
    }

    #[test]
    fn creative_controls_reject_wrong_modality_type_range_and_unlisted() {
        let cases = [
            (
                "ltx-2.3",
                GenerationModality::Text,
                json!({"image_strength": 0.5}),
            ),
            (
                "seedance-1.5-pro",
                GenerationModality::Text,
                json!({"camera_fixed": "yes"}),
            ),
            (
                "seedance-1.5-pro",
                GenerationModality::Text,
                json!({"camera_fixed": 1}),
            ),
            (
                "kling-v3",
                GenerationModality::Text,
                json!({"cfg_scale": 1.5}),
            ),
            (
                "kling-v3",
                GenerationModality::Text,
                json!({"cfg_scale": true}),
            ),
            (
                "wan-2.2",
                GenerationModality::Text,
                json!({"num_interpolated_frames": 2.5}),
            ),
            (
                "pixverse-v6",
                GenerationModality::Text,
                json!({"style": "watercolor"}),
            ),
            (
                "kling-v3",
                GenerationModality::Text,
                json!({"enable_safety_checker": false}),
            ),
            (
                "veo3.1",
                GenerationModality::Text,
                json!({"end_user_id": "x"}),
            ),
            ("kling-v3", GenerationModality::Text, json!("cfg_scale=1")),
        ];
        for (family, modality, options) in cases {
            let error = validate_video_model_options(family, modality, &options).unwrap_err();
            assert!(
                matches!(&error, HermesError::Validation(_)),
                "{family}: {error:?}"
            );
        }
    }

    #[test]
    fn creative_schema_table_is_scalar_bounded_and_disjoint() {
        let banned = [
            "enable_safety_checker",
            "enable_output_safety_checker",
            "safety_tolerance",
            "end_user_id",
            "sync_mode",
            "prompt",
            "duration",
            "aspect_ratio",
            "resolution",
            "seed",
            "negative_prompt",
            "generate_audio",
        ];
        assert_eq!(CREATIVE_CONTROLS.len(), 83);
        let mut seen = BTreeSet::new();
        for entry in CREATIVE_CONTROLS {
            assert!(!banned.contains(&entry.key), "{}", entry.key);
            assert!(
                !entry.key.ends_with("_url") && !entry.key.ends_with("_urls"),
                "{}",
                entry.key
            );
            assert!(!entry.modalities.is_empty(), "{}", entry.key);
            assert!(seen.insert((entry.family, entry.key)), "{}", entry.key);
            match entry.schema {
                ControlSchema::StringEnum { allowed } => assert_ne!(allowed, [] as [&str; 0]),
                ControlSchema::IntegerEnum { allowed } => assert_ne!(allowed, [] as [i64; 0]),
                ControlSchema::Integer { minimum, maximum } => assert!(minimum <= maximum),
                ControlSchema::Number { minimum, maximum } => assert!(minimum <= maximum),
                ControlSchema::Boolean
                | ControlSchema::UnboundedInteger
                | ControlSchema::FrameIndices => {}
            }
        }
        let creative_families: BTreeSet<_> =
            CREATIVE_CONTROLS.iter().map(|entry| entry.family).collect();
        let operation_families: BTreeSet<_> = OPERATION_CONTROLS
            .iter()
            .map(|entry| entry.family)
            .collect();
        assert!(creative_families.is_disjoint(&operation_families));
        assert_eq!(
            operation_keys("seedance-2.5"),
            vec![
                "codec",
                "return_last_frame",
                "bitrate_mode",
                "task",
                "output_format",
                "draft",
                "seed"
            ]
        );
        assert_eq!(
            operation_keys("seedance-2.0-mini"),
            vec!["codec", "return_last_frame"]
        );
        assert_eq!(operation_keys("flux-3"), vec!["frame_indices"]);
        assert_eq!(operation_keys("unknown-family"), [] as [&str; 0]);
    }

    #[test]
    fn creative_wrong_modality_error_names_available_modalities() {
        let error = validate_video_model_options(
            "ltx-2.3",
            GenerationModality::Text,
            &json!({"image_strength": 0.5}),
        )
        .unwrap_err();
        let rendered = error.to_string();
        assert!(rendered.contains("only image"), "{rendered}");
        assert!(rendered.contains("ltx-2.3"), "{rendered}");

        let error = validate_video_model_options(
            "kling-v3",
            GenerationModality::Text,
            &json!({"end_user_id": "x"}),
        )
        .unwrap_err();
        let rendered = error.to_string();
        assert!(rendered.contains("Available: cfg_scale."), "{rendered}");

        let error = validate_video_model_options(
            "not-a-family",
            GenerationModality::Text,
            &json!({"anything": 1}),
        )
        .unwrap_err();
        assert!(error.to_string().contains("Available: none."));
    }

    #[test]
    fn visual_option_combinations() {
        let cases = [
            // (family, options, modality, duration, resolution, end_image, valid)
            (
                "luma-ray-3.2",
                json!({"loop": true}),
                GenerationModality::Text,
                Some(5),
                Some("720p"),
                false,
                true,
            ),
            (
                "luma-ray-3.2",
                json!({"loop": true}),
                GenerationModality::Image,
                Some(5),
                Some("720p"),
                true,
                false,
            ),
            (
                "luma-ray-3.2",
                json!({"loop": true, "hdr": true}),
                GenerationModality::Text,
                Some(5),
                Some("720p"),
                false,
                false,
            ),
            (
                "luma-ray-3.2",
                json!({"hdr": true}),
                GenerationModality::Text,
                Some(10),
                Some("1080p"),
                false,
                false,
            ),
            (
                "luma-ray-3.2",
                json!({"hdr": true}),
                GenerationModality::Image,
                Some(10),
                Some("1080p"),
                false,
                true,
            ),
            (
                "happy-wan-prime",
                json!({"hdr": true}),
                GenerationModality::Text,
                Some(5),
                Some("1080p"),
                false,
                false,
            ),
            (
                "happy-wan-prime",
                json!({"hdr": true}),
                GenerationModality::Text,
                Some(5),
                Some("4k"),
                false,
                true,
            ),
            (
                "happy-wan-prime",
                json!({"hdr": true}),
                GenerationModality::Text,
                Some(5),
                Some("2160p"),
                false,
                true,
            ),
            (
                "ltx-2.3",
                json!({"end_image_strength": 0.5}),
                GenerationModality::Image,
                Some(5),
                Some("720p"),
                false,
                false,
            ),
            (
                "ltx-2.3",
                json!({"end_image_strength": 0.5}),
                GenerationModality::Image,
                Some(5),
                Some("720p"),
                true,
                true,
            ),
        ];
        for (family, options, modality, duration, resolution, end_image, valid) in cases {
            let result = resolve_creative_controls(
                family, modality, &options, duration, resolution, end_image,
            );
            if valid {
                assert_eq!(
                    validated_map(&result.unwrap()),
                    options,
                    "{family} {modality:?}"
                );
            } else {
                let error = result.unwrap_err();
                assert!(
                    matches!(&error, HermesError::Validation(_)),
                    "{family}: {error:?}"
                );
            }
        }
    }

    #[test]
    fn resolve_visual_options_defaults_unset_resolution_to_720p() {
        // Upstream controls.visual_options forwards `resolution or "720p"`.
        for resolution in [None, Some("")] {
            for modality in [GenerationModality::Image, GenerationModality::Text] {
                let resolved = resolve_visual_options(
                    "luma-ray-3.2",
                    modality,
                    &json!({"hdr": true}),
                    Some(5),
                    resolution,
                    false,
                )
                .unwrap_or_else(|error| panic!("{resolution:?} {modality:?}: {error}"));
                assert_eq!(validated_map(&resolved), json!({"hdr": true}));
            }
        }

        // The inner creative contract still receives the resolution verbatim.
        let error = resolve_creative_controls(
            "luma-ray-3.2",
            GenerationModality::Image,
            &json!({"hdr": true}),
            Some(5),
            None,
            false,
        )
        .unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");

        // Explicit invalid resolutions are forwarded unchanged and fail closed.
        for resolution in ["480p", "4k"] {
            let error = resolve_visual_options(
                "luma-ray-3.2",
                GenerationModality::Image,
                &json!({"hdr": true}),
                Some(5),
                Some(resolution),
                false,
            )
            .unwrap_err();
            assert!(
                matches!(&error, HermesError::Validation(_)),
                "{resolution}: {error:?}"
            );
        }
        let error = resolve_visual_options(
            "luma-ray-3.2",
            GenerationModality::Text,
            &json!({"hdr": true}),
            Some(10),
            Some("1080p"),
            false,
        )
        .unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");

        // Defaulting resolution does not bypass the ten-second text HDR rule.
        let error = resolve_visual_options(
            "luma-ray-3.2",
            GenerationModality::Text,
            &json!({"hdr": true}),
            Some(10),
            None,
            false,
        )
        .unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");

        // Explicit valid non-default resolutions remain intact instead of 720p.
        let resolved = resolve_visual_options(
            "happy-wan-prime",
            GenerationModality::Image,
            &json!({"hdr": true}),
            Some(10),
            Some("4k"),
            false,
        )
        .unwrap();
        assert_eq!(validated_map(&resolved), json!({"hdr": true}));
        let error = resolve_visual_options(
            "happy-wan-prime",
            GenerationModality::Image,
            &json!({"hdr": true}),
            Some(5),
            Some("1080p"),
            false,
        )
        .unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");
        let resolved = resolve_visual_options(
            "luma-ray-3.2",
            GenerationModality::Image,
            &json!({"hdr": true}),
            Some(10),
            Some("1080p"),
            false,
        )
        .unwrap();
        assert_eq!(validated_map(&resolved), json!({"hdr": true}));
    }

    #[test]
    fn seedance_edit_is_explicit_and_cannot_degrade_to_generation() {
        let edit_references = references(&["object.png"], &["source.mp4"]);
        let requested = json!({"task": "editing", "return_last_frame": true, "codec": "H265"});
        let error = validate_operation_settings(
            "seedance-2.5",
            &requested,
            &edit_references,
            Some(10),
            None,
            None,
        )
        .unwrap_err();
        assert!(error.to_string().contains("duration"), "{error}");
        let error = validate_operation_settings(
            "seedance-2.5",
            &json!({"draft": true}),
            &ReferenceInputs::default(),
            None,
            Some("4k"),
            None,
        )
        .unwrap_err();
        assert!(error.to_string().contains("480p"), "{error}");

        let options = validate_operation_settings(
            "seedance-2.5",
            &requested,
            &edit_references,
            None,
            None,
            None,
        )
        .unwrap();
        let mut payload = Map::new();
        payload.insert("aspect_ratio".to_owned(), json!("16:9"));
        payload.insert("resolution".to_owned(), json!("4k"));
        apply_operation_settings(&mut payload, &options);
        assert_eq!(
            Value::Object(payload),
            json!({
                "task": "editing",
                "return_last_frame": true,
                "codec": "H265",
                "duration": "auto",
                "aspect_ratio": "auto",
                "resolution": "4k",
            })
        );

        let failures = [
            (
                "seedance-2.5",
                requested.clone(),
                references(&["object.png"], &[]),
                None,
            ),
            (
                "seedance-2.0",
                requested.clone(),
                edit_references.clone(),
                None,
            ),
            (
                "seedance-2.5",
                json!({"draft": 1}),
                edit_references.clone(),
                None,
            ),
            (
                "seedance-2.5",
                json!({"video_urls": []}),
                edit_references.clone(),
                None,
            ),
        ];
        for (family, options, inputs, duration) in failures {
            let error =
                validate_operation_settings(family, &options, &inputs, duration, None, None)
                    .unwrap_err();
            assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");
        }
    }

    #[test]
    fn flux_preserves_keyframe_pairs_and_refuses_ambiguous_timing() {
        let inputs = references(&["last", "first"], &[]);
        let options = validate_operation_settings(
            "flux-3",
            &json!({"frame_indices": [120, 0]}),
            &inputs,
            Some(5),
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            operation_keyframes(&inputs, &options).unwrap(),
            json!({
                "keyframes": [
                    {"frame_index": 120, "image_url": "last"},
                    {"frame_index": 0, "image_url": "first"},
                ]
            })
        );
        for indices in [
            json!([0]),
            json!([0, 0]),
            json!([0, 121]),
            json!([-1, 0]),
            json!([false, 1]),
            json!([1.0, 2]),
            Value::Null,
        ] {
            let options = json!({"frame_indices": indices});
            let error =
                validate_operation_settings("flux-3", &options, &inputs, Some(5), None, None)
                    .unwrap_err();
            assert!(
                matches!(&error, HermesError::Validation(_)),
                "{options}: {error:?}"
            );
        }
        for duration in [None, Some(4), Some(21)] {
            let error = validate_operation_settings(
                "flux-3",
                &json!({"frame_indices": [0, 1]}),
                &inputs,
                duration,
                None,
                None,
            )
            .unwrap_err();
            assert!(
                error.to_string().contains("duration"),
                "{duration:?}: {error}"
            );
        }
    }

    #[test]
    fn flux_refuses_unused_reference_inputs() {
        let inputs = references(&["first"], &[]);
        let error = validate_operation_settings("flux-3", &json!({}), &inputs, Some(5), None, None)
            .unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");
        let error = validate_operation_settings(
            "flux-3",
            &json!({"frame_indices": [0]}),
            &ReferenceInputs::default(),
            Some(5),
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");
        let options = validate_operation_settings(
            "flux-3",
            &Value::Null,
            &ReferenceInputs::default(),
            None,
            None,
            None,
        )
        .unwrap();
        assert!(options.is_empty());
    }

    #[test]
    fn seedance_task_and_seed_require_reference_inputs() {
        for options in [json!({"task": "reference"}), json!({"seed": 42})] {
            let error = validate_operation_settings(
                "seedance-2.5",
                &options,
                &ReferenceInputs::default(),
                None,
                None,
                None,
            )
            .unwrap_err();
            assert!(
                error.to_string().contains("require reference inputs"),
                "{error}"
            );
        }
        let options = validate_operation_settings(
            "seedance-2.5",
            &json!({"seed": 42}),
            &references(&["object.png"], &[]),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(validated_map(&options), json!({"seed": 42}));
    }

    #[test]
    fn seedance_editing_aspect_and_extension_rules() {
        let edit_references = references(&["object.png"], &["source.mp4"]);
        let error = validate_operation_settings(
            "seedance-2.5",
            &json!({"task": "editing"}),
            &edit_references,
            None,
            None,
            Some("16:9"),
        )
        .unwrap_err();
        assert!(error.to_string().contains("aspect_ratio"), "{error}");
        let options = validate_operation_settings(
            "seedance-2.5",
            &json!({"task": "editing"}),
            &edit_references,
            None,
            None,
            Some("auto"),
        )
        .unwrap();
        assert_eq!(validated_map(&options), json!({"task": "editing"}));
        let error = validate_operation_settings(
            "seedance-2.5",
            &json!({"task": "extension"}),
            &references(&["object.png"], &[]),
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("reference_video_urls"),
            "{error}"
        );
        let options = validate_operation_settings(
            "seedance-2.5",
            &json!({"task": "extension"}),
            &edit_references,
            None,
            Some("1080p"),
            None,
        )
        .unwrap();
        let mut payload = Map::new();
        apply_operation_settings(&mut payload, &options);
        assert_eq!(
            Value::Object(payload),
            json!({"task": "extension", "aspect_ratio": "auto"})
        );
    }

    #[test]
    fn seedance_draft_pins_480p_on_apply() {
        let options = validate_operation_settings(
            "seedance-2.5",
            &json!({"draft": true}),
            &references(&["object.png"], &[]),
            None,
            Some("480p"),
            None,
        )
        .unwrap();
        let mut payload = Map::new();
        payload.insert("resolution".to_owned(), json!("4k"));
        apply_operation_settings(&mut payload, &options);
        assert_eq!(
            Value::Object(payload),
            json!({"draft": true, "resolution": "480p"})
        );
    }

    #[test]
    fn seedance_codec_bitrate_and_mini_variants() {
        let options = validate_operation_settings(
            "seedance-2.0",
            &json!({"codec": "H265", "bitrate_mode": "high", "return_last_frame": true}),
            &ReferenceInputs::default(),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            validated_map(&options),
            json!({"codec": "H265", "bitrate_mode": "high", "return_last_frame": true})
        );
        let error = validate_operation_settings(
            "seedance-2.0-mini",
            &json!({"bitrate_mode": "high"}),
            &ReferenceInputs::default(),
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(error.to_string().contains("seedance-2.0-mini"), "{error}");
        let options = validate_operation_settings(
            "seedance-2.0-mini",
            &json!({"codec": "auto"}),
            &ReferenceInputs::default(),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(validated_map(&options), json!({"codec": "auto"}));
    }

    #[test]
    fn model_option_bounds_fail_closed() {
        let mut many = Map::new();
        for index in 0..=MAX_MODEL_OPTION_ENTRIES {
            many.insert(format!("key{index}"), json!(true));
        }
        let error = validate_video_model_options(
            "kling-v3",
            GenerationModality::Text,
            &Value::Object(many),
        )
        .unwrap_err();
        assert!(error.to_string().contains("entries"), "{error}");

        let mut long_key = Map::new();
        long_key.insert("x".repeat(MAX_OPTION_KEY_CHARS + 1), json!(true));
        let error = validate_video_model_options(
            "kling-v3",
            GenerationModality::Text,
            &Value::Object(long_key),
        )
        .unwrap_err();
        assert!(error.to_string().contains("characters"), "{error}");

        let mut control_key = Map::new();
        control_key.insert("bad\u{0007}key".to_owned(), json!(true));
        let error = validate_video_model_options(
            "kling-v3",
            GenerationModality::Text,
            &Value::Object(control_key),
        )
        .unwrap_err();
        assert!(error.to_string().contains("control characters"), "{error}");
    }

    #[test]
    fn reference_inputs_are_bounded() {
        let url = "https://cdn.example.invalid/a.mp4";
        let urls = vec![url; MAX_REFERENCE_INPUTS_PER_KIND];
        assert!(ReferenceInputs::try_new(&[], &urls, &[]).is_ok());
        let mut too_many = urls.clone();
        too_many.push(url);
        let error = ReferenceInputs::try_new(&[], &too_many, &[]).unwrap_err();
        assert!(error.to_string().contains("at most"), "{error}");

        let error = ReferenceInputs::try_new(&[""], &[], &[]).unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");
        let error = ReferenceInputs::try_new(&["bad\u{0000}url"], &[], &[]).unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");
        let long_url =
            "https://cdn.example.invalid/".to_owned() + &"a".repeat(MAX_REFERENCE_URL_CHARS);
        let error = ReferenceInputs::try_new(&[&long_url], &[], &[]).unwrap_err();
        assert!(error.to_string().contains("characters"), "{error}");
        assert!(ReferenceInputs::try_new(&[], &[], &["speech.wav"]).is_ok());
        assert!(ReferenceInputs::default().is_empty());
        let inputs = references(&["a.png"], &["b.mp4"]);
        assert!(!inputs.is_empty());
        assert!(inputs.has_video());
        assert_eq!(inputs.image_urls(), ["a.png"]);
        assert_eq!(inputs.video_urls(), ["b.mp4"]);
        assert_eq!(inputs.audio_urls(), [] as [String; 0]);
    }

    #[test]
    fn unknown_modality_name_fails_closed() {
        for (name, expected) in [
            ("avatar", GenerationModality::Avatar),
            ("image", GenerationModality::Image),
            ("reference", GenerationModality::Reference),
            ("text", GenerationModality::Text),
        ] {
            assert_eq!(GenerationModality::from_name(name), Some(expected));
        }
        assert_eq!(GenerationModality::from_name("bogus"), None);
        assert_eq!(GenerationModality::from_name(""), None);
        assert_eq!(GenerationModality::Avatar.as_str(), "avatar");
    }

    #[test]
    fn integer_and_finiteness_handling_is_exact() {
        assert_eq!(number_as_integer(&json!(16.0)), Some(16));
        assert_eq!(number_as_integer(&json!(2.5)), None);
        assert_eq!(number_as_integer(&json!(1e3)), Some(1000));
        assert_eq!(number_as_integer(&json!(true)), None);
        assert_eq!(number_as_integer(&json!(1e300)), None);
        assert_eq!(literal_integer(&json!(120)), Some(120));
        assert_eq!(literal_integer(&json!(120.0)), None);
        assert_eq!(literal_integer(&json!(false)), None);
        // JSON numbers structurally cannot hold NaN or infinities.
        assert_eq!(
            serde_json::Number::from_f64(f64::NAN),
            Option::<serde_json::Number>::None
        );
        assert_eq!(
            serde_json::Number::from_f64(f64::INFINITY),
            Option::<serde_json::Number>::None
        );
        let error = validate_video_model_options(
            "wan-2.2",
            GenerationModality::Text,
            &json!({"frames_per_second": 1e300}),
        )
        .unwrap_err();
        assert!(error.to_string().contains("integer"), "{error}");
        let error = validate_video_model_options(
            "kling-v3",
            GenerationModality::Text,
            &json!({"cfg_scale": 1e300}),
        )
        .unwrap_err();
        assert!(error.to_string().contains("between 0 and 1"), "{error}");
    }

    #[test]
    fn keyframes_reject_mismatches_and_missing_positions() {
        let inputs = references(&["first"], &[]);
        let error = operation_keyframes(&inputs, &BTreeMap::new()).unwrap_err();
        assert!(error.to_string().contains("frame_indices"), "{error}");
        let error = operation_keyframes(
            &inputs,
            &BTreeMap::from([("frame_indices".to_owned(), json!([0, 24]))]),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("one position per reference image"),
            "{error}"
        );
    }
}
