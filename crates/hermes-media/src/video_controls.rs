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
    OperationControlEntry {
        family: "seedance-2.6",
        key: "codec",
        schema: CODEC,
    },
    OperationControlEntry {
        family: "seedance-2.6",
        key: "return_last_frame",
        schema: ControlSchema::Boolean,
    },
    OperationControlEntry {
        family: "seedance-2.6",
        key: "bitrate_mode",
        schema: BITRATE_MODE,
    },
    OperationControlEntry {
        family: "seedance-2.6",
        key: "task",
        schema: TASK,
    },
    OperationControlEntry {
        family: "seedance-2.6",
        key: "output_format",
        schema: OUTPUT_FORMAT,
    },
    OperationControlEntry {
        family: "seedance-2.6",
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

// ---------------------------------------------------------------------------
// Catalogued families and the single strict-settings path
// ---------------------------------------------------------------------------

/// Standard aspect ratios offered by the catalogued video families.
pub const SIX_ASPECT_RATIOS: &[&str] = &["16:9", "4:3", "1:1", "3:4", "9:16", "21:9"];

/// Aspect ratios that additionally accept `auto`.
const ASPECT_RATIOS_WITH_AUTO: &[&str] = &["auto", "16:9", "4:3", "1:1", "3:4", "9:16", "21:9"];

/// Endpoint segments that name a text or image generation leaf.
const MODALITY_LEAVES: &[&str] = &["text-to-video", "image-to-video"];

/// No `model_options` keys hidden beside an input.
const NO_DROP_KEYS: &[&str] = &[];

/// A start image already decides the framing.
const DROP_ASPECT_RATIO: &[&str] = &["aspect_ratio"];

/// No fixed duration set.
const NO_DURATION_ENUM: &[i64] = &[];

/// No prompt limit beyond the shared generation cap.
const NO_PROMPT_LIMITS: &[(&str, usize)] = &[];

/// Seedance 2.5 keeps the 480p draft tier; Seedance 2.6 has no 480p tier.
const SEEDANCE_25_RESOLUTIONS: &[&str] = &["480p", "720p", "1080p", "4k"];
const SEEDANCE_26_RESOLUTIONS: &[&str] = &["720p", "1080p", "4k"];

/// Muse Video 2 renders at 720p only.
const MUSE_2_RESOLUTIONS: &[&str] = &["720p"];

/// Accepted resolution spellings mapped to their tier.
const RESOLUTION_ALIASES_2160P: &[(&str, &str)] = &[("2160p", "4k")];

/// Muse Video 2 prompt bounds per modality.
const MUSE_2_PROMPT_LIMITS: &[(&str, usize)] =
    &[("image", 31_964), ("reference", 32_000), ("text", 32_000)];

/// Reference inputs one endpoint accepts, with that endpoint's limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReferenceSpec {
    /// Endpoint that image, video, and audio references run on.
    pub endpoint: &'static str,
    /// Endpoint that takes over when the job carries a reference video.
    pub video_endpoint: Option<&'static str>,
    /// Maximum reference images.
    pub max_images: usize,
    /// Maximum reference videos.
    pub max_videos: usize,
    /// Maximum reference audio clips.
    pub max_audios: usize,
    /// Cap on images, videos, and audio together.
    pub max_total: Option<usize>,
    /// Whether the reference endpoint takes a `seed`.
    pub takes_seed: bool,
    /// Resolution tiers the reference endpoint offers, when they differ.
    pub resolutions: Option<&'static [&'static str]>,
}

/// One catalogued family's endpoints and settings contract.
///
/// The catalog is data only: every decision derived from it is made by the
/// functions below, so a family is described once and judged the same way
/// wherever a job is assembled.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug)]
pub struct VideoFamily {
    /// Stable identifier callers select the family by.
    pub id: &'static str,
    /// Text-to-video endpoint.
    pub text_endpoint: Option<&'static str>,
    /// Image-to-video endpoint.
    pub image_endpoint: Option<&'static str>,
    /// Aspect ratios the family accepts; may include `auto`.
    pub aspect_ratios: &'static [&'static str],
    /// Keys an accompanying input already decides.
    pub image_drop_keys: &'static [&'static str],
    /// Resolution tiers the family accepts.
    pub resolutions: &'static [&'static str],
    /// Accepted resolution spellings mapped to their tier.
    pub resolution_aliases: &'static [(&'static str, &'static str)],
    /// Shortest accepted duration in whole seconds.
    pub duration_min: i64,
    /// Longest accepted duration in whole seconds.
    pub duration_max: i64,
    /// Durations the endpoint offers when it takes only a fixed set.
    pub duration_enum: &'static [i64],
    /// Whether the endpoint takes an `audio` flag.
    pub audio: bool,
    /// Whether the endpoint always generates audio.
    pub audio_native: bool,
    /// Whether the endpoint takes `negative_prompt`.
    pub negative: bool,
    /// Whether the endpoint takes `seed`.
    pub seed: bool,
    /// Whether the endpoint takes an `upscale` flag.
    pub upscale: bool,
    /// Whether the image endpoint takes an end frame.
    pub end_image: bool,
    /// Whether an omitted aspect ratio is left to the input instead of 16:9.
    pub aspect_follows_input: bool,
    /// Whether a duration is judged instead of rounded or clamped.
    pub strict_duration: bool,
    /// Whether every other control is judged instead of dropped.
    pub strict_controls: bool,
    /// Prompt character limits keyed by modality name.
    pub prompt_limits: &'static [(&'static str, usize)],
    /// Reference endpoint contract, when the family takes references.
    pub reference: Option<ReferenceSpec>,
}

impl VideoFamily {
    /// Every declared endpoint, generation leaves first.
    fn endpoints(&self) -> Vec<&'static str> {
        let mut endpoints: Vec<&'static str> = [self.text_endpoint, self.image_endpoint]
            .into_iter()
            .flatten()
            .collect();
        if let Some(spec) = self.reference {
            endpoints.push(spec.endpoint);
            if let Some(video) = spec.video_endpoint {
                endpoints.push(video);
            }
        }
        endpoints
    }

    /// Whether the family offers `seconds` as a duration.
    fn offers_duration(&self, seconds: i64) -> bool {
        if self.duration_enum.is_empty() {
            (self.duration_min..=self.duration_max).contains(&seconds)
        } else {
            self.duration_enum.contains(&seconds)
        }
    }

    /// The tier an accepted resolution spelling names.
    fn resolution_tier(&self, resolution: Option<&str>) -> Option<String> {
        let resolution = resolution?;
        let lowered = resolution.to_lowercase();
        Some(
            self.resolution_aliases
                .iter()
                .find(|(alias, _)| *alias == lowered.as_str())
                .map_or_else(|| resolution.to_owned(), |(_, tier)| (*tier).to_owned()),
        )
    }

    /// Prompt character limit for one modality, when the family has one.
    fn prompt_limit(&self, modality: GenerationModality) -> Option<usize> {
        self.prompt_limits
            .iter()
            .find(|(name, _)| *name == modality.as_str())
            .map(|(_, limit)| *limit)
    }
}

/// Catalogued families, sorted by identifier so every derived view is stable.
const VIDEO_FAMILIES: &[VideoFamily] = &[
    VideoFamily {
        id: "muse-video-2",
        text_endpoint: Some("meta/muse-video-2/text-to-video"),
        image_endpoint: Some("meta/muse-video-2/image-to-video"),
        aspect_ratios: SIX_ASPECT_RATIOS,
        image_drop_keys: NO_DROP_KEYS,
        resolutions: MUSE_2_RESOLUTIONS,
        resolution_aliases: &[],
        duration_min: 4,
        duration_max: 30,
        duration_enum: NO_DURATION_ENUM,
        audio: false,
        audio_native: true,
        negative: false,
        seed: false,
        upscale: true,
        end_image: false,
        aspect_follows_input: true,
        strict_duration: true,
        strict_controls: true,
        prompt_limits: MUSE_2_PROMPT_LIMITS,
        reference: Some(ReferenceSpec {
            endpoint: "meta/muse-video-2/reference-to-video",
            video_endpoint: Some("meta/muse-video-2/video-to-video"),
            max_images: 20,
            max_videos: 5,
            max_audios: 5,
            max_total: None,
            takes_seed: false,
            resolutions: None,
        }),
    },
    VideoFamily {
        id: "seedance-2.5",
        text_endpoint: Some("bytedance/seedance-2.5/text-to-video"),
        image_endpoint: Some("bytedance/seedance-2.5/image-to-video"),
        aspect_ratios: SIX_ASPECT_RATIOS,
        image_drop_keys: DROP_ASPECT_RATIO,
        resolutions: SEEDANCE_25_RESOLUTIONS,
        resolution_aliases: &[],
        duration_min: 4,
        duration_max: 30,
        duration_enum: NO_DURATION_ENUM,
        audio: true,
        audio_native: false,
        negative: false,
        seed: false,
        upscale: true,
        end_image: true,
        aspect_follows_input: false,
        strict_duration: false,
        strict_controls: false,
        prompt_limits: NO_PROMPT_LIMITS,
        reference: Some(ReferenceSpec {
            endpoint: "bytedance/seedance-2.5/reference-to-video",
            video_endpoint: None,
            max_images: 30,
            max_videos: 10,
            max_audios: 10,
            max_total: Some(50),
            takes_seed: true,
            resolutions: Some(SEEDANCE_25_RESOLUTIONS),
        }),
    },
    VideoFamily {
        id: "seedance-2.6",
        text_endpoint: Some("bytedance/seedance-2.6/text-to-video"),
        image_endpoint: Some("bytedance/seedance-2.6/image-to-video"),
        aspect_ratios: ASPECT_RATIOS_WITH_AUTO,
        image_drop_keys: DROP_ASPECT_RATIO,
        resolutions: SEEDANCE_26_RESOLUTIONS,
        resolution_aliases: RESOLUTION_ALIASES_2160P,
        duration_min: 4,
        duration_max: 30,
        duration_enum: NO_DURATION_ENUM,
        audio: true,
        audio_native: false,
        negative: false,
        seed: false,
        upscale: true,
        end_image: true,
        aspect_follows_input: true,
        strict_duration: true,
        strict_controls: true,
        prompt_limits: NO_PROMPT_LIMITS,
        reference: Some(ReferenceSpec {
            endpoint: "bytedance/seedance-2.6/reference-to-video",
            video_endpoint: None,
            max_images: 30,
            max_videos: 10,
            max_audios: 10,
            max_total: Some(50),
            takes_seed: true,
            resolutions: Some(SEEDANCE_26_RESOLUTIONS),
        }),
    },
];

/// Every catalogued family, sorted by identifier.
pub const fn video_families() -> &'static [VideoFamily] {
    VIDEO_FAMILIES
}

/// The catalogued family with this identifier.
pub fn video_family(family_id: &str) -> Option<&'static VideoFamily> {
    VIDEO_FAMILIES.iter().find(|family| family.id == family_id)
}

/// Resolve a model selection to a catalogued family identifier.
///
/// Accepted forms, tried in order: a family identifier (`seedance-2.6`), a
/// declared endpoint including a reference one
/// (`bytedance/seedance-2.6/text-to-video`), `<vendor>/<family identifier>`
/// (`bytedance/seedance-2.6`), then an endpoint stem whose next segment is a
/// modality leaf when exactly one family owns it. Surrounding whitespace and
/// trailing slashes are ignored; no other segment scanning happens, so a
/// mistyped leaf can never select a family.
pub fn normalize_video_family(selection: &str) -> Option<&'static str> {
    let selection = selection.trim().trim_end_matches('/');
    if selection.is_empty() {
        return None;
    }
    if let Some(family) = video_family(selection) {
        return Some(family.id);
    }
    if let Some(family) = VIDEO_FAMILIES
        .iter()
        .find(|family| family.endpoints().contains(&selection))
    {
        return Some(family.id);
    }
    let (vendor, bare) = selection.split_once('/').unwrap_or(("", selection));
    if !vendor.is_empty()
        && let Some(family) = video_family(bare)
        && owned_by_vendor(family, vendor)
    {
        return Some(family.id);
    }
    let mut hits = VIDEO_FAMILIES
        .iter()
        .filter(|family| {
            family
                .endpoints()
                .iter()
                .any(|endpoint| modality_leaf_after(endpoint, selection).is_some())
        })
        .map(|family| family.id);
    let first = hits.next()?;
    if hits.next().is_some() {
        None
    } else {
        Some(first)
    }
}

/// Whether any endpoint the family declares lives under this vendor segment.
fn owned_by_vendor(family: &VideoFamily, vendor: &str) -> bool {
    family.endpoints().iter().any(|endpoint| {
        endpoint
            .split_once('/')
            .is_some_and(|(prefix, _)| prefix == vendor)
    })
}

/// The modality leaf an endpoint places directly after `stem`, if any.
fn modality_leaf_after<'a>(endpoint: &'a str, stem: &str) -> Option<&'a str> {
    endpoint
        .strip_prefix(stem)?
        .strip_prefix('/')?
        .split('/')
        .next()
        .filter(|leaf| MODALITY_LEAVES.contains(leaf))
}

/// Catalogued families whose reference jobs run on `endpoint`.
pub fn families_at(endpoint: &str) -> Vec<&'static str> {
    VIDEO_FAMILIES
        .iter()
        .filter(|family| {
            family.reference.is_some_and(|spec| {
                spec.endpoint == endpoint
                    || spec.video_endpoint.is_some_and(|video| video == endpoint)
            })
        })
        .map(|family| family.id)
        .collect()
}

/// The endpoint a reference job runs on.
///
/// A family whose reference clips have their own endpoint runs there; every
/// other family keeps its single reference endpoint.
pub fn reference_endpoint(family_id: &str, has_video_references: bool) -> Option<&'static str> {
    let spec = video_family(family_id)?.reference?;
    if has_video_references {
        Some(spec.video_endpoint.unwrap_or(spec.endpoint))
    } else {
        Some(spec.endpoint)
    }
}

/// The family's contract as seen on its reference endpoint.
///
/// Reference endpoint overrides are applied and i2v-only keys dropped, so a
/// reference job is judged by the endpoint it actually runs on.
pub fn reference_family(family_id: &str) -> Option<VideoFamily> {
    let family = video_family(family_id)?;
    let spec = family.reference?;
    Some(VideoFamily {
        resolutions: spec.resolutions.unwrap_or(family.resolutions),
        seed: spec.takes_seed,
        image_drop_keys: NO_DROP_KEYS,
        ..*family
    })
}

/// Read an integral setting without loss.
///
/// A missing or JSON-null value is omitted. An integer, an integral float, or
/// a string of at most 18 digits with an optional sign is its value; anything
/// else (`4.5`, `"4.5"`, a blank string, a boolean, or text) is refused.
pub fn whole_number(name: &str, value: Option<&Value>) -> HermesResult<Option<i64>> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let parsed = match value {
        Value::Number(_) => number_as_integer(value),
        Value::String(text) => whole_number_text(text),
        _ => None,
    };
    parsed.map(Some).ok_or_else(|| {
        HermesError::Validation(format!(
            "{name} must be a whole number, not {value}. Omit it for the endpoint default."
        ))
    })
}

/// Parse a signed whole-number string of at most 18 digits.
fn whole_number_text(text: &str) -> Option<i64> {
    let trimmed = text.trim();
    let digits = trimmed
        .strip_prefix('+')
        .or_else(|| trimmed.strip_prefix('-'))
        .unwrap_or(trimmed);
    if digits.is_empty() || digits.len() > 18 || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    trimmed.parse::<i64>().ok()
}

/// The duration a job runs, judged for a `strict_duration` family.
///
/// A whole number the endpoint offers is returned, an omitted value stays
/// omitted, and anything else is refused instead of rounded or clamped. A
/// family without `strict_duration` is not judged here and returns `None`,
/// which leaves its existing duration handling in place.
pub fn checked_duration(
    family: &VideoFamily,
    duration: Option<&Value>,
) -> HermesResult<Option<i64>> {
    if !family.strict_duration {
        return Ok(None);
    }
    let seconds = whole_number("duration", duration)?;
    if let Some(seconds) = seconds
        && !family.offers_duration(seconds)
    {
        let offered = if family.duration_enum.is_empty() {
            format!("{} to {}", family.duration_min, family.duration_max)
        } else {
            let values = family
                .duration_enum
                .iter()
                .map(std::string::ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            format!("one of {values}")
        };
        return Err(HermesError::Validation(format!(
            "{} takes a duration of {offered} seconds, not {seconds}.",
            family.id
        )));
    }
    Ok(seconds)
}

/// Raw settings one job was asked to run with.
///
/// Every setting is optional; only an absent or JSON-null value is omitted, so
/// a blank string is judged rather than read as a default.
pub struct StrictSettings<'a> {
    /// Family contract of the endpoint the job runs on.
    pub family: &'a VideoFamily,
    /// Generation modality the job runs in.
    pub modality: GenerationModality,
    /// Prompt text.
    pub prompt: &'a str,
    /// Requested aspect ratio.
    pub aspect_ratio: Option<&'a str>,
    /// Requested resolution.
    pub resolution: Option<&'a str>,
    /// Requested negative prompt.
    pub negative_prompt: Option<&'a str>,
    /// Requested `audio` flag as supplied.
    pub audio: Option<&'a Value>,
    /// Requested seed as supplied.
    pub seed: Option<&'a Value>,
    /// Requested `upscale` flag as supplied.
    pub upscale: Option<&'a Value>,
    /// Caller-supplied `model_options` object.
    pub model_options: &'a Map<String, Value>,
}

/// Why a family that opted in cannot run these settings exactly as given.
///
/// `None` means it can, or that the family did not opt into strict controls.
/// The checks run in a fixed order so the first unsupported setting is always
/// the one reported.
pub fn strict_error(settings: &StrictSettings<'_>) -> Option<String> {
    let family = settings.family;
    let aspects = family.aspect_ratios;
    if family.aspect_follows_input
        && let Some(requested) = settings.aspect_ratio
    {
        let image_sets_it = settings.modality == GenerationModality::Image
            && family.image_drop_keys.contains(&"aspect_ratio");
        if image_sets_it && !(requested == "auto" && aspects.contains(&"auto")) {
            return Some(format!(
                "{} follows the start image's framing. Leave aspect_ratio out when passing image_url.",
                family.id
            ));
        }
        if requested.trim().is_empty() {
            return Some(format!(
                "{}: aspect_ratio is blank. Leave it out for the default.",
                family.id
            ));
        }
    }
    if !family.strict_controls {
        return None;
    }
    let tier = family.resolution_tier(settings.resolution);
    for (name, value, choices) in [
        ("resolution", tier.as_deref(), family.resolutions),
        ("aspect_ratio", settings.aspect_ratio, aspects),
    ] {
        if let Some(value) = value
            && !choices.contains(&value)
        {
            return Some(format!(
                "{} takes {name} {}, not '{value}'.",
                family.id,
                choices.join(", ")
            ));
        }
    }
    if settings
        .negative_prompt
        .is_some_and(|text| !text.is_empty())
        && !family.negative
    {
        return Some(format!(
            "{} does not take negative_prompt. Leave it out.",
            family.id
        ));
    }
    if let Some(seed) = settings.seed
        && let Some(issue) = seed_error(family, seed, settings.model_options)
    {
        return Some(issue);
    }
    if let Some(audio) = settings.audio
        && audio != &Value::Bool(true)
        && family.audio_native
        && !family.audio
    {
        return Some(format!(
            "{} always generates audio and cannot turn it off. Leave audio out.",
            family.id
        ));
    }
    for (name, value) in [("audio", settings.audio), ("upscale", settings.upscale)] {
        if let Some(value) = value
            && !value.is_boolean()
        {
            return Some(format!(
                "{}: {name} must be true or false, not {value}.",
                family.id
            ));
        }
    }
    if let Some(limit) = family.prompt_limit(settings.modality) {
        let characters = settings.prompt.chars().count();
        if characters > limit {
            return Some(format!(
                "{} takes a prompt of at most {limit} characters here; this one has {characters}.",
                family.id
            ));
        }
    }
    None
}

/// Refuse an unsupported seed, naming where it would have to live.
fn seed_error(
    family: &VideoFamily,
    seed: &Value,
    model_options: &Map<String, Value>,
) -> Option<String> {
    if !family.seed {
        let takes = if operation_keys(family.id).contains(&"seed") {
            "takes seed only with reference inputs"
        } else {
            "does not take seed"
        };
        return Some(format!("{} {takes}. Leave it out.", family.id));
    }
    let number = match whole_number("seed", Some(seed)) {
        Ok(Some(number)) => number,
        Ok(None) => return None,
        Err(error) => return Some(format!("{}: {error}", family.id)),
    };
    if let Some(supplied) = model_options.get("seed") {
        // Both spellings are read as whole numbers first, so `42`, `42.0`,
        // and `"42"` agree and only a different number is a conflict.
        let configured = whole_number("seed", Some(supplied)).ok().flatten();
        if configured != Some(number) {
            return Some(format!(
                "{}: seed {seed} and model_options.seed {supplied} differ. Pass one.",
                family.id
            ));
        }
    }
    None
}

/// Refuse a resolution that is not text before any default, alias lookup, or
/// job submission.
///
/// This is the first check on every video job: a numeric, boolean, list, or
/// object resolution can never be turned into a tier, so it is refused before
/// any media is read or any request is built.
pub fn ensure_text_resolution(resolution: Option<&Value>) -> HermesResult<Option<String>> {
    match resolution {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(Some(text.trim().to_owned())),
        Some(Value::String(_)) => Err(HermesError::Validation(
            "resolution must be text such as '720p', not a blank string.".to_owned(),
        )),
        Some(value) => Err(HermesError::Validation(format!(
            "resolution must be text such as '720p', not {value}."
        ))),
    }
}

/// Raw settings one job was asked to run with, judged as a whole.
pub struct VideoJobSettings<'a> {
    /// Catalogued family the selected model resolves to.
    pub family_id: &'a str,
    /// Generation modality the job runs in.
    pub modality: GenerationModality,
    /// Prompt text.
    pub prompt: &'a str,
    /// Requested aspect ratio.
    pub aspect_ratio: Option<&'a str>,
    /// Requested resolution text.
    pub resolution: Option<&'a str>,
    /// Requested negative prompt.
    pub negative_prompt: Option<&'a str>,
    /// Requested `audio` flag as supplied.
    pub audio: Option<&'a Value>,
    /// Requested seed as supplied.
    pub seed: Option<&'a Value>,
    /// Requested `upscale` flag as supplied.
    pub upscale: Option<&'a Value>,
    /// Requested duration as supplied.
    pub duration: Option<&'a Value>,
    /// Caller-supplied `model_options` object.
    pub model_options: Option<&'a Value>,
    /// Reference inputs bound to the job.
    pub references: &'a ReferenceInputs,
}

/// What the strict-settings path resolved one job to.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct VideoJobOutcome {
    /// Whole-second duration to run, when one was requested and offered.
    pub duration: Option<i64>,
    /// Validated operation options to merge into the endpoint payload.
    pub model_options: BTreeMap<String, Value>,
}

/// The single strict-settings path for a catalogued family.
///
/// Reference jobs are judged by the endpoint they run on, the duration is
/// resolved before anything else that depends on it, every control is judged
/// against the family's contract, and the operation options are validated
/// against the reference inputs in one pass. A selection outside the catalog
/// is left to its existing handling, so uncatalogued families are unchanged.
pub fn validate_video_job(settings: &VideoJobSettings<'_>) -> HermesResult<VideoJobOutcome> {
    let Some(family) = video_family(settings.family_id) else {
        return Ok(VideoJobOutcome::default());
    };
    let endpoint_family = if settings.modality == GenerationModality::Reference {
        reference_family(family.id).unwrap_or(*family)
    } else {
        *family
    };
    ensure_reference_limits(&endpoint_family, settings.references)?;
    let duration = checked_duration(&endpoint_family, settings.duration)?;
    let empty = Map::new();
    let supplied_options = settings
        .model_options
        .and_then(Value::as_object)
        .unwrap_or(&empty);
    if let Some(issue) = strict_error(&StrictSettings {
        family: &endpoint_family,
        modality: settings.modality,
        prompt: settings.prompt,
        aspect_ratio: settings.aspect_ratio,
        resolution: settings.resolution,
        negative_prompt: settings.negative_prompt,
        audio: settings.audio,
        seed: settings.seed,
        upscale: settings.upscale,
        model_options: supplied_options,
    }) {
        return Err(HermesError::Validation(issue));
    }
    let model_options = validate_operation_settings(
        family.id,
        settings.model_options.unwrap_or(&Value::Null),
        settings.references,
        duration,
        settings.resolution,
        settings.aspect_ratio,
    )?;
    Ok(VideoJobOutcome {
        duration,
        model_options,
    })
}

/// Refuse reference inputs the endpoint's published limits cannot carry.
fn ensure_reference_limits(family: &VideoFamily, references: &ReferenceInputs) -> HermesResult<()> {
    let Some(spec) = family.reference else {
        if references.is_empty() {
            return Ok(());
        }
        return Err(HermesError::Validation(format!(
            "{} takes no reference inputs.",
            family.id
        )));
    };
    for (kind, count, maximum) in [
        ("image", references.image_urls().len(), spec.max_images),
        ("video", references.video_urls().len(), spec.max_videos),
        ("audio", references.audio_urls().len(), spec.max_audios),
    ] {
        if count > maximum {
            return Err(HermesError::Validation(format!(
                "{} takes at most {maximum} reference {kind} inputs.",
                family.id
            )));
        }
    }
    let total = references.image_urls().len()
        + references.video_urls().len()
        + references.audio_urls().len();
    if let Some(maximum) = spec.max_total
        && total > maximum
    {
        return Err(HermesError::Validation(format!(
            "{} takes at most {maximum} reference inputs in total.",
            family.id
        )));
    }
    Ok(())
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

    fn job_settings<'a>(
        family_id: &'a str,
        modality: GenerationModality,
        prompt: &'a str,
        references: &'a ReferenceInputs,
    ) -> VideoJobSettings<'a> {
        VideoJobSettings {
            family_id,
            modality,
            prompt,
            aspect_ratio: None,
            resolution: None,
            negative_prompt: None,
            audio: None,
            seed: None,
            upscale: None,
            duration: None,
            model_options: None,
            references,
        }
    }

    fn urls(value: &str, count: usize) -> Vec<String> {
        vec![value.to_owned(); count]
    }

    #[test]
    fn seedance_2_6_selects_every_declared_endpoint() {
        for selection in [
            "seedance-2.6",
            "seedance-2.6/",
            "bytedance/seedance-2.6",
            "bytedance/seedance-2.6/text-to-video",
            "bytedance/seedance-2.6/image-to-video",
            "bytedance/seedance-2.6/reference-to-video",
            "  bytedance/seedance-2.6/text-to-video/  ",
        ] {
            assert_eq!(
                normalize_video_family(selection),
                Some("seedance-2.6"),
                "{selection}"
            );
        }
        for selection in [
            "",
            "bytedance/seedance-2.6/text-to-video/extra",
            "bytedance/seedance-2.6/mni",
            "bytedance/seedance-2.0/text-to-video",
        ] {
            assert_eq!(normalize_video_family(selection), None, "{selection}");
        }
        assert_eq!(
            normalize_video_family("bytedance/seedance-2.5"),
            Some("seedance-2.5")
        );
        assert_eq!(
            normalize_video_family("meta/muse-video-2/video-to-video"),
            Some("muse-video-2")
        );
    }

    #[test]
    fn seedance_2_6_generates_edits_and_extends() {
        let empty = ReferenceInputs::default();
        let edit_references = references(&["object.png"], &["source.mp4"]);

        for (duration, expected) in [
            (json!(4), 4),
            (json!(30), 30),
            (json!("8"), 8),
            (json!(" +8 "), 8),
            (json!(8.0), 8),
        ] {
            let mut settings = job_settings(
                "seedance-2.6",
                GenerationModality::Text,
                "a koi pond",
                &empty,
            );
            settings.duration = Some(&duration);
            let outcome =
                validate_video_job(&settings).unwrap_or_else(|error| panic!("{duration}: {error}"));
            assert_eq!(outcome.duration, Some(expected), "{duration}");
            assert!(outcome.model_options.is_empty());
        }
        for duration in [
            json!(3),
            json!(31),
            json!(45),
            json!(4.5),
            json!("4.5"),
            json!(""),
            json!(true),
        ] {
            let mut settings = job_settings(
                "seedance-2.6",
                GenerationModality::Text,
                "a koi pond",
                &empty,
            );
            settings.duration = Some(&duration);
            let error = validate_video_job(&settings).unwrap_err();
            assert!(
                matches!(&error, HermesError::Validation(_)),
                "{duration}: {error:?}"
            );
        }

        let options = validate_operation_settings(
            "seedance-2.6",
            &json!({"task": "editing", "codec": "H265", "output_format": "mov"}),
            &edit_references,
            None,
            Some("1080p"),
            Some("auto"),
        )
        .unwrap();
        assert_eq!(
            validated_map(&options),
            json!({"task": "editing", "codec": "H265", "output_format": "mov"})
        );
        let mut payload = Map::new();
        payload.insert("aspect_ratio".to_owned(), json!("16:9"));
        apply_operation_settings(&mut payload, &options);
        assert_eq!(
            Value::Object(payload),
            json!({
                "task": "editing",
                "codec": "H265",
                "output_format": "mov",
                "aspect_ratio": "auto",
                "duration": "auto",
            })
        );

        let extension = validate_operation_settings(
            "seedance-2.6",
            &json!({"task": "extension"}),
            &edit_references,
            Some(8),
            Some("4k"),
            None,
        )
        .unwrap();
        assert_eq!(validated_map(&extension), json!({"task": "extension"}));

        let reference = validate_operation_settings(
            "seedance-2.6",
            &json!({"task": "reference", "seed": 42}),
            &references(&["object.png"], &[]),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            validated_map(&reference),
            json!({"task": "reference", "seed": 42})
        );

        // 2.6 has no 480p tier, so it declares no draft.
        let error = validate_operation_settings(
            "seedance-2.6",
            &json!({"draft": true}),
            &references(&["object.png"], &[]),
            None,
            Some("480p"),
            None,
        )
        .unwrap_err();
        assert!(error.to_string().contains("seedance-2.6"), "{error}");
    }

    #[test]
    fn seedance_2_6_refuses_settings_it_cannot_run_as_given() {
        let empty = ReferenceInputs::default();
        let reference_inputs = references(&["object.png"], &[]);

        for (resolution, accepted) in [
            ("720p", true),
            ("1080p", true),
            ("4k", true),
            ("2160p", true),
            ("480p", false),
            ("2K", false),
            ("", false),
        ] {
            let mut settings =
                job_settings("seedance-2.6", GenerationModality::Text, "a heron", &empty);
            settings.resolution = Some(resolution);
            assert_eq!(
                validate_video_job(&settings).is_ok(),
                accepted,
                "{resolution}"
            );
        }

        for (aspect, modality, accepted) in [
            (Some("16:9"), GenerationModality::Text, true),
            (Some("auto"), GenerationModality::Text, true),
            (Some("16:9"), GenerationModality::Image, false),
            (Some("auto"), GenerationModality::Image, true),
            (None, GenerationModality::Image, true),
            (Some(""), GenerationModality::Text, false),
            (Some("1:2"), GenerationModality::Text, false),
        ] {
            let mut settings = job_settings("seedance-2.6", modality, "a heron", &empty);
            settings.aspect_ratio = aspect;
            assert_eq!(
                validate_video_job(&settings).is_ok(),
                accepted,
                "{aspect:?} {modality:?}"
            );
        }

        let mut settings =
            job_settings("seedance-2.6", GenerationModality::Text, "a heron", &empty);
        settings.negative_prompt = Some("blurry");
        let error = validate_video_job(&settings).unwrap_err();
        assert!(error.to_string().contains("negative_prompt"), "{error}");
        // A blank negative prompt asks for nothing and passes.
        settings.negative_prompt = Some("");
        assert!(validate_video_job(&settings).is_ok());

        for value in [json!(""), json!("yes"), json!(1)] {
            let mut settings =
                job_settings("seedance-2.6", GenerationModality::Text, "a heron", &empty);
            settings.audio = Some(&value);
            let error = validate_video_job(&settings).unwrap_err();
            assert!(
                error.to_string().contains("true or false"),
                "{value}: {error}"
            );

            let mut settings =
                job_settings("seedance-2.6", GenerationModality::Text, "a heron", &empty);
            settings.upscale = Some(&value);
            let error = validate_video_job(&settings).unwrap_err();
            assert!(
                error.to_string().contains("true or false"),
                "{value}: {error}"
            );
        }

        let seed = json!(42);
        let mut settings =
            job_settings("seedance-2.6", GenerationModality::Text, "a heron", &empty);
        settings.seed = Some(&seed);
        let error = validate_video_job(&settings).unwrap_err();
        assert!(
            error.to_string().contains("only with reference inputs"),
            "{error}"
        );

        // The reference endpoint takes the same seed, and a conflicting
        // operation seed is refused rather than silently preferred.
        let mut settings = job_settings(
            "seedance-2.6",
            GenerationModality::Reference,
            "a heron",
            &reference_inputs,
        );
        settings.seed = Some(&seed);
        assert!(validate_video_job(&settings).is_ok());
        let conflicting = json!({"seed": 43});
        let mut settings = job_settings(
            "seedance-2.6",
            GenerationModality::Reference,
            "a heron",
            &reference_inputs,
        );
        settings.seed = Some(&seed);
        settings.model_options = Some(&conflicting);
        let error = validate_video_job(&settings).unwrap_err();
        assert!(error.to_string().contains("differ"), "{error}");

        let blank = json!("");
        let mut settings = job_settings(
            "seedance-2.6",
            GenerationModality::Reference,
            "a heron",
            &reference_inputs,
        );
        settings.seed = Some(&blank);
        let error = validate_video_job(&settings).unwrap_err();
        assert!(error.to_string().contains("whole number"), "{error}");
    }

    #[test]
    fn whole_number_reads_only_exact_integers() {
        assert_eq!(whole_number("duration", None).unwrap(), None);
        assert_eq!(whole_number("duration", Some(&Value::Null)).unwrap(), None);
        for (value, expected) in [
            (json!(8), 8),
            (json!(8.0), 8),
            (json!("8"), 8),
            (json!(" +8 "), 8),
            (json!("-3"), -3),
        ] {
            assert_eq!(
                whole_number("duration", Some(&value)).unwrap(),
                Some(expected),
                "{value}"
            );
        }
        for value in [
            json!(8.5),
            json!("8.5"),
            json!(""),
            json!("eight"),
            json!(true),
            json!([8]),
            json!({"duration": 8}),
            json!("1234567890123456789"),
        ] {
            let error = whole_number("duration", Some(&value)).unwrap_err();
            assert!(
                matches!(&error, HermesError::Validation(_)),
                "{value}: {error:?}"
            );
            assert!(
                error.to_string().contains("whole number"),
                "{value}: {error}"
            );
        }
    }

    #[test]
    fn muse_video_2_switches_to_its_video_endpoint() {
        assert_eq!(
            reference_endpoint("muse-video-2", false),
            Some("meta/muse-video-2/reference-to-video")
        );
        assert_eq!(
            reference_endpoint("muse-video-2", true),
            Some("meta/muse-video-2/video-to-video")
        );
        assert_eq!(
            reference_endpoint("seedance-2.6", true),
            Some("bytedance/seedance-2.6/reference-to-video")
        );
        assert_eq!(reference_endpoint("unknown", true), None);
        assert_eq!(
            families_at("meta/muse-video-2/video-to-video"),
            vec!["muse-video-2"]
        );
        assert_eq!(
            families_at("meta/muse-video-2/reference-to-video"),
            vec!["muse-video-2"]
        );
        assert_eq!(
            families_at("meta/muse-video-2/text-to-video"),
            Vec::<&str>::new()
        );

        let reference = reference_family("muse-video-2").unwrap();
        assert_eq!(reference.resolutions, MUSE_2_RESOLUTIONS);
        assert!(!reference.seed);
        assert_eq!(reference.image_drop_keys, &[] as &[&str]);
        let reference = reference_family("seedance-2.6").unwrap();
        assert_eq!(reference.resolutions, SEEDANCE_26_RESOLUTIONS);
        assert!(reference.seed);
        assert_eq!(reference.image_drop_keys, &[] as &[&str]);
        assert!(reference_family("unknown").is_none());
    }

    #[test]
    fn muse_video_2_refuses_settings_it_cannot_run_as_given() {
        let empty = ReferenceInputs::default();
        for (resolution, accepted) in [
            ("720p", true),
            ("1080p", false),
            ("4k", false),
            ("2160p", false),
        ] {
            let mut settings =
                job_settings("muse-video-2", GenerationModality::Text, "a violin", &empty);
            settings.resolution = Some(resolution);
            assert_eq!(
                validate_video_job(&settings).is_ok(),
                accepted,
                "{resolution}"
            );
        }
        for (aspect, modality, accepted) in [
            (Some("16:9"), GenerationModality::Image, true),
            (Some("16:9"), GenerationModality::Text, true),
            (Some("1:1"), GenerationModality::Reference, true),
            (Some(""), GenerationModality::Text, false),
        ] {
            let mut settings = job_settings("muse-video-2", modality, "a violin", &empty);
            settings.aspect_ratio = aspect;
            assert_eq!(
                validate_video_job(&settings).is_ok(),
                accepted,
                "{aspect:?} {modality:?}"
            );
        }

        let audio = json!(false);
        let mut settings =
            job_settings("muse-video-2", GenerationModality::Text, "a violin", &empty);
        settings.audio = Some(&audio);
        let error = validate_video_job(&settings).unwrap_err();
        assert!(error.to_string().contains("cannot turn it off"), "{error}");
        let audio = json!(true);
        let mut settings =
            job_settings("muse-video-2", GenerationModality::Text, "a violin", &empty);
        settings.audio = Some(&audio);
        assert!(validate_video_job(&settings).is_ok());

        let seed = json!(1);
        let mut settings =
            job_settings("muse-video-2", GenerationModality::Text, "a violin", &empty);
        settings.seed = Some(&seed);
        let error = validate_video_job(&settings).unwrap_err();
        assert!(error.to_string().contains("does not take seed"), "{error}");

        let mut settings =
            job_settings("muse-video-2", GenerationModality::Text, "a violin", &empty);
        settings.negative_prompt = Some("blurry");
        let error = validate_video_job(&settings).unwrap_err();
        assert!(error.to_string().contains("negative_prompt"), "{error}");
    }

    #[test]
    fn muse_video_2_bounds_prompts_per_modality() {
        let empty = ReferenceInputs::default();
        for (modality, limit) in [
            (GenerationModality::Text, 32_000),
            (GenerationModality::Image, 31_964),
            (GenerationModality::Reference, 32_000),
        ] {
            let accepted = "p".repeat(limit);
            let settings = job_settings("muse-video-2", modality, &accepted, &empty);
            assert!(validate_video_job(&settings).is_ok(), "{modality:?}");
            let refused = "p".repeat(limit + 1);
            let settings = job_settings("muse-video-2", modality, &refused, &empty);
            let error = validate_video_job(&settings).unwrap_err();
            assert!(
                error.to_string().contains(&format!("at most {limit}")),
                "{modality:?}: {error}"
            );
        }
        let accepted = "p".repeat(32_000);
        let settings = job_settings("seedance-2.6", GenerationModality::Text, &accepted, &empty);
        assert!(validate_video_job(&settings).is_ok());
    }

    #[test]
    fn reference_input_limits_follow_the_endpoint() {
        let too_many = ReferenceInputs::from_owned(
            urls("https://cdn.example.invalid/a.png", 31),
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        let settings = job_settings(
            "seedance-2.6",
            GenerationModality::Reference,
            "a heron",
            &too_many,
        );
        let error = validate_video_job(&settings).unwrap_err();
        assert!(
            error.to_string().contains("at most 30 reference image"),
            "{error}"
        );

        let within_limits = ReferenceInputs::from_owned(
            urls("https://cdn.example.invalid/a.png", 30),
            urls("https://cdn.example.invalid/b.mp4", 10),
            Vec::new(),
        )
        .unwrap();
        let settings = job_settings(
            "seedance-2.6",
            GenerationModality::Reference,
            "a heron",
            &within_limits,
        );
        assert!(validate_video_job(&settings).is_ok());

        let too_much_audio = ReferenceInputs::from_owned(
            Vec::new(),
            Vec::new(),
            urls("https://cdn.example.invalid/c.wav", 6),
        )
        .unwrap();
        let settings = job_settings(
            "muse-video-2",
            GenerationModality::Reference,
            "a heron",
            &too_much_audio,
        );
        let error = validate_video_job(&settings).unwrap_err();
        assert!(
            error.to_string().contains("at most 5 reference audio"),
            "{error}"
        );
    }

    #[test]
    fn strict_path_carries_seedance_editing_and_muse_references() {
        let edit_references = references(&["object.png"], &["source.mp4"]);
        let options = json!({"task": "editing", "codec": "H265"});
        let settings = VideoJobSettings {
            family_id: "seedance-2.6",
            modality: GenerationModality::Reference,
            prompt: "swap the mug",
            aspect_ratio: Some("auto"),
            resolution: Some("1080p"),
            negative_prompt: None,
            audio: None,
            seed: None,
            upscale: None,
            duration: None,
            model_options: Some(&options),
            references: &edit_references,
        };
        let outcome = validate_video_job(&settings).unwrap();
        assert_eq!(outcome.model_options.get("task"), Some(&json!("editing")));
        assert_eq!(
            reference_endpoint("seedance-2.6", true),
            Some("bytedance/seedance-2.6/reference-to-video")
        );

        let clip_references = references(
            &["https://cdn.example.invalid/a.png"],
            &["https://cdn.example.invalid/b.mp4"],
        );
        let duration = json!(8);
        let settings = VideoJobSettings {
            family_id: "muse-video-2",
            modality: GenerationModality::Reference,
            prompt: "restyle the room",
            aspect_ratio: None,
            resolution: Some("720p"),
            negative_prompt: None,
            audio: None,
            seed: None,
            upscale: None,
            duration: Some(&duration),
            model_options: None,
            references: &clip_references,
        };
        let outcome = validate_video_job(&settings).unwrap();
        assert_eq!(outcome.duration, Some(8));
        assert!(outcome.model_options.is_empty());
        assert_eq!(
            reference_endpoint("muse-video-2", true),
            Some("meta/muse-video-2/video-to-video")
        );
    }

    #[test]
    fn family_catalog_is_sorted_and_consistent() {
        let ids = video_families()
            .iter()
            .map(|family| family.id)
            .collect::<Vec<_>>();
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        assert_eq!(ids, sorted);
        for family in video_families() {
            assert!(family.duration_min <= family.duration_max, "{}", family.id);
            assert!(!family.resolutions.is_empty(), "{}", family.id);
            assert!(!family.aspect_ratios.is_empty(), "{}", family.id);
            for (alias, tier) in family.resolution_aliases {
                assert!(family.resolutions.contains(tier), "{} {alias}", family.id);
            }
            for (name, limit) in family.prompt_limits {
                assert!(
                    GenerationModality::from_name(name).is_some(),
                    "{} {name}",
                    family.id
                );
                assert!(*limit > 0, "{}", family.id);
            }
            if let Some(spec) = family.reference {
                assert!(spec.max_images > 0, "{}", family.id);
                assert!(spec.max_videos > 0, "{}", family.id);
                assert!(spec.max_audios > 0, "{}", family.id);
                assert!(families_at(spec.endpoint).contains(&family.id));
            }
            assert_eq!(
                normalize_video_family(family.id),
                Some(family.id),
                "{}",
                family.id
            );
        }
        assert_eq!(
            video_family("muse-video-2").map(|family| family.id),
            Some("muse-video-2")
        );
        assert!(video_family("unknown").is_none());
        assert!(operation_keys("seedance-2.6").contains(&"output_format"));
        assert!(operation_keys("seedance-2.6").contains(&"seed"));
        assert!(!operation_keys("seedance-2.6").contains(&"draft"));
    }

    #[test]
    fn non_text_resolution_is_refused_before_any_lookup() {
        assert_eq!(ensure_text_resolution(None).unwrap(), None);
        assert_eq!(ensure_text_resolution(Some(&Value::Null)).unwrap(), None);
        assert_eq!(
            ensure_text_resolution(Some(&json!(" 1080p "))).unwrap(),
            Some("1080p".to_owned())
        );
        for value in [
            json!(720),
            json!(720.0),
            json!(true),
            json!([]),
            json!({}),
            json!(""),
            json!("  "),
        ] {
            let error = ensure_text_resolution(Some(&value)).unwrap_err();
            assert!(
                matches!(&error, HermesError::Validation(_)),
                "{value}: {error:?}"
            );
            assert!(error.to_string().contains("resolution"), "{value}: {error}");
        }
    }
}
