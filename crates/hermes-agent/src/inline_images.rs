//! Bounded, stable degradation of malformed inline images.

use std::collections::{HashMap, VecDeque};

use hermes_core::{HermesResult, ImageInput, Message, Role};
use hermes_security::Redactor;

/// Encoded size accepted for one inline image before any decode attempt.
pub const MAX_INLINE_IMAGE_BASE64_BYTES: usize = hermes_core::MAX_IMAGE_BASE64_BYTES;
/// Approximate decoded file limit shown to the user.
pub const INLINE_IMAGE_FILE_LIMIT_MIB: usize =
    MAX_INLINE_IMAGE_BASE64_BYTES * 3 / 4 / (1024 * 1024);
const MAX_FALLBACK_CACHE_ENTRIES: usize = 128;

/// Per-agent cache that keeps an already prepared image row byte-stable.
#[derive(Default)]
pub struct InlineImageFallbackCache {
    entries: HashMap<String, String>,
    order: VecDeque<String>,
}

impl InlineImageFallbackCache {
    fn get(&self, key: &str) -> Option<String> {
        self.entries.get(key).cloned()
    }

    fn insert(&mut self, key: String, note: String) {
        let replaced = self.entries.insert(key.clone(), note).is_some();
        if replaced {
            self.order.retain(|current| current != &key);
        }
        self.order.push_back(key);
        while self.order.len() > MAX_FALLBACK_CACHE_ENTRIES {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.entries.remove(&oldest);
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Prepare request messages without allowing one bad image to fail the turn.
///
/// Native-vision routes retain valid images and degrade only invalid or oversized
/// payloads. Non-vision routes replace every valid image with `describe` output.
/// Preparation failures use a fixed path-free note and are cached just like size
/// failures and successful descriptions, so replay never changes a sent row.
///
/// With `correct_mislabelled_images`, a supported stored label that disagrees
/// with its bytes is first replaced by the label the bytes carry (see
/// [`hermes_providers::validated_inline_image`]), so history written before a
/// producer was fixed still reaches a Claude model; the corrected label is
/// deterministic, so the row it produces stays byte-stable on replay. Other
/// routes keep a supported stored label unchanged, because another model has
/// already accepted that message and rewriting it would only invalidate its
/// prompt cache. An unsupported declared label is never relabelled on any route;
/// it keeps the placeholder handling below.
#[must_use]
pub fn prepare_inline_images<F>(
    messages: &[Message],
    supports_vision: bool,
    correct_mislabelled_images: bool,
    cache: &mut InlineImageFallbackCache,
    mut describe: F,
) -> Vec<Message>
where
    F: FnMut(&ImageInput, Role) -> HermesResult<String>,
{
    let mut prepared = Vec::with_capacity(messages.len());
    for message in messages {
        if message.images.is_empty() {
            prepared.push(message.clone());
            continue;
        }
        let mut message = message.clone();
        let mut retained = Vec::with_capacity(message.images.len());
        let mut notes = Vec::new();
        for image in &message.images {
            let key = cache_key(message.role, image);
            if inline_image_oversized(image) {
                notes.push(cached_note(cache, key, || oversized_note(message.role)));
                continue;
            }
            let image = if correct_mislabelled_images {
                if let Ok(image) = hermes_providers::validated_inline_image(image) {
                    image
                } else {
                    notes.push(cached_note(cache, key, || local_failure_note(message.role)));
                    continue;
                }
            } else {
                if image.validate_declared_label().is_err() {
                    notes.push(cached_note(cache, key, || local_failure_note(message.role)));
                    continue;
                }
                std::borrow::Cow::Borrowed(image)
            };
            let image = image.as_ref();
            if supports_vision {
                retained.push(image.clone());
                continue;
            }
            let note = if let Some(note) = cache.get(&key) {
                note
            } else {
                let note = match describe(image, message.role) {
                    Ok(description) if !description.trim().is_empty() => {
                        description_note(message.role, description.trim())
                    }
                    Ok(_) | Err(_) => local_failure_note(message.role),
                };
                cache.insert(key, note.clone());
                note
            };
            notes.push(note);
        }
        message.images = retained;
        for note in notes {
            if !message.content.is_empty() {
                message.content.push_str("\n\n");
            }
            message.content.push_str(&note);
        }
        prepared.push(message);
    }
    prepared
}

fn inline_image_oversized(image: &ImageInput) -> bool {
    image.data_base64.len() > MAX_INLINE_IMAGE_BASE64_BYTES
        || image.decoded_len() > hermes_core::MAX_IMAGE_BYTES
}

// The oversized gate runs before `image.validate()`, so `media_type` is still
// untrusted: hash it instead of embedding it verbatim, which keeps every cache
// entry compact no matter how large the unvalidated media type string is.
fn cache_key(role: Role, image: &ImageInput) -> String {
    if inline_image_oversized(image) {
        let media_digest = Redactor::sha256_hex(image.media_type.as_bytes());
        return format!(
            "oversized:{}:{media_digest}:{}",
            role_tag(role),
            image.data_base64.len()
        );
    }
    let digest = Redactor::sha256_hex(
        format!(
            "{}\0{}\0{}",
            role_tag(role),
            image.media_type,
            image.data_base64
        )
        .as_bytes(),
    );
    format!("payload:{digest}")
}

// Distinct cache scope per `Role` variant, so identical image bytes never share
// entries across roles: the notes embed a role-specific label and `describe`
// receives the message role, so a shared entry would both mislabel the sender
// and bypass role-specific descriptions.
const fn role_tag(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

fn cached_note(
    cache: &mut InlineImageFallbackCache,
    key: String,
    build: impl FnOnce() -> String,
) -> String {
    if let Some(note) = cache.get(&key) {
        return note;
    }
    let note = build();
    cache.insert(key, note.clone());
    note
}

const fn role_label(role: Role) -> &'static str {
    match role {
        Role::Assistant => "assistant",
        Role::Tool => "tool result",
        Role::System | Role::User => "user",
    }
}

fn local_failure_note(role: Role) -> String {
    format!(
        "[The {} attached an image. Image analysis failed locally: could not prepare the inline image.]",
        role_label(role)
    )
}

fn oversized_note(role: Role) -> String {
    format!(
        "[The {} attached an image, but it is over the {INLINE_IMAGE_FILE_LIMIT_MIB} MiB limit for describing inline images, so it was not described. It was not rejected as corrupt; if its contents matter, ask for a smaller copy.]",
        role_label(role)
    )
}

fn description_note(role: Role, description: &str) -> String {
    format!(
        "[The {} attached an image. Here's what it contains:\n{description}]",
        role_label(role)
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use hermes_core::{HermesError, ImageInput};

    use super::*;

    fn valid_image(extra: u8) -> ImageInput {
        ImageInput::from_bytes(
            "image/png",
            &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, extra],
            None,
        )
        .unwrap()
    }

    fn malformed_image() -> ImageInput {
        ImageInput {
            media_type: "image/png".to_owned(),
            data_base64: "AAA".to_owned(),
            detail: None,
        }
    }

    fn oversized_image() -> ImageInput {
        ImageInput {
            media_type: "image/png".to_owned(),
            data_base64: "A".repeat(MAX_INLINE_IMAGE_BASE64_BYTES + 1),
            detail: None,
        }
    }

    #[test]
    fn malformed_and_oversized_images_degrade_without_paths_or_callbacks() {
        let calls = AtomicUsize::new(0);
        let mut cache = InlineImageFallbackCache::default();
        let messages = vec![Message::with_images(
            "inspect the attachment",
            vec![malformed_image(), oversized_image()],
        )];
        let first = prepare_inline_images(&messages, false, false, &mut cache, |_, _| {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok("unused".to_owned())
        });
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(first[0].images, [] as [hermes_core::ImageInput; 0]);
        assert!(first[0].content.contains("inspect the attachment"));
        assert!(
            first[0]
                .content
                .contains(&format!("over the {INLINE_IMAGE_FILE_LIMIT_MIB} MiB limit"))
        );
        assert!(first[0].content.contains("not rejected as corrupt"));
        assert!(first[0].content.contains("Image analysis failed locally"));
        assert!(!first[0].content.contains("/private/path"));
        assert!(!first[0].content.contains("\\private\\path"));

        let second = prepare_inline_images(&messages, false, false, &mut cache, |_, _| {
            calls.fetch_add(1, Ordering::SeqCst);
            Err(HermesError::Io(std::io::Error::other(
                "/a/different/local/path",
            )))
        });
        assert_eq!(second, first);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn decoded_overflow_uses_the_file_size_note() {
        let encoded_len = (hermes_core::MAX_IMAGE_BYTES / 3 * 4) + 8;
        assert!(encoded_len < MAX_INLINE_IMAGE_BASE64_BYTES);
        let prefix = "iVBORw0KGgo";
        let image = ImageInput {
            media_type: "image/png".to_owned(),
            data_base64: format!("{prefix}{}", "A".repeat(encoded_len - prefix.len())),
            detail: None,
        };
        assert!(image.decoded_len() > hermes_core::MAX_IMAGE_BYTES);
        let messages = vec![Message::with_images("file limit", vec![image])];
        let mut cache = InlineImageFallbackCache::default();
        let prepared = prepare_inline_images(&messages, true, false, &mut cache, |_, _| {
            Ok("unused".to_owned())
        });
        assert_eq!(prepared[0].images, [] as [hermes_core::ImageInput; 0]);
        assert!(
            prepared[0]
                .content
                .contains(&format!("over the {INLINE_IMAGE_FILE_LIMIT_MIB} MiB limit"))
        );
        assert!(
            !prepared[0]
                .content
                .contains("Image analysis failed locally")
        );
    }

    #[test]
    fn native_vision_keeps_only_valid_images() {
        let mut cache = InlineImageFallbackCache::default();
        let valid = valid_image(1);
        let messages = vec![Message::with_images(
            "native",
            vec![valid.clone(), malformed_image()],
        )];
        let prepared = prepare_inline_images(&messages, true, false, &mut cache, |_, _| {
            Err(HermesError::Validation(
                "description is not expected".to_owned(),
            ))
        });
        assert_eq!(prepared[0].images, vec![valid]);
        assert!(prepared[0].content.contains("native\n\n"));
        assert!(
            prepared[0]
                .content
                .contains("Image analysis failed locally")
        );
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn mislabelled_images_are_relabelled_by_their_bytes() {
        let mut cache = InlineImageFallbackCache::default();
        // JPEG bytes stored under a PNG label, as a pre-fix screenshot producer left them.
        let jpeg = ImageInput {
            media_type: "image/png".to_owned(),
            data_base64: "/9j/AAEA".to_owned(),
            detail: None,
        };
        let messages = vec![Message::with_images("labelled", vec![jpeg.clone()])];
        let prepared = prepare_inline_images(&messages, true, true, &mut cache, |_, _| {
            Err(HermesError::Validation("unexpected description".to_owned()))
        });
        assert_eq!(prepared[0].images.len(), 1);
        assert_eq!(prepared[0].images[0].media_type, "image/jpeg");
        assert_eq!(prepared[0].images[0].data_base64, jpeg.data_base64);
        assert_eq!(cache.len(), 0, "a relabelled image is not a failure");
        // Stored history is never rewritten in place.
        assert_eq!(messages[0].images[0].media_type, "image/png");
        // The corrected label is deterministic, so replay produces the same row.
        let replayed = prepare_inline_images(&messages, true, true, &mut cache, |_, _| {
            Err(HermesError::Validation("unexpected description".to_owned()))
        });
        assert_eq!(replayed, prepared);
    }

    #[test]
    fn non_claude_routes_keep_a_supported_stored_label() {
        let mut cache = InlineImageFallbackCache::default();
        // Another model has already accepted this message, so its stored label
        // and payload are resent byte-identically instead of being corrected.
        let jpeg = ImageInput {
            media_type: "image/png".to_owned(),
            data_base64: "/9j/AAEA".to_owned(),
            detail: None,
        };
        let messages = vec![Message::with_images("labelled", vec![jpeg.clone()])];
        let prepared = prepare_inline_images(&messages, true, false, &mut cache, |_, _| {
            Err(HermesError::Validation("unexpected description".to_owned()))
        });
        assert_eq!(prepared[0].images, vec![jpeg]);
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn unsupported_image_labels_keep_the_note_and_never_the_payload() {
        let mut cache = InlineImageFallbackCache::default();
        // PNG bytes under an unsupported BMP label: the label is not rewritten
        // to the sniffed type, so the image keeps its placeholder instead of
        // being silently sent in another format.
        let bmp = ImageInput {
            media_type: "image/bmp".to_owned(),
            data_base64: "iVBORw0KGgoAAA".to_owned(),
            detail: None,
        };
        let messages = vec![Message::with_images("bitmap", vec![bmp.clone()])];
        let prepared = prepare_inline_images(&messages, true, true, &mut cache, |_, _| {
            Err(HermesError::Validation("unexpected description".to_owned()))
        });
        assert_eq!(prepared[0].images, Vec::new());
        assert!(
            prepared[0]
                .content
                .contains("Image analysis failed locally")
        );
        assert!(
            !prepared[0].content.contains(&bmp.data_base64),
            "a rejected image never reaches the model as raw base64 text"
        );
    }

    #[test]
    fn non_vision_descriptions_and_local_failures_stay_cached() {
        let mut cache = InlineImageFallbackCache::default();
        let valid = valid_image(2);
        let messages = vec![Message::with_images("fallback", vec![valid])];
        let calls = AtomicUsize::new(0);
        let first = prepare_inline_images(&messages, false, false, &mut cache, |_, role| {
            assert_eq!(role, Role::User);
            calls.fetch_add(1, Ordering::SeqCst);
            Ok("a diagram".to_owned())
        });
        assert_eq!(first[0].images, [] as [hermes_core::ImageInput; 0]);
        assert!(first[0].content.contains("a diagram"));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let second = prepare_inline_images(&messages, false, false, &mut cache, |_, _| {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok("changed later".to_owned())
        });
        assert_eq!(second, first);
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        let transient = vec![Message::with_images("failure", vec![valid_image(3)])];
        let first_failure = prepare_inline_images(&transient, false, false, &mut cache, |_, _| {
            Err(HermesError::Io(std::io::Error::other(
                "temporary path with sensitive detail",
            )))
        });
        let second_failure = prepare_inline_images(&transient, false, false, &mut cache, |_, _| {
            Ok("now available".to_owned())
        });
        assert_eq!(second_failure, first_failure);
        assert!(
            first_failure[0]
                .content
                .contains("could not prepare the inline image")
        );
        assert!(!first_failure[0].content.contains("sensitive detail"));
    }

    #[test]
    fn fallback_cache_is_bounded_and_deterministic() {
        let mut cache = InlineImageFallbackCache::default();
        for index in 0..(MAX_FALLBACK_CACHE_ENTRIES + 16) {
            let suffix = u8::try_from(index).unwrap_or(u8::MAX);
            let messages = vec![Message::with_images("cache", vec![valid_image(suffix)])];
            let prepared = prepare_inline_images(&messages, false, false, &mut cache, |_, _| {
                Ok("cached description".to_owned())
            });
            assert!(prepared[0].content.contains("cached description"));
        }
        assert_eq!(cache.len(), MAX_FALLBACK_CACHE_ENTRIES);
        assert_eq!(cache.order.len(), MAX_FALLBACK_CACHE_ENTRIES);
    }

    #[test]
    fn identical_image_bytes_describe_once_per_role() {
        let mut cache = InlineImageFallbackCache::default();
        let image = valid_image(9);
        let mut tool = Message::with_images("tool turn", vec![image.clone()]);
        tool.role = Role::Tool;
        let messages = vec![Message::with_images("user turn", vec![image]), tool];
        let user_calls = AtomicUsize::new(0);
        let tool_calls = AtomicUsize::new(0);
        let prepared =
            prepare_inline_images(&messages, false, false, &mut cache, |_, role| match role {
                Role::User => {
                    user_calls.fetch_add(1, Ordering::SeqCst);
                    Ok("a user diagram".to_owned())
                }
                Role::Tool => {
                    tool_calls.fetch_add(1, Ordering::SeqCst);
                    Ok("a tool capture".to_owned())
                }
                Role::System | Role::Assistant => Ok("unexpected role".to_owned()),
            });
        assert_eq!(user_calls.load(Ordering::SeqCst), 1);
        assert_eq!(tool_calls.load(Ordering::SeqCst), 1);
        assert!(prepared[0].content.contains("The user attached an image"));
        assert!(prepared[0].content.contains("a user diagram"));
        assert!(
            prepared[1]
                .content
                .contains("The tool result attached an image")
        );
        assert!(prepared[1].content.contains("a tool capture"));
        assert_ne!(prepared[0].content, prepared[1].content);
        assert_eq!(cache.len(), 2);

        let replayed = prepare_inline_images(&messages, false, false, &mut cache, |_, _| {
            user_calls.fetch_add(1, Ordering::SeqCst);
            Ok("changed later".to_owned())
        });
        assert_eq!(replayed, prepared);
        assert_eq!(user_calls.load(Ordering::SeqCst), 1);
        assert_eq!(tool_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn oversized_cache_key_hashes_media_type_and_scopes_role() {
        let base = oversized_image();
        let bloated_media_type = "x".repeat(64 * 1024);
        let bloated = ImageInput {
            media_type: bloated_media_type.clone(),
            data_base64: base.data_base64.clone(),
            detail: None,
        };
        let key = cache_key(Role::User, &bloated);
        assert!(!key.contains(&bloated_media_type));
        assert!(!key.contains('x'), "raw media type must not leak: {key}");
        // "oversized:" + role tag + ":" + 64 hex digest chars + ":" + length digits.
        assert!(key.len() <= 96, "cache key must stay compact: {key}");
        assert_eq!(key, cache_key(Role::User, &bloated));
        assert_ne!(key, cache_key(Role::User, &base));
        assert_ne!(key, cache_key(Role::Tool, &bloated));
    }
}
