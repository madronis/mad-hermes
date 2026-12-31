//! Learned per-route image-count ceilings and prompt-stable image retirement.
//!
//! A provider count rejection cannot succeed when the same request is resent.
//! The first rejection teaches this module the route's stated ceiling, or a
//! lower guess when the body states none. Later requests retire their oldest
//! images on the provider-bound copy while durable history keeps every image.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

use hermes_core::{Message, Role};
use regex::Regex;
use sha2::{Digest, Sha256};

use crate::compaction::is_user_role_scaffolding;

const MAX_LEARNED_ROUTES: usize = 32;
const MAX_STATED_CEILING: usize = 1_000;

/// Fixed replacement for an ordinary row whose images were retired.
pub const DROPPED_IMAGE_NOTE: &str =
    "[Earlier image omitted: this provider limits how many images one request may carry]";

/// Fixed replacement for a tool screenshot retired by the route ceiling.
pub const DROPPED_SCREENSHOT_NOTE: &str = concat!(
    "[Screenshot omitted: this provider limits how many images one request may carry, ",
    "and the user's newest images come first. If they fill the limit, another capture is omitted too]"
);

static NON_COUNT_IMAGE_UNIT_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:images?\(s\)|images?)\s*(?:pages?|tokens?|pixels?|px|bytes?|patch(?:es)?|generation|size|dimensions?)\b",
    )
    .ok()
});

static NON_COUNT_LIMIT_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(?:\b\d+(?:\.\d+)?\s*(?:bytes?|kb|kib|mb|mib|gb|gib)\b|\bquota\b|\bdaily\s+(?:image\s+)?limit\b)",
    )
    .ok()
});

static IMAGE_COUNT_LIMIT_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    let image = r"(?:images?\(s\)|images?\b)";
    let alternatives = [
        format!(r"\btoo many {image}"),
        r"\btoo much media\b".to_owned(),
        format!(r"\b{image}\s+count\b.{{0,12}}\bexceeds?\b"),
        format!(r"\brequest contains \d+ {image}.{{0,4}}exceeding"),
        format!(
            r"\bnumber of (?:the )?(?:input )?{image}.{{0,20}}\bexceeds?\b.{{0,25}}\b(?:max(?:imum)?|limit)\b"
        ),
        format!(r"\bmax(?:imum)? (?:allowed )?(?:number|count) of {image}"),
        format!(r"\b(?:at most|no more than) \d+ (?:new )?{image}"),
        format!(r"\b{image} exceed(?:s|ed)? the api limit\b"),
        format!(r"\ba request may include (?:one|\d+) {image}"),
        format!(r"\b\d+ {image} may be provided in one prompt"),
        format!(r"\bonly supports? (?:one|\d+) {image}"),
        r"\bdata-uri per request\b".to_owned(),
        r"\btoo_many_images\b".to_owned(),
    ];
    Regex::new(&format!("(?i){}", alternatives.join("|"))).ok()
});

static LIMIT_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    [
        r"(?:at most|no more than|only supports?)\s+(\d+)\s+(?:new )?image",
        r"max(?:imum)?(?: allowed)? of\s+(\d+)",
        r"max(?:imum)? number of images\s*\((\d+)\)",
        r"\(max(?:imum)?:?\s*(\d+)\)",
        r"\bmax\s+(\d+)\s+images",
        r"exceeds (?:the )?limit\s*\(?(\d+)",
        r"number of images[^\d]*?\bto\s+(\d+)",
        r"data-uri per request:\s*(\d+)",
        r">\s*(\d+)",
    ]
    .into_iter()
    .filter_map(|pattern| Regex::new(&format!("(?i){pattern}")).ok())
    .collect()
});

/// Whether provider error text rejects the number of images, rather than their
/// byte size, page count, token cost, dimensions, or a generation quota.
#[must_use]
pub fn is_image_count_limit_error(text: &str) -> bool {
    if NON_COUNT_LIMIT_RE
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(text))
    {
        return false;
    }
    let masked = NON_COUNT_IMAGE_UNIT_RE.as_ref().map_or_else(
        || std::borrow::Cow::Borrowed(text),
        |re| re.replace_all(text, "_non_count_unit_"),
    );
    IMAGE_COUNT_LIMIT_RE
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(&masked))
}

/// Return the image ceiling stated by a count rejection, including zero.
///
/// The word `one` is accepted wherever a number can introduce an image count.
/// Values above 1000 are treated as misparsed byte sizes or request identifiers.
#[must_use]
pub fn image_count_limit_from_error(text: &str) -> Option<usize> {
    static ONE_IMAGE_RE: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(r"(?i)\bone ((?:new )?image)").ok());
    let normalized = ONE_IMAGE_RE.as_ref()?.replace_all(text, "1 $1");
    LIMIT_PATTERNS.iter().find_map(|pattern| {
        let captures = pattern.captures(&normalized)?;
        let stated = captures.get(1)?.as_str().parse::<usize>().ok()?;
        (stated <= MAX_STATED_CEILING).then_some(stated)
    })
}

/// Provider and model whose learned image ceiling is independent of every
/// other route in the same agent.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ImageCountRoute {
    provider: String,
    model: String,
}

impl ImageCountRoute {
    /// Construct a route key from its provider and model identifiers.
    #[must_use]
    pub fn new(provider: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
        }
    }

    /// Provider identifier.
    #[must_use]
    pub fn provider(&self) -> &str {
        &self.provider
    }

    /// Model identifier.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct RetirementBoundary {
    rows: Vec<Vec<[u8; 32]>>,
    retired: BTreeSet<usize>,
}

#[derive(Debug)]
struct RouteImageCount {
    ceiling: usize,
    boundary: RetirementBoundary,
}

/// Result of applying one learned ceiling to a request copy.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ImageCapOutcome {
    /// Number of images removed from the request copy.
    pub removed: usize,
    /// Whether the newest image-bearing tool screenshot was removed while the
    /// reserved user upload left room for a later capture.
    pub dropped_screenshot: bool,
}

/// Release a screenshot dedup record after the cap hid that screenshot.
///
/// The callback runs exactly once only when a later identical capture can fit.
/// A newest upload that fills the ceiling suppresses the release so recapturing
/// cannot retry a screenshot that would be dropped on every request.
pub fn release_dropped_screenshot_delivery(
    outcome: ImageCapOutcome,
    release: impl FnOnce(),
) -> bool {
    if !outcome.dropped_screenshot {
        return false;
    }
    release();
    true
}

/// Number of images effectively carried by one provider request.
#[must_use]
pub fn request_image_count(messages: &[Message]) -> usize {
    messages.iter().fold(0_usize, |total, message| {
        total.saturating_add(message.images.len())
    })
}

/// Whether a count rejection may trigger another attempt in the same turn.
///
/// The first stripped attempt may retry. Every later attempt must strictly
/// reduce the effective request image count, so an unchanged rejection cannot
/// consume an outer-loop retry budget or loop indefinitely.
#[must_use]
pub fn image_count_retry_permitted(
    previous_attempt: Option<usize>,
    current_attempt: usize,
    newly_removed: usize,
) -> bool {
    newly_removed > 0 && previous_attempt.is_none_or(|previous| current_attempt < previous)
}

/// Result of learning or lowering one route ceiling after a rejection.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ImageCountLearning {
    /// Number of images removed from the rejected request copy.
    pub removed: usize,
    /// Ceiling the next request on this route should use.
    pub limit: usize,
}

/// Agent-local learned ceilings and retirement boundaries, keyed by route.
#[derive(Debug, Default)]
pub struct ImageCountState {
    routes: BTreeMap<ImageCountRoute, RouteImageCount>,
}

impl ImageCountState {
    /// Apply an already learned ceiling. Unknown routes are left untouched.
    pub fn apply_learned_limit(
        &mut self,
        route: &ImageCountRoute,
        messages: &mut [Message],
    ) -> ImageCapOutcome {
        let Some(learned) = self.routes.get_mut(route) else {
            return ImageCapOutcome::default();
        };
        cap_route_images(messages, learned.ceiling, &mut learned.boundary)
    }

    /// Learn a route ceiling from one rejection and apply it to this request.
    ///
    /// An unstated rejection guesses half the images currently in the copied
    /// request, never below the newest real user upload's own image count.
    /// Nothing is cached when the reserved upload alone exceeds the ceiling and
    /// no older image can be retired.
    pub fn learn_limit(
        &mut self,
        route: &ImageCountRoute,
        error_text: &str,
        messages: &mut [Message],
    ) -> ImageCountLearning {
        let stated = image_count_limit_from_error(error_text);
        let guessed = stated.unwrap_or_else(|| guessed_limit(messages));
        let previous = self.routes.get(route).map(|learned| learned.ceiling);
        let limit = previous.map_or(guessed, |ceiling| ceiling.min(guessed));
        if previous.is_none()
            && self.routes.len() >= MAX_LEARNED_ROUTES
            && let Some(oldest) = self.routes.keys().next().cloned()
        {
            self.routes.remove(&oldest);
        }
        let learned = self.routes.entry(route.clone()).or_insert(RouteImageCount {
            ceiling: limit,
            boundary: RetirementBoundary::default(),
        });
        learned.ceiling = limit;
        let outcome = cap_route_images(messages, limit, &mut learned.boundary);
        if outcome.removed == 0 {
            if let Some(ceiling) = previous {
                learned.ceiling = ceiling;
            } else {
                self.routes.remove(route);
            }
        }
        ImageCountLearning {
            removed: outcome.removed,
            limit,
        }
    }

    /// Number of routes currently holding a learned ceiling.
    #[must_use]
    pub fn len(&self) -> usize {
        self.routes.len()
    }

    /// Whether no route has learned a ceiling.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.routes.is_empty()
    }

    /// Return the ceiling learned for `route`, when one is cached.
    #[must_use]
    pub fn ceiling(&self, route: &ImageCountRoute) -> Option<usize> {
        self.routes.get(route).map(|learned| learned.ceiling)
    }
}

fn guessed_limit(messages: &[Message]) -> usize {
    let total = messages
        .iter()
        .map(|message| message.images.len())
        .sum::<usize>();
    let reserved = latest_user_index(messages)
        .and_then(|index| messages.get(index))
        .map_or(0, |message| message.images.len());
    (total / 2).max(1).max(reserved)
}

fn latest_user_index(messages: &[Message]) -> Option<usize> {
    messages
        .iter()
        .rposition(|message| message.role == Role::User && !is_user_role_scaffolding(message))
}

fn image_identities(message: &Message) -> Vec<[u8; 32]> {
    message
        .images
        .iter()
        .map(|image| {
            let mut hash = Sha256::new();
            hash.update(image.media_type.as_bytes());
            hash.update([0]);
            hash.update(image.data_base64.as_bytes());
            hash.update([0]);
            hash.update(image.detail.as_deref().unwrap_or_default().as_bytes());
            hash.finalize().into()
        })
        .collect()
}

fn cap_route_images(
    messages: &mut [Message],
    limit: usize,
    boundary: &mut RetirementBoundary,
) -> ImageCapOutcome {
    let latest_user = latest_user_index(messages);
    let newest_screenshot = messages
        .iter()
        .rposition(|message| message.role == Role::Tool && !message.images.is_empty());
    let has_room = latest_user
        .and_then(|index| messages.get(index))
        .is_none_or(|message| message.images.len() < limit);
    let removed = strip_images_to_count_limit(messages, limit, boundary);
    let dropped_screenshot = removed > 0
        && has_room
        && newest_screenshot
            .and_then(|index| messages.get(index))
            .is_some_and(|message| message.images.is_empty());
    ImageCapOutcome {
        removed,
        dropped_screenshot,
    }
}

fn strip_images_to_count_limit(
    messages: &mut [Message],
    limit: usize,
    boundary: &mut RetirementBoundary,
) -> usize {
    let latest_user = latest_user_index(messages);
    let images = messages
        .iter()
        .enumerate()
        .filter_map(|(index, message)| {
            let keys = image_identities(message);
            (!keys.is_empty()).then_some((index, keys))
        })
        .collect::<Vec<_>>();
    let rows = images
        .iter()
        .map(|(_, keys)| keys.clone())
        .collect::<Vec<_>>();
    let reserved = latest_user
        .and_then(|latest| {
            images
                .iter()
                .find(|(index, _)| *index == latest)
                .map(|(_, keys)| keys.len())
        })
        .unwrap_or(0);
    if reserved > limit {
        return 0;
    }
    let carriers = images
        .iter()
        .enumerate()
        .filter_map(|(position, (index, _))| (Some(*index) != latest_user).then_some(position))
        .collect::<Vec<_>>();
    let current_count = rows.iter().map(Vec::len).sum::<usize>();
    let already_trimmed = images
        .iter()
        .enumerate()
        .filter(|(position, _)| !boundary.retired.contains(position))
        .map(|(_, (_, keys))| keys.clone())
        .collect::<Vec<_>>();
    if current_count <= limit && rows == already_trimmed {
        return 0;
    }
    let held = if boundary.rows == rows[..boundary.rows.len().min(rows.len())]
        && boundary.rows.len() <= rows.len()
    {
        boundary
            .retired
            .intersection(&carriers.iter().copied().collect())
            .copied()
            .collect::<BTreeSet<_>>()
    } else {
        BTreeSet::new()
    };
    let live = carriers
        .iter()
        .copied()
        .filter(|position| !held.contains(position))
        .collect::<Vec<_>>();
    let live_count = live
        .iter()
        .map(|position| rows.get(*position).map_or(0, Vec::len))
        .sum::<usize>();
    let mut excess = live_count.saturating_add(reserved).saturating_sub(limit);
    let mut retired = held;
    for position in &live {
        if excess == 0 {
            break;
        }
        retired.insert(*position);
        excess = excess.saturating_sub(rows.get(*position).map_or(0, Vec::len));
    }
    boundary.rows = rows;
    boundary.retired.clone_from(&retired);
    let mut removed = 0_usize;
    for position in retired {
        let Some((message_index, keys)) = images.get(position) else {
            continue;
        };
        let Some(message) = messages.get_mut(*message_index) else {
            continue;
        };
        let note = if message.role == Role::Tool {
            DROPPED_SCREENSHOT_NOTE
        } else {
            DROPPED_IMAGE_NOTE
        };
        if message.images.is_empty() {
            continue;
        }
        message.images.clear();
        if !message.content.contains(note) {
            if !message.content.is_empty() {
                message.content.push('\n');
            }
            message.content.push_str(note);
        }
        removed = removed.saturating_add(keys.len());
    }
    removed
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use hermes_core::{ImageInput, STEER_DISPLAY_KIND};

    use super::*;

    fn image(tag: &str) -> ImageInput {
        ImageInput {
            media_type: "image/png".to_owned(),
            data_base64: format!("fixture-{tag}"),
            detail: None,
        }
    }

    fn user(images: &[&str]) -> Message {
        Message::with_images(
            "user fixture",
            images.iter().map(|tag| image(tag)).collect(),
        )
    }

    fn shot(tag: &str) -> Message {
        let mut message = Message::tool_result("call", "browser", "shot");
        message.images = vec![image(tag)];
        message
    }

    fn tags(messages: &[Message]) -> Vec<String> {
        messages
            .iter()
            .flat_map(|message| &message.images)
            .map(|image| {
                image
                    .data_base64
                    .strip_prefix("fixture-")
                    .unwrap_or_default()
                    .to_owned()
            })
            .collect()
    }

    fn route() -> ImageCountRoute {
        ImageCountRoute::new("hosted", "vision")
    }

    #[test]
    fn count_rejection_corpus_classifies_and_parses_stated_ceilings() {
        let cases = [
            ("Too many images in request: 31 > 30", Some(30)),
            (
                "Too many images were provided, we currently limit the number of images per conversation to 60",
                Some(60),
            ),
            ("Exceeded limit on max data-uri per request: 250", Some(250)),
            ("At most 2 image(s) may be provided in one prompt.", Some(2)),
            ("At most 0 image(s) may be provided in one prompt.", Some(0)),
            ("Image count 5 exceeds limit 2 per request.", Some(2)),
            (
                "this model only supports one image while more than one image requested",
                Some(1),
            ),
            (
                "Invalid data for image - reason too many images in request (max 32)",
                Some(32),
            ),
            (
                "request contains 52 images, exceeding the maximum of 50 allowed per request",
                Some(50),
            ),
            (
                "Total number of images exceeds the maximum allowed of 20.",
                Some(20),
            ),
            ("Image count exceeds limit: 101 (max: 100)", Some(100)),
            (
                "Exceeded maximum number of images (50) allowed in the request.",
                Some(50),
            ),
            (
                "Too many images: max 600 images per request, got 601",
                Some(600),
            ),
            (
                "The number of the input image (54) exceeds the limit (50).",
                Some(50),
            ),
            ("this model takes at most 4 new images per turn", Some(4)),
            (
                "Too much media: 0 document pages + 102 images > 100",
                Some(100),
            ),
            ("too many images and documents: 104 + 1 > 100", Some(100)),
            ("too much media", None),
        ];
        for (text, ceiling) in cases {
            assert!(is_image_count_limit_error(text), "{text}");
            assert_eq!(image_count_limit_from_error(text), ceiling, "{text}");
            assert!(is_image_count_limit_error(&text.to_uppercase()), "{text}");
        }
    }

    #[test]
    fn size_page_token_pixel_and_generation_rejections_are_not_count_caps() {
        for text in [
            "PDF has 501 pages, which exceeds the 100-page limit.",
            "Image total pixels exceeds maximum allowed size (5242880px), actual: 5529600px",
            "The image you provided requires 47628 patches after processing, exceeding the limit of 30000.",
            "messages.12.content.1.image.source.base64: image exceeds 10 MB maximum",
            "too much media: max 10 MB",
            "too many images: 10MB",
            "too many images for your daily quota",
            "too many images for your daily limit",
            "Image exceeds the maximum image size of 5MB",
            "image exceeds the maximum allowed image dimensions of 8000x8000 pixels",
            "The number of image tokens (9000) exceeds the maximum allowed",
            "too many PDF pages: max 100",
            "You've reached your image generation limit.",
            "You have reached your daily limit of 10 images.",
            "Model supports at most 8192 output tokens",
        ] {
            assert!(!is_image_count_limit_error(text), "{text}");
        }
        assert_eq!(
            image_count_limit_from_error("too much media (max: 1001)"),
            None
        );
    }

    #[test]
    fn learning_keeps_newest_upload_and_history_is_untouched() {
        let mut state = ImageCountState::default();
        let history = vec![shot("t0"), shot("t1"), user(&["upload"]), shot("newest")];
        let mut attempt = history.clone();
        let learned =
            state.learn_limit(&route(), "Too many images in request: 4 > 2", &mut attempt);
        assert_eq!(
            learned,
            ImageCountLearning {
                removed: 2,
                limit: 2
            }
        );
        assert_eq!(tags(&attempt), ["upload", "newest"]);
        assert_eq!(tags(&history), ["t0", "t1", "upload", "newest"]);
        assert_eq!(state.ceiling(&route()), Some(2));

        let mut other = vec![shot("a"), shot("b"), shot("c")];
        assert_eq!(
            state.apply_learned_limit(&ImageCountRoute::new("hosted", "other"), &mut other),
            ImageCapOutcome::default()
        );
        assert_eq!(tags(&other), ["a", "b", "c"]);
    }

    #[test]
    fn unstated_ceiling_never_guesses_below_newest_upload() {
        let mut state = ImageCountState::default();
        let mut attempt = vec![user(&["old"]), user(&["n1", "n2", "n3"])];
        let learned = state.learn_limit(&route(), "too much media", &mut attempt);
        assert_eq!(
            learned,
            ImageCountLearning {
                removed: 1,
                limit: 3
            }
        );
        assert_eq!(tags(&attempt), ["n1", "n2", "n3"]);

        let mut state = ImageCountState::default();
        let mut repeat = vec![
            user(&["old"]),
            shot("shot-1"),
            shot("shot-2"),
            user(&["upload"]),
        ];
        let first = state.learn_limit(&route(), "too much media", &mut repeat);
        assert_eq!(first.limit, 2);
        let second = state.learn_limit(&route(), "too much media", &mut repeat);
        assert_eq!(second.limit, 1);
        assert_eq!(tags(&repeat), ["upload"]);
    }

    #[test]
    fn zero_ceiling_switches_off_older_images_but_reserved_over_cap_does_not_learn() {
        let mut state = ImageCountState::default();
        let mut screenshots = vec![
            shot("a"),
            Message::assistant("answer", None, Vec::new()),
            shot("b"),
        ];
        let learned = state.learn_limit(
            &route(),
            "At most 0 image(s) may be provided in one prompt.",
            &mut screenshots,
        );
        assert_eq!(
            learned,
            ImageCountLearning {
                removed: 2,
                limit: 0
            }
        );
        assert_eq!(tags(&screenshots), Vec::<String>::new());
        assert_eq!(state.ceiling(&route()), Some(0));

        let mut other = ImageCountState::default();
        let mut upload = vec![shot("old"), user(&["upload"])];
        let learned = other.learn_limit(
            &route(),
            "At most 0 image(s) may be provided in one prompt.",
            &mut upload,
        );
        assert_eq!(
            learned,
            ImageCountLearning {
                removed: 0,
                limit: 0
            }
        );
        assert_eq!(other.len(), 0);
        assert_eq!(tags(&upload), ["old", "upload"]);
    }

    #[test]
    fn identity_boundary_never_restores_old_images_and_restarts_after_an_edit() {
        let route = route();
        let mut state = ImageCountState::default();
        state.learn_limit(
            &route,
            "too many images in request: 2 > 1",
            &mut [user(&["u0"]), user(&["u1"])],
        );
        let u0 = user(&["u0"]);
        let u1 = user(&["u1"]);
        let text = Message::user("text only");
        let u2 = user(&["u2"]);
        let mut sent = Vec::new();
        for step in [
            vec![u0.clone(), u1.clone()],
            vec![u0.clone(), u1.clone(), text.clone()],
            vec![u0.clone(), u1, text, u2],
        ] {
            let mut attempt = step;
            state.apply_learned_limit(&route, &mut attempt);
            assert!(attempt[0].content.contains(DROPPED_IMAGE_NOTE));
            sent.push(attempt);
        }
        assert_eq!(tags(&sent[2]), ["u2"]);
        assert_eq!(
            sent[1][0], sent[2][0],
            "the retired prefix row stays byte-identical"
        );
        assert!(sent[1][0].content.contains(DROPPED_IMAGE_NOTE));

        let mut edited = vec![user(&["u0"]), Message::user("what was in it?")];
        state.apply_learned_limit(&route, &mut edited);
        assert_eq!(
            tags(&edited),
            ["u0"],
            "undo re-evaluates instead of holding a stale retirement"
        );
    }

    #[test]
    fn already_dropped_images_do_not_count_twice_toward_the_ceiling() {
        let mut state = ImageCountState::default();
        let mut attempt = vec![shot("old"), user(&["upload"]), shot("newest")];
        state.learn_limit(&route(), "too many images in request: 3 > 2", &mut attempt);
        assert_eq!(tags(&attempt), ["upload", "newest"]);
        let removed = state.apply_learned_limit(&route(), &mut attempt);
        assert_eq!(removed.removed, 0);
        assert_eq!(tags(&attempt), ["upload", "newest"]);
    }

    #[test]
    fn internal_mid_turn_prompt_does_not_evict_the_user_upload() {
        let mut state = ImageCountState::default();
        let mut attempt = vec![user(&["upload"]), shot("capture")];
        state.learn_limit(&route(), "too many images in request: 2 > 1", &mut attempt);
        let mut scaffolding = Message::user("continue from where you stopped");
        scaffolding.display_kind = Some(STEER_DISPLAY_KIND.to_owned());
        attempt.push(scaffolding);
        state.apply_learned_limit(&route(), &mut attempt);
        assert_eq!(tags(&attempt), ["upload"]);
        assert!(attempt[1].content.contains(DROPPED_SCREENSHOT_NOTE));
    }

    #[test]
    fn fixed_notes_and_prefix_changes_are_stable_across_alternating_content() {
        for limit in [1, 2, 3] {
            let mut state = ImageCountState::default();
            let mut initial = vec![user(&["u0"]), shot("s0"), user(&["u1"])];
            state.learn_limit(
                &route(),
                &format!("too many images in request: 3 > {limit}"),
                &mut initial,
            );
            let first = initial.clone();
            state.apply_learned_limit(&route(), &mut initial);
            assert_eq!(
                initial, first,
                "retrying an already trimmed request is idempotent"
            );
            for message in &initial {
                if message.images.is_empty() && message.role != Role::Assistant {
                    assert!(
                        message.content.contains(DROPPED_IMAGE_NOTE)
                            || message.content.contains(DROPPED_SCREENSHOT_NOTE)
                            || !message.content.contains("omitted")
                    );
                }
            }
            initial.push(Message::user("text only"));
            let text_only = initial.clone();
            state.apply_learned_limit(&route(), &mut initial);
            assert_eq!(&initial[..text_only.len()], text_only.as_slice());
            initial.push(user(&["u2"]));
            state.apply_learned_limit(&route(), &mut initial);
            for (before, after) in text_only.iter().zip(&initial) {
                if before != after {
                    assert_ne!(before.images.len(), 0);
                    assert_eq!(after.images, Vec::new());
                }
            }
        }
    }

    #[test]
    fn dropped_newest_screenshot_requests_redelivery_only_when_there_is_room() {
        let mut state = ImageCountState::default();
        let mut no_room = vec![user(&["upload"]), shot("capture")];
        state.learn_limit(&route(), "too many images in request: 2 > 1", &mut no_room);
        let outcome = state.apply_learned_limit(&route(), &mut no_room);
        let mut delivered = true;
        assert!(!release_dropped_screenshot_delivery(outcome, || {
            delivered = false;
        }));
        assert!(
            delivered,
            "a full upload keeps the capture ledger untouched"
        );

        let mut room = vec![
            user(&["upload"]),
            shot("capture"),
            Message::user("and now?"),
        ];
        let outcome = state.apply_learned_limit(&route(), &mut room);
        assert!(release_dropped_screenshot_delivery(outcome, || {
            delivered = false;
        }));
        assert!(!delivered, "the hidden capture must be delivered again");
        assert_eq!(tags(&room), ["upload"]);
    }

    #[test]
    fn retries_require_a_strict_effective_image_count_decrease() {
        assert!(image_count_retry_permitted(None, 3, 1));
        assert!(image_count_retry_permitted(Some(4), 3, 1));
        assert!(!image_count_retry_permitted(Some(3), 3, 1));
        assert!(!image_count_retry_permitted(Some(2), 3, 1));
        assert!(!image_count_retry_permitted(None, 3, 0));
        assert_eq!(request_image_count(&[user(&["a", "b"]), shot("c")]), 3);
    }

    #[test]
    fn an_already_omitted_screenshot_never_counts_or_releases_twice() {
        let mut state = ImageCountState::default();
        let mut attempt = vec![shot("capture")];
        let first = state.learn_limit(
            &route(),
            "At most 0 image(s) may be provided in one prompt.",
            &mut attempt,
        );
        assert_eq!(first.removed, 1);
        assert!(attempt[0].content.contains(DROPPED_SCREENSHOT_NOTE));
        assert_eq!(
            state.apply_learned_limit(&route(), &mut attempt),
            ImageCapOutcome::default()
        );
        assert_eq!(
            state.apply_learned_limit(&route(), &mut attempt),
            ImageCapOutcome::default()
        );
    }
}
