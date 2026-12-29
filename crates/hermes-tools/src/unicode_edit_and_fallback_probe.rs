//! Unicode-safe canonical edits, endpoint and fallback probes, GitHub auth
//! fallback, markdown table link metadata, and macOS Option input handling.
//!
//! The module is deliberately independent of process and network APIs so every
//! decision is deterministic and testable. It ports the newest upstream rules:
//!
//! - canonical-form edits retry with the other Unicode form, preserve text the
//!   conversion cannot round-trip, and never cut a longer combining sequence;
//! - endpoint validation reuses the key a chat would send, ranks `/models`
//!   probes, explains a 401 by the key that was sent, and accepts any reachable
//!   onboarding path;
//! - fallback entries carry a credential pointer rather than an expanded
//!   secret, and a cancelled picker changes nothing;
//! - a stale spare GitHub login does not override the active login;
//! - table cells retain each link's own target index through wrapping, and bare
//!   URLs end where prose ends them;
//! - macOS Option-composed ASCII punctuation is typed instead of sent as Meta.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde_json::Value;
use url::Url;

/// A Unicode canonical normalization form supported by the edit matcher.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum CanonicalForm {
    /// Canonically composed form.
    Nfc,
    /// Canonically decomposed form.
    Nfd,
}

impl CanonicalForm {
    /// Normalize text into this form.
    ///
    /// Hangul is composed and decomposed algorithmically. Latin precomposed
    /// characters through Latin Extended Additional use the canonical tables
    /// embedded below; text outside those tables is preserved unchanged.
    pub fn normalize(self, text: &str) -> String {
        match self {
            Self::Nfc => normalize_nfc(text),
            Self::Nfd => normalize_nfd(text),
        }
    }
}

/// Result of a canonical-aware edit.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct CanonicalEditResult {
    /// Text after the edit, or the original text on a miss.
    pub content: String,
    /// Number of replaced occurrences.
    pub replacements: usize,
    /// Whether the match required retrying in the other canonical form.
    pub canonical_retry: bool,
    /// Fail-closed diagnostic on a miss.
    pub error: Option<String>,
}

impl CanonicalEditResult {
    /// Whether the edit replaced at least one occurrence.
    pub fn is_success(&self) -> bool {
        self.error.is_none() && self.replacements > 0
    }
}

/// Replace canonically equivalent text while preserving the file's form.
///
/// The first attempt is byte-exact. When it misses, old and new strings are
/// normalized into the other canonical form and the precise search is retried.
/// A canonical retry accepts only whole-character boundaries, so a short
/// letter cannot edit a prefix of a longer Hangul syllable or an accented
/// grapheme. `new_string` is normalized only when it is wholly stable in the
/// opposite form; otherwise it is written exactly as sent.
pub fn canonical_find_and_replace(
    content: &str,
    old_string: &str,
    new_string: &str,
    replace_all: bool,
) -> CanonicalEditResult {
    if old_string.is_empty() {
        return no_match_result(content);
    }
    if let Some((edited, count)) = replace_exact(content, old_string, new_string, replace_all) {
        return CanonicalEditResult {
            content: edited,
            replacements: count,
            canonical_retry: false,
            error: None,
        };
    }
    for (form, opposite) in [
        (CanonicalForm::Nfc, CanonicalForm::Nfd),
        (CanonicalForm::Nfd, CanonicalForm::Nfc),
    ] {
        let normalized_old = form.normalize(old_string);
        if normalized_old == old_string {
            continue;
        }
        let normalized_new = if opposite.normalize(new_string) == new_string {
            form.normalize(new_string)
        } else {
            new_string.to_owned()
        };
        if let Some((edited, count)) =
            replace_exact(content, &normalized_old, &normalized_new, replace_all)
        {
            return CanonicalEditResult {
                content: edited,
                replacements: count,
                canonical_retry: true,
                error: None,
            };
        }
    }
    no_match_result(content)
}

/// Alias matching the upstream fuzzy-file vocabulary.
pub fn fuzzy_find_and_replace(
    content: &str,
    old_string: &str,
    new_string: &str,
    replace_all: bool,
) -> CanonicalEditResult {
    canonical_find_and_replace(content, old_string, new_string, replace_all)
}

/// Build the standard no-match result.
fn no_match_result(content: &str) -> CanonicalEditResult {
    CanonicalEditResult {
        content: content.to_owned(),
        replacements: 0,
        canonical_retry: false,
        error: Some("Could not find a match for old_string in the file".to_owned()),
    }
}

/// Replace literal occurrences, rejecting every boundary inside a grapheme.
///
/// Both the exact pass and the canonical retry use this guard. An edit that
/// would start or end inside a combining sequence, a Hangul syllable, a ZWJ
/// emoji sequence, a regional-indicator pair, a variation-selector sequence, a
/// skin-tone sequence, or a CRLF pair is skipped rather than split.
fn replace_exact(
    content: &str,
    old_string: &str,
    new_string: &str,
    replace_all: bool,
) -> Option<(String, usize)> {
    if old_string.is_empty() {
        return None;
    }
    let mut selected = Vec::new();
    let mut last_end = 0;
    for (start, matched) in content.match_indices(old_string) {
        let end = start.checked_add(matched.len())?;
        if start < last_end {
            continue;
        }
        if splits_character(content, start) || splits_character(content, end) {
            continue;
        }
        selected.push((start, end));
        last_end = end;
        if !replace_all {
            break;
        }
    }
    if selected.is_empty() {
        return None;
    }
    let mut output = String::with_capacity(content.len());
    let mut cursor = 0;
    for (start, end) in &selected {
        output.push_str(content.get(cursor..*start)?);
        output.push_str(new_string);
        cursor = *end;
    }
    output.push_str(content.get(cursor..)?);
    Some((output, selected.len()))
}

/// Whether a boundary at `index` would split one grapheme cluster.
///
/// The caller checks this at both the start and end of a match, so a match that
/// begins or ends with a joining scalar is refused even when its own slice
/// looks well-formed. A following combining mark, Hangul continuation,
/// variation selector, skin-tone modifier, or ZWJ joins the character before
/// it. A preceding ZWJ joins the following scalar into the same emoji cluster.
/// A regional indicator joins the previous indicator only while that run has
/// an odd length, so a complete pair remains editable. CRLF is always kept
/// together. A Hangul leading jamo joins a following leading jamo or
/// precomposed syllable, and an LV syllable joins a trailing jamo.
fn splits_character(text: &str, index: usize) -> bool {
    let next = text.get(index..).and_then(|rest| rest.chars().next());
    let previous = text
        .get(..index)
        .and_then(|prefix| prefix.chars().next_back());
    let (Some(previous), Some(next)) = (previous, next) else {
        return false;
    };
    if previous == '\r' && next == '\n' {
        return true;
    }
    if is_grapheme_extension(next) || is_zero_width_joiner(previous) {
        return true;
    }
    if is_regional_indicator(previous)
        && is_regional_indicator(next)
        && !regional_indicator_run_before(text, index).is_multiple_of(2)
    {
        return true;
    }
    (is_hangul_leading_jamo(previous) && (is_hangul_leading_jamo(next) || is_hangul_syllable(next)))
        || (is_hangul_lv_syllable(previous) && is_hangul_trailing_jamo(next))
}

/// Whether a scalar extends the preceding character instead of starting one.
fn is_grapheme_extension(ch: char) -> bool {
    is_combining_mark(ch)
        || is_hangul_continuation(ch)
        || is_zero_width_joiner(ch)
        || is_variation_selector(ch)
        || is_skin_tone_modifier(ch)
}

/// Whether a scalar is the emoji zero-width joiner.
fn is_zero_width_joiner(ch: char) -> bool {
    ch == '\u{200D}'
}

/// Whether a scalar is a variation selector.
fn is_variation_selector(ch: char) -> bool {
    matches!(u32::from(ch), 0xFE00..=0xFE0F | 0xE0100..=0xE01EF)
}

/// Whether a scalar is an emoji skin-tone modifier.
fn is_skin_tone_modifier(ch: char) -> bool {
    matches!(u32::from(ch), 0x1F3FB..=0x1F3FF)
}

/// Whether a scalar is a regional-indicator symbol.
fn is_regional_indicator(ch: char) -> bool {
    matches!(u32::from(ch), 0x1F1E6..=0x1F1FF)
}

/// Count the consecutive regional indicators immediately before `index`.
fn regional_indicator_run_before(text: &str, index: usize) -> usize {
    text.get(..index)
        .unwrap_or_default()
        .chars()
        .rev()
        .take_while(|ch| is_regional_indicator(*ch))
        .count()
}

/// Whether a scalar is a Hangul vowel or final jamo.
fn is_hangul_continuation(ch: char) -> bool {
    matches!(u32::from(ch), 0x1160..=0x11FF | 0xD7B0..=0xD7FF)
}

/// Whether a scalar is a Hangul leading jamo (choseong).
fn is_hangul_leading_jamo(ch: char) -> bool {
    matches!(u32::from(ch), 0x1100..=0x115F | 0xA960..=0xA97C)
}

/// Whether a scalar is a precomposed Hangul syllable.
fn is_hangul_syllable(ch: char) -> bool {
    matches!(u32::from(ch), 0xAC00..=0xD7A3)
}

/// Whether a scalar is an LV (vowel-final) Hangul syllable.
fn is_hangul_lv_syllable(ch: char) -> bool {
    is_hangul_syllable(ch) && (u32::from(ch) - 0xAC00).is_multiple_of(28)
}

/// Whether a scalar is a Hangul trailing consonant (jongseong).
fn is_hangul_trailing_jamo(ch: char) -> bool {
    matches!(u32::from(ch), 0x11A8..=0x11FF | 0xD7CB..=0xD7FB)
}

/// Whether a scalar is a Unicode combining mark in a range relevant to this
/// matcher.
#[allow(clippy::too_many_lines)]
fn is_combining_mark(ch: char) -> bool {
    combining_class(ch) != 0
        || matches!(
            u32::from(ch),
            0x0300..=0x036F
                | 0x0483..=0x0489
                | 0x0591..=0x05BD
                | 0x05BF
                | 0x05C1..=0x05C2
                | 0x05C4..=0x05C5
                | 0x0610..=0x061A
                | 0x064B..=0x065F
                | 0x0670
                | 0x06D6..=0x06ED
                | 0x0711
                | 0x0730..=0x074A
                | 0x07A6..=0x07B0
                | 0x0816..=0x082D
                | 0x08D3..=0x0903
                | 0x093A..=0x094F
                | 0x0951..=0x0957
                | 0x0962..=0x0963
                | 0x0981..=0x0983
                | 0x09BC
                | 0x09BE..=0x09CD
                | 0x0A01..=0x0A03
                | 0x0A3C
                | 0x0A3E..=0x0A4D
                | 0x0A81..=0x0A83
                | 0x0ABC..=0x0ACD
                | 0x0B01..=0x0B03
                | 0x0B3C..=0x0B4D
                | 0x0C00..=0x0C04
                | 0x0C3E..=0x0C56
                | 0x0D00..=0x0D03
                | 0x0D3B..=0x0D4D
                | 0x0E31
                | 0x0E34..=0x0E3A
                | 0x0E47..=0x0E4E
                | 0x0EB1
                | 0x0EB4..=0x0EBC
                | 0x0EC8..=0x0ECD
                | 0x0F18..=0x0F19
                | 0x0F35
                | 0x0F37
                | 0x0F39
                | 0x0F71..=0x0F84
                | 0x0F86..=0x0F87
                | 0x0F8D..=0x0FBC
                | 0x102B..=0x103E
                | 0x1056..=0x1059
                | 0x105E..=0x1060
                | 0x1062..=0x1064
                | 0x1067..=0x106D
                | 0x1071..=0x1074
                | 0x1082..=0x108D
                | 0x108F
                | 0x109A..=0x109D
                | 0x135D..=0x135F
                | 0x1712..=0x1714
                | 0x1732..=0x1734
                | 0x1752..=0x1753
                | 0x1772..=0x1773
                | 0x17B4..=0x17D3
                | 0x17DD
                | 0x180B..=0x180F
                | 0x1885..=0x1886
                | 0x18A9
                | 0x1920..=0x192B
                | 0x1930..=0x193B
                | 0x1A17..=0x1A1B
                | 0x1A55..=0x1A7F
                | 0x1AB0..=0x1AFF
                | 0x1B00..=0x1B04
                | 0x1B34..=0x1B44
                | 0x1B6B..=0x1B73
                | 0x1B80..=0x1B82
                | 0x1BA1..=0x1BAD
                | 0x1BE6..=0x1BF3
                | 0x1C24..=0x1C37
                | 0x1CD0..=0x1CD2
                | 0x1CD4..=0x1CE8
                | 0x1CED
                | 0x1CF2..=0x1CF4
                | 0x1DC0..=0x1DFF
                | 0x20D0..=0x20F0
                | 0x2CEF..=0x2CF1
                | 0x2D7F
                | 0x2DE0..=0x2DFF
                | 0x302A..=0x302F
                | 0x3099..=0x309A
                | 0xA66F
                | 0xA674..=0xA67D
                | 0xA69E..=0xA69F
                | 0xA6F0..=0xA6F1
                | 0xA802
                | 0xA806
                | 0xA80B
                | 0xA823..=0xA827
                | 0xA880..=0xA881
                | 0xA8B4..=0xA8C5
                | 0xA8E0..=0xA8F1
                | 0xA926..=0xA92D
                | 0xA947..=0xA953
                | 0xA980..=0xA983
                | 0xA9B3..=0xA9C0
                | 0xAA29..=0xAA36
                | 0xAA43
                | 0xAA4C..=0xAA4D
                | 0xAA7B..=0xAA7D
                | 0xAAB0
                | 0xAAB2..=0xAAB4
                | 0xAAB7..=0xAAB8
                | 0xAABE..=0xAABF
                | 0xAAC1
                | 0xAAEB..=0xAAEF
                | 0xAAF5..=0xAAF6
                | 0xABE3..=0xABEA
                | 0xABEC..=0xABED
                | 0xFB1E
                | 0xFE00..=0xFE0F
                | 0xFE20..=0xFE2F
                | 0x101FD
                | 0x102E0
                | 0x10376..=0x1037A
                | 0x10A01..=0x10A0F
                | 0x10A38..=0x10A3F
                | 0x10AE5..=0x10AE6
                | 0x11000..=0x11002
                | 0x11038..=0x11046
                | 0x1107F..=0x11082
                | 0x110B0..=0x110BA
                | 0x11100..=0x11102
                | 0x11127..=0x11134
                | 0x11173
                | 0x11180..=0x11182
                | 0x111B3..=0x111C0
                | 0x1122C..=0x11237
                | 0x112DF..=0x112EA
                | 0x11300..=0x11303
                | 0x1133B..=0x1134D
                | 0x114B0..=0x114C3
                | 0x115AF..=0x115C0
                | 0x11630..=0x11640
                | 0x116AB..=0x116B7
                | 0x1171D..=0x1172B
                | 0x11C2F..=0x11C3F
                | 0x11CA9..=0x11CB6
                | 0x16AF0..=0x16AF4
                | 0x16B30..=0x16B36
                | 0x1BC9D..=0x1BC9E
                | 0x1D165..=0x1D169
                | 0x1D16D..=0x1D172
                | 0x1D17B..=0x1D182
                | 0x1D185..=0x1D18B
                | 0x1D1AA..=0x1D1AD
                | 0x1D242..=0x1D244
                | 0x1E000..=0x1E02A
                | 0x1E8D0..=0x1E8D6
                | 0x1E944..=0x1E94A
                | 0xE0100..=0xE01EF
        )
}

/// Canonical combining class for the marks that occur in the embedded tables.
fn combining_class(ch: char) -> u8 {
    match u32::from(ch) {
        0x0323 | 0x0324 | 0x0325 | 0x032D | 0x032E | 0x0330 | 0x0331 => 220,
        0x0327 | 0x0328 => 202,
        0x0300..=0x030C => 230,
        0x0315 => 232,
        0x031B => 216,
        0x0334..=0x0338 => 1,
        0x0345 => 240,
        0x0300..=0x036F => 230,
        0x1AB0..=0x1ACE => 230,
        0x1DC0..=0x1DFF => 220,
        0x20D0..=0x20FF | 0xFE20..=0xFE2F => 230,
        _ => 0,
    }
}

/// Decompose Hangul syllables algorithmically.
fn decompose_hangul(syllable: u32, output: &mut Vec<char>) {
    const S_BASE: u32 = 0xAC00;
    const L_BASE: u32 = 0x1100;
    const V_BASE: u32 = 0x1161;
    const T_BASE: u32 = 0x11A7;
    const T_COUNT: u32 = 28;
    const N_COUNT: u32 = 21 * T_COUNT;
    const S_COUNT: u32 = 19 * N_COUNT;
    if !(S_BASE..S_BASE + S_COUNT).contains(&syllable) {
        return;
    }
    let index = syllable - S_BASE;
    let lead = L_BASE + index / N_COUNT;
    let vowel = V_BASE + (index % N_COUNT) / T_COUNT;
    let trail = T_BASE + index % T_COUNT;
    if let Some(ch) = char::from_u32(lead) {
        output.push(ch);
    }
    if let Some(ch) = char::from_u32(vowel) {
        output.push(ch);
    }
    if trail != T_BASE {
        if let Some(ch) = char::from_u32(trail) {
            output.push(ch);
        }
    }
}

/// Recursively decompose one scalar using the canonical table and Hangul
/// algorithm.
fn decompose_into(ch: char, output: &mut Vec<char>) {
    let code = u32::from(ch);
    if (0xAC00..=0xD7A3).contains(&code) {
        decompose_hangul(code, output);
        return;
    }
    if let Ok(index) = DECOMPOSE.binary_search_by_key(&code, |entry| entry.0) {
        if let Some((_, first, second)) = DECOMPOSE.get(index) {
            if let Some(first) = char::from_u32(*first) {
                decompose_into(first, output);
            }
            if *second != 0 {
                if let Some(second) = char::from_u32(*second) {
                    decompose_into(second, output);
                }
            }
            return;
        }
    }
    output.push(ch);
}

/// Reorder combining marks by canonical combining class.
fn canonical_reorder(chars: &mut [char]) {
    let mut index = 1;
    while index < chars.len() {
        let class = combining_class(chars[index]);
        if class != 0 {
            let mut position = index;
            while position > 0 {
                let previous = combining_class(chars[position - 1]);
                if previous == 0 || previous <= class {
                    break;
                }
                chars.swap(position - 1, position);
                position -= 1;
            }
        }
        index += 1;
    }
}

/// Canonical decomposition form.
fn normalize_nfd(text: &str) -> String {
    let mut chars = Vec::with_capacity(text.chars().count());
    for ch in text.chars() {
        decompose_into(ch, &mut chars);
    }
    canonical_reorder(&mut chars);
    chars.into_iter().collect()
}

/// Compose a Hangul lead/vowel or syllable/trail pair.
fn compose_hangul(first: char, second: char) -> Option<char> {
    const S_BASE: u32 = 0xAC00;
    const L_BASE: u32 = 0x1100;
    const V_BASE: u32 = 0x1161;
    const T_BASE: u32 = 0x11A7;
    const L_COUNT: u32 = 19;
    const V_COUNT: u32 = 21;
    const T_COUNT: u32 = 28;
    const N_COUNT: u32 = V_COUNT * T_COUNT;
    const S_COUNT: u32 = L_COUNT * N_COUNT;
    let first = u32::from(first);
    let second = u32::from(second);
    if (L_BASE..L_BASE + L_COUNT).contains(&first) && (V_BASE..V_BASE + V_COUNT).contains(&second) {
        let lead = first - L_BASE;
        let vowel = second - V_BASE;
        return char::from_u32(S_BASE + (lead * V_COUNT + vowel) * T_COUNT);
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&first)
        && (first - S_BASE) % T_COUNT == 0
        && (T_BASE + 1..=T_BASE + 27).contains(&second)
    {
        return char::from_u32(first + (second - T_BASE));
    }
    None
}

/// Compose one canonical pair through the table.
fn compose_pair(first: char, second: char) -> Option<char> {
    if let Some(composed) = compose_hangul(first, second) {
        return Some(composed);
    }
    let first = u32::from(first);
    let second = u32::from(second);
    DECOMPOSE
        .iter()
        .find(|(_, base, mark)| *base == first && *mark != 0 && *mark == second)
        .and_then(|(composed, _, _)| char::from_u32(*composed))
}

/// Canonical composition form.
///
/// The current starter and the last combining class are tracked as the output
/// grows, so composition never rescans the result for each scalar.
fn normalize_nfc(text: &str) -> String {
    let decomposed = normalize_nfd(text);
    let mut output: Vec<char> = Vec::with_capacity(decomposed.chars().count());
    let mut last_starter: Option<usize> = None;
    let mut last_ccc = 0u8;
    for ch in decomposed.chars() {
        let class = combining_class(ch);
        if let Some(position) = last_starter {
            let blocked = if class == 0 {
                position + 1 != output.len()
            } else {
                last_ccc != 0 && last_ccc >= class
            };
            if !blocked && let Some(composed) = compose_pair(output[position], ch) {
                output[position] = composed;
                if class == 0 {
                    last_ccc = combining_class(composed);
                }
                continue;
            }
        }
        output.push(ch);
        if class == 0 {
            last_starter = Some(output.len() - 1);
        }
        last_ccc = class;
    }
    output.into_iter().collect()
}

/// One API key source used when validating a custom endpoint.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ApiKeySource {
    /// The key was typed into the validation form.
    Typed,
    /// The key was loaded from the saved endpoint.
    Saved,
    /// A saved key exists, but belongs to a different origin.
    Moved,
    /// No key was sent.
    NoKey,
}

impl ApiKeySource {
    /// The exact client-facing explanation for a 401 or 403.
    pub fn rejected_message(self) -> &'static str {
        match self {
            Self::Typed => "The endpoint rejected the API key.",
            Self::Saved => "The endpoint rejected the API key saved for this endpoint.",
            Self::Moved => {
                "The endpoint needs an API key. The key saved for this endpoint is for a different address, so it was not sent here: enter the key for this address."
            }
            Self::NoKey => "The endpoint needs an API key and none was sent: enter one.",
        }
    }
}

/// The key and explanation source selected for a validation probe.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct KeyResolution {
    /// Bearer key, or an empty string when no key was sent.
    pub key: String,
    /// Why this key was or was not sent.
    pub source: ApiKeySource,
}

/// A saved custom endpoint and the credentials that may belong to it.
#[derive(Debug, Clone, Default, Eq, PartialEq)]
pub struct CustomEndpoint {
    /// Settings row id.
    pub id: String,
    /// Human-readable name.
    pub name: String,
    /// Candidate address fields, in priority order.
    pub urls: Vec<String>,
    /// Environment variable that holds the key.
    pub key_env: Option<String>,
    /// Inline key or unresolved `${NAME}` template.
    pub api_key: Option<String>,
    /// Key selected by the endpoint's runtime credential pool.
    pub pooled_api_key: Option<String>,
}

/// The result of one `/models` HTTP probe.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum ProbePayload {
    /// JSON body.
    Json(Value),
    /// Non-JSON body.
    Text(String),
}

/// One `/models` probe response.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ProbeResponse {
    /// HTTP status.
    pub status: u16,
    /// Parsed or literal response body.
    pub payload: ProbePayload,
}

impl ProbeResponse {
    /// Build a JSON response.
    pub fn json(status: u16, payload: Value) -> Self {
        Self {
            status,
            payload: ProbePayload::Json(payload),
        }
    }

    /// Build a non-JSON response.
    pub fn text(status: u16, text: impl Into<String>) -> Self {
        Self {
            status,
            payload: ProbePayload::Text(text.into()),
        }
    }

    /// Whether the status is in the 2xx range.
    pub fn is_success(&self) -> bool {
        (200..300).contains(&self.status)
    }

    /// The JSON body, when this is a JSON response.
    pub fn json_payload(&self) -> Option<&Value> {
        match &self.payload {
            ProbePayload::Json(value) => Some(value),
            ProbePayload::Text(_) => None,
        }
    }

    /// Model ids advertised by an OpenAI-compatible body.
    pub fn model_ids(&self) -> Vec<String> {
        let Some(payload) = self.json_payload() else {
            return Vec::new();
        };
        let entries = if let Some(data) = payload.get("data").and_then(Value::as_array) {
            data.as_slice()
        } else if let Some(array) = payload.as_array() {
            array.as_slice()
        } else {
            return Vec::new();
        };
        entries
            .iter()
            .filter_map(|entry| {
                entry.as_str().map(ToOwned::to_owned).or_else(|| {
                    entry
                        .get("id")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned)
                })
            })
            .collect()
    }
}

/// The response selected from the typed and alternate `/models` paths.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ProbeSelection {
    /// Base URL whose `/models` path should be persisted.
    pub resolved_base_url: String,
    /// Selected response.
    pub response: ProbeResponse,
    /// Internal information rank.
    pub rank: u8,
}

/// Rank a probe response so a real catalog or auth refusal beats an SPA page.
pub fn probe_response_rank(response: &ProbeResponse) -> u8 {
    if response.is_success() {
        if !response.model_ids().is_empty() {
            return 5;
        }
        if response
            .json_payload()
            .is_some_and(|value| value.is_object() || value.is_array())
        {
            return 4;
        }
        return 1;
    }
    match response.status {
        401 | 403 => 3,
        404 => 0,
        _ => 2,
    }
}

/// Select between the URL as typed and its `/v1` alternate.
///
/// In onboarding (`connectivity`), any success beats any error except a key
/// refusal at the URL as typed, and the typed success is kept unless only the
/// alternate serves a model list. A 401 or 403 from the typed URL is always
/// selected first so an alternate catalog cannot hide the key refusal.
pub fn select_models_probe(
    base_url: &str,
    typed: Option<&ProbeResponse>,
    alternate: Option<&ProbeResponse>,
    connectivity: bool,
) -> Option<ProbeSelection> {
    let base = base_url.trim_end_matches('/');
    if let Some(response) = typed
        && matches!(response.status, 401 | 403)
    {
        return Some(ProbeSelection {
            resolved_base_url: base.to_owned(),
            response: response.clone(),
            rank: probe_response_rank(response),
        });
    }
    let alternate_url = if base.to_ascii_lowercase().ends_with("/v1") {
        base.get(..base.len().saturating_sub(3))
            .unwrap_or_default()
            .trim_end_matches('/')
            .to_owned()
    } else {
        format!("{base}/v1")
    };
    let candidates = [
        (base.to_owned(), typed, true),
        (alternate_url, alternate, false),
    ];
    let mut selected: Option<ProbeSelection> = None;
    let mut best_rank: i32 = -1;
    for (candidate_url, response, is_typed) in candidates {
        let Some(response) = response else {
            continue;
        };
        let mut rank = i32::from(probe_response_rank(response));
        if connectivity && response.is_success() {
            if is_typed && rank >= 4 {
                return Some(ProbeSelection {
                    resolved_base_url: candidate_url,
                    response: response.clone(),
                    rank: u8::try_from(rank).unwrap_or(0),
                });
            }
            if best_rank != 3 {
                rank = rank.max(4);
            }
        }
        if selected.is_none() || rank > best_rank {
            selected = Some(ProbeSelection {
                resolved_base_url: candidate_url,
                response: response.clone(),
                rank: u8::try_from(rank).unwrap_or(0),
            });
            best_rank = rank;
        }
        if best_rank == 5 {
            break;
        }
    }
    selected
}

/// The public result of a model-list probe.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct EndpointProbeResult {
    /// Whether the probe is usable.
    pub ok: bool,
    /// Whether an HTTP response was reached.
    pub reachable: bool,
    /// Client-facing explanation.
    pub message: String,
    /// Advertised model ids.
    pub models: Vec<String>,
    /// Base URL that served the selected response.
    pub resolved_base_url: Option<String>,
}

/// Turn a selected probe into the client-facing validation result.
pub fn validate_models_probe(
    typed_base_url: &str,
    selection: Option<&ProbeSelection>,
    key_source: ApiKeySource,
    connectivity: bool,
) -> EndpointProbeResult {
    let Some(selection) = selection else {
        let base = typed_base_url.trim_end_matches('/');
        return EndpointProbeResult {
            ok: false,
            reachable: false,
            message: format!("Could not reach {base}/models."),
            models: Vec::new(),
            resolved_base_url: None,
        };
    };
    if matches!(selection.response.status, 401 | 403) {
        return EndpointProbeResult {
            ok: false,
            reachable: true,
            message: key_source.rejected_message().to_owned(),
            models: Vec::new(),
            resolved_base_url: Some(selection.resolved_base_url.clone()),
        };
    }
    if !selection.response.is_success() {
        let status = selection.response.status;
        return EndpointProbeResult {
            ok: false,
            reachable: true,
            message: format!("Endpoint returned HTTP {status}."),
            models: Vec::new(),
            resolved_base_url: Some(selection.resolved_base_url.clone()),
        };
    }
    let models = selection.response.model_ids();
    if connectivity || !models.is_empty() {
        return EndpointProbeResult {
            ok: true,
            reachable: true,
            message: String::new(),
            models,
            resolved_base_url: Some(selection.resolved_base_url.clone()),
        };
    }
    let message = match &selection.response.payload {
        ProbePayload::Text(_) => {
            let resolved = selection.resolved_base_url.as_str();
            format!(
                "Connected to {resolved}/models, but it returned a non-JSON body instead of a JSON model list."
            )
        }
        ProbePayload::Json(value) => {
            let data = value.get("data");
            let resolved = selection.resolved_base_url.as_str();
            if value.is_array() || data.is_some_and(|value| value.is_array()) {
                format!("Connected to {resolved}/models, but it advertised no models.")
            } else {
                format!(
                    "Connected to {resolved}/models, but its response is not an OpenAI-compatible model list."
                )
            }
        }
    };
    EndpointProbeResult {
        ok: false,
        reachable: true,
        message,
        models: Vec::new(),
        resolved_base_url: Some(selection.resolved_base_url.clone()),
    }
}

/// Resolve the key saved for an endpoint when the form field was omitted.
///
/// The runtime pool key wins, then `key_env`, then an inline key that is not an
/// unresolved environment reference. A key is returned only to the origin it
/// was saved for.
pub fn resolve_saved_custom_endpoint_key(
    endpoint: &CustomEndpoint,
    probe_base_url: &str,
    environment: &BTreeMap<String, String>,
) -> KeyResolution {
    let Some(saved_url) = endpoint
        .urls
        .iter()
        .map(|url| url.trim())
        .find(|url| !url.is_empty())
    else {
        return KeyResolution {
            key: String::new(),
            source: ApiKeySource::NoKey,
        };
    };
    let key = endpoint
        .pooled_api_key
        .as_deref()
        .map(str::trim)
        .filter(|key| !key.is_empty())
        .filter(|key| !is_env_reference(key))
        .map(ToOwned::to_owned)
        .or_else(|| {
            endpoint
                .key_env
                .as_deref()
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .and_then(|name| environment.get(name))
                .map(String::as_str)
                .map(str::trim)
                .filter(|key| !key.is_empty())
                .map(ToOwned::to_owned)
        })
        .or_else(|| {
            endpoint
                .api_key
                .as_deref()
                .map(str::trim)
                .filter(|key| !key.is_empty())
                .filter(|key| !is_env_reference(key))
                .map(ToOwned::to_owned)
        });
    let Some(key) = key else {
        return KeyResolution {
            key: String::new(),
            source: ApiKeySource::NoKey,
        };
    };
    if !same_base_url_origin(saved_url, probe_base_url) {
        return KeyResolution {
            key: String::new(),
            source: ApiKeySource::Moved,
        };
    }
    KeyResolution {
        key,
        source: ApiKeySource::Saved,
    }
}

/// Resolve the key a validation click sends.
///
/// `typed` distinguishes an omitted field (`None`, which may reuse a saved key)
/// from an explicit blank (`Some("")`, which probes keyless).
pub fn resolve_validation_key(
    typed: Option<&str>,
    endpoint: Option<&CustomEndpoint>,
    probe_base_url: &str,
    environment: &BTreeMap<String, String>,
) -> KeyResolution {
    if let Some(key) = typed {
        let key = key.trim();
        return KeyResolution {
            key: key.to_owned(),
            source: if key.is_empty() {
                ApiKeySource::NoKey
            } else {
                ApiKeySource::Typed
            },
        };
    }
    if let Some(endpoint) = endpoint {
        return resolve_saved_custom_endpoint_key(endpoint, probe_base_url, environment);
    }
    KeyResolution {
        key: String::new(),
        source: ApiKeySource::NoKey,
    }
}

/// Whether a string is exactly `${NAME}` with an environment-safe name.
pub fn is_env_reference(value: &str) -> bool {
    let Some(inner) = value
        .strip_prefix("${")
        .and_then(|rest| rest.strip_suffix('}'))
    else {
        return false;
    };
    let mut chars = inner.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

/// Compare scheme, host, and effective port of two endpoint addresses.
pub fn same_base_url_origin(first: &str, second: &str) -> bool {
    let Ok(first) = Url::parse(first) else {
        return false;
    };
    let Ok(second) = Url::parse(second) else {
        return false;
    };
    first.scheme() == second.scheme()
        && first.host_str() == second.host_str()
        && first.port_or_known_default() == second.port_or_known_default()
}

/// A credential pointer stored in a fallback entry.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum CredentialPointer {
    /// Read the key from this environment variable.
    KeyEnv(String),
    /// Literal inline key.
    ApiKey(String),
}

/// One fallback provider entry.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct FallbackEntry {
    /// Provider name.
    pub provider: String,
    /// Model id.
    pub model: String,
    /// Optional endpoint base URL.
    pub base_url: Option<String>,
    /// Optional API mode.
    pub api_mode: Option<String>,
    /// Credential pointer, never an expanded secret from a template.
    pub credential: Option<CredentialPointer>,
}

impl FallbackEntry {
    /// Resolve the configured credential for a runtime call.
    pub fn resolve_api_key(&self, environment: &BTreeMap<String, String>) -> Option<String> {
        let key = match &self.credential {
            Some(CredentialPointer::KeyEnv(name)) => environment.get(name).cloned(),
            Some(CredentialPointer::ApiKey(key)) => Some(key.clone()),
            None => None,
        }?;
        (!key.is_empty()).then_some(key)
    }
}

/// Resolve a fallback entry's API key, matching the upstream helper name.
pub fn resolve_entry_api_key(
    entry: &FallbackEntry,
    environment: &BTreeMap<String, String>,
) -> Option<String> {
    entry.resolve_api_key(environment)
}

/// Extract a fallback route and credential pointer from one model snapshot.
pub fn fallback_entry_from_model_cfg(model_cfg: &Value) -> Option<FallbackEntry> {
    build_fallback_entry(model_cfg, Some(model_cfg))
}

/// Build a fallback entry from the expanded route and the raw credential fields.
///
/// Managed installs keep the route in loaded config while the key pointer lives
/// in the user's raw file, so the two sources are merged only for credentials.
pub fn fallback_entry_from_loaded_route(
    loaded_route: &Value,
    raw_model: Option<&Value>,
) -> Option<FallbackEntry> {
    build_fallback_entry(loaded_route, raw_model.or(Some(loaded_route)))
}

/// Build a fallback entry from a route and a credential source.
fn build_fallback_entry(route: &Value, credential_source: Option<&Value>) -> Option<FallbackEntry> {
    let object = route.as_object()?;
    let provider = object
        .get("provider")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_owned();
    let model = object
        .get("default")
        .or_else(|| object.get("model"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_owned();
    if provider.is_empty() || model.is_empty() {
        return None;
    }
    let base_url = optional_trimmed(object.get("base_url"));
    let api_mode = optional_trimmed(object.get("api_mode"));
    let credential_object = credential_source.and_then(Value::as_object);
    let key_env = credential_object
        .and_then(|credentials| credentials.get("key_env"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| {
            credential_object
                .and_then(|credentials| credentials.get("api_key_env"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .map(ToOwned::to_owned)
        });
    let api_key = credential_object
        .and_then(|credentials| credentials.get("api_key"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|key| !key.is_empty())
        .map(ToOwned::to_owned);
    let credential = key_env.map(CredentialPointer::KeyEnv).or_else(|| {
        api_key.map(|key| {
            let is_env = is_env_reference(&key);
            let env_name = if is_env {
                key.strip_prefix("${")
                    .and_then(|rest| rest.strip_suffix('}'))
                    .map(ToOwned::to_owned)
            } else {
                None
            };
            match env_name {
                Some(name) => CredentialPointer::KeyEnv(name),
                None => CredentialPointer::ApiKey(key),
            }
        })
    });
    Some(FallbackEntry {
        provider,
        model,
        base_url,
        api_mode,
        credential,
    })
}

/// Read a non-empty trimmed string field.
fn optional_trimmed(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(ToOwned::to_owned)
}

/// What a fallback-add flow should do with the selected route.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum FallbackAddOutcome {
    /// The picker was cancelled; nothing is added.
    Cancelled,
    /// The picker returned no usable route.
    NoSelection,
    /// The selection is the current primary.
    MatchesPrimary,
    /// The chain already contains this deployment.
    AlreadyPresent,
    /// Append this entry.
    Added(FallbackEntry),
}

/// Decide whether a fallback pick may alter the chain.
///
/// Cancellation is checked before identity, so a cancelled picker whose
/// temporary route happens to equal the primary adds nothing.
pub fn decide_fallback_add(
    cancelled: bool,
    selected: Option<FallbackEntry>,
    primary: Option<&FallbackEntry>,
    chain: &[FallbackEntry],
) -> FallbackAddOutcome {
    if cancelled {
        return FallbackAddOutcome::Cancelled;
    }
    let Some(selected) = selected else {
        return FallbackAddOutcome::NoSelection;
    };
    if primary.is_some_and(|entry| same_deployment(entry, &selected)) {
        return FallbackAddOutcome::MatchesPrimary;
    }
    if chain.iter().any(|entry| same_deployment(entry, &selected)) {
        return FallbackAddOutcome::AlreadyPresent;
    }
    FallbackAddOutcome::Added(selected)
}

/// Compare two fallback deployments by provider, model, and endpoint.
pub fn same_deployment(first: &FallbackEntry, second: &FallbackEntry) -> bool {
    if !first.provider.eq_ignore_ascii_case(&second.provider) || first.model != second.model {
        return false;
    }
    match (&first.base_url, &second.base_url) {
        (None, None) => true,
        (Some(first), Some(second)) => normalized_endpoint(first) == normalized_endpoint(second),
        _ => false,
    }
}

/// Normalize an endpoint for deployment comparison.
fn normalized_endpoint(value: &str) -> String {
    let trimmed = value.trim().trim_end_matches('/');
    if let Ok(url) = Url::parse(trimmed) {
        let host = url.host_str().unwrap_or_default().to_ascii_lowercase();
        let port = url.port_or_known_default().unwrap_or_default();
        let scheme = url.scheme().to_ascii_lowercase();
        let path = url.path().trim_end_matches('/');
        format!("{scheme}://{host}:{port}{path}")
    } else {
        trimmed.to_ascii_lowercase()
    }
}

/// Probe data for GitHub CLI authentication.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct GithubAuthProbe {
    /// Whether `gh` exists and can be launched.
    pub available: bool,
    /// Whether `gh auth status` succeeded.
    pub auth_status_ok: bool,
    /// Whether `gh api user --silent` succeeded.
    pub api_user_ok: bool,
    /// Whether `gh repo view --json url` succeeded.
    pub repo_view_ok: bool,
}

/// Whether the login `gh` actually uses is authenticated.
pub fn github_signed_in(probe: GithubAuthProbe) -> bool {
    probe.available && (probe.auth_status_ok || probe.api_user_ok)
}

/// Whether the Review pane can use `gh` for this repository.
pub fn github_review_ready(probe: GithubAuthProbe) -> bool {
    probe.available && (probe.auth_status_ok || probe.repo_view_ok)
}

/// One link run in a rendered table-cell line.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct TableLinkRun {
    /// Start offset in characters.
    pub start: usize,
    /// End offset in characters, exclusive.
    pub end: usize,
    /// Index into [`TableCell::targets`].
    pub target_index: usize,
}

/// One visible table-cell line with its link metadata.
#[derive(Debug, Clone, Default, Eq, PartialEq)]
pub struct TableCellLine {
    /// Visible text.
    pub text: String,
    /// Link runs over character offsets.
    pub links: Vec<TableLinkRun>,
}

impl TableCellLine {
    /// The target indices present on this line, in visual order.
    pub fn target_indices(&self) -> Vec<usize> {
        self.links.iter().map(|link| link.target_index).collect()
    }
}

/// One parsed table cell.
#[derive(Debug, Clone, Default, Eq, PartialEq)]
pub struct TableCell {
    /// Visible lines.
    pub lines: Vec<TableCellLine>,
    /// Each link occurrence's target.
    pub targets: Vec<String>,
    chars: Vec<Vec<CellChar>>,
}

/// A visible character plus its private link/code provenance.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
struct CellChar {
    ch: char,
    target: Option<usize>,
    code: bool,
}

/// Determine where a bare URL ends by prose's rule.
///
/// Closing punctuation is removed. A trailing emphasis mark is removed only
/// when the same mark still has an unclosed opener before the URL. That keeps
/// query values such as `abc_`, `abc==`, and `#object.__init__` intact.
pub fn bare_url_end(before: &str, run: &str) -> String {
    let run_end = run
        .find(|ch: char| ch.is_whitespace() || matches!(ch, '<' | '`'))
        .unwrap_or(run.len());
    let mut url = trim_url_punctuation(run.get(..run_end).unwrap_or_default());
    for mark in ["**", "__", "~~", "==", "*", "_"] {
        if url.ends_with(mark) && has_opening_mark(before, mark) {
            if let Some(without_mark) = url.strip_suffix(mark) {
                url = trim_url_punctuation(without_mark);
            }
            break;
        }
    }
    url.to_owned()
}

/// Trim URL-ending punctuation.
fn trim_url_punctuation(value: &str) -> &str {
    value.trim_end_matches(|ch: char| matches!(ch, ')' | ',' | '.' | ';' | ':' | '!' | '?'))
}

/// Whether an emphasis marker is still open before a bare URL.
///
/// Markers are paired left to right. A closed span such as `_styled_` therefore
/// leaves no open marker, while `_see` still opens one.
fn has_opening_mark(before: &str, mark: &str) -> bool {
    let mut open = false;
    let mut search = 0;
    while let Some(relative) = before.get(search..).and_then(|tail| tail.find(mark)) {
        let start = search + relative;
        let end = start.saturating_add(mark.len());
        let previous = before
            .get(..start)
            .and_then(|prefix| prefix.chars().next_back());
        let next = before.get(end..).and_then(|tail| tail.chars().next());
        let can_open = previous.is_none_or(|ch| !ch.is_alphanumeric() && !is_emphasis_marker(ch))
            && next.is_none_or(|ch| !ch.is_whitespace() && !is_emphasis_marker(ch));
        let can_close = previous.is_some_and(|ch| !ch.is_whitespace() && !is_emphasis_marker(ch))
            && next.is_some_and(|ch| {
                ch.is_whitespace() || (!ch.is_alphanumeric() && !is_emphasis_marker(ch))
            });
        if open && can_close {
            open = false;
        } else if can_open {
            open = true;
        }
        search = end;
    }
    open
}

/// Whether a scalar is one of the emphasis markers stripped by table cells.
fn is_emphasis_marker(ch: char) -> bool {
    matches!(ch, '*' | '_' | '~' | '=')
}

/// Parse one markdown table cell into visible lines and link metadata.
pub fn parse_table_cell(raw: &str) -> TableCell {
    let mut builder = CellBuilder::default();
    let last_close_paren = raw.rfind(')');
    let mut index = 0;
    while let Some(rest) = raw.get(index..) {
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if ch == '<' {
            if let Some(length) = cell_break_length(rest) {
                builder.new_line();
                index += length;
                continue;
            }
            if let Some((label, target, end)) = angle_autolink(raw, index) {
                let target_index = builder.target(target);
                builder.push_text(label, Some(target_index), false);
                index = end;
                continue;
            }
        }
        if ch == '`' {
            if let Some(end) = cell_code_span_end(raw, index) {
                if let Some(inner) = raw.get(index + 1..end.saturating_sub(1)) {
                    builder.push_code(inner);
                }
                index = end;
                continue;
            }
        }
        if ch == '!'
            && raw
                .get(index..)
                .is_some_and(|value| value.starts_with("!["))
        {
            if let Some((_, _, end)) = cell_link_at(raw, index + 1, last_close_paren) {
                if let Some(raw_image) = raw.get(index..end) {
                    builder.push_text(raw_image, None, false);
                }
                index = end;
                continue;
            }
        }
        if ch == '[' {
            if let Some((label, target, end)) = cell_link_at(raw, index, last_close_paren) {
                let target_index = builder.target(target);
                let label = strip_table_label(label);
                builder.push_text(&label, Some(target_index), false);
                index = end;
                continue;
            }
        }
        if rest.starts_with("http://") || rest.starts_with("https://") {
            let run_length = rest
                .find(|candidate: char| candidate.is_whitespace() || matches!(candidate, '<' | '`'))
                .unwrap_or(rest.len());
            if let Some(run) = rest.get(..run_length) {
                let before = raw.get(..index).unwrap_or_default();
                let target = bare_url_end(before, run);
                let target_index = builder.target(target.clone());
                builder.push_text(&target, Some(target_index), false);
                if let Some(suffix) = run.get(target.len()..) {
                    builder.push_text(suffix, None, false);
                }
            }
            index += run_length;
            continue;
        }
        builder.push_text(&ch.to_string(), None, false);
        index += ch.len_utf8();
    }
    builder.finish()
}

/// Mutable table-cell parser.
#[derive(Debug, Default)]
struct CellBuilder {
    lines: Vec<Vec<CellChar>>,
    targets: Vec<String>,
}

impl CellBuilder {
    /// Ensure at least one line exists.
    fn ensure_line(&mut self) {
        if self.lines.is_empty() {
            self.lines.push(Vec::new());
        }
    }

    /// Start a new visible line.
    fn new_line(&mut self) {
        self.ensure_line();
        self.lines.push(Vec::new());
    }

    /// Register one link occurrence and return its own target index.
    fn target(&mut self, target: String) -> usize {
        let index = self.targets.len();
        self.targets.push(target);
        index
    }

    /// Push visible text with an optional target.
    fn push_text(&mut self, text: &str, target: Option<usize>, code: bool) {
        self.ensure_line();
        for ch in text.chars() {
            if ch == '\n' {
                self.new_line();
                continue;
            }
            if let Some(line) = self.lines.last_mut() {
                line.push(CellChar { ch, target, code });
            }
        }
    }

    /// Push code-span text, which stays literal and never links.
    fn push_code(&mut self, text: &str) {
        self.push_text(text, None, true);
    }

    /// Strip plain emphasis markers and trim each line.
    fn finish(mut self) -> TableCell {
        self.ensure_line();
        let mut chars_lines = Vec::with_capacity(self.lines.len());
        for mut line in self.lines {
            trim_cell_edges(&mut line);
            line.retain(|character| {
                character.code
                    || character.target.is_some()
                    || !matches!(character.ch, '*' | '_' | '~' | '=')
            });
            chars_lines.push(line);
        }
        let lines = chars_lines.iter().map(|line| build_line(line)).collect();
        TableCell {
            lines,
            targets: self.targets,
            chars: chars_lines,
        }
    }
}

/// Remove leading and trailing whitespace from a cell line.
fn trim_cell_edges(line: &mut Vec<CellChar>) {
    let drop_n = line
        .iter()
        .take_while(|character| character.ch.is_whitespace())
        .count();
    line.drain(..drop_n);
    let keep_n = line
        .iter()
        .rposition(|character| !character.ch.is_whitespace())
        .map_or(0, |index| index + 1);
    line.truncate(keep_n);
}

/// Build one public line and its link runs.
fn build_line(chars: &[CellChar]) -> TableCellLine {
    let mut text = String::new();
    let mut links = Vec::new();
    let mut current: Option<(usize, usize)> = None;
    for (index, character) in chars.iter().enumerate() {
        text.push(character.ch);
        match (current, character.target) {
            (Some((target, start)), Some(next)) if target == next => {
                current = Some((target, start));
            }
            (Some((target, start)), _) => {
                links.push(TableLinkRun {
                    start,
                    end: index,
                    target_index: target,
                });
                current = character.target.map(|target| (target, index));
            }
            (None, Some(target)) => current = Some((target, index)),
            (None, None) => {}
        }
    }
    if let Some((target, start)) = current {
        links.push(TableLinkRun {
            start,
            end: chars.len(),
            target_index: target,
        });
    }
    TableCellLine { text, links }
}

/// Recognize a `<br>` variant.
fn cell_break_length(text: &str) -> Option<usize> {
    let close = text.find('>')?;
    if close > 16 {
        return None;
    }
    let body = text.get(1..close)?.trim().trim_end_matches('/').trim();
    body.eq_ignore_ascii_case("br").then_some(close + 1)
}

/// Recognize an autolink `<https://...>` or `<mailto:...>`.
fn angle_autolink(raw: &str, start: usize) -> Option<(&str, String, usize)> {
    let tail = raw.get(start + 1..)?;
    let close = tail.find('>')?;
    let body = tail.get(..close)?;
    if body.contains(|ch: char| ch.is_whitespace()) {
        return None;
    }
    if starts_http(body) || body.starts_with("mailto:") {
        let label = body.strip_prefix("mailto:").unwrap_or(body);
        Some((label, body.to_owned(), start + 1 + close + 1))
    } else {
        None
    }
}

/// Whether text begins with HTTP or HTTPS.
fn starts_http(text: &str) -> bool {
    text.get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("http://"))
        || text
            .get(..8)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
}

/// Parse a bracketed table link with one balanced label level.
///
/// `last_close_paren` is precomputed once per cell. A target that starts after
/// the final `)` cannot be completed, so the parser returns without rescanning
/// the unclosed suffix for every malformed `[`.
fn cell_link_at(
    raw: &str,
    open: usize,
    last_close_paren: Option<usize>,
) -> Option<(&str, String, usize)> {
    let mut index = open.checked_add(1)?;
    let mut nested = false;
    let close_label;
    loop {
        let ch = raw.get(index..)?.chars().next()?;
        match ch {
            '\\' => {
                index += ch.len_utf8();
                let escaped = raw.get(index..)?.chars().next()?;
                index += escaped.len_utf8();
            }
            '[' => {
                if nested {
                    return None;
                }
                nested = true;
                index += ch.len_utf8();
            }
            ']' => {
                if nested {
                    nested = false;
                    index += ch.len_utf8();
                } else {
                    close_label = index;
                    break;
                }
            }
            _ => index += ch.len_utf8(),
        }
    }
    if close_label == open + 1 || raw.get(close_label + 1..close_label + 2) != Some("(") {
        return None;
    }
    let target_start = close_label + 2;
    if last_close_paren.is_none_or(|close| close < target_start) {
        return None;
    }
    let mut target_end = target_start;
    let mut depth = 0usize;
    loop {
        let ch = raw.get(target_end..)?.chars().next()?;
        match ch {
            '\\' => {
                target_end += ch.len_utf8();
                let escaped = raw.get(target_end..)?.chars().next()?;
                target_end += escaped.len_utf8();
            }
            '(' => {
                depth += 1;
                target_end += ch.len_utf8();
            }
            ')' if depth == 0 => break,
            ')' => {
                depth -= 1;
                target_end += ch.len_utf8();
            }
            _ => target_end += ch.len_utf8(),
        }
    }
    if target_end == target_start {
        return None;
    }
    Some((
        raw.get(open + 1..close_label)?,
        raw.get(target_start..target_end)?.to_owned(),
        target_end + 1,
    ))
}

/// Find the end of a table code span.
fn cell_code_span_end(raw: &str, start: usize) -> Option<usize> {
    let ticks = raw
        .get(start..)?
        .chars()
        .take_while(|ch| *ch == '`')
        .count();
    if ticks == 0 {
        return None;
    }
    let mut index = start.checked_add(ticks)?;
    while let Some(rest) = raw.get(index..) {
        let relative = rest.find('`')?;
        let candidate = index + relative;
        let run = raw
            .get(candidate..)?
            .chars()
            .take_while(|ch| *ch == '`')
            .count();
        if run == ticks {
            return Some(candidate + run);
        }
        index = candidate + run;
    }
    None
}

/// Strip bracket escapes and emphasis markers from a table link label.
fn strip_table_label(label: &str) -> String {
    let mut output = String::with_capacity(label.len());
    let mut chars = label.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                if let Some(next) = chars.next() {
                    output.push(next);
                }
            }
            '*' | '_' | '~' | '=' => {}
            _ => output.push(ch),
        }
    }
    output
}

/// Re-wrap a table cell without losing any link's own target index.
pub fn wrap_table_cell(cell: &TableCell, width: usize, hard: bool) -> Vec<TableCellLine> {
    if width == 0 {
        return cell.lines.clone();
    }
    let mut wrapped = Vec::new();
    for line in &cell.chars {
        wrapped.extend(wrap_chars(line, width, hard));
    }
    if wrapped.is_empty() {
        wrapped.push(Vec::new());
    }
    wrapped.iter().map(|line| build_line(line)).collect()
}

/// Wrap one linked-character line.
fn wrap_chars(line: &[CellChar], width: usize, hard: bool) -> Vec<Vec<CellChar>> {
    if line.len() <= width {
        return vec![line.to_vec()];
    }
    let mut words: Vec<Vec<CellChar>> = Vec::new();
    let mut word = Vec::new();
    for character in line {
        if character.ch.is_whitespace() {
            if !word.is_empty() {
                words.push(std::mem::take(&mut word));
            }
        } else {
            word.push(*character);
        }
    }
    if !word.is_empty() {
        words.push(word);
    }
    if words.is_empty() {
        return vec![Vec::new()];
    }
    let mut lines: Vec<Vec<CellChar>> = Vec::new();
    let mut current: Vec<CellChar> = Vec::new();
    for word in words {
        if current.is_empty() {
            if hard && word.len() > width {
                for chunk in word.chunks(width) {
                    lines.push(chunk.to_vec());
                }
                if let Some(last) = lines.pop() {
                    current = last;
                }
            } else {
                current = word;
            }
        } else if current.len() + 1 + word.len() <= width {
            current.push(CellChar {
                ch: ' ',
                target: None,
                code: false,
            });
            current.extend(word);
        } else {
            lines.push(std::mem::take(&mut current));
            if hard && word.len() > width {
                for chunk in word.chunks(width) {
                    lines.push(chunk.to_vec());
                }
                if let Some(last) = lines.pop() {
                    current = last;
                }
            } else {
                current = word;
            }
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    if lines.is_empty() {
        lines.push(Vec::new());
    }
    lines
}

/// A macOS Option chord seen by a browser terminal.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct MacOptionKeyEvent<'a> {
    /// DOM event type.
    pub event_type: &'a str,
    /// Composed key value.
    pub key: &'a str,
    /// Whether Option/Alt is held.
    pub alt_key: bool,
    /// Whether Control is held.
    pub ctrl_key: bool,
    /// Whether Command is held.
    pub meta_key: bool,
    /// Whether an input method is composing.
    pub is_composing: bool,
}

/// Return the printable ASCII punctuation a macOS Option chord composed.
///
/// Only a plain Option keydown on macOS is eligible. Control, Command, IME
/// composition, keypress events, letters, digits, and non-ASCII glyphs stay
/// Meta so US-layout word motion is unchanged.
pub fn mac_option_composed_text(event: MacOptionKeyEvent<'_>, is_mac: bool) -> Option<char> {
    if !is_mac
        || event.event_type != "keydown"
        || event.is_composing
        || !event.alt_key
        || event.ctrl_key
        || event.meta_key
    {
        return None;
    }
    let mut chars = event.key.chars();
    let ch = chars.next()?;
    chars.next().is_none().then_some(ch).filter(|ch| {
        matches!(
            u32::from(*ch),
            0x21..=0x2F | 0x3A..=0x40 | 0x5B..=0x60 | 0x7B..=0x7E
        )
    })
}

/// Canonical decomposition and singleton mappings used by the edit matcher.
///
/// Rows are `(composed, first decomposition scalar, second scalar)`. A second
/// scalar of zero is a canonical singleton such as the Kelvin sign or a CJK
/// compatibility ideograph.
const DECOMPOSE: &[(u32, u32, u32)] = &[
    (0x00C0, 0x0041, 0x0300),
    (0x00C1, 0x0041, 0x0301),
    (0x00C2, 0x0041, 0x0302),
    (0x00C3, 0x0041, 0x0303),
    (0x00C4, 0x0041, 0x0308),
    (0x00C5, 0x0041, 0x030A),
    (0x00C7, 0x0043, 0x0327),
    (0x00C8, 0x0045, 0x0300),
    (0x00C9, 0x0045, 0x0301),
    (0x00CA, 0x0045, 0x0302),
    (0x00CB, 0x0045, 0x0308),
    (0x00CC, 0x0049, 0x0300),
    (0x00CD, 0x0049, 0x0301),
    (0x00CE, 0x0049, 0x0302),
    (0x00CF, 0x0049, 0x0308),
    (0x00D1, 0x004E, 0x0303),
    (0x00D2, 0x004F, 0x0300),
    (0x00D3, 0x004F, 0x0301),
    (0x00D4, 0x004F, 0x0302),
    (0x00D5, 0x004F, 0x0303),
    (0x00D6, 0x004F, 0x0308),
    (0x00D9, 0x0055, 0x0300),
    (0x00DA, 0x0055, 0x0301),
    (0x00DB, 0x0055, 0x0302),
    (0x00DC, 0x0055, 0x0308),
    (0x00DD, 0x0059, 0x0301),
    (0x00E0, 0x0061, 0x0300),
    (0x00E1, 0x0061, 0x0301),
    (0x00E2, 0x0061, 0x0302),
    (0x00E3, 0x0061, 0x0303),
    (0x00E4, 0x0061, 0x0308),
    (0x00E5, 0x0061, 0x030A),
    (0x00E7, 0x0063, 0x0327),
    (0x00E8, 0x0065, 0x0300),
    (0x00E9, 0x0065, 0x0301),
    (0x00EA, 0x0065, 0x0302),
    (0x00EB, 0x0065, 0x0308),
    (0x00EC, 0x0069, 0x0300),
    (0x00ED, 0x0069, 0x0301),
    (0x00EE, 0x0069, 0x0302),
    (0x00EF, 0x0069, 0x0308),
    (0x00F1, 0x006E, 0x0303),
    (0x00F2, 0x006F, 0x0300),
    (0x00F3, 0x006F, 0x0301),
    (0x00F4, 0x006F, 0x0302),
    (0x00F5, 0x006F, 0x0303),
    (0x00F6, 0x006F, 0x0308),
    (0x00F9, 0x0075, 0x0300),
    (0x00FA, 0x0075, 0x0301),
    (0x00FB, 0x0075, 0x0302),
    (0x00FC, 0x0075, 0x0308),
    (0x00FD, 0x0079, 0x0301),
    (0x00FF, 0x0079, 0x0308),
    (0x0100, 0x0041, 0x0304),
    (0x0101, 0x0061, 0x0304),
    (0x0102, 0x0041, 0x0306),
    (0x0103, 0x0061, 0x0306),
    (0x0104, 0x0041, 0x0328),
    (0x0105, 0x0061, 0x0328),
    (0x0106, 0x0043, 0x0301),
    (0x0107, 0x0063, 0x0301),
    (0x0108, 0x0043, 0x0302),
    (0x0109, 0x0063, 0x0302),
    (0x010A, 0x0043, 0x0307),
    (0x010B, 0x0063, 0x0307),
    (0x010C, 0x0043, 0x030C),
    (0x010D, 0x0063, 0x030C),
    (0x010E, 0x0044, 0x030C),
    (0x010F, 0x0064, 0x030C),
    (0x0112, 0x0045, 0x0304),
    (0x0113, 0x0065, 0x0304),
    (0x0114, 0x0045, 0x0306),
    (0x0115, 0x0065, 0x0306),
    (0x0116, 0x0045, 0x0307),
    (0x0117, 0x0065, 0x0307),
    (0x0118, 0x0045, 0x0328),
    (0x0119, 0x0065, 0x0328),
    (0x011A, 0x0045, 0x030C),
    (0x011B, 0x0065, 0x030C),
    (0x011C, 0x0047, 0x0302),
    (0x011D, 0x0067, 0x0302),
    (0x011E, 0x0047, 0x0306),
    (0x011F, 0x0067, 0x0306),
    (0x0120, 0x0047, 0x0307),
    (0x0121, 0x0067, 0x0307),
    (0x0122, 0x0047, 0x0327),
    (0x0123, 0x0067, 0x0327),
    (0x0124, 0x0048, 0x0302),
    (0x0125, 0x0068, 0x0302),
    (0x0128, 0x0049, 0x0303),
    (0x0129, 0x0069, 0x0303),
    (0x012A, 0x0049, 0x0304),
    (0x012B, 0x0069, 0x0304),
    (0x012C, 0x0049, 0x0306),
    (0x012D, 0x0069, 0x0306),
    (0x012E, 0x0049, 0x0328),
    (0x012F, 0x0069, 0x0328),
    (0x0130, 0x0049, 0x0307),
    (0x0134, 0x004A, 0x0302),
    (0x0135, 0x006A, 0x0302),
    (0x0136, 0x004B, 0x0327),
    (0x0137, 0x006B, 0x0327),
    (0x0139, 0x004C, 0x0301),
    (0x013A, 0x006C, 0x0301),
    (0x013B, 0x004C, 0x0327),
    (0x013C, 0x006C, 0x0327),
    (0x013D, 0x004C, 0x030C),
    (0x013E, 0x006C, 0x030C),
    (0x0143, 0x004E, 0x0301),
    (0x0144, 0x006E, 0x0301),
    (0x0145, 0x004E, 0x0327),
    (0x0146, 0x006E, 0x0327),
    (0x0147, 0x004E, 0x030C),
    (0x0148, 0x006E, 0x030C),
    (0x014C, 0x004F, 0x0304),
    (0x014D, 0x006F, 0x0304),
    (0x014E, 0x004F, 0x0306),
    (0x014F, 0x006F, 0x0306),
    (0x0150, 0x004F, 0x030B),
    (0x0151, 0x006F, 0x030B),
    (0x0154, 0x0052, 0x0301),
    (0x0155, 0x0072, 0x0301),
    (0x0156, 0x0052, 0x0327),
    (0x0157, 0x0072, 0x0327),
    (0x0158, 0x0052, 0x030C),
    (0x0159, 0x0072, 0x030C),
    (0x015A, 0x0053, 0x0301),
    (0x015B, 0x0073, 0x0301),
    (0x015C, 0x0053, 0x0302),
    (0x015D, 0x0073, 0x0302),
    (0x015E, 0x0053, 0x0327),
    (0x015F, 0x0073, 0x0327),
    (0x0160, 0x0053, 0x030C),
    (0x0161, 0x0073, 0x030C),
    (0x0162, 0x0054, 0x0327),
    (0x0163, 0x0074, 0x0327),
    (0x0164, 0x0054, 0x030C),
    (0x0165, 0x0074, 0x030C),
    (0x0168, 0x0055, 0x0303),
    (0x0169, 0x0075, 0x0303),
    (0x016A, 0x0055, 0x0304),
    (0x016B, 0x0075, 0x0304),
    (0x016C, 0x0055, 0x0306),
    (0x016D, 0x0075, 0x0306),
    (0x016E, 0x0055, 0x030A),
    (0x016F, 0x0075, 0x030A),
    (0x0170, 0x0055, 0x030B),
    (0x0171, 0x0075, 0x030B),
    (0x0172, 0x0055, 0x0328),
    (0x0173, 0x0075, 0x0328),
    (0x0174, 0x0057, 0x0302),
    (0x0175, 0x0077, 0x0302),
    (0x0176, 0x0059, 0x0302),
    (0x0177, 0x0079, 0x0302),
    (0x0178, 0x0059, 0x0308),
    (0x0179, 0x005A, 0x0301),
    (0x017A, 0x007A, 0x0301),
    (0x017B, 0x005A, 0x0307),
    (0x017C, 0x007A, 0x0307),
    (0x017D, 0x005A, 0x030C),
    (0x017E, 0x007A, 0x030C),
    (0x01A0, 0x004F, 0x031B),
    (0x01A1, 0x006F, 0x031B),
    (0x01AF, 0x0055, 0x031B),
    (0x01B0, 0x0075, 0x031B),
    (0x0228, 0x0045, 0x0327),
    (0x0229, 0x0065, 0x0327),
    (0x1E00, 0x0041, 0x0325),
    (0x1E01, 0x0061, 0x0325),
    (0x1E02, 0x0042, 0x0307),
    (0x1E03, 0x0062, 0x0307),
    (0x1E04, 0x0042, 0x0323),
    (0x1E05, 0x0062, 0x0323),
    (0x1E06, 0x0042, 0x0331),
    (0x1E07, 0x0062, 0x0331),
    (0x1E08, 0x00C7, 0x0301),
    (0x1E09, 0x00E7, 0x0301),
    (0x1E0A, 0x0044, 0x0307),
    (0x1E0B, 0x0064, 0x0307),
    (0x1E0C, 0x0044, 0x0323),
    (0x1E0D, 0x0064, 0x0323),
    (0x1E0E, 0x0044, 0x0331),
    (0x1E0F, 0x0064, 0x0331),
    (0x1E10, 0x0044, 0x0327),
    (0x1E11, 0x0064, 0x0327),
    (0x1E12, 0x0044, 0x032D),
    (0x1E13, 0x0064, 0x032D),
    (0x1E14, 0x0112, 0x0300),
    (0x1E15, 0x0113, 0x0300),
    (0x1E16, 0x0112, 0x0301),
    (0x1E17, 0x0113, 0x0301),
    (0x1E18, 0x0045, 0x032D),
    (0x1E19, 0x0065, 0x032D),
    (0x1E1A, 0x0045, 0x0330),
    (0x1E1B, 0x0065, 0x0330),
    (0x1E1C, 0x0228, 0x0306),
    (0x1E1D, 0x0229, 0x0306),
    (0x1E1E, 0x0046, 0x0307),
    (0x1E1F, 0x0066, 0x0307),
    (0x1E20, 0x0047, 0x0304),
    (0x1E21, 0x0067, 0x0304),
    (0x1E22, 0x0048, 0x0307),
    (0x1E23, 0x0068, 0x0307),
    (0x1E24, 0x0048, 0x0323),
    (0x1E25, 0x0068, 0x0323),
    (0x1E26, 0x0048, 0x0308),
    (0x1E27, 0x0068, 0x0308),
    (0x1E28, 0x0048, 0x0327),
    (0x1E29, 0x0068, 0x0327),
    (0x1E2A, 0x0048, 0x032E),
    (0x1E2B, 0x0068, 0x032E),
    (0x1E2C, 0x0049, 0x0330),
    (0x1E2D, 0x0069, 0x0330),
    (0x1E2E, 0x00CF, 0x0301),
    (0x1E2F, 0x00EF, 0x0301),
    (0x1E30, 0x004B, 0x0301),
    (0x1E31, 0x006B, 0x0301),
    (0x1E32, 0x004B, 0x0323),
    (0x1E33, 0x006B, 0x0323),
    (0x1E34, 0x004B, 0x0331),
    (0x1E35, 0x006B, 0x0331),
    (0x1E36, 0x004C, 0x0323),
    (0x1E37, 0x006C, 0x0323),
    (0x1E38, 0x1E36, 0x0304),
    (0x1E39, 0x1E37, 0x0304),
    (0x1E3A, 0x004C, 0x0331),
    (0x1E3B, 0x006C, 0x0331),
    (0x1E3C, 0x004C, 0x032D),
    (0x1E3D, 0x006C, 0x032D),
    (0x1E3E, 0x004D, 0x0301),
    (0x1E3F, 0x006D, 0x0301),
    (0x1E40, 0x004D, 0x0307),
    (0x1E41, 0x006D, 0x0307),
    (0x1E42, 0x004D, 0x0323),
    (0x1E43, 0x006D, 0x0323),
    (0x1E44, 0x004E, 0x0307),
    (0x1E45, 0x006E, 0x0307),
    (0x1E46, 0x004E, 0x0323),
    (0x1E47, 0x006E, 0x0323),
    (0x1E48, 0x004E, 0x0331),
    (0x1E49, 0x006E, 0x0331),
    (0x1E4A, 0x004E, 0x032D),
    (0x1E4B, 0x006E, 0x032D),
    (0x1E4C, 0x00D5, 0x0301),
    (0x1E4D, 0x00F5, 0x0301),
    (0x1E4E, 0x00D5, 0x0308),
    (0x1E4F, 0x00F5, 0x0308),
    (0x1E50, 0x014C, 0x0300),
    (0x1E51, 0x014D, 0x0300),
    (0x1E52, 0x014C, 0x0301),
    (0x1E53, 0x014D, 0x0301),
    (0x1E54, 0x0050, 0x0301),
    (0x1E55, 0x0070, 0x0301),
    (0x1E56, 0x0050, 0x0307),
    (0x1E57, 0x0070, 0x0307),
    (0x1E58, 0x0052, 0x0307),
    (0x1E59, 0x0072, 0x0307),
    (0x1E5A, 0x0052, 0x0323),
    (0x1E5B, 0x0072, 0x0323),
    (0x1E5C, 0x1E5A, 0x0304),
    (0x1E5D, 0x1E5B, 0x0304),
    (0x1E5E, 0x0052, 0x0331),
    (0x1E5F, 0x0072, 0x0331),
    (0x1E60, 0x0053, 0x0307),
    (0x1E61, 0x0073, 0x0307),
    (0x1E62, 0x0053, 0x0323),
    (0x1E63, 0x0073, 0x0323),
    (0x1E64, 0x015A, 0x0307),
    (0x1E65, 0x015B, 0x0307),
    (0x1E66, 0x0160, 0x0307),
    (0x1E67, 0x0161, 0x0307),
    (0x1E68, 0x1E62, 0x0307),
    (0x1E69, 0x1E63, 0x0307),
    (0x1E6A, 0x0054, 0x0307),
    (0x1E6B, 0x0074, 0x0307),
    (0x1E6C, 0x0054, 0x0323),
    (0x1E6D, 0x0074, 0x0323),
    (0x1E6E, 0x0054, 0x0331),
    (0x1E6F, 0x0074, 0x0331),
    (0x1E70, 0x0054, 0x032D),
    (0x1E71, 0x0074, 0x032D),
    (0x1E72, 0x0055, 0x0324),
    (0x1E73, 0x0075, 0x0324),
    (0x1E74, 0x0055, 0x0330),
    (0x1E75, 0x0075, 0x0330),
    (0x1E76, 0x0055, 0x032D),
    (0x1E77, 0x0075, 0x032D),
    (0x1E78, 0x0168, 0x0301),
    (0x1E79, 0x0169, 0x0301),
    (0x1E7A, 0x016A, 0x0308),
    (0x1E7B, 0x016B, 0x0308),
    (0x1E7C, 0x0056, 0x0303),
    (0x1E7D, 0x0076, 0x0303),
    (0x1E7E, 0x0056, 0x0323),
    (0x1E7F, 0x0076, 0x0323),
    (0x1E80, 0x0057, 0x0300),
    (0x1E81, 0x0077, 0x0300),
    (0x1E82, 0x0057, 0x0301),
    (0x1E83, 0x0077, 0x0301),
    (0x1E84, 0x0057, 0x0308),
    (0x1E85, 0x0077, 0x0308),
    (0x1E86, 0x0057, 0x0307),
    (0x1E87, 0x0077, 0x0307),
    (0x1E88, 0x0057, 0x0323),
    (0x1E89, 0x0077, 0x0323),
    (0x1E8A, 0x0058, 0x0307),
    (0x1E8B, 0x0078, 0x0307),
    (0x1E8C, 0x0058, 0x0308),
    (0x1E8D, 0x0078, 0x0308),
    (0x1E8E, 0x0059, 0x0307),
    (0x1E8F, 0x0079, 0x0307),
    (0x1E90, 0x005A, 0x0302),
    (0x1E91, 0x007A, 0x0302),
    (0x1E92, 0x005A, 0x0323),
    (0x1E93, 0x007A, 0x0323),
    (0x1E94, 0x005A, 0x0331),
    (0x1E95, 0x007A, 0x0331),
    (0x1E96, 0x0068, 0x0331),
    (0x1E97, 0x0074, 0x0308),
    (0x1E98, 0x0077, 0x030A),
    (0x1E99, 0x0079, 0x030A),
    (0x1E9B, 0x017F, 0x0307),
    (0x1EA0, 0x0041, 0x0323),
    (0x1EA1, 0x0061, 0x0323),
    (0x1EA2, 0x0041, 0x0309),
    (0x1EA3, 0x0061, 0x0309),
    (0x1EA4, 0x00C2, 0x0301),
    (0x1EA5, 0x00E2, 0x0301),
    (0x1EA6, 0x00C2, 0x0300),
    (0x1EA7, 0x00E2, 0x0300),
    (0x1EA8, 0x00C2, 0x0309),
    (0x1EA9, 0x00E2, 0x0309),
    (0x1EAA, 0x00C2, 0x0303),
    (0x1EAB, 0x00E2, 0x0303),
    (0x1EAC, 0x1EA0, 0x0302),
    (0x1EAD, 0x1EA1, 0x0302),
    (0x1EAE, 0x0102, 0x0301),
    (0x1EAF, 0x0103, 0x0301),
    (0x1EB0, 0x0102, 0x0300),
    (0x1EB1, 0x0103, 0x0300),
    (0x1EB2, 0x0102, 0x0309),
    (0x1EB3, 0x0103, 0x0309),
    (0x1EB4, 0x0102, 0x0303),
    (0x1EB5, 0x0103, 0x0303),
    (0x1EB6, 0x1EA0, 0x0306),
    (0x1EB7, 0x1EA1, 0x0306),
    (0x1EB8, 0x0045, 0x0323),
    (0x1EB9, 0x0065, 0x0323),
    (0x1EBA, 0x0045, 0x0309),
    (0x1EBB, 0x0065, 0x0309),
    (0x1EBC, 0x0045, 0x0303),
    (0x1EBD, 0x0065, 0x0303),
    (0x1EBE, 0x00CA, 0x0301),
    (0x1EBF, 0x00EA, 0x0301),
    (0x1EC0, 0x00CA, 0x0300),
    (0x1EC1, 0x00EA, 0x0300),
    (0x1EC2, 0x00CA, 0x0309),
    (0x1EC3, 0x00EA, 0x0309),
    (0x1EC4, 0x00CA, 0x0303),
    (0x1EC5, 0x00EA, 0x0303),
    (0x1EC6, 0x1EB8, 0x0302),
    (0x1EC7, 0x1EB9, 0x0302),
    (0x1EC8, 0x0049, 0x0309),
    (0x1EC9, 0x0069, 0x0309),
    (0x1ECA, 0x0049, 0x0323),
    (0x1ECB, 0x0069, 0x0323),
    (0x1ECC, 0x004F, 0x0323),
    (0x1ECD, 0x006F, 0x0323),
    (0x1ECE, 0x004F, 0x0309),
    (0x1ECF, 0x006F, 0x0309),
    (0x1ED0, 0x00D4, 0x0301),
    (0x1ED1, 0x00F4, 0x0301),
    (0x1ED2, 0x00D4, 0x0300),
    (0x1ED3, 0x00F4, 0x0300),
    (0x1ED4, 0x00D4, 0x0309),
    (0x1ED5, 0x00F4, 0x0309),
    (0x1ED6, 0x00D4, 0x0303),
    (0x1ED7, 0x00F4, 0x0303),
    (0x1ED8, 0x1ECC, 0x0302),
    (0x1ED9, 0x1ECD, 0x0302),
    (0x1EDA, 0x01A0, 0x0301),
    (0x1EDB, 0x01A1, 0x0301),
    (0x1EDC, 0x01A0, 0x0300),
    (0x1EDD, 0x01A1, 0x0300),
    (0x1EDE, 0x01A0, 0x0309),
    (0x1EDF, 0x01A1, 0x0309),
    (0x1EE0, 0x01A0, 0x0303),
    (0x1EE1, 0x01A1, 0x0303),
    (0x1EE2, 0x01A0, 0x0323),
    (0x1EE3, 0x01A1, 0x0323),
    (0x1EE4, 0x0055, 0x0323),
    (0x1EE5, 0x0075, 0x0323),
    (0x1EE6, 0x0055, 0x0309),
    (0x1EE7, 0x0075, 0x0309),
    (0x1EE8, 0x01AF, 0x0301),
    (0x1EE9, 0x01B0, 0x0301),
    (0x1EEA, 0x01AF, 0x0300),
    (0x1EEB, 0x01B0, 0x0300),
    (0x1EEC, 0x01AF, 0x0309),
    (0x1EED, 0x01B0, 0x0309),
    (0x1EEE, 0x01AF, 0x0303),
    (0x1EEF, 0x01B0, 0x0303),
    (0x1EF0, 0x01AF, 0x0323),
    (0x1EF1, 0x01B0, 0x0323),
    (0x1EF2, 0x0059, 0x0300),
    (0x1EF3, 0x0079, 0x0300),
    (0x1EF4, 0x0059, 0x0323),
    (0x1EF5, 0x0079, 0x0323),
    (0x1EF6, 0x0059, 0x0309),
    (0x1EF7, 0x0079, 0x0309),
    (0x1EF8, 0x0059, 0x0303),
    (0x1EF9, 0x0079, 0x0303),
    (0x2126, 0x03A9, 0x0000),
    (0x212A, 0x004B, 0x0000),
    (0x212B, 0x00C5, 0x0000),
    (0xFA19, 0x795E, 0x0000),
];

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn nfd(value: &str) -> String {
        CanonicalForm::Nfd.normalize(value)
    }

    fn nfc(value: &str) -> String {
        CanonicalForm::Nfc.normalize(value)
    }

    #[test]
    fn hangul_and_latin_round_trip_through_both_forms() {
        let composed = "title = 'Xin chào thế giới'\nmsg = '안녕하세요'\nlabel = 'Résumé'\n";
        let decomposed = nfd(composed);
        assert_ne!(composed, decomposed);
        assert_eq!(nfc(&decomposed), composed);
        assert_eq!(nfd(&nfc(&decomposed)), decomposed);
    }

    #[test]
    fn canonically_equivalent_text_matches_and_keeps_file_form() {
        let composed = "title = 'Xin chào thế giới'\nmsg = '안녕하세요'\nlabel = 'Résumé'\n";
        let decomposed = nfd(composed);
        let old = "msg = '안녕하세요'";
        let new = "msg = '감사합니다'";
        let result = canonical_find_and_replace(&decomposed, old, new, false);
        assert!(result.is_success());
        assert_eq!(result.replacements, 1);
        assert!(result.canonical_retry);
        assert_eq!(result.content, nfd(&composed.replace(old, new)));
    }

    #[test]
    fn an_edit_writes_unconvertible_new_text_as_sent() {
        let line = "title = 'Xin chào thế giới'";
        for sent in ["300 \u{212a}", "\u{fa19}", "e\u{301} or \u{e9}"] {
            let result = canonical_find_and_replace(
                &nfd(&format!("{line}\n")),
                line,
                &format!("{line}  # {sent}"),
                false,
            );
            assert!(result.is_success(), "{sent}");
            assert_eq!(result.content, format!("{line}  # {sent}\n"), "{sent}");
        }
    }

    #[test]
    fn canonical_retry_never_edits_part_of_a_longer_character() {
        for (short, longer, new) in [("하", "한", "허"), ("â", "ấ", "e"), ("가", "각", "나")]
        {
            let both = nfd(&format!("a = '{short}'\nb = '{longer}'\n"));
            for replace_all in [false, true] {
                let result = canonical_find_and_replace(&both, short, new, replace_all);
                assert!(result.is_success(), "{short} in {longer}");
                assert_eq!(result.replacements, 1);
                assert_eq!(
                    result.content,
                    nfd(&format!("a = '{new}'\nb = '{longer}'\n"))
                );
                let only_longer = nfd(&format!("b = '{longer}'\n"));
                let miss = canonical_find_and_replace(
                    &only_longer,
                    &format!("b = '{short}"),
                    &format!("b = '{new}"),
                    replace_all,
                );
                assert_eq!(miss.content, only_longer);
                assert_eq!(miss.replacements, 0);
                assert!(miss.error.is_some());
            }
        }
    }

    #[test]
    fn canonical_retry_does_not_start_inside_a_combining_sequence() {
        let content = "x = 'e\u{301}\u{323}a\u{302}'\n";
        let result = canonical_find_and_replace(content, "\u{323}\u{e2}", "o", false);
        assert_eq!(result.replacements, 0);
        assert_eq!(result.content, content);
    }

    #[test]
    fn exact_replacement_still_replaces_multiple_occurrences_when_asked() {
        let result = canonical_find_and_replace("x x x", "x", "y", true);
        assert_eq!(result.content, "y y y");
        assert_eq!(result.replacements, 3);
        assert!(!result.canonical_retry);
    }

    #[test]
    fn exact_edit_never_splits_a_combining_sequence() {
        let content = "x = 'e\u{301}'\n";
        for replace_all in [false, true] {
            let result = canonical_find_and_replace(content, "e", "x", replace_all);
            assert_eq!(result.replacements, 0, "{replace_all}");
            assert_eq!(result.content, content, "{replace_all}");
            assert!(result.error.is_some(), "{replace_all}");
        }
    }

    #[test]
    fn exact_edit_never_splits_a_zwj_sequence() {
        let family = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}";
        for scalar in ["\u{1F468}", "\u{1F469}", "\u{1F467}"] {
            let result = canonical_find_and_replace(family, scalar, "x", false);
            assert_eq!(result.replacements, 0, "{scalar}");
            assert_eq!(result.content, family, "{scalar}");
        }
    }

    #[test]
    fn exact_edit_never_splits_a_regional_indicator_pair() {
        let flag = "\u{1F1F5}\u{1F1EA}";
        for scalar in ["\u{1F1F5}", "\u{1F1EA}"] {
            let result = canonical_find_and_replace(flag, scalar, "x", false);
            assert_eq!(result.replacements, 0, "{scalar}");
            assert_eq!(result.content, flag, "{scalar}");
        }
        let whole = canonical_find_and_replace(flag, flag, "x", false);
        assert_eq!(whole.replacements, 1);
        assert_eq!(whole.content, "x");
    }

    #[test]
    fn exact_edit_never_splits_a_crlf_pair() {
        let content = "line\r\nnext";
        for old in ["\r", "\n"] {
            let result = canonical_find_and_replace(content, old, "x", false);
            assert_eq!(result.replacements, 0, "{old:?}");
            assert_eq!(result.content, content, "{old:?}");
        }
        let whole = canonical_find_and_replace(content, "\r\n", "\n", false);
        assert_eq!(whole.replacements, 1);
        assert_eq!(whole.content, "line\nnext");
    }

    #[test]
    fn exact_edit_never_splits_variation_or_skin_tone_sequences() {
        let heart = "\u{2764}\u{FE0F}";
        let heart_result = canonical_find_and_replace(heart, "\u{2764}", "x", false);
        assert_eq!(heart_result.replacements, 0);
        let thumb = "\u{1F44D}\u{1F3FD}";
        for scalar in ["\u{1F44D}", "\u{1F3FD}"] {
            let result = canonical_find_and_replace(thumb, scalar, "x", false);
            assert_eq!(result.replacements, 0, "{scalar}");
            assert_eq!(result.content, thumb, "{scalar}");
        }
    }

    #[test]
    fn exact_edit_rejects_matches_that_begin_with_a_joining_scalar() {
        let thumb = "\u{1F44D}\u{1F3FD}";
        let family = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}";
        for (content, scalar) in [
            ("e\u{301}", "\u{301}"),
            (family, "\u{200D}"),
            (thumb, "\u{1F3FD}"),
        ] {
            let result = canonical_find_and_replace(content, scalar, "x", false);
            assert_eq!(result.replacements, 0, "{scalar:?}");
            assert_eq!(result.content, content, "{scalar:?}");
            assert!(result.error.is_some(), "{scalar:?}");
        }
    }

    #[test]
    fn exact_edit_never_splits_hangul_jamo_sequences() {
        for (content, old) in [
            ("\u{1100}\u{1100}", "\u{1100}"),
            ("\u{1100}\u{AC00}", "\u{1100}"),
            ("\u{AC00}\u{11A8}", "\u{AC00}"),
        ] {
            let result = canonical_find_and_replace(content, old, "x", false);
            assert_eq!(result.replacements, 0, "{content:?}");
            assert_eq!(result.content, content, "{content:?}");
        }
        let whole = canonical_find_and_replace("\u{1100}\u{AC00}", "\u{1100}\u{AC00}", "x", false);
        assert_eq!(whole.replacements, 1);
        assert_eq!(whole.content, "x");
    }

    fn response_for(ids: &[&str]) -> ProbeResponse {
        let data: Vec<Value> = ids.iter().map(|id| json!({"id": id})).collect();
        ProbeResponse::json(200, json!({"data": data}))
    }

    #[test]
    fn probe_rank_prefers_catalog_then_auth_then_other_errors() {
        assert_eq!(probe_response_rank(&response_for(&["m"])), 5);
        assert_eq!(
            probe_response_rank(&ProbeResponse::json(200, json!({"data": []}))),
            4
        );
        assert_eq!(
            probe_response_rank(&ProbeResponse::text(200, "<html>spa</html>")),
            1
        );
        assert_eq!(
            probe_response_rank(&ProbeResponse::json(401, json!({"error": "no"}))),
            3
        );
        assert_eq!(probe_response_rank(&ProbeResponse::text(404, "no")), 0);
        assert_eq!(probe_response_rank(&ProbeResponse::text(500, "no")), 2);
    }

    #[test]
    fn root_spa_html_falls_through_to_v1_models() {
        let typed = ProbeResponse::text(200, "<html><div id=root></div></html>");
        let alternate = response_for(&["gemini-test"]);
        let selected = select_models_probe(
            "http://127.0.0.1:8080",
            Some(&typed),
            Some(&alternate),
            false,
        );
        assert_eq!(
            selected
                .as_ref()
                .map(|selection| selection.resolved_base_url.as_str()),
            Some("http://127.0.0.1:8080/v1")
        );
    }

    #[test]
    fn auth_rejection_is_not_overwritten_by_root_spa_html() {
        let typed = response_for(&["model"]);
        let alternate = ProbeResponse::text(200, "<html>spa</html>");
        let selected = select_models_probe(
            "http://127.0.0.1:8080/v1",
            Some(&typed),
            Some(&alternate),
            false,
        );
        assert_eq!(selected.as_ref().map(|selection| selection.rank), Some(5));
        let refused = ProbeResponse::json(401, json!({"error": "bad key"}));
        let html = ProbeResponse::text(200, "<html>spa</html>");
        let selected = select_models_probe(
            "http://127.0.0.1:8080/v1",
            Some(&refused),
            Some(&html),
            false,
        );
        assert_eq!(
            selected.as_ref().map(|selection| selection.response.status),
            Some(401)
        );
    }

    #[test]
    fn onboarding_accepts_a_server_that_only_answers_the_alternate_path() {
        let typed = ProbeResponse::text(405, "method not allowed");
        let alternate = ProbeResponse::text(200, "OK");
        let selected = select_models_probe(
            "http://127.0.0.1:8080/v1",
            Some(&typed),
            Some(&alternate),
            true,
        );
        assert!(selected.is_some());
        let result = validate_models_probe(
            "http://127.0.0.1:8080/v1",
            selected.as_ref(),
            ApiKeySource::NoKey,
            true,
        );
        assert!(result.ok && result.reachable);
    }

    #[test]
    fn typed_endpoint_refusal_wins_over_alternate_catalog() {
        for status in [401, 403] {
            let typed = ProbeResponse::json(status, json!({"error": "bad key"}));
            let alternate = response_for(&["catalog-model"]);
            let selected = select_models_probe(
                "http://127.0.0.1:8080",
                Some(&typed),
                Some(&alternate),
                true,
            );
            assert_eq!(
                selected.as_ref().map(|selection| selection.response.status),
                Some(status)
            );
            assert_eq!(
                selected
                    .as_ref()
                    .map(|selection| selection.resolved_base_url.as_str()),
                Some("http://127.0.0.1:8080")
            );
            let result = validate_models_probe(
                "http://127.0.0.1:8080",
                selected.as_ref(),
                ApiKeySource::Typed,
                true,
            );
            assert!(!result.ok);
            assert!(result.reachable);
            assert!(result.models.is_empty());
            assert_eq!(result.message, ApiKeySource::Typed.rejected_message());
        }
    }

    #[test]
    fn saved_key_is_reused_only_for_its_own_origin() {
        let endpoint = CustomEndpoint {
            id: "myapi".to_owned(),
            name: "My API".to_owned(),
            urls: vec!["http://127.0.0.1:8080/v1".to_owned()],
            key_env: Some("MY_TEST_KEY".to_owned()),
            api_key: None,
            pooled_api_key: None,
        };
        let mut environment = BTreeMap::new();
        environment.insert("MY_TEST_KEY".to_owned(), "saved-test-key".to_owned());
        let same =
            resolve_saved_custom_endpoint_key(&endpoint, "http://127.0.0.1:8080/v1", &environment);
        assert_eq!(same.key, "saved-test-key");
        assert_eq!(same.source, ApiKeySource::Saved);
        let moved =
            resolve_saved_custom_endpoint_key(&endpoint, "http://other.example/v1", &environment);
        assert!(moved.key.is_empty());
        assert_eq!(moved.source, ApiKeySource::Moved);
        assert_eq!(
            moved.source.rejected_message(),
            "The endpoint needs an API key. The key saved for this endpoint is for a different address, so it was not sent here: enter the key for this address."
        );
    }

    #[test]
    fn explicit_blank_does_not_reuse_a_saved_key() {
        let endpoint = CustomEndpoint {
            id: "myapi".to_owned(),
            name: "My API".to_owned(),
            urls: vec!["https://api.example/v1".to_owned()],
            key_env: None,
            api_key: Some("saved-test-key".to_owned()),
            pooled_api_key: None,
        };
        let environment = BTreeMap::new();
        let resolution = resolve_validation_key(
            Some(""),
            Some(&endpoint),
            "https://api.example/v1",
            &environment,
        );
        assert!(resolution.key.is_empty());
        assert_eq!(resolution.source, ApiKeySource::NoKey);
        assert!(
            ApiKeySource::NoKey
                .rejected_message()
                .contains("none was sent")
        );
    }

    #[test]
    fn unresolved_env_template_is_not_sent_as_a_bearer_token() {
        let endpoint = CustomEndpoint {
            id: "template".to_owned(),
            name: "Template".to_owned(),
            urls: vec!["https://api.example/v1".to_owned()],
            key_env: None,
            api_key: Some("${UNSET_TEST_VAR}".to_owned()),
            pooled_api_key: None,
        };
        let resolution = resolve_saved_custom_endpoint_key(
            &endpoint,
            "https://api.example/v1",
            &BTreeMap::new(),
        );
        assert!(resolution.key.is_empty());
    }

    #[test]
    fn fallback_entry_carries_a_credential_pointer_not_a_template() {
        let entry = fallback_entry_from_model_cfg(&json!({
            "provider": "custom",
            "default": "some-model",
            "base_url": "https://api.example/v1",
            "api_key": "${MY_CUSTOM_KEY}"
        }));
        assert_eq!(
            entry,
            Some(FallbackEntry {
                provider: "custom".to_owned(),
                model: "some-model".to_owned(),
                base_url: Some("https://api.example/v1".to_owned()),
                api_mode: None,
                credential: Some(CredentialPointer::KeyEnv("MY_CUSTOM_KEY".to_owned())),
            })
        );
    }

    #[test]
    fn managed_route_keeps_the_raw_key_pointer() {
        let loaded = json!({
            "provider": "custom-managed",
            "default": "managed-model",
            "base_url": "https://api.example/v1"
        });
        let raw = json!({
            "provider": "custom",
            "default": "picked-model",
            "api_key": "${MANAGED_TEST_KEY}"
        });
        let entry = fallback_entry_from_loaded_route(&loaded, Some(&raw));
        assert!(entry.is_some());
        if let Some(entry) = entry {
            assert_eq!(entry.provider, "custom-managed");
            assert_eq!(entry.model, "managed-model");
            assert_eq!(
                entry.credential,
                Some(CredentialPointer::KeyEnv("MANAGED_TEST_KEY".to_owned()))
            );
        }
    }

    #[test]
    fn cancelled_fallback_add_changes_nothing() {
        let primary = FallbackEntry {
            provider: "custom".to_owned(),
            model: "primary".to_owned(),
            base_url: None,
            api_mode: None,
            credential: None,
        };
        assert_eq!(
            decide_fallback_add(true, Some(primary.clone()), Some(&primary), &[]),
            FallbackAddOutcome::Cancelled
        );
        assert_eq!(
            decide_fallback_add(false, Some(primary.clone()), Some(&primary), &[]),
            FallbackAddOutcome::MatchesPrimary
        );
    }

    #[test]
    fn stale_spare_login_does_not_read_as_signed_out() {
        let probe = GithubAuthProbe {
            available: true,
            auth_status_ok: false,
            api_user_ok: true,
            repo_view_ok: true,
        };
        assert!(github_signed_in(probe));
        assert!(github_review_ready(probe));
        let signed_out = GithubAuthProbe {
            available: true,
            auth_status_ok: false,
            api_user_ok: false,
            repo_view_ok: false,
        };
        assert!(!github_signed_in(signed_out));
        assert!(!github_review_ready(signed_out));
    }

    #[test]
    fn table_cell_carries_each_links_own_target_index() {
        let cell = parse_table_cell("[docs](https://d.example/) and [site](https://s.example/)");
        assert_eq!(
            cell.targets,
            vec![
                "https://d.example/".to_owned(),
                "https://s.example/".to_owned()
            ]
        );
        assert_eq!(cell.lines.len(), 1);
        assert_eq!(cell.lines[0].target_indices(), vec![0, 1]);
        let wrapped = wrap_table_cell(&cell, 10, true);
        let all_targets: Vec<usize> = wrapped
            .iter()
            .flat_map(TableCellLine::target_indices)
            .collect();
        assert_eq!(all_targets, vec![0, 1]);
    }

    #[test]
    fn malformed_link_never_pairs_a_label_with_the_wrong_target() {
        let cell = parse_table_cell("[a [b [c]]](https://a.example/) [docs](https://d.example/)");
        let docs_targets: Vec<&str> = cell
            .lines
            .iter()
            .flat_map(|line| {
                line.links.iter().filter_map(|link| {
                    let span_text = line.text.get(link.start..link.end)?;
                    (span_text == "docs").then(|| cell.targets[link.target_index].as_str())
                })
            })
            .collect();
        assert_eq!(docs_targets, vec!["https://d.example/"]);
    }

    #[test]
    fn malformed_table_links_scan_without_rescanning_suffixes() {
        let raw = "[a](x ".repeat(50_000);
        let parsed = parse_table_cell(&raw);
        assert!(parsed.targets.is_empty());
        assert_eq!(parsed.lines.len(), 1);
        assert_eq!(parsed.lines[0].text.matches("[a](x").count(), 50_000);
    }

    #[test]
    fn bare_urls_in_table_cells_open_the_address_prose_would() {
        for (cell, target) in [
            ("https://x.example/t?k=abc_", "https://x.example/t?k=abc_"),
            (
                "_styled_ https://x.example/t?k=abc_",
                "https://x.example/t?k=abc_",
            ),
            ("https://x.example/t?k=abc==", "https://x.example/t?k=abc=="),
            (
                "https://x.example/ref#object.__init__",
                "https://x.example/ref#object.__init__",
            ),
            ("~~https://x.example/a~~", "https://x.example/a"),
            ("**see https://x.example/a**.", "https://x.example/a"),
            ("_see https://x.example/a_", "https://x.example/a"),
            ("https://x.example/a<br>next", "https://x.example/a"),
        ] {
            let parsed = parse_table_cell(cell);
            assert_eq!(parsed.targets, vec![target.to_owned()], "{cell}");
            assert!(
                parsed.lines.iter().any(|line| line.text.contains(target)),
                "{cell}"
            );
        }
    }

    #[test]
    fn long_leading_whitespace_and_combining_runs_stay_linear() {
        let padded = format!("{}x", " ".repeat(100_000));
        let parsed = parse_table_cell(&padded);
        assert_eq!(parsed.lines[0].text, "x");
        let combining = format!("e{}", "\u{301}".repeat(100_000));
        let composed = nfc(&combining);
        assert_eq!(composed.chars().next(), Some('\u{e9}'));
        assert_eq!(composed.chars().count(), 100_000);
    }

    #[test]
    fn table_wrap_keeps_link_metadata_and_code_literal() {
        let cell = parse_table_cell("before `:id:` [docs here](https://d.example/x) after");
        assert_eq!(cell.targets, vec!["https://d.example/x".to_owned()]);
        let wrapped = wrap_table_cell(&cell, 12, false);
        assert!(wrapped.iter().any(|line| !line.links.is_empty()));
        assert!(
            wrapped
                .iter()
                .any(|line| line.text.contains(":id:") && line.links.is_empty())
        );
    }

    #[test]
    fn mac_option_types_composed_ascii_punctuation_only() {
        for ch in ['@', '|', '[', ']', '{', '}', '\\', '~'] {
            let key = ch.to_string();
            let event = MacOptionKeyEvent {
                event_type: "keydown",
                key: &key,
                alt_key: true,
                ctrl_key: false,
                meta_key: false,
                is_composing: false,
            };
            assert_eq!(mac_option_composed_text(event, true), Some(ch));
            let not_mac = MacOptionKeyEvent {
                is_composing: false,
                ..event
            };
            assert_eq!(mac_option_composed_text(not_mac, false), None);
            let with_meta = MacOptionKeyEvent {
                meta_key: true,
                ..event
            };
            assert_eq!(mac_option_composed_text(with_meta, true), None);
        }
        for key in ["a", "Z", "0", "9", " ", "\u{222b}"] {
            let event = MacOptionKeyEvent {
                event_type: "keydown",
                key,
                alt_key: true,
                ctrl_key: false,
                meta_key: false,
                is_composing: false,
            };
            assert_eq!(mac_option_composed_text(event, true), None);
        }
    }
}
