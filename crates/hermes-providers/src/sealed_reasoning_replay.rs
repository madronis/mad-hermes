//! Byte-exact preservation of inline sealed reasoning during secret redaction.
//!
//! Chat-completions relays can place a signed Responses reasoning item inside
//! ordinary `reasoning_content`. Its ciphertext is replay material whose bytes
//! are authenticated by the provider, so masking it invalidates every later
//! replay. Only a complete block with the recognized marker, reasoning id, and
//! Fernet-shaped body is exempt. Every other byte remains ordinary readable
//! input to the redactor.

use hermes_security::Redactor;

/// Marker introducing an inline encrypted reasoning item.
pub const SEALED_REASONING_MARKER: &str = "__ENCRYPTED_REASONING__";

const SEALED_REASONING_ID_PREFIX: &str = "id=rs_";
const SEALED_REASONING_BODY_PREFIX: &str = "gAAAA";

/// Return `text` only when it is exactly one complete sealed reasoning block.
///
/// Surrounding whitespace or readable content disqualifies the whole string.
/// Individual complete blocks can still be preserved inside a larger reasoning
/// field by [`redact_reasoning_replay_with`].
#[must_use]
pub fn whole_sealed_reasoning_block(text: &str) -> Option<&str> {
    let length = sealed_reasoning_block_len(text)?;
    (length == text.len()).then_some(text)
}

/// Redact readable reasoning while replaying intact sealed blocks byte-exactly.
///
/// This applies the shared Hermes credential redactor to every unsealed span.
#[must_use]
pub fn redact_reasoning_replay(text: &str) -> String {
    redact_reasoning_replay_with(text, |readable| Redactor::redact_text(readable, None))
}

/// Redact readable reasoning with `mask` while preserving sealed blocks exactly.
///
/// A valid block starts with `__ENCRYPTED_REASONING__id=rs_`, carries a
/// nonempty ASCII alphanumeric, underscore, or hyphen id, optional whitespace,
/// and a nonempty `gAAAA...` body restricted to the Fernet token alphabet.
/// Partial markers, missing ids, missing bodies, and other malformed shapes are
/// passed to `mask`. Text before and after a valid block is always masked too.
#[must_use]
pub fn redact_reasoning_replay_with<F>(text: &str, mut mask: F) -> String
where
    F: FnMut(&str) -> String,
{
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    while let Some(relative) = text
        .get(cursor..)
        .and_then(|remaining| remaining.find(SEALED_REASONING_MARKER))
    {
        let start = cursor.saturating_add(relative);
        let Some(tail) = text.get(start..) else {
            break;
        };
        if let Some(length) = sealed_reasoning_block_len(tail) {
            if let Some(readable) = text.get(cursor..start).filter(|slice| !slice.is_empty()) {
                output.push_str(&mask(readable));
            }
            let end = start.saturating_add(length);
            if let Some(sealed) = text.get(start..end) {
                output.push_str(sealed);
                cursor = end;
                continue;
            }
        }

        let marker_end = start.saturating_add(SEALED_REASONING_MARKER.len());
        if let Some(readable) = text.get(cursor..marker_end) {
            output.push_str(&mask(readable));
            cursor = marker_end;
        } else {
            break;
        }
    }
    if let Some(remainder) = text.get(cursor..).filter(|slice| !slice.is_empty()) {
        output.push_str(&mask(remainder));
    }
    output
}

/// Byte length of a valid sealed block at the start of `text`.
fn sealed_reasoning_block_len(text: &str) -> Option<usize> {
    let mut prefix =
        String::with_capacity(SEALED_REASONING_MARKER.len() + SEALED_REASONING_ID_PREFIX.len());
    prefix.push_str(SEALED_REASONING_MARKER);
    prefix.push_str(SEALED_REASONING_ID_PREFIX);
    if !text.starts_with(&prefix) {
        return None;
    }

    let bytes = text.as_bytes();
    let mut cursor = prefix.len();
    let id_start = cursor;
    while let Some(byte) = bytes.get(cursor) {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-') {
            cursor = cursor.saturating_add(1);
        } else {
            break;
        }
    }
    if cursor == id_start {
        return None;
    }
    while let Some(remainder) = text.get(cursor..) {
        let Some(character) = remainder.chars().next() else {
            break;
        };
        if !character.is_whitespace() {
            break;
        }
        cursor = cursor.saturating_add(character.len_utf8());
    }
    let body = text.get(cursor..)?;
    if !body.starts_with(SEALED_REASONING_BODY_PREFIX) {
        return None;
    }
    let body_start = cursor.saturating_add(SEALED_REASONING_BODY_PREFIX.len());
    cursor = body_start;
    while let Some(byte) = bytes.get(cursor) {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'=' | b'-') {
            cursor = cursor.saturating_add(1);
        } else {
            break;
        }
    }
    (cursor > body_start).then_some(cursor)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;

    fn mask_private(readable: &str) -> String {
        readable.replace("private", "[redacted]")
    }

    fn sealed() -> &'static str {
        "__ENCRYPTED_REASONING__id=rs_fixture-1\ngAAAAfixture_BODY-123="
    }

    #[test]
    fn inline_sealed_reasoning_replays_byte_exact_and_masks_readable_neighbors() {
        let input = format!("private before\n\n{} private after", sealed());
        let replay = redact_reasoning_replay_with(&input, mask_private);
        assert!(replay.contains(sealed()), "{replay}");
        assert!(!replay.contains("private"), "{replay}");
        assert_eq!(replay.matches("[redacted]").count(), 2);

        let sealed_only = redact_reasoning_replay_with(sealed(), |_| {
            panic!("a complete sealed block must not be masked")
        });
        assert_eq!(sealed_only.as_bytes(), sealed().as_bytes());
    }

    #[test]
    fn only_a_whole_intact_block_qualifies_for_whole_block_replay() {
        assert_eq!(whole_sealed_reasoning_block(sealed()), Some(sealed()));
        for invalid in [
            "",
            " __ENCRYPTED_REASONING__id=rs_a gAAAAabc",
            "__ENCRYPTED_REASONING__id=rs_a gAAAAabc trailing",
            "__ENCRYPTED_REASONING__id=rs_ gAAAAabc",
            "__ENCRYPTED_REASONING__id=other gAAAAabc",
            "__ENCRYPTED_REASONING__id=rs_a no-token",
            "__ENCRYPTED_REASONING__id=rs_a gAAAA",
            "__ENCRYPTED_REASONING__id=rs_a gAAAabc",
        ] {
            assert_eq!(whole_sealed_reasoning_block(invalid), None, "{invalid}");
        }
    }

    #[test]
    fn bare_partial_and_unsealed_markers_never_disable_masking() {
        for input in [
            "the marker __ENCRYPTED_REASONING__ is private",
            "__ENCRYPTED_REASONING__id=rs_\nprivate",
            "__ENCRYPTED_REASONING__id=rs_a gAAA private",
            "__ENCRYPTED_REASONING__id=rs_a gAAAA private",
            "__ENCRYPTED_REASONING__id=rs_a private",
        ] {
            let output = redact_reasoning_replay_with(input, mask_private);
            assert!(!output.contains("private"), "{input}: {output}");
            assert!(!output.contains("gAAAAfixture_BODY"), "{output}");
        }
    }

    #[test]
    fn malformed_block_does_not_hide_a_later_valid_block_or_suffix() {
        let input = format!(
            "private __ENCRYPTED_REASONING__not-a-block private\n{} private tail",
            sealed()
        );
        let output = redact_reasoning_replay_with(&input, mask_private);
        assert!(output.contains(sealed()), "{output}");
        assert!(!output.contains("private"), "{output}");
        assert_eq!(output.matches("[redacted]").count(), 3);
    }

    #[test]
    fn block_parser_accepts_upstream_token_alphabet_and_internal_whitespace() {
        let block = "__ENCRYPTED_REASONING__id=rs_Az09_-\t\r\ngAAAAAz09_=-";
        assert_eq!(whole_sealed_reasoning_block(block), Some(block));
        let replay = redact_reasoning_replay_with(block, |readable| readable.to_owned());
        assert_eq!(replay, block);
    }
}
