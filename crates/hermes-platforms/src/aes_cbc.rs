//! Pure-Rust AES-256-CBC and PKCS#7 helpers for vendor callback envelopes.
//!
//! The module implements AES-256 block encryption and decryption, CBC mode,
//! canonical 43-character EncodingAESKey handling, and PKCS#7 padding for
//! both standard 16-byte Feishu/Lark payloads and 32-byte WeChat/WeCom
//! payloads. Callers remain responsible for authenticating a callback before
//! invoking decryption.

use base64::Engine as _;
use hermes_core::{HermesError, HermesResult};
use sha2::{Digest, Sha256};
use zeroize::{Zeroize, Zeroizing};

/// AES block size, in bytes.
pub(crate) const AES_BLOCK_BYTES: usize = 16;

/// AES-256 key size, in bytes.
pub(crate) const AES256_KEY_BYTES: usize = 32;

/// Number of expanded AES-256 round-key words.
const AES256_ROUND_KEY_WORDS: usize = 60;

/// Length of a canonical EncodingAESKey, in characters.
pub(crate) const ENCODING_AES_KEY_CHARS: usize = 43;

/// WeChat and WeCom PKCS#7 padding multiple, in bytes.
pub(crate) const VENDOR_PKCS7_BLOCK_BYTES: usize = 32;

/// Standard PKCS#7 padding multiple, in bytes.
pub(crate) const STANDARD_PKCS7_BLOCK_BYTES: usize = AES_BLOCK_BYTES;

const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

/// Validate a canonical 43-character EncodingAESKey.
///
/// The accepted alphabet is the standard Base64 set (`[A-Za-z0-9+/]`).
/// Padding, whitespace, control characters, and non-canonical trailing bits
/// fail closed. Error messages name only the credential kind.
pub(crate) fn validate_encoding_aes_key(raw: &str, kind: &str) -> HermesResult<String> {
    if raw.len() != ENCODING_AES_KEY_CHARS
        || !raw
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/'))
    {
        return Err(HermesError::Validation(format!(
            "{kind} must contain exactly 43 standard Base64 characters"
        )));
    }
    let decoded = decode_encoding_aes_key(raw)
        .ok_or_else(|| HermesError::Validation(format!("{kind} must decode to 32 bytes")))?;
    let canonical = base64::engine::general_purpose::STANDARD.encode(decoded);
    if canonical.trim_end_matches('=') != raw {
        return Err(HermesError::Validation(format!(
            "{kind} must be canonical standard Base64"
        )));
    }
    Ok(raw.to_owned())
}

/// Decode an unpadded 43-character EncodingAESKey into 32 key bytes.
pub(crate) fn decode_encoding_aes_key(raw: &str) -> Option<[u8; AES256_KEY_BYTES]> {
    if raw.len() != ENCODING_AES_KEY_CHARS {
        return None;
    }
    let decoded = Zeroizing::new(
        base64::engine::general_purpose::STANDARD
            .decode(format!("{raw}="))
            .ok()?,
    );
    decoded.as_slice().try_into().ok()
}

/// Derive a Feishu/Lark AES key with SHA-256 over the configured secret.
pub(crate) fn sha256_aes_key(secret: &str) -> Zeroizing<[u8; AES256_KEY_BYTES]> {
    let mut hashed = Sha256::digest(secret.as_bytes());
    let mut key = Zeroizing::new([0_u8; AES256_KEY_BYTES]);
    key.copy_from_slice(&hashed);
    hashed.as_mut_slice().zeroize();
    key
}

/// Encrypt a plaintext buffer with AES-256-CBC and PKCS#7 padding.
///
/// `padding_block_bytes` is either 16 for standard callbacks or 32 for
/// WeChat/WeCom framed callbacks. Empty plaintext is valid and receives a
/// full padding block. Invalid padding multiples and oversized buffers fail
/// closed without panicking.
pub(crate) fn encrypt_cbc_pkcs7(
    key: &[u8; AES256_KEY_BYTES],
    iv: &[u8; AES_BLOCK_BYTES],
    plaintext: &[u8],
    padding_block_bytes: usize,
) -> Option<Vec<u8>> {
    if !valid_padding_multiple(padding_block_bytes) {
        return None;
    }
    let remainder = plaintext.len() % padding_block_bytes;
    let padding = if remainder == 0 {
        padding_block_bytes
    } else {
        padding_block_bytes.checked_sub(remainder)?
    };
    let padded_len = plaintext.len().checked_add(padding)?;
    let padding_byte = u8::try_from(padding).ok()?;
    let mut padded = Zeroizing::new(Vec::with_capacity(padded_len));
    padded.extend_from_slice(plaintext);
    padded.resize(padded_len, padding_byte);
    encrypt_cbc_blocks(key, iv, padded.as_slice())
}

/// Decrypt AES-256-CBC ciphertext and remove PKCS#7 padding.
///
/// `padding_block_bytes` is either 16 or 32. Empty or non-block-aligned
/// ciphertext, invalid padding, and inner length mismatches return `None`.
pub(crate) fn decrypt_cbc_pkcs7(
    key: &[u8; AES256_KEY_BYTES],
    iv: &[u8; AES_BLOCK_BYTES],
    ciphertext: &[u8],
    padding_block_bytes: usize,
) -> Option<Zeroizing<Vec<u8>>> {
    if !valid_padding_multiple(padding_block_bytes) {
        return None;
    }
    let padded = decrypt_cbc_blocks(key, iv, ciphertext)?;
    unpad_pkcs7(padded, padding_block_bytes)
}

/// Return whether a padding multiple is one of the two supported sizes.
fn valid_padding_multiple(padding_block_bytes: usize) -> bool {
    matches!(
        padding_block_bytes,
        STANDARD_PKCS7_BLOCK_BYTES | VENDOR_PKCS7_BLOCK_BYTES
    )
}

/// Multiply two bytes in the AES finite field.
fn aes_gf_multiply(mut left: u8, mut right: u8) -> u8 {
    let mut product = 0_u8;
    for _ in 0..8 {
        if right & 1 != 0 {
            product ^= left;
        }
        left = (left << 1) ^ if left & 0x80 == 0 { 0 } else { 0x1b };
        right >>= 1;
    }
    product
}

/// Expand a 32-byte key into zeroizing AES-256 round-key words.
fn aes256_round_keys(key: &[u8; AES256_KEY_BYTES]) -> Zeroizing<[u32; AES256_ROUND_KEY_WORDS]> {
    let mut words = Zeroizing::new([0_u32; AES256_ROUND_KEY_WORDS]);
    for (index, chunk) in key.as_chunks::<4>().0.iter().enumerate() {
        words[index] = u32::from_be_bytes(*chunk);
    }
    let mut round_constant = 1_u8;
    for index in 8..AES256_ROUND_KEY_WORDS {
        let mut temporary = words[index - 1];
        if index % 8 == 0 {
            temporary = aes_sub_word(temporary.rotate_left(8)) ^ (u32::from(round_constant) << 24);
            round_constant = aes_gf_multiply(round_constant, 2);
        } else if index % 8 == 4 {
            temporary = aes_sub_word(temporary);
        }
        words[index] = words[index - 8] ^ temporary;
    }
    words
}

/// Apply the AES S-box to one key-schedule word.
fn aes_sub_word(word: u32) -> u32 {
    let bytes = word.to_be_bytes().map(|byte| AES_SBOX[usize::from(byte)]);
    u32::from_be_bytes(bytes)
}

/// Derive the inverse S-box from the canonical forward table.
fn aes_inverse_sbox() -> [u8; 256] {
    let mut inverse = [0_u8; 256];
    for (index, value) in AES_SBOX.iter().enumerate() {
        inverse[usize::from(*value)] = u8::try_from(index).unwrap_or(0);
    }
    inverse
}

/// XOR one round key into a column-major AES state.
fn aes_add_round_key(state: &mut [u8; 16], words: &[u32; 60], round: usize) {
    for (column, word) in words.iter().skip(round * 4).take(4).enumerate() {
        for (row, byte) in word.to_be_bytes().iter().enumerate() {
            state[column * 4 + row] ^= byte;
        }
    }
}

/// Substitute state bytes with a forward or inverse S-box.
fn aes_substitute(state: &mut [u8; 16], table: &[u8; 256]) {
    for byte in state {
        *byte = table[usize::from(*byte)];
    }
}

/// Shift AES rows, optionally in the inverse direction.
fn aes_shift_rows(state: &mut [u8; 16], inverse: bool) {
    let initial = *state;
    for row in 1..4 {
        for column in 0..4 {
            let source = if inverse {
                (column + 4 - row) % 4
            } else {
                (column + row) % 4
            };
            state[column * 4 + row] = initial[source * 4 + row];
        }
    }
}

/// Mix one AES column with the forward or inverse matrix.
fn aes_mix_columns(state: &mut [u8; 16], inverse: bool) {
    let coefficients = if inverse {
        [
            [14, 11, 13, 9],
            [9, 14, 11, 13],
            [13, 9, 14, 11],
            [11, 13, 9, 14],
        ]
    } else {
        [[2, 3, 1, 1], [1, 2, 3, 1], [1, 1, 2, 3], [3, 1, 1, 2]]
    };
    for column in state.as_chunks_mut::<4>().0 {
        let initial: [u8; 4] = *column;
        for (row, output) in column.iter_mut().enumerate() {
            *output = (0..4).fold(0_u8, |value, factor| {
                value ^ aes_gf_multiply(initial[factor], coefficients[row][factor])
            });
        }
    }
}

/// Encrypt one AES-256 block.
fn aes256_encrypt_block(block: [u8; 16], words: &[u32; 60]) -> [u8; 16] {
    let mut state = block;
    aes_add_round_key(&mut state, words, 0);
    for round in 1..14 {
        aes_substitute(&mut state, &AES_SBOX);
        aes_shift_rows(&mut state, false);
        aes_mix_columns(&mut state, false);
        aes_add_round_key(&mut state, words, round);
    }
    aes_substitute(&mut state, &AES_SBOX);
    aes_shift_rows(&mut state, false);
    aes_add_round_key(&mut state, words, 14);
    state
}

/// Decrypt one AES-256 block.
fn aes256_decrypt_block(block: [u8; 16], words: &[u32; 60], inverse_sbox: &[u8; 256]) -> [u8; 16] {
    let mut state = block;
    aes_add_round_key(&mut state, words, 14);
    for round in (1..14).rev() {
        aes_shift_rows(&mut state, true);
        aes_substitute(&mut state, inverse_sbox);
        aes_add_round_key(&mut state, words, round);
        aes_mix_columns(&mut state, true);
    }
    aes_shift_rows(&mut state, true);
    aes_substitute(&mut state, inverse_sbox);
    aes_add_round_key(&mut state, words, 0);
    state
}

/// Encrypt complete CBC blocks with no padding.
pub(crate) fn encrypt_cbc_blocks(
    key: &[u8; AES256_KEY_BYTES],
    iv: &[u8; AES_BLOCK_BYTES],
    plaintext: &[u8],
) -> Option<Vec<u8>> {
    if plaintext.is_empty() || !plaintext.len().is_multiple_of(AES_BLOCK_BYTES) {
        return None;
    }
    let round_keys = aes256_round_keys(key);
    let mut previous = Zeroizing::new(*iv);
    let mut ciphertext = Vec::with_capacity(plaintext.len());
    for chunk in plaintext.as_chunks::<AES_BLOCK_BYTES>().0 {
        let mut block = Zeroizing::new(*chunk);
        for (byte, prior) in block.iter_mut().zip(previous.iter()) {
            *byte ^= prior;
        }
        let encrypted = aes256_encrypt_block(*block, &round_keys);
        previous.copy_from_slice(&encrypted);
        ciphertext.extend_from_slice(&encrypted);
    }
    Some(ciphertext)
}

/// Decrypt complete CBC blocks with no padding removal.
fn decrypt_cbc_blocks(
    key: &[u8; AES256_KEY_BYTES],
    iv: &[u8; AES_BLOCK_BYTES],
    ciphertext: &[u8],
) -> Option<Zeroizing<Vec<u8>>> {
    if ciphertext.is_empty() || !ciphertext.len().is_multiple_of(AES_BLOCK_BYTES) {
        return None;
    }
    let round_keys = aes256_round_keys(key);
    let inverse_sbox = aes_inverse_sbox();
    let mut previous = Zeroizing::new(*iv);
    let mut plaintext = Zeroizing::new(Vec::with_capacity(ciphertext.len()));
    for chunk in ciphertext.as_chunks::<AES_BLOCK_BYTES>().0 {
        let block = *chunk;
        let mut decrypted = Zeroizing::new(aes256_decrypt_block(block, &round_keys, &inverse_sbox));
        for (byte, prior) in decrypted.iter_mut().zip(previous.iter()) {
            *byte ^= prior;
        }
        plaintext.extend_from_slice(decrypted.as_slice());
        previous.copy_from_slice(&block);
    }
    Some(plaintext)
}

/// Validate and remove PKCS#7 padding in constant time over the final block.
///
/// The plaintext length is public, so a buffer shorter than one block or one
/// that is not block aligned fails closed. Every trailing byte of the final
/// block is then folded into `diff` on a fixed trip count: `mask` is `0xFF`
/// exactly for the pad-length bytes and `0x00` before them, so neither the
/// pad value nor its content shapes the loop.
fn unpad_pkcs7(
    mut padded: Zeroizing<Vec<u8>>,
    padding_block_bytes: usize,
) -> Option<Zeroizing<Vec<u8>>> {
    if padded.len() < padding_block_bytes || !padded.len().is_multiple_of(padding_block_bytes) {
        return None;
    }
    let block_start = padded.len().checked_sub(padding_block_bytes)?;
    let tail = &padded[block_start..];
    let pad_u8 = *tail.last()?;
    let pad = usize::from(pad_u8);
    let in_range = pad >= 1 && pad <= padding_block_bytes;
    let mut diff = 0_u8;
    for (idx, &byte) in tail.iter().enumerate() {
        let mask = 0_u8.wrapping_sub(u8::from(padding_block_bytes - idx <= pad));
        diff |= (byte ^ pad_u8) & mask;
    }
    if !in_range || diff != 0 {
        return None;
    }
    let start = padded.len().checked_sub(pad)?;
    padded.truncate(start);
    Some(padded)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unwrap a test option without a lint suppression.
    fn must<T>(value: Option<T>) -> T {
        match value {
            Some(value) => value,
            None => panic!("test fixture expected a value"),
        }
    }

    /// Unwrap a test result without a lint suppression.
    fn must_ok<T, E: std::fmt::Display>(value: Result<T, E>) -> T {
        match value {
            Ok(value) => value,
            Err(error) => panic!("test fixture expected success: {error}"),
        }
    }

    /// Synthetic AES-256 key used only by round-trip vectors.
    fn test_key() -> [u8; 32] {
        must((0_u8..32).collect::<Vec<_>>().try_into().ok())
    }

    /// Synthetic CBC initialization vector.
    fn test_iv() -> [u8; 16] {
        [0x5a_u8; 16]
    }

    /// Build a canonical EncodingAESKey without a literal credential.
    fn test_encoding_key() -> String {
        let encoded =
            base64::engine::general_purpose::STANDARD.encode((0_u8..32).collect::<Vec<_>>());
        encoded.trim_end_matches('=').to_owned()
    }

    /// Encrypt an already padded buffer for negative padding tests.
    fn encrypt_padded(plaintext: &[u8]) -> String {
        base64::engine::general_purpose::STANDARD.encode(must(encrypt_cbc_blocks(
            &test_key(),
            &test_iv(),
            plaintext,
        )))
    }

    /// Decrypt a Base64 ciphertext fixture with one padding multiple.
    fn decrypt_fixture(ciphertext: &str, padding_block_bytes: usize) -> Option<Vec<u8>> {
        let ciphertext = must_ok(base64::engine::general_purpose::STANDARD.decode(ciphertext));
        decrypt_cbc_pkcs7(&test_key(), &test_iv(), &ciphertext, padding_block_bytes)
            .map(|plaintext| plaintext.as_slice().to_vec())
    }

    #[test]
    fn aes256_matches_the_independent_fips197_block_vector() {
        let key = test_key();
        let block = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        let expected = must_ok(hex::decode("8ea2b7ca516745bfeafc49904b496089"));
        let words = aes256_round_keys(&key);
        let encrypted = aes256_encrypt_block(block, &words);
        assert_eq!(encrypted.as_slice(), expected.as_slice());
        assert_eq!(
            aes256_decrypt_block(encrypted, &words, &aes_inverse_sbox()),
            block
        );
    }

    #[test]
    fn standard_pkcs7_round_trips_and_rejects_bad_padding() {
        for plaintext in [b"".as_slice(), b"a", b"123456789012345"] {
            let ciphertext = must(encrypt_cbc_pkcs7(
                &test_key(),
                &test_iv(),
                plaintext,
                STANDARD_PKCS7_BLOCK_BYTES,
            ));
            assert_eq!(ciphertext.len() % AES_BLOCK_BYTES, 0);
            let decrypted = must(decrypt_cbc_pkcs7(
                &test_key(),
                &test_iv(),
                &ciphertext,
                STANDARD_PKCS7_BLOCK_BYTES,
            ));
            assert_eq!(decrypted.as_slice(), plaintext);
        }

        let mut no_padding = b"1234567890123456".to_vec();
        no_padding.extend_from_slice(&[0_u8; 16]);
        let encoded = encrypt_padded(&no_padding);
        assert_eq!(decrypt_fixture(&encoded, STANDARD_PKCS7_BLOCK_BYTES), None);

        let mut oversize = b"1234567890123456".to_vec();
        oversize.extend_from_slice(&[17_u8; 16]);
        let encoded = encrypt_padded(&oversize);
        assert_eq!(decrypt_fixture(&encoded, STANDARD_PKCS7_BLOCK_BYTES), None);
    }

    #[test]
    fn vendor_pkcs7_accepts_supported_edges_and_rejects_zero_oversize_and_corruption() {
        let cases: [(usize, usize); 4] = [(31, 1), (16, 16), (8, 24), (0, 32)];
        for (plaintext_len, padding) in cases {
            let mut padded = vec![0x41_u8; plaintext_len];
            let pad_byte = must(u8::try_from(padding).ok());
            padded.resize(padded.len() + padding, pad_byte);
            assert_eq!(padded.len() % AES_BLOCK_BYTES, 0);
            let encoded = encrypt_padded(&padded);
            assert_eq!(
                decrypt_fixture(&encoded, VENDOR_PKCS7_BLOCK_BYTES),
                Some(vec![0x41_u8; plaintext_len]),
                "padding {padding}"
            );
        }

        let mut zero = vec![0x41_u8; 32];
        zero.extend_from_slice(&[0_u8; 32]);
        let encoded = encrypt_padded(&zero);
        assert_eq!(decrypt_fixture(&encoded, VENDOR_PKCS7_BLOCK_BYTES), None);

        let mut oversize = vec![0x41_u8; 31];
        oversize.extend_from_slice(&[33_u8; 33]);
        let encoded = encrypt_padded(&oversize);
        assert_eq!(decrypt_fixture(&encoded, VENDOR_PKCS7_BLOCK_BYTES), None);

        let mut corrupted = vec![0x41_u8; 32];
        corrupted.extend_from_slice(&[32_u8; 32]);
        let last = corrupted.len() - 1;
        corrupted[last] = 31;
        let encoded = encrypt_padded(&corrupted);
        assert_eq!(decrypt_fixture(&encoded, VENDOR_PKCS7_BLOCK_BYTES), None);
    }

    #[test]
    fn cbc_rejects_wrong_keys_and_malformed_lengths() {
        let plaintext = b"callback payload";
        let ciphertext = must(encrypt_cbc_pkcs7(
            &test_key(),
            &test_iv(),
            plaintext,
            STANDARD_PKCS7_BLOCK_BYTES,
        ));
        let mut wrong_key = test_key();
        wrong_key[0] ^= 0x01;
        assert!(
            decrypt_cbc_pkcs7(
                &wrong_key,
                &test_iv(),
                &ciphertext,
                STANDARD_PKCS7_BLOCK_BYTES
            )
            .is_none()
        );
        assert!(
            decrypt_cbc_pkcs7(
                &test_key(),
                &test_iv(),
                &ciphertext[..ciphertext.len() - 1],
                STANDARD_PKCS7_BLOCK_BYTES
            )
            .is_none()
        );
        assert!(
            decrypt_cbc_pkcs7(&test_key(), &test_iv(), &[], STANDARD_PKCS7_BLOCK_BYTES).is_none()
        );
        assert_eq!(
            encrypt_cbc_pkcs7(&test_key(), &test_iv(), plaintext, 24),
            None
        );
    }

    #[test]
    fn encoding_aes_keys_are_canonical_and_bounded() {
        const BASE64_ALPHABET: &[u8] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let key = test_encoding_key();
        assert_eq!(must_ok(validate_encoding_aes_key(&key, "test key")), key);
        assert_eq!(
            must(decode_encoding_aes_key(&key)).to_vec(),
            (0_u8..32).collect::<Vec<_>>()
        );
        let last_index = must(
            BASE64_ALPHABET
                .iter()
                .position(|byte| *byte == key.as_bytes()[42]),
        );
        let non_canonical_index = last_index - (last_index % 4) + 1;
        let mut non_canonical = key[..42].to_owned();
        non_canonical.push(char::from(BASE64_ALPHABET[non_canonical_index]));
        let invalid_alphabet = format!("-{}", &key[1..]);
        for bad in [
            format!("{key}="),
            key[..42].to_owned(),
            format!(" {key}"),
            non_canonical,
            invalid_alphabet,
        ] {
            assert!(
                validate_encoding_aes_key(&bad, "test key").is_err(),
                "key accepted: {bad:?}"
            );
        }
    }
}
