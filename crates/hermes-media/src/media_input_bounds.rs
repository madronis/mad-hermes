//! Input naming and decompression bounds for command STT and Office packages.
//!
//! A command provider receives only Hermes-generated input names. Office ZIP
//! handling validates declared metadata before extraction and independently
//! bounds the bytes read while inflating each part, so a false declared size
//! cannot turn into an unbounded allocation.

use std::fmt;
use std::io::Read as _;
use std::path::Path;

/// Maximum length of the per-call token used in an STT input filename.
pub const MAX_STT_INPUT_TOKEN_CHARS: usize = 64;

/// Default maximum inflated bytes in any one Office package part.
pub const DEFAULT_OFFICE_PART_INFLATED_BYTES: u64 = 256 * 1024 * 1024;

/// Default maximum inflated bytes across an entire Office package.
pub const DEFAULT_OFFICE_AGGREGATE_INFLATED_BYTES: u64 = 512 * 1024 * 1024;

/// Default maximum number of entries in an Office package.
pub const DEFAULT_OFFICE_ENTRY_COUNT: usize = 4_096;

/// Default maximum ratio of inflated to compressed bytes in one entry.
pub const DEFAULT_OFFICE_COMPRESSION_RATIO: u64 = 1_000;

/// Maximum bytes retained from command clipboard-independent media reads.
const READ_CHUNK_BYTES: usize = 16 * 1024;

/// Audio extensions that may survive into a generated STT input filename.
const STT_AUDIO_EXTENSIONS: [&str; 13] = [
    "aac", "caf", "flac", "m4a", "mp3", "mp4", "mpeg", "mpga", "oga", "ogg", "opus", "wav", "webm",
];

/// Construct the safe basename handed to a command STT provider.
///
/// The received path contributes only a case-insensitive allowlisted audio
/// extension. `token` must contain one through 64 lowercase ASCII
/// alphanumerics or underscores, such as the random component of a per-call
/// temporary directory. The result always starts with `input-`, contains no
/// path separator, and carries no user-chosen basename or command-line flag.
#[must_use]
pub fn hermes_stt_input_filename(source_name: &str, token: &str) -> Option<String> {
    if token.is_empty()
        || token.len() > MAX_STT_INPUT_TOKEN_CHARS
        || !token
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
    {
        return None;
    }
    let extension = Path::new(source_name)
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
        .filter(|extension| STT_AUDIO_EXTENSIONS.contains(&extension.as_str()));
    let extension = extension.map_or_else(String::new, |extension| format!(".{extension}"));
    Some(format!("input-{token}{extension}"))
}

/// Compression methods accepted in Office packages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OfficeCompressionMethod {
    /// ZIP method 0, stored without compression.
    Stored,
    /// ZIP method 8, DEFLATE.
    Deflated,
    /// Any other ZIP method, which bounded Office extraction must refuse.
    Unsupported(u16),
}

/// Declared metadata for one Office ZIP entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OfficeZipEntry<'a> {
    /// Package-relative entry name used in diagnostics.
    pub name: &'a str,
    /// Declared compressed bytes in the ZIP directory entry.
    pub compressed_bytes: u64,
    /// Declared inflated bytes in the ZIP directory entry.
    pub inflated_bytes: u64,
    /// Compression method used by the entry.
    pub method: OfficeCompressionMethod,
}

impl<'a> OfficeZipEntry<'a> {
    /// Construct entry metadata for validation.
    #[must_use]
    pub const fn new(
        name: &'a str,
        compressed_bytes: u64,
        inflated_bytes: u64,
        method: OfficeCompressionMethod,
    ) -> Self {
        Self {
            name,
            compressed_bytes,
            inflated_bytes,
            method,
        }
    }
}

/// Complete extraction limits for an Office ZIP package.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OfficeZipLimits {
    /// Maximum inflated bytes allowed in one part.
    pub per_part_inflated_bytes: u64,
    /// Maximum sum of inflated bytes across every entry.
    pub aggregate_inflated_bytes: u64,
    /// Maximum number of entries accepted from the directory.
    pub max_entries: usize,
    /// Maximum accepted inflated-to-compressed ratio for one entry.
    pub max_compression_ratio: u64,
}

impl Default for OfficeZipLimits {
    fn default() -> Self {
        Self {
            per_part_inflated_bytes: DEFAULT_OFFICE_PART_INFLATED_BYTES,
            aggregate_inflated_bytes: DEFAULT_OFFICE_AGGREGATE_INFLATED_BYTES,
            max_entries: DEFAULT_OFFICE_ENTRY_COUNT,
            max_compression_ratio: DEFAULT_OFFICE_COMPRESSION_RATIO,
        }
    }
}

/// Totals established by successful ZIP metadata validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OfficeZipValidation {
    /// Number of validated entries.
    pub entries: usize,
    /// Sum of all declared inflated sizes.
    pub total_inflated_bytes: u64,
}

/// Why an Office ZIP directory fails closed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OfficeZipRefusal {
    /// The package contains too many directory entries.
    TooManyEntries {
        /// Number of entries observed before refusal.
        count: usize,
        /// Configured entry cap.
        limit: usize,
    },
    /// An entry uses a compression method without a bounded reader.
    UnsupportedCompression {
        /// Name of the refused entry.
        entry: String,
        /// Numeric ZIP compression method.
        method: u16,
    },
    /// One entry declares more inflated bytes than the per-part cap.
    PartTooLarge {
        /// Name of the oversized entry.
        entry: String,
        /// Declared inflated size.
        inflated_bytes: u64,
        /// Configured per-part cap.
        limit: u64,
    },
    /// Entries declare more aggregate inflated bytes than the package cap.
    AggregateTooLarge {
        /// Running inflated total that crossed the cap.
        inflated_bytes: u64,
        /// Configured aggregate cap.
        limit: u64,
    },
    /// One entry exceeds the accepted compression ratio.
    CompressionRatio {
        /// Name of the refused entry.
        entry: String,
        /// Declared compressed size.
        compressed_bytes: u64,
        /// Declared inflated size.
        inflated_bytes: u64,
        /// Configured maximum ratio.
        limit: u64,
    },
}

impl fmt::Display for OfficeZipRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyEntries { count, limit } => {
                write!(
                    formatter,
                    "Office ZIP has {count} entries; limit is {limit}"
                )
            }
            Self::UnsupportedCompression { entry, method } => write!(
                formatter,
                "Office ZIP entry {entry} uses unsupported compression method {method}"
            ),
            Self::PartTooLarge {
                entry,
                inflated_bytes,
                limit,
            } => write!(
                formatter,
                "Office ZIP entry {entry} declares {inflated_bytes} inflated bytes; per-part limit is {limit}"
            ),
            Self::AggregateTooLarge {
                inflated_bytes,
                limit,
            } => write!(
                formatter,
                "Office ZIP declares {inflated_bytes} aggregate inflated bytes; limit is {limit}"
            ),
            Self::CompressionRatio {
                entry,
                compressed_bytes,
                inflated_bytes,
                limit,
            } => write!(
                formatter,
                "Office ZIP entry {entry} expands {compressed_bytes} bytes to {inflated_bytes}; ratio limit is {limit}"
            ),
        }
    }
}

impl std::error::Error for OfficeZipRefusal {}

/// Validate Office ZIP metadata against every decompression bound.
///
/// Validation never trusts these declarations during actual inflation; pair it
/// with [`read_office_part_bounded`] so understated sizes cannot evade the cap.
pub fn validate_office_zip_entries(
    entries: &[OfficeZipEntry<'_>],
    limits: OfficeZipLimits,
) -> Result<OfficeZipValidation, OfficeZipRefusal> {
    if entries.len() > limits.max_entries {
        return Err(OfficeZipRefusal::TooManyEntries {
            count: entries.len(),
            limit: limits.max_entries,
        });
    }
    let mut total_inflated_bytes = 0_u64;
    for entry in entries {
        if let OfficeCompressionMethod::Unsupported(method) = entry.method {
            return Err(OfficeZipRefusal::UnsupportedCompression {
                entry: entry.name.to_owned(),
                method,
            });
        }
        if entry.inflated_bytes > limits.per_part_inflated_bytes {
            return Err(OfficeZipRefusal::PartTooLarge {
                entry: entry.name.to_owned(),
                inflated_bytes: entry.inflated_bytes,
                limit: limits.per_part_inflated_bytes,
            });
        }
        let Some(next_total) = total_inflated_bytes.checked_add(entry.inflated_bytes) else {
            return Err(OfficeZipRefusal::AggregateTooLarge {
                inflated_bytes: u64::MAX,
                limit: limits.aggregate_inflated_bytes,
            });
        };
        if next_total > limits.aggregate_inflated_bytes {
            return Err(OfficeZipRefusal::AggregateTooLarge {
                inflated_bytes: next_total,
                limit: limits.aggregate_inflated_bytes,
            });
        }
        total_inflated_bytes = next_total;
        let compressed_allowance = entry
            .compressed_bytes
            .saturating_mul(limits.max_compression_ratio);
        if entry.inflated_bytes > compressed_allowance {
            return Err(OfficeZipRefusal::CompressionRatio {
                entry: entry.name.to_owned(),
                compressed_bytes: entry.compressed_bytes,
                inflated_bytes: entry.inflated_bytes,
                limit: limits.max_compression_ratio,
            });
        }
    }
    Ok(OfficeZipValidation {
        entries: entries.len(),
        total_inflated_bytes,
    })
}

/// Why bounded inflation of one Office part stops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OfficePartReadError {
    /// The underlying compressed stream could not be read.
    ReadFailed,
    /// More than the configured number of inflated bytes was produced.
    InflatedLimitExceeded,
    /// More inflated bytes were produced than the ZIP entry declared.
    DeclaredInflatedLimitExceeded,
    /// Actual inflated bytes exceeded the entry's compression-ratio allowance.
    CompressionRatioExceeded,
    /// Actual inflated bytes exceeded the package-wide aggregate cap.
    AggregateInflatedLimitExceeded,
}

impl fmt::Display for OfficePartReadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReadFailed => formatter.write_str("failed to read an Office ZIP part"),
            Self::InflatedLimitExceeded => {
                formatter.write_str("Office ZIP part exceeded its inflated byte limit")
            }
            Self::DeclaredInflatedLimitExceeded => {
                formatter.write_str("Office ZIP part exceeded its declared inflated size")
            }
            Self::CompressionRatioExceeded => {
                formatter.write_str("Office ZIP part exceeded its compression-ratio limit")
            }
            Self::AggregateInflatedLimitExceeded => {
                formatter.write_str("Office ZIP package exceeded its aggregate inflated byte limit")
            }
        }
    }
}

impl std::error::Error for OfficePartReadError {}

/// Read one inflating Office part while enforcing actual byte and ratio bounds.
///
/// Only a fixed-size scratch buffer is used beyond the returned vector. Every
/// chunk must fit the per-part cap, the declared size, the compression ratio,
/// and the package aggregate. The aggregate advances only for accepted chunks.
pub fn read_office_part_bounded<R>(
    mut reader: R,
    entry: &OfficeZipEntry<'_>,
    limits: OfficeZipLimits,
    aggregate_inflated: &mut u64,
) -> Result<Vec<u8>, OfficePartReadError>
where
    R: std::io::Read,
{
    let initial_limit = limits
        .per_part_inflated_bytes
        .min(entry.inflated_bytes)
        .min(4_096);
    let initial_capacity = usize::try_from(initial_limit).unwrap_or(4_096);
    let compressed_allowance = entry
        .compressed_bytes
        .checked_mul(limits.max_compression_ratio)
        .unwrap_or(u64::MAX);
    let mut output = Vec::with_capacity(initial_capacity);
    let mut buffer = [0_u8; READ_CHUNK_BYTES];
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|_| OfficePartReadError::ReadFailed)?;
        if read == 0 {
            return Ok(output);
        }
        let current = u64::try_from(output.len()).unwrap_or(u64::MAX);
        let incoming = u64::try_from(read).unwrap_or(u64::MAX);
        let next = current
            .checked_add(incoming)
            .ok_or(OfficePartReadError::InflatedLimitExceeded)?;
        if next > limits.per_part_inflated_bytes {
            return Err(OfficePartReadError::InflatedLimitExceeded);
        }
        if next > entry.inflated_bytes {
            return Err(OfficePartReadError::DeclaredInflatedLimitExceeded);
        }
        if next > compressed_allowance {
            return Err(OfficePartReadError::CompressionRatioExceeded);
        }
        let next_aggregate = aggregate_inflated
            .checked_add(incoming)
            .ok_or(OfficePartReadError::AggregateInflatedLimitExceeded)?;
        if next_aggregate > limits.aggregate_inflated_bytes {
            return Err(OfficePartReadError::AggregateInflatedLimitExceeded);
        }
        output.extend_from_slice(&buffer[..read]);
        *aggregate_inflated = next_aggregate;
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn stt_names_keep_only_safe_tokens_and_validated_audio_extensions() {
        for source in [
            "voice memo.WAV",
            "../../outside/Team call (final).Mp3",
            "-leading-flag.ogg",
            "C:\\recordings\\memo.m4a",
        ] {
            let generated = hermes_stt_input_filename(source, "tmp_a1b2").unwrap();
            assert!(generated.starts_with("input-tmp_a1b2."), "{generated}");
            assert!(!generated.contains('/'), "{generated}");
            assert!(!generated.contains('\\'), "{generated}");
            assert!(!generated.starts_with('-'), "{generated}");
            assert!(!generated.contains("Team call"), "{generated}");
        }
        for (source, expected) in [
            ("voice.WAV", "input-tmp_a1b2.wav"),
            ("voice.AAC", "input-tmp_a1b2.aac"),
            ("voice.CAF", "input-tmp_a1b2.caf"),
        ] {
            assert_eq!(
                hermes_stt_input_filename(source, "tmp_a1b2").as_deref(),
                Some(expected)
            );
        }
        assert_eq!(
            hermes_stt_input_filename("clip.wav copy 2", "tmp_a1b2").as_deref(),
            Some("input-tmp_a1b2")
        );
        assert_eq!(
            hermes_stt_input_filename("--config.exe", "tmp_a1b2").as_deref(),
            Some("input-tmp_a1b2")
        );
        for token in ["", "UPPER", "has-dash", "../escape", "-flag", "a/b", "a\\b"] {
            assert_eq!(
                hermes_stt_input_filename("voice.wav", token),
                None,
                "{token}"
            );
        }
        assert_eq!(
            hermes_stt_input_filename("voice.wav", &"a".repeat(MAX_STT_INPUT_TOKEN_CHARS + 1)),
            None
        );
    }

    fn limits() -> OfficeZipLimits {
        OfficeZipLimits {
            per_part_inflated_bytes: 1_024,
            aggregate_inflated_bytes: 1_500,
            max_entries: 3,
            max_compression_ratio: 100,
        }
    }

    #[test]
    fn office_metadata_accepts_bounded_parts_and_rejects_each_bomb_shape() {
        let valid = [
            OfficeZipEntry::new(
                "word/document.xml",
                8,
                700,
                OfficeCompressionMethod::Deflated,
            ),
            OfficeZipEntry::new(
                "docProps/core.xml",
                100,
                700,
                OfficeCompressionMethod::Stored,
            ),
        ];
        assert_eq!(
            validate_office_zip_entries(&valid, limits()),
            Ok(OfficeZipValidation {
                entries: 2,
                total_inflated_bytes: 1_400,
            })
        );

        let oversized = OfficeZipEntry::new(
            "xl/worksheets/sheet1.xml",
            1,
            1_025,
            OfficeCompressionMethod::Deflated,
        );
        assert!(matches!(
            validate_office_zip_entries(&[oversized], limits()),
            Err(OfficeZipRefusal::PartTooLarge { entry, .. }) if entry == "xl/worksheets/sheet1.xml"
        ));

        let aggregate = [
            OfficeZipEntry::new("one.xml", 10, 1_000, OfficeCompressionMethod::Deflated),
            OfficeZipEntry::new("two.xml", 10, 501, OfficeCompressionMethod::Deflated),
        ];
        assert!(matches!(
            validate_office_zip_entries(&aggregate, limits()),
            Err(OfficeZipRefusal::AggregateTooLarge { .. })
        ));

        let count = vec![
            OfficeZipEntry::new("empty.xml", 0, 0, OfficeCompressionMethod::Stored);
            limits().max_entries + 1
        ];
        assert!(matches!(
            validate_office_zip_entries(&count, limits()),
            Err(OfficeZipRefusal::TooManyEntries { .. })
        ));

        let ratio = OfficeZipEntry::new(
            "xl/sharedStrings.xml",
            1,
            101,
            OfficeCompressionMethod::Deflated,
        );
        assert!(matches!(
            validate_office_zip_entries(&[ratio], limits()),
            Err(OfficeZipRefusal::CompressionRatio { entry, .. }) if entry == "xl/sharedStrings.xml"
        ));
        let zero_compression =
            OfficeZipEntry::new("understated.xml", 0, 1, OfficeCompressionMethod::Deflated);
        assert!(matches!(
            validate_office_zip_entries(&[zero_compression], limits()),
            Err(OfficeZipRefusal::CompressionRatio { .. })
        ));

        let unsupported = OfficeZipEntry::new(
            "word/document.xml",
            1,
            1,
            OfficeCompressionMethod::Unsupported(12),
        );
        assert!(matches!(
            validate_office_zip_entries(&[unsupported], limits()),
            Err(OfficeZipRefusal::UnsupportedCompression { method: 12, .. })
        ));
    }

    #[test]
    fn metadata_aggregate_addition_rejects_overflow() {
        let limits = OfficeZipLimits {
            per_part_inflated_bytes: u64::MAX,
            aggregate_inflated_bytes: u64::MAX,
            max_entries: 2,
            max_compression_ratio: 1,
        };
        let entries = [
            OfficeZipEntry::new(
                "one.xml",
                u64::MAX,
                u64::MAX,
                OfficeCompressionMethod::Stored,
            ),
            OfficeZipEntry::new(
                "two.xml",
                u64::MAX,
                u64::MAX,
                OfficeCompressionMethod::Stored,
            ),
        ];
        assert_eq!(
            validate_office_zip_entries(&entries, limits),
            Err(OfficeZipRefusal::AggregateTooLarge {
                inflated_bytes: u64::MAX,
                limit: u64::MAX,
            })
        );
    }

    #[test]
    fn streaming_part_cap_catches_oversized_and_nonempty_zero_limit_streams() {
        let entry = OfficeZipEntry::new("part.xml", 1_024, 1_024, OfficeCompressionMethod::Stored);
        let mut aggregate = 0;
        let accepted = read_office_part_bounded(
            Cursor::new(vec![b'x'; 1_024]),
            &entry,
            limits(),
            &mut aggregate,
        )
        .unwrap();
        assert_eq!(accepted.len(), 1_024);
        assert_eq!(aggregate, 1_024);

        let oversized =
            OfficeZipEntry::new("large.xml", 1_025, 1_024, OfficeCompressionMethod::Deflated);
        let mut aggregate = 0;
        assert_eq!(
            read_office_part_bounded(
                Cursor::new(vec![b'x'; 1_025]),
                &oversized,
                limits(),
                &mut aggregate,
            ),
            Err(OfficePartReadError::InflatedLimitExceeded)
        );

        let zero_limits = OfficeZipLimits {
            per_part_inflated_bytes: 0,
            aggregate_inflated_bytes: 0,
            ..limits()
        };
        let nonempty = OfficeZipEntry::new("nonempty.xml", 1, 1, OfficeCompressionMethod::Stored);
        let mut aggregate = 0;
        assert_eq!(
            read_office_part_bounded(
                Cursor::new(vec![b'x']),
                &nonempty,
                zero_limits,
                &mut aggregate,
            ),
            Err(OfficePartReadError::InflatedLimitExceeded)
        );
        let empty = OfficeZipEntry::new("empty.xml", 0, 0, OfficeCompressionMethod::Stored);
        assert_eq!(
            read_office_part_bounded(
                Cursor::new(Vec::<u8>::new()),
                &empty,
                zero_limits,
                &mut aggregate,
            )
            .unwrap(),
            Vec::<u8>::new()
        );
    }

    #[test]
    fn streaming_rejects_understated_declaration_and_actual_compression_ratio() {
        let understated =
            OfficeZipEntry::new("understated.xml", 1, 0, OfficeCompressionMethod::Deflated);
        let mut aggregate = 0;
        assert_eq!(
            read_office_part_bounded(
                Cursor::new(vec![b'x'; 101]),
                &understated,
                limits(),
                &mut aggregate,
            ),
            Err(OfficePartReadError::DeclaredInflatedLimitExceeded)
        );
        assert_eq!(aggregate, 0);

        let ratio = OfficeZipEntry::new("ratio.xml", 1, 1_024, OfficeCompressionMethod::Deflated);
        assert_eq!(
            read_office_part_bounded(
                Cursor::new(vec![b'x'; 101]),
                &ratio,
                limits(),
                &mut aggregate,
            ),
            Err(OfficePartReadError::CompressionRatioExceeded)
        );
        assert_eq!(aggregate, 0);
    }

    #[test]
    fn streaming_rejects_actual_aggregate_overflow_without_advancing_it() {
        let entry = OfficeZipEntry::new("part.xml", 1, 100, OfficeCompressionMethod::Deflated);
        let mut aggregate = 1_451;
        assert_eq!(
            read_office_part_bounded(
                Cursor::new(vec![b'x'; 100]),
                &entry,
                limits(),
                &mut aggregate,
            ),
            Err(OfficePartReadError::AggregateInflatedLimitExceeded)
        );
        assert_eq!(aggregate, 1_451);
    }
}
