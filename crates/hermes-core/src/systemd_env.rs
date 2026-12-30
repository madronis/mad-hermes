#![forbid(unsafe_code)]

//! Decoding for systemd manager environments and application of `UnsetEnvironment=`.

use std::collections::BTreeMap;

use crate::{HermesError, HermesResult};

/// Maximum byte length accepted for either systemd environment property.
pub const MAX_SYSTEMD_ENV_BYTES: usize = 256 * 1024;

/// Maximum number of non-empty manager-environment entries or `UnsetEnvironment=` items accepted.
pub const MAX_SYSTEMD_ENV_ENTRIES: usize = 4_096;

fn validation(message: impl Into<String>) -> HermesError {
    HermesError::Validation(message.into())
}

fn invalid_posix_quoting(key: &str) -> HermesError {
    validation(format!(
        "the manager environment value of {key:?} is not systemd's $'...' quoting"
    ))
}

const fn c_escape_byte(byte: u8) -> Option<u8> {
    match byte {
        b'a' => Some(0x07),
        b'b' => Some(0x08),
        b'f' => Some(0x0c),
        b'n' => Some(b'\n'),
        b'r' => Some(b'\r'),
        b't' => Some(b'\t'),
        b'v' => Some(0x0b),
        b'\\' => Some(b'\\'),
        b'\'' => Some(b'\''),
        _ => None,
    }
}

fn three_digit_octal_byte(digits: &[u8]) -> Option<u8> {
    let [first, second, third]: [u8; 3] = digits.try_into().ok()?;
    if !(b'0'..=b'3').contains(&first)
        || !(b'0'..=b'7').contains(&second)
        || !(b'0'..=b'7').contains(&third)
    {
        return None;
    }
    Some((first - b'0') * 64 + (second - b'0') * 8 + (third - b'0'))
}

fn decode_posix_quoted(key: &str, val: &str) -> HermesResult<String> {
    let bytes = val.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len().saturating_sub(3));
    let mut index = 2;

    while index < bytes.len() {
        match bytes[index] {
            b'\'' => {
                if index + 1 != bytes.len() {
                    return Err(invalid_posix_quoting(key));
                }
                return String::from_utf8(decoded).map_err(|_| {
                    validation(format!(
                        "the manager environment value of {key:?} is not valid UTF-8"
                    ))
                });
            }
            b'\\' => {
                if let Some(escape) = bytes.get(index + 1).copied().and_then(c_escape_byte) {
                    decoded.push(escape);
                    index += 2;
                } else if let Some(octal) = bytes
                    .get(index + 1..index + 4)
                    .and_then(three_digit_octal_byte)
                {
                    decoded.push(octal);
                    index += 4;
                } else {
                    return Err(invalid_posix_quoting(key));
                }
            }
            byte => {
                decoded.push(byte);
                index += 1;
            }
        }
    }

    Err(invalid_posix_quoting(key))
}

/// Parses newline-delimited `systemctl show-environment` output.
///
/// Only LF separates entries. Values beginning with `$'` must use systemd's complete POSIX
/// `SHELL_ESCAPE_POSIX` grammar and decode to UTF-8. Backslashes and single quotes in any other
/// value are rejected. Diagnostics include the key but never the value.
pub fn parse_systemd_manager_environment(raw: &str) -> HermesResult<BTreeMap<String, String>> {
    if raw.len() > MAX_SYSTEMD_ENV_BYTES {
        return Err(validation(format!(
            "the manager environment exceeds the {MAX_SYSTEMD_ENV_BYTES} byte limit"
        )));
    }

    let mut result = BTreeMap::new();
    let mut entries = 0;
    for line in raw.split('\n') {
        if line.is_empty() {
            continue;
        }
        entries += 1;
        if entries > MAX_SYSTEMD_ENV_ENTRIES {
            return Err(validation(format!(
                "the manager environment exceeds the {MAX_SYSTEMD_ENV_ENTRIES} entry limit"
            )));
        }
        let Some((key, val)) = line.split_once('=') else {
            return Err(validation("a manager environment entry has no ="));
        };
        if key.is_empty() {
            return Err(validation("a manager environment entry has no ="));
        }

        let decoded = if val.starts_with("$'") {
            decode_posix_quoted(key, val)?
        } else if val.contains('\\') || val.contains('\'') {
            return Err(validation(format!(
                "the manager environment value of {key:?} has a backslash or quote outside $'...'"
            )));
        } else {
            val.to_owned()
        };
        result.insert(key.to_owned(), decoded);
    }
    Ok(result)
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum UnsetState {
    Unquoted,
    SingleQuoted,
    DoubleQuoted,
}

fn bare_unset_backslash() -> HermesError {
    validation("the unset environment value ends with a bare backslash")
}

fn tokenize_unset_environment(raw: &str) -> HermesResult<Vec<String>> {
    let mut items = Vec::new();
    let mut item = String::new();
    let mut item_started = false;
    let mut state = UnsetState::Unquoted;
    let mut characters = raw.chars();

    while let Some(character) = characters.next() {
        match state {
            UnsetState::SingleQuoted => {
                if character == '\'' {
                    state = UnsetState::Unquoted;
                } else {
                    item.push(character);
                }
            }
            UnsetState::DoubleQuoted => match character {
                '"' => state = UnsetState::Unquoted,
                '\\' => match characters.next() {
                    Some(escaped @ ('"' | '\\')) => item.push(escaped),
                    Some(other) => {
                        item.push('\\');
                        item.push(other);
                    }
                    None => return Err(bare_unset_backslash()),
                },
                _ => item.push(character),
            },
            UnsetState::Unquoted => match character {
                ' ' | '\t' | '\r' | '\n' => {
                    if item_started {
                        if items.len() >= MAX_SYSTEMD_ENV_ENTRIES {
                            return Err(validation(format!(
                                "the unset environment exceeds the {MAX_SYSTEMD_ENV_ENTRIES} entry limit"
                            )));
                        }
                        items.push(std::mem::take(&mut item));
                        item_started = false;
                    }
                }
                '\'' => {
                    state = UnsetState::SingleQuoted;
                    item_started = true;
                }
                '"' => {
                    state = UnsetState::DoubleQuoted;
                    item_started = true;
                }
                '\\' => {
                    let Some(escaped) = characters.next() else {
                        return Err(bare_unset_backslash());
                    };
                    item.push(escaped);
                    item_started = true;
                }
                _ => {
                    item.push(character);
                    item_started = true;
                }
            },
        }
    }

    if state != UnsetState::Unquoted {
        return Err(validation(
            "the unset environment value has an unterminated quote",
        ));
    }
    if item_started {
        if items.len() >= MAX_SYSTEMD_ENV_ENTRIES {
            return Err(validation(format!(
                "the unset environment exceeds the {MAX_SYSTEMD_ENV_ENTRIES} entry limit"
            )));
        }
        items.push(item);
    }
    Ok(items)
}

/// Applies a systemd `UnsetEnvironment=` value to an environment map.
///
/// Items use POSIX quoting and backslash tokenization. A bare `NAME` removes that variable;
/// `NAME=VALUE` removes it only when its current value equals `VALUE`.
pub fn apply_systemd_unset_environment(
    env: &mut BTreeMap<String, String>,
    raw: &str,
) -> HermesResult<()> {
    if raw.len() > MAX_SYSTEMD_ENV_BYTES {
        return Err(validation(format!(
            "the unset environment exceeds the {MAX_SYSTEMD_ENV_BYTES} byte limit"
        )));
    }

    for item in tokenize_unset_environment(raw)? {
        if let Some((key, expected_val)) = item.split_once('=') {
            if env.get(key).is_some_and(|current| current == expected_val) {
                env.remove(key);
            }
        } else {
            env.remove(&item);
        }
    }
    Ok(())
}

/// Whether `value` can stand on one line of a systemd unit file.
///
/// A tab is allowed; every other control character and the Unicode line and
/// paragraph separators are not. Rust strings cannot contain surrogate code
/// points, so those cannot reach this check.
#[must_use]
fn fits_systemd_line(value: &str) -> bool {
    value.chars().all(|character| {
        character == '\t'
            || (!character.is_control()
                && !matches!(character, '\u{2028}' | '\u{2029}' | '\u{0085}'))
    })
}

fn systemd_line_value(value: &str) -> HermesResult<String> {
    if !fits_systemd_line(value) {
        return Err(validation(format!(
            "a systemd unit cannot hold this value because it contains a line break or control character: {value:?}"
        )));
    }
    Ok(value.replace('%', "%%"))
}

/// A literal value for a setting that takes the rest of its line, such as
/// `WorkingDirectory=`. Percent signs are doubled so systemd does not expand
/// them as specifiers.
///
/// # Errors
///
/// Returns [`HermesError::Validation`] when the value contains a line break or
/// another control character that no unit line can carry.
fn systemd_literal(value: &str) -> HermesResult<String> {
    systemd_line_value(value)
}

/// A `WorkingDirectory=` value. A trailing backslash would continue the line
/// into the next setting, so one slash is appended: it names the same
/// directory.
///
/// # Errors
///
/// Returns [`HermesError::Validation`] for a value no unit line can carry.
fn systemd_directory(path: &str) -> HermesResult<String> {
    let mut rendered = systemd_literal(path)?;
    if path.ends_with('\\') {
        rendered.push('/');
    }
    Ok(rendered)
}

/// One double-quoted systemd word. Percent signs and backslashes are escaped
/// so specifier expansion and unquoting restore the exact input.
///
/// # Errors
///
/// Returns [`HermesError::Validation`] for a value no unit line can carry.
fn systemd_quoted(value: &str) -> HermesResult<String> {
    let literal = systemd_line_value(value)?;
    Ok(format!(
        "\"{}\"",
        literal.replace('\\', "\\\\").replace('"', "\\\"")
    ))
}

/// One complete `Environment="NAME=value"` line, including the trailing
/// newline written by a unit generator.
///
/// # Errors
///
/// Returns [`HermesError::Validation`] when the assignment contains a line
/// break or another control character.
fn systemd_env_line(name: &str, value: &str) -> HermesResult<String> {
    let value = if name.eq_ignore_ascii_case("PATH") || name.eq_ignore_ascii_case("LD_LIBRARY_PATH")
    {
        let entries = value.split(':').map(str::to_owned).collect::<Vec<String>>();
        systemd_path_value(&entries)
    } else {
        value.to_owned()
    };
    Ok(format!(
        "Environment={}\n",
        systemd_quoted(&format!("{name}={value}"))?
    ))
}

/// Quote every command word for an `ExecStart=` line.
///
/// Each word is double-quoted with percent signs doubled, then `$` is doubled
/// because systemd expands dollars in command lines too.
///
/// # Errors
///
/// Returns [`HermesError::Validation`] when a word cannot stand on a line.
fn systemd_command(argv: &[String]) -> HermesResult<String> {
    let mut words = Vec::with_capacity(argv.len());
    for part in argv {
        words.push(systemd_quoted(part)?.replace('$', "$$"));
    }
    Ok(words.join(" "))
}

/// A `PATH`-shaped value whose entries must share one unit line. Entries that
/// contain a line break or another control character are dropped; the valid
/// entries keep their order.
#[must_use]
fn systemd_path_value(entries: &[String]) -> String {
    entries
        .iter()
        .filter(|entry| fits_systemd_line(entry))
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(":")
}

/// Split one systemd setting value into words the way its unit reader does.
///
/// Single quotes are literal, double quotes and bare words accept backslash
/// escapes, and an escaped quote never closes a word. Returns `None` for an
/// unterminated quote or a trailing escape.
fn split_unit_words(setting: &str) -> Option<Vec<String>> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut started = false;
    let mut quote = None;
    let mut characters = setting.chars().peekable();
    while let Some(character) = characters.next() {
        match quote {
            Some('\'') if character == '\'' => quote = None,
            Some('"') if character == '"' => quote = None,
            Some('"') if character == '\\' => {
                if let Some(&'"' | &'\\') = characters.peek() {
                    let escaped = characters.next()?;
                    word.push(escaped);
                    started = true;
                } else {
                    // Inside double quotes only a quote and a backslash are
                    // escapable; every other backslash stays literal.
                    word.push(character);
                    started = true;
                }
            }
            None if character.is_ascii_whitespace() => {
                if started {
                    words.push(std::mem::take(&mut word));
                    started = false;
                }
            }
            None if character == '\'' || character == '"' => {
                quote = Some(character);
                started = true;
            }
            None if character == '\\' => {
                let next = characters.next()?;
                word.push(next);
                started = true;
            }
            Some(_) | None => {
                word.push(character);
                started = true;
            }
        }
    }
    if quote.is_some() {
        return None;
    }
    if started {
        words.push(word);
    }
    Some(words)
}

/// Logical unit lines, with comments removed and even/odd trailing
/// backslashes joined exactly as systemd reads them. The boolean reports a
/// continued logical line.
fn unit_lines(text: &str) -> Vec<(String, bool)> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut lines = Vec::new();
    let mut pending: Option<String> = None;
    let mut continued = false;
    for raw in text.split('\n') {
        let raw = raw.strip_suffix('\r').unwrap_or(raw);
        let trimmed = raw.trim();
        if trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }
        let trailing = raw
            .chars()
            .rev()
            .take_while(|character| *character == '\\')
            .count();
        let odd = !trailing.is_multiple_of(2);
        if odd {
            let fragment = trimmed.strip_suffix('\\').unwrap_or(trimmed);
            match pending.as_mut() {
                Some(existing) => {
                    existing.push(' ');
                    existing.push_str(fragment);
                }
                None => pending = Some(fragment.to_owned()),
            }
            continued = true;
        } else {
            let line = match pending.take() {
                Some(mut existing) => {
                    existing.push(' ');
                    existing.push_str(trimmed);
                    existing
                }
                None => trimmed.to_owned(),
            };
            lines.push((line, continued));
            continued = false;
        }
    }
    if let Some(existing) = pending {
        lines.push((existing, continued));
    }
    lines
}

/// Every value a unit file's text holds, as systemd reads it.
///
/// Quoting is undone (`%%`, and `$$` in command lines), and for a
/// `NAME=value` word the entries of a colon list and the value are included.
/// `WorkingDirectory=` takes the rest of its line without unquoting it, as
/// systemd does.
#[must_use]
fn systemd_unit_values(text: &str) -> Vec<String> {
    let mut values = Vec::new();
    for (line, _) in unit_lines(text) {
        let Some((raw_key, raw_setting)) = line.split_once('=') else {
            continue;
        };
        let key = raw_key.trim();
        let setting = raw_setting.trim();
        if key.is_empty() || setting.is_empty() {
            continue;
        }
        let words = if key == "WorkingDirectory" {
            vec![setting.to_owned()]
        } else {
            split_unit_words(setting).unwrap_or_else(|| vec![setting.trim_matches('"').to_owned()])
        };
        for word in words {
            let mut word = word.replace("%%", "%");
            if key.starts_with("Exec") {
                word = word.replace("$$", "$");
            }
            let value = word
                .split_once('=')
                .map_or(word.as_str(), |(_name, value)| value);
            if value.contains(':') {
                values.extend(
                    value
                        .split(':')
                        .filter(|part| !part.is_empty())
                        .map(str::to_owned),
                );
            }
            if !value.is_empty() {
                values.push(value.to_owned());
            }
            if !word.is_empty() {
                values.push(word);
            }
        }
    }
    values
}

/// Whether a systemd unit text names `source_root` in any setting.
///
/// Values are decoded before comparison. A leading `%h/` is resolved against
/// `hermes_home`, which covers units written with systemd's home specifier.
#[must_use]
pub fn systemd_unit_references_source(
    text: &str,
    source_root: &std::path::Path,
    hermes_home: &std::path::Path,
) -> bool {
    let source = strip_trailing_separator(source_root);
    systemd_unit_values(text).into_iter().any(|value| {
        let expanded = value.strip_prefix("%h/").map_or_else(
            || std::path::PathBuf::from(value.as_str()),
            |rest| hermes_home.join(rest),
        );
        let candidate = strip_trailing_separator(&expanded);
        candidate == source || candidate.starts_with(&source)
    })
}

fn strip_trailing_separator(path: &std::path::Path) -> std::path::PathBuf {
    let mut text = path.to_string_lossy().into_owned();
    while text.len() > 1 && text.ends_with('/') {
        text.pop();
    }
    std::path::PathBuf::from(text)
}

/// Validate that a unit text can be read and quoted again without changing
/// any value. This catches a setting that no systemd line could hold before a
/// reader trusts the rest of the unit.
///
/// # Errors
///
/// Returns [`HermesError::Validation`] for an unrepresentable value.
pub fn validate_systemd_unit_text(text: &str) -> HermesResult<()> {
    for (line, _) in unit_lines(text) {
        let Some((raw_key, raw_setting)) = line.split_once('=') else {
            continue;
        };
        let key = raw_key.trim();
        let setting = raw_setting.trim();
        if key.is_empty() {
            continue;
        }
        if key == "WorkingDirectory" {
            let _ = systemd_directory(setting)?;
            continue;
        }
        let Some(words) = split_unit_words(setting) else {
            return Err(validation(format!(
                "a systemd unit setting on {key:?} has an unterminated quote or a trailing escape"
            )));
        };
        for word in words {
            if key.starts_with("Exec") {
                let _ = systemd_command(std::slice::from_ref(&word))?;
            } else if key == "Environment" {
                let Some((name, value)) = word.split_once('=') else {
                    return Err(validation(format!(
                        "an Environment assignment in a systemd unit must contain '=': {word:?}"
                    )));
                };
                let _ = systemd_env_line(name, value)?;
            } else {
                let _ = systemd_quoted(&word)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod unit_quoting_tests {
    use super::{
        fits_systemd_line, systemd_command, systemd_directory, systemd_env_line,
        systemd_path_value, systemd_quoted, systemd_unit_references_source, systemd_unit_values,
        validate_systemd_unit_text,
    };
    use std::path::Path;

    #[test]
    fn literal_values_escape_percent_quotes_and_backslashes() {
        let quoted = systemd_quoted("50% \\ \"quoted\"").unwrap_or_default();
        assert_eq!(quoted, "\"50%% \\\\ \\\"quoted\\\"\"");
        assert_eq!(
            systemd_env_line("HERMES_HOME", "/srv/100%").unwrap_or_default(),
            "Environment=\"HERMES_HOME=/srv/100%%\"\n"
        );
        assert_eq!(
            systemd_command(&["/usr/bin/hermes".to_owned(), "$HOME".to_owned()])
                .unwrap_or_default(),
            "\"/usr/bin/hermes\" \"$$HOME\""
        );
    }

    #[test]
    fn control_characters_are_refused_but_path_entries_are_filtered() {
        assert!(systemd_quoted("line\nbreak").is_err());
        assert!(systemd_directory("/srv/checkout\u{0007}").is_err());
        assert!(systemd_command(&["/usr/bin/hermes".to_owned(), "bad\tword".to_owned()]).is_ok());
        assert!(
            systemd_command(&["/usr/bin/hermes".to_owned(), "bad\u{0007}word".to_owned()]).is_err()
        );
        assert_eq!(
            systemd_env_line("PATH", "/usr/bin:/bad\nentry:/opt/bin").unwrap_or_default(),
            "Environment=\"PATH=/usr/bin:/opt/bin\"\n"
        );
    }

    #[test]
    fn directory_backslash_gets_a_trailing_slash() {
        assert_eq!(
            systemd_directory("/srv/checkout\\").unwrap_or_default(),
            "/srv/checkout\\/"
        );
        assert_eq!(
            systemd_directory("/srv/100%").unwrap_or_default(),
            "/srv/100%%"
        );
    }

    #[test]
    fn line_gate_drops_only_invalid_path_entries() {
        assert!(fits_systemd_line("plain\ttext"));
        assert!(!fits_systemd_line("line\nbreak"));
        assert!(!fits_systemd_line("paragraph\u{2029}break"));
        assert_eq!(
            systemd_path_value(&[
                "/usr/bin".to_owned(),
                "/bad\nentry".to_owned(),
                "/opt/bin".to_owned(),
            ]),
            "/usr/bin:/opt/bin"
        );
    }

    #[test]
    fn decodes_current_and_legacy_unit_values() {
        let text = "[Service]\n\
                    Environment=\"HERMES_HOME=/srv/50%%home\" 'A=x:y'\n\
                    ExecStart=\"/usr/bin/hermes\" \"gateway\" \"run\"\n\
                    WorkingDirectory=/srv/checkout\\\\\n";
        let values = systemd_unit_values(text);
        assert!(values.iter().any(|value| value == "/srv/50%home"));
        assert!(values.iter().any(|value| value == "x"));
        assert!(values.iter().any(|value| value == "gateway"));
        assert!(systemd_unit_references_source(
            &text.replace("/srv/50%%home", "/srv/checkout"),
            Path::new("/srv/checkout"),
            Path::new("/home/me")
        ));
    }

    #[test]
    fn double_quotes_only_escape_quote_and_backslash() {
        let values = systemd_unit_values("Environment=\"A=a\\qb\"\n");
        assert!(values.iter().any(|value| value == "A=a\\qb"), "{values:?}");
        let values = systemd_unit_values("ExecStart=\"/srv/chec\\kout\"\n");
        assert!(
            values.iter().any(|value| value == "/srv/chec\\kout"),
            "{values:?}"
        );
    }

    #[test]
    fn environment_validation_filters_path_entries_and_refuses_other_control_characters() {
        let path_unit = "[Service]\nEnvironment=\"PATH=/usr/bin:/bad\x07dir:/bin\"\n";
        assert!(validate_systemd_unit_text(path_unit).is_ok());
        assert_eq!(
            systemd_env_line("PATH", "/usr/bin:/bad\x07dir:/bin").unwrap_or_default(),
            "Environment=\"PATH=/usr/bin:/bin\"\n"
        );

        let home_unit = "[Service]\nEnvironment=\"HOME=/bad\x07\"\n";
        assert!(validate_systemd_unit_text(home_unit).is_err());
    }

    #[test]
    fn unterminated_quotes_are_rejected() {
        assert!(validate_systemd_unit_text("[Service]\nEnvironment=\"A=x\n").is_err());
    }
}
