//! Fail-closed terminal, argument, memory-approval, and todo-state primitives.
//!
//! The terminal guard excuses background jobs only when every shell that owns a
//! job ends in an unconditional bare `wait` and the caller's own Bash syntax
//! probe accepts the unchanged command. The probe is injected so the caller can
//! use exactly the terminal backend's Bash binary and sanitized environment.
//! No process is spawned and no process-global environment is read here.

#![forbid(unsafe_code)]

use serde_json::{Number, Value};

/// Outcome of checking a foreground command for shell background jobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminalJobGuard {
    /// No shell background operator was found.
    NoBackgroundJobs,
    /// Every job is awaited by a bare `wait` in its owning shell.
    AwaitedByOwningShell,
    /// At least one job might outlive the foreground command, or safety could
    /// not be proven. The command must remain refused.
    Refused,
}

/// Decide whether a foreground command may use shell `&` operators.
///
/// `bash_parses` is called only after the conservative structural proof
/// succeeds. It must run `bash -n` with the terminal backend's selected Bash
/// binary and subprocess environment, without executing the command. An error,
/// unavailable Bash, unsupported host, or timeout must be returned as `false`.
/// The command is passed through unchanged.
#[must_use]
pub fn terminal_job_guard<F>(command: &str, bash_parses: F) -> TerminalJobGuard
where
    F: FnOnce(&str) -> bool,
{
    if !command.contains('&') {
        return TerminalJobGuard::NoBackgroundJobs;
    }
    let Some(unquoted) = unquoted_shell_text(command) else {
        return TerminalJobGuard::Refused;
    };
    if has_unpaired_ampersand(command)
        && (unquoted.contains('$') || has_unprovable_constructs(&unquoted))
    {
        return TerminalJobGuard::Refused;
    }
    let Some(scopes) = shell_scopes(command) else {
        return TerminalJobGuard::Refused;
    };
    if !scopes.iter().any(|scope| scope.contains('&')) {
        return TerminalJobGuard::NoBackgroundJobs;
    }
    if !scopes.iter().all(|scope| scope_waits_for_its_jobs(scope)) {
        return TerminalJobGuard::Refused;
    }
    if bash_parses(command) {
        TerminalJobGuard::AwaitedByOwningShell
    } else {
        TerminalJobGuard::Refused
    }
}

fn unquoted_shell_text(command: &str) -> Option<String> {
    let mut output = String::with_capacity(command.len());
    let mut quote = None;
    let mut escaped = false;
    for character in command.chars() {
        if character == '\0' {
            return None;
        }
        if escaped {
            escaped = false;
            output.push(character);
            continue;
        }
        if character == '\\' && quote != Some('\'') {
            escaped = true;
            continue;
        }
        match quote {
            Some(active) if character == active => quote = None,
            Some(_) | None if matches!(character, '\'' | '"') => {
                if quote.is_some() {
                    output.push(character);
                } else {
                    quote = Some(character);
                }
            }
            Some(_) | None => output.push(character),
        }
    }
    if escaped || quote.is_some() {
        return None;
    }
    Some(output)
}

fn has_unpaired_ampersand(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.iter().enumerate().any(|(index, byte)| {
        *byte == b'&'
            && (index == 0 || !matches!(bytes[index - 1], b'&' | b'>' | b'<' | b'|'))
            && (index + 1 == bytes.len() || !matches!(bytes[index + 1], b'&' | b'>'))
    })
}

fn blank_quoted_text(command: &str) -> Option<String> {
    let mut output = String::with_capacity(command.len());
    let mut quote = None;
    let mut escaped = false;
    for character in command.chars() {
        if character == '\0' {
            return None;
        }
        if escaped {
            escaped = false;
            output.push(if character == '&' { ' ' } else { character });
            continue;
        }
        if character == '\\' && quote != Some('\'') {
            escaped = true;
            output.push(character);
            continue;
        }
        match quote {
            Some(active) if character == active => {
                quote = None;
                output.push(' ');
            }
            Some('\n') => return None,
            Some(_) => output.push(if character == '\n' { '\n' } else { ' ' }),
            None if matches!(character, '\'' | '"') => {
                quote = Some(character);
                output.push(' ');
            }
            None => output.push(character),
        }
    }
    if escaped || quote.is_some() {
        return None;
    }
    Some(output)
}

fn normalized_shell_text(command: &str) -> Option<String> {
    if ["$(", "`", "<(", ">("]
        .iter()
        .any(|marker| command.contains(marker))
    {
        return None;
    }
    let blanked = blank_quoted_text(command)?;
    if blanked.contains('#') || blanked.contains("<<") {
        return None;
    }
    Some(
        blanked
            .replace("&&", "\0\0")
            .replace("|&", "| ")
            .replace(">&", "  ")
            .replace("<&", "  ")
            .replace("&>", "  "),
    )
}

fn shell_scopes(command: &str) -> Option<Vec<String>> {
    let text = normalized_shell_text(command)?;
    let mut scopes = vec![String::new()];
    let mut completed = Vec::new();
    for character in text.chars() {
        match character {
            '(' => {
                scopes.last_mut()?.push(' ');
                scopes.push(String::new());
            }
            ')' => {
                if scopes.len() == 1 {
                    return None;
                }
                let scope = scopes.pop()?;
                completed.push(scope);
                scopes.last_mut()?.push(' ');
            }
            _ => scopes.last_mut()?.push(character),
        }
    }
    if scopes.len() != 1 {
        return None;
    }
    completed.extend(scopes);
    Some(completed)
}

fn shell_words(text: &str) -> Vec<&str> {
    text.split(|character: char| {
        character.is_whitespace() || matches!(character, ';' | '&' | '|' | '\0' | '(' | ')')
    })
    .filter(|word| !word.is_empty())
    .collect()
}

fn has_source_dot_command(text: &str) -> bool {
    text.match_indices('.').any(|(index, _)| {
        if !text[index + 1..]
            .chars()
            .next()
            .is_some_and(char::is_whitespace)
        {
            return false;
        }
        let prefix = text[..index].trim_end();
        if prefix.is_empty()
            || prefix.chars().last().is_some_and(|character| {
                matches!(
                    character,
                    ';' | '&' | '|' | '\0' | '\n' | '\r' | '(' | ')' | '{' | '}'
                )
            })
        {
            return true;
        }
        shell_words(prefix).last().is_some_and(|word| {
            matches!(
                *word,
                "then" | "do" | "else" | "elif" | "command" | "builtin" | "!"
            )
        })
    })
}

fn has_unprovable_constructs(text: &str) -> bool {
    if text.contains(":?") || text.contains("$$") {
        return true;
    }
    let compact: String = text
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect();
    if compact.contains("()") || has_source_dot_command(text) {
        return true;
    }
    let words = shell_words(text);
    words.iter().enumerate().any(|(index, word)| {
        matches!(
            *word,
            "function"
                | "enable"
                | "alias"
                | "shopt"
                | "disown"
                | "nohup"
                | "setsid"
                | "eval"
                | "source"
        ) || (*word == "set"
            && words
                .get(index + 1)
                .is_some_and(|next| next.starts_with(['-', '+'])))
            || (matches!(*word, "sh" | "bash" | "dash" | "zsh")
                && words.get(index + 1).is_some_and(|next| *next == "-c"))
    })
}

fn scope_waits_for_its_jobs(scope: &str) -> bool {
    let jobs: Vec<usize> = scope.match_indices('&').map(|(index, _)| index).collect();
    let Some(first_job) = jobs.first().copied() else {
        return true;
    };
    if !final_wait_always_runs(scope) {
        return false;
    }
    let ending_words = [
        "exit", "exec", "return", "eval", "logout", "source", "coproc", "trap", "kill", ".",
    ];
    if shell_words(&scope[first_job..])
        .iter()
        .any(|word| ending_words.contains(word))
    {
        return false;
    }
    let compound_words = [
        "{", "}", "do", "done", "if", "then", "else", "elif", "fi", "for", "while", "until",
        "select", "case", "esac",
    ];
    let words = shell_words(scope);
    if !words.iter().any(|word| compound_words.contains(word)) {
        return true;
    }
    if has_single_pipe(scope) {
        return false;
    }
    !jobs.into_iter().any(|job| {
        shell_words(job_statement(scope, job))
            .iter()
            .any(|word| matches!(*word, "}" | "done" | "fi" | "esac"))
    })
}

fn is_word_character(character: char) -> bool {
    character.is_alphanumeric() || matches!(character, '_' | '.' | '/' | '-')
}

fn final_wait_always_runs(scope: &str) -> bool {
    let trimmed = scope.trim_end();
    let without_semicolon = trimmed.strip_suffix(';').unwrap_or(trimmed).trim_end();
    let Some(prefix) = without_semicolon.strip_suffix("wait") else {
        return false;
    };
    if prefix.chars().last().is_some_and(is_word_character) {
        return false;
    }
    let before = prefix.trim_end_matches([' ', '\t']);
    if before.ends_with([';', '&']) {
        return true;
    }
    if !before.ends_with(['\n', '\r']) {
        return false;
    }
    let previous = before.trim_end();
    if previous.ends_with(['\0', '|', '\\', '!']) {
        return false;
    }
    !shell_words(previous).last().is_some_and(|word| {
        matches!(
            *word,
            "then" | "do" | "else" | "elif" | "if" | "while" | "until"
        )
    })
}

fn job_statement(scope: &str, ampersand: usize) -> &str {
    let start = scope[..ampersand]
        .rfind(|character| matches!(character, ';' | '\n' | '\r' | '&' | '|' | '\0'))
        .map_or(0, |index| index + 1);
    &scope[start..ampersand]
}

fn has_single_pipe(scope: &str) -> bool {
    let bytes = scope.as_bytes();
    bytes.iter().enumerate().any(|(index, byte)| {
        *byte == b'|'
            && (index == 0 || bytes[index - 1] != b'|')
            && (index + 1 == bytes.len() || bytes[index + 1] != b'|')
    })
}

fn trim_json_whitespace(text: &str) -> &str {
    text.trim_matches([' ', '\t', '\r', '\n'])
}

fn meets_enum_and_const(value: &Value, schema: &Value) -> bool {
    let Some(object) = schema.as_object() else {
        return true;
    };
    object
        .get("enum")
        .and_then(Value::as_array)
        .is_none_or(|choices| choices.contains(value))
        && object.get("const").is_none_or(|constant| constant == value)
}

fn string_meets_constraints(value: &str, schema: &Value) -> bool {
    let string = Value::String(value.to_owned());
    if !meets_enum_and_const(&string, schema) {
        return false;
    }
    let Some(object) = schema.as_object() else {
        return true;
    };
    let length = u64::try_from(value.chars().count()).unwrap_or(u64::MAX);
    if object
        .get("minLength")
        .and_then(Value::as_u64)
        .is_some_and(|minimum| length < minimum)
        || object
            .get("maxLength")
            .and_then(Value::as_u64)
            .is_some_and(|maximum| length > maximum)
    {
        return false;
    }
    object
        .get("pattern")
        .and_then(Value::as_str)
        .is_none_or(|pattern| {
            regex::Regex::new(pattern).is_ok_and(|compiled| compiled.is_match(value))
        })
}

fn coerce_json_container(value: &str, kind: &str) -> Option<Value> {
    let parsed = serde_json::from_str::<Value>(trim_json_whitespace(value)).ok()?;
    ((kind == "array" && parsed.is_array()) || (kind == "object" && parsed.is_object()))
        .then_some(parsed)
}

const MAX_EXACT_INTEGER_SHIFT: u32 = 19;

fn exact_integer_literal(text: &str) -> Option<i64> {
    let (negative, rest) = match text.as_bytes().first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    let (mantissa, exponent) = match rest.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => (mantissa, exponent.parse::<i32>().ok()?),
        None => (rest, 0),
    };
    let (integral, fractional) = match mantissa.split_once('.') {
        Some((integral, fractional)) => (integral, fractional),
        None => (mantissa, ""),
    };
    if integral.is_empty() && fractional.is_empty() {
        return None;
    }
    if !integral.bytes().all(|byte| byte.is_ascii_digit())
        || !fractional.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let mut digits = String::with_capacity(integral.len() + fractional.len());
    digits.push_str(integral);
    digits.push_str(fractional);
    let significant = digits.trim_start_matches('0');
    if significant.is_empty() {
        return Some(0);
    }
    let mut significant = significant.to_owned();
    let mut scale = i64::from(exponent).checked_sub(i64::try_from(fractional.len()).ok()?)?;
    while significant.ends_with('0') {
        significant.pop();
        scale = scale.checked_add(1)?;
    }
    if scale < 0 || scale > i64::from(MAX_EXACT_INTEGER_SHIFT) {
        return None;
    }
    let mut magnitude = significant.parse::<u64>().ok()?;
    for _ in 0..scale {
        magnitude = magnitude.checked_mul(10)?;
    }
    let limit = if negative {
        1u64 << 63
    } else {
        i64::MAX.unsigned_abs()
    };
    if magnitude > limit {
        return None;
    }
    if negative {
        if magnitude == (1u64 << 63) {
            Some(i64::MIN)
        } else {
            i64::try_from(magnitude).ok().map(|value| -value)
        }
    } else {
        i64::try_from(magnitude).ok()
    }
}

fn coerce_number(value: &str, integer_only: bool) -> Option<Value> {
    let trimmed = trim_json_whitespace(value);
    if let Ok(integer) = trimmed.parse::<i64>() {
        return Some(Value::Number(integer.into()));
    }
    if let Ok(integer) = trimmed.parse::<u64>() {
        return Some(Value::Number(integer.into()));
    }
    if let Some(integer) = exact_integer_literal(trimmed) {
        return Some(Value::Number(integer.into()));
    }
    if integer_only {
        return None;
    }
    let number = trimmed.parse::<f64>().ok()?;
    Number::from_f64(number).map(Value::Number)
}

/// Coerce one string argument against a JSON Schema `type` union.
///
/// An explicitly nullable schema maps `null` to JSON null first. Text that
/// satisfies `enum`, `const`, `pattern`, `minLength`, and `maxLength` remains
/// text when the union allows `string`. Other branches are tried in their
/// declared order, including unions without a string branch. Numeric integer
/// spellings retain exact precision, and every non-string result must satisfy
/// `enum` and `const` or the original text is returned.
#[must_use]
pub fn coerce_type_union_string(value: &str, schema: &Value) -> Value {
    let original = Value::String(value.to_owned());
    let Some(types) = schema.get("type").and_then(Value::as_array) else {
        return original;
    };
    let trimmed = trim_json_whitespace(value);
    let nullable = schema.get("nullable").and_then(Value::as_bool) == Some(true)
        || types.iter().any(|kind| kind.as_str() == Some("null"));
    if nullable && trimmed == "null" && meets_enum_and_const(&Value::Null, schema) {
        return Value::Null;
    }
    let container = match trimmed.as_bytes().first() {
        Some(b'[') => Some("array"),
        Some(b'{') => Some("object"),
        _ => None,
    };
    if let Some(kind) = container
        && types
            .iter()
            .any(|candidate| candidate.as_str() == Some(kind))
        && let Some(parsed) = coerce_json_container(value, kind)
        && meets_enum_and_const(&parsed, schema)
    {
        return parsed;
    }
    if types.iter().any(|kind| kind.as_str() == Some("string"))
        && string_meets_constraints(value, schema)
    {
        return original;
    }
    for kind in types.iter().filter_map(Value::as_str) {
        let coerced = match kind {
            "integer" => coerce_number(value, true),
            "number" => coerce_number(value, false),
            "boolean" => match trimmed.to_ascii_lowercase().as_str() {
                "true" => Some(Value::Bool(true)),
                "false" => Some(Value::Bool(false)),
                _ => None,
            },
            "array" | "object" => coerce_json_container(value, kind),
            _ => None,
        };
        if let Some(coerced) = coerced
            && meets_enum_and_const(&coerced, schema)
        {
            return coerced;
        }
    }
    original
}

/// Explicit result of consulting the memory-write approval provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryWriteApproval {
    /// The approval provider explicitly authorized this write.
    Approved,
    /// The approval provider explicitly denied this write.
    Denied,
    /// A person still has to resolve an approval request.
    RequiresApproval,
}

/// Why a memory write was not authorized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryWriteRefusal {
    /// The approval policy or provider is unavailable, including a missing
    /// approval module. This always fails closed.
    ApprovalUnavailable,
    /// The provider denied the write.
    Denied,
    /// The write remains pending and cannot run yet.
    ApprovalRequired,
}

/// Authorize a memory write only after an explicit approval.
///
/// `None` represents a missing policy, provider, or approval module. It is
/// never interpreted as approval.
#[must_use]
pub const fn authorize_memory_write(
    approval: Option<MemoryWriteApproval>,
) -> Result<(), MemoryWriteRefusal> {
    match approval {
        Some(MemoryWriteApproval::Approved) => Ok(()),
        Some(MemoryWriteApproval::Denied) => Err(MemoryWriteRefusal::Denied),
        Some(MemoryWriteApproval::RequiresApproval) => Err(MemoryWriteRefusal::ApprovalRequired),
        None => Err(MemoryWriteRefusal::ApprovalUnavailable),
    }
}

/// Canonical state of a todo item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TodoStatus {
    /// Work has not started.
    Pending,
    /// Work is actively underway.
    InProgress,
    /// Work is finished.
    Completed,
    /// Work was deliberately abandoned.
    Cancelled,
}

/// Normalize a model-supplied todo status, including common agent aliases.
///
/// In particular, `done`, `complete`, and `in-progress` retain their meaning
/// instead of silently becoming pending. Unknown values return `None`.
#[must_use]
pub fn normalize_todo_status(value: &str) -> Option<TodoStatus> {
    let normalized = value.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    match normalized.as_str() {
        "pending" | "todo" | "to_do" | "open" => Some(TodoStatus::Pending),
        "in_progress" | "inprogress" | "active" | "doing" => Some(TodoStatus::InProgress),
        "completed" | "done" | "complete" | "finished" => Some(TodoStatus::Completed),
        "cancelled" | "canceled" | "skipped" => Some(TodoStatus::Cancelled),
        _ => None,
    }
}

/// Merge an optional status update without resetting work on unknown input.
#[must_use]
pub fn merge_todo_status(current: TodoStatus, update: Option<&str>) -> TodoStatus {
    update.and_then(normalize_todo_status).unwrap_or(current)
}

/// Normalize a status for full-list replacement, defaulting only unknown input.
#[must_use]
pub fn replace_todo_status(update: Option<&str>) -> TodoStatus {
    update
        .and_then(normalize_todo_status)
        .unwrap_or(TodoStatus::Pending)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use serde_json::json;

    use super::*;

    fn excused(command: &str) -> bool {
        terminal_job_guard(command, |_| true) == TerminalJobGuard::AwaitedByOwningShell
    }

    #[test]
    fn parallel_jobs_run_only_when_each_owning_shell_bare_waits() {
        for command in [
            "sleep 1 & sleep 2 & wait",
            "sleep 1 & sleep 2; wait",
            "for i in 1 2; do sleep 1 & done; sleep 1 & wait;",
            "(sleep 1) & (sleep 2 2>&1 | cat) &\nwait",
            "cd . || exit 1; sleep 1 & sleep 2 || true & wait",
            "(sleep 1 & sleep 2 & wait) 2>&1",
        ] {
            assert!(excused(command), "must await every job: {command}");
        }
        for command in [
            "sleep 1 & sleep 2",
            "sleep 1 & wait $!",
            "sleep 1 & false &&\nwait",
            "sleep 1 & wait &",
            "sleep 1 & wait; sleep 2 &",
            "sleep 1 & exit 0; wait",
            "sleep 1 & command exit 0; wait",
            "set -euo pipefail; sleep 1 & wait",
            "sleep 1 & echo ${X:?}; wait",
            "(sleep 1 &); wait",
            "{ sleep 1 & echo x; } | cat; wait",
            "{ sleep 60 & } & wait",
            "x=\"$(sleep 1 & echo 1)\"; sleep 2 & wait",
            "sleep 1 & # ; wait",
            "bash <<EOF\nsleep 1 &\nEOF\nwait",
        ] {
            assert_eq!(
                terminal_job_guard(command, |_| true),
                TerminalJobGuard::Refused,
                "must remain refused: {command}"
            );
        }

        let unmatched_fi = "sleep 1 &\nfi\nwait";
        assert_eq!(
            terminal_job_guard(unmatched_fi, |command| !command.contains("\nfi\n")),
            TerminalJobGuard::Refused
        );
    }

    #[test]
    fn detached_jobs_and_dynamic_shell_evaluation_fail_closed() {
        for command in [
            "sleep 60 & disown; wait",
            "sleep 60 & builtin disown; wait",
            "sleep 60 & command disown; wait",
            "sleep 60 & \"disown\"; wait",
            r"sleep 60 & d\isown; wait",
            "sleep 60 & \"setsid\" sleep 60; wait",
            "cmd=disown; sleep 60 & $cmd; wait",
            r"\. /tmp/f; sleep 60 & wait",
            "nohup sleep 60 & wait",
            "setsid sleep 60 & wait",
            "eval 'sleep 60 &'",
            "sh -c 'sleep 60 &'",
            "bash -c 'sleep 60 &'",
            "a='sleep 60 &'; $a; wait",
            "source /tmp/f; sleep 60 & wait",
            ". /tmp/f; sleep 60 & wait",
            "eval 'wait(){ :; }'; sleep 60 & wait",
        ] {
            assert_eq!(
                terminal_job_guard(command, |_| true),
                TerminalJobGuard::Refused,
                "must remain refused: {command}"
            );
        }
    }

    #[test]
    fn backend_bash_check_is_mandatory_and_gets_the_unchanged_command() {
        let command = "sleep 1 & sleep 2 & wait";
        assert_eq!(
            terminal_job_guard(command, |_| false),
            TerminalJobGuard::Refused
        );
        let mut seen = Vec::new();
        assert!(excused_with_probe(command, &mut seen));
        assert_eq!(seen, vec![command]);

        let mut called = false;
        assert_eq!(
            terminal_job_guard("sleep 1 & exit 0; wait", |_| {
                called = true;
                true
            }),
            TerminalJobGuard::Refused
        );
        assert!(!called, "invalid shapes must not reach the backend probe");
    }

    fn excused_with_probe(command: &str, seen: &mut Vec<String>) -> bool {
        terminal_job_guard(command, |received| {
            seen.push(received.to_owned());
            true
        }) == TerminalJobGuard::AwaitedByOwningShell
    }

    #[test]
    fn redirects_and_non_job_commands_do_not_trigger_the_probe() {
        for command in [
            "printf ok",
            "printf '%s' 'a & b'",
            "printf x 2>&1",
            "sleep 1 && wait",
            "nohup --help",
            "rg disown crates/",
            "rg eval crates/",
        ] {
            assert_eq!(
                terminal_job_guard(command, |_| panic!("probe must not run")),
                TerminalJobGuard::NoBackgroundJobs
            );
        }
    }

    #[test]
    fn valid_union_text_survives_and_json_containers_still_unpack() {
        for schema in [
            json!({"type": ["string", "integer"]}),
            json!({"type": ["integer", "string"]}),
            json!({"type": ["string", "number", "boolean"]}),
        ] {
            for text in ["00123", "1.10", "false", "42"] {
                assert_eq!(coerce_type_union_string(text, &schema), json!(text));
            }
        }
        assert_eq!(
            coerce_type_union_string("[\"a\", \"b\"]", &json!({"type": ["array", "string"]})),
            json!(["a", "b"])
        );
        assert_eq!(
            coerce_type_union_string(
                "{\"k\": 1}",
                &json!({"type": ["string", "integer", "object"]})
            ),
            json!({"k": 1})
        );
        assert_eq!(
            coerce_type_union_string("[draft] notes", &json!({"type": ["array", "string"]})),
            json!("[draft] notes")
        );
        assert_eq!(
            coerce_type_union_string("[\"a\"]", &json!({"type": ["object", "string"]})),
            json!("[\"a\"]")
        );
    }

    #[test]
    fn nullable_unions_and_non_string_branches_coerce_without_precision_loss() {
        for schema in [
            json!({"type": ["string", "integer"], "nullable": true}),
            json!({"type": ["string", "null"]}),
            json!({"type": ["string", "null"], "const": null}),
        ] {
            assert_eq!(coerce_type_union_string("null", &schema), Value::Null);
            for text in ["NULL", "Null"] {
                assert_eq!(coerce_type_union_string(text, &schema), json!(text));
            }
        }
        for schema in [
            json!({"type": ["string", "null"], "const": "null"}),
            json!({"type": ["string", "null"], "enum": ["null"]}),
        ] {
            assert_eq!(coerce_type_union_string("null", &schema), json!("null"));
        }

        let integer_or_null = json!({"type": ["integer", "null"]});
        assert_eq!(coerce_type_union_string("42", &integer_or_null), json!(42));
        assert_eq!(coerce_type_union_string("1.0", &integer_or_null), json!(1));
        assert_eq!(
            coerce_type_union_string("9007199254740993e0", &integer_or_null),
            json!(9_007_199_254_740_993_i64)
        );

        for schema in [
            json!({"type": ["string", "integer"], "enum": [1, 2]}),
            json!({"type": ["string", "integer"], "const": 2}),
        ] {
            assert_eq!(coerce_type_union_string("3", &schema), json!("3"));
        }
    }

    #[test]
    fn rejected_string_constraints_fall_through_to_other_union_members() {
        for (schema, text, expected) in [
            (
                json!({"type": ["string", "integer"], "enum": [1, 2]}),
                "1",
                json!(1),
            ),
            (
                json!({"type": ["string", "integer"], "const": 2}),
                "2",
                json!(2),
            ),
            (
                json!({"type": ["integer", "string"], "pattern": "^[a-z]+$"}),
                "42",
                json!(42),
            ),
            (
                json!({"type": ["string", "boolean"], "maxLength": 3}),
                "false",
                json!(false),
            ),
            (
                json!({"type": ["string", "integer"], "enum": ["00123", 7]}),
                "00123",
                json!("00123"),
            ),
            (
                json!({"type": ["string", "integer"], "pattern": "^[0-9]{5}$"}),
                "00123",
                json!("00123"),
            ),
        ] {
            assert_eq!(coerce_type_union_string(text, &schema), expected);
        }
    }

    #[test]
    fn memory_write_never_proceeds_without_explicit_available_approval() {
        assert_eq!(
            authorize_memory_write(None),
            Err(MemoryWriteRefusal::ApprovalUnavailable)
        );
        assert_eq!(
            authorize_memory_write(Some(MemoryWriteApproval::RequiresApproval)),
            Err(MemoryWriteRefusal::ApprovalRequired)
        );
        assert_eq!(
            authorize_memory_write(Some(MemoryWriteApproval::Denied)),
            Err(MemoryWriteRefusal::Denied)
        );
        assert_eq!(
            authorize_memory_write(Some(MemoryWriteApproval::Approved)),
            Ok(())
        );
    }

    #[test]
    fn done_complete_and_in_progress_never_reset_to_pending() {
        assert_eq!(replace_todo_status(Some("done")), TodoStatus::Completed);
        assert_eq!(replace_todo_status(Some("complete")), TodoStatus::Completed);
        assert_eq!(
            replace_todo_status(Some("In-Progress")),
            TodoStatus::InProgress
        );
        assert_eq!(replace_todo_status(Some("bogus")), TodoStatus::Pending);
        assert_eq!(
            merge_todo_status(TodoStatus::Completed, Some("nonsense")),
            TodoStatus::Completed
        );
        assert_eq!(
            merge_todo_status(TodoStatus::InProgress, Some("complete")),
            TodoStatus::Completed
        );
    }
}
