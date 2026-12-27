//! CPU priority and Hermes-server detection for local agent commands.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

const DEFAULT_AGENT_JOB_NICE: u8 = 10;
const AGENT_JOB_NICE_ENV: &str = "HERMES_AGENT_JOB_NICE";
const MAX_SHELL_COMMAND_BYTES: usize = 64 * 1024;
const MAX_SHELL_SEGMENTS: usize = 128;
const MAX_HEREDOC_DELIMITERS: usize = 16;
const MAX_NESTED_COMMAND_DEPTH: usize = 4;
const MAX_PROFILE_WRAPPER_BYTES: u64 = 16 * 1024;
const KNOWN_NICE_DIRECTORIES: &[&str] = &["/usr/bin", "/bin"];
const SERVER_SUBCOMMANDS: &[&str] = &["gateway", "update", "serve", "dashboard", "webapp", "proxy"];

/// Configured niceness increment, or `None` when local priority lowering is disabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AgentJobPriority {
    niceness: Option<u8>,
}

impl AgentJobPriority {
    fn from_environment() -> Self {
        Self::from_raw(std::env::var(AGENT_JOB_NICE_ENV).ok().as_deref())
    }

    fn from_raw(raw: Option<&str>) -> Self {
        let Some(raw) = raw.map(str::trim).filter(|raw| !raw.is_empty()) else {
            return Self::default();
        };
        if matches!(raw, "0" | "off" | "false" | "no" | "disabled") {
            return Self { niceness: None };
        }
        let niceness = raw
            .parse::<u8>()
            .ok()
            .filter(|increment| (1..=19).contains(increment))
            .or(Some(DEFAULT_AGENT_JOB_NICE));
        Self { niceness }
    }
}

impl Default for AgentJobPriority {
    fn default() -> Self {
        Self {
            niceness: Some(DEFAULT_AGENT_JOB_NICE),
        }
    }
}

/// Build a local `sh -c` argv behind the configured agent-job priority prefix.
pub(crate) fn shell_command_argv(shell: String, command: &str) -> Vec<String> {
    let payload = vec![shell, "-c".to_owned(), command.to_owned()];
    let direct_program = payload.first().map(String::as_str);
    let mut argv = agent_job_prefix(
        command,
        direct_program,
        AgentJobPriority::from_environment(),
    );
    argv.extend(payload);
    argv
}

fn agent_job_prefix(
    command: &str,
    direct_program: Option<&str>,
    priority: AgentJobPriority,
) -> Vec<String> {
    agent_job_prefix_with(command, direct_program, priority, cfg!(unix), |program| {
        trusted_system_program(program)
    })
}

fn agent_job_prefix_with<F>(
    command: &str,
    direct_program: Option<&str>,
    priority: AgentJobPriority,
    unix: bool,
    resolve: F,
) -> Vec<String>
where
    F: Fn(&str) -> Option<PathBuf>,
{
    if !unix || priority.niceness.is_none() {
        return Vec::new();
    }
    if direct_program.is_some_and(|program| resolve(program).is_none()) {
        return Vec::new();
    }
    if !command.is_empty() && starts_hermes_server(command) {
        return Vec::new();
    }
    let Some(niceness) = priority.niceness else {
        return Vec::new();
    };
    resolve("nice").map_or_else(Vec::new, |program| {
        vec![
            program.to_string_lossy().into_owned(),
            "-n".to_owned(),
            niceness.to_string(),
        ]
    })
}

/// Wrap one directly spawned child argv with the configured agent-job CPU
/// priority.
///
/// Directly spawned children - the code-execution kernel's sandbox wrapper
/// and language interpreters - run untrusted work beside the agent, so on
/// Unix they launch as `nice -n <level> -- <program> <arguments...>`,
/// matching the priority lowering applied to local shell jobs. The `--`
/// separator and the verbatim argument copy preserve the child's exact
/// argv: no shell ever reconstructs the command line, and no argument can
/// shift into the priority operands. The level honors
/// `HERMES_AGENT_JOB_NICE` (`0` disables). Windows and hosts where no
/// trusted `nice` resolves get the argv back unchanged, so spawning never
/// fails because of the priority wrapper.
///
/// The wrapper is only ever taken from the administrator's own binary
/// directories as a root-owned file others cannot write; the ambient `PATH`
/// is never searched, because it runs in front of every spawned child.
#[must_use]
pub fn agent_job_priority_argv(program: OsString, arguments: Vec<OsString>) -> Vec<OsString> {
    agent_job_priority_argv_with(
        cfg!(unix),
        AgentJobPriority::from_environment(),
        trusted_system_program,
        program,
        arguments,
    )
}

fn agent_job_priority_argv_with<F>(
    unix: bool,
    priority: AgentJobPriority,
    resolve: F,
    program: OsString,
    arguments: Vec<OsString>,
) -> Vec<OsString>
where
    F: Fn(&str) -> Option<PathBuf>,
{
    let mut argv = if unix
        && let Some(niceness) = priority.niceness
        && let Some(wrapper) = resolve("nice")
    {
        vec![
            wrapper.into_os_string(),
            OsString::from("-n"),
            OsString::from(niceness.to_string()),
            OsString::from("--"),
        ]
    } else {
        Vec::new()
    };
    argv.push(program);
    argv.extend(arguments);
    argv
}

/// Resolve the priority wrapper inside the administrator's binary directories.
///
/// Nothing outside [`KNOWN_NICE_DIRECTORIES`] is examined and the ambient
/// `PATH` is never read: the wrapper precedes every spawned child, so a
/// writable `PATH` entry could otherwise supply a program of its own that
/// runs with the child's arguments. A candidate is accepted only when it is
/// a regular executable owned by root that neither group nor others can
/// write.
fn trusted_system_program(program: &str) -> Option<PathBuf> {
    trusted_program_in(KNOWN_NICE_DIRECTORIES.iter().map(Path::new), program, 0)
}

/// First `program` under `directories` that is owned by `owner_uid`, is a
/// regular executable, and cannot be written by group or others.
fn trusted_program_in<'a>(
    directories: impl IntoIterator<Item = &'a Path>,
    program: &str,
    owner_uid: u32,
) -> Option<PathBuf> {
    directories
        .into_iter()
        .map(|directory| directory.join(program))
        .find(|candidate| owned_trusted_program(candidate, owner_uid))
}

#[cfg(unix)]
fn owned_trusted_program(path: &Path, owner_uid: u32) -> bool {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let Ok(metadata) = std::fs::metadata(path) else {
        return false;
    };
    let mode = metadata.permissions().mode();
    metadata.is_file() && metadata.uid() == owner_uid && mode & 0o022 == 0 && mode & 0o111 != 0
}

/// The priority wrapper is a Unix facility; other platforms resolve none.
#[cfg(not(unix))]
fn owned_trusted_program(_path: &Path, _owner_uid: u32) -> bool {
    false
}

/// Resolve a program as the process launcher does, with optional known directories first.
fn resolve_program(program: &str, known_directories: &[&str]) -> Option<PathBuf> {
    resolve_program_with_path(program, known_directories, std::env::var_os("PATH"))
}

fn resolve_program_with_path(
    program: &str,
    known_directories: &[&str],
    path: Option<OsString>,
) -> Option<PathBuf> {
    if program.is_empty() {
        return None;
    }
    if program.contains(['/', '\\']) {
        let candidate = PathBuf::from(program);
        return executable_file(&candidate).then_some(candidate);
    }
    let known = known_directories.iter().copied().map(PathBuf::from);
    let path = path.map_or_else(Vec::new, |value| {
        std::env::split_paths(&value).collect::<Vec<_>>()
    });
    known
        .chain(path)
        .map(|directory| directory.join(program))
        .find(|candidate| executable_file(candidate))
}

#[cfg(unix)]
fn executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;

    std::fs::metadata(path)
        .is_ok_and(|metadata| metadata.is_file() && metadata.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn executable_file(path: &Path) -> bool {
    path.is_file()
}

fn starts_hermes_server(command: &str) -> bool {
    starts_hermes_server_with(command, |program| resolve_program(program, &[]))
}

fn starts_hermes_server_with<F>(command: &str, mut resolve: F) -> bool
where
    F: FnMut(&str) -> Option<PathBuf>,
{
    runs_hermes_server(command, 0, &mut resolve)
}

fn runs_hermes_server<F>(command: &str, depth: usize, resolve: &mut F) -> bool
where
    F: FnMut(&str) -> Option<PathBuf>,
{
    if depth > MAX_NESTED_COMMAND_DEPTH || command.len() > MAX_SHELL_COMMAND_BYTES {
        return false;
    }
    let Some(masked) = mask_heredoc_bodies(command) else {
        return false;
    };
    let Some(segments) = shell_segments(&masked) else {
        return false;
    };
    for segment in segments {
        let Some((program, arguments)) = executed_command(&segment) else {
            continue;
        };
        if argv_is_server(program, arguments, depth, resolve) {
            return true;
        }
        let name = executable_name(program);
        if is_shell_runner(&name)
            && let Some(payload) = shell_runner_payload(arguments)
            && runs_hermes_server(payload, depth + 1, resolve)
        {
            return true;
        }
        if matches!(name.as_str(), "tmux" | "screen")
            && arguments.iter().any(|argument| {
                argument.chars().any(char::is_whitespace)
                    && runs_hermes_server(argument, depth + 1, resolve)
            })
        {
            return true;
        }
    }
    false
}

fn argv_is_server<F>(program: &str, arguments: &[String], depth: usize, resolve: &mut F) -> bool
where
    F: FnMut(&str) -> Option<PathBuf>,
{
    let name = executable_name(program);
    if name == "hermes" {
        return hermes_arguments_start_server(arguments);
    }
    if name == "cli.py" {
        return arguments.iter().any(|argument| argument == "--gateway");
    }
    if matches!(name.as_str(), "hermes-gateway" | "hermes_gateway") {
        return true;
    }
    if name == "run.py"
        && Path::new(program)
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|parent| parent.eq_ignore_ascii_case("gateway"))
    {
        return true;
    }
    if is_interpreter(&name) && interpreter_arguments_start_server(arguments) {
        return true;
    }
    resolved_alias_is_server(program, arguments, depth, resolve)
}

fn resolved_alias_is_server<F>(
    program: &str,
    arguments: &[String],
    depth: usize,
    resolve: &mut F,
) -> bool
where
    F: FnMut(&str) -> Option<PathBuf>,
{
    if depth >= MAX_NESTED_COMMAND_DEPTH {
        return false;
    }
    let Some(path) = resolve(program) else {
        return false;
    };
    let canonical = std::fs::canonicalize(&path).unwrap_or(path);
    if executable_name(&canonical.to_string_lossy()) == "hermes" {
        return hermes_arguments_start_server(arguments);
    }
    let Some(wrapper) = read_profile_wrapper(&canonical) else {
        return false;
    };
    profile_wrapper_targets_hermes(&wrapper) && hermes_arguments_start_server(arguments)
}

fn read_profile_wrapper(path: &Path) -> Option<String> {
    use std::io::Read as _;

    let metadata = std::fs::metadata(path).ok()?;
    if !metadata.is_file() || metadata.len() > MAX_PROFILE_WRAPPER_BYTES {
        return None;
    }
    let mut contents = String::new();
    std::fs::File::open(path)
        .ok()?
        .take(MAX_PROFILE_WRAPPER_BYTES + 1)
        .read_to_string(&mut contents)
        .ok()?;
    u64::try_from(contents.len())
        .is_ok_and(|length| length <= MAX_PROFILE_WRAPPER_BYTES)
        .then_some(contents)
}

fn profile_wrapper_targets_hermes(wrapper: &str) -> bool {
    let Some(segments) = shell_segments(wrapper) else {
        return false;
    };
    segments.iter().any(|segment| {
        let Some((program, arguments)) = executed_command(segment) else {
            return false;
        };
        executable_name(program) == "hermes"
            && arguments.iter().any(|argument| {
                matches!(argument.as_str(), "-p" | "--profile")
                    || argument.starts_with("--profile=")
            })
            && arguments
                .iter()
                .any(|argument| argument == "$@" || argument == "\"$@\"")
    })
}

fn executable_name(program: &str) -> String {
    Path::new(program)
        .file_name()
        .map_or_else(
            || program.to_owned(),
            |name| name.to_string_lossy().into_owned(),
        )
        .to_ascii_lowercase()
}

fn is_interpreter(name: &str) -> bool {
    name == "python"
        || name == "pypy"
        || name
            .strip_prefix("python")
            .is_some_and(|suffix| suffix.chars().all(|ch| ch.is_ascii_digit() || ch == '.'))
        || name
            .strip_prefix("pypy")
            .is_some_and(|suffix| suffix.chars().all(|ch| ch.is_ascii_digit() || ch == '.'))
}

fn interpreter_arguments_start_server(arguments: &[String]) -> bool {
    let module_index = arguments.iter().position(|argument| argument == "-m");
    if let Some(index) = module_index {
        let Some(module) = arguments.get(index + 1) else {
            return false;
        };
        if module == "gateway.run" {
            return true;
        }
        return module == "hermes_cli.main"
            && hermes_arguments_start_server(&arguments[index + 2..]);
    }
    arguments.first().is_some_and(|script| {
        executable_name(script) == "cli.py"
            && arguments.iter().any(|argument| argument == "--gateway")
    })
}

fn hermes_arguments_start_server(arguments: &[String]) -> bool {
    for (index, argument) in arguments.iter().take(8).enumerate() {
        if matches!(argument.as_str(), "-p" | "--profile") {
            continue;
        }
        if index > 0 && matches!(arguments[index - 1].as_str(), "-p" | "--profile") {
            continue;
        }
        if argument.starts_with('-') {
            continue;
        }
        return SERVER_SUBCOMMANDS.contains(&argument.as_str());
    }
    false
}

fn is_shell_runner(name: &str) -> bool {
    matches!(
        name,
        "sh" | "bash" | "dash" | "zsh" | "ksh" | "ash" | "csh" | "tcsh"
    )
}

fn shell_runner_payload(arguments: &[String]) -> Option<&str> {
    let index = arguments
        .iter()
        .position(|argument| short_options_carrying_c(argument))?;
    arguments.get(index + 1).map(String::as_str)
}

/// Whether one argument is a combined cluster of short options whose `c`
/// flag carries the shell payload, such as `-c`, `-lc`, or `-lic`.
///
/// Long options (`--command`) and clusters holding non-alphabetic bytes
/// (operand values such as `-n5`) never carry the payload flag.
fn short_options_carrying_c(argument: &str) -> bool {
    if !argument.starts_with('-') || argument.starts_with("--") {
        return false;
    }
    let flags = &argument[1..];
    flags.bytes().all(|flag| flag.is_ascii_alphabetic()) && flags.contains('c')
}

fn executed_command(segment: &[String]) -> Option<(&str, &[String])> {
    let mut index = 0;
    while index < segment.len() {
        let word = segment[index].as_str();
        if is_redirection(word) {
            index += 2;
            continue;
        }
        if is_environment_assignment(word) {
            index += 1;
            continue;
        }
        let name = executable_name(word);
        if matches!(
            name.as_str(),
            "nohup" | "exec" | "command" | "builtin" | "time"
        ) {
            index += 1;
            continue;
        }
        if name == "env" {
            index += 1;
            continue;
        }
        if matches!(name.as_str(), "nice" | "timeout" | "sudo" | "doas") {
            index += wrapper_operand_count(&name, &segment[index + 1..]) + 1;
            continue;
        }
        return Some((word, &segment[index + 1..]));
    }
    None
}

fn wrapper_operand_count(name: &str, arguments: &[String]) -> usize {
    let mut count = 0;
    for argument in arguments {
        if argument.starts_with('-') {
            count += 1;
            if matches!(
                argument.as_str(),
                "-n" | "--adjustment" | "-t" | "-u" | "-g"
            ) {
                count += 1;
            }
            continue;
        }
        if name == "timeout" && count == 0 {
            count += 1;
        }
        break;
    }
    count.min(arguments.len())
}

fn is_redirection(word: &str) -> bool {
    matches!(
        word,
        "<" | ">" | "<<" | "<<<" | ">>" | "<>" | ">&" | "<&" | "&>" | "&>>"
    )
}

fn is_environment_assignment(word: &str) -> bool {
    let Some((name, _)) = word.split_once('=') else {
        return false;
    };
    let mut characters = name.chars();
    characters
        .next()
        .is_some_and(|first| first == '_' || first.is_ascii_alphabetic())
        && characters.all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
}

fn shell_segments(command: &str) -> Option<Vec<Vec<String>>> {
    if command.len() > MAX_SHELL_COMMAND_BYTES {
        return None;
    }
    let mut segments = Vec::new();
    let mut words = Vec::new();
    let mut word = Vec::new();
    let mut quote = None;
    let mut word_started = false;
    let bytes = command.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if let Some(delimiter) = quote {
            if byte == delimiter {
                quote = None;
            } else if byte == b'\\' && delimiter == b'"' && index + 1 < bytes.len() {
                index += 1;
                word.push(bytes[index]);
            } else {
                word.push(byte);
            }
            index += 1;
            continue;
        }
        match byte {
            b'\'' | b'"' => {
                quote = Some(byte);
                word_started = true;
            }
            b'\\' => {
                if index + 1 >= bytes.len() {
                    return None;
                }
                if bytes[index + 1] != b'\n' {
                    index += 1;
                    word.push(bytes[index]);
                    word_started = true;
                }
                index += 1;
            }
            b'#' if !word_started => {
                index = command[index..]
                    .find('\n')
                    .map_or(bytes.len(), |offset| index + offset);
                continue;
            }
            b' ' | b'\t' | b'\r' => finish_word(&mut words, &mut word, &mut word_started),
            b'\n' | b';' | b'&' | b'|' | b'(' | b')' => {
                finish_word(&mut words, &mut word, &mut word_started);
                finish_segment(&mut segments, &mut words)?;
            }
            b'<' | b'>' => {
                finish_word(&mut words, &mut word, &mut word_started);
                let start = index;
                while index + 1 < bytes.len() && bytes[index + 1] == byte && index - start < 2 {
                    index += 1;
                }
                words.push(command[start..=index].to_owned());
            }
            _ => {
                word.push(byte);
                word_started = true;
            }
        }
        index += 1;
    }
    if quote.is_some() {
        return None;
    }
    finish_word(&mut words, &mut word, &mut word_started);
    finish_segment(&mut segments, &mut words)?;
    Some(segments)
}

fn finish_word(words: &mut Vec<String>, word: &mut Vec<u8>, started: &mut bool) {
    if *started {
        if let Ok(word) = String::from_utf8(std::mem::take(word)) {
            words.push(word);
        }
        *started = false;
    }
}

fn finish_segment(segments: &mut Vec<Vec<String>>, words: &mut Vec<String>) -> Option<()> {
    if words.is_empty() {
        return Some(());
    }
    if segments.len() >= MAX_SHELL_SEGMENTS {
        return None;
    }
    segments.push(std::mem::take(words));
    Some(())
}

fn mask_heredoc_bodies(command: &str) -> Option<String> {
    let mut output = String::with_capacity(command.len());
    let mut pending: Vec<(String, bool)> = Vec::new();
    for line in command.split_inclusive('\n') {
        if let Some((delimiter, strip_tabs)) = pending.first() {
            let content = line.trim_end_matches(['\r', '\n']);
            let content = if *strip_tabs {
                content.trim_start_matches('\t')
            } else {
                content
            };
            if content == delimiter {
                pending.remove(0);
            }
            if line.ends_with('\n') {
                output.push('\n');
            }
            continue;
        }
        output.push_str(line);
        for (delimiter, strip_tabs) in heredoc_delimiters(line)? {
            if pending.len() >= MAX_HEREDOC_DELIMITERS {
                return None;
            }
            pending.push((delimiter, strip_tabs));
        }
    }
    pending.is_empty().then_some(output)
}

fn heredoc_delimiters(line: &str) -> Option<Vec<(String, bool)>> {
    let bytes = line.as_bytes();
    let mut delimiters = Vec::new();
    let mut quote = None;
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if let Some(active) = quote {
            if byte == active {
                quote = None;
            } else if byte == b'\\' && active == b'"' {
                index += 1;
            }
            index += 1;
            continue;
        }
        match byte {
            b'\'' | b'"' => quote = Some(byte),
            b'\\' => index += 1,
            b'#' => break,
            b'<' if index + 1 < bytes.len() && bytes[index + 1] == b'<' => {
                if index + 2 < bytes.len() && bytes[index + 2] == b'<' {
                    index += 2;
                    continue;
                }
                index += 2;
                let strip_tabs = bytes.get(index) == Some(&b'-');
                index += usize::from(strip_tabs);
                if let Some((delimiter, end)) = scan_heredoc_delimiter(line, index) {
                    delimiters.push((delimiter, strip_tabs));
                    index = end;
                    continue;
                }
            }
            _ => {}
        }
        index += 1;
    }
    if quote.is_some() {
        return None;
    }
    Some(delimiters)
}

fn scan_heredoc_delimiter(line: &str, start: usize) -> Option<(String, usize)> {
    let bytes = line.as_bytes();
    let mut index = start;
    while matches!(bytes.get(index), Some(b' ' | b'\t')) {
        index += 1;
    }
    let mut word = Vec::new();
    let mut quote = None;
    while index < bytes.len() {
        let byte = bytes[index];
        if let Some(active) = quote {
            if byte == active {
                quote = None;
            } else {
                word.push(byte);
            }
            index += 1;
            continue;
        }
        match byte {
            b'\'' | b'"' => quote = Some(byte),
            b'\\' if index + 1 < bytes.len() => {
                index += 1;
                word.push(bytes[index]);
            }
            b' ' | b'\t' | b'\r' | b'\n' | b';' | b'&' | b'|' | b'(' | b')' | b'<' | b'>' => {
                break;
            }
            _ => word.push(byte),
        }
        index += 1;
    }
    if quote.is_some() || word.is_empty() {
        return None;
    }
    String::from_utf8(word)
        .ok()
        .map(|delimiter| (delimiter, index))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};

    use super::{
        AgentJobPriority, KNOWN_NICE_DIRECTORIES, agent_job_prefix_with, agent_job_priority_argv,
        agent_job_priority_argv_with, resolve_program_with_path, starts_hermes_server_with,
        trusted_program_in, trusted_system_program,
    };

    fn nice() -> PathBuf {
        PathBuf::from("/usr/bin/nice")
    }

    fn lowered(command: &str) -> Vec<String> {
        agent_job_prefix_with(command, None, AgentJobPriority::default(), true, |_| {
            Some(nice())
        })
    }

    fn rendered(argv: Vec<OsString>) -> Vec<String> {
        argv.into_iter()
            .map(|argument| argument.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn non_hermes_commands_use_nice_ten_without_changing_their_argv() {
        for command in [
            "make -j64",
            "hermes chat -q hi",
            "rg 'hermes gateway' .",
            "git commit -m 'hermes gateway run'",
            "echo 'unbalanced",
            "cat > start.sh <<'EOF'\nhermes gateway run\nEOF",
        ] {
            assert_eq!(
                lowered(command),
                vec!["/usr/bin/nice", "-n", "10"],
                "{command}"
            );
        }
    }

    #[test]
    fn quoted_and_resolved_hermes_server_commands_are_exempt() {
        for command in [
            r#""/opt/a path/hermes" gateway run"#,
            r"'/opt/a path/hermes' gateway run",
            "hermes -p work gateway restart",
            "~/.local/bin/hermes --profile=work update --yes",
            "nohup hermes serve &",
            "python -m hermes_cli.main dashboard",
            "python -m gateway.run",
            "python cli.py --gateway",
            "hermes proxy start",
            r#"hermes "gateway" run"#,
            "hermes \\\n  gateway restart",
            "bash -c 'hermes gateway run'",
            "tmux new -d -s hermes 'hermes gateway run'",
        ] {
            assert!(lowered(command).is_empty(), "{command}");
        }
        assert_eq!(lowered("/opt/hermes gateway"), Vec::<String>::new());
    }

    #[test]
    fn combined_short_option_clusters_carry_the_shell_payload() {
        for command in [
            "bash -lc 'hermes gateway run'",
            "sh -ic '\"/opt/a path/hermes\" gateway run'",
            "bash -lic 'hermes serve'",
            "zsh -fc 'hermes dashboard'",
            "bash -c 'hermes gateway run'",
        ] {
            assert!(lowered(command).is_empty(), "{command}");
        }
    }

    #[test]
    fn nested_non_server_payloads_in_short_option_clusters_remain_niced() {
        for command in [
            "bash -lc 'cargo test'",
            "bash -lc 'hermes chat -q hi'",
            "sh -ic 'make -j8'",
            "bash -x 'hermes gateway run'",
            "bash --command 'hermes gateway run'",
        ] {
            assert_eq!(
                lowered(command),
                vec!["/usr/bin/nice".to_owned(), "-n".to_owned(), "10".to_owned()],
                "{command}"
            );
        }
    }

    #[test]
    fn direct_child_argv_launches_through_nice_with_verbatim_arguments() {
        assert_eq!(
            rendered(agent_job_priority_argv_with(
                true,
                AgentJobPriority::default(),
                |_| Some(nice()),
                OsString::from("/opt/tools/python3"),
                vec![OsString::from("snippet.py")],
            )),
            vec![
                "/usr/bin/nice".to_owned(),
                "-n".to_owned(),
                "10".to_owned(),
                "--".to_owned(),
                "/opt/tools/python3".to_owned(),
                "snippet.py".to_owned(),
            ]
        );
        assert_eq!(
            rendered(agent_job_priority_argv_with(
                true,
                AgentJobPriority::from_raw(Some("4")),
                |_| Some(nice()),
                OsString::from("/opt/tools/python3"),
                Vec::new(),
            )),
            vec![
                "/usr/bin/nice".to_owned(),
                "-n".to_owned(),
                "4".to_owned(),
                "--".to_owned(),
                "/opt/tools/python3".to_owned(),
            ]
        );
    }

    #[test]
    fn direct_child_priority_falls_back_to_the_verbatim_argv() {
        for (unix, priority, resolved) in [
            (false, AgentJobPriority::default(), Some(nice())),
            (true, AgentJobPriority::from_raw(Some("0")), Some(nice())),
            (true, AgentJobPriority::default(), None),
        ] {
            assert_eq!(
                rendered(agent_job_priority_argv_with(
                    unix,
                    priority,
                    move |_| resolved.clone(),
                    OsString::from("/opt/tools/python3"),
                    vec![OsString::from("snippet.py")],
                )),
                vec!["/opt/tools/python3".to_owned(), "snippet.py".to_owned(),]
            );
        }
    }

    #[test]
    fn profile_alias_is_resolved_and_checked_as_argv() {
        let directory = tempfile::tempdir().unwrap();
        let worker = directory.path().join("worker");
        std::fs::write(&worker, "#!/bin/sh\nexec hermes -p worker \"$@\"\n").unwrap();
        let resolver = |program: &str| (program == "worker").then(|| worker.clone());
        assert!(starts_hermes_server_with(
            "worker gateway restart",
            &resolver
        ));
        assert!(starts_hermes_server_with("worker dashboard", &resolver));
        assert!(!starts_hermes_server_with(
            "worker chat -q gateway",
            &resolver
        ));
    }

    #[test]
    fn shared_resolver_handles_direct_paths_path_and_missing_programs() {
        #[cfg(unix)]
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let program = directory.path().join("a program");
        std::fs::write(&program, "#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
        let path = std::env::join_paths([directory.path()]).unwrap();
        assert_eq!(
            resolve_program_with_path("a program", &[], Some(path)),
            Some(program.clone())
        );
        assert_eq!(
            resolve_program_with_path(program.to_str().unwrap(), &[], None),
            Some(program)
        );
        assert_eq!(resolve_program_with_path("missing", &[], None), None);
    }

    #[test]
    fn missing_direct_program_keeps_the_original_spawn_error() {
        let argv = agent_job_prefix_with(
            "",
            Some("/missing/python"),
            AgentJobPriority::default(),
            true,
            |program| (program == "nice").then(|| PathBuf::from("/usr/bin/nice")),
        );
        assert_eq!(argv, Vec::<String>::new());
    }

    #[test]
    fn configuration_missing_nice_and_platform_fallback_disable_lowering() {
        assert_eq!(
            agent_job_prefix_with(
                "make",
                None,
                AgentJobPriority::from_raw(Some("0")),
                true,
                |_| Some(nice()),
            ),
            Vec::<String>::new()
        );
        assert_eq!(
            agent_job_prefix_with(
                "make",
                None,
                AgentJobPriority::from_raw(Some("4")),
                true,
                |_| Some(nice()),
            ),
            vec!["/usr/bin/nice", "-n", "4"]
        );
        assert_eq!(
            agent_job_prefix_with("make", None, AgentJobPriority::default(), true, |_| None,),
            Vec::<String>::new()
        );
        assert_eq!(
            agent_job_prefix_with("make", None, AgentJobPriority::default(), false, |_| Some(
                PathBuf::from("unused")
            ),),
            Vec::<String>::new()
        );
    }

    #[test]
    fn resolver_uses_known_directories_before_path() {
        #[cfg(unix)]
        use std::os::unix::fs::PermissionsExt;

        let known = tempfile::tempdir().unwrap();
        let search = tempfile::tempdir().unwrap();
        for directory in [&known, &search] {
            let program = directory.path().join("priority-probe");
            std::fs::write(&program, "#!/bin/sh\n").unwrap();
            #[cfg(unix)]
            std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let path = std::env::join_paths([search.path()]).unwrap();
        let resolved = resolve_program_with_path(
            "priority-probe",
            &[known.path().to_str().unwrap()],
            Some(path),
        );
        assert_eq!(resolved, Some(known.path().join("priority-probe")));
    }

    #[cfg(unix)]
    fn executable(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;

        std::fs::write(path, "#!/bin/sh\n").unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn priority_wrapper_trusts_only_owner_held_non_writable_executables() {
        use std::os::unix::fs::MetadataExt;

        let directory = tempfile::tempdir().unwrap();
        let owner = std::fs::metadata(directory.path()).unwrap().uid();
        let trusted = directory.path().join("nice");
        executable(&trusted, 0o755);
        assert_eq!(
            trusted_program_in([directory.path()], "nice", owner),
            Some(trusted.clone())
        );

        // Ownership nobody holds can never be matched.
        assert_eq!(
            trusted_program_in([directory.path()], "nice", u32::MAX),
            None
        );
        // The same file under a name that does not exist resolves to nothing.
        assert_eq!(
            trusted_program_in([directory.path()], "absent", owner),
            None
        );
        // A directory is not a program.
        assert_eq!(trusted_program_in([directory.path()], ".", owner), None);

        // Group-writable, world-writable, and non-executable files are
        // refused even when their owner matches.
        for (name, mode) in [("group", 0o775), ("world", 0o777), ("unexecutable", 0o644)] {
            let candidate = directory.path().join(name);
            executable(&candidate, mode);
            assert_eq!(
                trusted_program_in([directory.path()], name, owner),
                None,
                "{name} {mode:o}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn default_priority_wrapper_resolves_inside_known_directories_only() {
        use std::os::unix::fs::MetadataExt;
        use std::os::unix::fs::PermissionsExt;

        if let Some(path) = trusted_system_program("nice") {
            let parent = path.parent().and_then(Path::to_str).unwrap();
            assert!(KNOWN_NICE_DIRECTORIES.contains(&parent), "{path:?}");
            let metadata = std::fs::metadata(&path).unwrap();
            assert!(metadata.is_file());
            assert_eq!(metadata.uid(), 0);
            assert_eq!(metadata.permissions().mode() & 0o022, 0);
            assert_ne!(metadata.permissions().mode() & 0o111, 0);
        } else {
            // No trusted `nice` exists here: the child then launches unwrapped.
            let argv = agent_job_priority_argv(OsString::from("/opt/tools/python3"), Vec::new());
            assert_eq!(
                argv.first().map(std::ffi::OsString::as_os_str),
                Some(std::ffi::OsStr::new("/opt/tools/python3"))
            );
        }
    }
}
