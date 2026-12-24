#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

//! Deterministic checks for the checked-in container packaging contract.
//!
//! The test reads and parses `Containerfile` and `rust-toolchain.toml` as text.
//! It does not build an image, contact a registry, or invoke an external
//! program.

use std::collections::BTreeSet;
use std::error::Error;
use std::fs;
use std::path::PathBuf;

const CONTAINERFILE_PATH: &str = "Containerfile";
const TOOLCHAIN_PATH: &str = "rust-toolchain.toml";
const HERMES_BINARY_PATH: &str = "/usr/local/bin/hermes";
const HERMES_WEB_PATH: &str = "/usr/share/hermes/web";
const HERMES_HOME_VALUE: &str = "/var/lib/hermes";
const RUNTIME_WORKDIR: &str = concat!("/", "workspace");
const EXPECTED_STAGE_COUNT: usize = 3;
const SHA256_HEX_CHARS: usize = 64;

const SECRET_KEY_FRAGMENTS: &[&str] = &[
    concat!("TO", "KEN"),
    concat!("SEC", "RET"),
    concat!("PASS", "WORD"),
    concat!("API", "_KEY"),
    concat!("PRIVATE", "_KEY"),
    concat!("CREDEN", "TIAL"),
];

const SECRET_VALUE_MARKERS: &[&str] = &[
    concat!("sk", "-"),
    concat!("ghp", "_"),
    concat!("gho", "_"),
    concat!("xoxb", "-"),
    concat!("xoxp", "-"),
    concat!("BEGIN PRIVATE ", "KEY"),
    concat!("BEGIN OPENSSH PRIVATE ", "KEY"),
    concat!("BEGIN RSA PRIVATE ", "KEY"),
];

#[derive(Clone, Debug, Eq, PartialEq)]
struct Instruction {
    keyword: String,
    arguments: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Stage {
    name: String,
    base_image: String,
    is_stage_reference: bool,
    instructions: Vec<Instruction>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Containerfile {
    instructions: Vec<Instruction>,
    stages: Vec<Stage>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct FromSpec {
    image: String,
    alias: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct UserSpec {
    user: String,
    group: Option<String>,
}

#[test]
fn containerfile_packaging_contract_is_deterministic() -> Result<(), Box<dyn Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let containerfile_source = fs::read_to_string(root.join(CONTAINERFILE_PATH))?;
    let toolchain_source = fs::read_to_string(root.join(TOOLCHAIN_PATH))?;

    let first = parse_containerfile(&containerfile_source)?;
    let second = parse_containerfile(&containerfile_source)?;
    assert_eq!(
        first, second,
        "Containerfile parsing must be deterministic across repeated evaluations"
    );

    let channel = parse_toolchain_channel(&toolchain_source)?;
    let channel_again = parse_toolchain_channel(&toolchain_source)?;
    assert_eq!(
        channel, channel_again,
        "rust-toolchain.toml parsing must be deterministic across repeated evaluations"
    );

    assert_three_stage_architecture(&first)?;
    assert_from_images_are_digest_pinned(&first)?;
    assert_rust_builder_contract(&first, &channel)?;
    assert_web_builder_contract(&first)?;
    assert_runtime_contract(&first)?;
    assert_no_secret_material(&containerfile_source, &first);

    Ok(())
}

fn parse_instructions(source: &str) -> Vec<Instruction> {
    let mut instructions = Vec::new();
    let mut logical = String::new();
    for line in source.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(prefix) = trimmed.strip_suffix('\\') {
            logical.push_str(prefix.trim_end());
            logical.push(' ');
        } else {
            logical.push_str(trimmed);
            append_instruction(&logical, &mut instructions);
            logical.clear();
        }
    }
    append_instruction(&logical, &mut instructions);
    instructions
}

fn append_instruction(logical: &str, instructions: &mut Vec<Instruction>) {
    let trimmed = logical.trim();
    if trimmed.is_empty() {
        return;
    }
    let (keyword, arguments) = match trimmed.find(|character: char| character.is_whitespace()) {
        Some(index) => (&trimmed[..index], trimmed[index..].trim()),
        None => (trimmed, ""),
    };
    instructions.push(Instruction {
        keyword: keyword.to_ascii_uppercase(),
        arguments: arguments.to_owned(),
    });
}

fn parse_containerfile(source: &str) -> Result<Containerfile, Box<dyn Error>> {
    let instructions = parse_instructions(source);
    let mut stages: Vec<Stage> = Vec::new();
    let mut known_aliases = BTreeSet::new();

    for instruction in &instructions {
        if instruction.keyword != "FROM" {
            if let Some(stage) = stages.last_mut() {
                stage.instructions.push(instruction.clone());
            }
            continue;
        }

        let FromSpec { image, alias } = parse_from(&instruction.arguments)?;
        let Some(alias) = alias else {
            return Err("every FROM instruction must define an AS stage alias".into());
        };
        assert!(
            is_valid_stage_alias(&alias),
            "stage alias {alias:?} must contain only letters, digits, dots, dashes, or underscores"
        );
        let alias_key = alias.to_ascii_lowercase();
        let is_stage_reference = known_aliases.contains(&image.to_ascii_lowercase());
        assert!(
            known_aliases.insert(alias_key),
            "stage alias {alias:?} must be unique"
        );
        stages.push(Stage {
            name: alias,
            base_image: image,
            is_stage_reference,
            instructions: Vec::new(),
        });
    }

    assert_ne!(stages.len(), 0, "Containerfile must define a build stage");
    Ok(Containerfile {
        instructions,
        stages,
    })
}

fn parse_from(arguments: &str) -> Result<FromSpec, Box<dyn Error>> {
    let mut tokens = arguments.split_whitespace();
    let mut image = None;
    for token in tokens.by_ref() {
        if token.starts_with("--") {
            continue;
        }
        image = Some(token);
        break;
    }
    let Some(image) = image else {
        return Err("FROM requires an image reference".into());
    };

    let mut alias = None;
    if let Some(token) = tokens.next() {
        assert!(
            token.eq_ignore_ascii_case("AS"),
            "FROM image {image:?} has unexpected token {token:?} before the stage alias"
        );
        let Some(value) = tokens.next() else {
            return Err(format!("FROM image {image:?} is missing its stage alias").into());
        };
        assert!(
            tokens.next().is_none(),
            "FROM image {image:?} has content after its stage alias"
        );
        alias = Some(value.to_owned());
    }

    Ok(FromSpec {
        image: image.to_owned(),
        alias,
    })
}

fn is_valid_stage_alias(alias: &str) -> bool {
    !alias.is_empty()
        && alias.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')
        })
}

fn assert_three_stage_architecture(containerfile: &Containerfile) -> Result<(), Box<dyn Error>> {
    let external_stage_count = containerfile
        .stages
        .iter()
        .filter(|stage| !stage.is_stage_reference)
        .count();
    assert_eq!(
        external_stage_count, EXPECTED_STAGE_COUNT,
        "the documented build must use exactly {EXPECTED_STAGE_COUNT} external stages"
    );
    assert_eq!(
        containerfile.stages.len(),
        EXPECTED_STAGE_COUNT,
        "the documented build must define exactly {EXPECTED_STAGE_COUNT} stages"
    );

    let stage_names: BTreeSet<&str> = containerfile
        .stages
        .iter()
        .map(|stage| stage.name.as_str())
        .collect();
    let expected: BTreeSet<&str> = ["builder", "runtime", "web-builder"].into_iter().collect();
    assert_eq!(
        stage_names, expected,
        "stages must be the Rust builder, web builder, and minimal runtime"
    );

    let builder = stage_named(containerfile, "builder")?;
    let web_builder = stage_named(containerfile, "web-builder")?;
    let runtime = stage_named(containerfile, "runtime")?;

    assert_eq!(
        repository_name(&builder.base_image)?,
        "rust",
        "the Rust builder stage must use a Rust base image"
    );
    assert_eq!(
        repository_name(&web_builder.base_image)?,
        "node",
        "the web builder stage must use a Node base image"
    );
    assert_eq!(
        repository_name(&runtime.base_image)?,
        "debian",
        "the runtime stage must use a minimal Debian base image"
    );
    let runtime_tag = tag_from_reference(&runtime.base_image);
    assert!(
        runtime_tag.is_some_and(|tag| tag.contains("slim")),
        "the runtime base image tag must identify a minimal slim image"
    );

    let Some(final_stage) = containerfile.stages.last() else {
        return Err("Containerfile must define a final runtime stage".into());
    };
    assert_eq!(
        final_stage.name, "runtime",
        "the minimal runtime stage must be the final stage"
    );

    Ok(())
}

fn assert_from_images_are_digest_pinned(
    containerfile: &Containerfile,
) -> Result<(), Box<dyn Error>> {
    for stage in containerfile
        .stages
        .iter()
        .filter(|stage| !stage.is_stage_reference)
    {
        assert_image_digest_pinned(&stage.base_image, &stage.name)?;
    }
    Ok(())
}

fn assert_image_digest_pinned(image: &str, stage: &str) -> Result<(), Box<dyn Error>> {
    let Some((reference, digest)) = image.rsplit_once('@') else {
        return Err(
            format!("stage {stage:?} image {image:?} must pin an immutable sha256 digest").into(),
        );
    };
    assert_ne!(
        reference, "",
        "stage {stage:?} image {image:?} must include a repository reference"
    );
    assert!(
        !reference.contains('@'),
        "stage {stage:?} image {image:?} must contain exactly one digest separator"
    );
    let Some(hex) = digest.strip_prefix("sha256:") else {
        return Err(format!("stage {stage:?} image {image:?} must use a sha256 digest").into());
    };
    assert_eq!(
        hex.len(),
        SHA256_HEX_CHARS,
        "stage {stage:?} image {image:?} digest must contain exactly {SHA256_HEX_CHARS} hex characters"
    );
    assert!(
        hex.bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()),
        "stage {stage:?} image {image:?} digest must contain lowercase hex characters"
    );
    if let Some(tag) = tag_from_reference(image) {
        assert_ne!(
            tag, "",
            "stage {stage:?} image {image:?} must not contain an empty tag"
        );
        assert_ne!(
            tag, "latest",
            "stage {stage:?} image {image:?} must not use a floating latest tag"
        );
    }
    Ok(())
}

fn assert_rust_builder_contract(
    containerfile: &Containerfile,
    channel: &str,
) -> Result<(), Box<dyn Error>> {
    let builder = stage_named(containerfile, "builder")?;
    let image_tag = tag_from_reference(&builder.base_image);
    assert!(
        image_tag.is_some_and(|tag| tag_uses_channel(tag, channel)),
        "Rust builder image tag must pin the exact rust-toolchain.toml channel {channel:?}"
    );
    assert!(
        stage_copies_entry(builder, TOOLCHAIN_PATH),
        "Rust builder stage must copy {TOOLCHAIN_PATH} into the build context"
    );

    let Some(tokens) = cargo_build_tokens(builder) else {
        return Err("Rust builder stage must run cargo build".into());
    };
    assert!(
        contains_token(&tokens, "--locked"),
        "cargo build must pass --locked so Cargo.lock is enforced"
    );
    assert!(
        contains_token(&tokens, "--release"),
        "cargo build must produce the release binary"
    );
    assert!(
        contains_sequence(&tokens, &["--bin", "hermes"]),
        "cargo build must select the hermes binary"
    );
    Ok(())
}

fn assert_web_builder_contract(containerfile: &Containerfile) -> Result<(), Box<dyn Error>> {
    let web_builder = stage_named(containerfile, "web-builder")?;
    let mut has_lockfile = false;
    let mut has_clean_install = false;
    let mut ignores_lifecycle_scripts = false;
    let mut has_build = false;

    for instruction in &web_builder.instructions {
        match instruction.keyword.as_str() {
            "COPY" => {
                if instruction_tokens(instruction).contains(&"web/package-lock.json") {
                    has_lockfile = true;
                }
            }
            "RUN" => {
                let tokens = instruction_tokens(instruction);
                if contains_sequence(&tokens, &["npm", "ci"]) {
                    has_clean_install = true;
                    if contains_token(&tokens, "--ignore-scripts") {
                        ignores_lifecycle_scripts = true;
                    }
                }
                if contains_sequence(&tokens, &["npm", "run", "build"]) {
                    has_build = true;
                }
            }
            _ => {}
        }
    }

    assert!(
        has_lockfile,
        "web builder stage must copy the package lockfile for reproducible installs"
    );
    assert!(
        has_clean_install,
        "web builder stage must install dependencies from the lockfile"
    );
    assert!(
        ignores_lifecycle_scripts,
        "web builder stage must disable dependency lifecycle scripts"
    );
    assert!(
        has_build,
        "web builder stage must build the dashboard assets"
    );
    Ok(())
}

fn assert_runtime_contract(containerfile: &Containerfile) -> Result<(), Box<dyn Error>> {
    let builder = stage_named(containerfile, "builder")?;
    let web_builder = stage_named(containerfile, "web-builder")?;
    let runtime = stage_named(containerfile, "runtime")?;

    let users: Vec<&Instruction> = runtime
        .instructions
        .iter()
        .filter(|instruction| instruction.keyword == "USER")
        .collect();
    assert_eq!(
        users.len(),
        1,
        "runtime stage must declare exactly one non-root USER"
    );
    let user = parse_user(users[0].arguments.trim())?;
    assert!(
        !user_is_root(&user),
        "runtime USER must never be root or a numeric zero UID"
    );
    assert!(
        !user_group_is_root(&user),
        "runtime USER must never use root or a numeric zero GID"
    );

    let ownership = user.ownership();
    let mut creates_owned_directories = false;
    for instruction in runtime
        .instructions
        .iter()
        .filter(|instruction| instruction.keyword == "RUN")
    {
        let tokens = instruction_tokens(instruction);
        if contains_token(&tokens, "mkdir")
            && contains_token(&tokens, "chown")
            && contains_token(&tokens, ownership.as_str())
        {
            creates_owned_directories = true;
            break;
        }
    }
    assert!(
        creates_owned_directories,
        "runtime stage must create writable directories owned by the non-root USER"
    );

    assert!(
        runtime_copies_from(runtime, &builder.name, HERMES_BINARY_PATH),
        "runtime stage must copy the hermes binary from the Rust builder to {HERMES_BINARY_PATH}"
    );
    assert!(
        runtime_copies_from(runtime, &web_builder.name, HERMES_WEB_PATH),
        "runtime stage must copy the built dashboard assets from the web builder to {HERMES_WEB_PATH}"
    );

    let entrypoints: Vec<&Instruction> = runtime
        .instructions
        .iter()
        .filter(|instruction| instruction.keyword == "ENTRYPOINT")
        .collect();
    assert_eq!(
        entrypoints.len(),
        1,
        "runtime stage must declare exactly one ENTRYPOINT"
    );
    assert_eq!(
        entrypoints[0].arguments.trim(),
        "[\"/usr/local/bin/hermes\"]",
        "runtime ENTRYPOINT must invoke the copied hermes binary"
    );

    assert!(
        runtime.instructions.iter().any(|instruction| {
            instruction.keyword == "WORKDIR" && instruction.arguments.trim() == RUNTIME_WORKDIR
        }),
        "runtime stage must set a safe working directory"
    );
    let environment = stage_environment(runtime);
    assert!(
        environment
            .iter()
            .any(|entry| entry.0 == "HERMES_HOME" && entry.1 == HERMES_HOME_VALUE),
        "runtime stage must set HERMES_HOME to {HERMES_HOME_VALUE}"
    );
    assert!(
        runtime.instructions.iter().any(|instruction| {
            instruction.keyword == "EXPOSE" && instruction.arguments.trim() == "8642"
        }),
        "runtime stage must expose the gateway port"
    );

    Ok(())
}

fn parse_user(arguments: &str) -> Result<UserSpec, Box<dyn Error>> {
    let mut parts = arguments.split(':');
    let Some(user) = parts.next() else {
        return Err("USER must name a runtime identity".into());
    };
    assert_ne!(user, "", "USER must not contain an empty user component");
    let group = parts.next().map(str::to_owned);
    assert!(
        parts.next().is_none(),
        "USER must contain at most one group separator"
    );
    if let Some(group) = &group {
        assert_ne!(group, "", "USER must not contain an empty group component");
    }
    Ok(UserSpec {
        user: user.to_owned(),
        group,
    })
}

fn user_is_root(user: &UserSpec) -> bool {
    user.user.eq_ignore_ascii_case("root")
        || user
            .user
            .parse::<u32>()
            .is_ok_and(|identifier| identifier == 0)
}

fn user_group_is_root(user: &UserSpec) -> bool {
    user.group.as_ref().is_some_and(|group| {
        group.eq_ignore_ascii_case("root")
            || group.parse::<u32>().is_ok_and(|identifier| identifier == 0)
    })
}

impl UserSpec {
    fn ownership(&self) -> String {
        match &self.group {
            Some(group) => format!("{}:{group}", self.user),
            None => self.user.clone(),
        }
    }
}

fn stage_named<'a>(
    containerfile: &'a Containerfile,
    name: &str,
) -> Result<&'a Stage, Box<dyn Error>> {
    let Some(stage) = containerfile.stages.iter().find(|stage| stage.name == name) else {
        return Err(format!("Containerfile must define a {name:?} stage").into());
    };
    Ok(stage)
}

fn repository_name(image: &str) -> Result<&str, Box<dyn Error>> {
    let reference = reference_without_digest(image);
    let Some(name) = reference.rsplit('/').next() else {
        return Err(format!("image reference {image:?} must include a repository name").into());
    };
    let repository = match name.rsplit_once(':') {
        Some((repository, _)) => repository,
        None => name,
    };
    assert_ne!(
        repository, "",
        "image reference {image:?} must include a non-empty repository name"
    );
    Ok(repository)
}

fn tag_from_reference(image: &str) -> Option<&str> {
    let reference = reference_without_digest(image);
    let name = reference.rsplit('/').next()?;
    name.rsplit_once(':').map(|(_, tag)| tag)
}

fn reference_without_digest(image: &str) -> &str {
    image
        .split_once('@')
        .map_or(image, |(reference, _)| reference)
}

fn tag_uses_channel(tag: &str, channel: &str) -> bool {
    if tag == channel {
        return true;
    }
    tag.strip_prefix(channel)
        .is_some_and(|suffix| suffix.starts_with('-'))
}

fn stage_copies_entry(stage: &Stage, entry: &str) -> bool {
    stage.instructions.iter().any(|instruction| {
        instruction.keyword == "COPY" && instruction_tokens(instruction).contains(&entry)
    })
}

fn cargo_build_tokens(stage: &Stage) -> Option<Vec<&str>> {
    stage.instructions.iter().find_map(|instruction| {
        if instruction.keyword != "RUN" {
            return None;
        }
        let tokens = instruction_tokens(instruction);
        contains_sequence(&tokens, &["cargo", "build"]).then_some(tokens)
    })
}

fn runtime_copies_from(stage: &Stage, source_stage: &str, destination: &str) -> bool {
    stage.instructions.iter().any(|instruction| {
        instruction.keyword == "COPY"
            && copy_from_stage(instruction) == Some(source_stage)
            && copy_destination(instruction) == Some(destination)
    })
}

fn copy_from_stage(instruction: &Instruction) -> Option<&str> {
    instruction_tokens(instruction)
        .into_iter()
        .find_map(|token| token.strip_prefix("--from="))
}

fn copy_destination(instruction: &Instruction) -> Option<&str> {
    instruction_tokens(instruction)
        .into_iter()
        .rfind(|token| !token.starts_with("--"))
}

fn stage_environment(stage: &Stage) -> Vec<(&str, &str)> {
    let mut assignments = Vec::new();
    for instruction in stage
        .instructions
        .iter()
        .filter(|instruction| instruction.keyword == "ENV")
    {
        for token in instruction.arguments.split_whitespace() {
            if let Some((key, value)) = token.split_once('=') {
                assignments.push((key, value));
            }
        }
    }
    assignments
}

fn instruction_tokens(instruction: &Instruction) -> Vec<&str> {
    instruction.arguments.split_whitespace().collect()
}

fn contains_token(tokens: &[&str], expected: &str) -> bool {
    tokens.contains(&expected)
}

fn contains_sequence(tokens: &[&str], expected: &[&str]) -> bool {
    !expected.is_empty()
        && tokens
            .windows(expected.len())
            .any(|window| window == expected)
}

fn assert_no_secret_material(source: &str, containerfile: &Containerfile) {
    for &marker in SECRET_VALUE_MARKERS {
        assert!(
            !source.contains(marker),
            "Containerfile must not contain secret value marker {marker:?}"
        );
    }

    for instruction in &containerfile.instructions {
        if !matches!(instruction.keyword.as_str(), "ENV" | "ARG") {
            continue;
        }
        for token in instruction.arguments.split_whitespace() {
            let Some((key, _)) = token.split_once('=') else {
                continue;
            };
            let normalized = key.to_ascii_uppercase();
            for &fragment in SECRET_KEY_FRAGMENTS {
                assert!(
                    !normalized.contains(fragment),
                    "{} instruction must not assign secret-like key {key:?}",
                    instruction.keyword
                );
            }
        }
    }
}

fn parse_toolchain_channel(source: &str) -> Result<String, Box<dyn Error>> {
    let mut section = String::new();
    let mut channels = Vec::new();
    for line in source.lines() {
        let trimmed = strip_toml_comment(line).trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('[') {
            section = trimmed.to_owned();
            continue;
        }
        if section != "[toolchain]" {
            continue;
        }
        let Some((key, value)) = trimmed.split_once('=') else {
            continue;
        };
        if key.trim() != "channel" {
            continue;
        }
        let value = value.trim();
        let Some(rest) = value.strip_prefix('"') else {
            continue;
        };
        let Some((channel, suffix)) = rest.split_once('"') else {
            continue;
        };
        if suffix.trim().is_empty() {
            channels.push(channel.to_owned());
        }
    }

    assert_eq!(
        channels.len(),
        1,
        "rust-toolchain.toml must declare exactly one toolchain channel"
    );
    let Some(channel) = channels.pop() else {
        return Err("rust-toolchain.toml must declare a toolchain channel".into());
    };
    assert_ne!(channel, "", "rust-toolchain.toml channel must not be empty");
    let parts: Vec<&str> = channel.split('.').collect();
    assert!(
        parts.len() == 3
            && parts
                .iter()
                .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit())),
        "rust-toolchain.toml must pin an exact numeric release channel instead of {channel:?}"
    );
    Ok(channel)
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_string = false;
    for (index, character) in line.char_indices() {
        match character {
            '"' => in_string = !in_string,
            '#' if !in_string => return &line[..index],
            _ => {}
        }
    }
    line
}
