//! Deterministic end-to-end parity tests for bundled and optional skill trees.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::symlink;

use hermes_core::HermesHome;
use hermes_skills::{
    ParsedSkill, SkillManager, SkillSource, build_user_message_injection, lint_skill_dir,
    lint_skill_markdown, parse_skill_markdown, render_skill_markdown,
};
use tempfile::TempDir;

type TestResult = Result<(), Box<dyn Error>>;

const BUNDLED_EXPECTED: usize = 43;
const OPTIONAL_EXPECTED: usize = 142;
const TOTAL_EXPECTED: usize = BUNDLED_EXPECTED + OPTIONAL_EXPECTED;
const SECRET_LITERAL_CODE: &str = "SKILL_SECRET_LITERAL";

// Optional trees that ship reference assets beyond the per-file install
// budget. A full-tree install of these is refused by design, so the
// roundtrip pins that refusal and stages each verbatim `SKILL.md` on its
// own to keep every skill inside the install/load/render/injection
// lifecycle.
const OVERSIZED_TREE_SKILLS: &[&str] = &["pytorch-fsdp", "unsloth", "unbroker"];

// Documentation examples that quote credential-shaped strings are the only
// skills permitted to receive a literal-secret diagnostic from the scanner.
const EXPECTED_SECRET_EXAMPLE_SKILLS: &[&str] = &[
    "hermes-agent",
    "tldraw-offline",
    "comfyui",
    "rest-graphql-debug",
    "mcp-oauth-remote-gateway",
    "chroma",
    "serving-llms-vllm",
    "torchtitan",
    "dspy",
    "peft",
    "modal",
    "saelens",
    "lambda-labs",
    "parallel-cli",
    "agentmail",
    "actual-setup",
    "pinggy-tunnel",
    "docker-management",
    "jupyter-notebook",
    "openhands",
    "blackbox",
    "gif-search",
    "fitness-nutrition",
    "1password",
    "godmode",
    "oss-forensics",
    "siyuan",
    "here-now",
    "canvas",
    "page-agent",
    "blocked-page-recovery",
    "scrapling",
];

#[derive(Debug, Clone, PartialEq, Eq)]
struct DiskSkill {
    dir: PathBuf,
    relative_dir: PathBuf,
    raw: String,
    parsed: ParsedSkill,
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn profile_home(root: PathBuf) -> Result<HermesHome, Box<dyn Error>> {
    Ok(HermesHome::new(root, "default")?)
}

fn sorted_entries(dir: &Path) -> Result<Vec<fs::DirEntry>, Box<dyn Error>> {
    let mut entries = fs::read_dir(dir)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(fs::DirEntry::file_name);
    Ok(entries)
}

fn collect_regular_files(root: &Path, dir: &Path, files: &mut Vec<PathBuf>) -> TestResult {
    for entry in sorted_entries(dir)? {
        let path = entry.path();
        let file_type = entry.file_type()?;
        assert!(
            !file_type.is_symlink(),
            "symbolic link inside {}: {}",
            root.display(),
            path.display()
        );
        if file_type.is_dir() {
            collect_regular_files(root, &path, files)?;
        } else if file_type.is_file() {
            files.push(path);
        } else {
            return Err(format!(
                "non-regular entry inside {}: {}",
                root.display(),
                path.display()
            )
            .into());
        }
    }
    Ok(())
}

fn scan_tree(root: &Path) -> Result<Vec<DiskSkill>, Box<dyn Error>> {
    let metadata = fs::symlink_metadata(root)?;
    assert!(
        metadata.is_dir(),
        "skill root is not a directory: {}",
        root.display()
    );
    assert!(
        !metadata.file_type().is_symlink(),
        "skill root is a symbolic link: {}",
        root.display()
    );

    let mut files = Vec::new();
    collect_regular_files(root, root, &mut files)?;

    let mut skills = Vec::new();
    for path in files {
        if path.file_name().and_then(|name| name.to_str()) != Some("SKILL.md") {
            continue;
        }
        let raw = String::from_utf8(fs::read(&path)?)?;
        let parsed = parse_skill_markdown(&raw)?;
        let dir = path
            .parent()
            .ok_or_else(|| format!("SKILL.md has no parent: {}", path.display()))?
            .to_path_buf();
        let relative_dir = dir.strip_prefix(root)?.to_path_buf();
        skills.push(DiskSkill {
            dir,
            relative_dir,
            raw,
            parsed,
        });
    }
    skills.sort_by_key(|skill| skill.relative_dir.clone());
    Ok(skills)
}

fn skill_names(skills: &[DiskSkill]) -> BTreeSet<String> {
    skills
        .iter()
        .map(|skill| skill.parsed.frontmatter.name.clone())
        .collect()
}

fn record_names(records: &[hermes_skills::SkillRecord]) -> BTreeSet<String> {
    records.iter().map(|record| record.name.clone()).collect()
}

fn combined_roots(repo: &Path) -> [(SkillSource, PathBuf); 2] {
    [
        (SkillSource::Bundled, repo.join("skills")),
        (SkillSource::Optional, repo.join("optional-skills")),
    ]
}

fn fresh_manager(
    temp: &TempDir,
    label: &str,
    roots: Vec<(SkillSource, PathBuf)>,
) -> Result<SkillManager, Box<dyn Error>> {
    let home = profile_home(temp.path().join(label))?;
    Ok(SkillManager::new(&home, roots))
}

fn assert_catalog_matches(manager: &SkillManager, expected: usize) -> TestResult {
    let index = manager.render_catalog_index(expected)?;
    let header = format!("## Skills ({expected})");
    assert_eq!(index.lines().next(), Some(header.as_str()));
    let entries = index.lines().filter(|line| line.starts_with("- ")).count();
    assert_eq!(entries, expected);
    assert!(!index.lines().any(|line| line.starts_with("... and ")));
    Ok(())
}

fn assert_tree_equal(source: &Path, target: &Path) -> TestResult {
    let mut source_files = Vec::new();
    collect_regular_files(source, source, &mut source_files)?;
    let mut target_files = Vec::new();
    collect_regular_files(target, target, &mut target_files)?;

    let mut source_map = BTreeMap::new();
    for path in &source_files {
        source_map.insert(path.strip_prefix(source)?.to_path_buf(), fs::read(path)?);
    }
    let mut target_map = BTreeMap::new();
    for path in &target_files {
        target_map.insert(path.strip_prefix(target)?.to_path_buf(), fs::read(path)?);
    }

    assert_eq!(
        source_map,
        target_map,
        "installed tree differs from {}",
        source.display()
    );
    Ok(())
}

#[test]
fn discovery_and_catalog_counts_match_every_disk_skill() -> TestResult {
    let repo = repo_root();
    let bundled_root = repo.join("skills");
    let optional_root = repo.join("optional-skills");
    let bundled = scan_tree(&bundled_root)?;
    let optional = scan_tree(&optional_root)?;

    assert_eq!(bundled.len(), BUNDLED_EXPECTED);
    assert_eq!(optional.len(), OPTIONAL_EXPECTED);

    let bundled_names = skill_names(&bundled);
    let optional_names = skill_names(&optional);
    assert_eq!(bundled_names.len(), BUNDLED_EXPECTED);
    assert_eq!(optional_names.len(), OPTIONAL_EXPECTED);
    assert!(bundled_names.is_disjoint(&optional_names));

    let temp = TempDir::new()?;

    let bundled_manager = fresh_manager(
        &temp,
        "bundled",
        vec![(SkillSource::Bundled, bundled_root.clone())],
    )?;
    let bundled_records = bundled_manager.discover()?;
    assert_eq!(bundled_records.len(), BUNDLED_EXPECTED);
    assert_eq!(record_names(&bundled_records), bundled_names);
    assert!(
        bundled_records
            .iter()
            .all(|record| record.source == SkillSource::Bundled)
    );
    assert_catalog_matches(&bundled_manager, BUNDLED_EXPECTED)?;

    let optional_manager = fresh_manager(
        &temp,
        "optional",
        vec![(SkillSource::Optional, optional_root.clone())],
    )?;
    let optional_records = optional_manager.discover()?;
    assert_eq!(optional_records.len(), OPTIONAL_EXPECTED);
    assert_eq!(record_names(&optional_records), optional_names);
    assert!(
        optional_records
            .iter()
            .all(|record| record.source == SkillSource::Optional)
    );
    assert_catalog_matches(&optional_manager, OPTIONAL_EXPECTED)?;

    let combined = fresh_manager(&temp, "combined", combined_roots(&repo).to_vec())?;
    let combined_records = combined.discover()?;
    assert_eq!(combined_records.len(), TOTAL_EXPECTED);

    let mut expected_sources = BTreeMap::new();
    for name in &bundled_names {
        expected_sources.insert(name.clone(), SkillSource::Bundled);
    }
    for name in &optional_names {
        expected_sources.insert(name.clone(), SkillSource::Optional);
    }
    for record in &combined_records {
        let expected = expected_sources
            .get(&record.name)
            .ok_or_else(|| format!("unexpected discovered skill: {}", record.name))?;
        assert_eq!(record.source, *expected, "wrong source for {}", record.name);
    }
    assert_catalog_matches(&combined, TOTAL_EXPECTED)?;

    Ok(())
}

#[test]
fn frontmatter_contract_and_digests_are_deterministic() -> TestResult {
    let repo = repo_root();
    let roots = combined_roots(&repo);
    let mut all_skills = Vec::new();

    for (_, root) in &roots {
        let skills = scan_tree(root)?;
        let names = skill_names(&skills);
        assert_eq!(
            names.len(),
            skills.len(),
            "duplicate name in {}",
            root.display()
        );
        for skill in &skills {
            let frontmatter = &skill.parsed.frontmatter;
            assert_ne!(frontmatter.name.trim(), "");
            assert_ne!(frontmatter.description.trim(), "");
            assert_ne!(skill.parsed.body.trim(), "");
            assert_eq!(skill.parsed.content_sha256.len(), 64);
            assert!(
                skill
                    .parsed
                    .content_sha256
                    .chars()
                    .all(|ch| ch.is_ascii_hexdigit())
            );
            let reparsed = parse_skill_markdown(&skill.raw)?;
            assert_eq!(reparsed, skill.parsed);
        }
        all_skills.extend(skills);
    }
    assert_eq!(all_skills.len(), TOTAL_EXPECTED);

    let first_scan = scan_tree(&roots[0].1)?;
    let first_optional = scan_tree(&roots[1].1)?;
    let second_scan = scan_tree(&roots[0].1)?;
    let second_optional = scan_tree(&roots[1].1)?;
    assert_eq!(first_scan, second_scan);
    assert_eq!(first_optional, second_optional);
    assert_eq!(all_skills.len(), first_scan.len() + first_optional.len());

    let temp = TempDir::new()?;
    let first_manager = fresh_manager(&temp, "first", roots.to_vec())?;
    let second_manager = fresh_manager(&temp, "second", roots.to_vec())?;

    let first_records = first_manager.discover()?;
    let second_records = second_manager.discover()?;
    assert_eq!(first_records, second_records);
    assert_eq!(
        first_manager.export_catalog_json()?,
        second_manager.export_catalog_json()?
    );
    assert_eq!(
        first_manager.render_catalog_index(TOTAL_EXPECTED)?,
        second_manager.render_catalog_index(TOTAL_EXPECTED)?
    );

    let ordered: Vec<&str> = first_records
        .iter()
        .map(|record| record.name.as_str())
        .collect();
    let mut sorted = ordered.clone();
    sorted.sort_unstable();
    assert_eq!(ordered, sorted);

    let digests: BTreeMap<String, String> = all_skills
        .iter()
        .map(|skill| {
            (
                skill.parsed.frontmatter.name.clone(),
                skill.parsed.content_sha256.clone(),
            )
        })
        .collect();
    for record in &first_records {
        let expected = digests
            .get(&record.name)
            .ok_or_else(|| format!("missing disk digest for {}", record.name))?;
        assert_eq!(&record.content_sha256, expected);
        assert_ne!(record.description.trim(), "");
    }

    Ok(())
}

#[test]
fn install_load_and_render_roundtrip_preserve_content() -> TestResult {
    let repo = repo_root();
    let bundled_root = repo.join("skills");
    let optional_root = repo.join("optional-skills");
    let bundled = scan_tree(&bundled_root)?;
    let optional = scan_tree(&optional_root)?;
    let mut expected_names = skill_names(&bundled);
    expected_names.extend(skill_names(&optional));

    let temp = TempDir::new()?;
    let home = profile_home(temp.path().join("profile"))?;
    let manager = SkillManager::new(&home, Vec::new());

    // Names are unique across both roots and every install lands under
    // `<skills>/<category-or-custom>/<name>/`, so all skills coexist in one
    // profile home without collisions.
    let mut installed = Vec::new();
    for skill in bundled.iter().chain(optional.iter()) {
        let name = skill.parsed.frontmatter.name.as_str();
        let tree_root = if OVERSIZED_TREE_SKILLS.contains(&name) {
            assert!(
                manager.install_from_dir(&skill.dir).is_err(),
                "full-tree install must be refused for {name}"
            );
            assert!(
                manager.get(name)?.is_none(),
                "refused install left a skill behind for {name}"
            );
            let staged = temp.path().join("staged-docs").join(name);
            fs::create_dir_all(&staged)?;
            fs::copy(skill.dir.join("SKILL.md"), staged.join("SKILL.md"))?;
            staged
        } else {
            skill.dir.clone()
        };
        let record = manager.install_from_dir(&tree_root)?;
        assert_eq!(record.name, name);
        assert_eq!(record.source, SkillSource::UserHome);
        installed.push((skill, tree_root));
    }
    assert_eq!(installed.len(), TOTAL_EXPECTED);

    manager.reload();
    let records = manager.discover()?;
    assert_eq!(records.len(), TOTAL_EXPECTED);
    assert_eq!(record_names(&records), expected_names);
    let skills_root = home.skills_dir().canonicalize()?;

    for (skill, tree_root) in &installed {
        let name = skill.parsed.frontmatter.name.as_str();
        let (record, body) = manager
            .get(name)?
            .ok_or_else(|| format!("installed skill is not loadable: {name}"))?;
        assert_eq!(record.name, name);
        assert_eq!(record.source, SkillSource::UserHome);
        assert_eq!(record.content_sha256, skill.parsed.content_sha256);
        assert_eq!(body, skill.parsed.body);

        let injection = build_user_message_injection(&record, &body, "parity probe");
        assert_eq!(injection.skill_name, name);
        let expected_message =
            format!("<skill_context name=\"{name}\">\n{body}\n</skill_context>\n\nparity probe");
        assert_eq!(injection.rendered_user_message, expected_message);

        let installed_dir = record.path.parent().ok_or_else(|| {
            format!(
                "installed SKILL.md has no parent: {}",
                record.path.display()
            )
        })?;
        // Every installed file, SKILL.md included, is byte-for-byte
        // identical to its source tree.
        assert_tree_equal(tree_root, installed_dir)?;
        assert_eq!(
            fs::read(&record.path)?.as_slice(),
            skill.raw.as_bytes(),
            "installed SKILL.md differs from the source document for {name}"
        );
        assert!(record.path.canonicalize()?.starts_with(&skills_root));

        // Rendering canonicalizes the typed schema fields plus the exact
        // markdown body: repeated renders are byte-identical and reparse
        // to the same document, while non-schema frontmatter keys such as
        // `license` or `platforms` are not preserved.
        let rendered_first = render_skill_markdown(&skill.parsed.frontmatter, &body)?;
        let rendered_second = render_skill_markdown(&skill.parsed.frontmatter, &body)?;
        assert_eq!(
            rendered_first, rendered_second,
            "unstable render for {name}"
        );
        let reparsed = parse_skill_markdown(&rendered_first)?;
        assert_eq!(reparsed.frontmatter, skill.parsed.frontmatter);
        assert_eq!(reparsed.body, body);
    }

    assert_catalog_matches(&manager, TOTAL_EXPECTED)?;

    #[cfg(unix)]
    {
        let probe_root = temp.path().join("traversal-source");
        fs::create_dir_all(&probe_root)?;
        fs::write(
            probe_root.join("SKILL.md"),
            "---\nname: traversal-probe\ndescription: Probe install confinement.\n---\nBody.\n",
        )?;
        let outside = temp.path().join("outside.txt");
        fs::write(&outside, "outside")?;
        symlink(&outside, probe_root.join("leak.txt"))?;
        assert!(manager.install_from_dir(&probe_root).is_err());
        assert!(manager.get("traversal-probe")?.is_none());
        assert!(
            !home
                .skills_dir()
                .join("custom")
                .join("traversal-probe")
                .exists()
        );
    }

    Ok(())
}

#[test]
fn security_scan_is_deterministic_and_flags_exactly_documented_examples() -> TestResult {
    let repo = repo_root();
    let expected: BTreeSet<String> = EXPECTED_SECRET_EXAMPLE_SKILLS
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    let mut total = 0;
    let mut markdown_flagged = BTreeSet::new();
    let mut directory_flagged = BTreeSet::new();

    for (_, root) in combined_roots(&repo) {
        for skill in scan_tree(&root)? {
            total += 1;
            let name = skill.parsed.frontmatter.name.clone();

            let markdown_first = lint_skill_markdown(&skill.raw);
            let markdown_second = lint_skill_markdown(&skill.raw);
            assert_eq!(
                markdown_first, markdown_second,
                "unstable document scan for {name}"
            );
            for finding in &markdown_first.findings {
                assert_eq!(
                    finding.code.as_str(),
                    SECRET_LITERAL_CODE,
                    "{name}: {}",
                    finding.message
                );
            }

            let directory_first = lint_skill_dir(&skill.dir)?;
            let directory_second = lint_skill_dir(&skill.dir)?;
            assert_eq!(
                directory_first, directory_second,
                "unstable directory scan for {name}"
            );
            // No tree carries symlink or depth diagnostics, so the
            // directory scan must reduce to the document scan of its
            // SKILL.md.
            assert_eq!(
                directory_first, markdown_first,
                "document and directory scans disagree for {name}"
            );

            if !markdown_first.findings.is_empty() {
                markdown_flagged.insert(name.clone());
            }
            if !directory_first.findings.is_empty() {
                directory_flagged.insert(name);
            }
        }
    }

    assert_eq!(total, TOTAL_EXPECTED);
    assert_eq!(
        markdown_flagged, expected,
        "document scan did not flag exactly the documented example skills"
    );
    assert_eq!(
        directory_flagged, expected,
        "directory scan did not flag exactly the documented example skills"
    );

    Ok(())
}

/// The bundled p5.js skill ships an external executable dependency. Its CDN tag must carry
/// subresource integrity and `crossorigin="anonymous"`, or the browser executes bytes the
/// repository never pinned.
#[test]
fn p5js_cdn_script_carries_subresource_integrity() -> TestResult {
    const PREFIX: &str = "https://cdnjs.cloudflare.com/ajax/libs/p5.js/1.11.3/p5.min.js";
    const SRI: &str = "sha512-I0Pwwz3PPNQkWes+rcSoQqikKFfRmTfGQrcNzZbm8ALaUyJuFdyRinl805shE8xT6iEWsWgvRxdXb3yhQNXKoA==";
    let expected =
        format!("<script src=\"{PREFIX}\" integrity=\"{SRI}\" crossorigin=\"anonymous\"></script>");
    let root = repo_root().join("skills").join("creative").join("p5js");
    for path in [
        root.join("SKILL.md"),
        root.join("templates").join("viewer.html"),
    ] {
        let source = fs::read_to_string(&path)?;
        assert!(
            source.contains(&expected),
            "{}: the pinned p5.js CDN tag lost its integrity or crossorigin attribute",
            path.display()
        );
        assert_eq!(
            source.matches(PREFIX).count(),
            1,
            "{}: every p5.js CDN reference must carry the pinned attributes",
            path.display()
        );
    }
    Ok(())
}
