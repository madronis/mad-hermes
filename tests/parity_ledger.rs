#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

//! Validates the checked-in parity inventory ledger against the workspace tree.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

const LEDGER_PATH: &str = "docs/parity/inventory_ledger.json";
const SCHEMA_VERSION: u32 = 1;
const UPSTREAM_REPO: &str = "NousResearch/hermes-agent";
const UPSTREAM_SHA_CHARS: usize = 40;
const MAX_UPSTREAM_PATH_BYTES: usize = 1024;
const PARITY_TABLE_HEADER: &str = "| Upstream feature | Rust location | Status | Test / evidence |";
const PARITY_INVENTORY_HEADING: &str = "## Script-derived upstream inventory";
const SYNC_STATE_TOML: &str = "SYNC_STATE.toml";
const GATEWAY_CARGO_TOML: &str = "crates/hermes-gateway/Cargo.toml";
const GATEWAY_SERVER_SOURCE: &str = "crates/hermes-gateway/src/server.rs";
const GATEWAY_ADAPTERS_SOURCE: &str = "crates/hermes-gateway/src/adapters.rs";
const GATEWAY_PLATFORM_WEBHOOKS_TEST: &str = "crates/hermes-gateway/tests/platform_webhooks.rs";
const PLATFORMS_LIB_SOURCE: &str = "crates/hermes-platforms/src/lib.rs";
const CORE_NATIVE_GATEWAY_PLATFORMS: &[&str] =
    &["whatsapp", "msgraph", "matrix", "mattermost", "signal"];
const RELAY_GATEWAY_PLATFORMS: &[&str] = &[
    "google_chat",
    "line",
    "bluebubbles",
    "ntfy",
    "dingtalk",
    "feishu",
    "wecom",
    "weixin",
    "qq",
    "sms",
    "email",
    "irc",
    "simplex",
    "home_assistant",
];
const BUILTIN_GATEWAY_PLATFORMS: &[&str] = &["telegram", "discord", "slack", "webhook"];
const TABLE_DRIVEN_WEBHOOK_TEST: &str =
    "async fn additional_platform_native_webhooks_dispatch_and_deduplicate";
const EMAIL_FAIL_CLOSED_WEBHOOK_TEST: &str =
    "async fn email_webhook_fails_closed_without_trust_from_header_opt_in";
const HOME_ASSISTANT_SHARED_WEBHOOK_TEST: &str =
    "async fn home_assistant_webhooks_are_shared_and_isolated_per_entity";

const ALLOWED_RUST_CRATES: &[&str] = &[
    "hermes",
    "hermes-agent",
    "hermes-browser",
    "hermes-core",
    "hermes-cron",
    "hermes-ecosystem",
    "hermes-gateway",
    "hermes-media",
    "hermes-platforms",
    "hermes-providers",
    "hermes-sandbox",
    "hermes-security",
    "hermes-skills",
    "hermes-storage",
    "hermes-terminal",
    "hermes-tools",
    "hermes-tui",
    "none",
];

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
enum Category {
    Core,
    Security,
    Storage,
    Providers,
    Agent,
    Tools,
    Gateway,
    Platform,
    Tui,
    Browser,
    Media,
    Ecosystem,
    Sandbox,
    Cli,
    Excluded,
}

impl Category {
    fn as_str(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::Security => "security",
            Self::Storage => "storage",
            Self::Providers => "providers",
            Self::Agent => "agent",
            Self::Tools => "tools",
            Self::Gateway => "gateway",
            Self::Platform => "platform",
            Self::Tui => "tui",
            Self::Browser => "browser",
            Self::Media => "media",
            Self::Ecosystem => "ecosystem",
            Self::Sandbox => "sandbox",
            Self::Cli => "cli",
            Self::Excluded => "excluded",
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
enum Disposition {
    VerifiedBinary,
    LibraryTestedOnly,
    Diverged,
    Todo,
    OutOfScope,
}

impl Disposition {
    fn as_str(self) -> &'static str {
        match self {
            Self::VerifiedBinary => "verified_binary",
            Self::LibraryTestedOnly => "library_tested_only",
            Self::Diverged => "diverged",
            Self::Todo => "todo",
            Self::OutOfScope => "out_of_scope",
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct InventoryLedger {
    schema_version: u32,
    upstream_repo: String,
    upstream_commit: String,
    items: Vec<InventoryItem>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct InventoryItem {
    id: String,
    category: Category,
    upstream_paths: Vec<String>,
    rust_crate: String,
    entrypoint: String,
    disposition: Disposition,
    reason: String,
    golden_fixtures: Vec<String>,
    test_targets: Vec<String>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
struct LedgerSummary {
    schema_version: u32,
    upstream_repo: String,
    upstream_commit: String,
    total_items: usize,
    platform_items: usize,
    subsystem_items: usize,
    golden_fixture_references: usize,
    test_target_references: usize,
    by_category: BTreeMap<String, usize>,
    by_disposition: BTreeMap<String, usize>,
}

#[test]
fn inventory_ledger_matches_contract_and_tree() -> Result<(), Box<dyn Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let first = evaluate_ledger(&root)?;
    let second = evaluate_ledger(&root)?;
    assert_eq!(
        first, second,
        "inventory ledger round-trip and summary counts must be byte-identical across evaluations"
    );
    assert!(first.contains("\"schema_version\": 1"));
    Ok(())
}

fn evaluate_ledger(root: &Path) -> Result<String, Box<dyn Error>> {
    let ledger_path = root.join(LEDGER_PATH);
    let raw = fs::read_to_string(&ledger_path)?;
    let ledger: InventoryLedger = serde_json::from_str(&raw)?;
    validate_ledger(root, &ledger)?;

    let serialized = serde_json::to_string_pretty(&ledger)?;
    let round_tripped: InventoryLedger = serde_json::from_str(&serialized)?;
    let serialized_again = serde_json::to_string_pretty(&round_tripped)?;
    assert_eq!(
        serialized, serialized_again,
        "ledger JSON round-trip must be byte-identical"
    );

    let summary = build_summary(&ledger);
    let summary_first = serde_json::to_string(&summary)?;
    let summary_second = serde_json::to_string(&summary)?;
    assert_eq!(
        summary_first, summary_second,
        "ledger summary counts must be byte-identical across evaluations"
    );

    Ok(format!("{serialized}\n{summary_first}"))
}

fn build_summary(ledger: &InventoryLedger) -> LedgerSummary {
    let mut by_category = BTreeMap::new();
    let mut by_disposition = BTreeMap::new();
    for item in &ledger.items {
        *by_category
            .entry(item.category.as_str().to_owned())
            .or_insert(0) += 1;
        *by_disposition
            .entry(item.disposition.as_str().to_owned())
            .or_insert(0) += 1;
    }
    LedgerSummary {
        schema_version: ledger.schema_version,
        upstream_repo: ledger.upstream_repo.clone(),
        upstream_commit: ledger.upstream_commit.clone(),
        total_items: ledger.items.len(),
        platform_items: ledger
            .items
            .iter()
            .filter(|item| item.id.starts_with("platform-"))
            .count(),
        subsystem_items: ledger
            .items
            .iter()
            .filter(|item| item.id.starts_with("subsystem-"))
            .count(),
        golden_fixture_references: ledger
            .items
            .iter()
            .map(|item| item.golden_fixtures.len())
            .sum(),
        test_target_references: ledger
            .items
            .iter()
            .map(|item| item.test_targets.len())
            .sum(),
        by_category,
        by_disposition,
    }
}

fn validate_ledger(root: &Path, ledger: &InventoryLedger) -> Result<(), Box<dyn Error>> {
    assert_eq!(
        ledger.schema_version, SCHEMA_VERSION,
        "ledger schema_version must be {SCHEMA_VERSION}"
    );
    assert_eq!(
        ledger.upstream_repo, UPSTREAM_REPO,
        "ledger upstream_repo must be {UPSTREAM_REPO}"
    );
    assert!(
        is_commit_sha(&ledger.upstream_commit),
        "ledger upstream_commit must be a 40-character lowercase hex SHA"
    );
    let sync_commit = read_sync_state_commit(root);
    let sync_toml_commit = read_sync_state_toml_commit(root);
    assert_eq!(
        ledger.upstream_commit, sync_commit,
        "ledger upstream_commit must match the exact 40-hex SHA recorded in SYNC_STATE"
    );
    assert_eq!(
        ledger.upstream_commit, sync_toml_commit,
        "ledger upstream_commit must match the commit_sha recorded in {SYNC_STATE_TOML}"
    );
    assert_eq!(
        sync_commit, sync_toml_commit,
        "SYNC_STATE and {SYNC_STATE_TOML} must record the same upstream commit"
    );

    validate_items(root, &ledger.items)?;
    validate_coverage(root, &ledger.items)?;
    validate_fixture_tree_coverage(root, &ledger.items)?;
    validate_gateway_platform_classification(root, &ledger.items)?;
    Ok(())
}

fn validate_items(root: &Path, items: &[InventoryItem]) -> Result<(), Box<dyn Error>> {
    assert!(!items.is_empty(), "ledger must contain inventory items");
    let mut seen = BTreeSet::new();
    let mut previous: Option<&str> = None;
    for item in items {
        assert!(
            is_kebab_case(&item.id),
            "item id {:?} must be a non-empty kebab-case identifier",
            item.id
        );
        assert!(
            item.id.starts_with("platform-") || item.id.starts_with("subsystem-"),
            "item id {} must start with platform- or subsystem-",
            item.id
        );
        assert!(
            seen.insert(item.id.as_str()),
            "item id {} must be unique",
            item.id
        );
        if let Some(previous_id) = previous {
            assert!(
                previous_id < item.id.as_str(),
                "items must be sorted lexicographically: {previous_id:?} must precede {:?}",
                item.id
            );
        }
        previous = Some(item.id.as_str());

        assert!(
            ALLOWED_RUST_CRATES.contains(&item.rust_crate.as_str()),
            "item {} has unknown rust_crate {:?}",
            item.id,
            item.rust_crate
        );
        validate_upstream_paths(&item.upstream_paths, &item.id);
        validate_entrypoint(item);
        assert!(
            !item.reason.trim().is_empty() && item.reason.trim() == item.reason,
            "item {} reason must be non-empty and trimmed",
            item.id
        );
        assert!(
            !item.reason.chars().any(char::is_control),
            "item {} reason must not contain control characters",
            item.id
        );
        validate_golden_fixtures(root, &item.golden_fixtures, &item.id);
        validate_test_targets(root, &item.test_targets, &item.id)?;
    }
    Ok(())
}

fn validate_upstream_paths(paths: &[String], id: &str) {
    assert!(
        !paths.is_empty(),
        "item {id} upstream_paths must not be empty"
    );
    assert!(
        is_sorted_unique(paths),
        "item {id} upstream_paths must be sorted and unique"
    );
    for path in paths {
        assert!(
            is_safe_upstream_path(path),
            "item {id} upstream path {path:?} must be a safe relative path without '..' or a leading '/'"
        );
    }
}

fn validate_entrypoint(item: &InventoryItem) {
    assert!(
        !item.entrypoint.is_empty() && item.entrypoint.trim() == item.entrypoint,
        "item {} entrypoint must be non-empty and trimmed",
        item.id
    );
    match item.disposition {
        Disposition::VerifiedBinary => {
            assert!(
                !item.test_targets.is_empty(),
                "verified_binary item {} must list at least one test target",
                item.id
            );
            assert!(
                !matches!(item.entrypoint.as_str(), "library-only" | "none"),
                "verified_binary item {} must have a concrete entrypoint, not {:?}",
                item.id,
                item.entrypoint
            );
        }
        Disposition::LibraryTestedOnly => {
            assert_eq!(
                item.entrypoint, "library-only",
                "library_tested_only item {} must use the library-only entrypoint",
                item.id
            );
        }
        Disposition::Diverged => {
            assert!(
                !matches!(item.entrypoint.as_str(), "library-only" | "none"),
                "diverged item {} must name a concrete entrypoint",
                item.id
            );
        }
        Disposition::Todo | Disposition::OutOfScope => {}
    }
}

fn validate_golden_fixtures(root: &Path, fixtures: &[String], id: &str) {
    assert!(
        is_sorted_unique(fixtures),
        "item {id} golden_fixtures must be sorted and unique"
    );
    let fixture_root = root.join("tests").join("parity");
    for file_name in fixtures {
        assert!(
            is_safe_fixture_basename(file_name),
            "item {id} golden fixture {file_name:?} must be a plain JSON basename"
        );
        let path = fixture_root.join(file_name.as_str());
        let Ok(metadata) = fs::symlink_metadata(&path) else {
            panic!(
                "item {id} golden fixture {} must exist under tests/parity/",
                path.display()
            );
        };
        assert!(
            metadata.file_type().is_file() && !metadata.file_type().is_symlink(),
            "item {id} golden fixture {} must be a regular non-symlink file",
            path.display()
        );
    }
}

fn validate_test_targets(root: &Path, targets: &[String], id: &str) -> Result<(), Box<dyn Error>> {
    assert!(
        is_sorted_unique(targets),
        "item {id} test_targets must be sorted and unique"
    );
    for target in targets {
        assert!(
            !target.is_empty()
                && target.trim() == target
                && !target.chars().any(char::is_control)
                && !target.chars().any(char::is_whitespace),
            "item {id} test target {target:?} must be non-empty and whitespace-free"
        );
        if target.starts_with("crates/") || target.starts_with("tests/") {
            assert!(
                Path::new(target)
                    .extension()
                    .is_some_and(|extension| extension == "rs")
                    && is_safe_upstream_path(target),
                "item {id} file test target {target:?} must be a safe relative Rust file path"
            );
            assert!(
                root.join(target).is_file(),
                "item {id} file test target {target} must exist"
            );
        } else {
            validate_module_test_target(root, target, id)?;
        }
    }
    Ok(())
}

fn validate_module_test_target(root: &Path, target: &str, id: &str) -> Result<(), Box<dyn Error>> {
    let mut parts = target.split("::");
    let Some(crate_name) = parts.next() else {
        panic!("item {id} module test target {target:?} is empty");
    };
    assert!(
        crate_name != "none" && ALLOWED_RUST_CRATES.contains(&crate_name),
        "item {id} module test target {target:?} names unknown crate {crate_name:?}"
    );
    let components: Vec<&str> = parts.collect();
    let Some(&first) = components.first() else {
        panic!("item {id} module test target {target:?} must name a module");
    };
    let src_dir = if crate_name == "hermes" {
        root.join("src")
    } else {
        root.join("crates").join(crate_name).join("src")
    };
    assert!(
        src_dir.is_dir(),
        "item {id} module test target {target:?} crate source directory is missing"
    );

    let direct_file = src_dir.join(format!("{first}.rs"));
    let nested_file = src_dir.join(first).join("mod.rs");
    let module_file = if direct_file.is_file() {
        direct_file
    } else if nested_file.is_file() {
        nested_file
    } else {
        let root_file = [src_dir.join("lib.rs"), src_dir.join("main.rs")]
            .into_iter()
            .find(|candidate| {
                fs::read_to_string(candidate.as_path())
                    .is_ok_and(|source| source_declares_mod(&source, first))
            });
        let Some(path) = root_file else {
            panic!("item {id} module test target {target:?} first module {first:?} must exist");
        };
        path
    };

    if components.len() > 1 {
        let Some(&last) = components.last() else {
            panic!("item {id} module test target {target:?} must name a module");
        };
        let source = fs::read_to_string(&module_file)?;
        assert!(
            source_declares_mod(&source, last),
            "item {id} module test target {target:?} must declare module {last:?} in {}",
            module_file.display()
        );
    }
    Ok(())
}

fn validate_coverage(root: &Path, items: &[InventoryItem]) -> Result<(), Box<dyn Error>> {
    let parity = fs::read_to_string(root.join("PARITY.md"))?;
    let parity_rows = parity_table_row_count(&parity);
    assert!(parity_rows > 0, "PARITY.md status table must have rows");
    let subsystem_count = items
        .iter()
        .filter(|item| item.id.starts_with("subsystem-"))
        .count();
    assert_eq!(
        subsystem_count, parity_rows,
        "ledger must contain one subsystem item for every PARITY.md status table row"
    );

    let mut expected_platform_ids = BTreeSet::new();
    collect_hermes_platforms_adapters(root, &mut expected_platform_ids)?;
    collect_gateway_adapters(root, &mut expected_platform_ids)?;
    let actual_platform_ids: BTreeSet<&str> = items
        .iter()
        .filter(|item| item.id.starts_with("platform-"))
        .map(|item| item.id.as_str())
        .collect();
    let expected_platform_refs: BTreeSet<&str> =
        expected_platform_ids.iter().map(String::as_str).collect();
    assert_eq!(
        actual_platform_ids, expected_platform_refs,
        "ledger must cover every individual PlatformAdapter exactly once"
    );
    for item in items.iter().filter(|item| item.id.starts_with("platform-")) {
        assert_eq!(
            item.category,
            Category::Platform,
            "platform item {} must use the platform category",
            item.id
        );
        assert!(
            item.rust_crate == "hermes-gateway" || item.rust_crate == "hermes-platforms",
            "platform item {} must belong to hermes-gateway or hermes-platforms",
            item.id
        );
    }
    Ok(())
}

fn validate_fixture_tree_coverage(
    root: &Path,
    items: &[InventoryItem],
) -> Result<(), Box<dyn Error>> {
    let fixture_root = root.join("tests").join("parity");
    let metadata = fs::symlink_metadata(&fixture_root)?;
    assert!(
        metadata.file_type().is_dir() && !metadata.file_type().is_symlink(),
        "{} must be a regular directory",
        fixture_root.display()
    );
    let mut referenced: BTreeSet<&str> = BTreeSet::new();
    for item in items {
        for fixture in &item.golden_fixtures {
            referenced.insert(fixture.as_str());
        }
    }
    assert!(
        !referenced.is_empty(),
        "ledger must reference at least one golden fixture"
    );
    let mut discovered = 0_usize;
    for entry in fs::read_dir(&fixture_root)? {
        let entry = entry?;
        let path = entry.path();
        let file_type = entry.file_type()?;
        assert!(
            !file_type.is_symlink(),
            "{} must not be a symlink",
            path.display()
        );
        if file_type.is_dir() {
            continue;
        }
        assert!(
            file_type.is_file(),
            "{} must be a regular file",
            path.display()
        );
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            panic!("{} has a non-UTF-8 fixture filename", path.display());
        };
        if Path::new(name)
            .extension()
            .is_some_and(|extension| extension == "json")
        {
            discovered += 1;
            assert!(
                referenced.contains(name),
                "golden fixture {name} under tests/parity/ must be referenced by at least one ledger item"
            );
        }
    }
    assert!(
        discovered > 0,
        "tests/parity/ must contain at least one JSON golden fixture"
    );
    Ok(())
}

fn validate_gateway_platform_classification(
    root: &Path,
    items: &[InventoryItem],
) -> Result<(), Box<dyn Error>> {
    assert!(
        gateway_depends_on_platforms(root),
        "{GATEWAY_CARGO_TOML} must declare a hermes-platforms dependency"
    );
    let server_source = fs::read_to_string(root.join(GATEWAY_SERVER_SOURCE))?;
    let live_routes = live_gateway_platforms(&server_source);
    assert!(
        !live_routes.is_empty(),
        "{GATEWAY_SERVER_SOURCE} must expose at least one live webhook platform route"
    );
    let webhook_test_source = fs::read_to_string(root.join(GATEWAY_PLATFORM_WEBHOOKS_TEST))?;
    assert!(
        webhook_test_source.contains("TcpListener::bind"),
        "{GATEWAY_PLATFORM_WEBHOOKS_TEST} must run live TCP listeners for E2E coverage"
    );
    let expected_route_count = CORE_NATIVE_GATEWAY_PLATFORMS.len()
        + RELAY_GATEWAY_PLATFORMS.len()
        + BUILTIN_GATEWAY_PLATFORMS.len();
    assert_eq!(
        live_routes.len(),
        expected_route_count,
        "{GATEWAY_SERVER_SOURCE} must mount exactly {expected_route_count} webhook routes ({} core hermes-platforms, {} relay hermes-platforms, {} built-in)",
        CORE_NATIVE_GATEWAY_PLATFORMS.len(),
        RELAY_GATEWAY_PLATFORMS.len(),
        BUILTIN_GATEWAY_PLATFORMS.len()
    );
    for &platform in CORE_NATIVE_GATEWAY_PLATFORMS
        .iter()
        .chain(RELAY_GATEWAY_PLATFORMS.iter())
    {
        assert!(
            live_routes.contains(platform),
            "{GATEWAY_SERVER_SOURCE} must mount the live /webhooks/{platform} route"
        );
        assert!(
            server_source.contains(&format!("hermes_platforms::{platform}")),
            "{GATEWAY_SERVER_SOURCE} must dispatch /webhooks/{platform} through hermes_platforms::{platform}"
        );
        assert!(
            gateway_platform_has_e2e_coverage(&webhook_test_source, platform),
            "{GATEWAY_PLATFORM_WEBHOOKS_TEST} must exercise /webhooks/{platform} with a matching live E2E test"
        );
    }
    for &platform in BUILTIN_GATEWAY_PLATFORMS {
        assert!(
            live_routes.contains(platform),
            "{GATEWAY_SERVER_SOURCE} must mount the built-in /webhooks/{platform} route"
        );
    }

    let mut checked_hermes_platforms = false;
    let mut platform_labels = BTreeSet::new();
    for item in items.iter().filter(|item| item.id.starts_with("platform-")) {
        let label = platform_label_for_item(item);
        let has_live_route = live_routes.contains(&label);
        if item.rust_crate == "hermes-platforms" {
            checked_hermes_platforms = true;
        }
        validate_platform_item(item, &label, has_live_route);
        platform_labels.insert(label);
    }
    for route in &live_routes {
        assert!(
            platform_labels.contains(route),
            "live gateway route /webhooks/{route} must correspond to a platform-* ledger item"
        );
    }
    assert!(
        checked_hermes_platforms,
        "ledger must classify individual hermes-platforms adapters"
    );
    Ok(())
}

fn validate_platform_item(item: &InventoryItem, label: &str, has_live_route: bool) {
    if !has_live_route {
        assert_ne!(
            item.disposition,
            Disposition::VerifiedBinary,
            "platform {} has no live gateway route and must never be misclassified as verified_binary",
            item.id
        );
        assert_eq!(
            item.disposition,
            Disposition::LibraryTestedOnly,
            "platform {} without a live gateway route must be library_tested_only",
            item.id
        );
        assert_eq!(
            item.entrypoint, "library-only",
            "platform {} without a live gateway route must use library-only entrypoint",
            item.id
        );
        return;
    }

    assert!(
        matches!(
            item.disposition,
            Disposition::VerifiedBinary | Disposition::Diverged
        ),
        "platform {} has a live gateway route and must be verified_binary or diverged",
        item.id
    );
    assert!(
        item.entrypoint.contains(&format!("/webhooks/{label}")),
        "platform {} entrypoint must cite the live /webhooks/{label} route",
        item.id
    );

    if item.rust_crate == "hermes-platforms" {
        assert!(
            CORE_NATIVE_GATEWAY_PLATFORMS.contains(&label)
                || RELAY_GATEWAY_PLATFORMS.contains(&label),
            "hermes-platforms platform {} has a live gateway route not listed in CORE_NATIVE_GATEWAY_PLATFORMS or RELAY_GATEWAY_PLATFORMS",
            item.id
        );
        assert!(
            item.test_targets
                .iter()
                .any(|target| target.as_str() == GATEWAY_PLATFORM_WEBHOOKS_TEST),
            "platform {} must cite {GATEWAY_PLATFORM_WEBHOOKS_TEST} as live E2E coverage",
            item.id
        );
    } else {
        assert!(
            BUILTIN_GATEWAY_PLATFORMS.contains(&label),
            "hermes-gateway platform {} has a live gateway route not listed in BUILTIN_GATEWAY_PLATFORMS",
            item.id
        );
    }
}

fn read_sync_state_commit(root: &Path) -> String {
    let path = root.join("SYNC_STATE");
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()));
    assert!(
        raw.split_whitespace().any(|token| token == UPSTREAM_REPO),
        "SYNC_STATE must name {UPSTREAM_REPO}"
    );
    let mut commits: Vec<&str> = Vec::new();
    for token in raw.split_whitespace() {
        if is_commit_sha(token) {
            commits.push(token);
        }
    }
    let Some(commit) = commits.first() else {
        panic!("SYNC_STATE must contain exactly one 40-character lowercase hex commit");
    };
    assert_eq!(
        commits.len(),
        1,
        "SYNC_STATE must contain exactly one 40-character lowercase hex commit"
    );
    String::from(*commit)
}

fn read_sync_state_toml_commit(root: &Path) -> String {
    let path = root.join(SYNC_STATE_TOML);
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()));
    let mut upstream_repo = None;
    let mut commits = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('#') {
            continue;
        }
        if let Some(value) = toml_string_value(trimmed, "upstream_repo") {
            upstream_repo = Some(value);
        } else if let Some(value) = toml_string_value(trimmed, "commit_sha") {
            commits.push(value);
        }
    }
    assert_eq!(
        upstream_repo,
        Some(UPSTREAM_REPO),
        "{SYNC_STATE_TOML} must record upstream_repo = {UPSTREAM_REPO:?}"
    );
    assert_eq!(
        commits.len(),
        1,
        "{SYNC_STATE_TOML} must contain exactly one commit_sha entry"
    );
    let Some(commit) = commits.first() else {
        panic!("{SYNC_STATE_TOML} must contain exactly one commit_sha entry");
    };
    assert!(
        is_commit_sha(commit),
        "{SYNC_STATE_TOML} commit_sha must be a 40-character lowercase hex SHA"
    );
    String::from(*commit)
}

fn toml_string_value<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let rest = line.strip_prefix(key)?.trim_start();
    let rest = rest.strip_prefix('=')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let (value, suffix) = rest.split_once('"')?;
    suffix.trim().is_empty().then_some(value)
}

fn is_commit_sha(value: &str) -> bool {
    value.len() == UPSTREAM_SHA_CHARS
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn is_kebab_case(value: &str) -> bool {
    !value.is_empty()
        && !value.starts_with('-')
        && !value.ends_with('-')
        && !value.contains("--")
        && value
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

fn is_sorted_unique(values: &[String]) -> bool {
    values
        .iter()
        .zip(values.iter().skip(1))
        .all(|(left, right)| left < right)
}

fn is_safe_upstream_path(value: &str) -> bool {
    if value.is_empty()
        || value.len() > MAX_UPSTREAM_PATH_BYTES
        || value.starts_with('/')
        || value.starts_with('~')
        || value.ends_with('/')
        || value.contains('\\')
        || value.contains(':')
        || value.contains('\0')
        || value.chars().any(char::is_control)
        || value.chars().any(char::is_whitespace)
        || value
            .split('/')
            .any(|segment| segment.is_empty() || segment == "." || segment == "..")
    {
        return false;
    }
    let mut has_normal_component = false;
    for component in Path::new(value).components() {
        if !matches!(component, Component::Normal(_)) {
            return false;
        }
        has_normal_component = true;
    }
    has_normal_component
}

fn is_safe_fixture_basename(value: &str) -> bool {
    !value.is_empty()
        && Path::new(value)
            .extension()
            .is_some_and(|extension| extension == "json")
        && !value.contains('/')
        && !value.contains('\\')
        && !value.contains("..")
        && !value.chars().any(char::is_control)
        && !value.chars().any(char::is_whitespace)
}

fn parity_table_row_count(parity: &str) -> usize {
    let Some((_, body)) = parity.split_once(PARITY_TABLE_HEADER) else {
        panic!("PARITY.md is missing its status table header");
    };
    let body = body
        .split_once(PARITY_INVENTORY_HEADING)
        .map_or(body, |(table, _)| table);
    body.lines()
        .filter(|line| {
            let line = line.trim();
            line.starts_with('|') && !line.starts_with("|---")
        })
        .count()
}

fn collect_hermes_platforms_adapters(
    root: &Path,
    expected: &mut BTreeSet<String>,
) -> Result<(), Box<dyn Error>> {
    let source = fs::read_to_string(root.join(PLATFORMS_LIB_SOURCE))?;
    for line in source.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("pub mod ") else {
            continue;
        };
        let Some(module_name) = rest.strip_suffix(';') else {
            continue;
        };
        let module_path = root
            .join("crates")
            .join("hermes-platforms")
            .join("src")
            .join(format!("{module_name}.rs"));
        let module_source = fs::read_to_string(&module_path)?;
        if module_source.contains("impl PlatformAdapter for ") {
            expected.insert(format!("platform-{}", module_name.replace('_', "-")));
        }
    }
    Ok(())
}

fn collect_gateway_adapters(
    root: &Path,
    expected: &mut BTreeSet<String>,
) -> Result<(), Box<dyn Error>> {
    let source = fs::read_to_string(root.join(GATEWAY_ADAPTERS_SOURCE))?;
    for line in source.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("impl PlatformAdapter for ") else {
            continue;
        };
        let type_name: String = rest
            .chars()
            .take_while(|character| !character.is_whitespace() && *character != '{')
            .collect();
        let Some(stem) = type_name.strip_suffix("Adapter") else {
            panic!("unexpected PlatformAdapter type name {type_name:?}");
        };
        expected.insert(format!("platform-{}", camel_case_to_kebab(stem)));
    }
    Ok(())
}

fn camel_case_to_kebab(value: &str) -> String {
    let mut output = String::with_capacity(value.len());
    for (index, character) in value.chars().enumerate() {
        if character.is_ascii_uppercase() {
            if index > 0 {
                output.push('-');
            }
            output.push(character.to_ascii_lowercase());
        } else {
            output.push(character);
        }
    }
    output
}

fn gateway_depends_on_platforms(root: &Path) -> bool {
    let path = root.join(GATEWAY_CARGO_TOML);
    let cargo = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()));
    let mut in_dependencies = false;
    for line in cargo.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            in_dependencies = trimmed == "[dependencies]";
            continue;
        }
        if !in_dependencies || trimmed.starts_with('#') {
            continue;
        }
        let Some(rest) = trimmed
            .strip_prefix("hermes-platforms")
            .or_else(|| trimmed.strip_prefix("hermes_platforms"))
        else {
            continue;
        };
        if rest.starts_with('.')
            || rest.starts_with('=')
            || rest.chars().next().is_some_and(char::is_whitespace)
        {
            return true;
        }
    }
    false
}

fn gateway_platform_has_e2e_coverage(source: &str, platform: &str) -> bool {
    if !source.contains(&format!("\"/webhooks/{platform}\"")) {
        return false;
    }
    if CORE_NATIVE_GATEWAY_PLATFORMS.contains(&platform) {
        return source.contains(&format!("async fn {platform}_native_webhook_"));
    }
    if !RELAY_GATEWAY_PLATFORMS.contains(&platform) {
        return false;
    }
    let covered_by_table = source.contains(TABLE_DRIVEN_WEBHOOK_TEST)
        && source.contains(&format!("path: \"/webhooks/{platform}\""))
        && source.contains(&format!("platform: \"{platform}\""));
    let has_dedicated_case = match platform {
        "email" => source.contains(EMAIL_FAIL_CLOSED_WEBHOOK_TEST),
        "home_assistant" => source.contains(HOME_ASSISTANT_SHARED_WEBHOOK_TEST),
        _ => true,
    };
    covered_by_table && has_dedicated_case
}

fn platform_label_for_item(item: &InventoryItem) -> String {
    let label = match item.id.strip_prefix("platform-") {
        Some(label) => label,
        None => item.id.as_str(),
    };
    label.replace('-', "_")
}

fn live_gateway_platforms(source: &str) -> BTreeSet<String> {
    let mut platforms = BTreeSet::new();
    let mut dynamic_route = false;
    for (index, _) in source.match_indices(".route(") {
        let after_route = &source[index + ".route(".len()..];
        let trimmed = after_route.trim_start();
        let Some(rest) = trimmed.strip_prefix('"') else {
            continue;
        };
        let Some(end) = rest.find('"') else {
            continue;
        };
        let route = &rest[..end];
        let Some(suffix) = route.strip_prefix("/webhooks/") else {
            continue;
        };
        if suffix == "{platform}" {
            dynamic_route = true;
        } else if !suffix.is_empty() && !suffix.contains('{') && !suffix.contains('}') {
            platforms.insert(suffix.to_owned());
        }
    }
    if dynamic_route {
        extract_dynamic_webhook_platforms(source, &mut platforms);
    }
    platforms
}

fn extract_dynamic_webhook_platforms(source: &str, platforms: &mut BTreeSet<String>) {
    let Some(function_start) = source.find("fn webhook_inner") else {
        return;
    };
    let function_source = &source[function_start..];
    let Some(matches_start) = function_source.find("matches!(") else {
        return;
    };
    let after_matches = &function_source[matches_start + "matches!(".len()..];
    let Some(pattern_end) = after_matches.find(')') else {
        return;
    };
    let pattern = &after_matches[..pattern_end];
    for literal in pattern.split('"').skip(1).step_by(2) {
        if !literal.is_empty() {
            platforms.insert(literal.to_owned());
        }
    }
}

fn source_declares_mod(source: &str, name: &str) -> bool {
    source.lines().any(|line| {
        let trimmed = line.trim_start();
        let Some(rest) = trimmed
            .strip_prefix("pub(crate) mod ")
            .or_else(|| trimmed.strip_prefix("pub mod "))
            .or_else(|| trimmed.strip_prefix("mod "))
        else {
            return false;
        };
        let Some(after_name) = rest.strip_prefix(name) else {
            return false;
        };
        after_name
            .chars()
            .next()
            .is_some_and(|character| matches!(character, ' ' | '{' | ';'))
    })
}

fn sample_item(
    entrypoint: &str,
    disposition: Disposition,
    test_targets: Vec<String>,
) -> InventoryItem {
    InventoryItem {
        id: "platform-sample".to_owned(),
        category: Category::Platform,
        upstream_paths: vec!["gateway/platforms/webhook.py".to_owned()],
        rust_crate: "hermes-gateway".to_owned(),
        entrypoint: entrypoint.to_owned(),
        disposition,
        reason: "Synthetic validation fixture for entrypoint rules.".to_owned(),
        golden_fixtures: Vec::new(),
        test_targets,
    }
}

#[test]
fn unsafe_upstream_paths_are_rejected() {
    assert!(is_safe_upstream_path("plugins/platforms/signal/adapter.py"));
    assert!(is_safe_upstream_path(
        "tests/hermes_cli/gateway_migrate_backends_apply/test_gateway_service_environment.py"
    ));
    for path in [
        "",
        "../foo.py",
        "gateway/../../etc/passwd",
        "/etc/passwd",
        "~/foo.py",
        "gateway//foo.py",
        "gateway\\foo.py",
        "C:/foo.py",
        "gateway/foo.py/",
        "gateway/./foo.py",
    ] {
        assert!(
            !is_safe_upstream_path(path),
            "{path:?} must be rejected as an unsafe relative path"
        );
    }
}

#[test]
#[should_panic(expected = "verified_binary item platform-sample must have a concrete entrypoint")]
fn verified_binary_rejects_library_only_entrypoint() {
    let item = sample_item(
        "library-only",
        Disposition::VerifiedBinary,
        vec!["tests/parity_ledger.rs".to_owned()],
    );
    validate_entrypoint(&item);
}

#[test]
#[should_panic(
    expected = "verified_binary item platform-sample must list at least one test target"
)]
fn verified_binary_requires_a_test_target() {
    let item = sample_item(
        "POST /webhooks/webhook",
        Disposition::VerifiedBinary,
        Vec::new(),
    );
    validate_entrypoint(&item);
}

#[test]
fn relay_platform_coverage_requires_table_and_dedicated_cases() {
    let source = format!(
        "{TABLE_DRIVEN_WEBHOOK_TEST} {{}}\n\
         path: \"/webhooks/email\"\n\
         platform: \"email\"\n\
         path: \"/webhooks/home_assistant\"\n\
         platform: \"home_assistant\"\n\
         {EMAIL_FAIL_CLOSED_WEBHOOK_TEST} {{}}\n\
         {HOME_ASSISTANT_SHARED_WEBHOOK_TEST} {{}}\n"
    );
    assert!(gateway_platform_has_e2e_coverage(&source, "email"));
    assert!(gateway_platform_has_e2e_coverage(&source, "home_assistant"));
    assert!(!gateway_platform_has_e2e_coverage(&source, "irc"));
    assert!(!gateway_platform_has_e2e_coverage(&source, "matrix"));

    let missing_dedicated = format!(
        "{TABLE_DRIVEN_WEBHOOK_TEST} {{}}\n\
         path: \"/webhooks/email\"\n\
         platform: \"email\"\n"
    );
    assert!(!gateway_platform_has_e2e_coverage(
        &missing_dedicated,
        "email"
    ));
    assert!(!gateway_platform_has_e2e_coverage(
        &missing_dedicated,
        "line"
    ));
}

#[test]
fn core_platform_coverage_requires_per_platform_native_test() {
    let source = "path: \"/webhooks/matrix\"\nasync fn matrix_native_webhook_case() {}";
    assert!(gateway_platform_has_e2e_coverage(source, "matrix"));
    assert!(!gateway_platform_has_e2e_coverage(source, "mattermost"));
}
