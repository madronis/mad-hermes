#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

//! Validates the checked-in parity inventory ledger against the workspace tree
//! and the live gateway webhook router.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs;
use std::net::SocketAddr;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hermes_agent::{AIAgent, AgentConfig};
use hermes_core::{DEFAULT_PROFILE, GatewayConfig, HermesConfig, HermesHome};
use hermes_cron::{CronScheduler, MissedRunPolicy};
use hermes_gateway::{GatewayState, SessionTurnCoordinator, TurnControls, build_router};
use hermes_security::PairingGate;
use hermes_storage::StateStore;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;
use zeroize::Zeroizing;

const LEDGER_PATH: &str = "docs/parity/inventory_ledger.json";
const SCHEMA_VERSION: u32 = 1;
const UPSTREAM_REPO: &str = "NousResearch/hermes-agent";
const UPSTREAM_SHA_CHARS: usize = 40;
const MAX_UPSTREAM_PATH_BYTES: usize = 1024;
const PARITY_TABLE_HEADER: &str = "| Upstream feature | Rust location | Status | Test / evidence |";
const PARITY_INVENTORY_HEADING: &str = "## Script-derived upstream inventory";
const SYNC_STATE_TOML: &str = "SYNC_STATE.toml";
const GATEWAY_PLATFORM_WEBHOOKS_TEST: &str = "crates/hermes-gateway/tests/platform_webhooks.rs";
const CORE_NATIVE_GATEWAY_PLATFORMS: &[&str] = &["whatsapp", "msgraph", "matrix", "mattermost"];
const RELAY_GATEWAY_PLATFORMS: &[&str] = &[
    "signal",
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
const UNKNOWN_WEBHOOK_PATH: &str = "/webhooks/not-a-mounted-platform";
const EMAIL_TEST_WEBHOOK_TOKEN: &str = "parity-email-webhook-token";
const HOME_ASSISTANT_TEST_WEBHOOK_TOKEN: &str = "parity-home-assistant-webhook-token";
const GATEWAY_PROBE_TIMEOUT: Duration = Duration::from_secs(10);
const GATEWAY_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

type PlatformParserProbe = fn(&Value) -> bool;

#[derive(Clone, Copy)]
enum RelayParser {
    Fallible(fn(&Value) -> hermes_platforms::webhook::WebhookParseResult),
    Infallible(fn(&Value) -> Vec<hermes_platforms::webhook::InboundWebhook>),
}

impl RelayParser {
    fn parse(self, payload: &Value) -> hermes_platforms::webhook::WebhookParseResult {
        match self {
            Self::Fallible(parser) => parser(payload),
            Self::Infallible(parser) => Ok(parser(payload)),
        }
    }
}

const CORE_PLATFORM_PARSERS: &[(&str, PlatformParserProbe)] = &[
    ("whatsapp", whatsapp_rejects_empty_payload),
    ("msgraph", msgraph_rejects_empty_payload),
    ("matrix", matrix_rejects_empty_payload),
    ("mattermost", mattermost_rejects_empty_payload),
];

const RELAY_PLATFORM_PARSERS: &[(&str, RelayParser)] = &[
    (
        "signal",
        RelayParser::Infallible(hermes_platforms::signal::parse_webhook_events),
    ),
    (
        "google_chat",
        RelayParser::Fallible(hermes_platforms::google_chat::parse_gateway_webhook),
    ),
    (
        "line",
        RelayParser::Fallible(hermes_platforms::line::parse_gateway_webhook),
    ),
    (
        "bluebubbles",
        RelayParser::Fallible(hermes_platforms::bluebubbles::parse_gateway_webhook),
    ),
    (
        "ntfy",
        RelayParser::Fallible(hermes_platforms::ntfy::parse_gateway_webhook),
    ),
    (
        "dingtalk",
        RelayParser::Fallible(hermes_platforms::dingtalk::parse_gateway_webhook),
    ),
    (
        "feishu",
        RelayParser::Fallible(hermes_platforms::feishu::parse_gateway_webhook),
    ),
    (
        "wecom",
        RelayParser::Fallible(hermes_platforms::wecom::parse_gateway_webhook),
    ),
    (
        "weixin",
        RelayParser::Fallible(hermes_platforms::weixin::parse_gateway_webhook),
    ),
    (
        "qq",
        RelayParser::Fallible(hermes_platforms::qq::parse_gateway_webhook),
    ),
    (
        "sms",
        RelayParser::Fallible(hermes_platforms::sms::parse_gateway_webhook),
    ),
    (
        "email",
        RelayParser::Fallible(hermes_platforms::email::parse_gateway_webhook),
    ),
    (
        "irc",
        RelayParser::Fallible(hermes_platforms::irc::parse_gateway_webhook),
    ),
    (
        "simplex",
        RelayParser::Fallible(hermes_platforms::simplex::parse_gateway_webhook),
    ),
    (
        "home_assistant",
        RelayParser::Fallible(hermes_platforms::home_assistant::parse_gateway_webhook),
    ),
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

#[tokio::test]
async fn inventory_ledger_matches_contract_and_tree() -> Result<(), Box<dyn Error>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let first = evaluate_ledger(&root).await?;
    let second = evaluate_ledger(&root).await?;
    assert_eq!(
        first, second,
        "inventory ledger round-trip and summary counts must be byte-identical across evaluations"
    );
    assert!(first.contains("\"schema_version\": 1"));
    Ok(())
}

async fn evaluate_ledger(root: &Path) -> Result<String, Box<dyn Error>> {
    let ledger_path = root.join(LEDGER_PATH);
    let raw = fs::read_to_string(&ledger_path)?;
    let ledger: InventoryLedger = serde_json::from_str(&raw)?;
    validate_ledger(root, &ledger).await?;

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

async fn validate_ledger(root: &Path, ledger: &InventoryLedger) -> Result<(), Box<dyn Error>> {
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

    let catalog = WorkspaceCatalog::load(root)?;
    validate_items(root, &catalog, &ledger.items)?;
    validate_coverage(&catalog, &ledger.items)?;
    validate_fixture_tree_coverage(root, &ledger.items)?;
    validate_gateway_platform_classification(&ledger.items).await?;
    Ok(())
}

fn validate_items(
    root: &Path,
    catalog: &WorkspaceCatalog,
    items: &[InventoryItem],
) -> Result<(), Box<dyn Error>> {
    assert!(!items.is_empty(), "ledger must contain inventory items");
    let mut seen = BTreeSet::new();
    let mut referenced_crates = BTreeSet::new();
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

        if item.rust_crate == "none" {
            assert!(
                matches!(
                    item.disposition,
                    Disposition::Todo | Disposition::OutOfScope
                ),
                "item {} may use rust_crate none only when it is out_of_scope or todo",
                item.id
            );
        } else {
            assert!(
                catalog.is_package(&item.rust_crate),
                "item {} has rust_crate {:?} that is not a workspace package",
                item.id,
                item.rust_crate
            );
            referenced_crates.insert(item.rust_crate.as_str());
        }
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
        validate_test_targets(root, catalog, &item.test_targets, &item.id)?;
    }
    assert_eq!(
        referenced_crates,
        catalog.package_names(),
        "ledger rust_crate values must exactly cover the root package and every [workspace] member"
    );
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

fn validate_test_targets(
    root: &Path,
    catalog: &WorkspaceCatalog,
    targets: &[String],
    id: &str,
) -> Result<(), Box<dyn Error>> {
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
            validate_module_test_target(catalog, target, id)?;
        }
    }
    Ok(())
}

fn validate_module_test_target(
    catalog: &WorkspaceCatalog,
    target: &str,
    id: &str,
) -> Result<(), Box<dyn Error>> {
    let mut parts = target.split("::");
    let Some(crate_name) = parts.next() else {
        panic!("item {id} module test target {target:?} is empty");
    };
    assert!(
        crate_name != "none" && catalog.is_package(crate_name),
        "item {id} module test target {target:?} names unknown workspace package {crate_name:?}"
    );
    let components: Vec<&str> = parts.collect();
    let Some(&first) = components.first() else {
        panic!("item {id} module test target {target:?} must name a module");
    };
    let Some(src_dir) = catalog.source_dir(crate_name) else {
        panic!("item {id} module test target {target:?} package source directory is unknown");
    };
    assert!(
        src_dir.is_dir(),
        "item {id} module test target {target:?} crate source directory is missing"
    );

    let module_file = if let Some(path) = resolve_module_file(&src_dir, first) {
        path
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

fn validate_coverage(
    catalog: &WorkspaceCatalog,
    items: &[InventoryItem],
) -> Result<(), Box<dyn Error>> {
    let parity = fs::read_to_string(catalog.root.join("PARITY.md"))?;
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
    adapter_types_implement_platform_adapter_contract();

    let mut expected_platforms = BTreeMap::new();
    collect_hermes_platforms_adapters(catalog, &mut expected_platforms)?;
    collect_gateway_adapters(catalog, &mut expected_platforms)?;
    let actual_platform_ids: BTreeSet<&str> = items
        .iter()
        .filter(|item| item.id.starts_with("platform-"))
        .map(|item| item.id.as_str())
        .collect();
    let expected_platform_refs: BTreeSet<&str> =
        expected_platforms.keys().map(String::as_str).collect();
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
        let Some(expected_crate) = expected_platforms.get(item.id.as_str()) else {
            panic!(
                "platform item {} has no discovered PlatformAdapter",
                item.id
            );
        };
        assert_eq!(
            item.rust_crate.as_str(),
            expected_crate.as_str(),
            "platform item {} must stay in the crate that defines its PlatformAdapter",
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

async fn validate_gateway_platform_classification(
    items: &[InventoryItem],
) -> Result<(), Box<dyn Error>> {
    let harness = GatewayHarness::spawn().await?;
    let live_routes = probe_gateway_webhook_routes(&harness).await?;
    let expected_route_count = CORE_NATIVE_GATEWAY_PLATFORMS.len()
        + RELAY_GATEWAY_PLATFORMS.len()
        + BUILTIN_GATEWAY_PLATFORMS.len();
    assert_eq!(
        live_routes.len(),
        expected_route_count,
        "live gateway webhook probe must cover exactly {expected_route_count} platform routes ({} core hermes-platforms, {} relay hermes-platforms, {} built-in)",
        CORE_NATIVE_GATEWAY_PLATFORMS.len(),
        RELAY_GATEWAY_PLATFORMS.len(),
        BUILTIN_GATEWAY_PLATFORMS.len()
    );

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

#[derive(Debug)]
struct WorkspaceCatalog {
    root: PathBuf,
    root_package: String,
    members: BTreeMap<String, PathBuf>,
}

impl WorkspaceCatalog {
    fn load(root: &Path) -> Result<Self, Box<dyn Error>> {
        let manifest = fs::read_to_string(root.join("Cargo.toml"))?;
        let root_package = toml_section_string_value(&manifest, "package", "name")?;
        assert!(
            is_kebab_case(&root_package),
            "root package name {root_package:?} must be kebab-case"
        );
        let member_paths = parse_workspace_members(&manifest)?;
        let mut seen_paths = BTreeSet::new();
        let mut members = BTreeMap::new();
        for relative in member_paths {
            assert!(
                is_safe_upstream_path(&relative),
                "[workspace] member path {relative:?} must be a safe relative path"
            );
            assert!(
                seen_paths.insert(relative.clone()),
                "[workspace] member path {relative} must be unique"
            );
            let member_dir = root.join(&relative);
            assert!(
                member_dir.is_dir(),
                "[workspace] member path {relative} must be an existing directory"
            );
            let member_manifest = {
                let cargo_toml = member_dir.join("Cargo.toml");
                assert!(
                    cargo_toml.is_file(),
                    "[workspace] member {relative} must contain a Cargo.toml manifest"
                );
                fs::read_to_string(cargo_toml)?
            };
            let package_name = toml_section_string_value(&member_manifest, "package", "name")?;
            assert!(
                is_kebab_case(&package_name),
                "[workspace] member {relative} package name {package_name:?} must be kebab-case"
            );
            assert_ne!(
                package_name, root_package,
                "[workspace] member {relative} must not reuse the root package name"
            );
            if let Some(previous) = members.insert(package_name.clone(), member_dir) {
                panic!(
                    "[workspace] package {package_name} is declared by both {} and {relative}",
                    previous.display()
                );
            }
        }
        assert!(
            !members.is_empty(),
            "[workspace] members must declare at least one package"
        );
        Ok(Self {
            root: root.to_path_buf(),
            root_package,
            members,
        })
    }

    fn is_package(&self, name: &str) -> bool {
        name == self.root_package.as_str() || self.members.contains_key(name)
    }

    fn package_names(&self) -> BTreeSet<&str> {
        std::iter::once(self.root_package.as_str())
            .chain(self.members.keys().map(String::as_str))
            .collect()
    }

    fn source_dir(&self, package: &str) -> Option<PathBuf> {
        if package == self.root_package.as_str() {
            Some(self.root.join("src"))
        } else {
            self.members
                .get(package)
                .map(|directory| directory.join("src"))
        }
    }
}

fn parse_workspace_members(manifest: &str) -> Result<Vec<String>, Box<dyn Error>> {
    let mut in_workspace = false;
    let mut in_members = false;
    let mut complete = false;
    let mut members = Vec::new();
    for line in manifest.lines() {
        let trimmed = strip_toml_comment(line).trim();
        if trimmed.is_empty() {
            continue;
        }
        if in_members {
            append_member_values(trimmed, &mut members, &mut complete)?;
        } else if trimmed.starts_with('[') {
            in_workspace = trimmed == "[workspace]";
            continue;
        } else if in_workspace {
            let Some(rest) = trimmed.strip_prefix("members") else {
                continue;
            };
            let rest = rest.trim_start();
            let Some(rest) = rest.strip_prefix('=') else {
                continue;
            };
            let rest = rest.trim_start();
            let Some(rest) = rest.strip_prefix('[') else {
                return Err("Cargo.toml [workspace] members must use an inline array".into());
            };
            in_members = true;
            append_member_values(rest, &mut members, &mut complete)?;
        }
        if complete {
            break;
        }
    }
    if !complete {
        return Err("Cargo.toml [workspace] members array must be closed".into());
    }
    if members.is_empty() {
        return Err("Cargo.toml [workspace] members must not be empty".into());
    }
    Ok(members)
}

fn append_member_values(
    fragment: &str,
    members: &mut Vec<String>,
    complete: &mut bool,
) -> Result<(), Box<dyn Error>> {
    let mut rest = fragment;
    loop {
        let trimmed = rest.trim_start();
        if trimmed.is_empty() {
            return Ok(());
        }
        if let Some(trailing) = trimmed.strip_prefix(']') {
            assert!(
                trailing.trim().is_empty(),
                "workspace members must not contain content after the closing bracket"
            );
            *complete = true;
            return Ok(());
        }
        let Some(entry) = trimmed.strip_prefix('"') else {
            return Err(format!("malformed workspace member entry near {trimmed:?}").into());
        };
        let Some((value, tail)) = entry.split_once('"') else {
            return Err(format!("unterminated workspace member entry near {trimmed:?}").into());
        };
        members.push(value.to_owned());
        let tail = tail.trim_start();
        if let Some(after_comma) = tail.strip_prefix(',') {
            rest = after_comma;
        } else if tail.starts_with(']') || tail.is_empty() {
            rest = tail;
        } else {
            return Err(format!("malformed workspace member entry near {tail:?}").into());
        }
    }
}

fn toml_section_string_value(
    manifest: &str,
    section: &str,
    key: &str,
) -> Result<String, Box<dyn Error>> {
    let header = format!("[{section}]");
    let mut in_section = false;
    let mut values = Vec::new();
    for line in manifest.lines() {
        let trimmed = strip_toml_comment(line).trim();
        if trimmed.starts_with('[') {
            in_section = trimmed == header.as_str();
            continue;
        }
        if !in_section || trimmed.is_empty() {
            continue;
        }
        let Some(rest) = trimmed.strip_prefix(key) else {
            continue;
        };
        let Some(rest) = rest.trim_start().strip_prefix('=') else {
            continue;
        };
        let Some(rest) = rest.trim_start().strip_prefix('"') else {
            continue;
        };
        let Some((value, suffix)) = rest.split_once('"') else {
            continue;
        };
        if suffix.trim().is_empty() {
            values.push(value.to_owned());
        }
    }
    let Some(value) = values.pop() else {
        return Err(format!("Cargo.toml must declare a quoted {key} in [{section}]").into());
    };
    assert!(
        values.is_empty(),
        "Cargo.toml must declare exactly one quoted {key} in [{section}]"
    );
    Ok(value)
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

fn assert_platform_adapter<T: hermes_platforms::PlatformAdapter>() {
    assert!(
        !std::any::type_name::<T>().is_empty(),
        "platform adapter types must expose a non-empty type name"
    );
}

fn adapter_types_implement_platform_adapter_contract() {
    assert_platform_adapter::<hermes_platforms::WhatsAppAdapter>();
    assert_platform_adapter::<hermes_platforms::MsGraphAdapter>();
    assert_platform_adapter::<hermes_platforms::MatrixAdapter>();
    assert_platform_adapter::<hermes_platforms::MattermostAdapter>();
    assert_platform_adapter::<hermes_platforms::SignalAdapter>();
    assert_platform_adapter::<hermes_platforms::GoogleChatAdapter>();
    assert_platform_adapter::<hermes_platforms::LineAdapter>();
    assert_platform_adapter::<hermes_platforms::BlueBubblesAdapter>();
    assert_platform_adapter::<hermes_platforms::NtfyAdapter>();
    assert_platform_adapter::<hermes_platforms::DingTalkAdapter>();
    assert_platform_adapter::<hermes_platforms::FeishuAdapter>();
    assert_platform_adapter::<hermes_platforms::WecomAdapter>();
    assert_platform_adapter::<hermes_platforms::WeixinAdapter>();
    assert_platform_adapter::<hermes_platforms::QqAdapter>();
    assert_platform_adapter::<hermes_platforms::SmsAdapter>();
    assert_platform_adapter::<hermes_platforms::EmailAdapter>();
    assert_platform_adapter::<hermes_platforms::IrcAdapter>();
    assert_platform_adapter::<hermes_platforms::SimpleXAdapter>();
    assert_platform_adapter::<hermes_platforms::HomeAssistantAdapter>();
    assert_platform_adapter::<hermes_gateway::TelegramAdapter>();
    assert_platform_adapter::<hermes_gateway::DiscordAdapter>();
    assert_platform_adapter::<hermes_gateway::SlackAdapter>();
    assert_platform_adapter::<hermes_gateway::WebhookAdapter>();
}

fn collect_hermes_platforms_adapters(
    catalog: &WorkspaceCatalog,
    expected: &mut BTreeMap<String, String>,
) -> Result<(), Box<dyn Error>> {
    let Some(src_dir) = catalog.source_dir("hermes-platforms") else {
        panic!("workspace must contain the hermes-platforms package");
    };
    let source = fs::read_to_string(src_dir.join("lib.rs"))?;
    for line in source.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("pub mod ") else {
            continue;
        };
        let Some(module_name) = rest.strip_suffix(';') else {
            continue;
        };
        let Some(module_path) = resolve_module_file(&src_dir, module_name) else {
            panic!("hermes-platforms module {module_name} must have a source file");
        };
        let module_source = fs::read_to_string(module_path)?;
        if module_source.contains("impl PlatformAdapter for ") {
            insert_expected_platform(
                expected,
                &format!("platform-{}", module_name.replace('_', "-")),
                "hermes-platforms",
            );
        }
    }
    Ok(())
}

fn collect_gateway_adapters(
    catalog: &WorkspaceCatalog,
    expected: &mut BTreeMap<String, String>,
) -> Result<(), Box<dyn Error>> {
    let Some(src_dir) = catalog.source_dir("hermes-gateway") else {
        panic!("workspace must contain the hermes-gateway package");
    };
    let source = fs::read_to_string(src_dir.join("adapters.rs"))?;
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
        insert_expected_platform(
            expected,
            &format!("platform-{}", camel_case_to_kebab(stem)),
            "hermes-gateway",
        );
    }
    Ok(())
}

fn insert_expected_platform(
    expected: &mut BTreeMap<String, String>,
    platform_id: &str,
    rust_crate: &str,
) {
    if let Some(previous) = expected.insert(platform_id.to_owned(), rust_crate.to_owned()) {
        panic!("PlatformAdapter {platform_id} was discovered in both {previous} and {rust_crate}");
    }
}

fn resolve_module_file(src_dir: &Path, module: &str) -> Option<PathBuf> {
    let direct = src_dir.join(format!("{module}.rs"));
    if direct.is_file() {
        return Some(direct);
    }
    let nested = src_dir.join(module).join("mod.rs");
    nested.is_file().then_some(nested)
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

fn platform_label_for_item(item: &InventoryItem) -> String {
    let label = match item.id.strip_prefix("platform-") {
        Some(label) => label,
        None => item.id.as_str(),
    };
    label.replace('-', "_")
}

fn whatsapp_rejects_empty_payload(payload: &Value) -> bool {
    hermes_platforms::whatsapp::parse_cloud_webhook(payload, None)
        .is_none_or(|messages| messages.is_empty())
}

fn msgraph_rejects_empty_payload(payload: &Value) -> bool {
    hermes_platforms::msgraph::parse_notifications(payload, None).is_empty()
}

fn matrix_rejects_empty_payload(payload: &Value) -> bool {
    hermes_platforms::matrix::parse_webhook_events(payload)
        .is_ok_and(|messages| messages.is_empty())
}

fn mattermost_rejects_empty_payload(payload: &Value) -> bool {
    hermes_platforms::mattermost::parse_outgoing_webhook(payload).is_none()
}

fn core_parser_for(platform: &str) -> Option<PlatformParserProbe> {
    CORE_PLATFORM_PARSERS
        .iter()
        .find_map(|(label, parser)| (*label == platform).then_some(*parser))
}

fn relay_parser_for(platform: &str) -> Option<RelayParser> {
    RELAY_PLATFORM_PARSERS
        .iter()
        .find_map(|(label, parser)| (*label == platform).then_some(*parser))
}

struct GatewayHarness {
    _directory: TempDir,
    address: SocketAddr,
    server: JoinHandle<()>,
}

impl GatewayHarness {
    async fn spawn() -> Result<Self, Box<dyn Error>> {
        Self::spawn_with_tokens(None, None).await
    }

    async fn spawn_with_tokens(
        email_webhook_token: Option<&str>,
        home_assistant_webhook_token: Option<&str>,
    ) -> Result<Self, Box<dyn Error>> {
        let directory = tempdir()?;
        let home = HermesHome::new(directory.path().join("home"), DEFAULT_PROFILE)?;
        let workspace = directory.path().join("workspace");
        fs::create_dir_all(&workspace)?;
        let store = Arc::new(StateStore::open_in_memory()?);
        let agent = Arc::new(AIAgent::new_scripted(
            AgentConfig {
                config: HermesConfig::default(),
                context_window: 32_768,
                workspace_root: workspace,
                home,
            },
            Arc::clone(&store),
            vec!["parity gateway probe response".to_owned()],
        )?);
        let cron = Arc::new(CronScheduler::new(
            Arc::clone(&store),
            1,
            MissedRunPolicy::RunOnce,
        )?);
        let state = Arc::new(GatewayState {
            agent,
            store,
            cron,
            coordinator: Arc::new(SessionTurnCoordinator::new()),
            controls: Arc::new(TurnControls::default()),
            pairing: Arc::new(Mutex::new(PairingGate::new(
                b"parity-ledger-gateway-pairing".to_vec(),
            )?)),
            bearer_token: None,
            webhook_secret: None,
            whatsapp_app_secret: None,
            whatsapp_verify_token: None,
            msgraph_client_state: None,
            matrix_webhook_token: None,
            mattermost_webhook_token: None,
            signal_webhook_token: None,
            google_chat_webhook_token: None,
            line_channel_secret: None,
            bluebubbles_webhook_token: None,
            ntfy_webhook_token: None,
            dingtalk_webhook_token: None,
            feishu_webhook_token: None,
            wecom_webhook_token: None,
            weixin_webhook_token: None,
            qq_webhook_token: None,
            sms_webhook_token: None,
            email_webhook_token: email_webhook_token.map(|token| Zeroizing::new(token.to_owned())),
            irc_webhook_token: None,
            simplex_webhook_token: None,
            home_assistant_webhook_token: home_assistant_webhook_token
                .map(|token| Zeroizing::new(token.to_owned())),
            approval_broker: None,
            telegram_health: None,
            web_dist_dir: None,
            platform_outbox: None,
            config: GatewayConfig::default(),
        });
        let router = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        Ok(Self {
            _directory: directory,
            address,
            server,
        })
    }

    async fn post_status(
        &self,
        path: &str,
        headers: &[(&str, &str)],
    ) -> Result<u16, Box<dyn Error>> {
        http_post_status(self.address, path, headers).await
    }
}

impl Drop for GatewayHarness {
    fn drop(&mut self) {
        self.server.abort();
    }
}

async fn http_post_status(
    address: SocketAddr,
    path: &str,
    headers: &[(&str, &str)],
) -> Result<u16, Box<dyn Error>> {
    let body = "{}";
    let mut request = format!(
        "POST {path} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (name, value) in headers {
        request.push_str(name);
        request.push_str(": ");
        request.push_str(value);
        request.push_str("\r\n");
    }
    request.push_str("\r\n");
    request.push_str(body);
    let mut stream =
        tokio::time::timeout(GATEWAY_CONNECT_TIMEOUT, TcpStream::connect(address)).await??;
    let response = tokio::time::timeout(GATEWAY_PROBE_TIMEOUT, async {
        stream.write_all(request.as_bytes()).await?;
        let mut buffer = Vec::new();
        stream.read_to_end(&mut buffer).await?;
        Ok::<Vec<u8>, std::io::Error>(buffer)
    })
    .await??;
    let decoded = String::from_utf8_lossy(&response);
    let status_line = decoded.lines().next().ok_or("empty HTTP response")?;
    let code = status_line
        .split_whitespace()
        .nth(1)
        .ok_or("malformed HTTP status line")?;
    Ok(code.parse::<u16>()?)
}

async fn assert_fail_closed_webhook(
    harness: &GatewayHarness,
    path: &str,
) -> Result<(), Box<dyn Error>> {
    let status = harness.post_status(path, &[]).await?;
    assert!(
        matches!(status, 401 | 403 | 503),
        "{path} must be mounted and fail closed without credentials, got HTTP {status}"
    );
    Ok(())
}

async fn probe_gateway_webhook_routes(
    harness: &GatewayHarness,
) -> Result<BTreeSet<String>, Box<dyn Error>> {
    let mut routes = BTreeSet::new();
    for platform in CORE_NATIVE_GATEWAY_PLATFORMS
        .iter()
        .chain(RELAY_GATEWAY_PLATFORMS.iter())
        .chain(BUILTIN_GATEWAY_PLATFORMS.iter())
    {
        let path = format!("/webhooks/{platform}");
        assert_fail_closed_webhook(harness, &path).await?;
        assert!(
            routes.insert(String::from(*platform)),
            "webhook platform {platform} must not be listed twice"
        );
    }
    let unknown_status = harness.post_status(UNKNOWN_WEBHOOK_PATH, &[]).await?;
    assert_eq!(
        unknown_status, 404,
        "{UNKNOWN_WEBHOOK_PATH} must remain an unknown route while every declared platform route is mounted"
    );
    Ok(routes)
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

#[tokio::test]
async fn relay_platform_coverage_requires_table_and_dedicated_cases() -> Result<(), Box<dyn Error>>
{
    assert_eq!(
        RELAY_PLATFORM_PARSERS.len(),
        RELAY_GATEWAY_PLATFORMS.len(),
        "the relay parser table must name every relay webhook platform exactly once"
    );
    let empty = json!({});
    for platform in RELAY_GATEWAY_PLATFORMS {
        let Some(parser) = relay_parser_for(platform) else {
            panic!(
                "relay platform {platform} must expose a public hermes-platforms webhook parser"
            );
        };
        assert!(
            parser
                .parse(&empty)
                .is_ok_and(|messages| messages.is_empty()),
            "relay platform {platform} parser must not fabricate messages from an empty payload"
        );
    }

    let harness = GatewayHarness::spawn().await?;
    for platform in RELAY_GATEWAY_PLATFORMS {
        let path = format!("/webhooks/{platform}");
        assert_fail_closed_webhook(&harness, &path).await?;
    }

    let authenticated = GatewayHarness::spawn_with_tokens(
        Some(EMAIL_TEST_WEBHOOK_TOKEN),
        Some(HOME_ASSISTANT_TEST_WEBHOOK_TOKEN),
    )
    .await?;
    let email_authorization = format!("Bearer {EMAIL_TEST_WEBHOOK_TOKEN}");
    let email_headers = [("authorization", email_authorization.as_str())];
    let email_status = authenticated
        .post_status("/webhooks/email", &email_headers)
        .await?;
    assert_eq!(
        email_status, 403,
        "email webhook ingress must fail closed with 403 until trust-from-header is explicitly enabled"
    );
    let home_assistant_status = authenticated
        .post_status("/webhooks/home_assistant", &[])
        .await?;
    assert_eq!(
        home_assistant_status, 401,
        "home_assistant webhook ingress must require its configured bearer token"
    );
    Ok(())
}

#[tokio::test]
async fn core_platform_coverage_requires_per_platform_native_test() -> Result<(), Box<dyn Error>> {
    assert_eq!(
        CORE_PLATFORM_PARSERS.len(),
        CORE_NATIVE_GATEWAY_PLATFORMS.len(),
        "the core parser table must name every core webhook platform exactly once"
    );
    let empty = json!({});
    let harness = GatewayHarness::spawn().await?;
    for platform in CORE_NATIVE_GATEWAY_PLATFORMS {
        let Some(parse_empty) = core_parser_for(platform) else {
            panic!("core platform {platform} must expose a public hermes-platforms webhook parser");
        };
        assert!(
            parse_empty(&empty),
            "core platform {platform} parser must not fabricate messages from an empty payload"
        );
        let path = format!("/webhooks/{platform}");
        assert_fail_closed_webhook(&harness, &path).await?;
    }
    Ok(())
}
