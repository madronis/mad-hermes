#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Catalog-entry contract parity against the latest reviewed upstream listings.
//!
//! The upstream plugin catalog lists entries as `plugin-catalog/<name>.yaml`
//! with a pinned 40-hex commit, a repository plus optional subdirectory, and a
//! review tier; the listing text carries the disclosure prose (what the plugin
//! sends, stores and can change), which stays listing payload the Rust catalog
//! contract does not parse. What the contract does model - entry names and file
//! names, same-source identity, reviewed pins, tiers and the update offer - is
//! pinned here against the real reviewed listing data:
//!
//! * the `rea` listing across its reviewed pin bump (the 7.1.0 commit moving to
//!   the 7.2.0 commit, whose listing keeps the PTY and npx disclosure),
//! * the listings whose disclosure text was reviewed for the 1222 batch,
//!   including the deep monorepo subdirectory, an untiered listing, and a
//!   41-byte name, and
//! * the newly reviewed listings and pin bumps: `strata` (a third nested
//!   subdirectory), `opendockit` 0.4.5 and `loredocs` 0.1.37, each of which only
//!   ever satisfies the contract at the exact reviewed commit.
//!
//! Ports the catalog-contract rules of the upstream listing validator
//! (`scripts/validate_plugin_catalog.py`) and the runtime catalog model
//! (`hermes_cli/plugin_catalog.py`) as far as the Rust contract models them.

use hermes_ecosystem::plugins::{
    PluginCatalogBlock, PluginCatalogClaims, PluginCatalogDocument, PluginCatalogEntry,
    PluginCatalogLinkMode, PluginInstallRecord, at_catalog_pin, catalog_block_for_install,
    catalog_migration_block, catalog_update_available, held_with_ref,
    is_plugin_catalog_removed_file, read_catalog_provenance, recorded_catalog_name,
    same_source_link, validate_plugin_catalog_entry_file_name, validate_plugin_catalog_entry_name,
};

/// Repository carrying the `rea` listing.
const REA_REPO: &str = "https://github.com/NousResearch/hermes-official-plugins";
/// Subdirectory of the `rea` listing inside that repository.
const REA_SUBDIR: &str = "rea";
/// The 7.1.0 reviewed pin the `rea` listing moved off.
const REA_PIN_7_1: &str = "76b76ff8b7a872b62d8fcc35f4b81dfa68a9aae1";
/// The 7.2.0 reviewed pin the `rea` listing moved to.
const REA_PIN_7_2: &str = "b1d6cd07a49ff3bc756e6ff44a5c9e612d3f1585";
/// Card image pinned to the 7.1.0 commit.
const REA_IMAGE_7_1: &str = "https://raw.githubusercontent.com/NousResearch/hermes-official-plugins/76b76ff8b7a872b62d8fcc35f4b81dfa68a9aae1/assets/rea.jpg";
/// Card image pinned to the 7.2.0 commit.
const REA_IMAGE_7_2: &str = "https://raw.githubusercontent.com/NousResearch/hermes-official-plugins/b1d6cd07a49ff3bc756e6ff44a5c9e612d3f1585/assets/rea.jpg";

/// One reviewed listing, as far as the Rust catalog contract models it.
struct ReviewedListing {
    /// Catalog entry name (`[a-z0-9_-]{1,64}`).
    name: &'static str,
    /// Repository URL the listing installs from.
    repo: &'static str,
    /// Directory inside the repository that holds the plugin.
    subdir: &'static str,
    /// Reviewed 40-hex commit the listing pins.
    sha: &'static str,
    /// Review tier; empty falls back to `community`.
    tier: &'static str,
}

/// The listings whose disclosure text the 1222 review pass touched.
const REVIEWED_LISTINGS: &[ReviewedListing] = &[
    ReviewedListing {
        name: "blotato",
        repo: "https://github.com/blotato/blotato-mcp",
        subdir: "",
        sha: "81dbb75b441419d35b191c6be974eee0a709f479",
        tier: "",
    },
    ReviewedListing {
        name: "caduceus",
        repo: "https://github.com/electricsheephq/caduceus",
        subdir: "",
        sha: "dbdf871f9ce8494b19f5bf7ad37de15822b518f7",
        tier: "community",
    },
    ReviewedListing {
        name: "canvas-lms",
        repo: "https://github.com/LilKurisuu/hermes-canvas-lms",
        subdir: "",
        sha: "a44cc7de368236c7fbf527883c5ca481429a2185",
        tier: "community",
    },
    ReviewedListing {
        name: "capability-leases",
        repo: "https://github.com/1nc0gn30/hermes-capability-leases",
        subdir: "",
        sha: "ffdb9f169d9b6dbbd8fab31ab0b3221508e1a777",
        tier: "community",
    },
    ReviewedListing {
        name: "cognee",
        repo: "https://github.com/topoteretes/cognee",
        subdir: "cognee-integrations/integrations/hermes-agent",
        sha: "00d11bdb02be245dc0aaadec47860c10a235763b",
        tier: "community",
    },
    ReviewedListing {
        name: "heartbeat2",
        repo: "https://github.com/electricsheephq/heartbeat2",
        subdir: "",
        sha: "93f9f0307a3089669762de02e7c013414e454d13",
        tier: "community",
    },
    ReviewedListing {
        name: "hermes-mobile-voice",
        repo: "https://github.com/sergo565456/hermes-mobile-voice",
        subdir: "",
        sha: "2ae9c474f697c7ba27b7f6dea3f1b77ebb0d0e15",
        tier: "community",
    },
    ReviewedListing {
        name: "lumoauth",
        repo: "https://github.com/lumoauth/hermes",
        subdir: "",
        sha: "51833756ce4fca4bc6b99951ad5e40f5b0f5a74a",
        tier: "community",
    },
    ReviewedListing {
        name: "lusor",
        repo: "https://github.com/lusor-ai/lusor",
        subdir: "plugins/lusor",
        sha: "851b771b90660cb868e9d88c323b62d094e00ec6",
        tier: "community",
    },
    ReviewedListing {
        name: "loredocs",
        repo: "https://github.com/labyrinth-analytics/loredocs",
        subdir: "integrations/hermes",
        sha: "0654bc8e3804fd05218182b47ae00fb336d0bb1d",
        tier: "community",
    },
    ReviewedListing {
        name: "market-desk",
        repo: "https://github.com/NousResearch/hermes-labs-plugins",
        subdir: "market-desk",
        sha: "928f26bbb461baac80b9cefe540a2ccb71596add",
        tier: "community",
    },
    ReviewedListing {
        name: "model-explainer",
        repo: "https://github.com/tuancookiez-hub/hermes-model-explainer",
        subdir: "",
        sha: "211340b394a675291c0e5572b516c08821a3139e",
        tier: "community",
    },
    ReviewedListing {
        name: "model-router",
        repo: "https://github.com/metamindedu/hermes-model-router",
        subdir: "",
        sha: "68b0d9147aa0fb2f507c45ddfdb0e9877d172100",
        tier: "community",
    },
    ReviewedListing {
        name: "opendockit",
        repo: "https://github.com/hyeonsang010716/OpenDocKit",
        subdir: "plugins/hermes-plugin",
        sha: "5d946c6a7a5422ce320f9082e3fba13add3e9dd6",
        tier: "community",
    },
    ReviewedListing {
        name: "oyeh",
        repo: "https://github.com/amkentech/oyeh",
        subdir: "",
        sha: "b592f67741c432c53a51bb35196c95a7a38f39c4",
        tier: "community",
    },
    ReviewedListing {
        name: "pollinations",
        repo: "https://github.com/greythx/hermes-pollinations",
        subdir: "",
        sha: "0604483b3f21afa3b56fa226dfe1736005573215",
        tier: "community",
    },
    ReviewedListing {
        name: "review-queue",
        repo: "https://github.com/Riversid17/hermes-review-queue",
        subdir: "",
        sha: "96319ecaf4d08733cef8978ef6f4d07d8ac561e4",
        tier: "community",
    },
    ReviewedListing {
        name: "roam",
        repo: "https://github.com/WonderInventions/roam-plugins",
        subdir: "hermes",
        sha: "2dde5f56d5c567a2dc5e4aad6ef3515dbeb1f431",
        tier: "community",
    },
    ReviewedListing {
        name: "strata",
        repo: "https://github.com/oren198/Strata",
        subdir: "integrations/hermes/plugin/strata",
        sha: "af137759e3cd1af6fc5311c3ca6833e1386b5d39",
        tier: "community",
    },
    ReviewedListing {
        name: "study-spaces",
        repo: "https://github.com/whg20001/study_space_pluging",
        subdir: "",
        sha: "058ae0b21fb7878edc9404b6ac4fcf83daaf1ca4",
        tier: "community",
    },
    ReviewedListing {
        name: "todbites",
        repo: "https://github.com/ishank26/todbites-hermes",
        subdir: "hermes-plugin",
        sha: "3a5eeb77cba90e1c7a53d85892ef36489620fb38",
        tier: "community",
    },
    ReviewedListing {
        name: "umi-custom-qwen4-template-injection-guard",
        repo: "https://github.com/freepository/UMI-custom-Qwen4-template-injection-guard",
        subdir: "",
        sha: "d2a6eea4b2baf47e6670bc319304f877bf2a2137",
        tier: "community",
    },
    ReviewedListing {
        name: "whatsync",
        repo: "https://github.com/whatsync/whatsync",
        subdir: "hermes",
        sha: "6884e67961554273a353f602a131abe650494987",
        tier: "community",
    },
    ReviewedListing {
        name: "zapier",
        repo: "https://github.com/zapier/mcp",
        subdir: "plugins/hermes",
        sha: "d42ab6bdab59320619ca3c830a74365c35017f28",
        tier: "community",
    },
];

/// Convert one reviewed listing into the contract's entry model.
fn listing_entry(listing: &ReviewedListing) -> PluginCatalogEntry {
    PluginCatalogEntry {
        name: listing.name.to_owned(),
        repo: listing.repo.to_owned(),
        subdir: listing.subdir.to_owned(),
        sha: listing.sha.to_owned(),
        tier: listing.tier.to_owned(),
    }
}

/// The `repo#subdir` source an install of `listing` records.
fn listing_source(listing: &ReviewedListing) -> String {
    if listing.subdir.is_empty() {
        listing.repo.to_owned()
    } else {
        format!("{}#{}", listing.repo, listing.subdir)
    }
}

/// Whether a card image is HTTPS on an exact host allowed by the listing contract.
fn image_is_github_hosted(url: &str) -> bool {
    let Ok(parsed) = url::Url::parse(url) else {
        return false;
    };
    parsed.scheme() == "https"
        && parsed.host_str().is_some_and(|host| {
            [
                "raw.githubusercontent.com",
                "github.com",
                "user-images.githubusercontent.com",
                "camo.githubusercontent.com",
            ]
            .contains(&host)
        })
}

/// Whether an image URL carries a canonical commit as one complete path segment.
fn image_has_commit_pin(url: &str, pin: &str) -> bool {
    if pin.len() != 40 || !pin.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return false;
    }
    let Ok(parsed) = url::Url::parse(url) else {
        return false;
    };
    parsed
        .path_segments()
        .is_some_and(|mut segments| segments.any(|segment| segment.eq_ignore_ascii_case(pin)))
}

#[test]
fn rea_listing_survives_the_reviewed_pin_bump() {
    let listing_7_1 = PluginCatalogEntry {
        name: "rea".to_owned(),
        repo: REA_REPO.to_owned(),
        subdir: REA_SUBDIR.to_owned(),
        sha: REA_PIN_7_1.to_owned(),
        tier: "official".to_owned(),
    };
    let listing_7_2 = PluginCatalogEntry {
        name: "rea".to_owned(),
        repo: REA_REPO.to_owned(),
        subdir: REA_SUBDIR.to_owned(),
        sha: REA_PIN_7_2.to_owned(),
        tier: "official".to_owned(),
    };

    // The entry's file and name keep the catalog grammar, and the removal
    // list is never an entry file.
    assert!(validate_plugin_catalog_entry_name("rea").is_ok());
    assert!(validate_plugin_catalog_entry_file_name("rea.yaml", "rea").is_ok());
    assert!(!is_plugin_catalog_removed_file("rea.yaml"));
    assert!(is_plugin_catalog_removed_file("removed.yaml"));

    // An install through the 7.1.0 listing records the pin it satisfied.
    let at_7_1 = catalog_block_for_install(&listing_7_1, REA_PIN_7_1, None)
        .unwrap_or_else(|| panic!("an install through the listing records a block"));
    assert_eq!(at_7_1.pin, REA_PIN_7_1);
    assert_eq!(at_7_1.tier, "official");
    assert!(!catalog_update_available(&at_7_1, &listing_7_1));

    // The reviewed pin moves to the 7.2.0 commit: the same install is now off
    // the pin, so the catalog card offers the new pin.
    assert!(catalog_update_available(&at_7_1, &listing_7_2));

    // A fresh install through the bumped listing at its pin satisfies it.
    let at_7_2 = catalog_block_for_install(&listing_7_2, REA_PIN_7_2, None).unwrap();
    assert_eq!(at_7_2.pin, REA_PIN_7_2);
    assert!(!catalog_update_available(&at_7_2, &listing_7_2));

    // An install deliberately kept at the old commit records no pin, and the
    // reviewed pin is offered to it.
    let off_pin = catalog_block_for_install(&listing_7_2, REA_PIN_7_1, None).unwrap();
    assert_eq!(off_pin.pin, "");
    assert!(catalog_update_available(&off_pin, &listing_7_2));

    // Pin matching is commit identity: case-insensitive hex, never an empty
    // pin, and the old commit is not the new pin.
    assert!(at_catalog_pin(
        &REA_PIN_7_2.to_ascii_uppercase(),
        "",
        REA_PIN_7_2
    ));
    assert!(!at_catalog_pin(REA_PIN_7_2, "", ""));
    assert!(!at_catalog_pin(REA_PIN_7_1, REA_PIN_7_1, REA_PIN_7_2));
}

#[test]
fn mutable_names_never_satisfy_a_reviewed_catalog_pin() {
    let mut entry = PluginCatalogEntry {
        name: "rea".to_owned(),
        repo: REA_REPO.to_owned(),
        subdir: REA_SUBDIR.to_owned(),
        sha: REA_PIN_7_1.to_owned(),
        tier: "official".to_owned(),
    };

    for mutable in ["main", "v1.0"] {
        entry.sha = mutable.to_owned();
        let document = PluginCatalogDocument::new(vec![entry.clone()]);
        assert!(document.entry("rea").is_none());
        assert!(
            document
                .same_source(&format!("{REA_REPO}#{REA_SUBDIR}"))
                .is_none()
        );
        assert!(catalog_block_for_install(&entry, mutable, None).is_none());
        assert!(catalog_block_for_install(&entry, REA_PIN_7_1, None).is_none());
        assert!(!at_catalog_pin(mutable, mutable, mutable));
        assert!(!at_catalog_pin(REA_PIN_7_1, REA_PIN_7_1, mutable));
        assert!(!at_catalog_pin(mutable, mutable, REA_PIN_7_1));
    }

    entry.sha = REA_PIN_7_1.to_owned();
    for revision in ["main", "v1.0"] {
        assert!(catalog_block_for_install(&entry, revision, None).is_none());
    }
    let off_pin = catalog_block_for_install(&entry, REA_PIN_7_2, Some("main")).unwrap();
    assert_eq!(off_pin.pin, "");
}

#[test]
fn rea_card_image_stays_pinned_to_the_entry_commit() {
    // Both card images have an allowed host and carry the exact commit segment.
    for (image, pin) in [(REA_IMAGE_7_1, REA_PIN_7_1), (REA_IMAGE_7_2, REA_PIN_7_2)] {
        assert!(image_is_github_hosted(image));
        assert!(image_has_commit_pin(image, pin));
    }
    assert!(!image_has_commit_pin(REA_IMAGE_7_2, REA_PIN_7_1));
    assert!(!image_has_commit_pin(REA_IMAGE_7_1, REA_PIN_7_2));
}

#[test]
fn card_images_require_an_exact_allowed_host_and_commit_path_segment() {
    for host in [
        "raw.githubusercontent.com",
        "github.com",
        "user-images.githubusercontent.com",
        "camo.githubusercontent.com",
    ] {
        let image = format!("https://{host}/owner/repo/{REA_PIN_7_1}/assets/rea.jpg");
        assert!(image_is_github_hosted(&image));
        assert!(image_has_commit_pin(&image, REA_PIN_7_1));
    }

    for image in [
        format!("http://raw.githubusercontent.com/owner/repo/{REA_PIN_7_1}/assets/rea.jpg"),
        format!(
            "https://raw.githubusercontent.com.evil.invalid/owner/repo/{REA_PIN_7_1}/assets/rea.jpg"
        ),
        format!(
            "https://raw.githubusercontent.com@evil.invalid/owner/repo/{REA_PIN_7_1}/assets/rea.jpg"
        ),
        format!("https://evil.invalid/owner/repo/{REA_PIN_7_1}/assets/rea.jpg"),
    ] {
        assert!(!image_is_github_hosted(&image), "{image}");
    }

    let query_pin = format!(
        "https://raw.githubusercontent.com/owner/repo/main/assets/rea.jpg?ref={REA_PIN_7_1}"
    );
    let fragment_pin =
        format!("https://raw.githubusercontent.com/owner/repo/main/assets/rea.jpg#{REA_PIN_7_1}");
    let segment_suffix =
        format!("https://raw.githubusercontent.com/owner/repo/{REA_PIN_7_1}-suffix/assets/rea.jpg");
    for image in [query_pin, fragment_pin, segment_suffix] {
        assert!(image_is_github_hosted(&image));
        assert!(!image_has_commit_pin(&image, REA_PIN_7_1), "{image}");
    }
}

#[test]
fn reviewed_disclosure_listings_hold_a_well_formed_catalog_identity() {
    let entries: Vec<PluginCatalogEntry> = REVIEWED_LISTINGS.iter().map(listing_entry).collect();
    let document = PluginCatalogDocument::new(entries);

    for listing in REVIEWED_LISTINGS {
        let file = format!("{}.yaml", listing.name);
        assert!(
            !is_plugin_catalog_removed_file(&file),
            "{file} is an entry file"
        );
        assert!(
            validate_plugin_catalog_entry_file_name(&file, listing.name).is_ok(),
            "{file} follows the entry contract"
        );

        // The reviewed pin is 40 lowercase hex characters and matches itself.
        assert_eq!(listing.sha.len(), 40, "{} pins a commit", listing.name);
        assert!(
            listing
                .sha
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()),
            "{} pins a lowercase-hex commit",
            listing.name
        );
        assert!(at_catalog_pin(listing.sha, listing.sha, listing.sha));

        // Identity: the entry answers to its name and to the repo#subdir
        // source an install records, across the spellings that normalize.
        let entry = document
            .entry(listing.name)
            .unwrap_or_else(|| panic!("{} answers by name", listing.name));
        assert_eq!(entry.repo, listing.repo);
        assert_eq!(entry.subdir, listing.subdir);
        let source = listing_source(listing);
        assert_eq!(
            document
                .same_source(source.as_str())
                .map(|found| found.name.as_str()),
            Some(listing.name)
        );
        // A `.git`-suffixed repository spelling claims the same entry.
        let dotted = if listing.subdir.is_empty() {
            format!("{}.git", listing.repo)
        } else {
            format!("{}.git#{}", listing.repo, listing.subdir)
        };
        assert_eq!(
            document
                .same_source(dotted.as_str())
                .map(|found| found.name.as_str()),
            Some(listing.name),
            "{}'s .git spelling claims the same entry",
            listing.name
        );
    }

    // The untiered listing reads as community on the block it gives an
    // install, while every tiered listing keeps its own tier.
    let blotato = document.entry("blotato").unwrap();
    let block = catalog_block_for_install(blotato, blotato.sha.as_str(), None).unwrap();
    assert_eq!(block.tier, "");
    assert_eq!(block.tier_or_community(), "community");
    let cognee = document.entry("cognee").unwrap();
    let block = catalog_block_for_install(cognee, cognee.sha.as_str(), None).unwrap();
    assert_eq!(block.tier, "community");
    assert_eq!(block.tier_or_community(), "community");
}

#[test]
fn pinned_repo_link_install_of_a_reviewed_listing_reads_as_its_entry() {
    let entries: Vec<PluginCatalogEntry> = REVIEWED_LISTINGS.iter().map(listing_entry).collect();
    let document = PluginCatalogDocument::new(entries);
    let pass = document.pass();
    let zapier = REVIEWED_LISTINGS
        .iter()
        .find(|listing| listing.name == "zapier")
        .unwrap();

    // A pinned clone of the zapier listing's own repository and subdirectory.
    let record = PluginInstallRecord {
        source: listing_source(zapier),
        revision: zapier.sha.to_owned(),
        pinned: true,
        ..PluginInstallRecord::default()
    };
    let mut claims = PluginCatalogClaims::new();
    claims.insert("mcp-copy", record.clone(), true);

    let block = same_source_link(Some("mcp-copy"), &record, pass, &claims)
        .unwrap_or_else(|| panic!("a pinned clone of the entry's source reads as the entry"));
    assert_eq!(block.name, "zapier");
    assert_eq!(block.pin, zapier.sha);
    assert_eq!(block.tier_or_community(), "community");

    // Stored-only provenance never computes the link; the visible mode does,
    // and a read-only check resolves the same identity without writing it.
    assert!(
        read_catalog_provenance(
            "mcp-copy",
            &record,
            PluginCatalogLinkMode::StoredOnly,
            pass,
            &claims
        )
        .is_none()
    );
    let visible = read_catalog_provenance(
        "mcp-copy",
        &record,
        PluginCatalogLinkMode::IncludeComputed,
        pass,
        &claims,
    )
    .unwrap();
    assert_eq!(visible.name, "zapier");
    assert_eq!(
        recorded_catalog_name("mcp-copy", &record, pass, &claims).as_deref(),
        Some("zapier")
    );

    // A second installed copy of the same source claims the entry, so the
    // computed link declines for the first copy.
    let mut two_claims = PluginCatalogClaims::new();
    two_claims.insert("first-copy", record.clone(), true);
    two_claims.insert("second-copy", record.clone(), true);
    assert!(
        same_source_link(Some("first-copy"), &record, pass, &two_claims).is_none(),
        "an entry owned by another installed copy is not linked"
    );
}

#[test]
fn catalog_update_offers_require_canonical_installed_and_reviewed_commits() {
    let entry = PluginCatalogEntry {
        name: "rea".to_owned(),
        repo: REA_REPO.to_owned(),
        subdir: REA_SUBDIR.to_owned(),
        sha: REA_PIN_7_2.to_owned(),
        tier: "official".to_owned(),
    };
    let block = catalog_block_for_install(&entry, REA_PIN_7_1, None).unwrap();
    assert!(catalog_update_available(&block, &entry));

    let mut mutable_block = block.clone();
    mutable_block.sha = "main".to_owned();
    assert!(!catalog_update_available(&mutable_block, &entry));

    let mut mutable_entry = entry;
    mutable_entry.sha = "main".to_owned();
    assert!(!catalog_update_available(&block, &mutable_entry));
}

#[test]
fn legacy_catalog_provenance_requires_a_canonical_revision() {
    let entry = PluginCatalogEntry {
        name: "rea".to_owned(),
        repo: REA_REPO.to_owned(),
        subdir: REA_SUBDIR.to_owned(),
        sha: REA_PIN_7_1.to_owned(),
        tier: "official".to_owned(),
    };
    let document = PluginCatalogDocument::new(vec![entry]);
    let pass = document.pass();
    let claims = PluginCatalogClaims::new();
    let mut record = PluginInstallRecord {
        source: format!("{REA_REPO}#{REA_SUBDIR}"),
        revision: "main".to_owned(),
        pinned: true,
        catalog_name: Some("rea".to_owned()),
        catalog_tier: Some("official".to_owned()),
        ..PluginInstallRecord::default()
    };

    for mode in [
        PluginCatalogLinkMode::StoredOnly,
        PluginCatalogLinkMode::IncludeComputed,
    ] {
        assert!(read_catalog_provenance("rea", &record, mode, pass, &claims).is_none());
    }

    record.revision = REA_PIN_7_1.to_owned();
    let block = read_catalog_provenance(
        "rea",
        &record,
        PluginCatalogLinkMode::StoredOnly,
        pass,
        &claims,
    )
    .unwrap();
    assert_eq!(block.pin, REA_PIN_7_1);
    assert_eq!(block.sha, REA_PIN_7_1);
}

#[test]
fn held_catalog_records_fail_closed_on_mutable_pins() {
    let entry = PluginCatalogEntry {
        name: "rea".to_owned(),
        repo: REA_REPO.to_owned(),
        subdir: REA_SUBDIR.to_owned(),
        sha: REA_PIN_7_1.to_owned(),
        tier: "official".to_owned(),
    };
    let document = PluginCatalogDocument::new(vec![entry]);
    let pass = document.pass();
    let claims = PluginCatalogClaims::new();
    let mut record = PluginInstallRecord {
        source: format!("{REA_REPO}#{REA_SUBDIR}"),
        revision: REA_PIN_7_1.to_owned(),
        pinned: true,
        catalog: Some(PluginCatalogBlock {
            name: "rea".to_owned(),
            repo: REA_REPO.to_owned(),
            tier: "official".to_owned(),
            pin: "main".to_owned(),
            sha: REA_PIN_7_1.to_owned(),
        }),
        ..PluginInstallRecord::default()
    };
    assert!(held_with_ref(&record, pass, &claims));

    record.catalog = None;
    record.catalog_name = Some("rea".to_owned());
    assert!(!held_with_ref(&record, pass, &claims));
    record.revision = "main".to_owned();
    assert!(held_with_ref(&record, pass, &claims));
}

#[test]
fn catalog_migrations_reject_mutable_candidate_and_stored_pins() {
    let entry = PluginCatalogEntry {
        name: "rea".to_owned(),
        repo: REA_REPO.to_owned(),
        subdir: REA_SUBDIR.to_owned(),
        sha: REA_PIN_7_1.to_owned(),
        tier: "official".to_owned(),
    };
    let block = catalog_block_for_install(&entry, REA_PIN_7_1, None).unwrap();
    let expected = PluginInstallRecord {
        source: format!("{REA_REPO}#{REA_SUBDIR}"),
        revision: REA_PIN_7_1.to_owned(),
        pinned: true,
        ..PluginInstallRecord::default()
    };
    assert_eq!(
        catalog_migration_block(&expected, &expected, &block),
        Some(block.clone())
    );

    let mut mutable_sha = block.clone();
    mutable_sha.sha = "main".to_owned();
    assert!(catalog_migration_block(&expected, &expected, &mutable_sha).is_none());
    let mut mutable_pin = block.clone();
    mutable_pin.pin = "main".to_owned();
    assert!(catalog_migration_block(&expected, &expected, &mutable_pin).is_none());

    for stored in [mutable_sha, mutable_pin] {
        let mut current = expected.clone();
        current.catalog = Some(stored);
        assert!(catalog_migration_block(&expected, &current, &block).is_none());
    }
}

/// Catalog names added or repinned in the latest reviewed batch.
const NEWEST_REVIEWED_LISTINGS: [&str; 4] = ["loredocs", "market-desk", "opendockit", "strata"];

/// One reviewed listing by name.
fn reviewed_listing(name: &str) -> &'static ReviewedListing {
    REVIEWED_LISTINGS
        .iter()
        .find(|listing| listing.name == name)
        .unwrap_or_else(|| panic!("{name} is a reviewed listing"))
}

#[test]
fn the_newest_reviewed_listings_install_only_at_their_exact_commit() {
    let entries: Vec<PluginCatalogEntry> = REVIEWED_LISTINGS.iter().map(listing_entry).collect();
    let document = PluginCatalogDocument::new(entries);

    for name in NEWEST_REVIEWED_LISTINGS {
        let listing = reviewed_listing(name);
        let entry = document
            .entry(name)
            .unwrap_or_else(|| panic!("{name} resolves by name"));
        assert_eq!(entry.sha, listing.sha);
        assert_eq!(entry.repo, listing.repo);
        assert_eq!(entry.subdir, listing.subdir);
        assert_eq!(entry.tier, "community");

        // The recorded `repo#subdir` source of a nested listing claims it, so a
        // deep monorepo subdirectory links to the install it made.
        let source = listing_source(listing);
        assert_eq!(
            document
                .same_source(source.as_str())
                .map(|found| found.name.as_str()),
            Some(name)
        );

        // Only the reviewed commit satisfies the entry, and an install off it
        // is offered the reviewed pin.
        let at_pin = catalog_block_for_install(entry, listing.sha, None)
            .unwrap_or_else(|| panic!("{name} installs at its reviewed commit"));
        assert_eq!(at_pin.pin, listing.sha);
        assert_eq!(at_pin.sha, listing.sha);
        assert!(!catalog_update_available(&at_pin, entry));

        let off_pin = catalog_block_for_install(entry, REA_PIN_7_1, None)
            .unwrap_or_else(|| panic!("{name} records an install at another commit"));
        assert_eq!(off_pin.pin, "");
        assert!(catalog_update_available(&off_pin, entry));
    }
}

#[test]
fn a_mutable_pin_never_resolves_a_newest_reviewed_listing() {
    for name in NEWEST_REVIEWED_LISTINGS {
        let listing = reviewed_listing(name);
        let good_block = catalog_block_for_install(&listing_entry(listing), listing.sha, None)
            .unwrap_or_else(|| panic!("{name} has a usable reviewed pin"));
        let abbreviated = listing
            .sha
            .get(..7)
            .unwrap_or_else(|| panic!("{name} pins a full commit"));

        for mutable in ["main", "master", "HEAD", "0.3.0", "v0.3.0", abbreviated] {
            let mut entry = listing_entry(listing);
            entry.sha = mutable.to_owned();

            // Any mutable spelling drops the entry from the document, so it
            // resolves by neither name nor source.
            let document = PluginCatalogDocument::new(vec![entry.clone()]);
            assert!(document.entry(name).is_none(), "{name} at {mutable}");
            assert!(
                document.same_source(&listing_source(listing)).is_none(),
                "{name} at {mutable}"
            );

            // No install satisfies a mutable pin, and the mutable pin cannot
            // name a revision that does.
            assert!(
                catalog_block_for_install(&entry, listing.sha, None).is_none(),
                "{name} at {mutable}"
            );
            assert!(
                catalog_block_for_install(&entry, mutable, None).is_none(),
                "{name} at {mutable}"
            );
            assert!(!at_catalog_pin(listing.sha, "", mutable), "{name}");
            assert!(!at_catalog_pin(mutable, mutable, mutable), "{name}");
            assert!(!catalog_update_available(&good_block, &entry), "{name}");

            // The same holds for a stored block whose pin went mutable: it is
            // not the reviewed pin, so the reviewed entry is offered again.
            let mut mutable_block = good_block.clone();
            mutable_block.pin = mutable.to_owned();
            assert!(
                catalog_update_available(&mutable_block, &listing_entry(listing)),
                "{name} at {mutable}"
            );
        }
    }
}
