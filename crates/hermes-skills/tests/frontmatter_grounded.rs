#![forbid(unsafe_code)]
//! Integration tests for hermes_skills frontmatter parsing and rendering.

use hermes_skills::frontmatter::{
    ParsedSkill, SkillFrontmatter, parse_skill_markdown, render_skill_markdown,
};

#[test]
fn parse_valid_frontmatter_extracts_fields() {
    let raw = "---\nname: test-skill\ndescription: A test skill\nversion: 1.0.0\nauthor: dev\ntags:\n  - alpha\n  - beta\ncategory: tools\ntriggers:\n  - trigger1\n---\nBody content here.";
    let result = parse_skill_markdown(raw);
    assert!(result.is_ok());
    let parsed = result.unwrap_or_else(|_| ParsedSkill {
        frontmatter: SkillFrontmatter::default(),
        body: String::new(),
        content_sha256: String::new(),
    });
    assert_eq!(parsed.frontmatter.name, "test-skill");
    assert_eq!(parsed.frontmatter.description, "A test skill");
    assert_eq!(parsed.frontmatter.version.as_deref(), Some("1.0.0"));
    assert_eq!(parsed.frontmatter.author.as_deref(), Some("dev"));
    assert_eq!(
        parsed.frontmatter.tags,
        vec!["alpha".to_string(), "beta".to_string()]
    );
    assert_eq!(parsed.frontmatter.category.as_deref(), Some("tools"));
    assert_eq!(parsed.frontmatter.triggers, vec!["trigger1".to_string()]);
    assert_eq!(parsed.body, "Body content here.");
}

#[test]
fn parse_missing_opening_delimiter_fails() {
    let raw = "name: test-skill\ndescription: missing open\n---\nBody.";
    let result = parse_skill_markdown(raw);
    assert!(result.is_err());
}

#[test]
fn parse_missing_closing_delimiter_fails() {
    let raw = "---\nname: test-skill\ndescription: missing close\nBody.";
    let result = parse_skill_markdown(raw);
    assert!(result.is_err());
}

#[test]
fn parse_empty_frontmatter_fields_default() {
    let raw = "---\nname: minimal\ndescription: minimal skill\n---\nBody.";
    let result = parse_skill_markdown(raw);
    assert!(result.is_ok());
    let parsed = result.unwrap_or_else(|_| ParsedSkill {
        frontmatter: SkillFrontmatter::default(),
        body: String::new(),
        content_sha256: String::new(),
    });
    assert_eq!(parsed.frontmatter.name, "minimal");
    assert_eq!(parsed.frontmatter.description, "minimal skill");
    assert_eq!(parsed.frontmatter.version, None);
    assert_eq!(parsed.frontmatter.author, None);
    assert_eq!(parsed.frontmatter.tags.len(), 0);
    assert_eq!(parsed.frontmatter.category, None);
    assert_eq!(parsed.frontmatter.triggers.len(), 0);
}

#[test]
fn parse_malformed_yaml_in_frontmatter_fails() {
    let raw = "---\nname: [unclosed\ndescription: bad yaml\n---\nBody.";
    let result = parse_skill_markdown(raw);
    assert!(result.is_err());
}

#[test]
fn render_roundtrip_preserves_fields() {
    let fm = SkillFrontmatter {
        name: "roundtrip".to_string(),
        description: "roundtrip test".to_string(),
        version: Some("2.0.0".to_string()),
        author: Some("author".to_string()),
        tags: vec!["tag1".to_string()],
        category: Some("cat".to_string()),
        triggers: vec!["trig".to_string()],
    };
    let body = "Rendered body.";
    let rendered = render_skill_markdown(&fm, body);
    assert!(rendered.is_ok());
    let rendered_str = rendered.unwrap_or_default();
    let reparsed = parse_skill_markdown(&rendered_str);
    assert!(reparsed.is_ok());
    let parsed = reparsed.unwrap_or_else(|_| ParsedSkill {
        frontmatter: SkillFrontmatter::default(),
        body: String::new(),
        content_sha256: String::new(),
    });
    assert_eq!(parsed.frontmatter.name, "roundtrip");
    assert_eq!(parsed.frontmatter.description, "roundtrip test");
    assert_eq!(parsed.frontmatter.version.as_deref(), Some("2.0.0"));
    assert_eq!(parsed.frontmatter.author.as_deref(), Some("author"));
    assert_eq!(parsed.frontmatter.tags, vec!["tag1".to_string()]);
    assert_eq!(parsed.frontmatter.category.as_deref(), Some("cat"));
    assert_eq!(parsed.frontmatter.triggers, vec!["trig".to_string()]);
    assert_eq!(parsed.body, "Rendered body.");
}

#[test]
fn parse_boundary_empty_body() {
    let raw = "---\nname: empty-body\ndescription: no body\n---\n";
    let result = parse_skill_markdown(raw);
    assert!(result.is_ok());
    let parsed = result.unwrap_or_else(|_| ParsedSkill {
        frontmatter: SkillFrontmatter::default(),
        body: String::new(),
        content_sha256: String::new(),
    });
    assert_eq!(parsed.frontmatter.name, "empty-body");
    assert_eq!(parsed.body, "");
}

#[test]
fn parse_boundary_multiline_description() {
    let raw = "---\nname: multi\ndescription: line one\n  line two\n---\nBody.";
    let result = parse_skill_markdown(raw);
    assert!(result.is_ok());
    let parsed = result.unwrap_or_else(|_| ParsedSkill {
        frontmatter: SkillFrontmatter::default(),
        body: String::new(),
        content_sha256: String::new(),
    });
    assert_eq!(parsed.frontmatter.name, "multi");
    assert!(parsed.frontmatter.description.contains("line one"));
}
