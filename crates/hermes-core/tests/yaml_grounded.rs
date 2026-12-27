#![forbid(unsafe_code)]
//! Integration tests for the hardened YAML pre-parse guard.

use hermes_core::reject_yaml_aliases;

#[test]
fn test_accepts_plain_scalars_and_mappings() {
    let doc = "name: example\ncount: 3\nnested:\n  flag: true\n";
    assert!(matches!(reject_yaml_aliases(doc), Ok(())));
}

#[test]
fn test_accepts_sequences_and_comments() {
    let doc = "# leading comment\nitems:\n  - alpha\n  - beta # trailing\n";
    assert!(matches!(reject_yaml_aliases(doc), Ok(())));
}

#[test]
fn test_accepts_quoted_ampersand_and_asterisk_text() {
    let doc = "double: \"&not-an-anchor\"\nsingle: '*not-an-alias'\nplain: a & b\n";
    assert!(matches!(reject_yaml_aliases(doc), Ok(())));
}

#[test]
fn test_accepts_block_scalars() {
    let literal = "script: |\n  echo one\n  echo two\n";
    let folded = "note: >\n  folded text\n";
    assert!(matches!(reject_yaml_aliases(literal), Ok(())));
    assert!(matches!(reject_yaml_aliases(folded), Ok(())));
}

#[test]
fn test_rejects_anchors_and_aliases_with_security_errors() {
    let anchor = "base: &anchor value\n";
    let alias = "copy: *anchor\n";
    assert!(matches!(
        reject_yaml_aliases(anchor),
        Err(error) if error.to_string().contains("anchors and aliases")
    ));
    assert!(matches!(
        reject_yaml_aliases(alias),
        Err(error) if error.to_string().contains("anchors and aliases")
    ));
}

#[test]
fn test_rejects_merge_keys_with_security_error() {
    let merge = "<<: *base\n";
    assert!(matches!(
        reject_yaml_aliases(merge),
        Err(error) if error.to_string().contains("merge keys")
    ));
}

#[test]
fn test_rejects_unicode_line_breaks_with_security_errors() {
    let nel = "a: 1\u{0085}b: 2";
    let ls = "a: 1\u{2028}b: 2";
    let ps = "a: 1\u{2029}b: 2";
    assert!(matches!(
        reject_yaml_aliases(nel),
        Err(error) if error.to_string().contains("Unicode line break")
    ));
    assert!(matches!(
        reject_yaml_aliases(ls),
        Err(error) if error.to_string().contains("Unicode line break")
    ));
    assert!(matches!(
        reject_yaml_aliases(ps),
        Err(error) if error.to_string().contains("Unicode line break")
    ));
}
