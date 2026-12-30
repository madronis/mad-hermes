#!/usr/bin/env bash
#
# check-live-wiring.sh - fail-closed ratchet on declared but unconnected
# public modules.
#
# Every `pub mod <name>;` or `pub mod <name> {` in a workspace crate root
# (src/lib.rs or src/main.rs) must have a live non-test production caller.
# References are keyed by crate and module, never by a bare module name:
#
#   - in the same crate, `crate::<name>`, `self::<name>`, `super::<name>`,
#     `use <name>::`, or `<name>::` counts;
#   - in another crate or the root src tree, `<crate_ident>::<name>` or a
#     direct `use <crate_ident>::{..., <name>, ...}` member counts.
#
# Caller files outside every declared public module are reachability roots.
# References from a module-owned file become directed edges, so a dead module
# (or a cycle of dead modules) cannot unfreeze its callees.
#
# Comments, block comments, string literals, character literals, and raw
# strings are removed before matching. A module's own file and directory and
# its declaration line never count. Test code never counts: `#[cfg(test)]`
# and `#[cfg(all(test, ...))]` statement items and block items (functions,
# modules, imports, constants, fields, and similar forms) are skipped, as are
# files declared by a test-only `mod <name>;`. Test-only module declarations
# are not production modules and are excluded from the declaration set.
#
# Declared-but-unwired modules are frozen, one `crate::module` per line, in
# docs/parity/live_wiring_baseline.txt. The gate fails when an unwired module
# is absent from that file (new dead surface) or when the file names a module
# that is wired or no longer declared (stale allowance). The baseline may
# only shrink: when the baseline is tracked and a base commit is available,
# newly added baseline entries are rejected. --update-baseline rewrites the
# file atomically and exists only for an explicit integration refresh; the
# default run is strictly read-only.
#
# Determinism: LC_ALL=C, sorted listings, no network, no clock reads. Bash
# plus git, awk, and coreutils; no Python.
#
# Usage:
#   scripts/check-live-wiring.sh
#   scripts/check-live-wiring.sh --update-baseline

set -euo pipefail
export LC_ALL=C

PROGRAM="check-live-wiring.sh"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASELINE="docs/parity/live_wiring_baseline.txt"
REPORT_LIMIT=40

die() {
    printf '%s: error: %s\n' "$PROGRAM" "$*" >&2
    exit 1
}

usage() {
    cat >&2 <<USAGE
usage: scripts/${PROGRAM} [--update-baseline]

  Fail when a public module declared in a workspace crate root has no live
  non-test production caller and is not frozen in ${BASELINE}, or when that
  file names a module that is wired or no longer declared.

  --update-baseline  rewrite ${BASELINE} from the current tree
                     (explicit integration refresh only)
USAGE
}

update_baseline=0
case "${1:-}" in
    "") ;;
    -h|--help) usage; exit 0 ;;
    --update-baseline) update_baseline=1 ;;
    *)
        printf '%s: unknown argument: %s\n\n' "$PROGRAM" "${1}" >&2
        usage
        exit 2
        ;;
esac
[ "$#" -le 1 ] || die "too many arguments"

cd "$REPO_ROOT" || die "cannot enter the repository root"
git rev-parse --is-inside-work-tree >/dev/null 2>&1 \
    || die "not inside a git worktree"
for tool in awk cat chmod comm cut dirname git grep head mktemp mkdir mv rm sed sort uniq wc; do
    command -v "$tool" >/dev/null 2>&1 || die "${tool} is required"
done

WORK="$(mktemp -d "${TMPDIR:-/tmp}/check-live-wiring.XXXXXX")"
baseline_tmp=""
cleanup() {
    [ -z "$baseline_tmp" ] || rm -f "$baseline_tmp"
    rm -rf "$WORK"
}
trap cleanup EXIT

# Workspace roots: the root package (when present) plus every member listed
# under [workspace] in Cargo.toml. Source directories, not fixed one-level
# globs, define the scan scope, so nested members and members outside crates/
# are covered.
awk '
    BEGIN { in_workspace = 0; in_members = 0 }
    /^\[workspace\][[:space:]]*$/ { in_workspace = 1; next }
    /^\[/ { in_workspace = 0 }
    in_workspace && /^members[[:space:]]*=/ { in_members = 1 }
    in_members {
        line = $0
        while (match(line, /"[^"]*"/)) {
            print substr(line, RSTART + 1, RLENGTH - 2)
            line = substr(line, RSTART + RLENGTH)
        }
        if (line ~ /\]/) in_members = 0
    }
' Cargo.toml >"$WORK/members.txt"
[ -s "$WORK/members.txt" ] || die "could not parse workspace members from Cargo.toml"

read_package_name() {
    awk '
        /^[[:space:]]*\[package\][[:space:]]*$/ { in_package = 1; next }
        /^[[:space:]]*\[/ { in_package = 0 }
        in_package && /^[[:space:]]*name[[:space:]]*=/ {
            line = $0
            sub(/^[^=]*=[[:space:]]*"/, "", line)
            sub(/".*$/, "", line)
            print line
            exit
        }
    ' "$1"
}

: >"$WORK/roots.tsv"
if grep -q '^\[package\][[:space:]]*$' Cargo.toml; then
    root_package="$(read_package_name Cargo.toml)"
    [ -n "$root_package" ] || die "could not parse the root package name from Cargo.toml"
    if [ -d src ]; then
        root_ident="${root_package//-/_}"
        printf 'src\t%s\t%s\n' "$root_package" "$root_ident" >>"$WORK/roots.tsv"
    fi
fi

while IFS= read -r member; do
    [ -n "$member" ] || continue
    member="${member#./}"
    member="${member%/}"
    [ -d "$member" ] || die "workspace member directory missing: ${member}"
    member_manifest="${member}/Cargo.toml"
    [ -f "$member_manifest" ] || die "workspace member manifest missing: ${member_manifest}"
    member_name="$(read_package_name "$member_manifest")"
    [ -n "$member_name" ] || die "could not parse package name from ${member_manifest}"
    if [ -d "${member}/src" ]; then
        member_ident="${member_name//-/_}"
        printf '%s/src\t%s\t%s\n' "$member" "$member_name" "$member_ident" >>"$WORK/roots.tsv"
    fi
done <"$WORK/members.txt"
sort -u -o "$WORK/roots.tsv" "$WORK/roots.tsv"
[ -s "$WORK/roots.tsv" ] || die "no workspace source roots found"

# Candidate callers: every tracked or untracked-but-not-ignored Rust file in
# each workspace source root. Build the listing through captured files so a
# failed git command cannot silently reduce the scan set.
: >"$WORK/candidates.txt"
while IFS=$'\t' read -r src_dir _crate _ident; do
    [ -n "$src_dir" ] || continue
    git ls-files -z --cached --others --exclude-standard -- "$src_dir" \
        >"$WORK/git-files.z"
    while IFS= read -r -d '' path; do
        case "$path" in
            *.rs) ;;
            *) continue ;;
        esac
        [ -f "$path" ] || continue
        printf '%s\n' "$path" >>"$WORK/candidates.txt"
    done <"$WORK/git-files.z"
done <"$WORK/roots.tsv"

# Crate roots whose declarations are gated. main.rs is included alongside
# lib.rs because a binary crate root can declare public modules too.
: >"$WORK/root_sources.tsv"
root_source_count=0
while IFS=$'\t' read -r src_dir crate_name _ident; do
    [ -n "$src_dir" ] || continue
    for root_source in "${src_dir}/lib.rs" "${src_dir}/main.rs"; do
        [ -f "$root_source" ] || continue
        [ -r "$root_source" ] || die "cannot read crate root: ${root_source}"
        printf '%s\t%s\t%s\n' "$root_source" "$crate_name" "$src_dir" \
            >>"$WORK/root_sources.tsv"
        printf '%s\n' "$root_source" >>"$WORK/candidates.txt"
        root_source_count=$((root_source_count + 1))
    done
done <"$WORK/roots.tsv"
[ "$root_source_count" -gt 0 ] || die "no workspace crate roots were found"
sort -u -o "$WORK/root_sources.tsv" "$WORK/root_sources.tsv"
sort -u -o "$WORK/candidates.txt" "$WORK/candidates.txt"
[ -s "$WORK/candidates.txt" ] || die "no production Rust sources were listed"

caller_count=0
while IFS= read -r path; do
    caller_files[$caller_count]="$path"
    caller_count=$((caller_count + 1))
done <"$WORK/candidates.txt"
[ "$caller_count" -gt 0 ] || die "no production Rust sources were listed"

# The AWK program has three jobs:
#   scan  - strip comments/strings, blank test regions, and emit production
#           lines plus test-only out-of-line module declarations
#   decls - read the production records and collect public module declarations
#           from workspace crate roots
#   refs  - run the lexer again and emit unwired crate::module pairs
#
# It uses only POSIX awk. Brace handling is done on sanitized text, so braces
# in comments, strings, chars, and raw strings cannot open or close a test
# item. Statement-bodied cfg(test) items end at a top-level `;` (or a trailing
# field/variant comma); block-bodied items end at the matching `}`.
cat >"$WORK/live-wiring.awk" <<'AWK'
BEGIN {
    if (mode == "scan") {
        printf "" > lfile
        printf "" > mfile
    } else if (mode == "decls") {
        while ((getline line < root_list) > 0) {
            split(line, f, "\t")
            root_crate[f[1]] = f[2]
            root_base[f[1]] = f[3]
        }
        close(root_list)
        while ((getline line < test_list) > 0) test_file[line] = 1
        close(test_list)
    } else if (mode == "refs") {
        root_count = 0
        while ((getline line < root_list) > 0) {
            split(line, f, "\t")
            root_count++
            root_dir[root_count] = f[1]
            root_crate_name[root_count] = f[2]
            root_ident[root_count] = f[3]
            ident_to_crate[f[3]] = f[2]
        }
        close(root_list)
        while ((getline line < test_list) > 0) test_file[line] = 1
        close(test_list)
        while ((getline line < owner_file) > 0) {
            split(line, f, "\t")
            if (f[1] == "" || f[2] == "") continue
            key = f[1] SUBSEP f[2]
            owner[key] = 1
            if (!(key in owner_bases))
                owner_bases[key] = f[3]
            else
                owner_bases[key] = owner_bases[key] "\034" f[3]
        }
        close(owner_file)
    }
}

FNR == 1 {
    in_block = 0
    block_depth = 0
    in_string = 0
    in_raw = 0
    raw_hashes = 0
    in_char = 0
    pending_test = 0
    pending_path = ""
    in_test = 0
    test_mode = ""
    test_depth = 0
    test_paren = 0
    test_bracket = 0
    use_pending = 0
    use_nt = 0
    skip_file = 0

    if (mode == "refs") {
        skip_file = (FILENAME in test_file)
        current_crate = ""
        best_length = 0
        for (ri = 1; ri <= root_count; ri++) {
            dir = root_dir[ri]
            if ((FILENAME == dir || index(FILENAME, dir "/") == 1) &&
                length(dir) > best_length) {
                best_length = length(dir)
                current_crate = root_crate_name[ri]
            }
        }

        for (module in selfmod) delete selfmod[module]
        selfmod_count = 0
        for (key in owner) {
            split(key, parts, SUBSEP)
            if (parts[1] != current_crate) continue
            base_count = split(owner_bases[key], bases, "\034")
            for (bi = 1; bi <= base_count; bi++) {
                base = bases[bi]
                if (FILENAME == base "/" parts[2] ".rs" ||
                    index(FILENAME, base "/" parts[2] "/") == 1) {
                    if (!(parts[2] in selfmod)) {
                        selfmod[parts[2]] = 1
                        selfmod_count++
                    }
                }
            }
        }
    }
}

{
    if (mode == "decls") {
        if ($1 == "L") {
            split($0, fields, "\t")
            path = fields[2]
            code = fields[4]
            if (path in test_file) next
            if (!(path in root_crate)) next
            if (parse_pub_mod(code))
                print root_crate[path] "\t" MOD_NAME "\t" root_base[path]
        }
        next
    }

    if (mode == "refs" && skip_file) next

    raw = $0
    sub(sprintf("%c$", 13), "", raw)
    code = strip_code(raw)
    if (in_test) {
        advance_test(code)
        next
    }

    path_attr = ""
    if (code ~ /^[[:space:]]*#\[/ &&
        code ~ /#\[[[:space:]]*path[[:space:]]*=/) {
        path_attr = extract_path_attr(raw)
    }
    if (path_attr != "") pending_path = path_attr

    saw_test = 0
    while (match(code, /^[[:space:]]*#\[[^]]*\]/)) {
        attr = substr(code, RSTART, RLENGTH)
        if (attribute_is_test(attr)) saw_test = 1
        code = substr(code, RSTART + RLENGTH)
    }
    if (saw_test) pending_test = 1

    if (code ~ /^[[:space:]]*$/) next

    if (pending_test) {
        if (mode == "scan" && parse_mod_item(code) && MOD_END == ";") {
            print "M\t" FILENAME "\t" MOD_NAME "\t" pending_path > mfile
        }
        pending_path = ""
        pending_test = 0
        begin_test(code)
        next
    }

    pending_path = ""

    if (mode == "scan") {
        gsub(/\t/, " ", code)
        print "L\t" FILENAME "\t" FNR "\t" code > lfile
        next
    }

    # A module declaration is not a use of the module, even when the same
    # name appears in a non-root production file.
    if (code ~ /^[[:space:]]*pub/ && parse_pub_mod(code)) next

    nt = tokenize(code)
    if (use_pending) {
        for (i = 1; i <= nt; i++) use_tok[++use_nt] = tok[i]
        if (has_token(tok, nt, ";")) {
            analyze_tokens(use_tok, use_nt)
            use_pending = 0
            use_nt = 0
            for (i in use_tok) delete use_tok[i]
        }
        next
    }
    if (has_token(tok, nt, "use") && !has_token(tok, nt, ";")) {
        use_pending = 1
        use_nt = 0
        for (i = 1; i <= nt; i++) use_tok[++use_nt] = tok[i]
        next
    }
    analyze_tokens(tok, nt)
    next
}

END {
    if (mode == "refs") {
        changed = 1
        while (changed) {
            changed = 0
            for (e = 1; e <= edge_n; e++) {
                if ((edge_src[e] in live) && !(edge_dst[e] in live)) {
                    live[edge_dst[e]] = 1
                    changed = 1
                }
            }
        }
        for (key in owner) {
            if (!(key in live)) {
                split(key, parts, SUBSEP)
                print parts[1] "::" parts[2]
            }
        }
    }
}

function strip_code(line,    out, i, n, c, ch, prev, j, h, ph) {
    out = ""
    i = 1
    n = length(line)
    while (i <= n) {
        c = substr(line, i, 1)

        if (in_block) {
            if (c == "*" && substr(line, i + 1, 1) == "/") {
                block_depth--
                i += 2
                out = out "  "
                if (block_depth <= 0) {
                    in_block = 0
                    block_depth = 0
                }
                continue
            }
            if (c == "/" && substr(line, i + 1, 1) == "*") {
                block_depth++
                i += 2
                out = out "  "
                continue
            }
            out = out " "
            i++
            continue
        }

        if (in_string) {
            if (c == "\\") {
                out = out "  "
                i += 2
                continue
            }
            if (c == "\"") {
                in_string = 0
                out = out " "
                i++
                continue
            }
            out = out " "
            i++
            continue
        }

        if (in_raw) {
            if (c == "\"") {
                h = 0
                while (h < raw_hashes && substr(line, i + 1 + h, 1) == "#") h++
                if (h == raw_hashes) {
                    out = out " "
                    for (j = 1; j <= raw_hashes; j++) out = out "#"
                    i = i + raw_hashes + 1
                    in_raw = 0
                    raw_hashes = 0
                    continue
                }
            }
            out = out " "
            i++
            continue
        }

        if (in_char) {
            if (c == "\\") {
                out = out "  "
                i += 2
                continue
            }
            if (c == "'") {
                in_char = 0
                out = out " "
                i++
                continue
            }
            out = out " "
            i++
            continue
        }

        if (c == "/" && substr(line, i + 1, 1) == "/") break
        if (c == "/" && substr(line, i + 1, 1) == "*") {
            in_block = 1
            block_depth = 1
            out = out "  "
            i += 2
            continue
        }
        if (c == "\"") {
            in_string = 1
            out = out " "
            i++
            continue
        }
        if (c == "'") {
            ch = substr(line, i + 1, 1)
            if (ch == "\\" ||
                (ch != "" && ch !~ /[A-Za-z0-9_]/) ||
                (ch ~ /[A-Za-z0-9_]/ && substr(line, i + 2, 1) == "'")) {
                in_char = 1
                out = out " "
                i++
                continue
            }
            out = out c
            i++
            continue
        }

        if (c == "r" || (c == "b" && substr(line, i + 1, 1) == "r")) {
            prev = (i == 1 ? "" : substr(line, i - 1, 1))
            if (prev !~ /[A-Za-z0-9_]/) {
                j = i + (c == "b" ? 2 : 1)
                h = 0
                while (substr(line, j + h, 1) == "#") h++
                if (substr(line, j + h, 1) == "\"") {
                    out = out " "
                    if (c == "b") out = out " "
                    for (ph = 1; ph <= h; ph++) out = out "#"
                    out = out " "
                    in_raw = 1
                    raw_hashes = h
                    i = j + h + 1
                    continue
                }
            }
        }

        out = out c
        i++
    }
    return out
}

function attribute_is_test(attr,    s) {
    s = attr
    sub(/^[[:space:]]*#\[[[:space:]]*/, "", s)
    sub(/[[:space:]]*\][[:space:]]*$/, "", s)
    gsub(/[[:space:]]+/, "", s)
    if (substr(s, 1, 4) != "cfg(") return 0
    if (substr(s, length(s), 1) != ")") return 0
    return cfg_condition_is_test(substr(s, 5, length(s) - 5))
}

function cfg_condition_is_test(condition,    inner, n, i, ch, depth, part) {
    if (condition == "test") return 1
    if (substr(condition, 1, 4) != "all(" ||
        substr(condition, length(condition), 1) != ")") return 0
    inner = substr(condition, 5, length(condition) - 5)
    depth = 0
    part = ""
    n = length(inner)
    for (i = 1; i <= n; i++) {
        ch = substr(inner, i, 1)
        if (ch == "(") depth++
        else if (ch == ")" && depth > 0) depth--
        if (ch == "," && depth == 0) {
            if (cfg_condition_is_test(part)) return 1
            part = ""
            continue
        }
        part = part ch
    }
    if (cfg_condition_is_test(part)) return 1
    return 0
}

function parse_pub_mod(s) {
    return parse_mod_common(s, 1)
}

function parse_mod_item(s) {
    return parse_mod_common(s, 0)
}

function parse_mod_common(s, require_pub,    n, i, c, ch, name, pos, is_pub) {
    MOD_NAME = ""
    MOD_END = ""
    sub(/^[[:space:]]+/, "", s)

    is_pub = 0
    if (substr(s, 1, 3) == "pub") {
        ch = substr(s, 4, 1)
        if (ch == "" || ch == " " || ch == "\t" || ch == "(") {
            is_pub = 1
            s = substr(s, 4)
            sub(/^[[:space:]]+/, "", s)
            if (substr(s, 1, 1) == "(") {
                pos = index(s, ")")
                if (pos == 0) return 0
                s = substr(s, pos + 1)
                sub(/^[[:space:]]+/, "", s)
            }
        }
    }
    if (require_pub && !is_pub) return 0
    if (substr(s, 1, 3) != "mod") return 0
    ch = substr(s, 4, 1)
    if (ch != " " && ch != "\t") return 0
    s = substr(s, 4)
    sub(/^[[:space:]]+/, "", s)
    if (substr(s, 1, 2) == "r#") s = substr(s, 3)
    ch = substr(s, 1, 1)
    if (ch !~ /[A-Za-z_]/) return 0

    name = ""
    n = length(s)
    i = 1
    while (i <= n) {
        c = substr(s, i, 1)
        if (c ~ /[A-Za-z0-9_]/) {
            name = name c
            i++
        } else {
            break
        }
    }
    s = substr(s, i)
    sub(/^[[:space:]]+/, "", s)
    ch = substr(s, 1, 1)
    if (ch != ";" && ch != "{") return 0
    MOD_NAME = name
    MOD_END = ch
    return 1
}

function extract_path_attr(raw,    s) {
    if (raw !~ /^[[:space:]]*#\[/) return ""
    if (!match(raw, /#\[[[:space:]]*path[[:space:]]*=[[:space:]]*"[^"]*"/)) return ""
    s = substr(raw, RSTART, RLENGTH)
    sub(/^.*=[[:space:]]*"/, "", s)
    sub(/".*$/, "", s)
    return s
}

function begin_test(code) {
    in_test = 1
    test_mode = ""
    test_depth = 0
    test_paren = 0
    test_bracket = 0
    advance_test(code)
}

function advance_test(code,    i, n, c, rest) {
    n = length(code)
    for (i = 1; i <= n; i++) {
        c = substr(code, i, 1)
        if (test_mode == "block") {
            if (c == "{") {
                test_depth++
            } else if (c == "}") {
                test_depth--
                if (test_depth <= 0) {
                    in_test = 0
                    return
                }
            }
            continue
        }
        if (c == "(") {
            test_paren++
            continue
        }
        if (c == ")") {
            if (test_paren > 0) test_paren--
            continue
        }
        if (c == "[") {
            test_bracket++
            continue
        }
        if (c == "]") {
            if (test_bracket > 0) test_bracket--
            continue
        }
        if (test_paren > 0 || test_bracket > 0) continue
        if (c == "{") {
            test_mode = "block"
            test_depth = 1
            continue
        }
        if (c == ";") {
            in_test = 0
            return
        }
        if (c == ",") {
            rest = substr(code, i + 1)
            if (rest ~ /^[[:space:]]*$/) {
                in_test = 0
                return
            }
        }
    }
}

function has_token(t, n, wanted,    i) {
    for (i = 1; i <= n; i++) {
        if (t[i] == wanted) return 1
    }
    return 0
}

function tokenize(s,    n, i, c, id) {
    n = length(s)
    i = 1
    tok_count = 0
    while (i <= n) {
        c = substr(s, i, 1)
        if (c ~ /[A-Za-z_]/) {
            if (c == "r" && substr(s, i + 1, 1) == "#" &&
                substr(s, i + 2, 1) ~ /[A-Za-z_]/) {
                i += 2
            }
            id = ""
            while (i <= n) {
                c = substr(s, i, 1)
                if (c ~ /[A-Za-z0-9_]/) {
                    id = id c
                    i++
                } else {
                    break
                }
            }
            tok[++tok_count] = id
            continue
        }
        if (c == ":" && substr(s, i + 1, 1) == ":") {
            tok[++tok_count] = "::"
            i += 2
            continue
        }
        if (c == "{" || c == "}" || c == "," || c == ";") {
            tok[++tok_count] = c
            i++
            continue
        }
        i++
    }
    return tok_count
}

function mark(crate_name, module_name,    dst, module) {
    dst = crate_name SUBSEP module_name
    if (selfmod_count == 0) {
        live[dst] = 1
        return
    }
    for (module in selfmod) {
        edge_src[++edge_n] = current_crate SUBSEP module
        edge_dst[edge_n] = dst
    }
}

function analyze_tokens(t, n,    i, owner_crate, module_name) {
    for (i = 1; i <= n; i++) {
        if (t[i + 1] == "::") {
            if ((current_crate SUBSEP t[i]) in owner &&
                !(t[i] in selfmod)) {
                mark(current_crate, t[i])
            }
        }
        if ((t[i] == "crate" || t[i] == "self" || t[i] == "super") &&
            t[i + 1] == "::") {
            module_name = t[i + 2]
            if ((current_crate SUBSEP module_name) in owner &&
                !(module_name in selfmod)) {
                mark(current_crate, module_name)
            }
        }
        if (t[i] == "use" && t[i + 2] == "::") {
            module_name = t[i + 1]
            if ((current_crate SUBSEP module_name) in owner &&
                !(module_name in selfmod)) {
                mark(current_crate, module_name)
            }
        }
        if (t[i + 1] == "::" && (t[i] in ident_to_crate)) {
            owner_crate = ident_to_crate[t[i]]
            module_name = t[i + 2]
            if (owner_crate != current_crate &&
                ((owner_crate SUBSEP module_name) in owner)) {
                mark(owner_crate, module_name)
            }
        }
        if (t[i] == "use") scan_use_group(t, n, i + 1)
    }
}

function scan_use_group(t, n, p,    owner_crate, q, depth, member_start) {
    if (t[p] == "crate" || t[p] == "self" || t[p] == "super") {
        owner_crate = current_crate
    } else if (t[p] in ident_to_crate) {
        owner_crate = ident_to_crate[t[p]]
    } else {
        return
    }
    if (t[p + 1] != "::" || t[p + 2] != "{") return

    depth = 1
    member_start = 1
    q = p + 3
    while (q <= n && depth > 0) {
        if (t[q] == "{") {
            depth++
            if (depth == 2) member_start = 0
            q++
            continue
        }
        if (t[q] == "}") {
            depth--
            if (depth <= 0) break
            member_start = 0
            q++
            continue
        }
        if (depth == 1) {
            if (t[q] == ",") {
                member_start = 1
                q++
                continue
            }
            if (member_start) {
                if ((owner_crate SUBSEP t[q]) in owner &&
                    (owner_crate != current_crate || !(t[q] in selfmod))) {
                    mark(owner_crate, t[q])
                }
                member_start = 0
            }
        }
        q++
    }
}
AWK

# First pass: sanitize every source, blank test regions, and record
# test-only out-of-line module declarations. All output goes to captured
# files; a failing lexical pass aborts the gate.
awk -v mode=scan \
    -v lfile="$WORK/production.tsv" \
    -v mfile="$WORK/test_modules.raw" \
    -f "$WORK/live-wiring.awk" \
    "${caller_files[@]}"
[ -s "$WORK/production.tsv" ] || die "no production Rust lines were emitted"

# Resolve test-only module declarations to their source files. Both layouts
# are accepted, and a #[path = "..."] attribute selects the override path.
normalize_path() {
    awk -v path="$1" '
        BEGIN {
            n = split(path, parts, "/")
            out_count = 0
            for (i = 1; i <= n; i++) {
                if (parts[i] == "" || parts[i] == ".") continue
                if (parts[i] == "..") {
                    if (out_count > 0) out_count--
                    continue
                }
                out[++out_count] = parts[i]
            }
            result = ""
            for (i = 1; i <= out_count; i++) {
                result = result (i == 1 ? "" : "/") out[i]
            }
            print result
        }
    '
}

: >"$WORK/test_files.txt"
while IFS=$'\t' read -r kind path module path_attr; do
    [ "$kind" = "M" ] || continue
    [ -n "$path" ] || continue
    [ -n "$module" ] || continue
    dir="${path%/*}"
    file="${path##*/}"
    case "$file" in
        lib.rs|main.rs|mod.rs) base="$dir" ;;
        *) base="${dir}/${file%.rs}" ;;
    esac
    if [ -n "$path_attr" ]; then
        candidate="$(normalize_path "${base}/${path_attr}")"
        [ -f "$candidate" ] && printf '%s\n' "$candidate" >>"$WORK/test_files.txt"
    else
        candidate="${base}/${module}.rs"
        [ -f "$candidate" ] && printf '%s\n' "$candidate" >>"$WORK/test_files.txt"
        candidate="${base}/${module}/mod.rs"
        [ -f "$candidate" ] && printf '%s\n' "$candidate" >>"$WORK/test_files.txt"
    fi
done <"$WORK/test_modules.raw"
sort -u -o "$WORK/test_files.txt" "$WORK/test_files.txt"

# Second pass: collect declarations from production lines in workspace crate
# roots. Test-only declarations were blanked in the first pass.
awk -v mode=decls \
    -v root_list="$WORK/root_sources.tsv" \
    -v test_list="$WORK/test_files.txt" \
    -f "$WORK/live-wiring.awk" \
    "$WORK/production.tsv" >"$WORK/declared_all.tsv"
[ -s "$WORK/declared_all.tsv" ] || die "no pub mod declarations found"
sort -u -o "$WORK/declared_all.tsv" "$WORK/declared_all.tsv"

awk -F '\t' '!seen[$1 FS $2]++' "$WORK/declared_all.tsv" \
    | sort >"$WORK/declared.tsv"
declared_count="$(wc -l <"$WORK/declared.tsv")"
declared_count="${declared_count//[[:space:]]/}"
[ "$declared_count" -gt 0 ] || die "no pub mod declarations found"
crate_count="$(cut -f1 "$WORK/declared.tsv" | sort -u | wc -l)"
crate_count="${crate_count//[[:space:]]/}"

# Third pass: tokenize sanitized production code and collect live references by
# crate and module. Test-only files are dropped, and a module's own file or
# directory cannot wire itself. Root files seed liveness directly; references
# from module files are resolved by the fixed point in the AWK END block.
awk -v mode=refs \
    -v owner_file="$WORK/declared_all.tsv" \
    -v test_list="$WORK/test_files.txt" \
    -v root_list="$WORK/roots.tsv" \
    -f "$WORK/live-wiring.awk" \
    "${caller_files[@]}" >"$WORK/unwired.raw"
sort -o "$WORK/unwired.txt" "$WORK/unwired.raw"
unwired_count="$(wc -l <"$WORK/unwired.txt")"
unwired_count="${unwired_count//[[:space:]]/}"
wired_count=$((declared_count - unwired_count))

while IFS= read -r entry; do
    if [[ ! "$entry" =~ ^[a-z0-9_-]+::[[:alpha:]_][[:alnum:]_]*$ ]]; then
        die "generated malformed baseline entry: ${entry}"
    fi
done <"$WORK/unwired.txt"

# Baseline loading. Comments are stripped and whitespace inside an entry is
# removed before comparison. Default checks validate strictly; updates accept
# a malformed or duplicate old file so the explicit repair path is usable.
load_baseline() {
    local source="$1"
    local destination="$2"
    if [ -f "$source" ]; then
        [ -r "$source" ] || die "cannot read ${BASELINE}"
        awk '
            {
                sub(/#.*/, "")
                gsub(/[[:space:]]+/, "")
                if (length($0) > 0) print
            }
        ' "$source" >"$destination"
    else
        : >"$destination"
    fi
    sort -o "$destination" "$destination"
}

baseline_path="$REPO_ROOT/$BASELINE"
load_baseline "$baseline_path" "$WORK/baseline.old.txt"

added_count="$(comm -13 "$WORK/baseline.old.txt" "$WORK/unwired.txt" | wc -l)"
added_count="${added_count//[[:space:]]/}"
removed_count="$(comm -23 "$WORK/baseline.old.txt" "$WORK/unwired.txt" | wc -l)"
removed_count="${removed_count//[[:space:]]/}"

# Monotonicity is enforced against a base commit when the baseline is already
# tracked there and the checkout contains a merge base. New allowlist entries
# are rejected even when an explicit refresh is requested. A first baseline,
# or a shallow checkout without a base, has nothing to compare against.
monotonic_checked=0
if git ls-files --error-unmatch -- "$BASELINE" >/dev/null 2>&1; then
    base_ref="${LIVE_WIRING_BASE_REF:-}"
    if [ -z "$base_ref" ] && [ -n "${GITHUB_BASE_REF:-}" ]; then
        base_ref="origin/${GITHUB_BASE_REF}"
    fi
    merge_base=""
    if [ -n "$base_ref" ] &&
        git rev-parse --verify --quiet "${base_ref}^{commit}" >/dev/null 2>&1; then
        merge_base="$(git merge-base HEAD "$base_ref" 2>/dev/null || true)"
    fi
    if [ -z "$merge_base" ]; then
        for candidate_ref in origin/main origin/master main master; do
            git rev-parse --verify --quiet "${candidate_ref}^{commit}" >/dev/null 2>&1 \
                || continue
            merge_base="$(git merge-base HEAD "$candidate_ref" 2>/dev/null || true)"
            [ -n "$merge_base" ] && break
        done
    fi
    if [ -n "$merge_base" ] &&
        git cat-file -e "${merge_base}:${BASELINE}" 2>/dev/null; then
        git show "${merge_base}:${BASELINE}" >"$WORK/baseline.base.raw"
        load_baseline "$WORK/baseline.base.raw" "$WORK/baseline.base.txt"
        awk '/^[a-z0-9_-]+::[[:alpha:]_][[:alnum:]_]*$/' \
            "$WORK/baseline.base.txt" | sort -u >"$WORK/baseline.base.valid"
        awk '/^[a-z0-9_-]+::[[:alpha:]_][[:alnum:]_]*$/' \
            "$WORK/baseline.old.txt" | sort -u >"$WORK/baseline.current.valid"
        comm -13 "$WORK/baseline.base.valid" "$WORK/baseline.current.valid" \
            >"$WORK/baseline.added_vs_base.txt"
        if [ -s "$WORK/baseline.added_vs_base.txt" ]; then
            printf '%s: baseline entries added relative to %s:\n' \
                "$PROGRAM" "$merge_base" >&2
            head -n "$REPORT_LIMIT" "$WORK/baseline.added_vs_base.txt" \
                | sed -e 's/^/  /' >&2
            printf '%s: the allowlist may only shrink; wire the module or remove the entry\n' \
                "$PROGRAM" >&2
            exit 1
        fi
        monotonic_checked=1
    fi
fi

if [ "$update_baseline" -eq 1 ]; then
    baseline_dir="$(dirname "$baseline_path")"
    mkdir -p "$baseline_dir"
    baseline_tmp="$(mktemp "${baseline_dir}/.live_wiring_baseline.XXXXXX")"
    {
        printf '%s\n' '# Modules declared with `pub mod` in workspace crate roots'
        printf '%s\n' '# that still have no live non-test production caller. This'
        printf '%s\n' '# ratchet may only shrink: delete an entry in the same change'
        printf '%s\n' '# that wires the module or deletes it. Regenerate only with'
        printf '%s\n' '# scripts/check-live-wiring.sh --update-baseline.'
        cat "$WORK/unwired.txt"
    } >"$baseline_tmp"
    chmod 0644 "$baseline_tmp"
    mv "$baseline_tmp" "$baseline_path"
    baseline_tmp=""
    printf 'live wiring baseline updated: %d entries, %d added, %d removed in %s\n' \
        "$unwired_count" "$added_count" "$removed_count" "$BASELINE"
    exit 0
fi

malformed_count=0
while IFS= read -r entry; do
    if [[ ! "$entry" =~ ^[a-z0-9_-]+::[[:alpha:]_][[:alnum:]_]*$ ]]; then
        malformed_count=$((malformed_count + 1))
    fi
done <"$WORK/baseline.old.txt"
if [ "$malformed_count" -gt 0 ]; then
    printf '%s: %d malformed line(s) in %s (expected crate::module):\n' \
        "$PROGRAM" "$malformed_count" "$BASELINE" >&2
    awk -v limit="$REPORT_LIMIT" '
        BEGIN { shown = 0 }
        /^[a-z0-9_-]+::[[:alpha:]_][[:alnum:]_]*$/ { next }
        shown < limit { print "  " $0; shown++ }
    ' "$WORK/baseline.old.txt" >&2
    exit 1
fi

uniq -d "$WORK/baseline.old.txt" >"$WORK/duplicates.txt"
if [ -s "$WORK/duplicates.txt" ]; then
    printf '%s: duplicate line(s) in %s:\n' "$PROGRAM" "$BASELINE" >&2
    head -n "$REPORT_LIMIT" "$WORK/duplicates.txt" | sed -e 's/^/  /' >&2
    exit 1
fi

comm -23 "$WORK/unwired.txt" "$WORK/baseline.old.txt" >"$WORK/new.txt"
comm -13 "$WORK/unwired.txt" "$WORK/baseline.old.txt" >"$WORK/stale.txt"
new_count="$(wc -l <"$WORK/new.txt")"
new_count="${new_count//[[:space:]]/}"
stale_count="$(wc -l <"$WORK/stale.txt")"
stale_count="${stale_count//[[:space:]]/}"

failed=0
if [ "$new_count" -gt 0 ]; then
    failed=1
    printf '%s: %d declared module(s) have no live non-test production caller and are not in %s:\n' \
        "$PROGRAM" "$new_count" "$BASELINE" >&2
    head -n "$REPORT_LIMIT" "$WORK/new.txt" | sed -e 's/^/  /' >&2
    printf '%s: new modules must have a live non-test production caller; the baseline is a frozen allowance and may only shrink\n' \
        "$PROGRAM" >&2
fi
if [ "$stale_count" -gt 0 ]; then
    failed=1
    printf '%s: %d stale line(s) in %s: the module is now wired or no longer declared:\n' \
        "$PROGRAM" "$stale_count" "$BASELINE" >&2
    head -n "$REPORT_LIMIT" "$WORK/stale.txt" | sed -e 's/^/  /' >&2
    printf '%s: delete these lines from %s; the allowlist may only shrink\n' \
        "$PROGRAM" "$BASELINE" >&2
fi
[ "$failed" -eq 0 ] || exit 1

printf 'live wiring ok: %d module(s) in %d crate(s), %d wired, %d frozen in %s, %d new, %d stale\n' \
    "$declared_count" "$crate_count" "$wired_count" "$unwired_count" \
    "$BASELINE" "$new_count" "$stale_count"
if [ "$monotonic_checked" -eq 1 ]; then
    printf 'live wiring ratchet: no baseline entries added relative to %s\n' "$merge_base"
fi
