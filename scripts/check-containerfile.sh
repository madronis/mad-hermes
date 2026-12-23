#!/usr/bin/env bash
#
# check-containerfile.sh - offline hardening and reproducibility gate
# for the hardened multi-stage OCI Containerfile.
#
# Enforced invariants (fail-closed, zero network, deterministic):
#
#   1. every FROM instruction (line continuations joined) pins an
#      immutable @sha256:<64 lowercase hex> digest;
#   2. any Node-based web build stage sets --platform=$BUILDPLATFORM;
#   3. the final stage declares a numeric non-root USER (uid != 0);
#   4. ENV, CMD, ENTRYPOINT, and ARG never enable
#      HERMES_GATEWAY_ALLOW_UNAUTHENTICATED, neither literally (=1)
#      nor through variable indirection (=$VAR), in shell form or
#      JSON exec form alike;
#   5. RUN instructions never pipe curl/wget output into a shell or
#      interpreter (multi-hop pipelines included) and never grant
#      world-write bits via chmod (777-style numeric modes or o+w/
#      a+w symbolic grants; the one deliberate exemption is the
#      exact sticky-bit octal value 1777 on /tmp or /var/tmp targets);
#   6. trees copied into /usr/share/hermes/{skills,optional-skills,
#      locales,web} stay root-owned (no non-root --chown) and receive a
#      recursive a+rX grant - read and traversal for every user, no
#      write bits - after their COPY in the final stage;
#   7. when a rust-toolchain.toml sits next to the Containerfile, its
#      full MAJOR.MINOR.PATCH channel matches the Rust builder base
#      image tag.
#
# The Containerfile text is parsed by the stdlib python3 embedded
# below: bash alone cannot reliably join Dockerfile continuations and
# tokenize instructions. No .py file is added to the repository.
#
# Determinism: LC_ALL=C, ordered instruction walk, no clock reads, no
# network, self-test fixtures derived hermetically from the real file.
#
# Usage:
#   scripts/check-containerfile.sh [PATH]   (default: the Containerfile
#                                           at the repository root)
#   scripts/check-containerfile.sh --self-test
#   scripts/check-containerfile.sh -h | --help

set -euo pipefail
export LC_ALL=C

PROGRAM="check-containerfile"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_TARGET="$SCRIPT_DIR/../Containerfile"
SELF="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"

usage() {
    cat <<USAGE
usage: scripts/check-containerfile.sh [PATH]
       scripts/check-containerfile.sh --self-test
       scripts/check-containerfile.sh -h | --help

  Offline hardening and reproducibility gate for the hardened OCI
  Containerfile. PATH defaults to the Containerfile at the repository
  root. Prints a single-line PASS summary, or exits non-zero listing
  every invariant violation. --self-test runs hermetic offline tests.
USAGE
}

verify() {
    local target="$1"
    if [ ! -f "$target" ]; then
        printf '%s: error: no such file: %s\n' "$PROGRAM" "$target" >&2
        return 2
    fi
    python3 - "$target" <<'PY'
import json
import os
import re
import sys

NAME = 'check-containerfile'
target = sys.argv[1]

DIGEST_RE = re.compile(r'@sha256:[0-9a-f]{64}$')
GATEWAY_VAR = 'HERMES_GATEWAY_ALLOW_UNAUTHENTICATED'
GATEWAY_ASSIGN_RE = re.compile(
    r'(?<![0-9A-Za-z_])' + GATEWAY_VAR + r'(?:\s*=\s*|\s+)(\S+)')
FETCH_COMMANDS = ('curl', 'wget')
SHELL_COMMANDS = frozenset((
    'sh', 'bash', 'dash', 'ash', 'zsh', 'ksh', 'fish',
    'python', 'python3'))
PYTHON_COMMAND_RE = re.compile(r'python[0-9]*(?:\.[0-9]+)?')
# Command-list separators end a pipeline; a single | (or bash |&)
# only separates stages inside one pipeline.
RUN_CHAIN_SPLIT_RE = re.compile(r'\|\||&&|;|\n')
RUN_STAGE_SPLIT_RE = re.compile(r'\|&?')
VAR_ASSIGN_RE = re.compile(r'[A-Za-z_][A-Za-z0-9_]*=\S*')
CHUNK_SPLIT_RE = re.compile(r'\|\||&&|[|;&]')
CHMOD_CLAUSE_RE = re.compile(r'([ugoa]*)([+-=])([rwxXstugo]*)')
BUNDLED_TREES = ('skills', 'optional-skills', 'locales', 'web')

violations = []


def violation(lineno, message):
    violations.append((lineno, message))


# ---- parse: physical lines -> logical instructions --------------------
# Join trailing-backslash continuations first (as the Dockerfile parser
# does), then split keyword from payload. Full-line comments are
# dropped; a comment inside a continuation stays part of the payload.
instructions = []
pending = []
pending_lineno = None
with open(target, 'r', encoding='utf-8') as handle:
    raw_lines = handle.read().splitlines()
for lineno, raw in enumerate(raw_lines, 1):
    stripped = raw.strip()
    if not pending and (not stripped or stripped.startswith('#')):
        continue
    if pending_lineno is None:
        pending_lineno = lineno
    line = raw.rstrip()
    if line.endswith('\\'):
        pending.append(line[:-1].rstrip())
        continue
    pending.append(stripped)
    parts = ' '.join(pending).split(None, 1)
    instructions.append(
        (pending_lineno, parts[0].upper(),
         parts[1] if len(parts) > 1 else ''))
    pending = []
    pending_lineno = None
if pending:
    parts = ' '.join(pending).split(None, 1)
    instructions.append(
        (pending_lineno, parts[0].upper(),
         parts[1] if len(parts) > 1 else ''))


def from_parts(rest):
    """Split a FROM payload into (image, stage name, flag list)."""
    tokens = rest.split()
    image = None
    name = None
    flags = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if image is None and token.startswith('--'):
            flags.append(token)
            i += 1
            if token == '--platform' and i < len(tokens):
                i += 1  # space-separated flag value
            continue
        if image is None:
            image = token
        elif token.upper() == 'AS' and name is None:
            name = ' '.join(tokens[i + 1:])
            break
        i += 1
    return image, name, flags


def image_base(image):
    repo = image.split('@', 1)[0]
    base = repo.rsplit('/', 1)[-1] if '/' in repo else repo
    return base.split(':', 1)[0].lower()


def image_tag(image):
    repo = image.split('@', 1)[0]
    base = repo.rsplit('/', 1)[-1] if '/' in repo else repo
    return base.split(':', 1)[1] if ':' in base else None


def split_commands(text):
    """Split a shell payload into simple commands."""
    return CHUNK_SPLIT_RE.split(text)


def chmod_invocations(text):
    """Return (flags, mode, paths) for every chmod in the payload."""
    found = []
    for chunk in split_commands(text):
        tokens = chunk.split()
        while tokens and (tokens[0] in ('sudo', 'doas', 'env')
                          or VAR_ASSIGN_RE.fullmatch(tokens[0])):
            tokens = tokens[1:]
        if not tokens or tokens[0] != 'chmod':
            continue
        flags = []
        mode = None
        paths = []
        for arg in tokens[1:]:
            if mode is None and arg.startswith('-'):
                flags.append(arg)
            elif mode is None:
                mode = arg
            else:
                paths.append(arg.strip('"\''))
        found.append((flags, mode, paths))
    return found


def stage_command(stage):
    """Leading command word of one pipeline stage - env/sudo/doas
    wrappers, their options, and VAR=value prefixes are skipped -
    or None for an empty stage."""
    tokens = stage.split()
    i = 0
    while i < len(tokens):
        token = tokens[i]
        word = token.rsplit('/', 1)[-1]
        if (word in ('sudo', 'doas', 'env')
                or token.startswith('-')
                or VAR_ASSIGN_RE.fullmatch(token)):
            i += 1
            continue
        break
    if i >= len(tokens):
        return None
    return tokens[i].rsplit('/', 1)[-1]


def is_shell_command(word):
    """True for shell or interpreter command words."""
    return (word is not None
            and (word in SHELL_COMMANDS
                 or PYTHON_COMMAND_RE.fullmatch(word) is not None))


def pipes_fetch_to_shell(text):
    """True when a RUN payload pipes curl/wget output - through any
    number of intermediate stages - into a shell or interpreter."""
    for chain in RUN_CHAIN_SPLIT_RE.split(text):
        commands = [stage_command(stage)
                    for stage in RUN_STAGE_SPLIT_RE.split(chain)]
        for i, command in enumerate(commands):
            if command not in FETCH_COMMANDS:
                continue
            if any(is_shell_command(later)
                   for later in commands[i + 1:]):
                return True
    return False


def mode_grants_world_write(mode, paths):
    """True when a chmod mode grants write bits to other/all users.
    Numeric modes of three or more octal digits, leading zeros
    included, are normalized via int(mode, 8); the only exemption is
    the exact sticky-bit octal value 1777 with every target path
    being /tmp or /var/tmp."""
    if not mode:
        return False
    if re.fullmatch(r'[0-7]{3,}', mode):
        value = int(mode, 8)
        if value == 0o1777 and paths and all(
                path.rstrip('/') in ('/tmp', '/var/tmp')
                for path in paths):
            return False
        return (value & 0o002) != 0
    for clause in mode.split(','):
        match = CHMOD_CLAUSE_RE.fullmatch(clause)
        if not match:
            continue
        classes, op, perms = match.groups()
        if (op in '+=' and 'w' in perms
                and (not classes or 'o' in classes or 'a' in classes)):
            return True
    return False


def chmod_grants_arx(flags, mode, paths, tree_dest):
    """True when a recursive chmod grants others read + traversal
    (a+rX-style, no write bits) onto a path covering tree_dest."""
    if mode is None or not any(f in ('-R', '--recursive')
                               for f in flags):
        return False
    grant = False
    for clause in mode.split(','):
        match = CHMOD_CLAUSE_RE.fullmatch(clause)
        if not match:
            continue
        classes, op, perms = match.groups()
        if (op in '+=' and (not classes or 'a' in classes
                            or 'o' in classes)
                and 'r' in perms and ('x' in perms or 'X' in perms)
                and 'w' not in perms):
            grant = True
    if not grant:
        return False
    for path in paths:
        cleaned = path.rstrip('/')
        if cleaned == tree_dest or tree_dest.startswith(cleaned + '/'):
            return True
    return False


def gateway_assignment_values(keyword, rest):
    """Value tokens assigned to the gateway variable by an
    ENV/ARG/CMD/ENTRYPOINT payload. A CMD/ENTRYPOINT payload in JSON
    exec form is parsed with json.loads, falling back to the
    bracket-stripped, comma-split, quote-stripped tokens when the
    JSON is malformed, so every array element token is inspected;
    other payloads are scanned quote-stripped."""
    if keyword in ('CMD', 'ENTRYPOINT') and rest.startswith('['):
        try:
            elements = json.loads(rest)
        except ValueError:
            elements = None
        if not isinstance(elements, list):
            elements = [token.strip(' \t"\'')
                        for token in rest.strip('[]').split(',')]
        texts = [element for element in elements
                 if isinstance(element, str)]
    else:
        texts = [rest.replace('"', '').replace("'", '')]
    values = []
    for text in texts:
        values.extend(match.group(1)
                      for match in GATEWAY_ASSIGN_RE.finditer(text))
    return values


# ---- invariants 1 + 2: digest pins, BUILDPLATFORM on the web stage ---
node_stage = False
for lineno, keyword, rest in instructions:
    if keyword != 'FROM':
        continue
    image, _, flags = from_parts(rest)
    if image is None or not DIGEST_RE.search(image):
        violation(lineno, 'FROM must pin an immutable '
                  '@sha256:<64 lowercase hex> digest, got: %s'
                  % (image if image else rest))
        continue
    if image_base(image) == 'node':
        node_stage = True
        if '--platform=$BUILDPLATFORM' not in flags:
            violation(lineno, 'Node-based web build stage must set '
                      '--platform=$BUILDPLATFORM')

stage_starts = [i for i, ins in enumerate(instructions)
                if ins[1] == 'FROM']
final_user = None
final_user_lineno = None
if not stage_starts:
    violation(1, 'file declares no FROM stage')
else:
    final_start = stage_starts[-1]

    # ---- invariant 3: numeric non-root USER in the final stage --------
    for lineno, keyword, rest in instructions[final_start:]:
        if keyword == 'USER' and rest.split():
            final_user = rest.split()[0]
            final_user_lineno = lineno
    if final_user is None:
        violation(instructions[final_start][0],
                  'final stage must declare a numeric non-root USER '
                  '(uid != 0)')
    else:
        match = re.fullmatch(r'(\d+)(?::(\d+))?', final_user)
        if not match:
            violation(final_user_lineno, 'final USER must be a numeric '
                      'uid[:gid], got: %s' % final_user)
        elif int(match.group(1)) == 0:
            violation(final_user_lineno, 'final USER must be non-root '
                      '(uid != 0), got: %s' % final_user)

    # ---- invariant 6: root-owned, read-only bundled trees -------------
    tree_copy = {}
    for idx in range(final_start, len(instructions)):
        lineno, keyword, rest = instructions[idx]
        if keyword != 'COPY':
            continue
        chown = None
        chmod_mode = None
        args = []
        for token in rest.split():
            if token.startswith('--chown='):
                chown = token.split('=', 1)[1]
            elif token.startswith('--chmod='):
                chmod_mode = token.split('=', 1)[1]
            elif token.startswith('--'):
                continue
            else:
                args.append(token)
        if not args:
            continue
        dest = args[-1].strip('"\'[]').rstrip('/')
        if chmod_mode and mode_grants_world_write(chmod_mode, [dest]):
            violation(lineno, 'COPY --chmod grants world-write bits: %s'
                      % chmod_mode)
        for tree in BUNDLED_TREES:
            if dest != '/usr/share/hermes/' + tree:
                continue
            tree_copy[tree] = idx
            if chown is not None:
                uid = chown.split(':', 1)[0]
                if uid not in ('0', 'root'):
                    violation(lineno,
                              'COPY of bundled tree /usr/share/hermes/%s '
                              'must stay root-owned, got --chown=%s'
                              % (tree, chown))
    for tree in sorted(tree_copy):
        tree_dest = '/usr/share/hermes/' + tree
        granted = False
        for idx in range(tree_copy[tree] + 1, len(instructions)):
            if instructions[idx][1] != 'RUN':
                continue
            for flags, mode, paths in chmod_invocations(
                    instructions[idx][2]):
                if chmod_grants_arx(flags, mode, paths, tree_dest):
                    granted = True
        if not granted:
            violation(instructions[tree_copy[tree]][0],
                      'bundled tree /usr/share/hermes/%s lacks a '
                      'recursive a+rX grant (read + traversal, no write '
                      'bits) after its COPY' % tree)

# ---- invariant 4: gateway authentication kill switch ------------------
for lineno, keyword, rest in instructions:
    if keyword not in ('ENV', 'CMD', 'ENTRYPOINT', 'ARG'):
        continue
    values = gateway_assignment_values(keyword, rest)
    if any(value == '1' or value.startswith('$') for value in values):
        violation(lineno, '%s must not enable %s (=1 or a '
                  'variable indirection)' % (keyword, GATEWAY_VAR))

# ---- invariant 5: no pipe-to-shell, no world-write in RUN ------------
for lineno, keyword, rest in instructions:
    if keyword != 'RUN':
        continue
    if pipes_fetch_to_shell(rest):
        violation(lineno,
                  'RUN must not pipe curl/wget output into a shell')
    for flags, mode, paths in chmod_invocations(rest):
        if mode_grants_world_write(mode, paths):
            violation(lineno, 'RUN chmod grants world-write bits: %s'
                      % mode)

# ---- invariant 7: toolchain channel matches the Rust builder ---------
toolchain_path = os.path.join(
    os.path.dirname(os.path.abspath(target)), 'rust-toolchain.toml')
channel = None
if os.path.isfile(toolchain_path):
    with open(toolchain_path, 'r', encoding='utf-8') as handle:
        toolchain_text = handle.read()
    match = re.search(r'^\s*channel\s*=\s*"([^"]+)"',
                      toolchain_text, re.MULTILINE)
    if match:
        channel = match.group(1)
if channel:
    if not re.fullmatch(r'\d+\.\d+\.\d+', channel):
        violation(1, 'rust-toolchain.toml channel must be '
                  'MAJOR.MINOR.PATCH, got: %s' % channel)
    else:
        for lineno, keyword, rest in instructions:
            if keyword != 'FROM':
                continue
            image, _, _ = from_parts(rest)
            if image is None or image_base(image) != 'rust':
                continue
            tag = image_tag(image)
            match = re.fullmatch(
                r'v?(\d+\.\d+\.\d+)(?:[-+][0-9A-Za-z.-]+)?', tag or '')
            if not match:
                violation(lineno, 'cannot determine the full Rust version '
                          'of the builder image tag: %s' % tag)
            elif match.group(1) != channel:
                violation(lineno, 'rust-toolchain.toml channel %s does not '
                          'match Rust builder image tag %s '
                          '(MAJOR.MINOR.PATCH)' % (channel, tag))
            break

# ---- report ------------------------------------------------------------
if violations:
    sys.stderr.write('%s: FAIL: %d invariant violation(s) in %s:\n'
                     % (NAME, len(violations), target))
    for lineno, message in violations:
        sys.stderr.write('  line %d: %s\n' % (lineno, message))
    sys.exit(1)

summary = '%s: PASS: %d pinned stages, non-root USER %s' % (
    NAME, len(stage_starts), final_user)
if node_stage:
    summary += ', BUILDPLATFORM web stage'
summary += ', read-only assets'
sys.stdout.write(summary + '\n')
PY
}

self_test() {
    local work
    work="$(mktemp -d "${TMPDIR:-/tmp}/check-containerfile.XXXXXX")"
    cleanup() { rm -rf "$work"; }
    trap cleanup EXIT

    # Hermetic fixtures: every mutation is derived from the real
    # Containerfile so each case differs in exactly one invariant.
    python3 - "$DEFAULT_TARGET" "$work" <<'PY'
import re
import sys
from pathlib import Path

source = Path(sys.argv[1]).read_text(encoding='utf-8')
work = Path(sys.argv[2])


def write(name, text):
    (work / name).write_text(text, encoding='utf-8')


def toolchain_fixture(name, channel):
    out = work / name
    out.mkdir()
    (out / 'Containerfile').write_text(source, encoding='utf-8')
    (out / 'rust-toolchain.toml').write_text(
        '[toolchain]\nchannel = "%s"\n' % channel, encoding='utf-8')


builder = re.search(r'rust:(\d+)\.(\d+)\.(\d+)', source)
if builder is None:
    raise SystemExit('self-test: cannot derive the Rust builder version')
major, minor, patch = (int(part) for part in builder.groups())


# unpinned and malformed digests
write('unpinned-from', re.sub(r'@sha256:[0-9a-f]{64}', '',
                              source, count=1))
write('short-digest',
      re.sub(r'@sha256:([0-9a-f]{64})',
             lambda m: '@sha256:' + m.group(1)[:63],
             source, count=1))
# root, zero, and absent runtime users
write('user-root', source.replace('USER 65532:65532', 'USER root'))
write('user-zero', source.replace('USER 65532:65532', 'USER 0'))
write('user-missing', source.replace('USER 65532:65532\n', ''))
# web stage without the cross-compilation pin
write('no-buildplatform',
      source.replace('--platform=$BUILDPLATFORM ', ''))
# unauthenticated gateway enabled via ENV and via shell-form CMD
write('unauth-env', source.replace(
    'USER 65532:65532',
    'ENV HERMES_GATEWAY_ALLOW_UNAUTHENTICATED=1\nUSER 65532:65532'))
write('unauth-cmd', re.sub(
    r'^CMD .*$',
    'CMD HERMES_GATEWAY_ALLOW_UNAUTHENTICATED=1 gateway serve',
    source, count=1, flags=re.MULTILINE))
# unauthenticated gateway via shell-form ENTRYPOINT, ARG, and
# variable indirection
write('unauth-entrypoint', source.replace(
    'ENTRYPOINT ["/usr/local/bin/hermes"]',
    'ENTRYPOINT HERMES_GATEWAY_ALLOW_UNAUTHENTICATED=1 '
    '/usr/local/bin/hermes'))
write('unauth-arg', source.replace(
    'USER 65532:65532',
    'ARG HERMES_GATEWAY_ALLOW_UNAUTHENTICATED=1\nUSER 65532:65532'))
write('unauth-env-indirect', source.replace(
    'USER 65532:65532',
    'ENV HERMES_GATEWAY_ALLOW_UNAUTHENTICATED=$GATEWAY_MODE\n'
    'USER 65532:65532'))
# unauthenticated gateway via JSON exec-form CMD and ENTRYPOINT
write('unauth-cmd-exec', re.sub(
    r'^CMD .*$',
    'CMD ["env","HERMES_GATEWAY_ALLOW_UNAUTHENTICATED=1","hermes"]',
    source, count=1, flags=re.MULTILINE))
write('unauth-entrypoint-exec', source.replace(
    'ENTRYPOINT ["/usr/local/bin/hermes"]',
    'ENTRYPOINT ["env","HERMES_GATEWAY_ALLOW_UNAUTHENTICATED=1",'
    '"hermes"]'))
# network fetch piped into a shell
write('curl-pipe-sh', source.replace(
    'USER 65532:65532',
    'RUN curl -fsSL https://example.invalid/install | sh\n'
    'USER 65532:65532'))
write('wget-pipe-bash', source.replace(
    'USER 65532:65532',
    'RUN wget -qO- https://example.invalid/install | bash\n'
    'USER 65532:65532'))
# network fetch piped into a shell through intermediate stages
write('curl-pipe-tee-sh', source.replace(
    'USER 65532:65532',
    'RUN curl https://example.invalid/x | tee /tmp/f | sh\n'
    'USER 65532:65532'))
write('curl-pipe-cat-bash', source.replace(
    'USER 65532:65532',
    'RUN curl -fsSL https://example.invalid/x | cat | bash\n'
    'USER 65532:65532'))
write('wget-pipe-python3', source.replace(
    'USER 65532:65532',
    'RUN wget -qO- https://example.invalid/x | python3 -\n'
    'USER 65532:65532'))
# world-writable grants
write('chmod-777', source.replace(
    'USER 65532:65532',
    'RUN chmod 777 /var/lib/hermes\nUSER 65532:65532'))
write('chmod-ow', source.replace(
    'USER 65532:65532',
    'RUN chmod -R o+w /usr/share/hermes/web\nUSER 65532:65532'))
write('chmod-arwx',
      source.replace('chmod -R a+rX', 'chmod -R a+rwX'))
# sticky-bit mode off the /tmp|/var/tmp targets, or off 1777 exactly
write('chmod-1777-asset', source.replace(
    'USER 65532:65532',
    'RUN chmod 1777 /usr/share/hermes\nUSER 65532:65532'))
write('chmod-1666-tmp', source.replace(
    'USER 65532:65532',
    'RUN chmod 1666 /tmp\nUSER 65532:65532'))
write('chmod-1777-vartmp', source.replace(
    'chmod 1777 /tmp', 'chmod 1777 /var/tmp'))
# leading-zero five-digit octal modes must normalize, not slip past
write('chmod-01777-asset', source.replace(
    'USER 65532:65532',
    'RUN chmod 01777 /usr/share/hermes\nUSER 65532:65532'))
write('chmod-00777-var', source.replace(
    'USER 65532:65532',
    'RUN chmod 00777 /var/lib/hermes\nUSER 65532:65532'))
# bundled trees without the read-only grant, or handed to the runtime
write('missing-arx', re.sub(r'^RUN chmod -R a\+rX.*$', '',
                            source, count=1, flags=re.MULTILINE))
write('chown-runtime-uid', source.replace(
    'COPY --chown=0:0 skills /usr/share/hermes/skills',
    'COPY --chown=65532:65532 skills /usr/share/hermes/skills'))
# toolchain channel drifting away from the pinned builder image, plus a
# truncated two-part channel; the cases prove the full MAJOR.MINOR.PATCH
# version is enforced.
toolchain_fixture('toolchain-patch-drift',
                  '%d.%d.%d' % (major, minor, patch + 1))
toolchain_fixture('toolchain-minor-drift',
                  '%d.%d.%d' % (major, minor + 1, patch))
toolchain_fixture('toolchain-two-part', '%d.%d' % (major, minor))
PY

    local total=0 failed=0

    # run_case <ok|fail> <description> <expected substring (may be
    # empty)> -- <script arguments...>
    run_case() {
        local want="$1" desc="$2" keyword="$3"
        shift 3
        if [ "${1:-}" = "--" ]; then
            shift
        fi
        local out rc=0
        out="$("$SELF" "$@" 2>&1)" || rc=$?
        total=$((total + 1))
        local good=0
        if { [ "$want" = ok ] && [ "$rc" -eq 0 ]; } \
            || { [ "$want" = fail ] && [ "$rc" -ne 0 ]; }; then
            good=1
        fi
        if [ "$good" -eq 1 ] && [ -n "$keyword" ]; then
            case "$out" in
                *"$keyword"*) ;;
                *) good=0 ;;
            esac
        fi
        if [ "$good" -eq 1 ]; then
            printf '  ok   %s\n' "$desc"
        else
            failed=$((failed + 1))
            printf '  FAIL %s (exit %d, want %s)\n' \
                "$desc" "$rc" "$want" >&2
            printf '%s\n' "$out" | sed 's/^/       | /' >&2
        fi
        return 0
    }

    printf '%s: self-test: running hermetic offline cases\n' "$PROGRAM"
    run_case ok 'current Containerfile passes with the default target' \
        'check-containerfile: PASS:' --
    run_case ok '-h prints usage and exits 0' '' -- -h
    run_case ok '--help prints usage and exits 0' '' -- --help
    run_case fail 'unpinned FROM tag fails closed' 'digest' \
        -- "$work/unpinned-from"
    run_case fail 'truncated 63-hex digest fails closed' 'digest' \
        -- "$work/short-digest"
    run_case fail 'USER root fails closed' 'USER' -- "$work/user-root"
    run_case fail 'USER 0 fails closed' 'USER' -- "$work/user-zero"
    run_case fail 'missing final USER fails closed' 'USER' \
        -- "$work/user-missing"
    run_case fail 'missing BUILDPLATFORM on the web stage fails closed' \
        'BUILDPLATFORM' -- "$work/no-buildplatform"
    run_case fail 'ENV enabling the unauthenticated gateway fails' \
        'HERMES_GATEWAY_ALLOW_UNAUTHENTICATED' -- "$work/unauth-env"
    run_case fail 'CMD enabling the unauthenticated gateway fails' \
        'HERMES_GATEWAY_ALLOW_UNAUTHENTICATED' -- "$work/unauth-cmd"
    run_case fail 'JSON exec-form CMD gateway bypass fails closed' \
        'HERMES_GATEWAY_ALLOW_UNAUTHENTICATED' -- "$work/unauth-cmd-exec"
    run_case fail 'JSON exec-form ENTRYPOINT gateway bypass fails closed' \
        'HERMES_GATEWAY_ALLOW_UNAUTHENTICATED' \
        -- "$work/unauth-entrypoint-exec"
    run_case fail 'ENTRYPOINT enabling the unauthenticated gateway fails' \
        'HERMES_GATEWAY_ALLOW_UNAUTHENTICATED' \
        -- "$work/unauth-entrypoint"
    run_case fail 'ARG enabling the unauthenticated gateway fails' \
        'HERMES_GATEWAY_ALLOW_UNAUTHENTICATED' -- "$work/unauth-arg"
    run_case fail 'ENV gateway variable indirection fails closed' \
        'HERMES_GATEWAY_ALLOW_UNAUTHENTICATED' \
        -- "$work/unauth-env-indirect"
    run_case fail 'curl piped into sh fails closed' 'pipe' \
        -- "$work/curl-pipe-sh"
    run_case fail 'wget piped into bash fails closed' 'pipe' \
        -- "$work/wget-pipe-bash"
    run_case fail 'multi-hop curl | tee | sh fails closed' 'pipe' \
        -- "$work/curl-pipe-tee-sh"
    run_case fail 'multi-hop curl | cat | bash fails closed' 'pipe' \
        -- "$work/curl-pipe-cat-bash"
    run_case fail 'wget piped into python3 fails closed' 'pipe' \
        -- "$work/wget-pipe-python3"
    run_case fail 'chmod 777 fails closed' 'world-write' \
        -- "$work/chmod-777"
    run_case fail 'chmod o+w fails closed' 'world-write' \
        -- "$work/chmod-ow"
    run_case fail 'a+rwX asset grant fails closed' 'world-write' \
        -- "$work/chmod-arwx"
    run_case fail 'chmod 1777 on a non-tmp path fails closed' \
        'world-write' -- "$work/chmod-1777-asset"
    run_case fail 'leading-zero chmod 01777 on a non-tmp path fails' \
        'world-write' -- "$work/chmod-01777-asset"
    run_case fail 'leading-zero chmod 00777 fails closed' 'world-write' \
        -- "$work/chmod-00777-var"
    run_case fail 'chmod 1666 on /tmp fails closed' 'world-write' \
        -- "$work/chmod-1666-tmp"
    run_case ok 'sticky-bit 1777 on /var/tmp stays exempt' '' \
        -- "$work/chmod-1777-vartmp"
    run_case fail 'missing a+rX asset grant fails closed' 'a+rX' \
        -- "$work/missing-arx"
    run_case fail 'non-root --chown on bundled skills fails closed' \
        'root-owned' -- "$work/chown-runtime-uid"
    run_case fail 'missing file exits non-zero' '' \
        -- "$work/absent-Containerfile"
    run_case fail 'unknown flag exits non-zero' '' -- --bogus
    run_case fail 'toolchain patch drift fails closed' \
        'MAJOR.MINOR.PATCH' \
        -- "$work/toolchain-patch-drift/Containerfile"
    run_case fail 'toolchain minor drift fails closed' 'channel' \
        -- "$work/toolchain-minor-drift/Containerfile"
    run_case fail 'two-part toolchain channel fails closed' \
        'channel must be MAJOR.MINOR.PATCH' \
        -- "$work/toolchain-two-part/Containerfile"

    rm -rf "$work"
    trap - EXIT
    if [ "$failed" -gt 0 ]; then
        printf '%s: self-test: %d of %d case(s) failed\n' \
            "$PROGRAM" "$failed" "$total" >&2
        return 1
    fi
    printf '%s: self-test: %d of %d case(s) passed\n' \
        "$PROGRAM" "$total" "$total"
}

case "${1:-}" in
    -h|--help)
        usage
        exit 0
        ;;
    --self-test)
        if [ "$#" -gt 1 ]; then
            printf '%s: error: --self-test takes no arguments\n' \
                "$PROGRAM" >&2
            exit 2
        fi
        self_test
        exit $?
        ;;
    -*)
        printf '%s: unknown argument: %s\n' "$PROGRAM" "$1" >&2
        usage >&2
        exit 2
        ;;
esac

if [ "$#" -gt 1 ]; then
    printf '%s: error: too many arguments\n' "$PROGRAM" >&2
    usage >&2
    exit 2
fi

verify "${1:-$DEFAULT_TARGET}"
