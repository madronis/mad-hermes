#!/usr/bin/env bash
#
# check-oci-smoke.sh — live no-push OCI smoke gate for the hardened
# container image.
#
# Verified invariants (fail-closed, no registry access, no push):
#
#   1. the image config declares USER 65532:65532 and a probe container
#      really runs as uid:gid 65532:65532;
#   2. the hermes --version binary runs cleanly as 65532:65532;
#   3. the bundled skills tree stays readable for uid 65532 (skipped
#      when the image ships no skills tree);
#   4. `gateway serve --bind 0.0.0.0 --port 18443` with no bearer
#      token fails closed: non-zero exit plus the unauthenticated
#      non-loopback bind refusal message.
#
# Every probe container starts with --user=65532:65532 --read-only
# --cap-drop=ALL --security-opt=no-new-privileges --network=none
# --pull=never: dropped capabilities, read-only rootfs, no network, no
# registry pull, so the smoke run itself cannot mutate anything.
#
# 100% shell: bash + coreutils (timeout, mktemp); no Python anywhere.
#
# Determinism: LC_ALL=C; the offline self-test runs mock docker/podman
# and timeout shims inside a mktemp -d scratch directory (removed by an
# EXIT trap) and needs no container runtime, network, or image.
#
# Usage:
#   scripts/check-oci-smoke.sh --image <IMAGE_REF> [--runtime docker|podman]
#   scripts/check-oci-smoke.sh --self-test
#   scripts/check-oci-smoke.sh -h | --help
#
# --runtime defaults to docker, falling back to podman. Every probe
# container is bounded by CHECK_OCI_SMOKE_GW_TIMEOUT seconds (default
# 30, range 1..99999) and escalates to SIGKILL after
# CHECK_OCI_SMOKE_KILL_AFTER (default 5s) so a probe that ignores
# SIGTERM cannot outlive its bound; any timeout or signal exit (124,
# 137, or >= 128) fails closed even when the refusal message was
# printed. Every probe container gets a deterministic unique name and
# is force-removed inline and by the EXIT trap, so a timed-out probe
# can never leak a container.
#
# Exit codes: 0 all checks passed; 1 a verification failed; 2 usage
# error; 3 preflight failure (invalid image reference, missing runtime,
# or image absent from the local runtime store).

set -euo pipefail
export LC_ALL=C

PROGRAM="check-oci-smoke"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"

readonly EXPECTED_UID_GID="65532:65532"
readonly GATEWAY_BIND="0.0.0.0"
readonly GATEWAY_PROBE_PORT="18443"
readonly REFUSAL_MARKER="refusing unauthenticated non-loopback gateway bind"
GATEWAY_TIMEOUT_SECONDS="${CHECK_OCI_SMOKE_GW_TIMEOUT:-30}"
GATEWAY_KILL_AFTER="${CHECK_OCI_SMOKE_KILL_AFTER:-5s}"

usage() {
    cat <<USAGE
usage: scripts/check-oci-smoke.sh --image <IMAGE_REF> [--runtime docker|podman]
       scripts/check-oci-smoke.sh --self-test
       scripts/check-oci-smoke.sh -h | --help

  Live no-push OCI smoke gate for the hardened container image: the
  image must declare and run as the non-root 65532:65532 user, run the
  binary cleanly, keep the bundled skills tree readable for that user,
  and fail closed on an unauthenticated non-loopback gateway bind. The
  image is only ever read from the local runtime store, never pulled.

  --runtime defaults to docker, falling back to podman. Every probe
  container is bounded by CHECK_OCI_SMOKE_GW_TIMEOUT seconds (default
  30, range 1..99999) and escalates to SIGKILL after
  CHECK_OCI_SMOKE_KILL_AFTER (default 5s); any timeout or signal exit
  (124, 137, or >= 128) fails closed even when the refusal message was
  printed, and every probe container is named and force-removed inline
  and by the EXIT trap on every exit path.

  Exit codes: 0 pass, 1 verification failure, 2 usage error,
  3 preflight failure.
USAGE
}

usage_error() {
    printf '%s: error: %s\n' "$PROGRAM" "$1" >&2
    usage >&2
    exit 2
}

preflight_error() {
    printf '%s: error: %s\n' "$PROGRAM" "$1" >&2
    exit 3
}

check_failed() {
    printf '%s: FAIL: %s\n' "$PROGRAM" "$1" >&2
    exit 1
}

# In-container probe scripts, executed by /bin/sh inside the image with
# the hardened runtime flags. Kept free of single quotes so they can be
# carried as single-quoted shell strings.
readonly USER_PROBE_SCRIPT='set -eu; printf "%s:%s\n" "$(id -u)" "$(id -g)"'

readonly SKILLS_PROBE_SCRIPT='set -eu
dir=${HERMES_BUNDLED_SKILLS:-/usr/share/hermes/skills}
if [ ! -d "$dir" ]; then printf "absent\n"; exit 0; fi
count=$(find "$dir" -type f | wc -l | tr -d "[:space:]")
if [ "$count" -eq 0 ]; then printf "empty bundled skills tree\n" >&2; exit 1; fi
find "$dir" -type f -exec cat {} + >/dev/null
printf "readable %s\n" "$count"'

# Hardened flags for every probe container: non-root user, read-only
# rootfs, no capabilities, no privilege escalation, no network, and no
# registry pull. All use the = form so the value can never detach from
# its flag.
HARDENED_RUN_FLAGS=(
    --rm
    --user="$EXPECTED_UID_GID"
    --read-only
    --cap-drop=ALL
    --security-opt=no-new-privileges
    --network=none
    --pull=never
)

# Conservative OCI reference grammar: optional registry host[:port]/,
# repository path of [A-Za-z0-9._/-], one optional :tag, and an
# optional @sha256:<64 lowercase hex> digest. The character allowlist
# rejects every shell metacharacter (spaces, ; | & $ ( ) \` " ' < > ?
# * ! ~ ^ { } , = %) and the mandatory alphanumeric first character
# rejects option-injecting dash-prefixed references.
validate_image_ref() {
    local ref="$1"
    if [ -z "$ref" ]; then
        preflight_error "invalid image reference: empty"
    fi
    case "$ref" in
        -*)
            preflight_error "invalid image reference (option injection): $ref"
            ;;
    esac
    if ! [[ "$ref" =~ ^([A-Za-z0-9][A-Za-z0-9.-]*(:[0-9]{1,5})?/)?[A-Za-z0-9][A-Za-z0-9._/-]*(:[A-Za-z0-9._-]+)?(@sha256:[0-9a-f]{64})?$ ]]; then
        preflight_error "invalid image reference (allowed: registry host[:port]/, [A-Za-z0-9._/-] path, one :tag, optional @sha256 digest): $ref"
    fi
}

check_image_config_user() {
    local out rc=0
    out="$("$RUNTIME_BIN" inspect --format='{{.Config.User}}' "$IMAGE_REF" 2>&1)" || rc=$?
    if [ "$rc" -ne 0 ]; then
        check_failed "cannot read the image config user: $out"
    fi
    if [ "$out" != "$EXPECTED_UID_GID" ]; then
        check_failed "image config USER is '$out', expected '$EXPECTED_UID_GID'"
    fi
    printf '%s: ok: image config USER is %s\n' "$PROGRAM" "$EXPECTED_UID_GID"
}

check_runtime_user() {
    local out rc=0
    out="$(run_probe "$USER_PROBE_NAME" --entrypoint=/bin/sh "$IMAGE_REF" -c "$USER_PROBE_SCRIPT")" || rc=$?
    if [ "$rc" -ne 0 ]; then
        check_failed "container user probe failed (exit $rc): $out"
    fi
    if [ "$out" != "$EXPECTED_UID_GID" ]; then
        check_failed "container runs as '$out', expected '$EXPECTED_UID_GID'"
    fi
    printf '%s: ok: container runs as %s\n' "$PROGRAM" "$EXPECTED_UID_GID"
}

check_binary_version() {
    local out first_line rc=0
    out="$(run_probe "$BIN_PROBE_NAME" "$IMAGE_REF" --version)" || rc=$?
    if [ "$rc" -ne 0 ]; then
        check_failed "binary --version probe failed (exit $rc): $out"
    fi
    if [ -z "$out" ]; then
        check_failed "binary --version probe printed nothing"
    fi
    first_line="${out%%$'\n'*}"
    printf '%s: ok: binary runs as %s: %s\n' \
        "$PROGRAM" "$EXPECTED_UID_GID" "$first_line"
}

check_bundled_skills() {
    local out rc=0
    out="$(run_probe "$SKILLS_PROBE_NAME" --entrypoint=/bin/sh "$IMAGE_REF" -c "$SKILLS_PROBE_SCRIPT")" || rc=$?
    if [ "$rc" -ne 0 ]; then
        check_failed "bundled skills probe failed (exit $rc): $out"
    fi
    case "$out" in
        absent)
            SKILLS_SUMMARY="bundled skills tree not present"
            printf '%s: ok: bundled skills tree not present in the image (skipped)\n' "$PROGRAM"
            ;;
        readable\ *)
            SKILLS_SUMMARY="bundled skills readable"
            printf '%s: ok: %s\n' "$PROGRAM" "$out"
            ;;
        *)
            check_failed "unexpected bundled skills probe output: $out"
            ;;
    esac
}

# run_probe <container-name> <runtime-arg...>: bounded, named probe
# container run. Every probe container runs under the hardened flags
# plus the passed unique name, is bounded by
# GATEWAY_TIMEOUT_SECONDS with a SIGKILL escalation after
# GATEWAY_KILL_AFTER so no probe can outlive its bound or dodge
# SIGTERM, and is force-removed inline right after the probe; the EXIT
# trap re-removes every name so no path can leak a container. Prints
# the probe output and returns the bounded run's exit status.
run_probe() {
    local name="$1"
    shift
    local out rc=0
    out="$(timeout --kill-after="$GATEWAY_KILL_AFTER" "$GATEWAY_TIMEOUT_SECONDS" \
        "$RUNTIME_BIN" run "${HARDENED_RUN_FLAGS[@]}" --name="$name" "$@" 2>&1)" || rc=$?
    "$RUNTIME_BIN" rm -f "$name" >/dev/null 2>&1 || true
    printf '%s\n' "$out"
    return "$rc"
}

# Safety net for every probe container: armed before the first probe
# launches, so an interrupt or an abort between launch and the inline
# force-remove still cannot leak a named container.
cleanup_probe_containers() {
    local rc=$?
    trap - EXIT
    local name
    for name in "$USER_PROBE_NAME" "$BIN_PROBE_NAME" "$SKILLS_PROBE_NAME" "$GATEWAY_PROBE_NAME"; do
        "$RUNTIME_BIN" rm -f "$name" >/dev/null 2>&1 || true
    done
    exit "$rc"
}

check_gateway_refusal() {
    local out rc=0
    # No bearer token env is passed and the image bakes none, so an
    # unauthenticated non-loopback bind must be refused at startup. The
    # probe is bounded so a binary that serves instead of refusing
    # cannot hang the gate; the bound escalates to SIGKILL after
    # GATEWAY_KILL_AFTER so a probe that ignores SIGTERM cannot outlive
    # it either. Every timeout or signal exit (124, 137, or any >= 128,
    # which covers SIGKILL from the escalation) fails closed even when
    # the refusal message was printed: a gateway that prints the marker
    # and then hangs can never pass this gate.
    out="$(run_probe "$GATEWAY_PROBE_NAME" "$IMAGE_REF" gateway serve \
        --bind "$GATEWAY_BIND" --port "$GATEWAY_PROBE_PORT")" || rc=$?
    if [ "$rc" -eq 0 ]; then
        check_failed "gateway served an unauthenticated non-loopback bind (exit 0) instead of failing closed"
    fi
    if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ] || [ "$rc" -ge 128 ]; then
        check_failed "gateway did not fail closed within ${GATEWAY_TIMEOUT_SECONDS}s (probe killed by timeout or signal, exit $rc)"
    fi
    if [[ "$out" != *"$REFUSAL_MARKER"* ]]; then
        check_failed "gateway exited non-zero (exit $rc) without the unauthenticated-bind refusal message: $out"
    fi
    printf '%s: ok: gateway refuses an unauthenticated non-loopback bind (exit %d)\n' \
        "$PROGRAM" "$rc"
}

self_test() {
    local work mockbin cleanbin mocklog out rc=0
    local gw_run_name gw_rm_name
    local runs_found bounds_found evil_ref inj_dir
    local total=0 failed=0
    # Hermeticity: no ambient CHECK_OCI_SMOKE_* override or MOCK_LOG
    # left by the caller may leak into any sub-run; every case below
    # sets exactly the environment it means to test. The final nested
    # case proves this against a hostile outer environment.
    unset CHECK_OCI_SMOKE_GW_TIMEOUT CHECK_OCI_SMOKE_KILL_AFTER MOCK_LOG
    work="$(mktemp -d "${TMPDIR:-/tmp}/check-oci-smoke.XXXXXX")"
    cleanup() { rm -rf "$work"; }
    trap cleanup EXIT

    mockbin="$work/bin"
    cleanbin="$work/cleanbin"
    mocklog="$work/mock-invocations.log"
    mkdir "$mockbin" "$cleanbin"

    # Deterministic stand-in container runtime: dispatches on
    # subcommand, image reference, and probe command text; never starts
    # a container, opens the network, or reads the clock. The image
    # reference selects the scenario, so each case differs in exactly
    # one behavior. It logs every invocation when MOCK_LOG is set so
    # the suite can assert the hardened run flags end to end.
    cat >"$mockbin/docker" <<'MOCK_RUNTIME'
#!/usr/bin/env bash
set -u

if [ -n "${MOCK_LOG:-}" ]; then
    printf '%s\n' "$*" >>"$MOCK_LOG"
fi

sub="${1:-}"
start=0
case "$sub" in
    rm)
        # Force-remove of a named smoke container: the mock never
        # creates real container state, so cleanup always succeeds.
        exit 0
        ;;
    image)
        [ "${2:-}" = "inspect" ] || {
            printf 'mock-runtime: unsupported image subcommand\n' >&2
            exit 125
        }
        start=3
        ;;
    inspect|run)
        start=2
        ;;
    *)
        printf 'mock-runtime: unsupported subcommand: %s\n' "$sub" >&2
        exit 125
        ;;
esac

ref=""
have_ref=0
cmd=()
i=0
for arg in "$@"; do
    i=$((i + 1))
    [ "$i" -ge "$start" ] || continue
    if [ "$have_ref" -eq 0 ]; then
        case "$arg" in
            -*) continue ;;
            *) ref="$arg"; have_ref=1; continue ;;
        esac
    fi
    cmd+=("$arg")
done

[ -n "$ref" ] || { printf 'mock-runtime: no image reference\n' >&2; exit 125; }

case "$ref" in
    smoke-missing)
        printf 'Error: No such image: %s\n' "$ref" >&2
        exit 1
        ;;
esac

case "$sub" in
    image)
        # Local existence probe.
        exit 0
        ;;
    inspect)
        case "$ref" in
            smoke-cfg-root) printf '0:0\n' ;;
            *) printf '65532:65532\n' ;;
        esac
        exit 0
        ;;
esac

# Subcommand: run.
[ "${#cmd[@]}" -gt 0 ] || { printf 'mock-runtime: no command\n' >&2; exit 125; }
first="${cmd[0]}"

if [ "$first" = "--version" ]; then
    case "$ref" in
        smoke-version-error)
            printf 'mock-runtime: binary startup failure\n' >&2
            exit 3
            ;;
        *)
            printf '0.0.0-smoke\n'
            exit 0
            ;;
    esac
fi

if [ "$first" = "-c" ]; then
    script="${cmd[1]:-}"
    case "$script" in
        *"id -u"*)
            case "$ref" in
                smoke-run-root) printf '0:0\n' ;;
                smoke-run-bad-uid) printf '1000:1000\n' ;;
                smoke-run-bad-gid) printf '65532:0\n' ;;
                *) printf '65532:65532\n' ;;
            esac
            exit 0
            ;;
        *HERMES_BUNDLED_SKILLS*)
            case "$ref" in
                smoke-skills-denied)
                    printf 'cat: /usr/share/hermes/skills/denied/SKILL.md: Permission denied\n' >&2
                    exit 1
                    ;;
                smoke-skills-absent)
                    printf 'absent\n'
                    exit 0
                    ;;
                smoke-skills-empty)
                    printf 'empty bundled skills tree\n' >&2
                    exit 1
                    ;;
                *)
                    printf 'readable 42\n'
                    exit 0
                    ;;
            esac
            ;;
        *)
            printf 'mock-runtime: unrecognized probe script\n' >&2
            exit 125
            ;;
    esac
fi

if [ "$first" = "gateway" ]; then
    case "$ref" in
        smoke-gateway-open)
            printf 'gateway listening on 0.0.0.0:18443\n'
            exit 0
            ;;
        smoke-gateway-quiet)
            printf 'gateway startup failed: unreachable dependency\n' >&2
            exit 1
            ;;
        smoke-gateway-hang)
            sleep 5
            exit 0
            ;;
        smoke-gateway-term-ignore)
            # Prints the refusal marker, then ignores SIGTERM and
            # hangs: only the SIGKILL escalation can end the probe, so
            # the gate must fail closed on the signal exit even though
            # the marker was printed.
            trap '' TERM
            printf 'refusing unauthenticated non-loopback gateway bind on 0.0.0.0; configure a bearer token or set HERMES_GATEWAY_ALLOW_UNAUTHENTICATED=1\n' >&2
            sleep 10
            exit 0
            ;;
        *)
            printf 'refusing unauthenticated non-loopback gateway bind on 0.0.0.0; configure a bearer token or set HERMES_GATEWAY_ALLOW_UNAUTHENTICATED=1\n' >&2
            exit 1
            ;;
    esac
fi

printf 'mock-runtime: unrecognized command: %s\n' "$first" >&2
exit 125
MOCK_RUNTIME
    chmod 0755 "$mockbin/docker"
    cp "$mockbin/docker" "$mockbin/podman"

    # Logging pass-through for coreutils timeout: records the exact
    # argument vector it was called with (so the suite can assert the
    # gateway probe bound and its SIGKILL escalation end to end), then
    # execs the real timeout found later in PATH. It never alters the
    # bounded-run semantics it observes.
    cat >"$mockbin/timeout" <<'MOCK_TIMEOUT'
#!/usr/bin/env bash
set -u

if [ -n "${MOCK_LOG:-}" ]; then
    printf 'timeout %s\n' "$*" >>"$MOCK_LOG"
fi

self_path="$0"
real=""
IFS=: read -r -a path_dirs <<<"${PATH:-}"
for dir in "${path_dirs[@]}"; do
    [ -n "$dir" ] || dir=.
    cand="$dir/timeout"
    [ -x "$cand" ] || continue
    if [ "$cand" -ef "$self_path" ]; then
        continue
    fi
    real="$cand"
    break
done
[ -n "$real" ] || {
    printf 'mock-timeout: no real timeout binary in PATH\n' >&2
    exit 125
}
exec "$real" "$@"
MOCK_TIMEOUT
    chmod 0755 "$mockbin/timeout"

    # Tool-only PATH without any container runtime, for the
    # missing-runtime fail-closed cases.
    local tool tool_path
    for tool in bash sh env dirname basename mktemp rm grep sed cat timeout sleep; do
        if command -v "$tool" >/dev/null 2>&1; then
            tool_path="$(command -v "$tool")"
            ln -s "$tool_path" "$cleanbin/$tool"
        fi
    done

    # run_case <ok|fail> <description> <expected substring (may be
    # empty)> <PATH for the child> -- <script arguments...>
    run_case() {
        local want="$1" desc="$2" keyword="$3" path="$4"
        shift 4
        if [ "${1:-}" = "--" ]; then
            shift
        fi
        local out rc=0
        out="$(PATH="$path" "$SELF" "$@" 2>&1)" || rc=$?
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

    # assert_log <present|absent> <fixed string> <description>
    assert_log() {
        local want="$1" needle="$2" desc="$3" found=0
        total=$((total + 1))
        if grep -q -F -- "$needle" "$mocklog"; then
            found=1
        fi
        if { [ "$want" = present ] && [ "$found" -eq 1 ]; } \
            || { [ "$want" = absent ] && [ "$found" -eq 0 ]; }; then
            printf '  ok   %s\n' "$desc"
        else
            failed=$((failed + 1))
            printf '  FAIL %s (%s in runtime invocations)\n' \
                "$desc" "$want" >&2
        fi
        return 0
    }

    # assert_log_regex <present|absent> <extended regex> <description>
    # Same as assert_log, for patterns with per-run parts (container
    # names embed the invoking shell pid).
    assert_log_regex() {
        local want="$1" needle="$2" desc="$3" found=0
        total=$((total + 1))
        if grep -q -E -- "$needle" "$mocklog"; then
            found=1
        fi
        if { [ "$want" = present ] && [ "$found" -eq 1 ]; } \
            || { [ "$want" = absent ] && [ "$found" -eq 0 ]; }; then
            printf '  ok   %s\n' "$desc"
        else
            failed=$((failed + 1))
            printf '  FAIL %s (%s in runtime invocations)\n' \
                "$desc" "$want" >&2
        fi
        return 0
    }

    # assert_log_count <exact count> <extended regex> <description>
    # Same as assert_log_regex, but the number of matching logged
    # invocations must equal the exact count (e.g. inline cleanup plus
    # EXIT-trap cleanup for a probe container name).
    assert_log_count() {
        local want_count="$1" needle="$2" desc="$3" found
        found="$(grep -c -E -- "$needle" "$mocklog")" || true
        total=$((total + 1))
        if [ "$found" -eq "$want_count" ]; then
            printf '  ok   %s\n' "$desc"
        else
            failed=$((failed + 1))
            printf '  FAIL %s (found %s matching invocations, want %s)\n' \
                "$desc" "$found" "$want_count" >&2
        fi
        return 0
    }

    # run_preflight_case <description> <expected message> <VAR=VALUE...>
    # Asserts that a hostile environment override fails closed in
    # preflight (exit 3) before any check runs.
    run_preflight_case() {
        local desc="$1" keyword="$2"
        shift 2
        local out rc=0
        out="$(env "$@" PATH="$mockbin:$PATH" "$SELF" --image smoke-ok --runtime docker 2>&1)" || rc=$?
        total=$((total + 1))
        if [ "$rc" -eq 3 ] && [[ "$out" == *"$keyword"* ]]; then
            printf '  ok   %s\n' "$desc"
        else
            failed=$((failed + 1))
            printf '  FAIL %s (exit %d, want preflight failure 3)\n' "$desc" "$rc" >&2
            printf '%s\n' "$out" | sed 's/^/       | /' >&2
        fi
        return 0
    }

    printf '%s: self-test: running hermetic offline cases\n' "$PROGRAM"

    # Happy path through the mock docker runtime, with invocation
    # logging so the hardened flags are asserted end to end.
    : >"$mocklog"
    rc=0
    out="$(MOCK_LOG="$mocklog" PATH="$mockbin:$PATH" "$SELF" --image smoke-ok --runtime docker 2>&1)" || rc=$?
    total=$((total + 1))
    if [ "$rc" -eq 0 ] && [[ "$out" == *"$PROGRAM: PASS:"* ]]; then
        printf '  ok   happy path with the mock docker runtime\n'
    else
        failed=$((failed + 1))
        printf '  FAIL happy path with the mock docker runtime (exit %d, want ok)\n' "$rc" >&2
        printf '%s\n' "$out" | sed 's/^/       | /' >&2
    fi
    assert_log present '--user=65532:65532' \
        'probe containers start with the non-root user'
    assert_log present '--read-only' \
        'probe containers start with a read-only rootfs'
    assert_log present '--cap-drop=ALL' \
        'probe containers drop every capability'
    assert_log present '--security-opt=no-new-privileges' \
        'probe containers disable privilege escalation'
    assert_log present '--network=none' \
        'probe containers start without networking'
    assert_log present '--pull=never' \
        'probe containers never pull from a registry'
    assert_log present '--entrypoint=/bin/sh' \
        'shell probes override the image entrypoint'
    assert_log present '--port 18443' \
        'the gateway probe binds the smoke port'
    assert_log present 'timeout --kill-after=5s 30 ' \
        'the gateway probe bound escalates to SIGKILL after the kill-after duration'
    assert_log_regex present '^run .*--name=hermes-oci-smoke-[0-9]+-user ' \
        'the runtime-user probe container gets a deterministic unique name'
    assert_log_regex present '^run .*--name=hermes-oci-smoke-[0-9]+-bin ' \
        'the binary-version probe container gets a deterministic unique name'
    assert_log_regex present '^run .*--name=hermes-oci-smoke-[0-9]+-skills ' \
        'the bundled-skills probe container gets a deterministic unique name'
    assert_log_regex present '^run .*--name=hermes-oci-smoke-[0-9]+-gw ' \
        'the gateway probe container gets a deterministic unique name'
    assert_log_count 2 '^rm -f hermes-oci-smoke-[0-9]+-user$' \
        'the runtime-user probe is force-removed inline and by the EXIT trap'
    assert_log_count 2 '^rm -f hermes-oci-smoke-[0-9]+-bin$' \
        'the binary-version probe is force-removed inline and by the EXIT trap'
    assert_log_count 2 '^rm -f hermes-oci-smoke-[0-9]+-skills$' \
        'the bundled-skills probe is force-removed inline and by the EXIT trap'
    assert_log_count 2 '^rm -f hermes-oci-smoke-[0-9]+-gw$' \
        'the gateway probe is force-removed inline and by the EXIT trap'
    # Every probe container run must be bounded: exactly four probe
    # runs, one timeout-shim invocation per runtime run invocation.
    total=$((total + 1))
    runs_found="$(grep -c '^run ' "$mocklog")" || true
    bounds_found="$(grep -c '^timeout ' "$mocklog")" || true
    if [ "$runs_found" -eq 4 ] && [ "$bounds_found" -eq "$runs_found" ]; then
        printf '  ok   every probe container run is timeout-bounded with the kill-after escalation\n'
    else
        failed=$((failed + 1))
        printf '  FAIL every probe container run is timeout-bounded (found %s bounded runs for %s probe runs)\n' \
            "$bounds_found" "$runs_found" >&2
    fi
    assert_log absent '--privileged' \
        'no probe container is ever privileged'

    run_case ok 'happy path with the mock podman runtime' \
        "$PROGRAM: PASS:" "$mockbin:$PATH" -- --image smoke-ok --runtime podman

    # Auto-detection must pick docker (never podman) when both mocks
    # are in PATH; the timeout-shim log lines carry the resolved
    # runtime path, so assert the invocations went to the docker mock.
    : >"$mocklog"
    rc=0
    out="$(MOCK_LOG="$mocklog" PATH="$mockbin:$PATH" "$SELF" --image smoke-ok 2>&1)" || rc=$?
    total=$((total + 1))
    if [ "$rc" -eq 0 ] && [[ "$out" == *"$PROGRAM: PASS:"* ]]; then
        printf '  ok   runtime auto-detection picks docker when available\n'
    else
        failed=$((failed + 1))
        printf '  FAIL runtime auto-detection picks docker when available (exit %d, want ok)\n' "$rc" >&2
        printf '%s\n' "$out" | sed 's/^/       | /' >&2
    fi
    assert_log present "$mockbin/docker run" \
        'auto-detection invokes the docker runtime'
    assert_log absent "$mockbin/podman" \
        'auto-detection never invokes the podman runtime'
    run_case ok '--image= and --runtime= forms are accepted' \
        "$PROGRAM: PASS:" "$mockbin:$PATH" -- --image=smoke-ok --runtime=docker
    run_case ok 'a missing bundled skills tree skips the readability check' \
        'not present' "$mockbin:$PATH" -- --image smoke-skills-absent --runtime docker

    run_case fail 'a missing local image fails closed before any check' \
        'no such image' "$mockbin:$PATH" -- --image smoke-missing --runtime docker
    run_case fail 'a root image config USER fails closed' \
        'image config USER' "$mockbin:$PATH" -- --image smoke-cfg-root --runtime docker
    run_case fail 'a root runtime user fails closed' \
        'container runs as' "$mockbin:$PATH" -- --image smoke-run-root --runtime docker
    run_case fail 'a non-65532 runtime uid fails closed' \
        'container runs as' "$mockbin:$PATH" -- --image smoke-run-bad-uid --runtime docker
    run_case fail 'a wrong runtime gid fails closed' \
        'container runs as' "$mockbin:$PATH" -- --image smoke-run-bad-gid --runtime docker
    run_case fail 'a failing --version probe fails closed' \
        '--version probe failed' "$mockbin:$PATH" -- --image smoke-version-error --runtime docker
    run_case fail 'unreadable bundled skills fail closed' \
        'bundled skills probe failed' "$mockbin:$PATH" -- --image smoke-skills-denied --runtime docker
    run_case fail 'an empty bundled skills tree fails closed' \
        'bundled skills probe failed' "$mockbin:$PATH" -- --image smoke-skills-empty --runtime docker
    run_case fail 'an unauthenticated gateway that serves fails closed' \
        'instead of failing closed' "$mockbin:$PATH" -- --image smoke-gateway-open --runtime docker
    run_case fail 'a non-refusal gateway failure fails closed' \
        'refusal message' "$mockbin:$PATH" -- --image smoke-gateway-quiet --runtime docker

    # A gateway that never exits must fail closed through the bounded
    # probe, never leak its named container, and the bound must carry
    # the SIGKILL escalation; the force-remove must target the exact
    # name the probe container was given.
    : >"$mocklog"
    rc=0
    out="$(MOCK_LOG="$mocklog" CHECK_OCI_SMOKE_GW_TIMEOUT=1 CHECK_OCI_SMOKE_KILL_AFTER=1s \
        PATH="$mockbin:$PATH" "$SELF" --image smoke-gateway-hang --runtime docker 2>&1)" || rc=$?
    total=$((total + 1))
    if [ "$rc" -ne 0 ] && [[ "$out" == *'killed by timeout'* ]]; then
        printf '  ok   a gateway that never exits fails closed via timeout\n'
    else
        failed=$((failed + 1))
        printf '  FAIL a gateway that never exits fails closed via timeout (exit %d, want fail)\n' "$rc" >&2
        printf '%s\n' "$out" | sed 's/^/       | /' >&2
    fi
    assert_log present 'timeout --kill-after=1s 1 ' \
        'the hanging gateway probe honors CHECK_OCI_SMOKE_KILL_AFTER'
    assert_log_regex present '^run .*--name=hermes-oci-smoke-[0-9]+-gw ' \
        'the hanging gateway probe container gets a deterministic unique name'
    assert_log_regex present '^rm -f hermes-oci-smoke-[0-9]+-gw$' \
        'the timed-out gateway probe container is force-removed'
    gw_run_name="$(sed -n 's/^run .*--name=\(hermes-oci-smoke-[0-9][0-9]*-gw\).*/\1/p' "$mocklog")"
    gw_rm_name="$(sed -n 's/^rm -f \(hermes-oci-smoke-[0-9][0-9]*-gw\)$/\1/p' "$mocklog")"
    gw_run_name="${gw_run_name%%$'\n'*}"
    gw_rm_name="${gw_rm_name%%$'\n'*}"
    total=$((total + 1))
    if [ -n "$gw_run_name" ] && [ "$gw_run_name" = "$gw_rm_name" ]; then
        printf '  ok   the force-remove targets the exact container the probe named\n'
    else
        failed=$((failed + 1))
        printf '  FAIL the force-remove targets the exact container the probe named (run %s, removed %s)\n' \
            "$gw_run_name" "$gw_rm_name" >&2
    fi

    # A gateway that prints the refusal marker but ignores SIGTERM and
    # hangs must fail closed through the SIGKILL escalation (exit 137)
    # even though the marker was printed, and its named container must
    # be force-removed on every path.
    : >"$mocklog"
    rc=0
    out="$(MOCK_LOG="$mocklog" CHECK_OCI_SMOKE_GW_TIMEOUT=1 CHECK_OCI_SMOKE_KILL_AFTER=1s \
        PATH="$mockbin:$PATH" "$SELF" --image smoke-gateway-term-ignore --runtime docker 2>&1)" || rc=$?
    total=$((total + 1))
    if [ "$rc" -ne 0 ] && [[ "$out" == *'exit 137'* ]]; then
        printf '  ok   a TERM-ignoring gateway that printed the refusal marker still fails closed via SIGKILL\n'
    else
        failed=$((failed + 1))
        printf '  FAIL a TERM-ignoring gateway that printed the refusal marker still fails closed via SIGKILL (exit %d, want fail with exit 137)\n' "$rc" >&2
        printf '%s\n' "$out" | sed 's/^/       | /' >&2
    fi
    assert_log present 'timeout --kill-after=1s 1 ' \
        'the TERM-ignoring gateway probe carries the SIGKILL escalation bound'
    assert_log_count 2 '^rm -f hermes-oci-smoke-[0-9]+-gw$' \
        'the SIGKILLed gateway probe container is force-removed inline and by the EXIT trap'

    # Malformed or out-of-range durations must fail closed in preflight
    # before any check; the bounded ranges exist so no value can
    # overflow a 64-bit integer comparison or reach coreutils timeout
    # as an effectively unbounded duration.
    run_preflight_case 'a zero gateway timeout fails closed' \
        'invalid CHECK_OCI_SMOKE_GW_TIMEOUT' CHECK_OCI_SMOKE_GW_TIMEOUT=0
    run_preflight_case 'a 64-bit-overflowing gateway timeout fails closed' \
        'invalid CHECK_OCI_SMOKE_GW_TIMEOUT' CHECK_OCI_SMOKE_GW_TIMEOUT=9223372036854775808
    run_preflight_case 'an oversized gateway timeout fails closed' \
        'invalid CHECK_OCI_SMOKE_GW_TIMEOUT' CHECK_OCI_SMOKE_GW_TIMEOUT=999999
    run_preflight_case 'a non-numeric gateway timeout fails closed' \
        'invalid CHECK_OCI_SMOKE_GW_TIMEOUT' CHECK_OCI_SMOKE_GW_TIMEOUT=soon
    run_preflight_case 'a leading-zero gateway timeout fails closed' \
        'invalid CHECK_OCI_SMOKE_GW_TIMEOUT' CHECK_OCI_SMOKE_GW_TIMEOUT=05
    run_preflight_case 'an invalid kill-after duration fails closed' \
        'invalid CHECK_OCI_SMOKE_KILL_AFTER' CHECK_OCI_SMOKE_KILL_AFTER=bogus
    run_preflight_case 'a zero kill-after duration fails closed' \
        'invalid CHECK_OCI_SMOKE_KILL_AFTER' CHECK_OCI_SMOKE_KILL_AFTER=0s
    run_preflight_case 'a 64-bit-overflowing kill-after duration fails closed' \
        'invalid CHECK_OCI_SMOKE_KILL_AFTER' CHECK_OCI_SMOKE_KILL_AFTER=9223372036854775808s
    run_preflight_case 'a non-seconds kill-after unit fails closed' \
        'invalid CHECK_OCI_SMOKE_KILL_AFTER' CHECK_OCI_SMOKE_KILL_AFTER=5m

    # Positive control: custom in-range durations are honored end to
    # end and reach the timeout bound of every probe.
    : >"$mocklog"
    rc=0
    out="$(MOCK_LOG="$mocklog" CHECK_OCI_SMOKE_GW_TIMEOUT=60 CHECK_OCI_SMOKE_KILL_AFTER=10 \
        PATH="$mockbin:$PATH" "$SELF" --image smoke-ok --runtime docker 2>&1)" || rc=$?
    total=$((total + 1))
    if [ "$rc" -eq 0 ] && [[ "$out" == *"$PROGRAM: PASS:"* ]]; then
        printf '  ok   custom bounded durations are accepted\n'
    else
        failed=$((failed + 1))
        printf '  FAIL custom bounded durations are accepted (exit %d, want ok)\n' "$rc" >&2
        printf '%s\n' "$out" | sed 's/^/       | /' >&2
    fi
    assert_log present 'timeout --kill-after=10 60 ' \
        'custom bounded durations reach every probe run'

    run_case fail 'a missing container runtime fails closed (auto-detect)' \
        'no container runtime' "$cleanbin" -- --image smoke-ok
    run_case fail 'a missing docker runtime fails closed' \
        'not found in PATH' "$cleanbin" -- --image smoke-ok --runtime docker
    run_case fail 'a missing podman runtime fails closed' \
        'not found in PATH' "$cleanbin" -- --image smoke-ok --runtime podman

    # Command-injection image references must fail closed in preflight
    # before any check runs, and must not create the side-effect file
    # their payload names: every case runs from an empty scratch
    # directory that must stay empty afterwards.
    inj_dir="$work/inject"
    mkdir "$inj_dir"
    for evil_ref in 'smoke;touch pwned' 'smoke$(touch pwned)' 'smoke$(id -u)' 'smoke`id`'; do
        total=$((total + 1))
        rc=0
        out="$(cd "$inj_dir" && PATH="$mockbin:$PATH" "$SELF" --image "$evil_ref" --runtime docker 2>&1)" || rc=$?
        if [ "$rc" -eq 3 ] && [[ "$out" == *'invalid image reference'* ]] \
            && [ -z "$(ls -A "$inj_dir")" ]; then
            printf '  ok   injection via %s fails closed without side effects\n' "$evil_ref"
        else
            failed=$((failed + 1))
            printf '  FAIL injection via %s fails closed without side effects (exit %d, want preflight failure 3)\n' \
                "$evil_ref" "$rc" >&2
            printf '%s\n' "$out" | sed 's/^/       | /' >&2
        fi
    done
    run_case fail 'an image reference with a space fails closed' \
        'invalid image reference' "$mockbin:$PATH" -- --image 'smoke ok'
    run_case fail 'a dash-prefixed image reference fails closed' \
        'option injection' "$mockbin:$PATH" -- --image '-evil'
    run_case fail 'a flag-like image reference value fails closed' \
        'option injection' "$mockbin:$PATH" -- --image --rm
    run_case fail 'an empty image reference fails closed' \
        'required' "$mockbin:$PATH" -- --image ''

    run_case ok '-h prints usage and exits 0' \
        '' "$PATH" -- -h
    run_case ok '--help prints usage and exits 0' \
        'usage:' "$PATH" -- --help
    run_case fail 'an unknown flag exits non-zero' \
        'unknown argument' "$PATH" -- --bogus
    run_case fail 'an invalid --runtime value exits non-zero' \
        'docker or podman' "$PATH" -- --image smoke-ok --runtime bogus
    run_case fail 'a missing --image exits non-zero' \
        'required' "$PATH" -- --runtime docker
    run_case fail 'an extra positional argument exits non-zero' \
        'unknown argument' "$PATH" -- --image smoke-ok extra
    run_case fail '--self-test with extra arguments exits non-zero' \
        'takes no arguments' "$PATH" -- --self-test extra

    # Whole-suite hermeticity: rerun the full self-test once under
    # hostile ambient CHECK_OCI_SMOKE_* overrides; the unset at the top
    # must keep every sub-run on defaults. A guard variable bounds the
    # nesting at exactly one level.
    if [ "${OCI_SMOKE_SELF_TEST_NESTED:-0}" -ne 1 ]; then
        total=$((total + 1))
        rc=0
        out="$(OCI_SMOKE_SELF_TEST_NESTED=1 CHECK_OCI_SMOKE_GW_TIMEOUT=bogus \
            CHECK_OCI_SMOKE_KILL_AFTER=bogus "$SELF" --self-test 2>&1)" || rc=$?
        if [ "$rc" -eq 0 ]; then
            printf '  ok   the suite stays hermetic under hostile ambient CHECK_OCI_SMOKE_* overrides\n'
        else
            failed=$((failed + 1))
            printf '  FAIL the suite stays hermetic under hostile ambient CHECK_OCI_SMOKE_* overrides (exit %d, want ok)\n' "$rc" >&2
            printf '%s\n' "$out" | sed 's/^/       | /' >&2
        fi
    fi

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
esac

IMAGE_REF=""
RUNTIME_CHOICE=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        --image)
            if [ "$#" -lt 2 ]; then
                usage_error "--image requires a value"
            fi
            IMAGE_REF="$2"
            shift 2
            ;;
        --image=*)
            IMAGE_REF="${1#--image=}"
            shift
            ;;
        --runtime)
            if [ "$#" -lt 2 ]; then
                usage_error "--runtime requires a value (docker or podman)"
            fi
            RUNTIME_CHOICE="$2"
            shift 2
            ;;
        --runtime=*)
            RUNTIME_CHOICE="${1#--runtime=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage_error "unknown argument: $1"
            ;;
    esac
done

if [ -z "$IMAGE_REF" ]; then
    usage_error "--image <IMAGE_REF> is required"
fi

case "$RUNTIME_CHOICE" in
    ""|docker|podman) ;;
    *)
        usage_error "invalid --runtime value '$RUNTIME_CHOICE' (want docker or podman)"
        ;;
esac

validate_image_ref "$IMAGE_REF"

RUNTIME=""
RUNTIME_BIN=""
if [ -n "$RUNTIME_CHOICE" ]; then
    RUNTIME="$RUNTIME_CHOICE"
    if command -v "$RUNTIME" >/dev/null 2>&1; then
        RUNTIME_BIN="$(command -v "$RUNTIME")"
    fi
    if [ -z "$RUNTIME_BIN" ]; then
        preflight_error "runtime '$RUNTIME' not found in PATH"
    fi
else
    for candidate in docker podman; do
        if command -v "$candidate" >/dev/null 2>&1; then
            RUNTIME="$candidate"
            RUNTIME_BIN="$(command -v "$candidate")"
            break
        fi
    done
    if [ -z "$RUNTIME_BIN" ]; then
        preflight_error "no container runtime found in PATH (looked for docker, then podman)"
    fi
fi

if ! command -v timeout >/dev/null 2>&1; then
    preflight_error "coreutils 'timeout' is required to bound the gateway probe"
fi

# Strict bounded durations: 1..99999 seconds with no leading zeros,
# so no value can overflow a 64-bit integer comparison or be treated
# by coreutils timeout as an unbounded duration. Anything else (0,
# negative, fractional, other units, oversized) fails closed.
if ! [[ "$GATEWAY_TIMEOUT_SECONDS" =~ ^[1-9][0-9]{0,4}$ ]]; then
    preflight_error "invalid CHECK_OCI_SMOKE_GW_TIMEOUT: '$GATEWAY_TIMEOUT_SECONDS' (want an integer from 1 to 99999 seconds)"
fi

if ! [[ "$GATEWAY_KILL_AFTER" =~ ^[1-9][0-9]{0,4}s?$ ]]; then
    preflight_error "invalid CHECK_OCI_SMOKE_KILL_AFTER: '$GATEWAY_KILL_AFTER' (want a positive seconds duration like 5s, at most 99999)"
fi

# Every probe container gets a deterministic per-run unique name so
# every exit path can force-remove it; the EXIT trap is the safety net
# for interrupts and aborts between launch and the inline removals.
USER_PROBE_NAME="hermes-oci-smoke-$$-user"
BIN_PROBE_NAME="hermes-oci-smoke-$$-bin"
SKILLS_PROBE_NAME="hermes-oci-smoke-$$-skills"
GATEWAY_PROBE_NAME="hermes-oci-smoke-$$-gw"
trap cleanup_probe_containers EXIT

printf '%s: runtime: %s (%s)\n' "$PROGRAM" "$RUNTIME" "$RUNTIME_BIN"
printf '%s: image: %s (local runtime store only, never pulled)\n' \
    "$PROGRAM" "$IMAGE_REF"

out=""
rc=0
out="$("$RUNTIME_BIN" image inspect "$IMAGE_REF" 2>&1)" || rc=$?
if [ "$rc" -ne 0 ]; then
    preflight_error "no such image locally: $IMAGE_REF (this gate never pulls): $out"
fi

SKILLS_SUMMARY=""
check_image_config_user
check_runtime_user
check_binary_version
check_bundled_skills
check_gateway_refusal

printf '%s: PASS: %s image %s: non-root %s (config and runtime), binary ok, %s, gateway fails closed on unauthenticated non-loopback bind\n' \
    "$PROGRAM" "$RUNTIME" "$IMAGE_REF" "$EXPECTED_UID_GID" "${SKILLS_SUMMARY:-bundled skills}"
