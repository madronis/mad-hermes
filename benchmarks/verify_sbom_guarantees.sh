#!/usr/bin/env bash
#
# verify_sbom_guarantees.sh — fail-closed CycloneDX SBOM guarantee checker.
#
# Guarantees enforced on a release SBOM:
#   1. Zero banned telemetry SDK components — checked against the policy
#      denylist below (exact package names, all ecosystems).
#   2. Zero Python and zero Node.js runtime dependencies (no pypi/npm
#      packages, no python/node runtime components).
#
# Scope: both guarantees describe the resolved runtime dependency SBOM
# of the shipped Rust release binary. Build- and skill-helper scripts
# (Python or Node.js) that exist only in the source repository are not
# runtime dependencies of the shipped binary and are outside these
# claims.
#
# Fail-closed: a document that cannot be checked (missing file, invalid
# JSON, unsupported specVersion, missing bomFormat/metadata.component,
# empty or purl-less components, malformed or arbitrarily nested
# components[] entries, or a component whose declared name does not
# match its purl package name) is a failed check, not a skipped one.
#
# Usage:
#   benchmarks/verify_sbom_guarantees.sh <sbom.cdx.json>
#   benchmarks/verify_sbom_guarantees.sh --self-test
#
# Exit codes: 0 guarantees hold; 1 violation or structural failure;
# 2 usage error.

set -euo pipefail

PROGRAM="verify_sbom_guarantees.sh"

usage() {
    echo "usage: ${PROGRAM} <sbom.cdx.json> | ${PROGRAM} --self-test" >&2
    exit 2
}

check_file() {
    local file="$1"
    if [ ! -f "$file" ]; then
        echo "${PROGRAM}: FAIL: no such file: ${file}" >&2
        return 1
    fi
    python3 - "$file" "$PROGRAM" <<'PY_CHECK'
import json
import re
import sys
from urllib.parse import unquote

# Exact package names (lowercase) of banned telemetry SDKs and analytics
# clients — the policy denylist. Matching is exact on package/runtime
# names and purl path components — never on substrings — so unrelated
# names (e.g. "unicode-segmentation") cannot trigger false positives.
TELEMETRY_PACKAGES = frozenset("""
sentry sentry-sdk sentry-cli sentry-android sentry-cocoa sentry-browser
raven raven-js
datadog dd-trace ddtrace datadog-lambda datadog-js
opentelemetry opentelemetry-api opentelemetry-sdk opentelemetry-js
opentelemetry-python opentelemetry-android otel otel-api otel-sdk
posthog posthog-js posthog-node posthog-python
mixpanel mixpanel-js mixpanel-python
amplitude amplitude-js amplitude-python amplitude-node
segment segment-io segment-analytics analytics analytics-core
analytics-node analytics-python analytics-java
bugsnag bugsnag-js bugsnag-python bugsnag-node
rollbar rollbar-js rollbar-python newrelic
statsig statsig-js statsig-node launchdarkly ldclient
heap heapio heap-nodejs
fullstory hotjar gtag ga-gtag google-analytics ga4
firebase-analytics firebase-crashlytics crashlytics
glean telemetry telemetry-sdk apptelemetry
countly matomo moesif moengage clevertap braze kissmetrics
honeycomb honeycomb-beeline libhoney beeline beeline-node
lightstep instana appdynamics dynatrace scoutapm elastic-apm
airbrake airbrake-js errbit bugsee aptabase openreplay
embrace smartlook uxray logrocket
""".split())

# Runtime component names (exact, or with a trailing version such as
# python3.12 / node20 — anchored patterns, not substrings).
PYTHON_RUNTIME_RE = re.compile(r"(python|cpython|pypy)[0-9.]*")
NODE_RUNTIME_RE = re.compile(r"(node|nodejs)[0-9.]*")

# CycloneDX spec versions this checker understands.
SUPPORTED_SPEC_VERSIONS = ("1.5", "1.6")

path = sys.argv[1]
program = sys.argv[2]


def fail(reason):
    print(f"{program}: FAIL: {reason}", file=sys.stderr)
    sys.exit(1)


try:
    with open(path, "r", encoding="utf-8") as handle:
        document = json.load(handle)
except (OSError, ValueError, RecursionError) as error:
    fail(f"cannot parse {path} as JSON: {error}")

if not isinstance(document, dict):
    fail("document is not a JSON object")
if document.get("bomFormat") != "CycloneDX":
    fail("bomFormat is not CycloneDX")
spec_version = document.get("specVersion")
if not isinstance(spec_version, str) or not spec_version:
    fail("specVersion is missing or empty")
if spec_version not in SUPPORTED_SPEC_VERSIONS:
    fail(f"unsupported specVersion {spec_version!r} (expected one of {', '.join(SUPPORTED_SPEC_VERSIONS)})")

metadata = document.get("metadata")
if not isinstance(metadata, dict):
    fail("metadata is missing")
application = metadata.get("component")
if not isinstance(application, dict):
    fail("metadata.component is missing")
for field in ("name", "version"):
    if not isinstance(application.get(field), str) or not application.get(field):
        fail(f"metadata.component.{field} is missing or empty")

components = document.get("components")
if not isinstance(components, list) or not components:
    fail("components list is missing or empty")

purl_types = {}


def purl_package_name(segments):
    # The package name the purl declares: the final path segment with
    # any version stripped, prefixed with an npm-style "@scope"
    # segment when one is present.
    name = segments[-1].split("@")[0] if segments else ""
    if len(segments) >= 2 and segments[0].startswith("@"):
        name = f"{segments[0]}/{name}"
    return name


def check_component(component, where):
    # Returns the number of components checked in this subtree; fails
    # closed on any banned dependency or malformed entry, at any
    # nesting depth of components[].components.
    if not isinstance(component, dict):
        fail(f"{where} is not an object")
    name = component.get("name")
    if not isinstance(name, str) or not name.strip():
        fail(f"{where} has no name")
    purl = component.get("purl")
    if not isinstance(purl, str) or not purl.startswith("pkg:"):
        fail(f"{where} ({name!r}) has no purl — ecosystem cannot be verified")
    rest = purl[len("pkg:"):]
    purl_type, _, path_and_more = rest.partition("/")
    purl_types[purl_type] = purl_types.get(purl_type, 0) + 1
    if purl_type == "pypi":
        fail(f"Python runtime dependency present: {purl}")
    if purl_type == "npm":
        fail(f"Node.js runtime dependency present: {purl}")
    if purl_type != "cargo":
        fail(f"unexpected package ecosystem {purl_type!r}: {purl}")

    # Check every purl path component (handles npm scopes such as
    # @scope/name), the purl package name without its version, and the
    # bare component name, all exact-matched.
    path_part = path_and_more.split("?")[0].split("#")[0]
    segments = [unquote(part) for part in path_part.split("/")]
    name_without_version = purl_package_name(segments)
    candidates = list(segments)
    candidates.append(name_without_version)
    candidates.append(name.strip())
    lowered = {c.strip().lower() for c in candidates if c and c.strip()}
    if lowered & TELEMETRY_PACKAGES:
        fail(f"banned telemetry SDK component present: {name} ({purl})")
    for candidate in lowered:
        if PYTHON_RUNTIME_RE.fullmatch(candidate):
            fail(f"Python runtime component present: {candidate}")
        if NODE_RUNTIME_RE.fullmatch(candidate):
            fail(f"Node.js runtime component present: {candidate}")
    if name_without_version.strip().lower() != name.strip().lower():
        fail(
            f"component name {name!r} does not match its purl package "
            f"name {name_without_version!r}: {purl}"
        )

    checked = 1
    nested = component.get("components")
    if nested is not None:
        if not isinstance(nested, list):
            fail(f"{where} ({name!r}) has a non-list components field")
        for index, child in enumerate(nested):
            checked += check_component(child, f"{where}.components[{index}]")
    return checked


try:
    total = 0
    for index, component in enumerate(components):
        total += check_component(component, f"components[{index}]")
except RecursionError:
    fail("component nesting is too deep to inspect")

types_summary = ", ".join(f"{kind}:{count}" for kind, count in sorted(purl_types.items()))
print(
    f"{program}: PASS: {total} components ({types_summary}); "
    "zero banned telemetry SDKs (denylist-checked); zero Python and "
    "zero Node.js runtime dependencies in the shipped Rust release binary"
)
PY_CHECK
}

write_fixtures() {
    local dir="$1"
    python3 - "$dir" <<'PY_FIXTURES'
import json
import os
import sys

root = sys.argv[1]

def write(name, document, raw=None):
    path = os.path.join(root, name)
    with open(path, "w", encoding="utf-8") as handle:
        if raw is not None:
            handle.write(raw)
        else:
            json.dump(document, handle, indent=2)

def component(name, version, purl, **extra):
    entry = {"type": "library", "name": name, "version": version, "purl": purl}
    entry.update(extra)
    return entry

application = {
    "bom-ref": "pkg:cargo/hermes@0.1.0",
    "type": "application",
    "name": "hermes",
    "version": "0.1.0",
    "purl": "pkg:cargo/hermes@0.1.0",
}

def document(components, spec_version="1.5"):
    return {
        "bomFormat": "CycloneDX",
        "specVersion": spec_version,
        "version": 1,
        "metadata": {"component": application},
        "components": components,
    }

clean = document([
    component("async-trait", "0.1.89", "pkg:cargo/async-trait@0.1.89"),
    component("unicode-segmentation", "1.12.0", "pkg:cargo/unicode-segmentation@1.12.0"),
    component("tracing", "0.1.41", "pkg:cargo/tracing@0.1.41"),
])
write("clean.json", clean)

telemetry = document(list(clean["components"]) + [
    component("opentelemetry", "0.27.0", "pkg:cargo/opentelemetry@0.27.0"),
])
write("telemetry.json", telemetry)

npm = document(list(clean["components"]) + [
    component("left-pad", "1.3.0", "pkg:npm/left-pad@1.3.0"),
])
write("npm.json", npm)

npm_scoped = document(list(clean["components"]) + [
    component("@posthog/node", "4.2.0", "pkg:npm/%40posthog/node@4.2.0"),
])
write("npm-scoped.json", npm_scoped)

pypi = document(list(clean["components"]) + [
    component("requests", "2.32.3", "pkg:pypi/requests@2.32.3"),
])
write("pypi.json", pypi)

runtime = document(list(clean["components"]) + [
    component("python3.12", "3.12.4", "pkg:generic/python3.12@3.12.4"),
])
write("runtime.json", runtime)

no_purl = document([
    {"type": "library", "name": "mystery", "version": "1.0.0"},
])
write("no-purl.json", no_purl)

empty = document([])
write("empty.json", empty)

# Declared name hides a telemetry purl package name.
name_purl_mismatch = document(list(clean["components"]) + [
    component("metrics-helper", "1.0.0", "pkg:cargo/opentelemetry@0.27.0"),
])
write("name-purl-mismatch.json", name_purl_mismatch)

# Same hiding trick without a denylisted purl: the name/purl binding
# itself must reject the component.
renamed = document(list(clean["components"]) + [
    component("renamed-crate", "1.0.0", "pkg:cargo/serde@1.0.210"),
])
write("renamed.json", renamed)

# Banned telemetry SDK nested under components[].components.
nested_telemetry = document(list(clean["components"]) + [
    component("shim", "0.1.0", "pkg:cargo/shim@0.1.0", components=[
        component("opentelemetry", "0.27.0", "pkg:cargo/opentelemetry@0.27.0"),
    ]),
])
write("nested-telemetry.json", nested_telemetry)

# Malformed nested entry (purl-less) must fail closed too.
nested_malformed = document(list(clean["components"]) + [
    component("shim", "0.1.0", "pkg:cargo/shim@0.1.0", components=[
        {"type": "library", "name": "mystery", "version": "1.0.0"},
    ]),
])
write("nested-malformed.json", nested_malformed)

write("spec-9.9.json", document(list(clean["components"]), spec_version="9.9"))
write("spec-1.4.json", document(list(clean["components"]), spec_version="1.4"))
write("spec-1.6.json", document(list(clean["components"]), spec_version="1.6"))

write("invalid.json", None, raw="{ this is not json ")
PY_FIXTURES
}

self_test() {
    # Not `local`: the EXIT trap below must still see this path when the
    # script terminates after self_test returns.
    tmp="$(mktemp -d "${TMPDIR:-/tmp}/sbom-guarantees.XXXXXX")"
    cleanup() { rm -rf "$tmp"; }
    trap cleanup EXIT

    write_fixtures "$tmp"

    local failures=0
    local ran=0

    expect() {
        local expect="$1" name="$2" file="$3" rc
        set +e
        bash "$0" "$tmp/$file" >/dev/null 2>&1
        rc=$?
        set -e
        ran=$((ran + 1))
        if [ "$rc" -eq "$expect" ]; then
            printf 'self-test PASS (%s): %s\n' "$name" "$file"
        else
            printf 'self-test FAIL (%s): %s: expected exit %s, got %s\n' \
                "$name" "$file" "$expect" "$rc" >&2
            failures=$((failures + 1))
        fi
    }

    expect 0 "clean SBOM passes"                clean.json
    expect 1 "telemetry SDK rejected"          telemetry.json
    expect 1 "npm dependency rejected"          npm.json
    expect 1 "scoped npm dependency rejected"   npm-scoped.json
    expect 1 "pypi dependency rejected"         pypi.json
    expect 1 "python runtime rejected"           runtime.json
    expect 1 "purl-less component rejected"      no-purl.json
    expect 1 "empty components rejected"        empty.json
    expect 1 "invalid JSON rejected"            invalid.json
    expect 1 "missing file rejected"             does-not-exist.json
    expect 1 "telemetry purl behind clean name"  name-purl-mismatch.json
    expect 1 "renamed purl rejected"             renamed.json
    expect 1 "nested telemetry rejected"        nested-telemetry.json
    expect 1 "nested malformed rejected"        nested-malformed.json
    expect 1 "unsupported specVersion 9.9"      spec-9.9.json
    expect 1 "unsupported specVersion 1.4"      spec-1.4.json
    expect 0 "specVersion 1.6 accepted"          spec-1.6.json

    if [ "$failures" -ne 0 ]; then
        echo "${PROGRAM}: self-test: ${failures} unexpected result(s)" >&2
        exit 1
    fi
    echo "${PROGRAM}: self-test: all ${ran} cases behaved as expected"
}

main() {
    if [ "$#" -ne 1 ]; then
        usage
    fi
    case "$1" in
        -h|--help)
            usage
            ;;
        --self-test)
            self_test
            ;;
        *)
            check_file "$1"
            ;;
    esac
}

main "$@"
