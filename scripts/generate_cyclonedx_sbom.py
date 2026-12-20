#!/usr/bin/env python3
"""Deterministic CycloneDX SBOM generator for the hermes release binary.

Reads the pinned inputs that define a release build (the per-target
resolved dependency graph emitted by ``cargo metadata --format-version 1
--locked --filter-platform <TARGET>``, ``Cargo.lock``, the workspace
manifest, and ``rust-toolchain.toml``) and emits a CycloneDX 1.5 JSON
document describing the ``hermes`` application component and every
crate in its resolved runtime dependency graph — normal and build
dependencies only; dev-dependencies are excluded.

The graph walk starts at the package that builds the ``hermes`` binary
and follows ``resolve.nodes`` edges whose ``dep_kinds`` contain a normal
(``null``) or ``build`` kind, so target-specific dependencies outside the
requested platform and dev-only dependencies never reach the SBOM. The
root binary package becomes ``metadata.component``; it is not a
component itself.

The output is byte-deterministic for identical inputs: no wall-clock
timestamps, no environment capture, stable key order, and a UUIDv5 serial
number derived from the lockfile digest. Rebuilding the same repository
state produces the same SBOM.

Requires Python 3.11+ (stdlib only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tomllib
import uuid
from pathlib import Path

GENERATOR_NAME = "generate_cyclonedx_sbom.py"
GENERATOR_VERSION = "2"
SPEC_VERSION = "1.5"
SCHEMA_URL = "http://cyclonedx.org/schema/bom-1.5.schema.json"
BINARY_NAME = "hermes"
ROOT_PACKAGE_FALLBACK_NAME = "hermes-cli"
CHANNEL_RE = re.compile(r'^\s*channel\s*=\s*"([^"]+)"')
TARGET_RE = re.compile(r"^[A-Za-z0-9_-]+-[A-Za-z0-9_-]+-[A-Za-z0-9_-]+$")


def fail(message: str) -> "NoReturn":  # type: ignore[valid-type]
    print(f"generate_cyclonedx_sbom: {message}", file=sys.stderr)
    raise SystemExit(1)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_channel(toolchain_file: Path) -> str:
    for line in toolchain_file.read_text(encoding="utf-8").splitlines():
        match = CHANNEL_RE.match(line)
        if match is not None:
            return match.group(1)
    fail(f"{toolchain_file} has no channel pin")


def load_packages(lockfile: Path) -> list[dict]:
    with lockfile.open("rb") as handle:
        data = tomllib.load(handle)
    raw = data.get("package")
    if not isinstance(raw, list) or not raw:
        fail(f"{lockfile} contains no packages")
    packages = []
    for entry in raw:
        name = entry.get("name")
        version = entry.get("version")
        if not isinstance(name, str) or not isinstance(version, str):
            fail(f"{lockfile} has a package without name or version")
        packages.append(
            {
                "name": name,
                "version": version,
                "checksum": entry.get("checksum"),
            }
        )
    packages.sort(key=lambda pkg: (pkg["name"], pkg["version"]))
    return packages


def load_metadata(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as handle:
            document = json.load(handle)
    except (OSError, ValueError) as error:
        fail(f"cannot parse {path} as JSON: {error}")
    if not isinstance(document, dict):
        fail(f"{path} is not a JSON object")
    return document


def metadata_packages(document: dict, source: Path) -> dict[str, dict]:
    packages = document.get("packages")
    if not isinstance(packages, list) or not packages:
        fail(f"{source} has no packages array (pass cargo metadata output, not --no-deps)")
    by_id: dict[str, dict] = {}
    for package in packages:
        if not isinstance(package, dict):
            fail(f"{source} has a non-object package entry")
        package_id = package.get("id")
        name = package.get("name")
        version = package.get("version")
        if not isinstance(package_id, str) or not package_id:
            fail(f"{source} has a package without an id")
        if not isinstance(name, str) or not isinstance(version, str):
            fail(f"{source} has a package without name or version ({package_id})")
        if package_id in by_id:
            fail(f"{source} has duplicate package id {package_id!r}")
        by_id[package_id] = package
    return by_id


def provides_hermes_binary(package: dict) -> bool:
    for target in package.get("targets") or []:
        if not isinstance(target, dict):
            continue
        if target.get("name") == BINARY_NAME and "bin" in (target.get("kind") or []):
            return True
    return False


def find_root_binary_package(packages: list[dict], source: Path) -> dict:
    by_binary = [package for package in packages if provides_hermes_binary(package)]
    if len(by_binary) == 1:
        return by_binary[0]
    if len(by_binary) > 1:
        fail(f"multiple packages build the {BINARY_NAME} binary in {source}; cannot resolve the SBOM root")
    by_name = [package for package in packages if package.get("name") == ROOT_PACKAGE_FALLBACK_NAME]
    if len(by_name) == 1:
        return by_name[0]
    fail(
        f"cannot resolve the root binary package in {source}: no package "
        f"provides the {BINARY_NAME} binary and none is named {ROOT_PACKAGE_FALLBACK_NAME}"
    )


def resolved_runtime_ids(document: dict, root_id: str, source: Path) -> set[str]:
    resolve = document.get("resolve")
    if not isinstance(resolve, dict):
        fail(f"{source} has no resolve graph (pass cargo metadata output, not --no-deps)")
    nodes = resolve.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        fail(f"{source} has an empty resolve.nodes array")
    nodes_by_id: dict[str, dict] = {}
    for node in nodes:
        if not isinstance(node, dict):
            fail(f"{source} has a non-object resolve.nodes entry")
        node_id = node.get("id")
        if not isinstance(node_id, str) or not node_id:
            fail(f"{source} has a resolve.nodes entry without an id")
        nodes_by_id[node_id] = node
    if root_id not in nodes_by_id:
        fail(f"root binary package {root_id!r} has no node in {source} resolve.nodes")

    # Follow only normal (kind null) and build dependencies;
    # dev-only dependencies never enter the SBOM. Any dependency
    # whose kind cannot be classified fails closed.
    included: set[str] = set()
    pending = [root_id]
    while pending:
        node = nodes_by_id[pending.pop()]
        deps = node.get("deps")
        if not isinstance(deps, list):
            fail(f"{source} resolve node {node.get('id')!r} has no deps list")
        for dep in deps:
            if not isinstance(dep, dict):
                fail(f"{source} has a non-object dependency entry")
            dep_id = dep.get("pkg")
            if not isinstance(dep_id, str) or not dep_id:
                fail(f"{source} has a dependency without a pkg id")
            dep_kinds = dep.get("dep_kinds")
            if not isinstance(dep_kinds, list) or not dep_kinds:
                fail(f"dependency {dep_id!r} has no dep_kinds in {source}; cannot classify (fail closed)")
            follow = False
            for entry in dep_kinds:
                if not isinstance(entry, dict):
                    fail(f"{source} has a non-object dep_kinds entry")
                kind = entry.get("kind")
                if kind is None or kind == "build":
                    follow = True
                elif kind == "dev":
                    continue
                else:
                    fail(f"dependency {dep_id!r} has unsupported dep kind {kind!r} in {source}")
            if not follow:
                continue
            if dep_id not in nodes_by_id:
                fail(f"dependency {dep_id!r} has no node in {source} resolve.nodes")
            if dep_id not in included:
                included.add(dep_id)
                pending.append(dep_id)
    included.discard(root_id)
    return included


def build_component(package: dict) -> dict:
    name = package["name"]
    version = package["version"]
    purl = f"pkg:cargo/{name}@{version}"
    component: dict = {
        "bom-ref": purl,
        "type": "library",
        "name": name,
        "version": version,
        "purl": purl,
    }
    checksum = package["checksum"]
    if isinstance(checksum, str) and checksum:
        component["hashes"] = [{"alg": "SHA-256", "content": checksum}]
    return component


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a deterministic CycloneDX SBOM for the hermes release binary."
    )
    parser.add_argument("--target", required=True, help="Rust target triple (e.g. x86_64-unknown-linux-gnu)")
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="cargo metadata output for the target (cargo metadata --format-version 1 --locked --filter-platform <TARGET>)",
    )
    parser.add_argument("--lockfile", type=Path, default=Path("Cargo.lock"))
    parser.add_argument("--manifest", type=Path, default=Path("Cargo.toml"))
    parser.add_argument("--toolchain-file", type=Path, default=Path("rust-toolchain.toml"))
    parser.add_argument("--output", default="-")
    args = parser.parse_args()

    if not TARGET_RE.match(args.target):
        fail(f"invalid target triple: {args.target!r}")
    for path in (args.metadata, args.lockfile, args.manifest, args.toolchain_file):
        if not path.is_file():
            fail(f"missing pinned input: {path}")

    with args.manifest.open("rb") as handle:
        manifest = tomllib.load(handle)
    workspace_package = manifest.get("workspace", {}).get("package", {})
    version = workspace_package.get("version")
    if not isinstance(version, str) or not version:
        fail(f"{args.manifest} has no workspace.package.version")

    channel = read_channel(args.toolchain_file)
    lock_sha256 = sha256_file(args.lockfile)

    document = load_metadata(args.metadata)
    packages_by_id = metadata_packages(document, args.metadata)
    root_package = find_root_binary_package(list(packages_by_id.values()), args.metadata)
    root_id = root_package["id"]
    included_ids = resolved_runtime_ids(document, root_id, args.metadata)

    lock_packages = load_packages(args.lockfile)
    lock_by_key: dict[tuple[str, str], dict] = {}
    for package in lock_packages:
        key = (package["name"], package["version"])
        if key in lock_by_key:
            fail(f"{args.lockfile} has duplicate entries for {package['name']}@{package['version']}")
        lock_by_key[key] = package

    # The root binary package becomes metadata.component instead of a
    # regular component; every other resolved package is a component.
    components: list[dict] = []
    seen_refs: dict[str, int] = {}
    for package_id in sorted(
        included_ids,
        key=lambda pid: (packages_by_id[pid]["name"], packages_by_id[pid]["version"], pid),
    ):
        package = packages_by_id[package_id]
        name = package["name"]
        pkg_version = package["version"]
        lock_entry = lock_by_key.get((name, pkg_version))
        if lock_entry is None:
            fail(f"resolved package {name}@{pkg_version} is missing from {args.lockfile}")
        component = build_component(
            {"name": name, "version": pkg_version, "checksum": lock_entry["checksum"]}
        )
        ref = component["bom-ref"]
        occurrences = seen_refs.get(ref, 0) + 1
        seen_refs[ref] = occurrences
        if occurrences > 1:
            component["bom-ref"] = f"{ref}#{occurrences}"
        components.append(component)
    if not components:
        fail("no dependency components found after excluding the root binary package")

    application_purl = f"pkg:cargo/{BINARY_NAME}@{version}"
    doc = {
        "$schema": SCHEMA_URL,
        "bomFormat": "CycloneDX",
        "specVersion": SPEC_VERSION,
        "serialNumber": f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, f'{BINARY_NAME}|{version}|{args.target}|{lock_sha256}')}",
        "version": 1,
        "metadata": {
            "tools": {
                "components": [
                    {
                        "type": "application",
                        "name": GENERATOR_NAME,
                        "version": GENERATOR_VERSION,
                    }
                ]
            },
            "component": {
                "bom-ref": application_purl,
                "type": "application",
                "name": BINARY_NAME,
                "version": version,
                "purl": application_purl,
                "properties": [
                    {"name": "hermes:target", "value": args.target},
                    {"name": "hermes:rust-toolchain", "value": channel},
                    {"name": "hermes:cargo-lock-sha256", "value": lock_sha256},
                ],
            },
        },
        "components": components,
    }

    rendered = json.dumps(doc, indent=2, ensure_ascii=True) + "\n"
    if args.output == "-":
        sys.stdout.write(rendered)
    else:
        Path(args.output).write_text(rendered, encoding="utf-8")
        print(
            f"wrote {args.output}: {len(components)} components, "
            f"hermes {version}, target {args.target}, toolchain {channel}"
        )


if __name__ == "__main__":
    main()
