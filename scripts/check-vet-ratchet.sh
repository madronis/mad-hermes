#!/usr/bin/env bash
set -euo pipefail

repo_root="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 - "$repo_root" "$@" <<'PY'
import argparse
import contextlib
import io
import sys
import tempfile
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    print(
        "check-vet-ratchet: FAIL: python3 with tomllib (3.11+) is required",
        file=sys.stderr,
    )
    sys.exit(1)

CONFIG = "supply-chain/config.toml"
AUDITS = "supply-chain/audits.toml"
LOCK = "supply-chain/imports.lock"


class CheckError(Exception):
    pass


def nonnegative_int(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def load_toml(path, label):
    try:
        with path.open("rb") as stream:
            document = tomllib.load(stream)
    except tomllib.TOMLDecodeError as exc:
        raise CheckError(f"{label}: invalid TOML ({exc})") from exc
    except OSError as exc:
        reason = exc.strerror or "I/O error"
        raise CheckError(f"{label}: cannot read file ({reason})") from exc
    if not document:
        raise CheckError(f"{label}: empty TOML document")
    return document


def required_table(document, key, label):
    value = document.get(key)
    if not isinstance(value, dict):
        raise CheckError(f"{label}: missing or invalid [{key}] table")
    return value


def parse_exemptions(document):
    entries_by_crate = required_table(document, "exemptions", CONFIG)
    versions = set()
    count = 0
    for crate, entries in entries_by_crate.items():
        if not isinstance(entries, list) or not entries:
            raise CheckError(f"{CONFIG}: invalid exemptions for {crate}")
        for entry in entries:
            if not isinstance(entry, dict):
                raise CheckError(f"{CONFIG}: invalid exemption entry for {crate}")
            version = entry.get("version")
            if not isinstance(version, str) or not version:
                raise CheckError(f"{CONFIG}: exemption for {crate} lacks a version")
            versions.add((crate, version))
            count += 1
    return count, versions


def parse_audits(document):
    entries_by_crate = required_table(document, "audits", AUDITS)
    versions = set()
    for crate, entries in entries_by_crate.items():
        if isinstance(entries, dict):
            entries = [entries]
        if not isinstance(entries, list) or not entries:
            raise CheckError(f"{AUDITS}: invalid audits for {crate}")
        for entry in entries:
            if not isinstance(entry, dict):
                raise CheckError(f"{AUDITS}: invalid audit entry for {crate}")
            if "version" not in entry:
                continue
            version = entry["version"]
            if not isinstance(version, str) or not version:
                raise CheckError(f"{AUDITS}: audit for {crate} has an invalid version")
            versions.add((crate, version))
    return versions


def parse_imports(config, lock):
    imports = required_table(config, "imports", CONFIG)
    for peer, settings in imports.items():
        if not isinstance(settings, dict):
            raise CheckError(f"{CONFIG}: invalid import for {peer}")
    locked_audits = required_table(lock, "audits", LOCK)
    missing = sorted(peer for peer in imports if peer not in locked_audits)
    return len(imports), missing


def check(root, ceiling):
    try:
        config = load_toml(root / CONFIG, CONFIG)
        audits = load_toml(root / AUDITS, AUDITS)
        lock = load_toml(root / LOCK, LOCK)
        count, exemptions = parse_exemptions(config)
        audited = parse_audits(audits)
        peer_count, missing_peers = parse_imports(config, lock)
    except CheckError as exc:
        print(f"check-vet-ratchet: FAIL: {exc}", file=sys.stderr)
        return 1

    if count > ceiling:
        print(
            f"check-vet-ratchet: FAIL: {count} exemptions exceed ceiling {ceiling}",
            file=sys.stderr,
        )
        return 1

    overlaps = sorted(exemptions & audited)
    if overlaps:
        names = ", ".join(f"{crate} {version}" for crate, version in overlaps)
        print(
            f"check-vet-ratchet: FAIL: audit/exemption overlaps: {names}",
            file=sys.stderr,
        )
        return 1

    if missing_peers:
        print(
            "check-vet-ratchet: FAIL: imports.lock missing imported peers: "
            + ", ".join(missing_peers),
            file=sys.stderr,
        )
        return 1

    print(
        f"check-vet-ratchet: PASS: {count} exemptions (ceiling {ceiling}), "
        f"{peer_count} imported peers, {len(overlaps)} overlaps"
    )
    return 0


BASE_CONFIG = """\
# Commented tables must not affect the checks.
[imports.peer]
url = "https://example.invalid/audits.toml"
# [imports.ignored]
# [[exemptions.ignored]]
[[exemptions.alpha]]
version = "1.0.0"
criteria = "safe-to-deploy"
[[exemptions.beta]]
version = "2.0.0"
criteria = "safe-to-deploy"
"""
BASE_AUDITS = "[audits]\n"
BASE_LOCK = """\
[audits.peer.audits.audited]
version = "3.0.0"
criteria = "safe-to-deploy"
"""


def make_case(parent, name, config=BASE_CONFIG, audits=BASE_AUDITS, lock=BASE_LOCK):
    root = parent / name
    (root / "supply-chain").mkdir(parents=True)
    for relative, contents in ((CONFIG, config), (AUDITS, audits), (LOCK, lock)):
        (root / relative).write_text(contents, encoding="utf-8")
    return root


def invoke(root, ceiling):
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        status = check(root, ceiling)
    return status, stdout.getvalue(), stderr.getvalue()


def self_test():
    with tempfile.TemporaryDirectory(prefix="check-vet-ratchet-") as temp_dir:
        temp = Path(temp_dir)
        passing = make_case(temp, "passing")
        overlap = make_case(
            temp,
            "overlap",
            audits='[audits.alpha]\nversion = "1.0.0"\n',
        )
        empty = make_case(temp, "empty", config="")
        invalid = make_case(temp, "invalid", config="[imports\n")
        missing = make_case(temp, "missing", lock="[audits]\n")
        cases = [
            (
                "ceiling pass",
                invoke(passing, 2),
                0,
                "PASS: 2 exemptions (ceiling 2), 1 imported peers, 0 overlaps",
            ),
            ("ceiling breach", invoke(passing, 1), 1, "2 exemptions exceed ceiling 1"),
            ("audit/exemption overlap", invoke(overlap, 2), 1, "alpha 1.0.0"),
            ("empty TOML", invoke(empty, 2), 1, "empty TOML document"),
            ("invalid TOML", invoke(invalid, 2), 1, "invalid TOML"),
            ("missing locked peer", invoke(missing, 2), 1, "missing imported peers: peer"),
        ]

    for name, (status, stdout, stderr), expected_status, expected_text in cases:
        output = stdout + stderr
        if status != expected_status or expected_text not in output:
            print(
                f"check-vet-ratchet: SELF-TEST FAIL: {name} returned {status}",
                file=sys.stderr,
            )
            if output.strip():
                print(output.strip(), file=sys.stderr)
            return 1

    print(f"check-vet-ratchet: self-test PASS: {len(cases)} tests")
    return 0


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="check-vet-ratchet.sh",
        description="Check the supply-chain exemption ceiling and audit consistency.",
    )
    parser.add_argument(
        "--max-exemptions",
        type=nonnegative_int,
        default=281,
        metavar="N",
        help="set the exemption ceiling for this run (default: %(default)s)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run fast offline checks in a temporary directory",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args(sys.argv[2:])
    if args.self_test:
        return self_test()
    return check(Path(sys.argv[1]), args.max_exemptions)


if __name__ == "__main__":
    sys.exit(main())
PY
