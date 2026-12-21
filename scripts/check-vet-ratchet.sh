#!/usr/bin/env bash
set -euo pipefail

export LC_ALL=C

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
BASELINE = "supply-chain/vet-exemption-baseline.txt"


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
    exemptions = set()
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
            criteria = entry.get("criteria")
            if not isinstance(criteria, str) or not criteria:
                raise CheckError(f"{CONFIG}: exemption for {crate} lacks criteria")
            exemption = (crate, version, criteria)
            if any(character in field for field in exemption for character in "\t\r\n"):
                raise CheckError(f"{CONFIG}: exemption for {crate} contains a line break or tab")
            if exemption in exemptions:
                raise CheckError(
                    f"{CONFIG}: duplicate exemption: {crate} {version} ({criteria})"
                )
            exemptions.add(exemption)
            count += 1
    return count, exemptions


def format_baseline(exemptions):
    return "".join("\t".join(entry) + "\n" for entry in sorted(exemptions))


def load_baseline(path):
    try:
        with path.open("r", encoding="utf-8", newline="") as stream:
            contents = stream.read()
    except UnicodeError as exc:
        raise CheckError(f"{BASELINE}: invalid UTF-8 ({exc})") from exc
    except OSError as exc:
        reason = exc.strerror or "I/O error"
        raise CheckError(f"{BASELINE}: cannot read file ({reason})") from exc

    exemptions = []
    seen = set()
    for line_number, line in enumerate(contents.splitlines(), 1):
        fields = line.split("\t")
        if len(fields) != 3 or not all(fields):
            raise CheckError(
                f"{BASELINE}: line {line_number} must contain crate, version, and criteria"
            )
        exemption = tuple(fields)
        if exemption in seen:
            raise CheckError(
                f"{BASELINE}: line {line_number} duplicates an earlier exemption"
            )
        exemptions.append(exemption)
        seen.add(exemption)

    if contents != format_baseline(exemptions):
        raise CheckError(f"{BASELINE}: entries must be sorted with Unix line endings")
    return seen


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
        baseline = load_baseline(root / BASELINE)
        audited = parse_audits(audits)
        peer_count, missing_peers = parse_imports(config, lock)
    except CheckError as exc:
        print(f"check-vet-ratchet: FAIL: {exc}", file=sys.stderr)
        return 1

    failed = False
    if count > ceiling:
        print(
            f"check-vet-ratchet: FAIL: {count} exemptions exceed ceiling {ceiling}",
            file=sys.stderr,
        )
        failed = True

    added = sorted(exemptions - baseline)
    if added:
        print(
            f"check-vet-ratchet: FAIL: {len(added)} newly added exemption(s) "
            f"not present in {BASELINE}:",
            file=sys.stderr,
        )
        for crate, version, criteria in added:
            print(f"  {crate} {version} ({criteria})", file=sys.stderr)
        failed = True

    audited_versions = {(crate, version) for crate, version, _ in exemptions}
    overlaps = sorted(audited_versions & audited)
    if overlaps:
        names = ", ".join(f"{crate} {version}" for crate, version in overlaps)
        print(
            f"check-vet-ratchet: FAIL: audit/exemption overlaps: {names}",
            file=sys.stderr,
        )
        failed = True

    if missing_peers:
        print(
            "check-vet-ratchet: FAIL: imports.lock missing imported peers: "
            + ", ".join(missing_peers),
            file=sys.stderr,
        )
        failed = True

    if failed:
        return 1

    print(
        f"check-vet-ratchet: PASS: {count} exemptions (ceiling {ceiling}), "
        f"{peer_count} imported peers, {len(overlaps)} overlaps"
    )
    if count < len(baseline):
        print(
            f"check-vet-ratchet: HINT: {len(baseline) - count} exemption(s) retired; "
            f"tighten {BASELINE} with ./scripts/check-vet-ratchet.sh --write-baseline"
        )
    return 0


def write_baseline(root, ceiling):
    try:
        config = load_toml(root / CONFIG, CONFIG)
        count, exemptions = parse_exemptions(config)
    except CheckError as exc:
        print(f"check-vet-ratchet: FAIL: {exc}", file=sys.stderr)
        return 1

    if count > ceiling:
        print(
            f"check-vet-ratchet: FAIL: {count} exemptions exceed ceiling {ceiling}",
            file=sys.stderr,
        )
        return 1

    try:
        (root / BASELINE).write_text(format_baseline(exemptions), encoding="utf-8")
    except OSError as exc:
        reason = exc.strerror or "I/O error"
        print(
            f"check-vet-ratchet: FAIL: {BASELINE}: cannot write file ({reason})",
            file=sys.stderr,
        )
        return 1

    print(f"check-vet-ratchet: wrote {count} exemptions to {BASELINE}")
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
BASE_BASELINE = """\
alpha\t1.0.0\tsafe-to-deploy
beta\t2.0.0\tsafe-to-deploy
"""


def config_with_exemptions(exemptions):
    sections = ['[imports.peer]\nurl = "https://example.invalid/audits.toml"\n']
    sections.extend(
        f'[[exemptions.{crate}]]\nversion = "{version}"\ncriteria = "{criteria}"\n'
        for crate, version, criteria in exemptions
    )
    return "".join(sections)


def make_case(
    parent,
    name,
    config=BASE_CONFIG,
    audits=BASE_AUDITS,
    lock=BASE_LOCK,
    baseline=BASE_BASELINE,
):
    root = parent / name
    (root / "supply-chain").mkdir(parents=True)
    files = (
        (CONFIG, config),
        (AUDITS, audits),
        (LOCK, lock),
        (BASELINE, baseline),
    )
    for relative, contents in files:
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
        retired = make_case(
            temp,
            "retired",
            config=config_with_exemptions([("alpha", "1.0.0", "safe-to-deploy")]),
        )
        overlap = make_case(
            temp,
            "overlap",
            audits='[audits.alpha]\nversion = "1.0.0"\n',
        )
        empty = make_case(temp, "empty", config="")
        invalid = make_case(temp, "invalid", config="[imports\n")
        missing = make_case(temp, "missing", lock="[audits]\n")

        original = [
            (f"crate{index}", "1.0.0", "safe-to-deploy") for index in range(281)
        ]
        substituted = original[:-1] + [("crate281", "1.0.0", "safe-to-deploy")]
        same_count = make_case(
            temp,
            "same-count-substitution",
            config=config_with_exemptions(substituted),
            baseline=format_baseline(original),
        )

        cases = [
            (
                "ceiling pass",
                invoke(passing, 2),
                0,
                "PASS: 2 exemptions (ceiling 2), 1 imported peers, 0 overlaps",
            ),
            (
                "retirement hint",
                invoke(retired, 2),
                0,
                "HINT: 1 exemption(s) retired; tighten supply-chain/vet-exemption-baseline.txt",
            ),
            ("ceiling breach", invoke(passing, 1), 1, "2 exemptions exceed ceiling 1"),
            (
                "same-count substitution at 281",
                invoke(same_count, 281),
                1,
                "crate281 1.0.0 (safe-to-deploy)",
            ),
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
        description="Check the exemption ceiling, exact baseline, and audit consistency.",
    )
    parser.add_argument(
        "--max-exemptions",
        type=nonnegative_int,
        default=281,
        metavar="N",
        help="set the exemption ceiling for this run (default: %(default)s)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--self-test",
        action="store_true",
        help="run fast offline checks in a temporary directory",
    )
    mode.add_argument(
        "--write-baseline",
        action="store_true",
        help="rewrite the sorted exemption baseline from config.toml",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args(sys.argv[2:])
    if args.self_test:
        return self_test()
    if args.write_baseline:
        return write_baseline(Path(sys.argv[1]), args.max_exemptions)
    return check(Path(sys.argv[1]), args.max_exemptions)


if __name__ == "__main__":
    sys.exit(main())
PY
