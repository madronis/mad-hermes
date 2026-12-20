#!/usr/bin/env python3
"""Deterministic release archive packager for the hermes binary.

Builds the per-target release archive (``tar.gz`` on Unix targets, ``zip``
on Windows targets), stages the CycloneDX SBOM under its target-suffixed
name, and writes the ``SHA256SUMS-<target>`` checksum file. Archive members
carry fixed metadata (mtimes, ownership, permissions) so identical inputs
produce byte-identical archives.

Requires Python 3.8+ (stdlib only).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

# Fixed member metadata for reproducibility. ZIP has no pre-1980 dates.
FIXED_MTIME = 0
ZIP_DATE_TIME = (1980, 1, 1, 0, 0, 0)
BINARY_MODE = 0o755
DOC_MODE = 0o644


def fail(message: str) -> None:
    print(f"package_archive: {message}", file=sys.stderr)
    raise SystemExit(1)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_tar_member(tar: tarfile.TarFile, path: Path, name: str, mode: int) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = path.stat().st_size
    info.mode = mode
    info.mtime = FIXED_MTIME
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    with path.open("rb") as handle:
        tar.addfile(info, handle)


def write_tar_gz(archive: Path, members: list[tuple[Path, str, int]]) -> None:
    with gzip.GzipFile(filename="", mode="wb", fileobj=archive.open("wb"), mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.GNU_FORMAT) as tar:
            for path, name, mode in members:
                add_tar_member(tar, path, name, mode)


def write_zip(archive: Path, members: list[tuple[Path, str, int]]) -> None:
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
        for path, name, mode in members:
            info = zipfile.ZipInfo(filename=name, date_time=ZIP_DATE_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (mode & 0xFFFF) << 16
            info.create_system = 3
            with path.open("rb") as handle:
                bundle.writestr(info, handle.read())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Package the hermes release archive, staged SBOM, and checksums for one target."
    )
    parser.add_argument("--binary", type=Path, required=True, help="release binary built for the target")
    parser.add_argument("--sbom", type=Path, required=True, help="generated sbom.cdx.json")
    parser.add_argument("--target", required=True, help="Rust target triple")
    parser.add_argument("--version", required=True, help="workspace release version")
    parser.add_argument("--dist", type=Path, default=Path("dist"), help="output directory")
    parser.add_argument("--license", type=Path, default=Path("LICENSE"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    args = parser.parse_args()

    for label, path in (("binary", args.binary), ("sbom", args.sbom), ("license", args.license), ("readme", args.readme)):
        if not path.is_file():
            fail(f"missing {label}: {path}")

    windows = args.target.endswith("-msvc") or "-windows-" in args.target
    extension = "zip" if windows else "tar.gz"
    binary_name = "hermes.exe" if windows else "hermes"
    dist = args.dist
    dist.mkdir(parents=True, exist_ok=True)

    archive = dist / f"hermes-{args.version}-{args.target}.{extension}"
    members = [
        (args.binary, binary_name, BINARY_MODE),
        (args.license, "LICENSE", DOC_MODE),
        (args.readme, "README.md", DOC_MODE),
    ]
    if windows:
        write_zip(archive, members)
    else:
        write_tar_gz(archive, members)

    staged_sbom = dist / f"sbom-{args.target}.cdx.json"
    shutil.copyfile(args.sbom, staged_sbom)

    checksum_lines = [
        f"{sha256_file(archive)}  {archive.name}",
        f"{sha256_file(staged_sbom)}  {staged_sbom.name}",
    ]
    checksums = dist / f"SHA256SUMS-{args.target}"
    checksums.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    print(f"packaged {archive.name} ({archive.stat().st_size} bytes)")
    print(f"staged {staged_sbom.name}")
    print(f"wrote {checksums.name}")


if __name__ == "__main__":
    main()
