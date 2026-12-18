"""Validate the local files and the optional original GitHub Actions archives."""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


def check_file(root, relative, digest, size=None):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path outside {root}: {path}")
    if size is not None and path.stat().st_size != int(size):
        raise ValueError(f"Size mismatch: {path}")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")


def check_manifest(root, raw):
    name = "raw_artifacts.csv" if raw else "aggregate_artifacts.csv"
    with (root / name).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len({r["artifact_id"] for r in rows}) != len(rows) or len(rows) != (256 if raw else 22):
        raise ValueError(f"Invalid manifest: {name}")
    for r in rows:
        file = (Path(r["folder"]) / (r["artifact"] + ".zip") if raw
                else Path(r["folder"] + ".zip"))
        check_file(root, file, r["sha256"], r["bytes"])
    print(f"Verified {len(rows)} original archives against {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--raw", action="store_true", help="Verify all raw ZIPs")
    parser.add_argument("--originals", action="store_true", help="Check the 22 original aggregate ZIPs if available")
    args = parser.parse_args()
    root = args.root.resolve()
    sums = root / "SHA256SUMS"
    if sums.exists():
        lines = sums.read_text(encoding="utf-8").splitlines()
        for line in lines:
            digest, filename = line.split("  ", 1)
            check_file(root, filename, digest)
        print(f"Verified {len(lines)} benchmark files against SHA256SUMS")
    elif not (args.raw or args.originals):
        raise FileNotFoundError(sums)
    if args.raw:
        check_manifest(root, raw=True)
    if args.originals:
        check_manifest(root, raw=False)


if __name__ == "__main__":
    main()
