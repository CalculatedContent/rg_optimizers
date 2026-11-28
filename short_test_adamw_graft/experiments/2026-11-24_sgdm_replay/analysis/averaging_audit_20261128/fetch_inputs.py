#!/usr/bin/env python3
"""Fetch immutable public experiment inputs for this read-only audit."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path


def validate(data: bytes, item: dict) -> None:
    digest = hashlib.sha256(data).hexdigest()
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if digest != item["sha256"] or blob != item["git_blob_sha"]:
        raise ValueError(f"Input hash mismatch: {item['local_path']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("downloaded_inputs"))
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    manifest = json.loads((here / "inputs/source_manifest.json").read_text())
    for item in manifest:
        path = args.output / item["local_path"]
        if path.exists():
            validate(path.read_bytes(), item)
            print(f"Verified existing {item['local_path']}")
            continue
        req = urllib.request.Request(item["url"], headers={"User-Agent": "rg-optimizers-audit"})
        with urllib.request.urlopen(req, timeout=90) as response:
            data = response.read()
        validate(data, item)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print(f"Fetched and verified {item['local_path']}")
    (args.output / "data").mkdir(parents=True, exist_ok=True)
    for name in ("cohorts.json", "source_manifest.json"):
        shutil.copyfile(here / "inputs" / name, args.output / "data" / name)
    print("Ready: no training or spectral fitting was performed.")


if __name__ == "__main__":
    main()
