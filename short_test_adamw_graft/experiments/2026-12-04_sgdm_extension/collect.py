"""Merge verified seed results without replacing a later checkpoint with an earlier one."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import trajectory

SEEDS = list(range(1340, 1345))


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collect(artifacts, dest, target):
    steps = {}
    common = list(range(100000, target + 1, 500))
    for seed in SEEDS:
        output = dest / f"seed_{seed}"
        previous = read(output / "status.json") if (output / "status.json").is_file() else None
        for source in artifacts.glob(f"sgdm-post-*-seed-{seed}"):
            if not (source / "status.json").is_file():
                continue
            status = read(source / "status.json")
            if status["identity"]["seed"] != seed or status["target"] != target:
                raise ValueError("Artifact seed or target mismatch")
            if status["step"] not in common or digest(source / "last.pt") != status["checkpoint_sha256"]:
                raise ValueError("Incomplete checkpoint archive")
            if (previous and previous["step"] > status["step"]):
                continue
            if status["completed"] and not (source / "metrics.csv").exists():
                continue
            output.mkdir(parents=True, exist_ok=True)
            for path in source.iterdir():
                if path.is_file() and not path.name.endswith(".tmp"):
                    shutil.copyfile(path, output / path.name)
        if not (output / "status.json").is_file():
            continue
        status = read(output / "status.json")
        steps[seed] = status["step"]
        if status["completed"]:
            with (output / "metrics.csv").open() as stream:
                visits = [(int(r["seed"]), int(r["step"])) for r in csv.DictReader(stream)]
                if visits != [(seed, step) for step in common]:
                    raise ValueError("Incomplete seed metrics")
            with (output / "per_matrix.csv").open() as stream:
                fits = list(csv.DictReader(stream))
            for i, step in enumerate(common):
                block = fits[18 * i:18 * i + 18]
                if ({(int(r["seed"]), int(r["step"])) for r in block} != {(seed, step)}
                        or len({r["matrix"] for r in block}) != 18):
                    raise ValueError("Incomplete matrix-fit coverage")
            if len(fits) != 18 * len(common):
                raise ValueError("Unexpected matrix rows")
        elif status["step"] == target:
            raise ValueError("Endpoint step marked incomplete")
    summary = dict(target=target, seed_steps=steps, complete=all(steps.get(s) == target for s in SEEDS))
    if summary["complete"]:
        trajectory.build(dest, target)
    (dest / "coverage.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--target", type=int, required=True)
    args = parser.parse_args()
    collect(args.artifacts, args.dest, args.target)
