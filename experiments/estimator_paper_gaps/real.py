"""Extract paired Shakespeare K/Q spectra from Actions run 49372940140."""
import argparse
import json
import re
from pathlib import Path

import numpy as np


SEEDS = range(1340, 1345)
OPTIMIZERS = ("sgdm", "adamw")
SUFFIX = ".attn.c_attn.weight."
EXPECTED = {(i, role) for i in range(4) for role in "QK"}


def _spectra(folder, seed, optimizer):
    files = list(folder.rglob("vectors.jsonl"))
    if len(files) != 1:
        raise ValueError(f"{folder} must contain exactly one vectors.jsonl")
    modes, hashes = {}, set()
    with files[0].open(encoding="utf8") as source:
        for row in map(json.loads, source):
            layer = row["layer"]
            if row["side"] != "u" or not layer.endswith((SUFFIX + "Q", SUFFIX + "K")):
                continue
            if (row["seed"], row["optimizer"], row["step"]) != (seed, optimizer, 20000):
                raise ValueError(f"Inconsistent checkpoint metadata in {folder}")
            hashes.add(row["checkpoint_sha256"])
            values = modes.setdefault(layer, {})
            i = row["mode"]
            if i in values:
                raise ValueError(f"Repeated mode {i} for {folder}/{layer}")
            values[i] = float(row["eigenvalue"])

    if len(hashes) != 1 or not re.fullmatch(r"[0-9a-fA-F]{64}", next(iter(hashes))):
        raise ValueError(f"Invalid or inconsistent checkpoint hashes in {folder}")
    blocks = {(int(name.split(SUFFIX)[0].split(".")[-1]), name[-1]) for name in modes}
    if len(modes) != 8 or blocks != EXPECTED:
        raise ValueError(f"Missing or extra K/Q projections in {folder}")
    result = {}
    for layer, values in modes.items():
        if set(values) != set(range(128)):
            raise ValueError(f"Incomplete spectrum for {folder}/{layer}")
        x = np.array(list(values.values()), dtype=np.float64)
        if not np.all(np.isfinite(x) & (x > 0)):
            raise ValueError(f"Invalid eigenvalues for {folder}/{layer}")
        result[layer] = np.sort(x)[::-1]
    return result, hashes.pop()


def load(root):
    """Match by training seed and full layer name, independent of file order."""
    rows = []
    for seed in SEEDS:
        by_opt, provenance = {}, {}
        for opt in OPTIMIZERS:
            folder = Path(root) / f"ecs-local-shakespeare-{opt}-{seed}"
            by_opt[opt], provenance[opt + "_sha"] = _spectra(folder, seed, opt)
        if by_opt["sgdm"].keys() != by_opt["adamw"].keys():
            raise ValueError(f"Unmatched projection names at seed {seed}")
        for name in sorted(by_opt["sgdm"]):
            rows.append(dict(seed=seed, layer=name, **provenance,
                             **{opt: by_opt[opt][name] for opt in OPTIMIZERS}))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    pairs = load(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **{k: np.asarray([row[k] for row in pairs]) for k in pairs[0]})
    print(f"Saved {len(pairs)} matched K/Q spectra per optimizer from {len(SEEDS)} seeds")
