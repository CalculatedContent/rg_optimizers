"""Export recorded α for each matrix and run, with one row per observed training step."""
import argparse
import csv
import gzip
from pathlib import Path


def export(source, output, seed):
    columns = ["transformer.wte.weight", "transformer.wpe.weight"]
    for block in range(4):
        for suffix in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
            columns.append(f"transformer.h.{block}.{suffix}.weight")
    rows = {}
    with gzip.open(source, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["seed"]) != seed or row["arm"] not in ("sgdm", "modified"):
                continue
            key = row["arm"], int(row["step"])
            record = rows.setdefault(key, {})
            if row["layer"] in record:
                raise ValueError(f"Duplicate matrix at {key}")
            record[row["layer"]] = row["alpha"]
    steps = list(range(0, 100001, 500))
    if set(rows) != {(arm, step) for arm in ("sgdm", "modified") for step in steps}:
        raise ValueError("Missing optimizer or checkpoint")
    if any(set(values) != set(columns) for values in rows.values()):
        raise ValueError("Expected the same 18 matrices for every checkpoint")
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["optimizer", "seed", "step", *columns])
        for arm in ("sgdm", "modified"):
            for step in steps:
                writer.writerow([arm, seed, step, *(rows[arm, step][name] for name in columns)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1344)
    args = parser.parse_args()
    export(args.source, args.output, args.seed)
