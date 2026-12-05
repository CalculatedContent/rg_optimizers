"""Collect the three batch sizes at matched exposure and at best validation."""
import csv
from pathlib import Path
import sys


def compare(work):
    summary = []
    schedule = None
    for batch in (64, 128, 256):
        for arm in ("adamw", "sgdm"):
            run = work / "runs" / f"{arm}-b{batch}"
            with (run / "trajectory.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            tokens = [int(row["tokens_seen"]) for row in rows]
            if len(tokens) != 13 or (schedule is not None and tokens != schedule):
                raise ValueError(f"Incomplete or mismatched checkpoint schedule in {run}")
            schedule = tokens
            best = min(rows, key=lambda row: float(row["validation_ppl"]))
            for point, row in (("best_validation", best), ("final", rows[-1])):
                summary.append(dict(optimizer=arm, batch=batch, selection=point, **row))
    tmp = work / "comparison.csv.tmp"
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    tmp.replace(work / "comparison.csv")


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
