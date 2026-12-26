"""Prepare reviewable, bounded text exports without modifying the raw frames."""
import json
import sys
from pathlib import Path

import pandas as pd

root, dest = map(Path, sys.argv[1:])
dest.mkdir(parents=True, exist_ok=False)
for name in ("summary.csv", "SHA256SUMS"):
    (dest / name).write_bytes((root / name).read_bytes())
for path in [*root.glob("*.json"), *root.glob("*.csv")]:
    (dest / path.name).write_bytes(path.read_bytes())
plot = root / "luciole_alpha_ppl.svg"
if plot.is_file() and plot.stat().st_size < 1024 * 1024:
    (dest/plot.name).write_bytes(plot.read_bytes())
limit = 10 * 1024 * 1024
records = [json.loads(p.read_text()) for p in sorted(root.glob("*/record.json"))]
index = dest / "records.jsonl"
index.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
if index.stat().st_size > limit:
    index.unlink()
if (root / "metrics.parquet").exists():
    flat = dest / "metrics.csv"
    pd.read_parquet(root / "metrics.parquet").to_csv(flat, index=False)
    if flat.stat().st_size > limit:
        flat.unlink()
        print("Full table exceeds text budget. Preserve the Actions archive before expiry.")
