#!/usr/bin/env python3
"""Convert audited saved-checkpoint training evaluations to plotting input."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
source = ROOT / "evaluation/training_accuracy_seed_values.json"
records = json.loads(source.read_text())
rows = []
for record in records:
    if record["step"] != 2000:
        continue
    rows.append(dict(seed=record["seed"], step=2000,
                     train_accuracy_percent=100*record["train"]["next_character_accuracy"],
                     provenance=record["training_metric_source"] + "; checkpoint SHA256 "
                     + record["checkpoint_file_sha256"]))
assert sorted(r["seed"] for r in rows) == list(range(1340, 1345))
assert all(0 <= r["train_accuracy_percent"] <= 100 for r in rows)
(ROOT/"training_evaluations_for_plot.json").write_text(json.dumps(rows, indent=2)+"\n")
print(f"Prepared {len(rows)} audited 2,000-update training measurements.")
