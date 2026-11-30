"""Replay the two image-confidence audits published with the earlier MLP study.

The verify_calibration function is from audit_measurements.py at rg_optimizers
commit 3c311af2a36cc11c324c3dd11a2c1931435c3178. See README.md for provenance.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def verify_calibration():
    counts = pd.read_csv(ROOT / "inputs/calibration_counts.csv")
    pairs = pd.read_csv(ROOT / "confidence_run_pairs.csv")
    keys = ["cohort", "seed", "setting", "optimizer"]
    counts["accuracy_change_input"] = 100 * counts.correct / counts.n
    counts["gap"] = ((counts.confidence_sum99 - counts.correct99) /
                     counts.n99.replace(0, np.nan)).abs()
    assert len(counts) == 2 * len(pairs) == 584
    for epoch, which in [(60, "before"), (120, "after")]:
        c = counts[counts.epoch == epoch]
        paired = pairs.merge(c, on=keys, validate="one_to_one")
        assert len(paired) == len(pairs)
        np.testing.assert_array_equal(paired.n99, paired[f"n99_{epoch}"])
        np.testing.assert_allclose(paired.gap, paired[f"gap99_{epoch}"], atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(paired.accuracy_change_input, paired[f"acc_{which}"], atol=1e-9)
    table = counts.pivot(index=keys, columns="epoch", values=["gap", "accuracy_change_input"])
    stable = (table.accuracy_change_input[120] - table.accuracy_change_input[60]).abs() <= .25 + 1e-9
    gap = table.gap[stable].dropna()
    eligible = (gap[120] > gap[60] + 1e-10).rename("widened").reset_index()
    eligible["dataset"] = np.where(eligible.cohort.str.startswith("Digits"), "Digits", "Fashion")
    report = eligible.groupby(["dataset", "optimizer"]).widened.agg(["sum", "size"])
    assert list(report.itertuples(index=False, name=None)) == [
        (45, 45), (21, 40), (15, 46), (32, 32), (23, 23), (20, 20)]
    losses = {}
    scale_factors, scale_increases, total_increases = [], [], []
    trace_shares = {"fc1": [], "fc2": []}
    for seed in (33001, 33002):
        with np.load(ROOT / "inputs" / f"fashion_scores_{seed}.npz") as saved:
            labels = saved["labels"]
            def center(logits):
                logits = logits.astype(float)
                return logits - logits.mean(axis=1, keepdims=True)
            def image_loss(logits):
                return np.logaddexp.reduce(logits, axis=1) - logits[np.arange(len(labels)), labels]
            v60, v120 = [center(saved[f"validation_{e}"]) for e in (60, 120)]
            scale = (v60 * v120).sum() / (v60 * v60).sum()
            scale_factors.append(scale)
            test60, test120 = [center(saved[f"test_{e}"]) for e in (60, 120)]
            before, after = image_loss(test60), image_loss(test120)
            losses[seed] = (before, after)
            scale_increases.append((image_loss(scale * test60) - before).mean())
            total_increases.append((after - before).mean())
            for layer in trace_shares:
                pair = []
                for epoch in (60, 120):
                    values = saved[f"{layer}_{epoch}"]
                    pair.append(100 * np.sort(values)[-8:].sum() / values.sum())
                trace_shares[layer].append(pair)
    hard, total = [], []
    for seed, other in [(33001, 33002), (33002, 33001)]:
        before, after = losses[seed]
        delta = after - before
        hardest = np.argsort(-losses[other][0], kind="stable")[:1000]
        hard.append(delta[hardest].sum())
        total.append(delta.sum())
    share = 100 * sum(hard) / sum(total)
    explained = 100 * sum(scale_increases) / sum(total_increases)
    np.testing.assert_array_equal(np.round(scale_factors, 2), [1.41, 1.42])
    assert round(share) == 91 and round(explained) == 58
    focused = {"hardest_tenth_pct": round(share, 2), "validation_logit_scales": np.round(scale_factors, 4).tolist(),
               "log_loss_rise_reproduced_pct": round(explained, 2),
               "top8_trace_shares_pct_at_60_120": {l: np.mean(v,axis=0).round(3).tolist() for l,v in trace_shares.items()}}
    return report.reset_index().rename(columns={"sum": "widened", "size": "eligible"}).to_dict("records"), focused


if __name__ == "__main__":
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, filename = line.split(maxsplit=1)
        assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == expected, filename
    calibration, focused = verify_calibration()
    report = {"confidence_pairs": 292, "high_confidence": calibration,
              "paired_fashion_adamw": focused}
    (ROOT / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Verified 292 matched runs and two per-image Fashion AdamW comparisons.")
