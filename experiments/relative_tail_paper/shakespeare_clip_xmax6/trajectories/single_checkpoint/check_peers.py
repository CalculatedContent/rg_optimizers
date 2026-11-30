"""Check one-checkpoint decisions against the untouched fits in four other seeds."""
import argparse
from pathlib import Path

import pandas as pd


def compare(frame):
    key = ["arm", "step", "layer"]
    if frame.duplicated(key + ["seed"]).any() or not frame.groupby(key).size().eq(5).all():
        raise ValueError("Expected five distinct seeds for each matrix and training step")
    pairs = frame.merge(frame[key + ["seed", "raw_alpha", "raw_k"]], on=key, suffixes=("", "_peer"))
    pairs = pairs[pairs.seed != pairs.seed_peer].copy()
    pairs["agrees"] = ((pairs.raw_k_peer >= 3 * pairs.raw_k)
                       & ((pairs.raw_alpha_peer - pairs.clipped_alpha).abs() <= 0.25))
    peers = pairs.groupby(key + ["seed"], as_index=False).agrees.sum()
    return frame.merge(peers, on=key + ["seed"], validate="one_to_one")


def summarize(frame):
    windows = {
        "minimum_perplexity": frame.group_min,
        "later_shared_checkpoints": frame.step.isin([40000, 60000, 80000, 100000]),
    }
    rows = []
    for name, mask in windows.items():
        subset = frame[mask]
        for arm, group in list(subset.groupby("arm")) + [("all", subset)]:
            grow = (group.actual_removed.gt(0) & (group.clipped_k >= 3 * group.raw_k))
            supported = group.agrees.gt(0)
            for tolerance in (0.005, 0.01, 0.02):
                flagged = grow & (group.delta_D <= tolerance)
                rows.append(dict(window=name, arm=arm, tolerance=tolerance, fits=len(group),
                                 broad_candidates=int(grow.sum()), flagged=int(flagged.sum()),
                                 flagged_supported=int((flagged & supported).sum()),
                                 unflagged_broad_supported=int((grow & ~flagged & supported).sum())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    summarize(compare(pd.read_csv(args.audit_csv))).to_csv(args.output_csv, index=False)
