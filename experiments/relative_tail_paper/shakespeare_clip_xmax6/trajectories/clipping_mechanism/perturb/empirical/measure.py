"""Summarize 500-update changes from the two recorded maximum eigenvalues."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
CONDITIONS = {("sgdm", 20000), ("sgdm", 33000), ("native", 20000), ("modified", 20000)}


def summarize(path):
    pairs = pd.read_csv(path, float_precision="round_trip")
    keys = ["arm", "step1", "seed", "matrix"]
    eigenvalues = pairs[["lambda_max_0", "lambda_max_1"]].to_numpy()
    conditions = pairs.groupby(["arm", "step1"])
    if (set(conditions.groups) != CONDITIONS or pairs.duplicated(keys).any()
            or not (pairs.step1 - pairs.step0).eq(500).all()
            or not np.isfinite(eigenvalues).all() or not (eigenvalues > 0).all()):
        raise ValueError("Expected unique positive measurements 500 updates apart in all four conditions")
    matrices = set(pairs.matrix)
    if len(matrices) != 18:
        raise ValueError("Expected 18 distinct matrix names")

    signed = 100. * (pairs.lambda_max_1 / pairs.lambda_max_0 - 1.)
    pairs["absolute"] = signed.abs()
    # Recompute from measured eigenvalues rather than trusting cached changes.
    for col, values in [("signed_percent", signed), ("absolute_percent", pairs.absolute)]:
        if col in pairs:
            np.testing.assert_allclose(pairs[col], values, atol=1e-11, rtol=1e-11)
    rows = []
    for (arm, step), group in pairs.groupby(["arm", "step1"]):
        seeds = group.groupby("seed")
        if (set(seeds.groups) != set(range(1340, 1345))
                or not all(set(g.matrix) == matrices for _,g in seeds)):
            raise ValueError(f"Incomplete matrix or seed coverage for {arm} at {step}")
        x = group.absolute
        medians = seeds.absolute.median()
        q25, median, q75 = np.quantile(x, [.25,.50,.75])
        rows.append(dict(arm=arm, step=int(step), n_seed=group.seed.nunique(), n_layer_seed=len(x),
                         p25=q25, median=median, p75=q75,
                         within_0p1_to_1_count=int(x.between(.1,1).sum()),
                         below_0p1_count=int(x.lt(.1).sum()), above_1_count=int(x.gt(1).sum()),
                         seed_medians_low=medians.min(), seed_medians_high=medians.max()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE/"changes.csv")
    parser.add_argument("--output", type=Path, default=HERE/"summary.csv")
    args = parser.parse_args()
    summarize(args.input).to_csv(args.output, index=False)
