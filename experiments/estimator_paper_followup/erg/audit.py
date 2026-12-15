"""Check the Pareto identity and ERG scale on the frozen localization cohort."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd

KEY = ["cohort", "checkpoint", "layer"]
METHODS = ["MLE_KS10", "Slope_MP", "Silverstein"]
GAPS = ["erg_old_gap", "erg_new_gap", "erg_old_energy_gap", "erg_new_energy_gap"]
TRACE = "new_selected_trace_log_per_mode"
SOURCE_SHA = "b756e31694ed27fd73379771b50f6ea4976d3138413decff7f507ec266b22f63"
TOL = 1e-9


def check_identity():
    # A nondegenerate tail and fixed onset, including the endpoint.
    x = np.array([83., 37., 12., 11., 7., 3., 2.])
    t = x[-1]
    a = 1 + 1 / np.log(x / t).mean()
    def trace(alpha, y=x, onset=t):
        return np.log(y / (onset * np.exp(1 / (alpha - 1)))).mean()
    assert abs(trace(a)) < 1e-12
    assert abs(trace(a + 0.1)) > 1e-3
    assert abs(trace(a + 0.1, 7 * x, 7 * t) - trace(a + 0.1)) < 1e-12
    for c in [0.7, 1.4]:
        g = t * np.exp(1 / (a - 1))
        assert abs(np.log(x / (g * c)).mean() + np.log(c)) < 1e-12


def run(source, output):
    check_identity()
    if sha256(source.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("Expected the original fits.csv from run 49372940140")
    frame = pd.read_csv(source, low_memory=False)
    d = frame.loc[frame.method.isin(METHODS) & frame.status.eq("ok")].copy()
    if d.duplicated(KEY + ["method"]).any():
        raise ValueError("Ambiguous paired matrix key")
    w = d.pivot(index=KEY, columns="method", values=["k"] + GAPS)
    w = w.replace([np.inf, -np.inf], np.nan)
    triples = w["k"][METHODS].dropna().index
    common = w.dropna().index
    assert len(triples) == 895 and len(common) == 880
    paired = d.set_index(KEY).loc[common].reset_index()
    assert np.isfinite(paired[TRACE]).all() and len(paired) == 3 * len(common)
    assert paired.omit_top.eq(0).all()
    rows = []
    for cohort, sub in [("all", paired), *paired.groupby("cohort")]:
        for method, part in sub.groupby("method"):
            residual = part[TRACE].abs()
            old, new = part.erg_old_gap.abs(), part.erg_new_gap.abs()
            rows.append(dict(cohort=cohort, method=method, n=len(part),
                median_abs_residual=residual.median(), max_abs_residual=residual.max(),
                within_tolerance=int((residual <= TOL).sum()),
                median_abs_old_gap=old.median(), median_abs_new_gap=new.median(),
                improved=int((new < old).sum()), tied=int((new == old).sum()),
                worse=int((new > old).sum())))
    summary = pd.DataFrame(rows)
    control = paired.loc[paired.method.eq("MLE_KS10")]
    assert control[TRACE].abs().le(TOL).all() and control.erg_new_gap.eq(1).all()
    output.mkdir(exist_ok=True, parents=True)
    summary.to_csv(output / "erg_summary.csv", index=False)
    paired[KEY + ["method", "k", "alpha", "onset", TRACE] + GAPS].to_csv(
        output / "erg_matched.csv", index=False)
    triples.difference(common).to_frame(index=False).to_csv(output / "excluded.csv", index=False)
    print(summary.loc[summary.cohort.eq("all")].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.source, args.output)
