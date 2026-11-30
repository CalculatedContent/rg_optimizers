"""Reconstruct the model average under several explicit per-matrix cutoff rules."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, help="CSV from ../single_checkpoint/audit_spectra.py")
    parser.add_argument("history", type=Path, help="CSV.gz from ../single_run")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    candidates = pd.read_csv(args.audit).query("group_min").copy()
    raw_history = pd.read_csv(args.history).groupby(["arm", "seed", "layer"])
    near = []
    for x in candidates.itertuples(index=False):
        previous = raw_history.get_group((x.arm, x.seed, x.layer))
        previous = previous[previous.step.between(x.step-2000,x.step-1)]
        assert len(previous) == 4
        agrees = previous.alpha.sub(x.clipped_alpha).abs().le(0.25) & previous.k.between(x.clipped_k/1.25,x.clipped_k*1.25)
        near.append(int(agrees.sum()))
    candidates["prior_matches"] = near
    accepted = candidates.actual_removed.gt(0)
    broad = accepted & (candidates.clipped_k >= 3*candidates.raw_k) & (candidates.delta_D <= .01)
    rules = {"raw":accepted & False, "raw_above_6":accepted & candidates.raw_alpha.gt(6),
             "wide_near_tie":broad, "wide_near_tie_plus_history":broad & candidates.prior_matches.ge(1),
             "all_eligible":accepted}
    rows = []
    for name, use in rules.items():
        a = np.where(use, candidates.clipped_alpha, candidates.raw_alpha)
        k = np.where(use, candidates.clipped_k, candidates.raw_k)
        d = np.where(use, candidates.clipped_D, candidates.raw_D)
        weights = k / candidates.N / (d + 0.02)
        per_run = candidates.assign(use=use, w=weights, wa=weights*a).groupby(["arm","step","seed"])
        for (arm, step, seed), g in per_run:
            assert g.layer.nunique()==len(g)==18
            rows.append(dict(arm=arm, step=step, seed=seed, rule=name, n_changed=g.use.sum(),
                             model_alpha=g.wa.sum()/g.w.sum()))
    data = pd.DataFrame(rows)
    args.output.mkdir(parents=True,exist_ok=True)
    data.to_csv(args.output/"reconstruction_per_run.csv", index=False, float_format="%.10g")
    s=data.groupby(["arm","step","rule"]).agg(alpha=("model_alpha","mean"),sem=("model_alpha","sem"),n_changed=("n_changed","sum"))
    s.to_csv(args.output/"reconstruction_summary.csv",float_format="%.10g")
    print(s.round(4).to_string())


if __name__=="__main__":
    main()
