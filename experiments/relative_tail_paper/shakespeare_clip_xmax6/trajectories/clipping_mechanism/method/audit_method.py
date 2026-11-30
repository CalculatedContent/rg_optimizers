"""Recalculate threshold-fixed deletion, Type-II censoring and intact broader-tail controls."""
import argparse
import io
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

COMMON = (20000, 40000, 60000, 80000, 100000)
KEY = ["arm", "seed", "step", "layer"]


def pareto(x):
    """Standard WW 0.7.7 candidate estimate and left-empirical-CDF distance."""
    v = np.log(x / x[0])
    beta = len(x) / v.sum()
    distance = np.max(np.abs(-np.expm1(-beta*v) - np.arange(len(x))/len(x)))
    return 1+beta, distance


def controls(values, row):
    x = np.sort(values[values > 1.e-5])
    k, r = int(row.raw_k), int(row.actual_removed)
    t = x[-k:]
    np.testing.assert_allclose([t[0], *pareto(t)], [row.raw_xmin,row.raw_alpha,row.raw_D], rtol=1.e-8, atol=5.e-11)
    fixed, censored = np.nan, np.nan
    if r == 0:
        fixed = censored = row.raw_alpha
    elif k-r >= 2 and t[-r-1] > t[0]:
        observed = t[:-r]
        fixed = pareto(observed)[0]
        exposure = np.log(observed/observed[0]).sum() + r*np.log(observed[-1]/observed[0])
        censored = 1+(k-r)/exposure
        assert fixed >= row.raw_alpha-1.e-8
    broad_candidates = [(d, a, m) for m in range(3*k,len(x)+1) for a,d in [pareto(x[-m:])]]
    best_d, best_alpha, best_k = min(broad_candidates) if broad_candidates else (np.nan, np.nan, np.nan)
    if broad_candidates:
        assert best_d >= row.raw_D-1.e-8
    return dict(fixed_xmin_naive=fixed, fixed_xmin_censored=censored, fixed_xmin_retained=k-r,
                fixed_xmin_u=(t[-r-1] if 0 < r < k else np.nan),
                best_intact_broad_k=best_k, best_intact_broad_alpha=best_alpha, best_intact_broad_D=best_d)


def summarize(g):
    def crossing(col, boundary):
        return ((g.raw_alpha>boundary) & (g[col]<boundary)).sum()
    summary = dict(n=len(g), n_high=(g.raw_alpha>6).sum(), accepted=(g.actual_removed>0).sum(),
                   n_fixed=g.fixed_xmin_censored.notna().sum(), trimmed_D_better=(g.clipped_D<g.raw_D-1.e-10).sum(),
                   median_trimmed_D_gap=(g.clipped_D-g.raw_D).median(),median_intact_D_gap=g.delta_D.median(),
                   median_growth=(g.clipped_k/g.raw_k).median(), threefold_near_tied=((g.clipped_k>=3*g.raw_k)&(g.delta_D<=.01)).sum(),
                   best_intact_threefold_near_tied=(g.best_intact_broad_D-g.raw_D<=.01).sum())
    for col in ["fixed_xmin_naive","fixed_xmin_censored","clipped_alpha"]:
        summary[col+"_median_change"]=(g[col]-g.raw_alpha).median()
        for threshold in (2,6):
            summary[col+f"_cross{threshold}"]=crossing(col,threshold)
    return pd.Series(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spectra", type=Path)
    parser.add_argument("fits", type=Path, help="intact alternative-cutoff audit CSV")
    parser.add_argument("output", type=Path)
    args=parser.parse_args()
    frame=pd.read_csv(args.fits)
    rows=[]
    with zipfile.ZipFile(args.spectra) as z:
        for (arm, seed, step), layers in frame.groupby(KEY[:3]):
            with np.load(io.BytesIO(z.read(f"spectra/{arm}_{seed}_{step}.npz")),allow_pickle=False) as spec:
                assert set(spec.files)==set(layers.layer)
                for row in layers.itertuples():
                    rows.append({**{k:getattr(row,k) for k in KEY},**controls(spec[row.layer],row)})
    frame=frame.merge(pd.DataFrame(rows),on=KEY,validate="one_to_one")
    args.output.mkdir(exist_ok=True,parents=True)
    frame.to_csv(args.output/"per_matrix_controls.csv",index=False,float_format="%.11g")
    blocks=[]
    for name, window in [("common",frame[frame.step.isin(COMMON)]),("separate_optima",frame[frame.group_min]),("late_common",frame[frame.step.isin(COMMON[1:])])]:
        for subset, q in [("all",window),("accept",window[window.actual_removed>0]),("high",window[window.raw_alpha>6]),
                          ("high_accept",window[(window.raw_alpha>6)&(window.actual_removed>0)]),
                          ("cross2",window[(window.raw_alpha>2)&(window.clipped_alpha<2)])]:
            blocks += [dict(window=name,subset=subset,arm=arm,**summarize(g).to_dict()) for arm,g in q.groupby("arm")]
    pd.DataFrame(blocks).to_csv(args.output/"summary.csv",index=False,float_format="%.9g")


if __name__=="__main__":
    main()
