"""Matched differences, paired changes in absolute error, and recovery curves."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from figure import draw, PAIRS, METHODS
from recovery import report

KEYS = ["regime", "method", "seed", "layer", "fraction", "m", "Q"]


def gaps(df):
    # For each fixed pair of independent A/B draws, vary only the planted alpha
    # and onset. Reverse exposure as a diagnostic against accidental cancellation.
    planted = df[df.alpha.notna()]
    pieces = []
    for contrast, aa, ab in [("primary", "near", "far"), ("reverse", "far", "near"),
                              ("both_near", "near", "near"), ("both_far", "far", "far"),
                              ("graft", "graft", "graft")]:
        for pair in PAIRS:
            a, b = map(float, pair.split(":"))
            def part(side, arm, alpha):
                z = planted[(planted.side == side) & (planted.arm == arm) & (planted.alpha == alpha)]
                return z[KEYS + ["estimate", "k", "spec_id"]]
            p = part("A", aa, a).merge(part("B", ab, b), on=KEYS, how="outer",
                                      validate="1:1", suffixes=("_a", "_b"), indicator=True)
            if p.empty:
                continue
            if not p["_merge"].eq("both").all():
                raise ValueError("Unmatched arm")
            p["contrast"], p["pair"], p["true_gap"] = contrast, pair, b-a
            p["gap"] = p.estimate_b - p.estimate_a
            p["error"] = (p.gap - p.true_gap).abs()
            pieces.append(p.drop(columns="_merge"))
    return pd.concat(pieces, ignore_index=True)


def bootstrap(g, var):
    block = g.groupby("seed")[var].agg(["sum", "count"])
    if (block["count"] > 0).sum() < 2:
        return np.nan, np.nan
    n = len(block)
    idx = np.random.default_rng(10081).integers(n, size=(5000, n))
    nums = block["sum"].to_numpy()[idx].sum(axis=1)
    dens = block["count"].to_numpy()[idx].sum(axis=1)
    return np.quantile(nums[dens > 0]/dens[dens > 0], [.025, .975])


def summarize(pairs):
    rows = []
    for key, g in pairs.groupby(["regime", "contrast", "pair", "method"]):
        lo, hi = bootstrap(g, "gap")
        rows.append(dict(zip(["regime", "contrast", "pair", "method"], key),
                         true_gap=g.true_gap.iloc[0], mean_gap=g.gap.mean(),
                         lo=lo, hi=hi, mae=g.error.mean(), median_ae=g.error.median(),
                         n=g.gap.count(), attempts=len(g)))
    return pd.DataFrame(rows)


def comparisons(df, out):
    # Same individual spectra for cutoff ablation. Each comparator has its own denominator.
    d = df[df.alpha.notna()].copy()
    d["ae"] = (d.estimate-d.alpha).abs()
    w = d.pivot(index=["regime", "arm", "seed", "spec_id"], columns="method", values="ae").reset_index()
    rows = []
    for (regime, arm), group in w.groupby(["regime", "arm"]):
        for baseline in ("WWFit", "KS10", "CutoffMLE"):
            subset = group.dropna(subset=["SlopeMP", baseline]).copy()
            subset["delta"] = subset.SlopeMP - subset[baseline]
            lo, hi = bootstrap(subset, "delta")
            rows.append(dict(regime=regime, arm=arm, baseline=baseline, n=len(subset),
                             attempts=len(group), baseline_mae=subset[baseline].mean(),
                             slope_mae=subset.SlopeMP.mean(), delta=subset.delta.mean(), lo=lo, hi=hi))
    pd.DataFrame(rows).to_csv(out/"paired_errors.csv", index=False)
    a = d[d.arm.isin(["near","far"])].pivot(index=KEYS+["alpha","side"], columns="arm", values="ae").reset_index()
    a["delta"] = a.near - a.far
    rows = []
    for (regime, method), grp in a.groupby(["regime", "method"]):
        lo, hi = bootstrap(grp, "delta")
        rows.append(dict(regime=regime, method=method, n=grp.delta.count(), attempts=len(grp),
                         near_minus_far_mae=grp.delta.mean(), lo=lo, hi=hi))
    pd.DataFrame(rows).to_csv(out/"onset_intervention.csv", index=False)


def main(src, out, strict=True):
    files = sorted(src.rglob("fits.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if df.duplicated(["spec_id","method"]).any() or not df.groupby("spec_id").size().eq(4).all():
        raise ValueError("Missing or duplicate fits")
    if set(df.method) != set(METHODS) or not df.status.eq("ok").equals(df.estimate.notna()):
        raise ValueError("Invalid method or status")
    counts = df.groupby("regime").spec_id.nunique().to_dict()
    if strict and counts != dict(ar1=3840, single=3840, distorted=3840, gaussian=128,
                                 lognormal=128, original=80, shakespeare=1200):
        raise ValueError(counts)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out/"fits.csv", index=False)
    p = gaps(df)
    p.to_csv(out/"pairs.csv", index=False)
    summary = summarize(p)
    summary.to_csv(out/"gaps.csv", index=False)
    common = p.groupby([c for c in KEYS if c != "method"]+["contrast","pair"]).gap.transform("count").eq(4)
    matched = p.copy()
    matched.loc[~common, ["gap","error"]] = np.nan
    summarize(matched).to_csv(out/"gaps_common_four.csv", index=False)
    comparisons(df, out)
    report(df, out)
    draw(summary[summary.contrast == "primary"], out)
    lines = ["# Recovery of planted exponents", "",
             f"{df.spec_id.nunique():,} input spectra. Valid fits and failed attempts are both archived.",
             "", "## Mean absolute error on identical inputs", "",
             "| Background | Placement | Comparator | Usable / attempted | Comparator MAE | Slope MP MAE | Difference [95% interval] |",
             "|---|---|---|---:|---:|---:|---:|"]
    for r in pd.read_csv(out/"paired_errors.csv").itertuples():
        lines.append(f"| {r.regime} | {r.arm} | {r.baseline} | {r.n}/{r.attempts} | {r.baseline_mae:.3f} | {r.slope_mae:.3f} | {r.delta:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] |")
    lines += ["", "## Recovered exponent differences", "",
              "| Background | Pair (A, B) | Method | Valid / attempted | Truth | Mean B − A | Mean absolute error |",
              "|---|---|---|---:|---:|---:|---:|"]
    for r in summary[summary.contrast.isin(["primary", "graft"])].itertuples():
        lines.append(f"| {r.regime} | {r.pair} | {r.method} | {r.n}/{r.attempts} | {r.true_gap:.1f} | {r.mean_gap:.3f} | {r.mae:.3f} |")
    lines += ["", (out/"caption_recovery.txt").read_text(), (out/"caption.txt").read_text()]
    (out/"summary.md").write_text("\n".join(lines)+"\n")
    print(counts)
    print("\n".join(lines[:30]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.src, args.out)
