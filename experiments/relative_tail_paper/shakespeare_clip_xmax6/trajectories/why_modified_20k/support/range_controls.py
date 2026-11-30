"""Isolate which part of a clipped spectrum sets the weighted model exponent."""
import argparse
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def fit(tail):
    k = len(tail)
    if k < 2 or tail[0] == tail[-1]:
        return np.nan, np.nan
    x = np.log(tail/tail[0])
    beta = k / x.sum()
    distance = np.abs(-np.expm1(-beta*x) - np.arange(k)/k).max()
    return 1+beta, distance


def run(source, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(source/"layer_fits.csv")
    per_fit = []
    with ZipFile(source/"spectra.zip") as pack:
        for (arm, seed, step), group in rows.groupby(["arm","seed","step"]):
            with np.load(io.BytesIO(pack.read(f"spectra/{arm}_{seed}_{step}.npz"))) as spectra:
                for layer, fits in group.groupby("layer"):
                    modes = fits.set_index("mode")
                    raw = modes.loc["off"]
                    clipped = modes.loc["strict_six"]
                    x = np.sort(spectra[layer])
                    size = len(x)
                    x = x[x > 1.e-5]
                    r = int(clipped.actual_removed)
                    raw_count = int(raw.k_retained)
                    broad_count = int(clipped.k_retained) + r
                    for is_broad, count in [(False,raw_count), (True,broad_count)]:
                        for is_trimmed, end in [(False,len(x)), (True,len(x)-r)]:
                            tail = x[len(x)-count:end]
                            alpha, distance = fit(tail)
                            k = len(tail)
                            if is_broad == is_trimmed:
                                ref = clipped if is_trimmed else raw
                                np.testing.assert_allclose([alpha,distance,k],[ref.alpha,ref.D,ref.k_retained],
                                                           rtol=8.e-10,atol=1.e-11)
                            per_fit.append(dict(arm=arm,seed=seed,step=step,layer=layer,N=size,removed=r,
                                                lower="clipped" if is_broad else "original",
                                                upper="trimmed" if is_trimmed else "intact",
                                                alpha=alpha,D=distance,k=k))
    fits = pd.DataFrame(per_fit)
    outputs = []
    def avg(group, method, a, k, d):
        g = group.copy()
        g["a"] = a
        g["w"] = (k/g.N)/(d+.02)
        g["wa"] = g.a*g.w
        for (arm,step,seed), block in g.groupby(["arm","step","seed"]):
            assert len(block) == 18 and block.layer.is_unique
            invalid = (~np.isfinite(block.wa)).sum()
            score = np.nan if invalid else block.wa.sum()/block.w.sum()
            outputs.append(dict(arm=arm,step=step,seed=seed,method=method,mean_alpha=score,invalid_layers=invalid))
    for (lower,upper), g in fits.groupby(["lower","upper"]):
        avg(g, f"{lower}_{upper}", g.alpha, g.k, g.D)
    refs = fits.query("lower=='original' and upper=='intact'").copy()
    clipped = fits.query("lower=='clipped' and upper=='trimmed'").copy()
    keys = ["arm","step","seed","layer"]
    g = refs.merge(clipped, on=keys+["N","removed"], validate="one_to_one",suffixes=("_r","_c"))
    changed = g[g.removed>0]
    timeline = changed.groupby(["arm","step"]).agg(changed=("layer","size"),
        median_original_D=("D_r","median"),median_reconstructed_D=("D_c","median"))
    timeline["all_matrices_original_D"] = g.groupby(["arm","step"]).D_r.median()
    timeline.to_csv(output/"checkpoint_fit_distances.csv",float_format="%.10g")
    for cap in range(2,7):
        mask = g.removed.le(cap)
        avg(g, f"cap_{cap}", np.where(mask,g.alpha_c,g.alpha_r),np.where(mask,g.k_c,g.k_r),
            np.where(mask,g.D_c,g.D_r))
    for confidence, fraction in [(True,False),(False,True),(False,False)]:
        d = g.D_c if confidence else g.D_c*0
        k = g.k_c if fraction else g.N
        name = "D_only" if confidence else "fraction_only" if fraction else "uniform"
        avg(g,name,g.alpha_c,k,d)
    checkpoints = rows.copy()
    groups = ["arm","step","seed","mode"]
    checkpoints["weight"] = (checkpoints.k_retained/checkpoints.N)/(checkpoints.D+.02)
    checkpoints["share"] = checkpoints.weight / checkpoints.groupby(groups).weight.transform("sum")
    checkpoints["contribution"] = checkpoints.share*(checkpoints.alpha-2)
    checkpoints["above"] = checkpoints.contribution.clip(lower=0)
    checkpoints["below"] = checkpoints.contribution.clip(upper=0)
    totals = checkpoints.groupby(groups)[["above","below"]].sum().reset_index()
    totals.groupby(["arm","step","mode"])[["above","below"]].mean().to_csv(
        output/"checkpoint_contributions.csv",float_format="%.10g")
    checkpoints.groupby(["arm","step","mode","layer"]).contribution.mean().to_csv(
        output/"checkpoint_layer_contributions.csv",float_format="%.10g")
    near_rows = []
    for (arm,step,mode), group in rows.groupby(["arm","step","mode"]):
        w = (group.k_retained/group.N)/(group.D+.02)
        p = w/w.groupby(group.seed).transform("sum")
        for width in (.1,.2,.25):
            inside = group.alpha.sub(2).abs().le(width)
            near_rows.append(dict(arm=arm,step=step,mode=mode,half_width=width,n=len(group),
                n_near=int(inside.sum()),mean_weight_near=p[inside].sum()/group.seed.nunique(),
                median_layer_alpha=group.alpha.median()))
    pd.DataFrame(near_rows).to_csv(output/"layers_near_two.csv",index=False,float_format="%.10g")
    models = pd.DataFrame(outputs)
    summary = models.groupby(["arm","step","method"]).agg(alpha=("mean_alpha","mean"),sem=("mean_alpha","sem"),
                  valid_seeds=("mean_alpha","count"),invalid_layers=("invalid_layers","sum"))
    fits.to_csv(output/"matrix_ranges.csv.gz",index=False,float_format="%.10g",compression={"method":"gzip","mtime":0})
    models.to_csv(output/"seed_range_controls.csv",index=False,float_format="%.10g")
    summary.to_csv(output/"range_controls.csv",float_format="%.10g")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True, help="Trajectory directory with layer_fits.csv and spectra.zip")
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    run(args.source,args.output)
