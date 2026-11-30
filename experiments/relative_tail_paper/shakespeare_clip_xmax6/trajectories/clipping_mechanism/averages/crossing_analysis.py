"""Summarize spectral-cut and reweighting effects on crossing a layer exponent of two."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


KEY=["arm","seed","step"]
BEST={"sgdm":33000,"native":20000,"modified":20000}
COMMON=[20000,40000,60000,80000,100000]
MODES=["raw","raw_weights","strict","gate"]


def paired_fits(fits):
    keys=[*KEY,"layer"]
    assert not fits.duplicated([*keys,"mode"]).any()
    raw=fits[fits["mode"].eq("off")].set_index(keys)
    cut=fits[fits["mode"].eq("strict_six")].set_index(keys)
    cols=["alpha","k_retained","xmin","xmax","D"]
    out=raw[["N","n_eligible",*cols]].join(cut[[*cols,"actual_removed"]],
                                          lsuffix="_r",rsuffix="_c",validate="one_to_one")
    assert out.groupby(KEY).size().eq(18).all() and out.groupby("arm").size().to_dict()=={
        "sgdm":900,"native":450,"modified":450}
    out["changed"]=out.actual_removed.gt(0)
    out["high"]=out.alpha_r.gt(6)
    out["cross"]=out.alpha_r.ge(2)&out.alpha_c.lt(2)
    out["reverse_cross"]=out.alpha_r.lt(2)&out.alpha_c.ge(2)
    out["q_r"]=out.k_retained_r/out.N
    out["q_c"]=out.k_retained_c/out.N
    out["w_r"]=out.q_r/(out.D_r+.02)
    out["w_c"]=out.q_c/(out.D_c+.02)
    out["xmin_ratio"]=out.xmin_c/out.xmin_r
    out["range_r_decades"]=np.log10(out.xmax_r/out.xmin_r)
    out["range_c_decades"]=np.log10(out.xmax_c/out.xmin_c)
    # Count admitted observations below the old xmin. All clipped tails retain the
    # old upper support minus their removals, provided xmin expands downward.
    assert (out.xmin_c<=out.xmin_r*(1+1e-9)).all()
    out["new_lower"]=out.k_retained_c-out.k_retained_r+out.actual_removed
    out["new_lower_frac"]=out.new_lower/out.k_retained_c
    assert out.new_lower.ge(0).all()
    out=out.reset_index()
    out["best"]=out.step.eq(out.arm.map(BEST));out["matched"]=out.step.isin(COMMON)
    return out


def coverage(q):
    return dict(n=len(q),changed=int(q.changed.sum()),cross=int(q.cross.sum()),
                high=int(q.high.sum()),high_changed=int((q.high&q.changed).sum()),
                high_cross=int((q.high&q.cross).sum()),up_cross=int(q.reverse_cross.sum()),
                raw_le6_cross=int((~q.high&q.cross).sum()),raw_below2=int(q.alpha_r.lt(2).sum()),
                clipped_below2=int(q.alpha_c.lt(2).sum()),
                k_raw_med=q.k_retained_r.median(),k_clipped_med=q.k_retained_c.median(),
                k_raw_fraction_med=q.q_r.median(),k_clipped_fraction_med=q.q_c.median(),
                xmin_ratio_med=q.xmin_ratio.median(),new_fraction_med=q.new_lower_frac.median(),
                raw_range_decades_med=q.range_r_decades.median(),
                clipped_range_decades_med=q.range_c_decades.median(),
                D_delta_med=(q.D_c-q.D_r).median())


def estimates(layers):
    rows=[]
    for keys,q in layers.groupby(KEY):
        weights=q.w_c.where(q.high,q.w_r)
        raw=np.average(q.alpha_r,weights=q.w_r)
        raww=np.average(q.alpha_c,weights=q.w_r)
        full=np.average(q.alpha_c,weights=q.w_c)
        rows.append(dict(zip(KEY,keys))|dict(
            raw=raw,raw_weights=raww,strict=full,gate=np.average(q.alpha_c.where(q.high,q.alpha_r),weights=weights),
            high_weight_frac=q.w_r[q.high].sum()/q.w_r.sum(),raw_exp_shift=raww-raw,subseq_weight_shift=full-raww,
            cross_raw_weight_frac=q.w_r[q.cross].sum()/q.w_r.sum(),cross_clip_weight_frac=q.w_c[q.cross].sum()/q.w_c.sum(),
            raw_layers_below2_weight_frac=q.w_r[q.alpha_r<2].sum()/q.w_r.sum(),
            clipped_layers_below2_weight_frac=q.w_c[q.alpha_c<2].sum()/q.w_c.sum()))
    models=pd.DataFrame(rows)
    models["best"]=models.step.eq(models.arm.map(BEST));models["matched"]=models.step.isin(COMMON)
    return models


def summaries(layers,models):
    cov,layer_counts,model_stats,jitter=[],[],[],[]
    for subset,df in [("all",layers),("matched",layers[layers.matched]),("best",layers[layers.best])]:
        for arm,q in df.groupby("arm"):
            for group,sub in [("all",q),("changed",q[q.changed]),("cross",q[q.cross]),
                              ("high_changed",q[q.high&q.changed]),("low_changed",q[(~q.high)&q.changed])]:
                cov.append(dict(subset=subset,arm=arm,group=group)|coverage(sub))
        for (arm,seed,layer),q in df.groupby(["arm","seed","layer"]):
            layer_counts.append(dict(subset=subset,arm=arm,seed=seed,layer=layer,n=len(q),
                                     n_raw_gt6=int(q.high.sum()),n_changed=int(q.changed.sum()),n_cross=int(q.cross.sum()),
                                     n_cross_from_high=int((q.high&q.cross).sum())))
    for (arm,step),q in models.groupby(["arm","step"]):
        row={"arm":arm,"step":step,"best":int(step==BEST[arm])}
        for mode in MODES:
            row[mode+"_mean"]=q[mode].mean()
            row[mode+"_sd"]=q[mode].std()
            row[mode+"_cross"]=int((q.raw.ge(2)&q[mode].lt(2)).sum())
            row[mode+"_rev"]=int((q.raw.lt(2)&q[mode].ge(2)).sum())
        model_stats.append(row)
    for (arm,seed),q in models[models.matched].groupby(["arm","seed"]):
        q=q.sort_values("step");assert list(q.step)==COMMON
        for mode in MODES:
            x=q[mode].to_numpy()
            jitter.append(dict(arm=arm,seed=seed,mode=mode,
                abs_first_difference=np.abs(np.diff(x)).mean(),
                abs_local_interp_residual=np.abs(x[1:-1]-(x[2:]+x[:-2])/2).mean(),
                net_change=x[-1]-x[0]))
    return {"spectral_coverage":pd.DataFrame(cov),"counts_by_seed_and_layer":pd.DataFrame(layer_counts),
            "model_stats":pd.DataFrame(model_stats),"temporal_by_seed":pd.DataFrame(jitter)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fits",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    z=paired_fits(pd.read_csv(args.fits));m=estimates(z)
    for name,df in {"layer_pairs":z,"model_by_seed":m,**summaries(z,m)}.items():
        df.to_csv(args.output/(name+".csv"),index=False,float_format="%.11g")
