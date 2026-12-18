"""Audit completeness, then recompute paper comparisons from current fits only."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from run import METHODS, ABLATE, SHA, check_code
from inputs import design, MODELS


def expected_id(key):
    panel,m,n,case,a,i=key
    return f"{panel}_{m}_{n}_{a}_{i}_{case}" if panel in MODELS else str(key)


def collect(folder):
    files=sorted(folder.rglob("sim-*-of-*.csv.gz"))
    if not files:
        raise RuntimeError(f"Missing synthetic shards under {folder}")
    count=int(re.fullmatch(r"sim-\d+-of-(\d+)\.csv\.gz",files[0].name).group(1))
    required=[f"sim-{i:04d}-of-{count:04d}.csv.gz" for i in range(count)]
    if sorted(p.name for p in files)!=required:
        raise RuntimeError("Missing, mixed, or duplicate shards")
    d=pd.concat([pd.read_csv(p,float_precision="round_trip") for p in files],ignore_index=True)
    if d.duplicated(["matrix_id","method"]).any() or not d.ww_sha.eq(SHA).all():
        raise RuntimeError("Duplicate fits or wrong estimator SHA")
    keys={(expected_id(k),method) for k in design()
          for method in (METHODS+ABLATE if k[0]=="ablation" else METHODS)}
    if set(zip(d.matrix_id,d.method))!=keys or not d.groupby("matrix_id").spectrum_sha256.nunique().eq(1).all():
        raise RuntimeError("Design mismatch or non-paired training spectra")
    if not d[d.panel=="robustness"].groupby("matrix_id").holdout_sha256.nunique().eq(1).all():
        raise RuntimeError("Non-paired holdout spectra")
    return d


def matched(d,methods=METHODS):
    d=d[d.status.eq("ok")&d.method.isin(methods)].copy()
    return d[d.groupby("matrix_id").method.transform("nunique")==len(methods)]


def aggregate(d,methods=METHODS):
    common=matched(d,methods)
    for method in methods:
        valid=d[d.method.eq(method)&d.status.eq("ok")]
        g=common[common.method.eq(method)]
        yield dict(method=method,attempted=d.matrix_id.nunique(),valid=len(valid),matched=len(g),
                   alpha_mean=g.alpha.mean(),mae=g.abs_alpha_error.mean(),valid_mae=valid.abs_alpha_error.mean(),
                   above_truth=(g.alpha_error>0).sum() if g.truth.notna().any() else None,
                   heldout_ks_mean=g.heldout_ks.mean(),heldout_logsurvival_rmse=g.heldout_logsurvival_rmse.mean(),
                   mean_k=g.k.mean(),mean_tp=g.tail_tp.mean(),mean_fp=g.tail_fp.mean(),
                   erg_within_2=int((g.erg_new_gap.abs()<=2).sum()),erg_resolved=g.erg_new_gap.notna().sum(),
                   median_onset_ape=g.onset_ape.median(),mean_onset_ratio=g.onset_ratio.mean())


def check_cutoff(d):
    result=[]
    for condition, df in d.groupby("case"):
        common=matched(df,METHODS[:3])
        for cohort,g in [("all",common),("nonempty",common[common.groupby("matrix_id").k_test.transform("min")>0]),
                         ("true_ten",common[common.k0>=10])]:
            for method,b in g.groupby("method"):
                nonempty=b[b.k_test>0]
                result.append(dict(case=condition,cohort=cohort,method=method,n=len(b),
                    median_onset_ape=b.onset_ape.median(),median_threshold_ape=b.threshold_ape.median(),
                    within_10pct=(b.threshold_ape<=.10).sum(),rank_mae=b.rank_error.mean(),
                    rank_median_error=b.rank_error.median(),rank_exact=(b.rank_error==0).sum(),
                    within_1=(b.rank_error<=1).sum(),empty=(b.k_test==0).sum(),nonempty=len(nonempty),
                    median_observed_ape=nonempty.observed_ape.median(),
                    observed_within_10pct=(nonempty.observed_ape<=.10).sum(),
                    number_contaminated=(nonempty.test_bulk>0).sum(),
                    pooled_bulk_fraction=b.test_bulk.sum()/b.k_test.sum()))
    return pd.DataFrame(result)


def overlap_report(df,draws=10000):
    g=matched(df,METHODS[:3])
    z=g.pivot(index="matrix_id",columns="method",values="alpha")
    s=g[g.method.eq("Slope_MP")].set_index("matrix_id").loc[z.index].copy()
    y=z.sub(s.truth,axis=0).abs()
    z["WW_clipped"]=z.WW_original.clip(1.02,6.5)
    z["MLE_at_u"]=s.mle_u
    z["MLE_at_xj"]=s.mle_observed
    z=z.sub(s.truth,axis=0).abs()
    k=g.pivot(index="matrix_id",columns="method",values="k")
    rows=[]
    for case,idx in [("all",s.truth.notna()),("fitted_ten",s.k_test>=10),
                     ("below_ten",s.k_test<10),("ten_kept_each",k.min(axis=1)>=10),
                     ("true_ten",s.k0>=10),("square",s.m==s.n),("rectangular",s.m<s.n)]:
        group=z[idx]
        metrics={method+"_mae":group[method].mean() for method in z}
        metrics.update(cohort=case,n=len(group),n_eligible=group.MLE_at_u.notna().sum(),
                       n_wins_vs_WW=(group.Slope_MP<group.WW_original).sum(),
                       n_wins_vs_assisted=(group.Slope_MP<group.MLE_at_u).sum(),
                       median_onset_ape=s[idx].onset_ape.median(),median_threshold_ape=s[idx].threshold_ape.median(),
                       n_edge_binds=(s[idx].edge>=s[idx].onset).sum())
        if case=="fitted_ten":
            metrics["assisted_fraction_of_drop"]=(group.WW_original.mean()-group.MLE_at_u.mean())/(group.WW_original.mean()-group.Slope_MP.mean())
        rows.append(metrics)
    rng=np.random.default_rng(13)
    y["WW_minus_Slope"]=y.WW_original-y.Slope_MP
    y["KS10_minus_Slope"]=y.MLE_KS10-y.Slope_MP
    sums=np.zeros((draws,len(y.columns)))
    for _,idx in s.groupby(["m","n","truth"]).indices.items():
        sample=y.to_numpy()[idx]
        picks=rng.integers(len(idx),size=(draws,len(idx)))
        sums+=sample[picks].sum(axis=1)
    low,high=np.quantile(sums/len(y),[.025,.975],axis=0)
    return pd.DataFrame(rows),pd.DataFrame(dict(stat=y.columns,mean=y.mean().values,low=low,high=high))


def stages(d):
    s=d[(d.method=="Silverstein")&(d.status=="ok")].copy()
    for keys, g in s.groupby(["panel","model","case"]):
        if not g.truth.notna().all():
            continue
        err=(g.init_raw-g.truth).abs()
        move=(g.alpha-g.init_raw).abs()
        yield dict(panel=keys[0],model=keys[1],case=keys[2],matched=len(g),
                   initial_mae=err.mean(),final_mae=g.abs_alpha_error.mean(),
                   final_closer=(g.abs_alpha_error<err).sum(),median_abs_move=move.median(),
                   changed_over_05=(move>.5).sum(),changed_over_1=(move>1).sum(),
                   median_population_onset_ape=g.onset_ape.median())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--dir",type=Path,required=True)
    args=parser.parse_args()
    check_code()
    d=collect(args.dir)
    out=args.dir/"summary"
    out.mkdir(exist_ok=True)
    d.to_csv(out/"fits.csv.gz",index=False)
    def write(name,data):
        data.to_csv(out/(name+".csv"),index=False,float_format="%.10g")
    write("coverage",d.groupby(["panel","model","case","method","status"]).size().reset_index(name="n"))
    summaries=[]
    for (panel,model,case),g in d.groupby(["panel","model","case"]):
        variants=[("all",g,METHODS),("sample",g,METHODS[:3])]
        if panel=="robustness":
            variants.extend([("square",g[g.m==g.n],METHODS),("wide",g[g.n==4*g.m],METHODS),
                            ("m256",g[g.m==256],METHODS),("m256_wide",g[(g.m==256)&(g.n==1024)],METHODS)])
        if panel=="ablation":
            variants.append(("slope_methods",g,("Slope_MP",)+ABLATE))
        if panel in ("mechanisms","scaling"):
            variants.extend((f"alpha_{alpha}",b,METHODS) for alpha,b in g.groupby("truth"))
        if case=="covariance":
            variants.extend((f"alpha_{a}_m_{m}",b,METHODS) for (a,m),b in g.groupby(["truth","m"]))
        for name,part,methods in variants:
            for row in aggregate(part,methods):
                summaries.append(dict(panel=panel,model=model,case=case,cohort=name,**row))
    table=pd.DataFrame(summaries)
    write("panel_metrics",table)
    write("ablation",pd.DataFrame(aggregate(d[d.panel=="ablation"],("Slope_MP",)+ABLATE)))
    write("stage_changes",pd.DataFrame(stages(d)))
    scaling=d[d.panel=="scaling"]
    write("cutoff",check_cutoff(scaling))
    overlap=scaling[scaling.case=="overlap"]
    groups,ci=overlap_report(overlap)
    write("overlap",groups)
    write("paired_bootstrap",ci)
    paired=matched(overlap,METHODS[:3])
    failed=paired[~paired.matrix_id.isin(matched(overlap).matrix_id)]
    write("missing_silverstein",pd.DataFrame(aggregate(failed,METHODS[:3])))
    print("Validated",d.matrix_id.nunique(),"spectra,",len(d),"estimator calls")
    print(groups.to_string(index=False))
    print(table[table.cohort=="all"][["panel","model","case","method","attempted","valid","matched","mae"]].to_string(index=False))
    print(ci.to_string(index=False))


if __name__=="__main__":
    main()
