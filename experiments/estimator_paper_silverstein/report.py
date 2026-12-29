"""Paired, coverage-first summary for the Silverstein follow-up."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from compare import METHODS,VARIANTS
def read(root,name):
    rows=[]
    for p in sorted(root.rglob(name+".jsonl")):
        for s in p.read_text().splitlines():
            if s.strip():rows.append(dict(json.loads(s),artifact=p.parent.name))
    return pd.DataFrame(rows)
def export(df,out,name):
    if not df.empty:df.to_csv(out/(name+".csv"),index=False)
def interval(d):
    d=np.asarray(d,float);d=d[np.isfinite(d)]
    if not len(d):return None,None,None,0
    rng=np.random.default_rng(1263);b=d[rng.integers(len(d),size=(2000,len(d)))].mean(axis=1)
    return float(d.mean()),float(np.quantile(b,.025)),float(np.quantile(b,.975)),len(d)
def paired(df,groups,ids,metrics,ref,out,name,cluster=None):
    rows=[]
    for key,g in df.groupby(groups,dropna=False):
        for metric in metrics:
            if metric not in g:continue
            p=g.pivot_table(index=ids,columns="method",values=metric,aggfunc="mean")
            if ref not in p:continue
            for method in p:
                if method==ref:continue
                d=(p[method]-p[ref]).dropna()
                if cluster and len(d):d=d.groupby(level=cluster).mean()
                val,lo,hi,n=interval(d)
                keys=key if isinstance(key,tuple) else (key,)
                rows.append(dict(zip(groups,keys),method=method,reference=ref,metric=metric,delta=val,ci95_low=lo,ci95_high=hi,independent_units=n))
    export(pd.DataFrame(rows),out,name)
def plot_table(tab,out,name,ylabel):
    if tab.empty:return
    ax=tab.plot(kind="bar",figsize=(12,5));ax.set_ylabel(ylabel);ax.grid(axis="y",alpha=.2);plt.xticks(rotation=35,ha="right");plt.tight_layout();plt.savefig(out/(name+".pdf"));plt.savefig(out/(name+".png"),dpi=160);plt.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("inputs",type=Path);p.add_argument("out",type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    f=read(a.inputs,"fits");i=read(a.inputs,"interventions");w=read(a.inputs,"windows");o=read(a.inputs,"oracle");b=read(a.inputs,"baselines");inputs=read(a.inputs,"inputs")
    for name,df in [("fits",f),("interventions",i),("windows",w),("oracle",o),("baselines",b),("inputs",inputs)]:export(df,a.out,name)
    counts=dict(fit_rows=len(f),synthetic_inputs=len(inputs),window_rows=len(w),interventions=len(i),baselines=len(b),artifacts=sorted(p.name for p in a.inputs.iterdir() if p.is_dir()))
    if not f.empty:
        if "variant" in f:
            export(f[f.variant=="bootstrap_summary"],a.out,"bootstrap_summary")
            stability=f[f.variant.isin(["original","omit1","omit2","perturb_log_1pct","scale100"])].copy()
            if not stability.empty and "alpha" in stability:
                p=stability.pivot_table(index=["matrix_id","method"],columns="variant",values="alpha",aggfunc="first")
                if "original" in p:
                    for c in list(p):
                        if c!="original":p[c+"_abs_shift"]=(p[c]-p["original"]).abs()
                    p.reset_index().to_csv(a.out/"stability.csv",index=False)
            main=f[f.variant.isna()|(f.variant=="original")].copy()
        else:main=f.copy()
        main.groupby(["panel","method","status"],dropna=False).size().rename("n").to_csv(a.out/"fit_coverage.csv")
        syn=main[main.panel!="real"]
        if not syn.empty and "reported_tail_ge10" in syn:
            syn.groupby(["panel","case","m","Q","method"],dropna=False).reported_tail_ge10.agg(["count","mean"]).to_csv(a.out/"candidate_tail_reporting.csv")
        valid=syn[syn.status=="ok"]
        cols=[c for c in ["native_abs_alpha_error","asymptotic_abs_alpha_error","asymptotic_alpha_error","heldout_full_ks","heldout_logsurvival_rmse","projector_precision","projector_recall","candidate_minus_population_rank","alpha_at_bound","seconds","erg_old_gap","erg_new_gap","svd_relative_frobenius_error"] if c in valid]
        if not valid.empty and cols:
            valid.groupby(["panel","case","m","Q","pi","onset_ratio","method"],dropna=False)[cols].agg(["count","mean","median","std"]).to_csv(a.out/"synthetic_summary.csv")
            for ref in ["MLE_KS10","Silverstein"]:
                paired(valid,["panel","case","m","Q"],["matrix_id"],["asymptotic_abs_alpha_error","heldout_full_ks","heldout_logsurvival_rmse"],ref,a.out,"paired_"+ref)
            primary=valid[valid.panel=="primary"]
            if not primary.empty and "asymptotic_abs_alpha_error" in primary:
                plot_table(primary.groupby(["m","Q","method"]).asymptotic_abs_alpha_error.mean().unstack(),"INVALID" if False else a.out,"primary_index_error","MAE against generating asymptotic index")
            res=valid[valid.panel=="resolution"]
            if not res.empty and "heldout_full_ks" in res:
                plot_table(res.groupby(["m","Q","method"]).heldout_full_ks.mean().unstack(),a.out,"resolution_predictive_ks","Independent full-spectrum KS")
        real=main[main.panel=="real"]
        if not real.empty:
            cols=[c for c in ["alpha","k","full_ks","shared_conditional_tail_ks","complement_mp_ks","loglog_linear_rmse","erg_old_gap","erg_new_gap","erg_old_energy_gap","erg_new_energy_gap","svd_retained_energy_fraction","seconds"] if c in real]
            real[real.status=="ok"].groupby(["cohort","method"])[cols].agg(["count","mean","median"]).to_csv(a.out/"real_spectral_summary.csv")
    if not w.empty:
        w.groupby(["panel","case","m","Q","kind","upper_fraction"],dropna=False)[["hill_alpha","logsurvival_alpha"]].agg(["count","mean","std","median"]).to_csv(a.out/"tail_window_summary.csv")
    if not i.empty:
        i=i.copy();i["absolute_rank_error"]=i.rank_error.abs();i["absolute_stable_rank_error"]=i.stable_rank_error.abs()
        cols=[c for c in ["rank","absolute_rank_error","absolute_stable_rank_error","test_accuracy_delta","test_nll_delta","test_ppl_delta","energy","validation_pass"] if c in i]
        i.groupby(["cohort","method"],dropna=False)[cols].agg(["count","mean","median"]).to_csv(a.out/"functional_summary.csv")
        exact=i[i.method.isin(METHODS+VARIANTS)]
        for ref in ["MLE_KS10","Silverstein"]:
            paired(exact,["cohort"],["seed","checkpoint","layer"],["absolute_rank_error","absolute_stable_rank_error","test_nll_delta","test_ppl_delta","test_accuracy_delta"],ref,a.out,"functional_paired_"+ref,cluster="seed")
        plot_table(exact.groupby(["cohort","method"]).absolute_rank_error.mean().unstack(),a.out,"functional_rank_error","Mean absolute rank error")
    (a.out/"counts.json").write_text(json.dumps(counts,indent=2));print(json.dumps(counts),flush=True)
if __name__=="__main__":main()
