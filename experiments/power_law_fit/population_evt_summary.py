import sys,ast
from pathlib import Path
import numpy as np
import pandas as pd
src,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
files=list(src.rglob("fits.csv"))
if not files:raise RuntimeError("No results")
d=pd.concat([pd.read_csv(f,low_memory=False).assign(artifact=f.parent.name) for f in files],ignore_index=True)
s=d[d.cohort.eq("synthetic")].copy();r=d[~d.cohort.eq("synthetic")].copy()
s["usable"]=s.alpha.notna()&s.status.eq("ok")
s["abs_error"]=(s.alpha-s.truth_alpha).abs()
s["pop_abs_error"]=(s.population_alpha-s.truth_population_alpha).abs()
s["raw_esd_on_population_error"]=(s.alpha-s.truth_population_alpha).abs()
s["abs_bulk_error"]=(s.bulk_mean_ratio-1).abs()
cal=s[s.split.eq("calibration")&s.case.eq("pure_mp")&s.gain_mp.notna()]
threshold=cal.groupby(["M","N","method"]).gain_mp.quantile(.95).rename("null95")
s=s.join(threshold,on=["M","N","method"]);s["detected"]=s.usable&(s.gain_mp>s.null95)&(s.k>=8);s["calibrated"]=s.null95.notna()
h=s[s.split.eq("holdout")];p=h[h.truth_alpha.notna()]
# Population-derived exponents are marked as proxy; do not rank as ESD estimates.
p.groupby(["method","case"]).agg(n=("trial","size"),coverage=("usable","mean"),mae=("abs_error","mean"),f1=("tail_f1","mean"),detection=("detected","mean"),calibrated=("calibrated","mean"),bulk_ks=("bulk_ks","median")).to_csv(out/"esd_by_case.csv")
p.groupby("method").agg(n=("trial","size"),coverage=("usable","mean"),mae=("abs_error","mean"),f1=("tail_f1","mean"),detection=("detected","mean")).to_csv(out/"esd_overall.csv")
h[h.truth_population_alpha.notna()].groupby(["method","case","M","N","truth_population_alpha"]).agg(n=("trial","size"),coverage=("usable","mean"),pop_mae=("pop_abs_error","mean"),alpha_as_population_mae=("raw_esd_on_population_error","mean"),inverse_loss=("inverse_loss","median")).to_csv(out/"population_by_case.csv")
h[h.case.isin(["pure_mp","lognormal","spike_only","nonpareto_population"])].groupby(["method","case"]).agg(n=("trial","size"),raw_alpha_rate=("usable","mean"),detection=("detected","mean"),calibrated=("calibrated","mean")).to_csv(out/"negative.csv")
two=h[h.case.eq("two_sided_population")&h.method.eq("two_sided_covariance")].copy()
two["unordered_pair_mae"]=np.minimum((two.alpha_A-two.truth_A).abs()+(two.alpha_B-two.truth_B).abs(),(two.alpha_B-two.truth_A).abs()+(two.alpha_A-two.truth_B).abs())/2
two.to_csv(out/"two_sided_unidentified.csv",index=False)
threshold.to_csv(out/"null_threshold.csv")
if len(r):
    r["near2"]=r.alpha.sub(2).abs()<=.1;r["abs_gap"]=r.erg_gap.abs();r["abs_trace"]=r.trace_log_per_mode.abs()
    r["role"]=np.select([r.matrix.str.endswith(".Q"),r.matrix.str.endswith(".K")],["Q","K"],default="other")
    r["checkpoint_type"]=r.checkpoint.str.rsplit("/",n=1).str[-1]
    def agg(g):
        v=g[g.alpha.notna()];b=v[v.near2]
        w=v.k/v.M
        return pd.Series(dict(n=len(g),alpha_coverage=len(v)/len(g),alpha_kM=(v.alpha*w).sum()/w.sum() if w.sum()>0 else np.nan,near2=len(b),near2_gap=b.abs_gap.mean(),near2_trace=b.abs_trace.mean(),bulk_ks=v.bulk_ks.median(),inverse_loss=v.inverse_loss.median()))
    r.groupby(["method","cohort","checkpoint_type","role","control"]).apply(agg).to_csv(out/"real_summary.csv")
    r[r.near2&r.control.eq("original")].to_csv(out/"real_near2.csv",index=False)
d.groupby(["method","status"]).size().to_csv(out/"status_counts.csv")
print("Inputs",len(files),"of 78",flush=True)
print(pd.read_csv(out/"esd_overall.csv").round(4).to_string(index=False),flush=True)
if len(files)!=78:raise RuntimeError("Incomplete run; partial outputs preserved")
