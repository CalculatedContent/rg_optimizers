import sys
from pathlib import Path
import numpy as np
import pandas as pd
src,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
files=list(src.rglob("fits.csv"))
if not files:raise RuntimeError("No fit records")
d=pd.concat([pd.read_csv(p,low_memory=False).assign(artifact=p.parent.name) for p in files],ignore_index=True)
s=d[d.cohort.eq("synthetic")].copy();r=d[~d.cohort.eq("synthetic")].copy()
s["abs_error"]=(s.alpha-s.truth_alpha).abs();s["signed_error"]=s.alpha-s.truth_alpha
s["usable"]=s.alpha.notna()&s.status.eq("ok")
s["abs_bulk_error"]=(s.bulk_mean_ratio-1).abs()
cal=s[s.split.eq("calibration")&s.case.eq("pure_mp")&s.gain_mp.notna()]
threshold=cal.groupby(["method","M","N"]).gain_mp.quantile(.95).rename("null95")
s=s.join(threshold,on=["method","M","N"])
s["detected"]=s.usable&(s.gain_mp>s.null95)&(s.k>=8)
s["calibrated"]=s.null95.notna()
# An uncalibrated abstaining method is not called a confirmed negative.
hold=s[s.split.eq("holdout")]
pos=hold[hold.truth_alpha.notna()];neg=hold[hold.case.isin(["pure_mp","lognormal","spike_only"])]
a=pos.groupby("method").agg(n=("trial","size"),coverage=("usable","mean"),mae=("abs_error","mean"),bias=("signed_error","mean"),f1=("tail_f1","mean"),detection=("detected","mean"),calibrated=("calibrated","mean"),bulk_ks=("bulk_ks","median"),bulk_moment_error=("abs_bulk_error","median"))
a.to_csv(out/"positive.csv")
pos.groupby(["method","case","truth_alpha","M","N"]).agg(n=("trial","size"),coverage=("usable","mean"),mae=("abs_error","mean"),f1=("tail_f1","mean")).to_csv(out/"positive_by_case.csv")
neg.groupby(["method","case"]).agg(n=("trial","size"),raw_alpha_rate=("usable","mean"),detection=("detected","mean"),calibrated=("calibrated","mean")).to_csv(out/"negative.csv")
p=hold[hold.truth_population_alpha.notna()].copy();p["pop_error"]=(p.alpha_population-p.truth_population_alpha).abs();p.groupby(["method","M","N"]).pop_error.agg(["count","mean"]).to_csv(out/"population_exponent.csv")
threshold.to_csv(out/"calibration.csv")
if len(r):
    r["near2"]=r.alpha.sub(2).abs()<=.1;r["abs_gap"]=r.erg_gap.abs();r["abs_trace"]=r.trace_log_per_mode.abs()
    r["role"]=np.select([r.matrix.str.endswith(".Q"),r.matrix.str.endswith(".K")],["Q","K"],default="other")
    r["checkpoint_type"]=r.checkpoint.str.rsplit("/",n=1).str[-1]
    r["w"]=r.k/r.M;r["wa"]=r.w*r.alpha
    def group(g):
        n=g[g.near2];v=g[g.alpha.notna()]
        return pd.Series(dict(n=len(g),coverage=len(v)/len(g),alpha_weighted=v.wa.sum()/v.w.sum() if v.w.sum()>0 else np.nan,near2=len(n),near2_gap=n.abs_gap.mean(),near2_trace=n.abs_trace.mean(),bulk_ks=v.bulk_ks.median(),bulk_moment_error=(v.bulk_mean_ratio-1).abs().median()))
    r.groupby(["cohort","control","checkpoint_type","role","method"]).apply(group).to_csv(out/"real.csv")
    r[r.near2&r.control.eq("original")].to_csv(out/"real_near2.csv",index=False)
print("Inputs",len(files),"of 72")
print(a.sort_values("mae").round(4).to_string())
print("No estimator selected until null and functional gates pass.")
if len(files)!=72:raise RuntimeError("Incomplete result set; partial tables retained")
