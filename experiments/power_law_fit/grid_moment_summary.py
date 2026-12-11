import sys
from pathlib import Path
import numpy as np
import pandas as pd
src,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
files=list(src.rglob("fits.csv"))
if not files:raise RuntimeError("No result files")
print("Available input result files",len(files),"of 60",flush=True)
all_data=pd.concat([pd.read_csv(p,low_memory=False).assign(artifact=p.parent.name) for p in files],ignore_index=True)
s=all_data[all_data.cohort.eq("synthetic")].copy()
r=all_data[~all_data.cohort.eq("synthetic")].copy()
s["error_abs"]=(s.alpha-s.truth_alpha).abs()
s["error_signed"]=s.alpha-s.truth_alpha
s["abs_bulk_moment"]=(s.bulk_mean_ratio-1).abs()
s["alpha_valid"]=s.alpha.notna()&s.converged.eq(True)
s["moment_ok"]=s.moment_pass.eq(True)
# Null thresholds fitted ONLY on calibration Gaussian controls, by matrix geometry and estimator.
# Alternative distributions and spike-only controls are independent specificity challenges.
cal=s[s.split.eq("calibration")&s.case.eq("pure_mp")&s.gain_mp.notna()]
thresholds=cal.groupby(["M","N","method"]).gain_mp.quantile(.95).rename("null_95")
s=s.join(thresholds,on=["M","N","method"])
s["detected"]=(s.gain_mp>s.null_95)&s.alpha_valid&(s.expected_tail_count>=8)
s["supported"]=s.detected&(s.gain_lognormal>0)
s["detected_calibrated"]=s.null_95.notna()
s["near2"]=s.alpha.sub(2).abs()<=.1
hold=s[s.split.eq("holdout")]
pos=hold[hold.truth_alpha.notna()]
neg=hold[hold.truth_alpha.isna()]
# Do not discard failures; explicitly report coverage. No winner based solely on conditional MAE.
p=pos.groupby("method").agg(n=("truth_alpha","size"),valid=("alpha_valid","mean"),mae=("error_abs","mean"),bias=("error_signed","mean"),tail_f1=("tail_f1","mean"),detected=("detected","mean"),supported=("supported","mean"),bulk_ks=("bulk_weighted_ks","median"),bulk_moment_error=("abs_bulk_moment","median"),moment_pass_rate=("moment_ok","mean"),slope_rmse=("slope_rmse","median"))
p.to_csv(out/"holdout_positive.csv")
neg.groupby(["method","case"]).agg(n=("trial","size"),detection=("detected","mean"),supported=("supported","mean"),calibrated=("detected_calibrated","mean")).to_csv(out/"holdout_negative.csv")
pos.groupby(["method","M","N","case","truth_alpha"]).agg(n=("trial","size"),mae=("error_abs","mean"),bias=("error_signed","mean"),detection=("detected","mean"),tail_f1=("tail_f1","mean")).to_csv(out/"holdout_by_condition.csv")
thresholds.to_csv(out/"calibrated_null_thresholds.csv")
if len(r):
    r["abs_erg_gap"]=r.erg_gap.abs();r["near2"]=r.alpha.sub(2).abs()<=.1
    r["abs_trace_log_per_mode"]=r.trace_log_per_mode.abs()
    r["role"]=np.where(r.matrix.str.endswith(".Q",na=False),"Q",np.where(r.matrix.str.endswith(".K",na=False),"K","other"))
    r["checkpoint_type"]=r.checkpoint.str.rsplit("/",n=1).str[-1]
    r["weight"]=r.k/r.M;r["weighted_alpha"]=r.alpha*r.weight
    k=["cohort","checkpoint_type","control","role","method"]
    def group(g):
        v=g[g.alpha.notna()];near=v[v.near2]
        return pd.Series(dict(n=len(g),valid=len(v),weighted_alpha=v.weighted_alpha.sum()/v.weight.sum() if v.weight.sum()>0 else np.nan,near2=len(near),near2_erg_gap=near.abs_erg_gap.mean(),near2_trace_log=near.abs_trace_log_per_mode.mean(),all_erg_gap=v.abs_erg_gap.mean(),bulk_ks=v.bulk_weighted_ks.median(),slope_rmse=v.slope_rmse.median()))
    r.groupby(k).apply(group).to_csv(out/"real_groups.csv")
    r[r.near2&r.control.eq("original")].to_csv(out/"real_near2.csv",index=False)
print("HOLDOUT POSITIVE (raw estimates; no winner declared)",flush=True)
print(p.sort_values("mae").head(15).round(4).to_string(),flush=True)
print("Result files",len(files),flush=True)
if len(files)!=60:raise RuntimeError("Incomplete grid; partial tables preserved")
