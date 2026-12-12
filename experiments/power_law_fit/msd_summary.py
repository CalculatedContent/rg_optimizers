import sys
from pathlib import Path
import numpy as np
import pandas as pd
src,out=map(Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
files=list(src.rglob("fits.csv"))
if not files:raise RuntimeError("No result files")
d=pd.concat([pd.read_csv(f,low_memory=False).assign(artifact=f.parent.name) for f in files],ignore_index=True)
s=d[d.cohort.eq("synthetic")].copy();r=d[~d.cohort.eq("synthetic")].copy()
s["valid"]=s.alpha.notna()&s.status.eq("ok")
# Only Gaussian calibration samples, never alpha=2 or the held-out data.
cal=s[(s.split=="calibration")&(s.case=="pure_mp")&s.method.eq("msd_curve")&s.msd_signal.notna()]
cut=cal.groupby(["M","N"]).msd_signal.quantile(.95).rename("null95")
s=s.join(cut,on=["M","N"])
s["detected"]=s.valid&(s.msd_signal>s.null95)
s["calibrated"]=s.null95.notna()&s.msd_signal.notna()
s["esd_abs_error"]=(s.alpha-s.truth_alpha).abs()
s["population_abs_error"]=(s.alpha-s.truth_population_alpha).abs()
s["fraction_abs_error"]=(s.population_fraction-s.truth_population_fraction).abs()
s["scale_abs_log_error"]=(np.log(s.population_scale/s.truth_population_scale)).abs()
hold=s[s.split=="holdout"]
positive=hold[hold.truth_alpha.notna()]
p=positive.groupby(["method","case"]).agg(n=("trial","size"),coverage=("valid","mean"),mae=("esd_abs_error","mean"),detection=("detected","mean"),calibrated=("calibrated","mean"),proxy_f1=("proxy_f1","mean"),loss=("transform_loss","median"))
p.to_csv(out/"esd_alpha.csv")
hold[hold.truth_population_alpha.notna()].groupby(["method","case","M","N","truth_population_alpha"]).agg(n=("trial","size"),coverage=("valid","mean"),population_mae=("population_abs_error","mean"),fraction_mae=("fraction_abs_error","mean"),scale_log_error=("scale_abs_log_error","mean"),detection=("detected","mean"),loss=("transform_loss","median")).to_csv(out/"population_alpha.csv")
hold[hold.case.isin(["pure_mp","lognormal","spike_only","population_white"])].groupby(["method","case"]).agg(n=("trial","size"),raw_alpha_rate=("valid","mean"),detected=("detected","mean"),calibrated=("calibrated","mean")).to_csv(out/"nulls.csv")
cut.to_csv(out/"calibration.csv")
if len(r):
    r["near2"]=r.alpha.sub(2).abs()<=.1
    r["abs_gap"]=r.erg_gap.abs();r["abs_trace"]=r.trace_log_per_mode.abs()
    r["checkpoint_type"]=r.checkpoint.str.rsplit("/",n=1).str[-1]
    r["role"]=np.select([r.matrix.str.endswith(".Q"),r.matrix.str.endswith(".K")],["Q","K"],default="other")
    def agg(g):
        a=g[g.alpha.notna()];b=a[a.near2]
        return pd.Series(dict(n=len(g),valid=len(a),alpha_median=a.alpha.median(),near2=len(b),near2_rank_proxy_gap=b.abs_gap.mean(),near2_trace=b.abs_trace.mean(),transform_loss=a.transform_loss.median(),signal=a.msd_signal.median()))
    r.groupby(["cohort","checkpoint_type","control","role","method"]).apply(agg).to_csv(out/"real_summary.csv")
    r.to_csv(out/"real_fits.csv",index=False)
print("Input files",len(files),"of 78",flush=True)
print(p.round(4).to_string(),flush=True)
print("Population exponent and ESD exponent evaluated separately. No estimator winner declared.",flush=True)
if len(files)!=78:raise RuntimeError("Incomplete campaign; partial outputs retained")
