"""Coverage-aware report. Paired differences, no layer-level pseudo-replication."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run import erg_at,write,save_csv
def read(root,name):
    rows=[]
    for f in sorted(root.rglob(name+".jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():rows.append(dict(json.loads(line),artifact=f.parent.name))
    return pd.DataFrame(rows)
def export(df,out,name):
    if not df.empty:df.to_csv(out/(name+".csv"),index=False)
def seed_of(x):
    import re
    m=re.search(r"seed_(\d+)",str(x))
    return int(m.group(1)) if m else None
def ci(d,seed=55123):
    d=np.asarray(d,dtype=float);d=d[np.isfinite(d)]
    if not len(d):return (None,None,None,0)
    rng=np.random.default_rng(seed);bs=d[rng.integers(len(d),size=(2000,len(d)))].mean(axis=1)
    return float(d.mean()),float(np.quantile(bs,.025)),float(np.quantile(bs,.975)),len(d)
def paired(df,group,idcols,metric,ref,outname,out,cluster=None):
    if df.empty or metric not in df:return
    rows=[]
    for key,g in df.groupby(group,dropna=False):
        p=g.pivot_table(index=idcols,columns="method",values=metric,aggfunc="mean")
        if ref not in p:continue
        for method in p:
            if method==ref:continue
            diff=(p[method]-p[ref]).dropna()
            if cluster and len(diff):diff=diff.groupby(level=cluster).mean()
            v,l,h,n=ci(diff)
            labels=key if isinstance(key,tuple) else (key,)
            rows.append(dict(zip(group,labels),method=method,reference=ref,metric=metric,paired_mean_delta=v,ci95_low=l,ci95_high=h,independent_units=n))
    export(pd.DataFrame(rows),out,outname)
def independent(root,out):
    f=read(root,"erg_calibration")
    if f.empty:return
    f["scale"]=f.lambda_desc.map(np.mean)
    f["ratio"]=f.apply(lambda r:np.exp(np.mean(np.log(np.array(r.lambda_desc[:int(r.stable)]))))/r.scale if r.stable>0 else np.nan,axis=1)
    train=f[f.seed.isin([0,1])]
    test=f[f.seed.isin([2,3,4])]
    mult=train.groupby("layer").ratio.median().to_dict()
    rows=[]
    for _,r in test.iterrows():
        x=np.array(r.lambda_desc);k=int(r.stable)
        if r.layer not in mult or k==0:continue
        for name,g in [("old_arithmetic",x.mean()),("heldout_calibrated",x.mean()*mult[r.layer])]:
            v=erg_at(x,g,k)
            rows.append(dict(cohort=r.cohort,checkpoint=r.checkpoint,layer=r.layer,seed=r.seed,gauge=name,gauge_value=g,calibration_multiplier=mult[r.layer],functional_stable_rank=k,**v))
    df=pd.DataFrame(rows);export(df,out,"independent_erg_heldout")
    export(pd.DataFrame([dict(layer=k,multiplier=v,calibration_rows=int((train.layer==k).sum())) for k,v in mult.items()]),out,"independent_erg_calibration")
def main():
    p=argparse.ArgumentParser();p.add_argument("inputs",type=Path);p.add_argument("out",type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    f=read(a.inputs,"fits");i=read(a.inputs,"interventions");r=read(a.inputs,"rank_sweep");b=read(a.inputs,"baselines")
    for name,x in [("fits",f),("interventions",i),("rank_sweep",r),("baselines",b)]:export(x,a.out,name)
    if not f.empty:
        v=f.variant if "variant" in f else pd.Series(index=f.index,dtype=object)
        main=f[v.isna()|(v=="original")].copy()
        main["panel"]=main.get("panel",pd.Series(index=main.index,dtype=object)).fillna("setol")
        main.groupby(["panel","method","status"],dropna=False).size().rename("n").to_csv(a.out/"fit_coverage.csv")
        valid=main[main.status=="ok"].copy()
        if "abs_alpha_error" in valid:
            z=valid[valid.abs_alpha_error.notna()].copy()
            if not z.empty:
                z.groupby(["panel","target","case","m","Q","method"],dropna=False).abs_alpha_error.agg(["count","mean","std","median"]).to_csv(a.out/"alpha_error.csv")
                paired(z[z.target=="esd"],["panel","case","m","Q"],["matrix_id"],"abs_alpha_error","MLE_KS10","paired_esd_error",a.out)
                plot=z[(z.panel=="scaling")&(z.target=="esd")].groupby(["m","Q","case","method"]).abs_alpha_error.mean().unstack()
                if not plot.empty:
                    ax=plot.plot(kind="bar",figsize=(13,5));ax.set_ylabel("Mean absolute ESD exponent error");ax.grid(axis="y",alpha=.25);plt.tight_layout();plt.savefig(a.out/"scaling.pdf");plt.close()
        if "variant" in f:export(f[f.variant=="bootstrap_summary"],a.out,"bootstrap_summary")
        if "erg_old_gap" in valid:
            valid["abs_old"]=valid.erg_old_gap.abs();valid["abs_new"]=valid.erg_new_gap.abs()
            valid.groupby(["panel","method"])[["abs_old","abs_new"]].agg(["count","mean","median"]).to_csv(a.out/"erg_summary.csv")
    if not i.empty:
        i["seed"]=i.checkpoint.map(seed_of);i["absolute_rank_error"]=i.rank_error.abs()
        i.groupby(["cohort","layer","method"])[["rank","absolute_rank_error","test_nll_delta","test_accuracy_delta","energy"]].agg(["count","mean"]).to_csv(a.out/"functional_summary.csv")
        for metric in ["absolute_rank_error","test_nll_delta","test_accuracy_delta"]:
            paired(i,["cohort"],["seed","checkpoint","layer"],metric,"MLE_KS10","functional_paired_"+metric,a.out,cluster="seed")
    if not r.empty:
        for cohort,g in r.groupby("cohort"):
            fig,ax=plt.subplots(figsize=(8,4))
            for (_,layer),gg in g.groupby(["checkpoint","layer"]):
                gg=gg.sort_values("rank");ax.plot(gg["rank"],gg["nll_delta"],alpha=.35)
            ax.axhline(.01,ls="--");ax.set_xlabel("Retained SVD rank");ax.set_ylabel("Validation NLL increase");ax.set_title(cohort);fig.tight_layout();fig.savefig(a.out/(cohort+"-rank-sweeps.pdf"));plt.close(fig)
    independent(a.inputs,a.out)
    counts=dict(fit_records=len(f),rank_records=len(r),interventions=len(i),baseline_records=len(b),artifacts=sorted({p.name for p in a.inputs.iterdir() if p.is_dir()}))
    (a.out/"counts.json").write_text(json.dumps(counts,indent=2));print(json.dumps(counts),flush=True)
if __name__=="__main__":main()
