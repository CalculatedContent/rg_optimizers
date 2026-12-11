#!/usr/bin/env python3
"""Original analytical MSD methods, evaluated separately from additive mixtures."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import distinct
import weightwatcher_msd as msd
from grid import full_erg
from pilot import ww_reference

METHODS=("msd_curve","msd_filter4","msd_curve_R20","msd_curve_R100","pareto_ks")
def finite_or_none(x):
    return float(x) if np.isfinite(x) else None
def fit_all(lam,shape,z=None,truth=None):
    x=np.sort(np.asarray(lam,dtype=float))[::-1]
    m,n=sorted(shape)
    base=dict(M=m,N=n,near_zero=int(np.sum(x<=max(x[0],1e-300)*1e-12)))
    if len(x)!=m or m<16 or not np.isfinite(x).all() or x[0]<=0 or base["near_zero"]:
        return [dict(base,method=j,alpha=None,status="unsupported_rank") for j in METHODS]
    # Retain the archive's true geometric ratio and fixed soft-rank/filter
    # convention. c=M/N, the inverse of WeightWatcher's Q.
    # MSD removes the MP factor multiplicatively; its population scale is
    # not the fitted mean of an additive observed bulk.
    try:
        row,curves=msd.analyze_esd(x,n,m)
    except (ValueError,RuntimeError,ArithmeticError) as e:
        return [dict(base,method=j,alpha=None,status="error",error=str(e)) for j in METHODS]
    D=curves["D"];q=curves["q"]
    signal=float(np.sqrt(np.sum(q*D*D)))
    common=dict(base,msd_signal=signal,msd_fit_status=row["msd_fit_status"],
        population_fraction=float(row["msd_fraction"]),population_scale=float(row["msd_scale"]),
        transform_loss=float(row["msd_loss"]),shape_negative=float(row["msd_D_negative"]),
        shape_reversal=float(row["msd_qD_reversal"]),
        trace2_fitted_reference=float(row["msd_trace_2"]),
        tracefit_fitted_reference=float(row["msd_trace_fit"]),
        D50=float(row["msd_D50"]),D12=float(row["msd_D12"]))
    result=[]
    for method,col in (("msd_curve","msd_alpha_curve"),("msd_filter4","msd_alpha4"),
            ("msd_curve_R20","msd_alpha_R20"),("msd_curve_R100","msd_alpha_R100")):
        a=finite_or_none(row[col])
        # A population fraction is NOT a directly observed retained rank.
        # Use it only for a separately labeled candidate SVD intervention.
        k=int(np.clip(round(row["msd_fraction"]*m),1,m))
        if method in ("msd_curve_R20","msd_curve_R100"):
            fit=msd.fit_spectra(x,m/n,R=20. if method.endswith("20") else 100.)[0]
            k=int(np.clip(round(fit[1]*m),1,m))
            details=dict(population_fraction=float(fit[1]),population_scale=float(fit[2]),transform_loss=float(fit[3]))
        else:details={}
        indices=list(range(k))
        rec=dict(common,method=method,alpha=a,status="ok" if a is not None else "unresolved",
                 k=k,rank_convention="population_fraction_proxy",**{})
        rec.update(details);rec.update(full_erg(x,k,indices))
        # For multiplicative models a latent rank is not an observed mode label.
        if truth is not None:
            t=np.asarray(truth)[np.argsort(lam)[::-1]]==1
            sel=np.arange(m)<k
            tp=int(np.sum(t&sel));fp=int(np.sum(~t&sel));fn=int(np.sum(t&~sel))
            rec.update(truth_k=int(t.sum()),proxy_f1=2*tp/max(2*tp+fp+fn,1))
        result.append(rec)
    ref=ww_reference(x)
    k=ref["k"]
    rec=dict(base,method="pareto_ks",alpha=finite_or_none(ref["alpha"]) if ref["alpha"] is not None else None,
             k=k,status="ok" if ref["alpha"] is not None else "unresolved",rank_convention="observed_tail")
    rec.update(full_erg(x,k,list(range(k))))
    result.append(rec)
    return result

def population(a,rows):
    # Independent true covariance model: bulk population variance exactly 1.
    # Randomly choose elevated modes, not select top observed sample eigenvalues.
    m,n=a.shape
    for split,seed in (("calibration",a.seed+200000),("holdout",a.seed+300000)):
        rng=np.random.default_rng(seed)
        for frac in (0.,.1,.25,.7,1.):
            for alpha in ((None,) if frac==0 else (1.4,1.7,1.95,2.,2.05,2.3,3.,4.)):
                for trial in range(a.reps):
                    k=round(frac*m)
                    pop=np.ones(m)
                    if k:pop[:k]=1+rng.pareto(alpha-1,size=k)
                    scale=float(np.exp(rng.uniform(-2,2)))
                    G=rng.normal(size=(m,n))/np.sqrt(n)
                    lam=np.linalg.svd(np.sqrt(scale*pop)[:,None]*G,compute_uv=False)**2
                    meta=dict(cohort="synthetic",case="population_white" if not k else "population_pareto",
                        split=split,trial=trial,seed=seed,truth_alpha=None,
                        truth_population_alpha=alpha,truth_population_fraction=frac,truth_population_scale=scale)
                    rows.extend(dict(meta,**r) for r in fit_all(lam,(m,n)))
        print("population",split,len(rows),flush=True)
def smoke():
    rng=np.random.default_rng(14)
    for m,n in ((32,32),(32,64)):
        G=rng.normal(size=(m,n))/np.sqrt(n)
        lam=np.linalg.svd(G,compute_uv=False)**2
        rec=fit_all(lam,(m,n))
        assert len(rec)==5 and rec[0]["status"]=="ok"
        assert rec[0]["msd_signal"]>=0
        x=lam.copy();x[-1]=0
        assert fit_all(x,(m,n))[0]["status"]=="unsupported_rank"
        a=fit_all(lam*13,(m,n))[0]
        assert abs(a["alpha"]-rec[0]["alpha"])<1e-8
    print("Archived MSD source passed smoke checks",flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--shape",nargs=2,type=int);p.add_argument("--case",default="nulls")
    p.add_argument("--reps",type=int,default=6);p.add_argument("--seed",type=int,default=43121)
    p.add_argument("--inputs",type=Path);p.add_argument("--cohort",default="unknown")
    p.add_argument("--out",type=Path);p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.smoke:smoke();return
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    # Reuse frozen generators including their RNG draw order. This is a
    # paired, identical-spectrum comparison with the distinct campaign.
    distinct.fit_all=fit_all
    if a.shape and a.case=="population":population(a,rows)
    elif a.shape:distinct.synthetic(a,rows)
    else:distinct.real(a,rows)
    with (a.out/"fits.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader();w.writerows(rows)
    print("COMPLETED",len(rows),"records",flush=True)
if __name__=="__main__":main()
