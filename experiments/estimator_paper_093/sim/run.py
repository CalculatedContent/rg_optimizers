"""Rerun paper simulations with a hash-verified WeightWatcher 0.9.3 checkout."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd
from weightwatcher import WW_powerlaw as pl, WW_sharp_mp as mp, WW_silverstein as ss, WW_fit_backends as backend
from inputs import design, make

SHA = "13301de90abbefe97aafc47989fe060d699aea3b"
METHODS = ("WW_original","MLE_KS10","Slope_MP","Silverstein")
ABLATE = ("MP_fixed_spacing","MP_free_spacing","MP_fixed_slope")


def check_code():
    for module, expected in [(pl,"d44fc97f174d13d2248d5197e5bdcc318b60c0ce"),
                             (mp,"5f0246da1fb33c9d004fffa6a1e6f47e63443665"),
                             (ss,"106fac28e9a5cf6445df6493b644f66d0cd6c2e3"),
                             (backend,"1046f64102f824cd123f1498a16d88f9ada64bfd")]:
        data=Path(module.__file__).read_bytes()
        actual=hashlib.sha1(("blob %d\0" % len(data)).encode()+data).hexdigest()
        if actual!=expected:
            raise RuntimeError(f"{module.__file__} has blob {actual}, expected {expected} at {SHA}")


# Same KS10 baseline as experiments/power_law_fit/pilot.py.
def ww_reference(lam):
    x=np.sort(lam)[::-1]; n=len(x)
    best=None
    for k in range(10,n+1):
        d=np.log(x[:k]/x[k-1]).sum()
        if d<=0:continue
        a=1+k/d
        pred=(x[:k]/x[k-1])**(1-a)
        ks=max(np.max(np.abs(pred-np.arange(1,k+1)/k)),np.max(np.abs(pred-np.arange(k)/k)))
        if best is None or ks<best["ks"]:
            best=dict(method="pareto_ks_reference",alpha=float(a),k=k,ks=float(ks),score=None,converged=True)
    return best or dict(method="pareto_ks_reference",alpha=None,k=0,score=None,converged=False)


def ks(cdf):
    f=np.clip(np.sort(cdf),0.,1.)
    n=len(f)
    return float(max(np.max(np.arange(1,n+1)/n-f), np.max(f-np.arange(n)/n)))


def evaluate(method, meta, x, labels, test, projection, mask):
    shape=(meta["m"],meta["n"])
    row=dict(meta,ww_sha=SHA,method=method,status="ok")
    t0=meta["t0"]
    u0=meta["u0"]
    a0=meta["truth"]
    start=time.monotonic()
    try:
        if method=="WW_original":
            fit=pl.WWFit(x)
            a,k,t=float(fit.alpha),len(fit.data),float(fit.xmin)
            ids=np.arange(k)
            u=t
            row["native_ks"]=float(fit.D)
        elif method=="MLE_KS10":
            fit=ww_reference(x)
            a,k=fit["alpha"],fit["k"]
            t=x[k-1]
            ids=np.arange(k)
            u=t
            row["native_ks"]=fit["ks"]
        elif method=="Silverstein":
            raw=ss.fit_silverstein(x,shape,backend="cpu")
            for field in ("init_source","init_raw","alpha_init","alpha_center","fraction_init","fraction_center",
                          "scale_init","scale_center","onset_ratio_init","onset_ratio_center",
                          "n_starts","n_valid_starts","tail_ks","tail_count","cost","alpha_spread",
                          "population_scale","population_fraction","empirical_cutoff",
                          "alpha_at_bound","fit_rank","excluded_modes","rank_deficient","rank_collapse",
                          "cdf_ks","cdf_rmse","objective","converged"):
                row[field]=raw[field]
            a,k,t=raw["alpha"],raw["k"],raw["population_onset"]
            if not raw["converged"] or raw["alpha_at_bound"] or raw["init_source"]!="sharp_mp":
                raise RuntimeError("Unexpected Silverstein default or unresolved fit")
            ids=np.arange(k)
            u=None  # This model supplies a population onset, not an MP clean-tail threshold.
            row["native_ks"]=raw["cdf_ks"]
            row["full_ks"]=raw["cdf_ks"]
        else:
            if method=="Slope_MP":
                raw=mp.fit_sharp_mp(x,shape,backend="cpu")
            else:
                geometry="effective" if method=="MP_free_spacing" else "original"
                objective="survival_slope" if method=="MP_fixed_slope" else "cdf_spacing"
                raw=mp._fit(x,shape,("sharp",geometry,"free",objective))
                if raw is None:
                    return dict(row,status="unresolved")
            ids=np.array(raw["posterior_indices"],dtype=int)
            a,k,t=raw["alpha"],len(ids),raw["tail_onset"]
            edge=raw["bulk_mean"]*(1+np.sqrt(raw["q"]))**2
            u=max(t,edge)
            row.update(edge=edge,q=raw["q"],bulk_mean=raw["bulk_mean"],tail_weight=raw["tail_weight"],
                       alpha_at_bound=raw.get("alpha_at_bound",a<=1.02001 or a>=6.49999),
                       native_ks=raw.get("tail_ks"),converged=raw["converged"],slope_rmse=raw["slope_rmse"])
            if not raw["converged"]:
                row["status"]="nonconverged"
    except ss.NoValidStarts as exc:
        return dict(row, status="boundary" if exc.diagnostics.get("alpha_at_bound") else "no_valid_start",
                    reason=str(exc), **exc.diagnostics)
    except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
        return dict(row, status="error", reason=repr(exc))

    row.update(alpha=a,k=k,onset=t,threshold=u,seconds=time.monotonic()-start)
    if k<1 or a is None or not np.isfinite(a) or a<=1:
        return dict(row,status="unresolved")
    if a0 is not None:
        row.update(alpha_error=a-a0,abs_alpha_error=abs(a-a0))
    if t0 and meta["case"]!="smooth_crossover":
        if ((meta["model"]=="covariance" and method=="Silverstein") or
                (meta["model"]=="direct_esd" and method not in ("WW_original","MLE_KS10","Silverstein"))):
            row.update(onset_ratio=t/t0,onset_ape=abs(t/t0-1))
    if labels is not None:
        tp=int(labels[ids].sum())
        row.update(true_rank=int(labels.sum()),tail_tp=tp,tail_fp=k-tp,
                   precision=tp/k,recall=tp/int(labels.sum()))
    if projection is not None:
        hit=float(projection[ids].sum())
        row.update(projector_precision=hit/k,projector_recall=hit/mask.sum() if mask.sum() else None)
    if u is not None:
        j=int(np.sum(x>=u))
        row.update(k_test=j,smallest_test=x[j-1] if j else None)
        if labels is not None:
            row["test_bulk"]=int((~labels[:j]).sum())
        if u0 is not None:
            j0=int(np.sum(x>=u0))
            row.update(k0=j0,rank_error=abs(j-j0),threshold_ape=abs(u/u0-1),
                       threshold_ratio=u/u0,observed_ape=abs(x[j-1]/u0-1) if j else None)
        if j>=10:
            row.update(mle_u=1+j/np.log(x[:j]/u).sum(),
                       mle_observed=1+j/np.log(x[:j]/x[j-1]).sum())
    row.update(erg_old_gap=mp.frobenius_erg(x,k)["ERG_gap_old"],
               erg_new_gap=mp.sharp_mp_erg(x,a,t,k)["ERG_gap"],
               selected_ks=mp.selected_tail_ks(x[ids],a))
    def predicted(z):
        if method=="Silverstein":
            return np.interp(z,raw["cdf_x"],raw["cdf"],left=0.,right=1.)
        tail=mp.tail_values(z,"sharp",a,t,1.)[0]
        if method in ("WW_original","MLE_KS10"):
            return np.searchsorted(np.sort(x[k:]),z,side="right")/len(x)+(k/len(x))*tail
        bulk=mp.mp_values(z,raw["q"],raw["bulk_mean"])[0]
        return (1-raw["tail_weight"])*bulk+raw["tail_weight"]*tail
    row["train_ks"]=ks(predicted(np.sort(x)))
    if test is not None:
        row["heldout_ks"]=ks(predicted(np.sort(test)))
        q=np.array([.8,.9,.95,.98])
        pred=predicted(np.quantile(test,q))
        row["heldout_logsurvival_rmse"]=np.sqrt(np.mean((np.log(np.maximum(1-pred,1e-12))-np.log1p(-q))**2))
    return row


def run_one(key):
    data=make(key)
    methods=METHODS+ABLATE if key[0]=="ablation" else METHODS
    results=[evaluate(m,*data) for m in methods]
    slope=results[2]
    silver=results[3]
    if silver["status"]=="ok" and silver.get("excluded_modes")==0:
        if not np.isclose(slope["alpha"],silver["init_raw"],rtol=1e-8,atol=1e-10):
            raise RuntimeError(f"Silverstein seed mismatch for {key}")
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if not (0<=args.shard<args.shards<=5820 and args.workers>=1):
        p.error("Invalid shard or worker count")
    check_code()
    jobs=design()
    if args.smoke:
        jobs=[next(k for k in jobs if k[0]==panel and k[3]==case and k[1]==64)
              for panel,case in sorted(set((k[0],k[3]) for k in jobs))]
    jobs=jobs[args.shard::args.shards]
    args.out.mkdir(parents=True,exist_ok=True)
    name="smoke" if args.smoke else "sim"
    dest=args.out/f"{name}-{args.shard:04d}-of-{args.shards:04d}.csv.gz"
    records=[]
    print(SHA, len(jobs), "spectra",flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,rows in enumerate(pool.map(run_one,jobs),1):
            records.extend(rows)
            if i%10==0:
                print(i,"of",len(jobs),"matrices",flush=True)
    d=pd.DataFrame.from_records(records)
    print(pd.crosstab(d.method,d.status),flush=True)
    if not all((d.method.eq(m)&d.status.eq("ok")).any() for m in METHODS) and len(jobs)>=10:
        raise RuntimeError("No successful estimates for one or more methods")
    d.to_csv(dest,index=False,compression="gzip")
    print(dest,flush=True)


if __name__=="__main__":
    main()
