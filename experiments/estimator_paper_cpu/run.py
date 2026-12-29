"""Paired CPU experiments for the estimator paper."""
import argparse, hashlib, itertools, json, math, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"power_law_fit"))
import grid
from pilot import ww_reference
from benchmark_diagnostics import (cdf_ks, spectral_selection_metrics,
    vector_entropy_profile, vector_entropy_metrics, tail_classification_metrics)
from weightwatcher.WW_sharp_mp import fit_sharp_mp, frobenius_erg, sharp_mp_erg, selected_tail_ks
from weightwatcher.WW_silverstein import fit_silverstein
from weightwatcher.WW_powerlaw import WWFit

METHODS=("MLE_KS10","WW_original","Slope_MP","Silverstein")
ABLAT=("MP_fixed_spacing","MP_free_spacing","MP_fixed_slope")
SEED=20261214
def rng_for(*key):
    s=int.from_bytes(hashlib.sha256(repr((SEED,)+key).encode()).digest()[:8],"little")
    return np.random.default_rng(s)
def clean(v):
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not math.isfinite(v):return None
    if isinstance(v,dict):return {k:clean(w) for k,w in v.items()}
    if isinstance(v,(list,tuple,np.ndarray)):return [clean(w) for w in v]
    return v
def write(path,row):
    with path.open("a") as f:f.write(json.dumps(clean(row),allow_nan=False)+"\n")
def save_csv(path):
    if path.exists():
        pd.read_json(path,lines=True).to_csv(path.with_suffix(".csv"),index=False)
def mp_draw(rng,k,q,mu=1.):
    z,F=grid.mp_table(q)
    return mu*np.interp(rng.random(k),F,z)
def mixture(rng,m,n,alpha,case,pi=.25,q=None,mu=1.,onset=None):
    q=m/n if q is None else q
    k=int(round(m*pi));edge=mu*(1+np.sqrt(q))**2
    t=onset if onset is not None else edge*(1.35 if case=="separated" else .25)
    bulk=mp_draw(rng,m-k,q,mu)
    if case=="finite":
        tail=t*(1-rng.random(k)*(1-40**(1-alpha)))**(1/(1-alpha))
    else:tail=t*(1+rng.pareto(alpha-1,k))
    x=np.r_[bulk,tail];labels=np.r_[np.zeros(m-k,int),np.ones(k,int)]
    ids=np.argsort(x)[::-1]
    return x[ids],labels[ids],t
def haar(rng,n,k):
    return np.linalg.qr(rng.normal(size=(n,k)),mode="reduced")[0]
def mechanism(rng,m,n,case,a):
    W=rng.normal(size=(m,n))/np.sqrt(n);k=max(8,m//4)
    pop=None;sig=None
    if case=="additive":
        s=np.sqrt(2*(1+rng.pareto(a-1,k)))
        W+=(haar(rng,m,k)*s)@haar(rng,n,k).T
        sig=a
    elif case in ("covariance","two_sided"):
        tau=np.r_[np.ones(m-k),2*(1+rng.pareto(a-1,k))]
        W=np.sqrt(tau)[:,None]*W
        if case=="two_sided":
            t=np.r_[np.ones(n-n//4),2*(1+rng.pareto(a-1,n//4))]
            W=W*np.sqrt(t)[None,:]
        else:pop=a
    elif case=="lognormal_covariance":
        W=np.exp(rng.normal(0,.6,m))[:,None]*W
    elif case=="spike":
        W+=10*haar(rng,m,1)@haar(rng,n,1).T
    U,s,V=np.linalg.svd(W,full_matrices=False)
    return s*s,vector_entropy_profile(U,V),pop,sig
def ks_tail(x,a):
    return float(selected_tail_ks(x,a)) if len(x)>1 else None
def fit(method,x,shape,omit=0):
    x=np.sort(np.asarray(x,float))[::-1]; y=x[omit:]
    if min(y)<=0:raise ValueError("nonpositive modes")
    if method=="MLE_KS10":
        r=ww_reference(y);k=int(r["k"])
        if k<2:raise ValueError("MLE unresolved")
        return dict(alpha=r["alpha"],k=k,ids=list(range(omit,omit+k)),onset=float(y[k-1]),converged=True,target="esd",native_ks=r["ks"])
    if method=="WW_original":
        f=WWFit(y);k=len(f.data)
        return dict(alpha=float(f.alpha),k=k,ids=list(range(omit,omit+k)),onset=float(f.xmin),converged=True,target="esd",native_ks=float(f.D))
    if method=="Silverstein":
        r=fit_silverstein(x,shape,omit_top=omit,backend="cpu");k=r["k"]
        return dict(alpha=r["alpha"],k=k,ids=list(range(omit,omit+k)),onset=r["population_onset"],empirical_cutoff=r["empirical_cutoff"],converged=r["converged"],target="population",native_ks=r["cdf_ks"],full_ks=r["cdf_ks"],population_fraction=r["population_fraction"],population_scale=r["population_scale"],q=r["q"],alpha_at_bound=r["alpha_at_bound"])
    if method=="Slope_MP":
        r=fit_sharp_mp(x,shape,omit_top=omit,backend="cpu")
        ids=r["posterior_indices"]
    else:
        geo="effective" if method=="MP_free_spacing" else "original"
        objective="survival_slope" if method=="MP_fixed_slope" else "cdf_spacing"
        r=grid.fit(y,(len(y),max(shape)),("sharp",geo,"free",objective))
        if r is None:raise ValueError("ablation unresolved")
        ids=[int(i)+omit for i in r["posterior_indices"]]
    mc,_=grid.mp_values(y,r["q"],r["bulk_mean"])
    tc,_=grid.tail_values(y,"sharp",r["alpha"],r["tail_onset"],1.)
    full=(1-r["tail_weight"])*mc+r["tail_weight"]*tc
    return dict(alpha=r["alpha"],k=len(ids),ids=ids,onset=r["tail_onset"],converged=r["converged"],target="esd",native_ks=r.get("tail_ks"),full_ks=cdf_ks(full),bulk_weighted_ks=r.get("bulk_weighted_ks"),q=r["q"],bulk_mean=r["bulk_mean"],tail_fraction=r["tail_weight"],slope_rmse=r["slope_rmse"],alpha_at_bound=bool(r["alpha"]<=1.02001 or r["alpha"]>=6.49999))
def erg_at(x,g,k):
    if not np.isfinite(g) or g<=0 or k<=0:return {}
    t=np.cumsum(np.log(x/g));t[np.abs(t)<1e-9]=0.
    hit=np.flatnonzero((t[:-1]>=0)&(t[1:]<0))
    rank=int(hit[0]+2) if len(hit) else None
    return dict(rank=rank,gap=rank-k if rank is not None else None,trace=float(t[k-1]/k))
def metrics(x,shape,r,truth=None,entropy=None,true_g=None,omit=0):
    k=r["k"];ids=r["ids"];a=r["alpha"];t=r["onset"]
    row=dict(r);x=np.asarray(x)
    if k<1 or not np.isfinite(a) or a<=1:return dict(row,status="unresolved")
    row["status"]="ok" if r["converged"] else "nonconverged"
    row.update(spectral_selection_metrics(x,ids))
    if entropy is not None:row.update(vector_entropy_metrics(entropy,ids))
    if truth is not None:row.update(tail_classification_metrics(truth,ids))
    selected=np.sort(x[ids]); row["shared_conditional_tail_ks"]=ks_tail(selected,a)
    if k>2:
        yy=np.log((np.arange(k)+.5)/k);xx=np.log(selected[::-1])
        if np.ptp(xx)>0:
            fitline=np.polyval(np.polyfit(xx,yy,1),xx)
            row["loglog_linear_rmse"]=float(np.sqrt(np.mean((yy-fitline)**2)))
            row["loglog_fitted_alpha"]=float(1-np.polyfit(xx,yy,1)[0])
    rest=np.delete(x[omit:],np.asarray(ids,dtype=int)-omit)
    if len(rest)>1:
        F,_=grid.mp_values(rest,r.get("q",min(shape)/max(shape)),r.get("bulk_mean",float(rest.mean())))
        row["complement_mp_ks"]=cdf_ks(F)
    old=frobenius_erg(x,k+omit);new=sharp_mp_erg(x,a,t,k,omit_top=omit)
    row.update(erg_old_rank=old["num_ERG_spikes_old"],erg_old_gap=old["ERG_gap_old"],erg_new_rank=new["num_ERG_spikes"],erg_new_gap=new["ERG_gap"])
    for name,g in [("old",float(x.mean())),("new",float(t*np.exp(1/(a-1))))]:
        row[name+"_selected_trace_log_per_mode"]=float(np.mean(np.log(selected/g)))
        rank=row["erg_"+name+"_rank"]
        if np.isfinite(rank):row["erg_"+name+"_energy_gap"]=float((x[:int(rank)].sum()-x[ids].sum()-(x[:omit].sum() if omit else 0))/x.sum())
    if r["target"]=="population" and k:
        row.update({"empirical_gauge_"+key:v for key,v in erg_at(x,r["empirical_cutoff"]*np.exp(1/(a-1)),k+omit).items()})
    if true_g is not None:
        row.update({"independent_truth_gauge_"+key:v for key,v in erg_at(x,true_g,k+omit).items()})
    return row
def evaluate(x,shape,method,meta,truth=None,entropy=None,true_g=None,omit=0):
    start=time.monotonic()
    try:
        r=metrics(x,shape,fit(method,x,shape,omit),truth,entropy,true_g,omit)
        target=meta.get("truth_"+r["target"]+"_alpha")
        if target is not None:r["alpha_error"]=r["alpha"]-target;r["abs_alpha_error"]=abs(r["alpha_error"])
    except Exception as e:r={"status":"error","error":repr(e)}
    return dict(meta,method=method,omit_top=omit,seconds=time.monotonic()-start,**r)
def run_scaling(args,path,ablation=False):
    ms=[64,256,1024] if not args.full else [64,128,256,512,1024,2048,4096]
    qs=[1,4] if not args.full else [1,1.25,1.5,2,4,8]
    alphas=[1.8,2.,2.5] if not args.full else [1.5,1.8,2.,2.2,2.5,3.,4.]
    if ablation:ms=[64,256];qs=[1,4];alphas=[1.8,2.5]
    if args.smoke:ms=[64];qs=[1];alphas=[2.]
    methods=METHODS+ABLAT if ablation else METHODS
    for m,Q,a,case,i in itertools.product(ms,qs,alphas,["overlap","separated"],range(args.reps)):
        n=round(m*Q);key=(m,n,a,case,i);x,truth,t=mixture(rng_for("scale",*key),m,n,a,case)
        meta=dict(panel=args.panel,matrix_id=str(key),m=m,n=n,Q=Q,case=case,rep=i,truth_esd_alpha=a,true_rank=int(truth.sum()),generator="iid_spectral_mixture")
        for method in methods:write(path,evaluate(x,(m,n),method,meta,truth,true_g=t*np.exp(1/(a-1))))
        print("finished",args.panel,key,flush=True)
def run_mechanisms(args,path):
    shapes=[(64,64),(128,256)] if not args.smoke else [(64,64)]
    cases=["gaussian","additive","covariance","two_sided","lognormal_covariance","spike","finite"]
    if args.smoke:cases=["gaussian","covariance"]
    for (m,n),case,a,i in itertools.product(shapes,cases,[1.8,2.5],range(args.reps)):
        if case in ("gaussian","lognormal_covariance","spike") and a!=1.8:continue
        key=(m,n,case,a,i);rng=rng_for("mechanisms",*key);truth=ent=pop=sig=None
        if case=="finite":x,truth,t=mixture(rng,m,n,a,case)
        else:x,ent,pop,sig=mechanism(rng,m,n,case,a)
        meta=dict(panel=args.panel,matrix_id=str(key),m=m,n=n,Q=n/m,case=case,rep=i,truth_esd_alpha=a if case=="finite" else None,truth_population_alpha=pop,truth_signal_alpha=sig,generator="finite_matrix" if case!="finite" else "finite_spectral_mixture")
        for method in METHODS:write(path,evaluate(x,(m,n),method,meta,truth,ent))
        print("finished",args.panel,key,flush=True)
def bootstrap_sample(rng,x,r,method,shape):
    m,n=shape;a=r["alpha"];k=r["k"]
    if k<2:raise ValueError("too few modes")
    if method=="Silverstein":
        f=r["population_fraction"];scale=r["population_scale"];t=r["onset"]
        # Independent finite-matrix draw from fitted discrete population.
        u=(np.arange(40)+.5)/40
        atoms=np.r_[scale,t*(1-u)**(-1/(a-1))]
        w=np.r_[1-f,np.full(40,f/40)]
        tau=rng.choice(atoms,m,p=w)
        W=np.sqrt(tau)[:,None]*rng.normal(size=(m,n))/np.sqrt(n)
        return np.linalg.svd(W,compute_uv=False)**2
    if method=="Slope_MP":
        f=r["tail_fraction"];kt=rng.binomial(m,f)
        return np.r_[mp_draw(rng,m-kt,r["q"],r["bulk_mean"]),r["onset"]*(1+rng.pareto(a-1,kt))]
    kt=rng.binomial(m,k/m);bulk=x[k:]
    if len(bulk)==0:kt=m
    return np.r_[rng.choice(bulk,m-kt,replace=True) if m-kt else [],r["onset"]*(1+rng.pareto(a-1,kt))]
def statistic(row,method):
    return row.get("native_ks") if method.startswith("MLE") or method=="WW_original" else row.get("full_ks")
def run_stability(args,path):
    for m,n,case,a in itertools.product([64,128] if not args.smoke else [64],[128],["overlap","separated"],[1.8,2.5] if not args.smoke else [2.]):
        key=(m,n,case,a);x,truth,t=mixture(rng_for("stability",*key),m,n,a,case)
        meta=dict(panel=args.panel,matrix_id=str(key),m=m,n=n,Q=n/m,case=case,truth_esd_alpha=a,generator="iid_spectral_mixture")
        for method in METHODS:
            r=evaluate(x,(m,n),method,meta,truth)
            write(path,dict(r,variant="original"))
            write(path,dict(evaluate(x,(m,n),method,meta,truth,omit=1),variant="omit_top"))
            rng=rng_for("perturb",*key)
            z=x*np.exp(rng.normal(0,.01,m));order=np.argsort(z)[::-1];z=z[order]
            write(path,dict(evaluate(z,(m,n),method,meta,truth[order]),variant="perturb_log_1pct"))
            if r["status"]!="ok" or statistic(r,method) is None:continue
            values=[];alphas=[]
            for b in range(args.bootstrap):
                try:
                    z=np.sort(bootstrap_sample(rng_for("bootstrap",*key,method,b),x,r,method,(m,n)))[::-1]
                    br=evaluate(z,(m,n),method,{})
                    d=statistic(br,method)
                    if br["status"]=="ok" and d is not None and np.isfinite(d):
                        values.append(d);alphas.append(br["alpha"])
                    write(path,dict(meta,method=method,variant="bootstrap_draw",draw=b,fit_status=br["status"],fit_error=br.get("error"),bootstrap_stat=d,alpha=br.get("alpha")))
                except Exception as e:write(path,dict(meta,method=method,variant="bootstrap_draw",draw=b,fit_status="error",fit_error=repr(e)))
            B=len(values);p=(1+sum(v>=statistic(r,method) for v in values))/(B+1) if B else None
            # Suppress p-value when refit failures are substantial.
            write(path,dict(meta,method=method,variant="bootstrap_summary",bootstrap_requested=args.bootstrap,bootstrap_valid=B,bootstrap_p=p if B>=.9*args.bootstrap else None,bootstrap_mc_se=np.sqrt(p*(1-p)/(B+1)) if p is not None and B>=.9*args.bootstrap else None,alpha_sd=float(np.std(alphas,ddof=1)) if B>1 else None,alpha_interval=np.quantile(alphas,[.025,.975]).tolist() if B>1 else None,null_model="finite_covariance" if method=="Silverstein" else "iid_spectrum",statistic="full_KS" if method in ("Silverstein","Slope_MP") else "tail_KS"))
            print("finished bootstrap",key,method,B,flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--panel",choices=["scaling","mechanisms","ablation","stability"],required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--reps",type=int,default=3);p.add_argument("--bootstrap",type=int,default=19);p.add_argument("--smoke",action="store_true");p.add_argument("--full",action="store_true");args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True);path=args.out/"fits.jsonl"
    if path.exists():raise FileExistsError(path)
    if args.panel=="scaling":run_scaling(args,path)
    elif args.panel=="ablation":run_scaling(args,path,True)
    elif args.panel=="mechanisms":run_mechanisms(args,path)
    else:run_stability(args,path)
    save_csv(path);print("rows",sum(1 for _ in path.open()),flush=True)
if __name__=="__main__":main()
