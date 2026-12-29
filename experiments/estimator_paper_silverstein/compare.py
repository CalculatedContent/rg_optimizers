"""Fresh paired Silverstein / empirical-tail benchmark. CPU reference."""
import argparse, hashlib, itertools, json, math, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import least_squares
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"estimator_paper_cpu"))
from run import (fit, metrics, mixture, rng_for, write, save_csv, bootstrap_sample, statistic, vector_entropy_profile, cdf_ks, grid)
from weightwatcher.WW_silverstein import fit_silverstein, _forward, _population
METHODS=("MLE_KS10","WW_original","Slope_MP","Silverstein")
VARIANTS=("Silverstein_40_multistart","Silverstein_80","Silverstein_160","Silverstein_tail40")
SEED_NAMESPACE="paper-silverstein-heldout-v1"
def rng(*key):return rng_for(SEED_NAMESPACE,*key)
def atoms(p,natom=40,tail_refined=False):
    a,f,ls,lt=np.asarray(p,float)
    if tail_refined:
        # Thirty equal-probability bulk-of-tail cells and ten upper-survival cells.
        edges=np.r_[np.linspace(0,.9,31),1-np.geomspace(.1,.0001,10)[1:],1.]
    else:edges=np.linspace(0,1,natom+1)
    q=(edges[:-1]+edges[1:])/2
    return np.r_[np.exp(ls),np.exp(ls+lt-np.log1p(-q)/(a-1))],np.r_[1-f,f*np.diff(edges)]
def variant_fit(y,shape,method,omit=0):
    """Same objective and forward map; only atom quadrature and starts differ."""
    y=np.sort(np.asarray(y,float))[::-1][omit:][::-1]
    m,n=sorted(shape)
    if len(y)!=m-omit or len(y)<20 or y[0]<=0 or not np.isfinite(y).all():
        raise ValueError("invalid positive spectrum")
    scale=float(np.median(y));x=y/scale;c=len(x)/n
    lo=np.array([1.08,.001,np.log(max(x[0]*.1,1e-10)),0.])
    hi=np.array([6.5,.999,np.log(x[-1]*2),np.log(20.)])
    ls=np.log(x[:max(1,int(.75*len(x)))].mean())
    natom=160 if method=="Silverstein_160" else 80 if method=="Silverstein_80" else 40
    refined=method=="Silverstein_tail40"
    starts=[(2.4,.25,ls,np.log(1.5))]
    if method in ("Silverstein_40_multistart","Silverstein_tail40"):
        starts += [(1.5,.1,ls,0.),(3.8,.5,ls,np.log(3.))]
    u=(np.arange(len(x))+.5)/len(x);win=min(12,max(3,len(x)//8))
    def ev(p):
        tau,w=atoms(p,natom,refined)
        with np.errstate(all="ignore"):
            z,F,valid=_forward(tau,w,c,np)
            cf=np.interp(x,z,F,left=0.,right=1.)
            res=np.r_[4*(cf-u),.25*np.log(np.maximum(cf[win:]-cf[:-win],1e-9)/(win/len(x)))]
        valid=bool(valid and np.all(np.isfinite(res)))
        return res if valid else np.full_like(res,8.),cf,z,F,valid
    attempts=[];best=None
    for i,p in enumerate(starts):
        start=time.monotonic()
        try:
            opt=least_squares(lambda p:ev(p)[0],np.clip(p,lo+1e-6,hi-1e-6),bounds=(lo,hi),max_nfev=120,ftol=5e-4,loss="soft_l1",diff_step=3e-3)
            r,cf,z,F,valid=ev(opt.x)
            rec=dict(start=i,valid=valid,converged=bool(opt.success),cost=float(opt.cost),nfev=opt.nfev,parameters=opt.x.tolist(),seconds=time.monotonic()-start)
            attempts.append(rec)
            if valid and (best is None or opt.cost<best[0].cost):best=(opt,r,cf,z,F,i)
        except Exception as e:attempts.append(dict(start=i,valid=False,error=repr(e),seconds=time.monotonic()-start))
    if best is None:raise ValueError("all starts invalid: "+repr(attempts))
    opt,r,cf,z,F,i=best
    a,f,ls,lt=opt.x;k=int(round(f*len(x)))
    return dict(alpha=float(a),k=k,population_onset=float(scale*np.exp(ls+lt)),population_scale=float(scale*np.exp(ls)),population_fraction=float(f),empirical_cutoff=float(y[-k]) if k else np.nan,q=c,converged=bool(opt.success),alpha_at_bound=bool(a<=lo[0]+1e-5 or a>=hi[0]-1e-5),cdf_ks=cdf_ks(cf),cdf_x=z*scale,cdf=F,score=float(np.sqrt(np.mean(r*r))),natom=natom,tail_refined=refined,best_start=i,attempts=attempts)
def raw_fit(method,x,shape,omit=0):
    if method not in ("Silverstein",)+VARIANTS:
        return fit(method,x,shape,omit=omit),None
    raw=fit_silverstein(x,shape,omit_top=omit,backend="cpu") if method=="Silverstein" else variant_fit(x,shape,method,omit)
    k=raw["k"]
    row=dict(alpha=raw["alpha"],k=k,ids=list(range(omit,omit+k)),onset=raw["population_onset"],empirical_cutoff=raw["empirical_cutoff"],converged=raw["converged"],target="population",native_ks=raw["cdf_ks"],full_ks=raw["cdf_ks"],population_fraction=raw["population_fraction"],population_scale=raw["population_scale"],q=raw["q"],alpha_at_bound=raw["alpha_at_bound"],score=raw["score"],natom=raw.get("natom",40),tail_refined=raw.get("tail_refined",False),best_start=raw.get("best_start",0),attempts=raw.get("attempts",[]))
    return row,raw
def predicted_cdf(method,x,r,raw,z):
    if raw is not None:return np.interp(z,raw["cdf_x"],raw["cdf"],left=0.,right=1.)
    if method=="Slope_MP":
        mc,_=grid.mp_values(z,r["q"],r["bulk_mean"])
        tc,_=grid.tail_values(z,"sharp",r["alpha"],r["onset"],1.)
        return (1-r["tail_fraction"])*mc+r["tail_fraction"]*tc
    # Fixed training cutoff and empirical conditional bulk, parametric tail.
    k=r["k"];n=len(x);bulk=np.sort(x[k:]);t=r["onset"]
    tc,_=grid.tail_values(z,"sharp",r["alpha"],t,1.)
    return np.searchsorted(bulk,z,side="right")/n+(k/n)*tc
def compare(method,x,shape,meta,hold=None,labels=None,entropy=None,projection=None,omit=0):
    start=time.monotonic()
    try:
        x=np.sort(np.asarray(x,float))[::-1]
        r,raw=raw_fit(method,x,shape,omit)
        out=metrics(x,shape,r,truth=labels,entropy=entropy,omit=omit)
        a=r.get("alpha");k=r["k"];native=meta.get("truth_"+r["target"]+"_alpha")
        if a is not None and np.isfinite(a):
            if native is not None:out.update(native_alpha_error=a-native,native_abs_alpha_error=abs(a-native))
            asym=meta.get("asymptotic_alpha")
            if asym is not None:out.update(asymptotic_alpha_error=a-asym,asymptotic_abs_alpha_error=abs(a-asym))
        if projection is not None and k>0:
            # Soft true-positive mass of the selected empirical left-singular subspace.
            hit=float(np.sum(projection[r["ids"]]))
            rank=meta["population_realized_rank"]
            out.update(projector_overlap_trace=hit,projector_precision=hit/k,projector_recall=hit/rank if rank else None,
                       projector_overlap_normalized=hit/min(k,rank) if rank else None)
        if hold is not None and a is not None and k>0 and omit==0:
            cf=predicted_cdf(method,x,r,raw,np.sort(hold))
            out["heldout_full_ks"]=cdf_ks(cf)
            q=np.array([.8,.9,.95,.98]);val=np.quantile(hold,q)
            pred=predicted_cdf(method,x,r,raw,val)
            # fixed quantile-grid survival calibration, not a tail KS p-value.
            out["heldout_logsurvival_rmse"]=float(np.sqrt(np.mean((np.log(np.maximum(1-pred,1e-12))-np.log1p(-q))**2)))
            out["train_full_model_ks"]=cdf_ks(predicted_cdf(method,x,r,raw,np.sort(x)))
        if meta.get("population_realized_rank") is not None and k>=0:
            out["candidate_minus_population_rank"]=k-meta["population_realized_rank"]
        out["reported_tail_ge10"]=bool(out["status"]=="ok" and k>=10)
    except Exception as e:out=dict(status="error",error=repr(e),reported_tail_ge10=False)
    return dict(meta,method=method,omit_top=omit,seconds=time.monotonic()-start,**out)
def population_draw(r,m,a,pi,onset,case):
    mask=r.random(m)<pi
    t=np.ones(m)
    k=mask.sum()
    if case=="mp":mask[:]=False
    elif case=="lognormal":t=np.exp(r.normal(0,.7,m));mask[:]=False
    elif case=="spike":t[0]=100.;mask[:]=False;mask[0]=True
    elif case=="pareto40":
        u=(r.integers(0,40,k)+.5)/40;t[mask]=onset*(1-u)**(-1/(a-1))
    elif case=="truncated":
        u=r.random(k);t[mask]=onset*(1-u*(1-40**(1-a)))**(-1/(a-1))
    else:t[mask]=onset*(1+r.pareto(a-1,k))
    return t,mask
def spectrum(W,need_vectors=True):
    # Gram eigenpairs are efficient for large rectangular matrices. Fall back
    # to actual SVD if the squared hard edge loses numerical positivity.
    g=W@W.T
    if need_vectors:
        x,U=eigh(g,check_finite=False);x=x[::-1].copy();U=U[:,::-1].copy()
    else:x=eigh(g,eigvals_only=True,check_finite=False)[::-1].copy();U=None
    if x[-1]<=max(x[0]*1e-14,0.):
        if need_vectors:U,s,_=np.linalg.svd(W,full_matrices=False);x=s*s
        else:x=np.linalg.svd(W,compute_uv=False)**2
    return x,U
def draw(m,n,a,pi,onset,case,key,need_vectors=True):
    r=rng(*key)
    if case.startswith("direct_"):
        x,lab,_=mixture(r,m,n,a,case.split("_",1)[1],pi=pi)
        return x,None,None,lab,None
    tau,mask=population_draw(r,m,a,pi,onset,case)
    W=r.normal(size=(m,n))/np.sqrt(n)
    if case=="additive":
        k=max(2,int(m*pi));U=np.linalg.qr(r.normal(size=(m,k)),mode="reduced")[0]
        V=np.linalg.qr(r.normal(size=(n,k)),mode="reduced")[0]
        W+=(U*np.sqrt(onset*(1+r.pareto(a-1,k))))@V.T
        tau=mask=None
    else:
        W=np.sqrt(tau)[:,None]*W
        if case=="two_sided":
            t2,_=population_draw(r,n,a,pi,onset,"pareto");W*=np.sqrt(t2)[None,:]
    x,U=spectrum(W,need_vectors)
    proj=np.sum(U[mask,:]**2,axis=0) if U is not None and mask is not None and case not in ("mp","lognormal","two_sided") else None
    return x,tau,mask,None,proj
def window_rows(x,meta,kind,path):
    x=np.sort(np.asarray(x,float))[::-1]
    for f in [.05,.1,.2,.3]:
        k=max(10,round(f*len(x)))
        if k>len(x) or x[k-1]<=0:continue
        z=np.log(x[:k]/x[k-1]);d=float(z.sum())
        hill=1+k/d if d>0 else None
        xx=np.log(x[:k]);yy=np.log((np.arange(k)+.5)/len(x))
        slope=1-np.polyfit(xx,yy,1)[0] if np.ptp(xx)>0 else None
        write(path,dict(meta,kind=kind,upper_fraction=f,k=k,hill_alpha=hill,logsurvival_alpha=slope))
def run_panel(args,path):
    m=args.m;n=round(args.Q*m);shape=(m,n);case=args.case
    methods=METHODS
    if args.panel=="resolution":methods+=VARIANTS if args.include160 else tuple(x for x in VARIANTS if x!="Silverstein_160")
    alphas=args.alphas if case not in ("mp","lognormal","spike") else [2.]
    saved={}
    for a,i in itertools.product(alphas,range(args.reps)):
        key=(args.panel,m,n,case,a,args.pi,args.onset,i)
        x,tau,mask,lab,proj=draw(m,n,a,args.pi,args.onset,case,key+("A",))
        hold,ht,hm,_,_=draw(m,n,a,args.pi,args.onset,case,key+("B",),False)
        pop=case in ("pareto","pareto40","truncated");emp=case.startswith("direct_")
        meta=dict(panel=args.panel,matrix_id=repr(key),m=m,n=n,Q=args.Q,case=case,rep=i,pi=args.pi,onset_ratio=args.onset,truth_population_alpha=a if pop else None,truth_esd_alpha=a if emp else None,asymptotic_alpha=a if case=="pareto" else None,population_realized_rank=int(mask.sum()) if mask is not None and pop else None,spectrum_sha256=hashlib.sha256(x.tobytes()).hexdigest())
        label=hashlib.sha256(repr(key).encode()).hexdigest()[:20]
        saved[label+"_A"]=x;saved[label+"_B"]=hold
        if tau is not None:saved[label+"_population_A"]=tau
        if ht is not None:saved[label+"_population_B"]=ht
        if proj is not None:saved[label+"_projector"]=proj
        if lab is not None:saved[label+"_labels"]=lab
        if mask is not None:saved[label+"_population_mask"]=mask
        write(args.out/"inputs.jsonl",dict(meta,array_key=label))
        window_rows(x,meta,"ESD",args.out/"windows.jsonl")
        if tau is not None and pop:
            window_rows(tau,meta,"population",args.out/"windows.jsonl")
            tail=tau[mask]
            if len(tail)>1:
                d=np.log(tail/args.onset).sum()
                if d>0:write(args.out/"oracle.jsonl",dict(meta,known_population_onset_mle=float(1+len(tail)/d)))
        for method in methods:write(path,compare(method,x,shape,meta,hold,lab,projection=proj))
        if i==args.reps-1:print("completed",key,flush=True)
    np.savez_compressed(args.out/"spectra.npz",**saved)
def boot_sample(r,x,row,method,shape):
    if method in METHODS:return bootstrap_sample(r,x,row,method,shape)
    p=[row["alpha"],row["population_fraction"],np.log(row["population_scale"]),np.log(row["onset"]/row["population_scale"])]
    tau,w=atoms(p,row["natom"],row.get("tail_refined",False))
    m,n=shape;W=np.sqrt(r.choice(tau,m,p=w))[:,None]*r.normal(size=shape)/np.sqrt(n)
    return spectrum(W,False)[0]
def run_boot(args,path):
    m=args.m;n=round(args.Q*m);shape=(m,n)
    for a,i in itertools.product(args.alphas,range(args.reps)):
        key=("boot",m,n,args.case,a,i);x,tau,mask,lab,proj=draw(m,n,a,args.pi,args.onset,args.case,key)
        meta=dict(panel="bootstrap",matrix_id=repr(key),m=m,n=n,Q=args.Q,case=args.case,rep=i,truth_population_alpha=a if args.case=="pareto" else None,asymptotic_alpha=a if args.case=="pareto" else None)
        for method in METHODS:
            r=compare(method,x,shape,meta,labels=lab)
            write(path,dict(r,variant="original"))
            for omit in (1,2):write(path,dict(compare(method,x,shape,meta,omit=omit),variant="omit"+str(omit)))
            zz=np.sort(x*np.exp(rng("perturb",*key).normal(0,.01,len(x))))[::-1]
            write(path,dict(compare(method,zz,shape,meta),variant="perturb_log_1pct"))
            write(path,dict(compare(method,100*x,shape,meta),variant="scale100"))
            d0=statistic(r,method)
            values=[];alphas=[]
            if r.get("status")=="ok" and d0 is not None and np.isfinite(d0):
                for b in range(args.bootstrap):
                    try:
                        z=np.sort(boot_sample(rng("bootstrap",*key,method,b),x,r,method,shape))[::-1]
                        br=compare(method,z,shape,{})
                        d=statistic(br,method);ok=br.get("status")=="ok" and d is not None and np.isfinite(d)
                        if ok:values.append(d);alphas.append(br["alpha"])
                        write(path,dict(meta,method=method,variant="draw",draw=b,fit_status=br["status"],alpha=br.get("alpha"),stat=d,error=br.get("error")))
                    except Exception as e:write(path,dict(meta,method=method,variant="draw",draw=b,fit_status="error",error=repr(e)))
            B=len(values);p=(1+sum(v>=d0 for v in values))/(B+1) if B>=.9*args.bootstrap else None
            ci=np.quantile(alphas,[.025,.975]) if B>1 else [None,None]
            write(path,dict(meta,method=method,variant="bootstrap_summary",requested=args.bootstrap,valid=B,p=p,mc_se=float(np.sqrt(p*(1-p)/(B+1))) if p is not None else None,alpha_sd=float(np.std(alphas,ddof=1)) if B>1 else None,ci_low=ci[0],ci_high=ci[1],status="ok" if p is not None else "insufficient_valid_refits",null_model="finite_discrete_covariance" if method=="Silverstein" else "iid_spectrum"))
            print("bootstrap",key,method,B,flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--panel",choices=["primary","sensitivity","resolution","controls","bootstrap"],required=True);p.add_argument("--m",type=int,required=True);p.add_argument("--Q",type=float,required=True);p.add_argument("--case",default="pareto");p.add_argument("--pi",type=float,default=.25);p.add_argument("--onset",type=float,default=2.);p.add_argument("--alphas",nargs="+",type=float,default=[1.5,1.8,2,2.2,2.5,3,4]);p.add_argument("--reps",type=int,default=20);p.add_argument("--bootstrap",type=int,default=199);p.add_argument("--include160",action="store_true");p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);path=a.out/"fits.jsonl"
    if path.exists():raise FileExistsError(path)
    if a.panel=="bootstrap":run_boot(a,path)
    else:run_panel(a,path)
    for f in a.out.glob("*.jsonl"):save_csv(f)
    print("rows",sum(1 for _ in path.open()),flush=True)
if __name__=="__main__":main()
