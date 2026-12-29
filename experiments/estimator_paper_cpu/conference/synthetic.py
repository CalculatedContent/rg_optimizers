"""Independent, paired conference panels. Run from any working directory."""
import argparse,itertools,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run import (METHODS,ABLAT,rng_for,mixture,mechanism,mp_draw,evaluate,write,save_csv,bootstrap_sample,statistic,vector_entropy_profile)
def draw_rng(*key):return rng_for("conference-holdout-v1",*key)
def fit_panel(args,path):
    m=args.m;n=round(m*args.Q);shape=(m,n)
    alphas=args.alphas
    case=args.case
    if args.panel=="mechanisms" and case in ("gaussian","spike","lognormal_covariance","heavy_entries"):alphas=[None]
    if args.panel in ("scaling","ablation"):cases=["overlap","separated"] if case=="both" else [case]
    else:cases=[case]
    methods=METHODS+ABLAT if args.panel=="ablation" else METHODS
    for c,a,i in itertools.product(cases,alphas,range(args.reps)):
        key=(args.panel,m,n,c,a,i);rng=draw_rng(*key);truth=ent=pop=sig=t=None;esd=None
        if args.panel in ("scaling","ablation") or c=="finite":
            x,truth,t=mixture(rng,m,n,a,c);esd=a
        elif c=="wishart_mixture":
            k=m//4;r=m-k
            bulk=np.linalg.svd(rng.normal(size=(r,n))/np.sqrt(n),compute_uv=False)**2
            t=.35*(1+np.sqrt(r/n))**2
            x=np.r_[bulk,t*(1+rng.pareto(a-1,k))]
            truth=np.r_[np.zeros(r,int),np.ones(k,int)]
            ix=np.argsort(x)[::-1];x,truth=x[ix],truth[ix];esd=a
        elif c=="heavy_entries":
            W=rng.standard_t(3,size=shape)/np.sqrt(3*n)
            U,s,V=np.linalg.svd(W,full_matrices=False);x=s*s;ent=vector_entropy_profile(U,V)
        else:x,ent,pop,sig=mechanism(rng,m,n,c,a)
        meta=dict(panel=args.panel,matrix_id=str(key),case=c,m=m,n=n,Q=args.Q,rep=i,truth_esd_alpha=esd,truth_population_alpha=pop,truth_signal_alpha=sig,true_rank=int(truth.sum()) if truth is not None else None)
        g=t*np.exp(1/(a-1)) if t is not None and c!="finite" else None
        for method in methods:
            write(path,evaluate(x,shape,method,meta,truth,ent,g))
        if i==args.reps-1:print("finished",key,flush=True)
def boot(args,path):
    m=args.m;n=round(m*args.Q);a=args.alphas[0];case=args.case;shape=(m,n)
    key=(case,m,n,a);rng=draw_rng("boot-observed",*key)
    truth=ent=None;pop=esd=None
    if case in ("overlap","separated"):
        x,truth,_=mixture(rng,m,n,a,case);esd=a
    else:x,ent,pop,_=mechanism(rng,m,n,case,a)
    meta=dict(panel="bootstrap",matrix_id=str(key),case=case,m=m,n=n,Q=args.Q,truth_esd_alpha=esd,truth_population_alpha=pop)
    for method in METHODS:
        r=evaluate(x,shape,method,meta,truth,ent)
        write(path,dict(r,variant="original"))
        for omit in [1,2]:
            write(path,dict(evaluate(x,shape,method,meta,truth,ent,omit=omit),variant="omit_"+str(omit)))
        d0=statistic(r,method)
        if r.get("status")!="ok" or d0 is None or not np.isfinite(d0):
            write(path,dict(meta,method=method,variant="bootstrap_summary",bootstrap_requested=args.bootstrap,bootstrap_valid=0,status="unresolved_observed_fit"))
            continue
        values=[];alphas=[]
        for b in range(args.bootstrap):
            try:
                z=np.sort(bootstrap_sample(draw_rng("boot",*key,method,b),x,r,method,shape))[::-1]
                br=evaluate(z,shape,method,{})
                d=statistic(br,method)
                ok=br.get("status")=="ok" and d is not None and np.isfinite(d)
                if ok:values.append(d);alphas.append(br["alpha"])
                write(path,dict(meta,method=method,variant="bootstrap_draw",draw=b,fit_status=br.get("status"),fit_error=br.get("error"),bootstrap_stat=d,alpha=br.get("alpha")))
            except Exception as e:write(path,dict(meta,method=method,variant="bootstrap_draw",draw=b,fit_status="error",fit_error=repr(e)))
            if (b+1)%100==0:print(method,b+1,"valid",len(values),flush=True)
        B=len(values);p=(1+sum(v>=d0 for v in values))/(B+1) if B>=.9*args.bootstrap else None
        write(path,dict(meta,method=method,variant="bootstrap_summary",bootstrap_requested=args.bootstrap,bootstrap_valid=B,bootstrap_p=p,bootstrap_mc_se=np.sqrt(p*(1-p)/(B+1)) if p is not None else None,alpha_sd=np.std(alphas,ddof=1) if B>1 else None,alpha_interval=np.quantile(alphas,[.025,.975]) if B>1 else None,null_model="finite_covariance" if method=="Silverstein" else "iid_spectrum",status="ok" if p is not None else "insufficient_valid_refits"))
def main():
    p=argparse.ArgumentParser();p.add_argument("--panel",required=True,choices=["scaling","mechanisms","ablation","bootstrap"]);p.add_argument("--m",type=int,required=True);p.add_argument("--Q",type=float,required=True);p.add_argument("--case",required=True);p.add_argument("--alphas",nargs="+",type=float,default=[1.8,2,2.5]);p.add_argument("--reps",type=int,default=50);p.add_argument("--bootstrap",type=int,default=999);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);path=a.out/"fits.jsonl"
    if path.exists():raise FileExistsError(path)
    if a.panel=="bootstrap":boot(a,path)
    else:fit_panel(a,path)
    save_csv(path);print("rows",sum(1 for _ in path.open()),flush=True)
if __name__=="__main__":main()
