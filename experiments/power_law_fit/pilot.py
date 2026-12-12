#!/usr/bin/env python3
"""First unbinned joint MP/power-law pilot. No alpha=2 target or hard ERG constraint.
Scores are descriptive until calibrated on independent null matrices.
"""
import argparse, csv, gzip, hashlib, json, math
from pathlib import Path
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares
from scipy.special import betainc, expit

METHODS=("mp_fixed","mp_effective","sharp_fixed","soft_fixed","soft_effective")
THETA=np.linspace(0,np.pi,321)
CT,ST=np.cos(THETA),np.sin(THETA)

def mp_cdf(x,q,mu):
    # q=M/N <=1, mean eigenvalue mu, continuous law on M nonzero modes.
    z=1+q-2*np.sqrt(q)*CT
    d=np.divide(2*ST**2,np.pi*z,out=np.zeros_like(z),where=z>1e-14)
    if q>1-1e-10: d[0]=2/np.pi
    c=np.r_[0,cumulative_trapezoid(d,THETA)]
    c/=c[-1]
    return np.interp(x/mu,z,c,left=0.,right=1.)

def tail_cdf(x,a,t,soft):
    z=np.log(x/t)
    if soft:
        # normalized lambda^-a * sigmoid(h log(lambda/t)), h=8.
        h=8.
        beta=(a-1)/h
        return betainc(1-beta,beta,expit(h*z))
    return -np.expm1(-(a-1)*np.maximum(z,0))

def densities(x,q,mu,a,t,soft):
    z=x/mu
    lo,hi=(1-np.sqrt(q))**2,(1+np.sqrt(q))**2
    mp=np.sqrt(np.maximum((hi-z)*(z-lo),0))/(2*np.pi*q*np.maximum(z,1e-300)*mu)
    mp[(z<=lo)|(z>=hi)]=0.
    if soft:
        h=8.
        log_norm=np.log(t)*(1-a)+np.log(np.pi/(h*np.sin(np.pi*(a-1)/h)))
        pl=np.exp(-a*np.log(x)-np.logaddexp(0,-h*np.log(x/t))-log_norm)
    else:
        pl=np.where(x>=t,(a-1)/t*(x/t)**(-a),0.)
    return mp,pl

def fit(lam,q0,method):
    x=np.sort(np.asarray(lam,dtype=float))
    if len(x)<12 or not np.isfinite(x).all() or x[0]<=0: raise ValueError("positive spectrum with at least 12 modes required")
    scale=np.median(x); x=x/scale
    n=len(x); emp=(np.arange(n)+.5)/n
    # Unbinned 17-mode local count derivative: predicted versus observed
    # probability mass over overlapping eigenvalue-to-eigenvalue intervals.
    # The CDF difference removes the additive contribution of distant modes.
    win=min(16,max(4,n//4))
    ii=np.arange(n-win); jj=ii+win
    mass=win/n
    tail=not method.startswith("mp")
    soft=method.startswith("soft")
    free=method.endswith("effective")
    low=[np.log(max(x[0]*.05,1e-8))]; high=[np.log(max(x[-1]*2,10))]
    if free: low+=[.03];high+=[1.]
    if tail:
        low += [1.05,np.log(max(x[0]*.2,1e-8)),.001]
        high += [6.,np.log(x[-1]),.85]
    def unpack(p):
        mu=np.exp(p[0]); pos=1
        q=float(p[pos]) if free else q0;pos+=int(free)
        if tail:
            a,t,pi=p[pos:];return mu,q,a,np.exp(t),pi
        return mu,q,None,None,0.
    def residual(p):
        mu,q,a,t,pi=unpack(p)
        c=mp_cdf(x,q,mu)
        if tail:c=(1-pi)*c+pi*tail_cdf(x,a,t,soft)
        # The two components are normalized separately. No bins and no alpha target.
        # Equal conventions across all models; sensitivity to weights is a later gate.
        r1=4*(c-emp)
        local=np.maximum(c[jj]-c[ii],1e-7)
        r2=.25*np.log(local/mass)
        return np.r_[r1,r2]
    starts=[]
    for qstart in ([q0,.55] if free else [q0]):
        for frac in ([.10,.30] if tail else [.1]):
            mu=np.mean(x[:max(5,int(n*(1-frac)))])
            p=[np.log(mu)]+([qstart] if free else [])
            if tail:
                p += [2.3,np.log(np.quantile(x,1-frac)),frac]
            starts.append(np.minimum(np.maximum(p,np.array(low)+1e-9),np.array(high)-1e-9))
    best=None
    for start in starts:
        r=least_squares(residual,start,bounds=(low,high),loss="soft_l1",f_scale=.5,max_nfev=100,ftol=1e-6)
        if best is None or r.cost<best.cost:best=r
    mu,q,a,t,pi=unpack(best.x)
    c=mp_cdf(x,q,mu)
    if tail:c=(1-pi)*c+pi*tail_cdf(x,a,t,soft)
    r=residual(best.x)
    row=dict(method=method,score=float(best.cost*2/len(r)),cdf_rmse=float(np.sqrt(np.mean((c-emp)**2))),
             local_log_mass_rmse=float(np.sqrt(np.mean(np.log(np.maximum(c[jj]-c[ii],1e-7)/mass)**2))),
             q=float(q),bulk_mean=float(mu*scale),converged=bool(best.success),alpha=None,k=0,
             tail_weight=float(pi),tail_onset=None,overlap=None,posterior_indices=[])
    if tail:
        mp,pl=densities(x,q,mu,a,t,soft)
        p=pi*pl;z=(1-pi)*mp+p
        post=np.divide(p,z,out=np.zeros_like(p),where=z>0)
        # Count the consecutive upper modes dominated by the tail. Keep all posterior-selected
        # indices as a second intervention (overlap may make the selection non-contiguous).
        k=0
        for v in post[::-1]:
            if v<.5:break
            k+=1
        row.update(alpha=float(a),k=k,tail_onset=float(t*scale),
                   overlap=float(np.mean(2*np.minimum(post,1-post))),
                   posterior_indices=np.flatnonzero(post[::-1]>=.5).tolist())
    return row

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

def erg(lam,row):
    x=np.sort(lam)[::-1]
    t=np.cumsum(np.log(x/np.mean(x)))
    crossings=np.flatnonzero((t[:-1]>=0)&(t[1:]<0))
    j=int(crossings[0]) if len(crossings) else None
    kr=(j+1 if abs(t[j])<=abs(t[j+1]) else j+2) if j is not None else None
    k=row["k"]
    row.update(erg_rank=kr,erg_gap=(kr-k if kr is not None and k>0 else None),
               trace_log=(float(t[k-1]) if k>0 else None),
               trace_log_per_mode=(float(t[k-1]/k) if k>0 else None))
    if k and row.get("bulk_mean"):
        row["bulk_gauge_trace_log_per_mode"]=float(np.mean(np.log(x[:k]/row["bulk_mean"])))
    return row

def analyze(lam,q,meta,rows):
    lam=np.sort(np.asarray(lam,dtype=float))[::-1]
    if not np.isfinite(lam).all() or len(lam)==0:raise ValueError("invalid spectrum")
    # Rank collapse flagged explicitly; positive conditional spectrum only, not silently normalized.
    zero=int(np.sum(lam<=max(lam[0],1e-300)*1e-12))
    x=lam[:len(lam)-zero]
    meta=dict(**meta,M=len(lam),positive_modes=len(x),near_zero=zero,q_geometry=q,
              top_ratio=float(x[0]/x[1]) if len(x)>1 else None)
    if len(x)<12:
        rows.append(dict(**meta,method="unresolved_small_rank",alpha=None,k=0));return []
    local=[]
    for method in METHODS:
        r=fit(x,q,method)
        local.append(erg(x,r))
    local.append(erg(x,ww_reference(x)))
    null=min(r["score"] for r in local if r["method"].startswith("mp"))
    for r in local:
        r["improvement_over_best_mp"]=null-r["score"] if r.get("score") is not None else None
        rows.append(dict(**meta,**r))
    return local

def weights(path):
    with np.load(path,allow_pickle=False) as f:
        for name in f.files:
            w=f[name]
            if w.ndim!=2 or not name.endswith("weight") or name=="lm_head.weight":continue
            if name.endswith("attn.c_attn.weight"):
                for role,p in zip(("Q","K","V"),np.split(w,3,axis=0)):
                    yield name+"."+role,p
            else:yield name,w

def real(a,rows):
    rng=np.random.default_rng(a.seed)
    files=sorted(p for p in a.inputs.rglob("*.npz") if p.name in ("initial.npz","best.npz","endpoint.npz","final.npz"))
    if not files:raise RuntimeError("No expected checkpoint tensors")
    counts={}
    for p in files:
        for name,w in weights(p):
            if not np.isfinite(w).all():raise ValueError("Invalid tensor")
            m,n=sorted(w.shape);q=m/n
            meta=dict(cohort=a.cohort,checkpoint=str(p.relative_to(a.inputs)),matrix=name,shape=list(w.shape),control="original")
            lam=np.linalg.svd(w.astype(float),compute_uv=False)**2
            analyze(lam,q,meta,rows)
            counts[str(p.relative_to(a.inputs))]=counts.get(str(p.relative_to(a.inputs)),0)+1
            # One entrywise randomization per matrix, fixed seed. More null replicates in synthetic panel.
            if p.name!="initial.npz" and m>=12:
                shuffled=rng.permutation(w.ravel()).reshape(w.shape)
                rlam=np.linalg.svd(shuffled.astype(float),compute_uv=False)**2
                analyze(rlam,q,dict(meta,control="entry_shuffle"),rows)
            if len(rows)%200<7: print("progress",len(rows),flush=True)
    (a.out/"checkpoint_counts.json").write_text(json.dumps(counts,indent=2))
    print("checkpoint counts",counts,flush=True)

def synthetic(a,rows):
    rng=np.random.default_rng(a.seed)
    m,n=a.shape
    q=m/n
    # Separate calibration and later holdout by independent seeds; include nulls and
    # non-power-law alternatives. Synthetic mixture is a distributional test, not a
    # claim that actual matrix correlations arise by replacing eigenvalues.
    for i in range(a.reps):
        bulk=np.linalg.svd(rng.normal(size=(m,n))/np.sqrt(n),compute_uv=False)**2
        analyze(bulk,q,dict(cohort="synthetic",trial=i,control="pure_mp",truth_alpha=None,shape=[m,n]),rows)
        k=max(12,int(.2*m))
        for alpha in (1.7,2.,2.3):
            for overlap,threshold in (("separated",1.2*(1+np.sqrt(q))**2),("overlap",1.0)):
                # random choice from MP bulk, so overlap is allowed and labels are known.
                x=bulk[rng.choice(m,m-k,replace=False)]
                tail=threshold*(1+rng.pareto(alpha-1,size=k))
                analyze(np.r_[x,tail],q,dict(cohort="synthetic",trial=i,control=overlap,truth_alpha=alpha,shape=[m,n]),rows)
        x=bulk[rng.choice(m,m-k,replace=False)]
        analyze(np.r_[x,rng.lognormal(.8,1.,k)],q,dict(cohort="synthetic",trial=i,control="lognormal",truth_alpha=None,shape=[m,n]),rows)
        if i%5==0:print("synthetic",i,len(rows),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cohort",default="unknown")
    p.add_argument("--shape",nargs=2,type=int)
    p.add_argument("--reps",type=int,default=20)
    p.add_argument("--seed",type=int,default=1210)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    if a.shape: synthetic(a,rows)
    else: real(a,rows)
    keys=sorted({k for r in rows for k in r})
    with (a.out/"fits.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    (a.out/"fits.json").write_text(json.dumps(rows,allow_nan=False))
    print("COMPLETED",len(rows),"fit records",flush=True)
if __name__=="__main__":main()
