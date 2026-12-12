"""Thamm/Clauset spectral bootstrap + Sharp MP adaptations. Independent pilot.
Original data regenerated from pinned matrix generator and exact SVD.
Synthetic: one preselected rep per condition/shard, 99 draws. VGG: 2500 draws.
Sharp null is iid MP/Pareto mixture, not matrix-level null. Tail KS only above MP edge.
"""
import sys, json, itertools, hashlib
from pathlib import Path
import numpy as np
from scipy.stats import beta
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"power_law_fit"))
import grid
from pilot import ww_reference
from numba import njit

@njit
def old_fit(x,min_k=10):
    x=np.sort(x); n=len(x); lx=np.log(x); cs=np.cumsum(lx[::-1])
    best=2.; ba=np.nan; bk=0
    for k in range(min_k,n+1):
        j=n-k; d=cs[k-1]-k*lx[j]
        if d<=0: continue
        a=1+k/d; D=0.
        for i in range(k):
            c=-np.expm1((1-a)*(lx[j+i]-lx[j]))
            D=max(D,abs(c-i/k),abs(c-(i+1)/k))
        if D<best: best=D;ba=a;bk=k
    return ba,bk,best

def ks_tail(x,a,t):
    y=np.sort(x[x>=t]); k=len(y)
    if k<10 or not np.isfinite(a) or a<=1:return None,k
    c=-np.expm1((1-a)*np.log(y/t))
    return float(max(np.max(abs(c-np.arange(k)/k)),np.max(abs(c-np.arange(1,k+1)/k)))),k

def sharp(x,shape):
    fit=grid.fit(x,shape,("sharp","effective","free","survival_slope"))
    if not fit or not fit["converged"]:return None,None,0
    t=max(fit["tail_onset"],fit["bulk_mean"]*(1+np.sqrt(fit["q"]))**2)
    D,k=ks_tail(x,fit["alpha"],t)
    return fit,D,k

def old_draw(x,a,k,rng):
    t=x[-k]; body=x[:-k]; n=len(x); b=rng.binomial(n,k/n)
    y=t*np.exp(np.minimum(rng.exponential(1/(a-1),b),700-np.log(t)))
    return np.sort(np.r_[rng.choice(body,n-b,replace=True) if n>b else [],y])

def sharp_draw(f,n,rng):
    b=rng.binomial(n,f["tail_weight"])
    z,F=grid.mp_table(f["q"])
    bulk=f["bulk_mean"]*np.interp(rng.random(n-b),F,z)
    tail=f["tail_onset"]*np.exp(np.minimum(rng.exponential(1/(f["alpha"]-1),b),700-np.log(f["tail_onset"])))
    return np.sort(np.r_[bulk,tail])

def report(D,ds,B):
    v=np.array([d for d in ds if d is not None and np.isfinite(d)])
    n=len(v); h=int(np.sum(v>=D)) if D is not None else None
    # Do not silently condition on convergence of bootstrap refits.
    if D is None or n!=B:return dict(D=D,p=None,valid=n,B=B,exceed=h,p_lower=None,p_upper=None,
        failure_bound_low=(h/(B+1) if h is not None else None),failure_bound_high=((h+B-n+1)/(B+1) if h is not None else None))
    return dict(D=D,p=(h+1)/(B+1),valid=n,B=B,exceed=h,
        p_lower=float(beta.ppf(.025,h,B-h+1)) if h else 0.,
        p_upper=float(beta.ppf(.975,h+1,B-h)) if h<B else 1.)

def evaluate(x,shape,B,seed,trim=False,paper=False):
    x=np.sort(np.asarray(x,dtype=float)); x=x[np.isfinite(x)&(x>0)]
    if trim:x=x[:-1]
    if len(x)<12:return {"error":"insufficient positive modes"}
    rng=np.random.default_rng(seed)
    a,k,D=old_fit(x)
    ref=ww_reference(x)
    if k!=ref["k"] or not np.isclose(a,ref["alpha"],rtol=1e-8) or not np.isclose(D,ref["ks"],rtol=1e-8):
        raise ValueError("optimized MLE differs from campaign reference")
    ds=[old_fit(old_draw(x,a,k,rng))[2] for _ in range(B)]
    result={"pareto":dict(alpha=a,k=k,**report(D,ds,B))}
    f,d,k=sharp(x,shape)
    if d is not None:
        ds=[]
        for _ in range(B):
            try:_,dd,_=sharp(sharp_draw(f,len(x),rng),shape)
            except Exception:dd=None
            ds.append(dd)
        result["sharp"]=dict(alpha=f["alpha"],k=k,fit=f,**report(d,ds,B))
    else:result["sharp"]=dict(alpha=f["alpha"] if f else None,k=k,p=None,reason="unresolved or <10 uncontaminated tail modes")
    if paper:
        import powerlaw
        # Thamm uses powerlaw package for fit and comparison, Clauset semiparametric bootstrap.
        fit=powerlaw.Fit(x,discrete=False,verbose=False)
        aa=float(fit.power_law.alpha);t=float(fit.xmin);kk=int(np.sum(x>=t));dd=float(fit.power_law.D)
        rr,pp=fit.distribution_compare("truncated_power_law","power_law",normalized_ratio=True)
        def powerlaw_D(y):
            return float(powerlaw.Fit(y,discrete=False,verbose=False).power_law.D)
        ds=[powerlaw_D(old_draw(x,aa,kk,rng)) for _ in range(B)]
        result["thamm_powerlaw"]=dict(alpha=aa,xmin=t,k=kk,likelihood_R=float(rr),likelihood_p=float(pp),**report(dd,ds,B))
    return result

def emit(meta,x,shape,B,fp,paper=False):
    seed=int.from_bytes(hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).digest()[:8],"little")
    row=dict(meta,shape=shape,lambda_sha256=hashlib.sha256(np.asarray(x,dtype="<f8").tobytes()).hexdigest())
    for trim in [False,True]:
        try:row["trimmed" if trim else "full"]=evaluate(x,shape,B,seed,trim,paper)
        except Exception as e:row["trimmed" if trim else "full"]={"error":repr(e)}
    fp.write(json.dumps(row,default=lambda a:a.item() if isinstance(a,np.generic) else a.tolist())+"\n");fp.flush()

def synthetic(m,q,shard,fp):
    n=m*q
    src=(Path(__file__).resolve().parents[1]/"sharp_mp_matrix_validation"/"run.py").read_text()
    # Execute only the generator definition, never the original experiment loop.
    env=dict(np=np,m=m,n=n)
    exec(src[src.index("def matrix("):src.index("cases=")],env)
    matrix=env["matrix"]
    cases=["gaussian","uniform","student","lognormal_entries","correlated","spikes","lognormal_signal","bounded_signal","orthogonal_signal","additive_signal","multiplicative"]
    for ci,case in enumerate(cases):
        positive=ci>=8
        for a,f,s in itertools.product([1.5,1.8,1.95,2.,2.05,2.3,3.,4.] if positive else [2.],[.05,.2,.4] if positive else [.2],[1.,3.] if ci>=5 else [1.]):
            r=0
            rng=np.random.default_rng(np.random.SeedSequence([m,q,shard,ci,int(a*100),int(f*100),int(s),r]))
            x=np.linalg.svd(matrix(rng,case,a,f,s),compute_uv=False)**2
            emit(dict(case=case,m=m,n=n,shard=shard,rep=r,alpha_generator=a if positive else None,fraction=f,scale=s,split="calibration" if shard==0 else "holdout"),x,(m,n),99,fp)

def vgg(name,layer,fp):
    import torch,torchvision
    model=getattr(torchvision.models,name)(weights="DEFAULT")
    w=[l.weight.detach().cpu().numpy().astype(np.float64) for l in model.classifier if isinstance(l,torch.nn.Linear)][layer]
    x=np.linalg.svd(w,compute_uv=False)**2
    emit(dict(model=name,layer=layer+1),x,w.shape,2500,fp,True)

if __name__=="__main__":
    Path("results").mkdir(exist_ok=True)
    with Path("results/bootstrap.jsonl").open("w") as fp:
        if sys.argv[1]=="synthetic":synthetic(*map(int,sys.argv[2:]),fp)
        else:vgg(sys.argv[2],int(sys.argv[3]),fp)
