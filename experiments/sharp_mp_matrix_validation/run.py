import sys,json,itertools
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"power_law_fit"))
import grid
m,q,shard=map(int,sys.argv[1:]); n=m*q
out=Path("results");out.mkdir(exist_ok=True)
def matrix(rng,case,a,f,s):
    g=rng.normal(size=(m,n))/np.sqrt(n)
    k=max(2,int(m*f))
    if case=="gaussian": return g
    if case=="uniform": return rng.uniform(-np.sqrt(3),np.sqrt(3),(m,n))/np.sqrt(n)
    if case=="student": return rng.standard_t(3,(m,n))/np.sqrt(3*n)
    if case=="lognormal_entries": return rng.choice([-1,1],(m,n))*rng.lognormal(0,1,(m,n))/np.sqrt(n*np.exp(2))
    if case=="correlated": return np.linalg.cholesky(.8**np.abs(np.subtract.outer(np.arange(m),np.arange(m))))@g
    if case=="spikes": k=3
    u=np.linalg.qr(rng.normal(size=(m,k)))[0];v=np.linalg.qr(rng.normal(size=(n,k)))[0]
    if case=="spikes": d=np.full(k,s)
    elif case=="lognormal_signal": d=s*np.exp(rng.normal(0,.7,k))
    elif case=="bounded_signal": d=s*rng.uniform(1,3,k)
    elif case=="multiplicative":
        # Geometric stopping of multiplicative gains gives asymptotic Pareto squared gains.
        rate=1.; step=.25; p=1-np.exp(-(a-1)*step)
        d=s*np.exp(.5*step*(rng.geometric(p,k)-1))
        return (np.eye(m)+ (u*(d-1))@u.T)@g
    else: d=s*np.sqrt(1+rng.pareto(a-1,k))
    if case=="orthogonal_signal":
        # Independent Gaussian matrix on complementary row and column subspaces.
        return (np.eye(m)-u@u.T)@g@(np.eye(n)-v@v.T)+(u*d)@v.T
    return g+(u*d)@v.T
cases=["gaussian","uniform","student","lognormal_entries","correlated","spikes","lognormal_signal","bounded_signal","orthogonal_signal","additive_signal","multiplicative"]
with (out/"fits.jsonl").open("w") as fp:
 for ci,case in enumerate(cases):
  positive=ci>=8
  params=itertools.product([1.5,1.8,1.95,2.,2.05,2.3,3.,4.] if positive else [2.], [.05,.2,.4] if positive else [.2], [1.,3.] if ci>=5 else [1.],range(10))
  for a,f,s,r in params:
   rng=np.random.default_rng(np.random.SeedSequence([m,q,shard,ci,int(a*100),int(f*100),int(s),r]))
   w=matrix(rng,case,a,f,s); lam=np.linalg.svd(w,compute_uv=False)**2
   fits={}
   for family in ["sharp","mp","lognormal","finite"]:
    try: fits[family]=grid.fit(lam,(m,n),(family,"effective","free","survival_slope"))
    except Exception as e: fits[family]={"error":str(e)}
   try: fits["pareto"]=grid.ww_reference(lam)
   except Exception as e: fits["pareto"]={"error":str(e)}
   row=dict(case=case,m=m,n=n,shard=shard,rep=r,alpha_generator=a if positive else None,fraction=f,scale=s,split="calibration" if shard==0 else "holdout",fits=fits)
   fp.write(json.dumps(row,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())+"\n");fp.flush()
