"""Complementary tests, not a replacement for Thamm/Clauset iid bootstrap.
Fixed-support conditional tail GOF refits the conditional Pareto exponent.
Shared matrix-null GOF generates an exact real Gaussian Wishart complement
plus independent Pareto signal singular values in orthogonal subspaces.
The common fitted null is based on Sharp MP, not a generator-specific null
for additive/multiplicative cases. Original physical geometry is preserved;
fitted effective geometry is reported, not silently used as physical geometry.
Both statistics are refitted on each identical simulated spectrum.
"""
import sys, json, itertools, hashlib
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh_tridiagonal
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"sharp_mp_thamm_bootstrap"))
import run as prior
grid=prior.grid

def wishart(r,c,mu,rng):
    # Golub-Kahan reduction of iid real Gaussian r x c to independent chi
    # bidiagonal entries. The squared singular values are exactly Wishart.
    d=np.sqrt(rng.chisquare(np.arange(c,c-r,-1,dtype=float)))
    e=np.sqrt(rng.chisquare(np.arange(r-1,0,-1,dtype=float)))
    diag=d*d
    diag[1:]+=e*e
    off=d[:-1]*e
    return np.maximum(eigvalsh_tridiagonal(diag,off,check_finite=False),0.)*mu/c

def cond_fit(y,t):
    y=np.sort(y[y>=t]); k=len(y)
    if k<10:return None,None,k
    z=np.log(y/t); den=z.sum()
    if den<=0:return None,None,k
    a=1+k/den
    return a,prior.ks_tail(y,a,t)[0],k

def conditional(x,t,B,rng):
    a,D,k=cond_fit(x,t)
    if D is None:return dict(k=k,alpha=a,p=None,reason="fewer than ten tail observations or degenerate support")
    ds=[]
    for _ in range(B):
        # Work in log ratio coordinates to avoid overflow.
        z=np.sort(rng.exponential(1/(a-1),k)); aa=1+k/z.sum()
        c=-np.expm1(-(aa-1)*z)
        ds.append(float(max(np.max(abs(c-np.arange(k)/k)),np.max(abs(c-np.arange(1,k+1)/k)))))
    return dict(alpha=a,k=k,cutoff=t,**prior.report(D,ds,B))

def evaluate(x,shape,B,CB,seed,trim=False):
    x=np.sort(np.asarray(x,dtype=float)); x=x[np.isfinite(x)&(x>0)]
    if trim:x=x[:-1]
    rng=np.random.default_rng(seed); m,n=sorted(shape)
    a,k,D=prior.old_fit(x); t=float(x[-k])
    old_cond=conditional(x,t,CB,rng)
    f,sd,sk=prior.sharp(x,shape)
    out=dict(pareto_conditional=old_cond)
    if not f:
        out["reason"]="Sharp observed joint fit unresolved";return out
    st=max(f["tail_onset"],f["bulk_mean"]*(1+np.sqrt(f["q"]))**2)
    out["sharp_conditional"]=conditional(x,st,CB,rng)
    # In the trimmed sensitivity run the bootstrap reproduces the same
    # selection: generate the original number of modes, then remove largest.
    k0=int(np.clip(round(f["tail_weight"]*len(x)),1,m-2))
    r,c=m-k0,n-k0
    out["matrix_null"]=dict(k=k0,r=r,c=c,physical_q=r/c,fitted_effective_q=f["q"],alpha=f["alpha"],onset=f["tail_onset"],bulk_mean=f["bulk_mean"],trim=trim,shared=True)
    ods=[];sds=[]
    for _ in range(B):
        bulk=wishart(r,c,f["bulk_mean"],rng)
        tail=f["tail_onset"]*np.exp(np.minimum(rng.exponential(1/(f["alpha"]-1),k0),700-np.log(f["tail_onset"])))
        y=np.sort(np.r_[bulk,tail])
        if trim:y=y[:-1]
        try:ods.append(prior.old_fit(y)[2])
        except Exception:ods.append(None)
        try:_,dd,_=prior.sharp(y,shape);sds.append(dd)
        except Exception:sds.append(None)
    out["pareto_matrix_shared"]=dict(alpha=a,k=k,**prior.report(D,ods,B))
    out["sharp_matrix_shared"]=dict(alpha=f["alpha"],k=sk,**prior.report(sd,sds,B))
    return out

def emit(meta,x,shape,B,CB,fp):
    seed=int.from_bytes(hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).digest()[:8],"little")
    row=dict(meta,shape=shape,lambda_sha256=hashlib.sha256(np.asarray(x,dtype="<f8").tobytes()).hexdigest())
    for trim in (False,True):
        try:row["trimmed" if trim else "full"]=evaluate(x,shape,B,CB,seed,trim)
        except Exception as e:row["trimmed" if trim else "full"]={"error":repr(e)}
    fp.write(json.dumps(row,default=lambda a:a.item() if isinstance(a,np.generic) else a.tolist())+"\n");fp.flush()

def synthetic(m,q,shard,fp):
    n=m*q
    src=(Path(__file__).resolve().parents[1]/"sharp_mp_matrix_validation"/"run.py").read_text()
    env=dict(np=np,m=m,n=n);exec(src[src.index("def matrix("):src.index("cases=")],env)
    cases=["gaussian","uniform","student","lognormal_entries","correlated","spikes","lognormal_signal","bounded_signal","orthogonal_signal","additive_signal","multiplicative"]
    for ci,case in enumerate(cases):
        positive=ci>=8
        for a,f,s in itertools.product([1.5,1.8,1.95,2.,2.05,2.3,3.,4.] if positive else [2.],[.05,.2,.4] if positive else [.2],[1.,3.] if ci>=5 else [1.]):
            rep=0
            rng=np.random.default_rng(np.random.SeedSequence([m,q,shard,ci,int(a*100),int(f*100),int(s),rep]))
            x=np.linalg.svd(env["matrix"](rng,case,a,f,s),compute_uv=False)**2
            emit(dict(case=case,m=m,n=n,shard=shard,rep=rep,alpha_generator=a if positive else None,fraction=f,scale=s,split="calibration" if shard==0 else "holdout"),x,(m,n),99,2500,fp)

def vgg(name,layer,fp):
    import torch,torchvision
    model=getattr(torchvision.models,name)(weights="DEFAULT")
    w=[l.weight.detach().cpu().numpy().astype(np.float64) for l in model.classifier if isinstance(l,torch.nn.Linear)][layer]
    emit(dict(model=name,layer=layer+1),np.linalg.svd(w,compute_uv=False)**2,w.shape,99,2500,fp)

if __name__=="__main__":
    Path("results").mkdir(exist_ok=True)
    with Path("results/dependent_bootstrap.jsonl").open("w") as fp:
        if sys.argv[1]=="synthetic":synthetic(*map(int,sys.argv[2:]),fp)
        else:vgg(sys.argv[2],int(sys.argv[3]),fp)
