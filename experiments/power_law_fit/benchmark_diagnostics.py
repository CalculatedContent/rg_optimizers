"""Reusable, estimator-independent diagnostics for exact SVD mode selections.

Entropy uses squared vector entries and natural logs, normalized by log(d).
"High" means above the pointwise 95th percentile for a real Haar unit
vector of the same dimension. It is not a multiple-testing corrected label.
No fitting objective, alpha target, or functional tolerance is imposed.
"""
from functools import lru_cache
import numpy as np

def normalized_entropy(prob, axis=0):
    p=np.asarray(prob,dtype=float)
    if np.any(p<0) or not np.all(np.isfinite(p)):
        raise ValueError("expected finite nonnegative probabilities")
    z=p.sum(axis=axis,keepdims=True)
    p=np.divide(p,z,out=np.zeros_like(p),where=z>0)
    log=np.zeros_like(p)
    np.log(p,out=log,where=p>0)
    d=p.shape[axis]
    h=-(p*log).sum(axis=axis)/np.log(d) if d>1 else np.zeros_like(np.squeeze(z,axis=axis))
    return np.clip(h,0,1)

@lru_cache(maxsize=128)
def haar_entropy_threshold(d, draws=4096, quantile=.95):
    if d<2:return 0.
    rng=np.random.default_rng(np.random.SeedSequence([81731,int(d),int(draws)]))
    batches=[]
    for start in range(0,draws,128):
        x=rng.standard_normal((min(128,draws-start),d))
        batches.append(normalized_entropy(x*x,axis=1))
    return float(np.quantile(np.concatenate(batches),quantile))

def vector_entropy_profile(U,Vh):
    """Return arrays in the input SVD mode order, left and right separately."""
    U,Vh=np.asarray(U),np.asarray(Vh)
    if U.ndim!=2 or Vh.ndim!=2 or U.shape[1]!=Vh.shape[0]:
        raise ValueError("inconsistent reduced SVD")
    return dict(left=normalized_entropy(abs(U)**2,0),
                right=normalized_entropy(abs(Vh)**2,1),
                left_threshold=haar_entropy_threshold(U.shape[0]),
                right_threshold=haar_entropy_threshold(Vh.shape[1]))

def vector_entropy_metrics(profile, ids):
    out={}
    for side in ("left","right"):
        h=np.asarray(profile[side]); cutoff=profile[side+"_threshold"]
        keep=np.zeros(len(h),bool); keep[list(ids)]=True
        out[side+"_entropy_haar_p95"]=cutoff
        for name,sel in (("all",h),("retained",h[keep]),("discarded",h[~keep])):
            prefix=side+"_entropy_"+name
            out[prefix+"_count"]=int(len(sel))
            out[prefix+"_mean"]=float(sel.mean()) if len(sel) else None
            out[prefix+"_median"]=float(np.median(sel)) if len(sel) else None
            out[prefix+"_high_pct"]=float(100*np.mean(sel>cutoff)) if len(sel) else None
    return out

def spectral_selection_metrics(lam, ids):
    """lam=s**2; exact errors in the original matrix, including omitted modes."""
    x=np.asarray(lam,dtype=float); keep=np.zeros(len(x),bool);keep[list(ids)]=True
    if not np.all(np.isfinite(x)) or np.any(x<0):raise ValueError("invalid squared singular values")
    total=x.sum()
    if total<=0:return {}
    discarded=x[~keep]
    retained=x[keep]
    frac=float(discarded.sum()/total)
    return dict(svd_relative_frobenius_error=float(np.sqrt(frac)),
        svd_relative_operator_error=float(np.sqrt(discarded.max(initial=0)/x.max())),
        svd_discarded_energy_fraction=frac,
        svd_retained_energy_fraction=float(retained.sum()/total),
        spectral_entropy_full=float(normalized_entropy(x)),
        spectral_entropy_retained=float(normalized_entropy(retained)) if retained.sum()>0 else None,
        spectral_entropy_discarded=float(normalized_entropy(discarded)) if discarded.sum()>0 else None)

def cdf_ks(c):
    u=np.sort(np.asarray(c,dtype=float))
    if len(u)==0 or not np.all(np.isfinite(u)):return None
    u=np.clip(u,0,1); n=len(u)
    return float(max(np.max(np.arange(1,n+1)/n-u),np.max(u-np.arange(n)/n)))

def bootstrap_mc_se(p,B):
    """Monte Carlo sampling error only, not a dependence-adjusted p-value."""
    if p is None or B is None or B<=0 or not 0<=p<=1:return None
    return float(np.sqrt(p*(1-p)/(B+1)))

def tail_classification_metrics(truth, ids):
    t=np.asarray(truth)==1; p=np.zeros(len(t),bool);p[list(ids)]=True
    tp=int(np.sum(t&p));fp=int(np.sum(~t&p));fn=int(np.sum(t&~p));tn=int(np.sum(~t&~p))
    return dict(tail_tp=tp,tail_fp=fp,tail_fn=fn,tail_tn=tn,
        tail_precision=tp/(tp+fp) if tp+fp else None,
        tail_recall=tp/(tp+fn) if tp+fn else None,
        tail_false_positive_rate=fp/(fp+tn) if fp+tn else None,
        rank_signed_error=int(p.sum()-t.sum()),
        rank_squared_error=int(p.sum()-t.sum())**2)
