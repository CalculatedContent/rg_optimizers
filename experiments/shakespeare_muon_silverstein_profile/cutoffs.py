"""Independent singular-vector localization count and cutoff-fixed Pareto MLE.

No exponent constraint enters rank selection. The Gaussian-sphere reference
calibrates each vector metric marginally; OR across metrics/sides is not a
joint 5% hypothesis test. Singular-vector localization is basis dependent.
"""
import numpy as np
from functools import lru_cache
import argparse,json
from pathlib import Path

def vector_stats(v):
    v=np.asarray(v); p=np.abs(v)**2; norm=p.sum(axis=1)
    p=np.divide(p,norm[:,None],out=np.zeros_like(p,dtype=float),where=norm[:,None]>0)
    ipr=np.sum(p*p,axis=1); peak=p.max(axis=1)
    with np.errstate(divide='ignore',invalid='ignore'):
        entropy=-np.sum(p*np.log(np.maximum(p,1e-300)),axis=1)/np.log(p.shape[1])
        pr=ipr**(-.25)
        loc=np.sqrt(p).sum(axis=1)/np.sqrt(peak)
    return np.stack((entropy,pr,loc),axis=1)

@lru_cache(maxsize=64)
def thresholds(d,draws=4096):
    rng=np.random.default_rng(np.random.SeedSequence([81731,d,draws]))
    return np.quantile(vector_stats(rng.normal(size=(draws,d))),.05,axis=0)

def fixed_rank_mle(x,k):
    x=np.sort(np.asarray(x,dtype=float))[::-1]
    if not 2<=k<=len(x) or x[k-1]<=0:raise ValueError('Insufficient resolved tail modes')
    cutoff=float(x[k-1])
    # Tied cutoff values are included to match the threshold definition.
    tail=x[x>=cutoff]; h=len(tail); den=float(np.log(tail/cutoff).sum())
    if den<=0:raise ValueError('Degenerate tail')
    return dict(alpha=1+h/den,k=h,cutoff=cutoff,fraction=h/len(x))

def vector_cutoff(w,min_modes=10):
    w=np.asarray(w,dtype=float)
    if w.ndim!=2 or min(w.shape)<2 or not np.isfinite(w).all():raise ValueError('Require finite 2D matrix')
    u,s,vh=np.linalg.svd(w,full_matrices=False);x=s*s;n=len(x)
    if x[0]<=0:raise ValueError('Zero spectrum')
    valid=x>x[0]*1e-12
    ul=vector_stats(u.T)<thresholds(w.shape[0]);vl=vector_stats(vh)<thresholds(w.shape[1])
    flags=valid & (ul.any(axis=1)|vl.any(axis=1))
    k=int(flags.sum())
    out=dict(k_localized=k,rank=n,resolved_rank=int(valid.sum()),localized_indices=np.flatnonzero(flags).tolist(),
             u_low_counts=ul[valid].sum(0).tolist(),v_low_counts=vl[valid].sum(0).tolist(),
             paired_low_count=int((valid&ul.any(1)&vl.any(1)).sum()),
             topk_localized=int(flags[:k].sum()),status='unresolved')
    if k>=min_modes and k<valid.sum():
        out.update(fixed_rank_mle(x,k),status='ok')
        bulk=x[~(x>=out['cutoff'])]
        out.update(scale=float(bulk.mean()),onset_ratio=float(out['cutoff']/bulk.mean()))
        out['alpha_in_initialization_range']=1.5<=out['alpha']<=4.5
    else:out['error']='Insufficient localized modes or no residual bulk'
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('weights');p.add_argument('out');a=p.parse_args()
    z=np.load(a.weights);records={k:vector_cutoff(z[k]) for k in z.files}
    Path(a.out).write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
