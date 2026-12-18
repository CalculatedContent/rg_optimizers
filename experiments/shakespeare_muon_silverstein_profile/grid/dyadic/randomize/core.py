"""Standalone float64 WW 0.9.3 random_distance and permutation trap diagnostics.
See verify.py for direct numerical comparisons with the pinned WW source.
"""
import numpy as np
from scipy import optimize,stats
from sklearn.neighbors import KernelDensity

SEEDS=(19,37,59,83,107)
def distance(x,y):
    m=(x+y)/2
    return float(np.sqrt((stats.entropy(x,m)+stats.entropy(y,m))/2))

def spectrum(w):
    return np.sort(np.linalg.svd(w,compute_uv=False))**2

def mp(evals,m,n):
    """Reuse a single bandwidth-0.1 linear KDE for the WW MP range fit."""
    q=n/m
    scale=np.sqrt(len(evals))/np.sqrt(np.sum(evals))
    v=evals*(scale*scale)
    s0=np.sqrt(np.max(v)/np.square(1+1./np.sqrt(q)))
    values=np.sqrt(v) if q==1 else v
    kde=KernelDensity(kernel='linear',bandwidth=.1).fit(values.reshape(-1,1))
    x=np.linspace(0,np.max(values)+.5,1000)
    y=np.exp(kde.score_samples(x[:,None]))
    good=y>.01
    x=x[good];y=y[good]
    if not len(y):raise ValueError('No populated KDE support')
    mode=x[np.argmax(y)]
    if q==1:
        circle=np.sqrt(np.maximum(0.,4-x*x))
    def residual(p):
        s=np.asarray(p).reshape(-1,1)
        with np.errstate(invalid='ignore',divide='ignore',over='ignore'):
            if q==1:
                # Match the pinned quarter_circle_fun, including its fixed support.
                f=circle/(np.pi*s*s)
                return np.sum((f-y)**2,axis=1)
            else:
                a=np.power(s*(1-np.sqrt(1/q)),2)
                b=np.power(s*(1+np.sqrt(1/q)),2)
                bad=(b<mode)|(b>x[-1])|(a>mode)
                f=np.nan_to_num((1/(2*np.pi*s*s*x*(1/q)))*np.sqrt((b-x)*(x-a)))
                return np.where(bad.ravel(),1.e6*len(y),np.sum((f-y)**2,axis=1))
    grid=np.mgrid[slice(.05*s0,2.*s0,.01*s0)]
    best=grid[np.argmin(residual(grid))]
    sigma=float(optimize.fmin(lambda p:residual(p)[0],[best],disp=False)[0])
    upper=(sigma*(1+1/np.sqrt(q)))**2
    tw=1/np.sqrt(q)*np.power(upper,2/3)*np.power(m,-2/3)
    cutoff=upper+np.sqrt(tw)
    return int((v>cutoff).sum()),sigma,float(cutoff/(scale*scale))

def shuffle(w,rng):
    a=w.flatten()
    rng.shuffle(a)
    return a.reshape(w.shape)

def measure(label,W,seeds=SEEDS,reference=None):
    w=np.asarray(W,dtype=np.float64)
    m,n=sorted(w.shape)
    if not np.all(np.isfinite(w)) or np.std(w)==0:raise ValueError(label)
    x=spectrum(w)
    rel=''
    if reference is not None:
        a=np.sort(np.asarray(reference,dtype=np.float64))
        rel=float(np.linalg.norm(a-x)/np.linalg.norm(x))
        if rel>1.e-9: raise ValueError((label,rel))
    mean=float(np.mean(w));sd=float(np.std(w))
    records=[]
    for j,seed in enumerate(seeds):
        rng=np.random.RandomState(int(seed))
        perm=shuffle(w,rng)
        raw=spectrum(perm)
        cent=spectrum(perm-mean)
        count,sig,edge=mp(raw,m,n)
        cc,csig,cedge=mp(cent,m,n)
        if not j:
            first=raw
            pooled=np.sort(np.concatenate([first]+[spectrum(shuffle(w,rng)) for _ in range(4)])) if m<100 else first
            num=mp(pooled,m,n)[0] if m<100 else count
        records.append(dict(label=label,seed=seed,rand_distance=distance(x,raw),
                            raw_traps=count,raw_sigma=sig,raw_cutoff=edge,raw_max=raw[-1],
                            center_traps=cc,center_sigma=csig,center_cutoff=cedge,center_max=cent[-1]))
    distances=[r['rand_distance'] for r in records]
    raw_hits=sum(r['raw_traps']>0 for r in records)
    center_hits=sum(r['center_traps']>0 for r in records)
    row=dict(label=label,m=m,n=n,rand_distance=distances[0],rand_mean=np.mean(distances),
             rand_sd=np.std(distances,ddof=1) if len(distances)>1 else 0.,
             ww_softrank=first[-1]/x[-1],ww_maxdist=x[-1]-first[-1],
             num_traps=num,raw_hits=raw_hits,center_hits=center_hits,
             raw_repeat=int(raw_hits>len(seeds)//2),center_repeat=int(center_hits>len(seeds)//2),
             mean=mean,sd=sd,relative_l2=rel)
    return row,records
