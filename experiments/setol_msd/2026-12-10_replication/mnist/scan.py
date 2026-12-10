"""Reproduction of WW scan and clipping rules from the square companion study."""
import numpy as np
def scan(x,min_k=2):
    """Unbounded Pareto, KS on the left limits of empirical CDF as in WW."""
    m,n=x.shape
    logx=np.log(x);counts=(x>1e-5).sum(1)
    counts=np.maximum(counts,2)
    I=np.arange(m)
    best_d=np.ones(m)*np.inf;best_a=best_d.copy();best_k=np.zeros(m,int)
    rank=np.arange(n)+1;scale=logx.cumsum(1)
    for k in range(n,min_k-1,-1):
        # test all candidates. Ties favor more modes
        if k>counts.max():continue
        u=logx[:,k-1]; slope=k/np.maximum(1.e-15,scale[:,k-1]-k*u)
        diff=np.exp(-slope[:,None]*(logx[:,:k]-u[:,None]))-rank[:k]/k
        d=np.maximum(-diff.min(1),diff.max(1))
        ok=(d<best_d)&(k<=counts)
        best_d[ok]=d[ok];best_a[ok]=1+slope[ok];best_k[ok]=k
    return best_a,best_d,best_k
def ww(x):
    a,d,k=scan(x)
    afr=a.copy();kf=k.copy();df=d.copy();drops=np.zeros(len(x),int)
    sel=np.arange(len(a))
    for j in range(2,10):
        if not len(sel):break
        b,dc,kc=scan(x[sel,j:])
        use=b+1<a[sel]; take=sel[use]
        afr[take]=b[use];df[take]=dc[use];kf[take]=kc[use]+j;drops[take]=j
        sel=sel[(~use)&(b>2)]
    return dict(ww=a,k_ww=k,D_ww=d,clip=afr,k_clip=kf,dropped=drops,D_clip=df,ww_bc=1+(a-1)*(k-2)/k)
