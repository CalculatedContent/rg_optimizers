"""Finite-step cutoff diagnostics with frozen WW clipping, using a descending ESD."""
import numpy as np
def profile(x,drop=0,floor=1.e-5):
    x=np.asarray(x,dtype=float)
    if x.ndim!=1 or np.any(np.diff(x)>=0) or not np.all((x>0)&np.isfinite(x)):raise ValueError("positive distinct descending ESD required")
    if not 0<=drop<len(x)-1:raise ValueError("invalid number of clipped leading modes")
    z=np.log(x[drop:][x[drop:]>floor])
    if len(z)<2:raise ValueError("insufficient eigenvalues above the WW floor")
    n=np.arange(2,len(z)+1)
    i=np.arange(1,len(z)+1)[None,:]
    beta=n/(z.cumsum()[1:]-n*z[1:])
    residual=np.exp(-beta[:,None]*np.maximum(z[None,:]-z[1:,None],0.))-i/n[:,None]
    plus=np.where(i<=n[:,None],residual,-np.inf).max(axis=1)
    minus=-np.where(i<=n[:,None],residual,np.inf).min(axis=1)
    d=np.maximum(plus,minus)
    exact=np.maximum(plus+1/n,minus)
    assert np.all((d<=exact+1.e-12)&(exact<=d+1/n+1.e-12))
    out={'k':n+drop,'n':n,'alpha':1+beta,'ww':d,'half':d+.5/n,'full':d+1/n,
         'exact':exact,'min20':np.where(n+drop>=20,d,np.inf)}
    return out
def decide(x,drop=0):
    p=profile(x,drop)
    out={}
    for method in ['ww','half','full','exact','min20']:
        j=len(p['k'])-1-np.argmin(p[method][::-1])
        if not np.isfinite(p[method][j]):continue
        out[method]=int(p['k'][j])
        out['alpha_'+method]=float(p['alpha'][j])
        out['distance_'+method]=float(p['ww'][j])
    out['erg']=int(np.flatnonzero(np.cumsum(np.log(x/x.mean()))<0)[0]+1)
    return out
def apportion(weights,total,cap=128):
    """Proportional Hamilton allocation. Cap oversized portions and reassign."""
    x=np.array(weights,float)
    if not np.all(x>0) or total>len(x)*cap or total<0:raise ValueError("invalid budget")
    target=np.zeros(len(x));active=np.ones(len(x),bool);residue=total
    while residue:
        target[active]=residue*x[active]/x[active].sum()
        over=(target>cap)&active
        if not over.any():break
        target[over]=cap;active[over]=False;residue-=over.sum()*cap
        if residue==0:target[active]=0
    r=np.floor(target).astype(int)
    r[np.argsort(r-target,kind='stable')[:total-r.sum()]]+=1
    assert r.sum()==total and r.max()<=cap
    return r
def by_score(scores,budget):
    a=np.asarray(scores)
    assert np.all(np.diff(a,axis=1)<=0)
    sel=np.argsort(-a.ravel(),kind='stable')[:budget]//a.shape[1]
    k=np.bincount(sel,minlength=len(a))
    assert sum(k)==budget
    return k
