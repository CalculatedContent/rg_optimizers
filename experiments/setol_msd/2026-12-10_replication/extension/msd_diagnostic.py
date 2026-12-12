"""Experimental diagnostic. Place next to weightwatcher_msd.py or in extension/.
The returned numerical slope is conditional. A non-MP spectrum need not be Pareto.
No ERG threshold or prediction data enter the slope. See README for calibration.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
try:
    from weightwatcher_msd import analyze_esd as msd_esd
except ModuleNotFoundError:
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from weightwatcher_msd import analyze_esd as msd_esd
_WHITE={(128,128):.023513330792077125,(300,784):.011169423285575464,
        (128,512):.02239804088240518,(100,300):.028166089898002178}
def _mp(x,c):
    q=np.sqrt(c)
    th=np.arccos(np.clip((1+c-x)/(2*q),-1,1))
    f=np.sin(th)/q+th*(1+c)/(2*c)
    f-=(1-c)/c*np.arctan2((1+q)*np.sin(th/2),(1-q)*np.cos(th/2))
    return np.clip(f/np.pi,0,1)
@lru_cache(8)
def _shape(m,n):
    k=np.arange(4,m-m//4+1)
    b=m-k;p=b/m;c=m/n
    th=np.linspace(0,np.pi,32769)
    F=_mp(1+c-2*np.sqrt(c)*np.cos(th),c)
    t=np.interp(p,F,th)
    mu=(t-np.sin(t)*np.cos(t))/(np.pi*p)
    return k,b,p[:,None],mu[:,None]
def body(x,n):
    """Experimental three-family fit for the lower part of a full positive ESD.
    n is the long dimension. Lower and upper limits are a sensitivity range.
    """
    x=np.asarray(x,dtype=float)
    if x.ndim!=1 or not np.all(np.isfinite(x)&(x>0)) or len(x)>n or len(x)<16 or int(n)!=n:
        raise ValueError("Supply M>=16 positive squared singular values and integer N>=M.")
    y=np.sort(x);m=len(x);c=m/n
    if not np.all(np.diff(y)>0):raise ValueError("Tied spectra require a separate procedure.")
    if (m,n) not in _WHITE:return dict(status='uncalibrated',rank=None,lower_alpha=None)
    i=np.arange(1,m+1);k,b,p,mu=_shape(m,n)
    def ks(f,j):return np.where(i<=j,np.maximum(f-(i-1)/j,i/j-f),0).max(axis=-1)
    d0=ks(_mp(y/y.mean(),c),m)
    if d0<=_WHITE[m,n]:
        return dict(status='white-compatible',rank=None,lower_alpha=None,white_D=d0)
    z=y[None,:]/(np.cumsum(y)[b-1]/b)[:,None]
    D=np.stack([ks(_mp(z,c),b[:,None]),ks(_mp(z,b[:,None]/n),b[:,None]),
                ks(np.minimum(_mp(z*mu,c)/p,1.),b[:,None])])
    f,r=np.unravel_index(D.argmin(),D.shape)
    h=int(k[r]);cand=k[D.min(axis=0)<=D[f,r]+1/b[r]]
    u=np.log(y[::-1][:h]/y[-h]);a=1+(h-2)/u.sum()
    surv=np.exp(-(h/u.sum())*u)
    dt=ks(surv,h) if h==m else np.maximum(surv-(i[:h]-1)/h,i[:h]/h-surv).max()
    ok_body=D[f,r]*b[r]/np.log(b[r])<=.5943793213274308
    ok_tail=dt*np.sqrt(h)<=1.3195422703572297
    stable=(cand.max()-cand.min())/h<=.5
    accept=ok_body and ok_tail and stable
    return dict(status='sharp-candidate' if accept else 'unresolved',rank=h if accept else None,
                lower_alpha=a,candidate=h,bulk_family=['same','ambient','censored'][f],white_D=d0,
                body_D=D[f,r],tail_D=dt,low=int(cand.min()),high=int(cand.max()),
                body_ok=bool(ok_body),tail_ok=bool(ok_tail),stable=bool(stable))
def diagnose_esd(x,n):
    """Return all diagnostics. For an unresolved onset the filtered exponent is exploratory."""
    d=body(x,n);r,_=msd_esd(x,n,len(x))
    a=r['msd_alpha4']
    use=d['status']
    selected=None if use=='white-compatible' else d['lower_alpha'] if use=='sharp-candidate' else a
    if selected is not None and not np.isfinite(selected):selected=None
    v=np.sort(np.asarray(x,dtype=float))[::-1]
    g=np.flatnonzero(np.log(v/v.mean()).cumsum()<0)
    return {**d,'alpha_candidate':selected,'alpha4':a,'curve':r['msd_alpha_curve'],'erg_rank':int(g[0]+1) if len(g) else None}
def diagnose(W):
    W=np.asarray(W,dtype=float)
    if W.ndim!=2:raise ValueError("Provide one matrix.")
    return diagnose_esd(np.linalg.svd(W,compute_uv=False)**2,max(W.shape))
def compress_qk(Q,K,budget,head_width=32):
    """Rows stack heads and columns are input coordinates. Budget counts operator
    modes across the supplied heads. Return pairs of small Q and K factors.
    Always preserve the original score denominator sqrt(head_width).
    """
    Q,K=(np.asarray(w,dtype=float) for w in (Q,K))
    if Q.ndim!=2 or Q.shape!=K.shape or head_width<1 or Q.shape[0]%head_width or Q.shape[1]<head_width or int(budget)!=budget or not 0<=budget<=len(Q):
        raise ValueError('Inconsistent head layout or budget.')
    items=[]
    for j in range(0,len(Q),head_width):
        u,s,v=np.linalg.svd(Q[j:j+head_width].T@K[j:j+head_width],full_matrices=False)
        items.append((u[:,:head_width],s[:head_width],v[:head_width,:]))
    order=np.argsort(-np.concatenate([z[1] for z in items]),kind='stable')
    counts=np.bincount(order[:int(budget)]//head_width,minlength=len(items))
    return [((u[:,:r]*np.sqrt(s[:r])).T.astype('f'),(np.sqrt(s[:r])[:,None]*v[:r]).astype('f')) for (u,s,v),r in zip(items,counts)]
