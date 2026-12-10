"""Multiplicative spectral deformation for WeightWatcher. Research implementation.
Dependencies are NumPy and SciPy. Use analyze(W), analyze_esd(x,N,M) or head_product(Q,K).
N is the larger dimension, M the smaller. x contains M squared singular values.
All tail parameters are conditional, without a universal reporting threshold.
"""
from functools import lru_cache
import numpy as np
from scipy.special import expit,roots_legendre
from scipy.spatial.distance import cdist
from pathlib import Path
Q=np.array([.8,.50,.25,.12,.06,.03,.015,.0075])
def observed(x,q=Q):
    x=np.atleast_2d(x)
    if np.any(x<=0) or np.any(~np.isfinite(x)):raise ValueError('Supply all positive squared singular values of a square full-rank matrix')
    a=np.log(x)[:,None,:]
    q=q[None,:,None]
    v=np.median(a,axis=2,keepdims=True)+np.log((1-q)**2/q)
    lo=a.min(axis=-1,keepdims=True)+np.log((1-q)/q)-.01
    hi=a.max(axis=-1,keepdims=True)+np.log((1-q)/q)+.01
    for _ in range(65):
        g=expit(a-v)
        change=(g.mean(2,keepdims=True)-q)/np.maximum((g*(1-g)).mean(2,keepdims=True),1e-14)
        if abs(change).max()<1.e-10:break
        lo=np.where(change>0,v,lo)
        hi=np.where(change<0,v,hi)
        v1=v+change
        v=np.where(abs(change)<1.e-10,v,np.where((v1<=lo)|(v1>=hi),(lo+hi)/2,v1))
    else:raise RuntimeError("ridge inversion failed")
    # log of companion Stieltjes transform
    lr=np.log1p(-q)-v
    J=np.logaddexp(0,a-v).mean(2,keepdims=True)+np.log1p(-q)+q
    return stats(lr[:,:,0],J[:,:,0],q[0,:,0])
def stats(lr,J,q):
    return np.log(q/(1-q))-lr, (J+np.log1p(-q))/q
def templates(b,f,R=np.inf,q=Q):
    b=np.asarray(b).ravel()[:,None,None];f=np.asarray(f).ravel()[:,None,None]
    q=q[None,:,None]
    t,w=roots_legendre(48)
    L=np.minimum(32.,b*np.log(R))
    t=(t+1)*.5*L; wt=.5*L*w*np.exp(-t)/(-np.expm1(-L))
    y=t/b
    lr=np.log(q/(1-q))-f*np.minimum(1/b,2)
    for j in range(22):
        z=expit(lr+y);g=expit(lr)
        qp=f*np.sum(wt*z,axis=2,keepdims=True)+(1-f)*g
        dq=f*np.sum(wt*z*(1-z),axis=2,keepdims=True)+(1-f)*g*(1-g)
        d=(q-qp)/dq
        lr+=np.clip(d,-3.,3.)
        if abs(d).max()<2.e-10:break
    else:raise ValueError('population inversion failed')
    J=f*np.sum(wt*np.logaddexp(0,lr+y),axis=2,keepdims=True)+(1-f)*np.logaddexp(0,lr)
    return stats(lr[:,:,0],J[:,:,0],q[0,:,0])

@lru_cache(3)
def grid(R=np.inf):
    b,f=np.meshgrid(np.geomspace(.25,4.,121),np.linspace(0.1,1.,91)**2)
    b=b.ravel();f=f.ravel()
    u,l=map(np.vstack,zip(*(templates(b[i:i+600],f[i:i+600],R=R) for i in range(0,len(b),600))))
    return b,f,u,l

def design(sc,ex,mode=2):
    if mode!=2:raise ValueError('only the deformation curve objective is supported')
    return ex*np.sqrt(Q)

def fit(x,mode=2,R=np.inf,features=None):
    b,f,s,e=grid(R)
    if features is None:features=observed(x)
    sc,ex=features
    Z=design(s,e,mode)
    T=design(sc,ex,mode)
    idx=[];err=[]
    for i in range(0,len(T),160):
        dis=cdist(T[i:i+160],Z,'sqeuclidean')
        idx.extend(dis.argmin(1));err.extend(np.sqrt(dis.min(1)))
    idx=np.array(idx)
    scale=np.exp(sc[:,0]-s[idx,0])
    return np.c_[1+b[idx],f[idx],scale,err]

GRID=Q
template_fit=fit
from scipy.optimize import brentq
from scipy.special import expit, digamma, betaincinv

def white(c,q=GRID):
    if not (0<c<=1):raise ValueError('expected 0<c<=1')
    return (-np.log1p(-c*q)/(c*q)-1)

def transform(x,c,q=GRID):
    """Return log population scale at each soft rank and the deconvolved Jensen curve."""
    x=np.atleast_2d(np.asarray(x,dtype=float))
    q=np.atleast_1d(np.asarray(q,dtype=float))
    if not (0<c<=1) or np.any((q<=0)|(q>=1)):raise ValueError("invalid ratio or soft fraction")
    sc,D=observed(x,q)
    # sc=log(q*v/(1-q)^2) in the square helper.
    U=sc+np.log1p(-q)-np.log1p(-c*q)
    return U,D+white(1.,q)-white(c,q)

def raw(x,q=GRID):
    u,d=transform(x,1.,q)
    return u+np.log1p(-q),d+white(1.,q)

def fit_spectra(x,c,R=np.inf):
    """Analytic fit only. No finite-matrix adjustment or uncertainty calibration."""
    x=np.atleast_2d(x)
    return template_fit(x,mode=2,R=R,features=transform(x,c))

def logbias(N,M):
    return float(np.mean(digamma(np.arange(N-M+1,N+1)/2))+np.log(2./N))

def multiscale(x,c,t,order=4,b=2.):
    """Deconvolve q_H(t) for a dyadic stencil using negative real resolvents.
    Returns P_1 ... P_order and the corresponding local density slopes.
    Large order suffers from cancellation and small-t finite-size effects.
    """
    x=np.asarray(x,float)
    if x.ndim!=1 or np.any(x<=0) or t<=0 or b<=1 or not (0<c<=1) or order<1:
        raise ValueError("invalid inputs")
    lx=np.log(x)
    def popq(u):
        # 1-cq = u v. Solve (1-c)/v + c<1/(x+v)> = u in log v.
        def g(lv):
            return np.log((1-c)+c*expit(lv-lx).mean())-lv-np.log(u)
        if c==1 and np.logaddexp.reduce(-lx)-np.log(len(x))<=np.log(u):return np.nan
        lo=min(-np.log(u),lx.min())-45
        hi=-np.log(u)+.01
        v=brentq(g,lo,hi,xtol=1.e-13)
        return expit(lx-v).mean()
    p=np.array([popq(t*b**k) for k in range(order+1)])
    result=[]
    for j in range(1,order+1):
        e=np.log(p[1]/p[0])/np.log(b) if p[0]>0 and p[1]>0 else np.nan
        result.append((j,p[0],p[1],1+e if 0<e<j else np.nan))
        p=(b**j*p[:-1]-p[1:])/(b**j-1)
    return np.array(result)

def analyze_esd(x,N,M,reference=None):
    """Return an experimental layer record plus arrays in descending GRID order."""
    if M>N or M<2 or int(N)!=N or int(M)!=M:raise ValueError("expected integer N>=M>=2")
    x=np.asarray(x,float)
    if x.shape!=(M,) or not np.isfinite(x).all() or np.any(x<=0):raise ValueError("supply the whole positive spectrum")
    x=np.sort(x)[::-1]
    c=M/N
    U,D=transform(x,c)
    alpha,f,s,loss=fit_spectra(x,c)[0]
    h=np.asarray([fit_spectra(x,c,R=R)[0] for R in (20.,100.)])
    slope4=multiscale(x,c,.05/s)[-1,-1]
    L=float(np.log(x).mean()-logbias(N,M))
    if reference is not None and not (np.isfinite(reference) and reference>0):raise ValueError('invalid reference')
    r=float(reference) if reference is not None else s
    shape_resid=np.maximum(0.,-D).max()
    monotone_resid=np.maximum(0.,-np.diff((GRID*D[0])[::-1])).max()
    status='exploratory'
    if alpha<=1.25 or alpha>=5.:status='boundary'
    return dict(N=N,M=M,Q=N/M,msd_fit_status=status,msd_alpha_curve=alpha,msd_alpha4=slope4,msd_fraction=f,
                msd_scale=s,msd_loss=loss,msd_alpha_R20=h[0,0],msd_alpha_R100=h[1,0],
                msd_D_negative=shape_resid,msd_qD_reversal=monotone_resid,
                msd_trace_ref=r,msd_trace_ref_type='curve' if reference is None else 'provided',
                msd_trace_2=L-np.log(r)-f,msd_trace_fit=L-np.log(r)-f/(alpha-1),
                msd_D50=D[0,1],msd_D12=D[0,3]),dict(q=GRID.copy(),U=U[0],D=D[0],raw_D=D[0]+white(c))

def analyze(W,reference=None):
    W=np.asarray(W)
    if W.ndim!=2 or not np.isrealobj(W) or not np.isfinite(W).all():raise ValueError("expected finite real matrix")
    N,M=sorted(W.shape,reverse=True)
    if M<2:raise ValueError('too few modes')
    sv=np.linalg.svd(W.astype(float),compute_uv=False)
    if sv[-1]<=np.finfo(float).eps*sv[0]*N:raise ValueError('rank deficient, use a model with an atom at zero')
    return analyze_esd(sv**2,N,M,reference)

def head_product(Qh,Kh,draws=1000,seed=0):
    """Bilinear attention for one full-row-rank pair in PyTorch row convention.
    The raw product curve is invariant under reciprocal changes of head basis.
    The rotation comparison uses the specified coordinates.
    """
    Qh,Kh=np.asarray(Qh),np.asarray(Kh)
    if (Qh.ndim!=2 or Qh.shape!=Kh.shape or Qh.shape[0]>Qh.shape[1] or
        not np.isrealobj(Qh) or not np.isrealobj(Kh) or not np.isfinite([Qh,Kh]).all() or
        draws<1 or Qh.shape[0]<2):
        raise ValueError('Expected equal finite real arrays [head_dim,hidden_dim], at least two rows and draws>=1')
    m,n=Qh.shape
    uq,a,_=np.linalg.svd(Qh.astype(float),full_matrices=False)
    uk,b,_=np.linalg.svd(Kh.astype(float),full_matrices=False)
    if min(a[-1]/max(a[0],1e-300),b[-1]/max(b[0],1e-300))<=n*np.finfo(float).eps:
        raise ValueError('Both head projections must have full row rank')
    def spectrum(R):return np.linalg.svd(a[:,None]*R*b,compute_uv=False)**2/m
    y=spectrum(uq.T@uk)
    prod=raw(y)[1][0]
    pred=raw(a*a)[1][0]+raw(b*b)[1][0]
    score=lambda d:np.sqrt(np.mean(GRID*(d-pred)**2,axis=-1))
    rms=score(prod)
    rng=np.random.default_rng(seed)
    null=[]
    for r in range(0,draws,50):
        O,R=np.linalg.qr(rng.normal(size=(min(draws-r,50),m,m)))
        O*=np.sign(np.diagonal(R,axis1=1,axis2=2))[:,None,:]
        null.extend(score(raw(spectrum(O))[1]))
    null=np.asarray(null)
    return dict(rms=rms,haar_mean=null.mean(),ratio=rms/null.mean() if null.mean()>0 else np.nan,
                p_mc=(1+np.sum(null>=rms))/(draws+1),draws=draws),dict(
                q=GRID.copy(),product=prod,free=pred,residual=prod-pred,positive_esd=y,rotation_scores=null)


if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser()
    p.add_argument('matrix',help='full rank numeric .npy weight')
    p.add_argument('--reference',type=float)
    a=p.parse_args()
    row,z=analyze(np.load(a.matrix,allow_pickle=False),a.reference)
    print(json.dumps({**{k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in row.items()},**{k:v.tolist() for k,v in z.items()}},indent=2,allow_nan=False))
