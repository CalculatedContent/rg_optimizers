"""Paired MP/Pareto estimators. Alpha denotes the ESD PDF exponent.

Likelihoods are marginal/composite likelihoods, not the joint eigenvalue law.
All candidates use only observed spectra. Neither alpha=2 nor ERG is a fit target.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'power_law_fit'))
import grid, distinct
from pilot import ww_reference
from benchmark_diagnostics import cdf_ks

BASELINES=('MLE','hard_mp_slope','soft_mp_slope')
NEW=('hard_mp_mle','soft_mp_mle','hard_deflated_mle','soft_deflated_mle',
     'posterior_weighted_hill','mp_hill_plateau','hard_mp_spacing',
     'soft_mp_ad','hard_mp_logbin_likelihood','soft_mp_density_derivative')
EXTRA=('legacy_multiplicative_scale','legacy_multiplicative_matrix','legacy_soft_em')
METHODS=BASELINES+NEW+EXTRA
EPS=1e-12

def mle_reference(x):
    r=ww_reference(x)
    k=int(r.get('k') or 0)
    return dict(r,method='MLE',status='ok' if k else 'unresolved',
                indices=list(range(k)),tail_onset=float(x[-k]) if k else None,
                baseline_convention='original benchmark Clauset-style Pareto MLE/KS; minimum 10 modes')

def gap_gate(x,shape,ref):
    # Fixed, predeclared gate; never uses the planted label or alpha=2.
    n=len(x); k=int(ref.get('k') or 0); r=n-k
    if k<10 or r<10:return dict(gap_gate=False,gap_reason='insufficient_bulk_or_tail')
    b=x[:r];t=x[r];mu=float(b.mean());ratio=float(t/b[-1])
    # Compare original and both effective aspect-ratio conventions.
    m,N=sorted(shape)
    choices=[m/N,r/N,r/max(N-m+r,r)]
    fits=[]
    for q in choices:
        q=float(np.clip(q,1e-4,1))
        F,_=grid.mp_values(b,q,mu)
        edge=mu*(1+np.sqrt(q))**2
        fits.append((cdf_ks(F),q,edge))
    D,q,edge=min(fits)
    passed=(ratio>=1.5 and t>=1.10*edge and b[-1]<=1.12*edge
            and D<=max(.10,1.36/np.sqrt(r)) and ref['ks']<=1.36/np.sqrt(k))
    return dict(gap_gate=bool(passed),gap_reason='verified_gap' if passed else 'overlap_or_inconclusive',
                baseline_gap_ratio=ratio,gap_bulk_ks=float(D),gap_bulk_q=q,gap_bulk_mean=mu,
                gap_mp_edge=float(edge))

def gap_result(row,ref,g):
    out=dict(row,**g)
    out.update(ungated_alpha=row.get('alpha'),ungated_rank=row.get('k'),
               ungated_status=row.get('status'),ungated_mixture_ks=row.get('mixture_cdf_ks'))
    if g['gap_gate']:
        k=ref['k']
        out=dict(method=row['method'],**g,alpha=ref['alpha'],k=k,indices=list(range(k)),
                 posterior_indices=list(range(k)),posterior_k=k,expected_tail_count=float(k),
                 q=g['gap_bulk_q'],bulk_mean=g['gap_bulk_mean'],tail_onset=ref['tail_onset'],
                 status='ok',converged=True,ungated_alpha=row.get('alpha'),ungated_rank=row.get('k'),
                 ungated_status=row.get('status'),ungated_mixture_ks=row.get('mixture_cdf_ks'))
    return out

def mixture(x,theta,shape,family,deflated=False):
    a,lt,pi,lmu,qfree=theta
    t,mu=np.exp(lt),np.exp(lmu)
    q=np.clip(len(x)*(1-pi)/max(shape) if deflated else qfree,1e-4,1)
    mc,md=grid.mp_values(x,q,mu)
    tc,td=grid.tail_values(x,family,a,t,1.)
    return (1-pi)*mc+pi*tc,(1-pi)*md,pi*td,mu,float(q),float(t)

def pack(method,x,theta,shape,family,deflated,success,objective=None):
    cf,b,d,mu,q,t=mixture(x,theta,shape,family,deflated)
    dens=b+d; post=np.divide(d,dens,out=np.zeros_like(d),where=dens>0)
    idx=np.flatnonzero(post[::-1]>=.5)
    k=len(idx); a=float(theta[0]);pi=float(theta[2])
    support=int(np.sum(dens<=0))
    status='ok' if success else 'nonconverged'
    if support and method.endswith('mle'):status='unresolved_support'
    # No forced detection on an MP null. An exponent is not reported without
    # enough posterior mass to estimate it.
    if k<5 or post.sum()<5:
        idx=np.array([],int);k=0;a=None
    return dict(method=method,status=status,converged=bool(success),alpha=a,k=k,
                indices=idx.tolist(),posterior_indices=idx.tolist(),posterior_k=k,
                expected_tail_count=float(post.sum()),tail_weight=pi,tail_onset=t,
                q=q,bulk_mean=mu,mixture_cdf_ks=cdf_ks(cf),
                overlap=float(np.mean(2*np.minimum(post,1-post))),
                support_violations=support,native_objective=objective,
                posterior_rank_order=np.argsort(-post[::-1],kind='stable').tolist(),
                marginal_nll_per_mode=float(-np.log(np.maximum(x*dens,1e-300)).mean()))

def optimize(x,shape,method,family,criterion,deflated=False,seed_fit=None):
    # Median scale used outside this function. Optimize log-scale densities;
    # the x Jacobian is independent of parameters.
    n=len(x); emp=(np.arange(n)+.5)/n; lx=np.log(x)
    w=max(3,min(12,n//8)); i=np.arange(n-w);j=i+w
    dx=np.maximum(lx[j]-lx[i],.06)
    # Fixed log bins, no clipping of observed counts; include under/overflow.
    edges=np.exp(np.linspace(lx[0],lx[-1],max(7,min(21,int(np.sqrt(n))+1))))
    edges=np.unique(np.r_[0.,edges[1:-1],np.inf])
    counts=np.histogram(x,bins=edges)[0]
    finite=edges[1:-1]
    bounds=[(1.02,8.),(lx[0]-1.5,lx[-1]),(0.,.95),
            (lx[0]-2.,lx[-1]+1.),(1e-3,1.)]
    if deflated:bounds[-1]=(1.,1.)
    def objective(v):
        F,b,d,_,_,_=mixture(x,v,shape,family,deflated)
        if criterion=='mle':
            z=x*(b+d)
            # Strict likelihood: missing support is a feasibility failure.
            bad=z<=0
            return float(-np.log(np.maximum(z,1e-300)).mean()+1000*bad.mean())
        if criterion=='spacing':
            return float(-np.log(np.maximum(np.diff(np.r_[0.,F,1.]),1e-14)).mean())
        if criterion=='ad':
            F=np.clip(F,1e-12,1-1e-12)
            return float(-n-np.mean((2*np.arange(1,n+1)-1)*(np.log(F)+np.log1p(-F[::-1]))))
        if criterion=='bin':
            G,*_=mixture(finite,v,shape,family,deflated)
            p=np.maximum(np.diff(np.r_[0.,G,1.]),1e-14)
            return float(-np.dot(counts,np.log(p))/n)
        if criterion=='derivative':
            obs=np.log((w/n)/dx)
            pred=np.log(np.maximum(F[j]-F[i],1e-14)/dx)
            mid=(lx[j]+lx[i])/2
            dmid=np.maximum(mid[w:]-mid[:-w],.08)
            slope=((pred[w:]-pred[:-w])-(obs[w:]-obs[:-w]))/dmid
            # Robust local log-density derivative plus CDF and density.
            huber=lambda e:np.mean(np.sqrt(1+e*e)-1) if len(e) else 0.
            return float(16*np.mean((F-emp)**2)+.2*huber(pred-obs)+.1*huber(slope))
        raise ValueError(criterion)
    starts=[]
    if seed_fit is not None:
        starts.append(np.asarray(seed_fit,float))
    for frac in (.2,.4):
        r=max(4,min(n-1,int(n*(1-frac))))
        q=1. if family=='sharp' and not deflated else min(1.,r/max(shape))
        mu=max(float(x[:r].mean()),float(x[r-1]/(1+np.sqrt(q))**2)*1.02)
        starts.append(np.array([2.4,np.log(x[r]),frac,np.log(mu),q]))
    best=None
    lo=np.array([v[0] for v in bounds]);hi=np.array([v[1] for v in bounds])
    # Powell handles sharp cutoff/support boundaries; multistart avoids a single
    # initialization. An explicitly reported finite evaluation budget is used.
    for start in starts:
        v=np.clip(start,lo,hi)
        opt=minimize(objective,v,bounds=bounds,method='Powell',
                     options=dict(maxiter=55,maxfev=900,xtol=2e-4,ftol=2e-5))
        if np.isfinite(opt.fun) and (best is None or opt.fun<best.fun):best=opt
    if best is None:raise RuntimeError('no finite optimum')
    row=pack(method,x,best.x,shape,family,deflated,best.success,float(best.fun))
    row.update(optimizer_evaluations=int(best.nfev),optimizer_message=str(best.message),
               optimization_family=family,optimization_criterion=criterion,
               effective_geometry='deflated' if deflated else 'free')
    return row,best.x

def weighted_hill(x,shape,theta,plateau=False):
    F,b,d,mu,q,t=mixture(x,theta,shape,'soft')
    p=np.divide(d,b+d,out=np.zeros_like(d),where=(b+d)>0)
    z=np.log(x); n=len(x)
    # Conditional Pareto MLE above a threshold, with soft-mixture responsibilities
    # as fixed weights. This is not a fully iterated mixture likelihood.
    cuts=[int(np.searchsorted(x,t))]
    if plateau:
        cuts=list(np.unique(np.clip(np.rint(np.linspace(.45*n,.9*n,14)).astype(int),0,n-5)))
    est=[]
    for r in cuts:
        if r<0 or r>n-5:continue
        weights=p[r:];den=float(weights@(z[r:]-z[r]))
        if den<=0 or weights.sum()<5:continue
        a=1+float(weights.sum()/den)
        if not 1.02<=a<=8:continue
        est.append((r,a,float(weights.sum())))
    if not est:return dict(status='unresolved',alpha=None,k=0,indices=[])
    if plateau:
        # Select a stable Hill region using local exponent variation and fit KS,
        # rather than closeness to any particular exponent.
        scored=[]
        for j,(r,a,mass) in enumerate(est):
            near=np.array([e[1] for e in est[max(0,j-1):j+2]])
            w=p[r:];u=(np.cumsum(w)-.5*w)/w.sum()
            c=-np.expm1(-(a-1)*(z[r:]-z[r]))
            scored.append((np.max(abs(u-c))+np.std(near)/max(a-1,.02),r,a,mass))
        _,r,a,mass=min(scored)
    else:r,a,mass=est[0]
    post=p.copy();post[:r]=0
    ids=np.flatnonzero(post[::-1]>=.5)
    return dict(status='ok' if len(ids)>=5 else 'unresolved',converged=True,
                alpha=float(a) if len(ids)>=5 else None,k=int(len(ids)),indices=ids.tolist(),
                posterior_indices=ids.tolist(),posterior_rank_order=np.argsort(-post[::-1],kind='stable').tolist(),
                expected_tail_count=mass,tail_weight=float(post.mean()),tail_onset=float(x[r]),
                q=q,bulk_mean=mu,overlap=float(np.mean(2*np.minimum(post,1-post))),
                hill_weighted=True)

def fit_all(lam,shape,loc=None,fast=False):
    x=np.sort(np.asarray(lam,float))
    x=x[x>max(x[-1],1e-300)*1e-12] if len(x) else x
    if len(x)<16 or not np.all(np.isfinite(x)):
        return [dict(method=m,status='insufficient_modes',alpha=None,k=0,indices=[]) for m in METHODS]
    scale=float(np.median(x));y=x/scale
    ref=mle_reference(y); g=gap_gate(y,shape,ref)
    out=[dict(ref,**g)]
    def add(name,fn,gated=False):
        try:
            r=fn() or dict(status='unresolved',alpha=None,k=0,indices=[])
            r=dict(r,method=name)
            if 'status' not in r:r['status']='ok' if r.get('converged',True) else 'nonconverged'
        except Exception as exc:r=dict(method=name,status='error',error=str(exc),alpha=None,k=0,indices=[])
        if gated:r=gap_result(r,ref,g)
        out.append(r)
        return r
    for name,f in (('hard_mp_slope','sharp'),('soft_mp_slope','soft')):
        add(name,lambda f=f:grid.fit(y,shape,(f,'effective','free','survival_slope')))
    fits={}
    def optim(name,f,c,df=False,seed=None):
        def run():
            r,v=optimize(y,shape,name,f,c,df,seed)
            fits[name]=v
            return r
        add(name,run,True)
    optim('hard_mp_mle','sharp','mle')
    optim('soft_mp_mle','soft','mle')
    optim('hard_deflated_mle','sharp','mle',True,fits.get('hard_mp_mle'))
    optim('soft_deflated_mle','soft','mle',True,fits.get('soft_mp_mle'))
    for name,plateau in (('posterior_weighted_hill',False),('mp_hill_plateau',True)):
        add(name,lambda plateau=plateau:weighted_hill(y,shape,fits['soft_mp_mle'],plateau),True)
    optim('hard_mp_spacing','sharp','spacing',seed=fits.get('hard_mp_mle'))
    optim('soft_mp_ad','soft','ad',seed=fits.get('soft_mp_mle'))
    optim('hard_mp_logbin_likelihood','sharp','bin',seed=fits.get('hard_mp_mle'))
    optim('soft_mp_density_derivative','soft','derivative',seed=fits.get('soft_mp_mle'))
    m,n=sorted(shape)
    for name,fn in (('legacy_multiplicative_scale',distinct.product_scale),
                    ('legacy_multiplicative_matrix',distinct.product_matrix),
                    ('legacy_soft_em',distinct.em)):
        add(name,lambda fn=fn:fn(y,m,n))
    for r in out:
        for key in ('bulk_mean','tail_onset','onset','gap_bulk_mean','gap_mp_edge','upper_endpoint'):
            if r.get(key) is not None:r[key]=float(r[key]*scale)
    assert tuple(r['method'] for r in out)==METHODS
    return out
