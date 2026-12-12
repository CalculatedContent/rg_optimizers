#!/usr/bin/env python3
"""Independent EVT and covariance inversion research estimators.
No alpha=2 target, ERG objective, or use of validation perplexity.
"""
import argparse,csv,math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, minimize_scalar, linprog, lsq_linear, brentq
from scipy.stats import genpareto, gamma
from scipy.special import gammaln, logsumexp, expit
from scipy.interpolate import UnivariateSpline
from scipy.integrate import cumulative_trapezoid
import distinct
from distinct import metrics, hard, meanbulk, geo, mp, cost, hill, pack
from pilot import ww_reference
from grid import full_erg, ALPHAS
import weightwatcher_msd as msd

METHODS=("el_karoui_minimax","el_karoui_regularized","quest_quantile_inverse",
         "silverstein_density","two_sided_covariance","hill_bias_reduced",
         "pickands","dekkers_einmahl_de_haan","generalized_pareto",
         "truncated_pareto_mle","anderson_darling","bayesian_changepoint",
         "spline_log_density","pareto_ks","mp_null")

def smooth_bulk(x,m,n,k):
    r=len(x)-k
    if r<8 or k<8:return None
    mu=meanbulk(x,r);q=geo(m,n,r,"one")
    mc,md=mp(x,q,mu,True)
    return r,mu,q,mc,md

def ad_uniform(u):
    u=np.clip(np.sort(u),1e-9,1-1e-9);n=len(u);i=np.arange(1,n+1)
    return float(-n-np.sum((2*i-1)*(np.log(u)+np.log1p(-u[::-1])))/n)

def pareto_cdf(x,a,t,cap=None):
    z=np.maximum(np.log(x/t),0)
    F=-np.expm1(-(a-1)*z)
    if cap is not None:F=F/max(-np.expm1(-(a-1)*np.log(cap/t)),1e-14)
    return np.clip(F,0,1)

def cutoff_fit(x,m,n,k,method):
    bulk=smooth_bulk(x,m,n,k)
    if bulk is None:return None
    r,mu,q,mc,md=bulk;y=x[r:];t=y[0];z=np.log(y/t);ex=z[1:];N=len(x)
    if len(ex)<7 or ex.sum()<=0:return None
    cap=None;scale=None;xi=None;extra={}
    if method=="hill_bias_reduced":
        d=y[::-1];i=np.arange(1,len(d),dtype=float);g=i*np.log(d[:-1]/d[1:])
        best=None
        # Second-order regression on scaled log spacings, fixed rho grid.
        for rho in (-.5,-1.,-2.):
            A=np.column_stack([np.ones(len(i)),(i/k)**(-rho)])
            b=np.linalg.lstsq(A,g,rcond=None)[0]
            mse=np.mean((g-A@b)**2)
            if b[0]>0 and (best is None or mse<best[0]):best=mse,b[0],rho
        if best is None:return None
        a=1+1/best[1];extra["rho"]=best[2]
    elif method=="pickands":
        d=y[::-1];j=k//4
        if j<2:return None
        d1=d[j-1]-d[2*j-1];d2=d[2*j-1]-d[4*j-1]
        if min(d1,d2)<=0:return None
        g=np.log(d1/d2)/np.log(2)
        if g<=0:return None
        a=1+1/g
    elif method=="dekkers_einmahl_de_haan":
        M1=ex.mean();M2=np.mean(ex**2)
        if M2<=M1*M1:return None
        g=M1+1-.5/(1-M1*M1/M2)
        if g<=0:return None
        a=1+1/g
    elif method=="generalized_pareto":
        xi,_,scale=genpareto.fit(y[1:]-t,floc=0)
        if xi<=0 or scale<=0:return None
        a=1+1/xi
        extra.update(gpd_shape=float(xi),gpd_scale=float(scale))
    elif method=="truncated_pareto_mle":
        # Profiled finite upper endpoint at sample max; separate sensitivity
        # from the exact unbounded Pareto likelihood. Include threshold mode.
        cap=float(y[-1]*(1+1e-8));L=np.log(cap/t)
        if L<=0:return None
        def nll(a):return -(len(ex)*np.log(a-1)-(a-1)*ex.sum()-len(ex)*np.log(-np.expm1(-(a-1)*L)))
        a=float(minimize_scalar(nll,bounds=(1.02,8),method="bounded").x)
        extra["upper_endpoint"]=cap
    elif method=="anderson_darling":
        a=float(minimize_scalar(lambda a:ad_uniform(pareto_cdf(y[1:],a,t)),bounds=(1.02,8),method="bounded").x)
    else:a=hill(y)
    if not np.isfinite(a) or not 1.02<=a<=8:return None
    if method=="generalized_pareto":
        tc=genpareto.cdf(np.maximum(x-t,0),xi,loc=0,scale=scale)
    else:tc=pareto_cdf(x,a,t,cap)
    F=(r*mc+k*tc)/N
    p=np.zeros(N);p[r:]=1;b=1-p
    row=pack(method,x,F,p,b,mu,q,float(a),onset=float(t),**extra)
    # Compare each estimator across a coarse, predeclared cutoff grid.
    # Conditional KS is independent of ERG and the numerical value of alpha.
    emp=(np.arange(1,len(ex)+1)-.5)/len(ex)
    conditional=tc[r+1:]
    row["cutoff_loss"]=float(np.max(abs(conditional-emp))+.55*row["bulk_ks"]+.25/np.sqrt(k))
    row["cutoff_ad"]=ad_uniform(conditional)
    return row

def evt(x,m,n,method):
    N=len(x)
    # Vary rank, but avoid O(N) expensive GPD optimizations.
    ks=np.unique(np.rint(np.linspace(12,min(N-8,int(.85*N)),min(18,N-19))).astype(int)) if N>=20 else []
    cand=[]
    for k in ks:
        try:
            r=cutoff_fit(x,m,n,int(k),method)
            if r is not None:cand.append(r)
        except (ValueError,ArithmeticError,RuntimeError):continue
    if not cand:return None
    if method=="anderson_darling":
        return min(cand,key=lambda r:r["cutoff_ad"]/np.sqrt(r["k"])+.55*r["bulk_ks"]+.25/np.sqrt(r["k"]))
    return min(cand,key=lambda r:r["cutoff_loss"])

def bayes(x,m,n):
    N=len(x);lx=np.log(x);ks=np.arange(8,min(N-8,int(.85*N))+1)
    if not len(ks):return None
    # Gamma(shape=1,rate=1) weak prior on Pareto survival exponent;
    # uniform admissible cutoff prior, Beta(1,1) allocation prior.
    # Composite likelihood: eigenvalue dependence means credible bands
    # are conditional and require whole-matrix calibration.
    rows=[];logs=[];shapes=[];rates=[]
    for k in ks:
        r,mu,q,mc,md=smooth_bulk(x,m,n,int(k));t=x[r]
        # Approximate finite-size support via blurred MP and 0.5% broad
        # log-uniform background. Conditional below cutoff for bulk.
        span=max(lx[-1]-lx[0],1e-8)
        bg=np.clip((lx-lx[0])/span,0,1)
        F=.995*mc+.005*bg;pdf=.995*md*x+.005/span
        logbulk=np.log(np.maximum(pdf[:r],1e-300)).sum()-r*np.log(max(F[r],1e-12))
        z=lx[r+1:]-lx[r];h=1+len(z);rate=1+z.sum()
        tail=gammaln(h)-h*np.log(rate) # integrated exponential likelihood in log coordinate
        alloc=gammaln(k+1)+gammaln(r+1)-gammaln(N+2)
        # Order-statistic cutoff not independently sampled; omit its tail density.
        logs.append(logbulk+tail+alloc);shapes.append(h);rates.append(rate)
        a=1+h/rate
        rows.append(hard(x,m,n,int(k),alpha=float(a)))
    logp=np.asarray(logs);w=np.exp(logp-logsumexp(logp))
    rank=int(np.searchsorted(np.cumsum(w),.5));row=rows[rank]
    if row is None:return None
    sh,rt=np.array(shapes),np.array(rates)
    def quantile(p):
        return float(1+brentq(lambda v:np.sum(w*gamma.cdf(v,sh,scale=1/rt))-p,0,100))
    alpha=1+float(w@(sh/rt))
    row=hard(x,m,n,int(ks[rank]),alpha=alpha)
    row.update(method="bayesian_changepoint",alpha_lo=quantile(.025),alpha_hi=quantile(.975),
               rank_lo=int(ks[np.searchsorted(np.cumsum(w),.025)]),
               rank_hi=int(ks[np.searchsorted(np.cumsum(w),.975)]),
               conditional_credible=True)
    return row

def spline_density(x,m,n):
    N=len(x);lx=np.log(x);win=min(8,max(3,N//10))
    i=np.arange(N-win);j=i+win
    mid=(lx[i]+lx[j])/2;logden=np.log(win/N/np.maximum(lx[j]-lx[i],1e-12))
    u,ix=np.unique(mid,return_index=True);v=logden[ix]
    if len(u)<8:return None
    # Smoothing spline in log eigenvalue; bounded smoothing fixed ahead
    # of the holdout, estimate alpha=1-d log p_log/d log lambda.
    spl=UnivariateSpline(u,v,k=3,s=len(u)*.4**2)
    sl=spl.derivative(1)(u);curv=spl.derivative(2)(u)
    candidates=[]
    for k in np.unique(np.rint(np.linspace(12,min(N-8,int(.8*N)),min(20,N-19))).astype(int)) if N>=20 else []:
        sel=(u>=lx[N-k])&(u<=u[-1])
        if sel.sum()<5:continue
        a=1-float(np.median(sl[sel]))
        if not 1.02<=a<=8:continue
        row=hard(x,m,n,int(k),alpha=a)
        if row is None:continue
        obj=float(np.median(abs(sl[sel]-np.median(sl[sel])))+.3*np.median(abs(curv[sel]))+.5*row["bulk_ks"]+.4/np.sqrt(k))
        candidates.append((obj,row))
    if not candidates:return None
    row=min(candidates,key=lambda z:z[0])[1];row["method"]="spline_log_density"
    return row

def inverse_stieltjes(x,c,regularized=False):
    # El Karoui-style complex linear inversion of the MP equation:
    # E_H[tau*v/(1+tau*v)] = (1+z*v)/c, v=c*m+(c-1)/z.
    # A positive, normalized atomic population law on a log grid.
    # This is a finite-grid implementation, not the original published code.
    q=np.geomspace(max(x[0]*.15,1e-8),x[-1]*3,52)
    z=q*(-1+.6j);m=np.mean(1/(x[None,:]-z[:,None]),axis=1)
    v=c*m-(1-c)/z
    tau=np.geomspace(max(x[0]*.25,1e-9),x[-1]*3,64)
    A=(v[:,None]*tau[None,:])/(1+v[:,None]*tau[None,:])
    b=(1+z*v)/c
    A=np.vstack([A.real,A.imag]);b=np.r_[b.real,b.imag]
    if regularized:
        L=np.diff(np.eye(len(tau)),n=2,axis=0)
        o=lsq_linear(np.vstack([A,np.ones((1,len(tau)))*25,.012*L]),np.r_[b,25,np.zeros(len(L))],
                     bounds=(0,np.inf),max_iter=100,tol=1e-8)
        w=o.x;ok=o.success
    else:
        p=len(tau)
        AA=np.vstack([np.column_stack([A,-np.ones(len(A))]),np.column_stack([-A,-np.ones(len(A))])])
        o=linprog(np.r_[np.zeros(p),1.],A_ub=AA,b_ub=np.r_[b,-b],
                  A_eq=np.r_[np.ones(p),0][None,:],b_eq=[1.],bounds=(0,None),method="highs")
        if not o.success:return None
        w=o.x[:-1];ok=o.success
    w=np.maximum(w,0);w/=w.sum()
    return tau,w,float(np.sqrt(np.mean((A@w-b)**2))),bool(ok)

def forward(tau,w,c,ngrid=108):
    # Silverstein real-boundary parametrization. For u=a+ib,
    # z=u+c*u*E[tau/(u-tau)]. Solve Im(z)=0 for b>=0.
    # Analytic integrated Stieltjes transform yields F directly.
    tau=np.asarray(tau,float);w=np.asarray(w,float);w/=w.sum()
    a=np.unique(np.r_[np.geomspace(max(tau.min()*1e-7,1e-12),tau.max()*(2+2*np.sqrt(c)),ngrid),
                    (tau[:,None]*np.array([.96,1.,1.04])[None,:]).ravel()])
    d=a[:,None]-tau[None,:];ww=w*tau*tau
    with np.errstate(divide="ignore",invalid="ignore"):
        s0=np.sum(ww[None,:]/np.maximum(d*d,1e-300),axis=1)
    active=c*s0>1
    lo=np.maximum(a*1e-13,1e-16);hi=np.maximum(np.sqrt(c*np.sum(ww))*np.ones(len(a)),lo*2)
    for _ in range(34):
        b=np.sqrt(lo*hi)
        val=c*np.sum(ww[None,:]/(d*d+b[:,None]**2),axis=1)
        lo=np.where(val>1,b,lo);hi=np.where(val>1,hi,b)
    b=np.where(active,np.sqrt(lo*hi),0.)
    u=a+1j*np.maximum(b,a*1e-13)
    v=-1/u
    z=(u+c*u*np.sum(w[None,:]*tau[None,:]/(u[:,None]-tau[None,:]),axis=1)).real
    # Companion log-potential J=-vz-log(v)+cE log(1+tau*v)-1.
    J=-v*z-np.log(v)+c*np.sum(w[None,:]*np.log(1+v[:,None]*tau[None,:]),axis=1)-1
    F=-(J-(1-c)*np.log(-z-1j*np.maximum(abs(z)*1e-13,1e-15))).imag/(np.pi*c)
    keep=(z>0)&np.isfinite(F)&np.isfinite(z)
    if keep.sum()<5:raise ValueError("invalid forward support")
    ii=np.argsort(z[keep]);z=z[keep][ii];F=F[keep][ii]
    F=np.maximum.accumulate(np.clip(F,0,1))
    if F[0]>.03 or F[-1]<.97:raise ValueError("forward grid misses probability mass")
    return z,F

def pop_quantile(tau,w,u):
    i=np.argsort(tau);tau=np.asarray(tau)[i];w=np.asarray(w)[i];w=w/w.sum()
    return tau[np.minimum(np.searchsorted(np.cumsum(w),u,side="left"),len(tau)-1)]

def sample_quantile(z,F,u):
    # Interpolate strictly increasing CDF knots; avoid interpolating a
    # probability plateau across a spectral gap.
    keep=np.r_[True,np.diff(F)>1e-9];fp=F[keep];zp=z[keep]
    return np.interp(u,fp,zp,left=zp[0],right=zp[-1])

def latent_tail(tau,w,m):
    # Weighted finite population quantile proxy; exponent is conditional on
    # a Pareto approximation to reconstructed H, not the observed ESD.
    y=pop_quantile(tau,w,(np.arange(256)+.5)/256)
    if len(np.unique(y))<4:return None,0
    ref=ww_reference(y)
    if ref["alpha"] is None or not 1.02<=ref["alpha"]<=8 or ref["k"]<10:return None,0
    k=int(np.clip(round(ref["k"]*m/256),1,m))
    return float(ref["alpha"]),k

def covariance_row(method,x,m,n,tau,w,loss,ok=True,alpha=None,k=None,**extra):
    z,F=forward(tau,w,m/n)
    cf=np.interp(x,z,F,left=0,right=1)
    if alpha is None and k is None:alpha,k=latent_tail(tau,w,m)
    k=0 if k is None else int(k)
    rec=dict(method=method,alpha=alpha,k=k,indices=list(range(k)),score=cost(metrics(x,cf)),
             **metrics(x,cf),population_alpha=alpha,rank_convention="population_fraction_proxy",
             population_quantiles=pop_quantile(tau,w,np.array([.05,.25,.5,.75,.9,.95,.99])).tolist(),
             inverse_loss=float(loss),converged=bool(ok),**extra)
    return rec

def quest(x,m,n):
    # QuEST-inspired inversion: solve the numerical forward MP quantile map.
    # Equal-mass population knots (coarse), log-quantile loss, finite
    # differences; not Ledoit-Wolf's exact quantile-integrated Jacobian code.
    N=len(x);u=(np.arange(28)+.5)/28
    target=np.log(np.quantile(x,u));r=9
    wu=np.ones(r)/r;v=(np.arange(r)+.5)/r
    ek=inverse_stieltjes(x,m/n,True)
    initial=pop_quantile(ek[0],ek[1],v) if ek else np.quantile(x,v)
    lb=np.log(max(x[0]*.1,1e-10));ub=np.log(x[-1]*4)
    def residual(p):
        tau=np.exp(np.sort(p))
        try:
            z,F=forward(tau,wu,m/n,84)
            pred=sample_quantile(z,F,u)
            return np.r_[np.log(np.maximum(pred,1e-15))-target,.025*np.diff(np.sort(p),n=2)]
        except ValueError:return np.full(len(u)+r-2,8.)
    o=least_squares(residual,np.clip(np.log(initial),lb+1e-7,ub-1e-7),bounds=(lb,ub),
                    diff_step=2e-3,max_nfev=35,ftol=3e-4)
    tau=np.exp(np.sort(o.x));return covariance_row("quest_quantile_inverse",x,m,n,tau,wu,
         np.sqrt(np.mean(residual(o.x)**2)),o.success)

def population_family(a,f,s,onset=1.):
    u=(np.arange(40)+.5)/40
    tau=np.r_[s,s*onset*np.exp(-np.log1p(-u)/(a-1))]
    w=np.r_[1-f,np.full(len(u),f/len(u))]
    sel=w>0
    return tau[sel],w[sel]

def density_fit(x,m,n):
    # Spectrode-style use of Silverstein's support/density map, not an ODE
    # implementation of Dobriban's original package. Fit CDF and unbinned
    # local counts (the integral of predicted density over each interval).
    N=len(x);u=(np.arange(N)+.5)/N;win=min(12,max(3,N//8));i=np.arange(N-win);j=i+win
    def evaluate(p):
        a,f,ls,lt=p;tau,w=population_family(a,f,np.exp(ls),np.exp(lt))
        z,F=forward(tau,w,m/n,110)
        cf=np.interp(x,z,F,left=0,right=1)
        return tau,w,cf
    def residual(p):
        try:
            _,_,cf=evaluate(p)
            return np.r_[4*(cf-u),.25*np.log(np.maximum(cf[j]-cf[i],1e-9)/(win/N))]
        except (ValueError,ArithmeticError):return np.full(2*N-win,8.)
    # The population onset may differ from the normalized unit bulk variance.
    lo=[1.08,.001,np.log(max(x[0]*.1,1e-10)),0.]
    hi=[6.5,.999,np.log(x[-1]*2),np.log(20)]
    init=[2.4,.25,np.log(meanbulk(x,.75*N)),np.log(1.5)]
    o=least_squares(residual,np.clip(init,np.array(lo)+1e-6,np.array(hi)-1e-6),
       bounds=(lo,hi),diff_step=3e-3,max_nfev=40,ftol=5e-4,loss="soft_l1")
    tau,w,cf=evaluate(o.x);a,f,ls,lt=o.x
    return covariance_row("silverstein_density",x,m,n,tau,w,np.sqrt(np.mean(residual(o.x)**2)),
           o.success,alpha=float(a),k=int(round(f*m)),population_fraction=float(f),
           population_scale=float(np.exp(ls)),population_onset_ratio=float(np.exp(lt)))

def two_sided(x,m,n):
    # D_Y(q)-D_MP(q)=D_A(q)+D_B(c*q). This is exact in the
    # separable independent Gaussian limit. Two unknown factors are
    # not identifiable from one spectrum, so report both under a model,
    # swap ambiguity and an independent one-sided reference residual.
    c=m/n;q=msd.GRID;U,D=msd.transform(x,c);D=D[0]
    def values(p):
        a,f,b,g=p
        Ua,Da=msd.templates([a-1],[f],q=q)
        Ub,Db=msd.templates([b-1],[g],q=c*q)
        return Ua[0]+Ub[0],Da[0]+Db[0]
    def fun(p):return np.sqrt(q)*(values(p)[1]-D)
    best=None
    for init in ([2.4,.2,3.4,.2],[3.4,.2,2.4,.2],[2.4,.4,2.4,.4]):
        o=least_squares(fun,init,bounds=([1.25,.001,1.25,.001],[5.,1.,5.,1.]),max_nfev=60,ftol=1e-6)
        if best is None or o.cost<best.cost:best=o
    a,f,b,g=map(float,best.x);scale=float(np.exp(U[0,0]-values(best.x)[0][0]))
    one=msd.fit_spectra(x,c)[0]
    # No unique observed cutoff or single physical alpha. The slower
    # model tail is a hypothesis only; do not rank as identified exponent.
    return dict(method="two_sided_covariance",alpha=None,alpha_slow_model=min(a,b),
          alpha_A=a,alpha_B=b,fraction_A=f,fraction_B=g,product_scale=scale,
          inverse_loss=float(np.linalg.norm(fun(best.x))),one_sided_loss=float(one[3]),
          nonidentifiable=True,converged=bool(best.success),k=0,indices=[])

def fit_all(lam,shape,z=None,truth=None):
    lam=np.asarray(lam,float);m,n=sorted(shape);order=np.argsort(lam)
    full=lam[order];pos=full[full>max(full[-1],1e-300)*1e-12]
    base=dict(M=m,N=n,near_zero=m-len(pos))
    if len(pos)<20:return [dict(base,method=j,alpha=None,status="insufficient_modes") for j in METHODS]
    scale=np.median(pos);x=pos/scale;c=m/n
    mu=float(x.mean());cf,_=mp(x,c,mu,True)
    null=pack("mp_null",x,cf,np.zeros(len(x)),np.ones(len(x)),mu,c,None)
    def ek(regularized):
        if len(pos)!=m:return None
        fit=inverse_stieltjes(x,c,regularized)
        if fit is None:return None
        tau,w,loss,ok=fit
        return covariance_row("el_karoui_regularized" if regularized else "el_karoui_minimax",x,m,n,tau,w,loss,ok)
    def reference():
        r=ww_reference(x);k=r["k"];row=hard(x,m,n,k,alpha=r["alpha"])
        return dict(row,method="pareto_ks") if row is not None else dict(method="pareto_ks",alpha=r["alpha"],k=k,indices=list(range(k)))
    jobs={"el_karoui_minimax":lambda:ek(False),"el_karoui_regularized":lambda:ek(True),
      "quest_quantile_inverse":lambda:quest(x,m,n) if len(pos)==m else None,
      "silverstein_density":lambda:density_fit(x,m,n) if len(pos)==m else None,
      "two_sided_covariance":lambda:two_sided(x,m,n) if len(pos)==m else None,
      "bayesian_changepoint":lambda:bayes(x,m,n),"spline_log_density":lambda:spline_density(x,m,n),
      "pareto_ks":reference,"mp_null":lambda:null}
    for meth in ("hill_bias_reduced","pickands","dekkers_einmahl_de_haan","generalized_pareto","truncated_pareto_mle","anderson_darling"):
        jobs[meth]=lambda meth=meth:evt(x,m,n,meth)
    rows=[]
    for meth in METHODS:
        try:
            row=jobs[meth]()
            if row is None:row=dict(method=meth,alpha=None,status="unresolved")
            else:
                row["status"]="ok" if row.get("converged",True) else "nonconverged"
                for k in ("bulk_mean","onset","upper_endpoint","population_scale","product_scale","gpd_scale"):
                    if row.get(k) is not None:row[k]*=scale
                if row.get("population_quantiles") is not None:row["population_quantiles"]=(np.asarray(row["population_quantiles"])*scale).tolist()
                if row.get("score") is not None:row["gain_mp"]=null["score"]-row["score"]
                idx=row.get("indices",[]);row.update(full_erg(full,row.get("k",0),idx))
                if truth is not None:
                    target=np.asarray(truth)[order][::-1]==1;sel=np.zeros(m,bool);sel[idx]=True
                    tp=int(np.sum(sel&target));fp=int(np.sum(sel&~target));fn=int(np.sum(~sel&target))
                    row["tail_f1"]=2*tp/max(1,2*tp+fp+fn)
        except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError,TypeError,IndexError) as e:
            row=dict(method=meth,alpha=None,status="error",error=str(e))
        rows.append(dict(base,**row))
    return rows

def cov_panel(a,rows):
    m,n=a.shape
    for split,seed in (("calibration",a.seed+500000),("holdout",a.seed+600000)):
        rng=np.random.default_rng(seed)
        for case in ("one_sided_population","two_sided_population","nonpareto_population"):
            for alpha in (1.4,1.7,2.,2.3,3.,4.):
                for trial in range(a.reps):
                    f=(.1,.25,.7)[trial%3];k=max(1,round(f*m));l=max(1,round(f*n))
                    A=np.r_[np.ones(m-k),1+rng.pareto(alpha-1,k)]
                    B=np.ones(n);b=None
                    if case=="two_sided_population":
                        b=3.2 if alpha<2.5 else 1.8
                        B[-l:]=1+rng.pareto(b-1,l)
                    elif case=="nonpareto_population":A[-k:]=rng.lognormal(.8,1,k)
                    G=rng.normal(size=(m,n))/np.sqrt(n)
                    X=np.sqrt(A)[:,None]*G*np.sqrt(B)[None,:]
                    lam=np.linalg.svd(X,compute_uv=False)**2
                    meta=dict(cohort="synthetic",case=case,split=split,seed=seed,trial=trial,
                              truth_alpha=None,truth_population_alpha=alpha if case=="one_sided_population" else None,
                              truth_A=alpha if case=="two_sided_population" else None,truth_B=b,
                              truth_fraction=f,population_truth_quantiles=np.quantile(A,[.05,.25,.5,.75,.9,.95,.99]).tolist())
                    rows.extend(dict(meta,**r) for r in fit_all(lam,(m,n)))
        print("covariance",split,len(rows),flush=True)

def smoke():
    for c in (1.,.5,.1):
        z,F=forward(np.array([1.]),np.array([1.]),c,256)
        x=np.linspace(max((1-np.sqrt(c))**2,.001),(1+np.sqrt(c))**2,100)
        y=np.interp(x,z,F,left=0,right=1);exact=mp(x,c,1)[0]
        e=np.max(abs(y-exact));print("MP forward validation",c,e,flush=True)
        assert e<.045
    rng=np.random.default_rng(12)
    for m,n in ((32,32),(32,64)):
        A=np.r_[np.ones(m-10),1+rng.pareto(1.2,10)]
        lam=np.linalg.svd(np.sqrt(A)[:,None]*rng.normal(size=(m,n))/np.sqrt(n),compute_uv=False)**2
        rows=fit_all(lam,(m,n))
        assert len(rows)==len(METHODS)
        errors=[(r["method"],r.get("error")) for r in rows if r["status"]=="error"]
        if errors:raise RuntimeError(str(errors))
        assert all(next(r for r in rows if r["method"]==j)["status"] in ("ok","nonconverged") for j in ("el_karoui_minimax","el_karoui_regularized","quest_quantile_inverse","silverstein_density","two_sided_covariance","bayesian_changepoint"))
    print("smoke passed",len(METHODS),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--shape",nargs=2,type=int);p.add_argument("--case",default="nulls")
    p.add_argument("--seed",type=int,default=43121);p.add_argument("--reps",type=int,default=6)
    p.add_argument("--inputs",type=Path);p.add_argument("--cohort",default="unknown");p.add_argument("--out",type=Path);p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.smoke:smoke();return
    a.out.mkdir(parents=True,exist_ok=True);rows=[];distinct.fit_all=fit_all
    if a.shape and a.case=="covariance":cov_panel(a,rows)
    elif a.shape:distinct.synthetic(a,rows)
    else:distinct.real(a,rows)
    with (a.out/"fits.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=sorted({k for r in rows for k in r}));writer.writeheader();writer.writerows(rows)
    print("COMPLETED",len(rows),flush=True)
if __name__=="__main__":main()
