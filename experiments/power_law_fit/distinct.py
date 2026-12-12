#!/usr/bin/env python3
"""Distinct estimators, not hyperparameter variants. All alpha/ERG tests are independent."""
import argparse,csv,json,functools
from pathlib import Path
import numpy as np
from benchmark_diagnostics import cdf_ks
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares, minimize
from scipy.special import ndtr, softmax
from grid import mp_table,mp_values,tail_values,full_erg,generate,ALPHAS
from pilot import weights,ww_reference

METHODS=("pareto_ks","mp_null","sharp_joint","soft_joint","finite_joint","finger_joint",
         "density_slope","density_curvature","mp_subtract","two_ended",
         "deflate_one","deflate_two","em_posterior","max_spacing","localization",
         "multiplicative_scale","multiplicative_matrix","tempered","three_component",
         "four_component","lognormal_alt")
PL=set(METHODS)-{"mp_null","lognormal_alt"}
def meanbulk(x,r,offset=0):
    r=float(np.clip(r,1,len(x)-offset)); b=int(r);f=r-b
    return float((x[offset:offset+b].sum()+(f*x[offset+b] if offset+b<len(x) else 0))/r)
def geo(m,n,r,mode="one"):
    return float(np.clip(r/n if mode=="one" else r/(n-m+r) if mode=="two" else m/n,1e-4,1))
def mp(x,q,mu,blur=False):
    tab=mp_table(q)
    if not blur:return mp_values(x,q,mu,tab)
    # Positive mean-preserving finite-size edge softening, explicitly an approximation.
    s=np.exp(np.array([-.09,0,.09]));w=np.array([.2,.6,.2]);s/=w@s
    vals=[mp_values(x,q,mu*t,tab) for t in s]
    return sum(wi*v[0] for wi,v in zip(w,vals)),sum(wi*v[1] for wi,v in zip(w,vals))
def posterior(parts):
    d=sum(parts)
    return [np.divide(p,d,out=np.zeros_like(d),where=d>1e-300) for p in parts]
def metrics(x,c):
    n=len(x);u=(np.arange(n)+.5)/n;z=np.log(x)
    c=np.clip(c,0,1)
    w=min(8,max(3,n//10))
    i=np.arange(n-w);j=i+w;dx=np.maximum(z[j]-z[i],1e-10)
    mid=(z[j]+z[i])/2
    obs=np.log((w/n)/dx);pred=np.log(np.maximum(c[j]-c[i],1e-10)/dx)
    d=np.maximum(mid[w:]-mid[:-w],.08)
    sd=(pred[w:]-pred[:-w]-obs[w:]+obs[:-w])/d
    if len(sd)>w:
        cd=np.diff(sd,n=1)/np.maximum(np.diff(mid[w:]),.08)
    else:cd=np.array([0.])
    diff=np.diff(np.r_[0,c,1])*(n+1)
    return dict(mixture_cdf_ks=cdf_ks(c),cdf_rmse=float(np.sqrt(np.mean((c-u)**2))),
       spacing=float(np.mean(np.abs(np.log(np.maximum(c[j]-c[i],1e-10)/(w/n))))),
       density_slope_error=float(np.mean(np.minimum(abs(sd),8))) if len(sd) else 0.,
       density_curvature_error=float(np.mean(np.minimum(abs(cd),20))),
       max_spacing_loss=float(-np.mean(np.log(np.maximum(diff,1e-12)))))
def cost(d):return d["cdf_rmse"]+.035*d["spacing"]
def hill(y):
    y=np.asarray(y);return float(np.clip(1+(len(y)-1)/max(np.log(y/y.min()).sum(),1e-12),1.02,6.5))
def top_rank(p):
    k=0
    for v in p[::-1]:
        if v<.5:break
        k+=1
    return k
def pack(method,x,cf,p,b,mu,q,a,**extras):
    met=metrics(x,cf); tot=b.sum()
    mc,_=mp(x,q,mu)
    b_emp=(np.cumsum(b)-.5*b)/max(tot,1e-12)
    return dict(method=method,alpha=a,k=top_rank(p),posterior_k=int(np.sum(p>=.5)),
        indices=np.flatnonzero(p[::-1]>=.5).tolist(),q=q,bulk_mean=mu,
        bulk_mean_ratio=float(np.dot(b,x)/max(tot,1e-12)/mu),
        bulk_ks=float(np.max(np.abs(b_emp[b>1e-6]-mc[b>1e-6]))) if np.any(b>1e-6) else None,
        tail_mass=float(p.mean()),score=cost(met),**met,**extras)
def hard(x,m,n,k,mode="one",alpha=None,skip=0):
    r=len(x)-skip-k
    if r<8 or k<8:return None
    mu=meanbulk(x,r);q=geo(m,n,r,mode)
    y=x[r:len(x)-skip if skip else len(x)]
    a=hill(y) if alpha is None else alpha
    mc,md=mp(x,q,mu);tc,td=tail_values(x,"sharp",a,y[0],1.)
    p=np.zeros(len(x));p[r:len(x)-skip if skip else len(x)]=1
    b=np.zeros(len(x));b[:r]=1
    F=(r*mc+k*tc)/len(x)
    if skip:F+=np.where(x>=x[-1],skip/len(x),0)
    row=pack("hard",x,F,p,b,mu,q,a,onset=float(y[0]),finger_count=skip)
    if skip:row["k"]=k+skip
    return row
def best_scan(x,m,n,kind):
    # Complete cut search; each objective uses different local structure.
    N=len(x);ks=range(8,min(N-8,int(.8*N))+1)
    upper=x[-max(8,N//8):];a_upper=hill(upper)
    rows=[]
    for k in ks:
        h=hard(x,m,n,k,alpha=a_upper if kind=="two_ended" else None)
        if h is None:continue
        if kind=="density_slope":v=h["density_slope_error"]+.5*h["bulk_ks"]
        elif kind=="density_curvature":v=h["density_curvature_error"]+.7*h["density_slope_error"]+.5*h["bulk_ks"]
        elif kind=="max_spacing":v=h["max_spacing_loss"]+.2*h["bulk_ks"]
        else:v=h["bulk_ks"]+h["cdf_rmse"]+.1*h["spacing"]
        rows.append((v,h))
    if not rows:return None
    row=min(rows,key=lambda z:z[0])[1];row["method"]=kind
    return row
def subtract(x,m,n):
    seed=best_scan(x,m,n,"two_ended")
    if seed is None:return None
    k=seed["k"];r=len(x)-k;mu=seed["bulk_mean"];q=seed["q"]
    w=min(8,max(3,len(x)//12));i=np.arange(len(x)-w);j=i+w
    z=(np.log(x[i])+np.log(x[j]))/2
    dx=np.maximum(np.log(x[j]/x[i]),1e-12)
    mc,_=mp(x,q,mu)
    residual=(w/len(x)-(r/len(x))*(mc[j]-mc[i]))/dx
    sel=(residual>0)&(np.exp(z)>=x[r]*.7)
    if sel.sum()<5:return None
    slope=np.polyfit(z[sel],np.log(residual[sel]),1,w=np.sqrt(residual[sel]))[0]
    a=float(1-slope)
    if not 1.02<=a<=6.5:return None
    row=hard(x,m,n,k,alpha=a);row["method"]="mp_subtract";return row
def deflate(x,m,n,mode):
    r=len(x)
    for _ in range(100):
        if r<8:return None
        mu=meanbulk(x,r);q=geo(m,n,r,mode)
        edge=mu*(1+np.sqrt(q))**2
        # Finite-size safety margin, not fitted to alpha.
        nr=int(np.searchsorted(x,edge*(1+2*r**(-2/3)),side="right"))
        nr=min(r,nr)
        if nr==r:break
        r=nr
    row=hard(x,m,n,len(x)-r,mode=mode)
    if row:row["method"]="deflate_"+mode
    return row
def tempered_values(x,a,t,cut):
    # Integrate in log coordinate, with analytic exponential damping.
    z=np.linspace(0,max(20,np.log(x[-1]/t)+2),160)
    l=(1-a)*z-(t/cut)*np.exp(z)
    d=np.exp(l-l.max());c=np.r_[0,cumulative_trapezoid(d,z)]
    Z=c[-1]
    y=np.log(x/t);F=np.interp(y,z,c/Z,left=0,right=1)
    den=np.where(y>=0,np.exp(np.clip((1-a)*y-x/cut-l.max(),-745,700))/(Z*x),0)
    return F,den
def joint(x,m,n,kind):
    N=len(x);is_ln=kind=="lognormal_alt"
    family={"sharp_joint":"sharp","soft_joint":"soft","finite_joint":"finite","finger_joint":"sharp","tempered":"tempered","three_component":"sharp","four_component":"sharp","lognormal_alt":"lognormal"}[kind]
    skip=int(kind=="finger_joint")
    if skip and x[-1]/x[-2]<5:return None
    y=x[:-1] if skip else x
    if len(y)<16:return None
    extra=1 if kind=="three_component" else 2 if kind=="four_component" else 0
    # Independent unit-variance normalization: scale fixed to inferred lower
    # bulk moment, with low collapsed component excluded in four-component model.
    # Free parameters: tail exponent/onset/fraction, crossover and collapse masses.
    lo=[1.02,np.log(y[0]*.2),.001];hi=[6.5,np.log(y[-1]),.8];init=[2.4,np.log(np.quantile(y,.8)),.2]
    if family in ("finite","tempered","lognormal"):
        lo += [np.log(1.0001) if family=="finite" else np.log(.15)]
        hi += [np.log(1e4) if family=="finite" else np.log(100)]
        init += [np.log(2.) if family!="lognormal" else 0.]
    if extra:
        lo += [.001,np.log(y[0]),.12];hi += [.25,np.log(y[-1]),2.];init += [.07,np.log(np.median(y)),.5]
    if extra==2:
        lo += [.001,np.log(y[0]*.01),.15];hi += [.25,np.log(np.median(y)),2.];init += [.05,np.log(np.quantile(y,.05)),.6]
    u=(np.arange(len(y))+.5)/len(y);w=min(8,max(3,len(y)//10));i=np.arange(len(y)-w);j=i+w
    def unpack(p):
        a,t,pi=p[:3];t=np.exp(t);off=3
        e=np.exp(p[off]) if family in ("finite","tempered","lognormal") else 1.
        off+=int(family in ("finite","tempered","lognormal"))
        if family=="finite":e*=y[-1]
        if family=="tempered":e*=t
        if extra:pc,tc,sc=p[off:off+3];tc=np.exp(tc);off+=3
        else:pc,tc,sc=0.,1.,1.
        if extra==2:pz,tz,sz=p[off:off+3];tz=np.exp(tz)
        else:pz,tz,sz=0.,1.,1.
        mass=np.array([max(.01,1-pi-pc-pz),pi,pc,pz]);mass/=mass.sum()
        start=min(len(y)-1,int(len(y)*mass[3]))
        r=len(y)*mass[0]
        mu=meanbulk(y,r,start);q=geo(m,n,r)
        mc,md=mp(y,q,mu,True)
        if family=="tempered":pl,pd=tempered_values(y,a,t,e)
        else:pl,pd=tail_values(y,family,a,t,e)
        cc,cd=tail_values(y,"lognormal",2,tc,sc)
        zc,zd=tail_values(y,"lognormal",2,tz,sz)
        cf=mass@np.array([mc,pl,cc,zc])
        ps=posterior([mass[0]*md,mass[1]*pd,mass[2]*cd,mass[3]*zd])
        return cf,ps,mu,q,a,t,mass
    def residual(p):
        cf,*_=unpack(p)
        return np.r_[4*(cf-u),.25*np.log(np.maximum(cf[j]-cf[i],1e-10)/(w/len(y)))]
    p0=np.clip(init,np.array(lo)+1e-8,np.array(hi)-1e-8)
    opt=least_squares(residual,p0,bounds=(lo,hi),max_nfev=85,loss="soft_l1",f_scale=.5,ftol=1e-5)
    cf,ps,mu,q,a,t,mass=unpack(opt.x)
    b,p,bridge,collapse=ps
    if skip:
        cf=np.r_[cf*(N-1)/N,1];p=np.r_[p,0];b=np.r_[b,0]
    row=pack(kind,x,cf,p,b,mu,q,None if is_ln else float(a),onset=t,
             bridge_mass=float(mass[2]),collapse_mass=float(mass[3]),finger_count=skip,converged=bool(opt.success))
    if skip:row["k"]=top_rank(p[:-1])+1
    return row
def em(x,m,n):
    N=len(x);pi=.2;t=np.quantile(x,.8);a=2.4;mu=meanbulk(x,.8*N);q=geo(m,n,.8*N)
    for it in range(60):
        mc,md=mp(x,q,mu,True);tc,td=tail_values(x,"soft",a,t,1)
        b,p=posterior([(1-pi)*md,pi*td])
        # Finite-size MP null may have zero density; soft PL remains positive.
        if b.sum()<8 or p.sum()<3:return None
        newmu=float(b@x/b.sum());newpi=float(np.clip(p.mean(),.001,.85));newq=geo(m,n,b.sum())
        def objective(v):
            _,d=tail_values(x,"soft",v[0],np.exp(v[1]),1)
            return -float(p@np.log(np.maximum(d,1e-300)))/p.sum()
        opt=minimize(objective,[a,np.log(t)],bounds=[(1.02,6.5),(np.log(x[0]*.2),np.log(x[-1]))],method="L-BFGS-B")
        anew,tnew=opt.x[0],np.exp(opt.x[1])
        change=max(abs(np.log(newmu/mu)),abs(newpi-pi),abs(anew-a),abs(np.log(tnew/t)))
        mu,q,pi,a,t=newmu,newq,newpi,float(anew),tnew
        if change<1e-5:break
    mc,md=mp(x,q,mu,True);tc,td=tail_values(x,"soft",a,t,1)
    b,p=posterior([(1-pi)*md,pi*td])
    err=abs(float(b@x/max(b.sum(),1e-12)/mu)-1)
    return pack("em_posterior",x,(1-pi)*mc+pi*tc,p,b,mu,q,a,onset=t,converged=bool(change<1e-5 and err<.001),moment_residual=err)
def loc_z(v):
    d=v.shape[0];ip=np.sum(v**4,axis=0);e=3/(d+2)
    var=max((105+9*(d-1))/((d+2)*(d+4)*(d+6))-e*e,1e-20)
    return (ip-e)/np.sqrt(var)
def localization(x,m,n,z):
    if z is None:return None
    # z is aligned with ascending positive singular values.
    p=(z>3.5).astype(float);k=int(p.sum())
    if k<8 or len(x)-k<8:return None
    y=x[p>0];a=hill(y);b=1-p;mu=float(b@x/b.sum());q=geo(m,n,b.sum())
    mc,_=mp(x,q,mu);tc,_=tail_values(x,"sharp",a,y.min(),1)
    return pack("localization",x,(1-p.mean())*mc+p.mean()*tc,p,b,mu,q,a,onset=float(y.min()))
def product_scale(x,m,n):
    u=(np.arange(40)+.5)/40;N=len(x);emp=(np.arange(N)+.5)/N
    def f(v):
        a,pi,lt=v;t=np.exp(lt);q=geo(m,n,N*(1-pi));mu=meanbulk(x,N*(1-pi))
        factors=t*np.exp(-np.log1p(-u)/(a-1));tab=mp_table(q)
        mc,md=mp_values(x,q,mu,tab)
        tc,td=mp_values(x[:,None]/factors[None,:],q,mu,tab)
        tc=tc.mean(axis=1);td=(td/factors[None,:]).mean(axis=1)
        return (1-pi)*mc+pi*tc,posterior([(1-pi)*md,pi*td]),mu,q
    def fun(v):return f(v)[0]-emp
    o=least_squares(fun,[2.3,.2,np.log(2)],bounds=([1.02,.001,0],[6.5,.8,np.log(100)]),max_nfev=65)
    cf,(b,p),mu,q=f(o.x)
    return pack("multiplicative_scale",x,cf,p,b,mu,q,float(o.x[0]),converged=bool(o.success))
@functools.lru_cache(maxsize=32)
def templates(m,n):
    # A finite covariance model, not the classical product of independent eigenvalues.
    # Small fixed simulator, normalized by its known uncorrelated population variance.
    r=min(m,64);c=max(r,int(round(r*n/m)));rng=np.random.default_rng(6049+r+c)
    G=rng.normal(size=(r,c));C=G@G.T/c;out=[]
    u=(np.arange(r)+.5)/r
    for a in (1.4,1.7,1.95,2.,2.05,2.3,3.,4.,5.):
        for pi in (.1,.25,.4):
            k=max(4,int(r*pi));v=(np.arange(k)+.5)/k
            for t in (1.,3.,8.):
                pop=np.r_[np.ones(r-k),t*np.exp(-np.log1p(-v)/(a-1))]
                D=np.sqrt(pop);l,U=np.linalg.eigh(C*D[:,None]*D[None,:])
                l=np.maximum(l,1e-15);p=np.sum(U[-k:,:]**2,axis=0)
                # Match the independently normalized lower population sector.
                bulkmean=meanbulk(l,r-k)
                out.append((a,k/r,l/bulkmean,p))
    return out
def product_matrix(x,m,n):
    N=len(x);u=(np.arange(N)+.5)/N;best=None
    for a,pi,l,p in templates(m,n):
        mu=meanbulk(x,N*(1-pi));v=(np.arange(len(l))+.5)/len(l)
        qhat=np.interp(u,v,np.log(l))
        score=float(np.mean(np.abs(np.log(x/mu)-qhat)))
        if best is None or score<best[0]:best=(score,a,pi,l,p,mu)
    _,a,pi,l,p,mu=best;v=(np.arange(len(l))+.5)/len(l)
    cf=np.interp(np.log(x/mu),np.log(l),v,left=0,right=1)
    p=np.interp(u,v,p);b=1-p;k=top_rank(p);q=geo(m,n,N*(1-pi))
    # Population exponent is not assumed equal to an observed ESD exponent.
    obs=hill(x[-k:]) if k>=8 else None
    return pack("multiplicative_matrix",x,cf,p,b,mu,q,obs,alpha_population=a,
                population_template=True)
def fit_all(lam,shape,z=None,truth=None):
    lam=np.asarray(lam,float);m,n=sorted(shape);order=np.argsort(lam)
    full=lam[order];valid=full>max(full[-1],1e-300)*1e-12;pos=full[valid];N=len(pos)
    if N<16:return [dict(method=s,alpha=None,status="insufficient_modes",M=m,N=n) for s in METHODS]
    scale=float(np.median(pos));x=pos/scale
    if z is not None:z=np.asarray(z)[order][valid]
    mu=float(x.mean());q=geo(m,n,N,"original");cf,_=mp(x,q,mu,True)
    null=pack("mp_null",x,cf,np.zeros(N),np.ones(N),mu,q,None)
    functions={
      "mp_null":lambda:null,
      **{s:(lambda s=s:joint(x,m,n,s)) for s in ("sharp_joint","soft_joint","finite_joint","finger_joint","tempered","three_component","four_component","lognormal_alt")},
      **{s:(lambda s=s:best_scan(x,m,n,s)) for s in ("density_slope","density_curvature","max_spacing","two_ended")},
      "mp_subtract":lambda:subtract(x,m,n),
      "deflate_one":lambda:deflate(x,m,n,"one"),
      "deflate_two":lambda:deflate(x,m,n,"two"),
      "em_posterior":lambda:em(x,m,n),
      "localization":lambda:localization(x,m,n,z),
      "multiplicative_scale":lambda:product_scale(x,m,n),
      "multiplicative_matrix":lambda:product_matrix(x,m,n)}
    ref=ww_reference(x);k=ref["k"]
    functions["pareto_ks"]=lambda: dict(hard(x,m,n,k,alpha=ref["alpha"]),method="pareto_ks") if 8<=k<=N-8 else dict(method="pareto_ks",alpha=ref["alpha"],k=k,indices=list(range(k)),score=None)
    out=[]
    for method in METHODS:
        try:
            row=functions[method]()
            if row is None:row=dict(method=method,alpha=None,status="unresolved")
            else:
                row["status"]="ok" if row.get("converged",True) else "nonconverged"
                if row.get("bulk_mean") is not None:row["bulk_mean"]*=scale
                if row.get("onset") is not None:row["onset"]*=scale
                if row.get("score") is not None:row["gain_mp"]=null["score"]-row["score"]
                idx=row.get("indices",[]);row.update(full_erg(full,row.get("k",0),idx))
                if truth is not None:
                    target=np.asarray(truth)[order][::-1]==1
                    select=np.zeros(m,bool);select[idx]=True
                    tp=int(np.sum(target&select));fp=int(np.sum(~target&select));fn=int(np.sum(target&~select))
                    row.update(truth_k=int(target.sum()),tail_f1=2*tp/max(1,2*tp+fp+fn),fp=fp)
        except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError,TypeError) as e:
            row=dict(method=method,alpha=None,status="error",error=str(e))
        row.update(M=m,N=n,near_zero=m-N)
        out.append(row)
    return out
def synthetic(a,rows):
    m,n=a.shape
    for split,seed in (("calibration",a.seed),("holdout",a.seed+100000)):
        rng=np.random.default_rng(seed)
        cases=("pure_mp","lognormal","spike_only") if a.case=="nulls" else (a.case,)
        for case in cases:
            for alpha in ((None,) if case in ("pure_mp","lognormal","spike_only") else ALPHAS):
                reps=a.reps*6 if alpha is None else a.reps
                for i in range(reps):
                    pop_alpha=None
                    if case=="matrix_product":
                        k=max(8,int(.2*m));pop=np.r_[np.ones(m-k),2*(1+rng.pareto(alpha-1,k))]
                        G=rng.normal(size=(m,n))/np.sqrt(n)
                        U,s,V=np.linalg.svd(np.sqrt(pop)[:,None]*G,full_matrices=False)
                        lam=s*s;z=np.maximum(loc_z(U),loc_z(V.T));truth=None;pop_alpha=alpha
                    else:
                        lam,truth=generate(rng,m,n,"overlap" if case=="localized" else case,alpha)
                        if case=="localized":
                            # Construct orthogonal singular vectors, with localized
                            # planted directions and Haar bulk on the complement.
                            sel=np.flatnonzero(truth==1);rest=np.flatnonzero(truth!=1);k=len(sel)
                            U=np.zeros((m,m));U[np.arange(k),sel]=1
                            U[k:,rest]=np.linalg.qr(rng.normal(size=(m-k,m-k)))[0]
                        else:U=np.linalg.qr(rng.normal(size=(m,m)))[0]
                        V=np.linalg.qr(rng.normal(size=(n,m)),mode="reduced")[0]
                        z=np.maximum(loc_z(U),loc_z(V))
                    meta=dict(cohort="synthetic",case=case,split=split,trial=i,seed=seed,
                        truth_alpha=None if case=="matrix_product" else alpha,truth_population_alpha=pop_alpha)
                    rows.extend(dict(meta,**r) for r in fit_all(lam,(m,n),z,truth))
            print("completed",case,split,len(rows),flush=True)
def real(a,rows):
    rng=np.random.default_rng(a.seed);spectra={}
    files=sorted(p for p in a.inputs.rglob("*.npz") if p.name in ("initial.npz","best.npz","endpoint.npz","final.npz"))
    if not files:raise RuntimeError("missing checkpoint tensors")
    for ck in files:
        for name,w in weights(ck):
            for control,W in [("original",w)]+([("entry_shuffle",rng.permutation(w.ravel()).reshape(w.shape))] if ck.name!="initial.npz" and min(w.shape)>=16 else []):
                U,s,V=np.linalg.svd(W.astype(float),full_matrices=False)
                lam=s*s;z=np.maximum(loc_z(U),loc_z(V.T))
                key=str(ck.relative_to(a.inputs))+"|"+name+"|"+control
                spectra[key]=lam
                rows.extend(dict(cohort=a.cohort,checkpoint=str(ck.relative_to(a.inputs)),matrix=name,control=control,**r) for r in fit_all(lam,W.shape,z))
        print("checkpoint",ck,len(rows),flush=True)
    np.savez_compressed(a.out/"spectra.npz",**spectra)
def smoke():
    rng=np.random.default_rng(44)
    for shape in ((32,32),(32,64)):
        for case in ("pure_mp","overlap","collapse"):
            x,t=generate(rng,*shape,case,2.)
            r=fit_all(x,shape,np.zeros(len(x)),t)
            assert len(r)==len(METHODS)
            errors=[a for a in r if a.get("status")=="error"]
            if errors:raise RuntimeError(str(errors))
    print("smoke passed",len(METHODS),"methods")
def main():
    p=argparse.ArgumentParser();p.add_argument("--shape",nargs=2,type=int);p.add_argument("--case",default="nulls")
    p.add_argument("--seed",type=int,default=43121);p.add_argument("--reps",type=int,default=4)
    p.add_argument("--inputs",type=Path);p.add_argument("--cohort",default="unknown");p.add_argument("--out",type=Path);p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.smoke:smoke();return
    a.out.mkdir(parents=True,exist_ok=True);rows=[]
    if a.shape:synthetic(a,rows)
    else:real(a,rows)
    with (a.out/"fits.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=sorted({k for r in rows for k in r}));writer.writeheader();writer.writerows(rows)
    print("COMPLETED",len(rows),flush=True)
if __name__=="__main__":main()
