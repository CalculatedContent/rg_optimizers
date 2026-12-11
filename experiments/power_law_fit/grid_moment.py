#!/usr/bin/env python3
"""Second-stage unbinned MP-tail comparison. Independent of ERG and alpha=2.
All outputs exploratory until synthetic detection, bulk fit and functional gates pass.
"""
import argparse, csv, itertools, json
from pathlib import Path
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares, minimize
from scipy.special import betainc, expit, ndtr
from pilot import weights, ww_reference

THETA=np.linspace(0,np.pi,1025)
CT,ST=np.cos(THETA),np.sin(THETA)
ALPHAS=(1.4,1.7,1.95,2.,2.05,2.3,3.,4.)
FAMILIES=("sharp","soft","finite","lognormal")
GEOMETRIES=("original","one_sided","two_sided","effective")
SCALES=("hard_moment","posterior_moment")
OBJECTIVES=("cdf_spacing","survival_slope")
CONFIGS=list(itertools.product(FAMILIES,GEOMETRIES,SCALES,OBJECTIVES))
NULLS=list(itertools.product(("mp",),("original","effective"),SCALES,OBJECTIVES))

def mp_table(q):
    q=float(np.clip(q,.0001,1.))
    z=1+q-2*np.sqrt(q)*CT
    z=np.maximum(z,0)
    d=np.divide(2*ST**2,np.pi*z,out=np.zeros_like(z),where=z>1e-15)
    if q>1-1e-12: d[0]=2/np.pi
    F=np.r_[0,cumulative_trapezoid(d,THETA)]
    F/=F[-1]
    return z,F

def mp_values(x,q,mu,table=None):
    z,F=mp_table(q) if table is None else table
    # Interpolate in singular-value coordinate to resolve the square hard edge.
    y=x/mu
    c=np.interp(np.sqrt(np.maximum(y,0)),np.sqrt(z),F,left=0.,right=1.)
    den=np.sqrt(np.maximum((z[-1]-y)*(y-z[0]),0))/(2*np.pi*q*np.maximum(y,1e-300)*mu)
    return c,den

def tail_values(x,family,a,t,extra):
    z=np.log(np.maximum(x/t,1e-300))
    if family=="sharp":
        c=-np.expm1(-(a-1)*np.maximum(z,0))
        d=np.where(z>=0,(a-1)/t*np.exp(-a*np.maximum(z,0)),0.)
    elif family=="soft":
        h=8.
        b=(a-1)/h
        c=betainc(1-b,b,expit(h*z))
        lognorm=np.log(t)*(1-a)+np.log(np.pi/(h*np.sin(np.pi*b)))
        d=np.exp(-a*np.log(x)-np.logaddexp(0,-h*z)-lognorm)
    elif family=="finite":
        # Upper endpoint independently fitted above largest retained observation.
        norm=-np.expm1(-(a-1)*np.log(extra/t))
        c=np.clip(-np.expm1(-(a-1)*np.maximum(z,0))/max(norm,1e-12),0,1)
        d=np.where((z>=0)&(x<=extra),(a-1)/t*np.exp(-a*np.maximum(z,0))/max(norm,1e-12),0.)
    elif family=="lognormal":
        v=z/extra
        c=ndtr(v)
        d=np.exp(-.5*v*v)/(x*extra*np.sqrt(2*np.pi))
    else:
        c=np.zeros_like(x);d=np.zeros_like(x)
    return c,d

def aspect(policy,original_m,n,positive_m,pi,qfit):
    r=positive_m*(1-pi)
    if policy=="original": return original_m/n
    if policy=="one_sided": return r/n
    if policy=="two_sided": return r/max(n-original_m+r,r)
    return qfit

def full_erg(lam,k,indices):
    x=np.sort(lam)[::-1]; mean=x.mean()
    # Include zero modes in the full-spectrum arithmetic gauge, but never log zero.
    p=x[x>max(x[0],1e-300)*1e-12]
    t=np.cumsum(np.log(p/mean))
    idx=np.where((t[:-1]>=0)&(t[1:]<0))[0]
    kr=None
    if len(idx):
        i=int(idx[0]); kr=i+1 if abs(t[i])<=abs(t[i+1]) else i+2
    return dict(erg_rank=kr,erg_gap=kr-k if kr is not None and k else None,
                trace_log=float(t[k-1]) if 0<k<=len(t) else None,
                trace_log_per_mode=float(t[k-1]/k) if 0<k<=len(t) else None,
                posterior_trace_log=float(np.log(x[indices]/mean).sum()) if len(indices) else None)

def fit(lam,shape,config,trim=False,truth=None):
    family,geo,scale,obj=config
    m,n=sorted(shape)
    order=np.argsort(lam)[::-1]
    full=np.asarray(lam,dtype=float)[order]
    positive=full[full>max(full[0],1e-300)*1e-12]
    if len(positive)<12: return None
    # Keep a competing hypothesis for a single separated finger. Never call it
    # a finger solely because of a large gap. The untrimmed fit remains present.
    skip=int(trim and positive[0]/positive[1]>5.)
    if trim and not skip: return None
    desc=positive[skip:]
    norm=np.median(desc); x=desc[::-1]/norm
    N=len(x); u=(np.arange(N)+.5)/N
    logx=np.log(x)
    anchor_u=np.array([.15,.25,.35])
    anchor_x=np.exp(np.interp(anchor_u,u,logx))
    # Use two local windows, not histograms; compare local probability mass and
    # derivatives of log survival against the same model.
    windows=sorted(set([min(8,max(3,N//6)), min(16,max(4,N//4))]))
    pairs=[(np.arange(N-w),np.arange(w,N),w/N) for w in windows]
    logsu=np.log1p(-u); upper=u>=.5
    is_tail=family!="mp"
    low=[];high=[];starts=[]
    def add(lo,hi,v):
        low.append(lo);high.append(hi);starts.append(v)
    fit_scale=scale=="posterior_moment" and is_tail
    if fit_scale:add(np.log(x[0]*.05),np.log(x[-1]*2+1),np.log(np.mean(x[:max(4,int(.8*N))])))
    if geo=="effective":add(.01,1.,m/n)
    if is_tail:
        if family!="lognormal":add(1.02,6.5,2.3)
        add(np.log(x[0]*.1),np.log(x[-1]),np.log(np.quantile(x,.75)))
        add(.0001,.9,.2)
        if family=="finite":add(np.log(1.0001),np.log(1e4),np.log(2.))
        if family=="lognormal":add(.08,5.,1.)
    def unpack(p):
        j=0
        mu=None
        if fit_scale:mu=np.exp(p[j]);j+=1
        qfit=m/n
        if geo=="effective":qfit=p[j];j+=1
        a,t,pi,extra=2.,1.,0.,1.
        if is_tail:
            if family!="lognormal":a=p[j];j+=1
            t=np.exp(p[j]);pi=p[j+1];j+=2
            if family=="finite":extra=x[-1]*np.exp(p[j]);j+=1
            if family=="lognormal":extra=p[j];j+=1
        q=float(np.clip(aspect(geo,m,n,len(positive)-skip,pi,qfit),.0001,1.))
        tab=mp_table(q)
        penalty=np.zeros(3)
        if scale=="hard_moment":
            # Exact first moment of the lower bulk block, fractional final rank.
            r=np.clip(N*(1-pi),1,N)
            b=int(r); frac=r-b
            mu=float((x[:b].sum()+(frac*x[b] if b<N else 0.))/r)
        elif scale=="posterior_moment" and not is_tail:
            mu=float(x.mean())
        elif scale=="anchor":
            # From F_emp=(1-pi)F_MP+pi F_tail, infer bulk quantiles
            # at three lower anchors, then fix scale without a free parameter.
            tc,_=tail_values(anchor_x,family,a,t,extra)
            target=(anchor_u-pi*tc)/(1-pi)
            clipped=np.clip(target,.002,.995)
            quant=np.maximum(np.interp(clipped,tab[1],np.sqrt(tab[0]))**2,1e-12)
            mu=float(np.median(anchor_x/quant))
            penalty=4*(target-clipped)
        return mu,q,a,t,pi,extra,tab,penalty
    def evaluate(p):
        mu,q,a,t,pi,extra,tab,penalty=unpack(p)
        mc,md=mp_values(x,q,mu,tab);tc,td=tail_values(x,family,a,t,extra)
        c=np.clip((1-pi)*mc+pi*tc,0,1)
        logS=np.log(np.maximum(1-c,1e-10))
        base=[4*(c-u),penalty]
        for i,j,mass in pairs:
            if obj=="cdf_spacing":
                base.append(.25*np.log(np.maximum(c[j]-c[i],1e-10)/mass))
            else:
                delta=np.maximum(logx[j]-logx[i],.12)
                slope=(logS[j]-logS[i])/delta
                empirical=(logsu[j]-logsu[i])/delta
                # Log-survival derivative is sensitive to crossover and upper tail.
                base.append(.25*(slope-empirical))
        if obj=="survival_slope":base.append(.15*(logS[upper]-logsu[upper]))
        residual=np.concatenate(base)
        return residual,(mu,q,a,t,pi,extra,mc,md,tc,td,c,logS)
    def residual(p):return evaluate(p)[0]
    if not low: # completely anchored MP at geometric aspect ratio
        class Fixed:pass
        best=Fixed();best.x=np.array([]);best.success=True
        r=residual(best.x);best.cost=float(np.sum(np.sqrt(1+(r/.5)**2)-1)*.25)
    else:
        p0=np.clip(starts,np.array(low)+1e-9,np.array(high)-1e-9)
        ps=[p0]
        if is_tail:
            # Alternative onset / mass, identical objective, no alpha=2 initialization.
            p1=p0.copy(); j=int(fit_scale)+int(geo=="effective")+int(family!="lognormal")
            p1[j]=np.log(np.quantile(x,.5));p1[j+1]=.4
            ps.append(np.clip(p1,np.array(low)+1e-9,np.array(high)-1e-9))
        best=None
        for p0 in ps:
            r=least_squares(residual,p0,bounds=(low,high),loss="soft_l1",f_scale=.5,max_nfev=65,ftol=2e-5)
            if best is None or r.cost<best.cost:best=r
    # Posterior moment constraint is independent of ERG and exponent. Use the
    # unconstrained fit as an initialization, then enforce unit mean for the
    # fitted bulk after division by its scale. Preserve failures explicitly.
    def moment_eq(p):
        _,parts=evaluate(p)
        mu,q,a,t,pi,extra,mc,md,tc,td,c,logS=parts
        mix=(1-pi)*md+pi*td
        post=np.divide(pi*td,mix,out=np.zeros_like(x),where=mix>0)
        bw=1-post
        return float(np.dot(bw,x)/max(bw.sum(),1e-12)/mu-1)
    def robust(p):
        r=residual(p)
        return float(np.mean(2*.5**2*(np.sqrt(1+(r/.5)**2)-1)))
    if fit_scale:
        opt=minimize(robust,best.x,method="SLSQP",bounds=list(zip(low,high)),
                     constraints=[{"type":"eq","fun":moment_eq}],
                     options={"maxiter":100,"ftol":1e-9})
        best=opt
    r,parts=evaluate(best.x)
    mu,q,a,t,pi,extra,mc,md,tc,td,c,logS=parts
    mix=(1-pi)*md+pi*td
    post=np.divide(pi*td,mix,out=np.zeros_like(x),where=mix>0)
    if not is_tail:post[:]=0
    # Descending index in original matrix, excluding modeled finger from the PL set.
    indices=np.flatnonzero(post[::-1]>=.5)+skip
    k=0
    for prob in post[::-1]:
        if prob<.5:break
        k+=1
    # k includes the separately retained finger for contiguous top-k intervention.
    k+=skip
    bw=1-post
    bmean=float(np.dot(bw,x)/max(bw.sum(),1e-12))
    bemp=(np.cumsum(bw)-.5*bw)/max(bw.sum(),1e-12)
    bks=float(np.max(np.abs(bemp-mc))) if bw.sum()>1 else None
    slopes=[]
    for i,j,_ in pairs:
        slopes.extend(((logS[j]-logS[i]-logsu[j]+logsu[i])/np.maximum(logx[j]-logx[i],.12)).tolist())
    # score calculated on the same loss convention for all model families
    score=float(np.mean(2*.5**2*(np.sqrt(1+(r/.5)**2)-1)))
    row=dict(method="__".join(config)+("__finger" if trim else ""),family=family,geometry=geo,normalization=scale,objective=obj,
        alpha=float(a) if family in ("sharp","soft","finite") else None,score=score,
        converged=bool(best.success and (scale!="posterior_moment" or abs(moment_eq(best.x))<=1e-3)),k=k,expected_tail_count=float(post.sum()),q=float(q),bulk_mean=float(mu*norm),
        bulk_mean_ratio=bmean/mu,bulk_weighted_ks=bks,tail_weight=float(pi),tail_onset=float(t*norm) if is_tail else None,
        moment_residual=float(moment_eq(best.x)) if scale=="posterior_moment" else float(bmean/mu-1),
        moment_pass=bool(abs(moment_eq(best.x))<=1e-3) if scale=="posterior_moment" else True,
        unsupported_modes=int(np.sum(mix<=0)),
        upper_endpoint=float(extra*norm) if family=="finite" else None,
        lognormal_sigma=float(extra) if family=="lognormal" else None,
        cdf_rmse=float(np.sqrt(np.mean((c-u)**2))),slope_rmse=float(np.sqrt(np.mean(np.asarray(slopes)**2))),
        overlap=float(np.mean(2*np.minimum(post,1-post))),finger_count=skip,
        posterior_indices=indices.tolist(),posterior_k=len(indices))
    row.update(full_erg(full,k,indices))
    if truth is not None:
        true=np.asarray(truth)[order]==1
        selected=np.zeros(len(full),bool);selected[indices]=True
        tp=int(np.sum(selected&true));fp=int(np.sum(selected&~true));fn=int(np.sum(~selected&true))
        row.update(tp=tp,fp=fp,fn=fn,tail_f1=2*tp/max(2*tp+fp+fn,1),truth_k=int(true.sum()))
    return row

def scan(lam,shape,meta,rows,truth=None):
    lam=np.asarray(lam,float)
    if not np.isfinite(lam).all() or len(lam)!=min(shape) or lam.min()<0 or lam.max()<=0:
        raise ValueError("invalid spectrum")
    pos=np.sort(lam[lam>lam.max()*1e-12])[::-1]
    meta=dict(meta,M=len(lam),N=max(shape),near_zero=len(lam)-len(pos))
    if len(pos)<12:
        rows.append(dict(meta,method="unresolved_small_rank",family="unresolved",alpha=None));return
    local=[]
    for cfg in NULLS+CONFIGS:
        try:
            row=fit(lam,shape,cfg,truth=truth)
            if row is not None:local.append(row)
            if cfg[0] in ("sharp","soft") and cfg[1]=="original" and pos[0]/pos[1]>5.:
                row=fit(lam,shape,cfg,trim=True,truth=truth)
                if row is not None:local.append(row)
        except (ValueError,FloatingPointError,OverflowError) as exc:
            local.append(dict(method="__".join(cfg),family=cfg[0],objective=cfg[-1],normalization=cfg[-2],geometry=cfg[1],alpha=None,score=None,converged=False,error=str(exc)))
    # Preserve the original Pareto MLE+KS benchmark, not mislabeled native WW.
    ref=ww_reference(pos); ref.update(family="pareto_reference",posterior_indices=list(range(ref["k"])))
    ref.update(full_erg(lam,ref["k"],ref["posterior_indices"]))
    if truth is not None:
        order=np.argsort(lam)[::-1]; true=np.asarray(truth)[order]==1; sel=np.arange(len(lam))<ref["k"]
        tp=int(np.sum(true&sel));fp=int(np.sum(~true&sel));fn=int(np.sum(true&~sel))
        ref.update(tp=tp,fp=fp,fn=fn,tail_f1=2*tp/max(2*tp+fp+fn,1),truth_k=int(true.sum()))
    local.append(ref)
    for r in local:
        if r.get("score") is not None:
            null=[z["score"] for z in local if z["family"]=="mp" and z.get("objective")==r.get("objective") and z.get("normalization")==r.get("normalization") and z.get("score") is not None]
            alt=[z["score"] for z in local if z["family"]=="lognormal" and z.get("objective")==r.get("objective") and z.get("normalization")==r.get("normalization") and z.get("geometry")==r.get("geometry") and z.get("score") is not None]
            # Finger variants omit a point, so do not compare raw objective to untrimmed null.
            r["gain_mp"]=min(null)-r["score"] if null and not r.get("finger_count") else None
            r["gain_lognormal"]=min(alt)-r["score"] if alt and not r.get("finger_count") else None
        rows.append(dict(meta,**r))

def generate(rng,m,n,case,alpha):
    q=m/n; edge=(1+np.sqrt(q))**2
    if case in ("pure_mp","lognormal","spike_only"):
        b=np.linalg.svd(rng.normal(size=(m,n))/np.sqrt(n),compute_uv=False)**2
        labels=np.zeros(m,int)
        if case=="lognormal":
            k=max(8,int(.2*m)); b[:k]=rng.lognormal(np.log(edge*.5),1.,k);labels[:k]=4
        if case=="spike_only":b[0]=edge*30;labels[0]=2
        return b,labels
    k=max(8,int(.2*m)); zero=max(1,m//12) if case=="collapse" else 0
    spike=int(case=="finger"); r=m-k-zero-spike
    if case in ("deep_overlap","collapse"):
        nr=n if case=="deep_overlap" else n-(m-r)
        bulk=np.linalg.svd(rng.normal(size=(r,nr))/np.sqrt(nr),compute_uv=False)**2
    else:
        b=np.linalg.svd(rng.normal(size=(m,n))/np.sqrt(n),compute_uv=False)**2
        bulk=b[rng.choice(m,r,replace=False)]
    t=edge*1.25 if case=="separated" else edge*(.12 if case=="deep_overlap" else .35)
    if case=="smooth":
        h=8.; b=(alpha-1)/h; u=np.clip(rng.beta(1-b,b,k),1e-14,1-1e-14)
        tail=t*np.exp((np.log(u)-np.log1p(-u))/h)
    elif case=="finite":
        cap=t*40; u=rng.uniform(size=k)
        tail=t*(1-u*(1-(cap/t)**(1-alpha)))**(1/(1-alpha))
    else:tail=t*(1+rng.pareto(alpha-1,size=k))
    x=np.r_[bulk,tail,np.zeros(zero),[max(tail.max(),edge)*15] if spike else []]
    labels=np.r_[np.zeros(r,int),np.ones(k,int),np.full(zero,3,int),np.full(spike,2,int)]
    return x,labels

def synthetic(args,rows):
    m,n=args.shape
    for split,seed in (("calibration",args.seed),("holdout",args.seed+100000)):
        rng=np.random.default_rng(seed)
        cases=("pure_mp","lognormal","spike_only") if args.case=="nulls" else (args.case,)
        for case in cases:
            for alpha in ((None,) if case in ("pure_mp","lognormal","spike_only") else ALPHAS):
                reps=args.reps*8 if alpha is None else args.reps
                for i in range(reps):
                    lam,truth=generate(rng,m,n,case,alpha)
                    scan(lam,(m,n),dict(cohort="synthetic",split=split,seed=seed,case=case,trial=i,truth_alpha=alpha,shape=[m,n]),rows,truth)
            print("completed",split,case,len(rows),flush=True)

def real(args,rows):
    rng=np.random.default_rng(args.seed);spectra={};counts={}
    files=sorted(p for p in args.inputs.rglob("*.npz") if p.name in ("initial.npz","best.npz","endpoint.npz","final.npz"))
    if not files:raise ValueError("missing input tensors")
    for p in files:
        ck=str(p.relative_to(args.inputs)); counts[ck]=0
        for name,w in weights(p):
            shape=w.shape; counts[ck]+=1
            for control,v in [("original",w)]+([("entry_shuffle",rng.permutation(w.ravel()).reshape(shape))] if p.name!="initial.npz" and min(shape)>=12 else []):
                lam=np.linalg.svd(v.astype(float),compute_uv=False)**2
                spectra[ck+"|"+name+"|"+control]=lam
                scan(lam,shape,dict(cohort=args.cohort,checkpoint=ck,matrix=name,shape=list(shape),control=control),rows)
        print("checkpoint",ck,counts[ck],len(rows),flush=True)
    np.savez_compressed(args.out/"spectra.npz",**spectra)
    (args.out/"checkpoint_counts.json").write_text(json.dumps(counts,indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",type=Path);p.add_argument("--cohort",default="unknown")
    p.add_argument("--shape",nargs=2,type=int);p.add_argument("--case",default="nulls")
    p.add_argument("--reps",type=int,default=4);p.add_argument("--seed",type=int,default=302610)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    if a.shape:synthetic(a,rows)
    else:real(a,rows)
    keys=sorted({k for row in rows for k in row})
    with (a.out/"fits.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    print("COMPLETED",len(rows),"rows",flush=True)
if __name__=="__main__":main()
