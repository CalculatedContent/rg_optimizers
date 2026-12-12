#!/usr/bin/env python3
"""Finite-endpoint and matrix nulls for VGG. Historical Thamm jobs are preserved.
Each simulated spectrum is shared across estimators. No calibration/gate changes.
"""
import argparse, csv, hashlib, json, math, os, pathlib, sys
import numpy as np
from scipy.linalg import eigvalsh, eigvalsh_tridiagonal
from scipy.stats import binomtest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import grid

SHARP=("sharp","effective","free","survival_slope")
FINITE=("finite","effective","free","survival_slope")
MIN_K=10
ALPHA_MIN=1.000001
ALPHA_MAX=12.
def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype=np.float64).tobytes()).hexdigest()

def cdf(x,a,lo,hi):
    z=np.maximum(np.log(x/lo),0)
    L=np.log(hi/lo)
    if not L>0 or not a>1: raise ValueError("invalid bounded Pareto")
    return np.clip(-np.expm1(-(a-1)*z)/(-np.expm1(-(a-1)*L)),0.,1.)

def draw(rng,k,a,lo,hi):
    if not (a>1 and hi>lo>0): raise ValueError("invalid tail parameters")
    u=rng.random(k)
    return lo*np.exp(-np.log1p(-u*(-np.expm1(-(a-1)*np.log(hi/lo))))/(a-1))

def ks_ad(u):
    u=np.sort(np.asarray(u,float))
    k=len(u)
    if k<MIN_K or not np.isfinite(u).all(): raise ValueError("insufficient tail support")
    D=float(max(np.max(np.abs(u-np.arange(k)/k)),np.max(np.abs(u-np.arange(1,k+1)/k))))
    # Endpoints are estimated from the sample; clipping is fixed for observed and
    # bootstrap samples, NOT the tabulated continuous-IID Anderson-Darling test.
    z=np.clip(u,1e-12,1-1e-12)
    ad=float(-k-np.sum((2*np.arange(1,k+1)-1)*(np.log(z)+np.log1p(-z[::-1])))/k)
    return D,ad

def conditional_stats(x,a,lo,hi):
    tail=x[x>=lo]
    D,A=ks_ad(cdf(tail,a,lo,hi))
    return dict(alpha=float(a),cutoff=float(lo),cap=float(hi),k=len(tail),KS=D,AD=A)

def bounded_fit(x,tail_only=False):
    """Bounded Pareto MLE conditional on xmin, sample xmax.
    Deterministic coarse-to-fine cutoff search; not exact exhaustive Clauset.
    Same candidate policy used on observed and every simulated spectrum.
    """
    n=len(x); logs=np.log(x); suffix=np.cumsum(logs[::-1])[::-1]
    cache={}
    def evaluate(indices):
        ix=np.asarray(sorted(set(int(i) for i in indices if 0<=i<=n-MIN_K and i not in cache)),int)
        if not len(ix):return
        L=logs[-1]-logs[ix]; k=n-ix
        keep=L>1e-12
        ix,L,k=ix[keep],L[keep],k[keep]
        if not len(ix):return
        target=suffix[ix]/k-logs[ix]
        low=np.full(len(ix),ALPHA_MIN-1); high=np.full(len(ix),ALPHA_MAX-1)
        for _ in range(38):
            b=(low+high)/2; v=b*L
            # E[log(X/xmin)] for bounded Pareto.
            mean=np.empty_like(v); small=v<1e-3
            mean[small]=L[small]*(.5-v[small]/12+v[small]**3/720)
            with np.errstate(over="ignore"):
                mean[~small]=1/b[~small]-L[~small]/np.expm1(v[~small])
            go=mean>target
            low=np.where(go,b,low);high=np.where(go,high,b)
        for i,a in zip(ix,1+(low+high)/2):
            # xmin must be the first occurrence to count duplicate endpoints consistently.
            j=int(np.searchsorted(x,x[i],side="left"))
            if j!=i: continue
            row=conditional_stats(x,a,x[i],x[-1])
            row["i"]=int(i)
            row["alpha_boundary"]=bool(a<ALPHA_MIN+1e-5 or a>ALPHA_MAX-1e-5)
            cache[int(i)]=row
    if tail_only:
        evaluate([0])
    else:
        coarse=np.unique(np.r_[np.linspace(0,n-MIN_K,97,dtype=int),n-np.geomspace(MIN_K,n,40).astype(int)])
        evaluate(coarse)
        best=sorted(cache.values(),key=lambda z:(z["KS"],-z["k"]))[:3]
        step=max(1,int(np.ceil((n-MIN_K)/96)))
        for z in best:
            evaluate(np.linspace(max(0,z["i"]-step),min(n-MIN_K,z["i"]+step),25,dtype=int))
        best=sorted(cache.values(),key=lambda z:(z["KS"],-z["k"]))[:2]
        for z in best:evaluate(range(z["i"]-3,z["i"]+4))
    if not cache: raise ValueError("bounded MLE unavailable")
    return min(cache.values(),key=lambda z:(z["KS"],-z["k"]))

def joint_fit(x,shape,finite):
    cfg=FINITE if finite else SHARP
    f=grid.fit(x,shape,cfg)
    if f is None or not f["converged"]: raise ValueError("joint nonconvergence")
    a=float(f["alpha"]); lo=float(f["tail_onset"])
    cap=float(f["upper_endpoint"]) if finite else float(x[-1])
    edge=float(f["bulk_mean"]*(1+np.sqrt(f["q"]))**2)
    t=max(lo,edge)
    row=conditional_stats(x,a,t,cap)
    row.update(tail_onset=lo,tail_weight=float(f["tail_weight"]),bulk_mean=float(f["bulk_mean"]),
               q=float(f["q"]),overlap=float(f["overlap"]),posterior_k=int(f["posterior_k"]))
    if finite:
        mc,_=grid.mp_values(x,f["q"],f["bulk_mean"])
        tc=cdf(x,a,lo,cap)
        row["full_KS"],row["full_AD"]=ks_ad((1-f["tail_weight"])*mc+f["tail_weight"]*tc)
    return row

def all_fits(x,shape,fc):
    functions={"bounded_mle":lambda:bounded_fit(x),
               "sharp_frozen":lambda:joint_fit(x,shape,False),
               "sharp_finite":lambda:joint_fit(x,shape,True)}
    if fc==3:functions["tail_only_mle"]=lambda:bounded_fit(x,True)
    out={}
    for key,fn in functions.items():
        try:out[key]=fn()
        except Exception as e:out[key]={"error":str(e)}
    return out

def wishart(r,df,rng):
    """Exact real identity-covariance Wishart eigenvalues via chi bidiagonal."""
    if not r:return np.empty(0)
    assert df>=r
    d=np.sqrt(rng.chisquare(df-np.arange(r)))
    e=np.sqrt(rng.chisquare(np.arange(r-1,0,-1)))
    return eigvalsh_tridiagonal((d*d+np.r_[0,e*e])/df,d[:-1]*e/df,check_finite=False) if r>1 else d*d/df

def deformed_wishart(pop,df,rng):
    """Exact real Gaussian sample covariance with diagonal population (Bartlett).
    Population, not the resulting marginal ESD, has the planted Pareto law.
    No dimensional downsampling or independent-eigenvalue approximation.
    """
    k=len(pop)
    if not k:return np.empty(0)
    assert df>=k
    A=np.zeros((k,k),float)
    for i in range(k):
        A[i,:i]=rng.standard_normal(i)
    A[np.diag_indices(k)]=np.sqrt(rng.chisquare(df-np.arange(k)))
    A*=np.sqrt(pop/df)[:,None]
    return eigvalsh(A@A.T,check_finite=False,driver="evd",overwrite_a=True)

def semiparametric(x,ref,rng):
    n=len(x); bulk=x[x<ref["cutoff"]]
    k=rng.binomial(n,ref["k"]/n)
    return np.sort(np.r_[rng.choice(bulk,size=n-k,replace=True) if n-k else [],draw(rng,k,ref["alpha"],ref["cutoff"],ref["cap"])])

def matrix_sample(shape,m,ref,rng,deformed):
    # Direct sum of two rectangular blocks in orthogonal row AND column subspaces.
    # Exact finite dimensions, fixed fitted block rank. The effective bulk aspect
    # ratio in this model is (m-k)/(n-k), not a free fitted q.
    orig_m,n=sorted(shape)
    assert m<=orig_m<=n
    k=int(ref["k"])
    if not MIN_K<=k<=m: raise ValueError('matrix block rank outside supported range')
    r=m-k
    pop=draw(rng,k,ref["alpha"],ref["lo"],ref["cap"])
    tail=deformed_wishart(pop,n-r,rng) if deformed else pop
    bulk=ref["bulk_mean"]*wishart(r,n-k,rng)
    return np.sort(np.r_[bulk,tail])

def matrix_ref(x,fit,fc,method):
    if "error" in fit: raise ValueError(fit["error"])
    if method=="tail_only_mle":
        return dict(k=len(x),alpha=fit["alpha"],lo=fit["cutoff"],cap=fit["cap"],bulk_mean=0.)
    if method=="sharp_finite":
        # Fitted mixture weight, not posterior threshold, sets model block rank.
        return dict(k=int(round(fit["tail_weight"]*len(x))),alpha=fit["alpha"],
                    lo=fit["tail_onset"],cap=fit["cap"],bulk_mean=fit["bulk_mean"])
    bulk=x[x<fit["cutoff"]]
    return dict(k=fit["k"],alpha=fit["alpha"],lo=fit["cutoff"],cap=fit["cap"],
                bulk_mean=float(bulk.mean()) if len(bulk) else 0.)

def report(obs,rows,B):
    out={}
    for method,o in obs.items():
        out[method]={}
        if "error" in o:out[method]["error"]=o["error"];continue
        for stat in ("KS","AD","full_KS","full_AD"):
            if stat not in o:continue
            vals=[r["fits"].get(method,{}).get(stat) for r in rows]
            vals=np.array([v for v in vals if v is not None and np.isfinite(v)])
            v=len(vals); h=int(np.sum(vals>=o[stat]))
            # Missing draws are neither automatically accepts nor rejects.
            low=(h+1)/(B+1); high=(h+B-v+1)/(B+1)
            ci_low=binomtest(h,B).proportion_ci().low
            ci_high=binomtest(h+B-v,B).proportion_ci().high
            out[method][stat]=dict(D=o[stat],B=B,valid=v,exceed=h,p_low=low,p_high=high,
                p_plus_one=low if v==B else None,mc_low=ci_low,mc_high=ci_high,
                decision_05="reject" if high<.05 else "not_reject" if low>=.05 else "unresolved",
                decision_10="reject" if high<.10 else "not_reject" if low>=.10 else "unresolved")
    return out

def run_cell(x,shape,fc,protocol,source,B,seed,out):
    obs=all_fits(x,shape,fc)
    out.mkdir(parents=True,exist_ok=True)
    if source not in obs or "error" in obs[source]:
        summary=dict(protocol=protocol,source=source,status="null_fit_unresolved",shape=shape,input_sha256=digest(x),observed=obs)
        (out/"summary.json").write_text(json.dumps(summary,indent=2));return summary
    ref=obs[source]
    if protocol!="bounded_iid":
        ref=matrix_ref(x,ref,fc,source)
        if len(x)<min(shape):ref["k"]+=min(shape)-len(x)
    rng=np.random.default_rng(seed)
    rows=[]
    with (out/"refits.jsonl").open("w") as f:
        for b in range(B):
            try:
                if protocol=="bounded_iid":y=semiparametric(x,ref,rng)
                else:
                    y=matrix_sample(shape,min(shape),ref,rng,protocol=="matrix_deformed")
                    y=y[:len(x)] # repeat top-mode removal on full-size matrix draws
                row=dict(rep=b,sample_sha256=digest(y),fits=all_fits(y,shape,fc))
            except Exception as e:row=dict(rep=b,error=str(e),fits={})
            rows.append(row); f.write(json.dumps(row)+"\n")
            if (b+1)%25==0 or b+1==B:
                f.flush();print(protocol,source,b+1,B,flush=True)
    summary=dict(protocol=protocol,source=source,status="completed",shape=shape,input_sha256=digest(x),observed=obs,null_parameters=ref,seed=seed,statistics=report(obs,rows,B))
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    return summary

def selftest():
    rng=np.random.default_rng(171)
    u=np.linspace(.001,.999,1000)
    lo,hi,a=1.,12.,2.3
    y=lo*np.exp(-np.log1p(-u*(-np.expm1(-(a-1)*np.log(hi/lo))))/(a-1))
    assert np.max(abs(cdf(y,a,lo,hi)-u))<1e-12
    d=draw(rng,20000,a,lo,hi)
    assert d.min()>=lo and d.max()<=hi and abs(np.mean(cdf(d,a,lo,hi))-.5)<.015
    f=bounded_fit(np.sort(d[:4000]),True)
    assert abs(f["alpha"]-a)<.2
    w=wishart(32,64,rng)
    v=deformed_wishart(np.ones(32),64,rng)
    assert len(w)==len(v)==32 and w[0]>0 and v[0]>0
    assert .7<w.mean()<1.3 and .7<v.mean()<1.3
    x=matrix_sample((64,128),64,dict(k=16,alpha=2.3,lo=2.,cap=20.,bulk_mean=1.),rng,True)
    assert len(x)==64 and x[0]>0
    r=report({"a":{"KS":.5}},[{"fits":{"a":{"KS":.6}}},{"fits":{}}],2)["a"]["KS"]
    assert r["p_low"]==2/3 and r["p_high"]==1.
    print("SELFTEST PASS",flush=True)

def historical_fit(x):
    import powerlaw, contextlib, io
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        f=powerlaw.Fit(x,verbose=False,xmax=float(x[-1]))
    a=float(f.power_law.alpha); lo=float(f.power_law.xmin)
    if not a>1:raise ValueError("historical alpha <= 1")
    return dict(alpha=a,cutoff=lo,k=int(np.sum(x>=lo)),KS=float(f.power_law.D))

def historical_calibration(x,B,seed):
    # Original generator and explicit-xmax refits; independent outer seeds.
    # Plus-one p for comparison, plus original interpolated p if fully resolved.
    try:o=historical_fit(x)
    except Exception as exc:return dict(status="null_fit_unresolved",observed={"historical_mle":{"error":str(exc)}},statistics={})
    bulk=x[x<o["cutoff"]];n=len(x);rng=np.random.RandomState(seed)
    rows=[]
    for b in range(B):
        try:
            nb=int(np.sum(rng.rand(n)<len(bulk)/n))
            tail=rng.rand(n-nb)**(1/(1-o["alpha"]))*o["cutoff"]
            y=np.sort(np.r_[rng.choice(bulk,size=nb) if nb else [],tail])
            rows.append(dict(fits={"historical_mle":historical_fit(y)}))
        except Exception:rows.append(dict(fits={}))
    stat=report({"historical_mle":o},rows,B)
    ds=np.sort([r["fits"]["historical_mle"]["KS"] for r in rows if "historical_mle" in r["fits"]])
    if len(ds)==B:stat["historical_mle"]["KS"]["p_interpolated"]=float(1-np.interp(o["KS"],ds,np.arange(B)/B))
    return dict(status="completed",observed={"historical_mle":o},statistics=stat)

def calibration(args):
    # Independent outer draws, nested parametric bootstrap. This is a pilot
    # calibration of the chosen fitted-null procedure, not a proof of size.
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(args.seed)
    shape=(args.m,args.m*2)
    ref=dict(k=args.m//3,alpha=args.alpha,lo=1.8,cap=18.,bulk_mean=1.)
    records=[]
    for trial in range(args.outer):
        if args.truth=="iid":
            k=rng.binomial(args.m,ref["k"]/args.m)
            # Known IID null with a disjoint, bounded bulk; no sample reuse.
            x=np.sort(np.r_[rng.uniform(.2,1.6,args.m-k),draw(rng,k,args.alpha,ref["lo"],ref["cap"])])
        elif args.truth in ("orthogonal","deformed"):
            x=matrix_sample(shape,args.m,ref,rng,args.truth=="deformed")
        elif args.truth=="lognormal":
            k=ref["k"]
            x=np.sort(np.r_[wishart(args.m-k,shape[1]-k,rng),np.exp(rng.normal(np.log(3),.65,k))])
        else:
            x=wishart(args.m,shape[1],rng)
        for protocol,source in (("bounded_iid","bounded_mle"),("matrix_orthogonal","sharp_finite"),("matrix_deformed","sharp_finite")):
            p=out/f"trial{trial:03d}"/protocol
            s=run_cell(x,shape,1,protocol,source,args.reps,args.seed+100000+trial*10+len(records)%3,p)
            records.append(dict(trial=trial,truth=args.truth,alpha=args.alpha,protocol=protocol,source=source,status=s["status"],statistics=s.get("statistics",{}),observed=s["observed"]))
        h=historical_calibration(x,args.reps,args.seed+200000+trial)
        records.append(dict(trial=trial,truth=args.truth,alpha=args.alpha,protocol="historical_thamm",source="historical_mle",**h))
        (out/"calibration.json").write_text(json.dumps(records,indent=2))
    print("CALIBRATION COMPLETE",len(records),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--selftest",action="store_true")
    p.add_argument("--calibration",action="store_true")
    p.add_argument("--input",type=pathlib.Path,default=pathlib.Path("input"))
    p.add_argument("--model",default="vgg11");p.add_argument("--fc",type=int,default=1)
    p.add_argument("--variant",choices=["full","trimmed"],default="full")
    p.add_argument("--protocol",choices=["bounded_iid","matrix_orthogonal","matrix_deformed"],default="bounded_iid")
    p.add_argument("--source",choices=["bounded_mle","sharp_finite","tail_only_mle"],default="bounded_mle")
    p.add_argument("--reps",type=int,default=399);p.add_argument("--seed",type=int,default=20261212)
    p.add_argument("--out",type=pathlib.Path,default=pathlib.Path("results"))
    p.add_argument("--m",type=int,default=128);p.add_argument("--outer",type=int,default=20)
    p.add_argument("--alpha",type=float,default=2.0);p.add_argument("--truth",choices=["iid","orthogonal","deformed","lognormal","mp"],default="orthogonal")
    a=p.parse_args()
    if a.selftest:selftest();return
    if a.calibration:calibration(a);return
    x=np.sort(np.load(a.input/f"fc{a.fc}.npy",allow_pickle=False).astype(float))
    shape=next(z["shape"] for z in json.loads((a.input/"summary.json").read_text()) if z["layer"]==a.fc)
    assert len(x)==min(shape) and np.isfinite(x).all() and np.all(x>0)
    if a.variant=="trimmed":x=x[:-1]
    s=run_cell(x,shape,a.fc,a.protocol,a.source,a.reps,a.seed,a.out)
    s.update(model=a.model,fc=a.fc,variant=a.variant)
    (a.out/"summary.json").write_text(json.dumps(s,indent=2))
    print(json.dumps(s),flush=True)
if __name__=="__main__":main()
