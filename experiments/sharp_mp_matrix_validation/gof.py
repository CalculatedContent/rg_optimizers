"""Published Thamm/CSN GOF protocol and explicitly separate Sharp MP adaptations.
Reference: Thamm et al PRE 106 054124 (2022), sec VII and App D;
CSN SIAM Review 51 661 (2009), sec 4.1. Authors' exact code/version
not verified; this implements the published procedure using powerlaw 1.5.
Pilot holdout: rep=0 of each original cell, never selected by outcome.
"""
import argparse, contextlib, io, itertools, json, sys, warnings
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh_tridiagonal
import powerlaw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"power_law_fit"))
import grid
import trim_sensitivity as gen
CFG=("sharp","effective","free","survival_slope")

def mle(x):
    x=np.sort(np.asarray(x,float))
    x=x[x>0]
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        f=powerlaw.Fit(x,discrete=False,verbose=False)
    a,t,D=float(f.power_law.alpha),float(f.xmin),float(f.power_law.D)
    k=int(np.count_nonzero(x>=t))
    if not np.isfinite([a,t,D]).all() or a<=1 or t<=0 or k<2:
        raise ValueError("unresolved package fit")
    return dict(alpha=a,onset=t,k=k,D=D),f

def ks(x,a,t):
    x=np.sort(np.asarray(x,float))
    if len(x)<2 or not np.isfinite(x).all() or x.min()<t*(1-1e-12):
        return np.nan
    c=-np.expm1(-(a-1)*np.maximum(np.log(x/t),0))
    n=len(x)
    return float(max(np.max(np.arange(1,n+1)/n-c),np.max(c-np.arange(n)/n)))

def sharp(x,shape):
    r=grid.fit(x,shape,CFG)
    if not r or not r["converged"]:raise ValueError("sharp nonconvergence")
    # Preserve actual posterior indices and use full mixture fit for its own KS.
    xx=np.sort(x); a,t=r["alpha"],r["tail_onset"]
    mc,_=grid.mp_values(xx,r["q"],r["bulk_mean"])
    tc,_=grid.tail_values(xx,"sharp",a,t,1.)
    F=(1-r["tail_weight"])*mc+r["tail_weight"]*tc
    n=len(xx); D=max(np.max(np.arange(1,n+1)/n-F),np.max(F-np.arange(n)/n))
    tail=np.sort(x)[::-1][np.asarray(r["posterior_indices"],int)]
    # conditional at the smallest selected observation; selection repeated each replicate
    Dt=ks(tail[tail>tail.min()],a,tail.min()) if len(tail)>2 else np.nan
    return dict(alpha=a,onset=t,k=r["posterior_k"],D=float(D),Dt=Dt,q=r["q"],mu=r["bulk_mean"],pi=r["tail_weight"],selected=tail.tolist())

def safe(fn):
    try:return fn()
    except (ValueError,RuntimeError,ArithmeticError,IndexError,TypeError):return None

def pareto(rng,k,a,t):
    return t*np.exp(rng.exponential(1/(a-1),k))

def csn(rng,x,r):
    k=rng.binomial(len(x),r["k"]/len(x)); body=x[x<r["onset"]]
    return np.r_[rng.choice(body,len(x)-k,replace=True) if len(x)>k else [],pareto(rng,k,r["alpha"],r["onset"])]

def mixture(rng,x,r):
    k=rng.binomial(len(x),r["pi"]); z,F=grid.mp_table(r["q"])
    return np.r_[r["mu"]*np.interp(rng.random(len(x)-k),F,z),pareto(rng,k,r["alpha"],r["onset"])]

def wishart(rng,m,n,mu):
    if not m:return np.empty(0)
    # Exact real Gaussian Wishart eigenvalue law via beta-Laguerre bidiagonal.
    d=np.sqrt(rng.chisquare(np.arange(n,n-m,-1)))
    e=np.sqrt(rng.chisquare(np.arange(m-1,0,-1)))
    return mu/n*eigvalsh_tridiagonal(d*d+np.r_[0.,e*e],d[:-1]*e,check_finite=False)

def matrix_null(rng,shape,r,kind):
    m,n=shape
    # Actual original matrix geometry, orthogonal complementary Gaussian
    # block + Pareto singular modes. Not equivalent to free fitted q.
    pi=r["pi"] if kind=="sharp" else r["k"]/m
    k=rng.binomial(m,pi)
    return np.r_[wishart(rng,m-k,n-k,r["mu"]),pareto(rng,k,r["alpha"],r["onset"])]

def p_summary(obs,vals,B):
    z=np.asarray(vals,float);ok=np.isfinite(z);v=int(ok.sum())
    if not np.isfinite(obs) or not v:return dict(p=None,valid=v,B=B,exceed=None,mc_se=None,p_lower=None,p_upper=None)
    k=int((z[ok]>obs).sum());p=k/v
    # Missing fits never treated as a non-exceedance; bounds over all attempts.
    return dict(p=p,valid=v,B=B,exceed=k,mc_se=float(np.sqrt(p*(1-p)/v)),p_lower=k/B,p_upper=(k+B-v)/B)

def conditional(rng,tail,B):
    # Supplement: fixed threshold and tail count, re-estimate conditional
    # MLE alpha. Not a Sharp MP or full CSN refit.
    x=np.sort(tail); t=x[0];y=x[1:];n=len(y)
    if n<2:return None
    s=np.log(y/t).sum()
    if s<=0:return None
    a=1+n/s;obs=ks(y,a,t);vals=[]
    for _ in range(B):
        b=pareto(rng,n,a,t);aa=1+n/np.log(b/t).sum();vals.append(ks(b,aa,t))
    return dict(observed_D=obs,**p_summary(obs,vals,B))

def evaluate(x,shape,seed,B,B_matrix,B_mle,meta):
    x=np.asarray(x,float); assert len(x)==shape[0]
    rng=np.random.default_rng(seed);result=dict(meta)
    mr=safe(lambda:mle(x)); sr=safe(lambda:sharp(x,shape))
    result["mle"]=None if mr is None else mr[0];result["sharp"]=sr
    result["reference_mle"]=grid.ww_reference(x)
    xt=np.sort(x)[:-1]
    result["trim_reference_mle"]=grid.ww_reference(xt)
    result["trim_sharp"]=safe(lambda:sharp(xt,shape))
    if mr:
        r,f=mr;body=x[x<r["onset"]]
        # Fit bulk scale in complementary geometry, independent of Sharp.
        r["mu"]=float(body.mean()) if len(body) else float(x.min())
        vals=[]
        for _ in range(B_mle):
            b=csn(rng,x,r);z=safe(lambda:mle(b));vals.append(z[0]["D"] if z else np.nan)
        result["csn_package"]=dict(observed_D=r["D"],**p_summary(r["D"],vals,B_mle))
        # App D comparison uses powerlaw package; record both automatic nested
        # and nonnested p-values rather than silently choose undocumented option.
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            for nested in (True,False):
                z=safe(lambda:f.distribution_compare("truncated_power_law","power_law",normalized_ratio=True,nested=nested))
                if z:result["tpl_compare_"+str(nested)]=[float(q) for q in z]
        vals=[]
        for _ in range(B_matrix):
            b=matrix_null(rng,shape,r,"mle");z=safe(lambda:mle(b));vals.append(z[0]["D"] if z else np.nan)
        result["mle_matrix"]=dict(observed_D=r["D"],**p_summary(r["D"],vals,B_matrix))
        result["mle_conditional"]=conditional(rng,x[x>=r["onset"]],B)
    if sr:
        r=sr
        for mode,draw,count in (("iid",lambda:mixture(rng,x,r),B),("matrix",lambda:matrix_null(rng,shape,r,"sharp"),B_matrix)):
            vals=[];tails=[]
            for _ in range(count):
                b=draw();z=safe(lambda:sharp(b,shape));vals.append(z["D"] if z else np.nan);tails.append(z["Dt"] if z else np.nan)
            result["sharp_"+mode+"_joint"]=dict(observed_D=r["D"],**p_summary(r["D"],vals,count))
            result["sharp_"+mode+"_tail"]=dict(observed_D=r["Dt"],**p_summary(r["Dt"],tails,count))
        result["sharp_conditional"]=conditional(rng,np.asarray(r["selected"]),B) if len(r["selected"]) else None
        del r["selected"]
    if result["trim_sharp"]:result["trim_sharp"].pop("selected",None)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument("--m",type=int);p.add_argument("--q",type=int);p.add_argument("--shard",type=int);p.add_argument("--vgg",type=Path);p.add_argument("--model");p.add_argument("--layer",type=int);p.add_argument("--B",type=int,default=99);p.add_argument("--B-matrix",type=int,default=49);p.add_argument("--B-mle",type=int,default=199);p.add_argument("--smoke",action="store_true");p.add_argument("--out",type=Path,default=Path("gof-results"));a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.out/"gof.jsonl").open("w") as fp:
        def emit(r):
            fp.write(json.dumps(r,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())+"\n");fp.flush()
        if a.smoke:
            x=np.r_[wishart(np.random.default_rng(1),48,112,1.),pareto(np.random.default_rng(2),16,2.3,2.)]
            r=evaluate(x,(64,128),[43],2,2,2,dict(case="smoke"))
            assert r["csn_package"]["valid"]==2 and r["sharp_iid_joint"]["valid"]>=1
            emit(r);return
        if a.vgg:
            m,n=(4096,25088) if a.layer==1 else ((4096,4096) if a.layer==2 else (1000,4096))
            x=np.load(a.vgg/f"fc{a.layer}.npy")
            emit(evaluate(x,(m,n),[777,a.layer,int(a.model[3:])],a.B,a.B_matrix,a.B_mle,dict(case="vgg",model=a.model,layer=a.layer,m=m,n=n)))
            return
        m=a.m;n=m*a.q;gen.m=m;gen.n=n
        for ci,case in enumerate(gen.cases):
            positive=ci>=8
            for alpha,f,s in itertools.product([1.5,1.8,1.95,2.,2.05,2.3,3.,4.] if positive else [2.],[.05,.2,.4] if positive else [.2],[1.,3.] if ci>=5 else [1.]):
                seed=[m,a.q,a.shard,ci,int(alpha*100),int(f*100),int(s),0]
                w=gen.matrix(np.random.default_rng(np.random.SeedSequence(seed)),case,alpha,f,s)
                x=np.linalg.svd(w,compute_uv=False)**2
                meta=dict(case=case,m=m,n=n,shard=a.shard,rep=0,alpha_generator=alpha if positive else None,fraction=f,scale=s,split="holdout",target_type="planted_component_spectral" if case=="orthogonal_signal" else ("generator_parameter_only" if positive else "control"))
                emit(evaluate(x,(m,n),seed+[941],a.B,a.B_matrix,a.B_mle,meta))
if __name__=="__main__":main()
