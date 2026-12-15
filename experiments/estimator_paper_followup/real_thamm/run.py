"""Paired, full-refit Thamm bootstrap on archived neural network spectra."""
import argparse, csv, gzip, hashlib, json, os, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.stats import beta
import mle
from vendor.WW_sharp_mp import fit_sharp_mp, selected_tail_ks
from vendor.WW_silverstein import fit_silverstein

ROOT = Path(__file__).resolve().parent
METHODS = ("MLE","Slope_MP","Silverstein")
COUNTS = dict(VGG=12, SETOL=90, Fashion=360, SGDM=130, AdamW=130, Muon=130)
METRICS = """id method status decision alpha k cutoff ks common_ks loglog_rmse
loglog_linear_rmse r2 tail_fraction alpha_sd requested valid exceed p_lower p_upper
mc_lower mc_upper bound alpha_p025 alpha_p975 k_median valid_fraction
common_valid common_exceed common_p_lower common_p_upper
short_tail tail_decades tail_energy empirical_line_alpha proxy_fraction population_onset
mp_edge onset fitted_loglog_r2 invalid_reasons""".split()
def read(path):
    with open(path,newline="") as f:
        return list(csv.DictReader(f))

def digest(a):
    return hashlib.sha256(np.sort(a).astype("<f8").tobytes()).hexdigest()

def load():
    rows=read(ROOT/"manifest.csv")
    assert Counter(r["group"] for r in rows)==COUNTS
    assert len(set(r["id"] for r in rows))==len(rows)
    arrays={}
    for f in sorted(set(r["archive"] for r in rows)):
        with np.load(ROOT/"inputs"/f,allow_pickle=False) as z:
            assert set(z.files)=={r["id"] for r in rows if r["archive"]==f}
            arrays.update({k:np.sort(z[k].astype(float)) for k in z.files})
    for r in rows:
        x=arrays[r["id"]]
        assert x.ndim==1 and len(x)==int(r["m"])<=int(r["n"])
        assert np.all(np.isfinite(x)) and x[0]>=0 and digest(x)==r["sha256"]
    return rows,arrays

def fit(x,shape,name,observed=False):
    """Each statistic refers only to the chosen tail. Refit the selector every time."""
    out=dict(status="ok",bound=False)
    if name=="MLE":
        a,t,k,d=mle.fit(x)
    elif name=="Slope_MP":
        if len(x)<12: return dict(status="requires_12_modes")
        z=fit_sharp_mp(x,shape)
        edge=z["bulk_mean"]*(1+np.sqrt(z["q"]))**2
        t=max(edge,z["tail_onset"])
        k=int(len(x)-np.searchsorted(x,t))
        out.update(mp_edge=edge,onset=z["tail_onset"])
    else:
        if len(x)<20: return dict(status="requires_20_modes")
        z=fit_silverstein(x,shape)
        k=z["k"]
        # Map the fitted population fraction to the same number of top sample modes.
        # The population onset is in population units and is not the sample cutoff.
        t=x[-k] if k else np.nan
        out.update(proxy_fraction=z["population_fraction"],population_onset=z["population_onset"])
    if name!="MLE":
        a=z["alpha"]
        out["bound"]=z["alpha_at_bound"]
        if not z["converged"]: out["status"]="nonconverged"
        elif k<10: out["status"]="fewer_than_10_tail_modes"
        elif not np.isfinite(a) or a<=1: out["status"]="invalid_alpha"
        else:
            F=-np.expm1((1-a)*np.log(x[-k:]/t))
            ranks=np.arange(k)/k
            d=float(max(np.max(F-ranks),np.max(ranks+1/k-F)))
    out.update(alpha=float(a),cutoff=float(t),k=k,tail_fraction=k/len(x),short_tail=k<10)
    if out["status"]!="ok": return out
    y=x[-k:]
    common=selected_tail_ks(y,a)
    if not np.isfinite([d,common]).all(): return dict(out,status="invalid_ks")
    out.update(ks=float(d),common_ks=float(common))
    if observed:
        # Log empirical survival at midranks, without binning. Natural logarithms.
        xx=np.log(y[::-1])
        yy=np.log((np.arange(k)+.5)/k)
        pred=(1-a)*(xx-np.log(t))
        u,v=np.polyfit(xx,yy,1)
        ss=np.mean((yy-(u*xx+v))**2)
        mse=np.mean((yy-pred)**2)
        out.update(loglog_rmse=np.sqrt(mse),loglog_linear_rmse=np.sqrt(ss),
                   empirical_line_alpha=1-u,r2=1-ss/np.var(yy),fitted_loglog_r2=1-mse/np.var(yy),
                   tail_decades=np.log10(y[-1]/t),tail_energy=y.sum()/x.sum())
    return out

def safe_fit(x,shape,name,observed=False):
    try:
        return fit(x,shape,name,observed)
    except (ValueError,FloatingPointError,np.linalg.LinAlgError,OverflowError) as e:
        return dict(status=type(e).__name__+" "+str(e)[:150])

def sample(rng,x,base):
    # Frozen historical null, including its RNG draw order and resampled bulk.
    bulk=x[x<base["cutoff"]]
    nb=int(np.sum(rng.rand(len(x))<len(bulk)/len(x)))
    u=rng.rand(len(x)-nb)
    tail=base["cutoff"]*np.maximum(u,1.e-300)**(1/(1-base["alpha"]))
    return np.sort(np.r_[rng.choice(bulk,size=nb),tail])

def counts(obs,samples,key):
    b=len(samples)
    good=[r for r in samples if r["status"]=="ok"]
    h=sum(r[key]>=obs[key] for r in good)
    n=len(good)
    return n,h,(1+h)/(1+b),(1+h+b-n)/(1+b)

def summarize(obs,rows):
    if obs["status"]!="ok":
        return dict(obs,requested=0,valid=0,exceed=0,decision="unavailable")
    b=len(rows)
    n,h,lo,hi=counts(obs,rows,"ks")
    cn,ch,cl,cu=counts(obs,rows,"common_ks")
    bad=Counter(r["status"] for r in rows if r["status"]!="ok")
    good=[r for r in rows if r["status"]=="ok"]
    a=[r["alpha"] for r in good]
    results=dict(obs,requested=b,valid=n,exceed=h,p_lower=lo,p_upper=hi,valid_fraction=n/b,
                 common_valid=cn,common_exceed=ch,common_p_lower=cl,common_p_upper=cu,
                 mc_lower=0 if h==0 else beta.ppf(.025,h,b-h+1),
                 mc_upper=1 if h==n else beta.ppf(.975,h+b-n+1,n-h),
                 decision="pass" if lo>=.05 else ("fail" if hi<.05 else "unresolved"),
                 invalid_reasons=json.dumps(bad,sort_keys=True))
    if n>1:
        results.update(alpha_sd=np.std(a,ddof=1),alpha_p025=np.quantile(a,.025),
                       alpha_p975=np.quantile(a,.975),k_median=np.median([r["k"] for r in good]))
    return results

def one(job):
    r,x,b,out=job
    shape=int(r["m"]),int(r["n"])
    ident=r["id"]
    obs={name:safe_fit(x,shape,name,True) for name in METHODS}
    if obs["MLE"]["status"]!="ok":raise ValueError((ident,obs["MLE"]))
    active=[name for name in METHODS if obs[name]["status"]=="ok"]
    seed=1 if r["group"]=="VGG" else int(hashlib.sha256(ident.encode()).hexdigest()[:8],16)
    rng=np.random.RandomState(seed)
    data={name:[] for name in METHODS}
    with gzip.open(out/"refits"/(ident+".csv.gz"),"wt",newline="") as f:
        w=csv.DictWriter(f,fieldnames="rep seed sample_sha256 method status alpha k cutoff ks common_ks bound".split(),extrasaction="ignore")
        w.writeheader()
        for j in range(b):
            draw=sample(rng,x,obs["MLE"])
            sha=digest(draw)
            for name in active:
                z=safe_fit(draw,shape,name)
                w.writerow(dict(z,rep=j,seed=seed,sample_sha256=sha,method=name))
                data[name].append(z)
    return [dict(summarize(obs[name],data[name]),id=ident,method=name) for name in METHODS]

def validate(rows,arrays):
    print("Real matrices",Counter(r["group"] for r in rows),flush=True)
    for r in read(ROOT/"inputs/vgg_reference.csv"):
        if r["method"]!="Thamm_MLE_KS_xmax":continue
        x=arrays[r["id"]]
        a,t,k,d=mle.fit(x)
        assert digest(x)==r["input_sha256"] and k==int(r["k"])
        np.testing.assert_allclose([a,t,d],list(map(float,(r["alpha"],r["cutoff"],r["D"]))),atol=1e-10)
    for g in ("SGDM","AdamW","Muon"):
        assert sum(r["group"]==g and r["layer"].endswith((".Q",".K")) for r in rows)==40
    assert all(float(r["value"])==float(r["best_test_accuracy"]) for r in rows if r["group"]=="Fashion")

def run():
    p=argparse.ArgumentParser()
    p.add_argument("shard")
    p.add_argument("--draws",type=int,default=360)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--out",type=Path,default=Path("results"))
    args=p.parse_args()
    assert args.draws>0
    rows,x=load()
    if args.shard=="smoke":
        validate(rows,x)
        rows=[next(r for r in rows if r["group"]==g and (r["layer"].endswith(".Q") if g in ["AdamW","Muon","SGDM"] else r["layer"]=="FC1")) for g in COUNTS]
    else:
        rows=[r for r in rows if r["shard"]==args.shard]
    assert rows
    out=args.out
    (out/"refits").mkdir(parents=True,exist_ok=True)
    with open(out/"selection.csv","w",newline="") as fo:
        w=csv.DictWriter(fo,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    jobs=[(r,x[r["id"]],args.draws,out) for r in rows]
    allrows=[]
    with open(out/"metrics.csv","w",newline="") as f, ProcessPoolExecutor(args.workers) as pool:
        w=csv.DictWriter(f,fieldnames=METRICS)
        w.writeheader()
        for batch in pool.map(one,jobs):
            allrows.extend(batch)
            w.writerows(batch)
            f.flush()
            print(batch[0]["id"],[(d["method"],d["status"],d["valid"],d["decision"]) for d in batch],flush=True)
    assert len(allrows)==3*len(jobs)
    if args.shard=="smoke":
        for name in METHODS:
            assert any(d["valid"]>0 and d["method"]==name for d in allrows)
        assert any(d["valid"]>0 and d["method"]=="Silverstein" and d["id"].startswith("vgg") for d in allrows)
if __name__=="__main__":
    run()
