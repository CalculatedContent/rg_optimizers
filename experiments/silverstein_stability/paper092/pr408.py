"""Paired PR408 local CDF replay. All inputs immutable, all starts are refit per draw."""
import os
import sys
if "wiki" in sys.argv: os.environ.setdefault("NPY_DISABLE_CPU_FEATURES","AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL")
import argparse,hashlib,time,gzip,csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from weightwatcher import WW_silverstein as ww
from weightwatcher.WW_sharp_mp import selected_tail_ks
from accelerate import fast_ww

def digest(x):
    return hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()

def draw(rng,x,t,alpha):
    bulk=x[x<t]
    nb=int(np.sum(rng.rand(len(x))<len(bulk)/len(x)))
    u=rng.rand(len(x)-nb)
    tail=t*np.maximum(u,1.e-300)**(1/(1-alpha))
    return np.sort(np.r_[rng.choice(bulk,size=nb),tail])

def load():
    global d,z
    df=pd.read_csv("plan.csv",float_precision="round_trip")
    d={r.id:r for r in df.itertuples()}
    z=dict(np.load("spectra.npz",allow_pickle=False))
    assert len(d)==len(z)==884 and set(d)==set(z)
    for i,r in d.items():
        x=z[i]
        assert len(x)==r.m<=r.n and digest(x)==r.sha256 and np.all(np.diff(x)>=0)
    fast_ww.install(ww)

def fit(i,x,rep):
    r=d[i]
    o=dict(id=i,rep=rep,seed=r.seed,sample_sha256=digest(x),status="ok")
    try:
        f=ww.fit_silverstein(x,(r.m,r.n))
    except (ValueError,OverflowError,FloatingPointError,np.linalg.LinAlgError) as e:
        return dict(o,status='unavailable',error=str(e))
    a,k,t=f["alpha"],f["k"],f["empirical_cutoff"]
    o.update(alpha=a,k=k,cutoff=t,bound=f["alpha_at_bound"],valid_starts=f["n_valid_starts"],
             spread=f["alpha_spread"],start=f["alpha_init"],cost=f["cost"])
    if rep<0:
        for key in ("population_onset","population_fraction","population_scale","cdf_ks","cdf_rmse","tail_ks","tail_count","init_source","alpha_center","fraction_center","scale_center","onset_ratio_center","fraction_init","scale_init","onset_ratio_init","n_starts","n_valid_starts","init_clipped"):
            o[key]=f[key]
    if not f['converged'] or f['n_valid_starts']==0:
        o['status']='invalid_fit'
    elif k<10:
        o['status']='short_tail'
    if k>=2:
        y=x[-k:]
        F=-np.expm1((1-a)*np.log(y/t))
        ranks=np.arange(k)/k
        ks=float(max(np.max(F-ranks),np.max(ranks+1/k-F)))
        common=selected_tail_ks(y,a)
        o.update(ks=common if r.group=="Wiki" else ks,common_ks=common)
        if rep<0:
            xx=np.log(y[::-1])
            yy=np.log((np.arange(k)+.5)/k)
            mse=np.mean((yy-(1-a)*(xx-np.log(t)))**2)
            u,v=np.polyfit(xx,yy,1)
            ss=np.mean((yy-(u*xx+v))**2)
            o.update(loglog_rmse=np.sqrt(mse),loglog_linear_rmse=np.sqrt(ss),empirical_line_alpha=1-u,
                    fitted_loglog_r2=1-mse/np.var(yy),tail_decades=np.log10(y[-1]/t),
                    tail_energy=y.sum()/x.sum(),tail_fraction=k/len(x))
    return o

def observed(i):
    return fit(i,z[i],-1)

def batch(args):
    i,start,stop=args
    r=d[i]
    rng=np.random.RandomState(r.seed)
    return [fit(i,x,j) for j,x in ((j,draw(rng,z[i],r.cutoff,r.alpha)) for j in range(stop)) if j>=start]

def main():
    import json,multiprocessing as mp
    load()
    p=Path('pr408.jsonl')
    done={r['id']:r for r in map(json.loads,p.open())} if p.exists() else {}
    ids=sorted(set(d)-set(done),key=lambda i: (['VGG','Wiki','AdamW','SGDM','Muon','Fashion','SETOL'].index(d[i].group),i))
    t=time.monotonic()
    with mp.Pool(int(os.environ.get('WORKERS','3'))) as pool, p.open('a') as f:
        for o in pool.imap_unordered(observed,ids):
            done[o['id']]=o
            print(json.dumps(o,default=lambda a:a.item()),file=f,flush=True)
            if len(done)%25==0:print(len(done), round(time.monotonic()-t,1),flush=True)
    out=pd.DataFrame([done[i] for i in d])
    out.to_csv('pr408.csv',index=False)
    print(out.groupby('status').size())
if __name__=='__main__':main()
