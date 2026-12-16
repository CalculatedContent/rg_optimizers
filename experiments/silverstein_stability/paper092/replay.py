"""Paired 0.9.2 CDF replay. All inputs immutable, all starts are refit per draw."""
import os
import sys
if "wiki" in sys.argv: os.environ.setdefault("NPY_DISABLE_CPU_FEATURES","AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL")
import argparse,hashlib,time,gzip,csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from ww import WW_silverstein as ww
from ww.WW_sharp_mp import selected_tail_ks
import fast_ww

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
        f=ww.fit_silverstein(x,(r.m,r.n),objective="cdf",alpha_init="multistart")
    except (ValueError,OverflowError,FloatingPointError,np.linalg.LinAlgError) as e:
        return dict(o,status='unavailable',error=str(e))
    a,k,t=f["alpha"],f["k"],f["empirical_cutoff"]
    o.update(alpha=a,k=k,cutoff=t,bound=f["alpha_at_bound"],valid_starts=f["n_valid_starts"],
             spread=f["alpha_spread"],start=f["alpha_init"],cost=f["cost"])
    if rep<0:
        for key in ("population_onset","population_fraction","population_scale","cdf_ks","cdf_rmse"):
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
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--count',type=int,default=1)
    p.add_argument('--draws',type=int,default=360)
    p.add_argument('--stage',choices=['observed','wiki','rest','smoke'],default='observed')
    p.add_argument('--out',type=Path,default=Path('out'))
    a=p.parse_args()
    load()
    a.out.mkdir(exist_ok=True)
    t=time.monotonic()
    with ProcessPoolExecutor(a.workers) as pool:
        if a.stage=='observed':
            obs=pd.DataFrame(pool.map(observed,d,chunksize=2))
            obs.to_csv(a.out/'observed.csv',index=False)
            print(obs.groupby('status').size(),time.monotonic()-t,flush=True)
            return
        if a.stage=='smoke':
            for i in ['s43452_L5_Q','vgg19_fc2','sgdm_1340_20000_03','setol_lr16_seed0_fc1']:
                print(observed(i),batch((i,0,1)),flush=True)
            return
        obs=pd.read_csv('observed.csv')
        ids=[i for i in obs.loc[obs.status=='ok','id'] if (d[i].group=='Wiki')==(a.stage=='wiki')]
        rng=np.random.default_rng(407)
        # Split each 360-draw series evenly, also when runners differ in speed.
        ix=np.arange(a.draws)
        tasks=[]
        for idx,i in enumerate(ids):
            reps=np.array_split(ix,a.count)[(a.index+idx)%a.count]
            for r in np.array_split(reps,max(1,len(reps)//5)):
                if len(r): tasks.append((i,int(r[0]),int(r[-1])+1))
        rng.shuffle(tasks)
        print(a.stage,len(ids),len(tasks),os.cpu_count(),flush=True)
        cnt=0
        fields="id rep seed sample_sha256 status error alpha k cutoff bound valid_starts spread start cost ks common_ks".split()
        with gzip.open(a.out/f'{a.stage}-{a.index}.csv.gz','wt',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=fields)
            w.writeheader()
            for j,rows in enumerate(pool.map(batch,tasks)):
                w.writerows(rows)
                cnt+=len(rows)
                if (j+1)%80==0 or j==5:
                    fp.flush()
                    print(cnt,round(time.monotonic()-t,2),flush=True)
        assert cnt==sum(b-a for _,a,b in tasks)
        print("completed",cnt,round(time.monotonic()-t,2))

if __name__=='__main__':main()
