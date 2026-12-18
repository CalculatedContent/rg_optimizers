"""Fresh, paired family stress experiment for WeightWatcher 0.9.3."""
import os,sys,time,argparse,csv,ctypes as ct,subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import numpy as np
import pandas as pd
import run,panel,report
from logbands.study import binning
from build import where,build,HERE
from bank import MODELS,ss
from search import ks,ad
from starts import start

SCENARIOS=('exact','jitter','curve','both','MP')
NAMES=run.RULES+['log_sqrt2','log_2','log_4','pure_sqrt2','pure_2','pure_4']
SEED=91723623

def draw(seed,split,n):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,seed,split]))
    G=rng.standard_normal((128,384))[:,:n]/np.sqrt(n)
    jitter=rng.uniform(.95,1.05,size=122)
    ell=rng.exponential(size=6)
    curved=2*ell/(1+np.sqrt(1+.16*ell))
    assert np.allclose(curved+.04*curved**2,ell)
    for scenario in SCENARIOS:
        tau=np.ones(128)
        if scenario in ('jitter','both'): tau[:-6]=jitter
        if scenario!='MP':
            tau[-6:]=1.2*np.exp(curved if scenario in ('curve','both') else ell)
        w=G*np.sqrt(tau[:,None])
        ev=np.linalg.eigvalsh(w@w.T)
        assert ev[0]>0 and np.all(np.diff(ev)>0)
        yield scenario,ev

def inputs(n,reps):
    pairs={}
    metadata={}
    for seed in range(reps):
        train,test=[dict(draw(seed,split,n)) for split in [0,1]]
        for scenario in SCENARIOS:
            kind='MP' if scenario=='MP' else 'overlap'
            label=f'stress:{kind}:{n}-{seed}-{scenario}'
            pairs[label]=(train[scenario],test[scenario])
            metadata[label]=dict(label=label,width=n,scenario=scenario,seed=seed)
    return pairs,metadata

def prepare(data,folder):
    global BAND,E,O,H
    run.D=HERE
    run.OFFSETS=panel.OFF
    run.setup(data,folder)
    assert len(run.groups)==1
    BAND=ct.CDLL(str(HERE/'kernel.so')).count_scores
    BAND.argtypes=[ct.c_int]*5+[ct.c_void_p]*9
    BAND.restype=None
    x,m,_=run.groups[0]
    grids=[binning(q) for q in x]
    H=np.array([[len(e)-1 for e,y in g] for g in grids],dtype=np.int32)
    cap=4*H[:,2].max()+1
    E=m[:,None]*np.exp2(np.arange(cap)/2)
    O=np.zeros((len(x),3,cap))
    for i,g in enumerate(grids):
        for r,(edges,y) in enumerate(g):
            np.testing.assert_array_equal(edges,E[i,:1+(len(edges)-1)*2**r:2**r])
            O[i,r,:len(y)]=np.sqrt(y+.375)

def score(i):
    rank,idx=run.score(i)
    z,F=np.load(run.folder/f'{i}.npy')
    x,m,_=run.groups[0]
    s=m[:,None]/np.interp(.5,F,z)*np.exp(panel.OFF)
    band=np.empty((len(m),6))
    ix=np.empty(band.shape,dtype=np.uint8)
    arr=[x,s,z,F,E,O,H,band,ix]
    assert all(a.flags.c_contiguous for a in arr)
    BAND(*x.shape,len(panel.OFF),len(z),E.shape[1],*[a.ctypes.data for a in arr])
    return np.column_stack([rank,band]),np.column_stack([idx,ix])

def analyze(data,meta,loss,index,folder):
    loss[loss>=1e45]=np.inf
    A,K,R=np.array(MODELS)[panel.IDS].T
    records=[]
    for j,label in enumerate(run.order):
        x,y=data[label]
        bins=binning(x)
        for d,method in enumerate(NAMES):
            vals=loss[:,j,d]
            pl=np.argmin(np.where(A>1,vals,np.inf))
            null=np.argmin(np.where(A<=0,vals,np.inf))
            def evaluate(b):
                z,F=report.read(folder,panel.IDS[b])
                scale=np.median(x)/np.interp(.5,F,z)*np.exp(panel.OFF[index[b,j,d]])
                def cdf(l):return np.interp(l/scale,z,F,left=0.,right=1.)
                p=cdf(x)
                if d<6:goal=report.calc(p)[0][d]
                else:
                    edges,obs=bins[d%3]
                    counts=len(x)*np.maximum(0,np.diff(np.r_[cdf(edges),1.]))
                    goal=np.mean(4*(np.sqrt(counts+.375)-np.sqrt(obs+.375))**2)/len(x)
                    if d<9:goal+=ad(p)
                if not np.isclose(goal,vals[b],atol=2.e-9,rtol=1e-6):
                    raise ValueError((label,method,b,goal,vals[b]))
                return scale,p,cdf(y)
            row=dict(**meta[label],method=method,status='unsupported')
            null_ok=np.isfinite(vals[A<=0]).any()
            if null_ok:evaluate(null)
            if np.isfinite(vals[A>1]).any():
                sc,p,q=evaluate(pl)
                k=int(K[pl]); alpha=A[pl]; r=R[pl]
                boundary=alpha in (1.1,6.5) or k in (1,127) or r in (1,20) or index[pl,j,d] in (0,len(panel.OFF)-1)
                row.update(status='ok',alpha=alpha,k=k,rank=k,ratio=r,scale=sc,onset=r*sc,xmin=x[-k],
                    loss=vals[pl],KS=ks(p),AD=ad(p),test_KS=ks(q),test_AD=ad(q),edge=int(boundary),
                    alt='unsupported' if not null_ok else 'MP' if A[null]<0 else 'two_atom',
                    alt_loss=vals[null] if null_ok else None,win=int(vals[pl]<vals[null]) if null_ok else None)
            records.append(row)
    return records

def grid(n,reps,workers):
    folder=where(n)
    pairs,meta=inputs(n,reps)
    data={k:x for k,(x,_) in pairs.items()}
    prepare(data,folder)
    with ProcessPoolExecutor(workers,initializer=prepare,initargs=(data,folder)) as pool:
        output=list(pool.map(score,panel.IDS,chunksize=4))
    loss,index=map(np.stack,zip(*output))
    records=analyze(pairs,meta,loss,index,folder)
    save(pd.DataFrame(records),f'grid_{n}')
    return records

def refine(records,widths,reps,workers,methods):
    start.DATA={};start.SIM={};start.WIDTH={};meta={}
    for n in widths:
        pairs,info=inputs(n,reps)
        meta.update(info)
        start.SIM.update(pairs)
        start.DATA.update({k:x for k,(x,_) in pairs.items()})
        start.WIDTH.update({k:n for k in pairs})
    start.GRID={(r['label'],r['method']):r for r in records}
    assert all(r['status']=='ok' for r in records if r['method'] in methods)
    for n in widths:
        for a in [1.11,2.,6.49]:
            t,w=ss._population(np.array([a,.252,.11,.25]),np)
            ref=start.orig(t,w,128/n,np,refine_bulk=True)
            fast=start.faster(t,w,128/n,np,refine_bulk=True)
            assert all(np.array_equal(u,v) for u,v in zip(ref,fast))
    ss._forward=start.faster
    jobs=[(k,m) for k in sorted(meta,key=lambda k: (meta[k]['seed'],meta[k]['width'],meta[k]['scenario'])) for m in methods]
    t=time.monotonic()
    results=[]
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('fork')) as pool,(HERE/'progress.tmp').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['width','scenario','seed']+start.FIELDS)
        w.writeheader()
        for i,r in enumerate(pool.map(start.work,jobs,chunksize=1)):
            r.update(meta[r['label']]);w.writerow(r);f.flush()
            results.append(r)
            if i<3 or (i+1)%50==0:print('WW',i+1,len(jobs),round(time.monotonic()-t,1),flush=True)
    save(pd.DataFrame(results),'refined')

def save(data,tag):
    data.to_csv(HERE/(tag+'.csv.gz'),index=False,float_format='%.14g',compression={'method':'gzip','mtime':0})

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--widths',nargs='+',type=int,default=[128,160,384])
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--reps',type=int,default=16)
    parser.add_argument('--methods',nargs='+',default=['drop2','slope','dyadic','AD','log_2'])
    parser.add_argument('--reuse-grid',action='store_true')
    args=parser.parse_args()
    assert set(args.widths)<={128,160,384}
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffast-math','-ffp-contract=off','-fopenmp-simd','-shared','-fPIC',str(HERE/'bands.cpp'),'-o',str(HERE/'kernel.so')],check=True)
    records=[]
    t=time.monotonic()
    for n in args.widths:
        if args.reuse_grid:
            d=pd.read_csv(HERE/f'grid_{n}.csv.gz')
            assert d.label.nunique()==args.reps*5
            records.extend(d.to_dict('records'))
        else:
            build(n,args.workers)
            records.extend(grid(n,args.reps,args.workers))
        print('grid done',n,round(time.monotonic()-t,1),flush=True)
    if args.methods:refine(records,args.widths,args.reps,args.workers,args.methods)
