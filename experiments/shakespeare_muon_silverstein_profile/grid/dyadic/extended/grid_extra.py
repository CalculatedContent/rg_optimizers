"""Reuse the exact panel grid and window kernels on all newly recovered spectra."""
from pathlib import Path
import sys,subprocess,time,multiprocessing
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from source import HERE,D,sources,save
sys.path.insert(0,str(D/'distorted'))
import experiment as exp
import panel,run,report
from bank import MODELS
from logbands.study import binning
from search import ks,ad
from build import generate

def bank_path(c,workers):
    ref=Path(panel.directory(c))
    if all((ref/f'{i}.npy').exists() for i in panel.IDS):folder=ref
    else:
        folder=HERE/('bank_'+str(c));folder.mkdir(exist_ok=True)
    check=set(panel.IDS[[0,60,245,-2,-1]])
    jobs=[(128/c,i,i in check,folder) for i in panel.IDS if i in check or not (folder/f'{i}.npy').exists()]
    assert 128/(128/c)==c
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(generate,jobs,chunksize=3))
    return folder

# Mirror distorted.experiment.analyze, but count mass as k/128 times the input
# spectrum length, allow 0 effective rank, and score only observed data.
def analyze(data,meta,loss,index,folder):
    loss[loss>=1e45]=np.inf
    A,K,R=np.array(MODELS)[panel.IDS].T
    records=[]
    for j,label in enumerate(run.order):
        x=data[label]
        bins=binning(x)
        for d,method in enumerate(exp.NAMES):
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
                return scale,p
            row=dict(label=label,method=method,status='unsupported',n=len(x))
            null_ok=np.isfinite(vals[A<=0]).any()
            if null_ok:evaluate(null)
            if np.isfinite(vals[A>1]).any():
                sc,p=evaluate(pl)
                k=float(K[pl])*len(x)/128
                rank=int(round(k));alpha=A[pl];r=R[pl]
                boundary=alpha in (1.1,6.5) or K[pl] in (1,127) or r in (1,20) or index[pl,j,d] in (0,len(panel.OFF)-1)
                near=(A>1)&(vals<=1.05*vals[pl])
                scores=report.calc(p)[0]
                row.update(status='ok',alpha=alpha,k=k,rank=rank,ratio=r,scale=sc,onset=r*sc,xmin=x[-rank] if rank else None,
                    loss=vals[pl],KS=ks(p),AD=ad(p),joint6=scores[3],joint4=scores[4],edge=int(boundary),
                    near_lo=A[near].min(),near_hi=A[near].max(),k_lo=K[near].min()*len(x)/128,k_hi=K[near].max()*len(x)/128,
                    alt='unsupported' if not null_ok else 'MP' if A[null]<0 else 'two_atom',
                    alt_loss=vals[null] if null_ok else None,win=int(vals[pl]<vals[null]) if null_ok else None)
            records.append(row)
    return records

def grid(workers):
    exp.HERE=HERE
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffast-math','-ffp-contract=off','-fopenmp-simd','-shared','-fPIC',str(D/'distorted/bands.cpp'),'-o',str(HERE/'kernel.so')],check=True)
    all_x,meta=sources()
    pd.DataFrame(list(meta.values())).to_csv(HERE/'manifest.csv',index=False)
    shapes=sorted({(r['m'],r['n']) for r in meta.values()})
    start=time.monotonic()
    results=[]
    for m,n in shapes:
        q=m/n
        folder=bank_path(q,workers)
        x={k:raw for k,raw in all_x.items() if (meta[k]['m'],meta[k]['n'])==(m,n)}
        exp.prepare(x,folder)
        with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('fork')) as pool:
            output=list(pool.map(exp.score,panel.IDS,chunksize=4))
        loss,index=map(np.stack,zip(*output))
        results.extend(analyze(x,meta,loss,index,folder))
        print('grid',m,n,len(x),len(results),round(time.monotonic()-start,2),flush=True)
    d=pd.DataFrame(results)
    assert len(d)==694*12 and not d.duplicated(['label','method']).any()
    for name,methods in [('grid',run.RULES),('bands',exp.NAMES[6:])]:
        save(d[d.method.isin(methods)],name)
    print(d.groupby(['method','status']).size(),flush=True)
if __name__=='__main__':grid(int(sys.argv[1]))
