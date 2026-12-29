"""Reconstruct float64 starts from frozen grid shape and offset, with local draws."""
import argparse, sys, time, multiprocessing, csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE))
import experiment as exp
from accelerate import solve,cpu
from starts import start

METHODS=['joint','AD','drop2']
WIDTHS=[128,160,384]

def save(df,name):
    df.to_csv(HERE/(name+'.csv.gz'),index=False,float_format='%.14g',compression={'method':'gzip','mtime':0})

def prepare(width):
    grid=pd.read_csv(HERE/f'grid_{width}.csv.gz',float_precision='round_trip')
    g=grid[grid.method.isin(METHODS)]
    assert len(g)==320*3 and g.status.eq('ok').all()
    pairs,meta=exp.inputs(width,64)
    assert set(g.label)==set(pairs)
    start.SIM=pairs
    start.WIDTH={k:width for k in pairs}
    start.DATA={k:v[0] for k,v in pairs.items()}
    start.GRID={}
    bank=exp.where(width)
    cache={}
    table=np.asarray(exp.MODELS)[exp.panel.IDS]
    records=[]
    for row in g.to_dict('records'):
        target=np.array([row['alpha'],row['k'],row['ratio']])
        idx,=np.flatnonzero(np.all(np.isclose(table,target,rtol=1e-12,atol=0),axis=1))
        i=exp.panel.IDS[idx]
        if i not in cache:
            cache[i]=exp.report.read(bank,i) if (bank/f'{i}.npy').exists() else solve(128/width,i,cpu)
        z,F=cache[i]
        x=start.DATA[row['label']]
        scale0=np.median(x)/np.interp(.5,F,z)
        j,=np.flatnonzero(np.isclose(scale0*np.exp(exp.panel.OFF),row['scale'],rtol=1.e-11,atol=0))
        scale=scale0*np.exp(exp.panel.OFF[j])
        p=np.interp(x/scale,z,F,left=0.,right=1.)
        score=exp.report.calc(p)[0][exp.NAMES.index(row['method'])]
        assert np.isclose(score,row['loss'],rtol=1.e-7,atol=2.e-10),(row['label'],row['method'],score,row['loss'])
        row.update(scale_csv=row['scale'],scale=scale,alpha=table[idx,0],k=int(table[idx,1]),ratio=table[idx,2],
                   model=i,offset=j,delta_scale=abs(scale/row['scale']-1),delta_loss=abs(score-row['loss']))
        records.append(row)
        start.GRID[(row['label'],row['method'])]=row
    cols=['label','method','seed','scenario','model','offset','alpha','k','ratio','scale','scale_csv','delta_scale','delta_loss']
    seeds=pd.DataFrame(records)[cols]
    seeds.to_csv(HERE/f'seeds_{width}.csv.gz',index=False,float_format='%.17g',compression={'method':'gzip','mtime':0})
    orig=pd.read_csv(BASE/'joint'/f'full_{width}'/'seeds.csv',float_precision='round_trip').set_index('label')
    observed=seeds[(seeds.method=='joint')&(seeds.seed<16)].set_index('label').loc[orig.index]
    assert np.array_equal(observed.scale,orig.scale)
    print('seed verification',width,seeds.delta_scale.max(),seeds.delta_loss.max(),flush=True)
    for a in [1.11,2.,6.49]:
        t,w=exp.ss._population(np.array([a,.252,.11,.25]),np)
        ref=start.orig(t,w,128/width,np,refine_bulk=True)
        test=start.faster(t,w,128/width,np,refine_bulk=True)
        assert all(np.array_equal(s,v) for s,v in zip(ref,test))
    exp.ss._forward=start.faster
    return meta,seeds

def fit(width,workers):
    meta,seeds=prepare(width)
    # Reuse paired exact float64 results from the existing 16-seed local experiment.
    a=pd.read_csv(BASE/'refined.csv.gz',float_precision='round_trip')
    a=a[(a.width==width)&a.method.isin(['AD','drop2'])]
    b=pd.read_csv(BASE/'joint'/f'full_{width}'/'refined.csv.gz',float_precision='round_trip')
    old=pd.concat([a,b],ignore_index=True)
    assert len(old)==240 and old.seed.max()==15 and not old.duplicated(['label','method']).any()
    fields=['width','scenario','seed']+start.FIELDS
    path=HERE/f'trace_{width}.tmp'
    seen={}
    if path.exists():
        with path.open() as f:seen={(r['label'],r['method']):r for r in csv.DictReader(f)}
    tasks=[]
    lookup={}
    for k in sorted(meta,key=lambda k:(meta[k]['seed'],meta[k]['scenario'])):
        if meta[k]['seed']<16:continue
        for name in METHODS:
            row=start.GRID[k,name]
            key=(k,row['model'],row['offset'])
            if key not in lookup:
                lookup[key]=(k,name)
                if (k,name) not in seen:tasks.append((k,name))
    begin=time.monotonic()
    with path.open('a' if seen else 'w') as f,ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('fork')) as pool:
        w=csv.DictWriter(f,fieldnames=fields)
        if not seen:w.writeheader()
        for j,r in enumerate(pool.map(start.work,tasks,chunksize=1),1):
            r.update(meta[r['label']]);w.writerow(r);f.flush()
            seen[r['label'],r['method']]=r
            if j%50==0 or j==len(tasks):print(width,j,len(tasks),round(time.monotonic()-begin,2),flush=True)
    raw=pd.read_csv(path,float_precision='round_trip').set_index(['label','method'])
    rows=[]
    for (k,name),row in start.GRID.items():
        if row['seed']<16:continue
        src=lookup[(k,row['model'],row['offset'])]
        rows.append(dict(raw.loc[src].to_dict(),label=k,method=name))
    result=pd.concat([old,pd.DataFrame(rows)],ignore_index=True)[fields]
    assert len(result)==960 and not result.duplicated(['label','method']).any()
    assert set(result.label)==set(meta) and result.groupby('label').method.nunique().eq(3).all()
    assert result[result.status=='ok'].onset.notna().all()
    save(result,f'local_{width}')
    print('completed',width,result.status.value_counts().to_dict(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--widths',nargs='+',type=int,default=WIDTHS)
    args=p.parse_args()
    for width in args.widths: fit(width,args.workers)
