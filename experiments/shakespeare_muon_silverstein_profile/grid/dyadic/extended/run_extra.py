"""Additional crossover cohort. Run from grid with PYTHONPATH=.:..:dyadic."""
import sys,argparse,time,multiprocessing,csv,fcntl
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from source import HERE,D,sources,save
from starts import start
from bank import ss

def starts(args):
    data,meta=sources()
    start.DATA=data
    start.WIDTH={k:info['n'] for k,info in meta.items()}
    start.SIM={}
    start.GRID={}
    methods=args.methods or (start.METHODS if args.default else start.CENTERS)
    if set(methods)&set(start.RULES):
        with (HERE/'grid.csv.gz').open('rb') as fp:
            import gzip,io
            for r in csv.DictReader(io.TextIOWrapper(gzip.GzipFile(fileobj=fp))):
                if r['method'] in start.RULES:start.GRID[(r['label'],r['method'])]=r
        assert len(start.GRID)==len(data)*len(start.RULES)
    # Confirm acceleration on both short local and 130-node CDFs.
    for c in (1.,.75,1/3,256/784):
        for a in (1.11,2.1,6.49):
            t,w=ss._population(np.array([a,.24,.12,.19]),np)
            for dense in (False,True):
                kw=dict(refine_bulk=True)
                if dense:
                    t=np.r_[1.,1.2*np.exp(ss._LOG_QUANTILES/(a-1))]
                    w=np.r_[.76,.24*ss._MASSES]
                    kw.update(bulk_points=2048)
                ref=start.orig(t,w,c,np,**kw)
                new=start.faster(t,w,c,np,**kw)
                assert all(np.array_equal(u,v) for u,v in zip(ref,new))
    ss._forward=start.faster
    assert 0<=args.shard<args.shards
    keys=sorted(data,key=lambda k:(0 if meta[k]['kind']=='null' else 1,k))
    rng=np.random.default_rng(7712493)
    rng.shuffle(keys)
    keys=keys[args.shard::args.shards]
    begin=time.monotonic()
    tag='' if args.shards==1 else f'_{args.shard:02d}-of-{args.shards:02d}'
    launched=time.time_ns()
    for method in methods:
        prefix=f'start_{method}{tag}'
        path=HERE/(prefix+'.tmp')
        # Simultaneous invocations may share centers. Accept a center only
        # if another worker finished it after this invocation started.
        lock=(HERE/(prefix+'.lock')).open('a')
        fcntl.flock(lock,fcntl.LOCK_EX)
        dest=HERE/(prefix+'.csv.gz')
        if dest.is_file() and dest.stat().st_mtime_ns > launched:
            existing=pd.read_csv(dest)
            assert len(existing)==len(keys) and set(existing.label)==set(keys)
            assert existing.method.eq(method).all()
            print('concurrent replay completed',method,len(keys),flush=True)
            lock.close()
            continue
        completed={}
        if args.resume and path.exists():
            with path.open() as f:
                completed={r['label']:r for r in csv.DictReader(f)}
            assert set(completed)<=set(keys)
        jobs=[(k,method) for k in keys if k not in completed]
        with path.open('a' if completed else 'w') as f, ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('fork')) as pool:
            writer=csv.DictWriter(f,fieldnames=start.FIELDS,lineterminator='\n')
            if not completed:writer.writeheader()
            for row in pool.map(start.work,jobs,chunksize=1):
                writer.writerow(row)
                f.flush()
                completed[row['label']]=row
                if len(completed)%50==0:print('start',method,len(completed),round(time.monotonic()-begin,2),flush=True)
        assert set(completed)==set(keys)
        result=pd.read_csv(path,float_precision='round_trip')
        assert len(result)==len(keys) and not result.label.duplicated().any()
        save(result.dropna(axis=1,how='all'),prefix)
        lock.close()
        print(prefix,len(result),result.status.value_counts().to_dict(),round(time.monotonic()-begin,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',choices=['grid','tail','starts'])
    p.add_argument('workers',type=int,nargs='?',default=2)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--default',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--methods',nargs='+',choices=start.METHODS)
    args=p.parse_args()
    if args.step=='starts':starts(args)
    elif args.step=='grid':
        from grid_extra import grid
        grid(args.workers)
    else:
        from tail_extra import tail
        tail(args.workers)
