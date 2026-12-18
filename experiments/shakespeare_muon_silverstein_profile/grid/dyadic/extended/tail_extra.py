"""Use the unmodified tail.fit_case protocol and compile its kernel locally."""
import sys,time,subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import pandas as pd
from source import HERE,D,sources,save
sys.path.insert(0,str(D/'tail'))
import fit

def worker(job):
    try:
        return fit.fit_case((job,None))
    except Exception as exc:
        print('EXCEPTION',job[0],repr(exc),flush=True)
        raise
def tail(workers):
    data,meta=sources()
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffast-math','-ffp-contract=off','-fopenmp-simd','-shared','-fPIC',str(D/'tail/rank.cpp'),'-o',str(HERE/'rank.so')],check=True)
    fit.HERE=HERE
    jobs=[(l,x,(meta[l]['m'],meta[l]['n']),None,None) for l,x in data.items()]
    t=time.monotonic()
    records=[]
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('fork')) as pool:
        for i,result in enumerate(pool.map(worker,jobs,chunksize=2),1):
            for row in result:
                info=meta[row['label']]
                row.update(suite='real' if info['kind']=='real' else 'crossover-null',kind=info['group'])
            records.extend(result)
            if i%50==0:print('tail',i,round(time.monotonic()-t,1),flush=True)
    d=pd.DataFrame(records)
    assert len(d)==694*16 and not d.duplicated(['label','method']).any()
    for tag,g in d.groupby('method'):save(g.dropna(axis=1,how='all'),'tail_'+tag)
    print(d.groupby(['method','status']).size(),flush=True)
if __name__=='__main__':tail(int(sys.argv[1]))
