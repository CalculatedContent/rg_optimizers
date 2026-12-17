"""Reproduce the historical vectorized-power inputs on any x86-64 worker.
The correction file stores small signed integer ULP increments to scalar powers.
They apply to sorted, positive eigenvalues. Verify every full 360-draw digest.
"""
import csv,hashlib,gzip,math,sys,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import replay
from exact import scalar
from functools import lru_cache
SLOW=(5,13,14,18,19)
ROOT=Path(__file__).resolve().parent

def generate():
    import pandas as pd
    replay.load()
    obs=pd.read_csv('observed.csv' if Path('observed.csv').is_file() else 'out/observed.csv')
    df=pd.read_csv('check-rest.csv',float_precision='round_trip').set_index('id')
    ids=[i for i in obs.loc[obs.status=='ok','id'] if replay.d[i].group!='Wiki']
    assert len(ids)==666
    with open('vector.csv','w',newline='') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(['id','index','reference_digests'])
        for j,i in enumerate(ids):
            a=df.loc[i]
            if a.same==360:out.writerow([i,j,a.reference_digests])
    with ProcessPoolExecutor(max_workers=5) as pool:
        parts=list(pool.map(calculate,read()))
    all_bytes=b''.join(parts)
    print('sizes',len(parts),len(all_bytes))
    with open('ulps.bin','wb') as f:f.write(zlib.compress(all_bytes,9))
    print('compressed',Path('ulps.bin').stat().st_size)

def read():
    with open('vector.csv') as f:return [(r['id'],int(r['index']),r['reference_digests']) for r in csv.DictReader(f)]

def calculate(rec):
    i,j,h=rec
    r=replay.d[i]
    x=replay.z[i]
    z=list(scalar(r,x))
    rng=np.random.RandomState(r.seed)
    native=[replay.draw(rng,x,r.cutoff,r.alpha) for _ in range(360)]
    assert hashlib.sha256(''.join(map(replay.digest,native)).encode()).hexdigest()==h,i
    ind=sorted(k for k in range(360) if (k//18-j)%20 in SLOW)
    delta=np.array(native)[ind].view(np.int64)-np.array(z)[ind].view(np.int64)
    assert np.max(np.abs(delta))<=2
    return delta.astype('i1').tobytes()

def initialize():
    global tasks
    replay.load()
    raw=zlib.decompress((ROOT/'ulps.bin').read_bytes())
    offset=0
    tasks=[]
    for i,j,h in read():
        m=replay.d[i].m
        a=np.frombuffer(raw,dtype='i1',offset=offset,count=90*m).reshape(90,m)
        offset+=90*m
        tasks.append((i,j,a))
    assert offset==len(raw)

def run(arg):
    idx,block=arg
    i,j,D=tasks[idx]
    r=replay.d[i]
    out=[]
    for k,a in enumerate(scalar(r,replay.z[i])):
        if k>=18*(block+1):break
        if k//18!=block:continue
        ind=sorted((s+j)%20 for s in SLOW).index(block)*18+k%18
        delta=D[ind]
        if np.any(delta):
            corrected=(a.view(np.int64)+delta).view(np.float64)
            out.append(replay.fit(i,corrected,k))
    return out

if __name__=='__main__':
    if sys.argv[1]=='generate':
        generate()
    else:
        index=int(sys.argv[1]); assert 0<=index<20
        work=[(idx,(j+s)%20) for idx,(i,j,h) in enumerate(read()) for s in SLOW]
        np.random.default_rng(407).shuffle(work)
        work=work[index::20]
        fields="id rep seed sample_sha256 status error alpha k cutoff bound valid_starts spread start cost ks common_ks".split()
        with ProcessPoolExecutor(max_workers=4,initializer=initialize) as pool, gzip.open(f'vector-{index}.csv.gz','wt',newline='') as out:
            w=csv.DictWriter(out,fieldnames=fields)
            w.writeheader()
            for n,rows in enumerate(pool.map(run,work)):
                w.writerows(rows)
                if n%15==0:print(n,len(rows),flush=True)

