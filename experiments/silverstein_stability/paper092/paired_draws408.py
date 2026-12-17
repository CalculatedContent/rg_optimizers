"""Regenerate and verify all 360 shared null spectra for each matrix, then refit PR 408."""
import csv, math, zlib, hashlib, sys, time, multiprocessing as mp, gzip
from pathlib import Path
import numpy as np, pandas as pd
import pr408 as p
def samples(i):
    r=p.d[i];x=p.z[i];rng=np.random.RandomState(r.seed)
    b=x[x<r.cutoff];ex=1/(1-r.alpha)
    for j in range(360):
        nb=int(np.sum(rng.rand(len(x))<len(b)/len(x)))
        u=np.maximum(rng.rand(len(x)-nb),1.e-300); v=rng.choice(b,size=nb)
        yield np.sort(np.r_[v,r.cutoff*np.fromiter((math.pow(t,ex) for t in u),float,len(u))])
def sha(a):return hashlib.sha256(''.join(map(p.digest,a)).encode()).hexdigest()
def gen():
    ref=pd.concat([pd.read_csv(f'check-{k}.csv') for k in ['rest','wiki']]).set_index('id').reference_digests.to_dict()
    assert set(ref)==set(p.d)
    with open('corrections.csv','w') as g,open('corrections.z','wb') as f:
        print('id,digest,size',file=g)
        for i,r in p.d.items():
            a=np.array(list(samples(i)))
            c=b''
            if sha(a)!=ref[i]:
                rng=np.random.RandomState(r.seed)
                b=np.array([p.draw(rng,p.z[i],r.cutoff,r.alpha) for j in range(360)])
                assert sha(b)==ref[i],i
                diff=b.view('i8')-a.view('i8')
                assert abs(diff).max()<128
                c=zlib.compress(diff.astype('i1').tobytes(),6)
                f.write(c)
            print(i,ref[i],len(c),sep=',',file=g)
def load_series(ids,shard):
    global data
    data={}
    with open('corrections.z','rb') as f, open('corrections.csv') as g:
        for j,r in enumerate(csv.DictReader(g)):
            c=f.read(int(r['size'])); i=r['id']
            if i not in ids:continue
            a=np.array(list(samples(i)))
            if c:a.view('i8')[:]+=np.frombuffer(zlib.decompress(c),'i1').reshape(a.shape)
            assert sha(a)==r['digest'],i
            data[i]=np.ascontiguousarray(a[(j+shard)%20::20])
    assert set(data)==set(ids)
def solve(t):
    i,j,h=t
    return p.fit(i,data[i][j],h+20*j)
def run(shard,kind):
    t=time.monotonic()
    if kind=='observe':
        ids=list(p.d)[shard::20]
        with mp.Pool(4) as pool:
            pd.DataFrame(list(pool.imap(p.observed,ids))).to_csv(f'panel-{shard}.csv',index=False)
        return
    obs=pd.concat([pd.read_csv(f'panel-{j}.csv') for j in range(20)])
    assert len(obs)==884 and obs.id.nunique()==884
    good=set(obs.loc[obs.status=='ok','id'])
    ids=[i for i in p.d if i in good and (p.d[i].group in ('Wiki','VGG'))==(kind=='illustrations')]
    load_series(ids,shard)
    tasks=[(i,k,(j+shard)%20) for k in range(18) for j,i in enumerate(p.d) if i in data]
    print(kind,len(ids),len(tasks),'loaded',flush=True)
    fields='id rep seed sample_sha256 status error alpha k cutoff bound valid_starts spread start cost ks common_ks'.split()
    with mp.Pool(4) as pool, gzip.open(f'{kind}-{shard}.csv.gz','wt') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for j,o in enumerate(pool.imap_unordered(solve,tasks),1):
            w.writerow(o)
            if j%200==0 or j==len(tasks):
                f.flush();print(j,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p.load()
    if sys.argv[1]=='generate':gen()
    elif sys.argv[1]=='verify':load_series(set(p.d),0)
    else:run(int(sys.argv[1]),sys.argv[2])
