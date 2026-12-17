"""Refit scalar pow inputs after verifying their original 360-draw digest."""
from concurrent.futures import ProcessPoolExecutor
import csv, gzip, sys, math, hashlib
import numpy as np
import replay

def scalar(r,x):
    rng=np.random.RandomState(r.seed)
    bulk=x[x<r.cutoff]
    exponent=1/(1-r.alpha)
    for j in range(360):
        nb=int(np.sum(rng.rand(len(x))<len(bulk)/len(x)))
        u=np.maximum(rng.rand(len(x)-nb),1.e-300)
        v=rng.choice(bulk,size=nb)
        yield np.sort(np.concatenate((v,r.cutoff*np.fromiter((math.pow(t,exponent) for t in u),float,len(u)))))

def batch(pair):
    i,ix=pair
    r=replay.d[i]
    series=list(scalar(r,replay.z[i]))
    h=hashlib.sha256(''.join(replay.digest(x) for x in series).encode()).hexdigest()
    if h!=targets[i]:raise ValueError(i+' does not match the archive')
    return [replay.fit(i,series[j],j) for j in ix]
with open("scalar.csv") as f:
    targets={r["id"]:r["reference_digests"] for r in csv.DictReader(f)}
if __name__=='__main__':
    idx=int(sys.argv[1])
    assert 0<=idx<20 and len(targets)==117
    tasks=[(i,range((idx+j)%20*18,((idx+j)%20+1)*18)) for j,i in enumerate(targets)]
    fields="id rep seed sample_sha256 status error alpha k cutoff bound valid_starts spread start cost ks common_ks".split()
    with ProcessPoolExecutor(max_workers=4,initializer=replay.load) as pool, gzip.open(f'exact-{idx}.csv.gz','wt',newline='') as out:
        w=csv.DictWriter(out,fieldnames=fields)
        w.writeheader()
        for n,rows in enumerate(pool.map(batch,tasks)):
            w.writerows(rows)
            if n%15==0:print(n,rows[0]['id'],flush=True)

