"""From grid/ with PYTHONPATH=.:.. and bank/ ready, run python dyadic/run.py square 6."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct, csv,json,sys,hashlib,time
import numpy as np
from search import OFFSETS,sample,TRUTHS,REPS
from random_tail import draw
from bank import MODELS,ALPHAS,N
D=Path('dyadic')
RULES=['KS','AD','joint','dyadic','drop2','weighted']
def windows(n):
    return np.array([max(2,round(n*x)) for x in [.1,.2,.3,1/64,1/32,1/16,1/8,1/4,1/2]],dtype=np.int32)
def simulation():
    names,x,held=sample()
    data={'mid:'+name:(xi,hi) for name,xi,hi in zip(names[8:],x[8:],held[8:])}
    rng=np.random.default_rng(934203)
    data.update({f'rnd:{key}:{i}':(draw(rng,t),draw(rng,t)) for key,t in TRUTHS.items() if t[0]>1 for i in range(REPS)})
    return data

def inputs(part):
    part=part.removeprefix("screen_")
    name='atlas' if part in ('square','rect','large','test') else 'extra'
    a=json.loads((D/(name+'.json')).read_text())
    rows={r['label']:r for r in csv.DictReader((D/(name+'.csv')).open())}
    data={}
    for key,x in a.items():
        m,n=sorted([int(rows[key]['m']),int(rows[key]['n'])])
        if name=='atlas':
            if part=='square' and (n!=m or n>=1000):continue
            if part=='rect' and n==m:continue
            if part=='large' and n<1000:continue
        elif part!='extra' and abs(m/n-float(part))>1e-10:continue
        vals=np.sort(np.array(x,dtype=float))
        assert len(vals)==m and np.all(np.isfinite(vals)) and vals[0]>=0 and vals[-1]>0
        assert hashlib.sha256(vals.astype('<f8').tobytes()).hexdigest()==rows[key]['digest']
        data[key]=vals
    if part=='square': data.update({k:v[0] for k,v in simulation().items()})
    return data

def setup(data,where):
    global groups,kernel,folder,order
    folder=Path(where)
    kernel=ct.CDLL(str((D/'kernel.so').resolve())).evaluate
    kernel.restype=None
    kernel.argtypes=[ct.c_int]*4+[ct.c_void_p]*7
    order=[];groups=[]
    for n in sorted(set(map(len,data.values()))):
        labels=[key for key,x in data.items() if len(x)==n]
        order+=labels
        arr=np.array([data[key] for key in labels],dtype=float,order='C')
        groups.append((arr,np.median(arr,axis=1),windows(n)))

def score(i):
    z,F=np.load(folder/f'{i}.npy')
    assert z.flags.c_contiguous and F.flags.c_contiguous
    med=np.interp(.5,F,z)
    best=np.empty((len(order),len(RULES))); si=np.zeros(best.shape,dtype='uint8')
    j=0
    for x,m,h in groups:
        scales=m[:,None]/med*np.exp(OFFSETS)
        k=j+len(x)
        kernel(*x.shape,len(OFFSETS),len(z),x.ctypes.data,scales.ctypes.data,z.ctypes.data,F.ctypes.data,h.ctypes.data,best[j:k].ctypes.data,si[j:k].ctypes.data)
        j=k
    return best,si
def run(part,workers,folder,limit):
    data=inputs(part); assert data
    setup(data,folder)
    print(part,len(data),[x.shape for x,m,h in groups],folder,flush=True)
    start=time.time()
    with ProcessPoolExecutor(workers,initializer=setup,initargs=(data,folder)) as pool:
        res=[]
        for i,r in enumerate(pool.map(score,range(limit),chunksize=3)):
            res.append(r)
            if (i+1)%200==0:print(i+1,round(time.time()-start,1),flush=True)
    print('elapsed',time.time()-start,flush=True)
    if limit==len(MODELS):
        vals,ix=map(np.array,zip(*res))
        np.savez(D/(part+'.npz'),loss=vals,idx=ix,names=order,folder=folder)
if __name__=='__main__':
    part=sys.argv[1]
    run(part,int(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else ('bank_rect' if part=='rect' else 'bank'),int(sys.argv[4]) if len(sys.argv)>4 else len(MODELS))
