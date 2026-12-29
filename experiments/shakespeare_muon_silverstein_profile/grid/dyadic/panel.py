"""Secondary all-layer screen. Dense WW CDFs, reduced shape and scale lattice."""
import csv,sys, time, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import run
from bank import MODELS,ss,N
from run import D,OFFSETS
A=[1.1,1.4,1.65,1.9,2.,2.25,2.5,3.,4.,5.,6.5]
K=[1,3,8,16,32,48,80,112,127]
R=[1.,1.5,3.,6.,20.]
IDS=np.array([i for i,(a,k,r) in enumerate(MODELS) if (a in A+[0.] and k in K and r in R) or a<0])
OFF=np.array([s for s in OFFSETS if np.round(abs(s),4) in [0,.01,.02,.035,.05,.075,.10,.15,.20,.30,.50,.80,1.6]])
def ratios():
    return sorted({int(row['m'])/int(row['n']) for row in csv.DictReader((D/'extra.csv').open())},reverse=True)
def directory(c):
    return 'bank' if c==1 else 'bank_rect' if c==1/3 else 'panel_bank/'+str(c)
def generate(job):
    c,i=job
    dest=Path(directory(c))/f'{i}.npy'
    if dest.exists():return
    a,k,r=MODELS[i]
    f=k/N
    if a>1:
        tau=np.r_[1.,r*np.exp(ss._LOG_QUANTILES/(a-1))]
        w=np.r_[1-f,f*ss._MASSES]
    elif a==0:
        tau=np.array([1.,r]); w=np.array([1-f,f])
    else:tau=w=np.ones(1)
    z,F,valid=ss._forward(tau,w,c,np,refine_bulk=True,bulk_points=2048)
    if not valid or not np.all(np.isfinite(F)):
        raise ValueError((c,i))
    np.save(dest,np.stack([z,F]))
def build(workers):
    todo=[]
    for c in ratios():
        if c not in [1.,1/3]:
            Path(directory(c)).mkdir(parents=True,exist_ok=True)
            todo.extend((c,i) for i in IDS)
    start=time.time()
    with ProcessPoolExecutor(workers) as pool:
        for i,_ in enumerate(pool.map(generate,todo,chunksize=4)):
            if (i+1)%len(IDS)==0:print('done',todo[i][0],i+1,round(time.time()-start,1),flush=True)
def evaluate(workers):
    run.OFFSETS=OFF
    for c in ratios():
        folder=directory(c)
        print(c,folder,flush=True)
        if (D/(str(c)+'.npz')).exists():continue
        while not all((Path(folder)/f'{i}.npy').exists() for i in IDS):time.sleep(2)
        data=run.inputs(str(c))
        run.setup(data,folder)
        with ProcessPoolExecutor(workers,initializer=run.setup,initargs=(data,folder)) as pool:
            res=list(pool.map(run.score,IDS,chunksize=3))
        vals,ix=map(np.array,zip(*res))
        np.savez(D/(str(c)+'.npz'),loss=vals,idx=ix,names=run.order,folder=folder,model_ids=IDS,offsets=OFF)
        print('scored',c,vals.shape,flush=True)
if __name__=='__main__':
    print(ratios(),len(IDS),len(OFF))
    (build if sys.argv[1]=='build' else evaluate)(int(sys.argv[2]))
