"""Run from grid with PYTHONPATH=.:..:dyadic and the pinned solver."""
import sys,subprocess,time,ctypes as ct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import panel,run
from bank import MODELS
HERE=Path(__file__).resolve().parent
OUT=HERE/'out'
OUT.mkdir(exist_ok=True)
RULES=['AD','top30','top40','top50','mean345','all_k','above_k','AD_matched']
def sizes(n,k):
    return np.array([round(n*p) for p in (.3,.4,.5)]+[round(k)],dtype=np.int32)
def prepare(data,folder):
    global kernel,groups,order,where
    where=Path(folder)
    kernel=ct.CDLL(str(HERE/'windows.so')).evaluate
    kernel.argtypes=[ct.c_int]*4+[ct.c_void_p]*7
    kernel.restype=None
    order=[];groups=[]
    for n in sorted(set(map(len,data.values()))):
        labs=[k for k,v in data.items() if len(v)==n]
        order.extend(labs)
        x=np.array([data[k] for k in labs],dtype=float,order='C')
        groups.append((x,np.median(x,axis=1)))
def score(i):
    z,F=np.load(where/f'{i}.npy')
    assert z.flags.c_contiguous and F.flags.c_contiguous
    m=np.interp(.5,F,z)
    best=np.empty((len(order),len(RULES)));step=np.zeros(best.shape,dtype='uint8')
    j=0
    for x,median in groups:
        s=median[:,None]/m*np.exp(panel.OFF)
        k=j+len(x)
        hs=sizes(x.shape[1],MODELS[i][1]*x.shape[1]/128)
        kernel(*x.shape,len(panel.OFF),len(z),x.ctypes.data,s.ctypes.data,z.ctypes.data,F.ctypes.data,
               hs.ctypes.data,best[j:k].ctypes.data,step[j:k].ctypes.data)
        j=k
    return best,step
def matrices(c):
    data=run.inputs(str(c))
    for part in (['square','large'] if c==1 else ['rect'] if c==1/3 else []):
        data.update(run.inputs(part))
    return data
def search(workers):
    subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffast-math','-ffp-contract=off','-fopenmp-simd',
                    '-fPIC','-shared',str(HERE/'windows.cpp'),'-o',str(HERE/'windows.so')],check=True)
    start=time.time()
    for c in panel.ratios():
        data=matrices(c)
        folder=panel.directory(c)
        Path(folder).mkdir(parents=True,exist_ok=True)
        todo=[(c,i) for i in panel.IDS if not (Path(folder)/f'{i}.npy').exists()]
        if todo:
            with ProcessPoolExecutor(workers) as pool:
                list(pool.map(panel.generate,todo,chunksize=3))
        prepare(data,folder)
        with ProcessPoolExecutor(workers,initializer=prepare,initargs=(data,folder)) as pool:
            results=list(pool.map(score,panel.IDS,chunksize=3))
        loss,step=map(np.stack,zip(*results))
        np.savez(HERE/f'{c}.npz',loss=loss,step=step,labels=order)
        print(c,len(order),round(time.time()-start,1),flush=True)
if __name__=='__main__':search(int(sys.argv[1]))
