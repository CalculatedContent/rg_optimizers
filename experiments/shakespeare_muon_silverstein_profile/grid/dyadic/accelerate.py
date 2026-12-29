"""Optional CPU implementation of WW's loop interface, with strict float64 parity checks."""
import numpy as np
from pathlib import Path
import ctypes as ct,inspect,sys,time,os
from concurrent.futures import ProcessPoolExecutor
from bank import ss,N,MODELS
from panel import ratios,directory,IDS

class CPU:
    def __init__(self):
        self.lax=self
        self.step=ct.CDLL(str(Path(__file__).with_name('wwsteps.so').resolve())).steps
        self.step.restype=None
        self.step.argtypes=[ct.c_int]*3+[ct.c_double]+[ct.c_void_p]*5
    def fori_loop(self,start,end,func,bounds):
        pars=inspect.getclosurevars(func).nonlocals
        assert start==0 and end==52
        args=[np.ascontiguousarray(pars[key],float) for key in ['tau','w','dn']]+[v.copy() for v in bounds]
        self.step(len(args[-1]),len(args[0]),end,pars['c'],*[a.ctypes.data for a in args])
        return args[-2:]
    def associative_scan(self,f,a):return f.accumulate(a)
cpu=CPU()
def solve(c,i,mode):
    a,k,r=MODELS[i]
    f=k/N
    if a>1:
        tau=np.r_[1.,r*np.exp(ss._LOG_QUANTILES/(a-1))]
        w=np.r_[1-f,f*ss._MASSES]
    elif a==0:
        tau=np.array([1.,r]);w=np.array([1-f,f])
    else:tau=w=np.ones(1)
    z,F,valid=ss._forward(tau,w,c,np,mode,refine_bulk=True,bulk_points=2048)
    if not valid:raise ValueError((c,i))
    return np.stack([z,F])
def compute(job):
    c,i,check=job
    dest=Path(directory(c))/f'{i}.npy'
    if dest.exists() and not check:return
    new=solve(c,i,cpu)
    if check:
        ref=solve(c,i,None)
        assert np.array_equal(new,ref),(c,i,np.max(abs(ref-new)))
    if not dest.exists():
        tmp=dest.with_suffix('.tmp.npy')
        np.save(tmp,new); os.replace(tmp,dest)
if __name__=='__main__':
    jobs=[]
    for c in ratios()[::-1]:
        if c in [1.,1/3]:continue
        Path(directory(c)).mkdir(parents=True,exist_ok=True)
        jobs.extend((c,i,i in [IDS[0],IDS[len(IDS)//2],IDS[-2],IDS[-1]]) for i in IDS)
    start=time.time()
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        for i,_ in enumerate(pool.map(compute,jobs,chunksize=4)):
            if (i+1)%len(IDS)==0:print(i+1,jobs[i][0],time.time()-start,flush=True)
