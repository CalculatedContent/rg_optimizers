"""Make the additional WW 0.9.3 CDF bank for 128 by 384 keys."""
from bank import MODELS,N,ss
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from pathlib import Path
import sys

def make(i):
    a,k,r=MODELS[i]
    f=k/N
    if a>1:
        tau=np.r_[1.,r*np.exp(ss._LOG_QUANTILES/(a-1))]
        w=np.r_[1-f,f*ss._MASSES]
    elif a==0:
        tau=np.array([1.,r])
        w=np.array([1-f,f])
    else:
        tau=w=np.ones(1)
    z,F,valid=ss._forward(tau,w,1/3,np,refine_bulk=True,bulk_points=2048)
    if not valid or not np.all(np.isfinite(F)): raise ValueError(i)
    np.save(f'bank_rect/{i}.npy',np.stack([z,F]))

if __name__=='__main__':
    Path('bank_rect').mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        for i,_ in enumerate(pool.map(make,range(len(MODELS)),chunksize=4)):
            if i%200==0: print(i,flush=True)
