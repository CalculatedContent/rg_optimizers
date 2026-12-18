"""Shared dimensionless Silverstein CDFs for the square (128 x 128) experiment."""
from pathlib import Path
import hashlib
import itertools
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from weightwatcher import WW_silverstein as ss

PIN = "a1672e7d831eb473f03b016faa554cee8cbd3a55"
assert hashlib.sha256(Path(ss.__file__).read_bytes()).hexdigest() == "c9e28f489407e7482111f3b3efcdc3bf30463ff43493e882ff095514fa867caa"
N = 128
ALPHAS = (1.10,1.15,1.25,1.4,1.5,1.65,1.8,1.9,2.,2.1,2.25,2.5,2.75,3.,3.5,4.,4.5,5.,5.5,6.,6.5)
COUNTS = (1,2,3,4,6,8,10,13,16,20,24,27,32,40,48,64,80,96,112,122,127)
RATIOS = (1.,1.05,1.2,1.5,2.,3.,4.,6.,10.,20.)
MODELS = list(itertools.product(ALPHAS,COUNTS,RATIOS))+[(0.,k,r) for k,r in itertools.product(COUNTS,RATIOS[1:])]+[(-1.,0,1.)]

def forward(params, points=2048):
    a,k,r=params
    f=k/N
    if a>1:
        tau=np.r_[1.,r*np.exp(ss._LOG_QUANTILES/(a-1))]
        w=np.r_[1-f,f*ss._MASSES]
    elif a==0:
        tau=np.array([1.,r])
        w=np.array([1-f,f])
    else:
        tau=w=np.ones(1)
    z,F,valid=ss._forward(tau,w,1.,np,refine_bulk=True,bulk_points=points)
    if not valid or not np.all(np.isfinite(F)):
        raise ValueError(params)
    return z,F

if __name__=='__main__':
    out=Path('bank')
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        for i,(z,F) in enumerate(pool.map(forward,MODELS,chunksize=4)):
            np.save(out/f'{i}.npy',np.stack([z,F]))
            if i%200==0: print(i,len(MODELS),flush=True)
