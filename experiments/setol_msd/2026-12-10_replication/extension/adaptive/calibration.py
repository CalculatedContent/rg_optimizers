from pathlib import Path
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
def mp_cdf(x,c):
    q=np.sqrt(c)
    th=np.arccos(np.clip((1+c-x)/(2*q),-1.,1.))
    y=np.sin(th)/q+th*(1+c)/(2*c)
    y-=(1-c)/c*np.arctan2((1+q)*np.sin(.5*th),(1-q)*np.cos(.5*th))
    return np.clip(y/np.pi,0,1)
def white(M,N):
    rng=np.random.default_rng([317451,M,N])
    idx=np.arange(1,M+1)
    out=[]
    for j in range(399):
        G=rng.normal(size=(M,N))/np.sqrt(N)
        x=np.linalg.eigvalsh(G@G.T)
        prob=mp_cdf(x/x.mean(),M/N)
        res=np.maximum(prob-(idx-1)/M,idx/M-prob)
        out.append(res.max())
    return dict(M=M,N=N,calibration_count=len(out),null_95=np.sort(out)[379],null_median=np.median(out))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as p:
        r=[p.submit(white,m,n) for m,n in [(128,128),(300,784),(128,512),(100,300)]]
        d=pd.DataFrame([e.result() for e in r])
    print(d)
    d.to_csv(HERE/'calibration.csv',index=False)
