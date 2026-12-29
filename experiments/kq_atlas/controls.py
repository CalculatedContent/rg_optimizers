"""Matched aspect ratios. Keep the entire population covariance fixed within each pair."""
from fit import analyze
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

def one(seed):
    noise=np.random.default_rng(seed).standard_normal((128,384))
    rows=[]
    for target in [0,2,3]:
        tau=np.ones(128)
        if target:
            # Mixture of 75% unit eigenvalues and 25% midpoint Pareto quantiles.
            u=(np.arange(32)+.5)/32
            tau[-32:]=2*(1-u)**(-1/(target-1))
        for n in (128,384):
            w=np.sqrt(tau[:,None]/n)*noise[:,:n]
            x=np.sort(np.linalg.svd(w,compute_uv=False)**2)
            results,_=analyze(dict(m=128,n=n,target=target,seed=seed,x=x))
            rows.extend(results)
    return rows

if __name__=='__main__':
    j=int(sys.argv[1])
    with ProcessPoolExecutor(3) as pool:
        df=pd.DataFrame([r for b in pool.map(one,range(93000+j,93024,6)) for r in b])
    assert len(df)==72
    df.to_csv(f'control-{j}.csv',index=False)
    print(df.groupby(['target','n','method']).alpha.agg(['count','median']))
