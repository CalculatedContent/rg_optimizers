"""Independent replay of the historical WWFit likelihood and KS cutoff on the recorded spectra."""
import numpy as np
import pandas as pd
from pathlib import Path

def mle(v):
    x=np.sort(v[v>1e-5])
    assert len(x)>=20
    scores=[]
    for i in range(len(x)-1):
        tail=x[i:]
        k=len(tail)
        logratio=np.log(tail/tail[0])
        if logratio.sum()<=0: continue
        a=1+k/logratio.sum()
        dist=np.max(abs(-np.expm1((1-a)*logratio)-np.arange(k)/k))
        scores.append((dist,a,k))
    return min(scores)

df=pd.read_csv('results/measured.csv')
rows=[]
for r in df.itertuples():
    v=np.load(Path('results')/f'ev_{r.id:03d}.npy',allow_pickle=False)
    d,a,k=mle(v)
    rows.append([r.id,len(v),sum(v>1e-5),a,d,k,a-r.mle_alpha,d-r.mle_D,k-r.mle_k])
check=pd.DataFrame(rows,columns=['id','m','used','alpha','D','k','diff_alpha','diff_D','diff_k'])
print('Independent replay, minimum modes',check.used.min(),'max absolute errors',check[['diff_alpha','diff_D','diff_k']].abs().max().to_dict())
np.testing.assert_allclose(check.diff_alpha,0,atol=1e-8)
np.testing.assert_allclose(check.diff_D,0,atol=1e-8)
assert check.diff_k.eq(0).all()
