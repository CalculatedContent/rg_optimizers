"""Independent matched-dimension experiment. The population density exponent is exactly two.
The eigenvalues are invariant to a final orthogonal rotation of the population axes.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from mnist.scan import ww
from mnist.weightwatcher_msd import multiscale,fit_spectra
def run(case):
    m,n,f,shard=case
    rng=np.random.default_rng([817213,m,n,round(100*f),shard])
    nd=round(m*f)
    xx=[]
    for rep in range(25):
        G=rng.normal(size=(m,n))/np.sqrt(n)
        G[:nd]*=rng.uniform(size=(nd,1))**(-.5)
        xx.append(np.linalg.svd(G,compute_uv=False)**2)
    X=np.stack(xx)
    comp=ww(X)
    fit=fit_spectra(X,m/n)
    method='clip' if m==128 else 'ww'
    rows=[]
    for r,x in enumerate(X):
        alpha=multiscale(x,m/n,.05/fit[r,2])[-1,-1]
        k=int(comp['k_'+method][r])
        log=np.log(x/x.mean())
        erg=int((log.cumsum()<0).argmax()+1)
        rows.append(dict(M=m,N=n,fraction=f,rep=shard*25+r,truth=2.,curve=fit[r,0],a4=alpha,near=abs(alpha-2)<=.10,
                 ww=comp[method][r],rule=method,k_ww=k,k_erg=erg,gap=erg-k,abs_gap=abs(erg-k),hit=int(erg==k),
                 retained_log=log[:k].mean(),threshold=x[k-1]/x.mean(),raw_alpha=1+1/np.log(x[:k]/x[k-1]).mean()))
    return pd.DataFrame(rows)
if __name__=='__main__':
    design=[(m,n,f,i) for m,n in [(128,128),(300,784)] for f in (.1,.35,.70,1.) for i in range(4)]
    with ProcessPoolExecutor(4) as p:d=pd.concat(p.map(run,design),ignore_index=True)
    assert len(d)==800 and np.isfinite(d.a4).all()
    assert abs(d.retained_log-np.log(d.threshold)-1/(d.raw_alpha-1)).max()<1.e-10
    for j in ['ww','a4','curve']:d['ae_'+j]=(d[j]-2).abs()
    d.to_csv('alpha_two_trials.csv',index=False)
    tab=d.groupby(['M','N','fraction']).agg(n=('rep','size'),ww_mae=('ae_ww','mean'),a4_mae=('ae_a4','mean'),curve_mae=('ae_curve','mean'),a4_median=('a4','median'),near=('near','sum'),median_gap=('abs_gap','median'),equal=('hit','sum'))
    tab.to_csv('alpha_two_summary.csv')
    print(tab.round(4).to_string());print(d.groupby(['M','N'])[['ae_ww','ae_a4','ae_curve','hit']].mean());print(d.groupby(['M','near']).abs_gap.agg(['size','median','mean']));print(d.groupby(['M','near']).hit.sum())
