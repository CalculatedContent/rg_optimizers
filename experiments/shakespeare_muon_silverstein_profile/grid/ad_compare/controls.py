"""Finite MP bulk plus independent Pareto eigenvalues. Test cutoff and alpha directly."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from mp_ad import run,write
from mle import select
import pandas as pd

def trial(task):
    label,alpha,k,t,seed=task
    rng=np.random.default_rng(seed)
    m=128-k
    b=rng.normal(size=(m,m))/np.sqrt(m)
    y=np.sort(np.r_[np.linalg.eigvalsh(b@b.T),t*(1+rng.pareto(alpha-1,k))])
    name=f'{label}_{seed}'
    winners,_=run((name,y),extra=False)
    rows=[]
    def add(method,a,onset,conv,bound):
        rows.append(dict(design=label,seed=seed,method=method,true_alpha=alpha,true_k=k,true_t=t,
                         alpha=a,onset=onset,alpha_error=abs(a-alpha),onset_pct=100*abs(onset/t-1),
                         hit=int(abs(onset/t-1)<=.25),converged=int(conv),bound=int(bound)))
    for row in winners:
        if row['method'] in ('AD_slope','AD_only','slope'):
            add(row['method'],row['alpha'],row['onset'],row['converged'],row['bound'])
    for row in select(name,y):
        if row['domain']=='all' and row['h_min']==10:
            add('mle_'+row['criterion'],row['alpha'],row['cutoff'],True,False)
    return rows

if __name__=='__main__':
    configs=[('separated',2.5,32,6.),('overlap',2.,16,1.2),('sparse',2.,6,1.2)]
    tasks=[(*cfg,930400+32*i+j) for i,cfg in enumerate(configs) for j in range(32)]
    with ProcessPoolExecutor(6) as pool:
        rows=sum(pool.map(trial,tasks),[])
    write('controls.csv',rows)
    df=pd.DataFrame(rows)
    grouped=pd.concat([df,df.assign(design='all')]).groupby(['design','method'])
    sm=grouped.agg(n=('hit','size'),mean_error=('onset_pct','mean'),median_error=('onset_pct','median'),
                   within_25=('hit','sum'),mean_alpha_error=('alpha_error','mean'),
                   median_alpha_error=('alpha_error','median'),converged=('converged','sum'),bounds=('bound','sum'))
    sm.to_csv('control_summary.csv')
    print(sm.round(3))
