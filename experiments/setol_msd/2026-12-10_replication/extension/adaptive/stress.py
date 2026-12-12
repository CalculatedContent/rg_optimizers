"""Separate off-model experiment, Gaussian noise with finite row scale variation."""
from adaptive import *
if __name__=='__main__':
    args=[(f,m,n,round(k*m/128),a,25) for f in ['mild','unequal'] for m,n in [(128,128),(300,784)] for k in [10,30,60] for a in [1.6,2.,2.75]]
    grid()
    with ProcessPoolExecutor(4) as pool:
        d=pd.concat(pool.map(run,args),ignore_index=True)
    d.to_csv(HERE/'stress.csv.gz',index=False)
    q=summarize(d,['family','M','N'])
    q.to_csv(HERE/'stress_summary.csv',index=False)
    print(q.round(3).to_string(index=False))
