"""Exploratory fixed-alpha fits. Values above 6.5 bypass the public bound explicitly."""
from diagnose import *
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import minimize_scalar
def get(key):
    z=json.load(open(OUT/(key+key+'.json')))['starts'][2]['fit']
    return tuple(z[k] for k in ['population_fraction','population_scale','population_onset_ratio'])
guesses={'A':get('A'),'B':get('B')}
def trial(job):
    a,label=job
    seed=(a,)+guesses[label]
    def tighter(*args,**kw):
        kw.update(ftol=1e-8)
        return ls(*args,**kw)
    ss.least_squares=tighter
    try:
        f=method(x,128,0,None,seed,'cdf',fix_alpha=True)
        assert f['alpha']==a
        return dict(label=label,ks13=ss._tail_score(x[-14:],1.,f),**{k:v for k,v in f.items() if not isinstance(v,np.ndarray)})
    finally:ss.least_squares=ls
if __name__=='__main__':
    alphas=sorted(set([1.08,1.15,1.25,1.5,1.75,1.96215734109674,2,2.25,2.5,2.75,3,3.25,3.5,3.75,4,4.5,5,5.5,6,6.5,7,8,9,10,12,16,20,32,50,100]))
    with ProcessPoolExecutor(int(os.getenv('WORKERS','4'))) as pool:
        df=pd.DataFrame(pool.map(trial,[(a,l) for a in alphas for l in guesses]))
    print(df.pivot(index='alpha',columns='label',values=['cost','ks13']).round(6))
    df.to_csv(OUT/'profile.csv',index=False)
