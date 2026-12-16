"""Matched initialization experiment for Slope MP. Only initial values are touched."""
import argparse, csv, hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from run import tasks, DATASETS, HERE
from estimators import eligibility,FIXED
from ww import WW_sharp_mp as mp
from ww import WW_silverstein as sv
from scipy.optimize import least_squares
from types import FunctionType

def one(meta,x,a,which,change="base"):
    # Delegate objective, fit and membership to a private copy of the release function.
    state=[]
    def solve(fun,x0,**kwargs):
        if len(state)==which:
            init=np.array(x0,copy=True)
            init[2]=a
            if change.startswith("mass"): init[4]=.1 if change.endswith("low") else .7
            if change.startswith("scale"): init[0]+=np.log(.5 if change.endswith("low") else 2.)
            if change.startswith("onset"): init[3]+=np.log(.5 if change.endswith("low") else 2.)
            if change.startswith("aspect"): init[1]*=.5 if change.endswith("low") else 2.
            lo,hi=kwargs['bounds']
            init=np.clip(init,np.array(lo)+1.e-9,np.array(hi)-1.e-9)
            r=least_squares(fun,init,**kwargs)
            state.append(r)
            return r
        if state:
            return state[0]
        from types import SimpleNamespace
        state.append(SimpleNamespace(cost=np.inf))
        return state[-1]
    f=mp._fit
    trial=FunctionType(f.__code__,dict(f.__globals__,least_squares=solve),f.__name__,f.__defaults__,f.__closure__)
    row=trial(x[::-1],(meta['m'],meta['n']),mp._CONFIG)
    sol=state[which]
    assert len(state)==which+1 and sol is not None
    alpha=row["alpha"]
    k=row['posterior_k']
    edge=max(row['tail_onset'],row["bulk_mean"]*(1+np.sqrt(row["q"]))**2)
    status='nonconverged' if not sol.success else 'tiny_tail' if k<2 else 'ok'
    return dict(case=meta['case'],label=change,start=a,config=which,alpha=alpha,k=k,cost=float(sol.cost),
       ktest=int(sum(x>=edge)),status=status,bound=alpha<=1.02001 or alpha>=6.49999,
       converged=sol.success,nfev=sol.nfev,tail_onset=row['tail_onset'],q=row['q'],mass=row['tail_weight'])
def run(item):
    m,y,_,extra=item
    x=np.sort(y)
    if eligibility(x,m['m'],m['n'])!='eligible':return []
    out=[]
    for a in (2.3,*FIXED):
        both=[one(m,x,a,j) for j in (0,1)]
        if a==2.3:
            expected=mp.fit_sharp_mp(x,(m['m'],m['n']))
            best=min(both,key=lambda r:r["cost"])
            assert best['alpha']==expected['alpha'] and best['k']==expected['posterior_k'] and best['converged']==expected['converged']
        out+=both
    if extra:
        for s in ('mass','scale','onset','aspect'):
            for c in ('low','high'):
                out += [one(m,x,2.4,j,s+'_'+c) for j in (0,1)]
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--output',default='slope.csv')
    a=p.parse_args()
    done=set()
    if Path(a.output).is_file():
        recorded=pd.read_csv(a.output)
        assert recorded.groupby('case').size().isin([18,34]).all()
        done=set(recorded.case)
    work=(x for x in tasks(DATASETS,HERE,0,1,[],False) if x[0]['case'] not in done)
    with ProcessPoolExecutor(a.workers) as pool,open(a.output,'a',newline='') as f:
        w=None
        for i,r in enumerate(pool.map(run,work)):
            if r:
                if w is None:
                    w=csv.DictWriter(f,fieldnames=r[0].keys())
                    if not done: w.writeheader()
                w.writerows(r)
                f.flush()
            if not i%50: print(i,flush=True)
