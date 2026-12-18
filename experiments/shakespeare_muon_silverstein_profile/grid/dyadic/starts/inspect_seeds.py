"""Diagnose WW's refused Slope MP initializers. The longer budgets are sensitivity tests."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import pandas as pd
from weightwatcher import WW_sharp_mp as mp
from bank import ss
import run

def run_one(job):
    label,x,n,expected=job
    y,diag=ss._rank_profile(x)
    assert len(x)-len(y)==expected
    cases=[]
    actual=mp.least_squares
    for budget in [65,130,260]:
        calls=[]
        def wrapped(*args,**kw):
            assert kw['max_nfev']==65
            kw['max_nfev']=budget
            ans=actual(*args,**kw)
            calls.append(ans)
            return ans
        with patch.object(mp,'least_squares',wrapped):
            fit=mp.fit_sharp_mp(y,(len(y),n),backend='cpu')
        assert len(calls)==2
        winner=min(range(2),key=lambda i:calls[i].cost)
        assert bool(fit['converged'])==bool(calls[winner].success)
        rec=dict(label=label,m=len(x),n=n,excluded=expected,budget=budget,
                 selected=winner,converged=fit['converged'],alpha=fit['alpha'],
                 edge=fit['bulk_mean']*(1+np.sqrt(fit['q']))**2,
                 onset=fit['tail_onset'],keep=fit['posterior_k'],weight=fit['tail_weight'],
                 scale=fit['bulk_mean'],any_converged=any(c.success for c in calls))
        for i,r in enumerate(calls):
            for col in ['cost','nfev','status','optimality','success']:
                rec[f'start{i}_{col}']=getattr(r,col)
        if budget==65:
            assert not fit['converged'] and calls[winner].status==0
        cases.append(rec)
    return cases

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    a=p.parse_args()
    f=pd.read_csv(a.folder/'starts_default.csv.gz')
    f=f[(f.status=='slope_failed')&~f.label.str.startswith(('mid:', 'rnd:'))]
    assert len(f)==26
    d={**run.inputs('test'),**run.inputs('extra')}
    w=pd.concat([pd.read_csv('dyadic/'+source+'.csv') for source in ['atlas','extra']]).set_index('label')
    jobs=[(r.label,d[r.label],int(w.loc[r.label,'n']),int(r.excluded)) for r in f.itertuples()]
    rows=[]
    with ProcessPoolExecutor(3) as pool:
        for result in pool.map(run_one,jobs):
            rows.extend(result)
            q=pd.DataFrame(rows)
            q.to_csv(a.folder/'slope_budgets.csv',index=False,float_format='%.12g')
    print(q.groupby('budget')[['converged','any_converged']].sum().to_string())
    print(q[q.label.str.contains('jepa',case=False)].groupby('budget')[['converged','any_converged']].sum().to_string())
