"""Follow every original initializer refusal with the same WW Silverstein fit at 130 Slope MP evaluations."""
import argparse,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import pandas as pd
from weightwatcher import WW_sharp_mp as mp
import start

def follow(label):
    actual=mp.least_squares
    calls=[]
    def doubled(*args,**kw):
        assert kw['max_nfev']==65
        kw['max_nfev']=130
        result=actual(*args,**kw)
        calls.append(result)
        return result
    with patch.object(mp,'least_squares',doubled):
        fit=start.work((label,'default'))
    assert len(calls)==2
    assert fit['status']!='slope_failed'
    return fit

def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--fast',action='store_true')
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    raw=pd.read_csv(a.folder/'slope_budgets.csv')
    retry=raw[raw.budget==130].set_index('label')
    assert retry.converged.all() and len(retry)==26
    start.setup(a.fast)
    fits=[]
    with ProcessPoolExecutor(a.workers) as pool:
        for fit in pool.map(follow,retry.index):
            assert np.isclose(fit['raw_alpha'],retry.loc[fit['label'],'alpha'],rtol=1e-8)
            fits.append(fit)
            f=pd.DataFrame(fits)
            f.to_csv(a.folder/'retry_slope.csv',index=False,float_format='%.12g')
            print(len(fits),fit['label'],fit['status'],fit.get('alpha'),flush=True)
    print(f.groupby([f.label.str.contains('jepa',case=False),'status']).size())
if __name__=='__main__':
    main()
