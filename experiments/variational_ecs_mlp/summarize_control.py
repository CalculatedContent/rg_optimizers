from pathlib import Path
import numpy as np,pandas as pd
from itertools import product
parts=[Path(f'raw/init-{d}-{s}-{l}') for d,s,l in product(['MNIST','Fashion'],[33001,33002],['FC1','FC2'])]
dest=Path('combined')
def load(name):
    a=pd.concat([pd.read_csv(p/(name+'.csv')) for p in parts],ignore_index=True)
    a.to_csv(dest/('control_'+name+'.csv'),index=False)
    return a
keys=['dataset','seed','layer','rank','method']
n=load('natural')
v=load('replicates')
o=load('occupations')
r=load('ranks')
assert len(r)==8*14*2 and len(v)==len(r)*3 and len(n)==len(o)==len(r)*256
assert not r.duplicated(keys).any()
for a,var in [(o,'p_mean'),(n,'occupation')]:
    test=a.groupby(keys)[var].sum().reset_index()
    assert np.max(abs(test[var]-test['rank']))<1e-4
    assert a[var].min()>-1e-5 and a[var].max()<1.00001
assert (o[o.method=='block'].offblock_sq==0).all()
assert np.isfinite(n.rayleigh).all() and (n.rayleigh>0).all()
orig=pd.read_csv(dest/'occupations.csv')
def summarize(tab):
    x=tab[(tab.method=='rotate')&(tab['rank'].isin(r['rank']))].copy()
    x['frac_past_rank']=x.p_mean*(x['mode']>x['rank'])/x['rank']
    x['frac_past_mp']=x.p_mean*(x['mode']>x.slope_mp_k)/x['rank']
    x['first_two']=(x.p_mean/2)*(x['mode']-x.slope_mp_k).between(1,2)
    return x.groupby(keys)[['frac_past_rank','frac_past_mp','first_two']].sum().reset_index()
left=summarize(orig).merge(pd.read_csv(dest/'ranks.csv'),on=keys)
right=summarize(o).merge(r,on=keys)
cmp=left.merge(right,on=keys,suffixes=('_two_starts','_svd_start'))
assert len(cmp)==112
cmp.to_csv(dest/'initialization_check.csv',index=False)
result=cmp[cmp['rank']==16].groupby(['dataset','layer']).mean(numeric_only=True)
print(result.T.round(5).to_string())
print('Control rows checked',len(o))
