"""Descriptive alpha, rank and predictive sensitivity by optimizer and checkpoint stage."""
from pathlib import Path
import pandas as pd
from weights import HERE
d=pd.read_csv(HERE/'refined_plan.csv.gz')
for method,path in [('MLE_native','tail/out/MLE_native.csv.gz'),('Slope_native','tail/out/Slope_native.csv.gz'),('grid_AD','out/matrices_AD.csv')]:
    lookup=pd.read_csv(HERE.parent/path).set_index('label')
    subset=d.method.eq(method)
    assert (lookup.loc[d.loc[subset,'label'],'k' if method=='grid_AD' else 'rank'].to_numpy()==d.loc[subset,'rank'].to_numpy()).all()
    d.loc[subset,'alpha']=d.loc[subset,'label'].map(lookup.alpha)
assert (d.status.eq('ok')==d.alpha.notna()).all()
d['family']=d.group.str.split('-').str[0]
d['near2']=d.alpha.between(1.9,2.1)
d['below2']=d.alpha.lt(2.)
d['high']=d.alpha.ge(6.49)
if (HERE/'refined_replay.csv.gz').exists():
    b=pd.read_csv(HERE/'refined_replay.csv.gz')
    d=d.merge(b,on=['label','rank'],how='left',validate='many_to_one')
    d['both5']=(d.validation_panel_ppl_pct.abs()<=5)&(d.test_panel_ppl_pct.abs()<=5)
    d['test_abs_nll']=d.test_panel_nll_delta.abs()
rows=[]
for (family,stage,method),g in d.groupby(['family','stage','method']):
    assert len(g)==40
    for role,q in [('KQ',g),*g.groupby('role')]:
        r=dict(family=family,stage=stage,method=method,role=role,n=len(q),returned=q.alpha.count(),
               median_alpha=q.alpha.median(),near2=q.near2.sum(),below2=q.below2.sum(),
               ge6_49=q.high.sum(),mean_rank=q['rank'].mean(),median_rank=q['rank'].median())
        if 'both5' in q:r.update(both5=q.both5.sum(),mean_abs_test_delta_nll=q.test_abs_nll.mean())
        rows.append(r)
df=pd.DataFrame(rows)
df.to_csv(HERE/'stages.csv',index=False,float_format='%.10g')
print(df[(df.role=='KQ')&df.method.isin(['MLE_native','Slope_native','grid_AD','refine_default'])].round(3).to_string(index=False))
