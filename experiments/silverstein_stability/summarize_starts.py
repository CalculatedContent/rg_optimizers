"""Paired initial-exponent diagnostic. Run here after slope_stability.py."""
import numpy as np
import pandas as pd
from pathlib import Path
P=Path(__file__).resolve().parent
read=lambda s:pd.read_csv(P/s,keep_default_na=False,na_values=[''],float_precision='round_trip')
import sys
v=read(sys.argv[1] if len(sys.argv)>1 else 'github/paired.csv')
raw=read('slope.csv')
meta=v.loc[v.variant=='cdf',['case','panel','extra']].set_index('case')
assert len(meta)==872 and len(raw)==18*len(meta)+16*meta.extra.sum()
assert not raw.duplicated(['case','label','start','config']).any()
assert set(meta.index)==set(raw.case)
real=~meta.panel.isin(['matched','sampled','null'])
selected=raw.sort_values(['case','label','start','cost','config']).drop_duplicates(['case','label','start'])
rows=[]
def collect(d,variant):
    x=d[(d.label=='base')&(d.start!=2.3)]
    assert x.groupby('case').size().eq(8).all()
    q=x[x.status=='ok'].groupby('case')
    r=meta.copy()
    r['n_fixed']=q.size().reindex(meta.index,fill_value=0)
    for col in ('alpha','k'):
        r[col+'_range']=(q[col].max()-q[col].min()).where(r.n_fixed==8)
    r['any_bound']=x.groupby('case').bound.any()
    r['variant']=variant
    rows.append(r.reset_index())
for d,variant in [(selected,'slope'),(raw[raw.config==0],'slope_A'),(raw[raw.config==1],'slope_B')]:
    collect(d,variant)
z=pd.concat([v[rows[0].columns],*rows],ignore_index=True)
assert z.alpha_range.notna().eq(z.n_fixed==8).all()
z['adverse']=z.alpha_range.isna()|(z.alpha_range>.5)
z.to_csv(P/'start_ranges.csv',index=False)
ar=z.pivot(index='case',columns='variant',values='alpha_range')
paired=ar[['joint','cdf','slope']].dropna()
out=[]
for panel,mask in [('real',real),('all synthetic',~real),('MLPs',meta.panel.isin(['setol','mnist','mlp'])),*[(k,meta.panel==k) for k in meta.panel.unique()]]:
    ids=meta.index[mask]
    for key,g in z[z.case.isin(ids)].groupby('variant'):
        t=g.alpha_range.dropna()
        out.append(dict(panel=panel,variant=key,n=len(g),complete=len(t),median=t.median(),p95=t.quantile(.95),large=(t>.5).sum(),incomplete=len(g)-len(t),adverse=g.adverse.sum(),bound=g.any_bound.sum(),median_k_span=g.k_range.median(),p95_k_span=g.k_range.quantile(.95)))
    m=paired.loc[paired.index.intersection(ids)]
    print(panel,len(m),m.median().round(7).to_dict())
summary=pd.DataFrame(out)
summary.to_csv(P/'start_summary.csv',index=False)
print(summary[summary.panel=='real'].round(6).to_string(index=False))
common=ar[real][['joint','joint_refined','cdf_coarse','cdf','weighted']].dropna()
print('All five, paired:',len(common),common.median())
for e in [.1,.25,.5,1.]:
    print('Threshold',e,'incomplete or exceeds threshold:',((ar[real]>e)|ar[real].isna()).sum().to_dict())
print('Nuisance changes, Slope MP')
alt=selected[(selected.start==2.4)&selected.case.isin(meta.index[real & meta.extra])]
t=alt[alt.status=='ok'].pivot(index='case',columns='label',values='alpha').dropna()
print('9 runs including baseline',alt.case.nunique(),len(t),(t.max(axis=1)-t.min(axis=1)).quantile([.5,.95]))
print('Default 2.3, two native starts, preselection gap')
t=raw[(raw.start==2.3)&raw.case.isin(meta.index[real])&(raw.status=='ok')].pivot(index='case',columns='config',values='alpha').dropna()
print(len(t),(t[0]-t[1]).abs().quantile([.5,.95]))
print('I-JEPA-1k incomplete reasons')
print(selected[(selected.start!=2.3)&(selected.label=='base')&selected.case.isin(meta.index[meta.panel=='ijepa'])].groupby('status').case.nunique())
print('Rows in sensitivity subset:',meta.groupby('panel').extra.sum())

