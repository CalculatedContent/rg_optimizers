"""Check the frozen Open-Sci C4 set independently of the collector."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

root = Path('source')
read = lambda path: json.loads(Path(path).read_text())
pin = {v['tag']:v for v in read('pins.json')}
prior = read('benchmark.json')
manifest = {s[1].strip().removeprefix('./'):s[0] for s in
            (line.split(maxsplit=1) for line in (root/'SHA256SUMS').read_text().splitlines())}
def verify(path):
    assert hashlib.sha256((root/path).read_bytes()).hexdigest() == manifest[path], path
files = ['checked.csv','means.csv','scores.json','summary.csv','spectra.csv.gz','opensci_c4_130m.csv','opensci_c4_130m.json']
for p in files: verify(p)
verify('metrics.parquet')
df = pd.read_csv(root/'spectra.csv.gz',float_precision='round_trip')
scores = read(root/'scores.json')
check = pd.read_csv(root/'checked.csv',float_precision='round_trip').set_index('tag')
means = pd.read_csv(root/'means.csv',float_precision='round_trip')
summary = pd.read_csv(root/'summary.csv')
assert len(pin)==len(check)==len(summary)==len(scores)==37
assert set(check.index)==set(pin)==set(df.tag)=={x['tag'] for x in scores}
assert len(df)==37*155*2
assert check.tensor_sha256.nunique()==37 and check.revision.nunique()==37
assert summary.preflight.eq('passed').all() and summary.native_matrices.eq(155).all()
assert not df.duplicated(['tag','ww_estimator','ww_block','ww_role']).any()
assert len(means)==370 and not means.duplicated(['tag','estimator','scope']).any()
est=['MLE','Slope-MP']
assert set(df.ww_estimator)==set(est)
ref=prior['scores']
needed={(i,role) for i in range(22) for role in ('K','Q','V','O','up','gate','down')}|{(-1,'token_embedding')}
for a in scores:
    t,s=a['tag'],a['test']
    assert a['weights']==pin[t]['expected_lfs'] and a['tokenizer']=='c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624'
    assert pin[t]['sha']==check.loc[t,'revision']
    assert len(s['nll'])==64 and s['targets']==16384 and all(np.isfinite(x) and x>=0 for x in s['nll'])
    for key in ('window_starts','target_sha','labels_sha'):
        assert s[key]==ref[key]
    assert (np.diff(s['window_starts'])>256).all()
    loss=math.fsum(s['nll'])/16384
    for a,b in [(loss,s['loss']),(loss,check.loc[t,'test_loss']),(math.exp(loss),s['ppl']),(s['ppl'],check.loc[t,'test_ppl'])]:
        assert math.isclose(a,b,rel_tol=1e-12)
    if t=='iter_0072000':
        print('Replayed 72k PPL relative difference',abs(s['ppl']/ref['ppl']-1))
    sub=df[df.tag==t]
    assert np.allclose(sub.test_ppl,s['ppl'],rtol=1e-12)
    if t=='main':
        assert sub.step.isna().all()
    else:
        assert sub.step.eq(int(t[5:])).all()
    for e in est:
        g=sub[sub.ww_estimator==e]
        assert set(zip(g.ww_block,g.ww_role))==needed
assert df.groupby(['tag','ww_block','ww_role']).num_traps.nunique().eq(1).all()
assert df.groupby(['tag','ww_block','ww_role']).gram_effective_rank.nunique().eq(1).all()
raw=pd.read_parquet(root/'metrics.parquet')
assert set(raw.ww_scope)=={'native'} and set(raw.ww_svd_backend)=={'cpu'}
assert set(raw.ww_svd_method)=={'fast'}
assert np.array_equal(raw.gram_effective_rank,raw.energy_effective_rank)
assert raw.run_sha.tolist()==df.tag.map(check.revision).tolist()
assert raw.run_step.equals(df.step)
assert raw.ww_error.replace('',np.nan).fillna('').equals(df.ww_error.fillna(''))
for k in ['ww_role','ww_block','ww_estimator','status','num_traps','alpha','gram_effective_rank','D','xmin','xmax','ERG_gap']:
    pd.testing.assert_series_equal(raw[k],df[k],check_dtype=False,check_exact=True)
for k in raw.columns:
    if k not in df:
        df[k]=raw[k]
df['fit_ok']=df.status.eq('success') & np.isfinite(df.alpha) & (df.alpha>1)
df['weight_ok']=df.fit_ok & np.isfinite(df.gram_effective_rank) & (df.gram_effective_rank>0)
df['plot']=df.step.gt(2000)
df['matrix_id']=df.ww_role+'_'+df.ww_block.astype(str)
df['constant']=False
for e in est:
    mask=df.ww_estimator==e
    nvalid=df[mask&df['plot']&df.weight_ok].groupby('matrix_id').size()
    df.loc[mask&df.matrix_id.isin(nvalid.index[nvalid==35]),'constant']=True
defs={'K':['K'],'Q':['Q'],'K+Q':['K','Q'],'projections':['K','Q','V','O','up','gate','down'],'native':list(df.ww_role.unique())}
for role in ('V','O','up','gate','down','token_embedding'):
    defs[role]=[role]
def avg(g):
    if len(g)==0: return np.nan
    weights=g.gram_effective_rank
    return math.fsum(g.alpha*weights)/math.fsum(weights)
stats=[]
for (tag,e),f in df.groupby(['tag','ww_estimator']):
    for scope,roles in defs.items():
        group=f[f.ww_role.isin(roles)]
        v=group[group.fit_ok]
        w=group[group.weight_ok]
        same=w[w.constant]
        q=v.alpha.quantile([.25,.75])
        item=dict(tag=tag,step=pin[tag]['step'],estimator=e,scope=scope,
                  ppl=check.loc[tag,'test_ppl'],loss=check.loc[tag,'test_loss'],
                  expected=len(group),valid=len(v),weighted_valid=len(w),mean=v.alpha.mean(),
                  gram_weighted=avg(w),sd=v.alpha.std(),layer_q25=q.iloc[0],layer_q75=q.iloc[1],
                  fixed_n=len(same),fixed_weighted=avg(same),traps=group.num_traps.sum())
        stats.append(item)
out=pd.DataFrame(stats).sort_values(['step','estimator','scope'])
m=means.merge(out, on=['tag','estimator','scope'],suffixes=('_ref',''),validate='1:1')
assert len(m)==370
for k in ['expected','valid','weighted_valid','mean','gram_weighted','step']:
    np.testing.assert_allclose(m[k],m[k+'_ref'],rtol=3e-13,atol=1e-13,equal_nan=True)
o=out[out.step.gt(2000)]
print('unique checkpoints, paired native matrices, estimator rows',len(pin),len(df)//2,len(df))
print('Full coverage by estimator')
print(df.groupby('ww_estimator').fit_ok.agg(['sum','count']))
print('Failed fits by role')
print(df[~df.fit_ok].groupby(['ww_estimator','ww_role']).size())
print('Errors',df.ww_error.value_counts().head(5))
print('Scores')
print(check.test_ppl.to_string())
print('Trends for plotted checkpoints')
corr=[]
for (e,scope),g in o.groupby(['estimator','scope']):
    assert len(g)==35
    row=dict(estimator=e,scope=scope,start=g.gram_weighted.iloc[0],end=g.gram_weighted.iloc[-1],
             min_valid=g.weighted_valid.min(),max_valid=g.weighted_valid.max(),fixed_n=g.fixed_n.min())
    for col in ['mean','gram_weighted','fixed_weighted']:
        d=g.dropna(subset=[col,'ppl'])
        row['n_'+col]=len(d)
        row['rho_'+col]=spearmanr(d[col],d.ppl).statistic if len(d)>2 and d[col].nunique()>1 else np.nan
    corr.append(row)
co=pd.DataFrame(corr)
print(co[['estimator','scope','start','end','min_valid','max_valid','fixed_n','rho_gram_weighted','rho_mean','rho_fixed_weighted']].round(4).to_string(index=False))
print(out[out.tag.eq('main') & out.scope.isin(['K','Q','K+Q','native'])][['estimator','scope','gram_weighted','weighted_valid']].to_string(index=False))
for g in [out,df]: g['step']=g.step.astype('Int64')
df['revision']=df.tag.map(check.revision)
df['test_loss']=df.tag.map(check.test_loss)
df.sort_values(['step','ww_block','ww_role','ww_estimator']).to_csv('OpenSci_130M_matrices.csv',index=False)
out.to_csv('OpenSci_130M_means.csv',index=False)
co.to_csv('OpenSci_130M_trends.csv',index=False)
print('Verified window NLLs, target identifiers, matrix coverage and aggregate values against the saved inputs.')
