"""Aggregate the 12 experiment shards. Run from a parent of raw/ecs-*."""
from pathlib import Path
import pandas as pd, numpy as np, json,shutil
from itertools import product
base=Path('raw')
dest=Path('combined')
dest.mkdir(exist_ok=True)
DS=['MNIST','Fashion']
SEEDS=[33001,33002]
LAYERS=['FC1','FC2','joint']
RANKS=[1,2,4,8,12,16,24,32,48,64,96,128,192,256]
SHARDS=[base/f'ecs-{d}-{s}-{l}' for d,s,l in product(DS,SEEDS,LAYERS)]
assert all(q.is_dir() for q in SHARDS)
def combine(name):
    rows=[]
    for path in SHARDS:
        d=pd.read_csv(path/(name+'.csv'))
        assert len(d)>0
        assert all(d[x].nunique()==1 for x in ['dataset','seed','layer'])
        assert f'ecs-{d.dataset[0]}-{d.seed[0]}-{d.layer[0]}'==path.name
        rows.append(d)
    df=pd.concat(rows,ignore_index=True)
    df.to_csv(dest/(name+'.csv'),index=False)
    return df
audit=[]
for path in SHARDS:
    proof=json.loads((path/'provenance.json').read_text())
    if proof not in audit:audit.append(proof)
assert len(audit)==4
(dest/'provenance.json').write_text(json.dumps(audit,indent=2))
d=combine('ranks')
v=combine('replicates')
e=combine('spectral')
o=combine('occupations')
n=combine('natural')
keys=['dataset','layer','seed','rank','method']
assert not d.duplicated(keys).any()
assert not v.duplicated(keys+['rep']).any()
for (ds,layer,seed),g in d.groupby(keys[:3]):
    methods=set(['joint','joint_svd']) if layer=='joint' else set(['rotate','svd','activation','entropy','block'])
    assert set(g.method)==methods
    ranks=set(g['rank'])
    assert ranks.issuperset(RANKS)
    assert len(g)==len(methods)*len(ranks)
    assert np.isfinite(g.test_error_pct).all() and np.isfinite(g.val_error_pct).all()
    assert np.allclose(g[g['rank']==256].test_error_pct,g.dense_error_pct.iloc[0])
    a=g.pivot(index='rank',columns='method',values='val_error_pct')
    if layer!='joint':
        assert (a.rotate<=a.svd+1e-5).all() and (a.block<=a.svd+1e-5).all()
    else:
        assert (a.joint<=a.joint_svd+1e-5).all()
group=keys+['component']
for b,var in ((o,'p_mean'),(n,'occupation')):
    assert b[var].min()>=-1e-5 and b[var].max()<=1+1e-5
    sums=b.groupby(group)[var].agg(['sum','count']).reset_index()
    assert (sums['count']==256).all()
    print(var, 'Largest trace deviation', abs(sums['sum']-sums['rank']).max())
    assert np.allclose(sums['sum'],sums['rank'],rtol=0,atol=1e-4)
assert (o[o.method=='block'].offblock_sq==0).all()
assert (o.lambda_raw>0).all()
assert (o.groupby(group).lambda_raw.apply(lambda x:x.is_monotonic_decreasing)).all()
aa=d.loc[d['rank'].isin(RANKS)]
m=aa.groupby(['dataset','layer','rank','method']).agg(test_error_pct=('test_error_pct','mean'),seed_sd=('test_error_pct','std'),val_error_pct=('val_error_pct','mean'),dense_val_pct=('dense_val_pct','mean'),dense_error_pct=('dense_error_pct','mean'),seeds=('seed','nunique')).reset_index()
assert (m.seeds==2).all()
m.to_csv(dest/'means.csv',index=False)
m['val_delta']=m.val_error_pct-m.dense_val_pct
w=m[m.val_delta<=.25+1e-9].sort_values('rank').drop_duplicates(['dataset','layer','method'])
w.to_csv(dest/'validation_ranks.csv',index=False)
print('First common rank within 0.25pp of validation baseline')
print(w[['dataset','layer','method','rank','val_delta','test_error_pct']].round(4).sort_values(['dataset','layer','method']).to_string(index=False))
q=m[m['rank'].isin([4,8,16,32,64,128,256])].pivot(index=['dataset','layer','rank'],columns='method',values='test_error_pct')
print(q.round(3).fillna('').to_string())
o['past_r']=o.p_mean*(o['mode']>o['rank'])
o['bulk']=o.p_mean*(o['mode']>o['slope_mp_k'])
b=o.groupby(group).agg(mass_beyond_rank=('past_r','sum'),mass_beyond_mp=('bulk','sum'),slope_mp_k=('slope_mp_k','first'),offblock_sq=('offblock_sq','first')).reset_index()
b['fraction_beyond_rank']=b.mass_beyond_rank/b['rank']
b['fraction_beyond_mp']=b.mass_beyond_mp/b['rank']
b.to_csv(dest/'mixing.csv',index=False)
print(b[(b.method=='rotate')&(b['rank']==16)].round(5).to_string(index=False))
print(e[e.layer!='joint'].round(4).to_string(index=False))
print('row counts',len(d),len(v),len(o),len(n),len(e))
