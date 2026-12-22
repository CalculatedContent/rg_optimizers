"""Validate identities and compare displayed values to the paired API results."""
from pathlib import Path
import pandas as pd
import numpy as np
import json

path=Path('results')
prov=json.loads((path/'provenance.json').read_text())
for key in ['guard','base']:
    p=prov[key]
    print(key,p.get('official_revision'),p['sha256'],p['size'],p.get('official_sha256')==p['sha256'])
    assert p['expected']==p['sha256']
    if 'official_sha256' in p: assert p['official_sha256']==p['sha256']
m=pd.read_csv(path/'measured.csv').sort_values('id').reset_index(drop=True)
ref=pd.read_csv('site_reference.csv').sort_values('id').reset_index(drop=True)
assert len(ref)==len(m)==112 and m.name.nunique()==112
assert (np.arange(1,113)==m.id).all() and m.id.equals(ref.id)
assert m.N.equals(ref.N) and m.M.equals(ref.M)
assert (m.block==(m.id-1)//7).all()
assert (m.block==m.name.str.split('.').str[2].astype(int)).all()
assert m.groupby('block').role.nunique().eq(7).all()
np.testing.assert_allclose(m.fro2,m.esd_sum,rtol=1e-8,atol=1e-12)
for row in m.itertuples():
    v=np.load(path/f'ev_{row.id:03d}.npy',allow_pickle=False)
    assert len(v)==row.M and np.all(v>=0)
    np.testing.assert_allclose([v.max(),v.sum()],[row.lambda_max,row.fro2],rtol=1e-8)
reflog=(ref.alpha_hat/ref.alpha).to_numpy()
computed=np.log10(m.lambda_max.to_numpy())
distance=np.abs(reflog[:,None]-computed[None,:])
for dim in ['M','N']:
    distance[ref[dim].to_numpy()[:,None]!=m[dim].to_numpy()[None,:]]=np.inf
closest=np.argmin(distance,axis=1)
print('site identity check, shape-constrained log10 λmax nearest, max error, max nearest error, minimum second choice',int(np.sum(closest==np.arange(112))),distance.diagonal().max(),distance.min(axis=1).max(),np.sort(distance,axis=1)[:,1].min())
print('spectral discrepancy quantiles',np.quantile(distance.diagonal(),[0,.5,.9,1]))
print('discrepant matches',[(i+1,j+1) for i,j in enumerate(closest) if i!=j][:12])
df=m.merge(ref.rename(columns={'alpha':'website_alpha','alpha_hat':'website_alpha_hat','spikes':'website_k','D':'website_D','warning':'website_warning'}),on=['id','N','M'],validate='1:1')
df['log10_spectral_residual']=computed-reflog
df['nearest_same_shape_id']=closest+1
for col in ['mle','slope','clip']:
    x=df[col+'_alpha'].where(df[col+'_status'].eq('success')&df[col+'_alpha'].gt(1))
    df[col+'_alpha']=x
    err=x-df.website_alpha
    df[col+'_minus_website']=err
    print(col,'n',x.count(),'mean',x.mean(),'r',x.corr(df.website_alpha),'MAE',err.abs().mean(),'max|err|',err.abs().max(),'matches at 6dp',err.abs().le(5.000001e-7).sum(),'matches <1e-4',err.abs().lt(1e-4).sum(),'matches <.01',err.abs().lt(.01).sum())
    print('D matches',df[col+'_D'].sub(df.website_D).abs().le(5.000001e-7).sum(),'k matches',df[col+'_k'].eq(df.website_k).sum())
    print('below',int(x.lt(2).sum()),'by quarter',x.lt(2).groupby(df.block//4).sum().tolist(),'mean by quarter',x.groupby(df.block//4).mean().round(5).tolist())
    print('biggest misses',df.loc[err.abs().nlargest(3).index,['id','name','website_alpha',col+'_alpha']].to_string(index=False))
print('clip extent',df.num_fingers.value_counts().to_dict())
print('MLE vs Slope-MP',pd.crosstab(df.mle_alpha<2,df.slope_alpha<2).to_string())
print(df.groupby('role')[['website_alpha','mle_alpha','slope_alpha']].mean().round(4))
print(df.groupby('block')[['website_alpha','mle_alpha','slope_alpha']].mean().round(4))
df['slope_minus_mle']=df.slope_alpha-df.mle_alpha
front=['id','block','role','name','N','M','website_alpha','mle_alpha','slope_alpha','clip_alpha','mle_minus_website','slope_minus_mle']
df[front+[c for c in df.columns if c not in front]].to_csv('Llama_Guard_1B_Alpha.csv',index=False,float_format='%.13g')

# Regression conditions specific to the pinned Guard 3 1B reference.
assert np.array_equal(closest,np.arange(112))
for a,b in [('mle_alpha','website_alpha'),('mle_alpha_hat','website_alpha_hat'),('mle_D','website_D'),('mle_k','website_k')]:
    assert (df[a].round(6)==df[b]).all(),(a,b)
assert df.num_fingers.eq(0).all() and df.slope_alpha.gt(1).all()
assert (df.mle_alpha.lt(2).sum(),df.slope_alpha.lt(2).sum())==(70,80)
assert df.loc[df.mle_alpha.lt(2)!=df.slope_alpha.lt(2),'block'].max()==5
