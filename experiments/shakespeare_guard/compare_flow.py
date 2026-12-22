"""From this directory with shakespeare-audit-* extracted to audit/ and measured files in results/."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from summarize import read, SEEDS, ROLES

metrics, spectra, provenance=read()
inputs=spectra.query('arm=="guard" and kind=="dW" and block>=0').copy()
data=inputs.query('step==1024').copy()
data['layer_id']=1+data.block*6+data.role.map({role:i for i,role in enumerate(ROLES)})
data['name']='L'+data.block.astype(str)+'_'+data.role
data=data[['seed','layer_id','name','block','role','alpha_slope','alpha_mle','stable_rank']].sort_values(['seed','layer_id'])
keys=['seed','layer_id','name']
stems=['0_'+mode+'_'+method for mode in ['api','explicit'] for method in ['slope','mle','clip']]+['16_explicit_slope']
for stem in stems:
    sheets=[]
    for seed in SEEDS:
        d=Path('audit')/str(seed)
        source=json.loads((d/'run.json').read_text())
        meta=provenance.query('seed==@seed').iloc[0]
        assert source['weightwatcher']==meta.weightwatcher
        assert source['base']==meta.state_sha256 and source['seed']==seed
        assert source['end']==metrics.query('seed==@seed and arm=="guard" and step==1024').sha256.item()
        a=pd.read_csv(d/(stem+'.csv'))
        a['seed']=seed
        assert a.status.eq('success').all() and len(a)==24 and (a.alpha>1).all()
        cols=['alpha','num_fingers'] if stem=='0_api_clip' else ['alpha']
        sheets.append(a[keys+cols].rename(columns={'alpha':'alpha_'+stem}))
    data=data.merge(pd.concat(sheets,ignore_index=True),on=keys,validate='1:1')
    assert len(data)==120

for k in ['slope','mle','clip']:
    x=data['alpha_0_api_'+k]
    y=data['alpha_0_explicit_'+k]
    print('max abs diff API vs explicit',k,(x-y).abs().max())
    np.testing.assert_array_equal(x,y)
    if k!='clip':
        print('max diff from original',k,(x-data['alpha_'+k]).abs().max())
        np.testing.assert_array_equal(x.lt(2),data['alpha_'+k].lt(2))
cols=['alpha_slope','alpha_mle','alpha_0_api_clip','alpha_16_explicit_slope']
print('n below 2',data[cols].lt(2).sum(), 'clipped',data.num_fingers.gt(0).sum())
print(data.groupby('block')[cols].mean().to_string())
print(data[cols].agg(['min','max']).to_string())
for t in (1,4,16,1024):
    g=metrics.query('arm=="guard" and step==@t')
    print(t,'<2',inputs.query('step==@t').alpha_slope.lt(2).sum(),'train A/B mass (geometric mean)',np.exp((g.train_loss-g.train_nll65).mean()),'train accuracy',g.train_acc.mean(),'test accuracy',g.test_acc.mean())
data.to_csv('tables/flow_audit.csv',index=False,float_format='%.10g')
