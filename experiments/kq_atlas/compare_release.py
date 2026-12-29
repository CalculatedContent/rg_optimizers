"""Check the rerun against the committed reference, matching exact spectra."""
import json, numpy as np, pandas as pd
from pathlib import Path
root=Path('results')
parts=root/'fits'
manifests=[json.loads(p.read_text()) for p in sorted(parts.glob('part-*.json'))]
assert len(manifests)==12 and all(m==manifests[0] for m in manifests)
key=['digest','method']
def read(p):
    return pd.read_csv(p,float_precision='round_trip')
before=read(root/'report/measurements.csv').set_index(key)
after=pd.concat([read(p) for p in sorted(parts.glob('part-*.csv'))]).set_index(key)
assert len(before)==len(after)==1176 and before.index.is_unique and after.index.is_unique
assert not len(after.index.symmetric_difference(before.index))
delta=after[['group','seed','stage','block','role','status']].copy()
delta['reference_status']=before.status
delta['reference_alpha']=before.alpha
delta['alpha']=after.alpha
for k in ['alpha','cut','gap','ks','p','common_rmse']:
    delta['delta_'+k]=after[k]-before[k]
delta.to_csv(root/'release_comparison.csv')
print(after.groupby(['method','status']).size())
print(delta.filter(like='delta_').abs().max())
print('Changed statuses:',sum(delta.status!=delta.reference_status))
print('Matched three-method successes:',len(after.alpha.unstack().dropna()))
