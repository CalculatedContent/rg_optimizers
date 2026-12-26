"""Endpoint averages from audited rows. Fit failures are kept in the raw tables."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

p=Path('out')
if not (p/'metrics.parquet').exists():
    raise RuntimeError('No paired-weight matrices returned; inspect summary.csv')
d=pd.read_parquet(p/'metrics.parquet')
s=pd.read_csv(p/'summary.csv').set_index('model')
result=[]
for (model,est),g in d.groupby(['run_model','ww_estimator'],sort=False):
    native=g[g.ww_scope=='native']
    groups={'K':g[g.ww_role=='K'],'Q':g[g.ww_role=='Q'],
            'K+Q':g[g.ww_role.isin(['K','Q'])],
            'projections':g[g.ww_role.isin(['K','Q','V','O','up','gate','down'])],
            'all_native':native,
            'block_native':native[native.ww_block>=0]}
    for name,a in groups.items():
        alpha=pd.to_numeric(a['alpha'],errors='coerce')
        w=pd.to_numeric(a['gram_effective_rank'],errors='coerce')
        good=np.isfinite(alpha)&(alpha>1)&a.status.eq('success')
        v=alpha[good]
        valid=good&np.isfinite(w)&(w>0)
        result.append(dict(model=model,nominal_M=a.run_nominal_M.iloc[0] if len(a) else None,
                           test_ppl=s.loc[model,'test_ppl'],estimator=est,scope=name,n=len(a),
                           alpha_valid=int(good.sum()),rank_weight_valid=int(valid.sum()),
                           alpha_arithmetic=float(v.mean()) if len(v) else None,
                           alpha_harmonic=float(len(v)/(1/v).sum()) if len(v) else None,
                           alpha_gram_rank_weighted=float(np.average(alpha[valid],weights=w[valid])) if valid.any() else None))
pd.DataFrame(result).to_csv(p/'ettin_means.csv',index=False)
d[d.ww_role.isin(['K','Q'])].to_csv(p/'ettin_kq.csv',index=False)
print(pd.DataFrame(result).to_string(index=False))
