"""Hold the fitted parameters constant and replay the upper-decile scoring grid."""
from pathlib import Path
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[v]='1'
import numpy as np, pandas as pd
from weightwatcher import WW_silverstein as ss
P=Path(__file__).resolve().parent
f=pd.read_csv(P/'starting_points.csv',float_precision='round_trip')
counts=pd.read_csv(P/'counts.csv',float_precision='round_trip')
audit=[]
for r in f[f.variant=='default'].itertuples():
    t=pd.read_csv(P/(r.matrix+'_cdf.csv'),float_precision='round_trip')
    n=len(t)
    tau=np.r_[1.,r.population_onset_ratio*np.exp(ss._LOG_QUANTILES/(r.alpha-1.))]
    weights=np.r_[1.-r.population_fraction,r.population_fraction*ss._MASSES]
    z,F,valid=ss._forward(tau,weights,r.q,np,refine_bulk=True,bulk_points=2048)
    assert valid
    def pred(x):
        return np.interp(x/r.population_scale,z,F,left=0.,right=1.)
    cf=pred(t.x.to_numpy())
    d=ss._conditional_ks(cf[-r.tail_count-1:])
    assert np.isclose(d,r.tail_ks)
    t['stratified']=cf
    t.to_csv(P/(r.matrix+'_cdf.csv'),index=False)
    row=counts[counts.matrix==r.matrix].iloc[0]
    audit.append(dict(matrix=r.matrix,m=n,threshold=row.threshold,observed=row.measured,
                      grid40=row.Silverstein,stratified=n*(1.-pred(row.threshold)),
                      grid40_max_expected=n*(1.-t.silver.iloc[-1]),
                      stratified_max_expected=n*(1.-cf[-1]),
                      stratified_tail_nodes=len(ss._MASSES),conditional_ks=d))
pd.DataFrame(audit).to_csv(P/'grid_check.csv',index=False)
print(pd.DataFrame(audit).to_string(index=False))
