"""Run after analysis.py, optionally supplying the analysis directory.

Pair MLE and Slope-MP on their joint valid checkpoint intersection within each
(run, K or Q, block). Pairing does not require that other blocks were valid.
Each fifth means ceil(n / 5) checkpoint observations in step order (min 2),
not a fifth of tokens. Compare the early vs late fifth, then rerank all points
after the early fifth for a sensitivity check. Positive rho_distance means
smaller distance at lower PPL. Require >=5 observations per correlation.

The family file uses the median over runs of within-run block medians or
fractions. Direction labels use early median alpha and change in median
absolute deviation from the fixed target 2. Suffix '_share' fractions have
all eligible blocks in the run as denominator. '_given' fractions condition
on starting side. 'rho_common' and 'rho_trim' use identical eligible blocks.
'rho_incl_65' and 'rho_excl_65' compare the same eligible blocks before
and after omitting checkpoints with Slope-MP within 1e-6 of 6.5 from both
estimators. This tests sensitivity to an apparent numerical boundary.
The 'ref_' columns compare the original unpaired layer and arithmetic analyses.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

base=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
def write(t,f):
    path=base/f
    tmp=path.with_suffix('.tmp')
    t.to_csv(tmp,index=False,float_format='%.12g')
    tmp.replace(path)

def rho(x):
    # Col 0 is PPL, followed by each alpha and its absolute distance.
    if len(x)<5: return np.full(x.shape[1]-1,np.nan)
    z=rankdata(x,axis=0,method='average')
    z-=z.mean(axis=0)
    den=np.linalg.norm(z,axis=0)
    den=den[0]*den[1:]
    return np.divide(z[:,0] @ z[:,1:],den,out=np.full_like(den,np.nan),where=den>0)

estim=['mle','slope_mp']
k=['family','run','role','block']
cols=k+['step','ppl','uid','estimator','valid','alpha']
d=pd.read_csv(base/'by_layer.csv.gz', usecols=cols, float_precision='round_trip')
assert set(d.estimator)==set(estim) and set(d.role)=={'K','Q'}
assert d.step.gt(0).all() and np.isfinite(d.ppl).all() and d.ppl.gt(0).all()
assert d.valid.isin([0,1]).all() and np.isfinite(d.alpha[d.valid==1]).all()
assert not d.duplicated(k+['step','estimator']).any()
d.loc[d.valid!=1,'alpha']=np.nan
x=d.pivot(index=k+['step','uid','ppl'],columns='estimator',values='alpha')[estim].sort_index()
assert len(x)*2==len(d),'Missing estimator row or mismatched checkpoint IDs / perplexity'
out=[]
for idx,g in x.groupby(level=k,sort=False):
    p=g.dropna()
    a=p.values
    z=np.abs(a-2)
    n=len(p)
    h=max(2,(n+4)//5)
    data=np.column_stack([p.index.get_level_values('ppl').values,a,z])
    all_r,trim=rho(data),rho(data[h:])
    near_65=np.abs(a[:,1]-6.5)<=1e-6
    excl=rho(data[~near_65]) if near_65.any() else all_r
    for j,est in enumerate(estim):
        r=dict(zip(k,idx))
        r.update(estimator=est,steps=len(g),n=n,n_unpaired=int(g[est].notna().sum()),
                 n_fifth=h if n>=5 else None,n_trim=max(n-h,0),
                 rho=all_r[j],rho_distance=all_r[j+2],
                 rho_alpha_trim=trim[j],rho_trim=trim[j+2],
                 n_near_65=near_65.sum(),rho_excl_65=excl[j+2])
        if n>=5:
            for label,sl in [('early',slice(None,h)),('late',slice(-h,None))]:
                q=np.quantile(a[sl,j],[.25,.5,.75])
                r.update({label+'_q25':q[0],label+'_median':q[1],label+'_q75':q[2],
                          label+'_abs':np.median(z[sl,j]),label+'_near':(z[sl,j]<=.2).mean()})
            r['change_abs']=r['late_abs']-r['early_abs']
            r['side']='above' if r['early_median']>2 else 'below' if r['early_median']<2 else 'at'
            r['direction']='toward' if r['change_abs']<0 else 'away' if r['change_abs']>0 else 'tie'
            r['crossed']=(r['early_median']-2)*(r['late_median']-2)<0
        out.append(r)

l=pd.DataFrame(out)
ref=pd.read_csv(base/'layer_trends.csv', float_precision='round_trip')[k+['estimator','n','steps','rho_distance']]
l=l.merge(ref.rename(columns={'rho_distance':'ref_layer_rho'}),on=k+['estimator','steps'],how='left',validate='1:1',suffixes=('','_check'))
assert len(l)==len(ref) and l.n_unpaired.eq(l.n_check).all(),'Run analysis.py to update inputs'
l=l.drop(columns='n_check')
# Both estimators must have a defined rank correlation before entering a summary.
l['eligible']=l.groupby(k).rho_distance.transform('count').eq(2)
l['common']=l.eligible & l.groupby(k).rho_trim.transform('count').eq(2)
l['common_65']=l.eligible & l.groupby(k).rho_excl_65.transform('count').eq(2)
write(l,'paired_layers.csv')
v=l[l.eligible].copy()
v['rho_common']=v.rho_distance.where(v.common)
v['rho_trim']=v.rho_trim.where(v.common)
v['rho_incl_65']=v.rho_distance.where(v.common_65)
v['rho_excl_65']=v.rho_excl_65.where(v.common_65)
v['positive_share']=v.rho_distance>0
v['toward_share']=v.direction.eq('toward')
v['crossed_share']=v.crossed.astype(float)
for side in ['above','below']:
    v[side+'_share']=v.side.eq(side)
    v['toward_'+side+'_share']=v.toward_share & v.side.eq(side)
    v['toward_'+side+'_given']=v.toward_share.astype(float).where(v.side.eq(side))
v['both_positive_share']=v.groupby(k).positive_share.transform('all')
v['both_toward_share']=v.groupby(k).toward_share.transform('all')
rc=['family','run','role','estimator']
fields='rho rho_distance rho_common rho_trim rho_incl_65 rho_excl_65 early_q25 early_median early_q75 late_q25 late_median late_q75 early_abs late_abs change_abs early_near late_near ref_layer_rho'.split()
ag={f:(f,'median') for f in fields}
ag.update({f:(f,'mean') for f in v if f.endswith(('_share','_given'))})
counts=dict(blocks=('block','size'),common_blocks=('common','sum'),
            common_65_blocks=('common_65','sum'),n_near_65=('n_near_65','sum'))
runs=v.groupby(rc).agg(**counts,**ag).reset_index()
means=pd.read_csv(base/'means_by_run.csv', float_precision='round_trip')
means=means[means.method=='Arithmetic'][rc+['rho_distance']].rename(columns={'rho_distance':'ref_arithmetic_rho'})
runs=runs.merge(means,on=rc,how='left',validate='1:1',indicator=True)
assert runs._merge.eq('both').all()
runs=runs.drop(columns='_merge')
write(runs,'paired_runs.csv')
group=runs.groupby(['family','estimator','role'])
fam=group.median(numeric_only=True).drop(columns=list(counts))
fam=group.agg(runs=('run','size'),**{f:(f,'sum') for f in counts}).join(fam).reset_index()
write(fam,'paired_family.csv')
print('Paired fits',x.dropna().shape[0],'of',len(x),'eligible blocks',len(v)//2,'of',len(l)//2,'trim eligible',v.common.sum()//2)
print(fam['family estimator role rho_distance rho_common rho_trim early_median late_median early_abs late_abs toward_share toward_above_share toward_below_share both_positive_share'.split()].round(3).to_string(index=False))
