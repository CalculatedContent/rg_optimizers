"""Inspect averaging cancellation and robustness to incomplete fits. No model reruns."""
import pandas as pd, numpy as np
from scipy.stats import rankdata
def read(f):return pd.read_csv(f,float_precision='round_trip')
d=read('by_layer.csv.gz')
a=read('means_by_run.csv')
p=read('points.csv.gz')
d=d.sort_values(['run','step','estimator','er','role','block'],ascending=[True,True,True,False,True,True])
d['id']=d.groupby(['run','step','estimator'],sort=False).ngroup()
idx=d.id.values
n=np.bincount(idx)
pos=np.arange(len(d))-np.repeat(n.cumsum()-n,n)
profile=read('Shakespeare_rank_weights.csv').sort_values('rank_descending').weight.values
def prof(x):return np.interp(x,np.linspace(0,1,37),np.r_[0,profile.cumsum()])
w=prof((pos+1)/n[idx])-prof(pos/n[idx])
g=d[d.valid.eq(1)].copy()
g['profile']=w[d.valid.eq(1)]
c=1/(.02+g.D)
t=g.k/g.N
weights={'Tail k/N':t,'Confidence + tail':c*g.k/g.M,'Inverse KS':1/g.D,'Effective rank':g.er,'ERWAM':g.profile,
         'Arithmetic':t*0+1,'Tail k/M':g.k/g.M,'Root tail':np.sqrt(t),'Regularized KS':c,
         'Confidence x k/N':c*t,'Confidence x sqrt k':c*np.sqrt(g.k),'Precision proxy':g.k/(g.alpha-1)**2,
         'Relative rank':g.er/g.M,'Root rank':np.sqrt(g.er),'Confidence x rank':c*g.er}
keys=['family','run','step','estimator','ppl']
r=g.drop_duplicates('id')[keys+['id']].copy().set_index('id')
groups=['family','run','estimator','method']
def rank(x,y):
    a=rankdata(x,axis=0); b=rankdata(y,axis=0)
    a=a-a.mean(axis=0);b=b-b.mean(axis=0)
    with np.errstate(invalid='ignore',divide='ignore'):
        return (a*b).sum(axis=0)/np.sqrt((a*a).sum(axis=0)*(b*b).sum(axis=0))
idx=g.id.values
def total(v):return np.bincount(idx,weights=v,minlength=len(n))[r.index]
# Retain only fully observed checkpoints for the fixed-weight control.
# Each layer receives its time-mean normalized weight from these complete checkpoints.
fulls=r.index[total(g.valid)==n[r.index]]
fixed=g[g.id.isin(fulls)].copy()
fkeys=['run','estimator','role','block']
fi=fixed.id.values
def fsum(v):return np.bincount(fi,weights=v,minlength=len(n))
assert fixed.groupby(fkeys).size().nunique()>0
x=[]
for name,wt in weights.items():
    u=r.copy();u['method']=name;u['full']=total(g.valid)==n[r.index]
    den=total(wt)
    u['alpha']=total(wt*g.alpha)/den
    u['mean_abs']=total(wt*abs(g.alpha-2))/den
    u['key_share']=total(wt*g.role.eq('K'))/den
    u['effective_count']=den**2/total(wt**2)
    u['abs_mean']=abs(u.alpha-2)
    q=wt.loc[fixed.index]
    q=q/fsum(q)[fi]
    fw=q.groupby([fixed[j] for j in fkeys]).transform('mean')
    np.testing.assert_allclose(fsum(fw)[fulls],1,atol=1e-10)
    u.loc[fulls,'fixed_alpha']=fsum(fw*fixed.alpha)[fulls]
    u.loc[fulls,'fixed_mean_abs']=fsum(fw*abs(fixed.alpha-2))[fulls]
    u.loc[fulls,'fixed_abs_mean']=abs(u.loc[fulls,'fixed_alpha']-2)
    u.loc[fulls,'weight_shift']=fsum(abs(q-fw))[fulls]/2
    x.append(u)
x=pd.concat(x,ignore_index=True)
z=p[(p.role=='KQ')&p.method.isin(weights)].dropna(subset='alpha')
assert len(x)==len(z)
check=x.merge(z,on=keys+['method'],validate='1:1')
assert len(x)==len(check)
np.testing.assert_allclose(check.alpha_x,check.alpha_y,atol=1e-9)
rows=[]
for k,b in x.groupby(groups):
    b=b.sort_values('step')
    y=b.loc[b.ppl.idxmin()]
    s=dict(zip(groups,k));s.update(n=len(b),best_step=y.step,best_alpha=y.alpha,best_abs_mean=y.abs_mean,best_mean_abs=y.mean_abs,median_K_share=b.key_share.median(),median_effective_count=b.effective_count.median())
    for label,b1 in [('',b),('_full',b[b.full]),('_late',b.iloc[max(2,int(np.ceil(len(b)*.2))):])]:
        s['n'+label]=len(b1)
        if len(b1)>=5:
            rho=rank(b1.ppl.values[:,None],b1[['alpha','abs_mean','mean_abs']].to_numpy())
            for v,f in zip(rho,['rho','abs_mean_rho','mean_abs_rho']):s[f+label]=v
    f=b[b.full]
    if len(f)>=5:
        estimates=rank(f.ppl.values[:,None],f[['fixed_alpha','fixed_abs_mean','fixed_mean_abs']].to_numpy())
        for v,col in zip(estimates,['rho_fixed','abs_mean_rho_fixed','mean_abs_rho_fixed']):
            s[col]=v
        s['weight_shift']=f.weight_shift.median()
    rows.append(s)
q=pd.DataFrame(rows)
q['cohort']=q.family.mask(q.run.str.endswith('_lr_ablation'),'Gemstones LR')
c=q[(q.method=='Arithmetic')&q.n_full.ge(5)]
np.testing.assert_allclose(c.mean_abs_rho_fixed,c.mean_abs_rho_full,atol=1e-8)
q.to_csv('weighted_distances.csv',index=False,float_format='%.12g')
q.groupby(['cohort','estimator','method']).median(numeric_only=True).reset_index().to_csv('distance_by_family.csv',index=False,float_format='%.12g')
print(q.query("run=='pythia-31m' & estimator=='slope_mp'")[['method','best_alpha','best_mean_abs','abs_mean_rho','mean_abs_rho','abs_mean_rho_full','mean_abs_rho_full','mean_abs_rho_late']].round(3).to_string(index=False))
print('All weighted means reproduced',len(check))

