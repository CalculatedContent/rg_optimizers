import pandas as pd,numpy as np
from pathlib import Path
x=pd.read_csv('matrices.csv.gz',low_memory=False)
a,b=[x[x.fit==f].set_index(['id','name']).sort_index() for f in ('MLE','Slope-MP')]
assert a.index.equals(b.index) and a.index.is_unique and a.num_traps.equals(b.num_traps)
d=b[['job','repo','step','path','block','role','num_traps','paired','sharp_mp_alpha_at_bound','sharp_mp_error','erank','ERG_gap_new','ERG_gap_old']].copy()
for f,u in [('MLE',a),('MP',b)]:
 d[f]=u.alpha.where(u.ok);d[f+'w']=(u.num_pl_spikes/u.num_evals).where(u.ok);d[f+'gap']=u.ERG_gap.where(u.ok)
d=d.reset_index(); d['delta']=d.MP-d.MLE
d.to_csv('layers.csv',index=False)
names=['','Glassbox 29M','Glassbox 91M','Semsimula 4B','Semsimula 2B','Bilingual','Spanish','Chinese','Dutch','Semsimula L2','Pritam nanoGPT','BabyLM','EPFL nanoGPT']
jobs=[3,4,10,12]
def select(t,scope):
 return t if scope=='All' else t[t.role.isin(list(scope))]
def mean(t,f,kind='tail'):
 if t.empty:return np.nan
 if kind=='harmonic':return 1/(1/t[f]).mean()
 w={'tail':t[f+'w'],'rank':t.erank,'equal':np.ones(len(t))}[kind]
 return np.average(t[f],weights=w) if np.sum(w)>0 else np.nan
rows=[]
for key,t in d.groupby('id'):
 j=t.job.iloc[0]
 for scope in ['K','Q','KQ','All']:
  u=select(t,scope);v=u[u.paired].sort_values('erank',ascending=False)
  row=dict(id=key,job=j,model=names[j],step=t.step.iloc[0],path=t.path.iloc[0],scope=scope,n=len(u),paired=len(v),bound=v.sharp_mp_alpha_at_bound.sum(),traps=u.num_traps.sum(min_count=1),traps_available=u.num_traps.count(),trap_matrices=(u.num_traps>0).sum())
  for f in ['MLE','MP']:
   for k in ['tail','equal','rank','harmonic']:row[f+'_'+k]=mean(v,f,k)
   row[f+'_unbound']=mean(v[~v.sharp_mp_alpha_at_bound.astype(bool)],f)
   row[f+'_gap']=v[f+'gap'].dropna().median() if v[f+'gap'].count() else np.nan
   row[f+'_gap_n']=v[f+'gap'].count()
  rows.append(row)
s=pd.DataFrame(rows);s.to_csv('snapshots.csv',index=False)
rows=[]
for j in jobs:
 u=d[(d.job==j)&(d.step>0)]
 for scope in ['K','Q','KQ','All']:
  t=select(u,scope);p=t[t.paired];fixed=p.groupby('name').size();fixed=fixed[fixed==t.step.nunique()].index
  for step,v in t.groupby('step'):
   z=v[v.name.isin(fixed)]
   r=dict(job=j,model=names[j],scope=scope,step=step,fixed=len(z),total=len(v))
   for f in ['MLE','MP']:
    for k in ['tail','equal','rank','harmonic']:r[f+'_'+k]=mean(z,f,k)
   rows.append(r)
c=pd.DataFrame(rows);c.to_csv('fixed.csv',index=False)
rows=[]
for lang in ['English','German','Turkish']:
 for seed in [42,43,44]:
  v=d[(d.job==11)&d.path.str.startswith(lang)&d.path.str.contains('Seed-'+str(seed))]
  for scope in ['K','Q','KQ','All']:
   t=select(v,scope);p=t[t.paired];z=p[p.name.duplicated(keep=False)]
   r=dict(language=lang,seed=seed,scope=scope,fixed=len(z)//2)
   for f in ['MLE','MP']:
    for k in ['tail','equal','rank','harmonic']:
     for size,part in z.groupby(z.path.str.split('/').str[1].eq('10M')):
      r[f+'_'+k+('_small' if size else '_large')]=mean(part,f,k)
   rows.append(r)
baby=pd.DataFrame(rows);baby.to_csv('baby.csv',index=False)
print(c.query("scope=='KQ'").groupby('job')[['fixed','MLE_tail','MP_tail','MP_equal']].agg(['first','last']).round(3))
print(baby.query('scope=="KQ"').groupby('language')[['MLE_tail_small','MLE_tail_large','MP_tail_small','MP_tail_large']].mean().round(3).to_string())
print((baby[baby.scope=='KQ'].filter(regex='small').values>baby[baby.scope=='KQ'].filter(regex='large').values).sum(axis=0))
print(d[d.paired].groupby('role').delta.median())
print(s.query('scope=="KQ" and job in [3,4,10,12] and step>0').groupby('job').agg({'MP_gap':['min','max'],'MP_tail':['min','max']}))
print(d[d.num_traps>0].groupby('role').size())
