"""Run from the folder containing raw/combined.csv, raw/qkv.csv, out/challenge.csv."""
import numpy as np, pandas as pd
from pathlib import Path
from functools import lru_cache
OUT=Path(__file__).resolve().parent/'out'
@lru_cache(None)
def reference(kind):
 g=pd.read_csv(OUT/'forward.csv')
 return {(m,q):(b.target.to_numpy(),b.distance.to_numpy()) for (m,q),b in g[g.family==kind].groupby(['m','q'])}
@lru_cache(None)
def curve(kind,m,q):
 refs=reference(kind)
 # Use nearest calibrated shape on a joint log scale, report actual support.
 key=min(refs,key=lambda k:np.log(k[0]/m)**2+np.log(k[1]/q)**2)
 return key,refs[key]
def estimate(m,n,distance,kind='mixture'):
 m,n=sorted((m,n))
 (M,Q),(a,d)=curve(kind,m,n/m)
 roots=[]
 for i in range(len(a)-1):
  if min(d[i:i+2])<=distance<=max(d[i:i+2]):
   if d[i]==d[i+1]:roots.extend(a[i:i+2])
   else:roots.append(a[i]+(a[i+1]-a[i])*(distance-d[i])/(d[i+1]-d[i]))
 roots=np.unique(np.round(roots,10))
 flag='unique' if len(roots)==1 else 'ambiguous' if len(roots) else 'outside'
 return dict(pred=float(roots.mean() if len(roots) else a[np.argmin(abs(d-distance))]),flag=flag,ref_m=M,ref_q=Q)
def empirical(train,m,n,distance):
 """Median of seven closest training entries. Use separate tables for QKV versus packed."""
 m,n=sorted((m,n))
 ds=np.log2(train.m.to_numpy()/m)**2+np.log2(train.q.to_numpy()/(n/m))**2+((train.distance.to_numpy()-distance)/.1)**2
 return float(np.median(train.alpha.to_numpy()[np.argsort(ds,kind='stable')[:7]]))
def score(g,ref,pred,panel,model,part):
 y=g[ref]; x=g[pred]; diff=(x-y).dropna()
 return dict(panel=panel,group=part,method=model,total=len(g),n=len(diff),mae=diff.abs().mean(),bias=diff.mean(),p90=diff.abs().quantile(.9),within025=(diff.abs()<=.25).mean(),within05=(diff.abs()<=.5).mean())
def add_lookup(df):
 for kind in ('pareto','mixture','localized'):
  ans=pd.DataFrame([estimate(r.m,r.n,r.distance,kind) for r in df.itertuples()],index=df.index)
  for c in ans:df[kind+'_'+c]=ans[c]
  df[kind+'_strict']=ans.pred.where(ans.flag=='unique')
  df[kind+'_one']=[estimate(r.m,r.n,r.first,kind)['pred'] for r in df.itertuples()]
def main():
 raw=pd.read_csv('raw/combined.csv')
 syn=raw[raw.target.notna()]
 f=syn.groupby(['family','m','n','q','target']).distance.agg(distance='median',low='min',high='max',count='size').reset_index()
 f.to_csv(OUT/'forward.csv',index=False)
 rows=[]
 for (kind,m,n,q),g in f.groupby(['family','m','n','q']):
  for d in np.arange(0,0.831,.005):
   rows.append(dict(family=kind,m=m,n=n,q=q,distance=d,**estimate(m,n,d,kind)))
 pd.DataFrame(rows).to_csv(OUT/'inverse.csv',index=False,float_format='%.9g')
 tests=pd.read_csv(OUT/'challenge.csv')
 tests['slope']=tests.alpha.where(tests.ok==1)
 add_lookup(tests)
 tests.to_csv(OUT/'artificial.csv',index=False)
 scores=[]
 methods=['pareto_pred','mixture_pred','mixture_strict','mixture_one','slope','alpha_mle']
 for name,g in tests.groupby('family'):
  scores.extend(score(g,'target',p,'challenge',p,name) for p in methods)
 # Hold out every short dimension. No reference entry from test M survives.
 for kind,g in syn.groupby('family'):
  ref=reference(kind)
  for m,z in g.groupby('m'):
   tmp=ref.copy()
   for key in list(ref):
    if key[0]==m:del ref[key]
   curve.cache_clear()
   z=z.copy()
   z['pred']=[estimate(r.m,r.n,r.distance,kind)['pred'] for r in z.itertuples()]
   scores.append(score(z,'target','pred','leave_M_out',kind,str(m)))
   ref.update(tmp)
  curve.cache_clear()
 for panel,z in [('native',raw.query("source=='real'").copy()),('qkv',pd.read_csv('raw/qkv.csv'))]:
  z['seed_group']=z.checkpoint.str.extract(r'(seed134[0-4])')[0].fillna(z.family)
  z['role']=z.layer.str.replace(r'transformer.h.\d+\.','',regex=True).str.replace('.weight','',regex=False)
  z['slope']=z.alpha.where(z.ok==1)
  z['shake']=z.family.str.startswith('shakespeare')
  add_lookup(z)
  valid=z[z.ok==1].copy()
  valid[['id','family','checkpoint','seed_group','role','m','n','q','distance','alpha']].to_csv(OUT/(panel+'_reference.csv'),index=False)
  for i,r in z.iterrows():
   for key in ['seed_group','family','shake']:
    t=valid[valid[key]!=r[key]]
    if not len(t):continue
    z.loc[i,key+'_lookup']=empirical(t,r.m,r.n,r.distance)
    cost=np.log2(t.m/r.m)**2+np.log2(t.q/r.q)**2
    z.loc[i,key+'_shape']=t.alpha[cost<=cost.min()+1e-10].median()
    if key=='seed_group':
     same=t[t.family.eq(r.family)&t.role.eq(r.role)]
     if len(same)>=3:
      z.loc[i,'role_base']=same.alpha.median()
      z.loc[i,'role_lookup']=same.iloc[np.argsort(np.abs(same.distance.to_numpy()-r.distance))[:3]].alpha.median()
  z.to_csv(OUT/(panel+'.csv'),index=False)
  for name,g in [('all',z),('Shakespeare',z[z.shake]),*z.groupby('family'),*list(z.groupby('role') if panel=='qkv' else [])]:
   for p in ['pareto_pred','mixture_pred','mixture_strict','mixture_one','family_lookup','family_shape','seed_group_lookup','seed_group_shape','shake_lookup','shake_shape','role_base','role_lookup']:
    if p in g and g[p].notna().any():scores.append(score(g,'slope',p,panel,p,name))
 pd.DataFrame(scores).to_csv(OUT/'scores.csv',index=False)
if __name__=='__main__':main()
