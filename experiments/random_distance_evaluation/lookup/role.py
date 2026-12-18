"""Generate trained lookup tables with an explicit held-seed evaluation."""
import numpy as np, pandas as pd
from lookup import OUT,score
def lookup(ref,family,role,distance,exclude=None):
 b=ref[(ref.family==family)&(ref.role==role)&(ref.seed_group!=exclude)]
 if len(b)<3:return np.nan
 return b.iloc[np.argsort(abs(b.distance.to_numpy()-distance),kind='stable')[:3]].alpha.median()
def main():
 scores=[]
 for panel in ['native','qkv']:
  g=pd.read_csv(OUT/(panel+'.csv'))
  ref=pd.read_csv(OUT/(panel+'_reference.csv'))
  g=g[g.shake].copy()
  for i,r in g.iterrows():
   # Use the exact named layer in the competing baseline, including depth.
   same=g[(g.seed_group!=r.seed_group)&(g.family==r.family)&(g.layer==r.layer)].slope.dropna()
   if len(same)>=2:g.loc[i,'depth_median']=same.median()
   g.loc[i,'trained']=lookup(ref,r.family,r.role,r.distance,r.seed_group)
  np.testing.assert_allclose(g.trained,g.role_lookup,equal_nan=True)
  g.to_csv(OUT/(panel+'_held_seed.csv'),index=False)
  v=g.dropna(subset=['slope','trained','depth_median']).copy()
  for name,b in [('matched',v),*v.groupby('family'),*v.groupby('role'),*v.groupby('seed_group')]:
   for col in ['role_base','depth_median','trained','mixture_pred']:
    scores.append(score(b,'slope',col,panel,col,name))
  cells=[]
  for (family,role),b in ref[ref.family.str.startswith('shakespeare')].groupby(['family','role']):
   if b.seed_group.nunique()<2:continue
   for d in np.arange(0,.831,.005):
    cells.append(dict(family=family,role=role,distance=d,alpha=lookup(ref,family,role,d),support_min=b.distance.min(),support_max=b.distance.max(),in_range=b.distance.min()<=d<=b.distance.max(),seeds=b.seed_group.nunique()))
  pd.DataFrame(cells).to_csv(OUT/(panel+'_role_table.csv'),index=False,float_format='%.9g')
 pd.DataFrame(scores).to_csv(OUT/'matched.csv',index=False)
if __name__=='__main__':main()
