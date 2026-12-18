"""Estimate the distance correction within layers. Fit each test seed from scratch."""
import pandas as pd,numpy as np
from lookup import OUT,score
def build(ref):
 r=ref.dropna(subset=['slope']).copy()
 key=['family','role','layer']
 g=r.groupby(key)
 r['dx']=r.distance-g.distance.transform('mean')
 r['dy']=r.slope-g.slope.transform('mean')
 rows=[]
 for (fam,role),z in r.groupby(['family','role']):
  # One ridge term equivalent to one squared deviation of 0.01 distance units.
  b=z.dx.dot(z.dy)/(z.dx.dot(z.dx)+.01**2)
  for layer,t in z.groupby('layer'):
   if t.seed_group.nunique()<2: continue
   rows.append(dict(family=fam,role=role,layer=layer,seeds=t.seed_group.nunique(),alpha0=t.slope.median(),distance0=t.distance.median(),coef=b,dmin=t.distance.min(),dmax=t.distance.max()))
 return pd.DataFrame(rows)
def apply(table,family,layer,distance):
 t=table[(table.family==family)&(table.layer==layer)]
 if t.empty:return np.nan
 p=t.iloc[0]
 return p.alpha0+p.coef*(np.clip(distance,p.dmin,p.dmax)-p.distance0)
def main():
 results=[]
 for panel in ['native','qkv']:
  z=pd.read_csv(OUT/(panel+'_held_seed.csv'))
  z=z[z.family!='shakespeare_muon'].copy()
  table=build(z)
  table.to_csv(OUT/(panel+'_correction.csv'),index=False)
  for seed,g in z.groupby('seed_group'):
   fit=build(z[z.seed_group!=seed])
   for i,r in g.iterrows():
    z.loc[i,'corrected']=apply(fit,r.family,r.layer,r.distance)
    z.loc[i,'one_shuffle']=apply(fit,r.family,r.layer,r['first'])
  z.to_csv(OUT/(panel+'_predictions.csv'),index=False)
  v=z.dropna(subset=['slope','corrected','trained','depth_median'])
  for name,b in [('matched',v),*v.groupby('family'),*v.groupby('role'),*v.groupby('seed_group')]:
   for col in ['mixture_pred','trained','depth_median','corrected','one_shuffle']:
    results.append(score(b,'slope',col,panel,col,name))
 pd.DataFrame(results).to_csv(OUT/'correction_scores.csv',index=False)
if __name__=='__main__':main()
